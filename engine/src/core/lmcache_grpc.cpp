// The gRPC data plane: a connection that carries LMCache's raw frames (docs/LMCACHE.md).
//
// Why hand-rolled: the engine builds on Linux, Windows and three GPU back ends, and pulling gRPC's C++ stack in would
// add protobuf, abseil, cares and a second build of all of them to every one of those.  What is needed here is one
// unary call shape - POST, one body, one answer - over HTTP/2, which a client can speak without the library.
//
// The two methods are the ones LMCache serves for this path, with the identity codec (the body *is* the frame):
//
//   POST /lmcache.mp.RawTransfer/CommitStoreBatch
//   POST /lmcache.mp.RawTransfer/RetrieveBatch
//
// A gRPC body is a five-byte prefix (one compression flag, four bytes of big-endian length) followed by the message, and
// the status arrives in trailers - `grpc-status: 0` is success, anything else carries a message.
#include "strata/core/lmcache_store.hpp"

#include "strata/core/lmcache_rawframe.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata {
namespace core {
namespace lmc {
namespace {

constexpr size_t kMaxFrameLen = 16384;      // the protocol's default maximum frame size
constexpr int64_t kWindow = 4 * 1024 * 1024;  // what this client tells the server it can receive at once

std::string be24(uint32_t v) {
    return std::string{char((v >> 16) & 0xff), char((v >> 8) & 0xff), char(v & 0xff)};
}

// One HTTP/2 connection, one request at a time: enough for a data plane whose calls are already serialised per store.
class H2 {
public:
    ~H2() { close(); }
    void close() {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
    }

    bool connect(const std::string& host, const std::string& port, std::string& why) {
        close();
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* res = nullptr;
        if (const int rc = ::getaddrinfo(host.c_str(), port.c_str(), &hints, &res); rc != 0) {
            why = "cannot resolve " + host + ": " + ::gai_strerror(rc);
            return false;
        }
        std::string last;
        for (addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
            const int fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
            if (fd < 0) {
                last = std::strerror(errno);
                continue;
            }
            if (::connect(fd, ai->ai_addr, ai->ai_addrlen) != 0) {
                last = std::strerror(errno);
                ::close(fd);
                continue;
            }
            fd_ = fd;
            break;
        }
        ::freeaddrinfo(res);
        if (fd_ < 0) {
            why = "cannot connect to " + host + ":" + port + ": " + (last.empty() ? "no address" : last);
            return false;
        }
        const int one = 1;
        ::setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        timeval tv{5, 0};
        ::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        ::setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        return handshake(why);
    }

    bool post(const std::string& path, const std::string& body, std::string& answer, std::string& grpc_status,
              std::string& why) {
        if (fd_ < 0) {
            why = "not connected";
            return false;
        }
        const int32_t stream = ++stream_;
        if (!send_headers(stream, path, body.size(), why)) return false;
        if (!send_body(stream, body, why)) return false;
        return read_answer(stream, answer, grpc_status, why);
    }

    // what the :authority pseudo-header carries, e.g. "127.0.0.1:5555"
    void set_authority(const std::string& a) { authority_ = a; }

private:
    int fd_ = -1;
    int32_t stream_ = 0;
    std::string authority_;

    bool write_all(const void* p, size_t n, std::string& why) {
        const char* s = static_cast<const char*>(p);
        while (n > 0) {
            const ssize_t w = ::send(fd_, s, n, MSG_NOSIGNAL);
            if (w <= 0) {
                why = std::string("send: ") + std::strerror(errno);
                return false;
            }
            s += w;
            n -= size_t(w);
        }
        return true;
    }

    bool read_exact(void* p, size_t n, std::string& why) {
        char* s = static_cast<char*>(p);
        while (n > 0) {
            const ssize_t r = ::recv(fd_, s, n, 0);
            if (r <= 0) {
                why = r == 0 ? "the connection closed" : std::string("recv: ") + std::strerror(errno);
                return false;
            }
            s += r;
            n -= size_t(r);
        }
        return true;
    }

    bool send_frame(uint8_t type, uint8_t flags, int32_t stream, const std::string& payload, std::string& why) {
        std::string hdr = be24(uint32_t(payload.size()));
        hdr.push_back(char(type));
        hdr.push_back(char(flags));
        const uint32_t id = uint32_t(stream);
        hdr.push_back(char((id >> 24) & 0x7f));
        hdr.push_back(char((id >> 16) & 0xff));
        hdr.push_back(char((id >> 8) & 0xff));
        hdr.push_back(char(id & 0xff));
        return write_all(hdr.data(), hdr.size(), why) && write_all(payload.data(), payload.size(), why);
    }

    bool handshake(std::string& why) {
        static const char kPreface[] = "PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";
        if (!write_all(kPreface, sizeof kPreface - 1, why)) return false;
        // SETTINGS: INITIAL_WINDOW_SIZE large enough for one page, and no header table growth
        std::string settings;
        auto push = [&settings](uint16_t id, uint32_t value) {
            settings.push_back(char(id >> 8));
            settings.push_back(char(id & 0xff));
            settings.push_back(char((value >> 24) & 0xff));
            settings.push_back(char((value >> 16) & 0xff));
            settings.push_back(char((value >> 8) & 0xff));
            settings.push_back(char(value & 0xff));
        };
        push(0x5, uint32_t(kWindow));   // SETTINGS_MAX_FRAME_SIZE
        push(0x4, uint32_t(kWindow));   // SETTINGS_INITIAL_WINDOW_SIZE
        if (!send_frame(0x4, 0, 0, settings, why)) return false;
        // connection-level window: what this client accepts
        std::string wu = {char(0), char((kWindow >> 16) & 0xff), char((kWindow >> 8) & 0xff), char(kWindow & 0xff)};
        if (!send_frame(0x8, 0, 0, wu, why)) return false;
        // the server's SETTINGS must be acknowledged before anything else is read as an answer
        return read_until_settings_ack(why);
    }

    bool read_until_settings_ack(std::string& why) {
        bool acked = false;
        for (int i = 0; i < 8 && !acked; ++i) {
            char hdr[9];
            if (!read_exact(hdr, 9, why)) return false;
            const uint32_t len = (uint32_t(uint8_t(hdr[0])) << 16) | (uint32_t(uint8_t(hdr[1])) << 8) | uint8_t(hdr[2]);
            const uint8_t type = uint8_t(hdr[3]);
            std::string payload(len, '\0');
            if (len > 0 && !read_exact(&payload[0], len, why)) return false;
            if (type == 0x4) {   // SETTINGS from the server
                if ((uint8_t(hdr[4]) & 0x1) == 0) {
                    if (!send_frame(0x4, 0x1, 0, std::string(), why)) return false;   // ACK
                    acked = true;
                }
            }
        }
        if (!acked) why = "the server did not send SETTINGS";
        return acked;
    }

    // HPACK, literal without indexing: 0x00, name length, name, value length, value.  No Huffman, no dynamic table.
    static void hpack_literal(std::string& out, const std::string& name, const std::string& value) {
        out.push_back('\0');
        out.push_back(char(name.size()));
        out += name;
        out.push_back(char(value.size()));
        out += value;
    }

    bool send_headers(int32_t stream, const std::string& path, size_t body_len, std::string& why) {
        std::string block;
        hpack_literal(block, ":method", "POST");
        hpack_literal(block, ":scheme", "http");
        hpack_literal(block, ":path", path);
        hpack_literal(block, ":authority", authority_);
        hpack_literal(block, "content-type", "application/grpc");
        hpack_literal(block, "te", "trailers");
        hpack_literal(block, "grpc-accept-encoding", "identity");
        hpack_literal(block, "user-agent", "strata-lmcache/1");
        std::string framed;
        uint32_t len = uint32_t(block.size());
        framed.push_back(char((len >> 16) & 0xff));
        framed.push_back(char((len >> 8) & 0xff));
        framed.push_back(char(len & 0xff));
        framed += block;
        (void)body_len;
        return send_frame(0x1, 0x4, stream, framed, why);   // END_HEADERS; the body follows in DATA
    }

    static std::string grpc_message(const std::string& body) {
        std::string out;
        const uint32_t n = uint32_t(body.size());
        out.push_back('\0');   // not compressed
        out.push_back(char((n >> 24) & 0xff));
        out.push_back(char((n >> 16) & 0xff));
        out.push_back(char((n >> 8) & 0xff));
        out.push_back(char(n & 0xff));
        out += body;
        return out;
    }

    bool send_body(int32_t stream, const std::string& body, std::string& why) {
        const std::string msg = grpc_message(body);
        int64_t window = 65535;   // the protocol's initial send window, per stream
        size_t at = 0;
        while (at < msg.size()) {
            if (window <= 0) {
                // Sending past the peer's window is a flow-control violation and the server answers it by closing the
                // connection - which is exactly what a first version of this did with a 64 KiB body.
                int64_t granted = 0;
                if (!wait_send_window(granted, why)) return false;
                window += granted;
                if (window <= 0) continue;
            }
            const size_t room = size_t(std::min<int64_t>(int64_t(kMaxFrameLen), window));
            const size_t take = std::min(room, msg.size() - at);
            const bool last = at + take == msg.size();
            if (!send_frame(0x0, last ? 0x1 : 0x0, stream, msg.substr(at, take), why)) return false;   // END_STREAM
            at += take;
            window -= int64_t(take);
        }
        if (msg.empty() && !send_frame(0x0, 0x1, stream, std::string(), why)) return false;
        return true;
    }

    // A page is larger than the peer's window: wait for WINDOW_UPDATE.  The increments are trusted to arrive; a store
    // that never grants them is a store that stopped answering, and the socket timeout ends the wait.
    bool wait_send_window(int64_t& granted, std::string& why) {
        char hdr[9];
        for (;;) {
            if (!read_exact(hdr, 9, why)) return false;
            const uint32_t len = (uint32_t(uint8_t(hdr[0])) << 16) | (uint32_t(uint8_t(hdr[1])) << 8) | uint8_t(hdr[2]);
            const uint8_t type = uint8_t(hdr[3]);
            std::string payload(len, '\0');
            if (len > 0 && !read_exact(&payload[0], len, why)) return false;
            if (type == 0x8 && len == 4) {   // WINDOW_UPDATE
                granted = (int64_t(uint8_t(payload[0])) << 24) | (int64_t(uint8_t(payload[1])) << 16) |
                          (int64_t(uint8_t(payload[2])) << 8) | int64_t(uint8_t(payload[3]));
                granted &= 0x7fffffff;
                return true;
            }
            if (type == 0x6) {               // PING: answer it
                if (!send_frame(0x6, 0x1, 0, payload, why)) return false;
            }
        }
    }

    bool read_answer(int32_t stream, std::string& answer, std::string& grpc_status, std::string& why) {
        answer.clear();
        grpc_status = "unknown";
        for (;;) {
            char hdr[9];
            if (!read_exact(hdr, 9, why)) return false;
            const uint32_t len = (uint32_t(uint8_t(hdr[0])) << 16) | (uint32_t(uint8_t(hdr[1])) << 8) | uint8_t(hdr[2]);
            const uint8_t type = uint8_t(hdr[3]);
            const uint8_t flags = uint8_t(hdr[4]);
            const uint32_t sid = ((uint32_t(uint8_t(hdr[5])) << 24) | (uint32_t(uint8_t(hdr[6])) << 16) |
                                  (uint32_t(uint8_t(hdr[7])) << 8) | uint8_t(hdr[8])) &
                                 0x7fffffff;
            std::string payload(len, '\0');
            if (len > 0 && !read_exact(&payload[0], len, why)) return false;
            if (type == 0x4 && (flags & 0x1) == 0) {   // SETTINGS
                if (!send_frame(0x4, 0x1, 0, std::string(), why)) return false;
                continue;
            }
            if (type == 0x6) {   // PING
                if (!send_frame(0x6, 0x1, 0, payload, why)) return false;
                continue;
            }
            if (type == 0x1 && sid == uint32_t(stream)) {   // HEADERS: trailers carry grpc-status
                if (flags & 0x1) {
                    // END_STREAM on a HEADERS-only answer: read the status out of the (tiny) block
                    const std::string s(payload);
                    const size_t at = s.find("grpc-status");
                    if (at != std::string::npos && at + 13 < s.size()) grpc_status = std::to_string(uint8_t(s[at + 13]));
                }
                continue;
            }
            if (type == 0x0 && sid == uint32_t(stream)) {   // DATA
                answer += payload;
                if (flags & 0x1) return true;
                continue;
            }
            if (type == 0x7) {   // GOAWAY
                why = "the server sent GOAWAY";
                return false;
            }
            if (type == 0x3 && sid == uint32_t(stream)) {   // RST_STREAM
                why = "the server reset the stream";
                return false;
            }
        }
    }
};

}  // namespace

// Posts one frame to a raw method and hands back what the server said.  It exists so the transport can be verified on its
// own: "the connection and the gRPC framing work" and "the call was accepted" are different failures, and the answer's
// grpc-status tells them apart long before a store class is involved.
bool grpc_post_frame(const std::string& endpoint, const std::string& method, const std::string& frame, std::string& answer,
                     std::string& grpc_status, std::string& why) {
    std::string host = endpoint, port = "5555";
    const std::string scheme = "grpc://";
    if (host.rfind(scheme, 0) == 0) host = host.substr(scheme.size());
    if (const size_t c = host.rfind(':'); c != std::string::npos) {
        port = host.substr(c + 1);
        host = host.substr(0, c);
    }
    H2 h2;
    h2.set_authority(host + ":" + port);
    if (!h2.connect(host, port, why)) return false;
    return h2.post("/lmcache.mp.RawTransfer/" + method, frame, answer, grpc_status, why);
}

}  // namespace lmc
}  // namespace core
}  // namespace strata