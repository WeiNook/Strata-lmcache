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

    // HPACK literal without indexing, new name (RFC 7541 6.2.2): the pattern 0000 shares its byte with a **4-bit**
    // prefix name length, and the value is a string literal whose 7-bit prefix byte carries the Huffman flag (H=0
    // here) - the first two attempts got these two widths the wrong way round, and the server answers a malformed
    // block with "Failed huffman decoding metadata".
    static void hpack_len(std::string& out, size_t n, unsigned prefix_bits, uint8_t prefix) {
        const uint8_t mask = uint8_t((1u << prefix_bits) - 1u);
        if (n < mask) {
            out.push_back(char(prefix | uint8_t(n)));
            return;
        }
        out.push_back(char(prefix | mask));
        n -= mask;
        while (n >= 128) {
            out.push_back(char((n & 0x7f) | 0x80));
            n >>= 7;
        }
        out.push_back(char(n));
    }

    static void hpack_literal(std::string& out, const std::string& name, const std::string& value) {
        out.push_back('\0');                   // 0000 0000: literal without indexing, new name
        hpack_len(out, name.size(), 7, 0x00);   // name string literal, H=0
        out += name;
        hpack_len(out, value.size(), 7, 0x00);   // value string literal, H=0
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
        if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr) {
            std::fprintf(stderr, "strata lmcache: h2 -> HEADERS %zu bytes:", block.size());
            for (size_t q = 0; q < block.size() && q < 300; ++q) std::fprintf(stderr, " %02x", uint8_t(block[q]));
            std::fprintf(stderr, "\n");
        }
        (void)body_len;
        // send_frame writes the frame header itself: a second 3-byte length in front of the HPACK block was the
        // "Failed huffman decoding metadata" - the server read the length bytes as the start of the block.
        return send_frame(0x1, 0x4, stream, block, why);   // END_HEADERS; the body follows in DATA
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

    // The premable of every gRPC message on the wire: one compression byte, four bytes of big-endian length.
    static void finalize(std::string& raw, std::string& answer) {
        answer.clear();
        size_t at = 0;
        while (at + 5 <= raw.size() && raw[at] == 0) {
            const uint32_t n = (uint32_t(uint8_t(raw[at + 1])) << 24) | (uint32_t(uint8_t(raw[at + 2])) << 16) |
                               (uint32_t(uint8_t(raw[at + 3])) << 8) | uint8_t(raw[at + 4]);
            if (at + 5 + n > raw.size()) break;
            answer.append(raw, at + 5, n);
            at += 5 + n;
        }
        if (answer.empty() && !raw.empty() && raw[0] != 0) answer = raw;
    }

    // grpc-status lives in the trailers.  The minimal HPACK here emits literal names without Huffman, so the text is
    // visible in the block; a status is the first run of digits after "grpc-status".
    static std::string status_of(const std::string& block) {
        const size_t at = block.find("grpc-status");
        if (at == std::string::npos) return "unknown";
        size_t i = at + 11;              // the byte just after the name: the value-length byte
        if (i < block.size()) ++i;        // skip it; the digits start here
        std::string digits;
        for (; i < block.size() && block[i] >= '0' && block[i] <= '9'; ++i) digits.push_back(block[i]);
        return digits.empty() ? "unknown" : digits;
    }

    bool read_answer(int32_t stream, std::string& answer, std::string& grpc_status, std::string& why) {
        answer.clear();
        grpc_status = "unknown";
        std::string raw;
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
            if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr) {
                std::fprintf(stderr, "strata lmcache: h2 <- type=0x%02x flags=0x%02x sid=%u len=%u", type, flags, sid, len);
                if (type == 0x1 || type == 0x3 || type == 0x7) {
                    std::fprintf(stderr, " | ");
                    for (char ch : payload) std::fprintf(stderr, "%c", (ch >= 32 && ch < 127) ? ch : '.');
                }
                std::fprintf(stderr, "\n");
            }
            if (type == 0x4 && (flags & 0x1) == 0) {   // SETTINGS
                if (!send_frame(0x4, 0x1, 0, std::string(), why)) return false;
                continue;
            }
            if (type == 0x6) {   // PING
                if (!send_frame(0x6, 0x1, 0, payload, why)) return false;
                continue;
            }
            if (type == 0x0 && sid == uint32_t(stream)) {   // DATA
                raw += payload;
                // give the window back as the bytes are consumed: a 4.77 MB record is larger than the 4 MiB this
                // client advertises, and a server that never gets a WINDOW_UPDATE stalls with the rest unsent
                if (len > 0 && (flags & 0x1) == 0) {
                    std::string wu = {char((len >> 24) & 0x7f), char((len >> 16) & 0xff), char((len >> 8) & 0xff),
                                      char(len & 0xff)};
                    if (!send_frame(0x8, 0, 0, wu, why)) return false;
                    if (!send_frame(0x8, 0, stream, wu, why)) return false;
                }
                if (flags & 0x1) {
                    finalize(raw, answer);
                    return true;
                }
                continue;
            }
            if (type == 0x1 && sid == uint32_t(stream)) {   // HEADERS: the final one carries grpc-status
                if (flags & 0x4) {                          // END_HEADERS
                    grpc_status = status_of(payload);
                    if (flags & 0x1) {                      // END_STREAM: the stream is over
                        finalize(raw, answer);
                        return true;
                    }
                }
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
bool grpc_post(const std::string& endpoint, const std::string& full_path, const std::string& frame,
               std::string& answer, std::string& grpc_status, std::string& why) {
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
    return h2.post(full_path, frame, answer, grpc_status, why);
}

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