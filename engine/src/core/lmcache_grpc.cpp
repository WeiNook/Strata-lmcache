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

#include "strata/core/lmcache_wire.hpp"
#include "strata/core/lmcache_rawframe.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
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
        timeval tv{20, 0};   // a page's answer on a slow link is not a store that stopped answering
        ::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        ::setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        conn_window_ = 65535;
        peer_window_ = 65535;
        return handshake(why);
    }

    bool post(const std::string& path, const std::string& body, std::string& answer, std::string& grpc_status,
              std::string& why) {
        if (fd_ < 0) {
            why = "not connected";
            return false;
        }
        // client-initiated streams are odd and increase by two; a second request on the same connection with an
        // even id is refused by the server, so the connection could only carry one call
        const int32_t stream = stream_;
        stream_ += 2;
        if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr)
            std::fprintf(stderr, "strata lmcache: h2 post %s stream=%d body=%zu\n", path.c_str(), stream, body.size());
        const auto t0 = std::chrono::steady_clock::now();
        if (!send_headers(stream, path, body.size(), why)) return false;
        if (!send_body(stream, body, why)) return false;
        const auto t1 = std::chrono::steady_clock::now();
        const bool ok = read_answer(stream, answer, grpc_status, why);
        const auto t2 = std::chrono::steady_clock::now();
        if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr)
            std::fprintf(stderr, "strata lmcache: timing %s send=%.1fms answer=%.1fms\n", path.c_str(),
                         std::chrono::duration<double, std::milli>(t1 - t0).count(),
                         std::chrono::duration<double, std::milli>(t2 - t1).count());
        if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr)
            std::fprintf(stderr, "strata lmcache: h2 post %s stream=%d -> ok=%d status=%s%s%s\n", path.c_str(), stream,
                         ok ? 1 : 0, grpc_status.c_str(), ok ? "" : " why=", ok ? "" : why.c_str());
        return ok;
    }

    // what the :authority pseudo-header carries, e.g. "127.0.0.1:5555"
    void set_authority(const std::string& a) { authority_ = a; }

private:
    int fd_ = -1;
    int32_t stream_ = 1;
    int64_t conn_window_ = 65535;        // send window of the connection as a whole (one per connection)
    int64_t peer_window_ = 65535;        // SETTINGS_INITIAL_WINDOW_SIZE the server advertised (one per stream)
    int64_t settings_delta_ = 0;         // the last SETTINGS change, for the stream already in flight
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
        // HEADER_TABLE_SIZE 0: no dynamic HPACK table.  On a reused connection the server would otherwise encode
        // a repeated `grpc-status: 0` as an indexed field of one byte, which the literal parser here cannot see.
        push(0x1, 0);                   // SETTINGS_HEADER_TABLE_SIZE
        if (!send_frame(0x4, 0, 0, settings, why)) return false;
        // connection-level window: what this client accepts
        std::string wu = {char(0), char((kWindow >> 16) & 0xff), char((kWindow >> 8) & 0xff), char(kWindow & 0xff)};
        if (!send_frame(0x8, 0, 0, wu, why)) return false;
        // the server's SETTINGS must be acknowledged before anything else is read as an answer
        return read_until_settings_ack(why);
    }

    // Applies a SETTINGS payload from the server and acknowledges it.  A mid-upload SETTINGS that raises
    // INITIAL_WINDOW_SIZE is how gRPC grows the stream window after its BDP probe; ignoring it (and never sending the
    // ACK) left every body over ~27 MB stalled at a zero window with the server waiting.
    bool apply_settings(const std::string& payload, std::string& why) {
        const int64_t before = peer_window_;
        for (size_t q = 0; q + 6 <= payload.size(); q += 6) {
            const uint16_t id = (uint16_t(uint8_t(payload[q])) << 8) | uint8_t(payload[q + 1]);
            const uint32_t v = (uint32_t(uint8_t(payload[q + 2])) << 24) | (uint32_t(uint8_t(payload[q + 3])) << 16) |
                               (uint32_t(uint8_t(payload[q + 4])) << 8) | uint8_t(payload[q + 5]);
            if (id == 0x4) peer_window_ = v;   // SETTINGS_INITIAL_WINDOW_SIZE
        }
        if (!send_frame(0x4, 0x1, 0, std::string(), why)) return false;   // ACK
        settings_delta_ = peer_window_ - before;
        return true;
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
            if (type == 0x8 && len == 4) {   // WINDOW_UPDATE: the server raises its connection window at once, and a
                // grant swallowed here is credit this client never spends - the next big body then stops half way
                const uint32_t sid = ((uint32_t(uint8_t(hdr[5])) << 24) | (uint32_t(uint8_t(hdr[6])) << 16) |
                                      (uint32_t(uint8_t(hdr[7])) << 8) | uint8_t(hdr[8])) & 0x7fffffff;
                const int64_t g = ((int64_t(uint8_t(payload[0])) << 24) | (int64_t(uint8_t(payload[1])) << 16) |
                                   (int64_t(uint8_t(payload[2])) << 8) | int64_t(uint8_t(payload[3]))) & 0x7fffffff;
                if (sid == 0) conn_window_ += g;
                continue;
            }
            if (type == 0x4) {   // SETTINGS from the server
                if ((uint8_t(hdr[4]) & 0x1) == 0) {
                    if (!apply_settings(payload, why)) return false;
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

    bool read_frame_blocking(uint8_t& type, uint8_t& flags, uint32_t& sid, std::string& payload, std::string& why) {
        char hdr[9];
        if (!read_exact(hdr, 9, why)) return false;
        const uint32_t len = (uint32_t(uint8_t(hdr[0])) << 16) | (uint32_t(uint8_t(hdr[1])) << 8) | uint8_t(hdr[2]);
        type = uint8_t(hdr[3]);
        flags = uint8_t(hdr[4]);
        sid = ((uint32_t(uint8_t(hdr[5])) << 24) | (uint32_t(uint8_t(hdr[6])) << 16) | (uint32_t(uint8_t(hdr[7])) << 8) |
               uint8_t(hdr[8])) & 0x7fffffff;
        payload.assign(len, '\0');
        if (len > 0 && !read_exact(&payload[0], len, why)) return false;
        if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr)
            std::fprintf(stderr, "strata lmcache: send-side <- type=0x%02x flags=0x%02x sid=%u len=%u\n", type, flags, sid,
                         len);
        return true;
    }

    // Applies one frame the server sent while a body is going out.  Returns false only when this call cannot finish.
    bool send_side_frame(uint8_t type, uint8_t flags, uint32_t sid, const std::string& payload, int32_t stream,
                         int64_t& stream_window, std::string& why) {
        if (type == 0x8 && payload.size() == 4) {   // WINDOW_UPDATE: connection (sid 0) or this stream
            const int64_t g = ((int64_t(uint8_t(payload[0])) << 24) | (int64_t(uint8_t(payload[1])) << 16) |
                               (int64_t(uint8_t(payload[2])) << 8) | int64_t(uint8_t(payload[3]))) & 0x7fffffff;
            if (sid == 0) conn_window_ += g;
            else if (sid == uint32_t(stream)) stream_window += g;
            return true;
        }
        if (type == 0x4) {                          // SETTINGS: apply, ACK, move open streams by the delta
            if ((flags & 0x1) == 0) {
                if (!apply_settings(payload, why)) return false;
                stream_window += settings_delta_;
            }
            return true;
        }
        if (type == 0x6) {                          // PING: answer it
            if (!send_frame(0x6, 0x1, 0, payload, why)) return false;
            return true;
        }
        if (type == 0x3) {                          // RST_STREAM: the server gave up on this call
            why = "the server reset the stream (RST_STREAM) while the body was still being sent";
            return false;
        }
        if (type == 0x7) {                          // GOAWAY
            why = "the server said GOAWAY while the body was still being sent";
            return false;
        }
        return true;
    }

    // Handles anything that has already arrived, without waiting.  Called between chunks while a body is going out:
    // the server's BDP ping has to be answered within its probe interval, and a PING that sits unread in our socket
    // until the window runs dry makes the server estimate a tiny bandwidth and shrink the window it grants (seen as
    // 4-second sends with 5-byte window grants).
    bool drain_send_side(int32_t stream, int64_t& stream_window, std::string& why) {
        for (;;) {
            pollfd p{fd_, POLLIN, 0};
            if (::poll(&p, 1, 0) <= 0) return true;
            uint8_t type = 0, flags = 0;
            uint32_t sid = 0;
            std::string payload;
            if (!read_frame_blocking(type, flags, sid, payload, why)) return false;
            if (!send_side_frame(type, flags, sid, payload, stream, stream_window, why)) return false;
        }
    }

    bool send_body(int32_t stream, const std::string& body, std::string& why) {
        const std::string msg = grpc_message(body);
        // TCP-like flow control has TWO windows: a per-stream one that restarts at the peer's advertised initial size
        // for every new stream, and one for the connection that covers all streams and only grows with WINDOW_UPDATE
        // on stream 0.  Counting both kinds of grant into the stream's window worked for the first large call on a
        // connection and then starved the next one.
        int64_t stream_window = peer_window_;
        size_t at = 0;
        size_t since_drain = 0;
        while (at < msg.size()) {
            if (since_drain >= 131072) {
                if (!drain_send_side(stream, stream_window, why)) return false;
                since_drain = 0;
            }
            const int64_t room = std::min<int64_t>(kMaxFrameLen, std::min<int64_t>(stream_window, conn_window_));
            if (room <= 0) {
                uint8_t type = 0, flags = 0;
                uint32_t sid = 0;
                std::string payload;
                if (!read_frame_blocking(type, flags, sid, payload, why)) return false;
                if (!send_side_frame(type, flags, sid, payload, stream, stream_window, why)) return false;
                continue;
            }
            const size_t take = std::min<size_t>(size_t(room), msg.size() - at);
            const bool last = at + take == msg.size();
            if (!send_frame(0x0, last ? 0x1 : 0x0, stream, msg.substr(at, take), why)) return false;   // END_STREAM
            at += take;
            since_drain += take;
            stream_window -= int64_t(take);
            conn_window_ -= int64_t(take);
        }
        if (msg.empty() && !send_frame(0x0, 0x1, stream, std::string(), why)) return false;
        return true;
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
            if (type == 0x4) {               // SETTINGS: an ACK and a new default window for the next request
                if ((uint8_t(hdr[4]) & 0x1) == 0 && !apply_settings(payload, why)) return false;
                continue;
            }
            if (type == 0x8 && len == 4) {   // WINDOW_UPDATE: credit for the NEXT request on this connection
                if (sid == 0) {
                    const int64_t g = ((int64_t(uint8_t(payload[0])) << 24) | (int64_t(uint8_t(payload[1])) << 16) |
                                       (int64_t(uint8_t(payload[2])) << 8) | int64_t(uint8_t(payload[3]))) & 0x7fffffff;
                    conn_window_ += g;
                }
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


// ---------------------------------------------------------------- the store the tier sees
//
// `grpc://host:port` over a 0.5.9 store: register once (protobuf), then every object is one raw frame for store, and
// lookup -> wait for the prefetch -> raw frame for retrieve.  The framing and the call order are the probe's, proven on
// a real store; what is added here is the padding to the object's shape, the key the tier expects and the retry rules.
class GrpcStore : public LmcacheStore {
public:
    GrpcStore(std::string host, std::string port, std::string model_name, int64_t bytes_per_token, int64_t instance_id)
        : host_(std::move(host)), port_(std::move(port)), model_(std::move(model_name)),
          per_token_(std::max<int64_t>(1, bytes_per_token) + kSlackPerToken), instance_(instance_id) {
        if (const int64_t c = chunk_tokens_from_env(); c > 0) chunk_ = c;
    }

    bool open(std::string& why) override {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        if (open_) return true;
        h2_.close();
        h2_.set_authority(host_ + ":" + port_);
        if (!h2_.connect(host_, port_, why)) {
            error_ = why;
            return false;
        }
        // protobuf: lmcache.mp.RegisterKvCacheEngineDrivenContextRequest
        std::string reg;
        pb_int(reg, 1, instance_);
        pb_str(reg, 2, model_);
        pb_int(reg, 3, 1);              // world_size
        pb_int(reg, 4, chunk_);         // block_size
        pb_int(reg, 5, 1);              // num_layers
        pb_int(reg, 6, per_token_);     // hidden_dim_size
        pb_str(reg, 7, "uint8");        // dtype_str
        pb_bool(reg, 8, true);          // use_mla
        pb_int(reg, 9, chunk_);         // num_physical_slots
        pb_int(reg, 11, chunk_);        // chunk_size
        std::string answer, status;
        if (!post("/lmcache.mp.EngineDrivenService/RegisterKvCacheEngineDrivenContext", reg, answer, status, why))
            return false;
        if (status != "0") {
            why = "the store refused the registration (grpc " + status + "): " + answer;
            error_ = why;
            h2_.close();
            return false;
        }
        // A 0.5.9 store started with --shm-name advertises its L1 segment in the registration reply
        // (RegisterKvCacheEngineDrivenContextResponse: shm_name=1, pool_size=2).  Such a store runs the
        // ShmTransferStrategy and its raw frame methods reject every call ("the raw data plane needs an inline
        // instance"), so the object goes prepare_store -> slot in the mapped pool -> commit_store instead (and
        // prepare_retrieve -> slot -> commit_retrieve for reads).  A store without --shm-name advertises an empty
        // pool and keeps the raw frames.
        std::string shm_name;
        int64_t pool_size = 0;
        parse_register_shm(answer, shm_name, pool_size);
        if (!shm_name.empty() && pool_size > 0) {
            if (!map_pool(shm_name, pool_size, why)) {
                error_ = why;
                h2_.close();
                return false;
            }
        }
        // An object is one gRPC message on the raw path (the store was verified with 64 MiB bodies); on the shared
        // memory path the bytes never enter a message, only the per-object control calls do.
        if (pool_ == nullptr && object_bytes() > kMaxRawObjectBytes) {
            why = "one object is " + std::to_string(object_bytes()) + " bytes (" + std::to_string(chunk_) + " tokens x " +
                  std::to_string(per_token_) + "), more than the " + std::to_string(kMaxRawObjectBytes >> 20) +
                  " MiB the raw gRPC path is verified with: lower STRATA_LMCACHE_CHUNK_TOKENS (at most " +
                  std::to_string(max_raw_chunk_tokens()) + " at " + std::to_string(per_token_) +
                  " bytes per token) or use a store started with --shm-name on this host";
            error_ = why;
            h2_.close();
            return false;
        }
        if (chunk_ != kChunkTokens || std::getenv("STRATA_LMCACHE_DUMP") != nullptr)
            std::fprintf(stderr, "strata lmcache: %lld-token chunks -> %zu-byte objects on the %s path\n",
                         (long long) chunk_, object_bytes(), pool_ == nullptr ? "raw gRPC" : "shared-memory");
        open_ = true;
        return true;
    }

    void close() override {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        h2_.close();
        unmap_pool();
        open_ = false;
    }

    bool opened() const override {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        return open_;
    }

    bool put_object(const std::vector<int32_t>& tokens, int64_t start, int64_t end, const void* data, size_t bytes,
                    std::string& why, const char* salt = "") override {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        if (!open_ && !open(why)) return false;
        const size_t want = object_bytes();
        if (bytes > want) {
            why = "a record is " + std::to_string(bytes) + " bytes, more than the " + std::to_string(want) +
                  "-byte object: raise STRATA_LMCACHE_BYTES_PER_TOKEN by " +
                  std::to_string((bytes - want + size_t(chunk_) - 1) / size_t(chunk_)) + " or more";
            return false;
        }
        std::vector<char> padded;
        const void* payload = data;
        if (bytes < want) {
            padded.assign(want, 0);
            if (bytes != 0) std::memcpy(padded.data(), data, bytes);
            payload = padded.data();
        }
        const CacheKey key = make_key(tokens, start, end, salt);
        if (pool_ != nullptr) return put_shm(key, want, payload, why);
        const msgpack::Writer kw = key.encode();
        std::string key_bytes(reinterpret_cast<const char*>(kw.bytes().data()), kw.bytes().size());

        std::vector<lmc::Entry> entries(1);
        entries[0].key = key_bytes;
        entries[0].instance_id = uint64_t(instance_);
        entries[0].chunk_start = 0;
        entries[0].chunk_count = 1;
        entries[0].tensors.push_back(lmc::TensorSpec{lmc::kDtypeUInt8, {1, uint32_t(chunk_), uint32_t(per_token_)}, want,
                                                     reinterpret_cast<const uint8_t*>(payload)});
        const std::vector<uint8_t> frame = lmc::BuildFrame(lmc::kKindStore, entries);
        std::string answer, status;
        if (!post("/lmcache.mp.RawTransfer/CommitStoreBatch",
                  std::string(reinterpret_cast<const char*>(frame.data()), frame.size()), answer, status, why))
            return false;
        if (status != "0") {
            why = "the store refused the object (grpc " + status + "): " + answer;
            return false;
        }
        return true;
    }

    bool get_object(const std::vector<int32_t>& tokens, int64_t start, int64_t end, std::string& out, bool& present,
                    std::string& why, const char* salt = "") override {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        if (!open_ && !open(why)) return false;
        out.clear();
        present = false;
        const CacheKey key = make_key(tokens, start, end, salt);

        // 1) lookup: queues and locks the prefetch
        std::string kpb;
        pb_str(kpb, 1, key.model_name);
        pb_int(kpb, 2, key.world_size);
        pb_int(kpb, 3, key.worker_id);
        pb_bytes(kpb, 4, key.token_bytes);
        pb_int(kpb, 5, key.start);
        pb_int(kpb, 6, key.end);
        pb_str(kpb, 7, key.request_id);
        pb_str(kpb, 8, key.cache_salt);
        std::string lreq;
        pb_msg(lreq, 1, kpb);
        pb_int(lreq, 2, 1);   // tp_size
        std::string answer, status;
        if (!post("/lmcache.mp.LookupService/Lookup", lreq, answer, status, why)) return false;
        if (status != "0") {
            why = "the store refused the lookup (grpc " + status + "): " + answer;
            return false;
        }

        // 2) wait for the prefetch to finish.  The store's WaitPrefetchStatus blocks until the prefetch completes (up
        //    to the 2 s asked for here) and answers chunk_count: > 0 a hit, 0 the final answer of a miss (including a
        //    lookup the load policy declined).  Only a reply *without* chunk_count means "still running" (the wait
        //    timed out and the job is kept).  A 0 is final - retrying it used to cost ten Wait calls and ~300 ms of
        //    sleeps for every probe that missed, and a head walk probes once per missed length, so a cold prefix or a
        //    head shorter than the prompt paid seconds for nothing.
        std::string wreq;
        pb_str(wreq, 1, key.request_id);
        pb_double(wreq, 2, 2.0);
        int64_t count = 0;
        bool answered = false;
        for (int i = 0; i < 10; ++i) {
            if (!post("/lmcache.mp.LookupService/WaitPrefetchStatus", wreq, answer, status, why)) return false;
            if (status != "0") break;
            answered = parse_chunk_count(answer, count);
            if (answered) break;   // 0 (miss) and > 0 (hit) are both final; retry only a wait that timed out
        }
        if (status != "0") {
            why = "the store refused the prefetch wait (grpc " + status + "): " + answer;
            return false;
        }
        if (!answered || count <= 0) return true;   // a miss (or not done after the wait budget), not an error
        if (pool_ != nullptr) return get_shm(key, out, present, why);

        // 3) retrieve the same range as a raw frame
        const msgpack::Writer rkw = key.encode();
        std::vector<lmc::Entry> entries(1);
        entries[0].key.assign(reinterpret_cast<const char*>(rkw.bytes().data()), rkw.bytes().size());
        entries[0].instance_id = uint64_t(instance_);
        entries[0].chunk_start = 0;
        entries[0].chunk_count = 1;
        const std::vector<uint8_t> rframe = lmc::BuildFrame(lmc::kKindRetrieve, entries);
        if (!post("/lmcache.mp.RawTransfer/RetrieveBatch",
                  std::string(reinterpret_cast<const char*>(rframe.data()), rframe.size()), answer, status, why))
            return false;
        if (status != "0") {
            why = "the store refused the retrieve (grpc " + status + "): " + answer;
            return false;
        }
        const lmc::DecodedFrame got = lmc::DecodeFrame(reinterpret_cast<const uint8_t*>(answer.data()), answer.size());
        if (got.kind != lmc::kKindResponse || got.entries.empty() || got.entries[0].tensors.empty()) return true;
        out.reserve(object_bytes());
        for (const auto& t : got.entries[0].tensors) out.append(reinterpret_cast<const char*>(t.data), size_t(t.nbytes));
        if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr && out.size() != object_bytes())
            std::fprintf(stderr, "strata lmcache: retrieved %zu bytes, expected %zu (%zu tensors)\n", out.size(),
                         object_bytes(), got.entries[0].tensors.size());
        present = true;
        return true;
    }

    size_t object_bytes() const override { return size_t(chunk_) * size_t(per_token_); }
    int64_t chunk_tokens() const override { return chunk_; }

private:
    // One object holds chunk_ tokens: chunk_ * (bytes_per_token + 64) bytes.  256 is the store's default and what every
    // build before this setting registered.  STRATA_LMCACHE_CHUNK_TOKENS raises it to cut the number of control round
    // trips per object: each object costs 2-4 gRPC calls (PrepareStore/CommitStore; Lookup/WaitPrefetchStatus/
    // PrepareRetrieve/CommitRetrieve) however its bytes travel.  A shared-memory store only moves the bytes through
    // /dev/shm, so a larger object costs almost nothing there; the raw frame path carries one object per gRPC message
    // and stays under kMaxRawObjectBytes (checked in open(), once the reply says which path the store uses).
    static int64_t chunk_tokens_from_env() {
        const char* e = std::getenv("STRATA_LMCACHE_CHUNK_TOKENS");
        if (e == nullptr || e[0] == '\0') return 0;
        char* end = nullptr;
        const long long v = std::strtoll(e, &end, 10);
        if (end == e || *end != '\0' || v < kChunkTokens || v % kChunkTokens != 0 || v > kMaxChunkTokens) {
            std::fprintf(stderr, "strata lmcache: ignoring STRATA_LMCACHE_CHUNK_TOKENS=%s (want a multiple of %lld from "
                                 "%lld to %lld); keeping %lld\n", e, (long long) kChunkTokens, (long long) kChunkTokens,
                                 (long long) kMaxChunkTokens, (long long) kChunkTokens);
            return 0;
        }
        return int64_t(v);
    }

    // Largest chunk (a multiple of 256) whose object fits one raw gRPC message at this per-token size.
    int64_t max_raw_chunk_tokens() const {
        return int64_t(kMaxRawObjectBytes / size_t(std::max<int64_t>(1, per_token_)) / size_t(kChunkTokens)) * kChunkTokens;
    }

    static constexpr int64_t kSlackPerToken = 64;
    static constexpr int64_t kChunkTokens = 256;
    static constexpr int64_t kMaxChunkTokens = 16384;
    static constexpr size_t kMaxRawObjectBytes = size_t(64) << 20;

    static void pb_varint(std::string& out, uint64_t v) {
        while (v >= 0x80) { out.push_back(char((v & 0x7f) | 0x80)); v >>= 7; }
        out.push_back(char(v));
    }
    static void pb_tag(std::string& out, int field, int wire) { pb_varint(out, uint64_t((field << 3) | wire)); }
    static void pb_int(std::string& out, int field, int64_t v) { pb_tag(out, field, 0); pb_varint(out, uint64_t(v)); }
    static void pb_bool(std::string& out, int field, bool v) { pb_tag(out, field, 0); pb_varint(out, v ? 1 : 0); }
    static void pb_str(std::string& out, int field, const std::string& v) {
        if (v.empty()) return;
        pb_tag(out, field, 2); pb_varint(out, v.size()); out += v;
    }
    static void pb_bytes(std::string& out, int field, const std::string& v) { pb_str(out, field, v); }
    static void pb_msg(std::string& out, int field, const std::string& m) { pb_str(out, field, m); }
    static void pb_double(std::string& out, int field, double v) {
        pb_tag(out, field, 1);
        char b[8]; std::memcpy(b, &v, 8); out.append(b, 8);
    }
    static long long pb_get_varint(const std::string& b, size_t& i) {
        uint64_t v = 0; int shift = 0;
        while (i < b.size()) {
            const uint8_t c = uint8_t(b[i++]);
            v |= uint64_t(c & 0x7f) << shift;
            if ((c & 0x80) == 0) break;
            shift += 7;
        }
        return static_cast<long long>(v);
    }
    static bool parse_chunk_count(const std::string& answer, int64_t& count) {
        size_t i = 0;
        while (i + 1 < answer.size()) {
            const uint8_t b = uint8_t(answer[i++]);
            if ((b >> 3) == 1 && (b & 7) == 0) { count = pb_get_varint(answer, i); return true; }
            if ((b & 7) == 0) { (void)pb_get_varint(answer, i); continue; }
            if ((b & 7) == 2) { const long long len = pb_get_varint(answer, i); i += size_t(len); continue; }
            return false;
        }
        return false;
    }

    // ---- shared-memory pool (a 0.5.9 store started with --shm-name) ------------------------------------------
    void parse_register_shm(const std::string& answer, std::string& name, int64_t& pool_size) const {
        name.clear();
        pool_size = 0;
        size_t i = 0;
        while (i < answer.size()) {
            const uint8_t tag = uint8_t(answer[i++]);
            const int field = tag >> 3;
            const int wire = tag & 7;
            if (wire == 0) {
                const long long v = pb_get_varint(answer, i);
                if (field == 2) pool_size = v;
            } else if (wire == 2) {
                const long long len = pb_get_varint(answer, i);
                if (len < 0 || i + size_t(len) > answer.size()) break;
                if (field == 1) name.assign(answer, i, size_t(len));
                i += size_t(len);
            } else if (wire == 5) {
                i += 4;
            } else if (wire == 1) {
                i += 8;
            } else {
                break;
            }
        }
    }

    bool map_pool(const std::string& name, int64_t pool_size, std::string& why) {
        unmap_pool();
        const std::string path = "/" + name;
        const int fd = ::shm_open(path.c_str(), O_RDWR, 0);
        if (fd < 0) {
            why = "the store advertises shared memory pool " + path + " (" + std::to_string(pool_size) +
                  " bytes) but shm_open failed: " + std::strerror(errno);
            return false;
        }
        struct stat st {};
        if (::fstat(fd, &st) == 0 && st.st_size > 0 && st.st_size < pool_size) pool_size = st.st_size;
        void* p = ::mmap(nullptr, size_t(pool_size), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) {
            why = "the store's shared memory pool " + path + " could not be mapped: " + std::strerror(errno);
            return false;
        }
        pool_ = p;
        pool_bytes_ = size_t(pool_size);
        shm_name_ = name;
        if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr)
            std::fprintf(stderr, "strata lmcache: mapped shared memory pool %s (%zu bytes)\n", path.c_str(), pool_bytes_);
        return true;
    }

    void unmap_pool() {
        if (pool_ != nullptr) {
            ::munmap(pool_, pool_bytes_);
            pool_ = nullptr;
        }
        pool_bytes_ = 0;
        shm_name_.clear();
    }

    static bool pb_field_bytes(const std::string& b, int want_field, std::string& out) {
        out.clear();
        size_t i = 0;
        while (i < b.size()) {
            const uint8_t tag = uint8_t(b[i++]);
            const int field = tag >> 3;
            const int wire = tag & 7;
            if (wire == 0) {
                (void)pb_get_varint(b, i);
            } else if (wire == 2) {
                const long long len = pb_get_varint(b, i);
                if (len < 0 || i + size_t(len) > b.size()) return false;
                if (field == want_field) {
                    out.assign(b, i, size_t(len));
                    return true;
                }
                i += size_t(len);
            } else if (wire == 5) {
                i += 4;
            } else if (wire == 1) {
                i += 8;
            } else {
                return false;
            }
        }
        return false;
    }

    static bool pb_field_bool(const std::string& b, int want_field, bool& out) {
        out = false;
        size_t i = 0;
        while (i < b.size()) {
            const uint8_t tag = uint8_t(b[i++]);
            const int field = tag >> 3;
            const int wire = tag & 7;
            if (wire == 0) {
                const long long v = pb_get_varint(b, i);
                if (field == want_field) {
                    out = v != 0;
                    return true;
                }
            } else if (wire == 2) {
                const long long len = pb_get_varint(b, i);
                if (len < 0 || i + size_t(len) > b.size()) return false;
                i += size_t(len);
            } else if (wire == 5) {
                i += 4;
            } else if (wire == 1) {
                i += 8;
            } else {
                return false;
            }
        }
        return false;
    }

    static std::string key_pb(const CacheKey& key) {
        std::string kpb;
        pb_str(kpb, 1, key.model_name);
        pb_int(kpb, 2, key.world_size);
        pb_int(kpb, 3, key.worker_id);
        pb_bytes(kpb, 4, key.token_bytes);
        pb_int(kpb, 5, key.start);
        pb_int(kpb, 6, key.end);
        pb_str(kpb, 7, key.request_id);
        pb_str(kpb, 8, key.cache_salt);
        return kpb;
    }

    bool parse_slots(const std::string& ctx_bytes, std::vector<std::pair<int64_t, int64_t>>& slots, std::string& why) const {
        slots.clear();
        msgpack::Value val;
        std::string dwhy;
        if (!msgpack::decode(reinterpret_cast<const uint8_t*>(ctx_bytes.data()), ctx_bytes.size(), val, dwhy)) {
            why = "the prepare reply context is not a msgpack map: " + dwhy;
            return false;
        }
        const msgpack::Value* arr = val.find("slots");
        if (arr == nullptr || arr->kind != msgpack::Value::Kind::array) {
            why = "the prepare reply carried no slot table (inline instance?)";
            return false;
        }
        for (const msgpack::Value& s : arr->arr) {
            int64_t off = -1, len = 0;
            if (const msgpack::Value* po = s.find("offset")) po->as_int(off);
            if (const msgpack::Value* pl = s.find("length")) pl->as_int(len);
            if (off < 0 || len <= 0 || size_t(off) + size_t(len) > pool_bytes_) {
                why = "a slot descriptor points outside the shared memory pool";
                return false;
            }
            slots.emplace_back(off, len);
        }
        return true;
    }

    bool put_shm(const CacheKey& key, size_t want, const void* payload, std::string& why) {
        const std::string kpb = key_pb(key);
        std::string req;
        pb_msg(req, 1, kpb);
        pb_int(req, 2, instance_);
        std::string answer, status;
        if (!post("/lmcache.mp.EngineDrivenService/PrepareStore", req, answer, status, why)) return false;
        if (status != "0") {
            why = "the store refused prepare_store (grpc " + status + "): " + answer;
            return false;
        }
        std::string ctx;
        if (!pb_field_bytes(answer, 1, ctx)) ctx.clear();
        std::vector<std::pair<int64_t, int64_t>> slots;
        if (!ctx.empty() && !parse_slots(ctx, slots, why)) return false;
        if (slots.empty()) {
            // PrepareStore reserved no slot: the store already holds this key (it keeps the first object given for a
            // key), so there is nothing to copy and no pending transfer for CommitStore to finish.  CommitStore would
            // answer success=false for the missing reservation; that is dedup, not a failed write.
            if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr)
                std::fprintf(stderr, "strata lmcache: shm prepare reserved no slot (object already present)\n");
            return true;
        }
        if (!slots.empty()) {
            size_t copied = 0;
            for (const auto& [off, len] : slots) {
                const size_t n = std::min<size_t>(size_t(len), want - copied);
                char* slot = static_cast<char*>(pool_) + off;
                std::memset(slot, 0, n);
                if (n != 0) std::memcpy(slot, static_cast<const char*>(payload) + copied, n);
                copied += n;
                if (copied == want) break;
            }
            if (copied < want) {
                why = "the shared memory slots hold fewer bytes (" + std::to_string(copied) + ") than the object (" +
                      std::to_string(want) + ")";
                return false;
            }
        }
        std::string creq;
        pb_msg(creq, 1, kpb);
        pb_int(creq, 2, instance_);
        pb_int(creq, 5, 1);              // chunk_count=1; chunk_start=0, data empty (bytes are in the pool)
        if (!post("/lmcache.mp.EngineDrivenService/CommitStore", creq, answer, status, why)) return false;
        if (status != "0") {
            why = "the store refused commit_store (grpc " + status + "): " + answer;
            return false;
        }
        bool ok = false;   // proto3 bool: a false field is omitted from the wire
        (void)pb_field_bool(answer, 1, ok);
        if (!ok) {
            why = "the store reported commit_store did not complete";
            return false;
        }
        return true;
    }

    bool get_shm(const CacheKey& key, std::string& out, bool& present, std::string& why) {
        const std::string kpb = key_pb(key);
        std::string req;
        pb_msg(req, 1, kpb);
        pb_int(req, 2, instance_);
        std::string answer, status;
        if (!post("/lmcache.mp.EngineDrivenService/PrepareRetrieve", req, answer, status, why)) return false;
        if (status != "0") {
            why = "the store refused prepare_retrieve (grpc " + status + "): " + answer;
            return false;
        }
        bool success = false;
        (void)pb_field_bool(answer, 1, success);
        if (!success) return true;       // miss
        auto fail = [&](const std::string& text) {
            // release the read locks the server took for this transfer
            std::string creq;
            pb_msg(creq, 1, kpb);
            pb_int(creq, 2, instance_);
            pb_bool(creq, 3, true);
            std::string a, st, w;
            (void)post("/lmcache.mp.EngineDrivenService/CommitRetrieve", creq, a, st, w);
            why = text;
            return false;
        };
        std::string ctx, inline_data;
        pb_field_bytes(answer, 3, ctx);
        if (ctx.empty()) {
            pb_field_bytes(answer, 2, inline_data);
            if (inline_data.empty()) return fail("the store's prepare_retrieve reply had neither a slot table nor data");
            out.assign(inline_data);
            present = true;
        } else {
            std::vector<std::pair<int64_t, int64_t>> slots;
            if (!parse_slots(ctx, slots, why)) return fail(why);
            out.clear();
            out.reserve(object_bytes());
            for (const auto& [off, len] : slots)
                out.append(static_cast<const char*>(pool_) + off, size_t(len));
            present = true;
        }
        std::string creq;
        pb_msg(creq, 1, kpb);
        pb_int(creq, 2, instance_);
        if (!post("/lmcache.mp.EngineDrivenService/CommitRetrieve", creq, answer, status, why)) return false;
        if (status != "0") {
            why = "the store refused commit_retrieve (grpc " + status + "): " + answer;
            return false;
        }
        bool ok = false;   // proto3 bool: a false field is omitted from the wire
        (void)pb_field_bool(answer, 1, ok);
        if (!ok) {
            why = "the store reported commit_retrieve did not complete";
            return false;
        }
        if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr)
            std::fprintf(stderr, "strata lmcache: shm retrieve %zu bytes\n", out.size());
        return true;
    }

    CacheKey make_key(const std::vector<int32_t>& tokens, int64_t start, int64_t end, const char* salt) const {
        CacheKey key;
        key.model_name = model_;
        key.cache_salt = salt ? salt : "";
        key.start = start;
        key.end = end;
        key.worker_id = 0;
        key.request_id = "strata-" + std::to_string(instance_) + "-" + std::to_string(next_request_++);
        key.num_kv_readers = 1;
        const size_t up_to = size_t(std::min<int64_t>(end, int64_t(tokens.size())));
        key.token_bytes = pack_tokens(tokens.data(), up_to);
        return key;
    }

    bool post(const std::string& path, const std::string& body, std::string& answer, std::string& status,
              std::string& why) {
        if (!h2_.post(path, body, answer, status, why)) {
            if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr)
                std::fprintf(stderr, "strata lmcache: post %s failed: %s\n", path.c_str(), why.c_str());
            // the connection is gone: the next call reconnects and registers again
            h2_.close();
            open_ = false;
            error_ = why;
            return false;
        }
        return true;
    }

    std::string host_, port_, model_;
    int64_t per_token_ = 64;
    int64_t chunk_ = kChunkTokens;
    int64_t instance_ = 0;
    mutable std::recursive_mutex mu_;
    H2 h2_;
    bool open_ = false;
    std::string error_;
    mutable uint64_t next_request_ = 1;
    void* pool_ = nullptr;          // the store's L1 pool when the store registered with --shm-name (shm://0.5.9)
    size_t pool_bytes_ = 0;
    std::string shm_name_;
};

std::unique_ptr<LmcacheStore> make_grpc_store(const std::string& endpoint, const std::string& model_name,
                                              int64_t bytes_per_token, int64_t instance_id) {
    std::string host = endpoint, port = "5555";
    const std::string scheme = "grpc://";
    if (host.rfind(scheme, 0) == 0) host = host.substr(scheme.size());
    if (const size_t c = host.rfind(':'); c != std::string::npos) {
        port = host.substr(c + 1);
        host = host.substr(0, c);
    }
    return std::make_unique<GrpcStore>(host, port, model_name, bytes_per_token, instance_id);
}

}  // namespace lmc

std::unique_ptr<LmcacheStore> lmcache_grpc_store(const std::string& endpoint, const std::string& model_name,
                                                 int64_t bytes_per_token, int64_t instance_id) {
    return lmc::make_grpc_store(endpoint, model_name, bytes_per_token, instance_id);
}

}  // namespace core
}  // namespace strata