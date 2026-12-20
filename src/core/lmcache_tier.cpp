#include "strata/core/lmcache_tier.hpp"

#include "strata/core/lmcache_chunk.hpp"

#include <algorithm>
#include <cctype>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::core {
namespace {
// The environment is the engine's settings contract (tools/settings_register.py collects every name): a value that is
// absent, empty or unparsable keeps the default, so a typo degrades to the documented behaviour instead of failing a
// launch that has nothing to do with the cache.
std::string env_text(const char* name) {
    const char* v = std::getenv(name);
    if (!v) return {};
    std::string s(v);
    const auto not_space = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    return s;
}

int64_t env_int(const char* name, int64_t fallback, int64_t lo, int64_t hi) {
    const std::string t = env_text(name);
    if (t.empty()) return fallback;
    char* end = nullptr;
    const long long v = std::strtoll(t.c_str(), &end, 10);
    if (end == t.c_str() || (end && *end != '\0')) return fallback;   // "8k", "yes": keep the default
    return std::min(hi, std::max(lo, (int64_t) v));
}
}  // namespace

std::string lmcache_http_from_rpc(const std::string& rpc) {
    std::string rest = rpc;
    // `shm://` names the same store on the same host; only the data plane differs, so the report plane is derived the
    // same way as for `tcp://`.
    for (const char* scheme : {"tcp://", "shm://"})
        if (rest.compare(0, std::strlen(scheme), scheme) == 0) {
            rest = rest.substr(std::strlen(scheme));
            break;
        }
    if (rest.empty()) return {};
    const size_t colon = rest.rfind(':');
    const std::string host = colon == std::string::npos ? rest : rest.substr(0, colon);
    if (host.empty()) return {};
    // the server's HTTP port is fixed next to the data port, so one setting names the store
    return "http://" + host + ":8080";
}

LmcacheSettings lmcache_settings() {
    LmcacheSettings s;
    s.rpc = env_text("STRATA_LMCACHE");
    s.enabled = !s.rpc.empty();
    if (!s.enabled) return s;   // off: every other flag is ignored, as if it were not there
    s.http = env_text("STRATA_LMCACHE_HTTP");
    if (s.http.empty()) s.http = lmcache_http_from_rpc(s.rpc);
    s.model = env_text("STRATA_LMCACHE_NAMESPACE");
    // The state's size per token fixes the object shape, and both ends must agree on it: it is the namespace's
    // geometry, so it is a setting rather than something derived per session.
    s.bytes_per_token = env_int("STRATA_LMCACHE_BYTES_PER_TOKEN", 19531, 16, int64_t(1) << 24);
    // The head's size is the live running state plus one per checkpoint it carries, and the engine keeps six by default
    // (~118 MB each on a large model): 700 MB rewritten on every turn.  The shared copy needs the live state; a reader
    // on another instance can branch from the newest checkpoint at best.
    s.head_checkpoints = env_int("STRATA_LMCACHE_HEAD_CHECKPOINTS", 1, 0, 64);
    // One head per span: the store keeps a head's 118 MB of running state, so a long conversation must not write one
    // every turn.  0 = every turn (the old behaviour); anything else must be a whole window at least.
    s.head_every = env_int("STRATA_LMCACHE_HEAD_EVERY", 16384, 0, int64_t(1) << 22);
    // below 256 tokens there is no chunk to store, and a transfer of a few MB never pays for itself
    s.min_tokens = env_int("STRATA_LMCACHE_MIN_TOKENS", 8192, 256, int64_t(1) << 22);
    s.replace_ram = env_int("STRATA_LMCACHE_REPLACE_RAM", 0, 0, 1) != 0;
    return s;
}

std::string lmcache_info_line(const LmcacheSettings& s, const LmcacheStats& st) {
    char b[512];
    if (!s.enabled) {
        std::snprintf(b, sizeof b, "lmcache=off\n");
        return b;
    }
    std::snprintf(b, sizeof b,
                  "lmcache=on store=%s model=%s min_tokens=%lld per_token=%lld head_every=%lld replace_ram=%d http=%s\n",
                  s.rpc.c_str(), s.model.empty() ? "(model)" : s.model.c_str(), (long long) s.min_tokens,
                  (long long) s.bytes_per_token, (long long) s.head_every, s.replace_ram ? 1 : 0, s.http.c_str());
    std::string out(b);
    std::snprintf(b, sizeof b,
                  "lmcache_state connected=%d published=%lld published_mib=%lld restored=%lld restored_mib=%lld "
                  "hit=%lld miss=%lld rejected=%lld failed=%lld last_ms=%lld\n",
                  st.connected ? 1 : 0, (long long) st.published, (long long) (st.published_bytes >> 20),
                  (long long) st.restored, (long long) (st.restored_bytes >> 20), (long long) st.hits,
                  (long long) std::max<int64_t>(0, st.probes - st.hits), (long long) st.rejected, (long long) st.failed,
                  (long long) st.last_ms);
    out += b;
    return out;
}



// ---- the tier: one conversation <-> a chain of chunk objects ----------------------------------------------------
namespace {

// A record is one session stream.  Two hard rules of the store meet here:
//
//   * a key's token range is resolved into one object per chunk and the commit must carry exactly that many tensors, so
//     a record may never span two chunks - and two records may never share one range either (the store keeps the first
//     object it was given for a key, and its lookup did not reliably separate two records over one range by
//     cache_salt);
//   * an object has a fixed size, `chunk * bytes_per_token`.
//
// So every object of a record covers [0, chunk) of a key stream of its own, and a record larger than one object is
// written as several of them: an envelope (how long the stream is, how many objects it took, and the conversation's
// per-window layout) followed by slices.  A long conversation's head is exactly that case - it carries the running state
// of every checkpoint it holds, hundreds of MB on a large model - and so is a window when `bytes_per_token` is set below
// the model's real K/V size.
//
// A window that fits one object keeps the plain form under its own token key, because that is what lets the store's own
// dedup share a chunk between two conversations with the same prefix.  The head never does: its size is unbounded, so it
// is always written with an envelope, which also carries the layout a reader needs to find the windows.
constexpr uint32_t kRecordMagic = 0x32505253u;                       // "SRP2": the envelope also carries the length
constexpr size_t kEnvelopeHeader = 8 + 8 + 4 + 8 + 8 + 4 + 8;        // magic, stream, parts, start, end, layout, tokens

// The head's own key stream: the conversation's first chunk with its opening tokens replaced by a digest of the length
// and of the whole prefix.  No prompt produces it, so a head can never be confused with a window.
std::vector<int32_t> head_key_tokens(const std::vector<int32_t>& tokens, int64_t end, int64_t chunk) {
    const size_t n = std::min<size_t>(size_t(std::max<int64_t>(end, 0)), tokens.size());
    std::vector<int32_t> key(size_t(std::max<int64_t>(chunk, 0)), 0);
    std::copy(tokens.begin(), tokens.begin() + (std::ptrdiff_t) std::min<size_t>(n, key.size()), key.begin());
    SessionHasher h(0x686561646b6579ull);   // "headkey"
    h.update(&end, sizeof end);
    h.update(tokens.data(), n * sizeof(int32_t));
    const uint64_t d = h.digest();
    if (key.size() > 0) key[0] = int32_t(uint32_t(d));
    if (key.size() > 1) key[1] = int32_t(uint32_t(d >> 32));
    if (key.size() > 2) key[2] = int32_t(uint32_t(d * 0x9e3779b1u));
    if (key.size() > 3) key[3] = 0x48454144;   // "HEAD"
    return key;
}

// STRATA_LMCACHE_TRACE: where this prompt stops matching what the store was given.  The writer stored a window at
// every chunk boundary, and a window's key is the hash of the prefix up to its end, so a hit at 256, 512, ... proves
// those tokens are identical to the writer's.  The first miss names the span that differs, which is what a "the other
// instance did not reuse it" report needs: the client's preamble changed there, and no cache can help past it.
void trace_prefix_match(LmcacheStore& store, const std::vector<int32_t>& tokens, int64_t want, int64_t chunk) {
    int64_t last_hit = 0;
    for (int64_t end = chunk; end <= std::min<int64_t>(want, 8192); end += chunk) {
        std::string blob, why;
        bool present = false;
        if (!store.get_object(tokens, end - chunk, end, blob, present, why)) {
            std::fprintf(stderr, "strata serve: shared cache: window probe end=%lld failed (%s)\n", (long long) end,
                         why.c_str());
            return;
        }
        if (!present) {
            std::fprintf(stderr,
                         "strata serve: shared cache: window probe end=%lld miss: this prompt and the store's agree up "
                         "to %lld tokens and differ in the %lld that follow\n",
                         (long long) end, (long long) last_hit, (long long) (end - last_hit));
            return;
        }
        last_hit = end;
    }
    if (last_hit > 0)
        std::fprintf(stderr,
                     "strata serve: shared cache: window probe: the first %lld tokens are identical (the divergence is "
                     "past them, or the store lost the objects)\n",
                     (long long) last_hit);
}

// The key stream of part `part` of a record.  `kind` is 0 for a K/V window and 1 for the head: both are told apart from
// a real prompt's stream (the opening tokens become a digest) and from each other, and no prompt can produce either.
std::vector<int32_t> part_key_tokens(const std::vector<int32_t>& tokens, int64_t start, int64_t end, int64_t chunk,
                                     int kind, int64_t part) {
    const size_t n = std::min<size_t>(size_t(std::max<int64_t>(end, 0)), tokens.size());
    std::vector<int32_t> key(size_t(std::max<int64_t>(chunk, 0)), 0);
    std::copy(tokens.begin(), tokens.begin() + (std::ptrdiff_t) std::min<size_t>(n, key.size()), key.begin());
    SessionHasher h(0x706172746b6579ull);   // "partkey"
    h.update(&start, sizeof start);
    h.update(&end, sizeof end);
    h.update(&part, sizeof part);
    h.update(&kind, sizeof kind);
    h.update(tokens.data(), n * sizeof(int32_t));
    const uint64_t d = h.digest();
    if (key.size() > 0) key[0] = int32_t(uint32_t(d));
    if (key.size() > 1) key[1] = int32_t(uint32_t(d >> 32));
    if (key.size() > 2) key[2] = int32_t(uint32_t(d * 0x9e3779b1u));
    if (key.size() > 3) key[3] = kind ? 0x48454144 : 0x50415254;   // "HEAD" / "PART"
    return key;
}

class RamSink : public SessionSink {
public:
    bool ok() const override { return true; }
    std::string error() const override { return std::string(); }
    SessionError kind() const override { return SessionError::none; }
    bool begin(uint64_t total) override {
        buf_.clear();
        buf_.reserve(size_t(total));
        return true;
    }
    uint8_t* span(size_t& room) override {
        room = kSessionBlock;
        const size_t at = buf_.size();
        buf_.resize(at + room);
        return reinterpret_cast<uint8_t*>(&buf_[at]);
    }
    bool commit(size_t n) override {
        buf_.resize(buf_.size() - (kSessionBlock - n));
        return true;
    }
    bool write(const void* p, size_t n) override {
        buf_.append(static_cast<const char*>(p), n);
        return true;
    }
    bool finish(bool) override { return true; }
    const std::string& bytes() const { return buf_; }

private:
    std::string buf_;
};

class RamSource : public SessionSource {
public:
    explicit RamSource(std::string bytes) : bytes_(std::move(bytes)) {
        // The last object of a record is padded to the object's size, so the bytes can be longer than the record.  The
        // record's own header says how long it is (the payload length sits at offset 32 of the header).
        if (bytes_.size() >= kSessionHeaderBytes) {
            uint64_t payload = 0;
            for (int i = 7; i >= 0; --i) payload = (payload << 8) | uint8_t(bytes_[32 + i]);
            const uint64_t total = kSessionHeaderBytes + payload + kSessionTrailerBytes;
            if (total <= bytes_.size()) bytes_.resize(size_t(total));
        }
    }
    bool ok() const override { return true; }
    std::string error() const override { return std::string(); }
    SessionError kind() const override { return SessionError::none; }
    bool begin(uint64_t& total) override {
        total = bytes_.size();
        return true;
    }
    bool read(void* p, size_t n) override {
        if (at_ + n > bytes_.size()) return false;
        std::memcpy(p, bytes_.data() + at_, n);
        at_ += n;
        return true;
    }

private:
    std::string bytes_;
    size_t at_ = 0;
};

struct Envelope {
    uint64_t stream = 0;            // the record's own bytes, before padding
    uint32_t parts = 1;             // how many objects it took
    int64_t start = 0, end = 0;     // the range this record covers
    int64_t tokens = 0;             // the conversation's length (the head's; 0 for a window) - what a reader compares
    std::vector<uint8_t> layout;    // per window: 0 = a plain object of its own, n = n parts (the head's own field)
};

std::string encode_envelope(const Envelope& e) {
    std::string out(kEnvelopeHeader, '\0');
    const uint32_t n = uint32_t(e.layout.size());
    std::memcpy(&out[0], &kRecordMagic, 4);
    std::memcpy(&out[4], &e.parts, 4);
    std::memcpy(&out[8], &e.stream, 8);
    std::memcpy(&out[16], &e.start, 8);
    std::memcpy(&out[24], &e.end, 8);
    std::memcpy(&out[32], &n, 4);
    std::memcpy(&out[36], &e.tokens, 8);
    out.append(reinterpret_cast<const char*>(e.layout.data()), e.layout.size());
    return out;
}

bool decode_envelope(const std::string& in, Envelope& e) {
    if (in.size() < kEnvelopeHeader) return false;
    uint32_t magic = 0, parts = 0, n = 0;
    std::memcpy(&magic, in.data(), 4);
    if (magic != kRecordMagic) return false;
    std::memcpy(&parts, in.data() + 4, 4);
    std::memcpy(&e.stream, in.data() + 8, 8);
    std::memcpy(&e.start, in.data() + 16, 8);
    std::memcpy(&e.end, in.data() + 24, 8);
    std::memcpy(&n, in.data() + 32, 4);
    std::memcpy(&e.tokens, in.data() + 36, 8);
    if (parts == 0 || in.size() < kEnvelopeHeader + n) return false;
    e.parts = parts;
    e.layout.assign(in.begin() + (std::ptrdiff_t) kEnvelopeHeader, in.begin() + (std::ptrdiff_t) (kEnvelopeHeader + n));
    return true;
}

// How many objects a record of `bytes` takes, its envelope (`envelope` bytes, which includes the head's layout table)
// included; -1 when the envelope alone does not fit an object.
int64_t parts_needed(size_t bytes, size_t object, size_t envelope) {
    if (object <= envelope) return -1;
    const size_t first = object - envelope;
    if (bytes <= first) return 1;
    return 1 + int64_t((bytes - first + object - 1) / object);
}

// What a reader has to know about this record: 0 = one plain object under its own key.
int layout_of(size_t bytes, size_t object) {
    if (bytes <= object) return 0;
    const int64_t n = parts_needed(bytes, object, kEnvelopeHeader);
    return n < 0 ? 0 : int(n > 255 ? 255 : n);
}

// Writes one record.  `kind` 0 = a K/V window (plain when it fits), 1 = the head (always enveloped); `parts` reports
// which form was used: 0 = the plain one, n = n objects.
bool put_body(LmcacheStore& store, const std::string& body, const std::vector<int32_t>& tokens, int64_t start,
              int64_t end, int64_t chunk, int kind, int64_t tokens_total, const std::vector<uint8_t>& layout,
              const char* salt, std::string& why, int64_t& parts) {
    const size_t object = store.object_bytes();
    if (kind == 1 && body.size() > object) {
        // The head's size is what a turn costs to publish, and it is dominated by the running state of the checkpoints
        // it carries; say it once so an operator can tie the number to STRATA_LMCACHE_HEAD_CHECKPOINTS.
        static std::atomic<bool> noted{false};
        if (!noted.exchange(true))
            std::fprintf(stderr, "strata serve: shared cache: the head is %.1f MiB (the live running state plus the "
                                 "checkpoints kept), in %lld object(s) of %zu bytes\n",
                         double(body.size()) / (1024.0 * 1024.0),
                         (long long) parts_needed(body.size(), object, kEnvelopeHeader + layout.size()), object);
    }
    if (kind == 0 && body.size() <= object) {
        parts = 0;
        return store.put_object(tokens, start, end, body.data(), body.size(), why, salt);
    }
    Envelope env;
    env.stream = body.size();
    env.start = start;
    env.end = end;
    env.tokens = tokens_total;
    env.layout = layout;
    const int64_t count = parts_needed(body.size(), object, kEnvelopeHeader + layout.size());
    if (count < 0) {
        why = "the store's object (" + std::to_string(object) + " bytes) cannot hold a record's header";
        return false;
    }
    if (count > 255) {
        why = "a record needs " + std::to_string(count) + " objects, more than this code writes";
        return false;
    }
    env.parts = uint32_t(count);
    const std::string head = encode_envelope(env);
    const size_t first = object - head.size();
    size_t at = 0;
    for (int64_t p = 0; p < count; ++p) {
        const size_t room = p == 0 ? first : object;
        const size_t take = std::min(room, body.size() - at);
        std::string piece;
        if (p == 0) piece = head;
        piece.append(body, at, take);
        const std::vector<int32_t> key = part_key_tokens(tokens, start, end, chunk, kind, p);
        if (!store.put_object(key, 0, chunk, piece.data(), piece.size(), why, nullptr)) return false;
        at += take;
    }
    parts = count;
    return true;
}

// Reads one record back.  `parts` as it was written (0 = the plain form); -1 asks the enveloped form without knowing how
// many objects it took.  `env` comes back filled for the enveloped form (its layout is the head's).
// Reads a record's first object.  A reader that only needs to know how long the record is stops here: the head is
// 112 MB on a large model and its first object is 5 MB, and the envelope carries the length the caller compares.
bool get_first(LmcacheStore& store, const std::vector<int32_t>& tokens, int64_t start, int64_t end, int64_t chunk,
               int kind, const char* salt, int64_t parts, bool& present, std::string& out, Envelope& env,
               std::string& why) {
    present = false;
    out.clear();
    env = Envelope{};
    if (parts == 0) {
        if (!store.get_object(tokens, start, end, out, present, why, salt)) return false;
        env.parts = 0;   // the plain form: one object, its own key
        return true;
    }
    const size_t object = store.object_bytes();
    std::string first;
    const std::vector<int32_t> key0 = part_key_tokens(tokens, start, end, chunk, kind, 0);
    if (!store.get_object(key0, 0, chunk, first, present, why, nullptr)) return false;
    if (!present) return true;
    if (!decode_envelope(first, env)) {
        why = "the record found there is not in the form this code writes";
        return false;
    }
    const size_t head = kEnvelopeHeader + env.layout.size();
    if (head > first.size()) {
        why = "the record's own header is longer than the object that holds it";
        return false;
    }
    const size_t first_room = object > head ? object - head : 0;
    out.assign(first, head, std::min(first_room, size_t(env.stream)));
    return true;
}

// Reads the rest of a record whose first object came back from get_first.
bool get_rest(LmcacheStore& store, const std::vector<int32_t>& tokens, int64_t start, int64_t end, int64_t chunk,
              int kind, const Envelope& env, std::string& out, std::string& why) {
    const size_t object = store.object_bytes();
    for (uint32_t p = 1; p < env.parts && out.size() < env.stream; ++p) {
        std::string piece;
        bool has = false;
        const std::vector<int32_t> key = part_key_tokens(tokens, start, end, chunk, kind, p);
        if (!store.get_object(key, 0, chunk, piece, has, why, nullptr)) return false;
        if (!has) {
            why = "the record is missing part " + std::to_string(p) + " of " + std::to_string(env.parts);
            return false;
        }
        const size_t take = std::min(object, size_t(env.stream) - out.size());
        if (piece.size() < take) {
            why = "the record's part " + std::to_string(p) + " is shorter than the object it was written to";
            return false;
        }
        out.append(piece, 0, take);
    }
    if (out.size() != env.stream) {
        why = "the record came back with " + std::to_string(out.size()) + " of " + std::to_string(env.stream) + " bytes";
        return false;
    }
    return true;
}

bool get_body(LmcacheStore& store, const std::vector<int32_t>& tokens, int64_t start, int64_t end, int64_t chunk,
              int kind, const char* salt, int64_t parts, bool& present, std::string& out, Envelope& env,
              std::string& why) {
    if (!get_first(store, tokens, start, end, chunk, kind, salt, parts, present, out, env, why)) return false;
    if (!present || env.parts <= 1) return true;
    return get_rest(store, tokens, start, end, chunk, kind, env, out, why);
}

// Serializes one record and hands it to the store; `parts` as put_body reports it.
bool put_record(LmcacheStore& store, const SavedConversation& image, const std::vector<SessionKvSource>* kv,
                const std::vector<int32_t>& tokens, int64_t start, int64_t end, int64_t chunk, int kind,
                int64_t tokens_total, const std::vector<uint8_t>& layout, const char* salt,
                const SessionFileIdentity& id, std::string& why, int64_t& parts) {
    RamSink sink;
    SessionStatus st;
    size_t bytes = 0;
    const bool wrote = kv ? session_stream_write(sink, image, *kv, id, bytes, why, &st)
                          : session_stream_write(sink, image, id, bytes, why, &st);
    if (!wrote) return false;
    return put_body(store, sink.bytes(), tokens, start, end, chunk, kind, tokens_total, layout, salt, why, parts);
}

// Serialises this record once and hands the bytes back: the publish needs both the size (the head carries the window
// layout) and the bytes themselves, and doing it twice was the largest cost of a publish that had no round trips to
// blame.
bool record_buffer(const SavedConversation& image, const std::vector<SessionKvSource>* kv, const SessionFileIdentity& id,
                   std::string& out, std::string& why) {
    RamSink sink;
    SessionStatus st;
    size_t payload = 0;
    const bool wrote = kv ? session_stream_write(sink, image, *kv, id, payload, why, &st)
                          : session_stream_write(sink, image, id, payload, why, &st);
    if (!wrote) return false;
    out = sink.bytes();
    return true;
}

// Reads one record back and parses it, or reports a miss.
bool get_record(LmcacheStore& store, const std::vector<int32_t>& tokens, int64_t start, int64_t end, int64_t chunk,
                int kind, const char* salt, int64_t parts, const SessionFileIdentity& id,
                const SessionReadLimits& limits, SavedConversation& out, bool& present, std::string& why,
                std::vector<uint8_t>* layout_out = nullptr) {
    std::string bytes;
    Envelope env;
    if (!get_body(store, tokens, start, end, chunk, kind, salt, parts, present, bytes, env, why)) return false;
    if (!present) return true;
    if (layout_out) *layout_out = env.layout;
    RamSource source(std::move(bytes));
    size_t read = 0;
    SessionStatus st;
    if (!session_stream_read(source, id, out, read, why, limits, &st)) return false;
    return true;
}

}  // namespace


LmcacheTier::LmcacheTier(LmcacheSettings settings, std::unique_ptr<LmcacheStore> store)
    : settings_(std::move(settings)), store_(std::move(store)) {
    stats_.enabled = enabled();
    // One line per probe (length + key).  A miss then compares directly with the writer's "head end=N key=a/b" line:
    // equal keys at the same length mean the prefix is the same and the object is what is missing; different keys mean
    // the prompt itself differs before that length, which no amount of caching can fix.
    const char* trace = std::getenv("STRATA_LMCACHE_TRACE");
    trace_keys_ = trace != nullptr && *trace != '\0' && std::string(trace) != "0";
}

LmcacheTier::~LmcacheTier() = default;

bool LmcacheTier::publish(const SavedConversation& image, const SessionFileIdentity& id,
                          const std::vector<int32_t>& tokens, std::string& why) {
    return publish_impl(image, nullptr, tokens, id, why);   // the K/V is in the image (a parked conversation)
}

bool LmcacheTier::publish(const SavedConversation& image, const std::vector<SessionKvSource>& kv,
                          const std::vector<int32_t>& tokens, const SessionFileIdentity& id, std::string& why) {
    return publish_impl(image, &kv, tokens, id, why);       // the K/V is pulled from its owners as it goes
}

bool LmcacheTier::publish_windows(const SavedConversation& image, const std::vector<SessionKvSource>& kv,
                                   const std::vector<int32_t>& tokens, int64_t start, int64_t end,
                                   const SessionFileIdentity& id, std::string& why) {
    if (!enabled()) return false;
    why.clear();
    if (int64_t(tokens.size()) < settings_.min_tokens) {
        ++stats_.rejected;
        why = "prefix of " + std::to_string(tokens.size()) + " tokens is below the cost gate (" +
              std::to_string(settings_.min_tokens) + ")";
        return false;
    }
    if (!store_->open(why)) {
        stats_.connected = false;
        ++stats_.failed;
        return false;
    }
    const int64_t chunk = store_->chunk_tokens();
    if (start < 0 || end > int64_t(tokens.size()) || start >= end || start % chunk != 0 || end % chunk != 0) {
        why = "[" + std::to_string(start) + ", " + std::to_string(end) + ") is not a whole number of " +
              std::to_string(chunk) + "-token windows";
        return false;
    }
    int64_t written = 0;
    for (int64_t i = start / chunk; i < end / chunk; ++i) {
        ChunkWindow window{i * chunk, chunk};
        SavedConversation piece;
        if (!chunk_extract_from(image, kv, window, piece, why)) {
            ++stats_.failed;
            stats_.connected = false;
            return false;
        }
        std::string body;
        if (!record_buffer(piece, nullptr, id, body, why)) {
            ++stats_.failed;
            stats_.connected = false;
            return false;
        }
        int64_t parts = 0;
        if (!put_body(*store_, body, tokens, window.first, window.first + chunk, chunk, 0, 0, {}, nullptr, why, parts)) {
            ++stats_.failed;
            stats_.connected = false;
            return false;
        }
        ++written;
    }
    // The store now holds everything up to `end`: the publish at the end of the turn then sends only what came after,
    // and a reader on another instance can start from these windows before the head exists (it resumes from the next
    // head, or recomputes - never from a wrong state).
    remember_published(tokens, end / chunk, chunk, {}, 0);
    ++stats_.published;
    stats_.published_bytes += int64_t(written) * int64_t(store_->object_bytes());
    stats_.connected = true;
    return true;
}

bool LmcacheTier::publish_impl(const SavedConversation& image, const std::vector<SessionKvSource>* kv,
                               const std::vector<int32_t>& tokens, const SessionFileIdentity& id, std::string& why) {
    why.clear();
    if (!enabled()) {
        why = "the shared cache is off";
        return false;
    }
    // the cost gate: below this a transfer costs more than the recompute it saves
    if (int64_t(tokens.size()) < settings_.min_tokens) {
        ++stats_.rejected;
        why = "prefix of " + std::to_string(tokens.size()) + " tokens is below the cost gate (" +
              std::to_string(settings_.min_tokens) + ")";
        return false;
    }
    if (!store_->open(why)) {
        ++stats_.failed;
        stats_.connected = false;
        return false;
    }
    const int64_t chunk = store_->chunk_tokens();
    const bool shaped = kv ? chunk_size_ok_from(*kv, chunk, tokens, why) : chunk_size_ok(image, chunk, tokens, why);
    if (!shaped) {
        ++stats_.failed;
        stats_.connected = false;
        return false;
    }
    const int64_t total = chunk_windows(tokens, chunk);
    const size_t object = store_->object_bytes();
    const int64_t already = published_windows(tokens, chunk);
    const auto t0 = std::chrono::steady_clock::now();
    // Where a publish spends its time, for STRATA_LMCACHE_TRACE: the shape pass extracts and serialises every window
    // once just to learn its size, and the send pass does both again - that is the first thing to measure before
    // anyone tunes a transfer that may not be the cost at all.
    auto phase_t = t0;
    int64_t head_ms = 0, send_ms = 0;
    auto mark = [&phase_t](int64_t& into) {
        const auto now = std::chrono::steady_clock::now();
        into = std::chrono::duration_cast<std::chrono::milliseconds>(now - phase_t).count();
        phase_t = now;
    };
    // 1. what each window looks like: 0 = one plain object under its own key (the store's dedup then shares it with any
    //    other conversation holding the same prefix), n = n objects.  A window only needs parts when
    //    STRATA_LMCACHE_BYTES_PER_TOKEN is set below the model's real K/V size, but the head always does (it carries
    //    every checkpoint's running state), so the table goes in the head and a reader never has to probe.
    std::vector<uint8_t> layout(size_t(total), 0);
    {
        const std::vector<uint8_t> known = published_layout(tokens, chunk);
        for (size_t i = 0; i < known.size() && i < layout.size(); ++i) layout[i] = known[i];
    }
    size_t widest = 0;   // the largest window this publish adds, for the one hint below
    int64_t written = 0;  // windows this publish sent: the ones the store did not hold yet
    // One pass: each window is cut out of the state and serialised once, then sent.  The layout (and the warning that
    // names the right STRATA_LMCACHE_BYTES_PER_TOKEN) comes out of the same bytes that go to the store, so a publish
    // with nothing to send costs nothing, and a publish of N windows costs N extracts instead of 2N.
    for (int64_t i = already; i < total; ++i) {
        ChunkWindow window{i * chunk, chunk};
        SavedConversation piece;
        const bool cut = kv ? chunk_extract_from(image, *kv, window, piece, why)
                            : chunk_extract(image, window, piece, why);
        if (!cut) {
            ++stats_.failed;
            stats_.connected = false;
            return false;
        }
        std::string body;
        if (!record_buffer(piece, nullptr, id, body, why)) {
            ++stats_.failed;
            stats_.connected = false;
            return false;
        }
        const size_t bytes = body.size();
        layout[size_t(i)] = uint8_t(layout_of(bytes, object));
        widest = std::max(widest, bytes);
        int64_t parts = 0;
        if (!put_body(*store_, body, tokens, window.first, window.first + chunk, chunk, 0, 0, {}, nullptr, why, parts)) {
            ++stats_.failed;
            stats_.connected = false;
            return false;
        }
        ++written;
    }
    // A window that had to be cut means the object is smaller than the model's K/V: it works (the parts are put back
    // together on read) but every window costs several round trips instead of one.  Say what the knob should be, once
    // per publish, so an operator can fix it with a restart instead of guessing.
    if (widest > object) {
        const int64_t need = (int64_t(widest) + chunk - 1) / chunk;
        std::fprintf(stderr,
                     "strata serve: shared cache: a %lld-token window is %zu bytes, more than the %zu-byte object, so it "
                     "is written in parts; STRATA_LMCACHE_BYTES_PER_TOKEN=%lld, and %lld would make it one object\n",
                     (long long) chunk, widest, object, (long long) settings_.bytes_per_token, (long long) need);
    }
    mark(send_ms);   // the one pass above: cut, serialise and send each new window
    // 2. the head: the running state at a checkpoint-aligned length.  A head is ~118 MB and a conversation grows a few
    //    hundred tokens a turn, so a head every turn fills the store within a long conversation's turns.  With
    //    STRATA_LMCACHE_HEAD_EVERY (default 16 K) a head is written when the conversation crosses a multiple of that,
    //    from the checkpoint the engine already keeps there: a reader between two heads resumes the newer one and
    //    recomputes at most one span, instead of the whole prompt.  0 keeps the old every-turn behaviour.
    int64_t head_written = head_end_of(tokens);
    const int64_t turn_end = total * chunk;
    int64_t head_end = turn_end;
    const ConversationCheckpoint* chosen = &image.live;
    int64_t newest_cp = 0;
    if (settings_.head_every > 0) {
        // The newest checkpoint at or below the turn's end.  Checkpoints sit where the engine's prompt cache puts them
        // (`prompt-cache-root` + k * `prompt-cache-every`, 2048 + 16384 by default), not on our own multiples, so the
        // head follows the checkpoint itself instead of an arithmetic boundary - an aligned span would pick the 2 K
        // checkpoint and reuse almost nothing.
        const ConversationCheckpoint* best = nullptr;
        for (const ConversationCheckpoint& c : image.checkpoints) {
            const int64_t pos = int64_t(c.ids.size());
            if (pos > turn_end) continue;
            if (best == nullptr || pos > int64_t(best->ids.size())) best = &c;
        }
        if (best != nullptr) newest_cp = (int64_t(best->ids.size()) / chunk) * chunk;
        if (best == nullptr) {
            // Nothing to place the head on: the parked conversation carries no checkpoints (the request itself used
            // several, so they were dropped on the way here).  Without this branch the store gets windows and no head,
            // and a reader has nothing to resume from - every other engine reports "no session for this prefix" while
            // the windows sit right there.  Fall back to the turn's end, exactly what the short-turn branch does.
            chosen = &image.live;
            head_end = turn_end;
        } else if (turn_end < settings_.head_every) {
            // Shorter than one span: the turn's own end is the only head there is, and the old behaviour.  A short
            // conversation has few turns (it crosses the span in tens of them), so the writes it costs are bounded;
            // the span rule is what keeps a 100 K conversation from writing 118 MB every turn.
            chosen = &image.live;
            head_end = turn_end;
        } else if (newest_cp >= chunk && (head_written == 0 || newest_cp - head_written >= settings_.head_every)) {
            chosen = best;
            head_end = newest_cp;
        } else {
            chosen = nullptr;   // that checkpoint is inside the span this conversation already carries
        }
    }
    if (chosen == nullptr) {
        // No checkpoint past the span this conversation already covers: this turn adds windows only.  The publish
        // after the engine takes the next checkpoint writes the head; until then a reader still gets the windows.
        std::fprintf(stderr,
                     "strata serve: shared cache: head skipped at turn=%lld (newest checkpoint %lld, head already at "
                     "%lld; every=%lld)\n",
                     (long long) turn_end, (long long) newest_cp, (long long) head_written,
                     (long long) settings_.head_every);
    } else if (head_written == head_end) {
        // This conversation already carries the head for this span: writing it again would send 118 MB for nothing.
        std::fprintf(stderr, "strata serve: shared cache: head kept at %lld (turn=%lld, already written)\n",
                     (long long) head_end, (long long) turn_end);
    } else {
        SavedConversation head;
        head.geometry = image.geometry;
        head.layer_lo = image.layer_lo;
        head.layer_hi = image.layer_hi;
        head.cvec = image.cvec;
        head.live = *chosen;                        // the checkpoint's running state, not the turn's end
        head.live.ids.resize(size_t(head_end));     // what this head covers, whole windows only
        for (auto it = head.live.imgs.begin(); it != head.live.imgs.end();)
            it = it->start >= head_end ? head.live.imgs.erase(it) : it + 1;
        // Optional branch points, for a reader that wants to fork rather than resume: the newest
        // `head_checkpoints` at or below this head's end.  Each costs ~118 MB, so 0 (the container's setting) keeps
        // none and the head is just the state at `head_end`.
        const int64_t keep = std::clamp<int64_t>(settings_.head_checkpoints, 0, 64);
        head.checkpoints.clear();
        if (keep > 0) {
            for (const ConversationCheckpoint& c : image.checkpoints) {
                if (&c == chosen) continue;
                if (int64_t(c.ids.size()) > head_end) continue;
                head.checkpoints.push_back(c);
            }
            if (int64_t(head.checkpoints.size()) > keep)
                head.checkpoints.erase(head.checkpoints.begin(),
                                       head.checkpoints.begin() + std::ptrdiff_t(head.checkpoints.size() - keep));
        }
        // The per-window layout travels in the head, and a reader checks its size against the windows this head covers:
        // a head at 16 K of a 30 K turn must carry 64 entries, not all 118.
        std::vector<uint8_t> head_layout(layout.begin(), layout.begin() + std::ptrdiff_t(head_end / chunk));
        std::vector<int32_t> hkey = head_key_tokens(tokens, head_end, chunk);
        int64_t parts = 0;
        if (!put_record(*store_, head, nullptr, hkey, 0, chunk, chunk, 1, head_end, head_layout, nullptr, id, why, parts)) {
            ++stats_.failed;
            stats_.connected = false;
            return false;
        }
        // The diagnostic both sides need: the length and the key the record was written under.  A reader's line
        // carries the same two fields, so equal keys point at the store or the timing, different ones at the prefix.
        std::fprintf(stderr, "strata serve: shared cache: head end=%lld key=%08x/%08x (turn=%lld every=%lld parts=%lld)\n",
                     (long long) head_end, (unsigned) hkey[0], (unsigned) hkey[1], (long long) turn_end,
                     (long long) settings_.head_every, (long long) parts);
        head_written = head_end;
    }
    mark(head_ms);
    if (trace_keys_)
        std::fprintf(stderr,
                     "strata serve: shared cache: publish timing: windows=%lld ms head=%lld ms, "
                     "%lld of %lld windows sent (%.1f ms/window)\n",
                     (long long) send_ms, (long long) head_ms, (long long) written, (long long) total,
                     written > 0 ? double(send_ms) / double(written) : 0.0);
    remember_published(tokens, total, chunk, layout, head_written);
    if (written > 0) {
        ++stats_.published;
        stats_.published_bytes += int64_t(written) * int64_t(store_->object_bytes());
    }
    stats_.connected = true;
    stats_.last_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

int64_t LmcacheTier::published_windows(const std::vector<int32_t>& tokens, int64_t chunk) const {
    for (auto it = published_.rbegin(); it != published_.rend(); ++it) {
        if (it->ids.size() > tokens.size() || !std::equal(it->ids.begin(), it->ids.end(), tokens.begin())) continue;
        return std::min(it->windows, int64_t(tokens.size()) / chunk);
    }
    return 0;
}

std::vector<uint8_t> LmcacheTier::published_layout(const std::vector<int32_t>& tokens, int64_t chunk) const {
    (void) chunk;
    for (auto it = published_.rbegin(); it != published_.rend(); ++it) {
        if (it->ids.size() > tokens.size() || !std::equal(it->ids.begin(), it->ids.end(), tokens.begin())) continue;
        return it->layout;
    }
    return {};
}

int64_t LmcacheTier::head_end_of(const std::vector<int32_t>& tokens) const {
    for (auto it = published_.rbegin(); it != published_.rend(); ++it) {
        if (it->ids.size() > tokens.size() || !std::equal(it->ids.begin(), it->ids.end(), tokens.begin())) continue;
        return it->head_end;
    }
    return 0;
}

void LmcacheTier::remember_published(const std::vector<int32_t>& tokens, int64_t windows, int64_t chunk,
                                     const std::vector<uint8_t>& layout, int64_t head_end) {
    const size_t held = std::min(tokens.size(), size_t(std::max<int64_t>(windows, 0) * chunk));
    for (auto it = published_.begin(); it != published_.end(); ++it) {
        // The same conversation, now as long or longer: the entry follows it rather than piling a second one up, so
        // one conversation keeps one entry no matter how many turns it takes.
        if (it->ids.size() <= held && std::equal(it->ids.begin(), it->ids.end(), tokens.begin())) {
            if (held > it->ids.size()) it->ids.assign(tokens.begin(), tokens.begin() + (std::ptrdiff_t) held);
            it->windows = std::max(it->windows, windows);
            if (layout.size() >= size_t(it->windows)) it->layout = layout;
            if (head_end > 0) it->head_end = head_end;
            return;
        }
    }
    Published entry;
    entry.ids.assign(tokens.begin(), tokens.begin() + (std::ptrdiff_t) held);
    entry.windows = windows;
    entry.head_end = head_end;
    entry.layout = layout;
    published_.push_back(std::move(entry));
    // One instance serves several conversations at once (an agent's main thread, its subagents, another person's chat),
    // and a conversation only grows: forgetting one after two others means its next turn re-sends every window it
    // already has - the whole state, on every turn, which is what the cutting up exists to avoid.  Eight is more than
    // the RAM tier's four parked slots, and each entry is only the tokens of the windows it covers (a 200 K-token
    // conversation: 800 KB).
    while (published_.size() > 8) published_.erase(published_.begin());
}

bool LmcacheTier::restore(const std::vector<int32_t>& tokens, const SessionFileIdentity& id, SavedConversation& out,
                          const SessionReadLimits& limits, std::string& why) {
    return restore_impl(tokens, id, 0, out, limits, why);   // no RAM prefix to beat
}

bool LmcacheTier::restore(const std::vector<int32_t>& tokens, const SessionFileIdentity& id, int64_t floor_tokens,
                          SavedConversation& out, const SessionReadLimits& limits, std::string& why) {
    return restore_impl(tokens, id, floor_tokens, out, limits, why);
}

bool LmcacheTier::restore_impl(const std::vector<int32_t>& tokens, const SessionFileIdentity& id, int64_t floor_tokens,
                               SavedConversation& out, const SessionReadLimits& limits, std::string& why) {
    why.clear();
    if (!enabled()) {
        why = "the shared cache is off";
        return false;
    }
    ++stats_.probes;
    // The same cost gate the publish side has.  Without it every request - including a two-line question whose prefix
    // is far below the gate - probes the store, and a store that does not answer costs the caller the whole lookup
    // timeout before the prefill can start.  Below the gate a transfer could never pay for the read it saves anyway.
    if (int64_t(tokens.size()) < settings_.min_tokens) {
        ++stats_.rejected;
        why = "prefix of " + std::to_string(tokens.size()) + " tokens is below the cost gate (" +
              std::to_string(settings_.min_tokens) + ")";
        return false;
    }
    if (!store_->open(why)) {
        ++stats_.failed;
        stats_.connected = false;
        return false;
    }
    const int64_t chunk = store_->chunk_tokens();
    const auto t0 = std::chrono::steady_clock::now();
    // 1. the head: the conversation's tokens, checkpoints and running state (see head_key_tokens).  Its length says how
    //    many windows follow, so one lookup decides both "is it there" and "how much of it" - after walking the lengths
    //    down, since the head of a shorter turn has another key.
    SavedConversation head;
    bool present = false;
    int64_t total = 0;
    std::vector<uint8_t> head_layout;   // per window: 0 = a plain object, n = n parts
    const int64_t want = (int64_t(tokens.size()) / chunk) * chunk;
    // Heads are written one per STRATA_LMCACHE_HEAD_EVERY tokens, so a prefix between two of them has to walk down to
    // the newer head: probe as far back as one span, plus a few windows for a turn's tail.  Each probe is one lookup.
    const int64_t span = settings_.head_every > 0
                             ? std::clamp<int64_t>(settings_.head_every / chunk + 8, 8, 512)
                             : 8;
    int64_t probed = 0, found_end = 0, first_end = 0, last_end = 0;
    std::vector<int32_t> first_key, last_key, found_key;
    for (int64_t end = want, tries = 0; end >= chunk && tries < span; end -= chunk, ++tries) {
        const std::vector<int32_t> hkey = head_key_tokens(tokens, end, chunk);
        if (probed == 0) { first_end = end; first_key = hkey; }
        last_end = end; last_key = hkey; ++probed;
        Envelope probe;
        std::string first;
        if (!get_first(*store_, hkey, 0, chunk, chunk, 1, nullptr, -1, present, first, probe, why)) {
            // A head written by an earlier build (another record format) is a miss, not a failure: it is recomputed,
            // re-published in the current form, and never reported as a broken store.
            if (why.find("not in the form this code writes") != std::string::npos) {
                present = false;
                continue;
            }
            ++stats_.failed;
            stats_.connected = false;
            return false;
        }
        if (trace_keys_)
            std::fprintf(stderr, "strata serve: shared cache: probe end=%lld key=%08x/%08x hit=%d\n",
                         (long long) end, (unsigned) hkey[0], (unsigned) hkey[1], present ? 1 : 0);
        if (!present) continue;
        // The length travels in the envelope, so a state no longer than what this request already holds is refused
        // after ONE object (5 MB at this geometry) instead of the whole head (112 MB): the RAM tier wins its turn
        // without paying for the store's state.  That is the difference between "RAM first" in name and in practice.
        if (probe.tokens > 0 && probe.tokens <= floor_tokens) {
            stats_.connected = true;
            // The store answered, and its envelope says how much of this prefix it holds.  The RAM tier is longer, so
            // the state is not needed - but those windows are in the store, and the publish at the end of this turn
            // must not send them again.  Recording it here is what makes the publish after a refused restore
            // incremental instead of the whole conversation.
            if (probe.tokens >= chunk)
                remember_published(tokens, probe.tokens / chunk, chunk, probe.layout, (probe.tokens / chunk) * chunk);
            why = "the store's state is not longer than the RAM tier's (" + std::to_string(probe.tokens) + " <= " +
                  std::to_string(floor_tokens) + " tokens; one object read)";
            return false;
        }
        head_layout = probe.layout;
        if (!get_rest(*store_, hkey, 0, chunk, chunk, 1, probe, first, why)) {
            ++stats_.failed;
            stats_.connected = false;
            return false;
        }
        RamSource source(std::move(first));
        size_t read = 0;
        SessionStatus st;
        if (!session_stream_read(source, id, head, read, why, limits, &st)) {
            ++stats_.failed;
            stats_.connected = false;
            return false;
        }
        total = end / chunk;
        found_end = end;
        found_key = hkey;
        break;
    }
    if (!present || total <= 0) {
        stats_.connected = true;   // the store answered: it simply does not have this prefix
        why = "no session for this prefix";
        // The same two fields a writer's line carries (length and key): equal keys point at the store or the timing,
        // different ones at the prefix (another system prompt, tokenizer or model build).  This is the line that says
        // "asked and missed" instead of "never asked".
        std::fprintf(stderr,
                     "strata serve: shared cache: no session for %lld tokens: %lld probes from %lld down to %lld "
                     "(first key=%08x/%08x, last key=%08x/%08x)\n",
                     (long long) tokens.size(), (long long) probed, (long long) first_end, (long long) last_end,
                     (unsigned) (first_key.size() > 1 ? first_key[0] : 0),
                     (unsigned) (first_key.size() > 1 ? first_key[1] : 0),
                     (unsigned) (last_key.size() > 1 ? last_key[0] : 0),
                     (unsigned) (last_key.size() > 1 ? last_key[1] : 0));
        if (trace_keys_) trace_prefix_match(*store_, tokens, want, chunk);
        return false;
    }
    std::fprintf(stderr, "strata serve: shared cache: head found at %lld for %lld tokens (key=%08x/%08x, probes=%lld)\n",
                 (long long) found_end, (long long) tokens.size(),
                 (unsigned) (found_key.size() > 1 ? found_key[0] : 0),
                 (unsigned) (found_key.size() > 1 ? found_key[1] : 0), (long long) probed);
    if (int64_t(head_layout.size()) != total) {
        stats_.connected = true;
        why = "the head does not describe the windows it covers";
        return false;
    }
    if (int64_t(head.live.ids.size()) != total * chunk) {
        stats_.connected = true;
        why = "the head does not cover the length it was found under";
        return false;
    }
    // The store's own key is the prompt's chunk hashes, and a head covers the whole conversation while its key covers
    // one chunk: two conversations that open with the same 256 tokens can therefore be handed each other's head.  The
    // head carries the tokens it belongs to, so this is where that is refused - a miss (recompute) and never another
    // conversation's state.
    if (!std::equal(head.live.ids.begin(), head.live.ids.end(), tokens.begin())) {
        stats_.connected = true;
        why = "the head belongs to another conversation with the same opening tokens";
        return false;
    }
    // Not longer than what the caller already holds in its own RAM tier: it could never be used, and a turn that the
    // RAM tier wins must not pay for the store's whole state.  The head alone was enough to know.
    if (total * chunk <= floor_tokens) {
        stats_.connected = true;
        // Same as above, on the path that loaded the head first: what it covers is in the store, even though this
        // request is served from the RAM tier.
        remember_published(tokens, total, chunk, head_layout, total * chunk);
        why = "the store's state is not longer than the RAM tier's (" + std::to_string(total * chunk) + " <= " +
              std::to_string(floor_tokens) + " tokens)";
        return false;
    }
    // 2. the first window: it gives the image its shape, and loses the head's running state onto it.
    SavedConversation first;
    if (!get_record(*store_, tokens, 0, chunk, chunk, 0, nullptr, head_layout[0], id, limits, first, present, why)) {
        ++stats_.failed;
        stats_.connected = false;
        return false;
    }
    if (!present) {
        stats_.connected = true;
        why = "the store is missing window 0 of " + std::to_string(total);
        return false;
    }
    SavedConversation image;
    if (!chunk_reserve(image, first, total * chunk, why)) {
        ++stats_.failed;
        stats_.connected = false;
        return false;
    }
    image.live = head.live;
    image.checkpoints = head.checkpoints;
    if (!chunk_merge(image, first, ChunkWindow{0, chunk}, why)) {
        ++stats_.failed;
        stats_.connected = false;
        return false;
    }
    // 3. every further window.  A chain that lost one is not a shorter session - it is an unusable one, because the
    //    head's running arrays belong to the whole conversation.
    for (int64_t i = 1; i < total; ++i) {
        SavedConversation piece;
        if (!get_record(*store_, tokens, i * chunk, (i + 1) * chunk, chunk, 0, nullptr, head_layout[size_t(i)], id,
                        limits, piece, present, why)) {
            ++stats_.failed;
            stats_.connected = false;
            return false;
        }
        if (!present) {
            stats_.connected = true;
            why = "the store is missing window " + std::to_string(i) + " of " + std::to_string(total);
            return false;
        }
        if (!chunk_merge(image, piece, ChunkWindow{i * chunk, chunk}, why)) {
            ++stats_.failed;
            stats_.connected = false;
            return false;
        }
    }
    out = std::move(image);
    // What is in the store is now known to be there, and the head that answered is the one at this length: a later
    // turn that lands in the same span must not write it again.
    remember_published(tokens, total, chunk, head_layout, int64_t(total) * chunk);
    ++stats_.hits;
    stats_.restored += 1;
    stats_.restored_bytes += int64_t(out.bytes());
    stats_.connected = true;
    stats_.last_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

}  // namespace strata::core
