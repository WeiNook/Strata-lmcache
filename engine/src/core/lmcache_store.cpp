#include "strata/core/lmcache_store.hpp"

#include "strata/core/lmcache_wire.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <mutex>
#include <thread>

namespace strata::core {
namespace {
// the wire layer's names, kept explicit so this file reads as "the store over the wire" and nothing else
using lmc::CacheKey;
using lmc::ContextSpec;
using lmc::Dealer;
using lmc::Op;
using lmc::Rpc;
using lmc::TensorView;
using lmc::decode_envelope;
using lmc::decode_envelope_view;
using lmc::encode_envelope;
using lmc::encode_envelope_head;
using lmc::scan_retrieve_reply;
using lmc::pack_tokens;
namespace msgpack = lmc::msgpack;

// lmcache's chunk size.  The server reports it (get_chunk_size), but the object shape has to be known before the first
// call, so it is fixed here and verified on open: a server with another chunk size is refused rather than silently
// addressed wrongly.
constexpr int64_t kChunkTokens = 256;
// Reserved on top of the caller's bytes-per-token: one object must hold one window's record *and* its headers
// (a header per layer and per buffer, plus the trailer), or a window would not fit in the object it is written to.
constexpr int64_t kObjectSlackBytesPerToken = 64;


// What a lookup's answer means.  In 0.5.7 the reply is the operation id echoed back (8), not a hit count: `lookup`
// only *submits* a prefetch job under the key's request_id, and the job's own answer comes from
// query_prefetch_status.  So this can say "the store answered", never "the object is here" - the check after a failed
// prepare_retrieve is what decides a miss.  Older/different builds may answer with counts, which is why the shapes are
// still understood.
bool lookup_hit(const msgpack::Value& v) {
    if (v.kind == msgpack::Value::Kind::array) {
        for (const auto& e : v.arr) {
            int64_t n = 0;
            if (e.as_int(n) && n > 0) return true;
        }
        return false;
    }
    if (v.kind == msgpack::Value::Kind::map) {
        if (const msgpack::Value* h = v.find("hit_chunks")) {
            int64_t n = 0;
            return h->as_int(n) && n > 0;
        }
        return false;
    }
    if (v.kind == msgpack::Value::Kind::boolean) return v.b;
    if (v.kind == msgpack::Value::Kind::integer) return v.i > 0;
    return false;
}

class ZmqStore : public LmcacheStore {
public:
    ZmqStore(std::string endpoint, std::string model_name, int64_t bytes_per_token, int64_t instance_id,
             bool use_pool)
        : endpoint_(std::move(endpoint)), model_(std::move(model_name)),
          per_token_(std::max<int64_t>(1, bytes_per_token) + kObjectSlackBytesPerToken),
          instance_(instance_id), use_pool_(use_pool), rpc_(dealer_) {
        if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr)
            std::fprintf(stderr, "strata lmcache: store %s, use_pool=%d\n", endpoint_.c_str(), use_pool ? 1 : 0);
    }

    ~ZmqStore() override { close(); }   // the keepalive thread holds a reference to this

    bool open(std::string& why) override {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        if (open_) return true;
        // A store that has just failed is not tried again on every call.  A wedged one (its ZMQ plane still accepts
        // connections, its dispatcher does not answer - LMCache 0.5.7 does this after an internal error) would
        // otherwise cost every request the handshake's whole budget, again and again, while the monitor's HTTP
        // /status keeps saying the store is healthy.  Thirty seconds notices a restart and recovers by itself.
        const auto now = std::chrono::steady_clock::now();
        if (now < next_try_) {
            why = "the store is not answering; it is tried again in " +
                  std::to_string(std::chrono::duration_cast<std::chrono::seconds>(next_try_ - now).count() + 1) + " s";
            return false;
        }
        if (opening_) return false;   // never re-enter the handshake from inside a call
        opening_ = true;
        struct Guard {
            bool& f;
            ~Guard() { f = false; }
        } guard{opening_};
        if (!dealer_.connect(endpoint_, why)) {
            error_ = why;
            next_try_ = now + std::chrono::seconds(30);
            return false;
        }
        // the server's chunk size must be the one the objects are shaped for.  An answer is required: a socket that
        // completes the ZMTP handshake and then says nothing is a store whose dispatcher is gone, and continuing to
        // register over it is what turned one dead store into half a minute per request.
        msgpack::Value reply;
        if (!rpc_.call(Op::get_chunk_size, {}, reply, why, kHandshakeMs))
            return lost("the store did not answer", why);
        {
            int64_t chunk = 0;
            // The store's chunk size is the unit of every object, key and round trip, and it is a server setting
            // (`lmcache server --chunk-size`): 256 by default, but a host that raised it means fewer, larger objects
            // and proportionally fewer round trips.  The client follows the server instead of refusing it, as long as
            // the answer is a sane power of two.  Changing it invalidates what is stored under the same namespace
            // (the keys carry the chunk hashes), so both ends must agree and the store must be flushed.
            if (reply.as_int(chunk) && chunk > 0) {
                if (chunk < 64 || chunk > 8192 || (chunk & (chunk - 1)) != 0) {
                    why = "the store's chunk size is " + std::to_string(chunk) +
                          ", which is not a power of two between 64 and 8192";
                    dealer_.close();
                    error_ = why;
                    return false;
                }
                chunk_ = chunk;
            }
        }
        // A fresh instance id per registration: the store keeps the shape a context was registered with and does not
        // replace it ("already registered; refreshing liveness"), so re-registering a id whose shape has changed leaves
        // every later commit failing on the server side, where the caller can only see a timeout.  The id is not part of
        // an object's key (that is the chunk hash, the model and the salt), so a new one loses nothing.
        ContextSpec spec;
        // The id every later call must carry.  A reconnect registers under a fresh id (the store keeps the shape a
        // context was registered with and does not replace it), and the calls that follow have to name THAT one: sending
        // the original id made every operation after a store restart fail with "non-GPU context not registered", which
        // the server answers with no reply at all - so the client could only time out (found on a restarted store).
        reg_id_ = instance_ + epoch_++;
        spec.instance_id = reg_id_;
        spec.model_name = model_;
        spec.block_size = chunk_;
        spec.num_layers = 1;
        spec.hidden_dim_size = per_token_;
        spec.num_physical_slots = chunk_;
        spec.chunk_size = chunk_;
        msgpack::Writer w = spec.encode();
        std::vector<std::string> args{std::string(w.bytes().begin(), w.bytes().end())};
        if (!rpc_.call(Op::register_context, args, reply, why, kHandshakeMs))
            return lost("the store did not answer", why);
        // The shared-memory pool (`shm://`): the store hands out its L1 segment, and an object is written straight
        // into the reserved slot instead of being carried inside the commit.  Only when asked for: a `tcp://` store is
        // typically on another host, where the segment cannot be mapped anyway.
        if (use_pool_) map_pool(reply);
        open_ = true;
        next_try_ = {};
        failures_ = 0;
        last_io_ = std::chrono::steady_clock::now();
        start_beat();
        error_.clear();
        return true;
    }

    void close() override {
        beat_stop_ = true;
        if (beat_.joinable() && beat_.get_id() != std::this_thread::get_id()) beat_.join();   // it may hold the lock
        std::lock_guard<std::recursive_mutex> lk(mu_);
        dealer_.close();
        if (pool_ != nullptr) {
            ::munmap(pool_, pool_bytes_);
            pool_ = nullptr;
            pool_bytes_ = 0;
        }
        open_ = false;
    }
    bool opened() const override { return open_; }
    size_t object_bytes() const override { return size_t(chunk_) * size_t(per_token_); }
    int64_t chunk_tokens() const override { return chunk_; }

    bool put_object(const std::vector<int32_t>& tokens, int64_t start, int64_t end, const void* data, size_t bytes,
                    std::string& why, const char* salt) override {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        Touch touch{last_io_};
        if (!open_ && !open(why)) return false;
        const size_t want = object_bytes();
        if (bytes > want) {
            why = "a record is " + std::to_string(bytes) + " bytes, more than the " + std::to_string(want) +
                  "-byte object: raise STRATA_LMCACHE_BYTES_PER_TOKEN by " +
                  std::to_string((bytes - want + size_t(chunk_) - 1) / size_t(chunk_)) + " or more";
            return false;
        }
        const CacheKey key = make_key(tokens, start, end, salt);

        // prepare_store takes a tuple of skipped (layer, ...) groups; nothing is skipped here
        msgpack::Writer skipped;
        skipped.array(0);
        msgpack::Writer inst;
        inst.integer(reg_id_ != 0 ? reg_id_ : instance_);
        msgpack::Writer k = key.encode();
        std::vector<std::string> args{
            std::string(k.bytes().begin(), k.bytes().end()),
            std::string(inst.bytes().begin(), inst.bytes().end()),
            std::string(skipped.bytes().begin(), skipped.bytes().end()),
        };
        msgpack::Value reply;
        if (!rpc_.call(Op::prepare_store, args, reply, why, 6000)) return lost("the store did not answer", why);

        // Shared memory (`shm://`): prepare_store reserved a slot in the store's L1 pool, so the bytes go there and the
        // commit carries nothing.  An empty slot list means the store already holds this chunk - a success, not a miss.
        if (pool_ != nullptr) {
            const msgpack::Value* ctx = reply.find("context");
            const msgpack::Value* slots = ctx != nullptr ? ctx->find("slots") : nullptr;
            if (slots == nullptr || slots->kind != msgpack::Value::Kind::array) {
                // A pooled store answers with a slot table; no table means this instance is registered inline, and an
                // inline write to a pooled store stores nothing and still says success.  Refusing is the honest answer.
                why = "the store is pooled but its reply carried no slot table (inline instance?)";
                return false;
            }
            {
                if (slots->arr.empty()) return true;   // the store already holds this chunk: not a failure
                const msgpack::Value& s0 = slots->arr.front();
                int64_t off = -1, len = 0;
                if (const msgpack::Value* po = s0.find("offset")) po->as_int(off);
                if (const msgpack::Value* pl = s0.find("length")) pl->as_int(len);
                if (off >= 0 && len > 0 && size_t(off) + size_t(len) <= pool_bytes_) {
                    // the slot is padded like an object: zero it first, since the pool keeps an earlier tenant's bytes
                    char* slot = static_cast<char*>(pool_) + off;
                    std::memset(slot, 0, std::min<size_t>(size_t(len), want));
                    std::memcpy(slot, data, std::min<size_t>(size_t(len), bytes));
                    // The slot already holds the bytes, so the commit carries an EMPTY payload: msgpack's zero-length
                    // binary (`c4 00`), which is what b"" decodes from on this transport.  A frame of no bytes at all is
                    // "Input data was truncated" on the server - the ZMQ codec decodes every payload with msgspec.
                    msgpack::Writer empty;
                    empty.binary("", 0);
                    const std::string_view key_view(reinterpret_cast<const char*>(k.bytes().data()), k.bytes().size());
                    const std::string_view inst_v(reinterpret_cast<const char*>(inst.bytes().data()), inst.bytes().size());
                    const std::string_view empty_v(reinterpret_cast<const char*>(empty.bytes().data()), empty.bytes().size());
                    const std::vector<std::string_view> cviews{key_view, inst_v, empty_v};
                    if (!rpc_.call_views(Op::commit_store, cviews, reply, why, 12000))
                        return lost("the store did not answer", why);
                    bool stored = false;
                    if (!reply.as_bool(stored) || !stored) {
                        why = "the store refused the object";
                        return false;
                    }
                    return true;
                }
            }
        }

        // The frame is one buffer: msgpack binary -> envelope head -> the record, and the record is copied into place
        // once.  (The commit's payload is a binary that *contains* the envelope, so the envelope's head is written
        // first, once per store - it is the same for every object of this shape - and the payload follows it.)
        if (env_head_.empty()) {
            msgpack::Writer head;
            size_t header_len = 0;
            encode_envelope_head(head, 1, chunk_, per_token_, want, &header_len);
            // header_len, not head.size(): the reserve zero-fills the payload's space, which is written below
            env_head_.assign(reinterpret_cast<const char*>(head.bytes().data()), header_len);
        }
        msgpack::Writer env;
        {
            uint8_t* dst = env.binary_reserve(env_head_.size() + want);
            std::memcpy(dst, env_head_.data(), env_head_.size());
            if (bytes) std::memcpy(dst + env_head_.size(), data, std::min<size_t>(bytes, want));
        }
        const std::string_view k_view(reinterpret_cast<const char*>(k.bytes().data()), k.bytes().size());
        const std::string_view inst_view(reinterpret_cast<const char*>(inst.bytes().data()), inst.bytes().size());
        const std::string_view env_view(reinterpret_cast<const char*>(env.bytes().data()), env.bytes().size());
        const std::vector<std::string_view> commit_args{k_view, inst_view, env_view};
        if (!rpc_.call_views(Op::commit_store, commit_args, reply, why, 8000))
            return lost("the store did not answer", why);
        bool stored = false;
        if (!reply.as_bool(stored) || !stored) {
            why = "the store refused the object";
            return false;
        }
        return true;
    }

    bool get_object(const std::vector<int32_t>& tokens, int64_t start, int64_t end, std::string& out, bool& present,
                    std::string& why, const char* salt) override {
        present = false;
        out.clear();
        std::lock_guard<std::recursive_mutex> lk(mu_);
        Touch touch{last_io_};
        if (!open_ && !open(why)) return false;
        const CacheKey key = make_key(tokens, start, end, salt);
        msgpack::Writer inst;
        inst.integer(reg_id_ != 0 ? reg_id_ : instance_);
        msgpack::Writer k = key.encode();

        // three steps, in this order: lookup takes the read lock (and starts a prefetch when the object is only in a
        // slower tier), prepare_retrieve hands the bytes over, commit_retrieve releases the lock.  Skipping the lookup
        // makes prepare_retrieve answer success=false forever - the store needs the lock before it will serve.
        msgpack::Writer tp;
        tp.integer(1);
        std::vector<std::string> lookup_args{
            std::string(k.bytes().begin(), k.bytes().end()),
            std::string(tp.bytes().begin(), tp.bytes().end()),
        };
        msgpack::Value hit;
        // A lookup is on the request's critical path: it runs before the prefill can start.  A store that accepts the
        // request but never answers must not cost more than a moment - the caller then treats it as a miss and
        // prefills.  Four seconds covers a busy store; thirty froze the first token of every request.
        // The lookup is a round trip of its own; what it adds is the prefetch of a record that lives in a slower tier
        // and the store's read lock.  `STRATA_LMCACHE_SKIP_LOOKUP=1` tries a read without it - measured, it is SLOWER
        // (13.1 vs 11.2 ms per 4.77 MB object against a 0.5.7 store), because the prepare then answers false first and
        // the retry path costs more than the lookup did.  Kept as a switch for another store version, not as a win.
        static const bool skip_lookup = std::getenv("STRATA_LMCACHE_SKIP_LOOKUP") != nullptr;
        if (!skip_lookup) {
            if (!rpc_.call(Op::lookup, lookup_args, hit, why, 4000)) return lost("the store did not answer", why);
            if (!lookup_hit(hit)) {
                present = false;   // a miss, not an error
                return true;
            }
        }

        std::vector<std::string> args{
            std::string(k.bytes().begin(), k.bytes().end()),
            std::string(inst.bytes().begin(), inst.bytes().end()),
        };
        msgpack::Value reply;
        std::string body;   // the last reply frame, moved - the record is decoded straight out of it
        msgpack::Value ignored;
        std::string release_why;
        std::string last_err;   // what the store said when it answered success=false (kept for the log below)
        bool success = false;
        bool absent = false;    // the prefetch job itself answered "no chunks": a miss, not a refusal
        // Four tries, a second and a half each: a prefetch from a slower tier lands in milliseconds, and a store that
        // will not serve the object is better treated as a miss than waited on (this runs before the prefill, holding
        // the connection's lock).
        const char* bin = nullptr;   // the record as a view into `body`, when the reply carried it
        size_t bin_len = 0;
        for (int attempt = 0; attempt < 8 && !success; ++attempt) {
            if (!rpc_.call(Op::prepare_retrieve, args, reply, why, 1500, &body))
                return lost("the store did not answer", why);
            // the reply is scanned where it lies: `success`, and the record as a view into those bytes
            bin = nullptr;
            bin_len = 0;
            std::string scan_why;
            if (!scan_retrieve_reply(body.data(), body.size(), success, &bin, &bin_len, scan_why)) {
                why = scan_why;
                success = false;
            }
            if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr)
                std::fprintf(stderr, "strata lmcache: attempt %d prepare_retrieve: %zu bytes success=%d bin=%zu\n",
                             attempt, body.size(), success ? 1 : 0, bin_len);
            if (!success) {
                // the failure's own words come from the reply, which was not parsed when the caller asked for the bytes
                if (reply.kind == msgpack::Value::Kind::nil && !body.empty()) {
                    msgpack::Value tree;
                    std::string tree_why;
                    if (msgpack::decode(reinterpret_cast<const uint8_t*>(body.data()), body.size(), tree, tree_why))
                        reply = tree;
                }
                if (const msgpack::Value* e = reply.find("error"); e && !e->s.empty()) last_err = e->s;
                else if (const msgpack::Value* m = reply.find("message"); m && !m->s.empty()) last_err = m->s;
                else if (!why.empty()) last_err = why;
                // `lookup` above only queued the prefetch; ask the job what it found.  Zero means the chunk was never
                // there (another instance's conversation, a deleted object after a restart, a cold store): that is a
                // miss and the caller should prefill, not retry a read that cannot work.  A count means the bytes do
                // exist and the prepare failed for another reason - a shape or key mismatch - which is worth retrying
                // and worth reporting if it persists.
                int64_t chunks = 0;
                const bool told = prefetch_chunks(key.request_id, chunks, why);
                // The prefetch is a job the lookup queued: a query that lands before it starts also answers no chunks.
                // One zero is not enough to call it a miss - the same key answers a count microseconds later.
                if (told && chunks <= 0) {
                    if (attempt >= 5) {
                        absent = true;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(30));
                    continue;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(told ? 50 : 30));
            }
        }
        // Shared memory (`shm://`): the reply names the slot the object already occupies, so the bytes are read from
        // the mapped pool instead of from `data`.  Same envelope either way - the decode below does not care.
        // where the record is: the reply's bytes (`data`, a view), or the slot in the mapped pool (`shm://`).  In the
        // pool case the reply carries no payload at all, so parsing it is cheap and the slot table is read from it.
        const char* record = bin;
        size_t record_len = bin_len;
        bool record_in_pool = false;   // a slot holds the object's bytes themselves, not an envelope around them
        if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr)
            std::fprintf(stderr, "strata lmcache: after loop success=%d record=%p pool=%p bytes=%zu\n", success ? 1 : 0,
                         (const void*)record, pool_, pool_bytes_);
        // `record_len == 0`, not `record == nullptr`: the scanner points `bin` at a zero-length binary too, and a
        // pointer-only test skipped the pool lookup every time (the store's answer is success, data=bin(0), slots in
        // `context` - and the object was never read back).
        if (success && record_len == 0 && pool_ != nullptr) {
            msgpack::Value tree;
            std::string tree_why;
            if (msgpack::decode(reinterpret_cast<const uint8_t*>(body.data()), body.size(), tree, tree_why)) reply = tree;
            const msgpack::Value* ctx = reply.find("context");
            const msgpack::Value* slots = ctx != nullptr ? ctx->find("slots") : nullptr;
            if (slots != nullptr && slots->kind == msgpack::Value::Kind::array && !slots->arr.empty()) {
                const msgpack::Value& s0 = slots->arr.front();
                int64_t off = -1, len = 0;
                if (const msgpack::Value* po = s0.find("offset")) po->as_int(off);
                if (const msgpack::Value* pl = s0.find("length")) pl->as_int(len);
                if (off >= 0 && len > 0 && size_t(off) + size_t(len) <= pool_bytes_) {
                    record = static_cast<const char*>(pool_) + off;
                    record_len = size_t(len);
                    record_in_pool = true;
                } else if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr) {
                    std::fprintf(stderr, "strata lmcache: slot off=%lld len=%lld pool=%zu\n", (long long)off,
                                 (long long)len, pool_bytes_);
                }
            }
        }
        const bool will_decode = success && record != nullptr && record_len > 0;
        if (!will_decode && std::getenv("STRATA_LMCACHE_DUMP") != nullptr) {
            // what a store that serves the bytes from its pool answers with, when this client could not use it
            std::fprintf(stderr, "strata lmcache: retrieve reply, %zu bytes, success=%d, no record found:\n", body.size(),
                         success ? 1 : 0);
            for (size_t i = 0; i < body.size() && i < 400; ++i) {
                std::fprintf(stderr, "%02x%s", uint8_t(body[i]), (i % 32 == 31) ? "\n" : " ");
            }
            std::fprintf(stderr, "\n");
        }
        if (success && record != nullptr && record_len > 0) {
            {
                // a pool slot is the object itself (what we wrote into it); an inline reply wraps it in an envelope
                const bool decoded = record_in_pool ? (out.assign(record, record_len), true)
                                                    : decode_envelope_view(record, record_len, out, why);
                // (a release, not part of the answer: bounded, and never allowed to fail the read)
                rpc_.call(Op::commit_retrieve, args, ignored, release_why, 1500);
                if (!decoded) return false;
                present = !out.empty();
                if (present && out.size() != object_bytes()) {
                    why = "the store returned " + std::to_string(out.size()) + " bytes for a " +
                          std::to_string(object_bytes()) + "-byte object";
                    present = false;
                    out.clear();
                    return false;
                }
                return true;
            }
        }
        rpc_.call(Op::commit_retrieve, args, ignored, release_why, 1500);   // releases the read lock; not waited on
        if (absent) {
            present = false;   // the job found nothing to prefetch: the same answer as an empty store
            why.clear();
            return true;
        }
        if (!success) {
            // The directory said the object is there and four prepares could not get it.  Keep what the store said:
            // "success=false" alone cannot tell an eviction from a key/shape mismatch.
            why = "the store has the object but would not serve it";
            if (!last_err.empty()) why += " (" + last_err + ")";
            return false;
        }
        present = false;
        return true;
    }

private:
    // A store that stops answering must not hold the caller - or the request queued behind this connection's lock - for
    // the whole timeout.  Dropping the socket is the only way back: the next call registers again on a fresh one, and a
    // connection the store has wedged cannot poison the process.  A 1.5 MB object crosses a local socket in about a
    // millisecond, so these budgets are generous by three orders of magnitude.
    bool lost(const char* what, std::string& why) {
        dealer_.close();
        open_ = false;
        // The first failure after a good connection is almost always a store that was restarted, which is back within
        // seconds: retry on the very next call.  Only a store that keeps failing earns a pause, and a short one, so a
        // restart is recovered by the next request instead of half a minute of it.
        ++failures_;
        const int wait = failures_ >= 2 ? 10 : 0;
        next_try_ = std::chrono::steady_clock::now() + std::chrono::seconds(wait);
        if (why.empty()) why = what;
        why += wait > 0 ? " (the connection was dropped; the store is tried again in " + std::to_string(wait) + " s)"
                        : " (the connection was dropped; the next call reconnects)";
        error_ = why;
        return false;
    }

    // What the prefetch job a lookup submitted has found.  `true` + `chunks` when the store answered with a count
    // (0 = nothing for this prefix), `false` while it is still running or when the answer cannot be read.
    bool prefetch_chunks(const std::string& request_id, int64_t& chunks, std::string& why) {
        msgpack::Writer w;
        w.str(request_id);
        std::vector<std::string> args{std::string(w.bytes().begin(), w.bytes().end())};
        msgpack::Value reply;
        const bool asked = rpc_.call(Op::query_prefetch_status, args, reply, why, 1000);
        chunks = 0;
        if (!asked) return false;
        return reply.as_int(chunks);
    }

    CacheKey make_key(const std::vector<int32_t>& tokens, int64_t start, int64_t end, const char* salt = "") const {
        CacheKey key;
        key.model_name = model_;
        key.cache_salt = salt ? salt : "";
        key.start = start;
        key.end = end;
        // LMCache keeps one session per request_id, and the session carries the state of a transfer in flight (the
        // store's prefetch bookkeeping).  One constant id for every transfer of every engine made those sessions
        // collide: a read that followed another engine's write came back "the store has the object but would not
        // serve it".  The id is not part of the cache identity, so a fresh one per transfer costs nothing.
        key.request_id = "strata-" + std::to_string(instance_) + "-" + std::to_string(next_request_++);
        key.num_kv_readers = 1;
        // lmcache hashes the whole prefix up to `end` and selects [start, end) from it: the token bytes are the prefix,
        // not just this chunk (IPCCacheServerKey.from_token_ids does the same)
        const size_t up_to = size_t(std::min<int64_t>(end, int64_t(tokens.size())));
        key.token_bytes = pack_tokens(tokens.data(), up_to);
        return key;
    }

    // `non_cuda_context_meta`'s shm_name/pool_size: the store's L1 pool as a segment this process can map.
    void map_pool(const msgpack::Value& register_reply) {
        if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr) {
            // what a 0.5.7 store actually answers at registration: the field names that map the pool are read off this
            msgpack::Writer echo;
            std::fprintf(stderr, "strata lmcache: register reply:");
            for (const char* k : {"shm_name", "pool_size", "null_block_id", "chunk_size"}) {
                const msgpack::Value* v = register_reply.find(k);
                std::fprintf(stderr, " %s=%s", k, v == nullptr ? "(absent)" : (v->kind == msgpack::Value::Kind::str ? v->s.c_str() : "(other)"));
            }
            std::fprintf(stderr, "\n");
        }
        const msgpack::Value* name = register_reply.find("shm_name");
        const msgpack::Value* size = register_reply.find("pool_size");
        int64_t pool = 0;
        if (name == nullptr || name->s.empty() || size == nullptr || !size->as_int(pool) || pool <= 0) return;
        const int fd = ::shm_open(("/" + name->s).c_str(), O_RDWR, 0);
        if (fd < 0) {
            if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr)
                std::fprintf(stderr, "strata lmcache: shm_open /%s failed: %s (pool_size=%lld)\n", name->s.c_str(),
                             std::strerror(errno), static_cast<long long>(pool));
            return;   // no segment: the inline path stays
        }
        if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr)
            std::fprintf(stderr, "strata lmcache: shm_open /%s ok, pool_size=%lld\n", name->s.c_str(),
                         static_cast<long long>(pool));
        void* p = ::mmap(nullptr, size_t(pool), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) {
            if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr)
                std::fprintf(stderr, "strata lmcache: mmap %lld failed: %s\n", (long long)pool, std::strerror(errno));
            return;
        }
        if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr)
            std::fprintf(stderr, "strata lmcache: mmap ok at %p, %zu bytes\n", p, size_t(pool));
        if (pool_ != nullptr) ::munmap(pool_, pool_bytes_);
        pool_ = p;
        pool_bytes_ = size_t(pool);
    }

    std::string env_head_;      // the envelope's header for this object shape, built once
    void* pool_ = nullptr;      // the store's L1 pool, when `shm://` asked for it
    size_t pool_bytes_ = 0;
    bool use_pool_ = false;
    std::string endpoint_, model_;
    int64_t per_token_;
    int64_t chunk_ = kChunkTokens;   // the store's --chunk-size, learned from get_chunk_size (see open())
    int64_t instance_;
    int64_t reg_id_ = 0;          // the id the store knows this process by, after open() (see there)
    mutable int64_t epoch_ = 0;   // bumped per registration (see open)
    mutable uint64_t next_request_ = 1;   // make_key's transfer id: one per put/get, never reused
    std::chrono::steady_clock::time_point next_try_{};   // after a failure: when the store is worth another try
    Dealer dealer_;
    Rpc rpc_;
    // One socket, three users: the serve loop's reads, the writer thread's publishes, and the keepalive below.  The
    // wire layer is not thread safe, so every one of them holds this; it is recursive because a caller reaches open()
    // with it held.
    std::recursive_mutex mu_;
    std::chrono::steady_clock::time_point last_io_{};    // the last time this store answered anything
    std::thread beat_;
    std::atomic<bool> beat_stop_{true};
    int failures_ = 0;                                   // consecutive failed handshakes, for the retry schedule
    std::atomic<bool> open_{false};
    bool opening_ = false;
    std::string error_;

    // The store reaps a worker that has been silent (--worker-reap-timeout-seconds) and, for a store on another host,
    // a middlebox may drop an idle connection long before that: either way the next request pays a timeout it did not
    // need to.  A ping every kIdlePingS of silence keeps the registration and the connection alive, and is what makes
    // a store restart recoverable without restarting the engines.
    static constexpr int64_t kIdlePingS = 20;
    // A store that is starting up answers late (the L1 pool of a 144 GB deployment is committed at start), and a
    // handshake budget of 1.5 s turned every start into "not answering" and a 30 s silence after it.
    static constexpr int64_t kHandshakeMs = 8000;

    // Marks activity for the keepalive, on every path out of a call.
    struct Touch {
        std::chrono::steady_clock::time_point& t;
        ~Touch() { t = std::chrono::steady_clock::now(); }
    };

    void start_beat() {
        if (beat_.joinable()) return;
        beat_stop_ = false;
        beat_ = std::thread([this] {
            while (!beat_stop_) {
                for (int i = 0; i < 100 && !beat_stop_; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(200));
                if (beat_stop_) break;
                std::lock_guard<std::recursive_mutex> lk(mu_);
                if (!open_) continue;
                if (std::chrono::steady_clock::now() - last_io_ < std::chrono::seconds(kIdlePingS)) continue;
                msgpack::Value reply;
                std::string why;
                last_io_ = std::chrono::steady_clock::now();
                if (!rpc_.call(Op::ping, {}, reply, why, 3000)) {
                    lost("the store stopped answering a keepalive", why);
                }
            }
        });
    }
};

}  // namespace

std::unique_ptr<LmcacheStore> lmcache_zmq_store(std::string endpoint, std::string model_name, int64_t bytes_per_token,
                                               int64_t instance_id) {
    return std::make_unique<ZmqStore>(std::move(endpoint), std::move(model_name), bytes_per_token, instance_id, false);
}

std::unique_ptr<LmcacheStore> lmcache_store_from_url(const std::string& url, const std::string& model_name,
                                                    int64_t bytes_per_token, int64_t instance_id) {
    // `shm://host:port`: same store, same protocol, but the objects are written into its shared-memory pool (the host
    // is still needed - register, prepare and commit are RPCs).  `tcp://host:port`: the bytes travel inside the commit,
    // which is what a store on another machine can be given.
    static const std::string kShm = "shm://";
    if (url.rfind(kShm, 0) == 0)
        return std::make_unique<ZmqStore>(url.substr(kShm.size()), model_name, bytes_per_token, instance_id, true);
    // `grpc://host:port`: a 0.5.9 store's raw data plane (lmcache_grpc.cpp).  Its own client, not this one: the ZMQ
    // frames these two share are gone from 0.5.9.
    static const std::string kGrpc = "grpc://";
    if (url.rfind(kGrpc, 0) == 0)
        return lmcache_grpc_store(url, model_name, bytes_per_token, instance_id);
    static const std::string kTcp = "tcp://";
    const std::string endpoint = url.rfind(kTcp, 0) == 0 ? url.substr(kTcp.size()) : url;
    return std::make_unique<ZmqStore>(endpoint, model_name, bytes_per_token, instance_id, false);
}

}  // namespace strata::core
