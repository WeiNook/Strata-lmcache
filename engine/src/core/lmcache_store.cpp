#include "strata/core/lmcache_store.hpp"

#include "strata/core/lmcache_wire.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <thread>

#include <unistd.h>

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
using lmc::encode_envelope;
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
    ZmqStore(std::string endpoint, std::string model_name, int64_t bytes_per_token, int64_t instance_id)
        : endpoint_(std::move(endpoint)), model_(std::move(model_name)),
          per_token_(std::max<int64_t>(1, bytes_per_token) + kObjectSlackBytesPerToken),
          instance_(instance_id), rpc_(dealer_) {}

    bool open(std::string& why) override {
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
        if (!rpc_.call(Op::get_chunk_size, {}, reply, why, 1500)) return lost("the store did not answer", why);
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
        spec.instance_id = instance_ + epoch_++;
        spec.model_name = model_;
        spec.block_size = chunk_;
        spec.num_layers = 1;
        spec.hidden_dim_size = per_token_;
        spec.num_physical_slots = chunk_;
        msgpack::Writer w = spec.encode();
        std::vector<std::string> args{std::string(w.bytes().begin(), w.bytes().end())};
        if (!rpc_.call(Op::register_context, args, reply, why, 1500)) return lost("the store did not answer", why);
        open_ = true;
        next_try_ = {};
        error_.clear();
        return true;
    }

    void close() override {
        dealer_.close();
        open_ = false;
    }
    bool opened() const override { return open_; }
    size_t object_bytes() const override { return size_t(chunk_) * size_t(per_token_); }
    int64_t chunk_tokens() const override { return chunk_; }

    bool put_object(const std::vector<int32_t>& tokens, int64_t start, int64_t end, const void* data, size_t bytes,
                    std::string& why, const char* salt) override {
        if (!open_ && !open(why)) return false;
        const size_t want = object_bytes();
        if (bytes > want) {
            why = "a record is " + std::to_string(bytes) + " bytes, more than the " + std::to_string(want) +
                  "-byte object: raise STRATA_LMCACHE_BYTES_PER_TOKEN by " +
                  std::to_string((bytes - want + size_t(chunk_) - 1) / size_t(chunk_)) + " or more";
            return false;
        }
        // a record shorter than the object is padded: the store holds one shape, whatever the record's own length
        std::vector<uint8_t> padded;
        if (bytes < want) {
            padded.assign(want, 0);
            if (bytes) std::memcpy(padded.data(), data, bytes);
            data = padded.data();
        }
        const CacheKey key = make_key(tokens, start, end, salt);

        // prepare_store takes a tuple of skipped (layer, ...) groups; nothing is skipped here
        msgpack::Writer skipped;
        skipped.array(0);
        msgpack::Writer inst;
        inst.integer(instance_);
        msgpack::Writer k = key.encode();
        std::vector<std::string> args{
            std::string(k.bytes().begin(), k.bytes().end()),
            std::string(inst.bytes().begin(), inst.bytes().end()),
            std::string(skipped.bytes().begin(), skipped.bytes().end()),
        };
        msgpack::Value reply;
        if (!rpc_.call(Op::prepare_store, args, reply, why, 6000)) return lost("the store did not answer", why);

        // the object itself: one tile shaped exactly as the context that was registered
        msgpack::Writer env;
        const TensorView tile{data, want};
        encode_envelope(env, &tile, 1, 1, chunk_, per_token_);
        msgpack::Writer data_wire;
        data_wire.binary(env.bytes().data(), env.bytes().size());
        std::vector<std::string> commit_args{
            std::string(k.bytes().begin(), k.bytes().end()),
            std::string(inst.bytes().begin(), inst.bytes().end()),
            std::string(data_wire.bytes().begin(), data_wire.bytes().end()),
        };
        if (!rpc_.call(Op::commit_store, commit_args, reply, why, 8000)) return lost("the store did not answer", why);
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
        if (!open_ && !open(why)) return false;
        const CacheKey key = make_key(tokens, start, end, salt);
        msgpack::Writer inst;
        inst.integer(instance_);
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
        if (!rpc_.call(Op::lookup, lookup_args, hit, why, 4000)) return lost("the store did not answer", why);
        if (!lookup_hit(hit)) {
            present = false;   // a miss, not an error
            return true;
        }

        std::vector<std::string> args{
            std::string(k.bytes().begin(), k.bytes().end()),
            std::string(inst.bytes().begin(), inst.bytes().end()),
        };
        msgpack::Value reply;
        msgpack::Value ignored;
        std::string release_why;
        std::string last_err;   // what the store said when it answered success=false (kept for the log below)
        bool success = false;
        bool absent = false;    // the prefetch job itself answered "no chunks": a miss, not a refusal
        // Four tries, a second and a half each: a prefetch from a slower tier lands in milliseconds, and a store that
        // will not serve the object is better treated as a miss than waited on (this runs before the prefill, holding
        // the connection's lock).
        for (int attempt = 0; attempt < 4 && !success; ++attempt) {
            if (!rpc_.call(Op::prepare_retrieve, args, reply, why, 1500)) return lost("the store did not answer", why);
            const msgpack::Value* ok = reply.find("success");
            success = ok && ok->b;
            if (!success) {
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
                if (told && chunks <= 0) {
                    absent = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(told ? 50 : 20));
            }
        }
        if (success) {
            const msgpack::Value* data = reply.find("data");
            if (data && !data->s.empty()) {
                const bool decoded = decode_envelope(data->s, out, why);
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
        next_try_ = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        if (why.empty()) why = what;
        why += " (the connection was dropped; the store is tried again in 30 s)";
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

    std::string endpoint_, model_;
    int64_t per_token_;
    int64_t chunk_ = kChunkTokens;   // the store's --chunk-size, learned from get_chunk_size (see open())
    int64_t instance_;
    mutable int64_t epoch_ = 0;   // bumped per registration (see open)
    mutable uint64_t next_request_ = 1;   // make_key's transfer id: one per put/get, never reused
    std::chrono::steady_clock::time_point next_try_{};   // after a failure: when the store is worth another try
    Dealer dealer_;
    Rpc rpc_;
    bool open_ = false, opening_ = false;
    std::string error_;
};

}  // namespace

std::unique_ptr<LmcacheStore> lmcache_zmq_store(std::string endpoint, std::string model_name, int64_t bytes_per_token,
                                               int64_t instance_id) {
    return std::make_unique<ZmqStore>(std::move(endpoint), std::move(model_name), bytes_per_token, instance_id);
}

// ---------------------------------------------------------------------------------------------------------------------
// The same interface over a directory on a shared memory filesystem (`shm:///dev/shm/strata-kv`).
//
// Same host only, and deliberately dumb: an object is one file named by a hash of (model, salt, token range), written
// with a rename so a reader never sees half an object.  There is no index, no eviction and no lock - the filesystem
// is the store, and the tmpfs size is the cap.  What it buys is the speed: no msgpack, no Python process, no ZMQ round
// trip, so a window moves at memory speed instead of the ~300 MB/s a single-process Python store sustains.
//
// It is a cache: a file that is gone is a miss, never an error, and two engines on one host share the directory by
// mounting it (docker: `--ipc=container:<id>`, or a tmpfs directory bind-mounted into both).
class ShmStore : public LmcacheStore {
public:
    ShmStore(std::string dir, std::string model_name, int64_t bytes_per_token, int64_t chunk)
        : dir_(std::move(dir)), model_(std::move(model_name)),
          per_token_(std::max<int64_t>(1, bytes_per_token)), chunk_(chunk > 0 ? chunk : 1024) {}

    bool open(std::string& why) override {
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        if (ec) {
            why = "cannot create " + dir_ + ": " + ec.message();
            return false;
        }
        ok_ = true;
        return true;
    }
    void close() override { ok_ = false; }
    bool opened() const override { return ok_; }
    size_t object_bytes() const override { return size_t(chunk_) * size_t(per_token_); }
    int64_t chunk_tokens() const override { return chunk_; }

    bool put_object(const std::vector<int32_t>& tokens, int64_t start, int64_t end, const void* data, size_t bytes,
                    std::string& why, const char* salt) override {
        if (!opened() && !open(why)) return false;
        const std::string path = path_for(tokens, start, end, salt);
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
        if (ec) {
            why = "cannot create " + std::filesystem::path(path).parent_path().string() + ": " + ec.message();
            return false;
        }
        const std::string tmp = path + ".tmp" + std::to_string(::getpid());
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) {
            why = "cannot write " + tmp + ": " + std::strerror(errno);
            return false;
        }
        const size_t wrote = std::fwrite(data, 1, bytes, f);
        std::fclose(f);
        if (wrote != bytes) {
            std::remove(tmp.c_str());
            why = "short write to " + tmp;
            return false;
        }
        if (std::rename(tmp.c_str(), path.c_str()) != 0) {
            const std::string err = std::strerror(errno);
            std::remove(tmp.c_str());
            why = "cannot rename into " + path + ": " + err;
            return false;
        }
        return true;
    }

    bool get_object(const std::vector<int32_t>& tokens, int64_t start, int64_t end, std::string& out, bool& present,
                    std::string& why, const char* salt) override {
        present = false;
        if (!opened() && !open(why)) return false;
        const std::string path = path_for(tokens, start, end, salt);
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            present = false;   // not there is a miss, not a failure
            return true;
        }
        const size_t want = object_bytes();
        out.assign(want, '\0');
        const size_t got = std::fread(&out[0], 1, want, f);
        std::fclose(f);
        out.resize(got);
        present = got > 0;
        if (!present) why = "empty object file " + path;
        return true;
    }

private:
    static uint64_t mix(uint64_t h, const void* data, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h ^= p[i];
            h *= 1099511628211ull;
        }
        return h;
    }

    // One filename per object: model, salt, the token range and the tokens themselves, hashed twice so a collision
    // would need two different 64-bit hashes to agree.
    std::string path_for(const std::vector<int32_t>& tokens, int64_t start, int64_t end, const char* salt) const {
        uint64_t h1 = 1469598103934665603ull, h2 = 1099511628211ull;
        for (const char* p = model_.c_str(); *p; ++p) { h1 = mix(h1, p, 1); h2 = mix(h2, p, 1); }
        for (const char* p = salt ? salt : ""; *p; ++p) { h1 = mix(h1, p, 1); h2 = mix(h2, p, 1); }
        h1 = mix(h1, &start, sizeof start); h1 = mix(h1, &end, sizeof end);
        h2 = mix(h2, &end, sizeof end); h2 = mix(h2, &start, sizeof start);
        const size_t n = size_t(std::max<int64_t>(0, end - start));
        if (start >= 0 && size_t(start) + n <= tokens.size()) {
            h1 = mix(h1, tokens.data() + start, n * sizeof(int32_t));
            h2 = mix(h2, tokens.data() + start, n * sizeof(int32_t));
        }
        char name[64];
        std::snprintf(name, sizeof name, "%016llx-%016llx.bin", (unsigned long long) h1, (unsigned long long) h2);
        char shard[3];
        std::snprintf(shard, sizeof shard, "%02x", unsigned((h1 >> 56) & 0xff));
        return dir_ + "/" + shard + "/" + name;
    }

    std::string dir_;
    std::string model_;
    int64_t per_token_;
    int64_t chunk_;
    bool ok_ = false;
};

std::unique_ptr<LmcacheStore> lmcache_shm_store(std::string dir, std::string model_name, int64_t bytes_per_token,
                                               int64_t chunk_tokens) {
    return std::make_unique<ShmStore>(std::move(dir), std::move(model_name), bytes_per_token, chunk_tokens);
}

std::unique_ptr<LmcacheStore> lmcache_store_from_url(const std::string& url, const std::string& model_name,
                                                    int64_t bytes_per_token, int64_t instance_id) {
    static const std::string kShm = "shm://";
    if (url.rfind(kShm, 0) == 0) {
        const char* chunk_env = std::getenv("STRATA_LMCACHE_SHM_CHUNK");
        const int64_t chunk = chunk_env ? std::atoll(chunk_env) : 0;
        return lmcache_shm_store(url.substr(kShm.size()), model_name, bytes_per_token, chunk);
    }
    return lmcache_zmq_store(url, model_name, bytes_per_token, instance_id);
}

}  // namespace strata::core
