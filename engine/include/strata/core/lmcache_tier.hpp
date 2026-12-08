// The shared cache tier above the conversation cache: what it is configured with, and what it reports (docs/LMCACHE.md).
//
// The store is LMCache in its "MP" mode, run as a container on the same host or on a cache node.  Two planes:
//   * data   - a ZMQ ROUTER we connect to as a DEALER (lmcache_wire.hpp), where a session's bytes are stored and read;
//   * report - a plain HTTP API on its own port, where the monitor reads "how full is the store" (/status).
// One setting names the store; the rest tune the policy, and every one of them is also a STRATA_* environment flag, so
// a launcher's model file (its `args` + `env`), a compose file and a plain `docker run -e` all reach the same place.
//
// Nothing here talks to the store: this is the settings and the accounting the engine's INFO line carries, so an
// operator can see the tier's configuration and its effect without reading the store's logs.
#pragma once

#include "strata/core/conversation_file.hpp"
#include "strata/core/lmcache_store.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

// What the tier counts while it runs.  All of it is per process and per model: the store may hold other models'
// entries, and these numbers never include them.
struct LmcacheStats {
    bool enabled = false;
    bool connected = false;         // the data plane answered since the last reconnect attempt
    int64_t published = 0;          // sessions written to the store
    int64_t published_bytes = 0;
    int64_t restored = 0;           // sessions read back from it
    int64_t restored_bytes = 0;
    int64_t probes = 0;             // lookups that asked the store whether it has a session
    int64_t hits = 0;
    int64_t rejected = 0;           // refused by the cost gate (too short to be worth a transfer)
    int64_t failed = 0;             // store errors; the request went on without it
    int64_t last_ms = 0;            // how long the last publish or restore took
};

struct LmcacheSettings {
    bool enabled = false;
    std::string rpc;                // STRATA_LMCACHE:        tcp://host:5555 - the data plane
    std::string http;               // STRATA_LMCACHE_HTTP:   http://host:8080 - the report plane (empty: off)
    std::string model;              // STRATA_LMCACHE_NAMESPACE: the name this engine registers under (empty: from the model)
    int64_t bytes_per_token = 19531;  // STRATA_LMCACHE_BYTES_PER_TOKEN: the state's size per token, fixed per namespace
    // A checkpoint's running state is ~118 MB on a large model and the engine keeps six by default, so the checkpoints
    // are most of a head's size - and an older branch point is of little use to a reader that only ever resumes a
    // prefix.
    int64_t head_checkpoints = 1;     // STRATA_LMCACHE_HEAD_CHECKPOINTS: checkpoints the shared head keeps (0 = none, 64 = all)
    // A head is ~118 MB of running state, and a conversation that grows by a few hundred tokens a turn would write a
    // new one every turn - a hundred turns of a 30 K-token conversation is ~11 GB.  Shared, one head per this many
    // tokens is enough: a reader whose prefix falls between two of them resumes the newer one and recomputes at most
    // this much (a few seconds), instead of the whole prompt.  0 keeps the old behaviour (a head every turn).
    // STRATA_LMCACHE_HEAD_EVERY.
    int64_t head_every = 16384;
    int64_t min_tokens = 8192;      // STRATA_LMCACHE_MIN_TOKENS: shorter prefixes are not worth a transfer
    // STRATA_LMCACHE_REPLACE_RAM: the store takes the place of the in-process conversation cache.  A finished
    // conversation is published and NOT kept in this process's RAM, so several engines on one host stop each holding
    // their own copy.  The price is that every reuse - including the same instance's next turn - pays a store round
    // trip instead of a buffer handoff, so this is for hosts that would rather have the RAM back.
    bool replace_ram = false;
};

// Reads the environment once.  `STRATA_LMCACHE` empty (the default) turns the tier off, and nothing else is looked at:
// a model that never sets it behaves exactly as before this feature.
LmcacheSettings lmcache_settings();

// `http://host:8080` for a `tcp://host:5555` store, so one flag configures both planes (the default port is the
// server's).  Empty in, empty out.
std::string lmcache_http_from_rpc(const std::string& rpc);

// The tier's configuration and counters as one INFO line fragment, e.g.
//   lmcache=on store=tcp://nas:5555 model=qwen38 min_tokens=8192 per_token=19531 http=http://nas:8080
// and, once it has run, published=3 published_mib=3600 restored=1 hit=1 miss=2 failed=0 last_ms=4120.
// The engine appends it to its INFO line, so /metrics, the monitor and the logs all carry it without a second channel.
std::string lmcache_info_line(const LmcacheSettings& settings, const LmcacheStats& stats);

// The tier itself.  It owns the store connection and turns one conversation into a chain of chunk objects, and back.
//
//   publish(): serialize with session_stream_write into a sink that cuts the stream at the store's object size, so the
//             1.2 GB state is never held twice: the K/V layers are read from their owners straight into the object
//             buffer (P1's SessionSink).
//   restore(): session_stream_read over a source that fetches one object at a time.  A miss costs one object; the
//             caller's image is only replaced once the whole stream, its hashes and its identity check out.
//
// Neither call throws and neither can fail a request: an unreachable, slow or full store only means no reuse, which is
// exactly the behaviour of the tier being off.
class LmcacheTier {
public:
    LmcacheTier(LmcacheSettings settings, std::unique_ptr<LmcacheStore> store);
    ~LmcacheTier();
    LmcacheTier(const LmcacheTier&) = delete;
    LmcacheTier& operator=(const LmcacheTier&) = delete;

    bool enabled() const { return settings_.enabled && store_ != nullptr; }
    const LmcacheSettings& settings() const { return settings_; }
    const LmcacheStats& stats() const { return stats_; }

    // Publish `image` under `tokens` (the conversation's own ids, oldest first).  The prefix that is stored is
    // floor(tokens / chunk) chunks; false + `why` means "not published" for any reason, never a broken caller.
    // The first form carries the K/V inside the image (a parked conversation), the second pulls it from its owners.
    bool publish(const SavedConversation& image, const SessionFileIdentity& id, const std::vector<int32_t>& tokens,
                 std::string& why);
    bool publish(const SavedConversation& image, const std::vector<SessionKvSource>& kv,
                 const std::vector<int32_t>& tokens, const SessionFileIdentity& id, std::string& why);

    // Publish the windows in [start, end) and nothing else: no head, no layout pass, one object per window.  This is the
    // path a long turn uses to hand the store each finished window as it is decoded, instead of the whole conversation
    // when the turn ends - the same bytes, spread over the turn rather than charged to its last second.  `start` and
    // `end` must be whole windows (multiples of the store's chunk size) of the same conversation.
    bool publish_windows(const SavedConversation& image, const std::vector<SessionKvSource>& kv,
                         const std::vector<int32_t>& tokens, int64_t start, int64_t end,
                         const SessionFileIdentity& id, std::string& why);

    // Read a session back.  False + `why` for "the store has no session for this prefix" as well as for a real error;
    // `out` is untouched unless the whole stream was restored and validated.  A state that was computed for other
    // pictures is refused by the caller's own check (conversation_prefix), not here.
    //
    // `floor_tokens`: the prefix the caller already holds in its own RAM tier.  A store state no longer than that can
    // never be used (the caller takes the longer of the two), so only the head is read and the windows are never
    // transferred - one small object instead of the whole state on every turn that the RAM tier wins.
    bool restore(const std::vector<int32_t>& tokens, const SessionFileIdentity& id, SavedConversation& out,
                 const SessionReadLimits& limits, std::string& why);
    bool restore(const std::vector<int32_t>& tokens, const SessionFileIdentity& id, int64_t floor_tokens,
                 SavedConversation& out, const SessionReadLimits& limits, std::string& why);

private:
    bool publish_impl(const SavedConversation& image, const std::vector<SessionKvSource>* kv,
                      const std::vector<int32_t>& tokens, const SessionFileIdentity& id, std::string& why);
    bool restore_impl(const std::vector<int32_t>& tokens, const SessionFileIdentity& id, int64_t floor_tokens,
                      SavedConversation& out, const SessionReadLimits& limits, std::string& why);

    // How far a conversation is already in the store: a conversation only grows, so the windows written by an earlier
    // publish do not have to be sent again.  Remembered here, not asked of the store - a lookup per window would cost
    // as many round trips as the writes it saves.
    struct Published {
        std::vector<int32_t> ids;   // the tokens the windows cover (the conversation's prefix at the last publish)
        int64_t windows = 0;
        int64_t head_end = 0;       // the length the head was last written at (0: none yet)
        std::vector<uint8_t> layout;   // per window: 0 = one plain object, n = n parts (what the head was told)
    };
    int64_t published_windows(const std::vector<int32_t>& tokens, int64_t chunk) const;
    std::vector<uint8_t> published_layout(const std::vector<int32_t>& tokens, int64_t chunk) const;
    int64_t head_end_of(const std::vector<int32_t>& tokens) const;
    void remember_published(const std::vector<int32_t>& tokens, int64_t windows, int64_t chunk,
                            const std::vector<uint8_t>& layout, int64_t head_end);
    std::vector<Published> published_;   // the conversations in flight, least recently published first

    bool trace_keys_ = false;            // STRATA_LMCACHE_TRACE: one line per probe, to compare with a writer's head key
    LmcacheSettings settings_;
    std::unique_ptr<LmcacheStore> store_;
    LmcacheStats stats_;
};

}  // namespace strata::core
