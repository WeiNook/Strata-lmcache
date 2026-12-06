// A probe for the store's L2 (filesystem) adapter: write N objects with one process, read them back with another,
// across a store restart.  Built only for the VM check; not part of the engine.
//
//   l2_probe write tcp://127.0.0.1:18085 [count] [bytes_per_token]
//   l2_probe read  tcp://127.0.0.1:18085 [count] [bytes_per_token]
#include "strata/core/lmcache_store.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s write|read tcp://host:port [count] [bytes_per_token]\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    const int count = argc > 3 ? std::atoi(argv[3]) : 2;
    const int64_t per_token = argc > 4 ? std::atoll(argv[4]) : 1024;   // 19531 is the engine's default

    // One instance id per object shape: the store keeps the first registration of an instance and rejects a second
    // shape for it ("Inline tensor shape mismatch"), which makes every later call fail.
    const int64_t instance = 1000 + (per_token % 10000);
    auto store = strata::core::lmcache_zmq_store(argv[2], "l2-probe", per_token, instance);
    std::string why;
    if (!store->open(why)) {
        std::fprintf(stderr, "open failed: %s\n", why.c_str());
        return 1;
    }
    const int64_t chunk = store->chunk_tokens();
    std::printf("open ok: chunk=%lld object_bytes=%zu (%.2f MiB)\n", (long long) chunk, store->object_bytes(),
                double(store->object_bytes()) / 1048576.0);

    std::vector<int32_t> tokens(size_t(chunk) * size_t(count));
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = int32_t(1000 + i);
    std::string payload(store->object_bytes(), 'x');

    const auto t0 = std::chrono::steady_clock::now();
    int bad = 0;
    for (int k = 0; k < count; ++k) {
        const int64_t start = int64_t(k) * chunk, end = start + chunk;
        if (mode == "write") {
            const bool ok = store->put_object(tokens, start, end, payload.data(), payload.size(), why);
            if (!ok) {
                ++bad;
                std::printf("put [%lld,%lld) -> FAILED (%s)\n", (long long) start, (long long) end, why.c_str());
            }
        } else {
            std::string out;
            bool present = false;
            const bool ok = store->get_object(tokens, start, end, out, present, why);
            if (!(ok && present)) {
                ++bad;
                std::printf("get [%lld,%lld) -> ok=%d present=%d (%s)\n", (long long) start, (long long) end, int(ok),
                            int(present), why.c_str());
            }
        }
    }
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%s %d objects, %d failed, %.1f ms total, %.1f ms each\n", mode.c_str(), count, bad, ms, ms / count);
    std::printf(bad == 0 ? "PROBE PASS\n" : "PROBE FAIL (%d)\n", bad);
    return bad == 0 ? 0 : 1;
}
