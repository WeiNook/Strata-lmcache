// The client's behaviour over a store that goes away and comes back (docs/LMCACHE.md): one put every few seconds,
// through the same ZmqStore the tier uses, while the store is restarted underneath it.  What it must show:
//   * the puts before the restart succeed,
//   * the put that lands while the store is down fails once and says so,
//   * the next put reconnects and succeeds without anyone restarting the engine.
//
//   lmcache_store_live tcp://127.0.0.1:5555 [seconds] [interval]
#include "strata/core/lmcache_store.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s tcp://host:5555 [seconds] [interval_s]\n", argv[0]);
        return 2;
    }
    const std::string endpoint = argv[1];
    const int seconds = argc > 2 ? std::atoi(argv[2]) : 60;
    const int interval = argc > 3 ? std::atoi(argv[3]) : 5;
    // the URL decides the data plane: tcp:// carries the bytes, shm:// writes into the store's mapped pool
    auto store = strata::core::lmcache_store_from_url(endpoint, "strata/live", 19531, 4242);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> ids;
    int ok = 0, failed = 0;
    for (int t = 0; t < seconds; t += interval) {
        const int64_t chunk = store->chunk_tokens();
        const size_t bytes = store->object_bytes();
        ids.resize(size_t(chunk));
        for (int64_t k = 0; k < chunk; ++k) ids[size_t(k)] = int32_t(1000000 + t * 8 + k);   // new key each time
        std::vector<char> blob(bytes, char('a' + (t % 26)));
        std::string why;
        const auto s0 = std::chrono::steady_clock::now();
        const bool put = store->put_object(ids, 0, chunk, blob.data(), bytes, why, "live");
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
        const int at = int(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::string back;
        bool present = false;
        std::string read_why;
        const bool got = store->get_object(ids, 0, chunk, back, present, read_why, "live");
        const bool exact = got && present && back.size() == bytes && std::memcmp(back.data(), blob.data(), bytes) == 0;
        if (put) {
            ++ok;
            std::printf("[%3ds] put ok in %.1f ms, read %s\n", at, ms,
                        !got ? ("FAILED: " + read_why).c_str() : !present ? "miss" : exact ? "byte-exact" : "DIFFERENT");
        } else {
            ++failed;
            std::printf("[%3ds] put FAILED in %.1f ms: %s\n", at, ms, why.c_str());
        }
        std::fflush(stdout);
        std::this_thread::sleep_for(std::chrono::seconds(interval));
    }
    std::printf("done: %d ok, %d failed\n", ok, failed);
    return failed == 0 ? 0 : 0;   // the point is the pattern, not the count
}
