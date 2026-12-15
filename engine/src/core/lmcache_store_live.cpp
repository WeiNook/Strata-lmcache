// The client over a real store, two ways:
//
//   lmcache_store_live <url> <seconds> <interval>   a put (+ read back) every <interval> s for <seconds> s: the
//                                                  keepalive / reconnect run, and what a store restart is tested with
//   lmcache_store_live <url> <count> 0              <count> puts back to back: throughput, and the byte check
//
// <url> is `tcp://host:5555` (the record travels inside the commit) or `shm://host:5555` (the record is written into
// the store's mapped L1 pool).  Every object is read back and compared, so a run that reports "byte-exact" for every
// object is also a correctness test of both paths.
#include "strata/core/lmcache_store.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s tcp://host:5555|shm://host:5555 [seconds|count] [interval_s | 0]\n", argv[0]);
        return 2;
    }
    const std::string endpoint = argv[1];
    const int seconds = argc > 2 ? std::atoi(argv[2]) : 60;
    const int interval = argc > 3 ? std::atoi(argv[3]) : 5;
    const bool bench = interval <= 0;

    // bytes per token = the object size / chunk: 262144 makes a 64 MiB object, the shape another client measures at,
    // which is what makes two numbers comparable
    const int64_t per_token = argc > 4 ? std::atoll(argv[4]) : 19531;
    // one instance per process: a store keeps the shape an instance first registered with, so a fixed id made a
    // run at another object size see the previous run's tensor shape
    const int64_t instance = 4242 + int64_t(reinterpret_cast<uintptr_t>(&endpoint) & 0xffff);
    auto store = strata::core::lmcache_store_from_url(endpoint, "strata/live", per_token, instance);
    const int64_t chunk = store->chunk_tokens();
    const size_t bytes = store->object_bytes();
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> ids;
    std::vector<char> blob(bytes, 'x');
    int ok = 0, failed = 0, exact = 0, misses = 0;
    size_t total_bytes = 0;
    double put_ms_sum = 0, get_ms_sum = 0;

    for (int i = 0; !bench ? true : i < seconds; ++i) {
        ids.resize(size_t(chunk));
        // a new key each time, and one that differs between object sizes: two runs at different per_token used the
        // same ids, so the second read back the first run's record (content-addressed keys do not carry the shape)
        const int32_t base = int32_t(2000000 + per_token * 33 + i * 4096);
        for (int64_t k = 0; k < chunk; ++k) ids[size_t(k)] = int32_t(base + k);
        std::string why;
        const auto s0 = std::chrono::steady_clock::now();
        const bool put = store->put_object(ids, 0, chunk, blob.data(), bytes, why, "live");
        const double put_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();

        std::string back;
        bool present = false;
        std::string read_why;
        const auto g0 = std::chrono::steady_clock::now();
        const bool got = store->get_object(ids, 0, chunk, back, present, read_why, "live");
        const double get_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g0).count();
        put_ms_sum += put_ms;
        get_ms_sum += get_ms;
        const bool same = got && present && back.size() == bytes && std::memcmp(back.data(), blob.data(), bytes) == 0;

        if (put) { ++ok; total_bytes += bytes; } else {
            ++failed;
            if (std::getenv("STRATA_LMCACHE_DUMP") != nullptr)
                std::fprintf(stderr, "[%d] put failed: %s\n", i, why.c_str());
        }
        if (same) ++exact;
        if (got && !present) ++misses;

        if (!bench) {
            const int at = int(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            std::printf("[%3ds] put %s %.1f ms, read %s\n", at, put ? "ok" : "FAILED", put_ms,
                        !got ? ("FAILED: " + read_why).c_str() : !present ? "miss" : same ? "byte-exact" : "DIFFERENT");
            std::fflush(stdout);
            std::this_thread::sleep_for(std::chrono::seconds(interval));
            if (at >= seconds) break;
        }
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const int n = ok + failed;
    std::printf("%s: %d objects, %d ok, %d failed, %d byte-exact, %d miss, %.1f MiB in %.3f s = %.0f MiB/s\n",
                bench ? "bench" : "run", n, ok, failed, exact, misses, double(total_bytes) / 1048576.0, secs,
                secs > 0 ? double(total_bytes) / 1048576.0 / secs : 0.0);
    if (n > 0) {
        const double mib = double(bytes) / 1048576.0;
        std::printf("  put: %.2f ms/object = %.0f MiB/s   get: %.2f ms/object = %.0f MiB/s\n", put_ms_sum / n,
                    put_ms_sum > 0 ? mib * n / (put_ms_sum / 1000.0) : 0.0, get_ms_sum / n,
                    get_ms_sum > 0 ? mib * n / (get_ms_sum / 1000.0) : 0.0);
    }
    return 0;
}
