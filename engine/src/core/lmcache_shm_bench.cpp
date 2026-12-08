// What the shared memory store costs for one machine's worth of state: N objects of the model's real shape, written
// through the same LmcacheStore interface the tier uses, then read back and compared.
//
//   lmcache_shm_bench [dir] [objects] [bytes_per_token] [chunk]
//
// The Python store's ceiling on the same interface is ~300 MB/s (measured, docs/LMCACHE.md); this says what the same
// amount of state costs when the "store" is a directory on tmpfs.
#include "strata/core/lmcache_store.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "/dev/shm/strata-bench";
    const int objects = argc > 2 ? std::atoi(argv[2]) : 128;
    const int64_t per_token = argc > 3 ? std::atoll(argv[3]) : 19531;
    const int64_t chunk = argc > 4 ? std::atoll(argv[4]) : 1024;
    auto store = strata::core::lmcache_shm_store(dir, "bench/model", per_token, chunk);
    std::string why;
    if (!store->open(why)) {
        std::fprintf(stderr, "open: %s\n", why.c_str());
        return 2;
    }
    const size_t bytes = store->object_bytes();
    const int64_t ct = store->chunk_tokens();
    std::vector<char> blob(bytes);
    for (size_t i = 0; i < bytes; ++i) blob[i] = char((i * 1315423911u) >> 13);
    std::printf("dir=%s objects=%d chunk=%lld object=%.1f MiB total=%.0f MiB\n", dir.c_str(), objects, (long long) ct,
                double(bytes) / 1048576.0, double(bytes) * objects / 1048576.0);

    std::vector<std::vector<int32_t>> ids;
    ids.resize(size_t(objects));
    for (int o = 0; o < objects; ++o) {
        ids[size_t(o)].resize(size_t(ct));
        for (int64_t t = 0; t < ct; ++t) ids[size_t(o)][size_t(t)] = int32_t(o) * 100000 + int32_t(t);
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int o = 0; o < objects; ++o)
        if (!store->put_object(ids[size_t(o)], 0, ct, blob.data(), bytes, why, "bench"))
            std::fprintf(stderr, "put %d: %s\n", o, why.c_str());
    const auto t1 = std::chrono::steady_clock::now();
    const double put_s = std::chrono::duration<double>(t1 - t0).count();

    std::string out;
    bool present = false;
    size_t ok = 0, checked = 0;
    const auto t2 = std::chrono::steady_clock::now();
    for (int o = 0; o < objects; ++o) {
        out.clear();
        if (!store->get_object(ids[size_t(o)], 0, ct, out, present, why, "bench")) {
            std::fprintf(stderr, "get %d: %s\n", o, why.c_str());
            continue;
        }
        if (!present) continue;
        ++ok;
        if (!out.empty() && out.size() == bytes && out[0] == blob[0] && out[bytes / 2] == blob[bytes / 2]) ++checked;
    }
    const auto t3 = std::chrono::steady_clock::now();
    const double get_s = std::chrono::duration<double>(t3 - t2).count();
    const double mib = double(bytes) * objects / 1048576.0;
    std::printf("put:   %.0f MiB in %.3f s = %.0f MiB/s\n", mib, put_s, put_s > 0 ? mib / put_s : 0.0);
    std::printf("get:   %.0f MiB in %.3f s = %.0f MiB/s\n", mib, get_s, get_s > 0 ? mib / get_s : 0.0);
    std::printf("found: %zu of %d, byte checks ok: %zu\n", ok, objects, checked);
    return ok == size_t(objects) ? 0 : 1;
}
