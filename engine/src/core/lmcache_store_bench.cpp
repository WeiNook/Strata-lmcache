// Throughput of the real store client (the one the tier uses), so the inline path and the shared-memory path can be
// measured with the same code an engine runs:
//
//   lmcache_store_bench tcp://127.0.0.1:5555 [objects] [bytes_per_token]
//
// The server decides which path is taken: with its L1 pool in /dev/shm (`--shm-name`), prepare_store reserves a slot
// and the client writes into it (two copies); without, the bytes travel inline (four copies).
#include "strata/core/lmcache_store.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s tcp://host:5555 [objects] [bytes_per_token]\n", argv[0]);
        return 2;
    }
    const std::string endpoint = argv[1];
    const int objects = argc > 2 ? std::atoi(argv[2]) : 128;
    const int64_t per_token = argc > 3 ? std::atoll(argv[3]) : 19531;

    auto store = strata::core::lmcache_zmq_store(endpoint, "bench/model", per_token, 4242);
    std::string why;
    if (!store->open(why)) {
        std::fprintf(stderr, "open: %s\n", why.c_str());
        return 2;
    }
    const int64_t chunk = store->chunk_tokens();
    const size_t bytes = store->object_bytes();
    std::printf("chunk=%lld object=%.2f MiB objects=%d total=%.0f MiB\n", (long long) chunk, double(bytes) / 1048576.0,
                objects, double(bytes) * objects / 1048576.0);

    std::vector<char> blob(bytes);
    for (size_t i = 0; i < bytes; ++i) blob[i] = char(((i * 1315423911u) >> 13) & 0x7f);
    std::vector<std::vector<int32_t>> ids;
    ids.resize(size_t(objects));
    for (int o = 0; o < objects; ++o) {
        ids[size_t(o)].resize(size_t(chunk));
        for (int64_t t = 0; t < chunk; ++t) ids[size_t(o)][size_t(t)] = int32_t(o) * 100000 + int32_t(t) + 1;
    }

    const auto t0 = std::chrono::steady_clock::now();
    int put_ok = 0;
    for (int o = 0; o < objects; ++o) {
        auto& id = ids[size_t(o)];
        if (store->put_object(id, 0, chunk, blob.data(), bytes, why, "bench")) ++put_ok;
        else if (o == 0) std::fprintf(stderr, "put: %s\n", why.c_str());
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double put_s = std::chrono::duration<double>(t1 - t0).count();

    std::string out;
    bool present = false;
    int get_ok = 0, exact = 0;
    const auto t2 = std::chrono::steady_clock::now();
    for (int o = 0; o < objects; ++o) {
        auto& id = ids[size_t(o)];
        out.clear();
        if (!store->get_object(id, 0, chunk, out, present, why, "bench")) continue;
        if (!present) continue;
        ++get_ok;
        if (out.size() == bytes && std::memcmp(out.data(), blob.data(), bytes) == 0) ++exact;
    }
    const auto t3 = std::chrono::steady_clock::now();
    const double get_s = std::chrono::duration<double>(t3 - t2).count();
    const double mib = double(bytes) * objects / 1048576.0;
    std::printf("put:   %.0f MiB in %.3f s = %.0f MiB/s (%d ok)\n", mib, put_s, put_s > 0 ? mib / put_s : 0.0, put_ok);
    std::printf("get:   %.0f MiB in %.3f s = %.0f MiB/s (%d found, %d byte-exact)\n", mib, get_s,
                get_s > 0 ? mib / get_s : 0.0, get_ok, exact);
    return exact == objects ? 0 : 1;
}
