// The gRPC path, end to end, without a model or a GPU:
//
//   lmcache_grpc_probe grpc://host:5555
//
// 1. Register an engine-driven context over gRPC (protobuf: lmcache.mp.EngineDrivenService /
//    RegisterKvCacheEngineDrivenContext).  Without it the raw methods answer "instance is unknown".
// 2. Commit one 4.77 MB object as a raw frame (lmcache.mp.RawTransfer / CommitStoreBatch, identity codec).
// 3. Retrieve it back as a raw frame and check the bytes.
//
// Every step prints the gRPC status and the answer, so a failure says which step and what the server called it.
#include "strata/core/lmcache_rawframe.hpp"
#include "strata/core/lmcache_wire.hpp"

#include <chrono>
#include <cstdio>
#include <thread>
#include <cstdlib>
#include <ctime>
#include <cstring>
#include <string>
#include <vector>

namespace lmc = strata::core::lmc;

namespace strata {
namespace core {
namespace lmc {
bool grpc_post(const std::string& endpoint, const std::string& full_path, const std::string& frame,
               std::string& answer, std::string& grpc_status, std::string& why);
}  // namespace lmc
}  // namespace core
}  // namespace strata

namespace {

// protobuf wire format: varint fields and length-delimited fields are all this needs
void varint(std::string& out, uint64_t v) {
    while (v >= 0x80) {
        out.push_back(char((v & 0x7f) | 0x80));
        v >>= 7;
    }
    out.push_back(char(v));
}

void tag(std::string& out, int field, int wire) { varint(out, uint64_t(field << 3 | wire)); }

void pb_int(std::string& out, int field, int64_t v) {
    tag(out, field, 0);
    varint(out, uint64_t(v));
}

void pb_bool(std::string& out, int field, bool v) {
    tag(out, field, 0);
    varint(out, v ? 1 : 0);
}

void pb_str(std::string& out, int field, const std::string& v) {
    if (v.empty()) return;
    tag(out, field, 2);
    varint(out, v.size());
    out += v;
}

void pb_bytes(std::string& out, int field, const std::string& v) {
    if (v.empty()) return;
    tag(out, field, 2);
    varint(out, v.size());
    out += v;
}

void pb_msg(std::string& out, int field, const std::string& m) {
    if (m.empty()) return;
    tag(out, field, 2);
    varint(out, m.size());
    out += m;
}

void pb_double(std::string& out, int field, double v) {
    tag(out, field, 1);   // wire type 1 = 64-bit little-endian
    char b[8];
    std::memcpy(b, &v, 8);
    out.append(b, 8);
}

long long pb_get_varint(const std::string& b, size_t& i) {
    uint64_t v = 0;
    int shift = 0;
    while (i < b.size()) {
        const uint8_t c = uint8_t(b[i++]);
        v |= uint64_t(c & 0x7f) << shift;
        if ((c & 0x80) == 0) break;
        shift += 7;
    }
    return static_cast<long long>(v);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s grpc://host:5555 [pause_ms_before_retrieve]\n", argv[0]);
        return 2;
    }
    const std::string endpoint = argv[1];
    const std::string model = "strata/live";
    const int64_t per_token = 19531 + 64;   // hidden_dim_size the ZMQ path registers with (bytes per token + slack)
    const int64_t chunk = 256;
    const int64_t instance = 4242;

    // ---- 1. register (protobuf)
    std::string reg;
    pb_int(reg, 1, instance);          // instance_id
    pb_str(reg, 2, model);             // model_name
    pb_int(reg, 3, 1);                 // world_size
    pb_int(reg, 4, chunk);             // block_size
    pb_int(reg, 5, 1);                 // num_layers
    pb_int(reg, 6, per_token);         // hidden_dim_size
    pb_str(reg, 7, "uint8");           // dtype_str
    pb_bool(reg, 8, true);             // use_mla
    pb_int(reg, 11, chunk);            // chunk_size
    pb_int(reg, 9, chunk);             // num_physical_slots

    std::string answer, status, why;
    if (!lmc::grpc_post(endpoint, "/lmcache.mp.EngineDrivenService/RegisterKvCacheEngineDrivenContext", reg, answer,
                        status, why)) {
        std::printf("register: transport failed: %s\n", why.c_str());
        return 1;
    }
    std::printf("register: grpc-status=%s answer=%zu bytes", status.c_str(), answer.size());
    if (status != "0") {
        std::printf("  <- refused: %s\n", answer.c_str());
        return 1;
    }
    // shm_name=1 field, pool_size=2: an inline instance answers pool_size 0
    {
        size_t i = 0;
        while (i + 1 < answer.size()) {
            const uint8_t key = uint8_t(answer[i++]);
            const int field = key >> 3;
            const int wire = key & 7;
            if (wire == 2) {
                const long long len = pb_get_varint(answer, i);
                if (field == 1) std::printf(" shm_name=%s", answer.substr(i, size_t(len)).c_str());
                i += size_t(len);
            } else if (wire == 0) {
                const long long v = pb_get_varint(answer, i);
                if (field == 2) std::printf(" pool_size=%lld", v);
            } else {
                break;
            }
        }
    }
    std::printf("\n");

    // ---- 2. commit a 4.77 MB object (raw frame, identity codec)
    const size_t nbytes = size_t(chunk) * size_t(per_token);
    std::vector<uint8_t> payload(nbytes);
    for (size_t i = 0; i < nbytes; ++i) payload[i] = uint8_t((i * 131) ^ (i >> 3));

    std::vector<int32_t> ids(static_cast<size_t>(chunk));
    for (int i = 0; i < chunk; ++i) ids[size_t(i)] = 1000 + i;
    strata::core::lmc::CacheKey key;
    key.model_name = model;
    key.world_size = 1;
    key.worker_id = 0;   // 0.5.9 raw keys must carry a worker id (None is refused: "Must resolve keys with worker_id != None")
    key.token_bytes = strata::core::lmc::pack_tokens(ids.data(), ids.size());
    key.start = 0;
    key.end = chunk;
    key.request_id = "probe-grpc-1";
    key.cache_salt = "";
    key.num_kv_readers = 1;
    const auto key_writer = key.encode();
    const std::string key_bytes(reinterpret_cast<const char*>(key_writer.bytes().data()), key_writer.bytes().size());

    std::vector<lmc::Entry> entries(1);
    entries[0].key = key_bytes;
    entries[0].instance_id = uint64_t(instance);
    entries[0].chunk_start = 0;
    entries[0].chunk_count = 1;
    entries[0].tensors.push_back(lmc::TensorSpec{1, {1, uint32_t(chunk), uint32_t(per_token)}, nbytes, payload.data()});
    const std::vector<uint8_t> frame = lmc::BuildFrame(lmc::kKindStore, entries);
    const std::string store_frame(reinterpret_cast<const char*>(frame.data()), frame.size());

    if (!lmc::grpc_post(endpoint, "/lmcache.mp.RawTransfer/CommitStoreBatch", store_frame, answer, status, why)) {
        std::printf("commit: transport failed: %s\n", why.c_str());
        return 1;
    }
    std::printf("commit: grpc-status=%s answer=%zu bytes", status.c_str(), answer.size());
    if (!answer.empty()) std::printf(" (%02x)", uint8_t(answer[0]));
    std::printf("\n");
    if (status != "0") {
        std::printf("  <- refused: %s\n", answer.c_str());
        return 1;
    }

    // ---- 3. lookup + wait, then retrieve the same range and compare
    //
    // The raw retrieve reads only what a lookup has already locked and prefetched: calling RetrieveBatch on its own
    // answers an empty entry with the store logging "the key exists but cannot be read".  The order is the same one
    // the ZMQ path uses - lookup (queues the prefetch), wait for it (chunk_count), retrieve.
    {
        std::string kpb;
        pb_str(kpb, 1, model);
        pb_int(kpb, 2, 1);                     // world_size
        pb_int(kpb, 3, 0);                     // worker_id (0.5.9 keys must not carry None)
        pb_bytes(kpb, 4, key.token_bytes);
        pb_int(kpb, 5, 0);                     // start
        pb_int(kpb, 6, chunk);                 // end
        pb_str(kpb, 7, key.request_id);
        std::string lreq;
        pb_msg(lreq, 1, kpb);
        pb_int(lreq, 2, 1);                    // tp_size
        if (!lmc::grpc_post(endpoint, "/lmcache.mp.LookupService/Lookup", lreq, answer, status, why)) {
            std::printf("lookup: transport failed: %s\n", why.c_str());
            return 1;
        }
        std::printf("lookup: grpc-status=%s answer=%zu bytes\n", status.c_str(), answer.size());
        if (status != "0") {
            std::printf("  <- refused: %s\n", answer.c_str());
            return 1;
        }
        // wait for the prefetch job (double timeout on the wire: wire type 1 = fixed64)
        std::string wreq;
        pb_str(wreq, 1, key.request_id);
        pb_double(wreq, 2, 2.0);
        for (int i = 0; i < 8; ++i) {
            if (!lmc::grpc_post(endpoint, "/lmcache.mp.LookupService/WaitPrefetchStatus", wreq, answer, status, why)) {
                std::printf("wait_prefetch: transport failed: %s\n", why.c_str());
                return 1;
            }
            long long count = -1;
            size_t i2 = 0;
            while (i2 + 1 < answer.size()) {
                const uint8_t b = uint8_t(answer[i2++]);
                if ((b >> 3) == 1 && (b & 7) == 0) count = pb_get_varint(answer, i2);
                else break;
            }
            if (status != "0" || count > 0) {
                std::printf("wait_prefetch: grpc-status=%s chunk_count=%lld\n", status.c_str(), count);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
        }
    }
    entries[0].tensors.clear();
    const std::vector<uint8_t> rframe = lmc::BuildFrame(lmc::kKindRetrieve, entries);
    if (!lmc::grpc_post(endpoint, "/lmcache.mp.RawTransfer/RetrieveBatch",
                        std::string(reinterpret_cast<const char*>(rframe.data()), rframe.size()), answer, status, why)) {
        std::printf("retrieve: transport failed: %s\n", why.c_str());
        return 1;
    }
    std::printf("retrieve: grpc-status=%s answer=%zu bytes\n", status.c_str(), answer.size());
    if (status != "0") {
        std::printf("  <- refused: %s\n", answer.c_str());
        return 1;
    }
    const lmc::DecodedFrame got = lmc::DecodeFrame(reinterpret_cast<const uint8_t*>(answer.data()), answer.size());
    if (got.kind != lmc::kKindResponse || got.entries.empty() || got.entries[0].tensors.empty()) {
        std::printf("retrieve: no tensor in the response frame (kind=%u entries=%zu) head:", unsigned(got.kind),
                    got.entries.size());
        for (size_t q = 0; q < answer.size() && q < 120; ++q) std::printf(" %02x", uint8_t(answer[q]));
        for (size_t q = 0; q < answer.size() && q < 120; ++q)
            if (answer[q] >= 32 && answer[q] < 127) std::printf("%c", answer[q]);
        std::printf("\n");
        return 1;
    }
    size_t off = 0;
    bool same = true;
    for (const auto& t : got.entries[0].tensors) {
        if (t.nbytes != nbytes || std::memcmp(t.data, payload.data(), nbytes) != 0) same = false;
        off += size_t(t.nbytes);
    }
    std::printf("retrieve: %s (%zu bytes, %zu tensors)\n", same ? "byte-exact" : "DIFFERENT", off,
                got.entries[0].tensors.size());
    return same ? 0 : 1;
}
