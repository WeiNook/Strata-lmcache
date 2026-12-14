// Does the gRPC data plane reach an LMCache 0.5.9 store, and what does the store say back?
//
//   lmcache_grpc_probe grpc://host:5555
//
// A successful run prints grpc-status 0 for the commit.  Anything else prints the status and the server's message, which
// is the whole point: "not registered", "bad frame" and "the connection is not gRPC at all" are three different results
// and this tool tells them apart without a model, a GPU or the engine in the loop.
#include "strata/core/lmcache_rawframe.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace lmc = strata::core::lmc;

namespace strata {
namespace core {
namespace lmc {
bool grpc_post_frame(const std::string& endpoint, const std::string& method, const std::string& frame, std::string& answer,
                     std::string& grpc_status, std::string& why);
}  // namespace lmc
}  // namespace core
}  // namespace strata

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s grpc://host:5555\n", argv[0]);
        return 2;
    }
    // one entry, one tensor: the smallest store frame the server can be asked about
    std::vector<uint8_t> payload(64 * 1024, 0x5a);
    std::vector<lmc::Entry> entries(1);
    entries[0].key = std::string("probe-key");
    entries[0].instance_id = 1;
    entries[0].chunk_start = 0;
    entries[0].chunk_count = 1;
    entries[0].tensors.push_back(lmc::TensorSpec{1, {64, 1024}, payload.size(), payload.data()});
    const std::vector<uint8_t> frame = lmc::BuildFrame(lmc::kKindStore, entries);

    std::string answer, status, why;
    const bool ok = strata::core::lmc::grpc_post_frame(argv[1], "CommitStoreBatch", std::string(frame.begin(), frame.end()), answer, status,
                                    why);
    std::printf("transport: %s\n", why.empty() ? "ok" : why.c_str());
    if (!ok) return 1;
    std::printf("grpc-status: %s, answer bytes: %zu\n", status.c_str(), answer.size());
    if (!answer.empty()) {
        std::printf("answer: ");
        for (size_t i = 0; i < answer.size() && i < 12; ++i) std::printf("%02x ", uint8_t(answer[i]));
        std::printf("\n");
    }
    return 0;
}
