// The raw data-plane frame (docs/LMCACHE.md): what it builds must be what the other implementation parses, byte for
// byte, and parsing must hand back views into the caller's buffer rather than copies.
//
// The layout is fixed by lmcache/v1/transport/raw_frame.py, so this test checks the bytes themselves - a change that
// keeps the round trip working but moves a field would still be a frame the server rejects.
#include "strata/core/lmcache_rawframe.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int checks = 0;
int failed = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failed;
        std::printf("FAIL: %s\n", what);
    }
}

uint32_t le32(const std::vector<uint8_t>& b, size_t at) {
    return uint32_t(b[at]) | (uint32_t(b[at + 1]) << 8) | (uint32_t(b[at + 2]) << 16) | (uint32_t(b[at + 3]) << 24);
}
uint64_t le64(const std::vector<uint8_t>& b, size_t at) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | b[at + size_t(i)];
    return v;
}

}  // namespace

int main() {
    using namespace strata::core::lmc;

    // two entries, two tensors in the first, one in the second
    std::vector<uint8_t> a(8, 0xaa), b(4, 0xbb), c(2, 0xcc);
    std::vector<Entry> entries(2);
    entries[0].key = "key-one";
    entries[0].instance_id = 0x0102030405060708ull;
    entries[0].chunk_start = 3;
    entries[0].chunk_count = 2;
    entries[0].tensors.push_back(TensorSpec{1, {2, 2}, a.size(), a.data()});
    entries[0].tensors.push_back(TensorSpec{1, {4}, b.size(), b.data()});
    entries[1].key = "k2";
    entries[1].instance_id = 7;
    entries[1].chunk_start = 0;
    entries[1].chunk_count = 1;
    entries[1].tensors.push_back(TensorSpec{1, {2}, c.size(), c.data()});

    const std::vector<uint8_t> frame = BuildFrame(kKindStore, entries);

    // header: magic "LMC1", version 1, kind store, two entries, payload 14
    check(le32(frame, 0) == 0x31434D4C, "magic is LMC1");
    check(frame[4] == 1 && frame[5] == 0, "version is 1");
    check(frame[6] == kKindStore && frame[7] == 0, "kind is store");
    check(le32(frame, 8) == 2, "entry count");
    check(le64(frame, 16) == a.size() + b.size() + c.size(), "payload length");
    check(le64(frame, 24) == 0 && le64(frame, 32) == 0, "flags and reserved are zero");
    check(frame.size() == kHeaderSize + le32(frame, 12) + 14, "frame is header + table + payload");
    check(frame[frame.size() - 14] == 0xaa && frame[frame.size() - 1] == 0xcc, "payload is the tensors in order");

    // parse it back: same fields, and the tensor bytes are views into the frame
    const DecodedFrame back = DecodeFrame(frame.data(), frame.size());
    check(back.kind == kKindStore, "kind round trips");
    check(back.entries.size() == 2, "entry count round trips");
    check(back.entries[0].key == "key-one", "key round trips");
    check(back.entries[0].instance_id == 0x0102030405060708ull, "instance id round trips");
    check(back.entries[0].chunk_start == 3 && back.entries[0].chunk_count == 2, "chunk range round trips");
    check(back.entries[0].tensors.size() == 2, "tensor count round trips");
    check(back.entries[0].tensors[0].shape.size() == 2 && back.entries[0].tensors[0].shape[0] == 2 &&
              back.entries[0].tensors[0].shape[1] == 2,
          "shape round trips");
    check(back.entries[0].tensors[0].nbytes == 8, "nbytes round trips");
    check(static_cast<const uint8_t*>(back.entries[0].tensors[0].data) >= frame.data() &&
              static_cast<const uint8_t*>(back.entries[0].tensors[0].data) < frame.data() + frame.size(),
          "tensor data is a view into the frame, not a copy");
    check(std::memcmp(back.entries[1].tensors[0].data, c.data(), c.size()) == 0, "payload bytes survive");

    // a truncated or lying frame is refused, never read past
    bool threw = false;
    try {
        DecodeFrame(frame.data(), frame.size() - 3);
    } catch (const FrameError&) {
        threw = true;
    }
    check(threw, "a truncated frame is refused");

    std::vector<uint8_t> bad = frame;
    bad[0] = 0;
    threw = false;
    try {
        DecodeFrame(bad.data(), bad.size());
    } catch (const FrameError&) {
        threw = true;
    }
    check(threw, "a wrong magic is refused");

    std::printf("lmcache_rawframe_test: %d checks, %d failed\n", checks, failed);
    return failed == 0 ? 0 : 1;
}
