// Clean modern C++20 example using the header-only wrapper include/cheetah.hpp.

#include "cheetah.hpp"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

int main() {
    try {
    const uint32_t K = 1024;          // Original data shards
    const uint32_t R = 256;           // Recovery parity shards (N = 1280)
    const size_t shard_bytes = 4096;  // Multiple of 64 bytes

    // Create reusable zero-allocation codec plan and 64B-aligned workspace.
    cheetah::Codec codec(K, R, shard_bytes);
    cheetah::Workspace ws = codec.make_workspace(shard_bytes);

    // Allocate contiguous 64B-aligned shard storage for data, parity, and recovery outputs.
    cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * shard_bytes);
    cheetah::AlignedBuffer rec_slab(static_cast<size_t>(R) * shard_bytes);
    cheetah::AlignedBuffer out_slab(static_cast<size_t>(K) * shard_bytes);

    std::vector<const uint8_t*> orig_ptrs(K);
    std::vector<uint8_t*> rec_ptrs(R);
    std::vector<uint8_t*> out_ptrs(K);

    for (uint32_t i = 0; i < K; ++i) {
        uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * shard_bytes;
        for (size_t b = 0; b < shard_bytes; ++b) {
            p[b] = static_cast<uint8_t>((i * 131u + b * 17u + 3u) & 0xFFu);
        }
        orig_ptrs[i] = p;
        out_ptrs[i] = out_slab.data() + static_cast<size_t>(i) * shard_bytes;
    }
    for (uint32_t r = 0; r < R; ++r) {
        rec_ptrs[r] = rec_slab.data() + static_cast<size_t>(r) * shard_bytes;
    }

    // 1. Systematic encode (zero heap allocations).
    if (const auto rc = codec.encode(shard_bytes, orig_ptrs, rec_ptrs, ws);
        rc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "encode failed: %s\n", cheetah::result_string(rc));
        return 1;
    }

    // 2. Erase 200 original shards and 56 recovery shards (256 total == R).
    std::vector<const uint8_t*> dec_orig = orig_ptrs;
    std::vector<const uint8_t*> dec_rec(R);
    for (uint32_t r = 0; r < R; ++r) dec_rec[r] = rec_ptrs[r];

    for (uint32_t i = 0; i < 200; ++i) {
        dec_orig[i * 5u] = nullptr;
    }
    for (uint32_t r = 0; r < 56; ++r) {
        dec_rec[r * 4u] = nullptr;
    }

    // 3. Recover all 200 lost original shards (zero heap allocations).
    if (const auto rc = codec.decode(shard_bytes, dec_orig, dec_rec, out_ptrs, ws);
        rc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "decode failed: %s\n", cheetah::result_string(rc));
        return 1;
    }

    // 4. Verify every recovered shard bit-for-bit.
    for (uint32_t i = 0; i < 200; ++i) {
        const uint32_t idx = i * 5u;
        if (std::memcmp(orig_ptrs[idx], out_ptrs[idx], shard_bytes) != 0) {
            std::fprintf(stderr, "Verification mismatch at shard %" PRIu32 "!\n", idx);
            return 1;
        }
    }

    std::printf("cpp_example: (%" PRIu32 "+%" PRIu32 ") x %zu B via %s (%s) — 200 lost data shards recovered & verified "
                "(with 56 additional parity shards erased)!\n",
                K, R, shard_bytes, cheetah::engine_name(codec.engine()), codec.engine_detail());
    return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "cpp_example failed: %s\n", ex.what());
        return 1;
    }
}
