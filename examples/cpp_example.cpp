// Clean modern C++20 example using include/cheetah.hpp (CHEETAH_2.0).

#include "cheetah.hpp"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

int main() {
    try {
        const uint32_t K = 1024;
        const uint32_t R = 256;
        const uint32_t N = K + R;
        const size_t shard_bytes = 4096;

        cheetah::Plan plan(K, R);
        cheetah::Scratch scratch = plan.make_scratch(
            shard_bytes, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER | CHEETAH_OP_VERIFY);

        cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * shard_bytes);
        cheetah::AlignedBuffer rec_slab(static_cast<size_t>(R) * shard_bytes);
        cheetah::AlignedBuffer out_slab(static_cast<size_t>(K) * shard_bytes);

        std::vector<const void*> orig_ptrs(K);
        std::vector<void*> rec_ptrs(R);
        std::vector<const void*> rec_const_ptrs(R);
        std::vector<void*> shards(N);
        std::vector<uint8_t> erased(N, 0u);

        for (uint32_t i = 0; i < K; ++i) {
            uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * shard_bytes;
            for (size_t b = 0; b < shard_bytes; ++b) {
                p[b] = static_cast<uint8_t>((i * 131u + b * 17u + 3u) & 0xFFu);
            }
            orig_ptrs[i] = p;
            shards[i] = p;
        }
        for (uint32_t r = 0; r < R; ++r) {
            uint8_t* p = rec_slab.data() + static_cast<size_t>(r) * shard_bytes;
            rec_ptrs[r] = p;
            rec_const_ptrs[r] = p;
            shards[K + r] = p;
        }

        if (const auto rc = plan.encode(shard_bytes, orig_ptrs.data(), rec_ptrs.data(), scratch);
            rc != CHEETAH_SUCCESS) {
            std::fprintf(stderr, "encode failed: %s\n", cheetah::result_string(rc));
            return 1;
        }

        bool parity_valid = false;
        if (const auto rc = plan.verify(shard_bytes, orig_ptrs.data(), rec_const_ptrs.data(), parity_valid, scratch);
            rc != CHEETAH_SUCCESS || !parity_valid) {
            std::fprintf(stderr, "verify failed: %s (valid=%d)\n",
                         cheetah::result_string(rc), parity_valid ? 1 : 0);
            return 1;
        }

        for (uint32_t i = 0; i < 200; ++i) {
            const uint32_t idx = i * 5u;
            erased[idx] = 1u;
            shards[idx] = out_slab.data() + static_cast<size_t>(idx) * shard_bytes;
        }
        for (uint32_t r = 0; r < 56; ++r) {
            const uint32_t idx = K + r * 4u;
            erased[idx] = 1u;
            shards[idx] = nullptr;
        }

        if (const auto rc = plan.recover(shard_bytes, shards.data(), erased.data(), scratch);
            rc != CHEETAH_SUCCESS) {
            std::fprintf(stderr, "recover failed: %s\n", cheetah::result_string(rc));
            return 1;
        }

        for (uint32_t i = 0; i < 200; ++i) {
            const uint32_t idx = i * 5u;
            if (std::memcmp(orig_ptrs[idx], shards[idx], shard_bytes) != 0) {
                std::fprintf(stderr, "Verification mismatch at shard %" PRIu32 "!\n", idx);
                return 1;
            }
        }

        std::printf("cpp_example: (%" PRIu32 "+%" PRIu32 ") x %zu B via %s (%s) — 200 lost data shards recovered & verified!\n",
                    K, R, shard_bytes, cheetah::engine_name(plan.engine()), plan.engine_detail());
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "cpp_example failed: %s\n", ex.what());
        return 1;
    }
}
