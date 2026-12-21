// Multi-threaded CHEETAH_2.0 C++20 example using include/cheetah.hpp.

#include "cheetah.hpp"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <exception>
#include <thread>
#include <vector>

int main() {
    try {
        const uint32_t K = 3072;
        const uint32_t R = 1024;
        const uint32_t N = K + R;
        const size_t shard_bytes = 16384;

        const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
        std::vector<uint32_t> thread_counts = {1u};
        if (hw >= 4u) thread_counts.push_back(4u);
        if (hw >= 16u) thread_counts.push_back(16u);

        cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * shard_bytes);
        cheetah::AlignedBuffer rec_slab(static_cast<size_t>(R) * shard_bytes);
        cheetah::AlignedBuffer out_slab(static_cast<size_t>(K) * shard_bytes);

        std::vector<const void*> orig_ptrs(K);
        std::vector<void*> rec_ptrs(R);
        std::vector<void*> shards(N);
        std::vector<uint8_t> erased(N, 0u);

        for (uint32_t i = 0; i < K; ++i) {
            uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * shard_bytes;
            for (size_t b = 0; b < shard_bytes; ++b) {
                p[b] = static_cast<uint8_t>(((i * 97u) ^ (b * 29u) ^ 0x5Au) & 0xFFu);
            }
            orig_ptrs[i] = p;
            shards[i] = p;
        }
        for (uint32_t r = 0; r < R; ++r) {
            uint8_t* p = rec_slab.data() + static_cast<size_t>(r) * shard_bytes;
            rec_ptrs[r] = p;
            shards[K + r] = p;
        }
        for (uint32_t i = 0; i < R; ++i) {
            const uint32_t idx = i * 3u;
            erased[idx] = 1u;
            shards[idx] = out_slab.data() + static_cast<size_t>(idx) * shard_bytes;
        }

        const double goodput_gb = static_cast<double>(static_cast<size_t>(K) * shard_bytes) / 1e9;
        const double wire_gb = static_cast<double>(static_cast<size_t>(N) * shard_bytes) / 1e9;

        for (uint32_t nt : thread_counts) {
            cheetah::Options opts{};
            opts.engine = CHEETAH_ENGINE_AUTO;
            opts.num_threads = nt;
            opts.hint_shard_bytes = static_cast<uint32_t>(shard_bytes);

            cheetah::Plan plan(K, R, opts);
            cheetah::Scratch ws = plan.make_scratch(shard_bytes, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER);

            if (const auto rc = plan.encode(shard_bytes, orig_ptrs.data(), rec_ptrs.data(), ws);
                rc != CHEETAH_SUCCESS) {
                std::fprintf(stderr, "warmup encode(%uT) failed: %s\n", nt, cheetah::result_string(rc));
                return 1;
            }
            if (const auto rc = plan.recover(shard_bytes, shards.data(), erased.data(), ws);
                rc != CHEETAH_SUCCESS) {
                std::fprintf(stderr, "warmup recover(%uT) failed: %s\n", nt, cheetah::result_string(rc));
                return 1;
            }

            std::memset(out_slab.data(), 0, out_slab.size());

            const auto t0 = std::chrono::steady_clock::now();
            if (const auto rc = plan.encode(shard_bytes, orig_ptrs.data(), rec_ptrs.data(), ws);
                rc != CHEETAH_SUCCESS) {
                return 1;
            }
            const auto t1 = std::chrono::steady_clock::now();
            if (const auto rc = plan.recover(shard_bytes, shards.data(), erased.data(), ws);
                rc != CHEETAH_SUCCESS) {
                return 1;
            }
            const auto t2 = std::chrono::steady_clock::now();

            for (uint32_t i = 0; i < R; ++i) {
                const uint32_t idx = i * 3u;
                if (std::memcmp(orig_ptrs[idx], shards[idx], shard_bytes) != 0) {
                    std::fprintf(stderr, "Mismatch at shard %" PRIu32 "!\n", idx);
                    return 1;
                }
            }

            const double enc_s = std::max(1e-9, std::chrono::duration<double>(t1 - t0).count());
            const double dec_s = std::max(1e-9, std::chrono::duration<double>(t2 - t1).count());
            std::printf("[%2" PRIu32 "T] (%" PRIu32 "+%" PRIu32 ") x %zu B via %-18s [%s] | enc %.2f GB/s goodput (%.2f GB/s wire) | "
                        "dec %.2f GB/s goodput (%.2f GB/s wire) | verified\n",
                        plan.num_threads(), K, R, shard_bytes,
                        cheetah::engine_name(plan.engine()),
                        cheetah::isa_name(plan.isa()),
                        goodput_gb / enc_s, wire_gb / enc_s,
                        goodput_gb / dec_s, wire_gb / dec_s);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "multithreaded_example failed: %s\n", ex.what());
        return 1;
    }
}
