// Multi-threaded reusable plan example across 1..N pinned worker threads.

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
    const uint32_t K = 3072;           // Original shards
    const uint32_t R = 1024;           // Recovery shards (N = 4096)
    const size_t shard_bytes = 16384;  // 16 KiB per shard (~64 MiB codeword)

    const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
    std::vector<uint32_t> thread_counts = {1u};
    if (hw >= 4u) thread_counts.push_back(4u);
    if (hw >= 16u) thread_counts.push_back(16u);

    cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * shard_bytes);
    cheetah::AlignedBuffer rec_slab(static_cast<size_t>(R) * shard_bytes);
    cheetah::AlignedBuffer out_slab(static_cast<size_t>(K) * shard_bytes);

    std::vector<const uint8_t*> orig_ptrs(K);
    std::vector<uint8_t*> rec_ptrs(R);
    std::vector<uint8_t*> out_ptrs(K);
    for (uint32_t i = 0; i < K; ++i) {
        uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * shard_bytes;
        for (size_t b = 0; b < shard_bytes; ++b) {
            p[b] = static_cast<uint8_t>(((i * 97u) ^ (b * 29u) ^ 0x5Au) & 0xFFu);
        }
        orig_ptrs[i] = p;
        out_ptrs[i] = out_slab.data() + static_cast<size_t>(i) * shard_bytes;
    }
    for (uint32_t r = 0; r < R; ++r) {
        rec_ptrs[r] = rec_slab.data() + static_cast<size_t>(r) * shard_bytes;
    }

    // Erase 1024 data shards (maximum recoverable data loss).
    std::vector<const uint8_t*> dec_orig = orig_ptrs;
    std::vector<const uint8_t*> dec_rec(R);
    for (uint32_t i = 0; i < R; ++i) dec_orig[i * 3u] = nullptr;
    for (uint32_t r = 0; r < R; ++r) dec_rec[r] = rec_ptrs[r];

    const double goodput_gb = static_cast<double>(static_cast<size_t>(K) * shard_bytes) / 1e9;
    const double wire_gb = static_cast<double>(static_cast<size_t>(K + R) * shard_bytes) / 1e9;

    for (uint32_t nt : thread_counts) {
        cheetah::Options opts{};
        opts.engine = CHEETAH_ENGINE_AUTO;
        opts.num_threads = nt;

        cheetah::Codec codec(K, R, shard_bytes, opts);
        cheetah::Workspace ws = codec.make_workspace(shard_bytes);

        // Warmup iteration before timing to fault pages and wake worker threads.
        if (const auto rc = codec.encode(shard_bytes, orig_ptrs, rec_ptrs, ws);
            rc != CHEETAH_SUCCESS) {
            std::fprintf(stderr, "warmup encode(%uT) failed: %s\n", nt, cheetah::result_string(rc));
            return 1;
        }
        if (const auto rc = codec.decode(shard_bytes, dec_orig, dec_rec, out_ptrs, ws);
            rc != CHEETAH_SUCCESS) {
            std::fprintf(stderr, "warmup decode(%uT) failed: %s\n", nt, cheetah::result_string(rc));
            return 1;
        }

        // Invalidate recovery outputs after warmup so the timed decode is verified fresh.
        std::memset(out_slab.data(), 0, out_slab.size());

        const auto t0 = std::chrono::steady_clock::now();
        if (const auto rc = codec.encode(shard_bytes, orig_ptrs, rec_ptrs, ws);
            rc != CHEETAH_SUCCESS) {
            std::fprintf(stderr, "encode(%" PRIu32 "T) failed: %s\n", nt, cheetah::result_string(rc));
            return 1;
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (const auto rc = codec.decode(shard_bytes, dec_orig, dec_rec, out_ptrs, ws);
            rc != CHEETAH_SUCCESS) {
            std::fprintf(stderr, "decode(%" PRIu32 "T) failed: %s\n", nt, cheetah::result_string(rc));
            return 1;
        }
        const auto t2 = std::chrono::steady_clock::now();

        for (uint32_t i = 0; i < R; ++i) {
            const uint32_t idx = i * 3u;
            if (std::memcmp(orig_ptrs[idx], out_ptrs[idx], shard_bytes) != 0) {
                std::fprintf(stderr, "Mismatch at shard %" PRIu32 " (%" PRIu32 "T)!\n", idx, nt);
                return 1;
            }
        }

        const double enc_s = std::max(1e-9, std::chrono::duration<double>(t1 - t0).count());
        const double dec_s = std::max(1e-9, std::chrono::duration<double>(t2 - t1).count());
        std::printf("[%2" PRIu32 "T] (%" PRIu32 "+%" PRIu32 ") x %zu B via %-18s [%s] | enc %.2f GB/s goodput (%.2f GB/s wire) | "
                    "dec %.2f GB/s goodput (%.2f GB/s wire) | verified\n",
                    codec.num_threads(), K, R, shard_bytes,
                    cheetah::engine_name(codec.engine()),
                    cheetah::isa_name(codec.isa()),
                    goodput_gb / enc_s, wire_gb / enc_s,
                    goodput_gb / dec_s, wire_gb / dec_s);
    }
    return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "multithreaded_example failed: %s\n", ex.what());
        return 1;
    }
}
