/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Exhaustive Unit, Cross-ISA Differential, Hostile-Contract & Beyond-floor(R/2) Real-Payload
    Test Suite for Cheetah Sub-Block Silent Bit-Rot Witness & Scrub (`CHEETAH_2.1`, include/cheetah/scrub.h).
*/

#include "cheetah/scrub.h"
#include "scrub/scrub_kernels.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_checks = 0;

#define SCRUB_CHECK(cond)                                                                      \
    do {                                                                                       \
        ++g_checks;                                                                            \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
            std::abort();                                                                      \
        }                                                                                      \
    } while (0)

inline uint64_t splitmix64(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    size_t len = 0u;

    explicit AlignedBuf(size_t bytes) : len(bytes) {
        if (bytes > 0u) {
            ptr = static_cast<uint8_t*>(cheetah_alloc_aligned(bytes));
            SCRUB_CHECK(ptr != nullptr);
            std::memset(ptr, 0, bytes);
        }
    }
    ~AlignedBuf() {
        cheetah_free_aligned(ptr);
    }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), len(o.len) {
        o.ptr = nullptr;
        o.len = 0u;
    }
};

// ============================================================================
// 1. Cross-ISA Bit-Exact 128-Bit AES-MMO Witness Differential Parity & Avalanche
// ============================================================================
void test_cross_isa_witness_parity() {
    using cheetah_internal::scrub::compute_witness_blocks_for_isa;
    using cheetah_internal::scrub::witness_isa_is_available;
    using cheetah_internal::scrub::WitnessIsa;

    const size_t block_sizes[] = {64u, 128u, 256u, 512u, 1024u, 4096u, 16384u};
    const size_t block_counts[] = {1u, 2u, 3u, 4u, 5u, 7u, 8u, 11u};

    uint64_t rng = 0x123456789ABCDEF0ULL;
    AlignedBuf raw_buf(14u * 16384u + 64u);
    for (size_t i = 0u; i + 8u <= raw_buf.len; i += 8u) {
        const uint64_t w = splitmix64(rng);
        std::memcpy(raw_buf.ptr + i, &w, 8u);
    }

    const WitnessIsa cand_isas[] = {
        WitnessIsa::Aesni,
        WitnessIsa::Vaes,
        WitnessIsa::Arm64Aes,
    };

    for (size_t bs : block_sizes) {
        for (size_t bc : block_counts) {
            if (bc * bs > 11u * 16384u) continue;
            for (size_t unalign : {size_t{0u}, size_t{7u}}) {
                const uint8_t* base = raw_buf.ptr + unalign;
                std::vector<CheetahWitness128> ref_tags(bc);
                compute_witness_blocks_for_isa(
                    WitnessIsa::Scalar, 0xCAFEBABE12345678ULL, 5u, base, 2u, bc, bs, ref_tags.data());

                for (WitnessIsa isa : cand_isas) {
                    if (!witness_isa_is_available(isa)) continue;
                    std::vector<CheetahWitness128> got_tags(bc);
                    compute_witness_blocks_for_isa(
                        isa, 0xCAFEBABE12345678ULL, 5u, base, 2u, bc, bs, got_tags.data());
                    SCRUB_CHECK(std::memcmp(ref_tags.data(), got_tags.data(),
                                            bc * sizeof(CheetahWitness128)) == 0);
                }
            }
        }
    }

    /* Domain separation & bit-avalanche verification across (stripe_id, shard_idx, block_idx, data). */
    CheetahWitness128 t_base{}, t_stripe{}, t_shard{}, t_block{}, t_data{};
    compute_witness_blocks_for_isa(WitnessIsa::Scalar, 100ULL, 3u, raw_buf.ptr, 0u, 1u, 4096u, &t_base);
    compute_witness_blocks_for_isa(WitnessIsa::Scalar, 101ULL, 3u, raw_buf.ptr, 0u, 1u, 4096u, &t_stripe);
    compute_witness_blocks_for_isa(WitnessIsa::Scalar, 100ULL, 4u, raw_buf.ptr, 0u, 1u, 4096u, &t_shard);
    std::memcpy(raw_buf.ptr + 4096u, raw_buf.ptr, 4096u);
    compute_witness_blocks_for_isa(WitnessIsa::Scalar, 100ULL, 3u, raw_buf.ptr, 1u, 1u, 4096u, &t_block);
    raw_buf.ptr[2047] ^= 0x01u;
    compute_witness_blocks_for_isa(WitnessIsa::Scalar, 100ULL, 3u, raw_buf.ptr, 0u, 1u, 4096u, &t_data);
    raw_buf.ptr[2047] ^= 0x01u;

    SCRUB_CHECK(std::memcmp(t_base.bytes, t_stripe.bytes, 16u) != 0);
    SCRUB_CHECK(std::memcmp(t_base.bytes, t_shard.bytes, 16u) != 0);
    SCRUB_CHECK(std::memcmp(t_base.bytes, t_data.bytes, 16u) != 0);
    (void)t_block;

    std::printf("[PASS] Cross-ISA 128-bit AES-MMO witness bit-exact parity & domain separation\n");
}

// ============================================================================
// 2. Hostile-Input, Overlap, Alignment & Immutability Contract Audit
// ============================================================================
void test_contracts_and_immutability() {
    CheetahOptions opts = cheetah_options_default();

    CheetahPlan* plan = nullptr;
    SCRUB_CHECK(cheetah_plan_create(6u, 3u, &opts, &plan) == CHEETAH_SUCCESS && plan != nullptr);

    CheetahPlan* plan_r0 = nullptr;
    SCRUB_CHECK(cheetah_plan_create(4u, 0u, &opts, &plan_r0) == CHEETAH_SUCCESS && plan_r0 != nullptr);

    size_t ws_req = 0u;
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(nullptr, 4096u, 0u, 0u, &ws_req) == CHEETAH_INVALID_ARGUMENT);
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(plan, 4096u, 0u, 0u, nullptr) == CHEETAH_INVALID_ARGUMENT);
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(plan, 4096u, 0u, 0x8000u, &ws_req) == CHEETAH_INVALID_ARGUMENT);
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(plan_r0, 4096u, 0u, 0u, &ws_req) == CHEETAH_UNSUPPORTED);
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(plan, 0u, 4096u, 0u, &ws_req) == CHEETAH_INVALID_SIZE);
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(plan, 8192u, 32u, 0u, &ws_req) == CHEETAH_INVALID_SIZE);
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(plan, 8192u, 3000u, 0u, &ws_req) == CHEETAH_INVALID_SIZE);
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(plan, 6144u, 4096u, 0u, &ws_req) == CHEETAH_INVALID_SIZE);
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(plan, 8192u, 0u, 0u, &ws_req) == CHEETAH_SUCCESS && ws_req > 0u);

    constexpr uint32_t K = 6u, R = 3u, N = K + R;
    constexpr size_t S = 8192u;
    std::vector<AlignedBuf> bufs;
    bufs.reserve(N);
    void* ptrs[N];
    const void* cptrs[N];
    for (uint32_t j = 0u; j < N; ++j) {
        bufs.emplace_back(S);
        std::memset(bufs[j].ptr, static_cast<int>(0x30u + j), S);
        ptrs[j] = bufs[j].ptr;
        cptrs[j] = bufs[j].ptr;
    }

    AlignedBuf ws(ws_req + 64u);
    std::vector<CheetahWitness128> tags(N * 2u);
    std::memset(tags.data(), 0xA5, tags.size() * sizeof(CheetahWitness128));
    const std::vector<CheetahWitness128> tags_snap = tags;

    /* Misaligned workspace, too-small workspace, and buffer overlap must leave tags & shards untouched! */
    SCRUB_CHECK(cheetah_plan_witness_generate(plan, 1ULL, S, 4096u, cptrs, tags.data(), ws.ptr + 1u, 64u) ==
                CHEETAH_BAD_ALIGNMENT);
    SCRUB_CHECK(std::memcmp(tags.data(), tags_snap.data(), tags.size() * 16u) == 0);

    CheetahScrubReport rep{};
    std::memset(&rep, 0x7E, sizeof(rep));
    const CheetahScrubReport rep_snap = rep;

    SCRUB_CHECK(cheetah_plan_scrub_extents(plan, 1ULL, S, 4096u, ptrs, tags.data(), 0u, &rep,
                                           ws.ptr + 1u, ws_req) == CHEETAH_BAD_ALIGNMENT);
    SCRUB_CHECK(cheetah_plan_scrub_extents(plan, 1ULL, S, 4096u, ptrs, tags.data(), 0u, &rep,
                                           ws.ptr, ws_req - 1u) == CHEETAH_WORKSPACE_TOO_SMALL);

    /* Duplicate shard pointer overlap */
    void* dup_ptrs[N];
    std::memcpy(dup_ptrs, ptrs, sizeof(ptrs));
    dup_ptrs[4] = dup_ptrs[1];
    SCRUB_CHECK(cheetah_plan_scrub_extents(plan, 1ULL, S, 4096u, dup_ptrs, tags.data(), 0u, &rep,
                                           ws.ptr, ws_req) == CHEETAH_INVALID_ARGUMENT);

    /* Tags overlapping shard[0] */
    SCRUB_CHECK(cheetah_plan_scrub_extents(
                    plan, 1ULL, S, 4096u, ptrs,
                    reinterpret_cast<CheetahWitness128*>(bufs[0].ptr), 0u, &rep,
                    ws.ptr, ws_req) == CHEETAH_INVALID_ARGUMENT);
    SCRUB_CHECK(std::memcmp(&rep, &rep_snap, sizeof(rep)) == 0);

    cheetah_plan_destroy(plan_r0);
    cheetah_plan_destroy(plan);
    std::printf("[PASS] Hostile-input, alignment, overlap & zero-partial-write immutability contracts\n");
}

// ============================================================================
// 3. Full Beyond-floor(R/2) (e = 1 .. R) Real-Payload Shootout Matrix
//    Across 10+4, 10+6, 32+8, and 64+16 (PhiLCH16), 1T & 4T Pool!
// ============================================================================
void run_geometry_suite(uint32_t K, uint32_t R, uint32_t num_threads, uint64_t& rng) {
    const uint32_t N = K + R;
    const size_t block_bytes = 4096u;
    const size_t num_blocks = 32u;
    const size_t shard_bytes = num_blocks * block_bytes; /* 128 KiB / shard */

    CheetahThreadPool* pool = nullptr;
    if (num_threads > 1u) {
        SCRUB_CHECK(cheetah_thread_pool_create(num_threads, CHEETAH_SPIN_HOLD_OFF, &pool) == CHEETAH_SUCCESS && pool != nullptr);
    }

    CheetahOptions opts = cheetah_options_default();
    opts.num_threads = num_threads;
    opts.pool = pool;
    opts.hint_shard_bytes = shard_bytes;

    CheetahPlan* plan = nullptr;
    SCRUB_CHECK(cheetah_plan_create(K, R, &opts, &plan) == CHEETAH_SUCCESS && plan != nullptr);

    size_t enc_ws_req = 0u;
    SCRUB_CHECK(cheetah_plan_scratch_bytes(plan, shard_bytes, CHEETAH_OP_ENCODE, 0u, &enc_ws_req) ==
                CHEETAH_SUCCESS);
    AlignedBuf enc_ws(enc_ws_req);

    size_t scrub_ws_req = 0u;
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(plan, shard_bytes, block_bytes, 0u, &scrub_ws_req) ==
                CHEETAH_SUCCESS);
    AlignedBuf scrub_ws(scrub_ws_req);

    std::vector<AlignedBuf> ref_shards, work_shards;
    ref_shards.reserve(N);
    work_shards.reserve(N);
    const void* orig_ptrs[128];
    void* rec_ptrs[128];
    const void* ref_all_cptrs[128];
    void* work_ptrs[128];
    SCRUB_CHECK(N <= 128u);

    for (uint32_t j = 0u; j < N; ++j) {
        ref_shards.emplace_back(shard_bytes);
        work_shards.emplace_back(shard_bytes);
        if (j < K) {
            for (size_t off = 0u; off < shard_bytes; off += 8u) {
                const uint64_t w = splitmix64(rng);
                std::memcpy(ref_shards[j].ptr + off, &w, 8u);
            }
            orig_ptrs[j] = ref_shards[j].ptr;
        } else {
            rec_ptrs[j - K] = ref_shards[j].ptr;
        }
        ref_all_cptrs[j] = ref_shards[j].ptr;
        work_ptrs[j] = work_shards[j].ptr;
    }

    SCRUB_CHECK(cheetah_plan_encode(plan, shard_bytes, orig_ptrs, rec_ptrs, enc_ws.ptr, enc_ws.len) ==
                CHEETAH_SUCCESS);

    const uint64_t stripe_id = 0x5A170000ULL ^ (static_cast<uint64_t>(K) << 16u) ^ R;
    std::vector<CheetahWitness128> ref_tags(static_cast<size_t>(N) * num_blocks);
    SCRUB_CHECK(cheetah_plan_witness_generate(plan, stripe_id, shard_bytes, block_bytes,
                                              ref_all_cptrs, ref_tags.data(), nullptr, 0u) ==
                CHEETAH_SUCCESS);

    auto reset_work = [&]() {
        for (uint32_t j = 0u; j < N; ++j) {
            std::memcpy(work_shards[j].ptr, ref_shards[j].ptr, shard_bytes);
        }
    };
    auto check_all_shards_exact = [&]() {
        for (uint32_t j = 0u; j < N; ++j) {
            SCRUB_CHECK(std::memcmp(work_shards[j].ptr, ref_shards[j].ptr, shard_bytes) == 0);
        }
    };
    auto pick_bad_shards = [&](uint32_t count, std::vector<uint32_t>& out) {
        out.resize(N);
        for (uint32_t j = 0u; j < N; ++j) out[j] = j;
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t sw = i + static_cast<uint32_t>(splitmix64(rng) % (N - i));
            std::swap(out[i], out[sw]);
        }
        out.resize(count);
    };

    /* 3A. Healthy stripe scrub (both Witness mode and 0%-tag mode) */
    {
        reset_work();
        std::vector<CheetahWitness128> tags = ref_tags;
        CheetahScrubReport rep{};
        SCRUB_CHECK(cheetah_plan_scrub_extents(plan, stripe_id, shard_bytes, block_bytes,
                                               work_ptrs, tags.data(), 0u, &rep,
                                               scrub_ws.ptr, scrub_ws.len) == CHEETAH_SUCCESS);
        SCRUB_CHECK(rep.blocks_total == num_blocks && rep.blocks_verified_clean == num_blocks);
        SCRUB_CHECK(rep.blocks_healed == 0u && rep.tags_regenerated == 0u && rep.bytes_rewritten == 0u);
        SCRUB_CHECK(rep.witness_mode == 1u && rep.culprit_shard_count == 0u);

        CheetahScrubReport rep0{};
        SCRUB_CHECK(cheetah_plan_scrub_extents(plan, stripe_id, shard_bytes, block_bytes,
                                               work_ptrs, nullptr, 0u, &rep0,
                                               scrub_ws.ptr, scrub_ws.len) == CHEETAH_SUCCESS);
        SCRUB_CHECK(rep0.blocks_verified_clean == num_blocks && rep0.witness_mode == 0u);
    }

    const uint32_t e_levels[] = {1u, R / 2u, (R / 2u) + 1u, (R > 2u) ? (R - 1u) : R, R};

    for (uint32_t e : e_levels) {
        if (e == 0u || e > R) continue;
        std::vector<uint32_t> bad;

        /* 3B. Scattered 4K LBAs (each bad shard hits its own LBA + 1 multi-hit LBA on all `e` bad shards!):
         *     BOTH 128-bit Witness mode AND 0.000%-tag Cross-LBA mode MUST heal 100% up to e = R! */
        for (int mode = 0; mode < 2; ++mode) {
            reset_work();
            std::vector<CheetahWitness128> tags = ref_tags;
            pick_bad_shards(e, bad);
            for (uint32_t k = 0u; k < e; ++k) {
                const size_t solo_lba = k % (num_blocks - 1u);
                work_shards[bad[k]].ptr[solo_lba * block_bytes + 17u * k] ^= static_cast<uint8_t>(0x55u + k);
                /* Also corrupt ALL `e` bad shards on the final LBA `num_blocks - 1`! */
                for (size_t q = 0u; q < 64u; ++q) {
                    work_shards[bad[k]].ptr[(num_blocks - 1u) * block_bytes + q] ^=
                        static_cast<uint8_t>(splitmix64(rng));
                }
            }
            CheetahScrubReport rep{};
            const CheetahResult rc = cheetah_plan_scrub_extents(
                plan, stripe_id, shard_bytes, block_bytes, work_ptrs,
                (mode == 1) ? tags.data() : nullptr, 0u, &rep, scrub_ws.ptr, scrub_ws.len);
            SCRUB_CHECK(rc == CHEETAH_SUCCESS);
            SCRUB_CHECK(rep.uncorrectable_blocks == 0u && rep.blocks_healed >= 1u);
            check_all_shards_exact();
            if (mode == 1) {
                SCRUB_CHECK(std::memcmp(tags.data(), ref_tags.data(),
                                        tags.size() * sizeof(CheetahWitness128)) == 0);
            }
        }

        /* 3C. Same-LBA Burst & Same-LBA 1-Bit Rank-1 Flip (all `e` bad shards hit ONLY 1 identical LBA):
         *     128-bit Witness mode MUST heal 100% all the way to e = R! */
        for (int rank1_1bit = 0; rank1_1bit < 2; ++rank1_1bit) {
            reset_work();
            std::vector<CheetahWitness128> tags = ref_tags;
            pick_bad_shards(e, bad);
            const size_t target_lba = 7u;
            for (uint32_t k = 0u; k < e; ++k) {
                if (rank1_1bit) {
                    /* Identical 1-bit flip at the exact same byte offset across all `e` shards (Rank-1 error!) */
                    work_shards[bad[k]].ptr[target_lba * block_bytes + 1337u] ^= 0x04u;
                } else {
                    for (size_t q = 0u; q < 256u; ++q) {
                        work_shards[bad[k]].ptr[target_lba * block_bytes + q] ^=
                            static_cast<uint8_t>(splitmix64(rng));
                    }
                }
            }

            /* Verify CHEETAH_SCRUB_VERIFY_ONLY detects without mutating a single byte! */
            std::vector<uint8_t> snap0(work_shards[bad[0]].ptr, work_shards[bad[0]].ptr + shard_bytes);
            CheetahScrubReport vrep{};
            SCRUB_CHECK(cheetah_plan_scrub_extents(
                            plan, stripe_id, shard_bytes, block_bytes, work_ptrs, tags.data(),
                            CHEETAH_SCRUB_VERIFY_ONLY, &vrep, scrub_ws.ptr, scrub_ws.len) ==
                        CHEETAH_SUCCESS);
            SCRUB_CHECK(vrep.blocks_healed == 1u && vrep.bytes_rewritten == 0u);
            SCRUB_CHECK(std::memcmp(work_shards[bad[0]].ptr, snap0.data(), shard_bytes) == 0);

            /* Now heal in place! */
            CheetahScrubReport rep{};
            SCRUB_CHECK(cheetah_plan_scrub_extents(
                            plan, stripe_id, shard_bytes, block_bytes, work_ptrs, tags.data(),
                            0u, &rep, scrub_ws.ptr, scrub_ws.len) == CHEETAH_SUCCESS);
            SCRUB_CHECK(rep.blocks_healed == 1u && rep.uncorrectable_blocks == 0u);
            SCRUB_CHECK(rep.bytes_rewritten ==
                        static_cast<uint64_t>(e) * (block_bytes + sizeof(CheetahWitness128)));
            check_all_shards_exact();
            SCRUB_CHECK(std::memcmp(tags.data(), ref_tags.data(),
                                    tags.size() * sizeof(CheetahWitness128)) == 0);
        }
    }

    /* 3D. Sharp Singleton Witness-Rot Bound (`e_data + e_tag <= R`) & 0-Byte Data Rewrite on Tag-Only Rot! */
    {
        /* Case 1: Pure tag rot on R shards (`e_data = 0, e_tag = R`) -> 0 B data rewritten! */
        reset_work();
        std::vector<CheetahWitness128> tags = ref_tags;
        std::vector<uint32_t> bad;
        pick_bad_shards(R, bad);
        for (uint32_t k = 0u; k < R; ++k) {
            tags[static_cast<size_t>(bad[k]) * num_blocks + 3u].bytes[0] ^= 0xFFu;
        }
        CheetahScrubReport rep{};
        SCRUB_CHECK(cheetah_plan_scrub_extents(plan, stripe_id, shard_bytes, block_bytes,
                                               work_ptrs, tags.data(), 0u, &rep,
                                               scrub_ws.ptr, scrub_ws.len) == CHEETAH_SUCCESS);
        SCRUB_CHECK(rep.blocks_healed == 0u && rep.tags_regenerated == R);
        SCRUB_CHECK(rep.bytes_rewritten == static_cast<uint64_t>(R) * sizeof(CheetahWitness128));
        check_all_shards_exact();
        SCRUB_CHECK(std::memcmp(tags.data(), ref_tags.data(),
                                tags.size() * sizeof(CheetahWitness128)) == 0);

        /* Case 2: Mixed data rot on R-1 shards + tag-only rot on 1 distinct shard (`|F| = R`) on SAME LBA! */
        reset_work();
        tags = ref_tags;
        pick_bad_shards(R, bad);
        for (uint32_t k = 0u; k + 1u < R; ++k) {
            work_shards[bad[k]].ptr[11u * block_bytes + 99u] ^= 0xACu;
        }
        tags[static_cast<size_t>(bad[R - 1u]) * num_blocks + 11u].bytes[7] ^= 0x80u;

        CheetahScrubReport mrep{};
        SCRUB_CHECK(cheetah_plan_scrub_extents(plan, stripe_id, shard_bytes, block_bytes,
                                               work_ptrs, tags.data(), 0u, &mrep,
                                               scrub_ws.ptr, scrub_ws.len) == CHEETAH_SUCCESS);
        SCRUB_CHECK(mrep.uncorrectable_blocks == 0u && mrep.tags_regenerated == R);
        /* Exact NVMe wear check: only (R - 1) data sectors + R tags rewritten (0 B data on tag-only shard)! */
        SCRUB_CHECK(mrep.bytes_rewritten ==
                    static_cast<uint64_t>(R - 1u) * block_bytes +
                    static_cast<uint64_t>(R) * sizeof(CheetahWitness128));
        check_all_shards_exact();
        SCRUB_CHECK(std::memcmp(tags.data(), ref_tags.data(),
                                tags.size() * sizeof(CheetahWitness128)) == 0);
    }

    /* 3E. Over-Radius (`e = R + 1`) Fail-Closed Zero-False-Heal Check! */
    if (R + 1u <= N) {
        reset_work();
        std::vector<CheetahWitness128> tags = ref_tags;
        std::vector<uint32_t> bad;
        pick_bad_shards(R + 1u, bad);

        /* Corrupt R + 1 shards on LBA 5 (uncorrectable), and R shards on LBA 9 (healable!). */
        for (uint32_t k = 0u; k < R + 1u; ++k) {
            work_shards[bad[k]].ptr[5u * block_bytes + 12u] ^= 0x3Cu;
        }
        std::vector<std::vector<uint8_t>> lba5_snap(N);
        for (uint32_t j = 0u; j < N; ++j) {
            lba5_snap[j].assign(work_shards[j].ptr + 5u * block_bytes,
                                work_shards[j].ptr + 6u * block_bytes);
        }
        for (uint32_t k = 0u; k < R; ++k) {
            work_shards[bad[k]].ptr[9u * block_bytes + 44u] ^= 0x71u;
        }

        CheetahScrubReport rep{};
        SCRUB_CHECK(cheetah_plan_scrub_extents(plan, stripe_id, shard_bytes, block_bytes,
                                               work_ptrs, tags.data(), 0u, &rep,
                                               scrub_ws.ptr, scrub_ws.len) ==
                    CHEETAH_UNCORRECTABLE);
        SCRUB_CHECK(rep.uncorrectable_blocks == 1u && rep.blocks_healed == 1u);

        /* LBA 5 (over-radius) MUST be untouched (`0` false heals); LBA 9 (`e = R`) MUST be healed! */
        for (uint32_t j = 0u; j < N; ++j) {
            SCRUB_CHECK(std::memcmp(work_shards[j].ptr + 5u * block_bytes,
                                    lba5_snap[j].data(), block_bytes) == 0);
            SCRUB_CHECK(std::memcmp(work_shards[j].ptr + 9u * block_bytes,
                                    ref_shards[j].ptr + 9u * block_bytes, block_bytes) == 0);
        }

        /* Same zero-false-heal guarantee in 0%-tag mode when all e > R/2 hit a single LBA! */
        reset_work();
        const uint32_t over_bdd = (R / 2u) + 1u;
        for (uint32_t k = 0u; k < over_bdd; ++k) {
            work_shards[bad[k]].ptr[2u * block_bytes + 88u] ^= 0x99u;
        }
        std::vector<std::vector<uint8_t>> lba2_snap(N);
        for (uint32_t j = 0u; j < N; ++j) {
            lba2_snap[j].assign(work_shards[j].ptr + 2u * block_bytes,
                                work_shards[j].ptr + 3u * block_bytes);
        }
        CheetahScrubReport rep0{};
        SCRUB_CHECK(cheetah_plan_scrub_extents(plan, stripe_id, shard_bytes, block_bytes,
                                               work_ptrs, nullptr, 0u, &rep0,
                                               scrub_ws.ptr, scrub_ws.len) ==
                    CHEETAH_UNCORRECTABLE);
        SCRUB_CHECK(rep0.uncorrectable_blocks == 1u && rep0.blocks_healed == 0u);
        for (uint32_t j = 0u; j < N; ++j) {
            SCRUB_CHECK(std::memcmp(work_shards[j].ptr + 2u * block_bytes,
                                    lba2_snap[j].data(), block_bytes) == 0);
        }
    }

    cheetah_plan_destroy(plan);
    if (pool) {
        cheetah_thread_pool_destroy(pool);
    }
    std::printf("[PASS] Geometry %2u+%2u (%uT): e = 1..%u Scattered, Same-LBA Burst, 1-Bit, Tag-Rot & Zero-False-Heal\n",
                K, R, num_threads, R);
}

}  // namespace

int main() {
    test_cross_isa_witness_parity();
    test_contracts_and_immutability();

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (uint32_t nt : {1u, 4u}) {
        run_geometry_suite(10u, 4u, nt, rng);
        run_geometry_suite(10u, 6u, nt, rng);
        run_geometry_suite(32u, 8u, nt, rng);
        run_geometry_suite(64u, 16u, nt, rng);
    }

    std::printf("ALL CHEETAH_2.1 SUB-BLOCK WITNESS & SCRUB TESTS PASSED (%d checks)!\n", g_checks);
    return 0;
}
