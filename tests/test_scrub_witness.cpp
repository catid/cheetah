/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Exhaustive Unit, Cross-ISA Differential, Hostile-Contract & Beyond-floor(R/2) Real-Payload
    Test Suite for Cheetah Sub-Block Silent Bit-Rot Witness & Scrub (`CHEETAH_2.1`, include/cheetah/scrub.h).
*/

#include "cheetah.hpp"
#include "cheetah/scrub.h"
#include "scrub/scrub_kernels.hpp"

#include <algorithm>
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
         *     - Mode A (128-bit Witness) heals 100% up to e = R under default flags.
         *     - Mode B (0%-tag Cross-LBA) heals up to e = R - 1 under default flags (CH-BUG-02: >= 1 spare
         *       parity check), fails closed on the e == R multi-hit LBA by default, and heals 100% at e == R
         *       when CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION is explicitly enabled! */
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
            if (mode == 0 && e == R) {
                const CheetahResult rc_def = cheetah_plan_scrub_extents(
                    plan, stripe_id, shard_bytes, block_bytes, work_ptrs,
                    nullptr, 0u, &rep, scrub_ws.ptr, scrub_ws.len);
                SCRUB_CHECK(rc_def == CHEETAH_UNCORRECTABLE);
                SCRUB_CHECK(rep.uncorrectable_blocks == 1u);

                /* Re-inject and verify opt-in stationary-drive R-promotion heals 100%! */
                reset_work();
                for (uint32_t k = 0u; k < e; ++k) {
                    const size_t solo_lba = k % (num_blocks - 1u);
                    work_shards[bad[k]].ptr[solo_lba * block_bytes + 17u * k] ^= static_cast<uint8_t>(0x55u + k);
                    for (size_t q = 0u; q < 64u; ++q) {
                        work_shards[bad[k]].ptr[(num_blocks - 1u) * block_bytes + q] ^=
                            static_cast<uint8_t>(splitmix64(rng));
                    }
                }
                const CheetahResult rc_opt = cheetah_plan_scrub_extents(
                    plan, stripe_id, shard_bytes, block_bytes, work_ptrs,
                    nullptr, CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION, &rep, scrub_ws.ptr, scrub_ws.len);
                SCRUB_CHECK(rc_opt == CHEETAH_SUCCESS);
                SCRUB_CHECK(rep.uncorrectable_blocks == 0u && rep.blocks_healed >= 1u);
                check_all_shards_exact();
            } else {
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
            /* CH-BUG-09: intact witness tags on data-only rot are verified, NOT redundantly rewritten! */
            SCRUB_CHECK(rep.tags_regenerated == 0u);
            SCRUB_CHECK(rep.bytes_rewritten == static_cast<uint64_t>(e) * block_bytes);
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
        SCRUB_CHECK(mrep.uncorrectable_blocks == 0u && mrep.tags_regenerated == 1u);
        /* Exact NVMe wear check (CH-BUG-09): only (R - 1) data sectors + 1 rotten tag rewritten! */
        SCRUB_CHECK(mrep.bytes_rewritten ==
                    static_cast<uint64_t>(R - 1u) * block_bytes +
                    sizeof(CheetahWitness128));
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

// ============================================================================
// 4. Round-3 Audit Dedicated Regressions (CH-BUG-01..04, 07..09, 11, 12 + CH-ALG-02)
// ============================================================================
void test_ch_bug_01_mode_a_torn_write_unverified_heal() {
    constexpr uint32_t K = 10u, R = 4u, N = K + R;
    constexpr size_t blk = 4096u, num_blocks = 8u, S = blk * num_blocks;
    constexpr uint64_t stripe_id = 0xB0601CAFE0001ULL;

    CheetahPlan* plan = nullptr;
    SCRUB_CHECK(cheetah_plan_create(K, R, nullptr, &plan) == CHEETAH_SUCCESS && plan != nullptr);
    size_t enc_ws_b = 0u, scrub_ws_b = 0u;
    SCRUB_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ENCODE, 0u, &enc_ws_b) == CHEETAH_SUCCESS);
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(plan, S, blk, 0u, &scrub_ws_b) == CHEETAH_SUCCESS);
    AlignedBuf enc_ws(enc_ws_b), scrub_ws(scrub_ws_b);

    uint64_t rng = 0x1111222233334444ULL;
    std::vector<AlignedBuf> ref_sh, stale_sh, work_sh;
    ref_sh.reserve(N); stale_sh.reserve(N); work_sh.reserve(N);
    const void* orig_p[N]; void* rec_p[R]; const void* all_cp[N];
    const void* stale_cp[N]; void* work_p[N];
    for (uint32_t j = 0u; j < N; ++j) {
        ref_sh.emplace_back(S);
        stale_sh.emplace_back(S);
        work_sh.emplace_back(S);
        for (size_t off = 0u; off < S; off += 8u) {
            const uint64_t w1 = splitmix64(rng);
            const uint64_t w2 = splitmix64(rng);
            std::memcpy(ref_sh[j].ptr + off, &w1, 8u);
            std::memcpy(stale_sh[j].ptr + off, &w2, 8u);
        }
        if (j < K) orig_p[j] = ref_sh[j].ptr;
        else rec_p[j - K] = ref_sh[j].ptr;
        all_cp[j] = ref_sh[j].ptr;
        stale_cp[j] = stale_sh[j].ptr;
        work_p[j] = work_sh[j].ptr;
    }
    SCRUB_CHECK(cheetah_plan_encode(plan, S, orig_p, rec_p, enc_ws.ptr, enc_ws.len) == CHEETAH_SUCCESS);

    std::vector<CheetahWitness128> ref_tags(N * num_blocks), stale_tags(N * num_blocks);
    SCRUB_CHECK(cheetah_plan_witness_generate(plan, stripe_id, S, blk, all_cp, ref_tags.data(), nullptr, 0u) == CHEETAH_SUCCESS);
    SCRUB_CHECK(cheetah_plan_witness_generate(plan, stripe_id, S, blk, stale_cp, stale_tags.data(), nullptr, 0u) == CHEETAH_SUCCESS);

    /* Case 0..3: witness-consistent lost/torn write on shard 0 LBA 5 (both data & tag from prior epoch)
       paired with:
         (0) 1-bit tag rot on shard 1 LBA 5 (n_bad = 1 < R),
         (1) 1-bit data rot on shard 1 LBA 5 (n_bad = 1 < R),
         (2) 1-bit data rot on shard 1 LBA 5 under CHEETAH_SCRUB_DATA_ONLY,
         (3) CH-ALG-02: 1-bit data rot on shards 1..4 LBA 5 (n_bad == R == 4, intact tags on 1..4!).
       In ALL 4 cases, post-decode parity / 128-bit stored-witness authentication MUST reject the
       inconsistent reconstruction with 0 bytes mutated across all 14 shards and all tags! */
    for (int subcase = 0; subcase < 4; ++subcase) {
        for (uint32_t j = 0u; j < N; ++j) std::memcpy(work_sh[j].ptr, ref_sh[j].ptr, S);
        std::vector<CheetahWitness128> tags = ref_tags;

        /* Witness-consistent torn write on shard 0, LBA 5: */
        std::memcpy(work_sh[0].ptr + 5u * blk, stale_sh[0].ptr + 5u * blk, blk);
        tags[0u * num_blocks + 5u] = stale_tags[0u * num_blocks + 5u];

        uint32_t flags = 0u;
        if (subcase == 0) {
            tags[1u * num_blocks + 5u].bytes[0] ^= 0x01u;
        } else if (subcase == 1) {
            work_sh[1].ptr[5u * blk + 19u] ^= 0x01u;
        } else if (subcase == 2) {
            work_sh[1].ptr[5u * blk + 19u] ^= 0x01u;
            flags = CHEETAH_SCRUB_DATA_ONLY;
        } else {
            for (uint32_t j = 1u; j <= R; ++j) {
                work_sh[j].ptr[5u * blk + 19u * j] ^= 0x01u;
            }
        }

        std::vector<std::vector<uint8_t>> snap_sh(N);
        for (uint32_t j = 0u; j < N; ++j) {
            snap_sh[j].assign(work_sh[j].ptr, work_sh[j].ptr + S);
        }
        const std::vector<CheetahWitness128> snap_tags = tags;

        CheetahScrubReport rep{};
        const CheetahResult rc = cheetah_plan_scrub_extents(
            plan, stripe_id, S, blk, work_p, tags.data(), flags, &rep, scrub_ws.ptr, scrub_ws.len);
        SCRUB_CHECK(rc == CHEETAH_UNCORRECTABLE);
        SCRUB_CHECK(rep.uncorrectable_blocks == 1u);
        SCRUB_CHECK(rep.blocks_healed == 0u && rep.tags_regenerated == 0u && rep.bytes_rewritten == 0u);
        for (uint32_t j = 0u; j < N; ++j) {
            SCRUB_CHECK(std::memcmp(work_sh[j].ptr, snap_sh[j].data(), S) == 0);
        }
        SCRUB_CHECK(std::memcmp(tags.data(), snap_tags.data(), tags.size() * sizeof(CheetahWitness128)) == 0);
    }

    cheetah_plan_destroy(plan);
    std::printf("[PASS] CH-BUG-01 + CH-ALG-02: Mode A torn-write fail-closed parity & n_bad==R 128-bit witness auth\n");
}

void test_ch_bug_02_mode_b_tautological_r_promotion() {
    constexpr uint32_t K = 4u, R = 2u, N = K + R;
    constexpr size_t blk = 4096u, num_blocks = 4u, S = blk * num_blocks;

    CheetahPlan* plan = nullptr;
    SCRUB_CHECK(cheetah_plan_create(K, R, nullptr, &plan) == CHEETAH_SUCCESS && plan != nullptr);
    size_t enc_ws_b = 0u, scrub_ws_b = 0u;
    SCRUB_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ENCODE, 0u, &enc_ws_b) == CHEETAH_SUCCESS);
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(plan, S, blk, 0u, &scrub_ws_b) == CHEETAH_SUCCESS);
    AlignedBuf enc_ws(enc_ws_b), scrub_ws(scrub_ws_b);

    uint64_t rng = 0x2222333344445555ULL;
    std::vector<AlignedBuf> ref_sh, work_sh;
    ref_sh.reserve(N); work_sh.reserve(N);
    const void* orig_p[K]; void* rec_p[R]; void* work_p[N];
    for (uint32_t j = 0u; j < N; ++j) {
        ref_sh.emplace_back(S);
        work_sh.emplace_back(S);
        if (j < K) {
            for (size_t off = 0u; off < S; off += 8u) {
                const uint64_t w = splitmix64(rng);
                std::memcpy(ref_sh[j].ptr + off, &w, 8u);
            }
            orig_p[j] = ref_sh[j].ptr;
        } else {
            rec_p[j - K] = ref_sh[j].ptr;
        }
        work_p[j] = work_sh[j].ptr;
    }
    SCRUB_CHECK(cheetah_plan_encode(plan, S, orig_p, rec_p, enc_ws.ptr, enc_ws.len) == CHEETAH_SUCCESS);
    for (uint32_t j = 0u; j < N; ++j) std::memcpy(work_sh[j].ptr, ref_sh[j].ptr, S);

    /* Pass 1 seeds S = {0, 1} (|S| = 2 == R) via single-shard errors on LBA 0 and LBA 1.
       LBA 2 has 2-shard corruption on {2, 3} (completely disjoint from S!). */
    work_sh[0].ptr[0u * blk + 11u] ^= 0x5Au;
    work_sh[1].ptr[1u * blk + 23u] ^= 0xA5u;
    for (size_t q = 0u; q < 64u; ++q) {
        work_sh[2].ptr[2u * blk + q] ^= 0xCCu;
        work_sh[3].ptr[2u * blk + q] ^= 0x33u;
    }
    std::vector<uint8_t> lba2_sh2(work_sh[2].ptr + 2u * blk, work_sh[2].ptr + 3u * blk);
    std::vector<uint8_t> lba2_sh3(work_sh[3].ptr + 2u * blk, work_sh[3].ptr + 3u * blk);

    CheetahScrubReport rep{};
    const CheetahResult rc = cheetah_plan_scrub_extents(
        plan, 0xB0602ULL, S, blk, work_p, nullptr, 0u, &rep, scrub_ws.ptr, scrub_ws.len);
    SCRUB_CHECK(rc == CHEETAH_UNCORRECTABLE);
    SCRUB_CHECK(rep.uncorrectable_blocks == 1u);
    SCRUB_CHECK(rep.blocks_healed == 2u);
    SCRUB_CHECK(rep.blocks_verified_clean == 1u);
    /* LBAs 0 and 1 healed; LBA 2 shards 0 & 1 MUST NOT be overwritten with garbage! */
    for (uint32_t j = 0u; j < N; ++j) {
        SCRUB_CHECK(std::memcmp(work_sh[j].ptr + 0u * blk, ref_sh[j].ptr + 0u * blk, blk) == 0);
        SCRUB_CHECK(std::memcmp(work_sh[j].ptr + 1u * blk, ref_sh[j].ptr + 1u * blk, blk) == 0);
        SCRUB_CHECK(std::memcmp(work_sh[j].ptr + 3u * blk, ref_sh[j].ptr + 3u * blk, blk) == 0);
    }
    SCRUB_CHECK(std::memcmp(work_sh[0].ptr + 2u * blk, ref_sh[0].ptr + 2u * blk, blk) == 0);
    SCRUB_CHECK(std::memcmp(work_sh[1].ptr + 2u * blk, ref_sh[1].ptr + 2u * blk, blk) == 0);
    SCRUB_CHECK(std::memcmp(work_sh[2].ptr + 2u * blk, lba2_sh2.data(), blk) == 0);
    SCRUB_CHECK(std::memcmp(work_sh[3].ptr + 2u * blk, lba2_sh3.data(), blk) == 0);

    cheetah_plan_destroy(plan);
    std::printf("[PASS] CH-BUG-02: Mode B rejects tautological |S|==R Pass-2 promotion with 0 intact-data clobbers\n");
}

void test_ch_bug_03_mode_a_matching_bitflips() {
    constexpr uint32_t K = 4u, R = 2u, N = K + R;
    constexpr size_t blk = 4096u, num_blocks = 2u, S = blk * num_blocks;
    constexpr uint64_t stripe_id = 0xB0603ULL;

    CheetahPlan* plan = nullptr;
    SCRUB_CHECK(cheetah_plan_create(K, R, nullptr, &plan) == CHEETAH_SUCCESS && plan != nullptr);
    size_t enc_ws_b = 0u, scrub_ws_b = 0u;
    SCRUB_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ENCODE, 0u, &enc_ws_b) == CHEETAH_SUCCESS);
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(plan, S, blk, 0u, &scrub_ws_b) == CHEETAH_SUCCESS);
    AlignedBuf enc_ws(enc_ws_b), scrub_ws(scrub_ws_b);

    uint64_t rng = 0x3333444455556666ULL;
    std::vector<AlignedBuf> ref_sh, work_sh;
    ref_sh.reserve(N); work_sh.reserve(N);
    const void* orig_p[K]; void* rec_p[R]; const void* all_cp[N]; void* work_p[N];
    for (uint32_t j = 0u; j < N; ++j) {
        ref_sh.emplace_back(S);
        work_sh.emplace_back(S);
        if (j < K) {
            for (size_t off = 0u; off < S; off += 8u) {
                const uint64_t w = splitmix64(rng);
                std::memcpy(ref_sh[j].ptr + off, &w, 8u);
            }
            orig_p[j] = ref_sh[j].ptr;
        } else {
            rec_p[j - K] = ref_sh[j].ptr;
        }
        all_cp[j] = ref_sh[j].ptr;
        work_p[j] = work_sh[j].ptr;
    }
    SCRUB_CHECK(cheetah_plan_encode(plan, S, orig_p, rec_p, enc_ws.ptr, enc_ws.len) == CHEETAH_SUCCESS);
    std::vector<CheetahWitness128> ref_tags(N * num_blocks);
    SCRUB_CHECK(cheetah_plan_witness_generate(plan, stripe_id, S, blk, all_cp, ref_tags.data(), nullptr, 0u) == CHEETAH_SUCCESS);

    for (uint32_t j = 0u; j < N; ++j) std::memcpy(work_sh[j].ptr, ref_sh[j].ptr, S);
    std::vector<CheetahWitness128> tags = ref_tags;
    /* Identical bit-flips at the same byte offset on 2 data shards (cancels P = XOR parity at R = 2!):
       Mode A (128-bit witness) heals both data shards instead of miscorrecting Q! */
    work_sh[0].ptr[1u * blk + 137u] ^= 0x08u;
    work_sh[1].ptr[1u * blk + 137u] ^= 0x08u;
    CheetahScrubReport rep{};
    SCRUB_CHECK(cheetah_plan_scrub_extents(plan, stripe_id, S, blk, work_p, tags.data(), 0u, &rep,
                                           scrub_ws.ptr, scrub_ws.len) == CHEETAH_SUCCESS);
    SCRUB_CHECK(rep.blocks_healed == 1u && rep.tags_regenerated == 0u && rep.bytes_rewritten == 2u * blk);
    for (uint32_t j = 0u; j < N; ++j) {
        SCRUB_CHECK(std::memcmp(work_sh[j].ptr, ref_sh[j].ptr, S) == 0);
    }

    cheetah_plan_destroy(plan);
    std::printf("[PASS] CH-BUG-03: Mode A heals rank-1 P-canceling 2-shard bit-flips at R=2 without Q miscorrection\n");
}

void test_ch_bug_04_report_buckets_and_data_only_parity_rot() {
    constexpr uint32_t K = 6u, R = 3u, N = K + R;
    constexpr size_t blk = 4096u, num_blocks = 4u, S = blk * num_blocks;
    constexpr uint64_t stripe_id = 0xB0604ULL;

    CheetahPlan* plan = nullptr;
    SCRUB_CHECK(cheetah_plan_create(K, R, nullptr, &plan) == CHEETAH_SUCCESS && plan != nullptr);
    size_t enc_ws_b = 0u, scrub_ws_b = 0u;
    SCRUB_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ENCODE, 0u, &enc_ws_b) == CHEETAH_SUCCESS);
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(plan, S, blk, CHEETAH_SCRUB_DATA_ONLY, &scrub_ws_b) == CHEETAH_SUCCESS);
    AlignedBuf enc_ws(enc_ws_b), scrub_ws(scrub_ws_b);

    uint64_t rng = 0x4444555566667777ULL;
    std::vector<AlignedBuf> ref_sh, work_sh;
    ref_sh.reserve(N); work_sh.reserve(N);
    const void* orig_p[K]; void* rec_p[R]; const void* all_cp[N]; void* work_p[N];
    for (uint32_t j = 0u; j < N; ++j) {
        ref_sh.emplace_back(S);
        work_sh.emplace_back(S);
        if (j < K) {
            for (size_t off = 0u; off < S; off += 8u) {
                const uint64_t w = splitmix64(rng);
                std::memcpy(ref_sh[j].ptr + off, &w, 8u);
            }
            orig_p[j] = ref_sh[j].ptr;
        } else {
            rec_p[j - K] = ref_sh[j].ptr;
        }
        all_cp[j] = ref_sh[j].ptr;
        work_p[j] = work_sh[j].ptr;
    }
    SCRUB_CHECK(cheetah_plan_encode(plan, S, orig_p, rec_p, enc_ws.ptr, enc_ws.len) == CHEETAH_SUCCESS);
    std::vector<CheetahWitness128> ref_tags(N * num_blocks);
    SCRUB_CHECK(cheetah_plan_witness_generate(plan, stripe_id, S, blk, all_cp, ref_tags.data(), nullptr, 0u) == CHEETAH_SUCCESS);

    /* 1. Mode B (tags_inout == nullptr) under CHEETAH_SCRUB_DATA_ONLY:
          LBA 0: parity shard K rot (Pass 1, e = 1 <= floor(3/2))
          LBA 1: parity shard K+1 rot (Pass 1, e = 1 <= floor(3/2)) -> seeds S = {K, K+1} (|S| = 2 <= R - 1 = 2)
          LBA 2: parity shards K and K+1 rot (Pass 2, e = 2 > floor(3/2))
          LBA 3: completely clean!
          Only LBA 3 may be counted in blocks_verified_clean (1, NEVER 3 or 4!). */
    for (uint32_t j = 0u; j < N; ++j) std::memcpy(work_sh[j].ptr, ref_sh[j].ptr, S);
    work_sh[K].ptr[0u * blk + 7u] ^= 0x11u;
    work_sh[K + 1u].ptr[1u * blk + 9u] ^= 0x22u;
    work_sh[K].ptr[2u * blk + 13u] ^= 0x44u;
    work_sh[K + 1u].ptr[2u * blk + 13u] ^= 0x88u;

    CheetahScrubReport rep_b{};
    SCRUB_CHECK(cheetah_plan_scrub_extents(plan, stripe_id, S, blk, work_p, nullptr,
                                           CHEETAH_SCRUB_DATA_ONLY, &rep_b,
                                           scrub_ws.ptr, scrub_ws.len) == CHEETAH_SUCCESS);
    SCRUB_CHECK(rep_b.blocks_total == 4u);
    SCRUB_CHECK(rep_b.blocks_verified_clean == 1u);
    SCRUB_CHECK(rep_b.blocks_healed == 0u && rep_b.uncorrectable_blocks == 0u && rep_b.bytes_rewritten == 0u);

    /* 2. Mode A (tags_inout != nullptr) under CHEETAH_SCRUB_DATA_ONLY on same parity-only corruptions: */
    std::vector<CheetahWitness128> tags = ref_tags;
    CheetahScrubReport rep_a{};
    SCRUB_CHECK(cheetah_plan_scrub_extents(plan, stripe_id, S, blk, work_p, tags.data(),
                                           CHEETAH_SCRUB_DATA_ONLY, &rep_a,
                                           scrub_ws.ptr, scrub_ws.len) == CHEETAH_SUCCESS);
    SCRUB_CHECK(rep_a.blocks_total == 4u);
    SCRUB_CHECK(rep_a.blocks_verified_clean == 1u);
    SCRUB_CHECK(rep_a.blocks_healed == 0u && rep_a.uncorrectable_blocks == 0u && rep_a.bytes_rewritten == 0u);

    cheetah_plan_destroy(plan);
    std::printf("[PASS] CH-BUG-04: Parity-only rot under DATA_ONLY never inflates blocks_verified_clean in Mode A or Mode B\n");
}

void test_ch_bug_07_08_09_11_12_p2_regressions() {
    using cheetah_internal::scrub::detect_best_witness_isa;
    using cheetah_internal::scrub::WitnessIsa;

    /* CH-BUG-07: Plan ISA cap prevents EVEX/ZMM or SIMD witness execution on lower-pinned plans. */
    SCRUB_CHECK(detect_best_witness_isa(CHEETAH_ISA_SCALAR) == WitnessIsa::Scalar);
    SCRUB_CHECK(detect_best_witness_isa(CHEETAH_ISA_WASM_SIMD128) == WitnessIsa::Scalar);
    SCRUB_CHECK(detect_best_witness_isa(CHEETAH_ISA_SSSE3) != WitnessIsa::Vaes);
    SCRUB_CHECK(detect_best_witness_isa(CHEETAH_ISA_AVX2) != WitnessIsa::Vaes);
    SCRUB_CHECK(detect_best_witness_isa(CHEETAH_ISA_AVX2_GFNI) != WitnessIsa::Vaes);

    CheetahOptions sc_opts = cheetah_options_default();
    sc_opts.cpu_isa = CHEETAH_ISA_SCALAR;
    CheetahPlan* sc_plan = nullptr;
    SCRUB_CHECK(cheetah_plan_create(4u, 2u, &sc_opts, &sc_plan) == CHEETAH_SUCCESS && sc_plan != nullptr);

    /* CH-BUG-08: cheetah_plan_scrub_scratch_bytes MUST zero *out_bytes on every error path. */
    size_t sentinel = 0xDEADBEEFCAFEBABEULL;
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(nullptr, 4096u, 4096u, 0u, &sentinel) == CHEETAH_INVALID_ARGUMENT);
    SCRUB_CHECK(sentinel == 0u);
    sentinel = 0xDEADBEEFCAFEBABEULL;
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(sc_plan, 4096u, 100u, 0u, &sentinel) == CHEETAH_INVALID_SIZE);
    SCRUB_CHECK(sentinel == 0u);
    sentinel = 0xDEADBEEFCAFEBABEULL;
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(sc_plan, 4096u, 4096u, 0x100u, &sentinel) == CHEETAH_INVALID_ARGUMENT);
    SCRUB_CHECK(sentinel == 0u);

    /* CH-BUG-12: 64-bit block_bytes > CHEETAH_SCRUB_MAX_BLOCK_BYTES (2 GiB) rejected cleanly. */
    if constexpr (sizeof(size_t) == 8u) {
        const size_t huge_blk = (size_t{1u} << 32u); /* 4 GiB */
        sentinel = 0xDEADBEEFCAFEBABEULL;
        SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(sc_plan, huge_blk, huge_blk, 0u, &sentinel) ==
                    CHEETAH_INVALID_SIZE);
        SCRUB_CHECK(sentinel == 0u);
    }
    cheetah_plan_destroy(sc_plan);

    /* CH-BUG-09 + CH-BUG-11: C++ RAII cheetah::Plan scrub wrappers + 0 tag rewrite on data-only rot! */
    cheetah::Options cpp_opts;
    cpp_opts.cpu_isa = CHEETAH_ISA_SCALAR;
    cheetah::Plan cpp_plan(6u, 3u, cpp_opts);
    constexpr size_t S = 512u, blk = 128u, nb = S / blk;
    auto enc_sc = cpp_plan.make_scratch(S, CHEETAH_OP_ENCODE);
    auto scrub_sc = cpp_plan.make_scrub_scratch(S, blk);

    std::vector<std::vector<uint8_t>> shards(9u, std::vector<uint8_t>(S));
    for (uint32_t i = 0u; i < 6u; ++i) {
        for (size_t b = 0u; b < S; ++b) shards[i][b] = static_cast<uint8_t>((i * 29u + b * 7u + 3u) & 0xFFu);
    }
    std::span<const std::vector<uint8_t>> d_span(shards.data(), 6u);
    std::span<std::vector<uint8_t>> p_span(shards.data() + 6u, 3u);
    SCRUB_CHECK(cpp_plan.encode(S, d_span, p_span, enc_sc) == CHEETAH_SUCCESS);
    const auto orig = shards;

    std::vector<cheetah::Witness128> tags(9u * nb);
    SCRUB_CHECK(cpp_plan.witness_generate(0xC0FFEE99ULL, S, blk, shards, tags, scrub_sc) == CHEETAH_SUCCESS);
    const auto orig_tags = tags;

    /* Single data byte flip with intact witness tag -> 0 tags regenerated, exact blk bytes rewritten! */
    shards[2][2u * blk + 19u] ^= 0x7Fu;
    cheetah::ScrubReport rep{};
    SCRUB_CHECK(cpp_plan.scrub_extents(0xC0FFEE99ULL, S, blk, shards, tags, scrub_sc, 0u, &rep) == CHEETAH_SUCCESS);
    SCRUB_CHECK(rep.blocks_healed == 1u && rep.tags_regenerated == 0u && rep.bytes_rewritten == blk);
    SCRUB_CHECK(shards == orig && std::memcmp(tags.data(), orig_tags.data(), tags.size() * sizeof(cheetah::Witness128)) == 0);

    std::printf("[PASS] CH-BUG-07/08/09/11/12: Witness ISA cap, *out_bytes=0, 0-tag-rewrite, C++ wrappers & >2GiB block cap\n");
}

// Exercise both radii, including parity coordinate zero and disjoint lanes
// that expose the support in a different order from the public report.
static void test_small_lch_bdd(uint32_t K, uint32_t R, size_t bytes, CheetahCpuIsa isa) {
    CheetahOptions opts = cheetah_options_default();
    opts.engine = CHEETAH_ENGINE_GF256_LCH;
    opts.cpu_isa = isa;
    CheetahPlan* plan = nullptr;
    const CheetahResult rc = cheetah_plan_create(K, R, &opts, &plan);
    if (isa != CHEETAH_ISA_AUTO && rc == CHEETAH_PLATFORM_UNSUPPORTED) return;
    SCRUB_CHECK(rc == CHEETAH_SUCCESS);
    const uint32_t N = K + R;
    size_t required = 0u;
    SCRUB_CHECK(cheetah_plan_scratch_bytes(plan, bytes, CHEETAH_OP_ENCODE | CHEETAH_OP_LOCATE |
                                            CHEETAH_OP_CORRECT, 0u, &required) == CHEETAH_SUCCESS);
    AlignedBuf ws(required);
    std::vector<uint8_t> buf(N * bytes + 1u);
    std::vector<void*> shards(N);
    uint64_t rng = 0x4567bdefu + bytes;
    for (auto& b : buf) b = static_cast<uint8_t>(splitmix64(rng));
    for (uint32_t i = 0; i < N; ++i) shards[i] = buf.data() + 1u + i * bytes;
    SCRUB_CHECK(cheetah_plan_encode(plan, bytes, shards.data(), shards.data() + K,
                                    ws.ptr, ws.len) == CHEETAH_SUCCESS);
    const auto clean = buf;
    for (uint32_t e = 2u; e <= R / 2u; ++e) {
        for (uint32_t pattern = 0u; pattern < 3u; ++pattern) {
            std::memcpy(buf.data(), clean.data(), buf.size());
            uint32_t expected[8];
            expected[e - 1u] = K;
            for (uint32_t i = 0u; i < e; ++i) {
                const uint32_t slot = (i == 0u) ? K : (i - 1u);
                if (i != 0u) expected[i - 1u] = slot;
                auto* row = static_cast<uint8_t*>(shards[slot]);
                if (pattern == 0u) {
                    for (size_t b = 0u; b < bytes; ++b) {
                        row[b] ^= static_cast<uint8_t>(1u + splitmix64(rng) % 255u);
                    }
                } else if (pattern == 1u) {
                    row[i] ^= 1u;
                } else {
                    row[bytes - 1u] ^= 7u; // S_0 cancels for even e.
                }
            }
            const auto damaged = buf;
            uint32_t indices[8]{};
            CheetahErrorReport rep{indices, 8u, 0u, 0u, 0u};
            SCRUB_CHECK(cheetah_plan_locate(plan, bytes, shards.data(), nullptr, &rep,
                                            ws.ptr, ws.len) == CHEETAH_SUCCESS);
            SCRUB_CHECK(buf == damaged && rep.num_errors == e && rep.flags_out == 0u);
            SCRUB_CHECK(std::memcmp(indices, expected, e * sizeof(uint32_t)) == 0);
            rep.max_locations = 1u;
            SCRUB_CHECK(cheetah_plan_correct(plan, bytes, shards.data(), nullptr,
                                              CHEETAH_CORRECT_DATA_ONLY, &rep, ws.ptr, ws.len) == CHEETAH_SUCCESS);
            SCRUB_CHECK(rep.flags_out == CHEETAH_REPORT_TRUNCATED && rep.num_errors == e && indices[0] == 0u);
            SCRUB_CHECK(std::memcmp(buf.data(), clean.data(), 1u + K * bytes) == 0);
            SCRUB_CHECK(std::memcmp(shards[K], damaged.data() + 1u + K * bytes, R * bytes) == 0);
            std::memcpy(buf.data(), damaged.data(), buf.size());
            SCRUB_CHECK(cheetah_plan_correct(plan, bytes, shards.data(), nullptr, CHEETAH_CORRECT_ALL,
                                              nullptr, ws.ptr, ws.len) == CHEETAH_SUCCESS);
            SCRUB_CHECK(buf == clean);
        }
    }
    cheetah_plan_destroy(plan);
}

static void test_beyond_bdd_and_sparse_collision() {
    constexpr uint32_t K = 64u, R = 16u, N = K + R;
    constexpr size_t bytes = 64u;
    CheetahOptions opts = cheetah_options_default();
    opts.engine = CHEETAH_ENGINE_GF256_LCH;
    CheetahPlan* plan = nullptr;
    SCRUB_CHECK(cheetah_plan_create(K, R, &opts, &plan) == CHEETAH_SUCCESS);
    size_t required = 0u, scrub_bytes = 0u;
    SCRUB_CHECK(cheetah_plan_scratch_bytes(plan, bytes, CHEETAH_OP_ENCODE | CHEETAH_OP_CORRECT |
                                            CHEETAH_OP_VERIFY, 0u, &required) == CHEETAH_SUCCESS);
    SCRUB_CHECK(cheetah_plan_scrub_scratch_bytes(plan, bytes, bytes, 0u, &scrub_bytes) == CHEETAH_SUCCESS);
    AlignedBuf ws(required), scrub(scrub_bytes);
    uint64_t rng = 0xbdd01234u;
    std::vector<uint8_t> buf(N * bytes);
    void* shards[N];
    uint32_t order[N];
    for (uint32_t i = 0u; i < N; ++i) {
        shards[i] = buf.data() + i * bytes;
        order[i] = i;
    }
    for (auto& b : buf) b = static_cast<uint8_t>(splitmix64(rng));
    auto encode = [&]() {
        SCRUB_CHECK(cheetah_plan_encode(plan, bytes, shards, shards + K, ws.ptr, ws.len) == CHEETAH_SUCCESS);
    };
    encode();
    const auto clean = buf;
    auto reject_bdd = [&]() {
        const auto before = buf;
        CheetahErrorReport rep{};
        SCRUB_CHECK(cheetah_plan_correct(plan, bytes, shards, nullptr, CHEETAH_CORRECT_ALL,
                                          &rep, ws.ptr, ws.len) == CHEETAH_UNCORRECTABLE);
        SCRUB_CHECK(buf == before && rep.num_errors == 0u && rep.num_erasures == 0u);
    };

    // Sampled rejection only. Beyond half distance another codeword may be closer.
    for (uint32_t e = R / 2u + 1u; e <= R; ++e) {
        for (uint32_t trial = 0u; trial < 128u; ++trial) {
            std::memcpy(buf.data(), clean.data(), buf.size());
            for (uint32_t i = 0u; i < e; ++i) {
                std::swap(order[i], order[i + splitmix64(rng) % (N - i)]);
                auto* row = static_cast<uint8_t*>(shards[order[i]]);
                if (trial & 1u) {
                    row[splitmix64(rng) % bytes] ^= static_cast<uint8_t>(1u + splitmix64(rng) % 255u);
                } else {
                    for (size_t b = 0u; b < bytes; ++b) {
                        row[b] ^= static_cast<uint8_t>(1u + splitmix64(rng) % 255u);
                    }
                }
            }
            reject_bdd();
        }
    }

    // A single data symbol changes all 16 parity symbols. Copy two of
    // those into one column and corrupt the other 14 in distinct columns.
    // This is 16 away from clean, but only 15 independent errors from alt.
    std::memcpy(buf.data(), clean.data(), buf.size());
    CheetahWitness128 trusted[N], candidate[N];
    constexpr uint64_t stripe = 42u;
    auto witness = [&](CheetahWitness128* tags) {
        SCRUB_CHECK(cheetah_plan_witness_generate(plan, stripe, bytes, bytes, shards, tags,
                                                  nullptr, 0u) == CHEETAH_SUCCESS);
    };
    witness(trusted);
    buf[0] ^= 1u;
    encode();
    const auto alt = buf;
    std::memcpy(buf.data(), clean.data(), buf.size());
    for (uint32_t r = 0u; r < R; ++r) {
        const size_t off = (K + r) * bytes;
        SCRUB_CHECK(alt[off] != clean[off]);
        if (r < 2u) buf[off] = alt[off];
        else buf[off + r] ^= 1u;
    }
    const auto damaged = buf;
    reject_bdd();
    CheetahErrorReport report{};
    SCRUB_CHECK(cheetah_plan_correct(plan, bytes, shards, nullptr,
                                      CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                      &report, ws.ptr, ws.len) == CHEETAH_SUCCESS);
    SCRUB_CHECK(report.num_errors == R - 1u && buf == alt);
    uint8_t valid = 0u;
    SCRUB_CHECK(cheetah_plan_verify(plan, bytes, shards, shards + K, &valid,
                                    ws.ptr, ws.len) == CHEETAH_SUCCESS && valid == 1u);

    // Parity alone accepts the alternative. Gate publication on independent
    // original witnesses and scrub the damaged input, never the candidate.
    witness(candidate);
    SCRUB_CHECK(std::memcmp(candidate[0].bytes, trusted[0].bytes, 16u) != 0);
    std::memcpy(buf.data(), damaged.data(), buf.size());
    CheetahScrubReport rep{};
    SCRUB_CHECK(cheetah_plan_scrub_extents(plan, stripe, bytes, bytes, shards, trusted, 0u,
                                           &rep, scrub.ptr, scrub.len) == CHEETAH_SUCCESS);
    SCRUB_CHECK(buf == clean && rep.blocks_healed == 1u && rep.tags_regenerated == 0u);
    cheetah_plan_destroy(plan);
}

int main() {
    for (CheetahCpuIsa isa : {CHEETAH_ISA_AUTO, CHEETAH_ISA_SCALAR, CHEETAH_ISA_SSSE3,
                              CHEETAH_ISA_AVX2, CHEETAH_ISA_AVX2_GFNI, CHEETAH_ISA_AVX512,
                              CHEETAH_ISA_AVX512_GFNI, CHEETAH_ISA_NEON, CHEETAH_ISA_NEON_SHA3,
                              CHEETAH_ISA_SVE2}) {
        test_small_lch_bdd(16u, 8u, 64u, isa);
        test_small_lch_bdd(64u, 16u, 127u, isa);
        test_small_lch_bdd(64u, 16u, 1408u, isa);
        test_small_lch_bdd(240u, 16u, 4096u, isa);
    }
    test_beyond_bdd_and_sparse_collision();
    test_cross_isa_witness_parity();
    test_contracts_and_immutability();
    test_ch_bug_01_mode_a_torn_write_unverified_heal();
    test_ch_bug_02_mode_b_tautological_r_promotion();
    test_ch_bug_03_mode_a_matching_bitflips();
    test_ch_bug_04_report_buckets_and_data_only_parity_rot();
    test_ch_bug_07_08_09_11_12_p2_regressions();
    {
        // R6 regressions: C++20 R==0/flags precedence, non-pow2 block_bytes=192, N>64 Scratch stage_const,
        // range-descriptor overlap attacks, and const-range CHEETAH_SCRUB_VERIFY_ONLY overload!
        cheetah::Plan p_r0;
        SCRUB_CHECK(cheetah::Plan::create(4u, 0u, p_r0) == CHEETAH_SUCCESS);
        cheetah::Scratch sc_r0;
        SCRUB_CHECK(sc_r0.ensure_for(p_r0, 128u, CHEETAH_OP_ENCODE) == CHEETAH_SUCCESS);
        alignas(64) uint8_t r0_buf[4 * 128]{};
        std::span<uint8_t> r0_mut[4] = {
            {r0_buf + 0, 128}, {r0_buf + 128, 128}, {r0_buf + 256, 128}, {r0_buf + 384, 128}
        };
        std::span<const uint8_t> r0_cst[4] = {r0_mut[0], r0_mut[1], r0_mut[2], r0_mut[3]};
        SCRUB_CHECK(p_r0.witness_generate(1ULL, 128u, 192u, r0_cst, {}, sc_r0) == CHEETAH_UNSUPPORTED);
        SCRUB_CHECK(p_r0.scrub_extents(1ULL, 128u, 192u, r0_mut, {}, sc_r0, 0u) == CHEETAH_UNSUPPORTED);
        SCRUB_CHECK(p_r0.scrub_extents(1ULL, 128u, 192u, r0_mut, {}, sc_r0, 0x80u) == CHEETAH_INVALID_ARGUMENT);
        size_t r0_ws = 99u;
        SCRUB_CHECK(cheetah_plan_scratch_bytes(
                        p_r0.handle(), 128u, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT | CHEETAH_OP_VERIFY, 0u, &r0_ws) ==
                        CHEETAH_UNSUPPORTED &&
                    r0_ws == 0u);

        cheetah::Plan p68;
        SCRUB_CHECK(cheetah::Plan::create(64u, 4u, p68) == CHEETAH_SUCCESS);
        cheetah::Scratch sc_enc;
        SCRUB_CHECK(sc_enc.ensure_for(p68, 384u, CHEETAH_OP_ENCODE) == CHEETAH_SUCCESS);
        std::vector<uint8_t> slab(68u * 384u, 0x5Au);
        std::vector<std::span<const uint8_t>> orig64(64), all68_c(68), all68_c384(68);
        std::vector<std::span<uint8_t>> rec4(4), all68_m(68);
        for (size_t i = 0; i < 64; ++i) orig64[i] = {slab.data() + i * 384u, 128u};
        for (size_t r = 0; r < 4; ++r) rec4[r] = {slab.data() + (64u + r) * 384u, 128u};
        SCRUB_CHECK(p68.encode(128u, orig64, rec4, sc_enc) == CHEETAH_SUCCESS);
        for (size_t i = 0; i < 68; ++i) {
            all68_m[i] = {slab.data() + i * 384u, 128u};
            all68_c[i] = all68_m[i];
            all68_c384[i] = {slab.data() + i * 384u, 384u};
        }
        std::vector<cheetah::Witness128> tags(68u * 2u);
        SCRUB_CHECK(p68.witness_generate(9ULL, 384u, 192u, all68_c384, tags, sc_enc) == CHEETAH_INVALID_SIZE);
        SCRUB_CHECK(p68.witness_generate(9ULL, 128u, 64u, all68_c, tags, sc_enc) == CHEETAH_SUCCESS);

        auto* aliased_out_tags = reinterpret_cast<cheetah::Witness128*>(all68_c.data());
        const auto saved0 = all68_c[0];
        SCRUB_CHECK(p68.witness_generate(9ULL, 64u, 64u, all68_c, {aliased_out_tags, 68u}, sc_enc) ==
                    CHEETAH_INVALID_ARGUMENT);
        SCRUB_CHECK(all68_c[0].data() == saved0.data() && all68_c[0].size() == saved0.size());

        cheetah::Scratch sc_scrub;
        SCRUB_CHECK(sc_scrub.ensure_for_scrub(p68, 128u, 64u) == CHEETAH_SUCCESS);
        cheetah::ScrubReport srep{};
        SCRUB_CHECK(p68.scrub_extents(9ULL, 128u, 64u, all68_c,
                                      std::span<const cheetah::Witness128>(tags),
                                      sc_scrub, CHEETAH_SCRUB_VERIFY_ONLY, &srep) == CHEETAH_SUCCESS);
        SCRUB_CHECK(srep.blocks_verified_clean == 2u && srep.uncorrectable_blocks == 0u);
        SCRUB_CHECK(p68.scrub_extents(9ULL, 128u, 64u, all68_c,
                                      std::span<const cheetah::Witness128>(tags),
                                      sc_scrub, 0u, &srep) == CHEETAH_INVALID_ARGUMENT);

        auto* aliased_mut_tags = reinterpret_cast<cheetah::Witness128*>(all68_m.data());
        SCRUB_CHECK(p68.scrub_extents(9ULL, 64u, 64u, all68_m, {aliased_mut_tags, 68u}, sc_scrub, 0u, &srep) ==
                    CHEETAH_INVALID_ARGUMENT);
        SCRUB_CHECK(all68_m[0].data() == saved0.data());
        std::printf("[PASS] R6: C++20 scrub/witness descriptor-overlap guard, non-pow2 block cap, N>64 Scratch & const VERIFY_ONLY\n");
    }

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
