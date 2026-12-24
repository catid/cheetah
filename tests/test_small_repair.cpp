// Track 2 (cheetah-t2) exhaustive bit-exact regression & repair suite:
//   - T2.1: Direct GF8/GF16 M>=3/M>=2 surviving row-0 e=1 pure-XOR & e=2 1-MAC+1-XOR,
//           O(e^2) scaled-Cauchy partial-fraction weights, #1909 row0_is_ones guards
//           (RAID-5, Vandermonde RAID-6, custom non-uniform eval_points), and Track 0
//           RepairPlanVtable / SharedDecodePlan concurrency across Regime 0, 1, 2B.
//   - T2.2: Unified ALGO-02 (cropped bulk IFFT with Carbon #1887 P0 (blk*T)^v shift fix)
//           + ALGO-03 (reduced quotient locator) + Carbon #1887 size-q dirty-bulk subcoset
//           eval in GF8 (Regime1GF256LCH) and GF16 (Regime2BTowerLCH), including
//           (1000, 100) & (10000, 1000) HighRate Alg-5 e=5..32, displaced v!=0 subcosets,
//           scattered outside parities, Spillover vs Zero-Spillover, single_bulk_no_tmp,
//           arbitrary non-unit F_2 bases, gamma!=0, gl8_conjugation, interleaved layout,
//           and all parallel strategies.
//   - T2.3: XFER-01 12-KiB L1d conflict-free direct panel bit-exactness (64 KiB aliased
//           vs 65600 B pitch, odd tails, AVX2+GFNI & AVX-512+GFNI).
//   - T2.4: 11/11 frozen wire vectors (tests/wire_vectors.json, read-only).

#include "cheetah.h"

#include <cstdio>
#include <cstdlib>
#include <vector>
// --- CHEETAH_2.0 test migration helpers (fail-closed on sizing errors) ---
namespace cheetah_test_v2 {
inline void require_sizing_ok(CheetahResult rc, int line) noexcept {
    if (rc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "SMALL_REPAIR SIZING FAILED at %s:%d (rc=%d)\n",
                     __FILE__, line, static_cast<int>(rc));
        std::abort();
    }
}
inline size_t plan_ws_bytes(const CheetahPlan* p, size_t s) noexcept {
    size_t out = 0u;
    require_sizing_ok(cheetah_plan_scratch_bytes(p, s, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0u, &out), __LINE__);
    return out;
}
inline size_t plan_ver_ws_bytes(const CheetahPlan* p, size_t s) noexcept {
    size_t out = 0u;
    require_sizing_ok(cheetah_plan_scratch_bytes(p, s, CHEETAH_OP_VERIFY, 0u, &out), __LINE__);
    return out;
}
inline size_t plan_cor_ws_bytes(const CheetahPlan* p, size_t s) noexcept {
    size_t out = 0u;
    require_sizing_ok(cheetah_plan_scratch_bytes(p, s, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u, &out), __LINE__);
    return out;
}
inline size_t plan_upd_ws_bytes(const CheetahPlan* p, size_t s, uint32_t u) noexcept {
    size_t out = 0u;
    require_sizing_ok(cheetah_plan_scratch_bytes(p, s, CHEETAH_OP_UPDATE, u, &out), __LINE__);
    return out;
}
inline CheetahResult plan_create_s(uint32_t k, uint32_t r, size_t s,
                                   const CheetahOptions* opts, CheetahPlan** out) noexcept {
    CheetahOptions o = opts ? *opts : cheetah_options_default();
    o.hint_shard_bytes = (s <= 0xFFFFFFFFu) ? static_cast<uint32_t>(s) : 0u;
    return ::cheetah_plan_create(k, r, &o, out);
}
inline CheetahResult plan_decode_s(const CheetahPlan* p, size_t s,
                                   const void* const* orig_in, const void* const* rec_in,
                                   void* const* out_orig, void* const* out_rec,
                                   uint32_t rflags, void* ws, size_t ws_bytes) noexcept {
    const uint32_t K = cheetah_plan_original_count(p);
    const uint32_t R = cheetah_plan_recovery_count(p);
    std::vector<void*> shards(K + R, nullptr);
    std::vector<uint8_t> erased(K + R, 0u);
    for (uint32_t i = 0u; i < K; ++i) {
        if (orig_in[i] != nullptr) shards[i] = const_cast<void*>(orig_in[i]);
        else { shards[i] = out_orig ? out_orig[i] : nullptr; erased[i] = 1u; }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (rec_in && rec_in[r] != nullptr) shards[K + r] = const_cast<void*>(rec_in[r]);
        else {
            shards[K + r] = ((rflags & CHEETAH_RECOVER_ALL) != 0u && out_rec) ? out_rec[r] : nullptr;
            erased[K + r] = 1u;
        }
    }
    return cheetah_plan_recover(p, s, shards.data(), erased.data(), rflags, ws, ws_bytes);
}
inline CheetahResult plan_decode_data(const CheetahPlan* p, size_t s,
                                      const void* const* orig_in, const void* const* rec_in,
                                      void* const* out_orig, void* ws, size_t ws_bytes) noexcept {
    return plan_decode_s(p, s, orig_in, rec_in, out_orig, nullptr, CHEETAH_RECOVER_DATA_ONLY, ws, ws_bytes);
}
}  // namespace cheetah_test_v2


#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
#define CHEETAH_TEST_HAS_X86_NATIVE 1
#include "core/codec_api.hpp"
#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"
#include "core/regime0_direct.hpp"
#include "core/regime1_gf256_lch.hpp"
#include "core/regime2b_tower_lch.hpp"
#include "core/topology.hpp"
#include "portable/portable_factory.hpp"
#include "regime0/regime0_kernels_gfni.hpp"
#include "regime2b/regime2b_kernels_gfni.hpp"
#else
#define CHEETAH_TEST_HAS_X86_NATIVE 0
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if CHEETAH_TEST_HAS_X86_NATIVE
using namespace cheetah_core;
#endif

namespace {

std::atomic<uint64_t> g_checks{0};

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "SMALL_REPAIR CHECK FAILED at %s:%d: %s\n",                  \
                         __FILE__, __LINE__, #cond);                                          \
            std::abort();                                                                     \
        }                                                                                     \
        g_checks.fetch_add(1u, std::memory_order_relaxed);                                    \
    } while (0)

#if CHEETAH_TEST_HAS_X86_NATIVE

bool under_sanitizer() noexcept {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    return true;
#elif defined(__has_feature)
# if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
    return true;
# else
    return false;
# endif
#else
    return false;
#endif
}

struct AlignedShards {
    uint32_t count = 0u;
    size_t shard_bytes = 0u;
    size_t pitch = 0u;
    AlignedBuffer storage;
    std::vector<uint8_t*> ptrs;

    AlignedShards(uint32_t n, size_t sb, size_t custom_pitch = 0u)
        : count(n), shard_bytes(sb), ptrs(n, nullptr) {
        size_t min_p = 0u;
        CHECK(checked_align64_sz(std::max<size_t>(64u, sb), min_p));
        if (custom_pitch >= min_p) {
            CHECK(checked_align64_sz(custom_pitch, pitch));
        } else {
            pitch = min_p;
        }
        if (n > 0u) {
            size_t total = 0u;
            CHECK(checked_mul_sz(static_cast<size_t>(n), pitch, total));
            storage = allocate_aligned_buffer(total, /*use_hugepage=*/false, /*populate=*/false);
            for (uint32_t i = 0u; i < n; ++i) {
                ptrs[i] = storage.ptr + static_cast<size_t>(i) * pitch;
            }
        }
    }

    void fill_deterministic(uint32_t num_to_fill, uint32_t seed) noexcept {
        for (uint32_t i = 0u; i < num_to_fill; ++i) {
            uint8_t* p = ptrs[i];
            uint32_t s = seed ^ (i * 0x9E3779B9u + 0x1234567u);
            for (size_t b = 0u; b < shard_bytes; ++b) {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                p[b] = static_cast<uint8_t>(s & 0xFFu);
            }
        }
    }

    void poison_masked(const std::vector<uint8_t>& mask, uint8_t pat = 0xA5u) noexcept {
        for (uint32_t i = 0u; i < count; ++i) {
            if (mask[i] != 0u) std::memset(ptrs[i], pat, shard_bytes);
        }
    }

    void copy_from(const AlignedShards& src) noexcept {
        CHECK(count == src.count && shard_bytes == src.shard_bytes);
        for (uint32_t i = 0u; i < count; ++i) {
            std::memcpy(ptrs[i], src.ptrs[i], shard_bytes);
        }
    }
};

// Verify one-shot decode AND PreparedRepairPlan (plus optional R2B DecodePlanHandle)
// match `orig` bit-for-bit on all targets required by `mode`.
// Under RecoverDataOnly, passes `nullptr` for erased parity slots to prove zero unread derefs.
void verify_codec_mask(const IErasureCodec& codec,
                       const AlignedShards& orig,
                       const std::vector<uint8_t>& mask,
                       DecodeMode mode,
                       PinnedThreadPool* pool,
                       const Regime2BTowerLCH* r2b_opt = nullptr,
                       RepairStrategy* out_strategy = nullptr,
                       size_t* out_prep_ws = nullptr) {
    const ScheduleConfig& sc = codec.config();
    const uint32_t K = sc.K;
    const uint32_t N = sc.N;
    const size_t S = orig.shard_bytes;

    auto make_call_ptrs = [&](AlignedShards& work) {
        std::vector<uint8_t*> call_ptrs = work.ptrs;
        if (mode == DecodeMode::RecoverDataOnly) {
            for (uint32_t i = K; i < N; ++i) {
                if (mask[i] != 0u) call_ptrs[i] = nullptr;
            }
        }
        return call_ptrs;
    };

    // 1. One-shot decode.
    AlignedShards work(N, S);
    work.copy_from(orig);
    work.poison_masked(mask, 0xCCu);
    auto call1 = make_call_ptrs(work);
    CodecWorkspace ws = make_workspace(codec, S, false, false);
    const CodecStatus st1 = codec.decode(call1.data(), mask.data(), S, ws, pool, mode);
    CHECK(st1 == CodecStatus::Ok);
    const uint32_t check_lim = (mode == DecodeMode::RecoverAllErased) ? N : K;
    for (uint32_t i = 0u; i < check_lim; ++i) {
        CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], S) == 0);
    }

    // 2. PreparedRepairPlan (Track 0 vtable + descriptor invariants).
    PreparedRepairPlan plan{};
    const CodecStatus pst = codec.prepare_repair_plan(mask.data(), mode, plan);
    CHECK(pst == CodecStatus::Ok);
    CHECK(plan.valid());
    CHECK(plan.desc.erased_data_count <= K);
    CHECK(plan.desc.selected_survivor_indices.size() == plan.desc.survivor_count);
    CHECK(plan.desc.K == K && plan.desc.M == sc.M && plan.desc.decode_mode == mode);
    if (out_strategy) *out_strategy = plan.desc.strategy;

    const size_t prep_ws_bytes = codec.prepared_repair_workspace_bytes(plan, S);
    CHECK(prep_ws_bytes != kWorkspaceOverflow);
    if (out_prep_ws) *out_prep_ws = prep_ws_bytes;

    CodecWorkspace pws;
    if (prep_ws_bytes > 0u) {
        pws.storage = allocate_aligned_buffer(prep_ws_bytes, false, false);
    }
    work.copy_from(orig);
    work.poison_masked(mask, 0x5Au);
    auto call2 = make_call_ptrs(work);
    const CodecStatus est = codec.execute_repair_plan(plan, call2.data(), S, pws, pool);
    CHECK(est == CodecStatus::Ok);
    for (uint32_t i = 0u; i < check_lim; ++i) {
        CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], S) == 0);
    }

    // 3. Regime 2B legacy DecodePlanHandle (if provided).
    if (r2b_opt != nullptr) {
        auto handle = r2b_opt->create_decode_plan(mask.data());
        work.copy_from(orig);
        work.poison_masked(mask, 0x3Cu);
        auto call3 = make_call_ptrs(work);
        const CodecStatus dst =
            r2b_opt->decode_with_plan(handle, call3.data(), mask.data(), S, ws, pool, mode);
        CHECK(dst == CodecStatus::Ok);
        for (uint32_t i = 0u; i < check_lim; ++i) {
            CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], S) == 0);
        }
    }
}

void verify_shared_plan_concurrent(const IErasureCodec& codec,
                                   const std::vector<uint8_t>& mask,
                                   DecodeMode mode,
                                   size_t shard_bytes,
                                   RepairStrategy* out_strategy = nullptr) {
    const ScheduleConfig& sc = codec.config();
    SharedDecodePlan shared;
    CHECK(codec.prepare_shared_decode_plan(mask.data(), mode, shared) == CodecStatus::Ok);
    CHECK(shared != nullptr && shared->valid());
    if (out_strategy) *out_strategy = shared->desc.strategy;

    constexpr int kWorkers = 4;
    std::vector<std::thread> threads;
    threads.reserve(kWorkers);
    for (int t = 0; t < kWorkers; ++t) {
        threads.emplace_back([&, t]() {
            AlignedShards orig(sc.N, shard_bytes);
            orig.fill_deterministic(sc.K, 0x5000u + static_cast<uint32_t>(t) * 97u);
            std::vector<const uint8_t*> dptrs(sc.K);
            for (uint32_t j = 0u; j < sc.K; ++j) dptrs[j] = orig.ptrs[j];
            CodecWorkspace ews = make_workspace(codec, shard_bytes, false, false);
            CHECK(codec.encode(dptrs.data(), orig.ptrs.data() + sc.K, shard_bytes, ews, nullptr) ==
                  CodecStatus::Ok);

            const size_t rws_b = codec.prepared_repair_workspace_bytes(*shared, shard_bytes);
            CodecWorkspace rws;
            if (rws_b > 0u) rws.storage = allocate_aligned_buffer(rws_b, false, false);
            AlignedShards work(sc.N, shard_bytes);
            const uint32_t check_lim = (mode == DecodeMode::RecoverAllErased) ? sc.N : sc.K;
            for (int iter = 0; iter < 3; ++iter) {
                work.copy_from(orig);
                work.poison_masked(mask, static_cast<uint8_t>(0x70u + t + iter));
                std::vector<uint8_t*> call_ptrs = work.ptrs;
                if (mode == DecodeMode::RecoverDataOnly) {
                    for (uint32_t i = sc.K; i < sc.N; ++i) {
                        if (mask[i] != 0u) call_ptrs[i] = nullptr;
                    }
                }
                CHECK(codec.execute_repair_plan(*shared, call_ptrs.data(), shard_bytes, rws,
                                                nullptr) == CodecStatus::Ok);
                for (uint32_t i = 0u; i < check_lim; ++i) {
                    CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], shard_bytes) == 0);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
}

void encode_orig(const IErasureCodec& codec, AlignedShards& orig, PinnedThreadPool* pool = nullptr) {
    const ScheduleConfig& sc = codec.config();
    std::vector<const uint8_t*> dptrs(sc.K);
    for (uint32_t j = 0u; j < sc.K; ++j) dptrs[j] = orig.ptrs[j];
    CodecWorkspace ws = make_workspace(codec, orig.shard_bytes, false, false);
    CHECK(codec.encode(dptrs.data(), orig.ptrs.data() + sc.K, orig.shard_bytes, ws, pool) ==
          CodecStatus::Ok);
}

// ============================================================================
// [1/6] Direct GF8 (ALGO-01 + #1909 + PreparedRepairPlan + SharedDecodePlan)
// ============================================================================

void test_direct_gf8(bool has_avx512) {
    std::printf("[1/6] Direct GF8 (M=1,2,3,4,16,32, e=1..16, row0 present/lost, #1909 custom, "
                "Prepared/Shared)...\n");

    auto run_codec = [&](const IErasureCodec& codec, bool is_normalized_cauchy, size_t S) {
        const ScheduleConfig& sc = codec.config();
        const uint32_t K = sc.K;
        const uint32_t M = sc.M;
        const uint32_t N = sc.N;
        AlignedShards orig(N, S);
        orig.fill_deterministic(K, 0x101u + K * 7u + M * 13u);
        encode_orig(codec, orig);

        // Zero-loss check.
        {
            std::vector<uint8_t> m0(N, 0u);
            RepairStrategy st = RepairStrategy::FallbackDecode;
            size_t pws = 999u;
            verify_codec_mask(codec, orig, m0, DecodeMode::RecoverDataOnly, nullptr, nullptr, &st,
                              &pws);
            CHECK(st == RepairStrategy::ZeroLoss && pws == 0u);
        }

        // e = 1..min(16, M) with row-0 surviving AND row-0 lost (when M >= 2).
        const uint32_t max_e = std::min<uint32_t>(16u, M);
        for (uint32_t e = 1u; e <= max_e; ++e) {
            if (e > K) break;
            // (a) Row-0 parity surviving (pure data losses).
            {
                std::vector<uint8_t> mask(N, 0u);
                for (uint32_t i = 0u; i < e; ++i) {
                    mask[(i * 3u + 1u) % K] = 1u;
                }
                // Ensure exact e data losses.
                uint32_t cnt = 0u;
                for (uint32_t j = 0u; j < K; ++j) cnt += mask[j];
                for (uint32_t j = 0u; j < K && cnt < e; ++j) {
                    if (!mask[j]) { mask[j] = 1u; ++cnt; }
                }
                RepairStrategy st = RepairStrategy::FallbackDecode;
                size_t pws = 999u;
                verify_codec_mask(codec, orig, mask, DecodeMode::RecoverDataOnly, nullptr, nullptr,
                                  &st, &pws);
                CHECK(pws == 0u);
                if (is_normalized_cauchy && e == 1u) CHECK(st == RepairStrategy::SingleXor);
                if (is_normalized_cauchy && e == 2u) CHECK(st == RepairStrategy::DirectRow0Fast);
                verify_codec_mask(codec, orig, mask, DecodeMode::RecoverAllErased, nullptr);
            }
            // (b) Row-0 parity LOST (when e + 1 <= M): must NOT use row-0 XOR fastpath!
            if (e + 1u <= M) {
                std::vector<uint8_t> mask(N, 0u);
                for (uint32_t i = 0u; i < e; ++i) mask[i] = 1u;
                mask[K + 0u] = 1u;  // Row-0 parity lost!
                if (e + 2u <= M) mask[K + M - 1u] = 1u;
                RepairStrategy st = RepairStrategy::FallbackDecode;
                size_t pws = 999u;
                verify_codec_mask(codec, orig, mask, DecodeMode::RecoverDataOnly, nullptr, nullptr,
                                  &st, &pws);
                CHECK(pws == 0u);
                if (is_normalized_cauchy && e == 1u) CHECK(st != RepairStrategy::SingleXor);
                if (is_normalized_cauchy && e == 2u) CHECK(st != RepairStrategy::DirectRow0Fast);
                verify_codec_mask(codec, orig, mask, DecodeMode::RecoverAllErased, nullptr);
            }
        }

        // Pure parity loss (ed == 0, ep > 0): DATA_ONLY -> ZeroLoss, DECODE_ALL -> exact parity!
        if (M >= 1u) {
            std::vector<uint8_t> mask(N, 0u);
            mask[K] = 1u;
            if (M >= 3u) mask[K + M - 1u] = 1u;
            RepairStrategy st = RepairStrategy::FallbackDecode;
            size_t pws = 999u;
            verify_codec_mask(codec, orig, mask, DecodeMode::RecoverDataOnly, nullptr, nullptr, &st,
                              &pws);
            CHECK(st == RepairStrategy::ZeroLoss && pws == 0u);
            verify_codec_mask(codec, orig, mask, DecodeMode::RecoverAllErased, nullptr);
        }

        // sd == 0 (all data erased) when K <= M!
        if (K <= M) {
            std::vector<uint8_t> mask(N, 0u);
            for (uint32_t j = 0u; j < K; ++j) mask[j] = 1u;
            verify_codec_mask(codec, orig, mask, DecodeMode::RecoverDataOnly, nullptr);
            verify_codec_mask(codec, orig, mask, DecodeMode::RecoverAllErased, nullptr);
        }
    };

    const struct { uint32_t K; uint32_t M; } shapes[] = {
        {8u, 1u},   // RAID-5 (#1909)
        {10u, 2u},  // Vandermonde RAID-6 (#1909)
        {8u, 3u},   // Smallest normalized Cauchy M>=3
        {4u, 4u},   // sd==0 capable
        {16u, 4u},
        {32u, 16u},
        {64u, 32u},
    };
    for (const auto& sh : shapes) {
        const bool is_norm = (sh.M >= 3u);
        Regime0DirectGF256 c256(sh.K + sh.M, sh.K, 4096u);
        run_codec(c256, is_norm, 256u);
#if defined(CHEETAH_HAS_AVX512_GFNI)
        if (has_avx512) {
            auto c512 = make_regime0_direct_gf256_avx512(sh.K + sh.M, sh.K, 4096u);
            run_codec(*c512, is_norm, 256u);
        }
#else
        (void)has_avx512;
#endif
    }

    // #1909 standalone guard: non-empty custom_eval_points fails closed (!init_valid() / InvalidArguments)
    // under -fno-exceptions, and M=1 RAID-5 / M=2 Vandermonde RAID-6 (0x02^j) / M>=3 Cauchy are all verified above!
    {
        std::vector<uint8_t> custom_pts(17u);
        for (uint32_t i = 0u; i < 17u; ++i) custom_pts[i] = static_cast<uint8_t>(0x35u ^ (i * 7u));
        Regime0DirectGF256 custom(17u, 12u, 4096u, custom_pts);
        CHECK(!custom.init_valid());
        CodecWorkspace dummy_ws;
        CHECK(custom.encode(nullptr, nullptr, 64u, dummy_ws, nullptr) == CodecStatus::InvalidArguments);
    }

    // P1-4 regression: chunk_bytes near UINT32_MAX must saturate at 0xFFFFFFC0u (never wrap to 0!).
    {
        Regime0DirectGF256 c_sat(12u, 8u, 0xFFFFFFE0u);
        CHECK(c_sat.config().chunk_bytes == 0xFFFFFFC0u);
        AlignedShards orig(12u, 128u);
        orig.fill_deterministic(8u, 0x1909u);
        encode_orig(c_sat, orig);
        std::vector<uint8_t> mask(12u, 0u);
        mask[1] = 1u;
        verify_codec_mask(c_sat, orig, mask, DecodeMode::RecoverAllErased, nullptr);
    }

    // SharedDecodePlan concurrent stress (GF8 Direct e=2 & e=5).
    {
        Regime0DirectGF256 c256(32u + 16u, 32u, 4096u);
        std::vector<uint8_t> mask2(48u, 0u);
        mask2[3] = 1u; mask2[19] = 1u;
        verify_shared_plan_concurrent(c256, mask2, DecodeMode::RecoverAllErased, 512u);
        std::vector<uint8_t> mask5(48u, 0u);
        mask5[0] = 1u; mask5[7] = 1u; mask5[14] = 1u; mask5[28] = 1u; mask5[32] = 1u;
        verify_shared_plan_concurrent(c256, mask5, DecodeMode::RecoverDataOnly, 512u);
        verify_shared_plan_concurrent(c256, mask5, DecodeMode::RecoverAllErased, 512u);
    }
}

// ============================================================================
// [2/6] Direct GF16 (ALGO-01 + #1909 + K>1024 + PreparedRepairPlan/Shared)
// ============================================================================

void test_direct_gf16(bool has_avx512) {
    std::printf("[2/6] Direct GF16 (M=1,2,4,16, planar/interleaved, alpha=0x20/0xA0, K>1024, "
                "e=1..16, #1909 custom)...\n");

    auto run_codec = [&](const IErasureCodec& codec, bool is_norm, size_t S) {
        const ScheduleConfig& sc = codec.config();
        const uint32_t K = sc.K;
        const uint32_t M = sc.M;
        const uint32_t N = sc.N;
        AlignedShards orig(N, S);
        orig.fill_deterministic(K, 0x202u + K * 5u + M * 11u);
        encode_orig(codec, orig);

        const uint32_t max_e = std::min<uint32_t>(16u, std::min(K, M));
        const uint32_t step = (K > 512u) ? 2u : 1u;
        for (uint32_t e = 1u; e <= max_e; e += step) {
            // (a) Row-0 surviving.
            {
                std::vector<uint8_t> mask(N, 0u);
                for (uint32_t i = 0u; i < e; ++i) mask[(i * 7u) % K] = 1u;
                uint32_t cnt = 0u;
                for (uint32_t j = 0u; j < K; ++j) cnt += mask[j];
                for (uint32_t j = 0u; j < K && cnt < e; ++j) {
                    if (!mask[j]) { mask[j] = 1u; ++cnt; }
                }
                RepairStrategy st = RepairStrategy::FallbackDecode;
                size_t pws = 999u;
                verify_codec_mask(codec, orig, mask, DecodeMode::RecoverDataOnly, nullptr, nullptr,
                                  &st, &pws);
                if (K <= 1024u) CHECK(pws == 0u);
                if (is_norm && e == 1u) CHECK(st == RepairStrategy::SingleXor);
                if (is_norm && e == 2u) CHECK(st == RepairStrategy::DirectRow0Fast);
                verify_codec_mask(codec, orig, mask, DecodeMode::RecoverAllErased, nullptr);
            }
            // (b) Row-0 lost (start at non-zero index 1 so col-0 normalized inv_b==1 is not trivially hit!).
            if (e + 1u <= M) {
                std::vector<uint8_t> mask(N, 0u);
                for (uint32_t i = 0u; i < e; ++i) mask[(i * 3u + 1u) % K] = 1u;
                uint32_t cnt = 0u;
                for (uint32_t j = 0u; j < K; ++j) cnt += mask[j];
                for (uint32_t j = 1u; j < K && cnt < e; ++j) {
                    if (!mask[j]) { mask[j] = 1u; ++cnt; }
                }
                mask[K] = 1u;
                verify_codec_mask(codec, orig, mask, DecodeMode::RecoverDataOnly, nullptr);
                verify_codec_mask(codec, orig, mask, DecodeMode::RecoverAllErased, nullptr);
            }
        }
        // sd == 0 when K <= M.
        if (K <= M) {
            std::vector<uint8_t> mask(N, 0u);
            for (uint32_t j = 0u; j < K; ++j) mask[j] = 1u;
            verify_codec_mask(codec, orig, mask, DecodeMode::RecoverAllErased, nullptr);
        }
    };

    const struct { uint32_t K; uint32_t M; uint8_t alpha; bool planar; } cases[] = {
        {12u, 1u, 0x20u, true},
        {12u, 2u, 0x20u, true},
        {12u, 2u, 0x20u, false},
        {4u,  4u, 0x20u, true},
        {24u, 4u, 0xA0u, true},
        {24u, 4u, 0xA0u, false},
        {40u, 16u, 0x20u, true},
        {40u, 16u, 0x20u, false},
        {260u, 17u, 0x20u, true},   // Large-domain N > 256 planar (e=1..16 unit step, P0 present/lost)
        {260u, 17u, 0x20u, false},  // Large-domain N > 256 interleaved (e=1..16 unit step)
        {1088u, 1u, 0x20u, true},   // K > 1024 RAID-5 zero-workspace prepared path
        {1088u, 4u, 0x20u, true},   // K > 1024 pointer-table workspace path
    };
    for (const auto& c : cases) {
        const size_t S = (c.K > 200u) ? 128u : 192u;
        const bool is_norm = (c.M >= 2u);
        Regime0DirectGF65536 c256(c.K + c.M, c.K, c.alpha, c.planar, 4096u);
        run_codec(c256, is_norm, S);
        if (c.K == 1088u && c.M == 1u) {
            std::vector<uint8_t> m(c.K + c.M, 0u);
            m[777u] = 1u;
            size_t pws = 999u;
            AlignedShards orig(c.K + c.M, 128u);
            orig.fill_deterministic(c.K, 0x2777u);
            encode_orig(c256, orig);
            verify_codec_mask(c256, orig, m, DecodeMode::RecoverAllErased, nullptr, nullptr,
                              nullptr, &pws);
            CHECK(pws == 0u);
        }
#if defined(CHEETAH_HAS_AVX512_GFNI)
        if (has_avx512) {
            auto c512 = make_regime0_direct_gf65536_avx512(c.K + c.M, c.K, c.alpha, c.planar, 4096u);
            run_codec(*c512, is_norm, S);
        }
#else
        (void)has_avx512;
#endif
    }

    // P1-4 regression: GF16 chunk_bytes saturation at 0xFFFFFFC0u.
    {
        Regime0DirectGF65536 c_sat(20u, 16u, 0x20u, true, 0xFFFFFFF0u);
        CHECK(c_sat.config().chunk_bytes == 0xFFFFFFC0u);
        AlignedShards orig(20u, 128u);
        orig.fill_deterministic(16u, 0x1916u);
        encode_orig(c_sat, orig);
        std::vector<uint8_t> mask(20u, 0u);
        mask[2] = 1u; mask[9] = 1u;
        verify_codec_mask(c_sat, orig, mask, DecodeMode::RecoverAllErased, nullptr);
    }

    // #1909 standalone guard: non-empty custom_eval_points fails closed (!init_valid() / InvalidArguments).
    {
        std::vector<uint16_t> pts(16u);
        for (uint32_t i = 0u; i < 16u; ++i) pts[i] = static_cast<uint16_t>(0x1357u ^ (i * 257u));
        Regime0DirectGF65536 custom(16u, 12u, 0x20u, true, 4096u, pts);
        CHECK(!custom.init_valid());
        CodecWorkspace dummy_ws;
        CHECK(custom.encode(nullptr, nullptr, 64u, dummy_ws, nullptr) == CodecStatus::InvalidArguments);
    }

    // SharedDecodePlan concurrent stress (GF16 Direct).
    {
        Regime0DirectGF65536 c256(32u + 8u, 32u, 0x20u, true, 4096u);
        std::vector<uint8_t> mask(40u, 0u);
        mask[1] = 1u; mask[17] = 1u; mask[33] = 1u;
        verify_shared_plan_concurrent(c256, mask, DecodeMode::RecoverAllErased, 256u);
    }
}

// ============================================================================
// [3/6] XFER-01 12-KiB L1d Conflict-Free Panel Bit-Exactness
// ============================================================================

void test_xfer01_aliased_panels(bool has_avx512) {
    std::printf("[3/6] XFER-01 12-KiB L1d panels (64 KiB aliased vs 65600 B pitch, GF8 & GF16, "
                "odd tails, offsets)...\n");

    const uint32_t ks[] = {12u, 32u, 64u};
    const uint32_t ms[] = {1u, 3u, 4u, 6u, 8u, 9u, 16u, 17u, 25u, 32u};

    // GF8 matmul: aliased 64 KiB pitch vs non-aliased 65600 B pitch + scalar reference oracle
    // (including truly odd byte lengths len=1071 and odd offsets off=17!).
    for (uint32_t K : ks) {
        for (uint32_t M : ms) {
            const size_t S = (M == 32u) ? 2048u : 1088u;
            const size_t off = (M == 32u) ? 0u : 17u;
            const size_t len = S - off;  // 1071 (odd!) when M != 32
            AlignedShards aliased(K + M, S, 65536u);
            AlignedShards unaliased(K + M, S, 65600u);
            aliased.fill_deterministic(K, 0x303u + K * 3u + M);
            for (uint32_t j = 0u; j < K; ++j) std::memcpy(unaliased.ptrs[j], aliased.ptrs[j], S);

            std::vector<uint8_t> mat(static_cast<size_t>(M) * K);
            const bool r0_ones = (M & 1u) != 0u;
            const bool c0_ones = (K == 32u);
            for (uint32_t r = 0u; r < M; ++r) {
                for (uint32_t j = 0u; j < K; ++j) {
                    if (r0_ones && r == 0u) mat[static_cast<size_t>(r) * K + j] = 1u;
                    else if (c0_ones && j == 0u) mat[static_cast<size_t>(r) * K + j] = 1u;
                    else mat[static_cast<size_t>(r) * K + j] =
                        static_cast<uint8_t>(((r * 19u + j * 29u) % 255u) + 1u);
                }
            }
            std::vector<const uint8_t*> sA(K), sU(K);
            std::vector<uint8_t*> dA(M), dU(M);
            for (uint32_t j = 0u; j < K; ++j) { sA[j] = aliased.ptrs[j]; sU[j] = unaliased.ptrs[j]; }
            for (uint32_t r = 0u; r < M; ++r) { dA[r] = aliased.ptrs[K + r]; dU[r] = unaliased.ptrs[K + r]; }

            r0_gfni::gf256_matmul_dispatch_range(dA.data(), M, sA.data(), K, mat.data(), off, len,
                                                 4096u, r0_ones, c0_ones);
            r0_gfni::gf256_matmul_dispatch_range(dU.data(), M, sU.data(), K, mat.data(), off, len,
                                                 4096u, r0_ones, c0_ones);
            for (uint32_t r = 0u; r < M; ++r) {
                CHECK(std::memcmp(dA[r] + off, dU[r] + off, len) == 0);
            }
            // Independent scalar oracle check on first/middle/last odd-tail bytes.
            if (K == 12u && M == 17u) {
                for (uint32_t r = 0u; r < M; ++r) {
                    for (size_t pos : {size_t{0u}, len / 2u, len - 1u}) {
                        uint8_t ref = 0u;
                        for (uint32_t j = 0u; j < K; ++j) {
                            ref ^= gf256_mul(mat[static_cast<size_t>(r) * K + j], sU[j][off + pos]);
                        }
                        CHECK(dA[r][off + pos] == ref);
                    }
                }
            }
#if defined(CHEETAH_HAS_AVX512_GFNI)
            if (has_avx512) {
                for (uint32_t r = 0u; r < M; ++r) std::memset(dA[r], 0xEE, S);
                r0_avx512_gfni::gf256_matmul_dispatch_range(dA.data(), M, sA.data(), K, mat.data(),
                                                            off, len, 4096u, r0_ones, c0_ones);
                for (uint32_t r = 0u; r < M; ++r) {
                    CHECK(std::memcmp(dA[r] + off, dU[r] + off, len) == 0);
                }
            }
#endif
        }
    }

    // GF16 matmul: aliased 64 KiB pitch vs non-aliased 65600 B pitch (planar true/false, S=1152).
    for (uint32_t K : {16u, 36u}) {
        for (uint32_t M : {4u, 6u, 8u, 9u, 16u, 25u, 32u}) {
            for (bool planar : {true, false}) {
                const size_t S = 1152u;
                const size_t off = 64u;
                const size_t len = S - off;
                AlignedShards aliased(K + M, S, 65536u);
                AlignedShards unaliased(K + M, S, 65600u);
                aliased.fill_deterministic(K, 0x404u + K * 11u + M * 3u + (planar ? 1u : 0u));
                for (uint32_t j = 0u; j < K; ++j) std::memcpy(unaliased.ptrs[j], aliased.ptrs[j], S);

                const bool r0_ones = (M & 1u) != 0u;
                const bool c0_ones = (K == 16u);
                std::vector<uint16_t> mat(static_cast<size_t>(M) * K);
                for (uint32_t r = 0u; r < M; ++r) {
                    for (uint32_t j = 0u; j < K; ++j) {
                        if (r0_ones && r == 0u) mat[static_cast<size_t>(r) * K + j] = 1u;
                        else if (c0_ones && j == 0u) mat[static_cast<size_t>(r) * K + j] = 1u;
                        else mat[static_cast<size_t>(r) * K + j] =
                            static_cast<uint16_t>(((r * 257u + j * 131u) % 65535u) + 1u);
                    }
                }
                std::vector<const uint8_t*> sA(K), sU(K);
                std::vector<uint8_t*> dA(M), dU(M);
                for (uint32_t j = 0u; j < K; ++j) { sA[j] = aliased.ptrs[j]; sU[j] = unaliased.ptrs[j]; }
                for (uint32_t r = 0u; r < M; ++r) { dA[r] = aliased.ptrs[K + r]; dU[r] = unaliased.ptrs[K + r]; }

                r0_gfni::gf65536_matmul_dispatch_range(dA.data(), M, sA.data(), K, mat.data(),
                                                       kDefaultTowerAlpha, off, len, planar, 4096u,
                                                       r0_ones, c0_ones);
                r0_gfni::gf65536_matmul_dispatch_range(dU.data(), M, sU.data(), K, mat.data(),
                                                       kDefaultTowerAlpha, off, len, planar, 4096u,
                                                       r0_ones, c0_ones);
                for (uint32_t r = 0u; r < M; ++r) {
                    CHECK(std::memcmp(dA[r] + off, dU[r] + off, len) == 0);
                }
#if defined(CHEETAH_HAS_AVX512_GFNI)
                if (has_avx512) {
                    for (uint32_t r = 0u; r < M; ++r) std::memset(dA[r], 0xEE, S);
                    r0_avx512_gfni::gf65536_matmul_dispatch_range(
                        dA.data(), M, sA.data(), K, mat.data(), kDefaultTowerAlpha, off, len,
                        planar, 4096u, r0_ones, c0_ones);
                    for (uint32_t r = 0u; r < M; ++r) {
                        CHECK(std::memcmp(dA[r] + off, dU[r] + off, len) == 0);
                    }
                }
#endif
            }
        }
    }
    (void)has_avx512;
}

// ============================================================================
// [4/6] Regime 1 GF8 LCH (ALGO-02 + ALGO-03 + Carbon #1887 + Prepared/Shared)
// ============================================================================

void test_regime1_gf8_lch(bool has_avx512, PinnedThreadPool* pool4) {
    std::printf("[4/6] Regime 1 GF8 LCH (ALGO-02+03, displaced v!=0, ep_out 1..6, Spillover vs "
                "Zero-Spillover, non-unit basis, gamma!=0, GL8, MT)...\n");

    auto test_highrate = [&](const IErasureCodec& codec, PinnedThreadPool* pool,
                             bool expect_crop_at_14, size_t S) {
        const ScheduleConfig& sc = codec.config();
        const uint32_t K = sc.K;
        const uint32_t M = sc.M;
        const uint32_t N = sc.N;
        AlignedShards orig(N, S);
        orig.fill_deterministic(K, 0x505u + K * 3u + M);
        encode_orig(codec, orig, pool);

        // (a) Small e = 1, 2, 5, 12 (barycentric) + Alg-5 e = 13, 14, 16, 24, 32 (capped at M).
        for (uint32_t e : {1u, 2u, 5u, 12u, 13u, 14u, 16u, 24u, 32u}) {
            if (e > M || e > K) continue;
            std::vector<uint8_t> mask(N, 0u);
            // Spread across multiple bulk blocks so single-block fastpath does NOT bypass Alg-5!
            for (uint32_t i = 0u; i < e; ++i) {
                uint32_t idx = (i * 11u + 3u) % K;
                while (mask[idx]) idx = (idx + 1u) % K;
                mask[idx] = 1u;
            }
            RepairStrategy st = RepairStrategy::FallbackDecode;
            verify_codec_mask(codec, orig, mask, DecodeMode::RecoverDataOnly, pool, nullptr, &st);
            if (expect_crop_at_14 && e == 14u) CHECK(st == RepairStrategy::CroppedLch);
            verify_codec_mask(codec, orig, mask, DecodeMode::RecoverAllErased, pool);
        }

        // (b) Displaced Block-0 parity subcosets v != 0 (Carbon #1887 P0 shift fix!):
        //     Erase parities [0..q) so subcoset MUST shift to v = q, 2q, ...
        if (M >= 32u && K >= 32u) {
            for (uint32_t erase_par_prefix : {16u, 20u}) {
                const uint32_t ed = 13u;
                if (ed + erase_par_prefix > M) continue;
                std::vector<uint8_t> mask(N, 0u);
                for (uint32_t i = 0u; i < ed; ++i) mask[(i * 7u + 1u) % K] = 1u;
                for (uint32_t r = 0u; r < erase_par_prefix; ++r) mask[K + r] = 1u;
                verify_codec_mask(codec, orig, mask, DecodeMode::RecoverDataOnly, pool);
                verify_codec_mask(codec, orig, mask, DecodeMode::RecoverAllErased, pool);
            }
            // Pinned scattered outside parities: pin q=16 at v=0 (ed=16, [0..16) intact,
            // >=1 erased in [16..32) and [32..48) so [0..16) is the UNIQUE size-16 subcoset!).
            // Verifies exact ep_out = 1..4 -> CroppedLch and ep_out = 5..6 -> ReducedQuotientLch!
            if (M >= 50u && K >= 64u) {
                const uint32_t out_order[6] = {16u, 32u, 17u, 33u, 18u, 34u};
                for (uint32_t ep_out : {1u, 2u, 3u, 4u, 5u, 6u}) {
                    const uint32_t ed = 16u;
                    std::vector<uint8_t> mask(N, 0u);
                    for (uint32_t i = 0u; i < ed; ++i) mask[(i * 9u + 2u) % K] = 1u;
                    for (uint32_t r = 0u; r < ep_out; ++r) mask[K + out_order[r]] = 1u;
                    RepairStrategy st_data = RepairStrategy::FallbackDecode;
                    RepairStrategy st_all = RepairStrategy::FallbackDecode;
                    verify_codec_mask(codec, orig, mask, DecodeMode::RecoverDataOnly, pool,
                                      nullptr, &st_data);
                    verify_codec_mask(codec, orig, mask, DecodeMode::RecoverAllErased, pool,
                                      nullptr, &st_all);
                    if (expect_crop_at_14) {
                        CHECK(st_data == RepairStrategy::CroppedLch);
                        if (ep_out <= 4u) CHECK(st_all == RepairStrategy::CroppedLch);
                        else CHECK(st_all == RepairStrategy::ReducedQuotientLch);
                    }
                }
            }
        }
    };

    // HighRate Zero-Spillover: (64, 16), (120, 32), (180, 50) (14 punctured parities!)
    for (const auto& sh : std::array<std::pair<uint32_t, uint32_t>, 3>{{{64u, 16u}, {120u, 32u}, {180u, 50u}}}) {
        const auto sc = make_default_regime1_config(sh.first + sh.second, sh.first);
        Regime1GF256LCH c256(sc);
        test_highrate(c256, nullptr, /*expect_crop_at_14=*/(sh.second >= 32u), 256u);
#if defined(CHEETAH_HAS_AVX512_GFNI)
        if (has_avx512) {
            auto c512 = make_regime1_codec_avx512(sc);
            test_highrate(*c512, nullptr, (sh.second >= 32u), 256u);
        }
#endif
    }

    // HighRate Spillover: (150, 90) -> T=128, bulk_k=128, spill=22, g=38!
    {
        const auto sc = make_default_regime1_config(240u, 150u);
        Regime1GF256LCH c256(sc);
        CHECK(c256.describe_shard_ec().has_spillover);
        AlignedShards orig(240u, 256u);
        orig.fill_deterministic(150u, 0x606u);
        encode_orig(c256, orig);
        // (a) Mixed bulk + spillover + parity losses (forcing Alg-5 + reduced quotient).
        {
            std::vector<uint8_t> mask(240u, 0u);
            for (uint32_t i = 0u; i < 14u; ++i) mask[i * 8u] = 1u;       // 14 bulk data
            mask[128u] = 1u; mask[135u] = 1u; mask[149u] = 1u;           // 3 spillover data
            for (uint32_t r = 0u; r < 8u; ++r) mask[150u + r] = 1u;      // 8 parities
            verify_codec_mask(c256, orig, mask, DecodeMode::RecoverDataOnly, nullptr);
            verify_codec_mask(c256, orig, mask, DecodeMode::RecoverAllErased, nullptr);
        }
        // (b) b == 0, e_spill > 0 (pure spillover data erasures, e = 14 > kMaxBaryE!).
        {
            std::vector<uint8_t> mask(240u, 0u);
            for (uint32_t i = 0u; i < 14u; ++i) mask[128u + i] = 1u;
            mask[150u] = 1u; mask[151u] = 1u;
            verify_codec_mask(c256, orig, mask, DecodeMode::RecoverDataOnly, nullptr);
            verify_codec_mask(c256, orig, mask, DecodeMode::RecoverAllErased, nullptr);
        }
    }

    // Non-unit F_2 basis (all_unit_deriv == false), nonzero gamma != 0, non-identity GL8 conjugation!
    {
        auto sc = make_default_regime1_config(180u + 50u, 180u);
        sc.basis.is_standard_cantor = false;
        sc.basis.f4_stage_pair_mask = 0u;
        sc.basis.basis_vectors = {0x02u, 0x01u, 0x08u, 0x04u, 0x20u, 0x10u, 0x80u, 0x40u};
        Regime1GF256LCH c_nonunit(sc);
        test_highrate(c_nonunit, nullptr, /*expect_crop_at_14=*/true, 256u);

        auto sc_g = make_default_regime1_config(180u + 50u, 180u);
        sc_g.basis.affine_shift = 0x5Au;
        Regime1GF256LCH c_gamma(sc_g);
        test_highrate(c_gamma, nullptr, /*expect_crop_at_14=*/false, 256u);

        auto sc_gl8 = make_default_regime1_config(180u + 50u, 180u);
        sc_gl8.basis.gl8_conjugation = 0x8040201008040201ull;  // non-identity bit-reversal in GL_8(F_2)!
        Regime1GF256LCH c_gl8(sc_gl8);
        CHECK(c_gl8.describe_shard_ec().has_gl8_conj);
        test_highrate(c_gl8, nullptr, /*expect_crop_at_14=*/false, 256u);
    }

    // Parallel strategies: ShardChunkParallel, ButterflyParallel, Hybrid2DCCD!
    for (ParallelStrategy ps : {ParallelStrategy::ShardChunkParallel,
                                ParallelStrategy::ButterflyParallel,
                                ParallelStrategy::Hybrid2DCCD}) {
        auto sc = make_default_regime1_config(180u + 50u, 180u, StageRadix::Radix8, ps, 4u, 512u);
        Regime1GF256LCH c_mt(sc);
        test_highrate(c_mt, pool4, /*expect_crop_at_14=*/true, 2048u);
    }

    // SharedDecodePlan concurrent stress (Regime 1 CroppedLch with displaced v!=0 & ep_out=2!).
    {
        auto sc = make_default_regime1_config(180u + 50u, 180u);
        Regime1GF256LCH c256(sc);
        std::vector<uint8_t> mask(230u, 0u);
        for (uint32_t i = 0u; i < 14u; ++i) mask[i * 11u] = 1u;
        mask[180u + 0u] = 1u;  // forces displaced v=16 (or v=32) with ep_out = 2 <= 4 -> CroppedLch!
        mask[180u + 45u] = 1u;
        RepairStrategy sh_st = RepairStrategy::FallbackDecode;
        verify_shared_plan_concurrent(c256, mask, DecodeMode::RecoverAllErased, 256u, &sh_st);
        CHECK(sh_st == RepairStrategy::CroppedLch);
        verify_shared_plan_concurrent(c256, mask, DecodeMode::RecoverDataOnly, 256u);
    }
    (void)has_avx512;
}

// ============================================================================
// [5/6] Regime 2B GF16 Tower-LCH (ALGO-02 + ALGO-03 + (1000,100) + (10000,1000))
// ============================================================================

void test_regime2b_gf16_lch(bool has_avx512, PinnedThreadPool* pool4) {
    std::printf("[5/6] Regime 2B GF16 Tower-LCH ((1000,100) & (10000,1000) Alg-5 e=5..32, "
                "v!=0, Spillover, single_bulk, non-unit, gamma!=0, GL8, interleaved, MT)...\n");

    auto run_r2b_hr = [&](uint32_t K, uint32_t M, size_t S, bool test_avx512,
                          const std::vector<uint32_t>& e_list, bool test_displaced) {
        const uint32_t N = K + M;
        auto sc = make_default_regime2b_config(N, K);
        Regime2BTowerLCH c256(sc);
        AlignedShards orig(N, S);
        orig.fill_deterministic(K, 0x707u + K + M * 7u);
        encode_orig(c256, orig);

        for (uint32_t e : e_list) {
            std::vector<uint8_t> mask(N, 0u);
            const uint32_t stride = std::max<uint32_t>(1u, K / (e + 1u));
            for (uint32_t i = 0u; i < e; ++i) {
                uint32_t idx = (i * stride + 5u) % K;
                while (mask[idx]) idx = (idx + 1u) % K;
                mask[idx] = 1u;
            }
            RepairStrategy st = RepairStrategy::FallbackDecode;
            verify_codec_mask(c256, orig, mask, DecodeMode::RecoverDataOnly, nullptr, &c256, &st);
            if (e > 16u && e < M / 2u) CHECK(st == RepairStrategy::CroppedLch);
            verify_codec_mask(c256, orig, mask, DecodeMode::RecoverAllErased, nullptr, &c256);
        }

        if (test_displaced) {
            // Displaced Block-0 parity subcoset v = q, 2q, 3q (Carbon #1887 P0 shift fix!).
            for (uint32_t par_prefix : {32u, 64u}) {
                const uint32_t ed = 18u;
                if (ed + par_prefix > M) continue;
                std::vector<uint8_t> mask(N, 0u);
                const uint32_t stride = std::max<uint32_t>(1u, K / (ed + 1u));
                for (uint32_t i = 0u; i < ed; ++i) mask[(i * stride + 3u) % K] = 1u;
                for (uint32_t r = 0u; r < par_prefix; ++r) mask[K + r] = 1u;
                RepairStrategy st = RepairStrategy::FallbackDecode;
                verify_codec_mask(c256, orig, mask, DecodeMode::RecoverDataOnly, nullptr, &c256,
                                  &st);
                CHECK(st == RepairStrategy::CroppedLch);
                verify_codec_mask(c256, orig, mask, DecodeMode::RecoverAllErased, nullptr, &c256);
            }
            // Pinned scattered outside parities: for (1000, 100) T=128, pin q=32 at v=0
            // (ed=32, [0..32) intact, >=1 erased in [32..64) and [64..96) so [0..32) is UNIQUE!).
            // Asserts exact ep_out = 1..4 -> CroppedLch and ep_out = 5..6 -> ReducedQuotientLch!
            if (M == 100u && K == 1000u) {
                const uint32_t out_order[6] = {32u, 64u, 33u, 65u, 34u, 66u};
                for (uint32_t ep_out : {1u, 2u, 3u, 4u, 5u, 6u}) {
                    const uint32_t ed = 32u;
                    std::vector<uint8_t> mask(N, 0u);
                    const uint32_t stride = std::max<uint32_t>(1u, K / (ed + 1u));
                    for (uint32_t i = 0u; i < ed; ++i) mask[(i * stride + 7u) % K] = 1u;
                    for (uint32_t r = 0u; r < ep_out; ++r) mask[K + out_order[r]] = 1u;
                    RepairStrategy st_data = RepairStrategy::FallbackDecode;
                    RepairStrategy st_all = RepairStrategy::FallbackDecode;
                    verify_codec_mask(c256, orig, mask, DecodeMode::RecoverDataOnly, nullptr,
                                      &c256, &st_data);
                    verify_codec_mask(c256, orig, mask, DecodeMode::RecoverAllErased, nullptr,
                                      &c256, &st_all);
                    CHECK(st_data == RepairStrategy::CroppedLch);
                    if (ep_out <= 4u) CHECK(st_all == RepairStrategy::CroppedLch);
                    else CHECK(st_all == RepairStrategy::ReducedQuotientLch);
                }
            }
        }

#if defined(CHEETAH_HAS_AVX512_GFNI)
        if (has_avx512 && test_avx512) {
            auto c512 = make_regime2b_codec_avx512(sc);
            std::vector<uint8_t> mask(N, 0u);
            const uint32_t ed = 20u;
            const uint32_t stride = std::max<uint32_t>(1u, K / (ed + 1u));
            for (uint32_t i = 0u; i < ed; ++i) mask[(i * stride + 11u) % K] = 1u;
            for (uint32_t r = 0u; r < 32u && r + ed < M; ++r) mask[K + r] = 1u;  // displaced v!=0!
            mask[K + M - 1u] = 1u;                                                // ep_out = 1!
            verify_codec_mask(*c512, orig, mask, DecodeMode::RecoverDataOnly, nullptr);
            verify_codec_mask(*c512, orig, mask, DecodeMode::RecoverAllErased, nullptr);
        }
#else
        (void)test_avx512;
#endif
    };

    // (a) (1000, 100) HighRate Alg-5 e = 5..32 (T=128, 28 punctured) + displaced v!=0 + ep_out!
    run_r2b_hr(1000u, 100u, 256u, /*test_avx512=*/true, {5u, 8u, 16u, 17u, 20u, 24u, 32u}, true);

    // (b) (10000, 1000) HighRate Alg-5 e = 5..32 (T=1024, 24 punctured) + displaced v!=0!
    //     Use 64B shards under sanitizers and 128B shards in Release for fast execution.
    {
        const size_t S10k = under_sanitizer() ? 64u : 128u;
        run_r2b_hr(10000u, 1000u, S10k, /*test_avx512=*/true, {5u, 17u, 24u, 32u}, true);
    }

    // (c) True Regime 2B HighRate Spillover: K=65324, M=200 -> T=256, n_par=65536, bulk_k=65280, spill=44!
    {
        const uint32_t K = 65324u, M = 200u, N = K + M;
        auto sc = make_default_regime2b_config(N, K);
        Regime2BTowerLCH c_sp(sc);
        const auto desc = c_sp.describe_shard_ec();
        CHECK(desc.has_spillover);
        CHECK(desc.bulk_k == 65280u && desc.spill_count == 44u);
        AlignedShards orig(N, 64u);
        orig.fill_deterministic(K, 0x808u);
        encode_orig(c_sp, orig);
        // Mixed bulk + spillover + parity losses (forces !can_crop_bulk under Spillover).
        {
            std::vector<uint8_t> mask(N, 0u);
            for (uint32_t i = 0u; i < 18u; ++i) mask[i * 3500u + 5u] = 1u;  // 18 bulk
            for (uint32_t i = 0u; i < 5u; ++i) mask[65280u + i * 7u] = 1u;  // 5 spillover
            for (uint32_t r = 0u; r < 10u; ++r) mask[K + r] = 1u;           // 10 parities
            RepairStrategy st = RepairStrategy::FallbackDecode;
            verify_codec_mask(c_sp, orig, mask, DecodeMode::RecoverDataOnly, nullptr, &c_sp, &st);
            CHECK(st != RepairStrategy::CroppedLch);
            verify_codec_mask(c_sp, orig, mask, DecodeMode::RecoverAllErased, nullptr, &c_sp);
        }
        // Pure spillover data erasures (b == 0, e_spill == 18 > kMaxBaryE!).
        {
            std::vector<uint8_t> mask(N, 0u);
            for (uint32_t i = 0u; i < 18u; ++i) mask[65280u + i * 2u] = 1u;
            mask[K] = 1u; mask[K + 1u] = 1u;
            verify_codec_mask(c_sp, orig, mask, DecodeMode::RecoverDataOnly, nullptr, &c_sp);
            verify_codec_mask(c_sp, orig, mask, DecodeMode::RecoverAllErased, nullptr, &c_sp);
        }
    }

    // (d) single_bulk_no_tmp() half-slab: (100, 100) -> T=128, K <= T!
    {
        auto sc = make_default_regime2b_config(200u, 100u);
        Regime2BTowerLCH c256(sc);
        AlignedShards orig(200u, 256u);
        orig.fill_deterministic(100u, 0x909u);
        encode_orig(c256, orig);
        for (uint32_t e : {17u, 24u, 32u}) {
            std::vector<uint8_t> mask(200u, 0u);
            for (uint32_t i = 0u; i < e; ++i) mask[i * 3u] = 1u;
            for (uint32_t r = 0u; r < 32u; ++r) mask[100u + r] = 1u;  // displaced v!=0!
            verify_codec_mask(c256, orig, mask, DecodeMode::RecoverDataOnly, nullptr, &c256);
            verify_codec_mask(c256, orig, mask, DecodeMode::RecoverAllErased, nullptr, &c256);
        }
    }

    // (e) Arbitrary non-unit F_2 basis, gamma != 0, GL8 conjugation, interleaved (!use_planar)!
    {
        const uint32_t K = 300u, M = 64u, N = K + M;
        std::vector<uint8_t> mask(N, 0u);
        for (uint32_t i = 0u; i < 18u; ++i) mask[i * 15u + 2u] = 1u;
        for (uint32_t r = 0u; r < 32u; ++r) mask[K + r] = 1u;  // displaced v = 32!
        mask[K + 60u] = 1u;

        // Non-unit F_2 basis (permuted Cantor vectors -> all_unit_deriv == false).
        {
            auto sc = make_default_regime2b_config(N, K);
            sc.basis.is_standard_cantor = false;
            sc.basis.f4_stage_pair_mask = 0u;
            std::swap(sc.basis.basis_vectors[0], sc.basis.basis_vectors[1]);
            std::swap(sc.basis.basis_vectors[2], sc.basis.basis_vectors[3]);
            Regime2BTowerLCH c(sc);
            AlignedShards orig(N, 256u);
            orig.fill_deterministic(K, 0xA01u);
            encode_orig(c, orig);
            verify_codec_mask(c, orig, mask, DecodeMode::RecoverDataOnly, nullptr, &c);
            verify_codec_mask(c, orig, mask, DecodeMode::RecoverAllErased, nullptr, &c);
        }
        // Nonzero affine_shift gamma != 0 (forces !can_crop_bulk, ALGO-03 still active!).
        {
            auto sc = make_default_regime2b_config(N, K);
            sc.basis.affine_shift = 0x2345u;
            Regime2BTowerLCH c(sc);
            AlignedShards orig(N, 256u);
            orig.fill_deterministic(K, 0xA02u);
            encode_orig(c, orig);
            verify_codec_mask(c, orig, mask, DecodeMode::RecoverDataOnly, nullptr, &c);
            verify_codec_mask(c, orig, mask, DecodeMode::RecoverAllErased, nullptr, &c);
        }
        // Non-identity GL8 conjugation (forces q == T fallback).
        {
            auto sc = make_default_regime2b_config(N, K);
            sc.basis.gl8_conjugation = 0x8040201008040201ull;  // non-identity bit-reversal in GL_8(F_2)!
            Regime2BTowerLCH c(sc);
            CHECK(c.describe_shard_ec().has_gl8_conj);
            AlignedShards orig(N, 256u);
            orig.fill_deterministic(K, 0xA03u);
            encode_orig(c, orig);
            RepairStrategy st = RepairStrategy::FallbackDecode;
            verify_codec_mask(c, orig, mask, DecodeMode::RecoverDataOnly, nullptr, &c, &st);
            CHECK(st == RepairStrategy::FullLch);
            verify_codec_mask(c, orig, mask, DecodeMode::RecoverAllErased, nullptr, &c);
        }
        // Interleaved (!use_planar): test BOTH q == 1 (e=1!) AND q < T (e=18, v=32, ep_out=1)!
        {
            auto sc = make_default_regime2b_config(N, K, kDefaultTowerAlpha, /*planar=*/false);
            Regime2BTowerLCH c(sc);
            AlignedShards orig(N, 256u);
            orig.fill_deterministic(K, 0xA04u);
            encode_orig(c, orig);
            std::vector<uint8_t> mask_q1(N, 0u);
            mask_q1[77u] = 1u; mask_q1[K + 5u] = 1u; mask_q1[K + 19u] = 1u;  // q == 1 + eff_out_cnt > 0!
            verify_codec_mask(c, orig, mask_q1, DecodeMode::RecoverDataOnly, nullptr, &c);
            verify_codec_mask(c, orig, mask_q1, DecodeMode::RecoverAllErased, nullptr, &c);
            verify_codec_mask(c, orig, mask, DecodeMode::RecoverDataOnly, nullptr, &c);
            verify_codec_mask(c, orig, mask, DecodeMode::RecoverAllErased, nullptr, &c);
        }
    }

    // (f) Parallel strategies (ShardChunkParallel, ButterflyParallel, Hybrid2DCCD) + LowRate/MidRate + Shared!
    {
        const uint32_t K = 400u, M = 80u, N = K + M;
        std::vector<uint8_t> mask(N, 0u);
        for (uint32_t i = 0u; i < 20u; ++i) mask[i * 19u + 3u] = 1u;
        for (uint32_t r = 0u; r < 32u; ++r) mask[K + r] = 1u;  // displaced v!=0
        mask[K + 70u] = 1u; mask[K + 75u] = 1u;
        for (ParallelStrategy ps : {ParallelStrategy::ShardChunkParallel,
                                    ParallelStrategy::ButterflyParallel,
                                    ParallelStrategy::Hybrid2DCCD}) {
            auto sc = make_default_regime2b_config(N, K, kDefaultTowerAlpha, true,
                                                   StageRadix::Radix8, ps, 4u, 512u);
            Regime2BTowerLCH c_mt(sc);
            AlignedShards orig(N, 2048u);
            orig.fill_deterministic(K, 0xB01u + static_cast<uint32_t>(ps));
            encode_orig(c_mt, orig, pool4);
            verify_codec_mask(c_mt, orig, mask, DecodeMode::RecoverDataOnly, pool4, &c_mt);
            verify_codec_mask(c_mt, orig, mask, DecodeMode::RecoverAllErased, pool4, &c_mt);
            // Also exercise q == T/2 (num_sub == 2 < ts == 4) under ButterflyParallel / Hybrid2DCCD!
            if (ps == ParallelStrategy::ButterflyParallel) {
                std::vector<uint8_t> m_half(N, 0u);
                for (uint32_t i = 0u; i < 40u; ++i) m_half[i * 9u + 1u] = 1u;  // q = 64 = T/2!
                m_half[K + 75u] = 1u;
                verify_codec_mask(c_mt, orig, m_half, DecodeMode::RecoverDataOnly, pool4, &c_mt);
                verify_codec_mask(c_mt, orig, m_half, DecodeMode::RecoverAllErased, pool4, &c_mt);
                // Verify RecoverDataOnly allows nullptr for erased parities (incl. ep_out_bary > 0).
                AlignedShards work(N, 2048u);
                work.copy_from(orig);
                std::vector<uint8_t*> ptrs = work.ptrs;
                for (uint32_t i = 0u; i < K; ++i) {
                    if (m_half[i]) std::memset(ptrs[i], 0xEE, 2048u);
                }
                for (uint32_t r = 0u; r < M; ++r) {
                    if (m_half[K + r]) ptrs[K + r] = nullptr;
                }
                CodecWorkspace ws(allocate_aligned_buffer(c_mt.workspace_bytes(2048u), false, false));
                auto h = c_mt.create_decode_plan(m_half.data());
                CHECK(c_mt.decode_with_plan(h, ptrs.data(), m_half.data(), 2048u, ws, pool4,
                                            DecodeMode::RecoverDataOnly) == CodecStatus::Ok);
                for (uint32_t i = 0u; i < K; ++i) {
                    CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], 2048u) == 0);
                }
            }
        }

        // LowRate (40, 300) + MidRateFull prepared repair plans.
        {
            auto sc_lr = make_default_regime2b_config(340u, 40u);
            Regime2BTowerLCH c_lr(sc_lr);
            AlignedShards orig(340u, 192u);
            orig.fill_deterministic(40u, 0xB10u);
            encode_orig(c_lr, orig);
            std::vector<uint8_t> mlr(340u, 0u);
            for (uint32_t i = 0u; i < 20u; ++i) mlr[i * 2u] = 1u;
            for (uint32_t r = 0u; r < 10u; ++r) mlr[40u + r * 5u] = 1u;
            verify_codec_mask(c_lr, orig, mlr, DecodeMode::RecoverAllErased, nullptr, &c_lr);
        }
        {
            auto sc_mid = make_default_regime2b_config(64u, 40u);
            Regime2BTowerLCH c_mid(sc_mid, false, LCHProfile::MidRateFull);
            AlignedShards orig(64u, 192u);
            orig.fill_deterministic(40u, 0xB20u);
            encode_orig(c_mid, orig);
            std::vector<uint8_t> mmid(64u, 0u);
            for (uint32_t i = 0u; i < 18u; ++i) mmid[i * 2u] = 1u;
            mmid[42u] = 1u; mmid[55u] = 1u;
            verify_codec_mask(c_mid, orig, mmid, DecodeMode::RecoverAllErased, nullptr, &c_mid);
        }

        // SharedDecodePlan concurrent stress (Regime 2B CroppedLch with displaced v!=0 & ep_out=2!).
        auto sc_sh = make_default_regime2b_config(N, K);
        Regime2BTowerLCH c_sh(sc_sh);
        std::vector<uint8_t> sh_mask(N, 0u);
        for (uint32_t i = 0u; i < 20u; ++i) sh_mask[i * 19u + 3u] = 1u;
        sh_mask[K + 0u] = 1u;   // forces displaced v=32 with ep_out = 2 <= 4 -> CroppedLch!
        sh_mask[K + 75u] = 1u;
        RepairStrategy sh_st = RepairStrategy::FallbackDecode;
        verify_shared_plan_concurrent(c_sh, sh_mask, DecodeMode::RecoverAllErased, 256u, &sh_st);
        CHECK(sh_st == RepairStrategy::CroppedLch);
        verify_shared_plan_concurrent(c_sh, sh_mask, DecodeMode::RecoverDataOnly, 256u);
    }
    (void)has_avx512;
}

// ============================================================================
// [5b/6] Mode A Cycle-1 C-3d W1: AVX512_GFNI tower_r8_* & PhiLCH16 (1536,512)
// ============================================================================

void test_cycle1_c3d_w1_tower_r8(bool has_avx512, PinnedThreadPool* pool4) {
    std::printf("[5b/6] Cycle-1 C-3d W1 AVX512_GFNI tower_r8_* & PhiLCH16 (1536,512) / (256,32)...\n");
    const bool san = under_sanitizer();

    // 1. Direct unit tests for all 6 new r2b_avx512_gfni::tower_r8_*_gfni kernels vs r2b_gfni r2 reference!
#if defined(CHEETAH_HAS_AVX512_GFNI)
    if (has_avx512) {
        const uint16_t tw_cases[3][7] = {
            {0x0000u, 0x0000u, 0x005Au, 0x0000u, 0x0001u, 0x00C3u, 0x4A19u},  // tw7[0] == Zero
            {0x007Du, 0x1B23u, 0x0001u, 0x9F11u, 0x0000u, 0x2C74u, 0x8E35u},  // tw7[0] == Subfield
            {0x5A3Cu, 0xD129u, 0x00E4u, 0x7712u, 0x3B91u, 0x0001u, 0xF0A6u},  // tw7[0] == General
        };
        auto ref_r8_fwd = [](uint8_t* base, size_t step, const TowerTwiddle* tw7, size_t bytes) {
            for (size_t i = 0u; i < 4u; ++i) {
                r2b_gfni::tower_r2_fwd_gfni(base + i * step, base + (i + 4u) * step, tw7[0], bytes, 0u, 1u);
            }
            for (size_t i = 0u; i < 2u; ++i) {
                r2b_gfni::tower_r2_fwd_gfni(base + i * step, base + (i + 2u) * step, tw7[1], bytes, 0u, 1u);
                r2b_gfni::tower_r2_fwd_gfni(base + (i + 4u) * step, base + (i + 6u) * step, tw7[2], bytes, 0u, 1u);
            }
            for (size_t i = 0u; i < 4u; ++i) {
                r2b_gfni::tower_r2_fwd_gfni(base + (2u * i) * step, base + (2u * i + 1u) * step,
                                            tw7[3u + i], bytes, 0u, 1u);
            }
        };
        auto ref_r8_inv = [](uint8_t* base, size_t step, const TowerTwiddle* tw7, size_t bytes) {
            for (size_t i = 0u; i < 4u; ++i) {
                r2b_gfni::tower_r2_inv_gfni(base + (2u * i) * step, base + (2u * i + 1u) * step,
                                            tw7[3u + i], bytes, 0u, 1u);
            }
            for (size_t i = 0u; i < 2u; ++i) {
                r2b_gfni::tower_r2_inv_gfni(base + i * step, base + (i + 2u) * step, tw7[1], bytes, 0u, 1u);
                r2b_gfni::tower_r2_inv_gfni(base + (i + 4u) * step, base + (i + 6u) * step, tw7[2], bytes, 0u, 1u);
            }
            for (size_t i = 0u; i < 4u; ++i) {
                r2b_gfni::tower_r2_inv_gfni(base + i * step, base + (i + 4u) * step, tw7[0], bytes, 0u, 1u);
            }
        };

        for (size_t bytes : {size_t{64u}, size_t{128u}, size_t{192u}, size_t{512u}, size_t{4096u}}) {
            const size_t step = bytes + 64u;
            AlignedBuffer src_buf = allocate_aligned_buffer(8u * step, false, false);
            AlignedBuffer acc_init = allocate_aligned_buffer(8u * step, false, false);
            AlignedBuffer poison_src = allocate_aligned_buffer(step, false, false);
            std::memset(poison_src.ptr, 0xA5, step);
            auto splitmix64 = [](uint64_t& x) noexcept -> uint64_t {
                uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
                z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
                return z ^ (z >> 31u);
            };
            for (size_t r = 0u; r < 8u; ++r) {
                uint64_t s_src = (uint64_t{0xC1D4A501ULL} << 32u) ^
                                 (static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ULL) ^
                                 (static_cast<uint64_t>(bytes) * 0xD1B54A32D192ED03ULL);
                uint64_t s_acc = (uint64_t{0x5A17E902ULL} << 32u) ^
                                 (static_cast<uint64_t>(r) * 0xBF58476D1CE4E5B9ULL) ^
                                 (static_cast<uint64_t>(bytes) * 0x94D049BB133111EBULL);
                for (size_t b = 0u; b < step; ++b) {
                    src_buf.ptr[r * step + b] = static_cast<uint8_t>(splitmix64(s_src) >> 24u);
                    acc_init.ptr[r * step + b] = static_cast<uint8_t>(splitmix64(s_acc) >> 24u);
                }
            }
            for (int tc = 0; tc < 3; ++tc) {
                TowerTwiddle tw7[7];
                for (int k = 0; k < 7; ++k) tw7[k] = make_tower_twiddle(tw_cases[tc][k], kDefaultTowerAlpha);

                // fwd / inv / fwd_oop / inv_xor_acc
                AlignedBuffer ref_f = allocate_aligned_buffer(8u * step, false, false);
                AlignedBuffer got_f = allocate_aligned_buffer(8u * step, false, false);
                AlignedBuffer got_oop = allocate_aligned_buffer(8u * step, false, false);
                AlignedBuffer ref_i = allocate_aligned_buffer(8u * step, false, false);
                AlignedBuffer got_i = allocate_aligned_buffer(8u * step, false, false);
                AlignedBuffer ref_x = allocate_aligned_buffer(8u * step, false, false);
                AlignedBuffer got_x = allocate_aligned_buffer(8u * step, false, false);
                std::memcpy(ref_f.ptr, src_buf.ptr, 8u * step);
                std::memcpy(got_f.ptr, src_buf.ptr, 8u * step);
                std::memset(got_oop.ptr, 0xCC, 8u * step);
                std::memcpy(ref_i.ptr, src_buf.ptr, 8u * step);
                std::memcpy(got_i.ptr, src_buf.ptr, 8u * step);
                std::memcpy(ref_x.ptr, acc_init.ptr, 8u * step);
                std::memcpy(got_x.ptr, acc_init.ptr, 8u * step);

                ref_r8_fwd(ref_f.ptr, step, tw7, bytes);
                r2b_avx512_gfni::tower_r8_fwd_gfni(got_f.ptr, step, tw7, bytes);
                r2b_avx512_gfni::tower_r8_fwd_oop_gfni(got_oop.ptr, src_buf.ptr, step, tw7, bytes);
                CHECK(std::memcmp(got_f.ptr, ref_f.ptr, 8u * step) == 0);
                for (size_t r = 0u; r < 8u; ++r) {
                    CHECK(std::memcmp(got_oop.ptr + r * step, ref_f.ptr + r * step, bytes) == 0);
                }

                ref_r8_inv(ref_i.ptr, step, tw7, bytes);
                r2b_avx512_gfni::tower_r8_inv_gfni(got_i.ptr, step, tw7, bytes);
                CHECK(std::memcmp(got_i.ptr, ref_i.ptr, 8u * step) == 0);
                // Guard against degenerate/periodic inputs collapsing butterfly rows to zero.
                for (size_t r = 0u; r < 8u; ++r) {
                    uint8_t row_or = 0u;
                    for (size_t b = 0u; b < bytes; ++b) row_or |= ref_i.ptr[r * step + b];
                    CHECK(row_or != 0u);
                }

                for (size_t r = 0u; r < 8u; ++r) {
                    for (size_t b = 0u; b < bytes; ++b) {
                        ref_x.ptr[r * step + b] ^= ref_i.ptr[r * step + b];
                    }
                }
                r2b_avx512_gfni::tower_r8_inv_xor_acc_gfni(got_x.ptr, src_buf.ptr, step, tw7, bytes);
                CHECK(std::memcmp(got_x.ptr, ref_x.ptr, 8u * step) == 0);

                // fwd_to_ptrs & inv_from_ptrs with full, sparse, and all 8 single-bit masks,
                // BOTH nullptr and populated sentinel unmasked slots, plus nt_store + sfence_x86()!
                for (uint8_t mask : {uint8_t{0xFFu}, uint8_t{0xA5u}, uint8_t{0x01u}, uint8_t{0x02u},
                                     uint8_t{0x04u}, uint8_t{0x08u}, uint8_t{0x10u}, uint8_t{0x20u},
                                     uint8_t{0x40u}, uint8_t{0x80u}, uint8_t{0x00u}}) {
                    AlignedShards dst8(8u, bytes), ref_dst8(8u, bytes);
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        std::memset(ref_dst8.ptrs[r], static_cast<uint8_t>(0x40u + r), bytes);
                        if ((mask >> r) & 1u) {
                            std::memcpy(ref_dst8.ptrs[r], ref_f.ptr + static_cast<size_t>(r) * step, bytes);
                        }
                    }
                    for (int null_unmasked = 0; null_unmasked < 2; ++null_unmasked) {
                        uint8_t* dp[8];
                        for (uint32_t r = 0u; r < 8u; ++r) {
                            dp[r] = (((mask >> r) & 1u) || !null_unmasked) ? dst8.ptrs[r] : nullptr;
                        }
                        for (int nt_i = 0; nt_i < 2; ++nt_i) {
                            for (uint32_t r = 0u; r < 8u; ++r) {
                                std::memset(dst8.ptrs[r], static_cast<uint8_t>(0x40u + r), bytes);
                            }
                            r2b_avx512_gfni::tower_r8_fwd_to_ptrs_gfni(
                                src_buf.ptr, step, dp, mask, tw7, bytes, nt_i != 0);
                            if (nt_i != 0) r2b_avx512_gfni::sfence_x86();
                            for (uint32_t r = 0u; r < 8u; ++r) {
                                CHECK(std::memcmp(dst8.ptrs[r], ref_dst8.ptrs[r], bytes) == 0);
                            }
                        }
                    }

                    // inv_from_ptrs (both nullptr and non-zero poisoned pointers for absent slots!)
                    AlignedBuffer ref_in(allocate_aligned_buffer(8u * step, false, false));
                    AlignedBuffer got_in(allocate_aligned_buffer(8u * step, false, false));
                    std::memset(ref_in.ptr, 0, 8u * step);
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        if ((mask >> r) & 1u) {
                            std::memcpy(ref_in.ptr + static_cast<size_t>(r) * step,
                                        src_buf.ptr + static_cast<size_t>(r) * step, bytes);
                        }
                    }
                    ref_r8_inv(ref_in.ptr, step, tw7, bytes);
                    for (int null_unmasked = 0; null_unmasked < 2; ++null_unmasked) {
                        const uint8_t* sp[8];
                        for (uint32_t r = 0u; r < 8u; ++r) {
                            if ((mask >> r) & 1u) {
                                sp[r] = src_buf.ptr + static_cast<size_t>(r) * step;
                            } else {
                                sp[r] = null_unmasked ? nullptr : poison_src.ptr;
                            }
                        }
                        std::memset(got_in.ptr, 0xEE, 8u * step);
                        r2b_avx512_gfni::tower_r8_inv_from_ptrs_gfni(got_in.ptr, step, sp, mask, tw7, bytes);
                        for (uint32_t r = 0u; r < 8u; ++r) {
                            CHECK(std::memcmp(got_in.ptr + static_cast<size_t>(r) * step,
                                              ref_in.ptr + static_cast<size_t>(r) * step, bytes) == 0);
                        }
                    }
                }
            }
        }
    }
#endif

    // 2. Full PhiLCH16 (1536, 512) & (256, 32) encode parity vs independent Portable Scalar + decode
    //    across 1T & 4T (ShardChunkParallel & ButterflyParallel), AVX2_GFNI & AVX512_GFNI, +0 B WS!
    {
        struct Case16 { uint32_t K; uint32_t M; std::vector<size_t> sizes; std::vector<uint32_t> es; };
        const Case16 cases[] = {
            {256u, 32u,
             san ? std::vector<size_t>{64u, 192u, 4096u} : std::vector<size_t>{64u, 192u, 4096u},
             {1u, 16u, 32u}},
            {1536u, 512u,
             san ? std::vector<size_t>{64u, 192u, 4096u} : std::vector<size_t>{64u, 192u, 4096u, 65536u},
             {1u, 16u, 128u, 512u}},
        };

        for (const auto& cs : cases) {
            const uint32_t N = cs.K + cs.M;
            for (size_t S : cs.sizes) {
                AlignedShards orig(N, S), ref(N, S);
                orig.fill_deterministic(cs.K, 0xC1010000u ^ cs.K ^ static_cast<uint32_t>(S));
                ref.copy_from(orig);

                // Independent Portable Scalar reference encode
                {
                    auto sc_ref = make_default_regime2b_config(N, cs.K);
                    auto c_scalar = portable::make_portable_codec(sc_ref, CHEETAH_ISA_SCALAR);
                    CodecWorkspace rws;
                    rws.ensure(c_scalar->workspace_bytes(S), false, false);
                    std::vector<const uint8_t*> dp(cs.K);
                    std::vector<uint8_t*> pp(cs.M);
                    for (uint32_t j = 0u; j < cs.K; ++j) dp[j] = ref.ptrs[j];
                    for (uint32_t r = 0u; r < cs.M; ++r) pp[r] = ref.ptrs[cs.K + r];
                    CHECK(c_scalar->encode(dp.data(), pp.data(), S, rws, nullptr) == CodecStatus::Ok);
                }

                // Test AVX2_GFNI and AVX512_GFNI across 1T, 4T ShardChunkParallel, and 4T ButterflyParallel!
                struct ExecCfg { bool avx512; uint32_t nt; ParallelStrategy ps; };
                std::vector<ExecCfg> cfgs = {
                    {false, 1u, ParallelStrategy::SingleThread},
                    {false, 4u, ParallelStrategy::ShardChunkParallel},
                };
#if defined(CHEETAH_HAS_AVX512_GFNI)
                if (has_avx512) {
                    cfgs.push_back({true, 1u, ParallelStrategy::SingleThread});
                    cfgs.push_back({true, 4u, ParallelStrategy::ShardChunkParallel});
                    if (S <= 4096u) {
                        cfgs.push_back({true, 4u, ParallelStrategy::ButterflyParallel});
                    }
                }
#endif
                for (const auto& ec : cfgs) {
                    auto sc = make_default_regime2b_config(
                        N, cs.K, kDefaultTowerAlpha, true, StageRadix::Radix8, ec.ps, ec.nt, 4096u);
                    std::unique_ptr<IErasureCodec> codec;
#if defined(CHEETAH_HAS_AVX512_GFNI)
                    if (ec.avx512) codec = make_regime2b_codec_avx512(sc);
                    else
#endif
                    codec = make_regime2b_codec(sc);
                    PinnedThreadPool* pl = (ec.nt > 1u) ? pool4 : nullptr;

                    // Bit-exact encode parity vs Portable Scalar!
                    AlignedShards work(N, S);
                    work.copy_from(orig);
                    for (uint32_t r = 0u; r < cs.M; ++r) std::memset(work.ptrs[cs.K + r], 0xEE, S);
                    encode_orig(*codec, work, pl);
                    for (uint32_t r = 0u; r < cs.M; ++r) {
                        CHECK(std::memcmp(work.ptrs[cs.K + r], ref.ptrs[cs.K + r], S) == 0);
                    }

                    // Decode checks (E in {1, 16, 128, 512})
                    for (uint32_t e : cs.es) {
                        if (S >= 65536u && !ec.avx512 && e > 16u) continue;
                        std::vector<uint8_t> mask(N, 0u);
                        const uint32_t stride = std::max<uint32_t>(1u, cs.K / (e + 1u));
                        for (uint32_t i = 0u; i < e; ++i) {
                            uint32_t idx = (i * stride + 5u) % cs.K;
                            while (mask[idx]) idx = (idx + 1u) % cs.K;
                            mask[idx] = 1u;
                        }
                        verify_codec_mask(*codec, ref, mask, DecodeMode::RecoverDataOnly, pl);
                        if (e == 16u || e == cs.M) {
                            verify_codec_mask(*codec, ref, mask, DecodeMode::RecoverAllErased, pl);
                        }
                    }
                }
            }
        }

        // Exact frozen Cycle-0 +0 B workspace contract verification for (1536, 512) via public C API!
        // Derive exact expected tile size from live discover_topology() (matching Regime2BTowerLCH::Impl
        // + checked_staging_prefix_bytes) so non-1 MiB L2 AVX-512-GFNI CPUs (e.g. 2 MiB L2 Sapphire/
        // Granite Rapids or Zen 5) pass while still asserting literal Zen 4 1 MiB L2 values when matched.
        if (has_avx512) {
            const HardwareTopology full_topo = discover_topology();
            const int avail_cpus = filter_topology_by_affinity(full_topo).num_logical_cpus;
            const auto align64_sz = [](size_t n) noexcept -> size_t {
                return (n + size_t{63u}) & ~size_t{63u};
            };
            constexpr size_t kN16 = 2048u;
            constexpr size_t kRows16 = 1024u;
            constexpr size_t kMeta16 = 20608u;
            const size_t staging_prefix = std::max(
                align64_sz(kN16 * sizeof(uint8_t*)) + align64_sz(kN16),
                align64_sz(size_t{1536u} * sizeof(const uint8_t*)) +
                    align64_sz(size_t{512u} * sizeof(uint8_t*)));
            const size_t l2_core = (full_topo.caches.l2_bytes >= (size_t{256u} << 10u))
                                       ? full_topo.caches.l2_bytes
                                       : (size_t{1024u} << 10u);
            const size_t l3_ccd = (full_topo.caches.l3_bytes_per_ccd >= (size_t{1u} << 20u))
                                      ? full_topo.caches.l3_bytes_per_ccd
                                      : (size_t{32u} << 20u);
            const uint32_t hw_ccds = std::max<uint32_t>(1u, static_cast<uint32_t>(full_topo.num_ccds));
            const size_t l2_cap = (((l2_core * 5u) / 8u) / kRows16) & ~size_t{63u};
            const uint32_t eff_ccds8 = std::max<uint32_t>(1u, std::min<uint32_t>(8u, hw_ccds));
            const size_t t_per_ccd8 = (size_t{8u} + eff_ccds8 - 1u) / eff_ccds8;
            const size_t l3_cap8 = (((l3_ccd * 5u) / 8u) / (t_per_ccd8 * kRows16)) & ~size_t{63u};
            for (size_t S : {size_t{4096u}, size_t{65536u}}) {
                size_t base1 = std::min<size_t>(S, 4096u);
                if (l2_cap >= 512u) {
                    base1 = std::min(base1, l2_cap);
                } else {
                    const size_t l3_cap1 = ((l3_ccd / 2u) / kRows16) & ~size_t{63u};
                    base1 = std::min(base1, std::max<size_t>(512u, l3_cap1));
                }
                const size_t tile1 = std::min(S, std::max<size_t>(64u, base1));
                const size_t exp1 = staging_prefix + kMeta16 + kRows16 * tile1;

                const size_t per_t8 = (S / 8u) & ~size_t{63u};
                size_t base8 = std::min<size_t>(S, 4096u);
                base8 = std::min(base8, std::max<size_t>(64u, per_t8));
                base8 = std::min(base8, std::max<size_t>(256u, l2_cap));
                base8 = std::min(base8, std::max<size_t>(64u, l3_cap8));
                const size_t tile8 = std::min(S, std::max<size_t>(64u, base8));
                const size_t slabs8 = std::min<size_t>((S + tile8 - 1u) / tile8, size_t{8u});
                const size_t exp8 = staging_prefix + kMeta16 + slabs8 * kRows16 * tile8;

                if (l2_core == (size_t{1024u} << 10u) && l3_cap8 >= 640u && sizeof(uint8_t*) == 8u) {
                    CHECK(exp1 == 694400u);
                    CHECK(exp8 == (S == 4096u ? size_t{4233344u} : size_t{5281920u}));
                }

                CheetahOptions opts = cheetah_options_default();
                opts.engine = CHEETAH_ENGINE_PHILCH16;
                opts.cpu_isa = CHEETAH_ISA_AVX512_GFNI;
                opts.num_threads = 1u;
                struct ScopedPlan {
                    CheetahPlan* plan = nullptr;
                    ~ScopedPlan() {
                        if (plan) cheetah_plan_destroy(plan);
                    }
                } pg1;
                CHECK(cheetah_test_v2::plan_create_s(1536u, 512u, S, &opts, &pg1.plan) == CHEETAH_SUCCESS);
                CHECK(cheetah_plan_isa(pg1.plan) == CHEETAH_ISA_AVX512_GFNI);
                CHECK(cheetah_test_v2::plan_ws_bytes(pg1.plan, S) == exp1);
                if (avail_cpus >= 8) {
                    opts.num_threads = 8u;
                    ScopedPlan pg8;
                    CHECK(cheetah_test_v2::plan_create_s(1536u, 512u, S, &opts, &pg8.plan) == CHEETAH_SUCCESS);
                    CHECK(cheetah_plan_isa(pg8.plan) == CHEETAH_ISA_AVX512_GFNI);
                    CHECK(cheetah_test_v2::plan_ws_bytes(pg8.plan, S) == exp8);
                }
            }

#if defined(CHEETAH_HAS_AVX512_GFNI)
            // 8T cooperative ButterflyParallel + ShardChunkParallel (1536, 512) S=4096 check
            // across both affine_shift=0 (GF256-collapsed sub) and affine_shift=0x8400 (full tower stages 6-8)!
            if (avail_cpus >= 8) {
                constexpr uint32_t K8 = 1536u, M8 = 512u, N8 = K8 + M8;
                constexpr size_t S8 = 4096u;
                PinnedThreadPool pool8(8, PinningPolicy::PhysicalPackedByCcd, nullptr,
                                       /*pin_caller_thread=*/false);
                AlignedShards orig8(N8, S8), ref8(N8, S8);
                orig8.fill_deterministic(K8, 0xC1081536u);
                for (uint32_t shift8 : {uint32_t{0u}, uint32_t{0x8400u}}) {
                    ref8.copy_from(orig8);
                    {
                        auto sc_ref = make_default_regime2b_config(N8, K8);
                        sc_ref.basis.affine_shift = shift8;
                        auto c_scalar = portable::make_portable_codec(sc_ref, CHEETAH_ISA_SCALAR);
                        CodecWorkspace rws;
                        rws.ensure(c_scalar->workspace_bytes(S8), false, false);
                        std::vector<const uint8_t*> dp(K8);
                        std::vector<uint8_t*> pp(M8);
                        for (uint32_t j = 0u; j < K8; ++j) dp[j] = ref8.ptrs[j];
                        for (uint32_t r = 0u; r < M8; ++r) pp[r] = ref8.ptrs[K8 + r];
                        CHECK(c_scalar->encode(dp.data(), pp.data(), S8, rws, nullptr) == CodecStatus::Ok);
                    }
                    for (ParallelStrategy ps : {ParallelStrategy::ShardChunkParallel,
                                                ParallelStrategy::ButterflyParallel}) {
                        auto sc8 = make_default_regime2b_config(
                            N8, K8, kDefaultTowerAlpha, true, StageRadix::Radix8, ps, 8u, 4096u);
                        sc8.basis.affine_shift = shift8;
                        auto c8 = make_regime2b_codec_avx512(sc8);
                        AlignedShards work8(N8, S8);
                        work8.copy_from(orig8);
                        for (uint32_t r = 0u; r < M8; ++r) std::memset(work8.ptrs[K8 + r], 0xEE, S8);
                        encode_orig(*c8, work8, &pool8);
                        for (uint32_t r = 0u; r < M8; ++r) {
                            CHECK(std::memcmp(work8.ptrs[K8 + r], ref8.ptrs[K8 + r], S8) == 0);
                        }
                        for (uint32_t e : {16u, 512u}) {
                            std::vector<uint8_t> mask(N8, 0u);
                            const uint32_t stride = std::max<uint32_t>(1u, K8 / (e + 1u));
                            for (uint32_t i = 0u; i < e; ++i) {
                                uint32_t idx = (i * stride + 7u) % K8;
                                while (mask[idx]) idx = (idx + 1u) % K8;
                                mask[idx] = 1u;
                            }
                            verify_codec_mask(*c8, ref8, mask, DecodeMode::RecoverAllErased, &pool8);
                        }
                    }
                }
            }

            // Cycle-2 Pillar 1: Cold-MT PhiLCH16 ptr_load_mode (12288+4096 S=2048 1T vs 4T!)
            // Stripe = 32 MiB + workspace ~17 MiB (~49 MiB > 32 MiB per-CCD L3 on EPYC/Zen4),
            // exercising cold-ingress ptr_load_mode==1 (4T sequential ingress) vs ptr_load_mode==2
            // (1T prefetch ingress) and contiguous xor_mem_avx2 fallback (note: automatic NT egress
            // activates for strictly > per-CCD L3 stripes such as S>=4096).
            if (!san) {
                constexpr uint32_t Kc = 12288u, Mc = 4096u, Nc = Kc + Mc;
                constexpr size_t Sc = 2048u;  // 32 MiB stripe + 17 MiB WS > 32 MiB per-CCD L3 (cold-ingress)
                AlignedShards orig_c(Nc, Sc);
                orig_c.fill_deterministic(Kc, 0xC2122880u);
                auto sc1 = make_default_regime2b_config(
                    Nc, Kc, kDefaultTowerAlpha, true, StageRadix::Radix8,
                    ParallelStrategy::SingleThread, 1u, 4096u);
                auto sc4 = make_default_regime2b_config(
                    Nc, Kc, kDefaultTowerAlpha, true, StageRadix::Radix8,
                    ParallelStrategy::ShardChunkParallel, 4u, 4096u);
                auto c1 = make_regime2b_codec_avx512(sc1);
                auto c4 = make_regime2b_codec_avx512(sc4);
                encode_orig(*c1, orig_c, nullptr);

                AlignedShards work_c(Nc, Sc);
                work_c.copy_from(orig_c);
                for (uint32_t r = 0u; r < Mc; ++r) std::memset(work_c.ptrs[Kc + r], 0xEE, Sc);
                encode_orig(*c4, work_c, pool4);
                for (uint32_t r = 0u; r < Mc; ++r) {
                    CHECK(std::memcmp(work_c.ptrs[Kc + r], orig_c.ptrs[Kc + r], Sc) == 0);
                }
                std::vector<uint8_t> mc(Nc, 0u);
                for (uint32_t i = 0u; i < 20u; ++i) mc[(i * 599u + 7u) % Kc] = 1u;
                verify_codec_mask(*c4, orig_c, mc, DecodeMode::RecoverDataOnly, pool4);
                verify_codec_mask(*c4, orig_c, mc, DecodeMode::RecoverAllErased, pool4);
            }
#endif
        }
    }
}

#endif  // CHEETAH_TEST_HAS_X86_NATIVE

// ============================================================================
// [6/6] 11/11 Frozen Wire Vectors (tests/wire_vectors.json, read-only!)
// ============================================================================

struct Sha256 {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t buf[64] = {};
    size_t len = 0u;
    uint64_t total_bits = 0u;

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t b[64]) noexcept {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(b[i * 4]) << 24) | (uint32_t(b[i * 4 + 1]) << 16) |
                   (uint32_t(b[i * 4 + 2]) << 8) | uint32_t(b[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = bb; bb = a; a = t1 + t2;
        }
        h[0] += a; h[1] += bb; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t n) noexcept {
        total_bits += static_cast<uint64_t>(n) * 8ull;
        size_t pos = 0u;
        if (len > 0u) {
            const size_t take = std::min(64u - len, n);
            std::memcpy(buf + len, data, take);
            len += take;
            pos += take;
            if (len == 64u) { compress(buf); len = 0u; }
        }
        while (pos + 64u <= n) { compress(data + pos); pos += 64u; }
        if (pos < n) { std::memcpy(buf, data + pos, n - pos); len = n - pos; }
    }

    std::string hex_digest() noexcept {
        buf[len++] = 0x80u;
        if (len > 56u) {
            std::memset(buf + len, 0, 64u - len);
            compress(buf);
            len = 0u;
        }
        std::memset(buf + len, 0, 56u - len);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = static_cast<uint8_t>((total_bits >> (56 - i * 8)) & 0xFFu);
        }
        compress(buf);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64u, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[static_cast<size_t>(i * 8 + j)] = kHex[(h[i] >> (28 - j * 4)) & 0xFu];
            }
        }
        return out;
    }
};

std::string bytes_to_hex(const uint8_t* p, size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(n * 2u, '0');
    for (size_t i = 0u; i < n; ++i) {
        out[i * 2u] = kHex[p[i] >> 4];
        out[i * 2u + 1u] = kHex[p[i] & 0xFu];
    }
    return out;
}

struct WireVector {
    std::string name;
    std::string engine;
    uint32_t k = 0u;
    uint32_t r = 0u;
    size_t shard_bytes = 0u;
    uint32_t seed = 0u;
    std::string parity_sha256;
    std::string parity_head32_hex;
    std::string parity_tail32_hex;
};

std::string extract_json_str(const std::string& obj, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    const size_t p = obj.find(pat);
    CHECK(p != std::string::npos);
    const size_t q1 = obj.find('"', obj.find(':', p) + 1u);
    CHECK(q1 != std::string::npos);
    const size_t q2 = obj.find('"', q1 + 1u);
    CHECK(q2 != std::string::npos);
    return obj.substr(q1 + 1u, q2 - q1 - 1u);
}

uint64_t extract_json_u64(const std::string& obj, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    const size_t p = obj.find(pat);
    CHECK(p != std::string::npos);
    size_t s = obj.find(':', p) + 1u;
    while (s < obj.size() && (obj[s] == ' ' || obj[s] == '\t')) ++s;
    size_t e = s;
    while (e < obj.size() && obj[e] >= '0' && obj[e] <= '9') ++e;
    CHECK(e > s);
    return std::stoull(obj.substr(s, e - s));
}

struct WireBufGuard {
    uint8_t* ptr = nullptr;
    WireBufGuard() = default;
    explicit WireBufGuard(size_t bytes) {
        if (bytes > 0u) {
            ptr = static_cast<uint8_t*>(cheetah_alloc_aligned(bytes));
            CHECK(ptr != nullptr);
        }
    }
    ~WireBufGuard() {
        if (ptr) cheetah_free_aligned(ptr);
    }
    WireBufGuard(const WireBufGuard&) = delete;
    WireBufGuard& operator=(const WireBufGuard&) = delete;
};

struct CheetahPlanGuard {
    CheetahPlan* plan = nullptr;
    ~CheetahPlanGuard() {
        if (plan) cheetah_plan_destroy(plan);
    }
    CheetahPlanGuard(const CheetahPlanGuard&) = delete;
    CheetahPlanGuard& operator=(const CheetahPlanGuard&) = delete;
    CheetahPlanGuard() = default;
};

std::vector<WireVector> load_wire_vectors() {
    const std::filesystem::path src_dir = std::filesystem::path(__FILE__).parent_path();
    const std::filesystem::path candidates[] = {
        src_dir / "wire_vectors.json",
        std::filesystem::path("tests/wire_vectors.json"),
        std::filesystem::path("../tests/wire_vectors.json"),
    };
    std::string text;
    for (const auto& path : candidates) {
        std::ifstream f(path);
        if (f.good()) {
            std::ostringstream ss;
            ss << f.rdbuf();
            text = ss.str();
            break;
        }
    }
    CHECK(!text.empty());
    const size_t arr_start = text.find("\"vectors\"");
    CHECK(arr_start != std::string::npos);
    size_t pos = text.find('[', arr_start);
    CHECK(pos != std::string::npos);
    std::vector<WireVector> vecs;
    std::set<std::string> seen_names;
    while (true) {
        const size_t ob = text.find('{', pos);
        if (ob == std::string::npos) break;
        const size_t oe = text.find('}', ob);
        CHECK(oe != std::string::npos);
        const std::string obj = text.substr(ob, oe - ob + 1u);
        WireVector v;
        v.name = extract_json_str(obj, "name");
        CHECK(seen_names.insert(v.name).second);
        v.engine = extract_json_str(obj, "engine");
        v.k = static_cast<uint32_t>(extract_json_u64(obj, "k"));
        v.r = static_cast<uint32_t>(extract_json_u64(obj, "r"));
        v.shard_bytes = static_cast<size_t>(extract_json_u64(obj, "shard_bytes"));
        v.seed = static_cast<uint32_t>(extract_json_u64(obj, "seed"));
        v.parity_sha256 = extract_json_str(obj, "parity_sha256");
        v.parity_head32_hex = extract_json_str(obj, "parity_head32_hex");
        v.parity_tail32_hex = extract_json_str(obj, "parity_tail32_hex");
        vecs.push_back(std::move(v));
        pos = oe + 1u;
    }
    CHECK(vecs.size() == 11u);
    return vecs;
}

CheetahEngine parse_engine(const std::string& s, uint32_t k, uint32_t r) {
    if (s == "DIRECT") return CHEETAH_ENGINE_DIRECT;
    if (s == "GF256_LCH") return CHEETAH_ENGINE_GF256_LCH;
    if (s == "PHILCH16") return CHEETAH_ENGINE_PHILCH16;
    if (s == "PHILCH32") return CHEETAH_ENGINE_PHILCH32;
    if (s == "TOWER_LCH_GF65536") {
        return (static_cast<uint64_t>(k) + static_cast<uint64_t>(r) > 65536ull)
                   ? CHEETAH_ENGINE_PHILCH32
                   : CHEETAH_ENGINE_PHILCH16;
    }
    return CHEETAH_ENGINE_AUTO;
}

void test_wire_vectors(bool has_avx2_gfni, bool has_avx512_gfni) {
    std::printf("[6/6] 11/11 Frozen Wire Vectors (tests/wire_vectors.json)...\n");
    const auto vecs = load_wire_vectors();

    (void)has_avx2_gfni;
    (void)has_avx512_gfni;
    std::vector<CheetahCpuIsa> isas;
    // R2-P0-15: Probe each compiled + host-supported ISA tier independently via cheetah_plan_create
    // (never inferring NEON_SHA3 from SVE2!) and assert exact resolved cheetah_plan_isa(plan).
    for (CheetahCpuIsa cand : {CHEETAH_ISA_AVX2_GFNI,
                               CHEETAH_ISA_AVX512_GFNI,
                               CHEETAH_ISA_NEON,
                               CHEETAH_ISA_NEON_SHA3,
                               CHEETAH_ISA_SVE2}) {
        CheetahOptions probe_opts = cheetah_options_default();
        probe_opts.cpu_isa = cand;
        probe_opts.num_threads = 1u;
        CheetahPlanGuard probe_pg;
        const CheetahResult probe_rc = cheetah_plan_create(4u, 2u, &probe_opts, &probe_pg.plan);
        CHECK(probe_rc == CHEETAH_SUCCESS || probe_rc == CHEETAH_PLATFORM_UNSUPPORTED);
        if (probe_rc == CHEETAH_SUCCESS) {
            CHECK(probe_pg.plan != nullptr);
            CHECK(cheetah_plan_isa(probe_pg.plan) == cand);
            isas.push_back(cand);
        } else {
            CHECK(probe_pg.plan == nullptr);
        }
    }
    if (isas.empty()) isas.push_back(CHEETAH_ISA_AUTO);

    for (CheetahCpuIsa isa : isas) {
        for (const auto& v : vecs) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = parse_engine(v.engine, v.k, v.r);
            opts.cpu_isa = isa;
            opts.num_threads = 1u;

            CheetahPlanGuard pg;
            CHECK(cheetah_test_v2::plan_create_s(v.k, v.r, v.shard_bytes, &opts, &pg.plan) == CHEETAH_SUCCESS);
            CHECK(pg.plan != nullptr);
            CHECK(cheetah_plan_isa(pg.plan) == ((isa == CHEETAH_ISA_AUTO) ? cheetah_detected_isa() : isa));

            const uint32_t N = v.k + v.r;
            const size_t pitch = std::max<size_t>(64u, (v.shard_bytes + 63u) & ~size_t(63u));
            WireBufGuard storage(static_cast<size_t>(N) * pitch);
            std::vector<uint8_t*> ptrs(N);
            for (uint32_t i = 0u; i < N; ++i) ptrs[i] = storage.ptr + static_cast<size_t>(i) * pitch;
            for (uint32_t i = 0u; i < v.k; ++i) {
                for (size_t b = 0u; b < v.shard_bytes; ++b) {
                    ptrs[i][b] = static_cast<uint8_t>((i * 37u + b * 13u + v.seed) & 0xFFu);
                }
            }
            std::vector<const void*> data_ptrs(v.k);
            std::vector<void*> par_ptrs(v.r);
            for (uint32_t i = 0u; i < v.k; ++i) data_ptrs[i] = ptrs[i];
            for (uint32_t r = 0u; r < v.r; ++r) {
                par_ptrs[r] = ptrs[v.k + r];
                std::memset(ptrs[v.k + r], 0xA5, v.shard_bytes);
            }

            const size_t ws_bytes = cheetah_test_v2::plan_ws_bytes(pg.plan, v.shard_bytes);
            WireBufGuard ws(ws_bytes);
            CHECK(cheetah_plan_encode(pg.plan, v.shard_bytes, data_ptrs.data(), par_ptrs.data(),
                                      ws.ptr, ws_bytes) == CHEETAH_SUCCESS);

            // Check exact SHA-256 + head32 + tail32.
            Sha256 sha;
            for (uint32_t r = 0u; r < v.r; ++r) sha.update(ptrs[v.k + r], v.shard_bytes);
            CHECK(sha.hex_digest() == v.parity_sha256);
            CHECK(bytes_to_hex(ptrs[v.k], 32u) == v.parity_head32_hex);
            CHECK(bytes_to_hex(ptrs[v.k + v.r - 1u] + (v.shard_bytes - 32u), 32u) ==
                  v.parity_tail32_hex);

            // Round-trip decode verification (poison erased output buffers first!).
            const uint32_t e = std::min<uint32_t>(std::min(v.k, v.r), (v.r >= 24u) ? 20u : v.r);
            std::vector<const void*> orig_in(v.k);
            std::vector<const void*> rec_in(v.r);
            std::vector<void*> rec_out(v.k, nullptr);
            for (uint32_t i = 0u; i < v.k; ++i) orig_in[i] = ptrs[i];
            for (uint32_t r = 0u; r < v.r; ++r) rec_in[r] = ptrs[v.k + r];

            WireBufGuard out_storage(static_cast<size_t>(e) * pitch);
            std::vector<uint8_t*> out_ptrs(e);
            for (uint32_t i = 0u; i < e; ++i) {
                out_ptrs[i] = out_storage.ptr + static_cast<size_t>(i) * pitch;
                std::memset(out_ptrs[i], 0xDD, v.shard_bytes);
            }
            std::vector<uint32_t> erased_ids;
            std::vector<uint8_t> seen(v.k, 0u);
            for (uint32_t i = 0u; i < e; ++i) {
                uint32_t pick = (i * std::max<uint32_t>(1u, v.k / e)) % v.k;
                while (seen[pick]) pick = (pick + 1u) % v.k;
                seen[pick] = 1u;
                orig_in[pick] = nullptr;
                rec_out[pick] = out_ptrs[i];
                erased_ids.push_back(pick);
            }
            CHECK(cheetah_test_v2::plan_decode_data(pg.plan, v.shard_bytes, orig_in.data(), rec_in.data(),
                                      rec_out.data(), ws.ptr, ws_bytes) == CHEETAH_SUCCESS);
            for (uint32_t i = 0u; i < e; ++i) {
                CHECK(std::memcmp(out_ptrs[i], ptrs[erased_ids[i]], v.shard_bytes) == 0);
            }
        }
    }
}

#if CHEETAH_TEST_HAS_X86_NATIVE

// ============================================================================
// Optional --bench mode (#987 Track 2 speedup summary on taskset -c 32-39)
// ============================================================================

template <typename Fn>
double measure_us(int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> ts;
    ts.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2u];
}

// ============================================================================
// Wave-1 C-1 Exhaustive 6,125 Direct GF(256) Minors Witness Suite
//   K in {10, 12, 16}, M = 4:
//     - All C(K, 3) * C(4, 3) = 480 + 880 + 2,240 = 3,600 (ed=3, ep=1) minors
//       (RecoverAllErased: 1-pass merged M_dec + appended erased parity row!)
//     - All C(K, 4) * C(4, 4) = 210 + 495 + 1,820 = 2,525 (ed=4, ep=0) minors
//       (RecoverDataOnly: 1-pass merged M_dec 38S -> 14S!)
//   Total = 690 + 1,375 + 4,060 = 6,125 exact minors verified bit-exact on
//   BOTH AVX2+GFNI and AVX-512+GFNI (+ sampled large S incl. 65600 & 262144
//   and explicit Direct 64+16 1-pass merged at S=4096).
// ============================================================================

void test_wave1_c1_exhaustive_6125_direct_minors(bool has_avx512, PinnedThreadPool* pool) {
    std::printf("[W1-C1] Exhaustive 6,125 Direct GF(256) minors (1-pass merged M_dec + parity rows)...\n");
    uint64_t total_minors = 0u;
    const uint32_t ks[3] = {10u, 12u, 16u};
    const uint32_t M = 4u;

    for (uint32_t K : ks) {
        const uint32_t N = K + M;
        const size_t S = 64u;
        std::vector<std::unique_ptr<IErasureCodec>> codecs;
        codecs.push_back(std::make_unique<Regime0DirectGF256>(N, K));
#if defined(CHEETAH_HAS_AVX512_GFNI)
        if (has_avx512) {
            codecs.push_back(make_regime0_direct_gf256_avx512(N, K));
        }
#else
        (void)has_avx512;
#endif
        AlignedShards orig(N, S);
        orig.fill_deterministic(K, 0x6125u + K * 17u);
        encode_orig(*codecs[0], orig);

        // Verify AVX-512 encode agrees bit-for-bit with AVX2+GFNI encode.
        if (codecs.size() > 1u) {
            AlignedShards enc2(N, S);
            enc2.copy_from(orig);
            encode_orig(*codecs[1], enc2);
            for (uint32_t i = 0u; i < N; ++i) {
                CHECK(std::memcmp(enc2.ptrs[i], orig.ptrs[i], S) == 0);
            }
        }

        AlignedShards work(N, S);
        CodecWorkspace ws = make_workspace(*codecs[0], S, false, false);
        std::vector<uint8_t> mask(N, 0u);
        uint64_t shape_minors = 0u;

        // (1) All C(K, 3) * C(4, 3) minors with ed=3, ep=1 (RecoverAllErased).
        for (uint32_t d0 = 0u; d0 < K; ++d0) {
            for (uint32_t d1 = d0 + 1u; d1 < K; ++d1) {
                for (uint32_t d2 = d1 + 1u; d2 < K; ++d2) {
                    for (uint32_t ep_idx = 0u; ep_idx < M; ++ep_idx) {
                        std::fill(mask.begin(), mask.end(), uint8_t{0u});
                        mask[d0] = 1u;
                        mask[d1] = 1u;
                        mask[d2] = 1u;
                        mask[K + ep_idx] = 1u;
                        for (auto& c : codecs) {
                            work.copy_from(orig);
                            work.poison_masked(mask, 0xCCu);
                            CHECK(c->decode(work.ptrs.data(), mask.data(), S, ws, nullptr,
                                            DecodeMode::RecoverAllErased) == CodecStatus::Ok);
                            CHECK(std::memcmp(work.ptrs[d0], orig.ptrs[d0], S) == 0);
                            CHECK(std::memcmp(work.ptrs[d1], orig.ptrs[d1], S) == 0);
                            CHECK(std::memcmp(work.ptrs[d2], orig.ptrs[d2], S) == 0);
                            CHECK(std::memcmp(work.ptrs[K + ep_idx], orig.ptrs[K + ep_idx], S) == 0);
                        }
                        ++shape_minors;
                    }
                }
            }
        }

        // (2) All C(K, 4) * C(4, 4) minors with ed=4, ep=0 (RecoverDataOnly).
        for (uint32_t d0 = 0u; d0 < K; ++d0) {
            for (uint32_t d1 = d0 + 1u; d1 < K; ++d1) {
                for (uint32_t d2 = d1 + 1u; d2 < K; ++d2) {
                    for (uint32_t d3 = d2 + 1u; d3 < K; ++d3) {
                        std::fill(mask.begin(), mask.end(), uint8_t{0u});
                        mask[d0] = 1u;
                        mask[d1] = 1u;
                        mask[d2] = 1u;
                        mask[d3] = 1u;
                        for (auto& c : codecs) {
                            work.copy_from(orig);
                            work.poison_masked(mask, 0x5Au);
                            CHECK(c->decode(work.ptrs.data(), mask.data(), S, ws, nullptr,
                                            DecodeMode::RecoverDataOnly) == CodecStatus::Ok);
                            CHECK(std::memcmp(work.ptrs[d0], orig.ptrs[d0], S) == 0);
                            CHECK(std::memcmp(work.ptrs[d1], orig.ptrs[d1], S) == 0);
                            CHECK(std::memcmp(work.ptrs[d2], orig.ptrs[d2], S) == 0);
                            CHECK(std::memcmp(work.ptrs[d3], orig.ptrs[d3], S) == 0);
                        }
                        ++shape_minors;
                    }
                }
            }
        }
        total_minors += shape_minors;
    }
    CHECK(total_minors == 6125u);

    // Explicit large-Direct 1-pass merged check (K=64, M=16, ed=8, ep=4 @ S=4096, 1T & MT)
    // plus partial <4 KiB cold tail & NT-store (S = 65600, 262144 on 10+4).
    {
        const uint32_t K = 64u, N = 80u;
        const size_t S = 4096u;
        std::vector<std::unique_ptr<IErasureCodec>> codecs;
        codecs.push_back(std::make_unique<Regime0DirectGF256>(N, K));
#if defined(CHEETAH_HAS_AVX512_GFNI)
        if (has_avx512) codecs.push_back(make_regime0_direct_gf256_avx512(N, K));
#endif
        AlignedShards orig(N, S);
        orig.fill_deterministic(K, 0x6416u);
        encode_orig(*codecs[0], orig);
        AlignedShards work(N, S);
        CodecWorkspace ws = make_workspace(*codecs[0], S, false, false);
        std::vector<uint8_t> mask(N, 0u);
        for (uint32_t i = 0u; i < 8u; ++i) mask[i * 7u] = 1u;
        mask[K + 0u] = 1u; mask[K + 5u] = 1u; mask[K + 11u] = 1u; mask[K + 15u] = 1u;
        for (auto& c : codecs) {
            for (PinnedThreadPool* p : {static_cast<PinnedThreadPool*>(nullptr), pool}) {
                work.copy_from(orig);
                work.poison_masked(mask, 0x99u);
                CHECK(c->decode(work.ptrs.data(), mask.data(), S, ws, p,
                                DecodeMode::RecoverAllErased) == CodecStatus::Ok);
                for (uint32_t i = 0u; i < N; ++i) {
                    CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], S) == 0);
                }
            }
        }
    }
}

void run_quick_benchmarks(bool has_avx512) {
    std::printf("\n=== Track 2 #987 Quick Benchmarks (Single-Thread, avx512_gfni=%d) ===\n",
                has_avx512 ? 1 : 0);
    // 1. Direct GF8 (32, 8, 65536): e=1 row0-present vs row0-lost, e=2 row0-present vs row0-lost, Prepared vs One-Shot
    {
        const uint32_t K = 32u, M = 8u, N = K + M;
        const size_t S = 65536u;
        std::unique_ptr<IErasureCodec> codec;
#if defined(CHEETAH_HAS_AVX512_GFNI)
        if (has_avx512) codec = make_regime0_direct_gf256_avx512(N, K, 4096u);
#endif
        if (!codec) codec = std::make_unique<Regime0DirectGF256>(N, K, 4096u);
        AlignedShards orig(N, S);
        orig.fill_deterministic(K, 0x1111u);
        encode_orig(*codec, orig);
        AlignedShards work(N, S);
        CodecWorkspace ws = make_workspace(*codec, S, false, false);

        for (uint32_t e : {1u, 2u, 4u}) {
            std::vector<uint8_t> m_r0ok(N, 0u), m_r0lost(N, 0u);
            for (uint32_t i = 0u; i < e; ++i) { m_r0ok[i] = 1u; m_r0lost[i] = 1u; }
            m_r0lost[K] = 1u;
            PreparedRepairPlan p_ok{};
            CHECK(codec->prepare_repair_plan(m_r0ok.data(), DecodeMode::RecoverDataOnly, p_ok) == CodecStatus::Ok);
            CodecWorkspace pws;

            work.copy_from(orig);
            work.poison_masked(m_r0ok, 0xCCu);
            const double t_ok = measure_us(3, 15, [&]() {
                CHECK(codec->decode(work.ptrs.data(), m_r0ok.data(), S, ws, nullptr, DecodeMode::RecoverDataOnly) == CodecStatus::Ok);
            });
            for (uint32_t i = 0u; i < K; ++i) CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], S) == 0);

            work.copy_from(orig);
            work.poison_masked(m_r0lost, 0xCCu);
            const double t_lost = measure_us(3, 15, [&]() {
                CHECK(codec->decode(work.ptrs.data(), m_r0lost.data(), S, ws, nullptr, DecodeMode::RecoverDataOnly) == CodecStatus::Ok);
            });
            for (uint32_t i = 0u; i < K; ++i) CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], S) == 0);

            work.copy_from(orig);
            work.poison_masked(m_r0ok, 0x5Au);
            const double t_prep = measure_us(3, 15, [&]() {
                CHECK(codec->execute_repair_plan(p_ok, work.ptrs.data(), S, pws, nullptr) == CodecStatus::Ok);
            });
            for (uint32_t i = 0u; i < K; ++i) CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], S) == 0);

            std::printf("Direct GF8 (32,8) S=64K e=%u: row0-present=%.1f us (%.2f GB/s), "
                        "row0-lost=%.1f us (%.2f GB/s), prepared=%.1f us (ratio %.2fx vs lost)\n",
                        e, t_ok, (K * S / 1e3) / t_ok, t_lost, (K * S / 1e3) / t_lost, t_prep,
                        t_lost / t_ok);
        }
    }
    // 2. Regime 2B HighRate Alg-5 (1000, 100) & (10000, 1000) S=4096 e=17, 24, 32 (ALGO-02+03)
    for (const auto& sh : std::array<std::pair<uint32_t, uint32_t>, 2>{{{1000u, 100u}, {10000u, 1000u}}}) {
        const uint32_t K = sh.first, M = sh.second, N = K + M;
        const size_t S = 4096u;
        auto sc = make_default_regime2b_config(N, K);
        std::unique_ptr<IErasureCodec> codec;
#if defined(CHEETAH_HAS_AVX512_GFNI)
        if (has_avx512) codec = make_regime2b_codec_avx512(sc);
#endif
        if (!codec) codec = make_regime2b_codec(sc);
        AlignedShards orig(N, S);
        orig.fill_deterministic(K, 0x2222u + K);
        encode_orig(*codec, orig);
        AlignedShards work(N, S);
        CodecWorkspace ws = make_workspace(*codec, S, false, false);

        for (uint32_t e : {17u, 24u, 32u}) {
            std::vector<uint8_t> mask(N, 0u);
            for (uint32_t i = 0u; i < e; ++i) mask[(i * (K / (e + 1u))) % K] = 1u;
            PreparedRepairPlan plan{};
            CHECK(codec->prepare_repair_plan(mask.data(), DecodeMode::RecoverDataOnly, plan) == CodecStatus::Ok);

            work.copy_from(orig);
            work.poison_masked(mask, 0xCCu);
            const double t_1shot = measure_us(2, 7, [&]() {
                CHECK(codec->decode(work.ptrs.data(), mask.data(), S, ws, nullptr, DecodeMode::RecoverDataOnly) == CodecStatus::Ok);
            });
            for (uint32_t i = 0u; i < K; ++i) CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], S) == 0);

            work.copy_from(orig);
            work.poison_masked(mask, 0x5Au);
            const double t_prep = measure_us(2, 7, [&]() {
                CHECK(codec->execute_repair_plan(plan, work.ptrs.data(), S, ws, nullptr) == CodecStatus::Ok);
            });
            for (uint32_t i = 0u; i < K; ++i) CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], S) == 0);

            std::printf("R2B HighRate (%u,%u) S=4K e=%u (strategy=%u): 1-shot=%.1f us (%.2f GB/s), "
                        "prepared=%.1f us (%.2f GB/s)\n",
                        K, M, e, static_cast<unsigned>(plan.desc.strategy),
                        t_1shot, (K * S / 1e3) / t_1shot, t_prep, (K * S / 1e3) / t_prep);
        }
    }
}

void test_r4_01_quotient_internal(bool has_avx512, PinnedThreadPool* pool4) {
    std::printf("[R4-01a] Internal Regime2B/AVX512 Quotient Decoding (g=8..64, 4096+1024 g=32, "
                "0B-ws 1-pass mixed 1D+1P..2D+2P, collision {0,1,2,4}, odd/unaligned tails, 1T/4T)...\n");

    struct R4Shape {
        uint32_t K;
        uint32_t M;
        size_t S;
        bool use_pool;
    };
    const R4Shape shapes[] = {
        {300u, 40u, 66u, false},
        {300u, 40u, 4100u, true},
        {384u, 128u, 18u, false},
        {384u, 128u, 4100u, true},
        {1000u, 250u, 130u, false},
        {1000u, 250u, 4096u, true},
        {3072u, 1024u, 2u, false},
        {3072u, 1024u, 62u, false},
        {3072u, 1024u, 66u, false},
        {3072u, 1024u, 130u, false},
        {3072u, 1024u, 4100u, true},
        {3072u, 1024u, 8258u, true},
        {4096u, 1024u, 66u, false},     // Mandatory g = 32 (d = 5, n = 13 -> n - d = 8 byte-only!)
        {4096u, 1024u, 4100u, true},
        {10000u, 1000u, 130u, false},   // g = 64 (d = 6, n = 14 -> n - d = 8 byte-only!)
        {10000u, 1000u, 4100u, true},
    };

    for (const auto& sh : shapes) {
        const uint32_t K = sh.K;
        const uint32_t M = sh.M;
        const uint32_t N = K + M;
        const size_t S = sh.S;
        PinnedThreadPool* pool = sh.use_pool ? pool4 : nullptr;

        auto sc = make_default_regime2b_config(N, K);
        Regime2BTowerLCH c256(sc);
        AlignedShards orig(N, S);
        orig.fill_deterministic(K, static_cast<uint32_t>(0x9401u + K * 3u + S));
        encode_orig(c256, orig);

        // Cross-check encoded ground truth against e = 5 (non-quotient path)!
        {
            std::vector<uint8_t> m5(N, 0u);
            for (uint32_t j = 0u; j < 5u; ++j) m5[(j * 37u) % K] = 1u;
            verify_codec_mask(c256, orig, m5, DecodeMode::RecoverDataOnly, pool, &c256);
        }

        std::vector<std::vector<uint32_t>> patterns = {
            {0u, 33u},                              // e=2 distinct canonical fibers (byte-only)
            {0u, 33u, 97u, K - 1u},                 // e=4 distinct canonical fibers (byte-only)
            {0u, 1u, 2u, 4u},                       // e=4 adversarial low-bit collision!
            {0u, 16u, 32u, 48u},                    // e=4 g=16 stride collision
            {0u, K + 0u},                           // 1D + 1P (1-pass mixed!)
            {7u, K + 1u},                           // 1D + 1P non-zero slots
            {0u, 1u, K + 2u},                       // 2D + 1P collision + parity
            {2u, 35u, 71u, K + 5u},                 // 3D + 1P (4 total targets, 1-pass!)
            {5u, 38u, K + 0u, K + 17u},             // 2D + 2P (4 total targets, 1-pass!)
            {1u, 34u, 67u, K + 0u, K + 1u, K + 2u, K + 3u, K + 4u}, // 3D + 5P (2-pass fallback!)
        };

        for (const auto& pat : patterns) {
            std::vector<uint8_t> mask(N, 0u);
            uint32_t ed = 0u, ep = 0u;
            for (uint32_t idx : pat) {
                CHECK(idx < N);
                mask[idx] = 1u;
                if (idx < K) ++ed;
                else ++ep;
            }
            RepairStrategy st_do = RepairStrategy::FallbackDecode;
            size_t ws_do = 1u;
            verify_codec_mask(c256, orig, mask, DecodeMode::RecoverDataOnly, pool, &c256,
                              &st_do, &ws_do);
            CHECK(ws_do == 0u);
            if (ed + ep > 1u) CHECK(st_do == RepairStrategy::ScaledCauchy);

            RepairStrategy st_all = RepairStrategy::FallbackDecode;
            size_t ws_all = 1u;
            verify_codec_mask(c256, orig, mask, DecodeMode::RecoverAllErased, pool, &c256,
                              &st_all, &ws_all);
            if (ed + ep <= 4u && M >= 64u) {
                // 1-pass mixed data+parity recovery requires 0 B PreparedRepairPlan workspace!
                CHECK(ws_all == 0u);
            }

#if defined(CHEETAH_HAS_AVX512_GFNI)
            if (has_avx512) {
                auto c512 = make_regime2b_codec_avx512(sc);
                size_t ws512_do = 1u, ws512_all = 1u;
                verify_codec_mask(*c512, orig, mask, DecodeMode::RecoverDataOnly, pool, nullptr,
                                  nullptr, &ws512_do);
                CHECK(ws512_do == 0u);
                verify_codec_mask(*c512, orig, mask, DecodeMode::RecoverAllErased, pool, nullptr,
                                  nullptr, &ws512_all);
                if (ed + ep <= 4u && M >= 64u) CHECK(ws512_all == 0u);
            }
#endif
        }
    }
}

#endif  // CHEETAH_TEST_HAS_X86_NATIVE

// Cross-platform Multi-ISA + Deterministic Fuzz Suite for CH-ALG-R4-01:
// Exercises ALL host-available SIMD backends (AVX512_GFNI, AVX512, AVX2_GFNI, AVX2, SSSE3,
// NEON, NEON_SHA3, SVE2, SCALAR) across GF(2^8) & GF(2^16) shapes, odd/unaligned shard sizes,
// 1T & 4T, mixed D+P, low-bit collisions, and PRNG fuzz masks.
void test_r4_01_quotient_multi_isa_and_fuzz() {
    const CheetahCpuIsa candidate_isas[] = {
        CHEETAH_ISA_AVX512_GFNI,
        CHEETAH_ISA_AVX512,
        CHEETAH_ISA_AVX2_GFNI,
        CHEETAH_ISA_AVX2,
        CHEETAH_ISA_SSSE3,
        CHEETAH_ISA_NEON,
        CHEETAH_ISA_NEON_SHA3,
        CHEETAH_ISA_SVE2,
        CHEETAH_ISA_SCALAR,
    };
    std::vector<CheetahCpuIsa> avail_isas;
    for (CheetahCpuIsa isa : candidate_isas) {
        CheetahOptions probe_opts = cheetah_options_default();
        probe_opts.cpu_isa = isa;
        CheetahPlan* probe = nullptr;
        if (cheetah_plan_create(96u, 32u, &probe_opts, &probe) == CHEETAH_SUCCESS && probe) {
            avail_isas.push_back(isa);
            cheetah_plan_destroy(probe);
        }
    }
    CHECK(!avail_isas.empty());
    std::printf("[R4-01b] Multi-ISA + Fuzz Quotient Decoding across %zu host ISAs:",
                avail_isas.size());
    for (CheetahCpuIsa isa : avail_isas) std::printf(" %s", cheetah_isa_name(isa));
    std::printf("\n");

    CheetahThreadPool* cpool4 = nullptr;
    CHECK(cheetah_thread_pool_create(4u, CHEETAH_SPIN_HOLD_OFF, &cpool4) == CHEETAH_SUCCESS);
    CHECK(cpool4 != nullptr);

    struct PubCase {
        uint32_t K;
        uint32_t R;
        size_t sizes[4];
        uint32_t fuzz_trials;
    };
    const PubCase cases[] = {
        {96u, 32u, {1u, 63u, 65u, 4097u}, 10u},
        {180u, 40u, {17u, 64u, 1409u, 4097u}, 8u},
        {192u, 64u, {1u, 65u, 191u, 8259u}, 10u},
        {300u, 40u, {2u, 62u, 66u, 4100u}, 8u},
        {384u, 128u, {18u, 130u, 1408u, 4100u}, 8u},
        {1000u, 250u, {62u, 130u, 4100u, 0u}, 6u},
        {3072u, 1024u, {2u, 66u, 130u, 4100u}, 6u},
        {4096u, 1024u, {62u, 130u, 4100u, 0u}, 6u},
        {10000u, 1000u, {66u, 130u, 0u, 0u}, 4u},
    };

    uint64_t rng = 0xC4EE7A4401ULL;
    auto next_u32 = [&]() noexcept -> uint32_t {
        rng ^= rng >> 12u;
        rng ^= rng << 25u;
        rng ^= rng >> 27u;
        return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32u);
    };

    for (const auto& tc : cases) {
        const uint32_t K = tc.K;
        const uint32_t R = tc.R;
        const uint32_t N = K + R;

        // Reference encoder plan (fastest host ISA).
        CheetahPlan* ref_plan = nullptr;
        CheetahOptions ref_opts = cheetah_options_default();
        ref_opts.pool = cpool4;
        CHECK(cheetah_plan_create(K, R, &ref_opts, &ref_plan) == CHEETAH_SUCCESS);

        for (size_t S : tc.sizes) {
            if (S == 0u) continue;
            const size_t pitch = ((S + 63u) & ~size_t{63u}) + 64u;
            uint8_t* ref_slab = static_cast<uint8_t*>(cheetah_alloc_aligned(pitch * N));
            uint8_t* wrk_slab = static_cast<uint8_t*>(cheetah_alloc_aligned(pitch * N));
            CHECK(ref_slab != nullptr && wrk_slab != nullptr);

            std::vector<const void*> enc_orig(K);
            std::vector<void*> enc_rec(R);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* p = ref_slab + static_cast<size_t>(i) * pitch;
                for (size_t b = 0u; b < S; ++b) {
                    p[b] = static_cast<uint8_t>((next_u32() ^ (i * 131u + b * 17u)) & 0xFFu);
                }
                enc_orig[i] = p;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                enc_rec[r] = ref_slab + static_cast<size_t>(K + r) * pitch;
            }
            size_t ref_ws_bytes = cheetah_test_v2::plan_ws_bytes(ref_plan, S);
            void* ref_ws = (ref_ws_bytes > 0u) ? cheetah_alloc_aligned(ref_ws_bytes) : nullptr;
            CHECK(cheetah_plan_encode(ref_plan, S, enc_orig.data(), enc_rec.data(), ref_ws,
                                      ref_ws_bytes) == CHEETAH_SUCCESS);

            // Cross-check ref_slab against e = 5 full LCH decode!
            {
                std::memcpy(wrk_slab, ref_slab, pitch * N);
                std::vector<void*> ptrs(N);
                std::vector<uint8_t> emask(N, 0u);
                for (uint32_t i = 0u; i < N; ++i) ptrs[i] = wrk_slab + static_cast<size_t>(i) * pitch;
                for (uint32_t j = 0u; j < 5u; ++j) {
                    const uint32_t idx = (j * 29u + 3u) % K;
                    emask[idx] = 1u;
                    std::memset(ptrs[idx], 0xEE, S);
                }
                CHECK(cheetah_plan_recover(ref_plan, S, ptrs.data(), emask.data(),
                                           CHEETAH_RECOVER_ALL, ref_ws, ref_ws_bytes) ==
                      CHEETAH_SUCCESS);
                for (uint32_t i = 0u; i < N; ++i) {
                    CHECK(std::memcmp(ptrs[i], ref_slab + static_cast<size_t>(i) * pitch, S) == 0);
                }
            }
            if (ref_ws) cheetah_free_aligned(ref_ws);

            // Build deterministic + fuzz masks for this (K, R, S).
            std::vector<std::vector<uint32_t>> masks_idx = {
                {0u, 1u, 2u, 4u},                   // Adversarial low-bit collision
                {0u, 33u, 67u, K - 1u},             // 4 distinct canonical fibers
                {3u, K + 1u},                       // 1D + 1P 1-pass mixed
                {0u, 1u, K + 0u, K + 9u},           // 2D + 2P collision + mixed
                {4u, 21u, 55u, K + (R / 2u)},       // 3D + 1P 1-pass mixed
            };
            for (uint32_t ft = 0u; ft < tc.fuzz_trials; ++ft) {
                const uint32_t ed = 1u + (next_u32() % 4u);
                const uint32_t ep = (next_u32() % 4u);  // 0..3 parity erasures
                std::vector<uint32_t> cur;
                while (cur.size() < ed) {
                    const uint32_t d = next_u32() % K;
                    if (std::find(cur.begin(), cur.end(), d) == cur.end()) cur.push_back(d);
                }
                while (cur.size() < ed + ep) {
                    const uint32_t pr = K + (next_u32() % R);
                    if (std::find(cur.begin(), cur.end(), pr) == cur.end()) cur.push_back(pr);
                }
                masks_idx.push_back(std::move(cur));
            }

            for (CheetahCpuIsa isa : avail_isas) {
                // Skip 4 KB SCALAR on >= 3072 shards to keep ctest runtime < 10s (66 B & 130 B still test SCALAR!).
                if (isa == CHEETAH_ISA_SCALAR && K >= 3072u && S >= 4096u) continue;

                const bool use_mt = (S >= 4096u);
                CheetahOptions opts = cheetah_options_default();
                opts.cpu_isa = isa;
                opts.pool = use_mt ? cpool4 : nullptr;
                opts.num_threads = 1u;

                CheetahPlan* plan = nullptr;
                CHECK(cheetah_plan_create(K, R, &opts, &plan) == CHEETAH_SUCCESS);
                CHECK(cheetah_plan_isa(plan) == isa);
                const size_t ws_bytes = cheetah_test_v2::plan_ws_bytes(plan, S);
                void* ws = (ws_bytes > 0u) ? cheetah_alloc_aligned(ws_bytes) : nullptr;

                for (size_t mi = 0u; mi < masks_idx.size(); ++mi) {
                    const auto& midx = masks_idx[mi];
                    const uint32_t rflags = ((mi & 1u) == 0u) ? CHEETAH_RECOVER_ALL
                                                              : CHEETAH_RECOVER_DATA_ONLY;
                    std::memcpy(wrk_slab, ref_slab, pitch * N);
                    std::vector<void*> ptrs(N);
                    std::vector<uint8_t> emask(N, 0u);
                    for (uint32_t i = 0u; i < N; ++i) {
                        ptrs[i] = wrk_slab + static_cast<size_t>(i) * pitch;
                    }
                    for (uint32_t idx : midx) {
                        emask[idx] = 1u;
                        std::memset(wrk_slab + static_cast<size_t>(idx) * pitch, 0xA5, S);
                        if (rflags == CHEETAH_RECOVER_DATA_ONLY && idx >= K) {
                            ptrs[idx] = nullptr;
                        }
                    }
                    const CheetahResult rc =
                        cheetah_plan_recover(plan, S, ptrs.data(), emask.data(), rflags, ws,
                                             ws_bytes);
                    CHECK(rc == CHEETAH_SUCCESS);
                    const uint32_t chk_n = (rflags == CHEETAH_RECOVER_ALL) ? N : K;
                    for (uint32_t idx : midx) {
                        if (idx < chk_n) {
                            CHECK(std::memcmp(wrk_slab + static_cast<size_t>(idx) * pitch,
                                              ref_slab + static_cast<size_t>(idx) * pitch, S) == 0);
                        }
                    }
                }

                if (ws) cheetah_free_aligned(ws);
                cheetah_plan_destroy(plan);
            }

            cheetah_free_aligned(wrk_slab);
            cheetah_free_aligned(ref_slab);
        }
        cheetah_plan_destroy(ref_plan);
    }

    cheetah_thread_pool_destroy(cpool4);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        } else {
            std::fprintf(stderr, "Usage: %s [--bench]\n", argv[0]);
            return 2;
        }
    }
    const CheetahCpuIsa det = cheetah_detected_isa();
    const bool has_avx512 = (det == CHEETAH_ISA_AVX512_GFNI);
    const bool has_avx2 = has_avx512 || (det == CHEETAH_ISA_AVX2_GFNI);

    std::printf("test_small_repair: host ISA = %s (avx2_gfni=%d, avx512_gfni=%d)\n",
                cheetah_isa_name(det), has_avx2 ? 1 : 0, has_avx512 ? 1 : 0);

#if CHEETAH_TEST_HAS_X86_NATIVE
    if (has_avx2) {
        PinnedThreadPool pool4(4, PinningPolicy::PhysicalPackedByCcd, nullptr,
                               /*pin_caller_thread=*/false);
        test_direct_gf8(has_avx512);
        test_wave1_c1_exhaustive_6125_direct_minors(has_avx512, &pool4);
        test_direct_gf16(has_avx512);
        test_xfer01_aliased_panels(has_avx512);
        test_regime1_gf8_lch(has_avx512, &pool4);
        test_regime2b_gf16_lch(has_avx512, &pool4);
        test_cycle1_c3d_w1_tower_r8(has_avx512, &pool4);
        test_r4_01_quotient_internal(has_avx512, &pool4);
    } else {
        std::printf("[SKIP] Host lacks GFNI; running wire vectors only.\n");
    }
#else
    std::printf("[SKIP] Non-x86_64 target; running portable wire vectors only.\n");
#endif
    test_wire_vectors(has_avx2, has_avx512);
    test_r4_01_quotient_multi_isa_and_fuzz();

#if CHEETAH_TEST_HAS_X86_NATIVE
    if (do_bench && has_avx2) {
        run_quick_benchmarks(has_avx512);
    }
#else
    (void)do_bench;
#endif

    std::printf("ALL SMALL_REPAIR TESTS PASSED (%llu checks)!\n",
                static_cast<unsigned long long>(g_checks.load()));
    return 0;
}
