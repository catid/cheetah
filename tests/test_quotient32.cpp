// Track 3 (cheetah-t3) exhaustive bit-exact regression & contract suite for PhiLCH32:
//   1. Mandatory P0 GF32 wire-layout guardrail (S in {64, 128, 192, 320, 4096, 65536},
//      128B [32B x 4] packets vs 64B [16B x 4] terminal tails) across ALL host ISAs
//      (AVX512_GFNI, AVX2_GFNI, AVX2, SSSE3, Scalar), including direct micro-kernel checks
//      on bary32_accum_{1..4}_gf16sub (incl. identity row0={1,0,1} XOR shortcut),
//      bary32_accum_{1..4}_dk_lin, bary32_accum_1_xor_lin, and bary32_xor_accum.
//   2. T3.1 (ALGO-03 Reduced Quotient Locator + ALGO-02 Cropped Shifted Bulk IFFT with
//      Carbon #1887 P0 (blk*T + base)^v shift fix + sparse deg<q Z_0 eval) on (65537, 1000)
//      across q = 8..1024, v = 0 & v != 0, gamma = 0 & gamma != 0, mixed bulk + Block-0
//      prefix/non-prefix parity erasures (clustered & scattered outside parities), 1T vs 8T.
//   3. Capped-parent 131072 Cauchy & Mini-LCH spillover, (65537, 4), LowRate Zero-Spillover
//      & Spillover across S in {64, 128, 192, 320, 4096, 65536} and 1T vs 8T.
//   4. ALGO-01 Prepared GF(2^32) Repair (e = 0..16, ZeroLoss / SingleXor / DualVandermonde /
//      SubfieldBarycentric / DenseLinear / FallbackDecode), self-reprepare aliasing,
//      negative validation, and 8-thread concurrent SharedDecodePlan (7.5a).
//   5. POLISH-02 CCD-local ButterflySingleCCD dispatch regression (non-zero ccd_index safe).
//   6. 11/11 frozen wire vectors (tests/wire_vectors.json, read-only).

#include "cheetah.h"

#include <cstdio>
#include <cstdlib>
#include <vector>
// --- CHEETAH_2.0 test migration helpers (fail-closed on sizing errors) ---
namespace cheetah_test_v2 {
inline void require_sizing_ok(CheetahResult rc, int line) noexcept {
    if (rc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "QUOTIENT32 SIZING FAILED at %s:%d (rc=%d)\n",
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

#include "core/codec_api.hpp"
#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"
#include "core/topology.hpp"
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
#define CHEETAH_Q32_HAS_X86_GF16 1
#include "core/regime2b_tower_lch.hpp"
#else
#define CHEETAH_Q32_HAS_X86_GF16 0
#endif
#include "portable/portable_factory.hpp"
#include "portable/portable_kernels.hpp"
#include "regime2b/r2b32_kernel_table.hpp"
#include "regime2b/regime2b_tower_lch32.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
# include <sched.h>
#endif

using namespace cheetah_core;

namespace {

std::atomic<uint64_t> g_checks{0};

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "QUOTIENT32 CHECK FAILED at %s:%d: %s\n",                    \
                         __FILE__, __LINE__, #cond);                                          \
            std::abort();                                                                     \
        }                                                                                     \
        g_checks.fetch_add(1u, std::memory_order_relaxed);                                    \
    } while (0)

bool under_sanitizer() noexcept {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    return true;
#elif defined(__has_feature)
# if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
    return true;
# else
    return false;
# endif
#else
    return false;
#endif
}

struct IsaEntry {
    const char* name;
    CheetahCpuIsa c_isa;
    const r2b32::R2B32KernelTable* kt;
};

std::vector<IsaEntry> detect_host_r2b32_isas() {
    std::vector<IsaEntry> out;
    out.push_back({"SCALAR", CHEETAH_ISA_SCALAR, portable::get_portable_kernels_scalar().r2b32});
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    const CheetahCpuIsa det = cheetah_detected_isa();
    const bool has_ssse3 = (det == CHEETAH_ISA_SSSE3 || det == CHEETAH_ISA_AVX2 ||
                            det == CHEETAH_ISA_AVX512 || det == CHEETAH_ISA_AVX2_GFNI ||
                            det == CHEETAH_ISA_AVX512_GFNI);
    const bool has_avx2 = (det == CHEETAH_ISA_AVX2 || det == CHEETAH_ISA_AVX512 ||
                           det == CHEETAH_ISA_AVX2_GFNI || det == CHEETAH_ISA_AVX512_GFNI);
    const bool has_avx2_gfni = (det == CHEETAH_ISA_AVX2_GFNI || det == CHEETAH_ISA_AVX512_GFNI);
    if (has_ssse3) {
        out.push_back({"SSSE3", CHEETAH_ISA_SSSE3, portable::get_portable_kernels_ssse3().r2b32});
    }
    if (has_avx2) {
        out.push_back({"AVX2", CHEETAH_ISA_AVX2, portable::get_portable_kernels_avx2().r2b32});
    }
# if defined(CHEETAH_HAS_AVX512_PORTABLE)
    if (det == CHEETAH_ISA_AVX512 || det == CHEETAH_ISA_AVX512_GFNI) {
        out.push_back({"AVX512", CHEETAH_ISA_AVX512, portable::get_portable_kernels_avx512().r2b32});
    }
# endif
    if (has_avx2_gfni) {
        out.push_back({"AVX2_GFNI", CHEETAH_ISA_AVX2_GFNI, &r2b32::r2b32_kernels_avx2_gfni()});
    }
# if defined(CHEETAH_HAS_AVX512_GFNI)
    if (det == CHEETAH_ISA_AVX512_GFNI) {
        out.push_back({"AVX512_GFNI", CHEETAH_ISA_AVX512_GFNI, &r2b32::r2b32_kernels_avx512_gfni()});
    }
# endif
#endif
#if defined(CHEETAH_HAS_NEON) && (defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64))
    const CheetahCpuIsa det = cheetah_detected_isa();
    if (det == CHEETAH_ISA_NEON || det == CHEETAH_ISA_NEON_SHA3 || det == CHEETAH_ISA_SVE2) {
        if (const auto* pkt = portable::get_portable_kernels_for_isa(CHEETAH_ISA_NEON)) {
            out.push_back({"NEON", CHEETAH_ISA_NEON, pkt->r2b32});
        }
    }
    if (det == CHEETAH_ISA_NEON_SHA3 || det == CHEETAH_ISA_SVE2) {
        if (const auto* pkt = portable::get_portable_kernels_for_isa(CHEETAH_ISA_NEON_SHA3)) {
            out.push_back({"NEON_SHA3", CHEETAH_ISA_NEON_SHA3, pkt->r2b32});
        }
    }
    if (det == CHEETAH_ISA_SVE2) {
        if (const auto* pkt = portable::get_portable_kernels_for_isa(CHEETAH_ISA_SVE2)) {
            out.push_back({"SVE2", CHEETAH_ISA_SVE2, pkt->r2b32});
        }
    }
#endif
    return out;
}

const r2b32::R2B32KernelTable* best_r2b32_kt(const std::vector<IsaEntry>& isas) {
    return isas.back().kt;
}

struct AlignedShards {
    uint32_t count = 0u;
    size_t shard_bytes = 0u;
    size_t pitch = 0u;
    AlignedBuffer storage;
    std::vector<uint8_t*> ptrs;

    AlignedShards(uint32_t n, size_t sb) : count(n), shard_bytes(sb), ptrs(n, nullptr) {
        pitch = std::max<size_t>(size_t{64u}, (sb + size_t{63u}) & ~size_t(63u));
        if (n > 0u) {
            storage = allocate_aligned_buffer(static_cast<size_t>(n) * pitch, false, false);
            for (uint32_t i = 0u; i < n; ++i) {
                ptrs[i] = storage.ptr + static_cast<size_t>(i) * pitch;
            }
        }
    }

    void fill_deterministic(uint32_t num_to_fill, uint32_t seed) noexcept {
        for (uint32_t i = 0u; i < num_to_fill; ++i) {
            uint8_t* p = ptrs[i];
            uint32_t s = seed ^ (i * 0x9E3779B9u + 0x13579BDFu);
            if (shard_bytes <= size_t{512u}) {
                for (size_t b = 0u; b < shard_bytes; ++b) {
                    s ^= s << 13u;
                    s ^= s >> 17u;
                    s ^= s << 5u;
                    p[b] = static_cast<uint8_t>(s & 0xFFu);
                }
            } else {
                // Fast deterministic fill with non-uniform head/middle/tail words.
                // Mix i >> 8 and i >> 16 into the interior byte so mod-256 shard groups never cancel!
                s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u;
                std::memset(p, static_cast<int>(s & 0xFFu), shard_bytes);
                for (size_t b = 0u; b < size_t{128u} && b < shard_bytes; ++b) {
                    s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u;
                    p[b] = static_cast<uint8_t>(s & 0xFFu);
                }
                const size_t tail_start = shard_bytes - std::min<size_t>(size_t{128u}, shard_bytes);
                for (size_t b = tail_start; b < shard_bytes; ++b) {
                    s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u;
                    p[b] = static_cast<uint8_t>(s & 0xFFu);
                }
                p[shard_bytes / 2u] = static_cast<uint8_t>((s >> 8u) ^ 0xA5u);
            }
        }
    }

    void poison_masked(const std::vector<uint8_t>& mask, uint8_t pat = 0xCCu) noexcept {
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

void encode_shards(const Regime2BTowerLCH32& codec,
                   AlignedShards& shards,
                   CodecWorkspace& ws,
                   PinnedThreadPool* pool) {
    const uint32_t K = codec.config().K;
    const uint32_t M = codec.config().M;
    std::vector<const uint8_t*> dptrs(K);
    std::vector<uint8_t*> pptrs(M);
    for (uint32_t i = 0u; i < K; ++i) dptrs[i] = shards.ptrs[i];
    for (uint32_t r = 0u; r < M; ++r) pptrs[r] = shards.ptrs[K + r];
    CHECK(codec.encode(dptrs.data(), pptrs.data(), shards.shard_bytes, ws, pool) == CodecStatus::Ok);
}

#if defined(__linux__)
struct AffinityRestoreGuard {
    cpu_set_t* saved = nullptr;
    size_t saved_bytes = 0u;

    AffinityRestoreGuard() {
        int cap = CPU_SETSIZE;
        while (cap <= (1 << 20)) {
            const size_t sz = CPU_ALLOC_SIZE(cap);
            cpu_set_t* set = CPU_ALLOC(cap);
            if (!set) return;
            CPU_ZERO_S(sz, set);
            if (sched_getaffinity(0, sz, set) == 0) {
                saved = set;
                saved_bytes = sz;
                return;
            }
            const int err = errno;
            CPU_FREE(set);
            if (err != EINVAL) return;
            cap *= 2;
        }
    }

    ~AffinityRestoreGuard() {
        if (saved) {
            (void)sched_setaffinity(0, saved_bytes, saved);
            CPU_FREE(saved);
        }
    }

    AffinityRestoreGuard(const AffinityRestoreGuard&) = delete;
    AffinityRestoreGuard& operator=(const AffinityRestoreGuard&) = delete;
};
#endif

// Verify BOTH one-shot decode() AND PreparedRepairPlan (execute_repair_plan) recover bit-exact,
// and verify surviving shards are never mutated!
void verify_decode_and_prepared(const Regime2BTowerLCH32& codec,
                                const AlignedShards& orig,
                                AlignedShards& work,
                                const std::vector<uint8_t>& mask,
                                DecodeMode mode,
                                CodecWorkspace& ws,
                                PinnedThreadPool* pool,
                                bool check_prepared = true,
                                RepairStrategy* out_strategy = nullptr) {
    const uint32_t K = codec.config().K;
    const uint32_t N = codec.config().N;
    const size_t S = orig.shard_bytes;
    const uint32_t check_lim = (mode == DecodeMode::RecoverAllErased) ? N : K;
    const uint32_t surv_stride = (N <= 2048u || S <= 4096u) ? 1u : 257u;

    // Poison only erased slots (avoids full N*S copy on 65K!)
    for (uint32_t i = 0u; i < N; ++i) {
        if (mask[i] != 0u) std::memset(work.ptrs[i], 0xCC, S);
    }
    CHECK(codec.decode(work.ptrs.data(), mask.data(), S, ws, pool, mode) == CodecStatus::Ok);
    for (uint32_t i = 0u; i < check_lim; ++i) {
        if (mask[i] != 0u) {
            if (std::memcmp(work.ptrs[i], orig.ptrs[i], S) != 0) {
                std::fprintf(stderr, "DECODE MISMATCH: K=%u M=%u S=%zu mode=%u slot=%u\n",
                             K, codec.config().M, S, static_cast<unsigned>(mode), i);
            }
            CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], S) == 0);
        } else if ((i % surv_stride) == 0u) {
            CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], S) == 0);
        }
    }

    if (check_prepared) {
        PreparedRepairPlan plan{};
        CHECK(codec.prepare_repair_plan(mask.data(), mode, plan) == CodecStatus::Ok);
        CHECK(plan.valid());
        CHECK(plan.desc.selected_survivor_indices.size() == plan.desc.survivor_count);
        CHECK(plan.desc.K == K && plan.desc.M == codec.config().M && plan.desc.decode_mode == mode);
        CHECK(plan.desc.immutable_shared_safe);
        if (out_strategy) *out_strategy = plan.desc.strategy;

        const size_t pws_bytes = codec.prepared_repair_workspace_bytes(plan, S);
        CHECK(pws_bytes != kWorkspaceOverflow);
        CHECK(pws_bytes <= codec.workspace_bytes(S));

        CodecWorkspace pws;
        if (pws_bytes > 0u) {
            pws.ensure(pws_bytes, false, false);
        }
        for (uint32_t i = 0u; i < N; ++i) {
            if (mask[i] != 0u) std::memset(work.ptrs[i], 0x5A, S);
        }
        CHECK(codec.execute_repair_plan(plan, work.ptrs.data(), S, pws, pool) == CodecStatus::Ok);
        for (uint32_t i = 0u; i < check_lim; ++i) {
            if (mask[i] != 0u) {
                CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], S) == 0);
            } else if ((i % surv_stride) == 0u) {
                CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], S) == 0);
            }
        }
    }

    // Restore any unrecovered parities under RecoverDataOnly so `work` stays synced with `orig`.
    for (uint32_t i = K; i < N; ++i) {
        if (mask[i] != 0u) std::memcpy(work.ptrs[i], orig.ptrs[i], S);
    }
}

// ============================================================================
// Suite 1: Direct GF32 Wire-Layout & GFNI Micro-Kernel Verification
//   Verifies 128B [32B b0|32B b1|32B b2|32B b3] AND terminal 64B [16B b0|16B b1|16B b2|16B b3]
//   bit-exact against scalar GF(2^32) tower reference across ALL GFNI kernels!
// ============================================================================

void scalar_ref_gf32_accum(uint8_t* dst,
                           const uint8_t* const* srcs,
                           const uint32_t* w32,
                           uint32_t count,
                           size_t len,
                           bool first_batch,
                           uint8_t alpha,
                           uint16_t beta) noexcept {
    if (first_batch) std::memset(dst, 0, len);
    const size_t full128 = len & ~size_t(127u);
    for (uint32_t j = 0u; j < count; ++j) {
        const uint32_t w = w32[j];
        const uint8_t* s = srcs[j];
        for (size_t pos = 0u; pos < full128; pos += 128u) {
            for (size_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t a = static_cast<uint32_t>(s[pos + lane]) |
                                   (static_cast<uint32_t>(s[pos + 32u + lane]) << 8u) |
                                   (static_cast<uint32_t>(s[pos + 64u + lane]) << 16u) |
                                   (static_cast<uint32_t>(s[pos + 96u + lane]) << 24u);
                const uint32_t p = tower32_mul(a, w, alpha, beta);
                dst[pos + lane] ^= static_cast<uint8_t>(p & 0xFFu);
                dst[pos + 32u + lane] ^= static_cast<uint8_t>((p >> 8u) & 0xFFu);
                dst[pos + 64u + lane] ^= static_cast<uint8_t>((p >> 16u) & 0xFFu);
                dst[pos + 96u + lane] ^= static_cast<uint8_t>((p >> 24u) & 0xFFu);
            }
        }
        if ((len & size_t(64u)) != 0u) {
            const size_t pos = full128;
            for (size_t lane = 0u; lane < 16u; ++lane) {
                const uint32_t a = static_cast<uint32_t>(s[pos + lane]) |
                                   (static_cast<uint32_t>(s[pos + 16u + lane]) << 8u) |
                                   (static_cast<uint32_t>(s[pos + 32u + lane]) << 16u) |
                                   (static_cast<uint32_t>(s[pos + 48u + lane]) << 24u);
                const uint32_t p = tower32_mul(a, w, alpha, beta);
                dst[pos + lane] ^= static_cast<uint8_t>(p & 0xFFu);
                dst[pos + 16u + lane] ^= static_cast<uint8_t>((p >> 8u) & 0xFFu);
                dst[pos + 32u + lane] ^= static_cast<uint8_t>((p >> 16u) & 0xFFu);
                dst[pos + 48u + lane] ^= static_cast<uint8_t>((p >> 24u) & 0xFFu);
            }
        }
    }
}

void test_microkernels_and_wire_tails(const std::vector<IsaEntry>& isas) {
    std::printf("[1/6] Direct GF32 Micro-Kernels & Mandatory 64B [16B x 4] Tail Guardrail...\n");
    const uint8_t alpha = kDefaultTowerAlpha;
    const uint16_t beta = kDefaultTower32Beta;

    const size_t lens[] = {64u, 128u, 192u, 320u, 1024u, 1088u, 4096u, 4160u,
                           8192u, 8256u, 8320u, 8384u, 12352u};
    const uint32_t counts[] = {0u, 1u, 3u, 4u, 5u, 17u, 33u};
    constexpr uint32_t kMaxCnt = 33u;

    for (const auto& isa : isas) {
        const auto* kt = isa.kt;
        const bool is_avx2_gfni = (isa.c_isa == CHEETAH_ISA_AVX2_GFNI);
        const bool is_avx512_gfni = (isa.c_isa == CHEETAH_ISA_AVX512_GFNI);
        if (is_avx2_gfni || is_avx512_gfni) {
            CHECK(kt->bary32_accum_1_gf16sub != nullptr);
            CHECK(kt->bary32_accum_2_gf16sub != nullptr);
            CHECK(kt->bary32_accum_3_gf16sub != nullptr);
            CHECK(kt->bary32_accum_4_gf16sub != nullptr);
            CHECK(kt->loc_ops != nullptr);
            CHECK(kt->loc_ops->bary32_xor_accum != nullptr);
            CHECK(kt->loc_ops->bary32_accum_1_lin != nullptr);
            CHECK(kt->loc_ops->bary32_accum_2_lin != nullptr);
            CHECK(kt->loc_ops->bary32_accum_1_xor_lin != nullptr);
            CHECK(kt->loc_ops->tower32_st0_inv_from_ptrs != nullptr);
            if (is_avx512_gfni) {
                CHECK(kt->loc_ops->bary32_accum_2_dk_lin != nullptr);
                CHECK(kt->loc_ops->bary32_accum_3_dk_lin != nullptr);
                CHECK(kt->loc_ops->bary32_accum_4_dk_lin != nullptr);
            }
        }
        const bool has_all_gf16sub =
            (kt->bary32_accum_1_gf16sub != nullptr && kt->bary32_accum_2_gf16sub != nullptr &&
             kt->bary32_accum_3_gf16sub != nullptr && kt->bary32_accum_4_gf16sub != nullptr);
        for (size_t len : lens) {
            AlignedShards srcs_buf(kMaxCnt, len);
            srcs_buf.fill_deterministic(kMaxCnt, 0xCAFE0001u ^ static_cast<uint32_t>(len));
            std::vector<const uint8_t*> sp(kMaxCnt);
            for (uint32_t j = 0u; j < kMaxCnt; ++j) sp[j] = srcs_buf.ptrs[j];

            AlignedShards dst_got(4u, len);
            AlignedShards dst_ref(4u, len);
            AlignedShards dst_init(4u, len);
            dst_init.fill_deterministic(4u, 0xBEEF1234u ^ static_cast<uint32_t>(len));

            for (uint32_t cnt : counts) {
                for (bool fb : {true, false}) {
                    for (bool nt : {false, true}) {
                        // A. bary32_accum_{1..4}_gf16sub (both arbitrary weights AND identity row0={1,0,1}!)
                        if (has_all_gf16sub) {
                            for (bool id_row0 : {false, true}) {
                                uint32_t w32[4][kMaxCnt]{};
                                TowerTwiddle tw[4][kMaxCnt]{};
                                for (uint32_t r = 0u; r < 4u; ++r) {
                                    for (uint32_t j = 0u; j < cnt; ++j) {
                                        const uint16_t w16 =
                                            (r == 0u && id_row0)
                                                ? uint16_t{1u}
                                                : static_cast<uint16_t>(((r + 1u) * 257u + j * 131u + 19u) & 0xFFFFu);
                                        w32[r][j] = static_cast<uint32_t>(w16);
                                        tw[r][j] = make_tower_twiddle(w16, alpha);
                                    }
                                }
                                for (uint32_t nr = 1u; nr <= 4u; ++nr) {
                                    dst_got.copy_from(dst_init);
                                    dst_ref.copy_from(dst_init);
                                    for (uint32_t r = 0u; r < nr; ++r) {
                                        scalar_ref_gf32_accum(
                                            dst_ref.ptrs[r], sp.data(), w32[r], cnt, len, fb, alpha, beta);
                                    }
                                    if (nr == 1u) {
                                        kt->bary32_accum_1_gf16sub(dst_got.ptrs[0], sp.data(), tw[0], cnt, len, fb, nt);
                                    } else if (nr == 2u) {
                                        kt->bary32_accum_2_gf16sub(dst_got.ptrs[0], dst_got.ptrs[1],
                                                                   sp.data(), tw[0], tw[1], cnt, len, fb, nt);
                                    } else if (nr == 3u) {
                                        kt->bary32_accum_3_gf16sub(dst_got.ptrs.data(),
                                                                   sp.data(), tw[0], tw[1], tw[2], cnt, len, fb, nt);
                                    } else {
                                        kt->bary32_accum_4_gf16sub(dst_got.ptrs.data(),
                                                                   sp.data(), tw[0], tw[1], tw[2], tw[3], cnt, len, fb, nt);
                                    }
                                    if (nt && kt->sfence) kt->sfence();
                                    for (uint32_t r = 0u; r < nr; ++r) {
                                        CHECK(std::memcmp(dst_got.ptrs[r], dst_ref.ptrs[r], len) == 0);
                                    }
                                }
                            }
                        }

                        // B. loc_ops GF32 Delayed-Karatsuba NR=1..4, 1_xor_lin, xor_accum
                        if (kt->loc_ops != nullptr) {
                            uint32_t w32[4][kMaxCnt]{};
                            r2b32::LinTw32 ltw[4][kMaxCnt]{};
                            for (uint32_t r = 0u; r < 4u; ++r) {
                                for (uint32_t j = 0u; j < cnt; ++j) {
                                    w32[r][j] = (r + 1u) * 0x10203041u ^ (j * 0x9E3779B9u + 7u);
                                    ltw[r][j] = r2b32::make_lin_tw32(w32[r][j], alpha, beta);
                                }
                            }
                            // NR = 1, 2 (bary32_accum_1_lin, bary32_accum_2_lin)
                            dst_got.copy_from(dst_init);
                            dst_ref.copy_from(dst_init);
                            scalar_ref_gf32_accum(dst_ref.ptrs[0], sp.data(), w32[0], cnt, len, fb, alpha, beta);
                            kt->loc_ops->bary32_accum_1_lin(dst_got.ptrs[0], sp.data(), ltw[0], cnt, len, fb, nt);
                            if (nt && kt->sfence) kt->sfence();
                            CHECK(std::memcmp(dst_got.ptrs[0], dst_ref.ptrs[0], len) == 0);

                            dst_got.copy_from(dst_init);
                            dst_ref.copy_from(dst_init);
                            scalar_ref_gf32_accum(dst_ref.ptrs[0], sp.data(), w32[0], cnt, len, fb, alpha, beta);
                            scalar_ref_gf32_accum(dst_ref.ptrs[1], sp.data(), w32[1], cnt, len, fb, alpha, beta);
                            kt->loc_ops->bary32_accum_2_lin(dst_got.ptrs[0], dst_got.ptrs[1],
                                                            sp.data(), ltw[0], ltw[1], cnt, len, fb, nt);
                            if (nt && kt->sfence) kt->sfence();
                            CHECK(std::memcmp(dst_got.ptrs[0], dst_ref.ptrs[0], len) == 0);
                            CHECK(std::memcmp(dst_got.ptrs[1], dst_ref.ptrs[1], len) == 0);

                            // DK NR = 2, 3, 4 (if populated, e.g. AVX512_GFNI)
                            if (kt->loc_ops->bary32_accum_2_dk_lin != nullptr) {
                                dst_got.copy_from(dst_init);
                                kt->loc_ops->bary32_accum_2_dk_lin(dst_got.ptrs[0], dst_got.ptrs[1],
                                                                   sp.data(), ltw[0], ltw[1], cnt, len, fb, nt);
                                if (nt && kt->sfence) kt->sfence();
                                CHECK(std::memcmp(dst_got.ptrs[0], dst_ref.ptrs[0], len) == 0);
                                CHECK(std::memcmp(dst_got.ptrs[1], dst_ref.ptrs[1], len) == 0);
                            }
                            if (kt->loc_ops->bary32_accum_3_dk_lin != nullptr) {
                                dst_got.copy_from(dst_init);
                                dst_ref.copy_from(dst_init);
                                for (uint32_t r = 0u; r < 3u; ++r) {
                                    scalar_ref_gf32_accum(dst_ref.ptrs[r], sp.data(), w32[r], cnt, len, fb, alpha, beta);
                                }
                                kt->loc_ops->bary32_accum_3_dk_lin(dst_got.ptrs.data(), sp.data(),
                                                                   ltw[0], ltw[1], ltw[2], cnt, len, fb, nt);
                                if (nt && kt->sfence) kt->sfence();
                                for (uint32_t r = 0u; r < 3u; ++r) {
                                    CHECK(std::memcmp(dst_got.ptrs[r], dst_ref.ptrs[r], len) == 0);
                                }
                            }
                            if (kt->loc_ops->bary32_accum_4_dk_lin != nullptr) {
                                dst_got.copy_from(dst_init);
                                dst_ref.copy_from(dst_init);
                                for (uint32_t r = 0u; r < 4u; ++r) {
                                    scalar_ref_gf32_accum(dst_ref.ptrs[r], sp.data(), w32[r], cnt, len, fb, alpha, beta);
                                }
                                kt->loc_ops->bary32_accum_4_dk_lin(dst_got.ptrs.data(), sp.data(),
                                                                   ltw[0], ltw[1], ltw[2], ltw[3], cnt, len, fb, nt);
                                if (nt && kt->sfence) kt->sfence();
                                for (uint32_t r = 0u; r < 4u; ++r) {
                                    CHECK(std::memcmp(dst_got.ptrs[r], dst_ref.ptrs[r], len) == 0);
                                }
                            }

                            // 1_xor_lin & xor_accum
                            uint32_t ones[kMaxCnt];
                            for (uint32_t j = 0u; j < kMaxCnt; ++j) ones[j] = 1u;
                            dst_got.copy_from(dst_init);
                            dst_ref.copy_from(dst_init);
                            scalar_ref_gf32_accum(dst_ref.ptrs[0], sp.data(), w32[0], cnt, len, fb, alpha, beta);
                            scalar_ref_gf32_accum(dst_ref.ptrs[1], sp.data(), ones, cnt, len, fb, alpha, beta);
                            kt->loc_ops->bary32_accum_1_xor_lin(dst_got.ptrs[0], dst_got.ptrs[1],
                                                                sp.data(), ltw[0], cnt, len, fb, nt);
                            if (nt && kt->sfence) kt->sfence();
                            CHECK(std::memcmp(dst_got.ptrs[0], dst_ref.ptrs[0], len) == 0);
                            CHECK(std::memcmp(dst_got.ptrs[1], dst_ref.ptrs[1], len) == 0);

                            dst_got.copy_from(dst_init);
                            kt->loc_ops->bary32_xor_accum(dst_got.ptrs[1], sp.data(), cnt, len, fb, nt);
                            if (nt && kt->sfence) kt->sfence();
                            CHECK(std::memcmp(dst_got.ptrs[1], dst_ref.ptrs[1], len) == 0);
                        }
                    }
                }
            }
        }
    }

    // Cross-ISA codec differential check on S in {64, 128, 192, 320, 4096} across ALL host ISAs!
    // Exercises GFNI gf16sub AND portable nullptr fallback identically!
    const size_t cross_sizes[] = {64u, 128u, 192u, 320u, 4096u};
    for (size_t S : cross_sizes) {
        const uint32_t K = 160u;
        const uint32_t M = 12u;
        const uint32_t N = K + M;
        AlignedShards ref_shards(N, S);
        ref_shards.fill_deterministic(K, 0x55550001u ^ static_cast<uint32_t>(S));
        {
            Regime2BTowerLCH32 scalar_codec(
                make_regime2b32_config(N, K, 1u, 4096u), isas[0].kt);
            CodecWorkspace ws = make_workspace(scalar_codec, S, false, false);
            encode_shards(scalar_codec, ref_shards, ws, nullptr);
        }
        // Also exercise mandatory nullptr fallback (decoupled from Track 4 gf16sub hooks)!
        r2b32::R2B32KernelTable null_gf16_kt = *isas[0].kt;
        null_gf16_kt.bary32_accum_1_gf16sub = nullptr;
        null_gf16_kt.bary32_accum_2_gf16sub = nullptr;
        null_gf16_kt.bary32_accum_3_gf16sub = nullptr;
        null_gf16_kt.bary32_accum_4_gf16sub = nullptr;
        std::vector<const r2b32::R2B32KernelTable*> kts_to_test;
        for (const auto& isa : isas) kts_to_test.push_back(isa.kt);
        kts_to_test.push_back(&null_gf16_kt);

        for (const r2b32::R2B32KernelTable* cur_kt : kts_to_test) {
            Regime2BTowerLCH32 codec(make_regime2b32_config(N, K, 1u, 4096u), cur_kt);
            CodecWorkspace ws = make_workspace(codec, S, false, false);
            AlignedShards work(N, S);
            work.copy_from(ref_shards);
            for (uint32_t r = 0u; r < M; ++r) std::memset(work.ptrs[K + r], 0xEE, S);
            encode_shards(codec, work, ws, nullptr);
            for (uint32_t r = 0u; r < M; ++r) {
                CHECK(std::memcmp(work.ptrs[K + r], ref_shards.ptrs[K + r], S) == 0);
            }
            // Test e=1..4 (SubfieldBarycentric one-shot & prepared) + e=6 (Alg-5 cropped v=0 & v!=0!)
            for (uint32_t e : {1u, 2u, 3u, 4u, 6u}) {
                std::vector<uint8_t> mask(N, 0u);
                for (uint32_t i = 0u; i < e; ++i) mask[i * 19u + 3u] = 1u;
                verify_decode_and_prepared(codec, ref_shards, work, mask,
                                           DecodeMode::RecoverDataOnly, ws, nullptr);
                // Displaced v != 0 parity erasures + RecoverAllErased
                if (e == 6u) {
                    mask[K + 0u] = 1u;
                    mask[K + 1u] = 1u;
                    mask[K + 2u] = 1u;
                    mask[K + 11u] = 1u;
                    verify_decode_and_prepared(codec, ref_shards, work, mask,
                                               DecodeMode::RecoverAllErased, ws, nullptr);
                }
            }
        }
    }
}

// ============================================================================
// Suite 2: T3.1 (ALGO-03 + ALGO-02) on Full (65537, 1000) & (65537, 4)
//   - q = 8, 16, 32, 64, 128, 256, 512, 1024; v = 0 and displaced v != 0
//   - Clustered outside parities (q_p < T/2) & scattered outside parities (q_p >= T/2)
//   - S in {64, 128, 192, 320, 4096} (+ 65536 when !under_sanitizer())
//   - 1T vs 8T (or max avail threads)
//   - gamma != 0 (in-GF16 gamma=0x1234 AND out-of-GF16 gamma=0x10005)
// ============================================================================

void test_full_65537_configs(const r2b32::R2B32KernelTable* kt,
                             const HardwareTopology& eff_topo,
                             uint32_t max_t) {
    std::printf("[2/6] Full (65537, 1000) & (65537, 4) ALGO-03/02/08/01 Matrix (1T & %uT)...\n", max_t);
    std::unique_ptr<PinnedThreadPool> pool;
    if (max_t > 1u) {
        auto cpus = eff_topo.select_cpus(static_cast<int>(max_t), PinningPolicy::PhysicalPackedByCcd);
        if (cpus.size() > 1u) {
            pool = std::make_unique<PinnedThreadPool>(cpus, &eff_topo, false);
        }
    }

    // A. (65537, 1000) across S in {64, 128, 192, 320, 4096}
    {
        const uint32_t K = 65537u;
        const uint32_t M = 1000u;
        const uint32_t N = K + M;
        Regime2BTowerLCH32 codec1(make_regime2b32_config(N, K, 1u, 4096u), kt);
        Regime2BTowerLCH32 codec_mt(make_regime2b32_config(N, K, max_t, 4096u), kt);
        CHECK(codec1.block_size() == 1024u);
        CHECK(!codec1.has_spillover());

        std::vector<size_t> sizes = {64u, 192u, 320u, 4096u};
        if (!under_sanitizer()) sizes.push_back(128u);

        for (size_t S : sizes) {
            AlignedShards orig(N, S);
            orig.fill_deterministic(K, 0xA1050001u ^ static_cast<uint32_t>(S));
            CodecWorkspace ws = make_workspace(codec_mt, S, false, false);
            encode_shards(codec_mt, orig, ws, pool.get());
            AlignedShards work(N, S);
            work.copy_from(orig);

            // 1) ALGO-08 e=1..4 (including high tail slot 65536 >= 65536-T!)
            for (uint32_t e : {1u, 2u, 3u, 4u}) {
                std::vector<uint8_t> mask(N, 0u);
                mask[65536u] = 1u;
                if (e >= 2u) mask[10u] = 1u;
                if (e >= 3u) mask[2000u] = 1u;
                if (e >= 4u) mask[64511u] = 1u;
                RepairStrategy strat = RepairStrategy::FallbackDecode;
                verify_decode_and_prepared(codec1, orig, work, mask,
                                           DecodeMode::RecoverDataOnly, ws, nullptr, true, &strat);
                CHECK(strat == RepairStrategy::SubfieldBarycentric);
                if (pool) {
                    verify_decode_and_prepared(codec_mt, orig, work, mask,
                                               DecodeMode::RecoverDataOnly, ws, pool.get(), true);
                }
            }

            // 2) ALGO-03 + ALGO-02 Alg-5: 4 exact branch-covering subcases on (65537, 1000) (T = 1024)
            {
                // (2a) q = 8, v = 0 (clean Block-0)
                std::vector<uint8_t> mask(N, 0u);
                for (uint32_t i = 0u; i < 8u; ++i) mask[i * 1024u + 511u] = 1u;
                verify_decode_and_prepared(codec1, orig, work, mask,
                                           DecodeMode::RecoverDataOnly, ws, nullptr, true);
                if (pool) {
                    verify_decode_and_prepared(codec_mt, orig, work, mask,
                                               DecodeMode::RecoverDataOnly, ws, pool.get(), true);
                }

                // (2b) True displaced v = 8, q = 8 (RecoverDataOnly -> outside_par_cnt == 0, no widening!)
                //      AND RecoverAllErased (covering-subcoset widening -> v = 0, q = 16, 1 bulk pass!)
                for (uint32_t p = 0u; p < 8u; ++p) mask[K + p] = 1u;
                verify_decode_and_prepared(codec1, orig, work, mask,
                                           DecodeMode::RecoverDataOnly, ws, nullptr, false);
                if (pool) {
                    verify_decode_and_prepared(codec_mt, orig, work, mask,
                                               DecodeMode::RecoverDataOnly, ws, pool.get(), false);
                }
                verify_decode_and_prepared(codec1, orig, work, mask,
                                           DecodeMode::RecoverAllErased, ws, nullptr, false);
                if (pool) {
                    verify_decode_and_prepared(codec_mt, orig, work, mask,
                                               DecodeMode::RecoverAllErased, ws, pool.get(), false);
                }

                // (2c) True displaced v = 512, q = 16 with in_blk0_cnt == 3 > 0 (exercises fft_slab(..., shift=v!=0)!):
                //      8 bulk erasures + parities {512, 513, 515} ONLY ([0..7] intact -> relocates to v=512, q=16!)
                std::fill(mask.begin(), mask.end(), 0u);
                for (uint32_t i = 0u; i < 8u; ++i) mask[i * 1024u + 511u] = 1u;
                mask[K + 512u] = 1u;
                mask[K + 513u] = 1u;
                mask[K + 515u] = 1u;
                verify_decode_and_prepared(codec1, orig, work, mask,
                                           DecodeMode::RecoverAllErased, ws, nullptr, false);
                if (pool) {
                    verify_decode_and_prepared(codec_mt, orig, work, mask,
                                               DecodeMode::RecoverAllErased, ws, pool.get(), false);
                }

                // (2d) True Step-6 deferred cropped outside-parity pass (use_cropped_h0 && outside_par_cnt > 0,
                //      out_par_q = 4 < T/2 = 512, out_par_v = 512 != 0):
                //      7 bulk erasures + parities {0, 512, 515} -> v=0, q=8, span=515 (cannot widen < T)!
                std::fill(mask.begin(), mask.end(), 0u);
                for (uint32_t i = 0u; i < 7u; ++i) mask[i * 1024u + 511u] = 1u;
                mask[K + 0u] = 1u;
                mask[K + 512u] = 1u;
                mask[K + 515u] = 1u;
                verify_decode_and_prepared(codec1, orig, work, mask,
                                           DecodeMode::RecoverAllErased, ws, nullptr, false);
                if (pool) {
                    verify_decode_and_prepared(codec_mt, orig, work, mask,
                                               DecodeMode::RecoverAllErased, ws, pool.get(), false);
                }

                // (2e) True inline full-h_0 scattered outside-parity pass (!use_cropped_h0, out_par_q = 1024 >= T/2):
                //      7 bulk erasures + parities {0, 16, 999} -> v=0, q=8, outside {16, 999} spans >= 512!
                std::fill(mask.begin(), mask.end(), 0u);
                for (uint32_t i = 0u; i < 7u; ++i) mask[i * 1024u + 511u] = 1u;
                mask[K + 0u] = 1u;
                mask[K + 16u] = 1u;
                mask[K + 999u] = 1u;
                verify_decode_and_prepared(codec1, orig, work, mask,
                                           DecodeMode::RecoverAllErased, ws, nullptr, false);
                if (pool) {
                    verify_decode_and_prepared(codec_mt, orig, work, mask,
                                               DecodeMode::RecoverAllErased, ws, pool.get(), false);
                }
            }

            // 3) Full q sweep (q = 16, 32, 64, 128, 256, 512, 1024) on S = 192 (fast, exercises 64B tail!)
            if (S == 192u) {
                for (uint32_t q_tgt : {16u, 32u, 64u, 128u, 256u, 512u, 1000u}) {
                    std::vector<uint8_t> mask(N, 0u);
                    const uint32_t b_er = std::min<uint32_t>(q_tgt, 600u);
                    for (uint32_t i = 0u; i < b_er; ++i) {
                        mask[(i * 97u) % K] = 1u;
                    }
                    // For q_tgt == 32 & 128, also erase prefix parities [0..q_tgt-1] to force v != 0!
                    if (q_tgt == 32u || q_tgt == 128u) {
                        for (uint32_t p = 0u; p < q_tgt && b_er + p < M; ++p) {
                            mask[K + p] = 1u;
                        }
                    }
                    // For q_tgt == 1000, add 400 parity losses -> q = T = 1024!
                    if (q_tgt == 1000u) {
                        for (uint32_t p = 0u; p < 400u; ++p) mask[K + p] = 1u;
                    }
                    verify_decode_and_prepared(codec_mt, orig, work, mask,
                                               DecodeMode::RecoverAllErased, ws, pool.get(), false);
                }
            }
        }

        // 4) Non-sanitizer 64-bit S = 65536 check on (65537, 1000): e=4 ALGO-08 + e=8 Alg-5 (BOTH 1T & MT!)
        if constexpr (sizeof(size_t) >= 8u) {
            if (!under_sanitizer()) {
                const size_t S = 65536u;
                AlignedShards orig(N, S);
                orig.fill_deterministic(K, 0x65536001u);
                CodecWorkspace ws = make_workspace(codec_mt, S, false, false);
                encode_shards(codec_mt, orig, ws, pool.get());
                AlignedShards work(N, S);
                work.copy_from(orig);
                std::vector<uint8_t> m4(N, 0u);
                m4[10u] = m4[2000u] = m4[30000u] = m4[65536u] = 1u;
                verify_decode_and_prepared(codec1, orig, work, m4, DecodeMode::RecoverDataOnly, ws, nullptr, true);
                if (pool) {
                    verify_decode_and_prepared(codec_mt, orig, work, m4, DecodeMode::RecoverDataOnly, ws, pool.get(), true);
                }
                std::vector<uint8_t> m8(N, 0u);
                for (uint32_t i = 0u; i < 8u; ++i) m8[i * 1024u + 511u] = 1u;
                for (uint32_t p = 0u; p < 8u; ++p) m8[K + p] = 1u;
                verify_decode_and_prepared(codec1, orig, work, m8, DecodeMode::RecoverDataOnly, ws, nullptr, false);
                if (pool) {
                    verify_decode_and_prepared(codec_mt, orig, work, m8, DecodeMode::RecoverDataOnly, ws, pool.get(), false);
                }
                verify_decode_and_prepared(codec1, orig, work, m8, DecodeMode::RecoverAllErased, ws, nullptr, false);
                if (pool) {
                    verify_decode_and_prepared(codec_mt, orig, work, m8, DecodeMode::RecoverAllErased, ws, pool.get(), false);
                }
            }
        }
    }

    // B. (65537, 4) (DualVandermonde M == T == 4!) across S in {64, 128, 192, 320, 4096}
    //    PLUS mixed-field (pidx < 65,536 + pidx >= 65,536) nullptr _gf16sub fallback check on S in {64, 192, 320}!
    {
        const uint32_t K = 65537u;
        const uint32_t M = 4u;
        const uint32_t N = K + M;
        Regime2BTowerLCH32 codec1(make_regime2b32_config(N, K, 1u, 4096u), kt);
        Regime2BTowerLCH32 codec_mt(make_regime2b32_config(N, K, max_t, 4096u), kt);
        r2b32::R2B32KernelTable null_gf16_kt = *kt;
        null_gf16_kt.bary32_accum_1_gf16sub = nullptr;
        null_gf16_kt.bary32_accum_2_gf16sub = nullptr;
        null_gf16_kt.bary32_accum_3_gf16sub = nullptr;
        null_gf16_kt.bary32_accum_4_gf16sub = nullptr;
        Regime2BTowerLCH32 codec_null_gf16(make_regime2b32_config(N, K, 1u, 4096u), &null_gf16_kt);
        CHECK(codec1.block_size() == 4u && !codec1.has_spillover());

        std::vector<size_t> sizes = {64u, 192u, 320u, 4096u};
        if (!under_sanitizer()) sizes.push_back(128u);
        for (size_t S : sizes) {
            AlignedShards orig(N, S);
            orig.fill_deterministic(K, 0x65537004u ^ static_cast<uint32_t>(S));
            CodecWorkspace ws = make_workspace(codec_mt, S, false, false);
            encode_shards(codec_mt, orig, ws, pool.get());
            AlignedShards work(N, S);
            work.copy_from(orig);
            if (S == 64u || S == 192u || S == 320u) {
                // Mixed-field e=4 (pidx < 65,536 + slot 65536 pidx >= 65,536) with nullptr gf16sub fallback!
                std::vector<uint8_t> m_fb(N, 0u);
                m_fb[10u] = m_fb[2000u] = m_fb[30000u] = m_fb[65536u] = 1u;
                verify_decode_and_prepared(codec_null_gf16, orig, work, m_fb,
                                           DecodeMode::RecoverDataOnly, ws, nullptr, true);
                verify_decode_and_prepared(codec_null_gf16, orig, work, m_fb,
                                           DecodeMode::RecoverAllErased, ws, nullptr, true);
            }

            // e=1 (SingleXor), e=2, e=3, e=4 (DualVandermonde), mixed data + parity, DataOnly & AllErased
            const std::vector<std::vector<uint32_t>> patterns = {
                {65536u},
                {K + 2u},
                {10u, 65536u},
                {10u, K + 1u},
                {10u, 2000u, 65536u},
                {10u, 2000u, K + 0u, K + 3u},
                {10u, 2000u, 30000u, 65536u}
            };
            for (const auto& pat : patterns) {
                std::vector<uint8_t> mask(N, 0u);
                for (uint32_t idx : pat) mask[idx] = 1u;
                for (DecodeMode mode : {DecodeMode::RecoverDataOnly, DecodeMode::RecoverAllErased}) {
                    verify_decode_and_prepared(codec1, orig, work, mask, mode, ws, nullptr, true);
                    if (pool) {
                        verify_decode_and_prepared(codec_mt, orig, work, mask, mode, ws, pool.get(), true);
                    }
                }
            }
        }
    }

    // C. Non-zero affine shift gamma != 0 (in-GF16 and out-of-GF16 -> exercises DenseLinear & non-cropped Alg-5!)
    for (uint32_t gamma_val : {0x1234u, 0x10005u}) {
        const uint32_t K = 200u, M = 24u, N = K + M;
        ScheduleConfig sc = make_regime2b32_config(N, K, max_t, 4096u);
        sc.basis.affine_shift = gamma_val;
        Regime2BTowerLCH32 codec(sc, kt);
        for (size_t S : {size_t{64u}, size_t{192u}, size_t{4096u}}) {
            AlignedShards orig(N, S);
            orig.fill_deterministic(K, 0x77770001u ^ gamma_val ^ static_cast<uint32_t>(S));
            CodecWorkspace ws = make_workspace(codec, S, false, false);
            encode_shards(codec, orig, ws, pool.get());
            AlignedShards work(N, S);
            work.copy_from(orig);
            for (uint32_t e : {1u, 3u, 8u, 14u}) {
                std::vector<uint8_t> mask(N, 0u);
                for (uint32_t i = 0u; i < e; ++i) mask[(i * 11u) % K] = 1u;
                if (e == 14u) { mask[K + 0u] = mask[K + 5u] = mask[K + 23u] = 1u; }
                verify_decode_and_prepared(codec, orig, work, mask,
                                           DecodeMode::RecoverAllErased, ws, pool.get(), true);
            }
        }
    }
}

// ============================================================================
// Suite 3: Capped-Parent 131072 Spillover (Cauchy & Mini-LCH) & LowRate
// ============================================================================

void test_spillover_131072_and_lowrate(const r2b32::R2B32KernelTable* kt,
                                       const HardwareTopology& eff_topo,
                                       uint32_t max_t) {
    std::printf("[3/6] Capped-Parent 131072 Spillover (Cauchy & Mini-LCH) & LowRate...\n");
    std::unique_ptr<PinnedThreadPool> pool;
    if (max_t > 1u) {
        auto cpus = eff_topo.select_cpus(static_cast<int>(max_t), PinningPolicy::PhysicalPackedByCcd);
        if (cpus.size() > 1u) {
            pool = std::make_unique<PinnedThreadPool>(cpus, &eff_topo, false);
        }
    }

    // A. Capped-parent 131072 Cauchy Spillover (K = 131067, M = 5, N = 131072, T = 8, d = 3 spillover!)
    {
        const uint32_t K = 131067u, M = 5u, N = K + M;
        ScheduleConfig sc = make_regime2b32_config(N, K, max_t, 4096u);
        Regime2BTowerLCH32 codec(sc, kt, /*allow_parent_bump=*/false, /*max_capacity=*/131072u);
        CHECK(codec.parent_size() == 131072u);
        CHECK(codec.has_spillover());
        CHECK(codec.spillover_mode() == PhiLCH32SpilloverMode::Cauchy);

        for (size_t S : {size_t{64u}, size_t{192u}, size_t{320u}, size_t{4096u}}) {
            if (under_sanitizer() && S == 4096u) continue;
            AlignedShards orig(N, S);
            orig.fill_deterministic(K, 0xCACC0001u ^ static_cast<uint32_t>(S));
            CodecWorkspace ws = make_workspace(codec, S, false, false);
            encode_shards(codec, orig, ws, pool.get());
            AlignedShards work(N, S);
            work.copy_from(orig);

            // Mixed bulk (<65536, >=65536) + spillover (K-1..K-3) + parity erasures (e=1..5)!
            const std::vector<std::vector<uint32_t>> pats = {
                {K - 1u},
                {10u, K - 1u},
                {10u, 70000u, K - 1u, K + 2u},
                {10u, 70000u, K - 3u, K - 2u, K - 1u}
            };
            for (const auto& pat : pats) {
                std::vector<uint8_t> mask(N, 0u);
                for (uint32_t idx : pat) mask[idx] = 1u;
                verify_decode_and_prepared(codec, orig, work, mask,
                                           DecodeMode::RecoverAllErased, ws, pool.get(), true);
                verify_decode_and_prepared(codec, orig, work, mask,
                                           DecodeMode::RecoverDataOnly, ws, nullptr, true);
            }
        }
    }

    // B. Capped-parent 131072 Mini-LCH Spillover (K = 131000, M = 68, N = 131068, T = 128, d = 56 spillover!)
    {
        const uint32_t K = 131000u, M = 68u, N = K + M;
        ScheduleConfig sc = make_regime2b32_config(N, K, max_t, 4096u);
        Regime2BTowerLCH32 codec(sc, kt, /*allow_parent_bump=*/false, /*max_capacity=*/131072u);
        CHECK(codec.parent_size() == 131072u);
        CHECK(codec.has_spillover());
        CHECK(codec.spillover_mode() == PhiLCH32SpilloverMode::MiniLCH);

        for (size_t S : {size_t{64u}, size_t{192u}, size_t{320u}}) {
            AlignedShards orig(N, S);
            orig.fill_deterministic(K, 0x131072u ^ static_cast<uint32_t>(S));
            CodecWorkspace ws = make_workspace(codec, S, false, false);
            encode_shards(codec, orig, ws, pool.get());
            AlignedShards work(N, S);
            work.copy_from(orig);

            // 1) Pure spillover erasures (b == 0 -> tests e_red == 0 / inside & outside Block-0 targets!)
            {
                std::vector<uint8_t> mask(N, 0u);
                for (uint32_t j = 0u; j < 10u; ++j) mask[K - 1u - j] = 1u;
                verify_decode_and_prepared(codec, orig, work, mask,
                                           DecodeMode::RecoverDataOnly, ws, pool.get(), true);
            }
            // 2) Mixed bulk + spillover + Block-0 prefix/non-prefix parities (e = 24 > 16 -> Alg-5 Spillover!)
            {
                std::vector<uint8_t> mask(N, 0u);
                for (uint32_t i = 0u; i < 12u; ++i) mask[i * 10000u + 7u] = 1u;
                for (uint32_t j = 0u; j < 6u; ++j) mask[K - 1u - j] = 1u;
                for (uint32_t p = 0u; p < 6u; ++p) mask[K + p * 11u] = 1u;
                verify_decode_and_prepared(codec, orig, work, mask,
                                           DecodeMode::RecoverAllErased, ws, pool.get(), true);
                verify_decode_and_prepared(codec, orig, work, mask,
                                           DecodeMode::RecoverDataOnly, ws, nullptr, false);
            }
        }
    }

    // C. LowRate Zero-Spillover & LowRate Spillover (Alg-4 + DenseLinear prepared e=1..16)
    {
        // Zero-Spillover LowRate: K = 64, M = 128
        const uint32_t K = 64u, M = 128u, N = K + M;
        Regime2BTowerLCH32 codec(make_regime2b32_config(N, K, max_t, 4096u), kt);
        CHECK(codec.profile() == PhiLCH32Profile::LowRate && !codec.has_spillover());
        for (size_t S : {size_t{64u}, size_t{192u}, size_t{320u}, size_t{4096u}}) {
            AlignedShards orig(N, S);
            orig.fill_deterministic(K, 0x104A7Eu ^ static_cast<uint32_t>(S));
            CodecWorkspace ws = make_workspace(codec, S, false, false);
            encode_shards(codec, orig, ws, pool.get());
            AlignedShards work(N, S);
            work.copy_from(orig);
            for (uint32_t e : {1u, 4u, 12u, 20u}) {
                std::vector<uint8_t> mask(N, 0u);
                for (uint32_t i = 0u; i < e; ++i) mask[(i * 3u) % K] = 1u;
                RepairStrategy strat = RepairStrategy::FallbackDecode;
                verify_decode_and_prepared(codec, orig, work, mask,
                                           DecodeMode::RecoverDataOnly, ws, pool.get(), true, &strat);
                if (e <= 16u) CHECK(strat == RepairStrategy::ScaledCauchy);
                else CHECK(strat == RepairStrategy::FallbackDecode);
                // Mixed data + parity RecoverAllErased
                mask[K + 0u] = mask[K + 63u] = mask[K + 127u] = 1u;
                verify_decode_and_prepared(codec, orig, work, mask,
                                           DecodeMode::RecoverAllErased, ws, pool.get(), true);
            }
        }
    }
    {
        // LowRate Spillover: K = 40, M = 88, max_capacity = 128 (N = 128 == cap, T = 64, spill = 24!)
        const uint32_t K = 40u, M = 88u, N = K + M;
        Regime2BTowerLCH32 codec(make_regime2b32_config(N, K, max_t, 4096u), kt, false, 128u);
        CHECK(codec.profile() == PhiLCH32Profile::LowRate && codec.has_spillover());
        for (size_t S : {size_t{64u}, size_t{192u}, size_t{4096u}}) {
            AlignedShards orig(N, S);
            orig.fill_deterministic(K, 0x105911u ^ static_cast<uint32_t>(S));
            CodecWorkspace ws = make_workspace(codec, S, false, false);
            encode_shards(codec, orig, ws, pool.get());
            AlignedShards work(N, S);
            work.copy_from(orig);
            std::vector<uint8_t> mask(N, 0u);
            for (uint32_t i = 0u; i < 10u; ++i) mask[i * 4u] = 1u;
            for (uint32_t p = 0u; p < 10u; ++p) mask[K + p * 8u] = 1u;
            verify_decode_and_prepared(codec, orig, work, mask,
                                       DecodeMode::RecoverAllErased, ws, pool.get(), true);
        }
    }
}

// ============================================================================
// Suite 4: ALGO-01 Prepared GF32 Repair Contracts, Self-Reprepare & 8T SharedDecodePlan
// ============================================================================

void test_prepared_contracts_and_concurrency(const r2b32::R2B32KernelTable* kt) {
    std::printf("[4/6] ALGO-01 Prepared Contracts, Negative Checks & 8T Concurrent SharedDecodePlan...\n");

    const uint32_t K = 300u, M = 32u, N = K + M;
    const size_t S = 320u;  // exercises BOTH 128B packets AND 64B [16B x 4] tail!
    Regime2BTowerLCH32 codec(make_regime2b32_config(N, K, 1u, 4096u), kt);
    Regime2BTowerLCH32 other_codec(make_regime2b32_config(N, K, 1u, 4096u), kt);

    // 1. Negative validation checks
    {
        PreparedRepairPlan bad{};
        CHECK(!bad.valid());
        CHECK(codec.prepared_repair_workspace_bytes(bad, S) == kWorkspaceOverflow);

        std::vector<uint8_t> mask(N, 0u);
        CHECK(codec.prepare_repair_plan(nullptr, DecodeMode::RecoverDataOnly, bad) ==
              CodecStatus::InvalidArguments);
        // Too many erasures (M + 1)
        for (uint32_t i = 0u; i <= M; ++i) mask[i] = 1u;
        CHECK(codec.prepare_repair_plan(mask.data(), DecodeMode::RecoverDataOnly, bad) ==
              CodecStatus::TooManyErasures);

        // Valid plan on `codec` rejected by `other_codec`
        std::fill(mask.begin(), mask.end(), 0u);
        mask[5u] = mask[77u] = mask[200u] = 1u;
        PreparedRepairPlan plan{};
        CHECK(codec.prepare_repair_plan(mask.data(), DecodeMode::RecoverDataOnly, plan) == CodecStatus::Ok);
        CHECK(plan.desc.strategy == RepairStrategy::SubfieldBarycentric);
        CHECK(codec.prepared_repair_workspace_bytes(plan, 65u) == kWorkspaceOverflow);
        CHECK(other_codec.prepared_repair_workspace_bytes(plan, S) == kWorkspaceOverflow);

        AlignedShards work(N, S);
        CodecWorkspace empty_ws;
        CHECK(other_codec.execute_repair_plan(plan, work.ptrs.data(), S, empty_ws, nullptr) ==
              CodecStatus::InvalidArguments);
        CHECK(codec.execute_repair_plan(plan, nullptr, S, empty_ws, nullptr) ==
              CodecStatus::InvalidArguments);
        CHECK(codec.execute_repair_plan(plan, work.ptrs.data(), 65u, empty_ws, nullptr) ==
              CodecStatus::InvalidArguments);

        // NULL shard pointer & misaligned (+1B) shard pointer
        uint8_t* saved = work.ptrs[0];
        work.ptrs[0] = nullptr;
        CHECK(codec.execute_repair_plan(plan, work.ptrs.data(), S, empty_ws, nullptr) ==
              CodecStatus::InvalidArguments);
        std::vector<uint8_t> mis_s0(S + 16u, 0x3Cu);
        std::memcpy(mis_s0.data() + 1u, saved, S);
        work.ptrs[0] = mis_s0.data() + 1u;
        CHECK(codec.execute_repair_plan(plan, work.ptrs.data(), S, empty_ws, nullptr) ==
              CodecStatus::Ok);
        work.ptrs[0] = saved;

        // 0-byte shard & ZeroLoss accept empty (nullptr, 0) workspace!
        CHECK(codec.execute_repair_plan(plan, work.ptrs.data(), 0u, empty_ws, nullptr) == CodecStatus::Ok);
        std::vector<uint8_t> zero_mask(N, 0u);
        zero_mask[K + 0u] = 1u;  // parity-only erasure under DataOnly => ZeroLoss!
        PreparedRepairPlan zplan{};
        CHECK(codec.prepare_repair_plan(zero_mask.data(), DecodeMode::RecoverDataOnly, zplan) ==
              CodecStatus::Ok);
        CHECK(zplan.desc.strategy == RepairStrategy::ZeroLoss);
        CHECK(codec.prepared_repair_workspace_bytes(zplan, S) == 0u);
        CHECK(codec.execute_repair_plan(zplan, work.ptrs.data(), S, empty_ws, nullptr) == CodecStatus::Ok);

        // Self-reprepare aliasing safety: erased_mask == plan.desc.erased_mask.data(), then execute rebuilt plan!
        CHECK(codec.prepare_repair_plan(plan.desc.erased_mask.data(),
                                        DecodeMode::RecoverAllErased, plan) == CodecStatus::Ok);
        CHECK(plan.valid() && plan.desc.decode_mode == DecodeMode::RecoverAllErased);
        {
            AlignedShards rep_orig(N, S);
            rep_orig.fill_deterministic(K, 0x5E1F0001u);
            CodecWorkspace ews = make_workspace(codec, S, false, false);
            encode_shards(codec, rep_orig, ews, nullptr);
            work.copy_from(rep_orig);
            const size_t rep_ws_sz = codec.prepared_repair_workspace_bytes(plan, S);
            CodecWorkspace rep_ws;
            if (rep_ws_sz > 0u) rep_ws.ensure(rep_ws_sz, false, false);
            work.poison_masked(mask, 0x77u);
            CHECK(codec.execute_repair_plan(plan, work.ptrs.data(), S, rep_ws, nullptr) == CodecStatus::Ok);
            for (uint32_t i = 0u; i < N; ++i) {
                CHECK(std::memcmp(work.ptrs[i], rep_orig.ptrs[i], S) == 0);
            }
        }

        // WorkspaceTooSmall check on multi-thread codec (empty AND exact mt_ws_req - 64!)
        Regime2BTowerLCH32 mt_codec(make_regime2b32_config(N, K, 4u, 4096u), kt);
        PreparedRepairPlan mt_plan{};
        CHECK(mt_codec.prepare_repair_plan(mask.data(), DecodeMode::RecoverDataOnly, mt_plan) ==
              CodecStatus::Ok);
        const size_t mt_ws_req = mt_codec.prepared_repair_workspace_bytes(mt_plan, S);
        CHECK(mt_ws_req >= 64u);
        CHECK(mt_codec.execute_repair_plan(mt_plan, work.ptrs.data(), S, empty_ws, nullptr) ==
              CodecStatus::WorkspaceTooSmall);
        if (mt_ws_req > 64u) {
            CodecWorkspace short_ws;
            short_ws.ensure(mt_ws_req - 64u, false, false);
            CHECK(mt_codec.execute_repair_plan(mt_plan, work.ptrs.data(), S, short_ws, nullptr) ==
                  CodecStatus::WorkspaceTooSmall);
        }
    }

    // 2. Full e = 1..16 prepared sweep on SubfieldBarycentric + DualVandermonde + DenseLinear
    {
        // HighRate M < T -> SubfieldBarycentric (K=200, M=20, T=32) for e=1..16
        Regime2BTowerLCH32 c_sub(make_regime2b32_config(220u, 200u, 1u, 4096u), kt);
        AlignedShards orig(220u, S);
        orig.fill_deterministic(200u, 0xA16001u);
        CodecWorkspace ws = make_workspace(c_sub, S, false, false);
        encode_shards(c_sub, orig, ws, nullptr);
        AlignedShards work(220u, S);
        work.copy_from(orig);
        for (uint32_t e = 1u; e <= 16u; ++e) {
            std::vector<uint8_t> mask(220u, 0u);
            for (uint32_t i = 0u; i < e; ++i) mask[i * 12u + 1u] = 1u;
            RepairStrategy st = RepairStrategy::FallbackDecode;
            verify_decode_and_prepared(c_sub, orig, work, mask,
                                       DecodeMode::RecoverDataOnly, ws, nullptr, true, &st);
            CHECK(st == RepairStrategy::SubfieldBarycentric);
        }
    }
    {
        // HighRate M == T == 16 -> SingleXor (e=1) & DualVandermonde (e=2..16; maps desc.strategy to
        // SubfieldBarycentric when n16 > 0)
        Regime2BTowerLCH32 c_van(make_regime2b32_config(216u, 200u, 1u, 4096u), kt);
        AlignedShards orig(216u, S);
        orig.fill_deterministic(200u, 0xA16002u);
        CodecWorkspace ws = make_workspace(c_van, S, false, false);
        encode_shards(c_van, orig, ws, nullptr);
        AlignedShards work(216u, S);
        work.copy_from(orig);
        for (uint32_t e = 1u; e <= 16u; ++e) {
            std::vector<uint8_t> mask(216u, 0u);
            const uint32_t ep = (e >= 4u) ? 2u : 0u;
            for (uint32_t i = 0u; i < e - ep; ++i) mask[i * 11u + 2u] = 1u;
            for (uint32_t p = 0u; p < ep; ++p) mask[200u + p * 5u] = 1u;
            RepairStrategy st = RepairStrategy::FallbackDecode;
            verify_decode_and_prepared(c_van, orig, work, mask,
                                       DecodeMode::RecoverDataOnly, ws, nullptr, true, &st);
            if (e == 1u) CHECK(st == RepairStrategy::SingleXor);
            else CHECK(st == RepairStrategy::SubfieldBarycentric);
            verify_decode_and_prepared(c_van, orig, work, mask,
                                       DecodeMode::RecoverAllErased, ws, nullptr, true);
        }
    }

    // 3. Synchronized 8-Thread Concurrent SharedDecodePlan (7.5a) across 4 strategies (0 data races!)
    //    Pre-prepares worker inputs/workspaces and synchronizes all 8 threads on an atomic ready/go
    //    latch before every execute_repair_plan round so TSan genuinely exercises overlapping reads!
    auto run_concurrent = [&](const Regime2BTowerLCH32& c,
                              const std::vector<uint8_t>& mask,
                              DecodeMode mode,
                              RepairStrategy expected_strat) {
        SharedDecodePlan shared;
        CHECK(c.prepare_shared_decode_plan(mask.data(), mode, shared) == CodecStatus::Ok);
        CHECK(shared != nullptr && shared->valid());
        CHECK(shared->desc.strategy == expected_strat);
        const uint32_t cK = c.config().K;
        const uint32_t cN = c.config().N;
        const size_t pws_sz = c.prepared_repair_workspace_bytes(*shared, S);
        CHECK(pws_sz != kWorkspaceOverflow);

        constexpr int kWorkers = 8;
        constexpr int kRounds = 3;
        struct WorkerState {
            AlignedShards orig;
            AlignedShards work;
            CodecWorkspace pws;
            WorkerState(uint32_t n_sh, size_t s_b) : orig(n_sh, s_b), work(n_sh, s_b) {}
        };
        std::vector<std::unique_ptr<WorkerState>> states;
        states.reserve(kWorkers);
        CodecWorkspace ews = make_workspace(c, S, false, false);
        for (int t = 0; t < kWorkers; ++t) {
            auto st = std::make_unique<WorkerState>(cN, S);
            st->orig.fill_deterministic(cK, 0x75A00001u ^ (static_cast<uint32_t>(t) * 0x9E3779B9u));
            encode_shards(c, st->orig, ews, nullptr);
            st->work.copy_from(st->orig);
            if (pws_sz > 0u) st->pws.ensure(pws_sz, false, false);
            states.push_back(std::move(st));
        }

        std::atomic<int> ready_cnt{0};
        std::atomic<int> round_go{0};
        std::vector<std::thread> threads;
        threads.reserve(kWorkers);
        for (int t = 0; t < kWorkers; ++t) {
            threads.emplace_back([&, t]() {
                WorkerState& st = *states[static_cast<size_t>(t)];
                for (int rep = 0; rep < kRounds; ++rep) {
                    st.work.poison_masked(mask, static_cast<uint8_t>(0x30 + t + rep));
                    const int target_ready = (rep + 1) * kWorkers;
                    if (ready_cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == target_ready) {
                        round_go.store(rep + 1, std::memory_order_release);
                    } else {
                        while (round_go.load(std::memory_order_acquire) < rep + 1) {
                            std::this_thread::yield();
                        }
                    }
                    CHECK(c.execute_repair_plan(*shared, st.work.ptrs.data(), S, st.pws, nullptr) ==
                          CodecStatus::Ok);
                    const uint32_t lim = (mode == DecodeMode::RecoverAllErased) ? cN : cK;
                    for (uint32_t i = 0u; i < lim; ++i) {
                        CHECK(std::memcmp(st.work.ptrs[i], st.orig.ptrs[i], S) == 0);
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
    };

    {
        // SubfieldBarycentric (e = 8)
        std::vector<uint8_t> m8(N, 0u);
        for (uint32_t i = 0u; i < 8u; ++i) m8[i * 31u + 5u] = 1u;
        run_concurrent(codec, m8, DecodeMode::RecoverDataOnly, RepairStrategy::SubfieldBarycentric);
    }
    {
        // SingleXor (e = 1) & DualVandermonde (e = 6, mixed data+parity; maps desc.strategy to
        // SubfieldBarycentric when n16 > 0)
        Regime2BTowerLCH32 c_v(make_regime2b32_config(208u, 200u, 1u, 4096u), kt);
        std::vector<uint8_t> m1(208u, 0u); m1[42u] = 1u;
        run_concurrent(c_v, m1, DecodeMode::RecoverAllErased, RepairStrategy::SingleXor);
        std::vector<uint8_t> m6(208u, 0u);
        m6[0u] = m6[33u] = m6[99u] = m6[199u] = m6[201u] = m6[206u] = 1u;
        run_concurrent(c_v, m6, DecodeMode::RecoverAllErased, RepairStrategy::SubfieldBarycentric);
    }
    {
        // DenseLinear LowRate (e = 4)
        Regime2BTowerLCH32 c_lr(make_regime2b32_config(192u, 64u, 1u, 4096u), kt);
        std::vector<uint8_t> m4(192u, 0u);
        m4[0u] = m4[17u] = m4[41u] = m4[63u] = 1u;
        run_concurrent(c_lr, m4, DecodeMode::RecoverDataOnly, RepairStrategy::ScaledCauchy);
    }
}

// ============================================================================
// Suite 5: POLISH-02 CCD-Local Barrier / ButterflySingleCCD Dispatch Safety
// ============================================================================

void test_polish02_ccd_local_dispatch(const r2b32::R2B32KernelTable* kt,
                                      const HardwareTopology& eff_topo,
                                      uint32_t max_t) {
    std::printf("[5/6] POLISH-02 CCD-Local ButterflySingleCCD Dispatch Safety...\n");
    const uint32_t K = 1024u, M = 1024u, N = K + M;
    const size_t S = 128u;  // 1 chunk -> forces cooperative ButterflySingleCCD/AllCCD!

    auto run_butterfly_case = [&](uint32_t n_threads, PinnedThreadPool* pool_ptr) {
        Regime2BTowerLCH32 codec(make_regime2b32_config(N, K, n_threads, 4096u), kt);
        AlignedShards orig(N, S);
        orig.fill_deterministic(K, 0x0CCD0002u ^ n_threads);
        CodecWorkspace ws = make_workspace(codec, S, false, false);
        encode_shards(codec, orig, ws, pool_ptr);

        AlignedShards work(N, S);
        work.copy_from(orig);
        std::vector<uint8_t> mask(N, 0u);
        for (uint32_t i = 0u; i < 16u; ++i) mask[i * 63u] = 1u;
        for (uint32_t p = 0u; p < 8u; ++p) mask[K + p] = 1u;
        verify_decode_and_prepared(codec, orig, work, mask,
                                   DecodeMode::RecoverAllErased, ws, pool_ptr, false);
    };

    auto cpus = eff_topo.select_cpus(static_cast<int>(max_t), PinningPolicy::PhysicalPackedByCcd);
    if (max_t < 2u || cpus.size() < 2u) {
        std::printf("      (single CPU available; executing 1T fallback)\n");
        run_butterfly_case(1u, nullptr);
        return;
    }

    // 1. Live topology pool on S = 128
    {
        PinnedThreadPool pool(cpus, &eff_topo, false);
        run_butterfly_case(static_cast<uint32_t>(cpus.size()), &pool);
    }

    // 2. Proven non-zero CCD slot-0 test (Carbon #1883 / POLISH-02):
    //    Construct a synthetic 2-CCD HardwareTopology where slot 0 sits on hardware CCD 1
    //    (ccd_index == 1 != 0!), pin & RAII-restore caller affinity onto synthetic CCD 1,
    //    assert the exact precondition, and run ButterflySingleCCD encode + Alg-5 decode!
    if (cpus.size() >= 4u) {
        const size_t half = cpus.size() / 2u;
        const size_t total = half * 2u;

        HardwareTopology synth{};
        synth.num_logical_cpus = static_cast<int>(total);
        synth.num_physical_cores = static_cast<int>(total);
        synth.num_ccds = 2;
        synth.caches = eff_topo.caches;
        for (int ccd = 0; ccd < 2; ++ccd) {
            CcdDomain dom{};
            dom.ccd_id = ccd;
            dom.l3_bytes = 33554432u;
            for (size_t i = 0u; i < half; ++i) {
                const int cpu = cpus[static_cast<size_t>(ccd) * half + i];
                PhysicalCoreInfo core{};
                core.physical_core_id = cpu;
                core.ccd_id = ccd;
                core.primary_cpu = cpu;
                dom.physical_core_indices.push_back(static_cast<int>(synth.cores.size()));
                dom.primary_cpus.push_back(cpu);
                dom.all_cpus.push_back(cpu);
                synth.cores.push_back(core);
            }
            synth.ccds.push_back(dom);
        }

        std::vector<int> explicit_cpus;
        explicit_cpus.reserve(total);
        explicit_cpus.push_back(cpus[half]);  // synthetic CCD 1 -> slot 0!
        for (size_t i = 0u; i < half; ++i) explicit_cpus.push_back(cpus[i]);          // synthetic CCD 0
        for (size_t i = 1u; i < half; ++i) explicit_cpus.push_back(cpus[half + i]);   // rest of CCD 1

#if defined(__linux__)
        AffinityRestoreGuard pin_restore;
        CHECK(pin_current_thread_to_cpu(cpus[half]));
#endif
        PinnedThreadPool pool(explicit_cpus, &synth, /*pin_caller_thread=*/false);
        CHECK(pool.num_active_ccds() == 2u);
        CHECK(pool.ccd0_team_size() == static_cast<uint32_t>(half));
        CHECK(pool.thread_context(0u).hardware_ccd_id == 1);
        CHECK(pool.thread_context(0u).ccd_index == 1u);
        run_butterfly_case(static_cast<uint32_t>(total), &pool);
    }
}

// ============================================================================
// Suite 6: 11/11 Frozen Wire Vectors (tests/wire_vectors.json, read-only)
// ============================================================================

struct Sha256 {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint64_t total_len = 0u;
    uint8_t buf[64]{};
    size_t buf_len = 0u;

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t blk[64]) noexcept {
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
            w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24u) |
                   (static_cast<uint32_t>(blk[i * 4 + 1]) << 16u) |
                   (static_cast<uint32_t>(blk[i * 4 + 2]) << 8u) |
                   static_cast<uint32_t>(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        total_len += len;
        size_t pos = 0u;
        if (buf_len > 0u) {
            const size_t take = std::min(size_t{64u} - buf_len, len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            pos += take;
            if (buf_len == 64u) { compress(buf); buf_len = 0u; }
        }
        while (pos + 64u <= len) { compress(data + pos); pos += 64u; }
        if (pos < len) {
            buf_len = len - pos;
            std::memcpy(buf, data + pos, buf_len);
        }
    }

    std::string hex_digest() noexcept {
        const uint64_t bit_len = total_len * 8ull;
        const uint8_t pad80 = 0x80u;
        update(&pad80, 1u);
        const uint8_t zero = 0u;
        while (buf_len != 56u) update(&zero, 1u);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFu);
        update(len_be, 8u);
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
        out[i * 2u] = kHex[p[i] >> 4u];
        out[i * 2u + 1u] = kHex[p[i] & 0xFu];
    }
    return out;
}

std::string extract_json_str(const std::string& obj, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    const size_t kp = obj.find(pat);
    CHECK(kp != std::string::npos);
    const size_t colon = obj.find(':', kp + pat.size());
    CHECK(colon != std::string::npos);
    const size_t q1 = obj.find('"', colon + 1u);
    CHECK(q1 != std::string::npos);
    const size_t q2 = obj.find('"', q1 + 1u);
    CHECK(q2 != std::string::npos);
    return obj.substr(q1 + 1u, q2 - q1 - 1u);
}

uint64_t extract_json_u64(const std::string& obj, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    const size_t kp = obj.find(pat);
    CHECK(kp != std::string::npos);
    const size_t colon = obj.find(':', kp + pat.size());
    CHECK(colon != std::string::npos);
    size_t p = colon + 1u;
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
    uint64_t val = 0u;
    CHECK(p < obj.size() && obj[p] >= '0' && obj[p] <= '9');
    while (p < obj.size() && obj[p] >= '0' && obj[p] <= '9') {
        val = val * 10ull + static_cast<uint64_t>(obj[p] - '0');
        ++p;
    }
    return val;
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

std::vector<WireVector> load_wire_vectors() {
    std::vector<std::string> candidates = {"tests/wire_vectors.json", "../tests/wire_vectors.json"};
    const std::string this_file(__FILE__);
    const size_t slash = this_file.find_last_of("/\\");
    if (slash != std::string::npos) {
        candidates.push_back(this_file.substr(0u, slash + 1u) + "wire_vectors.json");
    }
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
    const size_t arr = text.find("\"vectors\"");
    CHECK(arr != std::string::npos);
    size_t pos = text.find('[', arr);
    CHECK(pos != std::string::npos);
    std::vector<WireVector> out;
    while (true) {
        const size_t ob = text.find('{', pos);
        if (ob == std::string::npos) break;
        const size_t oe = text.find('}', ob);
        CHECK(oe != std::string::npos);
        const std::string obj = text.substr(ob, oe - ob + 1u);
        WireVector v;
        v.name = extract_json_str(obj, "name");
        v.engine = extract_json_str(obj, "engine");
        v.k = static_cast<uint32_t>(extract_json_u64(obj, "k"));
        v.r = static_cast<uint32_t>(extract_json_u64(obj, "r"));
        v.shard_bytes = static_cast<size_t>(extract_json_u64(obj, "shard_bytes"));
        v.seed = static_cast<uint32_t>(extract_json_u64(obj, "seed"));
        v.parity_sha256 = extract_json_str(obj, "parity_sha256");
        v.parity_head32_hex = extract_json_str(obj, "parity_head32_hex");
        v.parity_tail32_hex = extract_json_str(obj, "parity_tail32_hex");
        out.push_back(std::move(v));
        pos = oe + 1u;
    }
    CHECK(out.size() == 11u);
    return out;
}

CheetahEngine parse_engine(const std::string& s, uint32_t k, uint32_t r) {
    if (s == "AUTO") return CHEETAH_ENGINE_AUTO;
    if (s == "DIRECT") return CHEETAH_ENGINE_DIRECT;
    if (s == "GF256_LCH") return CHEETAH_ENGINE_GF256_LCH;
    if (s == "PHILCH16") return CHEETAH_ENGINE_PHILCH16;
    if (s == "PHILCH32") return CHEETAH_ENGINE_PHILCH32;
    if (s == "TOWER_LCH_GF65536") {
        return (static_cast<uint64_t>(k) + static_cast<uint64_t>(r) > 65536ull)
                   ? CHEETAH_ENGINE_PHILCH32
                   : CHEETAH_ENGINE_PHILCH16;
    }
    std::fprintf(stderr, "UNKNOWN wire_vectors.json engine: %s\n", s.c_str());
    CHECK(false);
    return CHEETAH_ENGINE_AUTO;
}

void test_wire_vectors(const std::vector<IsaEntry>& isas) {
    std::printf("[6/7] 11/11 Frozen Wire Vectors (tests/wire_vectors.json)...\n");
    const auto vecs = load_wire_vectors();
    for (const auto& isa : isas) {
        for (const auto& v : vecs) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = parse_engine(v.engine, v.k, v.r);
            opts.cpu_isa = isa.c_isa;
            opts.num_threads = 1u;

            CheetahPlan* plan = nullptr;
            CHECK(cheetah_test_v2::plan_create_s(v.k, v.r, v.shard_bytes, &opts, &plan) == CHEETAH_SUCCESS);
            CHECK(plan != nullptr);
            CHECK(cheetah_plan_isa(plan) == isa.c_isa);

            const uint32_t N = v.k + v.r;
            AlignedShards shards(N, v.shard_bytes);
            for (uint32_t i = 0u; i < v.k; ++i) {
                for (size_t b = 0u; b < v.shard_bytes; ++b) {
                    shards.ptrs[i][b] = static_cast<uint8_t>((i * 37u + b * 13u + v.seed) & 0xFFu);
                }
            }
            std::vector<const void*> dp(v.k);
            std::vector<void*> pp(v.r);
            for (uint32_t i = 0u; i < v.k; ++i) dp[i] = shards.ptrs[i];
            for (uint32_t r = 0u; r < v.r; ++r) pp[r] = shards.ptrs[v.k + r];

            const size_t ws_bytes = cheetah_test_v2::plan_ws_bytes(plan, v.shard_bytes);
            AlignedBuffer ws;
            if (ws_bytes > 0u) ws = allocate_aligned_buffer(ws_bytes, false, false);
            CHECK(cheetah_plan_encode(plan, v.shard_bytes, dp.data(), pp.data(),
                                      ws.ptr, ws_bytes) == CHEETAH_SUCCESS);

            Sha256 sha;
            for (uint32_t r = 0u; r < v.r; ++r) sha.update(shards.ptrs[v.k + r], v.shard_bytes);
            const std::string got_sha = sha.hex_digest();
            if (got_sha != v.parity_sha256) {
                std::fprintf(stderr, "WIRE VECTOR MISMATCH: isa=%s vec=%s got=%s exp=%s head=%s exp_head=%s\n",
                             isa.name, v.name.c_str(), got_sha.c_str(), v.parity_sha256.c_str(),
                             bytes_to_hex(shards.ptrs[v.k], 32u).c_str(), v.parity_head32_hex.c_str());
            }
            CHECK(got_sha == v.parity_sha256);
            CHECK(bytes_to_hex(shards.ptrs[v.k], 32u) == v.parity_head32_hex);
            CHECK(bytes_to_hex(shards.ptrs[v.k + v.r - 1u] + (v.shard_bytes - 32u), 32u) ==
                  v.parity_tail32_hex);

            const uint32_t e = std::min<uint32_t>(std::min(v.k, v.r), (v.r >= 24u) ? 16u : v.r);
            std::vector<const void*> orig_in(v.k);
            std::vector<const void*> rec_in(v.r);
            std::vector<void*> rec_out(v.k, nullptr);
            for (uint32_t i = 0u; i < v.k; ++i) orig_in[i] = shards.ptrs[i];
            for (uint32_t r = 0u; r < v.r; ++r) rec_in[r] = shards.ptrs[v.k + r];

            AlignedShards out_bufs(e, v.shard_bytes);
            std::vector<uint32_t> erased_ids;
            std::vector<uint8_t> seen(v.k, 0u);
            for (uint32_t i = 0u; i < e; ++i) {
                uint32_t pick = (i * std::max<uint32_t>(1u, v.k / e)) % v.k;
                while (seen[pick]) pick = (pick + 1u) % v.k;
                seen[pick] = 1u;
                orig_in[pick] = nullptr;
                rec_out[pick] = out_bufs.ptrs[i];
                erased_ids.push_back(pick);
            }
            CHECK(cheetah_test_v2::plan_decode_data(plan, v.shard_bytes, orig_in.data(), rec_in.data(),
                                      rec_out.data(), ws.ptr, ws_bytes) == CHEETAH_SUCCESS);
            for (uint32_t i = 0u; i < e; ++i) {
                CHECK(std::memcmp(out_bufs.ptrs[i], shards.ptrs[erased_ids[i]], v.shard_bytes) == 0);
            }
            cheetah_plan_destroy(plan);
        }
    }
}

void test_next_wave_nw2_nw6_nw7a(const std::vector<IsaEntry>& isas,
                                 const r2b32::R2B32KernelTable* best_kt,
                                 const HardwareTopology& eff_topo,
                                 uint32_t max_t) {
    std::printf("[7/7] Next-Wave NW-2/NW-6/NW-7a Adversarial Matrix (GF32 & GF16, 1T & 8T, All ISAs)...\n");
    const bool san = under_sanitizer();

    // 1. NW-6 Cross-ISA Differential + Irregular Parity Masks + Displaced v!=0 + Burst vs Scattered
    //    on (4096, 200) (T=256) across ALL host ISAs (verifies GFNI + portable fallbacks + 64B tail!).
    {
        const uint32_t K = 4096u;
        const uint32_t M = 200u;
        const uint32_t N = K + M;
        const size_t S = 192u;  // 128B + mandatory 64B quarter-lane tail!
        AlignedShards orig(N, S);
        orig.fill_deterministic(K, 0x6E770601u);
        {
            Regime2BTowerLCH32 scalar_c(make_regime2b32_config(N, K, 1u, 4096u), isas[0].kt);
            CodecWorkspace ws = make_workspace(scalar_c, S, false, false);
            encode_shards(scalar_c, orig, ws, nullptr);
        }

        // Case A: Scattered b=64 across 16 blocks, comp_cnt=0 (q=64, v=0)
        // Case B: Scattered b=33 (non-pow2 unbalanced split!) with 57 erased parities -> v=128, comp_cnt=0 (DataOnly) / q=128, v=0, comp_cnt=57 (AllErased)
        // Case C: Scattered b=100, irregular 60 erased parities (comp_cnt > 32 -> subproduct-tree C(X)!)
        // Case D: Scattered b=200 (full T=256, comp_cnt=56 punctured [200..256))
        // Case E: Burst b=64 inside 1 block (<8 dirty subcosets -> standard Alg-5 fallback)
        std::vector<std::vector<uint8_t>> masks;
        {
            std::vector<uint8_t> m(N, 0u);
            for (uint32_t i = 0u; i < 64u; ++i) m[(i * 61u) % K] = 1u;
            masks.push_back(m);
        }
        {
            std::vector<uint8_t> m(N, 0u);
            for (uint32_t i = 0u; i < 33u; ++i) m[(i * 113u + 7u) % K] = 1u;
            // Displaced subcoset + unbalanced b=33 split (dedicated v=64, comp_cnt=17 covered in Case B2 below)
            for (uint32_t p = 0u; p < 40u; ++p) m[K + p] = 1u;
            for (uint32_t p = 0u; p < 17u; ++p) m[K + 64u + p * 3u] = 1u;
            masks.push_back(m);
        }
        {
            std::vector<uint8_t> m(N, 0u);
            for (uint32_t i = 0u; i < 100u; ++i) m[(i * 37u + 3u) % K] = 1u;
            for (uint32_t p = 0u; p < 60u; ++p) m[K + (p * 3u) % M] = 1u;
            masks.push_back(m);
        }
        {
            std::vector<uint8_t> m(N, 0u);
            for (uint32_t i = 0u; i < 200u; ++i) m[(i * 19u + 11u) % K] = 1u;
            masks.push_back(m);
        }
        {
            std::vector<uint8_t> m(N, 0u);
            for (uint32_t i = 0u; i < 64u; ++i) m[256u + i] = 1u;  // single block burst
            masks.push_back(m);
        }

        for (const auto& isa : isas) {
            Regime2BTowerLCH32 codec(make_regime2b32_config(N, K, 1u, 4096u), isa.kt);
            CodecWorkspace ws = make_workspace(codec, S, false, false);
            AlignedShards work(N, S);
            work.copy_from(orig);
            for (const auto& mask : masks) {
                // RecoverDataOnly with nullptr erased parity pointers (strictly verifies no deref!)
                std::vector<uint8_t*> ptrs(N, nullptr);
                for (uint32_t i = 0u; i < N; ++i) {
                    if (mask[i] != 0u && i >= K) {
                        ptrs[i] = nullptr;
                    } else {
                        ptrs[i] = work.ptrs[i];
                        if (mask[i] != 0u) std::memset(ptrs[i], 0xDD, S);
                    }
                }
                CHECK(codec.decode(ptrs.data(), mask.data(), S, ws, nullptr,
                                   DecodeMode::RecoverDataOnly) == CodecStatus::Ok);
                for (uint32_t i = 0u; i < K; ++i) {
                    if (mask[i] != 0u) CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], S) == 0);
                }
                // RecoverAllErased (exercises NW-6 eta_pay -> z_eval lifting + Step 3b parity recovery!)
                verify_decode_and_prepared(codec, orig, work, mask,
                                           DecodeMode::RecoverAllErased, ws, nullptr, false);
            }
        }

        // Case B2: Dedicated (4096, 128) displaced v=64, q=64, comp_cnt=17 across ALL host ISAs!
        {
            const uint32_t M128 = 128u;
            const uint32_t N128 = K + M128;
            AlignedShards o128(N128, S);
            o128.fill_deterministic(K, 0x6E770128u);
            {
                Regime2BTowerLCH32 sc128(make_regime2b32_config(N128, K, 1u, 4096u), isas[0].kt);
                CodecWorkspace ws128 = make_workspace(sc128, S, false, false);
                encode_shards(sc128, o128, ws128, nullptr);
            }
            std::vector<uint8_t> m128(N128, 0u);
            for (uint32_t i = 0u; i < 33u; ++i) m128[(i * 113u + 7u) % K] = 1u;
            for (uint32_t p = 0u; p < 40u; ++p) m128[K + p] = 1u;
            for (uint32_t p = 0u; p < 17u; ++p) m128[K + 64u + p * 3u] = 1u;  // forces q=64, v=64, comp_cnt=17!
            for (const auto& isa : isas) {
                Regime2BTowerLCH32 c128(make_regime2b32_config(N128, K, 1u, 4096u), isa.kt);
                CodecWorkspace ws128 = make_workspace(c128, S, false, false);
                AlignedShards w128(N128, S);
                w128.copy_from(o128);
                verify_decode_and_prepared(c128, o128, w128, m128, DecodeMode::RecoverDataOnly, ws128, nullptr, false);
                verify_decode_and_prepared(c128, o128, w128, m128, DecodeMode::RecoverAllErased, ws128, nullptr, false);
            }
        }

        // Custom affine shift (gamma != 0) fallback check on (4096, 200)
        {
            ScheduleConfig cfg = make_regime2b32_config(N, K, 1u, 4096u);
            cfg.basis.affine_shift = 0x13572468u;
            Regime2BTowerLCH32 codec(cfg, best_kt);
            CodecWorkspace ws = make_workspace(codec, S, false, false);
            AlignedShards g_orig(N, S);
            g_orig.fill_deterministic(K, 0x6E770699u);
            encode_shards(codec, g_orig, ws, nullptr);
            AlignedShards g_work(N, S);
            g_work.copy_from(g_orig);
            verify_decode_and_prepared(codec, g_orig, g_work, masks[2],
                                       DecodeMode::RecoverAllErased, ws, nullptr, false);
        }
    }

    // 2. Full (65537, 1000) NW-6 + NW-2 Stress on S = 4096 (san) / 8192 (!san), 1T & 8T:
    //    covers b_cnt in {16, 32, 64, 256, 512, 1000}, irregular parity loss (350 unique parities),
    //    L3-capped 8T ShardChunkParallel, and multi-column 8T ButterflyParallel NW-6 DFS!
    {
        const uint32_t K = 65537u;
        const uint32_t M = 1000u;
        const uint32_t N = K + M;
        const size_t S = san ? size_t{4096u} : size_t{8192u};
        Regime2BTowerLCH32 codec1(make_regime2b32_config(N, K, 1u, 4096u), best_kt);
        Regime2BTowerLCH32 codec_mt(make_regime2b32_config(N, K, max_t, 4096u), best_kt);
        std::unique_ptr<PinnedThreadPool> pool;
        if (max_t > 1u) {
            auto cpus = eff_topo.select_cpus(static_cast<int>(max_t), PinningPolicy::PhysicalPackedByCcd);
            if (cpus.size() > 1u) {
                pool = std::make_unique<PinnedThreadPool>(cpus, &eff_topo, false);
            }
        }
        AlignedShards orig(N, S);
        orig.fill_deterministic(K, 0x6E776537u);
        CodecWorkspace ws = make_workspace(codec_mt, S, false, false);
        encode_shards(codec_mt, orig, ws, pool.get());
        AlignedShards work(N, S);
        work.copy_from(orig);

        const uint32_t test_es[] = {16u, 32u, 64u, 256u, 512u, 1000u};
        for (uint32_t e : test_es) {
            std::vector<uint8_t> mask(N, 0u);
            for (uint32_t i = 0u; i < e; ++i) {
                const uint32_t slot = static_cast<uint32_t>((static_cast<uint64_t>(i) * K) / e);
                mask[slot] = 1u;
            }
            // Add tail shard 65536 for partial last-block coverage when e < 1000
            if (e < 1000u && mask[K - 1u] == 0u) {
                mask[0u] = 0u;
                mask[K - 1u] = 1u;
            }
            verify_decode_and_prepared(codec1, orig, work, mask,
                                       DecodeMode::RecoverDataOnly, ws, nullptr, false);
            if (pool) {
                verify_decode_and_prepared(codec_mt, orig, work, mask,
                                           DecodeMode::RecoverDataOnly, ws, pool.get(), false);
            }
        }

        // Irregular parity selection under NW-6 at e_data = 500 + 350 strictly unique parity losses
        // (gcd(17, 1000) == 1 -> exact 350 unique erased parities, comp_cnt = 374)!
        {
            std::vector<uint8_t> mask(N, 0u);
            for (uint32_t i = 0u; i < 500u; ++i) {
                mask[static_cast<uint32_t>((static_cast<uint64_t>(i) * K) / 500u)] = 1u;
            }
            uint32_t par_erased = 0u;
            for (uint32_t p = 0u; p < 350u; ++p) {
                const uint32_t idx = K + ((p * 17u) % M);
                if (mask[idx] == 0u) {
                    mask[idx] = 1u;
                    ++par_erased;
                }
            }
            CHECK(par_erased == 350u);
            verify_decode_and_prepared(codec1, orig, work, mask,
                                       DecodeMode::RecoverAllErased, ws, nullptr, false);
            if (pool) {
                verify_decode_and_prepared(codec_mt, orig, work, mask,
                                           DecodeMode::RecoverAllErased, ws, pool.get(), false);
            }
        }

        // Multi-thread ButterflyParallel (ts > 1 inside NW-6 DFS & leaf barriers + on-the-fly g<=128
        // recomputation at q=512, 1024): S=64 (tail), S=128 (1 col), and S=512 (4 concurrent 128B cols)!
        if (pool) {
            for (size_t s_bt : {size_t{64u}, size_t{128u}, size_t{512u}}) {
                AlignedShards bt_orig(N, s_bt);
                bt_orig.fill_deterministic(K, 0x6E77B700u ^ static_cast<uint32_t>(s_bt));
                CodecWorkspace bt_ws = make_workspace(codec_mt, s_bt, false, false);
                encode_shards(codec_mt, bt_orig, bt_ws, pool.get());
                AlignedShards bt_work(N, s_bt);
                bt_work.copy_from(bt_orig);
                for (uint32_t e : {64u, 512u, 1000u}) {
                    std::vector<uint8_t> m_bt(N, 0u);
                    for (uint32_t i = 0u; i < e; ++i) {
                        m_bt[static_cast<uint32_t>((static_cast<uint64_t>(i) * K) / e)] = 1u;
                    }
                    verify_decode_and_prepared(codec_mt, bt_orig, bt_work, m_bt,
                                               DecodeMode::RecoverDataOnly, bt_ws, pool.get(), false);
                }
            }
        }
    }

    // 3. NW-7a Deferred-Shear HighRate Encode Bit-Exact Differential vs Scalar (GF32 & GF16):
    //    GF32 (65537, {4, 8, 16, 32, 64}) strictly vs Scalar + full-R decode!
    {
        const uint32_t gf32_rs[] = {4u, 8u, 16u, 32u, 64u};
        for (uint32_t R : gf32_rs) {
            const size_t S = (san || R >= 32u) ? size_t{256u} : size_t{4096u};
            const uint32_t K = 65537u;
            const uint32_t N = K + R;
            Regime2BTowerLCH32 sc_codec(make_regime2b32_config(N, K, 1u, 4096u), isas[0].kt);
            Regime2BTowerLCH32 fast_codec(make_regime2b32_config(N, K, 1u, 4096u), best_kt);
            AlignedShards ref_sh(N, S);
            ref_sh.fill_deterministic(K, 0x7A320000u ^ R);
            CodecWorkspace ws = make_workspace(fast_codec, S, false, false);
            encode_shards(sc_codec, ref_sh, ws, nullptr);
            AlignedShards work(N, S);
            work.copy_from(ref_sh);
            for (uint32_t r = 0u; r < R; ++r) std::memset(work.ptrs[K + r], 0xAB, S);
            encode_shards(fast_codec, work, ws, nullptr);
            for (uint32_t r = 0u; r < R; ++r) {
                CHECK(std::memcmp(work.ptrs[K + r], ref_sh.ptrs[K + r], S) == 0);
            }
            // Verify full-R erasure decode matches original data bit-exact!
            std::vector<uint8_t> mask(N, 0u);
            for (uint32_t i = 0u; i < R; ++i) mask[(i * 997u) % K] = 1u;
            verify_decode_and_prepared(fast_codec, ref_sh, work, mask,
                                       DecodeMode::RecoverDataOnly, ws, nullptr, false);
        }
    }

    // 4. GF16 End-to-End Differential Matrix (exercises regime2b_tower_lch.cpp NW-2, NW-7a & P1-2!):
    //    - Verifies PreparedRepairPlan preserves 0 B workspace for K=10000, R=1000, e_d in {8, 16}!
    //    - Verifies (10000, {4, 8, 16, 32, 64}) encode vs SCALAR + (10000, 1000) e in {4, 5, 8, 16, 32, 64}
    //      across 1T & 8T, S in {64, 192, 4096}, displaced v!=0 RecoverAllErased (1 & 4 erased parities),
    //      and forced-ISA cross-ISA decode!
    {
        // P1-2 regression: PreparedRepairPlan MUST keep 0 B workspace on HighRate GF16 e_d in {8, 16}!
        // Guarded strictly to x86-64 hosts with GFNI (Regime2BTowerLCH is x86-64 GFNI-native).
#if CHEETAH_Q32_HAS_X86_GF16
        {
            const CheetahCpuIsa det_isa = cheetah_detected_isa();
            if (det_isa == CHEETAH_ISA_AVX2_GFNI || det_isa == CHEETAH_ISA_AVX512_GFNI) {
                const uint32_t K16 = 10000u, M16 = 1000u, N16 = K16 + M16;
                const size_t S16 = 256u;
                Regime2BTowerLCH r2b16(make_default_regime2b_config(N16, K16));
                AlignedShards orig16(N16, S16);
                orig16.fill_deterministic(K16, 0x7A160001u);
                CodecWorkspace ws16 = make_workspace(r2b16, S16, false, false);
                std::vector<const uint8_t*> d16(K16);
                for (uint32_t i = 0u; i < K16; ++i) d16[i] = orig16.ptrs[i];
                CHECK(r2b16.encode(d16.data(), orig16.ptrs.data() + K16, S16, ws16, nullptr) == CodecStatus::Ok);
                AlignedShards work16(N16, S16);
                for (uint32_t e_d : {8u, 16u}) {
                    std::vector<uint8_t> m16(N16, 0u);
                    for (uint32_t i = 0u; i < e_d; ++i) {
                        m16[static_cast<uint32_t>((static_cast<uint64_t>(i) * K16) / e_d)] = 1u;
                    }
                    PreparedRepairPlan rplan;
                    CHECK(r2b16.prepare_repair_plan(m16.data(), DecodeMode::RecoverDataOnly, rplan) == CodecStatus::Ok);
                    CHECK(r2b16.prepared_repair_workspace_bytes(rplan, 64u) == 0u);
                    CHECK(r2b16.prepared_repair_workspace_bytes(rplan, 4096u) == 0u);
                    work16.copy_from(orig16);
                    for (uint32_t i = 0u; i < N16; ++i) {
                        if (m16[i] != 0u) std::memset(work16.ptrs[i], 0xCC, S16);
                    }
                    CodecWorkspace empty_ws;
                    CHECK(r2b16.execute_repair_plan(rplan, work16.ptrs.data(), S16, empty_ws, nullptr) ==
                          CodecStatus::Ok);
                    for (uint32_t i = 0u; i < K16; ++i) {
                        if (m16[i] != 0u) CHECK(std::memcmp(work16.ptrs[i], orig16.ptrs[i], S16) == 0);
                    }
                }
            }
        }
#endif

        auto verify_gf16_capi = [&](uint32_t K, uint32_t R, size_t S, uint32_t threads,
                                    const std::vector<uint32_t>& e_list, bool check_scalar_enc,
                                    CheetahCpuIsa forced_isa = CHEETAH_ISA_AUTO) {
            const uint32_t N = K + R;
            AlignedShards orig(N, S);
            orig.fill_deterministic(K, 0x7A160000u ^ K ^ (R << 4u) ^ static_cast<uint32_t>(S));
            std::vector<const void*> dp(K);
            std::vector<void*> pp(R);
            for (uint32_t i = 0u; i < K; ++i) dp[i] = orig.ptrs[i];
            for (uint32_t r = 0u; r < R; ++r) pp[r] = orig.ptrs[K + r];

            CheetahOptions opts = cheetah_options_default();
            opts.engine = CHEETAH_ENGINE_PHILCH16;
            opts.cpu_isa = forced_isa;
            opts.num_threads = threads;
            CheetahPlan* plan = nullptr;
            const CheetahResult cr = cheetah_test_v2::plan_create_s(K, R, S, &opts, &plan);
            if (forced_isa != CHEETAH_ISA_AUTO && cr == CHEETAH_PLATFORM_UNSUPPORTED) {
                return;
            }
            CHECK(cr == CHEETAH_SUCCESS);
            if (forced_isa != CHEETAH_ISA_AUTO) {
                CHECK(cheetah_plan_isa(plan) == forced_isa);
            }
            const size_t wsb = cheetah_test_v2::plan_ws_bytes(plan, S);
            AlignedBuffer ws = allocate_aligned_buffer(std::max<size_t>(64u, wsb), false, false);
            CHECK(cheetah_plan_encode(plan, S, dp.data(), pp.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);

            if (check_scalar_enc) {
                CheetahOptions sc_opts = opts;
                sc_opts.cpu_isa = CHEETAH_ISA_SCALAR;
                sc_opts.num_threads = 1u;
                CheetahPlan* sc_plan = nullptr;
                CHECK(cheetah_test_v2::plan_create_s(K, R, S, &sc_opts, &sc_plan) == CHEETAH_SUCCESS);
                const size_t sc_wsb = cheetah_test_v2::plan_ws_bytes(sc_plan, S);
                AlignedBuffer sc_ws = allocate_aligned_buffer(std::max<size_t>(64u, sc_wsb), false, false);
                AlignedShards sc_par(R, S);
                std::vector<void*> sc_pp(R);
                for (uint32_t r = 0u; r < R; ++r) sc_pp[r] = sc_par.ptrs[r];
                CHECK(cheetah_plan_encode(sc_plan, S, dp.data(), sc_pp.data(), sc_ws.ptr, sc_wsb) ==
                      CHEETAH_SUCCESS);
                for (uint32_t r = 0u; r < R; ++r) {
                    CHECK(std::memcmp(orig.ptrs[K + r], sc_par.ptrs[r], S) == 0);
                }
                cheetah_plan_destroy(sc_plan);
            }

            for (uint32_t e : e_list) {
                std::vector<const void*> dec_orig(K), dec_par(R);
                std::vector<void*> out_orig(K, nullptr), out_par(R, nullptr);
                for (uint32_t i = 0u; i < K; ++i) dec_orig[i] = orig.ptrs[i];
                for (uint32_t r = 0u; r < R; ++r) dec_par[r] = orig.ptrs[K + r];

                AlignedShards out_d(e, S);
                std::vector<uint32_t> erased_d;
                for (uint32_t i = 0u; i < e; ++i) {
                    const uint32_t idx = static_cast<uint32_t>((static_cast<uint64_t>(i) * K) / e);
                    dec_orig[idx] = nullptr;
                    out_orig[idx] = out_d.ptrs[i];
                    erased_d.push_back(idx);
                }
                CHECK(cheetah_test_v2::plan_decode_data(plan, S, dec_orig.data(), dec_par.data(),
                                          out_orig.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);
                for (uint32_t i = 0u; i < e; ++i) {
                    CHECK(std::memcmp(out_d.ptrs[i], orig.ptrs[erased_d[i]], S) == 0);
                }

                // Displaced v != 0 RecoverAllErased hitting ifft_cropped_deferred_st (1 & 4 erased parities)!
                if ((e == 8u || e == 16u) && R >= 256u) {
                    const std::vector<std::vector<uint32_t>> par_sets = {
                        {0u},
                        {0u, 64u, 128u, 192u},
                    };
                    for (const auto& pset : par_sets) {
                        std::vector<const void*> d_par = dec_par;
                        std::vector<void*> o_par(R, nullptr);
                        AlignedShards out_p(pset.size(), S);
                        for (size_t pi = 0u; pi < pset.size(); ++pi) {
                            d_par[pset[pi]] = nullptr;
                            o_par[pset[pi]] = out_p.ptrs[pi];
                        }
                        for (uint32_t i = 0u; i < e; ++i) std::memset(out_d.ptrs[i], 0xEE, S);
                        CHECK(cheetah_test_v2::plan_decode_s(plan, S, dec_orig.data(), d_par.data(),
                                                     out_orig.data(), o_par.data(),
                                                     CHEETAH_RECOVER_ALL, ws.ptr, wsb) == CHEETAH_SUCCESS);
                        for (uint32_t i = 0u; i < e; ++i) {
                            CHECK(std::memcmp(out_d.ptrs[i], orig.ptrs[erased_d[i]], S) == 0);
                        }
                        for (size_t pi = 0u; pi < pset.size(); ++pi) {
                            CHECK(std::memcmp(out_p.ptrs[pi], orig.ptrs[K + pset[pi]], S) == 0);
                        }
                    }
                }
            }
            cheetah_plan_destroy(plan);
        };

        const size_t gf16_s = san ? size_t{192u} : size_t{4096u};
        verify_gf16_capi(10000u, 4u, 64u, 1u, {4u}, true);
        verify_gf16_capi(10000u, 8u, 64u, 1u, {4u}, true);    // P2-2: GF16 cropped q=4 decode!
        verify_gf16_capi(10000u, 8u, 192u, 1u, {4u, 8u}, true);
        verify_gf16_capi(10000u, 16u, gf16_s, 1u, {8u, 16u}, !san);
        verify_gf16_capi(10000u, 32u, 192u, 1u, {8u, 16u}, true);
        verify_gf16_capi(10000u, 64u, 192u, 1u, {16u, 32u}, true);
        verify_gf16_capi(10000u, 1000u, 64u, 1u, {4u, 8u, 16u}, false);
        verify_gf16_capi(10000u, 1000u, 192u, 1u, {4u, 5u, 8u, 16u, 32u, 64u}, false);
        verify_gf16_capi(10000u, 1000u, gf16_s, 1u, {8u, 16u, 32u, 64u}, false);
        if (max_t > 1u) {
            verify_gf16_capi(10000u, 1000u, gf16_s, max_t, {8u, 16u, 32u, 64u}, false);
        }
        // P2-3: Forced-ISA cross-ISA GF16 decode differential (with Scalar encode oracle + cheetah_plan_isa check)!
        for (CheetahCpuIsa isa : {CHEETAH_ISA_SCALAR, CHEETAH_ISA_SSSE3, CHEETAH_ISA_AVX2,
                                  CHEETAH_ISA_AVX2_GFNI, CHEETAH_ISA_AVX512, CHEETAH_ISA_AVX512_GFNI,
                                  CHEETAH_ISA_NEON, CHEETAH_ISA_NEON_SHA3, CHEETAH_ISA_SVE2}) {
            verify_gf16_capi(10000u, 1000u, 192u, 1u, {8u, 16u, 32u}, !san && (isa != CHEETAH_ISA_SCALAR), isa);
        }
        // P2-5: GF16 RecoverAllErased straddling next_pow2(e_d + e_p) == T_eff (e_p = 504 vs 505, e_d = 8)!
        {
            const uint32_t K16 = 10000u, R16 = 1000u, N16 = K16 + R16;
            const size_t S16 = san ? size_t{256u} : size_t{4096u};
            AlignedShards orig16(N16, S16);
            orig16.fill_deterministic(K16, 0x7A165045u);
            std::vector<const void*> dp16(K16);
            std::vector<void*> pp16(R16);
            for (uint32_t i = 0u; i < K16; ++i) dp16[i] = orig16.ptrs[i];
            for (uint32_t r = 0u; r < R16; ++r) pp16[r] = orig16.ptrs[K16 + r];
            CheetahOptions o16 = cheetah_options_default();
            o16.engine = CHEETAH_ENGINE_PHILCH16;
            o16.num_threads = 1u;
            CheetahPlan* p16 = nullptr;
            CHECK(cheetah_test_v2::plan_create_s(K16, R16, S16, &o16, &p16) == CHEETAH_SUCCESS);
            const size_t wsb16 = cheetah_test_v2::plan_ws_bytes(p16, S16);
            AlignedBuffer ws16 = allocate_aligned_buffer(std::max<size_t>(64u, wsb16), false, false);
            CHECK(cheetah_plan_encode(p16, S16, dp16.data(), pp16.data(), ws16.ptr, wsb16) == CHEETAH_SUCCESS);
            for (uint32_t ep : {504u, 505u}) {
                const uint32_t ed = 8u;
                std::vector<const void*> dec_o(K16), dec_p(R16);
                std::vector<void*> out_o(K16, nullptr), out_p(R16, nullptr);
                for (uint32_t i = 0u; i < K16; ++i) dec_o[i] = orig16.ptrs[i];
                for (uint32_t r = 0u; r < R16; ++r) dec_p[r] = orig16.ptrs[K16 + r];
                AlignedShards od(ed, S16), op(ep, S16);
                std::vector<uint32_t> ed_idx(ed);
                for (uint32_t i = 0u; i < ed; ++i) {
                    ed_idx[i] = static_cast<uint32_t>((static_cast<uint64_t>(i) * K16) / ed);
                    dec_o[ed_idx[i]] = nullptr;
                    out_o[ed_idx[i]] = od.ptrs[i];
                }
                for (uint32_t p = 0u; p < ep; ++p) {
                    dec_p[p] = nullptr;
                    out_p[p] = op.ptrs[p];
                }
                CHECK(cheetah_test_v2::plan_decode_s(p16, S16, dec_o.data(), dec_p.data(),
                                             out_o.data(), out_p.data(),
                                             CHEETAH_RECOVER_ALL, ws16.ptr, wsb16) == CHEETAH_SUCCESS);
                for (uint32_t i = 0u; i < ed; ++i) {
                    CHECK(std::memcmp(od.ptrs[i], orig16.ptrs[ed_idx[i]], S16) == 0);
                }
                for (uint32_t p = 0u; p < ep; ++p) {
                    CHECK(std::memcmp(op.ptrs[p], orig16.ptrs[K16 + p], S16) == 0);
                }
            }
            cheetah_plan_destroy(p16);
        }
    }
}

// ============================================================================
// 8. Track 3B NW-5 Multi-Output Toom-2.5 Hookup Matrix (All ISAs, 1T & 8T)
// ============================================================================
// Exercises EVERY Track 3B call site & cutoff across ALL host ISAs:
//   - SubfieldBarycentric (toom_sub16 + apply_gf32_matrix_tile_many + inplace)
//   - DenseLinear (affine_shift != 0 -> bary32_accum_many_lin & bary32_accum_many)
//   - DualVandermonde (M == T, both out_cnt == e & out_cnt < e extra-stack 15 KiB trampoline!)
//   - 64B tail sizes straddling 2048B / 16384B cutoffs (S in {64, 192, 1088, 2112, 4160, 16448, 20480})
//   - Custom non-default (alpha, beta) tower fallback safety & c_t != 1 accum_prepared_q_scaled
//   - Verifies 0 B 1T PreparedRepairPlan workspace across every shape & strategy!
void test_track3b_toom25_hookup(const std::vector<IsaEntry>& isas,
                                const HardwareTopology& eff_topo,
                                uint32_t max_t) {
    std::printf("[8/8] Track 3B NW-5 Toom-2.5 Multi-Output Hookup Matrix (1T & %uT, All ISAs)...\n",
                max_t);
    const bool san = under_sanitizer();
    std::unique_ptr<PinnedThreadPool> pool;
    if (max_t > 1u) {
        auto cpus = eff_topo.select_cpus(static_cast<int>(max_t), PinningPolicy::PhysicalPackedByCcd);
        if (cpus.size() > 1u) {
            pool = std::make_unique<PinnedThreadPool>(cpus, &eff_topo, false);
        }
    }

    auto make_cfg = [](uint32_t K, uint32_t M, uint32_t threads,
                       uint32_t affine_shift, uint8_t alpha, uint16_t beta,
                       bool scale_basis) {
        ScheduleConfig sc = make_regime2b32_config(K + M, K, threads, 4096u);
        sc.basis.affine_shift = affine_shift;
        sc.basis.tower_alpha = alpha;
        sc.basis.deg4_extension_poly = beta;
        if (affine_shift != 0u || alpha != kDefaultTowerAlpha ||
            beta != kDefaultTower32Beta || scale_basis) {
            sc.basis.is_standard_cantor = false;
        }
        if (scale_basis) {
            // Non-unit F2-linear scaling of basis vectors -> exercises c[t_dim] != 1 (accum_prepared_q_scaled)!
            for (uint32_t i = 0u; i < 24u; ++i) {
                sc.basis.basis_vectors[i] = tower32_mul(sc.basis.basis_vectors[i], 0x00000003u, alpha, beta);
            }
        }
        return sc;
    };

    // Helper: run PreparedRepairPlan across EVERY host ISA vs Scalar-encoded ground truth.
    auto check_all_isas_prepared = [&](uint32_t K, uint32_t M, size_t S,
                                       uint32_t affine_shift, uint8_t alpha, uint16_t beta,
                                       bool scale_basis,
                                       const std::vector<uint32_t>& e_list,
                                       DecodeMode mode,
                                       bool include_par_erasure,
                                       bool run_mt) {
        const uint32_t N = K + M;
        const ScheduleConfig sc_ref = make_cfg(K, M, 1u, affine_shift, alpha, beta, scale_basis);
        Regime2BTowerLCH32 ref_codec(sc_ref, isas[0].kt);
        AlignedShards orig(N, S);
        orig.fill_deterministic(K, 0x3B000000u ^ K ^ (M << 5u) ^ static_cast<uint32_t>(S) ^
                                       (static_cast<uint32_t>(alpha) << 12u) ^ beta);
        CodecWorkspace ref_ws = make_workspace(ref_codec, S, false, false);
        encode_shards(ref_codec, orig, ref_ws, nullptr);

        AlignedShards work(N, S);
        work.copy_from(orig);
        for (const auto& isa : isas) {
            const ScheduleConfig sc1 = make_cfg(K, M, 1u, affine_shift, alpha, beta, scale_basis);
            Regime2BTowerLCH32 codec1(sc1, isa.kt);
            CodecWorkspace ws1 = make_workspace(codec1, S, false, false);
            for (uint32_t e : e_list) {
                std::vector<uint8_t> mask(N, 0u);
                if (include_par_erasure && e >= 2u) {
                    const uint32_t ep = (e >= 5u) ? (e - 1u) : 1u;  // Tests extreme out_cnt == 1, e == 16!
                    const uint32_t ed = e - ep;
                    for (uint32_t i = 0u; i < ed; ++i) {
                        mask[static_cast<uint32_t>((static_cast<uint64_t>(i) * K) / ed)] = 1u;
                    }
                    for (uint32_t j = 0u; j < ep; ++j) {
                        mask[K + ((j * 3u) % M)] = 1u;
                    }
                } else {
                    for (uint32_t i = 0u; i < e; ++i) {
                        mask[static_cast<uint32_t>((static_cast<uint64_t>(i) * K) / e)] = 1u;
                    }
                }

                // 1T PreparedRepairPlan: strictly 0 B workspace + bit-exact recovery!
                PreparedRepairPlan plan1{};
                CHECK(codec1.prepare_repair_plan(mask.data(), mode, plan1) == CodecStatus::Ok);
                CHECK(plan1.valid());
                CHECK(codec1.prepared_repair_workspace_bytes(plan1, S) == 0u);
                for (uint32_t i = 0u; i < N; ++i) {
                    if (mask[i] != 0u) std::memset(work.ptrs[i], 0xD5, S);
                }
                CodecWorkspace empty_ws;
                CHECK(codec1.execute_repair_plan(plan1, work.ptrs.data(), S, empty_ws, nullptr) ==
                      CodecStatus::Ok);
                const uint32_t check_lim = (mode == DecodeMode::RecoverAllErased) ? N : K;
                for (uint32_t i = 0u; i < check_lim; ++i) {
                    if (mask[i] != 0u) CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], S) == 0);
                }
                // Restore erased parity slots if RecoverDataOnly poisoned them so next iteration sees clean orig.
                for (uint32_t i = 0u; i < N; ++i) {
                    if (mask[i] != 0u) std::memcpy(work.ptrs[i], orig.ptrs[i], S);
                }

                // Multi-thread PreparedRepairPlan (exercises staged use_stag + apply_gf32_matrix_tile_many!)
                if (run_mt && pool) {
                    const ScheduleConfig sc_mt = make_cfg(K, M, max_t, affine_shift, alpha, beta, scale_basis);
                    Regime2BTowerLCH32 codec_mt(sc_mt, isa.kt);
                    PreparedRepairPlan plan_mt{};
                    CHECK(codec_mt.prepare_repair_plan(mask.data(), mode, plan_mt) == CodecStatus::Ok);
                    const size_t pws_b = codec_mt.prepared_repair_workspace_bytes(plan_mt, S);
                    CHECK(pws_b != kWorkspaceOverflow);
                    CodecWorkspace pws;
                    if (pws_b > 0u) pws.ensure(pws_b, false, false);
                    for (uint32_t i = 0u; i < N; ++i) {
                        if (mask[i] != 0u) std::memset(work.ptrs[i], 0xE7, S);
                    }
                    CHECK(codec_mt.execute_repair_plan(plan_mt, work.ptrs.data(), S, pws, pool.get()) ==
                          CodecStatus::Ok);
                    for (uint32_t i = 0u; i < check_lim; ++i) {
                        if (mask[i] != 0u) CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], S) == 0);
                    }
                    for (uint32_t i = 0u; i < N; ++i) {
                        if (mask[i] != 0u) std::memcpy(work.ptrs[i], orig.ptrs[i], S);
                    }
                }
            }
        }
    };

    // 1. SubfieldBarycentric across ALL host ISAs + cutoffs/64B tails:
    //    - S=64, 192 (64B tail), 2112 (apply_gf32_matrix_tile >=2048 + tail),
    //      4160 (>4K + tail), 16448 (>16384 sub-strip + 64B tail!), 20480 (multi-strip 16K+4K).
    {
        const std::vector<size_t> sizes = san
            ? std::vector<size_t>{64u, 192u, 2112u, 16448u}
            : std::vector<size_t>{64u, 192u, 2112u, 4160u, 16448u, 20480u};
        const std::vector<uint32_t> es = san
            ? std::vector<uint32_t>{4u, 5u, 8u, 9u, 16u}
            : std::vector<uint32_t>{4u, 5u, 7u, 8u, 9u, 12u, 16u};
        for (size_t S : sizes) {
            check_all_isas_prepared(160u, 24u, S, 0u, kDefaultTowerAlpha, kDefaultTower32Beta,
                                    false, es, DecodeMode::RecoverDataOnly, false, S >= 2112u);
        }
        // c_t != 1 path (accum_prepared_q_scaled) across all ISAs!
        check_all_isas_prepared(160u, 24u, 2112u, 0u, kDefaultTowerAlpha, kDefaultTower32Beta,
                                true, {5u, 8u, 16u}, DecodeMode::RecoverDataOnly, false, false);
    }

    // 2. DenseLinear (affine_shift != 0 -> hi32 bary32_accum_many_lin & bary32_accum_many!)
    //    K=160 (> 2*48 and > 2*64 batches!), S straddling 16384B GFNI cutoff & sub-strip 64B tail!
    {
        const std::vector<size_t> sizes = san
            ? std::vector<size_t>{64u, 192u, 4160u, 16448u}
            : std::vector<size_t>{64u, 192u, 4160u, 16448u, 32768u};
        const std::vector<uint32_t> es = san
            ? std::vector<uint32_t>{4u, 5u, 8u, 9u, 16u}
            : std::vector<uint32_t>{4u, 5u, 7u, 8u, 9u, 12u, 16u};
        for (size_t S : sizes) {
            check_all_isas_prepared(160u, 24u, S, 0x13572468u, kDefaultTowerAlpha, kDefaultTower32Beta,
                                    false, es, DecodeMode::RecoverDataOnly, false, S >= 4160u);
        }
    }

    // 3. DualVandermonde (M == T == 32): BOTH RecoverAllErased (out_cnt == e) AND RecoverDataOnly
    //    with parity losses (out_cnt < e -> exercises run_prepared_slice_with_extra 15 KiB trampoline
    //    with tile_bytes = 1024, including e = 16 / out_cnt = 1 & 64B tail S = 1088)!
    {
        for (size_t S : {size_t{192u}, size_t{1088u}, size_t{4160u}}) {
            check_all_isas_prepared(160u, 32u, S, 0u, kDefaultTowerAlpha, kDefaultTower32Beta,
                                    false, {5u, 8u, 9u, 16u}, DecodeMode::RecoverAllErased, true, S >= 1088u);
            check_all_isas_prepared(160u, 32u, S, 0u, kDefaultTowerAlpha, kDefaultTower32Beta,
                                    false, {5u, 8u, 9u, 16u}, DecodeMode::RecoverDataOnly, true, S >= 1088u);
        }
        // High-point hi32 DualVandermonde (affine_shift != 0 forces ALL survivors into hi32!)
        check_all_isas_prepared(160u, 32u, 16448u, 0x24681357u, kDefaultTowerAlpha, kDefaultTower32Beta,
                                false, {5u, 6u, 9u, 16u}, DecodeMode::RecoverAllErased, true, true);
    }

    // 4. Non-default (alpha, beta) custom towers: verify automatic fallback safety across ALL ISAs
    //    (must NOT mis-trigger default-tower Toom-2.5 on alpha!=0x20 or beta!=0x2000)!
    {
        struct TowerPair { uint8_t alpha; uint16_t beta; };
        const TowerPair custom_towers[] = {
            {0x22u, 0x2001u},
            {kDefaultTowerAlpha, 0x2001u},
            {0x22u, kDefaultTower32Beta},
        };
        for (const auto& tp : custom_towers) {
            check_all_isas_prepared(96u, 24u, 16448u, 0u, tp.alpha, tp.beta,
                                    false, {5u, 8u, 16u}, DecodeMode::RecoverDataOnly, false, false);
            check_all_isas_prepared(96u, 24u, 16448u, 0x13572468u, tp.alpha, tp.beta,
                                    false, {5u, 8u, 16u}, DecodeMode::RecoverDataOnly, false, false);
            check_all_isas_prepared(96u, 32u, 1088u, 0u, tp.alpha, tp.beta,
                                    false, {8u, 16u}, DecodeMode::RecoverDataOnly, true, false);
        }
    }

    // 5. Large (65537, 1000) mixed sub16 + hi32 PreparedRepairPlan (best ISA + portable AVX512/AVX2)!
    if (!san) {
        const uint32_t K = 65537u, M = 1000u, N = K + M;
        const size_t S = 4160u;  // 4K + 64B tail!
        Regime2BTowerLCH32 enc_codec(make_regime2b32_config(N, K, max_t, 4096u), isas.back().kt);
        AlignedShards orig(N, S);
        orig.fill_deterministic(K, 0x3B655370u);
        CodecWorkspace ws = make_workspace(enc_codec, S, false, false);
        encode_shards(enc_codec, orig, ws, pool.get());
        AlignedShards work(N, S);
        work.copy_from(orig);
        for (const auto& isa : isas) {
            if (isa.kt->bary32_accum_many == nullptr) continue;
            Regime2BTowerLCH32 c1(make_regime2b32_config(N, K, 1u, 4096u), isa.kt);
            for (uint32_t e : {5u, 8u, 16u}) {
                std::vector<uint8_t> mask(N, 0u);
                for (uint32_t i = 0u; i < e; ++i) {
                    mask[static_cast<uint32_t>((static_cast<uint64_t>(i) * K) / e)] = 1u;
                }
                PreparedRepairPlan plan{};
                CHECK(c1.prepare_repair_plan(mask.data(), DecodeMode::RecoverDataOnly, plan) == CodecStatus::Ok);
                CHECK(c1.prepared_repair_workspace_bytes(plan, S) == 0u);
                for (uint32_t i = 0u; i < N; ++i) {
                    if (mask[i] != 0u) std::memset(work.ptrs[i], 0xF1, S);
                }
                CodecWorkspace empty_ws;
                CHECK(c1.execute_repair_plan(plan, work.ptrs.data(), S, empty_ws, nullptr) == CodecStatus::Ok);
                for (uint32_t i = 0u; i < K; ++i) {
                    if (mask[i] != 0u) CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], S) == 0);
                }
                for (uint32_t i = 0u; i < N; ++i) {
                    if (mask[i] != 0u) std::memcpy(work.ptrs[i], orig.ptrs[i], S);
                }
            }
        }
    }
}

// ============================================================================
// Suite 9: Wave-1 Permanent Witnesses (C-3a, C-3b, C-3c)
// ============================================================================

void test_wave1_c3a_c3b_c3c(const std::vector<IsaEntry>& isas,
                            const r2b32::R2B32KernelTable* best_kt,
                            const HardwareTopology& eff_topo,
                            uint32_t max_t) {
    std::printf("[9/9] Wave-1 Witnesses: C-3a AVX512 SecISA, C-3b Private Reduce, C-3c DS/MT NW-7a/q<=128...\n");
    const bool san = under_sanitizer();
    std::vector<int> base_cpus = eff_topo.select_cpus(
        std::max<int>(1, static_cast<int>(max_t)), PinningPolicy::PhysicalPackedByCcd);
    if (base_cpus.empty()) base_cpus.push_back(0);
    std::unique_ptr<PinnedThreadPool> pool;
    if (base_cpus.size() > 1u) {
        pool = std::make_unique<PinnedThreadPool>(base_cpus, &eff_topo, false);
    }

    // ------------------------------------------------------------------------
    // 1. C-3a: Plain AVX-512 selected_sec_isa_name() == "AVX512" + live verify_fused
    // ------------------------------------------------------------------------
    {
        const uint32_t K = 256u, M = 16u, N = K + M;
        for (const auto& isa : isas) {
            Regime2BTowerLCH32 c(make_regime2b32_config(N, K, 1u, 4096u), isa.kt);
            const char* sec_name = c.selected_sec_isa_name();
            CHECK(sec_name != nullptr && sec_name[0] != '\0');
            if (std::strcmp(isa.name, "SCALAR") == 0) CHECK(std::strcmp(sec_name, "Scalar") == 0);
            if (std::strcmp(isa.name, "SSSE3") == 0) CHECK(std::strcmp(sec_name, "SSSE3") == 0);
            if (std::strcmp(isa.name, "AVX2") == 0) CHECK(std::strcmp(sec_name, "AVX2") == 0);
            if (std::strcmp(isa.name, "AVX2_GFNI") == 0) CHECK(std::strcmp(sec_name, "AVX2+GFNI") == 0);
            if (std::strcmp(isa.name, "AVX512") == 0) CHECK(std::strcmp(sec_name, "AVX512") == 0);
            if (std::strcmp(isa.name, "AVX512_GFNI") == 0) CHECK(std::strcmp(sec_name, "AVX512_GFNI") == 0);
            if (std::strcmp(isa.name, "NEON") == 0) CHECK(std::strcmp(sec_name, "NEON") == 0);
            if (std::strcmp(isa.name, "NEON_SHA3") == 0) CHECK(std::strcmp(sec_name, "NEON_SHA3") == 0);
            if (std::strcmp(isa.name, "SVE2") == 0) CHECK(std::strcmp(sec_name, "SVE2") == 0);
        }
#if defined(CHEETAH_HAS_AVX512_PORTABLE) && defined(CHEETAH_HAS_X86_SIMD) && \
    (defined(__x86_64__) || defined(_M_X64))
        const CheetahCpuIsa det = cheetah_detected_isa();
        if (det == CHEETAH_ISA_AVX512 || det == CHEETAH_ISA_AVX512_GFNI) {
            Regime2BTowerLCH32 avx512_codec(
                make_regime2b32_config(N, K, 1u, 4096u), portable::get_portable_kernels_avx512().r2b32);
            CHECK(std::strcmp(avx512_codec.selected_sec_isa_name(), "AVX512") == 0);

            Regime2BTowerLCH32 ref_codec(
                make_regime2b32_config(N, K, 1u, 4096u), portable::get_portable_kernels_scalar().r2b32);
            for (size_t S : {size_t{192u}, size_t{4096u}}) {
                AlignedShards orig(N, S), ref(N, S);
                orig.fill_deterministic(K, 0xC3A05120u ^ static_cast<uint32_t>(S));
                ref.copy_from(orig);
                CodecWorkspace ws = make_workspace(avx512_codec, S, false, false);
                CodecWorkspace rws = make_workspace(ref_codec, S, false, false);
                encode_shards(avx512_codec, orig, ws, nullptr);
                encode_shards(ref_codec, ref, rws, nullptr);
                for (uint32_t r = 0u; r < M; ++r) {
                    CHECK(std::memcmp(orig.ptrs[K + r], ref.ptrs[K + r], S) == 0);
                }

                std::vector<const void*> dptrs(K), rptrs(M);
                for (uint32_t j = 0u; j < K; ++j) dptrs[j] = orig.ptrs[j];
                for (uint32_t r = 0u; r < M; ++r) rptrs[r] = orig.ptrs[K + r];

                CodecWorkspace vws;
                vws.ensure(avx512_codec.verify_workspace_bytes(S), false, false);
                bool match = false;
                CHECK(avx512_codec.verify_fused(dptrs.data(), rptrs.data(), S, vws, match, nullptr) ==
                      CodecStatus::Ok);
                CHECK(match);

                // Single-bit parity corruption in last byte (incl. 64B quarter-lane tail at S=192)
                orig.ptrs[K + M - 1u][S - 1u] ^= 0x01u;
                match = true;
                CHECK(avx512_codec.verify_fused(dptrs.data(), rptrs.data(), S, vws, match, nullptr) ==
                      CodecStatus::Ok);
                CHECK(!match);
                orig.ptrs[K + M - 1u][S - 1u] ^= 0x01u;

                // Single-bit data corruption
                orig.ptrs[0][0] ^= 0x80u;
                match = true;
                CHECK(avx512_codec.verify_fused(dptrs.data(), rptrs.data(), S, vws, match, nullptr) ==
                      CodecStatus::Ok);
                CHECK(!match);
                orig.ptrs[0][0] ^= 0x80u;

                match = false;
                CHECK(avx512_codec.verify_fused(dptrs.data(), rptrs.data(), S, vws, match, nullptr) ==
                      CodecStatus::Ok);
                CHECK(match);
            }
        }
#endif
    }

    // ------------------------------------------------------------------------
    // 2. C-3b: Private transform-buffer reductions (K=4096, M=64, S in {64, 128})
    //    across W in {2, 3, 5, 8, 16}, partial-block K=4095 fallback, and negative guards
    // ------------------------------------------------------------------------
    {
        const uint32_t K = 4096u, M = 64u, N = K + M;
        const size_t kDriverBScratch = 262144u;  // 16384B prefix + 15 * 16384B pairs (16 workers)
        AlignedBuffer scratch = allocate_aligned_buffer(kDriverBScratch + 64u, false, false);

        Regime2BTowerLCH32 ref_codec(make_regime2b32_config(N, K, 1u, 4096u), isas[0].kt);
        Regime2BTowerLCH32 best_codec(make_regime2b32_config(N, K, 16u, 4096u), best_kt);

        for (size_t S : {size_t{64u}, size_t{128u}}) {
            AlignedShards orig(N, S), got(N, S);
            orig.fill_deterministic(K, 0xC3B04096u ^ static_cast<uint32_t>(S));
            got.copy_from(orig);

            CodecWorkspace rws = make_workspace(ref_codec, S, false, false);
            encode_shards(ref_codec, orig, rws, nullptr);

            std::vector<const uint8_t*> dptrs(K);
            std::vector<uint8_t*> pptrs(M);
            for (uint32_t j = 0u; j < K; ++j) dptrs[j] = got.ptrs[j];
            for (uint32_t r = 0u; r < M; ++r) pptrs[r] = got.ptrs[K + r];

            CodecWorkspace ws = make_workspace(best_codec, S, false, false);

            // Test both power-of-2 AND non-power-of-2 worker counts up to W=16,
            // alternating 0 mod 128 and 64 mod 128 scratch alignment (Apple 128B SpinBarrier check)!
            const std::vector<uint32_t> worker_counts =
                san ? std::vector<uint32_t>{2u, 3u, 5u, 8u} : std::vector<uint32_t>{2u, 3u, 5u, 8u, 16u};
            for (uint32_t W : worker_counts) {
                std::vector<int> w_cpus(W);
                for (uint32_t i = 0u; i < W; ++i) {
                    w_cpus[i] = base_cpus[i % base_cpus.size()];
                }
                PinnedThreadPool w_pool(w_cpus, &eff_topo, false);
                for (uint32_t r = 0u; r < M; ++r) std::memset(pptrs[r], 0xA5, S);
                uint8_t* scratch_ptr = static_cast<uint8_t*>(scratch.ptr) + ((W & 1u) != 0u ? size_t{64u} : size_t{0u});
                CHECK(best_codec.encode_private_reduce_with_scratch(
                          dptrs.data(), pptrs.data(), S, ws,
                          scratch_ptr, kDriverBScratch, &w_pool) == CodecStatus::Ok);
                for (uint32_t r = 0u; r < M; ++r) {
                    CHECK(std::memcmp(pptrs[r], orig.ptrs[K + r], S) == 0);
                }
            }

            // Also verify normal encode() + decode() (exercising from_decode=true!) at S=64 & S=128
            if (pool) {
                for (uint32_t r = 0u; r < M; ++r) std::memset(pptrs[r], 0x5A, S);
                CHECK(best_codec.encode(dptrs.data(), pptrs.data(), S, ws, pool.get()) == CodecStatus::Ok);
                for (uint32_t r = 0u; r < M; ++r) {
                    CHECK(std::memcmp(pptrs[r], orig.ptrs[K + r], S) == 0);
                }
                std::vector<uint8_t> mask(N, 0u);
                for (uint32_t i = 0u; i < 18u; ++i) mask[i * 211u] = 1u;
                mask[K + 0u] = mask[K + 17u] = mask[K + 63u] = 1u;
                verify_decode_and_prepared(best_codec, orig, got, mask,
                                           DecodeMode::RecoverAllErased, ws, pool.get(), false);
            }

            // Negative contract validation on encode_private_reduce_with_scratch
            if (pool) {
                CHECK(best_codec.encode_private_reduce_with_scratch(
                          dptrs.data(), pptrs.data(), S, ws,
                          nullptr, kDriverBScratch, pool.get()) == CodecStatus::InvalidArguments);
                CHECK(best_codec.encode_private_reduce_with_scratch(
                          dptrs.data(), pptrs.data(), S, ws,
                          scratch.ptr + 1u, kDriverBScratch - 1u, pool.get()) == CodecStatus::UnalignedBuffer);
                CHECK(best_codec.encode_private_reduce_with_scratch(
                          dptrs.data(), pptrs.data(), S, ws,
                          scratch.ptr, 16384u, pool.get()) == CodecStatus::WorkspaceTooSmall);
                CHECK(best_codec.encode_private_reduce_with_scratch(
                          dptrs.data(), pptrs.data(), S, ws,
                          ws.data(), std::min(kDriverBScratch, ws.capacity_bytes()), pool.get()) ==
                      CodecStatus::InvalidArguments);
                CHECK(best_codec.encode_private_reduce_with_scratch(
                          dptrs.data(), pptrs.data(), S, ws,
                          pptrs[0], kDriverBScratch, pool.get()) == CodecStatus::InvalidArguments);
                CHECK(best_codec.encode_private_reduce_with_scratch(
                          dptrs.data(), pptrs.data(), S, ws,
                          got.ptrs[0], kDriverBScratch, pool.get()) == CodecStatus::InvalidArguments);

                // Pointer-array overlap with private_scratch (data_shards & parity_shards arrays)
                {
                    const size_t d_arr_sz = std::max<size_t>(kDriverBScratch, static_cast<size_t>(K) * sizeof(void*));
                    AlignedBuffer d_arr_buf = allocate_aligned_buffer(d_arr_sz, false, false);
                    auto** d_arr_ptrs = reinterpret_cast<const uint8_t**>(d_arr_buf.ptr);
                    for (uint32_t j = 0u; j < K; ++j) d_arr_ptrs[j] = got.ptrs[j];
                    CHECK(best_codec.encode_private_reduce_with_scratch(
                              d_arr_ptrs, pptrs.data(), S, ws,
                              d_arr_buf.ptr, kDriverBScratch, pool.get()) == CodecStatus::InvalidArguments);

                    AlignedBuffer p_arr_buf = allocate_aligned_buffer(kDriverBScratch, false, false);
                    auto** p_arr_ptrs = reinterpret_cast<uint8_t**>(p_arr_buf.ptr);
                    for (uint32_t r = 0u; r < M; ++r) p_arr_ptrs[r] = pptrs[r];
                    CHECK(best_codec.encode_private_reduce_with_scratch(
                              dptrs.data(), p_arr_ptrs, S, ws,
                              p_arr_buf.ptr, kDriverBScratch, pool.get()) == CodecStatus::InvalidArguments);
                }

                // Pairwise parity overlap (exact duplicate AND 64B partial overlap at S=128)
                // -> InvalidArguments with 0 bytes mutated across ALL M parity buffers!
                {
                    std::vector<uint8_t*> dup_pptrs = pptrs;
                    dup_pptrs[1] = dup_pptrs[0];
                    std::vector<uint8_t> snap(S, uint8_t{0x7Eu});
                    for (uint32_t r = 0u; r < M; ++r) std::memcpy(pptrs[r], snap.data(), S);
                    CHECK(best_codec.encode_private_reduce_with_scratch(
                              dptrs.data(), dup_pptrs.data(), S, ws,
                              scratch.ptr, kDriverBScratch, pool.get()) == CodecStatus::InvalidArguments);
                    for (uint32_t r = 0u; r < M; ++r) {
                        CHECK(std::memcmp(pptrs[r], snap.data(), S) == 0);
                    }
                    if (S == size_t{128u}) {
                        dup_pptrs[1] = dup_pptrs[0] + size_t{64u};
                        CHECK(best_codec.encode_private_reduce_with_scratch(
                                  dptrs.data(), dup_pptrs.data(), S, ws,
                                  scratch.ptr, kDriverBScratch, pool.get()) == CodecStatus::InvalidArguments);
                        for (uint32_t r = 0u; r < M; ++r) {
                            CHECK(std::memcmp(pptrs[r], snap.data(), S) == 0);
                        }
                    }
                }
            }
        }
        // S=256 (stride != 128) rejected with UnsupportedConfig
        if (pool) {
            AlignedShards s256(N, 256u);
            s256.fill_deterministic(K, 0xC3B00256u);
            std::vector<const uint8_t*> dptrs(K);
            std::vector<uint8_t*> pptrs(M);
            for (uint32_t j = 0u; j < K; ++j) dptrs[j] = s256.ptrs[j];
            for (uint32_t r = 0u; r < M; ++r) pptrs[r] = s256.ptrs[K + r];
            CodecWorkspace ws256 = make_workspace(best_codec, 256u, false, false);
            CHECK(best_codec.encode_private_reduce_with_scratch(
                      dptrs.data(), pptrs.data(), 256u, ws256,
                      scratch.ptr, kDriverBScratch, pool.get()) == CodecStatus::UnsupportedConfig);
        }

        // Partial final block (K = 4095, M = 64 -> bulk_k % T != 0): must reject C-3b and
        // cleanly fall back to baseline MT encode + decode!
        {
            const uint32_t Kp = 4095u, Mp = 64u, Np = Kp + Mp;
            Regime2BTowerLCH32 ref_p(make_regime2b32_config(Np, Kp, 1u, 4096u), isas[0].kt);
            Regime2BTowerLCH32 mt_p(make_regime2b32_config(Np, Kp, max_t, 4096u), best_kt);
            for (size_t S : {size_t{64u}, size_t{128u}}) {
                AlignedShards orig(Np, S), got(Np, S);
                orig.fill_deterministic(Kp, 0xC3B04095u ^ static_cast<uint32_t>(S));
                got.copy_from(orig);
                CodecWorkspace rws = make_workspace(ref_p, S, false, false);
                CodecWorkspace mws = make_workspace(mt_p, S, false, false);
                encode_shards(ref_p, orig, rws, nullptr);

                std::vector<const uint8_t*> dptrs(Kp);
                std::vector<uint8_t*> pptrs(Mp);
                for (uint32_t j = 0u; j < Kp; ++j) dptrs[j] = got.ptrs[j];
                for (uint32_t r = 0u; r < Mp; ++r) pptrs[r] = got.ptrs[Kp + r];
                if (pool) {
                    CHECK(mt_p.encode_private_reduce_with_scratch(
                              dptrs.data(), pptrs.data(), S, mws,
                              scratch.ptr, kDriverBScratch, pool.get()) == CodecStatus::UnsupportedConfig);
                }
                CHECK(mt_p.encode(dptrs.data(), pptrs.data(), S, mws, pool.get()) == CodecStatus::Ok);
                for (uint32_t r = 0u; r < Mp; ++r) {
                    CHECK(std::memcmp(pptrs[r], orig.ptrs[Kp + r], S) == 0);
                }
                std::vector<uint8_t> mask(Np, 0u);
                mask[0u] = mask[1024u] = mask[Kp - 1u] = mask[Kp + 5u] = 1u;
                verify_decode_and_prepared(mt_p, orig, got, mask,
                                           DecodeMode::RecoverAllErased, mws, pool.get(), false);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3. C-3c: active_ds_ops() 5-callback contract, guarded MT NW-7a (incl. S=1,472 B tail),
    //    and bounded q <= 128 deferred shear across ALL live ISAs (GF32 + GF16)
    // ------------------------------------------------------------------------
    {
        for (const auto& isa : isas) {
            if (std::strcmp(isa.name, "SCALAR") == 0) {
                CHECK(isa.kt->loc_ops == nullptr);
                CHECK(isa.kt->deferred_shear_ops == nullptr);
            } else if (std::strcmp(isa.name, "SSSE3") == 0 ||
                       std::strcmp(isa.name, "AVX2") == 0 ||
                       std::strcmp(isa.name, "AVX512") == 0 ||
                       std::strcmp(isa.name, "NEON") == 0 || std::strcmp(isa.name, "NEON_SHA3") == 0 || std::strcmp(isa.name, "SVE2") == 0) {
                CHECK(isa.kt->loc_ops == nullptr);
                CHECK(isa.kt->deferred_shear_ops != nullptr);
                CHECK(isa.kt->deferred_shear_ops->tower32_r2_rows_lin != nullptr);
                CHECK(isa.kt->deferred_shear_ops->tower32_leaf_lin != nullptr);
                CHECK(isa.kt->deferred_shear_ops->tower32_st0_fwd_to_ptrs != nullptr);
                CHECK(isa.kt->deferred_shear_ops->sub_r8_rows != nullptr);
                CHECK(isa.kt->deferred_shear_ops->tower32_st0_inv_from_ptrs != nullptr);
            } else {
                CHECK(isa.kt->loc_ops != nullptr);
                CHECK(isa.kt->loc_ops->tower32_r2_rows_lin != nullptr);
                CHECK(isa.kt->loc_ops->tower32_leaf_lin != nullptr);
                CHECK(isa.kt->loc_ops->tower32_st0_fwd_to_ptrs != nullptr);
                CHECK(isa.kt->loc_ops->sub_r8_rows != nullptr);
                CHECK(isa.kt->loc_ops->tower32_st0_inv_from_ptrs != nullptr);
            }
        }

        // Cross-ISA GF32 MT NW-7a + S = 1,472 B (1,408 B MT NW-7a + 64 B tail) + q = 128 deferred shear!
        // Includes T = 256 (MT ShardChunk, >= 8 chunks) & T = 1024 (1T SingleThread & MT Butterfly/Hybrid,
        // q = 128 < T >> 2 = 256) cropped deferred-shear decode for BOTH v = 128 and v = 0!
        struct C3cCase { uint32_t K; uint32_t M; size_t S; uint32_t e_crop; bool test_cropped_q128; };
        const C3cCase cases[] = {
            {512u, 16u, 1472u, 16u, false},     // T=16, st_begin=0, S=1472B (1408B MT NW-7a + 64B tail!)
            {1024u, 64u, 1472u, 40u, false},    // T=64, st_begin=1, S=1472B tail
            {2048u, 128u, 1472u, 70u, false},   // T=128, st_begin=2 (MT NW-7a q=128!), S=1472B tail
            {1536u, 128u, 256u, 96u, false},    // T=128, st_begin=2, pure 128B-multiple MT NW-7a
            {2048u, 256u, 1472u, 70u, true},    // T=256, q=128 (l=7 < t_dim=8) MT ShardChunk cropped DS (v=128 & v=0)!
            {2053u, 256u, 1024u, 96u, true},    // T=256 partial-final-block, 8x128B chunks -> MT ShardChunk l==7 DS!
            {2053u, 1024u, 512u, 96u, true},    // T=1024, q=128 < T>>2 -> 1T SingleThread & MT Butterfly/Hybrid l==7 DS!
        };
        for (const auto& tc : cases) {
            const uint32_t N = tc.K + tc.M;
            Regime2BTowerLCH32 ref_c(make_regime2b32_config(N, tc.K, 1u, 4096u), isas[0].kt);
            AlignedShards ref(N, tc.S);
            ref.fill_deterministic(tc.K, 0xC3C00001u ^ tc.M ^ static_cast<uint32_t>(tc.S) ^ tc.K);
            CodecWorkspace rws = make_workspace(ref_c, tc.S, false, false);
            encode_shards(ref_c, ref, rws, nullptr);

            for (const auto& isa : isas) {
                Regime2BTowerLCH32 c1(make_regime2b32_config(N, tc.K, 1u, 4096u), isa.kt);
                Regime2BTowerLCH32 cmt(make_regime2b32_config(N, tc.K, max_t, 4096u), isa.kt);
                AlignedShards got(N, tc.S);
                got.copy_from(ref);
                for (uint32_t r = 0u; r < tc.M; ++r) std::memset(got.ptrs[tc.K + r], 0xEE, tc.S);
                CodecWorkspace ws1 = make_workspace(c1, tc.S, false, false);
                encode_shards(c1, got, ws1, nullptr);
                for (uint32_t r = 0u; r < tc.M; ++r) {
                    CHECK(std::memcmp(got.ptrs[tc.K + r], ref.ptrs[tc.K + r], tc.S) == 0);
                }
                const bool run_dec = (isa.kt == best_kt || std::strcmp(isa.name, "AVX512") == 0 ||
                                      std::strcmp(isa.name, "AVX2") == 0 || std::strcmp(isa.name, "SSSE3") == 0);
                if (tc.test_cropped_q128 && run_dec) {
                    // Pattern A: 3 parity erasures in [128..255] -> reduced subcoset relocates to v = 128 (outside_par_cnt == 0)
                    std::vector<uint8_t> mask_hi_par(N, 0u);
                    for (uint32_t i = 0u; i < tc.e_crop; ++i) {
                        mask_hi_par[(i * 19u + 3u) % tc.K] = 1u;
                    }
                    mask_hi_par[tc.K + 128u] = mask_hi_par[tc.K + 200u] = mask_hi_par[tc.K + 255u] = 1u;
                    verify_decode_and_prepared(c1, ref, got, mask_hi_par,
                                               DecodeMode::RecoverAllErased, ws1, nullptr, false);

                    // Pattern B: 4 parity erasures in [0..127] -> reduced subcoset keeps v = 0 (outside_par_cnt == 0)
                    std::vector<uint8_t> mask_lo_par(N, 0u);
                    for (uint32_t i = 0u; i < tc.e_crop - 4u; ++i) {
                        mask_lo_par[(i * 23u + 5u) % tc.K] = 1u;
                    }
                    mask_lo_par[tc.K + 0u] = mask_lo_par[tc.K + 17u] =
                        mask_lo_par[tc.K + 63u] = mask_lo_par[tc.K + 127u] = 1u;
                    verify_decode_and_prepared(c1, ref, got, mask_lo_par,
                                               DecodeMode::RecoverAllErased, ws1, nullptr, false);

                    if (pool) {
                        CodecWorkspace wsmt = make_workspace(cmt, tc.S, false, false);
                        verify_decode_and_prepared(cmt, ref, got, mask_hi_par,
                                                   DecodeMode::RecoverAllErased, wsmt, pool.get(), false);
                        verify_decode_and_prepared(cmt, ref, got, mask_lo_par,
                                                   DecodeMode::RecoverAllErased, wsmt, pool.get(), false);
                    }
                }
                if (pool) {
                    for (uint32_t r = 0u; r < tc.M; ++r) std::memset(got.ptrs[tc.K + r], 0xDD, tc.S);
                    CodecWorkspace wsmt = make_workspace(cmt, tc.S, false, false);
                    encode_shards(cmt, got, wsmt, pool.get());
                    for (uint32_t r = 0u; r < tc.M; ++r) {
                        CHECK(std::memcmp(got.ptrs[tc.K + r], ref.ptrs[tc.K + r], tc.S) == 0);
                    }
                    if (!tc.test_cropped_q128 &&
                        (isa.kt == best_kt || std::strcmp(isa.name, "AVX512") == 0 ||
                         std::strcmp(isa.name, "AVX2") == 0)) {
                        std::vector<uint8_t> mask(N, 0u);
                        for (uint32_t i = 0u; i < tc.e_crop; ++i) {
                            mask[(i * 19u + 3u) % tc.K] = 1u;
                        }
                        verify_decode_and_prepared(cmt, ref, got, mask,
                                                   DecodeMode::RecoverAllErased, wsmt, pool.get(), false);
                    }
                }
            }
        }

#if CHEETAH_Q32_HAS_X86_GF16
        // GF16 Regime2BTowerLCH:
        //   (i)  1T T=128 encode (full & partial final block) -> exercises enc_defer_gf16_1024 + apply_leaf_gf8_from_ptrs_st2_128!
        //   (ii) T=256, q=128 (q_dim=7 < block_dim=8) cropped deferred-shear decode (v=0 & v=128, 1T & MT)!
        //   (iii) T=512, q=256 (e_crop=140 < T) non-deferred cropped decode control (1T & MT)!
        const CheetahCpuIsa det = cheetah_detected_isa();
        if (det == CHEETAH_ISA_AVX2_GFNI || det == CHEETAH_ISA_AVX512_GFNI) {
            struct Gf16Case { uint32_t K; uint32_t M; size_t S; uint32_t e_crop; bool test_v128; };
            const Gf16Case gf16_cases[] = {
                {1024u, 128u, 1472u, 70u, false},   // 1T & MT T=128 (enc_defer_gf16_1024 -> apply_leaf_gf8_from_ptrs_st2_128!)
                {1025u, 128u, 192u, 70u, false},    // 1T & MT T=128 partial final block!
                {2048u, 256u, 1472u, 70u, true},    // T=256, q=128 (q_dim=7 < block_dim=8) cropped DS decode (v=0 & v=128)!
                {2048u, 512u, 256u, 140u, false},   // T=512, q=256 (e_crop=140 < T) non-deferred cropped decode control!
            };
            for (const auto& gc : gf16_cases) {
                const uint32_t N = gc.K + gc.M;
                ScheduleConfig sc1{};
                sc1.N = N;
                sc1.K = gc.K;
                sc1.M = gc.M;
                sc1.family = CodecFamily::Regime2B_TowerLCH;
                sc1.symbol_bits = 16u;
                sc1.num_threads = 1u;
                sc1.parallel_strategy = ParallelStrategy::SingleThread;
                sc1.chunk_bytes = 4096u;
                sc1.use_planar_layout = true;
                Regime2BTowerLCH gf16_1t(sc1);

                ScheduleConfig sc_mt = sc1;
                sc_mt.num_threads = max_t;
                sc_mt.parallel_strategy = ParallelStrategy::ShardChunkParallel;
                Regime2BTowerLCH gf16_mt(sc_mt);

                // Independent portable Scalar GF16 reference
                auto ref_gf16 = portable::make_portable_codec(sc1, CHEETAH_ISA_SCALAR);
                AlignedShards orig(N, gc.S), ref(N, gc.S), work(N, gc.S);
                orig.fill_deterministic(gc.K, 0x1600C3C0u ^ gc.M ^ static_cast<uint32_t>(gc.S) ^ gc.K);
                ref.copy_from(orig);

                std::vector<const uint8_t*> d_orig(gc.K), d_ref(gc.K);
                std::vector<uint8_t*> p_orig(gc.M), p_ref(gc.M);
                for (uint32_t j = 0u; j < gc.K; ++j) {
                    d_orig[j] = orig.ptrs[j];
                    d_ref[j] = ref.ptrs[j];
                }
                for (uint32_t r = 0u; r < gc.M; ++r) {
                    p_orig[r] = orig.ptrs[gc.K + r];
                    p_ref[r] = ref.ptrs[gc.K + r];
                }
                CodecWorkspace rws;
                rws.ensure(ref_gf16->workspace_bytes(gc.S), false, false);
                CHECK(ref_gf16->encode(d_ref.data(), p_ref.data(), gc.S, rws, nullptr) == CodecStatus::Ok);

                // Explicit 1T encode (exercises enc_defer_gf16_1024 -> apply_leaf_gf8_from_ptrs_st2_128 at M=128!)
                CodecWorkspace gws1;
                gws1.ensure(gf16_1t.workspace_bytes(gc.S), false, false);
                for (uint32_t r = 0u; r < gc.M; ++r) std::memset(orig.ptrs[gc.K + r], 0xEE, gc.S);
                CHECK(gf16_1t.encode(d_orig.data(), p_orig.data(), gc.S, gws1, nullptr) == CodecStatus::Ok);
                for (uint32_t r = 0u; r < gc.M; ++r) {
                    CHECK(std::memcmp(orig.ptrs[gc.K + r], ref.ptrs[gc.K + r], gc.S) == 0);
                }

                // MT encode
                CodecWorkspace gws_mt;
                gws_mt.ensure(gf16_mt.workspace_bytes(gc.S), false, false);
                if (pool) {
                    for (uint32_t r = 0u; r < gc.M; ++r) std::memset(orig.ptrs[gc.K + r], 0xDD, gc.S);
                    CHECK(gf16_mt.encode(d_orig.data(), p_orig.data(), gc.S, gws_mt, pool.get()) == CodecStatus::Ok);
                    for (uint32_t r = 0u; r < gc.M; ++r) {
                        CHECK(std::memcmp(orig.ptrs[gc.K + r], ref.ptrs[gc.K + r], gc.S) == 0);
                    }
                }

                auto run_gf16_dec = [&](const std::vector<uint8_t>& mask) {
                    work.copy_from(orig);
                    for (uint32_t i = 0u; i < N; ++i) {
                        if (mask[i]) std::memset(work.ptrs[i], 0xCC, gc.S);
                    }
                    CHECK(gf16_1t.decode(work.ptrs.data(), mask.data(), gc.S, gws1, nullptr,
                                         DecodeMode::RecoverAllErased) == CodecStatus::Ok);
                    for (uint32_t i = 0u; i < N; ++i) {
                        CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], gc.S) == 0);
                    }
                    if (pool) {
                        work.copy_from(orig);
                        for (uint32_t i = 0u; i < N; ++i) {
                            if (mask[i]) std::memset(work.ptrs[i], 0xBB, gc.S);
                        }
                        CHECK(gf16_mt.decode(work.ptrs.data(), mask.data(), gc.S, gws_mt, pool.get(),
                                             DecodeMode::RecoverAllErased) == CodecStatus::Ok);
                        for (uint32_t i = 0u; i < N; ++i) {
                            CHECK(std::memcmp(work.ptrs[i], orig.ptrs[i], gc.S) == 0);
                        }
                    }
                };

                // Pattern A: when test_v128 is true, 3 parity erasures in [128..255] -> selects v = 128 (ep_out == 0)
                std::vector<uint8_t> mask_hi_par(N, 0u);
                for (uint32_t i = 0u; i < gc.e_crop; ++i) {
                    mask_hi_par[(i * 13u + 5u) % gc.K] = 1u;
                }
                if (gc.test_v128) {
                    mask_hi_par[gc.K + 128u] = mask_hi_par[gc.K + 200u] = mask_hi_par[gc.K + 255u] = 1u;
                }
                run_gf16_dec(mask_hi_par);

                // Pattern B: 4 parity erasures in [0..127] -> selects v = 0 (ep_out == 0, q_dim == 7)
                if (gc.test_v128) {
                    std::vector<uint8_t> mask_lo_par(N, 0u);
                    for (uint32_t i = 0u; i < gc.e_crop - 4u; ++i) {
                        mask_lo_par[(i * 17u + 3u) % gc.K] = 1u;
                    }
                    mask_lo_par[gc.K + 0u] = mask_lo_par[gc.K + 19u] =
                        mask_lo_par[gc.K + 63u] = mask_lo_par[gc.K + 127u] = 1u;
                    run_gf16_dec(mask_lo_par);
                }
            }
        }
#endif
    }
}

// ============================================================================
// Suite 10: Mode A Cycle-1 C-3d W2 (PreparedRepairPlan Precomp Toom-2.5/Sub16)
//           & Priority-2 Non-GFNI 65537+16 Pure-GF8 Deferred-Shear Parity
// ============================================================================

void test_cycle1_c3d_w2_and_non_gfni_shear(const std::vector<IsaEntry>& isas,
                                           const r2b32::R2B32KernelTable* best_kt,
                                           const HardwareTopology& eff_topo,
                                           uint32_t max_t) {
    std::printf("[10/10] Cycle-1 C-3d W2 PreparedRepairPlan Precomp & P2 65537+16 Non-GFNI Shear...\n");
    const bool san = under_sanitizer();
    std::unique_ptr<PinnedThreadPool> pool;
    if (max_t > 1u) {
        auto cpus = eff_topo.select_cpus(static_cast<int>(max_t), PinningPolicy::PhysicalPackedByCcd);
        if (cpus.size() >= 2u) pool = std::make_unique<PinnedThreadPool>(cpus, &eff_topo, false);
    }
    const uint32_t eff_mt = pool ? pool->num_threads() : 1u;

    // 1. W2 PreparedRepairPlan (128, 16) across ALL live ISAs, default & custom (alpha, beta),
    //    e in {1, 2, 4, 8, 16}, S in {64, 128, 192, 1472, 4096}, 1T & MT!
    {
        constexpr uint32_t K = 128u, M = 16u, N = K + M;
        const std::vector<size_t> sizes = san
            ? std::vector<size_t>{64u, 192u, 1472u}
            : std::vector<size_t>{64u, 128u, 192u, 1472u, 4096u};
        for (size_t S : sizes) {
            AlignedShards ref(N, S);
            ref.fill_deterministic(K, 0xC1020001u ^ static_cast<uint32_t>(S));
            Regime2BTowerLCH32 ref_c(make_regime2b32_config(N, K, 1u, 4096u), best_kt);
            CodecWorkspace rws = make_workspace(ref_c, S, false, false);
            encode_shards(ref_c, ref, rws, nullptr);

            for (const auto& isa : isas) {
                for (uint32_t nt : {1u, eff_mt}) {
                    if (nt > 1u && (eff_mt == 1u || isa.c_isa == CHEETAH_ISA_SCALAR)) continue;
                    PinnedThreadPool* pl = (nt > 1u) ? pool.get() : nullptr;
                    Regime2BTowerLCH32 codec(make_regime2b32_config(N, K, nt, 4096u), isa.kt);
                    CodecWorkspace ws = make_workspace(codec, S, false, false);
                    AlignedShards work(N, S);
                    work.copy_from(ref);
                    for (uint32_t e : {1u, 2u, 4u, 8u, 16u}) {
                        std::vector<uint8_t> mask(N, 0u);
                        for (uint32_t i = 0u; i < e; ++i) mask[(i * 7u + 3u) % K] = 1u;
                        verify_decode_and_prepared(codec, ref, work, mask,
                                                   DecodeMode::RecoverDataOnly, ws, pl, true);
                        if (e == 4u || e == 16u) {
                            verify_decode_and_prepared(codec, ref, work, mask,
                                                       DecodeMode::RecoverAllErased, ws, pl, true);
                        }
                    }
                    // Mixed data (12) + parity (4)
                    {
                        std::vector<uint8_t> mask(N, 0u);
                        for (uint32_t i = 0u; i < 12u; ++i) mask[(i * 9u + 1u) % K] = 1u;
                        mask[K + 0u] = mask[K + 5u] = mask[K + 10u] = mask[K + 15u] = 1u;
                        verify_decode_and_prepared(codec, ref, work, mask,
                                                   DecodeMode::RecoverAllErased, ws, pl, true);
                    }
                }
            }
        }

        // Custom non-default (alpha=0x21, beta=0x2100) PreparedRepairPlan check across ALL live ISAs:
        //  (a) (512, 16) with affine_shift=0 (N=528 > 256 -> GF(2^16) points, exercises custom alpha
        //      in sub16_packed / bary32_accum_sub16_precomp) AND affine_shift=0x00010100
        //      (pts_gf16_ok == false -> exercises custom alpha/beta in !default_tower hi32 fallback);
        //  (b) (65537, 16) with N=65553 > 65536 (genuine GF(2^32)\GF(2^16) point differences so BOTH
        //      alpha=0x21 and beta=0x2100 affect parity AND PreparedRepairPlan exercises sub16_packed
        //      + !default_tower hi32 fallback simultaneously!).
        {
            const size_t S = 192u;
            constexpr uint32_t Kc = 512u, Mc = 16u, Nc = Kc + Mc;
            for (uint32_t shift : {uint32_t{0u}, uint32_t{0x00010100u}}) {
                ScheduleConfig sc_cust = make_regime2b32_config(Nc, Kc, 1u, 4096u);
                sc_cust.basis.tower_alpha = 0x21u;
                sc_cust.basis.deg4_extension_poly = 0x2100u;
                sc_cust.basis.affine_shift = shift;
                Regime2BTowerLCH32 ref_cust(sc_cust, best_kt);
                AlignedShards ref(Nc, S);
                ref.fill_deterministic(Kc, 0xC102BD00u ^ shift);
                CodecWorkspace rws = make_workspace(ref_cust, S, false, false);
                encode_shards(ref_cust, ref, rws, nullptr);

                // Prove non-degeneracy: encoding the same data with default (alpha=0x20, beta=0x2000)
                // at the same affine_shift MUST produce distinct parity!
                {
                    ScheduleConfig sc_def = make_regime2b32_config(Nc, Kc, 1u, 4096u);
                    sc_def.basis.affine_shift = shift;
                    Regime2BTowerLCH32 ref_def_codec(sc_def, best_kt);
                    AlignedShards ref_def(Nc, S);
                    ref_def.fill_deterministic(Kc, 0xC102BD00u ^ shift);
                    CodecWorkspace dws = make_workspace(ref_def_codec, S, false, false);
                    encode_shards(ref_def_codec, ref_def, dws, nullptr);
                    bool parity_differs = false;
                    for (uint32_t r = 0u; r < Mc; ++r) {
                        if (std::memcmp(ref.ptrs[Kc + r], ref_def.ptrs[Kc + r], S) != 0) {
                            parity_differs = true;
                            break;
                        }
                    }
                    CHECK(parity_differs);
                }

                for (const auto& isa : isas) {
                    Regime2BTowerLCH32 codec(sc_cust, isa.kt);
                    CodecWorkspace ws = make_workspace(codec, S, false, false);
                    AlignedShards work(Nc, S);
                    work.copy_from(ref);
                    for (uint32_t e : {4u, 8u, 16u}) {
                        std::vector<uint8_t> mask(Nc, 0u);
                        for (uint32_t i = 0u; i < e; ++i) mask[(i * 19u + 2u) % Kc] = 1u;
                        verify_decode_and_prepared(codec, ref, work, mask,
                                                   DecodeMode::RecoverDataOnly, ws, nullptr, true);
                    }
                }
            }

            // (65537, 16) custom (alpha=0x21, beta=0x2100) spanning GF(2^32)\GF(2^16)
            {
                constexpr uint32_t Kh = 65537u, Mh = 16u, Nh = Kh + Mh;
                ScheduleConfig sc_cust = make_regime2b32_config(Nh, Kh, eff_mt, 4096u);
                sc_cust.basis.tower_alpha = 0x21u;
                sc_cust.basis.deg4_extension_poly = 0x2100u;
                Regime2BTowerLCH32 ref_cust(sc_cust, best_kt);
                AlignedShards ref(Nh, S);
                for (uint32_t j = 0u; j < Kh; ++j) {
                    uint8_t* p = ref.ptrs[j];
                    const uint32_t tag = j * 0x9E3779B1u + 0xC1022100u;
                    std::memset(p, static_cast<uint8_t>(tag & 0xFFu), S);
                    std::memcpy(p, &tag, 4u);
                    std::memcpy(p + S - 4u, &tag, 4u);
                }
                CodecWorkspace rws = make_workspace(ref_cust, S, false, false);
                encode_shards(ref_cust, ref, rws, pool.get());

                // Non-degeneracy check vs default (alpha=0x20, beta=0x2000)
                {
                    ScheduleConfig sc_def = make_regime2b32_config(Nh, Kh, eff_mt, 4096u);
                    Regime2BTowerLCH32 ref_def_c(sc_def, best_kt);
                    AlignedShards ref_def(Nh, S);
                    ref_def.copy_from(ref);
                    for (uint32_t r = 0u; r < Mh; ++r) std::memset(ref_def.ptrs[Kh + r], 0xEE, S);
                    CodecWorkspace dws = make_workspace(ref_def_c, S, false, false);
                    encode_shards(ref_def_c, ref_def, dws, pool.get());
                    bool parity_differs = false;
                    for (uint32_t r = 0u; r < Mh; ++r) {
                        if (std::memcmp(ref.ptrs[Kh + r], ref_def.ptrs[Kh + r], S) != 0) {
                            parity_differs = true;
                            break;
                        }
                    }
                    CHECK(parity_differs);
                }

                AlignedShards work(Nh, S);
                for (const auto& isa : isas) {
                    if (san && isa.kt != best_kt && isa.c_isa != CHEETAH_ISA_SCALAR) continue;
                    const uint32_t nt = (isa.c_isa == CHEETAH_ISA_SCALAR) ? 1u : eff_mt;
                    PinnedThreadPool* pl = (nt > 1u) ? pool.get() : nullptr;
                    ScheduleConfig sc_isa = sc_cust;
                    sc_isa.num_threads = nt;
                    Regime2BTowerLCH32 codec(sc_isa, isa.kt);
                    CodecWorkspace ws = make_workspace(codec, S, false, false);
                    work.copy_from(ref);
                    for (uint32_t e : {4u, 8u, 16u}) {
                        std::vector<uint8_t> mask(Nh, 0u);
                        mask[Kh - 1u] = 1u;  // erase the GF(2^32)\GF(2^16) shard!
                        for (uint32_t i = 1u; i < e; ++i) mask[(i * 4099u + 7u) % (Kh - 1u)] = 1u;
                        verify_decode_and_prepared(codec, ref, work, mask,
                                                   DecodeMode::RecoverDataOnly, ws, pl, true);
                    }
                }
            }
        }
    }

    // 2. W2 PreparedRepairPlan + Priority-2 Pure-GF8 256-Shard Deferred Shear on (65537, 16)
    //    across ALL live SIMD ISAs (SSSE3, AVX2, AVX512, AVX2_GFNI, AVX512_GFNI), 1T & MT!
    {
        constexpr uint32_t K = 65537u, M = 16u, N = K + M;
        const std::vector<size_t> sizes = san
            ? std::vector<size_t>{128u, 192u}
            : std::vector<size_t>{64u, 128u, 192u, 4096u};
        for (size_t S : sizes) {
            AlignedShards ref(N, S);
            for (uint32_t j = 0u; j < K; ++j) {
                uint8_t* p = ref.ptrs[j];
                const uint32_t tag = j * 0x9E3779B1u + static_cast<uint32_t>(S) + 0xC1026553u;
                std::memset(p, static_cast<uint8_t>(tag & 0xFFu), S);
                std::memcpy(p, &tag, 4u);
                std::memcpy(p + S - 4u, &tag, 4u);
                p[S / 2u] = static_cast<uint8_t>((tag >> 8u) ^ (tag >> 24u));
            }
            Regime2BTowerLCH32 ref_c(make_regime2b32_config(N, K, eff_mt, 4096u), best_kt);
            CodecWorkspace rws = make_workspace(ref_c, S, false, false);
            encode_shards(ref_c, ref, rws, pool.get());

            // Masks: e in {1, 4, 8, 15, 16} spread + mixed data/parity
            std::vector<std::vector<uint8_t>> masks;
            for (uint32_t e : {1u, 4u, 8u, 15u, 16u}) {
                std::vector<uint8_t> m(N, 0u);
                for (uint32_t i = 0u; i < e; ++i) m[(i * 4093u + 17u) % K] = 1u;
                masks.push_back(std::move(m));
            }
            {   // Mixed data (12, incl. K-1 spillover boundary!) + parity (4)
                std::vector<uint8_t> m(N, 0u);
                m[0u] = m[255u] = m[256u] = m[65535u] = m[65536u] = 1u;
                for (uint32_t i = 0u; i < 7u; ++i) m[1000u + i * 7777u] = 1u;
                m[K + 0u] = m[K + 5u] = m[K + 11u] = m[K + 15u] = 1u;
                masks.push_back(std::move(m));
            }

            AlignedShards work(N, S);
            for (const auto& isa : isas) {
                if (isa.c_isa == CHEETAH_ISA_SCALAR) continue;
                const std::vector<uint32_t> t_list = (S >= 4096u && eff_mt > 1u)
                    ? std::vector<uint32_t>{1u, eff_mt}
                    : (eff_mt > 1u ? std::vector<uint32_t>{1u, eff_mt} : std::vector<uint32_t>{1u});
                for (uint32_t nt : t_list) {
                    // Keep S=4096 1T fast on SSSE3/AVX2 while still testing 1T+MT on AVX512/AVX2/SSSE3
                    if (S >= 4096u && nt == 1u && isa.c_isa == CHEETAH_ISA_AVX2_GFNI) continue;
                    PinnedThreadPool* pl = (nt > 1u) ? pool.get() : nullptr;
                    Regime2BTowerLCH32 codec(make_regime2b32_config(N, K, nt, 4096u), isa.kt);
                    CodecWorkspace ws = make_workspace(codec, S, false, false);

                    // Encode bit-exact parity vs best_kt (AVX512_GFNI)!
                    work.copy_from(ref);
                    for (uint32_t r = 0u; r < M; ++r) std::memset(work.ptrs[K + r], 0xEE, S);
                    encode_shards(codec, work, ws, pl);
                    for (uint32_t r = 0u; r < M; ++r) {
                        CHECK(std::memcmp(work.ptrs[K + r], ref.ptrs[K + r], S) == 0);
                    }

                    // Decode + PreparedRepairPlan parity!
                    for (size_t mi = 0u; mi < masks.size(); ++mi) {
                        if (S >= 4096u && (mi == 1u || mi == 3u)) continue;
                        verify_decode_and_prepared(codec, ref, work, masks[mi],
                                                   DecodeMode::RecoverDataOnly, ws, pl, true);
                        if (mi == 2u || mi == 4u || mi == 5u) {
                            verify_decode_and_prepared(codec, ref, work, masks[mi],
                                                       DecodeMode::RecoverAllErased, ws, pl, true);
                        }
                    }
                }
            }
        }

        // Exact frozen Cycle-0 +0 B workspace contract verification via public C API (65537+16 S=4096)
        // Parameterized by sizeof(uint8_t*) so both 64-bit (763,264 / 1,680,768 B) and 32-bit ARMv7 NEON
        // (501,056 / 1,418,560 B) assert exact +0 B parity against checked_staging_prefix_bytes(K, M)!
        const auto align64_sz = [](size_t n) noexcept -> size_t {
            return (n + size_t{63u}) & ~size_t{63u};
        };
        const size_t staging_prefix = std::max(
            align64_sz(static_cast<size_t>(N) * sizeof(uint8_t*)) + align64_sz(static_cast<size_t>(N)),
            align64_sz(static_cast<size_t>(K) * sizeof(const uint8_t*)) +
                align64_sz(static_cast<size_t>(M) * sizeof(uint8_t*)));
        // v1.1 P0-1: +1,664 B + align64(16 * sizeof(uint8_t*)) relocated from worker stack to
        // workspace (DualLagCtx/BarySubCtx slots + WsLayout header + par_ptrs_scratch) so all
        // worker call-chains satisfy verify_worker_stack.py (<= 12,288 B).
        const size_t p0_stack_reloc = size_t{1664u} + align64_sz(size_t{16u} * sizeof(uint8_t*));
        const size_t exp_ws1 = staging_prefix + size_t{173184u} + p0_stack_reloc;
        const size_t exp_ws8 = staging_prefix + size_t{1090688u} + p0_stack_reloc;
        if constexpr (sizeof(uint8_t*) == 8u) {
            CHECK(exp_ws1 == 765056u);
            CHECK(exp_ws8 == 1682560u);
        }
        const int avail_cpus = eff_topo.num_logical_cpus;
        for (const auto& isa : isas) {
            if (isa.c_isa == CHEETAH_ISA_SCALAR) continue;
            CheetahOptions opts = cheetah_options_default();
            opts.engine = CHEETAH_ENGINE_PHILCH32;
            opts.cpu_isa = isa.c_isa;
            opts.num_threads = 1u;
            CheetahPlan* p1 = nullptr;
            CHECK(cheetah_test_v2::plan_create_s(K, M, 4096u, &opts, &p1) == CHEETAH_SUCCESS);
            CHECK(cheetah_test_v2::plan_ws_bytes(p1, 4096u) == exp_ws1);
            cheetah_plan_destroy(p1);
            if (avail_cpus >= 8) {
                opts.num_threads = 8u;
                CheetahPlan* p8 = nullptr;
                CHECK(cheetah_test_v2::plan_create_s(K, M, 4096u, &opts, &p8) == CHEETAH_SUCCESS);
                CHECK(cheetah_test_v2::plan_ws_bytes(p8, 4096u) == exp_ws8);
                cheetah_plan_destroy(p8);
            }
        }
    }
    // ========================================================================
    // 11. Cycle-2 Author B: S=64 256-Shard Pure-GF8 Deferred-Shear Encoder &
    //     DualVandermonde / SubfieldBarycentric PreparedRepairPlan (e=1..16, All ISAs)
    // ========================================================================
    std::printf("  [Cycle-2] S=64 pure-GF8 deferred-shear encode (T=4..128, 1T/MT/DriverB) & "
                "DualVandermonde/SubfieldBarycentric e=1..16...\n");
    {
        // (a) S=64 256-shard pure-GF8 deferred-shear encode across T in {4, 8, 16, 32, 64, 128}
        //     covering exact-block K, partial-tail K, affine_shift in {0, 0x13, 0x10005}, 1T, MT,
        //     multi-256-group K > 4096 (both gamma=0 deferred-shear AND gamma=0x10005), and Driver B!
        //     Reference oracle uses encode_slice_zero_null (u8==nullptr -> bypasses encode_s64_defer256_range!).
        auto encode_s64_ref_independent = [&](const Regime2BTowerLCH32& ref_c,
                                              AlignedShards& ref_sh,
                                              CodecWorkspace& rws,
                                              uint32_t K, uint32_t M, size_t S) {
            std::vector<const void*> vdp(K);
            std::vector<uint8_t*> rpp(M);
            for (uint32_t j = 0u; j < K; ++j) vdp[j] = ref_sh.ptrs[j];
            for (uint32_t r = 0u; r < M; ++r) {
                rpp[r] = ref_sh.ptrs[K + r];
                std::memset(rpp[r], 0xCC, S);
            }
            CHECK(ref_c.encode_slice_zero_null(vdp.data(), 0u, rpp.data(), S, rws, nullptr) ==
                  CodecStatus::Ok);
            std::vector<const void*> vpp(M);
            for (uint32_t r = 0u; r < M; ++r) vpp[r] = ref_sh.ptrs[K + r];
            CodecWorkspace vws;
            vws.ensure(ref_c.verify_workspace_bytes(S), false, false);
            bool v_match = false;
            CHECK(ref_c.verify_fused(vdp.data(), vpp.data(), S, vws, v_match, nullptr) ==
                  CodecStatus::Ok);
            CHECK(v_match);
        };
        const uint32_t t_list[] = {4u, 8u, 16u, 32u, 64u, 128u};
        const uint32_t s64_shifts[] = {0u, 0x13u, 0x10005u};
        for (uint32_t T : t_list) {
            const uint32_t k_cases[2] = {T * 10u, T * 9u + 3u};  // exact & partial tail!
            for (int kc = 0; kc < 2; ++kc) {
                const uint32_t K = k_cases[kc];
                const uint32_t M = T;
                const uint32_t N = K + M;
                constexpr size_t S = 64u;
                const uint32_t ashift = s64_shifts[(T + static_cast<uint32_t>(kc)) % 3u];
                for (uint32_t cur_shift : (T == 16u || T == 64u)
                                              ? std::vector<uint32_t>{0u, 0x13u, 0x10005u}
                                              : std::vector<uint32_t>{ashift}) {
                    AlignedShards ref(N, S);
                    ref.fill_deterministic(K, 0xC2640000u ^ (T << 8u) ^ K ^ cur_shift);
                    ScheduleConfig ref_sc = make_regime2b32_config(N, K, 1u, 4096u);
                    ref_sc.basis.affine_shift = cur_shift;
                    Regime2BTowerLCH32 ref_c(ref_sc, isas[0].kt);
                    CodecWorkspace rws = make_workspace(ref_c, S, false, false);
                    encode_s64_ref_independent(ref_c, ref, rws, K, M, S);

                    AlignedShards work(N, S);
                    for (const auto& isa : isas) {
                        const std::vector<uint32_t> nts = (eff_mt > 1u)
                            ? std::vector<uint32_t>{1u, eff_mt}
                            : std::vector<uint32_t>{1u};
                        for (uint32_t nt : nts) {
                            PinnedThreadPool* pl = (nt > 1u) ? pool.get() : nullptr;
                            ScheduleConfig sc = make_regime2b32_config(N, K, nt, 4096u);
                            sc.basis.affine_shift = cur_shift;
                            Regime2BTowerLCH32 codec(sc, isa.kt);
                            CodecWorkspace ws = make_workspace(codec, S, false, false);
                            work.copy_from(ref);
                            for (uint32_t r = 0u; r < M; ++r) std::memset(work.ptrs[K + r], 0xEE, S);
                            encode_shards(codec, work, ws, pl);
                            for (uint32_t r = 0u; r < M; ++r) {
                                CHECK(std::memcmp(work.ptrs[K + r], ref.ptrs[K + r], S) == 0);
                            }
                            // Exercise Driver B encode_private_reduce_with_scratch on exact-block MT
                            // (including affine_shift != 0!), and assert UnsupportedConfig on partial tail!
                            if (pl != nullptr && T <= 64u && isa.kt == best_kt) {
                                const size_t sc_sz = size_t{16384u} + static_cast<size_t>(nt) * T * size_t{256u};
                                AlignedBuffer sc_buf = allocate_aligned_buffer(sc_sz, false, false);
                                std::vector<const uint8_t*> dp(K);
                                std::vector<uint8_t*> pp(M);
                                for (uint32_t j = 0u; j < K; ++j) dp[j] = work.ptrs[j];
                                for (uint32_t r = 0u; r < M; ++r) {
                                    pp[r] = work.ptrs[K + r];
                                    std::memset(pp[r], 0xA5, S);
                                }
                                const CodecStatus drv_st = codec.encode_private_reduce_with_scratch(
                                    dp.data(), pp.data(), S, ws, sc_buf.ptr, sc_sz, pl);
                                if (kc == 0) {
                                    CHECK(drv_st == CodecStatus::Ok);
                                    for (uint32_t r = 0u; r < M; ++r) {
                                        CHECK(std::memcmp(work.ptrs[K + r], ref.ptrs[K + r], S) == 0);
                                    }
                                } else {
                                    CHECK(drv_st == CodecStatus::UnsupportedConfig);
                                }
                            }
                        }
                    }
                }
            }
        }
        // Multi-256-group S=64 cases (K = 4096 + 64 exact [1T/MT/DriverB] & K = 4096 + 3 partial [1T/MT]):
        //   - cur_shift = 0u genuinely hits encode_s64_defer256_range + align_grp_cuts across 16+ 256-shard groups!
        //   - cur_shift = 0x10005u verifies shifted multi-256-group fallback parity!
        if (!san) {
            constexpr uint32_t Mm = 64u;
            constexpr size_t Sm = 64u;
            for (uint32_t cur_shift : {uint32_t{0u}, uint32_t{0x10005u}}) {
                for (uint32_t Km : {uint32_t{4096u + 64u}, uint32_t{4096u + 3u}}) {
                    const uint32_t Nm = Km + Mm;
                    AlignedShards ref_m(Nm, Sm);
                    ref_m.fill_deterministic(Km, 0xC2409600u ^ Km ^ cur_shift);
                    ScheduleConfig rsc = make_regime2b32_config(Nm, Km, 1u, 4096u);
                    rsc.basis.affine_shift = cur_shift;
                    Regime2BTowerLCH32 ref_mc(rsc, isas[0].kt);
                    CodecWorkspace rmws = make_workspace(ref_mc, Sm, false, false);
                    encode_s64_ref_independent(ref_mc, ref_m, rmws, Km, Mm, Sm);

                    AlignedShards work_m(Nm, Sm);
                    for (const auto& isa : isas) {
                        for (uint32_t nt : (eff_mt > 1u) ? std::vector<uint32_t>{1u, eff_mt}
                                                         : std::vector<uint32_t>{1u}) {
                            PinnedThreadPool* pl = (nt > 1u) ? pool.get() : nullptr;
                            ScheduleConfig sc = make_regime2b32_config(Nm, Km, nt, 4096u);
                            sc.basis.affine_shift = cur_shift;
                            Regime2BTowerLCH32 codec(sc, isa.kt);
                            CodecWorkspace ws = make_workspace(codec, Sm, false, false);
                            work_m.copy_from(ref_m);
                            for (uint32_t r = 0u; r < Mm; ++r) std::memset(work_m.ptrs[Km + r], 0xEE, Sm);
                            encode_shards(codec, work_m, ws, pl);
                            for (uint32_t r = 0u; r < Mm; ++r) {
                                CHECK(std::memcmp(work_m.ptrs[Km + r], ref_m.ptrs[Km + r], Sm) == 0);
                            }
                            if (pl != nullptr && (Km % Mm) == 0u && isa.kt == best_kt) {
                                const size_t sc_sz = size_t{16384u} + static_cast<size_t>(nt) * Mm * size_t{256u};
                                AlignedBuffer sc_buf = allocate_aligned_buffer(sc_sz, false, false);
                                std::vector<const uint8_t*> dp(Km);
                                std::vector<uint8_t*> pp(Mm);
                                for (uint32_t j = 0u; j < Km; ++j) dp[j] = work_m.ptrs[j];
                                for (uint32_t r = 0u; r < Mm; ++r) {
                                    pp[r] = work_m.ptrs[Km + r];
                                    std::memset(pp[r], 0x5A, Sm);
                                }
                                CHECK(codec.encode_private_reduce_with_scratch(
                                          dp.data(), pp.data(), Sm, ws, sc_buf.ptr, sc_sz, pl) ==
                                      CodecStatus::Ok);
                                for (uint32_t r = 0u; r < Mm; ++r) {
                                    CHECK(std::memcmp(work_m.ptrs[Km + r], ref_m.ptrs[Km + r], Sm) == 0);
                                }
                            }
                        }
                    }
                }
            }
        }

        // (b) Pillar 3: DualVandermonde (row-0 XOR + te-1 packed sub16 for e=1,2,3,4,5,8,16)
        //     & SubfieldBarycentric (min_sub16_e=3 + L2 demand-warm at S=4096) across ALL host ISAs!
        const struct { uint32_t K; uint32_t M; size_t S; } p3_cases[] = {
            {300u, 16u, 4096u},   // DualVandermonde (M == T == 16, S = 4096 -> demand-warm & row-0 XOR)
            {300u, 16u, 192u},    // DualVandermonde with 64B tail
            {300u, 20u, 4096u},   // SubfieldBarycentric (M != T, S = 4096 -> 4-way L2 demand-warm!)
            {300u, 20u, 192u},    // SubfieldBarycentric with 64B tail
        };
        for (const auto& pc : p3_cases) {
            if (san && pc.S >= 4096u) continue;
            const uint32_t N = pc.K + pc.M;
            AlignedShards ref(N, pc.S);
            // Full per-byte xorshift32 fill (non-periodic interior: zero mod-256 XOR cancellation!)
            for (uint32_t i = 0u; i < pc.K; ++i) {
                uint32_t s = (0xC2030000u ^ pc.M ^ static_cast<uint32_t>(pc.S)) ^
                             (i * 0x9E3779B9u + 0x13579BDFu);
                if (s == 0u) s = 0xA5A55A5Au;
                uint8_t* p = ref.ptrs[i];
                for (size_t b = 0u; b < pc.S; ++b) {
                    s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u;
                    p[b] = static_cast<uint8_t>(s & 0xFFu);
                }
            }
            if (pc.K > 256u && pc.S >= 4096u) {
                CHECK(std::memcmp(ref.ptrs[0] + 128u, ref.ptrs[256] + 128u, pc.S - 256u) != 0);
                uint8_t xor_or = 0u;
                for (size_t b = 128u; b < pc.S - 128u; ++b) {
                    uint8_t acc_b = 0u;
                    for (uint32_t i = 0u; i < 256u; ++i) acc_b ^= ref.ptrs[i][b];
                    xor_or |= acc_b;
                }
                CHECK(xor_or != 0u);
            }
            Regime2BTowerLCH32 ref_c(make_regime2b32_config(N, pc.K, 1u, 4096u), isas[0].kt);
            CodecWorkspace rws = make_workspace(ref_c, pc.S, false, false);
            encode_shards(ref_c, ref, rws, nullptr);

            AlignedShards work(N, pc.S);
            work.copy_from(ref);
            for (const auto& isa : isas) {
                for (uint32_t nt : (eff_mt > 1u && pc.S >= 4096u)
                                       ? std::vector<uint32_t>{1u, eff_mt}
                                       : std::vector<uint32_t>{1u}) {
                    PinnedThreadPool* pl = (nt > 1u) ? pool.get() : nullptr;
                    Regime2BTowerLCH32 codec(make_regime2b32_config(N, pc.K, nt, 4096u), isa.kt);
                    CodecWorkspace ws = make_workspace(codec, pc.S, false, false);
                    for (uint32_t e : {1u, 2u, 3u, 4u, 5u, 8u, 16u}) {
                        std::vector<uint8_t> m(N, 0u);
                        for (uint32_t i = 0u; i < e; ++i) m[(i * 17u + 3u) % pc.K] = 1u;
                        verify_decode_and_prepared(codec, ref, work, m,
                                                   DecodeMode::RecoverDataOnly, ws, pl, true);
                        if (pc.M == 16u && (e == 2u || e == 4u || e == 16u)) {
                            verify_decode_and_prepared(codec, ref, work, m,
                                                       DecodeMode::RecoverAllErased, ws, pl, true);
                        }
                    }
                }
            }
        }
    }
}

static void test_wave4_ch_t2_wide_nw6_2048(const std::vector<IsaEntry>& isas,
                                           const r2b32::R2B32KernelTable* best_kt,
                                           const HardwareTopology& eff_topo,
                                           uint32_t max_t) {
    std::printf("[11/11] Wave-4 CH-T2-WIDE NW-6 q=2048, Compact 8B Nw6Node & ShardChunk Cropped SB...\n");
    const uint32_t eff_mt = under_sanitizer() ? std::min<uint32_t>(max_t, 4u) : max_t;
    std::unique_ptr<PinnedThreadPool> pool;
    if (eff_mt > 1u) {
        pool = std::make_unique<PinnedThreadPool>(
            static_cast<int>(eff_mt), PinningPolicy::PhysicalPackedByCcd, &eff_topo, false);
    }

    // Select representative ISAs: SCALAR (portable exec_nw6_leaf) + 1 non-GFNI SIMD (if any) + best_kt.
    std::vector<const r2b32::R2B32KernelTable*> test_kts;
    test_kts.push_back(isas.front().kt);
    for (const auto& e : isas) {
        if (e.kt != isas.front().kt && e.kt != best_kt && e.kt->loc_ops == nullptr) {
            test_kts.push_back(e.kt);
            break;
        }
    }
    if (best_kt != isas.front().kt) test_kts.push_back(best_kt);

    // 1. T = 4096 (K = 36,864 = 9*T, M = 4,096 = T):
    //    - b_cnt = 1024 (stack_nodes, cache_min_g=8)
    //    - b_cnt = 1025 (ws.loc_lam_poly+2048 Nw6Node[1024], odd split 512+513)
    //    - b_cnt = 1040 (q=2048 NW-6 + RecoverAllErased with inside+outside parity losses)
    //    - b_cnt = 1280 (exact 1023-node worst-case 5*256 split)
    //    - b_cnt = 2048 (exact kNw6MaxQ=2048, 1023-node boundary)
    //    - pack528 (contiguous blk=1 -> prefer_cropped_over_sb under ShardChunk!)
    //    Tested at S=192 (128B + 64B tail!) AND S=1024 (ShardChunk MT!).
    {
        const uint32_t K = 36864u, M = 4096u, N = K + M;
        Regime2BTowerLCH32 enc_c(make_regime2b32_config(N, K, eff_mt, 4096u), best_kt);

        for (size_t S : {size_t{192u}, size_t{1024u}}) {
            AlignedShards ref(N, S);
            ref.fill_deterministic(K, 0xC4720001u ^ static_cast<uint32_t>(S));
            CodecWorkspace ews = make_workspace(enc_c, S, false, false);
            encode_shards(enc_c, ref, ews, pool.get());
            AlignedShards work(N, S);
            work.copy_from(ref);

            auto make_scattered_mask = [&](uint32_t b_cnt, uint32_t ep_cnt, uint32_t stride_step) {
                std::vector<uint8_t> m(N, 0u);
                uint32_t placed = 0u;
                for (uint32_t i = 0u; placed < b_cnt && i < K * 2u; ++i) {
                    const uint32_t idx = (i * stride_step + 7u) % K;
                    if (m[idx] == 0u) {
                        m[idx] = 1u;
                        ++placed;
                    }
                }
                CHECK(placed == b_cnt);
                for (uint32_t p = 0u; p < ep_cnt; ++p) {
                    // Spread across all 4 parity quarters to hit both in-v and outside-v targets.
                    const uint32_t pidx = (p * 317u + 13u) % M;
                    m[K + pidx] = 1u;
                }
                return m;
            };

            const std::vector<uint8_t> m_1024 = make_scattered_mask(1024u, 0u, 37u);
            const std::vector<uint8_t> m_1025 = make_scattered_mask(1025u, 0u, 37u);
            const std::vector<uint8_t> m_1040_all = make_scattered_mask(1040u, 17u, 37u);
            const std::vector<uint8_t> m_1280 = make_scattered_mask(1280u, 0u, 29u);
            const std::vector<uint8_t> m_2048 = make_scattered_mask(2048u, 0u, 19u);
            std::vector<uint8_t> m_pack528(N, 0u);
            for (uint32_t i = 0u; i < 528u; ++i) m_pack528[i] = 1u;

            // Cross-ISA 1T parity on S=192 (tail64) + MT on best_kt at both S=192 & S=1024.
            for (const auto* kt : test_kts) {
                if (S == 1024u && kt != best_kt) continue;
                Regime2BTowerLCH32 c1(make_regime2b32_config(N, K, 1u, 4096u), kt);
                CodecWorkspace ws1 = make_workspace(c1, S, false, false);
                verify_decode_and_prepared(c1, ref, work, m_1040_all,
                                           DecodeMode::RecoverAllErased, ws1, nullptr, false);
                if (kt == best_kt) {
                    verify_decode_and_prepared(c1, ref, work, m_1024,
                                               DecodeMode::RecoverDataOnly, ws1, nullptr, false);
                    verify_decode_and_prepared(c1, ref, work, m_1025,
                                               DecodeMode::RecoverDataOnly, ws1, nullptr, false);
                    verify_decode_and_prepared(c1, ref, work, m_1280,
                                               DecodeMode::RecoverDataOnly, ws1, nullptr, false);
                    verify_decode_and_prepared(c1, ref, work, m_2048,
                                               DecodeMode::RecoverDataOnly, ws1, nullptr, false);
                }
            }
            if (eff_mt > 1u) {
                Regime2BTowerLCH32 cmt(make_regime2b32_config(N, K, eff_mt, 4096u), best_kt);
                CodecWorkspace wsm = make_workspace(cmt, S, false, false);
                verify_decode_and_prepared(cmt, ref, work, m_1040_all,
                                           DecodeMode::RecoverAllErased, wsm, pool.get(), false);
                verify_decode_and_prepared(cmt, ref, work, m_1280,
                                           DecodeMode::RecoverDataOnly, wsm, pool.get(), false);
                verify_decode_and_prepared(cmt, ref, work, m_2048,
                                           DecodeMode::RecoverDataOnly, wsm, pool.get(), false);
                verify_decode_and_prepared(cmt, ref, work, m_pack528,
                                           DecodeMode::RecoverDataOnly, wsm, pool.get(), false);
            }
        }

        // Custom gamma != 0 safety check on T=4096 pack528 (must not trip cropped SB gate).
        {
            auto cfg_g = make_regime2b32_config(N, K, eff_mt, 4096u);
            cfg_g.basis.affine_shift = 0x12345678u;
            Regime2BTowerLCH32 cg(cfg_g, best_kt);
            AlignedShards ref_g(N, 1024u), work_g(N, 1024u);
            ref_g.fill_deterministic(K, 0xC4729999u);
            CodecWorkspace wsg = make_workspace(cg, 1024u, false, false);
            encode_shards(cg, ref_g, wsg, pool.get());
            work_g.copy_from(ref_g);
            std::vector<uint8_t> m_pack528(N, 0u);
            for (uint32_t i = 0u; i < 528u; ++i) m_pack528[i] = 1u;
            verify_decode_and_prepared(cg, ref_g, work_g, m_pack528,
                                       DecodeMode::RecoverDataOnly, wsg, pool.get(), false);
        }
    }

    // 2. T = 2048 (K = 18,432, M = 2,048) with b_cnt = 1040 (q = 2048):
    //    nw6_max_q must cap at 1024 for T < 4096 and cleanly fall back to Standard Alg-5!
    {
        const uint32_t K = 18432u, M = 2048u, N = K + M;
        const size_t S = 256u;
        Regime2BTowerLCH32 cmt(make_regime2b32_config(N, K, eff_mt, 4096u), best_kt);
        AlignedShards ref(N, S), work(N, S);
        ref.fill_deterministic(K, 0xC4722048u);
        CodecWorkspace ws = make_workspace(cmt, S, false, false);
        encode_shards(cmt, ref, ws, pool.get());
        work.copy_from(ref);
        std::vector<uint8_t> mask(N, 0u);
        uint32_t placed = 0u;
        for (uint32_t i = 0u; placed < 1040u; ++i) {
            const uint32_t idx = (i * 19u + 5u) % K;
            if (mask[idx] == 0u) {
                mask[idx] = 1u;
                ++placed;
            }
        }
        verify_decode_and_prepared(cmt, ref, work, mask,
                                   DecodeMode::RecoverDataOnly, ws, pool.get(), false);
    }
}

void test_p0_r3_01_stack_lch_le8_1pass_zero_ws(const std::vector<IsaEntry>& isas,
                                               const r2b32::R2B32KernelTable* best_kt,
                                               const HardwareTopology& eff_topo,
                                               uint32_t max_t) {
    const uint32_t eff_mt = std::min<uint32_t>(4u, std::max<uint32_t>(2u, max_t));
    std::printf("[12/12] P0-R3-01 StackLchDeferred T<=8 0-ws 1-pass regression (K=65537 R=8 & T=4/8 all-ISA)...\n");
    std::unique_ptr<PinnedThreadPool> pool;
    if (eff_mt > 1u) {
        auto cpus = eff_topo.select_cpus(static_cast<int>(eff_mt), PinningPolicy::PhysicalPackedByCcd);
        if (cpus.size() > 1u) {
            pool = std::make_unique<PinnedThreadPool>(cpus, &eff_topo, false);
        }
    }

    // Exact K=65537, R=8, E=8 multi-block 0-ws execute_repair_plan reproducer (S=512 & non-128B S=516).
    for (size_t S : {size_t{512u}, size_t{516u}}) {
        const uint32_t K = 65537u, M = 8u, N = K + M;
        Regime2BTowerLCH32 c1(make_regime2b32_config(N, K, 1u, 4096u), best_kt);
        AlignedShards ref(N, S), work(N, S);
        ref.fill_deterministic(K, 0x50330108u ^ static_cast<uint32_t>(S));
        CodecWorkspace enc_ws = make_workspace(c1, S, false, false);
        encode_shards(c1, ref, enc_ws, pool.get());
        work.copy_from(ref);

        std::vector<uint8_t> m_data8(N, 0u);
        for (uint32_t idx : {0u, 1u, 2u, 3u, 8u, 9u, 10u, 11u}) m_data8[idx] = 1u;

        std::vector<uint8_t> m_mixed8(N, 0u);
        for (uint32_t idx : {0u, 1u, 2u, 8u, 9u, 10u, K + 0u, K + 3u}) m_mixed8[idx] = 1u;

        auto check_zero_ws = [&](const Regime2BTowerLCH32& codec,
                                 const std::vector<uint8_t>& mask,
                                 DecodeMode mode,
                                 PinnedThreadPool* p) {
            PreparedRepairPlan plan{};
            CHECK(codec.prepare_repair_plan(mask.data(), mode, plan) == CodecStatus::Ok);
            CHECK(plan.valid());
            CHECK(codec.prepared_repair_workspace_bytes(plan, S) == 0u);
            CodecWorkspace zero_ws;
            for (uint32_t i = 0u; i < N; ++i) {
                if (mask[i] != 0u) std::memset(work.ptrs[i], 0xA5, S);
            }
            CHECK(codec.execute_repair_plan(plan, work.ptrs.data(), S, zero_ws, p) == CodecStatus::Ok);
            const uint32_t lim = (mode == DecodeMode::RecoverAllErased) ? N : K;
            for (uint32_t i = 0u; i < lim; ++i) {
                if (mask[i] != 0u) {
                    CHECK(std::memcmp(work.ptrs[i], ref.ptrs[i], S) == 0);
                }
            }
            for (uint32_t i = K; i < N; ++i) {
                if (mask[i] != 0u) std::memcpy(work.ptrs[i], ref.ptrs[i], S);
            }
        };

        check_zero_ws(c1, m_data8, DecodeMode::RecoverDataOnly, nullptr);
        check_zero_ws(c1, m_mixed8, DecodeMode::RecoverAllErased, nullptr);
        if (pool) {
            Regime2BTowerLCH32 cmt(make_regime2b32_config(N, K, eff_mt, 4096u), best_kt);
            check_zero_ws(cmt, m_data8, DecodeMode::RecoverDataOnly, pool.get());
            check_zero_ws(cmt, m_mixed8, DecodeMode::RecoverAllErased, pool.get());
        }
    }

    // Cross-ISA T=4 (b_leaf=256) and T=8 (b_leaf=128) multi-group 0-ws 1-pass check across S in {512, 516, 576}.
    for (uint32_t M : {4u, 8u}) {
        const uint32_t K = 1025u, N = K + M;
        for (size_t S : {size_t{512u}, size_t{516u}, size_t{576u}}) {
            AlignedShards ref(N, S), work(N, S);
            ref.fill_deterministic(K, 0x50330000u ^ (M << 16u) ^ static_cast<uint32_t>(S));
            Regime2BTowerLCH32 c_enc(make_regime2b32_config(N, K, 1u, 4096u), best_kt);
            CodecWorkspace enc_ws = make_workspace(c_enc, S, false, false);
            encode_shards(c_enc, ref, enc_ws, nullptr);
            work.copy_from(ref);

            std::vector<uint8_t> mask(N, 0u);
            if (M == 4u) {
                for (uint32_t idx : {0u, 1u, 4u, 5u}) mask[idx] = 1u;
            } else {
                for (uint32_t idx : {0u, 1u, 2u, 3u, 8u, 9u, 10u, 11u}) mask[idx] = 1u;
            }

            for (const auto& isa : isas) {
                Regime2BTowerLCH32 c1(make_regime2b32_config(N, K, 1u, 4096u), isa.kt);
                PreparedRepairPlan plan{};
                CHECK(c1.prepare_repair_plan(mask.data(), DecodeMode::RecoverDataOnly, plan) == CodecStatus::Ok);
                CodecWorkspace zero_ws;
                if (c1.prepared_repair_workspace_bytes(plan, S) > 0u) {
                    zero_ws.ensure(c1.prepared_repair_workspace_bytes(plan, S), false, false);
                }
                for (uint32_t i = 0u; i < N; ++i) {
                    if (mask[i] != 0u) std::memset(work.ptrs[i], 0x5C, S);
                }
                CHECK(c1.execute_repair_plan(plan, work.ptrs.data(), S, zero_ws, nullptr) == CodecStatus::Ok);
                for (uint32_t i = 0u; i < K; ++i) {
                    if (mask[i] != 0u) {
                        CHECK(std::memcmp(work.ptrs[i], ref.ptrs[i], S) == 0);
                    }
                }
            }
        }
    }
}

struct CanaryCodecWs {
    AlignedBuffer backing;
    CodecWorkspace ws;
    size_t req_bytes = 0u;

    explicit CanaryCodecWs(size_t req) : req_bytes(req) {
        backing = allocate_aligned_buffer(req + 128u, false, false);
        CHECK(backing.ptr != nullptr);
        std::memset(backing.ptr, 0x5A, req + 128u);
        ws.storage.ptr = (req > 0u) ? (backing.ptr + 64u) : nullptr;
        ws.storage.size = req;
    }

    uint8_t* raw_ptr() noexcept { return ws.storage.ptr; }

    void check() const {
        for (size_t i = 0u; i < 64u; ++i) {
            CHECK(backing.ptr[i] == 0x5Au);
            CHECK(backing.ptr[64u + req_bytes + i] == 0x5Au);
        }
    }
};

void test_wave4_r2_p0_and_philch16_boundary_differentials(const std::vector<IsaEntry>& isas,
                                                          const r2b32::R2B32KernelTable* best_kt,
                                                          const HardwareTopology& eff_topo,
                                                          uint32_t max_t) {
    std::printf("[Wave-4 R2] W4-P0-03 (alpha=0xB8), W4-P0-09 (256B exact-redzone), W4-P0-24 (128/64 S=260), W4-P1-24 (PhiLCH16 tails & e_D=9..15)...\n");
    const bool san = under_sanitizer();
    std::vector<int> base_cpus = eff_topo.select_cpus(
        std::max<int>(1, static_cast<int>(max_t)), PinningPolicy::PhysicalPackedByCcd);
    if (base_cpus.empty()) base_cpus.push_back(0);
    std::unique_ptr<PinnedThreadPool> pool;
    if (base_cpus.size() > 1u) {
        pool = std::make_unique<PinnedThreadPool>(base_cpus, &eff_topo, false);
    }

    // ------------------------------------------------------------------------
    // 1. W4-P0-03: PhiLCH16 non-default tower_alpha = 0xB8 deferred leaf twiddle guard
    //    Trigger: K=4096, R=128, tower_alpha=0xB8, planar 64B ALTMAP, gamma=0, S=1228.
    //    Impulse D_{4000}[0] = 1 -> first parity symbol of P_0 MUST be 0x6413
    //    (P_0[0] == 0x13, P_0[32] == 0x64), NOT 0x8668!
    // ------------------------------------------------------------------------
    {
        const uint32_t K = 4096u, M = 128u, N = K + M;
        const size_t S = 1228u;
        constexpr uint8_t kCb8[8] = {0x01, 0xD7, 0x4E, 0x0A, 0xC5, 0x48, 0x09, 0xFA};
        ScheduleConfig sc1{};
        sc1.family = CodecFamily::Regime2B_TowerLCH;
        sc1.N = N;
        sc1.K = K;
        sc1.M = M;
        sc1.symbol_bits = 16u;
        sc1.chunk_bytes = 4096u;
        sc1.unroll_factor = 2u;
        sc1.use_planar_layout = true;
        sc1.use_hugepages = true;
        sc1.num_threads = 1u;
        sc1.parallel_strategy = ParallelStrategy::SingleThread;
        sc1.num_stages = 13u;
        for (uint32_t st = 0u; st < 13u; ++st) sc1.stage_radices[st] = StageRadix::Radix8;
        sc1.basis.field_bits = 16u;
        sc1.basis.frobenius_degree = 1u;
        sc1.basis.tower_alpha = 0xB8u;
        sc1.basis.dim = 16u;
        sc1.basis.phi8_invariant_dim = 16u;
        sc1.basis.affine_shift = 0u;
        sc1.basis.gl8_conjugation = kGF256AffineIdentity;
        sc1.basis.is_standard_cantor = true;
        sc1.basis.f4_stage_pair_mask = 0xFFu;
        for (uint32_t j = 0u; j < 8u; ++j) {
            sc1.basis.basis_vectors[j] = kCb8[j];
            sc1.basis.basis_vectors[8u + j] = static_cast<uint32_t>(kCb8[j]) << 8u;
        }
        auto ref_scalar = portable::make_portable_codec(sc1, CHEETAH_ISA_SCALAR);

        std::vector<std::unique_ptr<IErasureCodec>> cands;
        for (const auto& isa : isas) {
            if (isa.c_isa == CHEETAH_ISA_SCALAR) continue;
            if (portable::get_portable_kernels_for_isa(isa.c_isa) != nullptr) {
                cands.push_back(portable::make_portable_codec(sc1, isa.c_isa));
                if (max_t > 1u) {
                    ScheduleConfig sc_mt = sc1;
                    sc_mt.num_threads = max_t;
                    sc_mt.parallel_strategy = ParallelStrategy::ShardChunkParallel;
                    cands.push_back(portable::make_portable_codec(sc_mt, isa.c_isa));
                }
            }
        }
#if CHEETAH_Q32_HAS_X86_GF16
        const CheetahCpuIsa det = cheetah_detected_isa();
        if (det == CHEETAH_ISA_AVX2_GFNI || det == CHEETAH_ISA_AVX512_GFNI) {
            cands.push_back(make_regime2b_codec(sc1));
            if (max_t > 1u) {
                ScheduleConfig sc_mt = sc1;
                sc_mt.num_threads = max_t;
                sc_mt.parallel_strategy = ParallelStrategy::ShardChunkParallel;
                cands.push_back(make_regime2b_codec(sc_mt));
            }
        }
# if defined(CHEETAH_HAS_AVX512_GFNI)
        if (det == CHEETAH_ISA_AVX512_GFNI) {
            cands.push_back(make_regime2b_codec_avx512(sc1));
            if (max_t > 1u) {
                ScheduleConfig sc_mt = sc1;
                sc_mt.num_threads = max_t;
                sc_mt.parallel_strategy = ParallelStrategy::ShardChunkParallel;
                cands.push_back(make_regime2b_codec_avx512(sc_mt));
            }
        }
# endif
#endif
        // (a) Exact W4-P0-03 single-byte impulse D_{4000}[0] = 1
        AlignedShards imp_ref(N, S);
        for (uint32_t i = 0u; i < N; ++i) std::memset(imp_ref.ptrs[i], 0, S);
        imp_ref.ptrs[4000u][0] = 1u;

        std::vector<const uint8_t*> d_ref(K);
        std::vector<uint8_t*> p_ref(M);
        for (uint32_t j = 0u; j < K; ++j) d_ref[j] = imp_ref.ptrs[j];
        for (uint32_t r = 0u; r < M; ++r) p_ref[r] = imp_ref.ptrs[K + r];

        CanaryCodecWs rws(ref_scalar->workspace_bytes(S));
        CHECK(ref_scalar->encode(d_ref.data(), p_ref.data(), S, rws.ws, nullptr) == CodecStatus::Ok);
        rws.check();
        const uint16_t sym0_ref = static_cast<uint16_t>(imp_ref.ptrs[K][0]) |
                                  static_cast<uint16_t>(static_cast<uint16_t>(imp_ref.ptrs[K][32]) << 8u);
        CHECK(sym0_ref == 0x6413u);

        for (const auto& cand : cands) {
            AlignedShards imp_cand(N, S);
            imp_cand.copy_from(imp_ref);
            for (uint32_t r = 0u; r < M; ++r) std::memset(imp_cand.ptrs[K + r], 0xEE, S);
            std::vector<const uint8_t*> dc(K);
            std::vector<uint8_t*> pc(M);
            for (uint32_t j = 0u; j < K; ++j) dc[j] = imp_cand.ptrs[j];
            for (uint32_t r = 0u; r < M; ++r) pc[r] = imp_cand.ptrs[K + r];
            CanaryCodecWs cws(cand->workspace_bytes(S));
            PinnedThreadPool* use_pool = (cand->config().num_threads > 1u) ? pool.get() : nullptr;
            CHECK(cand->encode(dc.data(), pc.data(), S, cws.ws, use_pool) == CodecStatus::Ok);
            cws.check();
            const uint16_t sym0_cand = static_cast<uint16_t>(imp_cand.ptrs[K][0]) |
                                       static_cast<uint16_t>(static_cast<uint16_t>(imp_cand.ptrs[K][32]) << 8u);
            CHECK(sym0_cand == 0x6413u);
            for (uint32_t r = 0u; r < M; ++r) {
                CHECK(std::memcmp(imp_cand.ptrs[K + r], imp_ref.ptrs[K + r], S) == 0);
            }
        }

        // (b) Full deterministic stripe + 16-erasure decode at alpha=0xB8, S=1228
        AlignedShards rnd_ref(N, S);
        rnd_ref.fill_deterministic(K, 0xB8004096u);
        for (uint32_t j = 0u; j < K; ++j) d_ref[j] = rnd_ref.ptrs[j];
        for (uint32_t r = 0u; r < M; ++r) p_ref[r] = rnd_ref.ptrs[K + r];
        CHECK(ref_scalar->encode(d_ref.data(), p_ref.data(), S, rws.ws, nullptr) == CodecStatus::Ok);
        rws.check();

        std::vector<uint8_t> emask(N, 0u);
        for (uint32_t e = 0u; e < 16u; ++e) emask[(e * 257u + 13u) % K] = 1u;

        for (const auto& cand : cands) {
            AlignedShards work(N, S);
            work.copy_from(rnd_ref);
            for (uint32_t r = 0u; r < M; ++r) std::memset(work.ptrs[K + r], 0xAA, S);
            std::vector<const uint8_t*> dc(K);
            std::vector<uint8_t*> pc(M);
            for (uint32_t j = 0u; j < K; ++j) dc[j] = work.ptrs[j];
            for (uint32_t r = 0u; r < M; ++r) pc[r] = work.ptrs[K + r];
            CanaryCodecWs cws(cand->workspace_bytes(S));
            PinnedThreadPool* use_pool = (cand->config().num_threads > 1u) ? pool.get() : nullptr;
            CHECK(cand->encode(dc.data(), pc.data(), S, cws.ws, use_pool) == CodecStatus::Ok);
            cws.check();
            for (uint32_t r = 0u; r < M; ++r) {
                CHECK(std::memcmp(work.ptrs[K + r], rnd_ref.ptrs[K + r], S) == 0);
            }
            work.poison_masked(emask, 0xCCu);
            CHECK(cand->decode(work.ptrs.data(), emask.data(), S, cws.ws, use_pool,
                               DecodeMode::RecoverDataOnly) == CodecStatus::Ok);
            cws.check();
            for (uint32_t j = 0u; j < K; ++j) {
                if (emask[j] != 0u) CHECK(std::memcmp(work.ptrs[j], rnd_ref.ptrs[j], S) == 0);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2. W4-P0-09: PhiLCH32 K=160, R=24, S=256, 5 data erasures with exact
    //    256-byte individually heap-allocated shard buffers (ASan redzone right at +256!)
    // ------------------------------------------------------------------------
    {
        const uint32_t K = 160u, M = 24u, N = K + M;
        for (size_t S : {size_t{256u}, size_t{260u}}) {
            AlignedShards ref(N, S);
            ref.fill_deterministic(K, 0x50090256u ^ static_cast<uint32_t>(S));
            Regime2BTowerLCH32 ref_c(make_regime2b32_config(N, K, 1u, 4096u),
                                     portable::get_portable_kernels_scalar().r2b32);
            CanaryCodecWs ref_ws(ref_c.workspace_bytes(S));
            encode_shards(ref_c, ref, ref_ws.ws, nullptr);
            ref_ws.check();

            const std::vector<std::vector<uint32_t>> erase_sets = {
                {0u, 31u, 64u, 113u, 159u},
                {0u, 1u, 2u, 3u, 4u},
            };
            for (const auto& eset : erase_sets) {
                std::vector<uint8_t> mask(N, 0u);
                for (uint32_t idx : eset) mask[idx] = 1u;

                for (const auto& isa : isas) {
                    // Individually heap-allocated exact-S buffers so any +512/+640 OOB pointer or read faults ASan!
                    std::vector<std::unique_ptr<uint8_t[]>> exact_bufs(N);
                    std::vector<uint8_t*> exact_ptrs(N, nullptr);
                    for (uint32_t i = 0u; i < N; ++i) {
                        exact_bufs[i] = std::make_unique<uint8_t[]>(S);
                        exact_ptrs[i] = exact_bufs[i].get();
                        if (mask[i] != 0u) {
                            std::memset(exact_ptrs[i], 0xDD, S);
                        } else {
                            std::memcpy(exact_ptrs[i], ref.ptrs[i], S);
                        }
                    }

                    Regime2BTowerLCH32 c1(make_regime2b32_config(N, K, 1u, 4096u), isa.kt);
                    PreparedRepairPlan pplan{};
                    CHECK(c1.prepare_repair_plan(mask.data(), DecodeMode::RecoverDataOnly, pplan) == CodecStatus::Ok);
                    CHECK(pplan.valid());
                    CanaryCodecWs pws(c1.prepared_repair_workspace_bytes(pplan, S));
                    CHECK(c1.execute_repair_plan(pplan, exact_ptrs.data(), S, pws.ws, nullptr) == CodecStatus::Ok);
                    pws.check();
                    for (uint32_t idx : eset) {
                        CHECK(std::memcmp(exact_ptrs[idx], ref.ptrs[idx], S) == 0);
                    }

                    // Also exercise public cheetah_plan_recover on the exact-S individual heap buffers!
                    for (uint32_t idx : eset) std::memset(exact_ptrs[idx], 0xEE, S);
                    CheetahOptions opts = cheetah_options_default();
                    opts.engine = CHEETAH_ENGINE_PHILCH32;
                    opts.cpu_isa = isa.c_isa;
                    opts.num_threads = 1u;
                    CheetahPlan* pub = nullptr;
                    CHECK(cheetah_test_v2::plan_create_s(K, M, S, &opts, &pub) == CHEETAH_SUCCESS);
                    std::vector<void*> void_ptrs(N);
                    for (uint32_t i = 0u; i < N; ++i) void_ptrs[i] = exact_ptrs[i];
                    CanaryCodecWs pub_ws(cheetah_test_v2::plan_ws_bytes(pub, S));
                    CHECK(cheetah_plan_recover(pub, S, void_ptrs.data(), mask.data(),
                                               CHEETAH_RECOVER_DATA_ONLY, pub_ws.raw_ptr(), pub_ws.req_bytes) ==
                          CHEETAH_SUCCESS);
                    pub_ws.check();
                    for (uint32_t idx : eset) {
                        CHECK(std::memcmp(exact_ptrs[idx], ref.ptrs[idx], S) == 0);
                    }
                    cheetah_plan_destroy(pub);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3. W4-P0-24: PhiLCH32 NW-7a scratch boundary (make_regime2b32_config(128, 64, 1, 128), S=260)
    //    Verifies exact workspace_bytes(S) never overwrites WsLayout or staged parity pointers
    //    on zero-filled data, deterministic data, or terminal-4B tail impulses!
    // ------------------------------------------------------------------------
    {
        const uint32_t N = 128u, K = 64u, M = 64u;
        Regime2BTowerLCH32 ref_c(make_regime2b32_config(N, K, 1u, 128u),
                                 portable::get_portable_kernels_scalar().r2b32);
        for (size_t S : {size_t{132u}, size_t{256u}, size_t{260u}, size_t{388u}}) {
            for (int mode_fill = 0; mode_fill < 3; ++mode_fill) {
                AlignedShards ref(N, S);
                if (mode_fill == 0) {
                    // Exact W4-P0-24 trigger: zero-filled data
                    for (uint32_t i = 0u; i < N; ++i) std::memset(ref.ptrs[i], 0, S);
                } else if (mode_fill == 1) {
                    ref.fill_deterministic(K, 0x50240260u ^ static_cast<uint32_t>(S));
                } else {
                    // Terminal 4-byte tail impulse (bytes [S-4, S))
                    for (uint32_t i = 0u; i < N; ++i) std::memset(ref.ptrs[i], 0, S);
                    ref.ptrs[0][S - 4u] = 0x7Bu;
                    ref.ptrs[K - 1u][S - 1u] = 0xD3u;
                }
                CanaryCodecWs rws(ref_c.workspace_bytes(S));
                encode_shards(ref_c, ref, rws.ws, nullptr);
                rws.check();
                if (mode_fill == 0) {
                    for (uint32_t r = 0u; r < M; ++r) {
                        for (size_t b = 0u; b < S; ++b) CHECK(ref.ptrs[K + r][b] == 0u);
                    }
                }

                for (const auto& isa : isas) {
                    for (uint32_t nt : {1u, max_t}) {
                        if (nt > 1u && !pool) continue;
                        Regime2BTowerLCH32 cand(make_regime2b32_config(N, K, nt, 128u), isa.kt);
                        AlignedShards work(N, S);
                        work.copy_from(ref);
                        for (uint32_t r = 0u; r < M; ++r) std::memset(work.ptrs[K + r], 0xEE, S);

                        CanaryCodecWs cws(cand.workspace_bytes(S));
                        PinnedThreadPool* use_pool = (nt > 1u) ? pool.get() : nullptr;
                        encode_shards(cand, work, cws.ws, use_pool);
                        cws.check();
                        for (uint32_t r = 0u; r < M; ++r) {
                            CHECK(std::memcmp(work.ptrs[K + r], ref.ptrs[K + r], S) == 0);
                        }

                        // Also test encode_prevalidated (typed AND raw void* parity fallback from W4-P0-24!)
                        for (uint32_t r = 0u; r < M; ++r) std::memset(work.ptrs[K + r], 0xAA, S);
                        std::vector<const uint8_t*> dp(K);
                        std::vector<uint8_t*> pp(M);
                        std::vector<const void*> dp_raw(K);
                        std::vector<void*> pp_raw(M);
                        for (uint32_t j = 0u; j < K; ++j) {
                            dp[j] = work.ptrs[j];
                            dp_raw[j] = work.ptrs[j];
                        }
                        for (uint32_t r = 0u; r < M; ++r) {
                            pp[r] = work.ptrs[K + r];
                            pp_raw[r] = work.ptrs[K + r];
                        }
                        CHECK(cand.encode_prevalidated(dp.data(), nullptr, pp.data(), nullptr, S, cws.ws, use_pool) ==
                              CodecStatus::Ok);
                        cws.check();
                        for (uint32_t r = 0u; r < M; ++r) {
                            CHECK(std::memcmp(work.ptrs[K + r], ref.ptrs[K + r], S) == 0);
                            std::memset(work.ptrs[K + r], 0x55, S);
                        }
                        CHECK(cand.encode_prevalidated(nullptr, dp_raw.data(), nullptr, pp_raw.data(), S, cws.ws,
                                                       use_pool) == CodecStatus::Ok);
                        cws.check();
                        for (uint32_t r = 0u; r < M; ++r) {
                            CHECK(std::memcmp(work.ptrs[K + r], ref.ptrs[K + r], S) == 0);
                        }

                        // Verify fused + 8-erasure decode
                        std::vector<const void*> dv(K), pv(M);
                        for (uint32_t j = 0u; j < K; ++j) dv[j] = work.ptrs[j];
                        for (uint32_t r = 0u; r < M; ++r) pv[r] = work.ptrs[K + r];
                        CanaryCodecWs vws(cand.verify_workspace_bytes(S));
                        bool vmatch = false;
                        CHECK(cand.verify_fused(dv.data(), pv.data(), S, vws.ws, vmatch, use_pool) == CodecStatus::Ok);
                        vws.check();
                        CHECK(vmatch);
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 4. W4-P1-24: PhiLCH16 compact-tail S in {2, 62, 1228, 65538} x {1T..64T}
    //    (incl. non-power-of-two teams, deferred T=64 & T=128), e_D = 9..15
    //    one-shot & prepared 8-output barycentric repairs, and concurrent shared plan!
    // ------------------------------------------------------------------------
    {
        const std::vector<size_t> tail_sizes =
            san ? std::vector<size_t>{2u, 62u, 1228u, 4162u}
                : std::vector<size_t>{2u, 62u, 1228u, 65538u};
        const std::vector<uint32_t> team_counts =
            san ? std::vector<uint32_t>{1u, 2u, 3u, 5u, 8u}
                : std::vector<uint32_t>{1u, 2u, 3u, 5u, 8u, 16u, 32u, 64u};

        struct Shape16 { uint32_t K; uint32_t R; };
        for (const auto& sh : {Shape16{1024u, 64u}, Shape16{1024u, 128u}}) {
            const uint32_t N = sh.K + sh.R;
            for (size_t S : tail_sizes) {
                if (S == 65538u && sh.R == 128u) continue;
                AlignedShards ref(N, S);
                ref.fill_deterministic(sh.K, 0x51240000u ^ (sh.R << 8u) ^ static_cast<uint32_t>(S));

                CheetahOptions o_ref = cheetah_options_default();
                o_ref.engine = CHEETAH_ENGINE_PHILCH16;
                o_ref.cpu_isa = CHEETAH_ISA_SCALAR;
                o_ref.num_threads = 1u;
                CheetahPlan* p_ref = nullptr;
                CHECK(cheetah_test_v2::plan_create_s(sh.K, sh.R, S, &o_ref, &p_ref) == CHEETAH_SUCCESS);

                std::vector<const void*> dp_ref(sh.K);
                std::vector<void*> pp_ref(sh.R);
                for (uint32_t i = 0u; i < sh.K; ++i) dp_ref[i] = ref.ptrs[i];
                for (uint32_t r = 0u; r < sh.R; ++r) pp_ref[r] = ref.ptrs[sh.K + r];

                CanaryCodecWs ws_ref(cheetah_test_v2::plan_ws_bytes(p_ref, S));
                CHECK(cheetah_plan_encode(p_ref, S, dp_ref.data(), pp_ref.data(),
                                          ws_ref.raw_ptr(), ws_ref.req_bytes) == CHEETAH_SUCCESS);
                ws_ref.check();
                cheetah_plan_destroy(p_ref);

                for (uint32_t nt : team_counts) {
                    if (S == 65538u && nt != 1u && nt != 3u && nt != 8u && nt != 64u) continue;
                    CheetahOptions o_cand = cheetah_options_default();
                    o_cand.engine = CHEETAH_ENGINE_PHILCH16;
                    o_cand.cpu_isa = CHEETAH_ISA_AUTO;
                    o_cand.num_threads = nt;
                    CheetahPlan* p_cand = nullptr;
                    CHECK(cheetah_test_v2::plan_create_s(sh.K, sh.R, S, &o_cand, &p_cand) == CHEETAH_SUCCESS);

                    AlignedShards work(N, S);
                    work.copy_from(ref);
                    for (uint32_t r = 0u; r < sh.R; ++r) std::memset(work.ptrs[sh.K + r], 0xEE, S);
                    std::vector<const void*> dp(sh.K);
                    std::vector<void*> pp(sh.R), all_ptrs(N);
                    for (uint32_t i = 0u; i < sh.K; ++i) { dp[i] = work.ptrs[i]; all_ptrs[i] = work.ptrs[i]; }
                    for (uint32_t r = 0u; r < sh.R; ++r) { pp[r] = work.ptrs[sh.K + r]; all_ptrs[sh.K + r] = work.ptrs[sh.K + r]; }

                    CanaryCodecWs ws_c(cheetah_test_v2::plan_ws_bytes(p_cand, S));
                    CHECK(cheetah_plan_encode(p_cand, S, dp.data(), pp.data(),
                                              ws_c.raw_ptr(), ws_c.req_bytes) == CHEETAH_SUCCESS);
                    ws_c.check();
                    for (uint32_t r = 0u; r < sh.R; ++r) {
                        CHECK(std::memcmp(work.ptrs[sh.K + r], ref.ptrs[sh.K + r], S) == 0);
                    }

                    // 11-erasure partial-8-output recovery across compact tail S & team count nt
                    std::vector<uint8_t> emask(N, 0u);
                    for (uint32_t e = 0u; e < 11u; ++e) {
                        const uint32_t idx = (e * 93u + 5u) % sh.K;
                        emask[idx] = 1u;
                        std::memset(work.ptrs[idx], 0xCC, S);
                    }
                    CHECK(cheetah_plan_recover(p_cand, S, all_ptrs.data(), emask.data(),
                                               CHEETAH_RECOVER_DATA_ONLY, ws_c.raw_ptr(), ws_c.req_bytes) ==
                          CHEETAH_SUCCESS);
                    ws_c.check();
                    for (uint32_t i = 0u; i < sh.K; ++i) {
                        if (emask[i] != 0u) CHECK(std::memcmp(work.ptrs[i], ref.ptrs[i], S) == 0);
                    }
                    cheetah_plan_destroy(p_cand);
                }
            }
        }

        // e_D = 9..15 8-output + partial-remainder barycentric repair (one-shot across all ISAs + prepared on GFNI)
        {
            const uint32_t K = 512u, R = 32u, N = K + R;
            for (size_t S : {size_t{62u}, size_t{192u}, size_t{1228u}}) {
                AlignedShards ref(N, S);
                ref.fill_deterministic(K, 0x51240915u ^ static_cast<uint32_t>(S));

                CheetahOptions o_ref = cheetah_options_default();
                o_ref.engine = CHEETAH_ENGINE_PHILCH16;
                o_ref.cpu_isa = CHEETAH_ISA_SCALAR;
                o_ref.num_threads = 1u;
                CheetahPlan* p_ref = nullptr;
                CHECK(cheetah_test_v2::plan_create_s(K, R, S, &o_ref, &p_ref) == CHEETAH_SUCCESS);
                std::vector<const void*> dp_ref(K);
                std::vector<void*> pp_ref(R);
                for (uint32_t i = 0u; i < K; ++i) dp_ref[i] = ref.ptrs[i];
                for (uint32_t r = 0u; r < R; ++r) pp_ref[r] = ref.ptrs[K + r];
                CanaryCodecWs ws_ref(cheetah_test_v2::plan_ws_bytes(p_ref, S));
                CHECK(cheetah_plan_encode(p_ref, S, dp_ref.data(), pp_ref.data(),
                                          ws_ref.raw_ptr(), ws_ref.req_bytes) == CHEETAH_SUCCESS);
                ws_ref.check();
                cheetah_plan_destroy(p_ref);

                for (const auto& isa : isas) {
                    CheetahOptions o_c = cheetah_options_default();
                    o_c.engine = CHEETAH_ENGINE_PHILCH16;
                    o_c.cpu_isa = isa.c_isa;
                    o_c.num_threads = 1u;
                    CheetahPlan* p_c = nullptr;
                    CHECK(cheetah_test_v2::plan_create_s(K, R, S, &o_c, &p_c) == CHEETAH_SUCCESS);
                    CanaryCodecWs ws_c(cheetah_test_v2::plan_ws_bytes(p_c, S));

                    for (uint32_t ed = 9u; ed <= 15u; ++ed) {
                        AlignedShards work(N, S);
                        work.copy_from(ref);
                        std::vector<uint8_t> emask(N, 0u);
                        std::vector<void*> all_ptrs(N);
                        for (uint32_t i = 0u; i < N; ++i) all_ptrs[i] = work.ptrs[i];
                        for (uint32_t e = 0u; e < ed; ++e) {
                            const uint32_t idx = (e * 33u + ed) % K;
                            emask[idx] = 1u;
                            std::memset(work.ptrs[idx], 0xBB, S);
                        }
                        CHECK(cheetah_plan_recover(p_c, S, all_ptrs.data(), emask.data(),
                                                   CHEETAH_RECOVER_DATA_ONLY, ws_c.raw_ptr(), ws_c.req_bytes) ==
                              CHEETAH_SUCCESS);
                        ws_c.check();
                        for (uint32_t i = 0u; i < K; ++i) {
                            if (emask[i] != 0u) CHECK(std::memcmp(work.ptrs[i], ref.ptrs[i], S) == 0);
                        }
                    }
                    cheetah_plan_destroy(p_c);
                }

#if CHEETAH_Q32_HAS_X86_GF16
                const CheetahCpuIsa det = cheetah_detected_isa();
                std::vector<std::unique_ptr<IErasureCodec>> gfni_codecs;
                ScheduleConfig sc16 = make_default_regime2b_config(N, K);
                if (det == CHEETAH_ISA_AVX2_GFNI || det == CHEETAH_ISA_AVX512_GFNI) {
                    gfni_codecs.push_back(make_regime2b_codec(sc16));
                }
# if defined(CHEETAH_HAS_AVX512_GFNI)
                if (det == CHEETAH_ISA_AVX512_GFNI) {
                    gfni_codecs.push_back(make_regime2b_codec_avx512(sc16));
                }
# endif
                for (const auto& gc : gfni_codecs) {
                    for (uint32_t ed = 9u; ed <= 15u; ++ed) {
                        std::vector<uint8_t> emask(N, 0u);
                        for (uint32_t e = 0u; e < ed; ++e) emask[(e * 33u + ed) % K] = 1u;
                        PreparedRepairPlan pplan{};
                        CHECK(gc->prepare_repair_plan(emask.data(), DecodeMode::RecoverDataOnly, pplan) ==
                              CodecStatus::Ok);
                        CHECK(pplan.valid());
                        AlignedShards work(N, S);
                        work.copy_from(ref);
                        work.poison_masked(emask, 0x77u);
                        CanaryCodecWs pws(gc->prepared_repair_workspace_bytes(pplan, S));
                        CHECK(gc->execute_repair_plan(pplan, work.ptrs.data(), S, pws.ws, nullptr) ==
                              CodecStatus::Ok);
                        pws.check();
                        for (uint32_t i = 0u; i < K; ++i) {
                            if (emask[i] != 0u) CHECK(std::memcmp(work.ptrs[i], ref.ptrs[i], S) == 0);
                        }
                    }
                }
#endif
            }
        }

        // Concurrent execution of ONE immutable PhiLCH16 plan across 8 threads with separate canary workspaces
        {
            const uint32_t K = 512u, R = 64u, N = K + R;
            const size_t S = 1228u;
            CheetahOptions o_sh = cheetah_options_default();
            o_sh.engine = CHEETAH_ENGINE_PHILCH16;
            o_sh.cpu_isa = CHEETAH_ISA_AUTO;
            o_sh.num_threads = 1u;
            CheetahPlan* shared_plan = nullptr;
            CHECK(cheetah_test_v2::plan_create_s(K, R, S, &o_sh, &shared_plan) == CHEETAH_SUCCESS);

            std::atomic<uint32_t> ready{0u};
            std::atomic<bool> go{false};
            constexpr uint32_t kConcThreads = 8u;
            std::vector<std::thread> workers;
            workers.reserve(kConcThreads);
            for (uint32_t tid = 0u; tid < kConcThreads; ++tid) {
                workers.emplace_back([&, tid]() {
                    AlignedShards truth(N, S);
                    truth.fill_deterministic(K, 0xC09C1600u ^ (tid * 0x13579Bu));
                    std::vector<const void*> dp(K);
                    std::vector<void*> pp(R), all_ptrs(N);
                    for (uint32_t i = 0u; i < K; ++i) { dp[i] = truth.ptrs[i]; all_ptrs[i] = truth.ptrs[i]; }
                    for (uint32_t r = 0u; r < R; ++r) { pp[r] = truth.ptrs[K + r]; all_ptrs[K + r] = truth.ptrs[K + r]; }
                    CanaryCodecWs ws_t(cheetah_test_v2::plan_ws_bytes(shared_plan, S));

                    ready.fetch_add(1u, std::memory_order_release);
                    while (!go.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }

                    CHECK(cheetah_plan_encode(shared_plan, S, dp.data(), pp.data(),
                                              ws_t.raw_ptr(), ws_t.req_bytes) == CHEETAH_SUCCESS);
                    ws_t.check();
                    AlignedShards work(N, S);
                    work.copy_from(truth);
                    for (uint32_t i = 0u; i < N; ++i) all_ptrs[i] = work.ptrs[i];
                    const uint32_t ed = 9u + (tid % 7u);  // e_D in 9..15 concurrently!
                    std::vector<uint8_t> emask(N, 0u);
                    for (uint32_t e = 0u; e < ed; ++e) {
                        const uint32_t idx = (e * 37u + tid * 11u) % K;
                        emask[idx] = 1u;
                        std::memset(work.ptrs[idx], 0xEE, S);
                    }
                    CHECK(cheetah_plan_recover(shared_plan, S, all_ptrs.data(), emask.data(),
                                               CHEETAH_RECOVER_DATA_ONLY, ws_t.raw_ptr(), ws_t.req_bytes) ==
                          CHEETAH_SUCCESS);
                    ws_t.check();
                    for (uint32_t i = 0u; i < K; ++i) {
                        if (emask[i] != 0u) CHECK(std::memcmp(work.ptrs[i], truth.ptrs[i], S) == 0);
                    }
                });
            }
            while (ready.load(std::memory_order_acquire) < kConcThreads) {
                std::this_thread::yield();
            }
            go.store(true, std::memory_order_release);
            for (auto& th : workers) th.join();
            cheetah_plan_destroy(shared_plan);
        }
    }
    (void)best_kt;
}

}  // namespace

int main() {
    const auto isas = detect_host_r2b32_isas();
    const auto* best_kt = best_r2b32_kt(isas);
    const HardwareTopology eff_topo = filter_topology_by_affinity(discover_topology());
    const uint32_t max_t = std::min<uint32_t>(
        8u, std::max<uint32_t>(1u, static_cast<uint32_t>(eff_topo.num_logical_cpus)));

    std::printf("test_quotient32: host ISAs=%zu (best=%s), avail_cpus=%d, max_t=%u, sanitizer=%d\n",
                isas.size(), isas.back().name, eff_topo.num_logical_cpus, max_t,
                under_sanitizer() ? 1 : 0);

    test_microkernels_and_wire_tails(isas);
    test_full_65537_configs(best_kt, eff_topo, max_t);
    test_spillover_131072_and_lowrate(best_kt, eff_topo, max_t);
    test_prepared_contracts_and_concurrency(best_kt);
    test_polish02_ccd_local_dispatch(best_kt, eff_topo, max_t);
    test_wire_vectors(isas);
    test_next_wave_nw2_nw6_nw7a(isas, best_kt, eff_topo, max_t);
    test_track3b_toom25_hookup(isas, eff_topo, max_t);
    test_wave1_c3a_c3b_c3c(isas, best_kt, eff_topo, max_t);
    test_cycle1_c3d_w2_and_non_gfni_shear(isas, best_kt, eff_topo, max_t);
    test_wave4_ch_t2_wide_nw6_2048(isas, best_kt, eff_topo, max_t);
    test_p0_r3_01_stack_lch_le8_1pass_zero_ws(isas, best_kt, eff_topo, max_t);
    test_wave4_r2_p0_and_philch16_boundary_differentials(isas, best_kt, eff_topo, max_t);

    std::printf("ALL QUOTIENT32 TESTS PASSED (%llu checks)!\n",
                static_cast<unsigned long long>(g_checks.load()));
    return 0;
}
