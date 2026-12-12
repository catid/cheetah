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
#include "core/codec_api.hpp"
#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"
#include "core/topology.hpp"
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
    const bool has_avx512_gfni = (det == CHEETAH_ISA_AVX512_GFNI);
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
    if (has_avx512_gfni) {
        out.push_back({"AVX512_GFNI", CHEETAH_ISA_AVX512_GFNI, &r2b32::r2b32_kernels_avx512_gfni()});
    }
# endif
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
                // Fast deterministic fill with non-uniform head/middle/tail words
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
        work.ptrs[0] = saved + 1u;
        CHECK(codec.execute_repair_plan(plan, work.ptrs.data(), S, empty_ws, nullptr) ==
              CodecStatus::UnalignedBuffer);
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

CheetahEngine parse_engine(const std::string& s) {
    if (s == "AUTO") return CHEETAH_ENGINE_AUTO;
    if (s == "DIRECT") return CHEETAH_ENGINE_DIRECT;
    if (s == "GF256_LCH") return CHEETAH_ENGINE_GF256_LCH;
    if (s == "TOWER_LCH_GF65536") return CHEETAH_ENGINE_TOWER_LCH;
    std::fprintf(stderr, "UNKNOWN wire_vectors.json engine: %s\n", s.c_str());
    CHECK(false);
    return CHEETAH_ENGINE_AUTO;
}

void test_wire_vectors(const std::vector<IsaEntry>& isas) {
    std::printf("[6/6] 11/11 Frozen Wire Vectors (tests/wire_vectors.json)...\n");
    const auto vecs = load_wire_vectors();
    for (const auto& isa : isas) {
        for (const auto& v : vecs) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = parse_engine(v.engine);
            opts.cpu_isa = isa.c_isa;
            opts.num_threads = 1u;

            CheetahPlan* plan = nullptr;
            CHECK(cheetah_plan_create(v.k, v.r, v.shard_bytes, &opts, &plan) == CHEETAH_SUCCESS);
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

            const size_t ws_bytes = cheetah_plan_workspace_bytes(plan, v.shard_bytes);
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
            CHECK(cheetah_plan_decode(plan, v.shard_bytes, orig_in.data(), rec_in.data(),
                                      rec_out.data(), ws.ptr, ws_bytes) == CHEETAH_SUCCESS);
            for (uint32_t i = 0u; i < e; ++i) {
                CHECK(std::memcmp(out_bufs.ptrs[i], shards.ptrs[erased_ids[i]], v.shard_bytes) == 0);
            }
            cheetah_plan_destroy(plan);
        }
    }
}

}  // namespace

int main() {
    CHECK(cheetah_init() == CHEETAH_SUCCESS);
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

    std::printf("ALL QUOTIENT32 TESTS PASSED (%llu checks)!\n",
                static_cast<unsigned long long>(g_checks.load()));
    return 0;
}
