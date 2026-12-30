// Exhaustive cross-ISA bit-exact differential test suite & #987 pinned A/B harness
// for Cheetah Phase 3 Track 4 (Portable Multi-ISA Backends: Scalar, SSSE3, AVX2,
// plain AVX-512F/BW/VL without GFNI, and ARM NEON).
//
// Default invocation (ctest): runs full cross-ISA bit-exact parity across:
//   - PortableKernelTable primitives (deinterleave/interleave, gf16_matmul across
//     M=1..12, K=1..35 incl. K=17/33 batch boundaries & S>512, fwht_mod65535_u16
//     incl. 0x8000/non-pow2 guards, fwht_mul_mod65535_u16)
//   - R2B32KernelTable (bary32_accum_{1..4}, bary32_accum_{1..4}_gf16sub on
//     S in {64, 128, 192, 320, 448, 4096} & cnt=1..17/37, formal_deriv_cantor_range n=1..8)
//   - ShardECKernelTable (ALL 21/21 functions across Scalar / SSSE3 / AVX2 / AVX512)
//   - PortableDirectGF256 & PortableDirectGF65536 (TRUE N>256 planar & interleaved,
//     M=1..10 & K=200/M=70 ed=68>64 sub-block + non-contiguous ep, XFER-12 e=1 P_0
//     present/erased non-col-0, RecoverAllErased/RecoverDataOnly, verify_fused,
//     encode_slice_zero_null, 1T & 4T PinnedThreadPool)
//   - PortableLCHGF256 & PortableTowerLCH (M=1, HighRate/LowRate, multi-block LR,
//     Spillover Cauchy & Spillover Mini-LCH HR/LR exercising XFER-14 SIMD FWHT,
//     dense FWHT, GL(8) conjugation, 1T & 4T MT)
//   - PortablePhiLCH32 (S in {64, 128, 192, 320, 4096}, 1T & 4T MT)
//   - Public C API cross-ISA parity vs CHEETAH_ISA_AUTO (encode/verify/decode/correct,
//     N<=256, N>256 Direct16 & TowerLCH, N>65536 PhiLCH32 S=192)
//
// Pass `--bench` (pinned via `taskset -c 48-55`) for #987 A/B timing numbers.

#include "cheetah.h"

#include <cstdio>
#include <cstdlib>
#include <vector>
#if defined(__aarch64__) && defined(__linux__)
# include <sys/prctl.h>
# ifndef PR_SVE_SET_VL
#  define PR_SVE_SET_VL 50
# endif
# ifndef PR_SVE_GET_VL
#  define PR_SVE_GET_VL 51
# endif
# ifndef PR_SVE_VL_LEN_MASK
#  define PR_SVE_VL_LEN_MASK 0xffff
# endif
#endif
// --- CHEETAH_2.0 test migration helpers (fail-closed on sizing errors) ---
namespace cheetah_test_v2 {
inline void require_sizing_ok(CheetahResult rc, int line) noexcept {
    if (rc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "PORTABLE SIZING FAILED at %s:%d (rc=%d)\n",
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


#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "core/cpu_caps.hpp"
#include "core/codec_api.hpp"
#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"
#include "core/topology.hpp"
#include "portable/portable_factory.hpp"
#include "portable/portable_kernels.hpp"
#include "regime2b/r2b32_kernel_table.hpp"
#include "shard_ec/shard_ec_kernels.hpp"

namespace cheetah_internal {
bool isa_is_available(CheetahCpuIsa isa) noexcept;
}  // namespace cheetah_internal

namespace {

using cheetah_core::CodecFamily;
using cheetah_core::CodecStatus;
using cheetah_core::CodecWorkspace;
using cheetah_core::DecodeMode;
using cheetah_core::IErasureCodec;
using cheetah_core::PinnedThreadPool;
using cheetah_core::PinningPolicy;
using cheetah_core::ScheduleConfig;
using cheetah_core::Tower32Twiddle;
using cheetah_core::TowerTwiddle;
using cheetah_core::Twiddle32Kind;
using cheetah_core::TwiddleKind;
using cheetah_core::kDefaultTowerAlpha;
static constexpr uint16_t kDefaultTowerBeta =
    static_cast<uint16_t>(static_cast<uint16_t>(kDefaultTowerAlpha) << 8u);
using cheetah_core::make_tower32_twiddle;
using cheetah_core::make_tower_twiddle;
using cheetah_core::portable::PortableKernelTable;
using cheetah_core::portable::get_portable_kernels_for_isa;
using cheetah_core::portable::make_portable_codec;
using cheetah_core::shard_ec::ShardECKernelTable;

static int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                              \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_failures;                                                                  \
            return;                                                                        \
        }                                                                                  \
    } while (0)

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    size_t size = 0u;

    AlignedBuf() = default;
    explicit AlignedBuf(size_t n) : size(n) {
        if (n > 0u) {
            ptr = static_cast<uint8_t*>(cheetah_alloc_aligned(n));
            if (!ptr) {
                std::fprintf(stderr, "FATAL: cheetah_alloc_aligned(%zu) failed\n", n);
                std::abort();
            }
            std::memset(ptr, 0, n);
        }
    }
    ~AlignedBuf() { cheetah_free_aligned(ptr); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), size(o.size) {
        o.ptr = nullptr;
        o.size = 0u;
    }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            cheetah_free_aligned(ptr);
            ptr = o.ptr;
            size = o.size;
            o.ptr = nullptr;
            o.size = 0u;
        }
        return *this;
    }
};

struct PlanGuard {
    CheetahPlan* plan = nullptr;
    PlanGuard() = default;
    ~PlanGuard() {
        if (plan) cheetah_plan_destroy(plan);
    }
    PlanGuard(const PlanGuard&) = delete;
    PlanGuard& operator=(const PlanGuard&) = delete;
};

struct Rng64 {
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    explicit Rng64(uint64_t seed) : s(seed ? seed : 0xCAFEBABE12345678ULL) {}
    uint64_t next() noexcept {
        uint64_t x = s;
        x ^= x << 13u;
        x ^= x >> 7u;
        x ^= x << 17u;
        s = x;
        return x;
    }
    void fill(uint8_t* p, size_t n) noexcept {
        size_t i = 0u;
        for (; i + 8u <= n; i += 8u) {
            const uint64_t v = next();
            std::memcpy(p + i, &v, 8u);
        }
        for (; i < n; ++i) p[i] = static_cast<uint8_t>(next());
    }
};

struct IsaEntry {
    CheetahCpuIsa isa;
    const PortableKernelTable* kt;
    const ShardECKernelTable* sec;
};

static const ShardECKernelTable* get_sec_for_portable_isa(CheetahCpuIsa isa) noexcept {
    switch (isa) {
        case CHEETAH_ISA_SCALAR:
            return &cheetah_core::shard_ec::get_shard_ec_kernels_scalar();
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        case CHEETAH_ISA_SSSE3:
            return &cheetah_core::shard_ec::get_shard_ec_kernels_ssse3();
        case CHEETAH_ISA_AVX2:
            return &cheetah_core::shard_ec::get_shard_ec_kernels_avx2();
# if defined(CHEETAH_HAS_AVX512_PORTABLE)
        case CHEETAH_ISA_AVX512:
            return &cheetah_core::shard_ec::get_shard_ec_kernels_avx512();
# endif
#endif
#if defined(CHEETAH_HAS_NEON) && (defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64))
        case CHEETAH_ISA_NEON:
            return &cheetah_core::shard_ec::get_shard_ec_kernels_neon_armv80();
# if defined(CHEETAH_HAS_ARM64_SHA3) && (defined(__aarch64__) || defined(_M_ARM64))
        case CHEETAH_ISA_NEON_SHA3:
            return cheetah_internal::arm64_has_sha3()
                       ? &cheetah_core::shard_ec::get_shard_ec_kernels_neon_sha3()
                       : nullptr;
# endif
# if defined(CHEETAH_HAS_ARM64_SVE2) && defined(__aarch64__)
        case CHEETAH_ISA_SVE2:
            return cheetah_internal::arm64_has_sve2()
                       ? &cheetah_core::shard_ec::get_shard_ec_kernels_sve2()
                       : nullptr;
# endif
#endif
        default:
            return nullptr;
    }
}

static bool isa_is_compiled_portable(CheetahCpuIsa isa) noexcept {
    switch (isa) {
        case CHEETAH_ISA_SCALAR:
            return true;
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        case CHEETAH_ISA_SSSE3:
        case CHEETAH_ISA_AVX2:
            return true;
# if defined(CHEETAH_HAS_AVX512_PORTABLE)
        case CHEETAH_ISA_AVX512:
            return true;
# endif
#endif
#if defined(CHEETAH_HAS_NEON) && (defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64))
        case CHEETAH_ISA_NEON:
            return true;
# if defined(CHEETAH_HAS_ARM64_SHA3) && (defined(__aarch64__) || defined(_M_ARM64))
        case CHEETAH_ISA_NEON_SHA3:
            return true;
# endif
# if defined(CHEETAH_HAS_ARM64_SVE2) && defined(__aarch64__)
        case CHEETAH_ISA_SVE2:
            return true;
# endif
#endif
        default:
            return false;
    }
}

static std::vector<IsaEntry> enumerate_live_portable_isas() {
    std::vector<IsaEntry> out;
    const CheetahCpuIsa candidates[] = {
        CHEETAH_ISA_SCALAR,
        CHEETAH_ISA_SSSE3,
        CHEETAH_ISA_AVX2,
        CHEETAH_ISA_AVX512,
        CHEETAH_ISA_NEON,
        CHEETAH_ISA_NEON_SHA3,
        CHEETAH_ISA_SVE2,
    };
    for (CheetahCpuIsa isa : candidates) {
        if (!cheetah_internal::isa_is_available(isa)) continue;
        const bool compiled = isa_is_compiled_portable(isa);
        const PortableKernelTable* kt = get_portable_kernels_for_isa(isa);
        const ShardECKernelTable* sec = get_sec_for_portable_isa(isa);
        if (compiled && (!kt || !sec || !kt->r2b32)) {
            std::fprintf(stderr, "FAIL: compiled+available portable ISA %d returned null table\n",
                         static_cast<int>(isa));
            ++g_failures;
            continue;
        }
        if (kt && sec && kt->r2b32) {
            out.push_back(IsaEntry{isa, kt, sec});
        }
    }
    if (out.empty() || out[0].isa != CHEETAH_ISA_SCALAR) {
        std::fprintf(stderr, "FAIL: Scalar reference backend must be isas[0]\n");
        ++g_failures;
    }
    for (size_t i = 0u; i < out.size(); ++i) {
        for (size_t j = i + 1u; j < out.size(); ++j) {
            if (std::strcmp(out[i].kt->isa_name, out[j].kt->isa_name) == 0) {
                std::fprintf(stderr, "FAIL: duplicate portable ISA name %s\n", out[i].kt->isa_name);
                ++g_failures;
            }
        }
    }
    return out;
}

// ============================================================================
// 1. Deinterleave / Interleave & Multi-Row GF(2^16) Matmul Differential Tests
// ============================================================================

static void test_deinterleave_and_gf16_matmul(const std::vector<IsaEntry>& isas) {
    Rng64 rng(0x1111222233334444ULL);
    const PortableKernelTable* ref = isas[0].kt;
    const size_t sizes[] = {64u, 128u, 192u, 320u, 512u, 1088u, 4096u};

    for (size_t sz : sizes) {
        AlignedBuf src(sz), ref_pl(sz), ref_il(sz);
        rng.fill(src.ptr, sz);
        ref->deinterleave_64B(ref_pl.ptr, src.ptr, sz);
        ref->interleave_64B(ref_il.ptr, ref_pl.ptr, sz);
        CHECK_TRUE(std::memcmp(src.ptr, ref_il.ptr, sz) == 0, "Scalar deinterleave/interleave roundtrip");

        for (size_t idx = 1u; idx < isas.size(); ++idx) {
            AlignedBuf got_pl(sz), got_il(sz);
            isas[idx].kt->deinterleave_64B(got_pl.ptr, src.ptr, sz);
            isas[idx].kt->interleave_64B(got_il.ptr, got_pl.ptr, sz);
            CHECK_TRUE(std::memcmp(ref_pl.ptr, got_pl.ptr, sz) == 0, "deinterleave_64B cross-ISA mismatch");
            CHECK_TRUE(std::memcmp(src.ptr, got_il.ptr, sz) == 0, "interleave_64B cross-ISA mismatch");
        }
    }

    // Explicit regression witness for K=17 (> kSrcBatch=16) planar->interleaved transition
    {
        constexpr uint32_t K = 17u;
        constexpr size_t S = 64u;
        std::vector<AlignedBuf> srcs(K);
        std::vector<const uint8_t*> sptrs(K);
        for (uint32_t j = 0u; j < K; ++j) {
            srcs[j] = AlignedBuf(S);
            sptrs[j] = srcs[j].ptr;
        }
        srcs[0].ptr[16] = 1u;  // planar symbol 16 low byte -> interleaved offset 32
        std::vector<TowerTwiddle> tw(K, make_tower_twiddle(1u, kDefaultTowerAlpha));
        for (const auto& entry : isas) {
            AlignedBuf dst(S);
            uint8_t* dp[1] = {dst.ptr};
            entry.kt->gf16_matmul(dp, 1u, 0u, sptrs.data(), K, 0u, tw.data(), S,
                                  /*src_planar=*/true, /*dst_planar=*/false, /*xor_acc=*/false);
            CHECK_TRUE(dst.ptr[32] == 1u, "gf16_matmul K=17 planar->interleaved witness");
            for (size_t b = 0u; b < S; ++b) {
                if (b != 32u) CHECK_TRUE(dst.ptr[b] == 0u, "gf16_matmul K=17 witness zero-elsewhere");
            }
        }
    }

    // Exhaustive gf16_matmul across M=1..12, K in {1, 5, 16, 17, 21, 33, 35},
    // all 4 (src_planar, dst_planar) x {false, true} xor_acc combinations, and S up to 1088 B (>512).
    const uint32_t m_vals[] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u};
    const uint32_t k_vals[] = {1u, 5u, 16u, 17u, 21u, 33u, 35u};
    const size_t m_sizes[] = {64u, 128u, 192u, 576u, 1088u};

    for (size_t sz : m_sizes) {
        for (uint32_t m : m_vals) {
            for (uint32_t k : k_vals) {
                if (sz > 192u && (m > 9u || (k > 17u && k != 33u))) continue;
                std::vector<AlignedBuf> srcs(k);
                std::vector<const uint8_t*> sptrs(k);
                for (uint32_t j = 0u; j < k; ++j) {
                    srcs[j] = AlignedBuf(sz + 64u);
                    rng.fill(srcs[j].ptr, sz + 64u);
                    sptrs[j] = srcs[j].ptr;
                }
                std::vector<TowerTwiddle> tw(static_cast<size_t>(m) * k);
                for (size_t i = 0u; i < tw.size(); ++i) {
                    uint16_t w = static_cast<uint16_t>(rng.next());
                    if ((i % 19u) == 0u) w = 0u;
                    else if ((i % 17u) == 0u) w = 1u;
                    else if ((i % 13u) == 0u) w = static_cast<uint16_t>(w & 0xFFu);
                    tw[i] = make_tower_twiddle(w, kDefaultTowerAlpha);
                }

                for (int sp = 0; sp < 2; ++sp) {
                    for (int dp = 0; dp < 2; ++dp) {
                        for (int xa = 0; xa < 2; ++xa) {
                            std::vector<AlignedBuf> init_dst(m);
                            for (uint32_t r = 0u; r < m; ++r) {
                                init_dst[r] = AlignedBuf(sz + 64u);
                                rng.fill(init_dst[r].ptr, sz + 64u);
                            }

                            std::vector<AlignedBuf> ref_dst(m);
                            std::vector<uint8_t*> ref_dptrs(m);
                            for (uint32_t r = 0u; r < m; ++r) {
                                ref_dst[r] = AlignedBuf(sz + 64u);
                                std::memcpy(ref_dst[r].ptr, init_dst[r].ptr, sz + 64u);
                                ref_dptrs[r] = ref_dst[r].ptr;
                            }
                            CHECK_TRUE(ref->gf16_matmul != nullptr, "Scalar gf16_matmul non-null");
                            ref->gf16_matmul(ref_dptrs.data(), m, 64u, sptrs.data(), k, 64u,
                                             tw.data(), sz, sp != 0, dp != 0, xa != 0);

                            for (size_t idx = 1u; idx < isas.size(); ++idx) {
                                CHECK_TRUE(isas[idx].kt->gf16_matmul != nullptr, "SIMD gf16_matmul non-null");
                                std::vector<AlignedBuf> got_dst(m);
                                std::vector<uint8_t*> got_dptrs(m);
                                for (uint32_t r = 0u; r < m; ++r) {
                                    got_dst[r] = AlignedBuf(sz + 64u);
                                    std::memcpy(got_dst[r].ptr, init_dst[r].ptr, sz + 64u);
                                    got_dptrs[r] = got_dst[r].ptr;
                                }
                                isas[idx].kt->gf16_matmul(got_dptrs.data(), m, 64u, sptrs.data(), k, 64u,
                                                          tw.data(), sz, sp != 0, dp != 0, xa != 0);
                                for (uint32_t r = 0u; r < m; ++r) {
                                    CHECK_TRUE(std::memcmp(ref_dst[r].ptr, got_dst[r].ptr, sz + 64u) == 0,
                                               "gf16_matmul cross-ISA mismatch");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    std::printf("  [PASS] deinterleave_64B / interleave_64B / gf16_matmul (%zu ISAs)\n", isas.size());
}

// ============================================================================
// 2. FWHT mod 65535 Differential & Edge-Case Tests (XFER-14)
// ============================================================================

static void test_fwht_mod65535(const std::vector<IsaEntry>& isas) {
    Rng64 rng(0x5555666677778888ULL);
    const PortableKernelTable* ref = isas[0].kt;
    const uint32_t ns[] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 1024u, 4096u, 8192u, 16384u};

    // Verify non-power-of-two guard is a safe no-op across every ISA
    for (uint32_t bad_n : {0u, 3u, 6u, 24u}) {
        std::vector<uint16_t> orig(std::max<uint32_t>(bad_n, 1u), 0x1234u);
        for (const auto& entry : isas) {
            std::vector<uint16_t> buf = orig;
            entry.kt->fwht_mod65535_u16(buf.data(), bad_n);
            CHECK_TRUE(buf == orig, "fwht non-pow2 guard no-op");
        }
    }

    for (uint32_t n : ns) {
        std::vector<uint16_t> orig(n), ker(n);
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t r = static_cast<uint32_t>(rng.next());
            switch (i & 7u) {
                case 0u: orig[i] = 0u; break;
                case 1u: orig[i] = 1u; break;
                case 2u: orig[i] = 32767u; break;
                case 3u: orig[i] = 32768u; break;  // 0x8000 signed-wrap corner!
                case 4u: orig[i] = 65534u; break;
                case 5u: orig[i] = 65535u; break;
                default: orig[i] = static_cast<uint16_t>(r % 65535u); break;
            }
            ker[i] = static_cast<uint16_t>((rng.next() & 7u) == 0u ? 65535u : (rng.next() % 65535u));
        }

        std::vector<uint16_t> ref_fwht = orig;
        std::vector<uint16_t> ref_mul = orig;
        CHECK_TRUE(ref->fwht_mod65535_u16 != nullptr, "Scalar fwht_mod65535_u16 non-null");
        CHECK_TRUE(ref->fwht_mul_mod65535_u16 != nullptr, "Scalar fwht_mul_mod65535_u16 non-null");
        ref->fwht_mod65535_u16(ref_fwht.data(), n);
        ref->fwht_mul_mod65535_u16(ref_mul.data(), ker.data(), n);

        // Verify all outputs are canonical in [0, 65534]
        for (uint32_t i = 0u; i < n; ++i) {
            CHECK_TRUE(ref_fwht[i] < 65535u, "fwht output canonical < 65535");
            CHECK_TRUE(ref_mul[i] < 65535u, "fwht_mul output canonical < 65535");
        }

        // Verify involution: FWHT(FWHT(x)) == n * x (mod 65535)
        std::vector<uint16_t> inv_check = ref_fwht;
        ref->fwht_mod65535_u16(inv_check.data(), n);
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t exp_val = (static_cast<uint32_t>(orig[i] % 65535u) * n) % 65535u;
            CHECK_TRUE(inv_check[i] == exp_val, "FWHT involution property");
        }

        for (size_t idx = 1u; idx < isas.size(); ++idx) {
            CHECK_TRUE(isas[idx].kt->fwht_mod65535_u16 != nullptr, "SIMD fwht non-null");
            CHECK_TRUE(isas[idx].kt->fwht_mul_mod65535_u16 != nullptr, "SIMD fwht_mul non-null");
            std::vector<uint16_t> got_fwht = orig;
            std::vector<uint16_t> got_mul = orig;
            isas[idx].kt->fwht_mod65535_u16(got_fwht.data(), n);
            isas[idx].kt->fwht_mul_mod65535_u16(got_mul.data(), ker.data(), n);
            CHECK_TRUE(got_fwht == ref_fwht, "fwht_mod65535_u16 cross-ISA mismatch");
            CHECK_TRUE(got_mul == ref_mul, "fwht_mul_mod65535_u16 cross-ISA mismatch");
        }
    }

    // Exhaustive corner pairs for fwht_mul_mod65535_u16
    const uint16_t corners[] = {0u, 1u, 2u, 255u, 256u, 32767u, 32768u, 65533u, 65534u, 65535u};
    constexpr uint32_t kNC = sizeof(corners) / sizeof(corners[0]);
    std::vector<uint16_t> ca(kNC * kNC), cb(kNC * kNC);
    for (uint32_t i = 0u; i < kNC; ++i) {
        for (uint32_t j = 0u; j < kNC; ++j) {
            ca[i * kNC + j] = corners[i];
            cb[i * kNC + j] = corners[j];
        }
    }
    std::vector<uint16_t> ref_c = ca;
    ref->fwht_mul_mod65535_u16(ref_c.data(), cb.data(), static_cast<uint32_t>(ca.size()));
    for (size_t i = 0u; i < ca.size(); ++i) {
        const uint32_t expected = (static_cast<uint32_t>(ca[i]) * static_cast<uint32_t>(cb[i])) % 65535u;
        CHECK_TRUE(ref_c[i] == expected, "fwht_mul corner exactness");
    }
    for (size_t idx = 1u; idx < isas.size(); ++idx) {
        std::vector<uint16_t> got_c = ca;
        isas[idx].kt->fwht_mul_mod65535_u16(got_c.data(), cb.data(), static_cast<uint32_t>(ca.size()));
        CHECK_TRUE(got_c == ref_c, "fwht_mul corner cross-ISA mismatch");
    }
    std::printf("  [PASS] fwht_mod65535_u16 & fwht_mul_mod65535_u16 (%zu ISAs)\n", isas.size());
}

// ============================================================================
// 3. R2B32 Barycentric Accumulators (GF32 + GF16-Subfield) & Formal Derivative
// ============================================================================

static void test_r2b32_barycentric(const std::vector<IsaEntry>& isas) {
    Rng64 rng(0xAAAABBBBCCCCDDDDULL);
    const auto* ref32 = isas[0].kt->r2b32;

    // Verify formal_deriv_cantor_range against row-by-row Cantor formal derivative oracle for n in {1, 2, 4, 8}
    // (specifically catching n == 1 zeroing row 0!)
    for (uint32_t dn : {1u, 2u, 4u, 8u}) {
        constexpr size_t stride = 192u;
        AlignedBuf init_slab(static_cast<size_t>(dn) * stride);
        rng.fill(init_slab.ptr, init_slab.size);
        AlignedBuf ref_row_slab(init_slab.size);
        for (uint32_t r = 0u; r < dn; ++r) {
            uint8_t* dst = ref_row_slab.ptr + static_cast<size_t>(r) * stride;
            std::memset(dst, 0, stride);
            for (uint32_t bit = 1u; bit < dn; bit <<= 1u) {
                if ((r & bit) == 0u) {
                    const uint8_t* src = init_slab.ptr + static_cast<size_t>(r | bit) * stride;
                    for (size_t b = 0u; b < stride; ++b) dst[b] ^= src[b];
                }
            }
        }
        for (const auto& entry : isas) {
            AlignedBuf got_rng(init_slab.size);
            std::memcpy(got_rng.ptr, init_slab.ptr, init_slab.size);
            entry.kt->r2b32->formal_deriv_cantor_range(got_rng.ptr, dn, stride, 0u, stride);
            CHECK_TRUE(std::memcmp(got_rng.ptr, ref_row_slab.ptr, init_slab.size) == 0,
                       "formal_deriv_cantor_range vs row mismatch");
        }
    }

    const size_t sizes[] = {64u, 128u, 192u, 320u, 448u, 4096u};
    const uint32_t counts[] = {1u, 2u, 3u, 4u, 7u, 11u, 16u, 17u, 37u};

    for (size_t sz : sizes) {
        for (uint32_t cnt : counts) {
            if (sz > 320u && (cnt > 17u || (cnt > 4u && cnt < 16u))) continue;
            std::vector<AlignedBuf> srcs(cnt);
            std::vector<const uint8_t*> sptrs(cnt);
            for (uint32_t j = 0u; j < cnt; ++j) {
                srcs[j] = AlignedBuf(sz);
                rng.fill(srcs[j].ptr, sz);
                sptrs[j] = srcs[j].ptr;
            }

            // Cover all 7 Twiddle32Kind variants explicitly!
            std::vector<Tower32Twiddle> tw32[4];
            std::vector<TowerTwiddle> tw16[4];
            for (int d = 0; d < 4; ++d) {
                tw32[d].resize(cnt);
                tw16[d].resize(cnt);
                for (uint32_t j = 0u; j < cnt; ++j) {
                    uint32_t w = static_cast<uint32_t>(rng.next());
                    switch ((j + static_cast<uint32_t>(d)) % 7u) {
                        case 0u: w = 0u; break;                                   // Zero
                        case 1u: w = 1u; break;                                   // One
                        case 2u: w = (w & 0xFFu) | 2u; break;                     // GF256
                        case 3u: w = (w & 0xFFFFu) | 0x0100u; break;              // GF65536
                        case 4u: w = ((w & 0xFFFFu) | 1u) << 16u; break;          // ImaginaryV
                        case 5u: { uint16_t v = static_cast<uint16_t>((w & 0xFFFFu) | 0x0201u);
                                   w = static_cast<uint32_t>(v) | (static_cast<uint32_t>(v) << 16u);
                                   break; }                                       // DiagonalV
                        default: w |= 0x01000200u; break;                         // General32
                    }
                    tw32[d][j] = make_tower32_twiddle(w, kDefaultTowerAlpha, kDefaultTowerBeta);
                    uint16_t w16 = static_cast<uint16_t>(rng.next());
                    if ((j % 5u) == 0u) w16 = 0u;
                    else if ((j % 5u) == 1u) w16 = 1u;
                    else if ((j % 5u) == 2u) w16 = static_cast<uint16_t>((w16 & 0xFFu) | 2u);
                    tw16[d][j] = make_tower_twiddle(w16, kDefaultTowerAlpha);
                }
            }

            // Test k_out = 1..4 for both full GF(2^32) bary32_accum_k and bary32_accum_k_gf16sub
            for (int first_batch = 0; first_batch < 2; ++first_batch) {
                const bool fb = (first_batch != 0);
                std::vector<AlignedBuf> init_d(4);
                for (int d = 0; d < 4; ++d) {
                    init_d[d] = AlignedBuf(sz);
                    rng.fill(init_d[d].ptr, sz);
                }

                for (int k_out = 1; k_out <= 4; ++k_out) {
                    std::vector<AlignedBuf> ref_d(static_cast<size_t>(k_out));
                    uint8_t* ref_ptrs[4]{};
                    for (int d = 0; d < k_out; ++d) {
                        ref_d[static_cast<size_t>(d)] = AlignedBuf(sz);
                        std::memcpy(ref_d[static_cast<size_t>(d)].ptr, init_d[static_cast<size_t>(d)].ptr, sz);
                        ref_ptrs[d] = ref_d[static_cast<size_t>(d)].ptr;
                    }
                    auto call_bary = [&](const cheetah_core::r2b32::R2B32KernelTable* rt, uint8_t** dp) {
                        if (k_out == 1) rt->bary32_accum_1(dp[0], sptrs.data(), tw32[0].data(), cnt, 0u, sz, fb, false);
                        else if (k_out == 2) rt->bary32_accum_2(dp[0], dp[1], sptrs.data(), tw32[0].data(), tw32[1].data(), cnt, 0u, sz, fb, false);
                        else if (k_out == 3) rt->bary32_accum_3(dp, sptrs.data(), tw32[0].data(), tw32[1].data(), tw32[2].data(), cnt, 0u, sz, fb, false);
                        else rt->bary32_accum_4(dp, sptrs.data(), tw32[0].data(), tw32[1].data(), tw32[2].data(), tw32[3].data(), cnt, 0u, sz, fb, false);
                    };
                    call_bary(ref32, ref_ptrs);

                    for (size_t idx = 1u; idx < isas.size(); ++idx) {
                        std::vector<AlignedBuf> got_d(static_cast<size_t>(k_out));
                        uint8_t* got_ptrs[4]{};
                        for (int d = 0; d < k_out; ++d) {
                            got_d[static_cast<size_t>(d)] = AlignedBuf(sz);
                            std::memcpy(got_d[static_cast<size_t>(d)].ptr, init_d[static_cast<size_t>(d)].ptr, sz);
                            got_ptrs[d] = got_d[static_cast<size_t>(d)].ptr;
                        }
                        call_bary(isas[idx].kt->r2b32, got_ptrs);
                        for (int d = 0; d < k_out; ++d) {
                            CHECK_TRUE(std::memcmp(ref_d[static_cast<size_t>(d)].ptr,
                                                   got_d[static_cast<size_t>(d)].ptr, sz) == 0,
                                       "bary32_accum_k cross-ISA mismatch");
                        }
                    }

                    // GF(2^16)-subfield bary32_accum_k_gf16sub vs promoted GF(2^32) reference
                    std::vector<Tower32Twiddle> prom32[4];
                    for (int d = 0; d < k_out; ++d) {
                        prom32[d].resize(cnt);
                        for (uint32_t j = 0u; j < cnt; ++j) {
                            Tower32Twiddle t{};
                            t.m0 = tw16[d][j];
                            t.m1 = TowerTwiddle{0u, 0u, 0u, TwiddleKind::Zero};
                            t.m2 = tw16[d][j];
                            switch (tw16[d][j].kind) {
                                case TwiddleKind::Zero:     t.kind = Twiddle32Kind::Zero; break;
                                case TwiddleKind::One:      t.kind = Twiddle32Kind::One; break;
                                case TwiddleKind::Subfield: t.kind = Twiddle32Kind::GF256; break;
                                default:                    t.kind = Twiddle32Kind::GF65536; break;
                            }
                            prom32[d][j] = t;
                        }
                    }
                    std::vector<AlignedBuf> ref_sub(static_cast<size_t>(k_out));
                    uint8_t* ref_sub_ptrs[4]{};
                    for (int d = 0; d < k_out; ++d) {
                        ref_sub[static_cast<size_t>(d)] = AlignedBuf(sz);
                        std::memcpy(ref_sub[static_cast<size_t>(d)].ptr, init_d[static_cast<size_t>(d)].ptr, sz);
                        ref_sub_ptrs[d] = ref_sub[static_cast<size_t>(d)].ptr;
                    }
                    if (k_out == 1) ref32->bary32_accum_1(ref_sub_ptrs[0], sptrs.data(), prom32[0].data(), cnt, 0u, sz, fb, false);
                    else if (k_out == 2) ref32->bary32_accum_2(ref_sub_ptrs[0], ref_sub_ptrs[1], sptrs.data(), prom32[0].data(), prom32[1].data(), cnt, 0u, sz, fb, false);
                    else if (k_out == 3) ref32->bary32_accum_3(ref_sub_ptrs, sptrs.data(), prom32[0].data(), prom32[1].data(), prom32[2].data(), cnt, 0u, sz, fb, false);
                    else ref32->bary32_accum_4(ref_sub_ptrs, sptrs.data(), prom32[0].data(), prom32[1].data(), prom32[2].data(), prom32[3].data(), cnt, 0u, sz, fb, false);

                    for (size_t idx = 0u; idx < isas.size(); ++idx) {
                        const auto* rt = isas[idx].kt->r2b32;
                        CHECK_TRUE(rt->bary32_accum_1_gf16sub != nullptr, "bary32_accum_1_gf16sub populated");
                        CHECK_TRUE(rt->bary32_accum_2_gf16sub != nullptr, "bary32_accum_2_gf16sub populated");
                        CHECK_TRUE(rt->bary32_accum_3_gf16sub != nullptr, "bary32_accum_3_gf16sub populated");
                        CHECK_TRUE(rt->bary32_accum_4_gf16sub != nullptr, "bary32_accum_4_gf16sub populated");
                        std::vector<AlignedBuf> got_s(static_cast<size_t>(k_out));
                        uint8_t* got_s_ptrs[4]{};
                        for (int d = 0; d < k_out; ++d) {
                            got_s[static_cast<size_t>(d)] = AlignedBuf(sz);
                            std::memcpy(got_s[static_cast<size_t>(d)].ptr, init_d[static_cast<size_t>(d)].ptr, sz);
                            got_s_ptrs[d] = got_s[static_cast<size_t>(d)].ptr;
                        }
                        if (k_out == 1) rt->bary32_accum_1_gf16sub(got_s_ptrs[0], sptrs.data(), tw16[0].data(), cnt, sz, fb, false);
                        else if (k_out == 2) rt->bary32_accum_2_gf16sub(got_s_ptrs[0], got_s_ptrs[1], sptrs.data(), tw16[0].data(), tw16[1].data(), cnt, sz, fb, false);
                        else if (k_out == 3) rt->bary32_accum_3_gf16sub(got_s_ptrs, sptrs.data(), tw16[0].data(), tw16[1].data(), tw16[2].data(), cnt, sz, fb, false);
                        else rt->bary32_accum_4_gf16sub(got_s_ptrs, sptrs.data(), tw16[0].data(), tw16[1].data(), tw16[2].data(), tw16[3].data(), cnt, sz, fb, false);

                        for (int d = 0; d < k_out; ++d) {
                            CHECK_TRUE(std::memcmp(ref_sub[static_cast<size_t>(d)].ptr,
                                                   got_s[static_cast<size_t>(d)].ptr, sz) == 0,
                                       "bary32_accum_k_gf16sub mismatch vs promoted GF32");
                        }
                    }
                }
            }
        }
    }
    std::printf("  [PASS] R2B32 bary32_accum_{1..4}, _gf16sub & formal_deriv (%zu ISAs)\n", isas.size());
}

// ============================================================================
// 3B. NW-5 (EXP-3 / S2) Tower-Native 5-Const-Mul 7-Pt Toom-2.5 GF(2^32) Tests
// ============================================================================

static void test_r2b32_toom7_many(const std::vector<IsaEntry>& isas) {
    Rng64 rng(0xE3B0C44298FC1C14ull);
    const cheetah_core::r2b32::R2B32KernelTable* ref32 = isas[0].kt->r2b32;

    // Collect all live R2B32 tables including AVX512_GFNI (if CPU supports it)
    struct R2B32Entry {
        const char* name;
        const cheetah_core::r2b32::R2B32KernelTable* rt;
    };
    std::vector<R2B32Entry> tables;
    for (const auto& e : isas) {
        tables.push_back(R2B32Entry{e.kt->isa_name, e.kt->r2b32});
    }
#if defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))
    if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI)) {
        tables.push_back(R2B32Entry{"AVX512_GFNI", &cheetah_core::r2b32::r2b32_kernels_avx512_gfni()});
    }
#endif

    // Verify all tables populate bary32_accum_many
    for (const auto& te : tables) {
        CHECK_TRUE(te.rt->bary32_accum_many != nullptr, "bary32_accum_many populated");
    }

    // Helper: pick all 7 Twiddle32Kind kinds deterministically
    auto make_diverse_w = [&](uint32_t idx) -> uint32_t {
        switch (idx % 11u) {
            case 0u: return 0u;  // Zero
            case 1u: return 1u;  // One
            case 2u: return static_cast<uint32_t>((rng.next() & 0xFEu) | 2u);  // GF256
            case 3u: return static_cast<uint32_t>(((rng.next() & 0xFFu) | 1u) << 8u) |
                            static_cast<uint32_t>(rng.next() & 0xFFu);  // GF65536
            case 4u: return static_cast<uint32_t>(((rng.next() & 0xFFFFu) | 1u) << 16u);  // ImaginaryV
            case 5u: {
                const uint32_t lo = static_cast<uint32_t>((rng.next() & 0xFFFFu) | 1u);
                return lo | (lo << 16u);  // DiagonalV
            }
            default: {
                uint32_t w = static_cast<uint32_t>(rng.next());
                if ((w >> 16u) == 0u) w |= 0x01010000u;
                if ((w & 0xFFFFu) == 0u || (w & 0xFFFFu) == (w >> 16u)) w ^= 0x000000A5u;
                return w;  // General32
            }
        }
    };

    // 1. Exhaustive sizes (every 512/256/128/64 tail combo), offsets, counts, k_out (incl. NR=6
    //    and len=64 with count>=16), first_batch={false,true}, nt_store={false,true}
    struct Toom7Case {
        size_t len;
        size_t off;
        uint32_t cnt;
        uint32_t k_out;
    };
    const Toom7Case cases[] = {
        {  64u,   0u,  0u,  1u},
        {  64u,  64u, 32u,  6u},  // 64B-only with count>=16 and NR=6 across all SIMD backends
        { 128u, 128u,  1u,  2u},
        { 192u,   0u,  2u,  3u},
        { 256u,  64u,  3u,  4u},
        { 320u, 128u, 15u,  5u},
        { 448u,   0u, 16u,  6u},  // NR=6 on 256+128+64 tail
        { 512u,  64u, 17u,  7u},
        { 576u, 128u, 24u,  8u},
        { 640u,   0u, 25u,  9u},
        {1408u,  64u, 32u, 16u},
        {1472u, 128u, 33u, 24u},
        {4160u,   0u, 33u,  6u},  // NR=6 above 3 KiB LinTw32 Toom-2.5 threshold (512*8+64)
        {4224u,  64u, 65u, 32u},  // 512*8+128 tail
        {4352u, 128u, 25u,  7u},  // 512*8+256 tail
        {4544u,   0u, 17u,  5u},  // 512*8+256+128+64 tail
    };

    for (size_t si = 0u; si < sizeof(cases) / sizeof(cases[0]); ++si) {
        const size_t len = cases[si].len;
        const size_t off = cases[si].off;
        const size_t buf_sz = off + len + 64u;  // extra guard bytes before off and after off+len
        const uint32_t cnt = cases[si].cnt;
        const uint32_t k_out = cases[si].k_out;

        std::vector<AlignedBuf> srcs(cnt);
        std::vector<const uint8_t*> sptrs(cnt);
        for (uint32_t j = 0u; j < cnt; ++j) {
            srcs[j] = AlignedBuf(buf_sz);
            rng.fill(srcs[j].ptr, buf_sz);
            sptrs[j] = srcs[j].ptr;
        }
        std::vector<std::vector<Tower32Twiddle>> tw_storage(k_out);
        std::vector<const Tower32Twiddle*> tw_ptrs(k_out);
        std::vector<std::vector<cheetah_core::r2b32::LinTw32>> ltw_storage(k_out);
        std::vector<const cheetah_core::r2b32::LinTw32*> ltw_ptrs(k_out);
        for (uint32_t r = 0u; r < k_out; ++r) {
            tw_storage[r].resize(cnt);
            ltw_storage[r].resize(cnt);
            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint32_t w = make_diverse_w(r * 131u + j * 17u + static_cast<uint32_t>(si));
                tw_storage[r][j] = cheetah_core::make_tower32_twiddle(w);
                ltw_storage[r][j] = cheetah_core::r2b32::make_lin_tw32(w);
            }
            tw_ptrs[r] = tw_storage[r].data();
            ltw_ptrs[r] = ltw_storage[r].data();
        }

        for (int fb_i = 0; fb_i < 2; ++fb_i) {
            const bool fb = (fb_i != 0);
            std::vector<AlignedBuf> init_d(k_out);
            for (uint32_t r = 0u; r < k_out; ++r) {
                init_d[r] = AlignedBuf(buf_sz);
                rng.fill(init_d[r].ptr, buf_sz);
            }
            // Scalar reference via ref32->bary32_accum_1
            std::vector<AlignedBuf> ref_d(k_out);
            for (uint32_t r = 0u; r < k_out; ++r) {
                ref_d[r] = AlignedBuf(buf_sz);
                std::memcpy(ref_d[r].ptr, init_d[r].ptr, buf_sz);
                ref32->bary32_accum_1(ref_d[r].ptr, sptrs.data(), tw_ptrs[r], cnt, off, len, fb, false);
            }

            for (const auto& te : tables) {
                for (int nt_i = 0; nt_i < (te.rt->has_nt_stores ? 2 : 1); ++nt_i) {
                    const bool nt = (nt_i != 0);
                    std::vector<AlignedBuf> got_d(k_out);
                    std::vector<uint8_t*> dptrs(k_out);
                    for (uint32_t r = 0u; r < k_out; ++r) {
                        got_d[r] = AlignedBuf(buf_sz);
                        std::memcpy(got_d[r].ptr, init_d[r].ptr, buf_sz);
                        dptrs[r] = got_d[r].ptr;
                    }
                    te.rt->bary32_accum_many(k_out, dptrs.data(), sptrs.data(), tw_ptrs.data(),
                                             cnt, off, len, fb, nt);
                    if (nt) te.rt->sfence();
                    for (uint32_t r = 0u; r < k_out; ++r) {
                        CHECK_TRUE(std::memcmp(ref_d[r].ptr, got_d[r].ptr, buf_sz) == 0,
                                   "bary32_accum_many cross-ISA mismatch (incl. guard bytes)");
                    }
                }
                // Also test LinTw32 bary32_accum_many_lin when available (off == 0 slice)
                if (te.rt->loc_ops != nullptr && te.rt->loc_ops->bary32_accum_many_lin != nullptr) {
                    std::vector<const uint8_t*> sptrs_off(cnt);
                    for (uint32_t j = 0u; j < cnt; ++j) sptrs_off[j] = sptrs[j] + off;
                    for (int nt_i = 0; nt_i < 2; ++nt_i) {
                        const bool nt = (nt_i != 0);
                        std::vector<AlignedBuf> got_d(k_out);
                        std::vector<uint8_t*> dptrs_off(k_out);
                        for (uint32_t r = 0u; r < k_out; ++r) {
                            got_d[r] = AlignedBuf(buf_sz);
                            std::memcpy(got_d[r].ptr, init_d[r].ptr, buf_sz);
                            dptrs_off[r] = got_d[r].ptr + off;
                        }
                        te.rt->loc_ops->bary32_accum_many_lin(
                            k_out, dptrs_off.data(), sptrs_off.data(), ltw_ptrs.data(), cnt, len, fb, nt);
                        if (nt) te.rt->sfence();
                        for (uint32_t r = 0u; r < k_out; ++r) {
                            CHECK_TRUE(std::memcmp(ref_d[r].ptr, got_d[r].ptr, buf_sz) == 0,
                                       "bary32_accum_many_lin mismatch");
                        }
                    }
                }
            }
        }
    }

    // 2. Chunk-boundary stress (count = 257 > kChunk=240/256) + unaligned nt_store dst (+32B)
    //    + prefix/suffix guard verification (32B before + 32B after)
    //    + non-vacuous overwrite poisoning (~ref_d) before EVERY call
    //    + BOTH first_batch = true and first_batch = false
    //    + direct bary32_accum_{3,4} at count=257 (hitting AVX512/AVX2 Toom-2.5 fast path)
    //    + adversarial valid irreducible non-default towers:
    //        adv=0: pure default (0x20, 0x2000)
    //        adv=1: alternate alpha (0x22, 0x2000) at chunk-0 boundaries j=239 & j=255
    //        adv=2: alternate beta  (0x20, 0x2001) at chunk-1 boundaries j=240 & j=256
    //        adv=3: mixed (0x22, 0x2001) for j >= 250
    //        adv=4: full custom-tower chunk (0x22, 0x2001) for all j in [0, 257)
    {
        constexpr uint32_t cnt = 257u;
        constexpr uint32_t k_out = 9u;   // 8 + 1 remainder
        constexpr size_t len = 4160u;    // 8 * 512 + 64 tail (above 3 KiB LinTw32 Toom-2.5 threshold!)
        constexpr size_t kGuard = 32u;
        constexpr size_t buf_sz = len + 2u * kGuard;  // 32B prefix + len payload + 32B suffix
        std::vector<AlignedBuf> srcs(cnt);
        std::vector<const uint8_t*> sptrs(cnt);
        for (uint32_t j = 0u; j < cnt; ++j) {
            srcs[j] = AlignedBuf(len);
            rng.fill(srcs[j].ptr, len);
            sptrs[j] = srcs[j].ptr;
        }
        auto prepare_dst = [&](uint8_t* dst, const uint8_t* init_buf, const uint8_t* ref_buf,
                               bool fb) noexcept {
            std::memcpy(dst, init_buf, buf_sz);
            if (fb) {
                // Actively poison payload with bitwise complement of expected output so any
                // no-op or partial-write bug cannot vacuously pass!
                for (size_t i = kGuard; i < kGuard + len; ++i) {
                    dst[i] = static_cast<uint8_t>(~ref_buf[i]);
                }
            }
        };

        for (int adv = 0; adv < 5; ++adv) {
            std::vector<std::vector<Tower32Twiddle>> tw_s(k_out);
            std::vector<const Tower32Twiddle*> tw_p(k_out);
            std::vector<std::vector<cheetah_core::r2b32::LinTw32>> ltw_s(k_out);
            std::vector<const cheetah_core::r2b32::LinTw32*> ltw_p(k_out);
            for (uint32_t r = 0u; r < k_out; ++r) {
                tw_s[r].resize(cnt);
                ltw_s[r].resize(cnt);
                for (uint32_t j = 0u; j < cnt; ++j) {
                    uint32_t w = make_diverse_w(r * 97u + j * 13u + 5u + static_cast<uint32_t>(adv));
                    uint8_t a = cheetah_core::kDefaultTowerAlpha;
                    uint16_t b = cheetah_core::kDefaultTower32Beta;
                    bool is_custom = false;
                    if (adv == 1 && (j == 239u || j == 255u)) {
                        a = uint8_t{0x22u};
                        is_custom = true;
                    } else if (adv == 2 && (j == 240u || j == 256u)) {
                        b = uint16_t{0x2001u};
                        is_custom = true;
                    } else if (adv == 3 && j >= 250u) {
                        a = uint8_t{0x22u};
                        b = uint16_t{0x2001u};
                        is_custom = true;
                    } else if (adv == 4) {
                        a = uint8_t{0x22u};
                        b = uint16_t{0x2001u};
                        is_custom = true;
                    }
                    if (is_custom) {
                        // Force non-subfield GF(2^32) weight so custom tower operator genuinely differs
                        w |= 0x03050701u;
                    }
                    tw_s[r][j] = cheetah_core::make_tower32_twiddle(w, a, b);
                    ltw_s[r][j] = cheetah_core::r2b32::make_lin_tw32(w, a, b);
                }
                tw_p[r] = tw_s[r].data();
                ltw_p[r] = ltw_s[r].data();
            }

            for (int fb_i = 0; fb_i < 2; ++fb_i) {
                const bool fb = (fb_i != 0);
                // Keep runtime crisp: test both fb on adv=0,1,2,4 (all boundary/full cases)
                if (adv == 3 && !fb) continue;

                std::vector<AlignedBuf> init_d(k_out);
                std::vector<AlignedBuf> ref_d(k_out);
                for (uint32_t r = 0u; r < k_out; ++r) {
                    init_d[r] = AlignedBuf(buf_sz);
                    rng.fill(init_d[r].ptr, buf_sz);
                    ref_d[r] = AlignedBuf(buf_sz);
                    std::memcpy(ref_d[r].ptr, init_d[r].ptr, buf_sz);
                    ref32->bary32_accum_1(ref_d[r].ptr + kGuard, sptrs.data(), tw_p[r],
                                          cnt, 0u, len, fb, false);
                }
                for (const auto& te : tables) {
                    std::vector<AlignedBuf> got_d(k_out);
                    std::vector<uint8_t*> dptrs(k_out);
                    for (uint32_t r = 0u; r < k_out; ++r) {
                        got_d[r] = AlignedBuf(buf_sz);
                        prepare_dst(got_d[r].ptr, init_d[r].ptr, ref_d[r].ptr, fb);
                        dptrs[r] = got_d[r].ptr + kGuard;  // +32B (non-64B-aligned) to stress nt_store!
                    }
                    te.rt->bary32_accum_many(k_out, dptrs.data(), sptrs.data(), tw_p.data(),
                                             cnt, 0u, len, fb, te.rt->has_nt_stores);
                    if (te.rt->has_nt_stores) te.rt->sfence();
                    for (uint32_t r = 0u; r < k_out; ++r) {
                        CHECK_TRUE(std::memcmp(ref_d[r].ptr, got_d[r].ptr, buf_sz) == 0,
                                   adv ? "bary32_accum_many non-default tower/guard mismatch"
                                       : "bary32_accum_many count=257 unaligned nt_store/guard mismatch");
                    }

                    // Direct bary32_accum_3 and bary32_accum_4 at count=257 (re-poisoned + guarded!)
                    uint8_t* dp4[4]{};
                    std::vector<AlignedBuf> g4(4);
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        g4[r] = AlignedBuf(buf_sz);
                        prepare_dst(g4[r].ptr, init_d[r].ptr, ref_d[r].ptr, fb);
                        dp4[r] = g4[r].ptr + kGuard;
                    }
                    te.rt->bary32_accum_3(dp4, sptrs.data(), tw_p[0], tw_p[1], tw_p[2],
                                          cnt, 0u, len, fb, false);
                    for (uint32_t r = 0u; r < 3u; ++r) {
                        CHECK_TRUE(std::memcmp(ref_d[r].ptr, g4[r].ptr, buf_sz) == 0,
                                   "bary32_accum_3 count=257/guard mismatch");
                    }
                    // Explicitly re-poison g4[0..3] before bary32_accum_4 (non-vacuous overwrite!)
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        prepare_dst(g4[r].ptr, init_d[r].ptr, ref_d[r].ptr, fb);
                        dp4[r] = g4[r].ptr + kGuard;
                    }
                    te.rt->bary32_accum_4(dp4, sptrs.data(), tw_p[0], tw_p[1], tw_p[2], tw_p[3],
                                          cnt, 0u, len, fb, false);
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        CHECK_TRUE(std::memcmp(ref_d[r].ptr, g4[r].ptr, buf_sz) == 0,
                                   "bary32_accum_4 count=257/guard mismatch");
                    }

                    // Explicitly re-poison got_d before bary32_accum_many_lin (non-vacuous!)
                    if (te.rt->loc_ops != nullptr && te.rt->loc_ops->bary32_accum_many_lin != nullptr) {
                        for (uint32_t r = 0u; r < k_out; ++r) {
                            prepare_dst(got_d[r].ptr, init_d[r].ptr, ref_d[r].ptr, fb);
                            dptrs[r] = got_d[r].ptr + kGuard;
                        }
                        te.rt->loc_ops->bary32_accum_many_lin(
                            k_out, dptrs.data(), sptrs.data(), ltw_p.data(), cnt, len, fb, true);
                        te.rt->sfence();
                        for (uint32_t r = 0u; r < k_out; ++r) {
                            CHECK_TRUE(std::memcmp(ref_d[r].ptr, got_d[r].ptr, buf_sz) == 0,
                                       "bary32_accum_many_lin count=257/fallback/guard mismatch");
                        }
                    }
                }
            }
        }
    }
    std::printf("  [PASS] NW-5 Toom-2.5 bary32_accum_many/_lin & non-default tower guard (%zu ISAs)\n", tables.size());
}

// ============================================================================
// 4. ShardECKernelTable ALL-21-Function Cross-ISA Differential Tests
// ============================================================================

static void test_shard_ec_tables(const std::vector<IsaEntry>& isas) {
    Rng64 rng(0x13579BDF2468ACE0ULL);
    const ShardECKernelTable* ref = isas[0].sec;
    const size_t sizes[] = {64u, 128u, 192u, 320u, 1024u};

    // Verify all 24 function slots are populated on every live ISA
    for (const auto& entry : isas) {
        const ShardECKernelTable* g = entry.sec;
        CHECK_TRUE(g->or_reduce && g->xor_and_or_reduce && g->xor_cmp_or_reduce, "sec reduce slots");
        CHECK_TRUE(g->mem_xor && g->mem_xor3, "sec mem_xor slots");
        CHECK_TRUE(g->first_nonzero_lane_gf8 && g->first_nonzero_lane_gf16 && g->first_nonzero_lane_gf32, "sec fnz slots");
        CHECK_TRUE(g->first_diff_lane_gf8 && g->first_diff_lane_gf16 && g->first_diff_lane_gf32, "sec fdiff slots");
        CHECK_TRUE(g->project_dot_gf8 && g->project_dot_gf16 && g->project_dot_gf32, "sec dot slots");
        CHECK_TRUE(g->scale_gf8 && g->scale_gf16 && g->scale_gf32 && g->scale_gf32_interleaved, "sec scale slots");
        CHECK_TRUE(g->pointwise_mul_gf8 && g->pointwise_mul_gf16 && g->pointwise_mul_gf32, "sec pw slots");
        CHECK_TRUE(g->scale_xor_cmp_gf8 && g->scale_xor_cmp_gf16 && g->scale_xor_cmp_gf32,
                   "sec scale_xor_cmp slots");
    }

    for (size_t sz : sizes) {
        AlignedBuf a(sz), b(sz), z(sz), w0(sz), w1(sz), w2(sz), w3(sz);
        rng.fill(a.ptr, sz);
        rng.fill(b.ptr, sz);
        rng.fill(w0.ptr, sz);
        rng.fill(w1.ptr, sz);
        rng.fill(w2.ptr, sz);
        rng.fill(w3.ptr, sz);
        const uint8_t* wcols[4] = {w0.ptr, w1.ptr, w2.ptr, w3.ptr};

        // 1-5: or_reduce, xor_cmp_or_reduce, xor_and_or_reduce (equal, 1-byte-diff, random, null), mem_xor, mem_xor3
        const uint8_t ref_or = ref->or_reduce(a.ptr, sz);
        const uint8_t ref_cmp = ref->xor_cmp_or_reduce(a.ptr, b.ptr, sz);
        AlignedBuf ref_xao(sz), ref_x1(sz), ref_x3(sz);
        std::memcpy(ref_xao.ptr, a.ptr, sz);
        const uint8_t ref_xao_r = ref->xor_and_or_reduce(ref_xao.ptr, b.ptr, sz);
        std::memcpy(ref_x1.ptr, a.ptr, sz);
        ref->mem_xor(ref_x1.ptr, b.ptr, sz);
        ref->mem_xor3(ref_x3.ptr, a.ptr, b.ptr, sz);

        AlignedBuf one_diff(sz);
        std::memcpy(one_diff.ptr, a.ptr, sz);
        one_diff.ptr[sz - 1u] ^= 0x42u;

        for (const auto& entry : isas) {
            const ShardECKernelTable* g = entry.sec;
            CHECK_TRUE(g->or_reduce(z.ptr, sz) == 0u, "sec.or_reduce zero");
            CHECK_TRUE(g->or_reduce(a.ptr, sz) == ref_or, "sec.or_reduce mismatch");
            CHECK_TRUE(g->xor_cmp_or_reduce(a.ptr, a.ptr, sz) == 0u, "sec.xor_cmp equal");
            CHECK_TRUE(g->xor_cmp_or_reduce(a.ptr, one_diff.ptr, sz) == 0x42u, "sec.xor_cmp 1-byte diff");
            CHECK_TRUE(g->xor_cmp_or_reduce(a.ptr, b.ptr, sz) == ref_cmp, "sec.xor_cmp mismatch");

            AlignedBuf eq_buf(sz), d1_buf(sz), rnd_buf(sz), null_buf(sz), mx_buf(sz), mx3_buf(sz);
            std::memcpy(eq_buf.ptr, a.ptr, sz);
            CHECK_TRUE(g->xor_and_or_reduce(eq_buf.ptr, a.ptr, sz) == 0u, "sec.xor_and_or_reduce equal ret");
            CHECK_TRUE(std::memcmp(eq_buf.ptr, z.ptr, sz) == 0, "sec.xor_and_or_reduce equal zeroed");
            std::memcpy(d1_buf.ptr, a.ptr, sz);
            CHECK_TRUE(g->xor_and_or_reduce(d1_buf.ptr, one_diff.ptr, sz) == 0x42u, "sec.xor_and_or_reduce 1-diff");
            std::memcpy(null_buf.ptr, a.ptr, sz);
            CHECK_TRUE(g->xor_and_or_reduce(null_buf.ptr, nullptr, sz) == ref_or, "sec.xor_and_or_reduce null src");
            std::memcpy(rnd_buf.ptr, a.ptr, sz);
            CHECK_TRUE(g->xor_and_or_reduce(rnd_buf.ptr, b.ptr, sz) == ref_xao_r, "sec.xor_and_or_reduce rnd ret");
            CHECK_TRUE(std::memcmp(rnd_buf.ptr, ref_xao.ptr, sz) == 0, "sec.xor_and_or_reduce rnd buf");

            std::memcpy(mx_buf.ptr, a.ptr, sz);
            g->mem_xor(mx_buf.ptr, b.ptr, sz);
            CHECK_TRUE(std::memcmp(mx_buf.ptr, ref_x1.ptr, sz) == 0, "sec.mem_xor mismatch");
            g->mem_xor3(mx3_buf.ptr, a.ptr, b.ptr, sz);
            CHECK_TRUE(std::memcmp(mx3_buf.ptr, ref_x3.ptr, sz) == 0, "sec.mem_xor3 mismatch");
        }

        // 6-11: first_nonzero_lane_gf{8,16,32} & first_diff_lane_gf{8,16,32}
        // Check all-zero / equal -> ~size_t{0} AND single-byte probes across full packets + 64B tail!
        constexpr size_t kNotFound = ~size_t{0u};
        for (const auto& entry : isas) {
            const ShardECKernelTable* g = entry.sec;
            CHECK_TRUE(g->first_nonzero_lane_gf8(z.ptr, sz) == kNotFound, "fnz8 all-zero");
            CHECK_TRUE(g->first_nonzero_lane_gf16(z.ptr, sz, true) == kNotFound, "fnz16 pl all-zero");
            CHECK_TRUE(g->first_nonzero_lane_gf16(z.ptr, sz, false) == kNotFound, "fnz16 il all-zero");
            CHECK_TRUE(g->first_nonzero_lane_gf32(z.ptr, sz) == kNotFound, "fnz32 all-zero");
            CHECK_TRUE(g->first_diff_lane_gf8(a.ptr, a.ptr, sz) == kNotFound, "fdiff8 equal");
            CHECK_TRUE(g->first_diff_lane_gf16(a.ptr, a.ptr, sz, true) == kNotFound, "fdiff16 pl equal");
            CHECK_TRUE(g->first_diff_lane_gf16(a.ptr, a.ptr, sz, false) == kNotFound, "fdiff16 il equal");
            CHECK_TRUE(g->first_diff_lane_gf32(a.ptr, a.ptr, sz) == kNotFound, "fdiff32 equal");
        }
        std::vector<size_t> byte_probes = {0u, 1u, 15u, 16u, 31u, 32u, 47u, 48u, 63u, sz - 1u};
        if (sz >= 192u) {
            // Explicitly probe the 64B quarter-lane GF32 tail bytes [full128 + 0..63] (lanes 32..47)!
            const size_t tail = sz & ~size_t{127u};
            byte_probes.push_back(tail + 0u);
            byte_probes.push_back(tail + 15u);
            byte_probes.push_back(tail + 16u);
            byte_probes.push_back(tail + 31u);
            byte_probes.push_back(tail + 32u);
            byte_probes.push_back(tail + 47u);
            byte_probes.push_back(tail + 48u);
            byte_probes.push_back(tail + 63u);
        }
        for (size_t bp : byte_probes) {
            if (bp >= sz) continue;
            AlignedBuf nz(sz), df(sz);
            nz.ptr[bp] = 0x80u;
            std::memcpy(df.ptr, a.ptr, sz);
            df.ptr[bp] ^= 0x01u;
            const size_t r_fnz8 = ref->first_nonzero_lane_gf8(nz.ptr, sz);
            const size_t r_fnz16_pl = ref->first_nonzero_lane_gf16(nz.ptr, sz, true);
            const size_t r_fnz16_il = ref->first_nonzero_lane_gf16(nz.ptr, sz, false);
            const size_t r_fnz32 = ref->first_nonzero_lane_gf32(nz.ptr, sz);
            const size_t r_fd8 = ref->first_diff_lane_gf8(a.ptr, df.ptr, sz);
            const size_t r_fd16_pl = ref->first_diff_lane_gf16(a.ptr, df.ptr, sz, true);
            const size_t r_fd16_il = ref->first_diff_lane_gf16(a.ptr, df.ptr, sz, false);
            const size_t r_fd32 = ref->first_diff_lane_gf32(a.ptr, df.ptr, sz);
            CHECK_TRUE(r_fnz8 == bp && r_fd8 == bp, "fnz8/fdiff8 exact byte");
            CHECK_TRUE(r_fnz16_il == bp / 2u && r_fd16_il == bp / 2u, "fnz16/fdiff16 il exact lane");
            CHECK_TRUE(r_fnz16_pl != kNotFound && r_fnz16_pl == r_fd16_pl, "fnz16/fdiff16 pl exact lane");
            CHECK_TRUE(r_fnz32 != kNotFound && r_fnz32 == r_fd32, "fnz32/fdiff32 exact lane");
            for (size_t idx = 1u; idx < isas.size(); ++idx) {
                const ShardECKernelTable* g = isas[idx].sec;
                CHECK_TRUE(g->first_nonzero_lane_gf8(nz.ptr, sz) == r_fnz8, "fnz8 cross-ISA");
                CHECK_TRUE(g->first_nonzero_lane_gf16(nz.ptr, sz, true) == r_fnz16_pl, "fnz16 pl cross-ISA");
                CHECK_TRUE(g->first_nonzero_lane_gf16(nz.ptr, sz, false) == r_fnz16_il, "fnz16 il cross-ISA");
                CHECK_TRUE(g->first_nonzero_lane_gf32(nz.ptr, sz) == r_fnz32, "fnz32 cross-ISA");
                CHECK_TRUE(g->first_diff_lane_gf8(a.ptr, df.ptr, sz) == r_fd8, "fdiff8 cross-ISA");
                CHECK_TRUE(g->first_diff_lane_gf16(a.ptr, df.ptr, sz, true) == r_fd16_pl, "fdiff16 pl cross-ISA");
                CHECK_TRUE(g->first_diff_lane_gf16(a.ptr, df.ptr, sz, false) == r_fd16_il, "fdiff16 il cross-ISA");
                CHECK_TRUE(g->first_diff_lane_gf32(a.ptr, df.ptr, sz) == r_fd32, "fdiff32 cross-ISA");
            }
        }

        // 12-14: project_dot_gf{8,16,32} across num_cols in {1, 2, 3, 4}, BOTH zero & non-zero acc_out
        for (uint32_t nc = 1u; nc <= 4u; ++nc) {
            for (int init_nz = 0; init_nz < 2; ++init_nz) {
                uint8_t init8[4]{}, ref_d8[4]{};
                uint16_t init16[4]{}, ref_d16_pl[4]{}, ref_d16_il[4]{}, ref_d16_odd[4]{};
                uint32_t init32[4]{}, ref_d32[4]{};
                if (init_nz) {
                    for (uint32_t c = 0u; c < nc; ++c) {
                        init8[c] = static_cast<uint8_t>(0x31u + c * 19u);
                        init16[c] = static_cast<uint16_t>(0xA105u + c * 0x1311u);
                        init32[c] = 0x12345678u + c * 0x11111111u;
                    }
                }
                std::memcpy(ref_d8, init8, sizeof(init8));
                std::memcpy(ref_d16_pl, init16, sizeof(init16));
                std::memcpy(ref_d16_il, init16, sizeof(init16));
                std::memcpy(ref_d16_odd, init16, sizeof(init16));
                std::memcpy(ref_d32, init32, sizeof(init32));
                ref->project_dot_gf8(a.ptr, wcols, nc, sz, ref_d8);
                ref->project_dot_gf16(a.ptr, wcols, nc, sz, kDefaultTowerAlpha, true, ref_d16_pl);
                ref->project_dot_gf16(a.ptr, wcols, nc, sz, kDefaultTowerAlpha, false, ref_d16_il);
                ref->project_dot_gf16(a.ptr, wcols, nc, sz - 14u, kDefaultTowerAlpha, false, ref_d16_odd);
                ref->project_dot_gf32(a.ptr, wcols, nc, sz, kDefaultTowerAlpha, kDefaultTowerBeta, ref_d32);

                for (size_t idx = 1u; idx < isas.size(); ++idx) {
                    const ShardECKernelTable* g = isas[idx].sec;
                    uint8_t gd8[4];
                    uint16_t gd16_pl[4], gd16_il[4], gd16_odd[4];
                    uint32_t gd32[4];
                    std::memcpy(gd8, init8, sizeof(init8));
                    std::memcpy(gd16_pl, init16, sizeof(init16));
                    std::memcpy(gd16_il, init16, sizeof(init16));
                    std::memcpy(gd16_odd, init16, sizeof(init16));
                    std::memcpy(gd32, init32, sizeof(init32));
                    g->project_dot_gf8(a.ptr, wcols, nc, sz, gd8);
                    g->project_dot_gf16(a.ptr, wcols, nc, sz, kDefaultTowerAlpha, true, gd16_pl);
                    g->project_dot_gf16(a.ptr, wcols, nc, sz, kDefaultTowerAlpha, false, gd16_il);
                    g->project_dot_gf16(a.ptr, wcols, nc, sz - 14u, kDefaultTowerAlpha, false, gd16_odd);
                    g->project_dot_gf32(a.ptr, wcols, nc, sz, kDefaultTowerAlpha, kDefaultTowerBeta, gd32);
                    CHECK_TRUE(std::memcmp(gd8, ref_d8, nc) == 0, "sec.project_dot_gf8 mismatch");
                    CHECK_TRUE(std::memcmp(gd16_pl, ref_d16_pl, nc * 2u) == 0, "sec.project_dot_gf16 pl mismatch");
                    CHECK_TRUE(std::memcmp(gd16_il, ref_d16_il, nc * 2u) == 0, "sec.project_dot_gf16 il mismatch");
                    CHECK_TRUE(std::memcmp(gd16_odd, ref_d16_odd, nc * 2u) == 0, "sec.project_dot_gf16 odd mismatch");
                    CHECK_TRUE(std::memcmp(gd32, ref_d32, nc * 4u) == 0, "sec.project_dot_gf32 mismatch");
                }
            }
        }

        // 15-18: scale_gf{8,16,32,32_interleaved} across xor_acc in {false, true} & c in {0, 1, sub, general}
        const uint8_t c8_vals[] = {0u, 1u, 0xA7u};
        const uint16_t c16_vals[] = {0u, 1u, 0x00A7u, 0x3B91u};
        const uint32_t c32_vals[] = {0u, 1u, 0x000000A7u, 0x00003B91u, 0x8F21C409u};
        for (int xa = 0; xa < 2; ++xa) {
            const bool xacc = (xa != 0);
            for (uint8_t c8 : c8_vals) {
                AlignedBuf ref_o(sz);
                std::memcpy(ref_o.ptr, b.ptr, sz);
                ref->scale_gf8(ref_o.ptr, a.ptr, sz, c8, xacc);
                for (size_t idx = 1u; idx < isas.size(); ++idx) {
                    AlignedBuf got_o(sz);
                    std::memcpy(got_o.ptr, b.ptr, sz);
                    isas[idx].sec->scale_gf8(got_o.ptr, a.ptr, sz, c8, xacc);
                    CHECK_TRUE(std::memcmp(got_o.ptr, ref_o.ptr, sz) == 0, "sec.scale_gf8 mismatch");
                }
            }
            for (uint16_t c16 : c16_vals) {
                for (int pl = 0; pl < 2; ++pl) {
                    AlignedBuf ref_o(sz);
                    std::memcpy(ref_o.ptr, b.ptr, sz);
                    ref->scale_gf16(ref_o.ptr, a.ptr, sz, c16, kDefaultTowerAlpha, pl != 0, xacc);
                    for (size_t idx = 1u; idx < isas.size(); ++idx) {
                        AlignedBuf got_o(sz);
                        std::memcpy(got_o.ptr, b.ptr, sz);
                        isas[idx].sec->scale_gf16(got_o.ptr, a.ptr, sz, c16, kDefaultTowerAlpha, pl != 0, xacc);
                        CHECK_TRUE(std::memcmp(got_o.ptr, ref_o.ptr, sz) == 0, "sec.scale_gf16 mismatch");
                    }
                }
            }
            for (uint32_t c32 : c32_vals) {
                AlignedBuf ref_p(sz), ref_i(sz);
                std::memcpy(ref_p.ptr, b.ptr, sz);
                std::memcpy(ref_i.ptr, b.ptr, sz);
                ref->scale_gf32(ref_p.ptr, a.ptr, sz, c32, kDefaultTowerAlpha, kDefaultTowerBeta, xacc);
                ref->scale_gf32_interleaved(ref_i.ptr, a.ptr, sz, c32, kDefaultTowerAlpha, kDefaultTowerBeta, xacc);
                for (size_t idx = 1u; idx < isas.size(); ++idx) {
                    AlignedBuf got_p(sz), got_i(sz);
                    std::memcpy(got_p.ptr, b.ptr, sz);
                    std::memcpy(got_i.ptr, b.ptr, sz);
                    isas[idx].sec->scale_gf32(got_p.ptr, a.ptr, sz, c32, kDefaultTowerAlpha, kDefaultTowerBeta, xacc);
                    isas[idx].sec->scale_gf32_interleaved(got_i.ptr, a.ptr, sz, c32, kDefaultTowerAlpha, kDefaultTowerBeta, xacc);
                    CHECK_TRUE(std::memcmp(got_p.ptr, ref_p.ptr, sz) == 0, "sec.scale_gf32 mismatch");
                    CHECK_TRUE(std::memcmp(got_i.ptr, ref_i.ptr, sz) == 0, "sec.scale_gf32_il mismatch");
                }
            }
        }
    }

    // 19-21: pointwise_mul_gf{8,16,32} across odd/even tail lengths
    for (size_t pw_n : {size_t{0u}, size_t{1u}, size_t{7u}, size_t{15u}, size_t{16u},
                        size_t{31u}, size_t{63u}, size_t{73u}, size_t{137u}, size_t{261u}}) {
        std::vector<uint8_t> pa8(pw_n), pb8(pw_n);
        std::vector<uint16_t> pa16(pw_n), pb16(pw_n);
        std::vector<uint32_t> pa32(pw_n), pb32(pw_n);
        if (pw_n > 0u) {
            rng.fill(pa8.data(), pw_n);
            rng.fill(pb8.data(), pw_n);
            rng.fill(reinterpret_cast<uint8_t*>(pa16.data()), pw_n * 2u);
            rng.fill(reinterpret_cast<uint8_t*>(pb16.data()), pw_n * 2u);
            rng.fill(reinterpret_cast<uint8_t*>(pa32.data()), pw_n * 4u);
            rng.fill(reinterpret_cast<uint8_t*>(pb32.data()), pw_n * 4u);
        }
        auto ref_pw8 = pa8;
        auto ref_pw16 = pa16;
        auto ref_pw32 = pa32;
        ref->pointwise_mul_gf8(ref_pw8.data(), pb8.data(), pw_n);
        ref->pointwise_mul_gf16(ref_pw16.data(), pb16.data(), pw_n, kDefaultTowerAlpha);
        ref->pointwise_mul_gf32(ref_pw32.data(), pb32.data(), pw_n, kDefaultTowerAlpha, kDefaultTowerBeta);
        for (size_t idx = 1u; idx < isas.size(); ++idx) {
            auto gpw8 = pa8;
            auto gpw16 = pa16;
            auto gpw32 = pa32;
            isas[idx].sec->pointwise_mul_gf8(gpw8.data(), pb8.data(), pw_n);
            isas[idx].sec->pointwise_mul_gf16(gpw16.data(), pb16.data(), pw_n, kDefaultTowerAlpha);
            isas[idx].sec->pointwise_mul_gf32(gpw32.data(), pb32.data(), pw_n, kDefaultTowerAlpha, kDefaultTowerBeta);
            CHECK_TRUE(gpw8 == ref_pw8, "sec.pointwise_mul_gf8 mismatch");
            CHECK_TRUE(gpw16 == ref_pw16, "sec.pointwise_mul_gf16 mismatch");
            CHECK_TRUE(gpw32 == ref_pw32, "sec.pointwise_mul_gf32 mismatch");
        }
    }

    // 22-24: scale_xor_cmp_gf{8,16,32} (len=0, match, 1-bit flip incl. GF32 64B tail, aliasing)
    for (const auto& entry : isas) {
        const ShardECKernelTable* g = entry.sec;
        AlignedBuf dummy(64u);
        CHECK_TRUE(g->scale_xor_cmp_gf8(dummy.ptr, dummy.ptr, 0u, 0xA7u) == 0u, "sxc8 len0");
        CHECK_TRUE(g->scale_xor_cmp_gf16(dummy.ptr, dummy.ptr, 0u, 0x3B91u, kDefaultTowerAlpha, true) == 0u, "sxc16 len0");
        CHECK_TRUE(g->scale_xor_cmp_gf32(dummy.ptr, dummy.ptr, 0u, 0x8F21C409u, kDefaultTowerAlpha, kDefaultTowerBeta) == 0u, "sxc32 len0");
    }
    for (size_t sz : sizes) {
        AlignedBuf src(sz), exp(sz), flip(sz);
        rng.fill(src.ptr, sz);
        std::vector<size_t> probes = {0u, 1u, 31u, 32u, 63u, sz - 1u};
        if (sz >= 192u) {
            const size_t tail = sz & ~size_t{127u};
            probes.push_back(tail + 0u);
            probes.push_back(tail + 15u);
            probes.push_back(tail + 16u);
            probes.push_back(tail + 32u);
            probes.push_back(tail + 48u);
            probes.push_back(tail + 63u);
        }
        for (uint8_t c8 : {uint8_t{0u}, uint8_t{1u}, uint8_t{0x02u}, uint8_t{0xA7u}, uint8_t{0xFFu}}) {
            ref->scale_gf8(exp.ptr, src.ptr, sz, c8, false);
            for (const auto& entry : isas) {
                CHECK_TRUE(entry.sec->scale_xor_cmp_gf8(src.ptr, exp.ptr, sz, c8) == 0u,
                           "sxc8 clean match failed");
            }
            for (size_t p : probes) {
                if (p >= sz) continue;
                std::memcpy(flip.ptr, exp.ptr, sz);
                flip.ptr[p] ^= 0x04u;
                for (const auto& entry : isas) {
                    CHECK_TRUE(entry.sec->scale_xor_cmp_gf8(src.ptr, flip.ptr, sz, c8) != 0u,
                               "sxc8 1-bit flip missed");
                }
            }
        }
        for (uint16_t c16 : {uint16_t{0u}, uint16_t{1u}, uint16_t{0x00A7u}, uint16_t{0x3B91u}}) {
            for (int pl = 0; pl < 2; ++pl) {
                const bool planar = (pl != 0);
                ref->scale_gf16(exp.ptr, src.ptr, sz, c16, kDefaultTowerAlpha, planar, false);
                for (const auto& entry : isas) {
                    CHECK_TRUE(entry.sec->scale_xor_cmp_gf16(
                                   src.ptr, exp.ptr, sz, c16, kDefaultTowerAlpha, planar) == 0u,
                               "sxc16 clean match failed");
                }
                for (size_t p : probes) {
                    if (p >= sz) continue;
                    std::memcpy(flip.ptr, exp.ptr, sz);
                    flip.ptr[p] ^= 0x10u;
                    for (const auto& entry : isas) {
                        CHECK_TRUE(entry.sec->scale_xor_cmp_gf16(
                                       src.ptr, flip.ptr, sz, c16, kDefaultTowerAlpha, planar) != 0u,
                                   "sxc16 1-bit flip missed");
                    }
                }
            }
        }
        for (uint32_t c32 : {uint32_t{0u}, uint32_t{1u}, uint32_t{0x000000A7u},
                             uint32_t{0x00003B91u}, uint32_t{0x8F21C409u}}) {
            ref->scale_gf32(exp.ptr, src.ptr, sz, c32, kDefaultTowerAlpha, kDefaultTowerBeta, false);
            for (const auto& entry : isas) {
                CHECK_TRUE(entry.sec->scale_xor_cmp_gf32(
                               src.ptr, exp.ptr, sz, c32, kDefaultTowerAlpha, kDefaultTowerBeta) == 0u,
                           "sxc32 clean match failed");
            }
            for (size_t p : probes) {
                if (p >= sz) continue;
                std::memcpy(flip.ptr, exp.ptr, sz);
                flip.ptr[p] ^= 0x20u;
                for (const auto& entry : isas) {
                    CHECK_TRUE(entry.sec->scale_xor_cmp_gf32(
                                   src.ptr, flip.ptr, sz, c32, kDefaultTowerAlpha, kDefaultTowerBeta) != 0u,
                               "sxc32 1-bit flip missed");
                }
            }
        }
        // Read-only self-aliasing (src == cmp): c == 1 -> 0, non-identity c on nonzero src -> nonzero
        src.ptr[0] |= 0x01u;
        for (const auto& entry : isas) {
            const ShardECKernelTable* g = entry.sec;
            CHECK_TRUE(g->scale_xor_cmp_gf8(src.ptr, src.ptr, sz, 1u) == 0u, "sxc8 self-alias c=1");
            CHECK_TRUE(g->scale_xor_cmp_gf8(src.ptr, src.ptr, sz, 0xA7u) != 0u, "sxc8 self-alias c=0xA7");
            CHECK_TRUE(g->scale_xor_cmp_gf16(src.ptr, src.ptr, sz, 1u, kDefaultTowerAlpha, true) == 0u, "sxc16 pl self-alias c=1");
            CHECK_TRUE(g->scale_xor_cmp_gf16(src.ptr, src.ptr, sz, 0x3B91u, kDefaultTowerAlpha, true) != 0u, "sxc16 pl self-alias c=gen");
            CHECK_TRUE(g->scale_xor_cmp_gf16(src.ptr, src.ptr, sz, 1u, kDefaultTowerAlpha, false) == 0u, "sxc16 il self-alias c=1");
            CHECK_TRUE(g->scale_xor_cmp_gf16(src.ptr, src.ptr, sz, 0x3B91u, kDefaultTowerAlpha, false) != 0u, "sxc16 il self-alias c=gen");
            CHECK_TRUE(g->scale_xor_cmp_gf32(src.ptr, src.ptr, sz, 1u, kDefaultTowerAlpha, kDefaultTowerBeta) == 0u, "sxc32 self-alias c=1");
            CHECK_TRUE(g->scale_xor_cmp_gf32(src.ptr, src.ptr, sz, 0x8F21C409u, kDefaultTowerAlpha, kDefaultTowerBeta) != 0u, "sxc32 self-alias c=gen");
        }
    }
    std::printf("  [PASS] ShardECKernelTable ALL 24/24 primitives (%zu ISAs)\n", isas.size());
}

// ============================================================================
// 5. Full Codec Cross-ISA Differential Parity (Direct8, Direct16, LCH8, LCH16, PhiLCH32)
// ============================================================================

struct CodecCase {
    const char* label;
    const char* expected_name;
    CodecFamily family;
    uint32_t K;
    uint32_t M;
    uint32_t symbol_bits;
    bool planar;
    size_t shard_bytes;
    uint64_t gl8_conj;
    uint32_t num_threads;
    bool test_subblock_and_noncontig;
};

static void verify_codec_case(const CodecCase& tc, const std::vector<IsaEntry>& isas,
                              Rng64& rng, PinnedThreadPool* mt_pool) {
    const uint32_t N = tc.K + tc.M;
    PinnedThreadPool* pool = (tc.num_threads > 1u) ? mt_pool : nullptr;
    ScheduleConfig sc{};
    sc.family = tc.family;
    sc.N = N;
    sc.K = tc.K;
    sc.M = tc.M;
    sc.symbol_bits = tc.symbol_bits;
    sc.use_planar_layout = tc.planar;
    sc.num_threads = pool ? pool->num_threads() : 1u;
    sc.basis.tower_alpha = kDefaultTowerAlpha;
    sc.basis.gl8_conjugation = tc.gl8_conj;

    std::vector<AlignedBuf> data(tc.K);
    std::vector<const uint8_t*> dptrs(tc.K);
    std::vector<const void*> dvptrs(tc.K);
    for (uint32_t j = 0u; j < tc.K; ++j) {
        data[j] = AlignedBuf(tc.shard_bytes);
        rng.fill(data[j].ptr, tc.shard_bytes);
        dptrs[j] = data[j].ptr;
        dvptrs[j] = data[j].ptr;
    }

    // Reference encode on Scalar (1T)
    ScheduleConfig ref_sc = sc;
    ref_sc.num_threads = 1u;
    auto ref_codec = make_portable_codec(ref_sc, isas[0].isa);
    CHECK_TRUE(ref_codec != nullptr, tc.label);
    CHECK_TRUE(ref_codec->config().symbol_bits == tc.symbol_bits, tc.label);
    CHECK_TRUE(ref_codec->config().use_planar_layout == tc.planar, tc.label);
    CHECK_TRUE(std::strcmp(ref_codec->name(), tc.expected_name) == 0, tc.label);

    CodecWorkspace ref_ws;
    ref_ws.ensure(ref_codec->workspace_bytes(tc.shard_bytes), false, false);
    std::vector<AlignedBuf> ref_par(tc.M);
    std::vector<uint8_t*> ref_pptrs(tc.M);
    for (uint32_t r = 0u; r < tc.M; ++r) {
        ref_par[r] = AlignedBuf(tc.shard_bytes);
        ref_pptrs[r] = ref_par[r].ptr;
    }
    CHECK_TRUE(ref_codec->encode(dptrs.data(), ref_pptrs.data(), tc.shard_bytes, ref_ws, nullptr) ==
               CodecStatus::Ok, tc.label);

    for (const auto& entry : isas) {
        auto codec = make_portable_codec(sc, entry.isa);
        CHECK_TRUE(codec != nullptr, tc.label);
        CHECK_TRUE(codec->config().symbol_bits == tc.symbol_bits, tc.label);
        CHECK_TRUE(codec->config().use_planar_layout == tc.planar, tc.label);
        CHECK_TRUE(std::strcmp(codec->name(), tc.expected_name) == 0, tc.label);

        CodecWorkspace ws;
        ws.ensure(codec->workspace_bytes(tc.shard_bytes), false, false);
        std::vector<AlignedBuf> par(tc.M);
        std::vector<uint8_t*> pptrs(tc.M);
        std::vector<const void*> pvptrs(tc.M);
        for (uint32_t r = 0u; r < tc.M; ++r) {
            par[r] = AlignedBuf(tc.shard_bytes);
            pptrs[r] = par[r].ptr;
            pvptrs[r] = par[r].ptr;
        }
        CHECK_TRUE(codec->encode(dptrs.data(), pptrs.data(), tc.shard_bytes, ws, pool) ==
                   CodecStatus::Ok, tc.label);
        for (uint32_t r = 0u; r < tc.M; ++r) {
            CHECK_TRUE(std::memcmp(ref_par[r].ptr, par[r].ptr, tc.shard_bytes) == 0, tc.label);
        }

        // verify_fused positive + negative test
        if (tc.M > 0u) {
            CodecWorkspace vws;
            vws.ensure(codec->verify_workspace_bytes(tc.shard_bytes), false, false);
            bool ok = false;
            CHECK_TRUE(codec->verify_fused(dvptrs.data(), pvptrs.data(), tc.shard_bytes, vws, ok, pool) ==
                       CodecStatus::Ok, tc.label);
            CHECK_TRUE(ok, tc.label);
            par[tc.M - 1u].ptr[tc.shard_bytes - 1u] ^= 0x5Au;
            bool ok_bad = true;
            CHECK_TRUE(codec->verify_fused(dvptrs.data(), pvptrs.data(), tc.shard_bytes, vws, ok_bad, pool) ==
                       CodecStatus::Ok, tc.label);
            CHECK_TRUE(!ok_bad, tc.label);
            par[tc.M - 1u].ptr[tc.shard_bytes - 1u] ^= 0x5Au;
        }

        // encode_slice_zero_null parity check (sparse half-null inputs)
        if (tc.K >= 2u && tc.shard_bytes >= 128u) {
            const size_t slice_off =
                (tc.symbol_bits == 32u) ? (tc.shard_bytes >= 192u ? 128u : 0u) : 64u;
            const size_t slice_len = tc.shard_bytes - slice_off;
            std::vector<const void*> sparse_v(tc.K, nullptr);
            std::vector<AlignedBuf> sparse_full(tc.K);
            std::vector<const uint8_t*> sparse_d(tc.K);
            for (uint32_t j = 0u; j < tc.K; ++j) {
                sparse_full[j] = AlignedBuf(tc.shard_bytes);
                if ((j & 1u) == 0u) {
                    sparse_v[j] = data[j].ptr;
                    std::memcpy(sparse_full[j].ptr, data[j].ptr, tc.shard_bytes);
                }
                sparse_d[j] = sparse_full[j].ptr;
            }
            std::vector<AlignedBuf> ref_sp(tc.M), got_sp(tc.M);
            std::vector<uint8_t*> ref_sp_p(tc.M), got_sp_p(tc.M);
            for (uint32_t r = 0u; r < tc.M; ++r) {
                ref_sp[r] = AlignedBuf(tc.shard_bytes);
                got_sp[r] = AlignedBuf(slice_len);
                ref_sp_p[r] = ref_sp[r].ptr;
                got_sp_p[r] = got_sp[r].ptr;
            }
            CHECK_TRUE(ref_codec->encode(sparse_d.data(), ref_sp_p.data(), tc.shard_bytes, ref_ws, nullptr) ==
                       CodecStatus::Ok, tc.label);
            CHECK_TRUE(codec->encode_slice_zero_null(sparse_v.data(), slice_off, got_sp_p.data(),
                                                     slice_len, ws, pool) ==
                       CodecStatus::Ok, tc.label);
            for (uint32_t r = 0u; r < tc.M; ++r) {
                CHECK_TRUE(std::memcmp(ref_sp[r].ptr + slice_off, got_sp[r].ptr, slice_len) == 0,
                           tc.label);
            }
        }

        // Erasure decode patterns:
        //   Pattern 0: e = 1 (single data shard erased, P_0 survives -> XFER-12 pure-XOR fastpath)
        //   Pattern 1: e = 1 data (D[K/2], non-col-0 so inv_b != 1!) + P_0 erased -> XFER-12 1-pass fold
        //   Pattern 2: max erasures (mix of data + parity, RecoverAllErased)
        //   Pattern 3: data-only multi-erasure (RecoverDataOnly)
        //   Optional Pattern 4 (subblock): ed = 68 > 64 (32x32 sub-block solve!) + non-contiguous ep
        std::vector<std::pair<std::vector<uint8_t>, DecodeMode>> patterns;
        {
            std::vector<uint8_t> m0(N, 0u);
            m0[tc.K / 2u] = 1u;
            patterns.push_back({m0, DecodeMode::RecoverAllErased});
        }
        if (tc.M >= 2u) {
            std::vector<uint8_t> m1(N, 0u);
            const uint32_t non_col0 = (tc.K > 1u) ? (tc.K / 2u) : 0u;
            m1[non_col0] = 1u;
            m1[tc.K] = 1u;  // P_0 erased + non-col-0 data shard -> non-trivial inv_b!
            patterns.push_back({m1, DecodeMode::RecoverAllErased});
        }
        if (tc.test_subblock_and_noncontig && tc.K >= 70u && tc.M >= 70u) {
            // Pattern A: ed = 68 (> 64 -> 32x32 sub-block solve) + 2 non-contiguous erased parities
            std::vector<uint8_t> m_sub(N, 0u);
            for (uint32_t i = 0u; i < 68u; ++i) m_sub[i * 2u + 1u] = 1u;
            m_sub[tc.K + 0u] = 1u;
            m_sub[tc.K + 5u] = 1u;
            patterns.push_back({m_sub, DecodeMode::RecoverAllErased});
            // Pattern B: non-contiguous erased parities spanning >16 rows (ep = 20 non-contiguous)
            std::vector<uint8_t> m_nc(N, 0u);
            m_nc[3u] = 1u;
            m_nc[19u] = 1u;
            for (uint32_t i = 0u; i < 20u; ++i) m_nc[tc.K + i * 3u] = 1u;
            patterns.push_back({m_nc, DecodeMode::RecoverAllErased});
        } else {
            if (tc.M >= 2u) {
                std::vector<uint8_t> m2(N, 0u);
                const uint32_t ed = std::min<uint32_t>(tc.K, tc.M);
                const uint32_t ep = (ed >= 2u && tc.M >= 3u) ? 1u : 0u;
                const uint32_t ed_eff = ed - ep;
                uint32_t placed = 0u;
                for (uint32_t i = 0u; i < tc.K && placed < ed_eff; ++i) {
                    const uint32_t idx_d = (i * 7u + 1u) % tc.K;
                    if (m2[idx_d] == 0u) {
                        m2[idx_d] = 1u;
                        ++placed;
                    }
                }
                if (ep > 0u) m2[tc.K + (tc.M - 1u)] = 1u;
                patterns.push_back({m2, DecodeMode::RecoverAllErased});
            }
            if (tc.M >= 2u && tc.K >= 2u) {
                std::vector<uint8_t> m3(N, 0u);
                const uint32_t ed = std::min<uint32_t>(tc.K, tc.M);
                for (uint32_t i = 0u; i < ed; ++i) m3[i] = 1u;
                patterns.push_back({m3, DecodeMode::RecoverDataOnly});
            }
        }

        for (const auto& [mask, mode] : patterns) {
            std::vector<AlignedBuf> sh(N);
            std::vector<uint8_t*> sptrs(N);
            for (uint32_t i = 0u; i < N; ++i) {
                sh[i] = AlignedBuf(tc.shard_bytes);
                if (mask[i] != 0u) {
                    std::memset(sh[i].ptr, 0xCC, tc.shard_bytes);
                } else {
                    const uint8_t* src = (i < tc.K) ? data[i].ptr : ref_par[i - tc.K].ptr;
                    std::memcpy(sh[i].ptr, src, tc.shard_bytes);
                }
                sptrs[i] = sh[i].ptr;
            }
            CHECK_TRUE(codec->decode(sptrs.data(), mask.data(), tc.shard_bytes, ws, pool, mode) ==
                       CodecStatus::Ok, tc.label);
            for (uint32_t i = 0u; i < N; ++i) {
                if (mode == DecodeMode::RecoverDataOnly && i >= tc.K && mask[i] != 0u) continue;
                const uint8_t* exp = (i < tc.K) ? data[i].ptr : ref_par[i - tc.K].ptr;
                CHECK_TRUE(std::memcmp(sh[i].ptr, exp, tc.shard_bytes) == 0, tc.label);
            }
        }
    }
}

static void test_all_portable_codecs(const std::vector<IsaEntry>& isas) {
    Rng64 rng(0xFEEDFACECAFEBEEFULL);
    const uint64_t kSampleGl8 = 0x8040201008040201ULL;  // bit-reversal involution in GL(8,2)
    PinnedThreadPool mt_pool(4, PinningPolicy::PhysicalPackedByCcd, nullptr, /*pin_caller_thread=*/false);

    const CodecCase cases[] = {
        // Direct GF(2^8): M=1, M=2, M>=3 Cauchy + 4T MT
        {"Direct8_10_1",    "Portable_Direct_GF256",   CodecFamily::Regime0_AffineGFNI, 10u,  1u,   8u,  false, 320u,  0u,         1u, false},
        {"Direct8_10_2",    "Portable_Direct_GF256",   CodecFamily::Regime0_AffineGFNI, 10u,  2u,   8u,  false, 512u,  0u,         1u, false},
        {"Direct8_16_4",    "Portable_Direct_GF256",   CodecFamily::Regime0_AffineGFNI, 16u,  4u,   8u,  false, 1024u, 0u,         1u, false},
        {"Direct8_20_7",    "Portable_Direct_GF256",   CodecFamily::Regime0_AffineGFNI, 20u,  7u,   8u,  false, 192u,  0u,         1u, false},
        {"Direct8_MT_16_4", "Portable_Direct_GF256",   CodecFamily::Regime0_AffineGFNI, 16u,  4u,   8u,  false, 1024u, 0u,         4u, false},
        // TRUE Direct GF(2^16) (N > 256!): planar & interleaved, M=1..9, ed=68>64 sub-block + non-contig ep + 4T MT
        {"Direct16_IL_1",   "Portable_Direct_GF65536", CodecFamily::Regime0_AffineGFNI, 257u, 1u,   16u, false, 320u,  0u,         1u, false},
        {"Direct16_IL_2",   "Portable_Direct_GF65536", CodecFamily::Regime0_AffineGFNI, 257u, 2u,   16u, false, 320u,  0u,         1u, false},
        {"Direct16_IL_4",   "Portable_Direct_GF65536", CodecFamily::Regime0_AffineGFNI, 257u, 4u,   16u, false, 576u,  0u,         1u, false},
        {"Direct16_PL_4",   "Portable_Direct_GF65536", CodecFamily::Regime0_AffineGFNI, 257u, 4u,   16u, true,  576u,  0u,         1u, false},
        {"Direct16_IL_9",   "Portable_Direct_GF65536", CodecFamily::Regime0_AffineGFNI, 257u, 9u,   16u, false, 192u,  0u,         1u, false},
        {"Direct16_Sub_IL", "Portable_Direct_GF65536", CodecFamily::Regime0_AffineGFNI, 200u, 70u,  16u, false, 128u,  0u,         1u, true},
        {"Direct16_Sub_PL", "Portable_Direct_GF65536", CodecFamily::Regime0_AffineGFNI, 200u, 70u,  16u, true,  128u,  0u,         1u, true},
        {"Direct16_MT_IL",  "Portable_Direct_GF65536", CodecFamily::Regime0_AffineGFNI, 260u, 8u,   16u, false, 1024u, 0u,         4u, false},
        // PortableLCHGF256: M=1, HighRate, LowRate, Multi-block LR, Spillover Cauchy, Mini-LCH HR/LR, GL(8), 4T MT
        {"LCH8_M1_16_1",    "Portable_LCH_GF256",      CodecFamily::Regime1_LCH_GF256,  16u,  1u,   8u,  false, 256u,  0u,         1u, false},
        {"LCH8_HR_20_6",    "Portable_LCH_GF256",      CodecFamily::Regime1_LCH_GF256,  20u,  6u,   8u,  false, 320u,  0u,         1u, false},
        {"LCH8_LR_6_18",    "Portable_LCH_GF256",      CodecFamily::Regime1_LCH_GF256,  6u,   18u,  8u,  false, 256u,  0u,         1u, false},
        {"LCH8_LR_MB_8_28", "Portable_LCH_GF256",      CodecFamily::Regime1_LCH_GF256,  8u,   28u,  8u,  false, 192u,  0u,         1u, false},
        {"LCH8_SpCauchy",   "Portable_LCH_GF256",      CodecFamily::Regime1_LCH_GF256,  18u,  8u,   8u,  false, 192u,  0u,         1u, false},
        {"LCH8_MiniHR",     "Portable_LCH_GF256",      CodecFamily::Regime1_LCH_GF256,  130u, 65u,  8u,  false, 128u,  0u,         1u, false},
        {"LCH8_MiniLR",     "Portable_LCH_GF256",      CodecFamily::Regime1_LCH_GF256,  65u,  130u, 8u,  false, 128u,  0u,         1u, false},
        {"LCH8_GL8_12_4",   "Portable_LCH_GF256",      CodecFamily::Regime1_LCH_GF256,  12u,  4u,   8u,  false, 192u,  kSampleGl8, 1u, false},
        {"LCH8_MT_20_6",    "Portable_LCH_GF256",      CodecFamily::Regime1_LCH_GF256,  20u,  6u,   8u,  false, 1024u, 0u,         4u, false},
        // PortableTowerLCH GF(2^16): M=1, HR/LR, Multi-block LR, Spillover Cauchy, Mini-LCH HR/LR (XFER-14 SIMD FWHT!), Dense FWHT, GL(8), 4T MT
        {"LCH16_M1_PL",     "Portable_TowerLCH_GF65536", CodecFamily::Regime2B_TowerLCH, 16u, 1u,   16u, true,  256u,  0u,         1u, false},
        {"LCH16_HR_PL",     "Portable_TowerLCH_GF65536", CodecFamily::Regime2B_TowerLCH, 20u, 6u,   16u, true,  320u,  0u,         1u, false},
        {"LCH16_HR_IL",     "Portable_TowerLCH_GF65536", CodecFamily::Regime2B_TowerLCH, 20u, 6u,   16u, false, 320u,  0u,         1u, false},
        {"LCH16_LR_PL",     "Portable_TowerLCH_GF65536", CodecFamily::Regime2B_TowerLCH, 6u,  18u,  16u, true,  256u,  0u,         1u, false},
        {"LCH16_LR_MB",     "Portable_TowerLCH_GF65536", CodecFamily::Regime2B_TowerLCH, 8u,  28u,  16u, true,  192u,  0u,         1u, false},
        {"LCH16_SpCauchy",  "Portable_TowerLCH_GF65536", CodecFamily::Regime2B_TowerLCH, 18u, 8u,   16u, true,  192u,  0u,         1u, false},
        {"LCH16_MiniHR",    "Portable_TowerLCH_GF65536", CodecFamily::Regime2B_TowerLCH, 130u, 65u, 16u, true,  128u,  0u,         1u, false},
        {"LCH16_MiniLR",    "Portable_TowerLCH_GF65536", CodecFamily::Regime2B_TowerLCH, 65u, 130u, 16u, true,  128u,  0u,         1u, false},
        {"LCH16_FWHT_D",    "Portable_TowerLCH_GF65536", CodecFamily::Regime2B_TowerLCH, 40u, 24u,  16u, true,  192u,  0u,         1u, false},
        {"LCH16_GL8_IL",    "Portable_TowerLCH_GF65536", CodecFamily::Regime2B_TowerLCH, 12u, 5u,   16u, false, 192u,  kSampleGl8, 1u, false},
        {"LCH16_MT_PL",     "Portable_TowerLCH_GF65536", CodecFamily::Regime2B_TowerLCH, 20u, 6u,   16u, true,  1024u, 0u,         4u, false},
        // PortablePhiLCH32 GF(2^32): mandatory S in {64, 128, 192, 320, 4096} + 4T MT
        {"Phi32_S64",       "Regime2B_PhiLCH32_GF2p32", CodecFamily::Regime2B_TowerLCH, 12u,  4u,   32u, true,  64u,   0u,         1u, false},
        {"Phi32_S128",      "Regime2B_PhiLCH32_GF2p32", CodecFamily::Regime2B_TowerLCH, 12u,  4u,   32u, true,  128u,  0u,         1u, false},
        {"Phi32_S192",      "Regime2B_PhiLCH32_GF2p32", CodecFamily::Regime2B_TowerLCH, 12u,  4u,   32u, true,  192u,  0u,         1u, false},
        {"Phi32_S320",      "Regime2B_PhiLCH32_GF2p32", CodecFamily::Regime2B_TowerLCH, 16u,  5u,   32u, true,  320u,  0u,         1u, false},
        {"Phi32_S4096",     "Regime2B_PhiLCH32_GF2p32", CodecFamily::Regime2B_TowerLCH, 12u,  4u,   32u, true,  4096u, 0u,         1u, false},
        {"Phi32_MT_S576",   "Regime2B_PhiLCH32_GF2p32", CodecFamily::Regime2B_TowerLCH, 16u,  4u,   32u, true,  576u,  0u,         4u, false},
    };

    for (const auto& tc : cases) {
        verify_codec_case(tc, isas, rng, &mt_pool);
        if (g_failures > 0) return;
    }
    std::printf("  [PASS] All portable codecs (Direct8/16 N>256, LCH8/16 Mini-LCH, PhiLCH32, 1T/4T MT) across %zu ISAs\n",
                isas.size());
}

// ============================================================================
// 6. Wire-Exact Public C API Cross-ISA Check (encode/verify/decode/correct)
// ============================================================================

static void test_public_c_api_cross_isa(const std::vector<IsaEntry>& isas) {
    Rng64 rng(0xDEADBEEF12345678ULL);

    struct PubCase { uint32_t K; uint32_t R; size_t S; CheetahEngine eng; bool test_correct; };
    const PubCase cases[] = {
        {16u,    4u,  320u,  CHEETAH_ENGINE_DIRECT,    true},
        {24u,    8u,  1024u, CHEETAH_ENGINE_GF256_LCH, true},
        {20u,    6u,  512u,  CHEETAH_ENGINE_PHILCH16, true},
        {16u,    4u,  192u,  CHEETAH_ENGINE_AUTO,      true},
        // True N > 256 Direct16 & TowerLCH16 via public C API
        {250u,   8u,  512u,  CHEETAH_ENGINE_DIRECT,    true},
        {250u,   8u,  512u,  CHEETAH_ENGINE_PHILCH16, true},
        // True N > 65536 PhiLCH32 with 64B quarter-lane tail via public C API
        {65500u, 64u, 192u,  CHEETAH_ENGINE_PHILCH32, false},
    };

    for (const auto& pc : cases) {
        // Use a compact contiguous slab for huge N=65,564 to keep allocations instantaneous
        AlignedBuf orig_slab(static_cast<size_t>(pc.K) * pc.S);
        std::vector<const void*> optrs(pc.K);
        if (pc.K <= 512u) {
            rng.fill(orig_slab.ptr, orig_slab.size);
        } else {
            // Deterministic fast pattern across all 65,500 shards (first & last bytes varied per shard)
            for (uint32_t j = 0u; j < pc.K; ++j) {
                uint8_t* sp = orig_slab.ptr + static_cast<size_t>(j) * pc.S;
                const uint32_t tag = j * 0x9E3779B1u + 0x13579BDFu;
                std::memcpy(sp, &tag, 4u);
                std::memcpy(sp + pc.S - 4u, &tag, 4u);
                sp[pc.S / 2u] = static_cast<uint8_t>(tag ^ (tag >> 16u));
            }
        }
        for (uint32_t j = 0u; j < pc.K; ++j) {
            optrs[j] = orig_slab.ptr + static_cast<size_t>(j) * pc.S;
        }

        // Reference via CHEETAH_ISA_AUTO (AVX512_GFNI / AVX2_GFNI on modern x86)
        CheetahOptions auto_opts = cheetah_options_default();
        auto_opts.engine = pc.eng;
        auto_opts.cpu_isa = CHEETAH_ISA_AUTO;
        auto_opts.num_threads = (pc.K > 1000u) ? 4u : 1u;
        PlanGuard auto_guard;
        CHECK_TRUE(cheetah_test_v2::plan_create_s(pc.K, pc.R, pc.S, &auto_opts, &auto_guard.plan) == CHEETAH_SUCCESS,
                   "auto plan");
        AlignedBuf ref_rec_slab(static_cast<size_t>(pc.R) * pc.S);
        std::vector<void*> ref_rptrs(pc.R);
        std::vector<const void*> ref_rcptrs(pc.R);
        for (uint32_t r = 0u; r < pc.R; ++r) {
            ref_rptrs[r] = ref_rec_slab.ptr + static_cast<size_t>(r) * pc.S;
            ref_rcptrs[r] = ref_rptrs[r];
        }
        AlignedBuf auto_ws(cheetah_test_v2::plan_ws_bytes(auto_guard.plan, pc.S));
        CHECK_TRUE(cheetah_plan_encode(auto_guard.plan, pc.S, optrs.data(), ref_rptrs.data(),
                                       auto_ws.ptr, auto_ws.size) == CHEETAH_SUCCESS, "auto encode");

        // Compare EVERY live portable ISA (NO silent CHEETAH_PLATFORM_UNSUPPORTED skips!)
        for (const auto& entry : isas) {
            if (pc.K > 1000u && entry.isa == CHEETAH_ISA_SCALAR && isas.size() > 1u) {
                // Keep N=65,564 fast while still verifying SSSE3, AVX2, AVX512 vs AUTO (GFNI)
                continue;
            }
            CheetahOptions opts = cheetah_options_default();
            opts.engine = pc.eng;
            opts.cpu_isa = entry.isa;
            opts.num_threads = (pc.K > 1000u) ? 4u : 1u;
            PlanGuard guard;
            const CheetahResult cr = cheetah_test_v2::plan_create_s(pc.K, pc.R, pc.S, &opts, &guard.plan);
            CHECK_TRUE(cr == CHEETAH_SUCCESS, "portable C API plan must succeed");
            CHECK_TRUE(cheetah_plan_isa(guard.plan) == entry.isa, "cheetah_plan_isa exact match");

            // 1. Encode wire parity vs CHEETAH_ISA_AUTO
            AlignedBuf rec_slab(static_cast<size_t>(pc.R) * pc.S);
            std::vector<void*> rptrs(pc.R);
            std::vector<const void*> rcptrs(pc.R);
            for (uint32_t r = 0u; r < pc.R; ++r) {
                rptrs[r] = rec_slab.ptr + static_cast<size_t>(r) * pc.S;
                rcptrs[r] = rptrs[r];
            }
            AlignedBuf ws(cheetah_test_v2::plan_ws_bytes(guard.plan, pc.S));
            CHECK_TRUE(cheetah_plan_encode(guard.plan, pc.S, optrs.data(), rptrs.data(),
                                           ws.ptr, ws.size) == CHEETAH_SUCCESS, "portable C API encode");
            CHECK_TRUE(std::memcmp(ref_rec_slab.ptr, rec_slab.ptr, ref_rec_slab.size) == 0,
                       "C API encode wire parity vs AUTO");

            // 2. Verify (positive + negative 1-byte flip)
            AlignedBuf vws(cheetah_test_v2::plan_ver_ws_bytes(guard.plan, pc.S));
            uint8_t v_ok = 0u;
            CHECK_TRUE(cheetah_plan_verify(guard.plan, pc.S, optrs.data(), rcptrs.data(),
                                           &v_ok, vws.ptr, vws.size) == CHEETAH_SUCCESS && v_ok == 1u,
                       "C API verify positive");
            rec_slab.ptr[rec_slab.size - 1u] ^= 0x5Au;
            CHECK_TRUE(cheetah_plan_verify(guard.plan, pc.S, optrs.data(), rcptrs.data(),
                                           &v_ok, vws.ptr, vws.size) == CHEETAH_SUCCESS && v_ok == 0u,
                       "C API verify negative");
            rec_slab.ptr[rec_slab.size - 1u] ^= 0x5Au;

            // 3. Decode: e = 1 AND e = min(R, 4) (or R for R <= 8)
            const uint32_t multi_e = (pc.R <= 8u) ? pc.R : 4u;
            for (uint32_t ecnt : {uint32_t{1u}, multi_e}) {
                std::vector<const void*> d_orig = optrs;
                std::vector<AlignedBuf> out_bufs(ecnt);
                std::vector<void*> out_ptrs(pc.K, nullptr);
                for (uint32_t i = 0u; i < ecnt; ++i) {
                    const uint32_t slot = (i * 5u + 1u) % pc.K;
                    d_orig[slot] = nullptr;
                }
                uint32_t oi = 0u;
                for (uint32_t j = 0u; j < pc.K; ++j) {
                    if (d_orig[j] == nullptr) {
                        out_bufs[oi] = AlignedBuf(pc.S);
                        std::memset(out_bufs[oi].ptr, 0xCD, pc.S);
                        out_ptrs[j] = out_bufs[oi].ptr;
                        ++oi;
                    }
                }
                CHECK_TRUE(cheetah_test_v2::plan_decode_data(guard.plan, pc.S, d_orig.data(), rcptrs.data(),
                                               out_ptrs.data(), ws.ptr, ws.size) == CHEETAH_SUCCESS,
                           "C API decode");
                oi = 0u;
                for (uint32_t j = 0u; j < pc.K; ++j) {
                    if (d_orig[j] == nullptr) {
                        CHECK_TRUE(std::memcmp(out_bufs[oi].ptr, optrs[j], pc.S) == 0,
                                   "C API decode exactness");
                        ++oi;
                    }
                }
            }

            // 4. Correct (ShardEC end-to-end across Scalar / SSSE3 / AVX2 / AVX512): e = 1 & e = 2
            if (pc.test_correct && pc.R >= 4u) {
                AlignedBuf cws(cheetah_test_v2::plan_cor_ws_bytes(guard.plan, pc.S));
                for (uint32_t nerr : {uint32_t{1u}, uint32_t{2u}}) {
                    AlignedBuf mut_orig(orig_slab.size), mut_rec(rec_slab.size);
                    std::memcpy(mut_orig.ptr, orig_slab.ptr, orig_slab.size);
                    std::memcpy(mut_rec.ptr, rec_slab.ptr, rec_slab.size);
                    std::vector<void*> mo_ptrs(pc.K), mr_ptrs(pc.R);
                    for (uint32_t j = 0u; j < pc.K; ++j) mo_ptrs[j] = mut_orig.ptr + static_cast<size_t>(j) * pc.S;
                    for (uint32_t r = 0u; r < pc.R; ++r) mr_ptrs[r] = mut_rec.ptr + static_cast<size_t>(r) * pc.S;
                    mut_orig.ptr[static_cast<size_t>(2u) * pc.S + 17u] ^= 0xA5u;
                    if (nerr >= 2u) {
                        mut_orig.ptr[static_cast<size_t>(pc.K - 2u) * pc.S + pc.S - 3u] ^= 0x3Cu;
                    }
                    uint32_t err_idx[4]{};
                    CheetahErrorReport rep{};
                                        rep.error_indices = err_idx;
                    rep.max_locations = 4u;
                    std::vector<void*> all_rw(pc.K + pc.R);
                    for (uint32_t j = 0u; j < pc.K; ++j) all_rw[j] = mo_ptrs[j];
                    for (uint32_t r = 0u; r < pc.R; ++r) all_rw[pc.K + r] = mr_ptrs[r];
                    CHECK_TRUE(cheetah_plan_correct(guard.plan, pc.S, all_rw.data(), nullptr,
                                                    CHEETAH_CORRECT_ALL, &rep,
                                                    cws.ptr, cws.size) == CHEETAH_SUCCESS,
                               "C API correct");
                    CHECK_TRUE(rep.num_errors == nerr, "C API correct error count");
                    CHECK_TRUE(std::memcmp(mut_orig.ptr, orig_slab.ptr, orig_slab.size) == 0,
                               "C API correct data recovery");
                    CHECK_TRUE(std::memcmp(mut_rec.ptr, rec_slab.ptr, rec_slab.size) == 0,
                               "C API correct parity preservation");
                }
            }
        }
    }
    std::printf("  [PASS] Public C API cross-ISA encode/verify/decode/correct vs CHEETAH_ISA_AUTO (%s)\n",
                cheetah_isa_name(cheetah_detected_isa()));
}

// ============================================================================
// 6b. Wave-1 Portable Hooks: has_legacy_schedule +0 B Clamp & q<=128 Deferred Shear
// ============================================================================

static void test_wave1_legacy_clamp_and_portable_ds(const std::vector<IsaEntry>& isas) {
    Rng64 rng(0x57A1E100C3C00001ULL);
    const auto eff_topo = cheetah_core::filter_topology_by_affinity(cheetah_core::discover_topology());
    auto cpus = eff_topo.select_cpus(4, PinningPolicy::PhysicalPackedByCcd);
    std::unique_ptr<PinnedThreadPool> pool;
    if (cpus.size() > 1u) {
        pool = std::make_unique<PinnedThreadPool>(cpus, &eff_topo, false);
    }

    // 1. Dynamic CHEETAH_2.0 workspace ceilings across off-hint shard sizes (incl. S' = 4,608 B
    //    and larger S' = 262,144 B query verified against the 65,536 B streaming slab ceiling)
    //    + internal PreparedRepairPlan non-regression bounds!
    {
        struct WsCeilingCase {
            CodecFamily family;
            uint32_t sym_bits;
            uint32_t K;
            uint32_t M;
            CheetahEngine pub_eng;
        };
        const WsCeilingCase ws_cases[] = {
            {CodecFamily::Regime1_LCH_GF256, 8u, 64u, 16u, CHEETAH_ENGINE_GF256_LCH},
            {CodecFamily::Regime1_LCH_GF256, 8u, 200u, 50u, CHEETAH_ENGINE_GF256_LCH},
            {CodecFamily::Regime2B_TowerLCH, 16u, 256u, 32u, CHEETAH_ENGINE_PHILCH16},
            {CodecFamily::Regime2B_TowerLCH, 32u, 65537u, 16u, CHEETAH_ENGINE_PHILCH32},
        };
        const uint32_t hints[] = {0u, 64u, 1408u, 4096u, 4608u, 65536u};
        const size_t queries[] = {64u, 1408u, 4096u, 4608u, 65536u, 262144u};

        for (const auto& wc : ws_cases) {
            for (const auto& entry : isas) {
                ScheduleConfig sc{};
                sc.N = wc.K + wc.M;
                sc.K = wc.K;
                sc.M = wc.M;
                sc.family = wc.family;
                sc.symbol_bits = wc.sym_bits;
                sc.num_threads = 2u;
                sc.chunk_bytes = 4096u;
                sc.use_planar_layout = true;
                auto codec = make_portable_codec(sc, entry.isa);

                const size_t ws_4096 = codec->workspace_bytes(4096u);
                const size_t ws_65536 = codec->workspace_bytes(65536u);
                const size_t ws_262144 = codec->workspace_bytes(262144u);
                CHECK_TRUE(codec->workspace_bytes(64u) <= ws_4096, "portable ws(64) > ws(4096)");
                CHECK_TRUE(codec->workspace_bytes(1408u) <= ws_4096, "portable ws(1408) > ws(4096)");
                CHECK_TRUE(codec->workspace_bytes(4608u) <= ws_65536, "portable ws(4608) > ws(65536)");
                CHECK_TRUE(ws_262144 <= ws_65536, "portable ws(262144) grew above chunk-capped ws(65536)");
                for (size_t q : queries) {
                    CHECK_TRUE(codec->verify_workspace_bytes(q) <= codec->workspace_bytes(q),
                               "portable verify_ws > encode_ws");
                }

                // PreparedRepairPlan workspace must never exceed one-shot decode workspace
                for (uint32_t e : {1u, 4u, 16u}) {
                    std::vector<uint8_t> emask(wc.K + wc.M, 0u);
                    for (uint32_t i = 0u; i < e; ++i) emask[(i * 13u) % wc.K] = 1u;
                    cheetah_core::PreparedRepairPlan pplan{};
                    CHECK_TRUE(codec->prepare_repair_plan(emask.data(), DecodeMode::RecoverDataOnly, pplan) ==
                                   CodecStatus::Ok,
                               "portable prepare_repair_plan failed");
                    for (size_t q : {size_t{64u}, size_t{4608u}, size_t{65536u}}) {
                        CHECK_TRUE(codec->prepared_repair_workspace_bytes(pplan, q) <= codec->workspace_bytes(q),
                                   "portable prepared_repair_ws > one-shot ws");
                    }
                }

                // Public CheetahPlan off-hint invariance & ceiling check across hint_shard_bytes
                std::vector<size_t> ref_enc(std::size(queries), 0u);
                std::vector<size_t> ref_ver(std::size(queries), 0u);
                for (size_t hi = 0u; hi < std::size(hints); ++hi) {
                    CheetahOptions opts = cheetah_options_default();
                    opts.engine = wc.pub_eng;
                    opts.cpu_isa = entry.isa;
                    opts.num_threads = 2u;
                    opts.hint_shard_bytes = hints[hi];
                    PlanGuard pg;
                    CHECK_TRUE(::cheetah_plan_create(wc.K, wc.M, &opts, &pg.plan) == CHEETAH_SUCCESS && pg.plan != nullptr,
                               "off-hint portable plan_create failed");
                    CHECK_TRUE(cheetah_plan_isa(pg.plan) == entry.isa, "off-hint portable plan_isa mismatch");
                    for (size_t qi = 0u; qi < std::size(queries); ++qi) {
                        const size_t ew = cheetah_test_v2::plan_ws_bytes(pg.plan, queries[qi]);
                        const size_t vw = cheetah_test_v2::plan_ver_ws_bytes(pg.plan, queries[qi]);
                        CHECK_TRUE(vw <= ew, "public verify_ws > encode_ws");
                        if (hi == 0u) {
                            ref_enc[qi] = ew;
                            ref_ver[qi] = vw;
                        } else {
                            // R2-P1-28: queries[4] == 65536u is the 64 KiB streaming slab ceiling!
                            CHECK_TRUE(ew <= ref_enc[4], "off-hint encode scratch exceeded 64 KiB slab ceiling");
                            CHECK_TRUE(vw <= ref_ver[4], "off-hint verify scratch exceeded 64 KiB slab ceiling");
                        }
                    }
                }
            }
        }
    }

    // 2. PortableTowerLCH bounded q <= 128 deferred-shear cross-ISA differential parity
    struct DsCase { uint32_t K; uint32_t M; size_t S; uint16_t gamma; };
    const DsCase ds_cases[] = {
        {512u, 16u, 192u, 0u},       // q = 16, st_begin = 0
        {512u, 64u, 1472u, 0u},      // q = 64, st_begin = 1
        {1024u, 128u, 1472u, 0u},    // q = 128, st_begin = 2 (max bounded q!)
        {512u, 128u, 256u, 0x0013u}, // q = 128, nonzero GF8 gamma
        {512u, 256u, 256u, 0u},      // q = 256 (must stay non-deferred!)
    };
    for (const auto& dc : ds_cases) {
        const uint32_t N = dc.K + dc.M;
        ScheduleConfig sc_pl{};
        sc_pl.N = N;
        sc_pl.K = dc.K;
        sc_pl.M = dc.M;
        sc_pl.family = CodecFamily::Regime2B_TowerLCH;
        sc_pl.symbol_bits = 16u;
        sc_pl.num_threads = 4u;
        sc_pl.chunk_bytes = 4096u;
        sc_pl.use_planar_layout = true;
        sc_pl.basis.affine_shift = dc.gamma;

        ScheduleConfig sc_il = sc_pl;
        sc_il.use_planar_layout = false;

        auto ref_il = make_portable_codec(sc_il, CHEETAH_ISA_SCALAR);
        const PortableKernelTable* scalar_kt = isas[0].kt;
        std::vector<AlignedBuf> data_pl(dc.K), data_il(dc.K), par_il(dc.M), par_ref_pl(dc.M);
        std::vector<const uint8_t*> d_pl(dc.K), d_il(dc.K);
        std::vector<uint8_t*> p_il(dc.M);
        for (uint32_t j = 0u; j < dc.K; ++j) {
            data_pl[j] = AlignedBuf(dc.S);
            data_il[j] = AlignedBuf(dc.S);
            rng.fill(data_pl[j].ptr, dc.S);
            scalar_kt->interleave_64B(data_il[j].ptr, data_pl[j].ptr, dc.S);
            d_pl[j] = data_pl[j].ptr;
            d_il[j] = data_il[j].ptr;
        }
        for (uint32_t r = 0u; r < dc.M; ++r) {
            par_il[r] = AlignedBuf(dc.S);
            par_ref_pl[r] = AlignedBuf(dc.S);
            p_il[r] = par_il[r].ptr;
        }
        CodecWorkspace rws;
        rws.ensure(ref_il->workspace_bytes(dc.S), false, false);
        CHECK_TRUE(ref_il->encode(d_il.data(), p_il.data(), dc.S, rws, nullptr) == CodecStatus::Ok,
                   "PortableTowerLCH ref interleaved encode failed");
        for (uint32_t r = 0u; r < dc.M; ++r) {
            scalar_kt->deinterleave_64B(par_ref_pl[r].ptr, par_il[r].ptr, dc.S);
        }

        for (const auto& entry : isas) {
            auto c_pl = make_portable_codec(sc_pl, entry.isa);
            std::vector<AlignedBuf> par_got(dc.M);
            std::vector<uint8_t*> p_got(dc.M);
            for (uint32_t r = 0u; r < dc.M; ++r) {
                par_got[r] = AlignedBuf(dc.S);
                std::memset(par_got[r].ptr, 0xCC, dc.S);
                p_got[r] = par_got[r].ptr;
            }
            CodecWorkspace ws;
            ws.ensure(c_pl->workspace_bytes(dc.S), false, false);
            CHECK_TRUE(c_pl->encode(d_pl.data(), p_got.data(), dc.S, ws, pool.get()) == CodecStatus::Ok,
                       "PortableTowerLCH planar deferred encode failed");
            for (uint32_t r = 0u; r < dc.M; ++r) {
                CHECK_TRUE(std::memcmp(par_got[r].ptr, par_ref_pl[r].ptr, dc.S) == 0,
                           "PortableTowerLCH planar deferred-shear mismatch vs non-deferred ref");
            }
        }
    }
    std::printf("  [PASS] Dynamic workspace ceilings (off-hint S=64..262144 + prepared repair) & PortableTowerLCH q<=128 DS (%zu ISAs)\n",
                isas.size());
}

// ============================================================================
// 6b. Mode A Cycle-1 Tests: C-3d W2/W3 (1,024-Pair PMULL.P8 Proof + Precomp
//     Toom-2.5/Sub16) & Priority-2 Non-GFNI q<=128 Shear Kernels + 256+32 Codec
// ============================================================================

static void test_cycle1_c3d_and_shear(const std::vector<IsaEntry>& isas) {
    using cheetah_core::r2b32::LinTw32;
    using cheetah_core::r2b32::R2B32KernelTable;
    using cheetah_core::r2b32::R2B32LocatorOps;
    Rng64 rng(0xC1C3D00051EA7711ULL);

    // ------------------------------------------------------------------------
    // A. Exhaustive 1,024 Binary Basis Pair (32 x 32) Mathematical Proof of
    //    C-3d W3 AArch64 PMULL.P8 Deferred-0x11D-Reduction Toom-2.5 & Sub16!
    // ------------------------------------------------------------------------
    {
        auto clmul8 = [](uint8_t a, uint8_t b, uint8_t& lo, uint8_t& hi) noexcept {
            uint16_t acc = 0u;
            for (unsigned bit = 0u; bit < 8u; ++bit) {
                if ((b & (1u << bit)) != 0u) {
                    acc = static_cast<uint16_t>(acc ^ (static_cast<uint16_t>(a) << bit));
                }
            }
            lo = static_cast<uint8_t>(acc & 0xFFu);
            hi = static_cast<uint8_t>(acc >> 8u);
        };
        auto neon_reduce_p16 = [](uint8_t lo, uint8_t hi) noexcept -> uint8_t {
            // Exact model of neon_reduce_pmull_p8: lo ^ gf8_mul(0x1D, hi)
            return static_cast<uint8_t>(lo ^ cheetah_core::gf256_mul(0x1Du, hi));
        };
        auto pmull_acc = [&](uint8_t& lo, uint8_t& hi, uint8_t a, uint8_t b) noexcept {
            uint8_t plo = 0u, phi = 0u;
            clmul8(a, b, plo, phi);
            lo = static_cast<uint8_t>(lo ^ plo);
            hi = static_cast<uint8_t>(hi ^ phi);
        };
        auto neon_toom7_eval = [&](uint32_t x, uint8_t ev[7]) noexcept {
            const uint8_t a0 = static_cast<uint8_t>(x & 0xFFu);
            const uint8_t a1 = static_cast<uint8_t>((x >> 8u) & 0xFFu);
            const uint8_t a2 = static_cast<uint8_t>((x >> 16u) & 0xFFu);
            const uint8_t a3 = static_cast<uint8_t>((x >> 24u) & 0xFFu);
            auto pm8 = [&](uint8_t v, uint8_t c) noexcept -> uint8_t {
                uint8_t lo = 0u, hi = 0u;
                clmul8(v, c, lo, hi);
                return neon_reduce_p16(lo, hi);
            };
            // Exact 0x11D Toom-2.5 evaluation constants (invA=0x6C, zeta=0xD7, gamma=0x2E)
            const uint8_t m1 = pm8(a1, 0x6Cu);
            const uint8_t m3 = pm8(a3, 0x6Cu);
            const uint8_t bz = static_cast<uint8_t>(a2 ^ m3);
            const uint8_t mz = pm8(bz, 0xD7u);
            const uint8_t s23 = static_cast<uint8_t>(a2 ^ a3);
            const uint8_t mg1 = pm8(static_cast<uint8_t>(m1 ^ s23), 0x2Eu);
            const uint8_t mg2 = pm8(m3, 0x2Eu);
            const uint8_t e3 = static_cast<uint8_t>(a0 ^ m1 ^ mz);
            const uint8_t e5 = static_cast<uint8_t>(a0 ^ a1 ^ a3 ^ mg1);
            ev[0] = a0;
            ev[1] = static_cast<uint8_t>(a0 ^ a2);
            ev[2] = a3;
            ev[3] = e3;
            ev[4] = static_cast<uint8_t>(e3 ^ bz);
            ev[5] = e5;
            ev[6] = static_cast<uint8_t>(e5 ^ s23 ^ mg2);
        };
        auto neon_toom7_reconstruct = [&](const uint8_t acc_lo[7],
                                          const uint8_t acc_hi[7]) noexcept -> uint32_t {
            uint8_t p[7];
            for (int k = 0; k < 7; ++k) p[k] = neon_reduce_p16(acc_lo[k], acc_hi[k]);
            const uint8_t p01 = static_cast<uint8_t>(p[0] ^ p[1]);
            const uint8_t p34 = static_cast<uint8_t>(p[3] ^ p[4]);
            const uint8_t p56 = static_cast<uint8_t>(p[5] ^ p[6]);
            uint8_t lo = 0u, hi = 0u;
            pmull_acc(lo, hi, p[0], 0xBDu);
            pmull_acc(lo, hi, p[2], 0x89u);
            pmull_acc(lo, hi, p[3], 0x03u);
            pmull_acc(lo, hi, p[4], 0x67u);
            pmull_acc(lo, hi, p[5], 0xBEu);
            pmull_acc(lo, hi, p[6], 0x66u);
            const uint8_t c0 = neon_reduce_p16(lo, hi);

            lo = 0u; hi = 0u;
            pmull_acc(lo, hi, p[0], 0x2Eu);
            pmull_acc(lo, hi, p[2], 0x69u);
            pmull_acc(lo, hi, p[3], 0x4Du);
            pmull_acc(lo, hi, p[4], 0xF4u);
            pmull_acc(lo, hi, p[5], 0x19u);
            pmull_acc(lo, hi, p[6], 0x8Eu);
            const uint8_t c1 = neon_reduce_p16(lo, hi);

            lo = 0u; hi = 0u;
            pmull_acc(lo, hi, p01, 0xBDu);
            pmull_acc(lo, hi, p34, 0x64u);
            pmull_acc(lo, hi, p56, 0xD8u);
            const uint8_t c2 = neon_reduce_p16(lo, hi);

            lo = 0u; hi = 0u;
            pmull_acc(lo, hi, p01, 0x2Eu);
            pmull_acc(lo, hi, p34, 0xB9u);
            pmull_acc(lo, hi, p56, 0x97u);
            const uint8_t c3 = neon_reduce_p16(lo, hi);

            return static_cast<uint32_t>(c0) |
                   (static_cast<uint32_t>(c1) << 8u) |
                   (static_cast<uint32_t>(c2) << 16u) |
                   (static_cast<uint32_t>(c3) << 24u);
        };

        // 1. Exhaustive 32 x 32 = 1,024 binary basis pairs for Toom-2.5 PMULL.P8!
        for (unsigned bi = 0u; bi < 32u; ++bi) {
            const uint32_t a = uint32_t{1u} << bi;
            uint8_t ea[7];
            neon_toom7_eval(a, ea);
            for (unsigned bj = 0u; bj < 32u; ++bj) {
                const uint32_t w = uint32_t{1u} << bj;
                uint8_t ew[7];
                cheetah_core::r2b32::toom7_eval_u32_bytes(
                    static_cast<uint8_t>(w & 0xFFu),
                    static_cast<uint8_t>((w >> 8u) & 0xFFu),
                    static_cast<uint8_t>((w >> 16u) & 0xFFu),
                    static_cast<uint8_t>((w >> 24u) & 0xFFu), ew);
                uint8_t acc_lo[7]{}, acc_hi[7]{};
                for (int k = 0; k < 7; ++k) clmul8(ea[k], ew[k], acc_lo[k], acc_hi[k]);
                const uint32_t got = neon_toom7_reconstruct(acc_lo, acc_hi);
                const uint32_t exp = cheetah_core::tower32_mul(a, w, kDefaultTowerAlpha, kDefaultTowerBeta);
                CHECK_TRUE(got == exp, "W3 NEON PMULL.P8 Toom-2.5 basis-pair mismatch");
            }
        }
        // 2. Multi-source deferred-0x11D linearity check (count = 1..17 random GF(2^32) sums)
        for (uint32_t cnt = 1u; cnt <= 17u; ++cnt) {
            uint8_t acc_lo[7]{}, acc_hi[7]{};
            uint32_t exp = 0u;
            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint32_t a = static_cast<uint32_t>(rng.next());
                const uint32_t w = static_cast<uint32_t>(rng.next());
                uint8_t ea[7], ew[7];
                neon_toom7_eval(a, ea);
                cheetah_core::r2b32::toom7_eval_u32_bytes(
                    static_cast<uint8_t>(w & 0xFFu),
                    static_cast<uint8_t>((w >> 8u) & 0xFFu),
                    static_cast<uint8_t>((w >> 16u) & 0xFFu),
                    static_cast<uint8_t>((w >> 24u) & 0xFFu), ew);
                for (int k = 0; k < 7; ++k) pmull_acc(acc_lo[k], acc_hi[k], ea[k], ew[k]);
                exp ^= cheetah_core::tower32_mul(a, w, kDefaultTowerAlpha, kDefaultTowerBeta);
            }
            CHECK_TRUE(neon_toom7_reconstruct(acc_lo, acc_hi) == exp,
                       "W3 NEON PMULL.P8 Toom-2.5 multi-source accumulation mismatch");
        }
        // 3. Exhaustive 32 x 16 = 512 basis pairs for Sub16 PMULL.P8 (default alpha=0x20 & custom 0x21)
        for (uint8_t alpha : {kDefaultTowerAlpha, uint8_t{0x21u}}) {
            const uint16_t beta = static_cast<uint16_t>(static_cast<uint16_t>(alpha) << 8u);
            for (unsigned bi = 0u; bi < 32u; ++bi) {
                const uint32_t a = uint32_t{1u} << bi;
                const uint8_t ab[4] = {
                    static_cast<uint8_t>(a & 0xFFu), static_cast<uint8_t>((a >> 8u) & 0xFFu),
                    static_cast<uint8_t>((a >> 16u) & 0xFFu), static_cast<uint8_t>((a >> 24u) & 0xFFu)
                };
                for (unsigned bj = 0u; bj < 16u; ++bj) {
                    const uint16_t w16 = static_cast<uint16_t>(1u << bj);
                    const TowerTwiddle tw16 = make_tower_twiddle(w16, alpha);
                    const uint8_t wk[3] = {tw16.k0, tw16.k1, tw16.k2};
                    uint8_t outb[4]{};
                    for (int half = 0; half < 2; ++half) {
                        const uint8_t e0 = ab[half * 2];
                        const uint8_t e1 = ab[half * 2 + 1];
                        const uint8_t ev3[3] = {e0, e1, static_cast<uint8_t>(e0 ^ e1)};
                        uint8_t p[3];
                        for (int k = 0; k < 3; ++k) {
                            uint8_t lo = 0u, hi = 0u;
                            clmul8(ev3[k], wk[k], lo, hi);
                            p[k] = neon_reduce_p16(lo, hi);
                        }
                        outb[half * 2] = static_cast<uint8_t>(p[0] ^ p[1]);
                        outb[half * 2 + 1] = static_cast<uint8_t>(p[2] ^ p[0]);
                    }
                    const uint32_t got = static_cast<uint32_t>(outb[0]) |
                                         (static_cast<uint32_t>(outb[1]) << 8u) |
                                         (static_cast<uint32_t>(outb[2]) << 16u) |
                                         (static_cast<uint32_t>(outb[3]) << 24u);
                    const uint32_t exp = cheetah_core::tower32_mul(a, static_cast<uint32_t>(w16), alpha, beta);
                    CHECK_TRUE(got == exp, "W3 NEON PMULL.P8 Sub16 basis-pair mismatch");
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // B. C-3d W2 bary32_accum_toom7_precomp & bary32_accum_sub16_precomp
    //    Differential Parity Across All Live Host ISAs (NR=1..8, 64B tails!)
    // ------------------------------------------------------------------------
    {
        struct R2BPreEntry { CheetahCpuIsa isa; const char* name; const R2B32KernelTable* rt; };
        std::vector<R2BPreEntry> rts;
        for (const auto& e : isas) {
            if (e.kt->r2b32) rts.push_back(R2BPreEntry{e.isa, e.kt->isa_name, e.kt->r2b32});
        }
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI)) {
            rts.push_back(R2BPreEntry{CHEETAH_ISA_AVX2_GFNI, "AVX2_GFNI",
                                      &cheetah_core::r2b32::r2b32_kernels_avx2_gfni()});
        }
# if defined(CHEETAH_HAS_AVX512_GFNI)
        if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI)) {
            rts.push_back(R2BPreEntry{CHEETAH_ISA_AVX512_GFNI, "AVX512_GFNI",
                                      &cheetah_core::r2b32::r2b32_kernels_avx512_gfni()});
        }
# endif
#endif
        for (const auto& entry : rts) {
            const bool expect_precomp =
                (entry.isa == CHEETAH_ISA_AVX2 || entry.isa == CHEETAH_ISA_AVX512 ||
                 entry.isa == CHEETAH_ISA_AVX2_GFNI || entry.isa == CHEETAH_ISA_AVX512_GFNI
#if defined(__aarch64__) || defined(_M_ARM64)
                 || entry.isa == CHEETAH_ISA_NEON
#endif
                );
            if (expect_precomp) {
                CHECK_TRUE(entry.rt->bary32_accum_toom7_precomp != nullptr,
                           "expected non-null bary32_accum_toom7_precomp on SIMD ISA");
                CHECK_TRUE(entry.rt->bary32_accum_sub16_precomp != nullptr,
                           "expected non-null bary32_accum_sub16_precomp on SIMD ISA");
            }
        }
        const R2B32KernelTable* scalar_rt = isas[0].kt->r2b32;
        const size_t pre_off = 64u;
        const size_t pre_lens[] = {64u, 128u, 192u, 320u};
        const uint32_t pre_counts[] = {0u, 1u, 7u, 16u, 17u, 65u};

        for (size_t len : pre_lens) {
            const size_t total = pre_off + len;
            for (uint32_t cnt : pre_counts) {
                std::vector<AlignedBuf> src_b(cnt);
                std::vector<const uint8_t*> sptrs(cnt, nullptr);
                for (uint32_t j = 0u; j < cnt; ++j) {
                    src_b[j] = AlignedBuf(total);
                    rng.fill(src_b[j].ptr, total);
                    sptrs[j] = src_b[j].ptr;
                }
                for (uint32_t nr = 1u; nr <= 8u; ++nr) {
                    std::vector<std::vector<Tower32Twiddle>> tw32(nr, std::vector<Tower32Twiddle>(cnt));
                    std::vector<std::vector<Tower32Twiddle>> tw16_custom(nr, std::vector<Tower32Twiddle>(cnt));
                    std::array<std::vector<uint8_t>, 7> w7;
                    std::array<std::vector<uint8_t>, 3> w3_custom;
                    for (int p = 0; p < 7; ++p) w7[p].assign(static_cast<size_t>(cnt) * 8u, 0u);
                    for (int p = 0; p < 3; ++p) w3_custom[p].assign(static_cast<size_t>(cnt) * 8u, 0u);
                    constexpr uint8_t kCustAlpha = 0x21u;
                    constexpr uint16_t kCustBeta = static_cast<uint16_t>(uint16_t{kCustAlpha} << 8u);

                    for (uint32_t r = 0u; r < nr; ++r) {
                        for (uint32_t j = 0u; j < cnt; ++j) {
                            const uint32_t w = (j == 0u && r == 0u) ? 0u
                                             : (j == 1u && r == 0u) ? 1u
                                                                    : static_cast<uint32_t>(rng.next());
                            tw32[r][j] = make_tower32_twiddle(w);
                            uint8_t ev7[7];
                            cheetah_core::r2b32::toom7_eval_u32_bytes(
                                static_cast<uint8_t>(w & 0xFFu),
                                static_cast<uint8_t>((w >> 8u) & 0xFFu),
                                static_cast<uint8_t>((w >> 16u) & 0xFFu),
                                static_cast<uint8_t>((w >> 24u) & 0xFFu), ev7);
                            for (int p = 0; p < 7; ++p) w7[p][static_cast<size_t>(j) * 8u + r] = ev7[p];

                            const uint16_t w16 = static_cast<uint16_t>(w & 0xFFFFu);
                            tw16_custom[r][j] = make_tower32_twiddle(w16, kCustAlpha, kCustBeta);
                            const TowerTwiddle t16 = make_tower_twiddle(w16, kCustAlpha);
                            w3_custom[0][static_cast<size_t>(j) * 8u + r] = t16.k0;
                            w3_custom[1][static_cast<size_t>(j) * 8u + r] = t16.k1;
                            w3_custom[2][static_cast<size_t>(j) * 8u + r] = t16.k2;
                        }
                    }
                    const uint8_t* w7p[7];
                    for (int p = 0; p < 7; ++p) w7p[p] = w7[p].data();
                    const uint8_t* w3p[3] = {w3_custom[0].data(), w3_custom[1].data(), w3_custom[2].data()};

                    std::vector<AlignedBuf> init_d(nr);
                    for (uint32_t r = 0u; r < nr; ++r) {
                        init_d[r] = AlignedBuf(total);
                        rng.fill(init_d[r].ptr, total);
                    }
                    for (int fb_i = 0; fb_i < 2; ++fb_i) {
                        const bool fb = (fb_i != 0);
                        std::vector<AlignedBuf> ref7(nr), ref3(nr);
                        for (uint32_t r = 0u; r < nr; ++r) {
                            ref7[r] = AlignedBuf(total);
                            ref3[r] = AlignedBuf(total);
                            std::memcpy(ref7[r].ptr, init_d[r].ptr, total);
                            std::memcpy(ref3[r].ptr, init_d[r].ptr, total);
                            scalar_rt->bary32_accum_1(ref7[r].ptr, sptrs.data(), tw32[r].data(),
                                                      cnt, pre_off, len, fb, false);
                            scalar_rt->bary32_accum_1(ref3[r].ptr, sptrs.data(), tw16_custom[r].data(),
                                                      cnt, pre_off, len, fb, false);
                        }
                        for (const auto& entry : rts) {
                            if (entry.rt->bary32_accum_toom7_precomp != nullptr) {
                                std::vector<AlignedBuf> got(nr);
                                std::vector<uint8_t*> gptrs(nr);
                                for (uint32_t r = 0u; r < nr; ++r) {
                                    got[r] = AlignedBuf(total);
                                    std::memcpy(got[r].ptr, init_d[r].ptr, total);
                                    gptrs[r] = got[r].ptr;
                                }
                                entry.rt->bary32_accum_toom7_precomp(
                                    nr, gptrs.data(), sptrs.data(), w7p, cnt, pre_off, len, fb, false);
                                for (uint32_t r = 0u; r < nr; ++r) {
                                    CHECK_TRUE(std::memcmp(got[r].ptr, ref7[r].ptr, total) == 0,
                                               "bary32_accum_toom7_precomp parity mismatch");
                                }
                            }
                            if (entry.rt->bary32_accum_sub16_precomp != nullptr) {
                                std::vector<AlignedBuf> got(nr);
                                std::vector<uint8_t*> gptrs(nr);
                                for (uint32_t r = 0u; r < nr; ++r) {
                                    got[r] = AlignedBuf(total);
                                    std::memcpy(got[r].ptr, init_d[r].ptr, total);
                                    gptrs[r] = got[r].ptr;
                                }
                                entry.rt->bary32_accum_sub16_precomp(
                                    nr, gptrs.data(), sptrs.data(), w3p, cnt, pre_off, len, fb, false);
                                for (uint32_t r = 0u; r < nr; ++r) {
                                    CHECK_TRUE(std::memcmp(got[r].ptr, ref3[r].ptr, total) == 0,
                                               "bary32_accum_sub16_precomp parity mismatch");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // C. Priority-2 Non-GFNI Shear Kernels Differential Parity vs Scalar
    //    (gf8_r4_{inv_from_ptrs,fwd_to_ptrs}, sub_r8_*, sub_r4_inv_xor_acc,
    //     tower32_* & deferred_shear_ops->tower32_st0_{inv,fwd} across all 7
    //     Twiddle32Kind and even/odd out_lim!)
    // ------------------------------------------------------------------------
    {
        const PortableKernelTable* skt = isas[0].kt;
        const R2B32KernelTable* srt = skt->r2b32;
        for (const auto& entry : isas) {
            CHECK_TRUE(entry.kt->gf8_r4_inv_from_ptrs != nullptr,
                       "expected non-null gf8_r4_inv_from_ptrs on portable ISA");
            CHECK_TRUE(entry.kt->gf8_r4_fwd_to_ptrs != nullptr,
                       "expected non-null gf8_r4_fwd_to_ptrs on portable ISA");
            CHECK_TRUE(entry.kt->r2b32 != nullptr &&
                           entry.kt->r2b32->sub_r4_inv_from_ptrs != nullptr,
                       "expected non-null r2b32 sub_r4_inv_from_ptrs on portable ISA");
        }

        // C1. gf8_r4_inv_from_ptrs & gf8_r4_fwd_to_ptrs (all 16 null masks, 4 twiddle zero/nz modes, odd tails)
        const size_t r4_lens[] = {0u, 1u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 192u, 576u};
        const uint8_t tw_modes[4][3] = {
            {0x00u, 0x00u, 0xA7u},
            {0x00u, 0x3Bu, 0x5Du},
            {0x71u, 0x00u, 0xC4u},
            {0x29u, 0xE3u, 0x8Fu},
        };
        const size_t r4_off = 19u;
        for (size_t len : r4_lens) {
            const size_t row_step = (len + 63u) & ~size_t{63u};
            const size_t buf_sz = r4_off + len + 17u;
            std::array<AlignedBuf, 4> sb;
            for (int r = 0; r < 4; ++r) {
                sb[r] = AlignedBuf(buf_sz);
                rng.fill(sb[r].ptr, buf_sz);
            }
            for (int tm = 0; tm < 4; ++tm) {
                const uint8_t tw02 = tw_modes[tm][0];
                const uint8_t tw01 = tw_modes[tm][1];
                const uint8_t tw23 = tw_modes[tm][2];
                for (unsigned mask = 0u; mask < 16u; ++mask) {
                    const uint8_t* sp[4];
                    for (int r = 0; r < 4; ++r) sp[r] = ((mask >> r) & 1u) ? sb[r].ptr : nullptr;
                    AlignedBuf ref_inv(size_t{4u} * std::max<size_t>(row_step, 64u));
                    std::memset(ref_inv.ptr, 0xAA, ref_inv.size);
                    if (len > 0u) {
                        for (int r = 0; r < 4; ++r) {
                            uint8_t* dst_r = ref_inv.ptr + static_cast<size_t>(r) * row_step;
                            if (sp[r]) std::memcpy(dst_r, sp[r] + r4_off, len);
                            else std::memset(dst_r, 0, len);
                        }
                        skt->gf8_r4_inv(ref_inv.ptr, ref_inv.ptr + row_step,
                                        ref_inv.ptr + 2u * row_step, ref_inv.ptr + 3u * row_step,
                                        len, tw02, tw01, tw23);
                    }
                    // Reference fwd_to_ptrs from ref_inv
                    std::array<AlignedBuf, 4> ref_fwd;
                    for (int r = 0; r < 4; ++r) {
                        ref_fwd[r] = AlignedBuf(buf_sz);
                        std::memset(ref_fwd[r].ptr, static_cast<uint8_t>(0x50 + r), buf_sz);
                    }
                    if (len > 0u) {
                        AlignedBuf tmp_fwd(ref_inv.size);
                        std::memcpy(tmp_fwd.ptr, ref_inv.ptr, ref_inv.size);
                        skt->gf8_r4_fwd(tmp_fwd.ptr, tmp_fwd.ptr + row_step,
                                        tmp_fwd.ptr + 2u * row_step, tmp_fwd.ptr + 3u * row_step,
                                        len, tw02, tw01, tw23);
                        for (int r = 0; r < 4; ++r) {
                            if ((mask >> r) & 1u) {
                                std::memcpy(ref_fwd[r].ptr + r4_off,
                                            tmp_fwd.ptr + static_cast<size_t>(r) * row_step, len);
                            }
                        }
                    }

                    for (const auto& entry : isas) {
                        if (entry.kt->gf8_r4_inv_from_ptrs != nullptr) {
                            AlignedBuf got(ref_inv.size);
                            std::memset(got.ptr, 0xAA, got.size);
                            entry.kt->gf8_r4_inv_from_ptrs(got.ptr, row_step, sp, r4_off, len,
                                                           tw02, tw01, tw23);
                            CHECK_TRUE(std::memcmp(got.ptr, ref_inv.ptr, got.size) == 0,
                                       "gf8_r4_inv_from_ptrs parity mismatch");
                        }
                        if (entry.kt->r2b32 && entry.kt->r2b32->sub_r4_inv_from_ptrs != nullptr) {
                            AlignedBuf got(ref_inv.size);
                            std::memset(got.ptr, 0xAA, got.size);
                            entry.kt->r2b32->sub_r4_inv_from_ptrs(got.ptr, row_step, sp, r4_off, len,
                                                                  tw02, tw01, tw23);
                            CHECK_TRUE(std::memcmp(got.ptr, ref_inv.ptr, got.size) == 0,
                                       "r2b32.sub_r4_inv_from_ptrs parity mismatch");
                        }
                        if (entry.kt->gf8_r4_fwd_to_ptrs != nullptr) {
                            std::array<AlignedBuf, 4> got_f;
                            uint8_t* dp[4];
                            for (int r = 0; r < 4; ++r) {
                                got_f[r] = AlignedBuf(buf_sz);
                                std::memset(got_f[r].ptr, static_cast<uint8_t>(0x50 + r), buf_sz);
                                dp[r] = ((mask >> r) & 1u) ? got_f[r].ptr : nullptr;
                            }
                            entry.kt->gf8_r4_fwd_to_ptrs(dp, r4_off, ref_inv.ptr, row_step, len,
                                                         tw02, tw01, tw23);
                            for (int r = 0; r < 4; ++r) {
                                CHECK_TRUE(std::memcmp(got_f[r].ptr, ref_fwd[r].ptr, buf_sz) == 0,
                                           "gf8_r4_fwd_to_ptrs parity mismatch");
                            }
                        }
                    }
                }
            }
        }

        // C2. sub_r8_{fwd,inv,fwd_oop,inv_xor_acc} & sub_r4_inv_xor_acc (crossing 512B strip!)
        const uint8_t r8_tw_sets[2][7] = {
            {0x00u, 0x00u, 0x73u, 0x00u, 0x41u, 0x89u, 0xC2u},
            {0x5Bu, 0x1Au, 0xE7u, 0x33u, 0x9Du, 0x64u, 0xF1u},
        };
        for (size_t bytes : {size_t{64u}, size_t{128u}, size_t{192u}, size_t{512u}, size_t{576u}, size_t{1024u}}) {
            const size_t step = bytes + 64u;
            AlignedBuf src8(8u * step), acc8_init(8u * step);
            rng.fill(src8.ptr, src8.size);
            rng.fill(acc8_init.ptr, acc8_init.size);
            for (int ts = 0; ts < 2; ++ts) {
                const uint8_t* tw7 = r8_tw_sets[ts];
                AlignedBuf ref_fwd(src8.size), ref_inv(src8.size), ref_oop(src8.size), ref_xacc(src8.size);
                AlignedBuf ref_r4_xacc(4u * step);
                std::memcpy(ref_fwd.ptr, src8.ptr, src8.size);
                std::memcpy(ref_inv.ptr, src8.ptr, src8.size);
                std::memset(ref_oop.ptr, 0xEE, src8.size);
                std::memcpy(ref_xacc.ptr, acc8_init.ptr, src8.size);
                std::memcpy(ref_r4_xacc.ptr, acc8_init.ptr, 4u * step);
                srt->sub_r8_fwd(ref_fwd.ptr, step, tw7, bytes);
                srt->sub_r8_inv(ref_inv.ptr, step, tw7, bytes);
                srt->sub_r8_fwd_oop(ref_oop.ptr, src8.ptr, step, tw7, bytes);
                srt->sub_r8_inv_xor_acc(ref_xacc.ptr, src8.ptr, step, tw7, bytes);
                srt->sub_r4_inv_xor_acc(ref_r4_xacc.ptr, src8.ptr, step, tw7[0], tw7[1], tw7[2], bytes);
                for (size_t idx = 1u; idx < isas.size(); ++idx) {
                    const R2B32KernelTable* grt = isas[idx].kt->r2b32;
                    AlignedBuf gf(src8.size), gi(src8.size), go(src8.size), gx(src8.size), gr4(4u * step);
                    std::memcpy(gf.ptr, src8.ptr, src8.size);
                    std::memcpy(gi.ptr, src8.ptr, src8.size);
                    std::memset(go.ptr, 0xEE, src8.size);
                    std::memcpy(gx.ptr, acc8_init.ptr, src8.size);
                    std::memcpy(gr4.ptr, acc8_init.ptr, 4u * step);
                    grt->sub_r8_fwd(gf.ptr, step, tw7, bytes);
                    grt->sub_r8_inv(gi.ptr, step, tw7, bytes);
                    grt->sub_r8_fwd_oop(go.ptr, src8.ptr, step, tw7, bytes);
                    grt->sub_r8_inv_xor_acc(gx.ptr, src8.ptr, step, tw7, bytes);
                    grt->sub_r4_inv_xor_acc(gr4.ptr, src8.ptr, step, tw7[0], tw7[1], tw7[2], bytes);
                    CHECK_TRUE(std::memcmp(gf.ptr, ref_fwd.ptr, src8.size) == 0, "sub_r8_fwd parity mismatch");
                    CHECK_TRUE(std::memcmp(gi.ptr, ref_inv.ptr, src8.size) == 0, "sub_r8_inv parity mismatch");
                    CHECK_TRUE(std::memcmp(go.ptr, ref_oop.ptr, src8.size) == 0, "sub_r8_fwd_oop parity mismatch");
                    CHECK_TRUE(std::memcmp(gx.ptr, ref_xacc.ptr, src8.size) == 0, "sub_r8_inv_xor_acc parity mismatch");
                    CHECK_TRUE(std::memcmp(gr4.ptr, ref_r4_xacc.ptr, 4u * step) == 0, "sub_r4_inv_xor_acc parity mismatch");
                }
            }
        }

        // C3. tower32_{scale,scale_xor,r2_fwd,r2_inv} + deferred_shear_ops->tower32_st0_{inv,fwd}
        //     across ALL 7 Twiddle32Kind & even/odd out_lim!
        const uint32_t kind_vals[7] = {
            0x00000000u,  // Zero
            0x00000001u,  // One
            0x000000A7u,  // GF256
            0x00003B91u,  // GF65536
            0x5E210000u,  // ImaginaryV
            0x3B913B91u,  // DiagonalV
            0x8F21C409u,  // General32
        };
        for (size_t bytes : {size_t{128u}, size_t{256u}, size_t{384u}, size_t{640u}}) {
            AlignedBuf a(bytes), b(bytes);
            rng.fill(a.ptr, bytes);
            rng.fill(b.ptr, bytes);
            for (uint32_t w : kind_vals) {
                const Tower32Twiddle tw = make_tower32_twiddle(w);
                AlignedBuf rs(bytes), rsx(bytes), rf_x(bytes), rf_y(bytes), ri_x(bytes), ri_y(bytes);
                std::memset(rs.ptr, 0xA5, bytes);
                std::memcpy(rsx.ptr, b.ptr, bytes);
                std::memcpy(rf_x.ptr, a.ptr, bytes); std::memcpy(rf_y.ptr, b.ptr, bytes);
                std::memcpy(ri_x.ptr, a.ptr, bytes); std::memcpy(ri_y.ptr, b.ptr, bytes);
                srt->tower32_scale(rs.ptr, a.ptr, tw, bytes);
                srt->tower32_scale_xor(rsx.ptr, a.ptr, tw, bytes);
                srt->tower32_r2_fwd(rf_x.ptr, rf_y.ptr, tw, bytes);
                srt->tower32_r2_inv(ri_x.ptr, ri_y.ptr, tw, bytes);
                if (w == 0u) {
                    for (size_t bi = 0u; bi < bytes; ++bi) {
                        CHECK_TRUE(rs.ptr[bi] == 0u, "scalar tower32_scale(Zero) must zero destination");
                    }
                } else if (w == 1u) {
                    CHECK_TRUE(std::memcmp(rs.ptr, a.ptr, bytes) == 0,
                               "scalar tower32_scale(One) must copy source");
                }
                for (size_t idx = 1u; idx < isas.size(); ++idx) {
                    const R2B32KernelTable* grt = isas[idx].kt->r2b32;
                    AlignedBuf gs(bytes), gsx(bytes), gf_x(bytes), gf_y(bytes), gi_x(bytes), gi_y(bytes);
                    std::memset(gs.ptr, 0xA5, bytes);
                    std::memcpy(gsx.ptr, b.ptr, bytes);
                    std::memcpy(gf_x.ptr, a.ptr, bytes); std::memcpy(gf_y.ptr, b.ptr, bytes);
                    std::memcpy(gi_x.ptr, a.ptr, bytes); std::memcpy(gi_y.ptr, b.ptr, bytes);
                    grt->tower32_scale(gs.ptr, a.ptr, tw, bytes);
                    grt->tower32_scale_xor(gsx.ptr, a.ptr, tw, bytes);
                    grt->tower32_r2_fwd(gf_x.ptr, gf_y.ptr, tw, bytes);
                    grt->tower32_r2_inv(gi_x.ptr, gi_y.ptr, tw, bytes);
                    CHECK_TRUE(std::memcmp(gs.ptr, rs.ptr, bytes) == 0, "tower32_scale parity mismatch");
                    CHECK_TRUE(std::memcmp(gsx.ptr, rsx.ptr, bytes) == 0, "tower32_scale_xor parity mismatch");
                    CHECK_TRUE(std::memcmp(gf_x.ptr, rf_x.ptr, bytes) == 0 &&
                               std::memcmp(gf_y.ptr, rf_y.ptr, bytes) == 0, "tower32_r2_fwd parity mismatch");
                    CHECK_TRUE(std::memcmp(gi_x.ptr, ri_x.ptr, bytes) == 0 &&
                               std::memcmp(gi_y.ptr, ri_y.ptr, bytes) == 0, "tower32_r2_inv parity mismatch");
                }
            }
            // Test deferred_shear_ops->tower32_st0_{inv_from_ptrs, fwd_to_ptrs} with even (8) & odd (7) out_lim!
            constexpr uint32_t kSt0N = 8u;
            std::vector<AlignedBuf> src_s(kSt0N);
            std::vector<const uint8_t*> sp(kSt0N);
            for (uint32_t i = 0u; i < kSt0N; ++i) {
                src_s[i] = AlignedBuf(bytes + 128u);
                rng.fill(src_s[i].ptr, bytes + 128u);
                sp[i] = src_s[i].ptr;
            }
            auto make_lin_tw = [](uint32_t w) noexcept -> LinTw32 {
                const uint16_t w0 = static_cast<uint16_t>(w & 0xFFFFu);
                const uint16_t w1 = static_cast<uint16_t>(w >> 16u);
                const TowerTwiddle m0 = make_tower_twiddle(w0, kDefaultTowerAlpha);
                const TowerTwiddle m1 = make_tower_twiddle(
                    cheetah_core::tower_mul(kDefaultTowerBeta, w1, kDefaultTowerAlpha), kDefaultTowerAlpha);
                const TowerTwiddle m2 = make_tower_twiddle(static_cast<uint16_t>(w0 ^ w1), kDefaultTowerAlpha);
                LinTw32 out{};
                out.k[0] = m0.k0; out.k[1] = m0.k1; out.k[2] = m0.k2;
                out.k[3] = m1.k0; out.k[4] = m1.k1; out.k[5] = m1.k2;
                out.k[6] = m2.k0; out.k[7] = m2.k1; out.k[8] = m2.k2;
                return out;
            };
            LinTw32 diff_lin[4]{};
            for (int d = 0; d < 4; ++d) {
                diff_lin[d] = make_lin_tw(kind_vals[(d + 2) % 7]);
            }
            for (uint32_t base_w : {uint32_t{0u}, uint32_t{1u}, uint32_t{0x000000A7u},
                                    uint32_t{0x00003B91u}, uint32_t{0x8F21C409u}}) {
                const LinTw32 base_lin = make_lin_tw(base_w);
                // Compute independent scalar reference using srt->tower32_r2_{inv,fwd} directly!
                AlignedBuf ref_slab(static_cast<size_t>(kSt0N) * bytes);
                auto lin_to_tw = [](const LinTw32& lt) noexcept -> Tower32Twiddle {
                    uint8_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                    const bool ok = cheetah_core::r2b32::toom7_decode_default_lin_tw32(lt, w0, w1, w2, w3);
                    (void)ok;
                    const uint32_t w = static_cast<uint32_t>(w0) | (static_cast<uint32_t>(w1) << 8u) |
                                       (static_cast<uint32_t>(w2) << 16u) | (static_cast<uint32_t>(w3) << 24u);
                    return make_tower32_twiddle(w);
                };
                {
                    LinTw32 lt = base_lin;
                    for (uint32_t g = 0u; g < kSt0N / 2u; ++g) {
                        if (g > 0u) {
                            unsigned tz = 0u;
                            uint32_t tmp = g;
                            while ((tmp & 1u) == 0u) { tmp >>= 1u; ++tz; }
                            for (int k = 0; k < 9; ++k) lt.k[k] = static_cast<uint8_t>(lt.k[k] ^ diff_lin[tz].k[k]);
                        }
                        uint8_t* dx = ref_slab.ptr + static_cast<size_t>(2u * g) * bytes;
                        uint8_t* dy = dx + bytes;
                        std::memcpy(dx, sp[2u * g] + 128u, bytes);
                        std::memcpy(dy, sp[2u * g + 1u] + 128u, bytes);
                        srt->tower32_r2_inv(dx, dy, lin_to_tw(lt), bytes);
                    }
                }
                for (uint32_t out_lim : {uint32_t{7u}, uint32_t{8u}}) {
                    std::vector<AlignedBuf> ref_out(kSt0N);
                    for (uint32_t i = 0u; i < kSt0N; ++i) {
                        ref_out[i] = AlignedBuf(bytes + 128u);
                        std::memset(ref_out[i].ptr, 0x99, bytes + 128u);
                    }
                    {
                        LinTw32 lt = base_lin;
                        AlignedBuf tmp_x(bytes), tmp_y(bytes);
                        for (uint32_t g = 0u; g < kSt0N / 2u; ++g) {
                            if (g > 0u) {
                                unsigned tz = 0u;
                                uint32_t tmp = g;
                                while ((tmp & 1u) == 0u) { tmp >>= 1u; ++tz; }
                                for (int k = 0; k < 9; ++k) lt.k[k] = static_cast<uint8_t>(lt.k[k] ^ diff_lin[tz].k[k]);
                            }
                            const uint32_t r0 = 2u * g;
                            if (r0 >= out_lim) break;
                            std::memcpy(tmp_x.ptr, ref_slab.ptr + static_cast<size_t>(r0) * bytes, bytes);
                            std::memcpy(tmp_y.ptr, ref_slab.ptr + static_cast<size_t>(r0 + 1u) * bytes, bytes);
                            srt->tower32_r2_fwd(tmp_x.ptr, tmp_y.ptr, lin_to_tw(lt), bytes);
                            std::memcpy(ref_out[r0].ptr + 128u, tmp_x.ptr, bytes);
                            if (r0 + 1u < out_lim) std::memcpy(ref_out[r0 + 1u].ptr + 128u, tmp_y.ptr, bytes);
                        }
                    }
                    for (size_t idx = 1u; idx < isas.size(); ++idx) {
                        const R2B32LocatorOps* gds = isas[idx].kt->r2b32->deferred_shear_ops;
                        CHECK_TRUE(gds != nullptr && gds->tower32_st0_inv_from_ptrs && gds->tower32_st0_fwd_to_ptrs,
                                   "SIMD portable ISA must expose deferred_shear_ops");
                        AlignedBuf got_slab(ref_slab.size);
                        gds->tower32_st0_inv_from_ptrs(got_slab.ptr, kSt0N, bytes, sp.data(), 128u, base_lin, diff_lin);
                        CHECK_TRUE(std::memcmp(got_slab.ptr, ref_slab.ptr, ref_slab.size) == 0,
                                   "ds.tower32_st0_inv_from_ptrs parity mismatch");
                        std::vector<AlignedBuf> got_out(kSt0N);
                        std::vector<uint8_t*> got_op(kSt0N);
                        for (uint32_t i = 0u; i < kSt0N; ++i) {
                            got_out[i] = AlignedBuf(bytes + 128u);
                            std::memset(got_out[i].ptr, 0x99, bytes + 128u);
                            got_op[i] = got_out[i].ptr;
                        }
                        gds->tower32_st0_fwd_to_ptrs(got_slab.ptr, kSt0N, bytes, got_op.data(),
                                                     128u, out_lim, base_lin, diff_lin, false);
                        for (uint32_t i = 0u; i < kSt0N; ++i) {
                            CHECK_TRUE(std::memcmp(got_out[i].ptr, ref_out[i].ptr, bytes + 128u) == 0,
                                       "ds.tower32_st0_fwd_to_ptrs parity mismatch");
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // D. Priority-2 256+32 PortableTowerLCH Cross-ISA Encode + Decode (1T & 4T)
    //    + Frozen Cycle-0 +0 B Workspace Contract Verification!
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t K = 256u, M = 32u, N = K + M;
        PinnedThreadPool pool4(4, PinningPolicy::PhysicalPackedByCcd, nullptr,
                               /*pin_caller_thread=*/false);
        const size_t sizes[] = {64u, 128u, 192u, 1472u, 4096u};
        for (size_t S : sizes) {
            std::vector<AlignedBuf> data(K), ref_par(M);
            std::vector<const uint8_t*> dptrs(K);
            std::vector<uint8_t*> ref_pptrs(M);
            for (uint32_t j = 0u; j < K; ++j) {
                data[j] = AlignedBuf(S);
                rng.fill(data[j].ptr, S);
                dptrs[j] = data[j].ptr;
            }
            for (uint32_t r = 0u; r < M; ++r) {
                ref_par[r] = AlignedBuf(S);
                ref_pptrs[r] = ref_par[r].ptr;
            }
            ScheduleConfig sc1{};
            sc1.family = CodecFamily::Regime2B_TowerLCH;
            sc1.N = N; sc1.K = K; sc1.M = M;
            sc1.symbol_bits = 16u;
            sc1.use_planar_layout = true;
            sc1.num_threads = 1u;
            sc1.chunk_bytes = 4096u;
            auto ref_c = make_portable_codec(sc1, CHEETAH_ISA_SCALAR);
            CodecWorkspace rws;
            rws.ensure(ref_c->workspace_bytes(S), false, false);
            CHECK_TRUE(ref_c->encode(dptrs.data(), ref_pptrs.data(), S, rws, nullptr) == CodecStatus::Ok,
                       "256+32 scalar ref encode failed");

            // Build diverse erasure masks: e in {1, 2, 4, 8, 16, 17, 32} + mixed data/parity & parity-only
            std::vector<std::vector<uint8_t>> masks;
            for (uint32_t e : {1u, 2u, 4u, 8u, 16u, 17u, 32u}) {
                std::vector<uint8_t> m(N, 0u);
                for (uint32_t i = 0u; i < e; ++i) m[(i * 7u + 3u) % K] = 1u;
                masks.push_back(std::move(m));
            }
            {   // Mixed data (12) + parity (4)
                std::vector<uint8_t> m(N, 0u);
                for (uint32_t i = 0u; i < 12u; ++i) m[(i * 19u + 1u) % K] = 1u;
                m[K + 0u] = m[K + 5u] = m[K + 17u] = m[K + 31u] = 1u;
                masks.push_back(std::move(m));
            }
            {   // Single-block contiguous data (16)
                std::vector<uint8_t> m(N, 0u);
                for (uint32_t i = 0u; i < 16u; ++i) m[64u + i] = 1u;
                masks.push_back(std::move(m));
            }

            for (const auto& entry : isas) {
                for (uint32_t nt : {1u, 4u}) {
                    if (entry.isa == CHEETAH_ISA_SCALAR && nt == 4u && S > 192u) continue;
                    ScheduleConfig sc = sc1;
                    sc.num_threads = nt;
                    PinnedThreadPool* pl = (nt > 1u) ? &pool4 : nullptr;
                    auto codec = make_portable_codec(sc, entry.isa);
                    CodecWorkspace ws;
                    ws.ensure(codec->workspace_bytes(S), false, false);

                    std::vector<AlignedBuf> par(M);
                    std::vector<uint8_t*> pptrs(M);
                    for (uint32_t r = 0u; r < M; ++r) {
                        par[r] = AlignedBuf(S);
                        std::memset(par[r].ptr, 0xEE, S);
                        pptrs[r] = par[r].ptr;
                    }
                    CHECK_TRUE(codec->encode(dptrs.data(), pptrs.data(), S, ws, pl) == CodecStatus::Ok,
                               "256+32 portable encode failed");
                    for (uint32_t r = 0u; r < M; ++r) {
                        CHECK_TRUE(std::memcmp(par[r].ptr, ref_par[r].ptr, S) == 0,
                                   "256+32 portable encode parity mismatch");
                    }

                    // Decode every mask under RecoverDataOnly & RecoverAllErased
                    for (size_t mi = 0u; mi < masks.size(); ++mi) {
                        if (entry.isa == CHEETAH_ISA_SCALAR && S >= 1472u && (mi != 0u && mi != 4u && mi != 7u)) {
                            continue;
                        }
                        for (DecodeMode dm : {DecodeMode::RecoverDataOnly, DecodeMode::RecoverAllErased}) {
                            std::vector<AlignedBuf> sh(N);
                            std::vector<uint8_t*> sptrs(N);
                            for (uint32_t i = 0u; i < N; ++i) {
                                sh[i] = AlignedBuf(S);
                                if (masks[mi][i]) std::memset(sh[i].ptr, 0xCC, S);
                                else std::memcpy(sh[i].ptr, (i < K) ? data[i].ptr : ref_par[i - K].ptr, S);
                                sptrs[i] = sh[i].ptr;
                            }
                            CHECK_TRUE(codec->decode(sptrs.data(), masks[mi].data(), S, ws, pl, dm) == CodecStatus::Ok,
                                       "256+32 portable decode failed");
                            for (uint32_t i = 0u; i < N; ++i) {
                                if (dm == DecodeMode::RecoverDataOnly && i >= K && masks[mi][i]) continue;
                                const uint8_t* exp = (i < K) ? data[i].ptr : ref_par[i - K].ptr;
                                CHECK_TRUE(std::memcmp(sh[i].ptr, exp, S) == 0,
                                           "256+32 portable decode mismatch");
                            }
                        }
                    }
                }
            }
        }

        // Nonzero affine shift gamma != 0 on 256+32 (verifies cropped q + use_matmul_4a with gamma != 0!)
        {
            const size_t S = 192u;
            ScheduleConfig sc_g{};
            sc_g.family = CodecFamily::Regime2B_TowerLCH;
            sc_g.N = N; sc_g.K = K; sc_g.M = M;
            sc_g.symbol_bits = 16u;
            sc_g.use_planar_layout = true;
            sc_g.num_threads = 1u;
            sc_g.chunk_bytes = 4096u;
            sc_g.basis.affine_shift = 0x2345u;
            std::vector<AlignedBuf> data_g(K), par_g(M);
            std::vector<const uint8_t*> dg(K);
            std::vector<uint8_t*> pg(M);
            for (uint32_t j = 0u; j < K; ++j) { data_g[j] = AlignedBuf(S); rng.fill(data_g[j].ptr, S); dg[j] = data_g[j].ptr; }
            for (uint32_t r = 0u; r < M; ++r) { par_g[r] = AlignedBuf(S); pg[r] = par_g[r].ptr; }
            auto ref_cg = make_portable_codec(sc_g, CHEETAH_ISA_SCALAR);
            CodecWorkspace rws_g;
            rws_g.ensure(ref_cg->workspace_bytes(S), false, false);
            CHECK_TRUE(ref_cg->encode(dg.data(), pg.data(), S, rws_g, nullptr) == CodecStatus::Ok,
                       "256+32 gamma!=0 encode failed");
            std::vector<uint8_t> mg(N, 0u);
            for (uint32_t i = 0u; i < 12u; ++i) mg[(i * 19u + 5u) % K] = 1u;
            for (const auto& entry : isas) {
                auto cg = make_portable_codec(sc_g, entry.isa);
                CodecWorkspace wsg;
                wsg.ensure(cg->workspace_bytes(S), false, false);
                std::vector<AlignedBuf> shg(N);
                std::vector<uint8_t*> spg(N);
                for (uint32_t i = 0u; i < N; ++i) {
                    shg[i] = AlignedBuf(S);
                    if (mg[i]) std::memset(shg[i].ptr, 0xCC, S);
                    else std::memcpy(shg[i].ptr, (i < K) ? data_g[i].ptr : par_g[i - K].ptr, S);
                    spg[i] = shg[i].ptr;
                }
                CHECK_TRUE(cg->decode(spg.data(), mg.data(), S, wsg, nullptr, DecodeMode::RecoverDataOnly) == CodecStatus::Ok,
                           "256+32 gamma!=0 decode failed");
                for (uint32_t i = 0u; i < K; ++i) {
                    CHECK_TRUE(std::memcmp(shg[i].ptr, data_g[i].ptr, S) == 0,
                               "256+32 gamma!=0 decode mismatch");
                }
            }
        }

        // Exact frozen Cycle-0 +0 B workspace verification via public C API (256+32 S=4096)
        // Parameterized by sizeof(uint8_t*) so both 64-bit (268,352 / 2,103,360 B) and 32-bit ARMv7 NEON
        // (267,200 / 2,102,208 B) assert exact +0 B parity against checked_staging_prefix_bytes(K, M)!
        const auto align64_sz = [](size_t n) noexcept -> size_t {
            return (n + size_t{63u}) & ~size_t{63u};
        };
        const size_t staging_prefix = std::max(
            align64_sz(static_cast<size_t>(N) * sizeof(uint8_t*)) + align64_sz(static_cast<size_t>(N)),
            align64_sz(static_cast<size_t>(K) * sizeof(const uint8_t*)) +
                align64_sz(static_cast<size_t>(M) * sizeof(uint8_t*)));
        const size_t exp_ws1 = staging_prefix + size_t{265728u};
        const size_t exp_ws8 = staging_prefix + size_t{2100736u};
        if constexpr (sizeof(uint8_t*) == 8u) {
            CHECK_TRUE(exp_ws1 == 268352u, "64-bit 256+32 1T expected literal mismatch");
            CHECK_TRUE(exp_ws8 == 2103360u, "64-bit 256+32 8T expected literal mismatch");
        }
        const int avail_cpus = cheetah_core::filter_topology_by_affinity(
            cheetah_core::discover_topology()).num_logical_cpus;
        for (const auto& entry : isas) {
            if (entry.isa == CHEETAH_ISA_SCALAR) continue;
            CheetahOptions opts = cheetah_options_default();
            opts.engine = CHEETAH_ENGINE_PHILCH16;
            opts.cpu_isa = entry.isa;
            opts.num_threads = 1u;
            PlanGuard g1;
            CHECK_TRUE(cheetah_test_v2::plan_create_s(K, M, 4096u, &opts, &g1.plan) == CHEETAH_SUCCESS,
                       "256+32 C API 1T plan failed");
            CHECK_TRUE(cheetah_test_v2::plan_ws_bytes(g1.plan, 4096u) == exp_ws1,
                       "256+32 1T S=4096 workspace must match frozen Cycle-0 +0 B formula");
            if (avail_cpus >= 8) {
                opts.num_threads = 8u;
                PlanGuard g8;
                CHECK_TRUE(cheetah_test_v2::plan_create_s(K, M, 4096u, &opts, &g8.plan) == CHEETAH_SUCCESS,
                           "256+32 C API 8T plan failed");
                CHECK_TRUE(cheetah_test_v2::plan_ws_bytes(g8.plan, 4096u) == exp_ws8,
                           "256+32 8T S=4096 workspace must match frozen Cycle-0 +0 B formula");
            }
        }
    }

    std::printf("  [PASS] Cycle-1 C-3d W2/W3 (1,024-pair PMULL.P8 proof + precomp) & P2 shear/256+32 (%zu ISAs)\n",
                isas.size());
}

static void test_cycle2_xor_sub16_and_mt_egress(const std::vector<IsaEntry>& isas) {
    Rng64 rng(0xC2002026B17E5501ULL);

    // 1. Cross-ISA 4-way bundled xor_accum_multi (deferred_shear_ops->bary32_xor_accum) parity
    //    across ALL live SIMD portable ISAs, len in {64, 128, 192, 256, 320, 4096},
    //    count in {0, 1, 2, 3, 4, 5, 7, 8, 17, 65}, first_batch in {true, false}, + guard bytes!
    {
        constexpr size_t kGuard = 64u;
        const size_t lens[] = {64u, 128u, 192u, 256u, 320u, 4096u};
        const uint32_t counts[] = {0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u, 17u, 65u};
        for (size_t len : lens) {
            constexpr uint32_t kMaxC = 65u;
            std::vector<AlignedBuf> srcs(kMaxC);
            std::vector<const uint8_t*> sptrs(kMaxC);
            for (uint32_t j = 0u; j < kMaxC; ++j) {
                srcs[j] = AlignedBuf(len);
                rng.fill(srcs[j].ptr, len);
                sptrs[j] = srcs[j].ptr;
            }
            AlignedBuf init_d(len + 2u * kGuard);
            rng.fill(init_d.ptr, len + 2u * kGuard);
            for (uint32_t cnt : counts) {
                for (int fb_i = 0; fb_i < 2; ++fb_i) {
                    const bool fb = (fb_i != 0);
                    AlignedBuf ref_d(len + 2u * kGuard);
                    std::memcpy(ref_d.ptr, init_d.ptr, len + 2u * kGuard);
                    if (fb) std::memset(ref_d.ptr + kGuard, 0, len);
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        for (size_t i = 0u; i < len; ++i) ref_d.ptr[kGuard + i] ^= sptrs[j][i];
                    }
                    for (const auto& entry : isas) {
                        if (entry.isa != CHEETAH_ISA_SCALAR) {
                            CHECK_TRUE(entry.kt->r2b32 != nullptr &&
                                       entry.kt->r2b32->deferred_shear_ops != nullptr &&
                                       entry.kt->r2b32->deferred_shear_ops->bary32_xor_accum != nullptr,
                                       "Cycle-2 bary32_xor_accum must be wired on every live SIMD portable ISA");
                        }
                        if (!entry.kt->r2b32 || !entry.kt->r2b32->deferred_shear_ops ||
                            !entry.kt->r2b32->deferred_shear_ops->bary32_xor_accum) {
                            continue;
                        }
                        AlignedBuf got_d(len + 2u * kGuard);
                        std::memcpy(got_d.ptr, init_d.ptr, len + 2u * kGuard);
                        if (fb) {
                            for (size_t i = 0u; i < len; ++i) {
                                got_d.ptr[kGuard + i] = static_cast<uint8_t>(~ref_d.ptr[kGuard + i]);
                            }
                        }
                        entry.kt->r2b32->deferred_shear_ops->bary32_xor_accum(
                            got_d.ptr + kGuard, sptrs.data(), cnt, len, fb, false);
                        CHECK_TRUE(std::memcmp(got_d.ptr, ref_d.ptr, len + 2u * kGuard) == 0,
                                   "Cycle-2 bary32_xor_accum cross-ISA / guard mismatch");
                    }
                }
            }
        }
    }

    // 2. Cross-ISA bary32_accum_sub16_precomp (exercises 2-YMM-wide 0-spill pk_avx2_accum_plane256
    //    for NR=1..8 and pk_avx512_accum_plane512 across len in {64, 128, 192, 256, 320, 4096},
    //    count in {1, 7, 25, 48}, off in {0, 64}, first_batch in {true, false}, non-vacuous poison!).
    {
        const auto* ref32 = isas[0].kt->r2b32;
        const size_t lens[] = {64u, 128u, 192u, 256u, 320u, 4096u};
        const uint32_t counts[] = {1u, 7u, 25u, 48u};
        constexpr size_t kGuard = 64u;
        for (size_t len : lens) {
            const size_t off = (len <= 320u) ? size_t{64u} : size_t{0u};
            const size_t total_s = off + len + kGuard;
            constexpr uint32_t kMaxC = 48u;
            std::vector<AlignedBuf> srcs(kMaxC);
            std::vector<const uint8_t*> sptrs(kMaxC);
            std::vector<const uint8_t*> sptrs_off(kMaxC);
            for (uint32_t j = 0u; j < kMaxC; ++j) {
                srcs[j] = AlignedBuf(total_s);
                rng.fill(srcs[j].ptr, total_s);
                sptrs[j] = srcs[j].ptr;
                sptrs_off[j] = srcs[j].ptr + off;
            }
            std::vector<std::vector<TowerTwiddle>> tw_rows(8u, std::vector<TowerTwiddle>(kMaxC));
            std::vector<uint8_t> packed(3u * kMaxC * 8u, 0u);
            for (uint32_t r = 0u; r < 8u; ++r) {
                for (uint32_t j = 0u; j < kMaxC; ++j) {
                    const uint16_t w = (j == 0u && r == 0u) ? 0x4A19u
                                       : ((j == 2u && r == 0u) ? 0u
                                       : ((j == 1u && r == 1u) ? 1u
                                                               : static_cast<uint16_t>((rng.next() & 0xFFFFu) | 0x0101u)));
                    const TowerTwiddle tw = make_tower_twiddle(w, kDefaultTowerAlpha);
                    tw_rows[r][j] = tw;
                    packed[(0u * kMaxC + j) * 8u + r] = tw.k0;
                    packed[(1u * kMaxC + j) * 8u + r] = tw.k1;
                    packed[(2u * kMaxC + j) * 8u + r] = tw.k2;
                }
            }
            const uint8_t* w3[3] = {
                packed.data() + 0u * kMaxC * 8u,
                packed.data() + 1u * kMaxC * 8u,
                packed.data() + 2u * kMaxC * 8u,
            };
            std::vector<AlignedBuf> init_d(8u);
            for (uint32_t r = 0u; r < 8u; ++r) {
                init_d[r] = AlignedBuf(total_s);
                rng.fill(init_d[r].ptr, total_s);
            }
            for (uint32_t cnt : counts) {
                if (len == 4096u && cnt != 48u) continue;
                for (uint32_t nr : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
                    if (len == 4096u && nr != 3u && nr != 4u && nr != 6u && nr != 8u) continue;
                    for (int fb_i = 0; fb_i < 2; ++fb_i) {
                        const bool fb = (fb_i != 0);
                        std::vector<AlignedBuf> ref_d(nr);
                        for (uint32_t r = 0u; r < nr; ++r) {
                            ref_d[r] = AlignedBuf(total_s);
                            std::memcpy(ref_d[r].ptr, init_d[r].ptr, total_s);
                            ref32->bary32_accum_1_gf16sub(
                                ref_d[r].ptr + off, sptrs_off.data(), tw_rows[r].data(), cnt, len, fb, false);
                        }
                        for (const auto& entry : isas) {
                            if (entry.isa == CHEETAH_ISA_AVX2 || entry.isa == CHEETAH_ISA_AVX512) {
                                CHECK_TRUE(entry.kt->r2b32 != nullptr &&
                                           entry.kt->r2b32->bary32_accum_sub16_precomp != nullptr,
                                           "Cycle-2 bary32_accum_sub16_precomp must be non-null on AVX2/AVX512");
                            }
                            if (!entry.kt->r2b32 || !entry.kt->r2b32->bary32_accum_sub16_precomp) continue;
                            std::vector<AlignedBuf> got_d(nr);
                            std::vector<uint8_t*> dptrs(nr);
                            for (uint32_t r = 0u; r < nr; ++r) {
                                got_d[r] = AlignedBuf(total_s);
                                std::memcpy(got_d[r].ptr, init_d[r].ptr, total_s);
                                if (fb) {
                                    for (size_t i = 0u; i < len; ++i) {
                                        got_d[r].ptr[off + i] = static_cast<uint8_t>(~ref_d[r].ptr[off + i]);
                                    }
                                }
                                dptrs[r] = got_d[r].ptr;
                            }
                            entry.kt->r2b32->bary32_accum_sub16_precomp(
                                nr, dptrs.data(), sptrs.data(), w3, cnt, off, len, fb, false);
                            for (uint32_t r = 0u; r < nr; ++r) {
                                CHECK_TRUE(std::memcmp(got_d[r].ptr, ref_d[r].ptr, total_s) == 0,
                                           "Cycle-2 bary32_accum_sub16_precomp mismatch");
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Pillar 2: PortableTowerLCH (256+32 S=4096) sequential MT egress & pure-GF8 Alg-5 cost model
    //    (e=16 shuffled + e=32 spread, 1T & 4T MT across ALL live portable ISAs vs Scalar oracle!).
    {
        constexpr uint32_t K = 256u, M = 32u, N = K + M;
        constexpr size_t S = 4096u;
        std::vector<AlignedBuf> data(K), ref_par(M);
        std::vector<const uint8_t*> dptrs(K);
        std::vector<uint8_t*> ref_pptrs(M);
        for (uint32_t j = 0u; j < K; ++j) { data[j] = AlignedBuf(S); rng.fill(data[j].ptr, S); dptrs[j] = data[j].ptr; }
        for (uint32_t r = 0u; r < M; ++r) { ref_par[r] = AlignedBuf(S); ref_pptrs[r] = ref_par[r].ptr; }

        ScheduleConfig sc{};
        sc.family = CodecFamily::Regime2B_TowerLCH;
        sc.N = N; sc.K = K; sc.M = M;
        sc.symbol_bits = 16u; sc.use_planar_layout = true; sc.num_threads = 1u; sc.chunk_bytes = 4096u;
        auto ref_c = make_portable_codec(sc, CHEETAH_ISA_SCALAR);
        CodecWorkspace rws;
        rws.ensure(ref_c->workspace_bytes(S), false, false);
        CHECK_TRUE(ref_c->encode(dptrs.data(), ref_pptrs.data(), S, rws, nullptr) == CodecStatus::Ok,
                   "Cycle-2 256+32 scalar ref encode failed");

        PinnedThreadPool pool4(4, PinningPolicy::PhysicalPackedByCcd, nullptr, false);
        for (const auto& entry : isas) {
            if (entry.isa == CHEETAH_ISA_SCALAR) continue;
            for (uint32_t nt : {1u, 4u}) {
                ScheduleConfig sc_t = sc;
                sc_t.num_threads = nt;
                PinnedThreadPool* pl = (nt > 1u) ? &pool4 : nullptr;
                auto codec = make_portable_codec(sc_t, entry.isa);
                CodecWorkspace ws;
                ws.ensure(codec->workspace_bytes(S), false, false);
                std::vector<AlignedBuf> par(M);
                std::vector<uint8_t*> pptrs(M);
                for (uint32_t r = 0u; r < M; ++r) { par[r] = AlignedBuf(S); pptrs[r] = par[r].ptr; }
                CHECK_TRUE(codec->encode(dptrs.data(), pptrs.data(), S, ws, pl) == CodecStatus::Ok,
                           "Cycle-2 256+32 encode failed");
                for (uint32_t r = 0u; r < M; ++r) {
                    CHECK_TRUE(std::memcmp(par[r].ptr, ref_par[r].ptr, S) == 0,
                               "Cycle-2 256+32 seq_store MT encode parity mismatch");
                }
                // e=16 shuffled (matmul_4a active) & e=32 spread (pure-GF8 FFT active)
                for (uint32_t e : {16u, 32u}) {
                    std::vector<uint8_t> mask(N, 0u);
                    for (uint32_t i = 0u; i < e; ++i) {
                        const uint32_t idx = (e == 16u) ? ((i * 17u + 3u) % K) : ((i * 8u) % K);
                        mask[idx] = 1u;
                    }
                    std::vector<AlignedBuf> sh(N);
                    std::vector<uint8_t*> sp(N);
                    for (uint32_t i = 0u; i < N; ++i) {
                        sh[i] = AlignedBuf(S);
                        if (mask[i]) std::memset(sh[i].ptr, 0xCC, S);
                        else std::memcpy(sh[i].ptr, (i < K) ? data[i].ptr : ref_par[i - K].ptr, S);
                        sp[i] = sh[i].ptr;
                    }
                    CHECK_TRUE(codec->decode(sp.data(), mask.data(), S, ws, pl, DecodeMode::RecoverDataOnly) ==
                               CodecStatus::Ok, "Cycle-2 256+32 decode failed");
                    for (uint32_t i = 0u; i < K; ++i) {
                        CHECK_TRUE(std::memcmp(sh[i].ptr, data[i].ptr, S) == 0,
                                   "Cycle-2 256+32 decode mismatch");
                    }
                }
            }
        }
    }
    std::printf("  [PASS] Cycle-2 xor_accum_multi, 0-spill AVX2/AVX512 sub16_precomp, & 256+32 MT egress (%zu ISAs)\n",
                isas.size());
}

// ============================================================================
// 7. #987 Pinned A/B Benchmark Mode (`--bench`, run under `taskset -c 48-55`)
// ============================================================================

static double median_us(std::vector<double>& samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2u];
}

template <typename Fn>
static double bench_us(int iters, Fn&& fn) {
    for (int i = 0; i < 4; ++i) fn();
    std::vector<double> times;
    times.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    return median_us(times);
}

static void run_bench_ab(const std::vector<IsaEntry>& isas) {
    Rng64 rng(0x20261212ABCDEF01ULL);
    std::printf("\n=== #987 Track 4 Pinned A/B Benchmarks ===\n");

    // 1. TRUE Direct GF(2^16) Interleaved Encode (K=256, M=8 -> N=264 > 256, S=64 KiB):
    //    Measures XFER-02 hoisted deinterleave_64B + 3-pass GF16 AVX-512 vs AVX2 vs old M*K loop!
    {
        constexpr uint32_t K = 256u, M = 8u;
        constexpr size_t S = 65536u;
        ScheduleConfig sc{};
        sc.family = CodecFamily::Regime0_AffineGFNI;
        sc.N = K + M; sc.K = K; sc.M = M;
        sc.symbol_bits = 16u; sc.use_planar_layout = false; sc.num_threads = 1u;

        std::vector<AlignedBuf> data(K), par(M);
        std::vector<const uint8_t*> dptrs(K);
        std::vector<uint8_t*> pptrs(M);
        for (uint32_t j = 0u; j < K; ++j) { data[j] = AlignedBuf(S); rng.fill(data[j].ptr, S); dptrs[j] = data[j].ptr; }
        for (uint32_t r = 0u; r < M; ++r) { par[r] = AlignedBuf(S); pptrs[r] = par[r].ptr; }

        std::printf("\n[1] Direct GF(2^16) Interleaved Encode (K=%" PRIu32 ", M=%" PRIu32 ", S=%zu B = %.2f MiB payload):\n",
                    K, M, S, static_cast<double>(K * S) / (1024.0 * 1024.0));
        double avx2_us = 0.0, avx512_us = 0.0;
        for (const auto& entry : isas) {
            if (entry.isa == CHEETAH_ISA_SCALAR) continue;
            auto codec = make_portable_codec(sc, entry.isa);
            CHECK_TRUE(codec->config().symbol_bits == 16u &&
                       std::strcmp(codec->name(), "Portable_Direct_GF65536") == 0,
                       "bench[1] must instantiate Portable_Direct_GF65536");
            CodecWorkspace ws;
            ws.ensure(codec->workspace_bytes(S), false, false);
            const double us = bench_us(15, [&]() {
                if (codec->encode(dptrs.data(), pptrs.data(), S, ws, nullptr) != CodecStatus::Ok) std::abort();
            });
            const double gbps = (static_cast<double>(K * S) / 1e9) / (us / 1e6);
            std::printf("  %-8s (XFER-02 gf16_matmul): %8.1f us  (%6.2f GB/s)\n",
                        entry.kt->isa_name, us, gbps);
            if (entry.isa == CHEETAH_ISA_AVX2) avx2_us = us;
            if (entry.isa == CHEETAH_ISA_AVX512) avx512_us = us;
        }
        if (avx2_us > 0.0 && avx512_us > 0.0) {
            std::printf("  -> Plain AVX-512 vs AVX2 speedup: %.2fx\n", avx2_us / avx512_us);
        }

        // Baseline A/B comparison on AVX2 & AVX-512 (K=32, M=8, S=64 KiB): old M*K loop vs gf16_matmul
        constexpr uint32_t K_ab = 32u;
        std::vector<TowerTwiddle> tw(static_cast<size_t>(M) * K_ab);
        for (size_t i = 0u; i < tw.size(); ++i) {
            tw[i] = make_tower_twiddle(static_cast<uint16_t>((rng.next() & 0xFFFFu) | 0x0101u),
                                       kDefaultTowerAlpha);
        }
        for (const auto& entry : isas) {
            if (entry.isa != CHEETAH_ISA_AVX2 && entry.isa != CHEETAH_ISA_AVX512) continue;
            const auto* kt = entry.kt;
            const double old_us = bench_us(21, [&]() {
                alignas(64) uint8_t src_tmp[4096], dst_tmp[4096];
                for (size_t pos = 0u; pos < S; pos += 4096u) {
                    for (uint32_t r = 0u; r < M; ++r) {
                        const TowerTwiddle* row = tw.data() + static_cast<size_t>(r) * K_ab;
                        for (uint32_t j = 0u; j < K_ab; ++j) {
                            kt->deinterleave_64B(src_tmp, dptrs[j] + pos, 4096u);
                            if (j == 0u) kt->tower_scale_planar(dst_tmp, src_tmp, row[0], 4096u);
                            else kt->tower_scale_xor_planar(dst_tmp, src_tmp, row[j], 4096u);
                        }
                        kt->interleave_64B(pptrs[r] + pos, dst_tmp, 4096u);
                    }
                }
            });
            const double new_us = bench_us(21, [&]() {
                for (size_t pos = 0u; pos < S; pos += 4096u) {
                    kt->gf16_matmul(pptrs.data(), M, pos, dptrs.data(), K_ab, pos,
                                    tw.data(), 4096u, false, false, false);
                }
            });
            std::printf("  [XFER-02 A/B %-6s K=32,M=8] old M*K loop: %8.1f us -> gf16_matmul: %8.1f us (%.2fx)\n",
                        kt->isa_name, old_us, new_us, old_us / new_us);
        }
    }

    // 2. TRUE Direct GF(2^16) Decode XFER-12 (K=256, M=4 -> N=260 > 256, S=64 KiB, Interleaved):
    {
        constexpr uint32_t K = 256u, M = 4u;
        constexpr size_t S = 65536u;
        ScheduleConfig sc{};
        sc.family = CodecFamily::Regime0_AffineGFNI;
        sc.N = K + M; sc.K = K; sc.M = M;
        sc.symbol_bits = 16u; sc.use_planar_layout = false; sc.num_threads = 1u;

        std::vector<AlignedBuf> sh(K + M);
        std::vector<const uint8_t*> dptrs(K);
        std::vector<uint8_t*> pptrs(M), allptrs(K + M);
        for (uint32_t i = 0u; i < K + M; ++i) {
            sh[i] = AlignedBuf(S);
            if (i < K) rng.fill(sh[i].ptr, S);
            allptrs[i] = sh[i].ptr;
            if (i < K) dptrs[i] = sh[i].ptr;
            else pptrs[i - K] = sh[i].ptr;
        }
        std::printf("\n[2] Direct GF(2^16) Decode XFER-12 (K=%" PRIu32 ", M=%" PRIu32 ", S=%zu B, Interleaved):\n", K, M, S);
        for (const auto& entry : isas) {
            if (entry.isa != CHEETAH_ISA_AVX2 && entry.isa != CHEETAH_ISA_AVX512) continue;
            auto codec = make_portable_codec(sc, entry.isa);
            CHECK_TRUE(codec->config().symbol_bits == 16u &&
                       std::strcmp(codec->name(), "Portable_Direct_GF65536") == 0,
                       "bench[2] must instantiate Portable_Direct_GF65536");
            CodecWorkspace ws;
            ws.ensure(codec->workspace_bytes(S), false, false);
            CHECK_TRUE(codec->encode(dptrs.data(), pptrs.data(), S, ws, nullptr) == CodecStatus::Ok, "bench[2] enc");

            std::vector<uint8_t> m_e1_p0(K + M, 0u); m_e1_p0[3] = 1u;
            std::vector<uint8_t> m_e1_no_p0(K + M, 0u); m_e1_no_p0[3] = 1u; m_e1_no_p0[K] = 1u;
            std::vector<uint8_t> m_e2(K + M, 0u); m_e2[3] = 1u; m_e2[7] = 1u;

            const double t_p0 = bench_us(15, [&]() {
                if (codec->decode(allptrs.data(), m_e1_p0.data(), S, ws, nullptr, DecodeMode::RecoverDataOnly) != CodecStatus::Ok) std::abort();
            });
            const double t_nop0 = bench_us(15, [&]() {
                if (codec->decode(allptrs.data(), m_e1_no_p0.data(), S, ws, nullptr, DecodeMode::RecoverDataOnly) != CodecStatus::Ok) std::abort();
            });
            const double t_e2 = bench_us(15, [&]() {
                if (codec->decode(allptrs.data(), m_e2.data(), S, ws, nullptr, DecodeMode::RecoverDataOnly) != CodecStatus::Ok) std::abort();
            });
            std::printf("  %-6s: e=1 (P0 pure-XOR) %7.1f us | e=1 (P0 lost 1-pass) %7.1f us | e=2 %7.1f us\n",
                        entry.kt->isa_name, t_p0, t_nop0, t_e2);
        }
    }

    // 3. GF(2^32) Barycentric Row (XFER-08 SSSE3/AVX2 & T4.1 Plain AVX-512): K=16, k_out=3, S=16 KiB
    {
        constexpr uint32_t cnt = 16u;
        constexpr size_t S = 16384u;
        std::vector<AlignedBuf> srcs(cnt), dsts(3);
        std::vector<const uint8_t*> sptrs(cnt);
        uint8_t* dptrs[3];
        for (uint32_t j = 0u; j < cnt; ++j) { srcs[j] = AlignedBuf(S); rng.fill(srcs[j].ptr, S); sptrs[j] = srcs[j].ptr; }
        for (int d = 0; d < 3; ++d) { dsts[static_cast<size_t>(d)] = AlignedBuf(S); dptrs[d] = dsts[static_cast<size_t>(d)].ptr; }
        std::vector<Tower32Twiddle> tw[3];
        for (int d = 0; d < 3; ++d) {
            tw[d].resize(cnt);
            for (uint32_t j = 0u; j < cnt; ++j) {
                tw[d][j] = make_tower32_twiddle(static_cast<uint32_t>(rng.next()) | 0x01010101u,
                                                kDefaultTowerAlpha, kDefaultTowerBeta);
            }
        }
        std::printf("\n[3] PhiLCH32 bary32_accum_3 (count=%" PRIu32 ", S=%zu B, General32):\n", cnt, S);
        double avx2_us = 0.0, avx512_us = 0.0;
        for (const auto& entry : isas) {
            if (entry.isa == CHEETAH_ISA_SCALAR) continue;
            const auto* rt = entry.kt->r2b32;
            const double us = bench_us(31, [&]() {
                rt->bary32_accum_3(dptrs, sptrs.data(), tw[0].data(), tw[1].data(), tw[2].data(),
                                   cnt, 0u, S, true, false);
            });
            std::printf("  %-8s: %8.1f us\n", entry.kt->isa_name, us);
            if (entry.isa == CHEETAH_ISA_AVX2) avx2_us = us;
            if (entry.isa == CHEETAH_ISA_AVX512) avx512_us = us;
        }
        if (avx2_us > 0.0 && avx512_us > 0.0) {
            std::printf("  -> Plain AVX-512 vs AVX2 speedup: %.2fx\n", avx2_us / avx512_us);
        }
    }

    // 4. FWHT mod 65535 (XFER-14, n=16384)
    {
        constexpr uint32_t n = 16384u;
        std::vector<uint16_t> orig(n), buf(n);
        for (uint32_t i = 0u; i < n; ++i) orig[i] = static_cast<uint16_t>(rng.next() % 65535u);
        std::printf("\n[4] FWHT mod 65535 (n=%" PRIu32 ", XFER-14):\n", n);
        double scalar_us = 0.0;
        for (const auto& entry : isas) {
            const auto* kt = entry.kt;
            const double us = bench_us(51, [&]() {
                std::memcpy(buf.data(), orig.data(), n * sizeof(uint16_t));
                kt->fwht_mod65535_u16(buf.data(), n);
            });
            if (entry.isa == CHEETAH_ISA_SCALAR) scalar_us = us;
            std::printf("  %-8s: %8.1f us (%.2fx vs Scalar)\n",
                        kt->isa_name, us, (scalar_us > 0.0) ? (scalar_us / us) : 1.0);
        }
    }

    // 5. TowerLCH GF(2^16) Encode (K=32, M=8, S=64 KiB, Planar) — Plain AVX-512 vs AVX2
    {
        constexpr uint32_t K = 32u, M = 8u;
        constexpr size_t S = 65536u;
        ScheduleConfig sc{};
        sc.family = CodecFamily::Regime2B_TowerLCH;
        sc.N = K + M; sc.K = K; sc.M = M;
        sc.symbol_bits = 16u; sc.use_planar_layout = true; sc.num_threads = 1u;

        std::vector<AlignedBuf> data(K), par(M);
        std::vector<const uint8_t*> dptrs(K);
        std::vector<uint8_t*> pptrs(M);
        for (uint32_t j = 0u; j < K; ++j) { data[j] = AlignedBuf(S); rng.fill(data[j].ptr, S); dptrs[j] = data[j].ptr; }
        for (uint32_t r = 0u; r < M; ++r) { par[r] = AlignedBuf(S); pptrs[r] = par[r].ptr; }

        std::printf("\n[5] PortableTowerLCH GF(2^16) Encode (K=%" PRIu32 ", M=%" PRIu32 ", S=%zu B, Planar):\n", K, M, S);
        double avx2_us = 0.0, avx512_us = 0.0;
        for (const auto& entry : isas) {
            if (entry.isa == CHEETAH_ISA_SCALAR) continue;
            auto codec = make_portable_codec(sc, entry.isa);
            CHECK_TRUE(codec->config().symbol_bits == 16u &&
                       std::strcmp(codec->name(), "Portable_TowerLCH_GF65536") == 0,
                       "bench[5] must instantiate Portable_TowerLCH_GF65536");
            CodecWorkspace ws;
            ws.ensure(codec->workspace_bytes(S), false, false);
            const double us = bench_us(31, [&]() {
                if (codec->encode(dptrs.data(), pptrs.data(), S, ws, nullptr) != CodecStatus::Ok) std::abort();
            });
            const double gbps = (static_cast<double>(K * S) / 1e9) / (us / 1e6);
            std::printf("  %-8s: %8.1f us  (%6.2f GB/s)\n", entry.kt->isa_name, us, gbps);
            if (entry.isa == CHEETAH_ISA_AVX2) avx2_us = us;
            if (entry.isa == CHEETAH_ISA_AVX512) avx512_us = us;
        }
        if (avx2_us > 0.0 && avx512_us > 0.0) {
            std::printf("  -> Plain AVX-512 vs AVX2 speedup: %.2fx\n", avx2_us / avx512_us);
        }
    }

    // [6] NW-5 (EXP-3) Tower-Native 5-Const-Mul 7-Pt Toom-2.5 GF(2^32) Multi-Output MAC
    {
        struct R2BEntry { const char* name; const cheetah_core::r2b32::R2B32KernelTable* rt; };
        std::vector<R2BEntry> btables;
        for (const auto& entry : isas) {
            if (entry.isa == CHEETAH_ISA_AVX2 || entry.isa == CHEETAH_ISA_AVX512) {
                btables.push_back(R2BEntry{entry.kt->isa_name, entry.kt->r2b32});
            }
        }
#if defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))
        if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI)) {
            btables.push_back(R2BEntry{"AVX512_GFNI", &cheetah_core::r2b32::r2b32_kernels_avx512_gfni()});
        }
#endif
        constexpr uint32_t K = 1024u;
        constexpr uint32_t kMaxE = 32u;
        const size_t bench_sizes[] = {1408u, 65536u};
        const uint32_t bench_es[] = {4u, 8u, 16u, 32u};
        std::vector<std::vector<Tower32Twiddle>> tw_s(kMaxE);
        std::vector<const Tower32Twiddle*> tw_p(kMaxE);
        for (uint32_t r = 0u; r < kMaxE; ++r) {
            tw_s[r].resize(K);
            for (uint32_t j = 0u; j < K; ++j) {
                uint32_t w = static_cast<uint32_t>(rng.next()) | 0x01010101u;
                tw_s[r][j] = cheetah_core::make_tower32_twiddle(w);
            }
            tw_p[r] = tw_s[r].data();
        }
        std::printf("\n[6] NW-5 Toom-2.5 GF(2^32) Barycentric MAC (K=1024, 4-out loop vs bary32_accum_many):\n");
        for (size_t S : bench_sizes) {
            std::vector<AlignedBuf> srcs(K), dsts(kMaxE);
            std::vector<const uint8_t*> sptrs(K);
            std::vector<uint8_t*> dptrs(kMaxE);
            for (uint32_t j = 0u; j < K; ++j) { srcs[j] = AlignedBuf(S); rng.fill(srcs[j].ptr, S); sptrs[j] = srcs[j].ptr; }
            for (uint32_t r = 0u; r < kMaxE; ++r) { dsts[r] = AlignedBuf(S); dptrs[r] = dsts[r].ptr; }
            for (const auto& bt : btables) {
                for (uint32_t E : bench_es) {
                    const int reps = (S >= 65536u) ? 5 : 15;
                    const double us_4 = bench_us(reps, [&]() {
                        for (uint32_t r = 0u; r < E; r += 4u) {
                            bt.rt->bary32_accum_4(dptrs.data() + r, sptrs.data(),
                                                  tw_p[r], tw_p[r+1], tw_p[r+2], tw_p[r+3],
                                                  K, 0u, S, true, false);
                        }
                    });
                    const double us_many = bench_us(reps, [&]() {
                        bt.rt->bary32_accum_many(E, dptrs.data(), sptrs.data(), tw_p.data(),
                                                 K, 0u, S, true, false);
                    });
                    std::printf("  %-11s S=%5zu E=%2u | 4-out=%8.2f ms | many=%8.2f ms | ratio=%.3fx\n",
                                bt.name, S, E, us_4 / 1000.0, us_many / 1000.0, us_4 / us_many);
                }
            }
        }
    }
}

void test_gf256_0x11d_exhaustive_65536_cross_isa(const std::vector<IsaEntry>& isas) {
    using namespace cheetah_core;

    // 1. Canonical 0x11D field & Artin-Schreier Cantor tower axioms
    CHECK_TRUE(kGF256Poly == 0x11Du, "0x11D poly mismatch");
    CHECK_TRUE(kGF256Generator == 0x02u, "0x11D generator must be 0x02");
    CHECK_TRUE(kF4_W == 0xD7u && kF4_W2 == 0xD6u, "0x11D F4 roots mismatch");
    constexpr uint8_t kExpCantor8[8] = {0x01u, 0xD7u, 0x4Eu, 0x0Au, 0xC5u, 0x48u, 0x09u, 0xFAu};
    for (size_t j = 0u; j < 8u; ++j) {
        CHECK_TRUE(kCantor8[j] == kExpCantor8[j], "0x11D Cantor8 basis mismatch");
    }

    auto ref_mul_11d = [](uint8_t a, uint8_t b) noexcept -> uint8_t {
        uint8_t p = 0u;
        for (int k = 0; k < 8; ++k) {
            if ((b & 1u) != 0u) p ^= a;
            const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
            a = static_cast<uint8_t>(a << 1u);
            if (hi != 0u) a ^= 0x1Du;
            b >>= 1u;
        }
        return p;
    };
    auto ref_mul_11b = [](uint8_t a, uint8_t b) noexcept -> uint8_t {
        uint8_t p = 0u;
        for (int k = 0; k < 8; ++k) {
            if ((b & 1u) != 0u) p ^= a;
            const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
            a = static_cast<uint8_t>(a << 1u);
            if (hi != 0u) a ^= 0x1Bu;
            b >>= 1u;
        }
        return p;
    };

    // ord(0x02) == 255 in GF(2^8)/0x11D
    uint8_t cur = 1u;
    for (uint32_t e = 1u; e <= 255u; ++e) {
        cur = ref_mul_11d(cur, 0x02u);
        if (e < 255u) {
            CHECK_TRUE(cur != 1u, "ord(0x02) < 255 in 0x11D");
        } else {
            CHECK_TRUE(cur == 1u, "0x02^255 != 1 in 0x11D");
        }
    }

    // Tr_{GF(2^8)/0x11D}(0x20) == 1
    {
        uint8_t tr = 0u, sq = kDefaultTowerAlpha;
        for (int i = 0; i < 8; ++i) {
            tr ^= sq;
            sq = ref_mul_11d(sq, sq);
        }
        CHECK_TRUE(tr == 1u, "Tr_0x11D(0x20) != 1");
    }
    // Tr_{GF(2^16)}(0x2000) == 1
    {
        uint16_t tr16 = 0u, sq16 = kDefaultTowerBeta;
        for (int i = 0; i < 16; ++i) {
            tr16 ^= sq16;
            sq16 = tower_mul(sq16, sq16, kDefaultTowerAlpha);
        }
        CHECK_TRUE(tr16 == 1u, "Tr_GF16(0x2000) != 1");
    }

    // 2. Exhaustive 65,536-pair verification: gf256_mul, gf256_inv, kGF256MulMat11D,
    //    kPascalIso11B11D ring isomorphism + involution, and NEON 2-step vmull_p8(0x1D) model.
    auto clmul8 = [](uint8_t a, uint8_t b) noexcept -> uint16_t {
        uint16_t acc = 0u;
        for (unsigned bit = 0u; bit < 8u; ++bit) {
            if (((b >> bit) & 1u) != 0u) acc ^= static_cast<uint16_t>(static_cast<uint16_t>(a) << bit);
        }
        return acc;
    };
    std::array<uint8_t, 16> red_lo{}, red_hi{};
    for (uint32_t n = 0u; n < 16u; ++n) {
        red_lo[n] = ref_mul_11d(0x1Du, static_cast<uint8_t>(n));
        red_hi[n] = ref_mul_11d(0x1Du, static_cast<uint8_t>(n << 4u));
    }
    auto neon_2step_mul = [&](uint8_t a, uint8_t b) noexcept -> uint8_t {
        const uint16_t p = clmul8(a, b);
        const uint8_t lo = static_cast<uint8_t>(p & 0xFFu);
        const uint8_t hi = static_cast<uint8_t>(p >> 8u);
        return static_cast<uint8_t>(lo ^ red_lo[hi & 0x0Fu] ^ red_hi[hi >> 4u]);
    };

    for (uint32_t a = 0u; a < 256u; ++a) {
        const uint8_t ua = static_cast<uint8_t>(a);
        const uint8_t ta = gf256_affine_eval_scalar(ua, kPascalIso11B11D, 0u);
        CHECK_TRUE(gf256_affine_eval_scalar(ta, kPascalIso11B11D, 0u) == ua, "T^2 != I");
        if (a == 0u) {
            CHECK_TRUE(gf256_inv(0u) == 0u, "inv(0) != 0");
        } else {
            const uint8_t inv = gf256_inv(ua);
            CHECK_TRUE(ref_mul_11d(ua, inv) == 1u, "a * inv(a) != 1 in 0x11D");
        }
        for (uint32_t b = 0u; b < 256u; ++b) {
            const uint8_t ub = static_cast<uint8_t>(b);
            const uint8_t want = ref_mul_11d(ua, ub);
            CHECK_TRUE(gf256_mul(ua, ub) == want, "gf256_mul mismatch");
            CHECK_TRUE(gf256_affine_eval_scalar(ua, kGF256MulMat11D[ub], 0u) == want,
                       "kGF256MulMat11D mismatch");
            const uint8_t tb = gf256_affine_eval_scalar(ub, kPascalIso11B11D, 0u);
            const uint8_t prod_11b = ref_mul_11b(ta, tb);
            CHECK_TRUE(gf256_affine_eval_scalar(prod_11b, kPascalIso11B11D, 0u) == want,
                       "Pascal T isomorphism mismatch");
            CHECK_TRUE(neon_2step_mul(ua, ub) == want, "NEON 2-step vmull_p8(0x1D) mismatch");
        }
    }

    // 3. Exhaustive 65,536-pair LIVE HARDWARE kernel parity across ALL host ISAs
    //    (portable SCALAR/SSSE3/AVX2/AVX512/NEON + native AVX2_GFNI & AVX512_GFNI)!
    struct SecEntry {
        const char* name;
        const shard_ec::ShardECKernelTable* tbl;
    };
    std::vector<SecEntry> sec_list;
    for (const auto& e : isas) {
        if (e.sec) sec_list.push_back({e.kt->isa_name, e.sec});
    }
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI)) {
        sec_list.push_back({"AVX2_GFNI", &shard_ec::get_shard_ec_kernels_gfni()});
    }
# if defined(CHEETAH_HAS_AVX512_GFNI)
    if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI)) {
        sec_list.push_back({"AVX512_GFNI", &shard_ec::get_shard_ec_kernels_avx512_gfni()});
    }
# endif
#endif

    alignas(64) uint8_t all256[256];
    for (uint32_t i = 0u; i < 256u; ++i) all256[i] = static_cast<uint8_t>(i);
    std::vector<uint8_t> a_all(65536u), b_all(65536u), exp_all(65536u);
    for (uint32_t a = 0u; a < 256u; ++a) {
        for (uint32_t b = 0u; b < 256u; ++b) {
            const size_t idx = static_cast<size_t>(a) * 256u + b;
            a_all[idx] = static_cast<uint8_t>(a);
            b_all[idx] = static_cast<uint8_t>(b);
            exp_all[idx] = ref_mul_11d(static_cast<uint8_t>(a), static_cast<uint8_t>(b));
        }
    }

    for (const auto& se : sec_list) {
        // Constant-scalar scale_gf8 (covers VGF2P8AFFINEQB + split-nibble LUTs across all 65,536 pairs)
        alignas(64) uint8_t out[256], out_xor[256];
        for (uint32_t c = 0u; c < 256u; ++c) {
            se.tbl->scale_gf8(out, all256, 256u, static_cast<uint8_t>(c), false);
            for (uint32_t x = 0u; x < 256u; ++x) out_xor[x] = static_cast<uint8_t>(x ^ 0xA5u);
            se.tbl->scale_gf8(out_xor, all256, 256u, static_cast<uint8_t>(c), true);
            for (uint32_t x = 0u; x < 256u; ++x) {
                const uint8_t want = exp_all[static_cast<size_t>(x) * 256u + c];
                CHECK_TRUE(out[x] == want, "scale_gf8(overwrite) 0x11D mismatch");
                CHECK_TRUE(out_xor[x] == static_cast<uint8_t>((x ^ 0xA5u) ^ want),
                           "scale_gf8(xor) 0x11D mismatch");
            }
        }
        // Dynamic-vector pointwise_mul_gf8 (covers T-conjugated VGF2P8MULB across all 65,536 pairs)
        std::vector<uint8_t> dst = a_all;
        se.tbl->pointwise_mul_gf8(dst.data(), b_all.data(), 65536u);
        CHECK_TRUE(std::memcmp(dst.data(), exp_all.data(), 65536u) == 0,
                   "pointwise_mul_gf8 65536-pair 0x11D mismatch");

        // Chien root search over all 256 GF(2^8) elements: (x ^ 0x37)(x ^ 0xC9) = x^2 ^ 0xFE*x ^ mul(0x37,0xC9)
        const uint8_t r0 = 0x37u, r1 = 0xC9u;
        const uint8_t poly[3] = {ref_mul_11d(r0, r1), static_cast<uint8_t>(r0 ^ r1), 1u};
        uint64_t rbits[4] = {};
        se.tbl->eval_poly_gf8_256(poly, 3u, rbits);
        uint64_t exp_bits[4] = {};
        exp_bits[r0 >> 6u] |= (uint64_t{1u} << (r0 & 63u));
        exp_bits[r1 >> 6u] |= (uint64_t{1u} << (r1 & 63u));
        for (int q = 0; q < 4; ++q) {
            CHECK_TRUE(rbits[q] == exp_bits[q], "eval_poly_gf8_256 0x11D mismatch");
        }
    }
    std::printf("[PASS] test_gf256_0x11d_exhaustive_65536_cross_isa (%zu live hardware ISAs, 65,536 pairs)\n",
                sec_list.size());
}


static void test_odd_tail_kernels_cross_isa(const std::vector<IsaEntry>& isas) {
    using namespace cheetah_core;
    struct SecEntry {
        const char* name;
        const shard_ec::ShardECKernelTable* tbl;
    };
    std::vector<SecEntry> sec_list;
    for (const auto& e : isas) {
        if (e.sec) sec_list.push_back({e.kt->isa_name, e.sec});
    }
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI)) {
        sec_list.push_back({"AVX2_GFNI", &shard_ec::get_shard_ec_kernels_gfni()});
    }
# if defined(CHEETAH_HAS_AVX512_GFNI)
    if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI)) {
        sec_list.push_back({"AVX512_GFNI", &shard_ec::get_shard_ec_kernels_avx512_gfni()});
    }
# endif
#endif
    const shard_ec::ShardECKernelTable* ref = sec_list[0].tbl;
    Rng64 rng(0x9E3779B97F4A7C15ULL);
    const size_t odd_lens[] = {
        1u, 2u, 3u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 66u, 96u, 98u, 127u, 128u, 129u, 130u, 1228u
    };
    const size_t mis_offs[] = {0u, 1u, 3u, 15u, 31u, 63u};
    constexpr size_t kGuard = 32u;

    for (size_t len : odd_lens) {
        for (size_t off : mis_offs) {
            const size_t cap = kGuard + off + len + kGuard;
            AlignedBuf a(cap), b(cap), init_d(cap), ref_d(cap), got_d(cap);
            rng.fill(a.ptr, cap);
            rng.fill(b.ptr, cap);
            rng.fill(init_d.ptr, cap);
            const uint8_t* pa = a.ptr + kGuard + off;
            const uint8_t* pb = b.ptr + kGuard + off;

            const uint8_t c8 = static_cast<uint8_t>((len * 37u + off * 13u + 0x5Bu) | 1u);
            const uint8_t r_or = ref->or_reduce(pa, len);
            const uint8_t r_cmp = ref->xor_cmp_or_reduce(pa, pb, len);
            const size_t r_fnz = ref->first_nonzero_lane_gf8(pa, len);
            const size_t r_fd = ref->first_diff_lane_gf8(pa, pb, len);

            for (size_t idx = 1u; idx < sec_list.size(); ++idx) {
                const auto* g = sec_list[idx].tbl;
                CHECK_TRUE(g->or_reduce(pa, len) == r_or, "odd-tail or_reduce");
                CHECK_TRUE(g->xor_cmp_or_reduce(pa, pb, len) == r_cmp, "odd-tail xor_cmp_or_reduce");
                CHECK_TRUE(g->first_nonzero_lane_gf8(pa, len) == r_fnz, "odd-tail first_nonzero_lane_gf8");
                CHECK_TRUE(g->first_diff_lane_gf8(pa, pb, len) == r_fd, "odd-tail first_diff_lane_gf8");

                for (bool xacc : {false, true}) {
                    std::memcpy(ref_d.ptr, init_d.ptr, cap);
                    std::memcpy(got_d.ptr, init_d.ptr, cap);
                    ref->scale_gf8(ref_d.ptr + kGuard + off, pa, len, c8, xacc);
                    g->scale_gf8(got_d.ptr + kGuard + off, pa, len, c8, xacc);
                    CHECK_TRUE(std::memcmp(ref_d.ptr, got_d.ptr, cap) == 0, "odd-tail scale_gf8");
                }

                std::memcpy(ref_d.ptr, init_d.ptr, cap);
                std::memcpy(got_d.ptr, init_d.ptr, cap);
                std::memcpy(ref_d.ptr + kGuard + off, pa, len);
                std::memcpy(got_d.ptr + kGuard + off, pa, len);
                ref->pointwise_mul_gf8(ref_d.ptr + kGuard + off, pb, len);
                g->pointwise_mul_gf8(got_d.ptr + kGuard + off, pb, len);
                CHECK_TRUE(std::memcmp(ref_d.ptr, got_d.ptr, cap) == 0, "odd-tail pointwise_mul_gf8");

                std::memcpy(ref_d.ptr, init_d.ptr, cap);
                std::memcpy(got_d.ptr, init_d.ptr, cap);
                ref->mem_xor(ref_d.ptr + kGuard + off, pa, len);
                g->mem_xor(got_d.ptr + kGuard + off, pa, len);
                CHECK_TRUE(std::memcmp(ref_d.ptr, got_d.ptr, cap) == 0, "odd-tail mem_xor");

                std::memcpy(ref_d.ptr, init_d.ptr, cap);
                std::memcpy(got_d.ptr, init_d.ptr, cap);
                ref->mem_xor3(ref_d.ptr + kGuard + off, pa, pb, len);
                g->mem_xor3(got_d.ptr + kGuard + off, pa, pb, len);
                CHECK_TRUE(std::memcmp(ref_d.ptr, got_d.ptr, cap) == 0, "odd-tail mem_xor3");

                std::memcpy(ref_d.ptr, init_d.ptr, cap);
                std::memcpy(got_d.ptr, init_d.ptr, cap);
                const uint8_t rx = ref->xor_and_or_reduce(ref_d.ptr + kGuard + off, pa, len);
                const uint8_t gx = g->xor_and_or_reduce(got_d.ptr + kGuard + off, pa, len);
                CHECK_TRUE(rx == gx && std::memcmp(ref_d.ptr, got_d.ptr, cap) == 0, "odd-tail xor_and_or_reduce");

                if ((len & 1u) == 0u) {
                    const uint16_t c16 = static_cast<uint16_t>(0x3A7Bu ^ static_cast<uint16_t>(len));
                    for (bool xacc : {false, true}) {
                        std::memcpy(ref_d.ptr, init_d.ptr, cap);
                        std::memcpy(got_d.ptr, init_d.ptr, cap);
                        ref->scale_gf16(ref_d.ptr + kGuard + off, pa, len, c16,
                                        cheetah_core::kDefaultTowerAlpha, false, xacc);
                        g->scale_gf16(got_d.ptr + kGuard + off, pa, len, c16,
                                      cheetah_core::kDefaultTowerAlpha, false, xacc);
                        CHECK_TRUE(std::memcmp(ref_d.ptr, got_d.ptr, cap) == 0, "odd-tail scale_gf16 interleaved");
                        const size_t active64 = len & ~size_t{63u};
                        if (active64 >= 64u) {
                            CHECK_TRUE(std::memcmp(got_d.ptr + kGuard + off, init_d.ptr + kGuard + off, active64) != 0,
                                       "odd-tail scale_gf16 interleaved active 64B packet modified");
                        }
                        if (len > active64) {
                            CHECK_TRUE(std::memcmp(got_d.ptr + kGuard + off + active64,
                                                   init_d.ptr + kGuard + off + active64,
                                                   len - active64) == 0,
                                       "odd-tail scale_gf16 interleaved <64B tail preserved");
                        }
                    }
                }
            }
        }
    }
    std::printf("[PASS] test_odd_tail_kernels_cross_isa (%zu live hardware ISAs, odd/unaligned tails)\n",
                sec_list.size());
}

// ============================================================================
// ARM64 Multi-Tier (NEON / NEON+SHA3 / SVE2+SHA3) & Merged-Decode / R8 Parity
// ============================================================================

static void test_arm64_multi_tier_and_direct_lch_fastpaths(const std::vector<IsaEntry>& isas) {
    Rng64 rng(0xA64F00D5CA1AB1E5ULL);
    auto pool = std::make_unique<PinnedThreadPool>(2);

    // 1. Cross-ISA verification of Direct GF(2^8) (including M > K, P_0 surviving vs erased,
    //    sd == 0), Direct GF(2^16) L2-bounded + merged decode, and LCH GF(2^8) R8 + ptr-fused paths.
    {
        struct Direct8Case { uint32_t K; uint32_t M; size_t S; };
        const Direct8Case d8_cases[] = {
            {16u, 4u, 576u},
            {10u, 6u, 4129u},
            {4u, 4u, 193u},
            {4u, 8u, 257u},     // M > K -> exercises ep > max_ed parity recovery branch!
            {11u, 4u, 104856u}, // K=11 (N=15), threshold - 1 (104857 - 1)
            {11u, 4u, 104857u}, // K=11 (N=15), exact 1572864/15 = 104857 threshold
            {11u, 4u, 104858u}, // K=11 (N=15), threshold + 1 (> 1.5 MiB, low-K 2-pass L1D route)
            {12u, 4u, 98303u},  // K=12 (N=16), threshold - 1 (98304 - 1, non-aligned odd tail)
            {12u, 4u, 98304u},  // K=12 (N=16), exact 1572864/16 = 98304 threshold
            {12u, 4u, 98305u},  // K=12 (N=16), threshold + 1 (> 1.5 MiB, wide-K 4608B 1-pass route + odd tail!)
        };
        for (const auto& tc : d8_cases) {
            const uint32_t N = tc.K + tc.M;
            ScheduleConfig sc{};
            sc.N = N;
            sc.K = tc.K;
            sc.M = tc.M;
            sc.family = CodecFamily::Regime0_AffineGFNI;
            sc.symbol_bits = 8u;
            sc.num_threads = 2u;
            sc.chunk_bytes = 256u;

            auto ref_c = make_portable_codec(sc, CHEETAH_ISA_SCALAR);
            std::vector<AlignedBuf> orig(N);
            std::vector<const uint8_t*> d_ptrs(tc.K);
            std::vector<uint8_t*> p_ref(tc.M);
            for (uint32_t i = 0u; i < N; ++i) {
                orig[i] = AlignedBuf(tc.S);
                if (i < tc.K) {
                    rng.fill(orig[i].ptr, tc.S);
                    d_ptrs[i] = orig[i].ptr;
                } else {
                    p_ref[i - tc.K] = orig[i].ptr;
                }
            }
            CodecWorkspace rws;
            rws.ensure(ref_c->workspace_bytes(tc.S), false, false);
            CHECK_TRUE(ref_c->encode(d_ptrs.data(), p_ref.data(), tc.S, rws, nullptr) == CodecStatus::Ok,
                       "Direct8 ref encode");

            for (size_t idx = 1u; idx < isas.size(); ++idx) {
                auto c = make_portable_codec(sc, isas[idx].isa);
                CodecWorkspace ws;
                ws.ensure(c->workspace_bytes(tc.S), false, false);
                for (bool lose_p0 : {false, true}) {
                    for (uint32_t ed = 1u; ed <= std::min(tc.K, tc.M); ++ed) {
                        const uint32_t max_ep = tc.M - ed;
                        const uint32_t ep = lose_p0 ? std::min<uint32_t>(max_ep, std::max<uint32_t>(1u, max_ep))
                                                    : (max_ep > 1u ? max_ep - 1u : 0u);
                        if (lose_p0 && ep == 0u) continue;
                        std::vector<AlignedBuf> cur(N);
                        std::vector<uint8_t*> ptrs(N);
                        std::vector<uint8_t> mask(N, 0u);
                        for (uint32_t i = 0u; i < N; ++i) {
                            cur[i] = AlignedBuf(tc.S);
                            std::memcpy(cur[i].ptr, orig[i].ptr, tc.S);
                            ptrs[i] = cur[i].ptr;
                        }
                        for (uint32_t e = 0u; e < ed; ++e) {
                            const uint32_t di = (e * 3u + (lose_p0 ? 1u : 0u)) % tc.K;
                            if (mask[di]) {
                                for (uint32_t k = 0u; k < tc.K; ++k) if (!mask[k]) { mask[k] = 1u; std::memset(cur[k].ptr, 0xEE, tc.S); break; }
                            } else {
                                mask[di] = 1u;
                                std::memset(cur[di].ptr, 0xEE, tc.S);
                            }
                        }
                        for (uint32_t e = 0u; e < ep; ++e) {
                            const uint32_t pi = tc.K + (lose_p0 ? e : (tc.M - 1u - e));
                            mask[pi] = 1u;
                            std::memset(cur[pi].ptr, 0xDD, tc.S);
                        }
                        for (PinnedThreadPool* p_use : {static_cast<PinnedThreadPool*>(nullptr), pool.get()}) {
                            if (p_use != nullptr) {
                                for (uint32_t i = 0u; i < N; ++i) {
                                    if (mask[i]) std::memset(cur[i].ptr, 0xA5, tc.S);
                                }
                            }
                            CHECK_TRUE(c->decode(ptrs.data(), mask.data(), tc.S, ws, p_use,
                                                 DecodeMode::RecoverAllErased) == CodecStatus::Ok,
                                       "Direct8 merged decode failed");
                            for (uint32_t i = 0u; i < N; ++i) {
                                CHECK_TRUE(std::memcmp(cur[i].ptr, orig[i].ptr, tc.S) == 0,
                                           "Direct8 merged decode mismatch");
                            }
                        }
                    }
                }
                {
                    // Also test parity-only recovery (ed == 0, ep == min(2, tc.M)) across BOTH 1T & MT!
                    const uint32_t ep_only = std::min<uint32_t>(2u, tc.M);
                    std::vector<AlignedBuf> cur(N);
                    std::vector<uint8_t*> ptrs(N);
                    std::vector<uint8_t> mask(N, 0u);
                    for (uint32_t i = 0u; i < N; ++i) {
                        cur[i] = AlignedBuf(tc.S);
                        std::memcpy(cur[i].ptr, orig[i].ptr, tc.S);
                        ptrs[i] = cur[i].ptr;
                    }
                    for (uint32_t e = 0u; e < ep_only; ++e) {
                        mask[tc.K + e] = 1u;
                    }
                    for (PinnedThreadPool* p_use : {static_cast<PinnedThreadPool*>(nullptr), pool.get()}) {
                        for (uint32_t e = 0u; e < ep_only; ++e) {
                            std::memset(cur[tc.K + e].ptr, (p_use == nullptr) ? 0x5A : 0xA5, tc.S);
                        }
                        CHECK_TRUE(c->decode(ptrs.data(), mask.data(), tc.S, ws, p_use,
                                             DecodeMode::RecoverAllErased) == CodecStatus::Ok,
                                   "Direct8 parity-only 1T/MT decode failed");
                        for (uint32_t i = 0u; i < N; ++i) {
                            CHECK_TRUE(std::memcmp(cur[i].ptr, orig[i].ptr, tc.S) == 0,
                                       "Direct8 parity-only 1T/MT decode mismatch");
                        }
                    }
                }
                if (tc.M > tc.K) {
                    // Explicitly test ep = tc.M (> max_ed = tc.K) pure parity recovery!
                    std::vector<AlignedBuf> cur(N);
                    std::vector<uint8_t*> ptrs(N);
                    std::vector<uint8_t> mask(N, 0u);
                    for (uint32_t i = 0u; i < N; ++i) {
                        cur[i] = AlignedBuf(tc.S);
                        std::memcpy(cur[i].ptr, orig[i].ptr, tc.S);
                        ptrs[i] = cur[i].ptr;
                        if (i >= tc.K) {
                            mask[i] = 1u;
                            std::memset(cur[i].ptr, 0x77, tc.S);
                        }
                    }
                    CHECK_TRUE(c->decode(ptrs.data(), mask.data(), tc.S, ws, pool.get(),
                                         DecodeMode::RecoverAllErased) == CodecStatus::Ok,
                               "Direct8 ep > max_ed decode failed");
                    for (uint32_t i = 0u; i < N; ++i) {
                        CHECK_TRUE(std::memcmp(cur[i].ptr, orig[i].ptr, tc.S) == 0,
                                   "Direct8 ep > max_ed decode mismatch");
                    }
                }
            }
        }

        // Direct GF(2^16) L2-bounded encode + merged decode (planar & interleaved, P_0 surviving & lost,
        // both small K=16<=64 and large multi-tile K=260>64).
        struct Direct16Case { uint32_t K; uint32_t M; size_t S; uint32_t chunk; };
        const Direct16Case d16_cases[] = {
            {16u, 4u, 1090u, 4096u},
            {260u, 4u, 1538u, 512u},
        };
        for (const auto& dc : d16_cases) {
            const uint32_t N = dc.K + dc.M;
            for (bool planar : {false, true}) {
                ScheduleConfig sc{};
                sc.N = N;
                sc.K = dc.K;
                sc.M = dc.M;
                sc.family = CodecFamily::Regime0_AffineGFNI;
                sc.symbol_bits = 16u;
                sc.num_threads = 2u;
                sc.chunk_bytes = dc.chunk;
                sc.use_planar_layout = planar;
                const size_t S = dc.S;

                auto ref_c = make_portable_codec(sc, CHEETAH_ISA_SCALAR);
                std::vector<AlignedBuf> orig(N);
                std::vector<const uint8_t*> d_ptrs(dc.K);
                std::vector<uint8_t*> p_ref(dc.M);
                for (uint32_t i = 0u; i < N; ++i) {
                    orig[i] = AlignedBuf(S);
                    if (i < dc.K) { rng.fill(orig[i].ptr, S); d_ptrs[i] = orig[i].ptr; }
                    else p_ref[i - dc.K] = orig[i].ptr;
                }
                CodecWorkspace rws;
                rws.ensure(ref_c->workspace_bytes(S), false, false);
                CHECK_TRUE(ref_c->encode(d_ptrs.data(), p_ref.data(), S, rws, nullptr) == CodecStatus::Ok,
                           "Direct16 ref encode");

                for (size_t idx = 1u; idx < isas.size(); ++idx) {
                    auto c = make_portable_codec(sc, isas[idx].isa);
                    CodecWorkspace ws;
                    ws.ensure(c->workspace_bytes(S), false, false);
                    std::vector<AlignedBuf> p_got(dc.M);
                    std::vector<uint8_t*> p_got_ptrs(dc.M);
                    for (uint32_t r = 0u; r < dc.M; ++r) {
                        p_got[r] = AlignedBuf(S);
                        p_got_ptrs[r] = p_got[r].ptr;
                    }
                    CHECK_TRUE(c->encode(d_ptrs.data(), p_got_ptrs.data(), S, ws, pool.get()) == CodecStatus::Ok,
                               "Direct16 opt encode failed");
                    for (uint32_t r = 0u; r < dc.M; ++r) {
                        CHECK_TRUE(std::memcmp(p_got[r].ptr, orig[dc.K + r].ptr, S) == 0,
                                   "Direct16 opt encode mismatch");
                    }
                    for (bool lose_p0 : {false, true}) {
                        for (uint32_t ed : {1u, 2u, 3u, 4u}) {
                            if (lose_p0 && ed == dc.M) continue;
                            std::vector<AlignedBuf> cur(N);
                            std::vector<uint8_t*> ptrs(N);
                            std::vector<uint8_t> mask(N, 0u);
                            for (uint32_t i = 0u; i < N; ++i) {
                                cur[i] = AlignedBuf(S);
                                std::memcpy(cur[i].ptr, orig[i].ptr, S);
                                ptrs[i] = cur[i].ptr;
                            }
                            for (uint32_t e = 0u; e < ed; ++e) {
                                const uint32_t di = (e * 61u) % dc.K;
                                mask[di] = 1u;
                                std::memset(cur[di].ptr, 0xAA, S);
                            }
                            if (lose_p0) {
                                mask[dc.K] = 1u;
                                std::memset(cur[dc.K].ptr, 0xBB, S);
                            }
                            CHECK_TRUE(c->decode(ptrs.data(), mask.data(), S, ws, pool.get(),
                                                 DecodeMode::RecoverAllErased) == CodecStatus::Ok,
                                       "Direct16 merged decode failed");
                            for (uint32_t i = 0u; i < N; ++i) {
                                CHECK_TRUE(std::memcmp(cur[i].ptr, orig[i].ptr, S) == 0,
                                           "Direct16 merged decode mismatch");
                            }
                        }
                    }
                }
            }
        }

        // LCH GF(2^8) R8 + pointer-fused ingress/egress + 4-row Cauchy spillover + formal_deriv
        struct Lch8Case { uint32_t K; uint32_t M; size_t S; };
        const Lch8Case lch_cases[] = {
            {10u, 6u, 513u},     // HighRate T=8 Cauchy spillover, odd tail
            {20u, 12u, 1024u},   // HighRate T=16 sub_r4_inv_xor_acc
            {128u, 32u, 333u},   // HighRate T=32 sub_r8_inv_xor_acc + ptr egress, odd tail
            {32u, 32u, 577u},    // LowRate P=32 clean_blk + dirty_blk, odd tail
            {16u, 48u, 256u},    // LowRate P=16 multi-parity-block preserve_src
        };
        for (const auto& lc : lch_cases) {
            const uint32_t N = lc.K + lc.M;
            ScheduleConfig sc{};
            sc.N = N;
            sc.K = lc.K;
            sc.M = lc.M;
            sc.family = CodecFamily::Regime1_LCH_GF256;
            sc.symbol_bits = 8u;
            sc.num_threads = 2u;
            sc.chunk_bytes = 256u;

            auto ref_c = make_portable_codec(sc, CHEETAH_ISA_SCALAR);
            std::vector<AlignedBuf> orig(N);
            std::vector<const uint8_t*> d_ptrs(lc.K);
            std::vector<const void*> d_void(lc.K);
            std::vector<uint8_t*> p_ref(lc.M);
            std::vector<const void*> p_void(lc.M);
            for (uint32_t i = 0u; i < N; ++i) {
                orig[i] = AlignedBuf(lc.S);
                if (i < lc.K) {
                    rng.fill(orig[i].ptr, lc.S);
                    d_ptrs[i] = orig[i].ptr;
                    d_void[i] = orig[i].ptr;
                } else {
                    p_ref[i - lc.K] = orig[i].ptr;
                    p_void[i - lc.K] = orig[i].ptr;
                }
            }
            CodecWorkspace rws;
            rws.ensure(ref_c->workspace_bytes(lc.S), false, false);
            CHECK_TRUE(ref_c->encode(d_ptrs.data(), p_ref.data(), lc.S, rws, nullptr) == CodecStatus::Ok,
                       "LCH8 ref encode");

            for (size_t idx = 1u; idx < isas.size(); ++idx) {
                auto c = make_portable_codec(sc, isas[idx].isa);
                CodecWorkspace ws;
                ws.ensure(c->workspace_bytes(lc.S), false, false);
                std::vector<AlignedBuf> p_got(lc.M);
                std::vector<uint8_t*> p_got_ptrs(lc.M);
                for (uint32_t r = 0u; r < lc.M; ++r) {
                    p_got[r] = AlignedBuf(lc.S);
                    p_got_ptrs[r] = p_got[r].ptr;
                }
                CHECK_TRUE(c->encode(d_ptrs.data(), p_got_ptrs.data(), lc.S, ws, pool.get()) == CodecStatus::Ok,
                           "LCH8 opt encode failed");
                for (uint32_t r = 0u; r < lc.M; ++r) {
                    CHECK_TRUE(std::memcmp(p_got[r].ptr, orig[lc.K + r].ptr, lc.S) == 0,
                               "LCH8 opt encode mismatch");
                }
                CodecWorkspace vws;
                vws.ensure(c->verify_workspace_bytes(lc.S), false, false);
                bool ok = false;
                CHECK_TRUE(c->verify_fused(d_void.data(), p_void.data(), lc.S, vws, ok, pool.get()) == CodecStatus::Ok && ok,
                           "LCH8 opt verify_fused failed");

                // Test both data-only erasures (clean parity block) and mixed data+parity erasures (formal_deriv)
                for (int mode_i = 0; mode_i < 2; ++mode_i) {
                    std::vector<AlignedBuf> cur(N);
                    std::vector<uint8_t*> ptrs(N);
                    std::vector<uint8_t> mask(N, 0u);
                    for (uint32_t i = 0u; i < N; ++i) {
                        cur[i] = AlignedBuf(lc.S);
                        std::memcpy(cur[i].ptr, orig[i].ptr, lc.S);
                        ptrs[i] = cur[i].ptr;
                    }
                    if (mode_i == 0) {
                        const uint32_t cnt = std::min(lc.K, lc.M);
                        for (uint32_t e = 0u; e < cnt; ++e) {
                            mask[e] = 1u;
                            std::memset(cur[e].ptr, 0xCC, lc.S);
                        }
                    } else {
                        const uint32_t ep = std::min<uint32_t>(lc.M / 2u, 4u);
                        const uint32_t ed = lc.M - ep;
                        for (uint32_t e = 0u; e < ed && e < lc.K; ++e) {
                            const uint32_t di = (e * 5u + 1u) % lc.K;
                            mask[di] = 1u;
                            std::memset(cur[di].ptr, 0xCC, lc.S);
                        }
                        for (uint32_t e = 0u; e < ep; ++e) {
                            const uint32_t pi = lc.K + ((e * 11u) % lc.M);
                            mask[pi] = 1u;
                            std::memset(cur[pi].ptr, 0xDD, lc.S);
                        }
                    }
                    CHECK_TRUE(c->decode(ptrs.data(), mask.data(), lc.S, ws, pool.get(),
                                         DecodeMode::RecoverAllErased) == CodecStatus::Ok,
                               "LCH8 opt decode failed");
                    for (uint32_t i = 0u; i < N; ++i) {
                        CHECK_TRUE(std::memcmp(cur[i].ptr, orig[i].ptr, lc.S) == 0,
                                   "LCH8 opt decode mismatch");
                    }
                }
            }
        }
    }

#if defined(CHEETAH_HAS_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    // 2. Direct bit-for-bit verification of ALL live ARM64 kernel tiers (NEON / NEON+SHA3 / SVE2)
    //    against SCALAR across gf8_mac_rmw_4out, sub_r8_*, gf8_r4_*_ptrs, tower32_*, eval_poly_gf8_256.
    struct Arm64Tier {
        const char* label;
        const PortableKernelTable* kt;
        const ShardECKernelTable* sec;
        void (*mac_rmw)(uint8_t* const dsts[4], uint32_t num_dst,
                        const uint8_t* const* srcs, uint32_t num_src,
                        const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept;
        decltype(&cheetah_core::portable::gf8_delta_neon_armv80) delta;
    };
    std::vector<Arm64Tier> tiers;
    tiers.push_back({"neon_armv80", &cheetah_core::portable::get_portable_kernels_neon_armv80(),
                     &cheetah_core::shard_ec::get_shard_ec_kernels_neon_armv80(),
                     &cheetah_core::portable::gf8_mac_rmw_4out_neon_armv80, &cheetah_core::portable::gf8_delta_neon_armv80});
# if defined(CHEETAH_HAS_ARM64_PMULL)
    if (cheetah_internal::arm64_has_pmull()) {
        tiers.push_back({"neon_pmull", &cheetah_core::portable::get_portable_kernels_neon_pmull(),
                         &cheetah_core::shard_ec::get_shard_ec_kernels_neon_pmull(),
                         &cheetah_core::portable::gf8_mac_rmw_4out_neon_pmull, &cheetah_core::portable::gf8_delta_neon_pmull});
    }
# endif
# if defined(CHEETAH_HAS_ARM64_SHA3)
    if (cheetah_internal::arm64_has_sha3()) {
        tiers.push_back({"neon_sha3", &cheetah_core::portable::get_portable_kernels_neon_sha3(),
                         &cheetah_core::shard_ec::get_shard_ec_kernels_neon_sha3(),
                         &cheetah_core::portable::gf8_mac_rmw_4out_neon_sha3, &cheetah_core::portable::gf8_delta_neon_sha3});
    }
# endif
# if defined(CHEETAH_HAS_ARM64_SVE2)
    if (cheetah_internal::arm64_has_sve2()) {
        tiers.push_back({"sve2", &cheetah_core::portable::get_portable_kernels_sve2(),
                         &cheetah_core::shard_ec::get_shard_ec_kernels_sve2(),
                         &cheetah_core::portable::gf8_mac_rmw_4out_sve2, &cheetah_core::portable::gf8_delta_sve2});
    }
# endif

    const PortableKernelTable* ref_kt = &cheetah_core::portable::get_portable_kernels_scalar();
    const ShardECKernelTable* ref_sec = &cheetah_core::shard_ec::get_shard_ec_kernels_scalar();

    for (const auto& tier : tiers) {
        // Check all row counts, both forms of the delta, and untouched margins.
        for (size_t len : {1u, 15u, 16u, 17u, 64u, 131u, 257u}) {
            uint8_t a[257], b[257], cs[8] = {37, 0, 1, 255, 81, 2, 16, 93};
            rng.fill(a, len);
            rng.fill(b, len);
            for (uint32_t rows = 1; rows <= 8; ++rows) {
                for (bool replace : {false, true}) {
                    for (bool ones : {false, true}) {
                        uint8_t got[8][259], expected[8][259];
                        uint8_t* ptrs[8];
                        for (unsigned r = 0; r < 8; ++r) {
                            rng.fill(got[r], sizeof(got[r]));
                            ptrs[r] = got[r] + 1;
                        }
                        std::memcpy(expected, got, sizeof(got));
                        for (unsigned r = 0; r < rows; ++r) {
                            for (size_t k = 0; k < len; ++k) {
                                const uint8_t v = a[k] ^ (replace ? b[k] : 0);
                                expected[r][k + 1] ^= (ones && r == 0) ? v : cheetah_core::gf256_mul(v, cs[r]);
                            }
                        }
                        tier.delta(ptrs, rows, a, replace ? b : nullptr, cs, ones, len);
                        CHECK_TRUE(std::memcmp(expected, got, sizeof(got)) == 0, "ARM64 GF8 delta mismatch");
                    }
                }
            }
        }

        // Nonzero accumulators, padded row strides and all GF16 twiddle classes.
        for (uint16_t w : {0u, 1u, 0x5au, 0x100u, 0x4242u, 0xc715u}) {
            const auto tw = cheetah_core::make_tower_twiddle(w, cheetah_core::kDefaultTowerAlpha);
            const auto t1 = cheetah_core::make_tower_twiddle(0x7321u, cheetah_core::kDefaultTowerAlpha);
            const auto t2 = cheetah_core::make_tower_twiddle(0x4000u, cheetah_core::kDefaultTowerAlpha);
            constexpr size_t step = 320u, bytes = 256u;
            AlignedBuf src(4 * step), ref(4 * step), got(4 * step);
            rng.fill(src.ptr, 4 * step);
            rng.fill(ref.ptr, 4 * step);
            std::memcpy(got.ptr, ref.ptr, 4 * step);
            ref_kt->r2b32->tower16_r4_inv_xor_acc(ref.ptr, src.ptr, step, tw, t1, t2, bytes);
            tier.kt->r2b32->tower16_r4_inv_xor_acc(got.ptr, src.ptr, step, tw, t1, t2, bytes);
            CHECK_TRUE(std::memcmp(ref.ptr, got.ptr, 4 * step) == 0, "ARM64 GF16 radix-4 inverse MAC");
            ref_kt->r2b32->tower16_r2_inv_xor_acc(ref.ptr, ref.ptr + step, src.ptr, src.ptr + step, tw, bytes);
            tier.kt->r2b32->tower16_r2_inv_xor_acc(got.ptr, got.ptr + step, src.ptr, src.ptr + step, tw, bytes);
            CHECK_TRUE(std::memcmp(ref.ptr, got.ptr, 4 * step) == 0, "ARM64 GF16 radix-2 inverse MAC");
        }

        // 2a. gf8_mac_rmw_4out across 1..4 rows, row0_is_ones, odd lengths
        for (size_t len : {size_t{1u}, size_t{15u}, size_t{16u}, size_t{64u}, size_t{131u}}) {
            for (uint32_t nd = 1u; nd <= 4u; ++nd) {
                for (uint32_t ns : {1u, 2u, 5u, 8u}) {
                    for (bool r0_ones : {false, true}) {
                        std::vector<AlignedBuf> sbuf(ns), d_ref(4u), d_got(4u);
                        const uint8_t* sptrs[8];
                        uint8_t* dr_ptrs[4];
                        uint8_t* dg_ptrs[4];
                        for (uint32_t j = 0u; j < ns; ++j) {
                            sbuf[j] = AlignedBuf(len);
                            rng.fill(sbuf[j].ptr, len);
                            sptrs[j] = sbuf[j].ptr;
                        }
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            d_ref[r] = AlignedBuf(len);
                            d_got[r] = AlignedBuf(len);
                            rng.fill(d_ref[r].ptr, len);
                            std::memcpy(d_got[r].ptr, d_ref[r].ptr, len);
                            dr_ptrs[r] = d_ref[r].ptr;
                            dg_ptrs[r] = d_got[r].ptr;
                        }
                        uint8_t mat[32];
                        rng.fill(mat, sizeof(mat));
                        if (r0_ones) for (uint32_t j = 0u; j < ns; ++j) mat[j] = 1u;
                        cheetah_core::portable::gf8_mac_rmw_4out_scalar(dr_ptrs, nd, sptrs, ns, mat, r0_ones, len);
                        tier.mac_rmw(dg_ptrs, nd, sptrs, ns, mat, r0_ones, len);
                        for (uint32_t r = 0u; r < nd; ++r) {
                            CHECK_TRUE(std::memcmp(d_ref[r].ptr, d_got[r].ptr, len) == 0,
                                       "ARM64 tier gf8_mac_rmw_4out mismatch");
                        }
                    }
                }
            }
        }

        // 2b. sub_r8_fwd, sub_r8_inv, sub_r8_fwd_oop, sub_r8_inv_xor_acc, sub_r4_inv_xor_acc
        for (size_t len : {size_t{1u}, size_t{15u}, size_t{16u}, size_t{64u}, size_t{145u}}) {
            const size_t step = (len + 63u) & ~size_t{63u};
            AlignedBuf src(8u * step), r_buf(8u * step), g_buf(8u * step), r_acc(8u * step), g_acc(8u * step);
            rng.fill(src.ptr, 8u * step);
            rng.fill(r_acc.ptr, 8u * step);
            std::memcpy(g_acc.ptr, r_acc.ptr, 8u * step);
            uint8_t tw7[7];
            rng.fill(tw7, 7u);
            tw7[0] = 0u;  // also exercise zero-twiddle template dispatch!

            std::memcpy(r_buf.ptr, src.ptr, 8u * step);
            std::memcpy(g_buf.ptr, src.ptr, 8u * step);
            ref_kt->r2b32->sub_r8_fwd(r_buf.ptr, step, tw7, len);
            tier.kt->r2b32->sub_r8_fwd(g_buf.ptr, step, tw7, len);
            for (size_t r = 0u; r < 8u; ++r) {
                CHECK_TRUE(std::memcmp(r_buf.ptr + r * step, g_buf.ptr + r * step, len) == 0,
                           "ARM64 tier sub_r8_fwd mismatch");
            }
            ref_kt->r2b32->sub_r8_inv(r_buf.ptr, step, tw7, len);
            tier.kt->r2b32->sub_r8_inv(g_buf.ptr, step, tw7, len);
            for (size_t r = 0u; r < 8u; ++r) {
                CHECK_TRUE(std::memcmp(r_buf.ptr + r * step, g_buf.ptr + r * step, len) == 0,
                           "ARM64 tier sub_r8_inv mismatch");
            }
            ref_kt->r2b32->sub_r8_fwd_oop(r_buf.ptr, src.ptr, step, tw7, len);
            tier.kt->r2b32->sub_r8_fwd_oop(g_buf.ptr, src.ptr, step, tw7, len);
            for (size_t r = 0u; r < 8u; ++r) {
                CHECK_TRUE(std::memcmp(r_buf.ptr + r * step, g_buf.ptr + r * step, len) == 0,
                           "ARM64 tier sub_r8_fwd_oop mismatch");
            }
            tw7[0] = 0x53u;
            ref_kt->r2b32->sub_r8_inv_xor_acc(r_acc.ptr, src.ptr, step, tw7, len);
            tier.kt->r2b32->sub_r8_inv_xor_acc(g_acc.ptr, src.ptr, step, tw7, len);
            for (size_t r = 0u; r < 8u; ++r) {
                CHECK_TRUE(std::memcmp(r_acc.ptr + r * step, g_acc.ptr + r * step, len) == 0,
                           "ARM64 tier sub_r8_inv_xor_acc mismatch");
            }
            ref_kt->r2b32->sub_r4_inv_xor_acc(r_acc.ptr, src.ptr, step, tw7[0], tw7[1], tw7[2], len);
            tier.kt->r2b32->sub_r4_inv_xor_acc(g_acc.ptr, src.ptr, step, tw7[0], tw7[1], tw7[2], len);
            for (size_t r = 0u; r < 4u; ++r) {
                CHECK_TRUE(std::memcmp(r_acc.ptr + r * step, g_acc.ptr + r * step, len) == 0,
                           "ARM64 tier sub_r4_inv_xor_acc mismatch");
            }
        }
        // Also verify L1d/L2 anti-aliasing Radix-8 paths at 16 KiB and 128 KiB row_step strides
        for (size_t astep : {size_t{16384u}, size_t{131072u}}) {
            const size_t alen = 577u;
            AlignedBuf src(8u * astep), r_buf(8u * astep), g_buf(8u * astep), r_acc(8u * astep), g_acc(8u * astep);
            for (size_t r = 0u; r < 8u; ++r) {
                rng.fill(src.ptr + r * astep, alen);
                rng.fill(r_acc.ptr + r * astep, alen);
                std::memcpy(g_acc.ptr + r * astep, r_acc.ptr + r * astep, alen);
                std::memcpy(r_buf.ptr + r * astep, src.ptr + r * astep, alen);
                std::memcpy(g_buf.ptr + r * astep, src.ptr + r * astep, alen);
            }
            uint8_t tw7[7];
            rng.fill(tw7, 7u);
            ref_kt->r2b32->sub_r8_fwd(r_buf.ptr, astep, tw7, alen);
            tier.kt->r2b32->sub_r8_fwd(g_buf.ptr, astep, tw7, alen);
            for (size_t r = 0u; r < 8u; ++r) {
                CHECK_TRUE(std::memcmp(r_buf.ptr + r * astep, g_buf.ptr + r * astep, alen) == 0,
                           "ARM64 tier aliased sub_r8_fwd mismatch");
            }
            ref_kt->r2b32->sub_r8_inv(r_buf.ptr, astep, tw7, alen);
            tier.kt->r2b32->sub_r8_inv(g_buf.ptr, astep, tw7, alen);
            for (size_t r = 0u; r < 8u; ++r) {
                CHECK_TRUE(std::memcmp(r_buf.ptr + r * astep, g_buf.ptr + r * astep, alen) == 0,
                           "ARM64 tier aliased sub_r8_inv mismatch");
            }
            ref_kt->r2b32->sub_r8_inv_xor_acc(r_acc.ptr, src.ptr, astep, tw7, alen);
            tier.kt->r2b32->sub_r8_inv_xor_acc(g_acc.ptr, src.ptr, astep, tw7, alen);
            for (size_t r = 0u; r < 8u; ++r) {
                CHECK_TRUE(std::memcmp(r_acc.ptr + r * astep, g_acc.ptr + r * astep, alen) == 0,
                           "ARM64 tier aliased sub_r8_inv_xor_acc mismatch");
            }
        }

        // 2c. gf8_r4_inv_from_ptrs & gf8_r4_fwd_to_ptrs across all 16 null-pointer masks
        for (uint32_t pmask = 0u; pmask < 16u; ++pmask) {
            const size_t len = 83u;
            const size_t step = 128u;
            AlignedBuf s0(len), s1(len), s2(len), s3(len), r_sl(4u * step), g_sl(4u * step);
            AlignedBuf rd0(len), rd1(len), rd2(len), rd3(len), gd0(len), gd1(len), gd2(len), gd3(len);
            rng.fill(s0.ptr, len); rng.fill(s1.ptr, len); rng.fill(s2.ptr, len); rng.fill(s3.ptr, len);
            const uint8_t* sp[4] = {
                (pmask & 1u) ? s0.ptr : nullptr,
                (pmask & 2u) ? s1.ptr : nullptr,
                (pmask & 4u) ? s2.ptr : nullptr,
                (pmask & 8u) ? s3.ptr : nullptr,
            };
            const uint8_t tw02 = (pmask & 1u) ? 0x37u : 0u;
            const uint8_t tw01 = (pmask & 2u) ? 0x9Bu : 0u;
            const uint8_t tw23 = 0xE1u;
            ref_kt->gf8_r4_inv_from_ptrs(r_sl.ptr, step, sp, 0u, len, tw02, tw01, tw23);
            tier.kt->gf8_r4_inv_from_ptrs(g_sl.ptr, step, sp, 0u, len, tw02, tw01, tw23);
            for (size_t r = 0u; r < 4u; ++r) {
                CHECK_TRUE(std::memcmp(r_sl.ptr + r * step, g_sl.ptr + r * step, len) == 0,
                           "ARM64 tier gf8_r4_inv_from_ptrs mismatch");
            }
            uint8_t* rdp[4] = {
                (pmask & 1u) ? rd0.ptr : nullptr,
                (pmask & 2u) ? rd1.ptr : nullptr,
                (pmask & 4u) ? rd2.ptr : nullptr,
                (pmask & 8u) ? rd3.ptr : nullptr,
            };
            uint8_t* gdp[4] = {
                (pmask & 1u) ? gd0.ptr : nullptr,
                (pmask & 2u) ? gd1.ptr : nullptr,
                (pmask & 4u) ? gd2.ptr : nullptr,
                (pmask & 8u) ? gd3.ptr : nullptr,
            };
            ref_kt->gf8_r4_fwd_to_ptrs(rdp, 0u, r_sl.ptr, step, len, tw02, tw01, tw23);
            tier.kt->gf8_r4_fwd_to_ptrs(gdp, 0u, g_sl.ptr, step, len, tw02, tw01, tw23);
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (rdp[r]) {
                    CHECK_TRUE(std::memcmp(rdp[r], gdp[r], len) == 0,
                               "ARM64 tier gf8_r4_fwd_to_ptrs mismatch");
                }
            }
        }

        // 2d. tower32_scale, tower32_scale_xor, tower32_r2_fwd, tower32_r2_inv across all Twiddle32Kind
        {
            const uint32_t w_samples[] = {
                0u, 1u, 0x0000005Au, 0x00003B7Cu, 0x4D2E0000u, 0x61936193u, 0x9C41F28Bu,
            };
            const size_t bytes = 256u;
            for (uint32_t w : w_samples) {
                const auto tw = cheetah_core::make_tower32_twiddle(
                    w, cheetah_core::kDefaultTowerAlpha, cheetah_core::kDefaultTower32Beta);
                AlignedBuf sx(bytes), sy(bytes), rx(bytes), ry(bytes), gx(bytes), gy(bytes);
                rng.fill(sx.ptr, bytes);
                rng.fill(sy.ptr, bytes);

                ref_kt->r2b32->tower32_scale(rx.ptr, sx.ptr, tw, bytes);
                tier.kt->r2b32->tower32_scale(gx.ptr, sx.ptr, tw, bytes);
                CHECK_TRUE(std::memcmp(rx.ptr, gx.ptr, bytes) == 0, "ARM64 tier tower32_scale mismatch");

                std::memcpy(rx.ptr, sy.ptr, bytes);
                std::memcpy(gx.ptr, sy.ptr, bytes);
                ref_kt->r2b32->tower32_scale_xor(rx.ptr, sx.ptr, tw, bytes);
                tier.kt->r2b32->tower32_scale_xor(gx.ptr, sx.ptr, tw, bytes);
                CHECK_TRUE(std::memcmp(rx.ptr, gx.ptr, bytes) == 0, "ARM64 tier tower32_scale_xor mismatch");

                std::memcpy(rx.ptr, sx.ptr, bytes); std::memcpy(ry.ptr, sy.ptr, bytes);
                std::memcpy(gx.ptr, sx.ptr, bytes); std::memcpy(gy.ptr, sy.ptr, bytes);
                ref_kt->r2b32->tower32_r2_fwd(rx.ptr, ry.ptr, tw, bytes);
                tier.kt->r2b32->tower32_r2_fwd(gx.ptr, gy.ptr, tw, bytes);
                CHECK_TRUE(std::memcmp(rx.ptr, gx.ptr, bytes) == 0 &&
                           std::memcmp(ry.ptr, gy.ptr, bytes) == 0,
                           "ARM64 tier tower32_r2_fwd mismatch");

                ref_kt->r2b32->tower32_r2_inv(rx.ptr, ry.ptr, tw, bytes);
                tier.kt->r2b32->tower32_r2_inv(gx.ptr, gy.ptr, tw, bytes);
                CHECK_TRUE(std::memcmp(rx.ptr, gx.ptr, bytes) == 0 &&
                           std::memcmp(ry.ptr, gy.ptr, bytes) == 0,
                           "ARM64 tier tower32_r2_inv mismatch");
                ref_kt->r2b32->tower32_r2_inv_xor_acc(rx.ptr, ry.ptr, sx.ptr, sy.ptr, tw, bytes);
                tier.kt->r2b32->tower32_r2_inv_xor_acc(gx.ptr, gy.ptr, sx.ptr, sy.ptr, tw, bytes);
                CHECK_TRUE(std::memcmp(rx.ptr, gx.ptr, bytes) == 0 &&
                           std::memcmp(ry.ptr, gy.ptr, bytes) == 0,
                           "ARM64 tier tower32_r2_inv_xor_acc mismatch");
            }
        }

        // 2e. ShardEC eval_poly_gf8_256 & mem_xor_acc2
        for (uint32_t plen : {1u, 2u, 17u, 64u, 128u, 255u}) {
            uint8_t poly[255];
            rng.fill(poly, plen);
            uint64_t r_out[4]{}, g_out[4]{};
            ref_sec->eval_poly_gf8_256(poly, plen, r_out);
            tier.sec->eval_poly_gf8_256(poly, plen, g_out);
            CHECK_TRUE(std::memcmp(r_out, g_out, sizeof(r_out)) == 0,
                       "ARM64 tier eval_poly_gf8_256 mismatch");
        }
        for (size_t xlen : {size_t{1u}, size_t{15u}, size_t{64u}, size_t{131u}}) {
            AlignedBuf a(xlen), b(xlen), rd0(xlen), gd0(xlen);
            rng.fill(a.ptr, xlen); rng.fill(b.ptr, xlen);
            rng.fill(rd0.ptr, xlen);
            std::memcpy(gd0.ptr, rd0.ptr, xlen);
            ref_sec->mem_xor_acc2(rd0.ptr, a.ptr, b.ptr, xlen);
            tier.sec->mem_xor_acc2(gd0.ptr, a.ptr, b.ptr, xlen);
            CHECK_TRUE(std::memcmp(rd0.ptr, gd0.ptr, xlen) == 0,
                       "ARM64 tier mem_xor_acc2 mismatch");
        }

        // 2f. gf8_matmul_4out across 1..8 output rows (exercising gf8_matmul_8out_t<5..8>)
        for (size_t mlen : {size_t{1u}, size_t{17u}, size_t{32u}, size_t{64u}, size_t{149u}}) {
            for (uint32_t nd = 1u; nd <= 8u; ++nd) {
                for (bool r0_ones : {false, true}) {
                    for (bool c0_ones : {false, true}) {
                        constexpr uint32_t kNs = 7u;
                        std::vector<AlignedBuf> sbuf(kNs), d_ref(nd), d_got(nd);
                        const uint8_t* sptrs[kNs];
                        uint8_t* dr_ptrs[8];
                        uint8_t* dg_ptrs[8];
                        for (uint32_t j = 0u; j < kNs; ++j) {
                            sbuf[j] = AlignedBuf(mlen);
                            rng.fill(sbuf[j].ptr, mlen);
                            sptrs[j] = sbuf[j].ptr;
                        }
                        for (uint32_t r = 0u; r < nd; ++r) {
                            d_ref[r] = AlignedBuf(mlen);
                            d_got[r] = AlignedBuf(mlen);
                            dr_ptrs[r] = d_ref[r].ptr;
                            dg_ptrs[r] = d_got[r].ptr;
                        }
                        uint8_t mat[8u * kNs];
                        rng.fill(mat, sizeof(mat));
                        if (r0_ones) {
                            for (uint32_t j = 0u; j < kNs; ++j) mat[j] = 1u;
                        }
                        if (c0_ones) {
                            for (uint32_t r = 0u; r < nd; ++r) mat[r * kNs] = 1u;
                        }
                        ref_kt->gf8_matmul_4out(dr_ptrs, nd, sptrs, kNs, mat, r0_ones, c0_ones, 0u, mlen);
                        tier.kt->gf8_matmul_4out(dg_ptrs, nd, sptrs, kNs, mat, r0_ones, c0_ones, 0u, mlen);
                        for (uint32_t r = 0u; r < nd; ++r) {
                            CHECK_TRUE(std::memcmp(d_ref[r].ptr, d_got[r].ptr, mlen) == 0,
                                       "ARM64 tier gf8_matmul_4out 1..8-row mismatch");
                        }
                    }
                }
            }
        }

        // 2g. 1-pass tower_r4_fwd_planar / tower_r4_inv_planar / *_batch across all TwiddleKind mixes
        {
            const uint16_t tw16_samples[] = {0u, 1u, 0x005Au, 0x3B7Cu, 0x9F1Eu};
            const size_t bytes = 192u;
            for (uint16_t w02 : tw16_samples) {
                for (uint16_t w01 : {uint16_t{0u}, uint16_t{1u}, uint16_t{0x00A3u}, uint16_t{0x7C51u}}) {
                    const auto tw02 = cheetah_core::make_tower_twiddle(w02, cheetah_core::kDefaultTowerAlpha);
                    const auto tw01 = cheetah_core::make_tower_twiddle(w01, cheetah_core::kDefaultTowerAlpha);
                    const auto tw23 = cheetah_core::make_tower_twiddle(
                        static_cast<uint16_t>(w01 ^ 0x4E2Du), cheetah_core::kDefaultTowerAlpha);
                    AlignedBuf src(4u * 3u * bytes), r_buf(4u * 3u * bytes), g_buf(4u * 3u * bytes);
                    rng.fill(src.ptr, 4u * 3u * bytes);
                    std::memcpy(r_buf.ptr, src.ptr, 4u * 3u * bytes);
                    std::memcpy(g_buf.ptr, src.ptr, 4u * 3u * bytes);
                    ref_kt->tower_r4_fwd_planar_batch(r_buf.ptr, 3u, bytes, bytes, tw02, tw01, tw23);
                    tier.kt->tower_r4_fwd_planar_batch(g_buf.ptr, 3u, bytes, bytes, tw02, tw01, tw23);
                    CHECK_TRUE(std::memcmp(r_buf.ptr, g_buf.ptr, 4u * 3u * bytes) == 0,
                               "ARM64 tier tower_r4_fwd_planar_batch mismatch");
                    ref_kt->tower_r4_inv_planar_batch(r_buf.ptr, 3u, bytes, bytes, tw02, tw01, tw23);
                    tier.kt->tower_r4_inv_planar_batch(g_buf.ptr, 3u, bytes, bytes, tw02, tw01, tw23);
                    CHECK_TRUE(std::memcmp(r_buf.ptr, g_buf.ptr, 4u * 3u * bytes) == 0,
                               "ARM64 tier tower_r4_inv_planar_batch mismatch");
                    CHECK_TRUE(std::memcmp(r_buf.ptr, src.ptr, 4u * 3u * bytes) == 0,
                               "ARM64 tier tower_r4 planar roundtrip mismatch");
                }
            }
        }
    }
    // 2h. Forced public C API exact dispatch identity (cheetah_plan_isa == forced_isa) across
    //     NEON, NEON_SHA3, and SVE2, plus SVE2 128-bit & wider vector-length exercise when supported!
    auto run_arm_public_roundtrip = [&](CheetahCpuIsa forced_isa) {
        for (const auto& sh : {std::pair<uint32_t, uint32_t>{10u, 6u},
                               std::pair<uint32_t, uint32_t>{260u, 16u},
                               std::pair<uint32_t, uint32_t>{65537u, 4u}}) {
            const size_t S = 192u;
            CheetahOptions opts = cheetah_options_default();
            opts.cpu_isa = forced_isa;
            opts.num_threads = 1u;
            PlanGuard pg;
            CHECK_TRUE(cheetah_test_v2::plan_create_s(sh.first, sh.second, S, &opts, &pg.plan) == CHEETAH_SUCCESS &&
                           pg.plan != nullptr,
                       "ARM64 forced-ISA plan_create failed");
            CheetahPlan* plan = pg.plan;
            CHECK_TRUE(cheetah_plan_isa(plan) == forced_isa, "ARM64 cheetah_plan_isa exact dispatch mismatch");
            const uint32_t N = sh.first + sh.second;
            AlignedBuf slab(static_cast<size_t>(N) * S), truth(static_cast<size_t>(N) * S);
            rng.fill(slab.ptr, static_cast<size_t>(sh.first) * S);
            std::vector<const void*> dp(sh.first), vp(sh.second);
            std::vector<void*> pp(sh.second), all_rw(N);
            for (uint32_t i = 0u; i < sh.first; ++i) {
                dp[i] = slab.ptr + static_cast<size_t>(i) * S;
                all_rw[i] = slab.ptr + static_cast<size_t>(i) * S;
            }
            for (uint32_t r = 0u; r < sh.second; ++r) {
                pp[r] = slab.ptr + static_cast<size_t>(sh.first + r) * S;
                vp[r] = pp[r];
                all_rw[sh.first + r] = pp[r];
            }
            const size_t ews = cheetah_test_v2::plan_ws_bytes(plan, S);
            AlignedBuf ws(std::max<size_t>(64u, ews));
            CHECK_TRUE(cheetah_plan_encode(plan, S, dp.data(), pp.data(), ws.ptr, ews) == CHEETAH_SUCCESS,
                       "ARM64 forced-ISA encode failed");
            std::memcpy(truth.ptr, slab.ptr, static_cast<size_t>(N) * S);

            const size_t vws = cheetah_test_v2::plan_ver_ws_bytes(plan, S);
            AlignedBuf vw_buf(std::max<size_t>(64u, vws));
            uint8_t valid = 0u;
            CHECK_TRUE(cheetah_plan_verify(plan, S, dp.data(), vp.data(), &valid,
                                           (vws > 0u) ? vw_buf.ptr : nullptr, vws) == CHEETAH_SUCCESS &&
                           valid == 1u,
                       "ARM64 forced-ISA verify failed");

            std::vector<uint8_t> emask(N, 0u);
            emask[0] = 1u;
            emask[sh.first - 1u] = 1u;
            std::memset(slab.ptr, 0xCC, S);
            std::memset(slab.ptr + static_cast<size_t>(sh.first - 1u) * S, 0xCC, S);
            CHECK_TRUE(cheetah_plan_recover(plan, S, all_rw.data(), emask.data(),
                                            CHEETAH_RECOVER_DATA_ONLY, ws.ptr, ews) == CHEETAH_SUCCESS,
                       "ARM64 forced-ISA recover failed");
            CHECK_TRUE(std::memcmp(slab.ptr, truth.ptr, static_cast<size_t>(N) * S) == 0,
                       "ARM64 forced-ISA recover mismatch");
        }
    };

    for (CheetahCpuIsa arm_isa : {CHEETAH_ISA_NEON, CHEETAH_ISA_NEON_SHA3, CHEETAH_ISA_SVE2}) {
        if (cheetah_internal::isa_is_available(arm_isa)) {
            run_arm_public_roundtrip(arm_isa);
        }
    }

# if defined(__linux__) && defined(CHEETAH_HAS_ARM64_SVE2)
    if (cheetah_internal::arm64_has_sve2()) {
        const int orig_vl_rc = prctl(PR_SVE_GET_VL);
        if (orig_vl_rc > 0) {
            const unsigned int orig_vl = static_cast<unsigned int>(orig_vl_rc & PR_SVE_VL_LEN_MASK);
            struct SveVlGuard {
                unsigned int saved;
                ~SveVlGuard() { (void)prctl(PR_SVE_SET_VL, saved); }
            } vl_guard{orig_vl};

            for (unsigned int req_vl : {16u, 32u, 64u}) {
                const int set_rc = prctl(PR_SVE_SET_VL, req_vl);
                if (set_rc > 0 && static_cast<unsigned int>(set_rc & PR_SVE_VL_LEN_MASK) == req_vl) {
                    run_arm_public_roundtrip(CHEETAH_ISA_SVE2);
                }
            }
        }
    }
# endif

    std::printf("  [PASS] ARM64 multi-tier parity verified across %zu compiled+live tier(s):", tiers.size());
    for (const auto& t : tiers) std::printf(" %s", t.label);
    std::printf("\n");
#endif
    std::printf("[PASS] test_arm64_multi_tier_and_direct_lch_fastpaths\n");
}

}  // namespace

int main(int argc, char** argv) {
    bool bench_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            bench_mode = true;
        } else {
            std::fprintf(stderr, "Usage: %s [--bench]\nUnknown argument: %s\n", argv[0], argv[i]);
            return 2;
        }
    }

    const auto isas = enumerate_live_portable_isas();
    if (g_failures != 0 || isas.empty()) {
        std::fprintf(stderr, "FAIL: portable ISA enumeration failed (%d failure(s))\n", g_failures);
        return 1;
    }
    std::printf("test_portable: testing %zu live portable ISAs:", isas.size());
    for (const auto& e : isas) std::printf(" %s", e.kt->isa_name);
    std::printf("\n");

    test_gf256_0x11d_exhaustive_65536_cross_isa(isas);
    test_odd_tail_kernels_cross_isa(isas);
    test_deinterleave_and_gf16_matmul(isas);
    test_fwht_mod65535(isas);
    test_r2b32_barycentric(isas);
    test_r2b32_toom7_many(isas);
    test_shard_ec_tables(isas);
    test_all_portable_codecs(isas);
    test_public_c_api_cross_isa(isas);
    test_wave1_legacy_clamp_and_portable_ds(isas);
    test_cycle1_c3d_and_shear(isas);
    test_cycle2_xor_sub16_and_mt_egress(isas);
    test_arm64_multi_tier_and_direct_lch_fastpaths(isas);
    {
        // Astra Round-2 P2 regression: CHEETAH_ENGINE_DIRECT GF(2^16) (K=255, R=2, S=68) with +1 byte
        // unaligned data & parity pointers across every available ISA (including plain CHEETAH_ISA_AVX512).
        constexpr uint32_t kK = 255u;
        constexpr uint32_t kR = 2u;
        constexpr size_t kS = 68u;
        constexpr size_t kPitch = 128u;
        std::vector<uint8_t> data_arena(static_cast<size_t>(kK) * kPitch + 64u, 0u);
        uintptr_t base_addr = (reinterpret_cast<uintptr_t>(data_arena.data()) + 63u) & ~uintptr_t{63u};
        uint8_t* aligned_base = reinterpret_cast<uint8_t*>(base_addr);
        std::vector<const void*> data_unaligned(kK);
        std::vector<const void*> data_aligned(kK);
        std::vector<uint8_t> aligned_copy(static_cast<size_t>(kK) * kPitch + 64u, 0u);
        uint8_t* aligned_copy_base =
            reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(aligned_copy.data()) + 63u) & ~uintptr_t{63u});
        for (uint32_t i = 0u; i < kK; ++i) {
            uint8_t* up = aligned_base + static_cast<size_t>(i) * kPitch + 1u;
            uint8_t* ap = aligned_copy_base + static_cast<size_t>(i) * kPitch;
            for (size_t b = 0u; b < kS; ++b) {
                const uint8_t v = static_cast<uint8_t>((i * 131u + b * 17u + 0x5Au) & 0xFFu);
                up[b] = v;
                ap[b] = v;
            }
            data_unaligned[i] = up;
            data_aligned[i] = ap;
        }
        std::vector<uint8_t> ref_par_buf(static_cast<size_t>(kR) * kPitch + 64u, 0u);
        uint8_t* ref_par_base =
            reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(ref_par_buf.data()) + 63u) & ~uintptr_t{63u});
        void* ref_par[kR] = {ref_par_base, ref_par_base + kPitch};
        CheetahOptions ref_opts = cheetah_options_default();
        ref_opts.engine = CHEETAH_ENGINE_DIRECT;
        ref_opts.cpu_isa = CHEETAH_ISA_SCALAR;
        CheetahPlan* ref_plan = nullptr;
        if (cheetah_plan_create(kK, kR, &ref_opts, &ref_plan) != CHEETAH_SUCCESS || !ref_plan) {
            std::fprintf(stderr, "FAIL: ref_plan create failed in unaligned GF16 Direct test\n");
            ++g_failures;
        } else {
            size_t ws_bytes = 0u;
            (void)cheetah_plan_scratch_bytes(ref_plan, kS, CHEETAH_OP_ALL, 1u, &ws_bytes);
            std::vector<uint8_t> ws(ws_bytes + 64u, 0u);
            uint8_t* ws_aligned =
                reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(ws.data()) + 63u) & ~uintptr_t{63u});
            if (cheetah_plan_encode(ref_plan, kS, data_aligned.data(), ref_par,
                                    ws_bytes ? ws_aligned : nullptr, ws_bytes) !=
                CHEETAH_SUCCESS) {
                std::fprintf(stderr, "FAIL: ref_plan encode failed in unaligned GF16 Direct test\n");
                ++g_failures;
            }
            const CheetahCpuIsa kProbeIsas[] = {
                CHEETAH_ISA_SCALAR,
                CHEETAH_ISA_SSSE3,
                CHEETAH_ISA_AVX2,
                CHEETAH_ISA_AVX2_GFNI,
                CHEETAH_ISA_AVX512,
                CHEETAH_ISA_AVX512_GFNI,
                CHEETAH_ISA_NEON,
                CHEETAH_ISA_NEON_SHA3,
                CHEETAH_ISA_SVE2,
                CHEETAH_ISA_WASM_SIMD128,
            };
            for (CheetahCpuIsa probe_isa : kProbeIsas) {
                CheetahOptions o = cheetah_options_default();
                o.engine = CHEETAH_ENGINE_DIRECT;
                o.cpu_isa = probe_isa;
                CheetahPlan* pl = nullptr;
                const CheetahResult prc = cheetah_plan_create(kK, kR, &o, &pl);
                if (prc == CHEETAH_PLATFORM_UNSUPPORTED) continue;
                if (prc != CHEETAH_SUCCESS || !pl) {
                    std::fprintf(stderr, "FAIL: unaligned GF16 Direct plan create failed on ISA %d (rc=%d)\n",
                                 static_cast<int>(probe_isa), static_cast<int>(prc));
                    ++g_failures;
                    continue;
                }
                size_t p_ws_bytes = 0u;
                (void)cheetah_plan_scratch_bytes(pl, kS, CHEETAH_OP_ALL, 1u, &p_ws_bytes);
                std::vector<uint8_t> p_ws(p_ws_bytes + 64u, 0u);
                uint8_t* p_ws_aligned =
                    reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(p_ws.data()) + 63u) & ~uintptr_t{63u});
                std::vector<uint8_t> par_arena(static_cast<size_t>(kR) * kPitch + 64u, 0xCCu);
                uint8_t* par_base =
                    reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(par_arena.data()) + 63u) & ~uintptr_t{63u});
                void* par_unaligned[kR] = {par_base + 1u, par_base + kPitch + 1u};
                const void* cpar_unaligned[kR] = {par_unaligned[0], par_unaligned[1]};
                if (cheetah_plan_encode(pl, kS, data_unaligned.data(), par_unaligned,
                                        p_ws_bytes ? p_ws_aligned : nullptr, p_ws_bytes) !=
                        CHEETAH_SUCCESS ||
                    std::memcmp(par_unaligned[0], ref_par[0], kS) != 0 ||
                    std::memcmp(par_unaligned[1], ref_par[1], kS) != 0) {
                    std::fprintf(stderr, "FAIL: unaligned +1 GF16 Direct encode mismatch on ISA %d\n",
                                 static_cast<int>(probe_isa));
                    ++g_failures;
                }
                uint8_t valid = 0u;
                if (cheetah_plan_verify(pl, kS, data_unaligned.data(), cpar_unaligned, &valid,
                                        p_ws_bytes ? p_ws_aligned : nullptr, p_ws_bytes) != CHEETAH_SUCCESS ||
                    valid != 1u) {
                    std::fprintf(stderr, "FAIL: unaligned +1 GF16 Direct verify failed on ISA %d\n",
                                 static_cast<int>(probe_isa));
                    ++g_failures;
                }
                cheetah_plan_destroy(pl);
            }
            cheetah_plan_destroy(ref_plan);
        }
    }

#if defined(CHEETAH_HAS_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    {
        struct ArmFallbackTier {
            const char* label;
            const cheetah_core::portable::PortableKernelTable* kt;
            const cheetah_core::shard_ec::ShardECKernelTable* sec;
        };
        std::vector<ArmFallbackTier> fallback_tiers;
        const auto* active_arm_kt = &cheetah_core::portable::get_portable_kernels_neon();
        if (&cheetah_core::portable::get_portable_kernels_neon_armv80() != active_arm_kt) {
            fallback_tiers.push_back({
                "neon_armv80",
                &cheetah_core::portable::get_portable_kernels_neon_armv80(),
                &cheetah_core::shard_ec::get_shard_ec_kernels_neon_armv80(),
            });
        }
# if defined(CHEETAH_HAS_ARM64_SHA3) || defined(CHEETAH_HAS_NEON_SHA3)
        if (cheetah_internal::arm64_has_sha3() &&
            &cheetah_core::portable::get_portable_kernels_neon_sha3() != active_arm_kt) {
            fallback_tiers.push_back({
                "neon_sha3",
                &cheetah_core::portable::get_portable_kernels_neon_sha3(),
                &cheetah_core::shard_ec::get_shard_ec_kernels_neon_sha3(),
            });
        }
# endif
        for (const auto& ft : fallback_tiers) {
            std::printf("test_portable: verifying full differential suites on fallback ARM64 tier '%s'\n",
                        ft.label);
            std::vector<IsaEntry> fb_isas = {
                isas[0],
                IsaEntry{CHEETAH_ISA_NEON, ft.kt, ft.sec},
            };
            test_odd_tail_kernels_cross_isa(fb_isas);
            test_deinterleave_and_gf16_matmul(fb_isas);
            test_r2b32_toom7_many(fb_isas);
            test_shard_ec_tables(fb_isas);
        }
    }
#endif

    if (g_failures != 0) {
        std::fprintf(stderr, "test_portable: %d failure(s)\n", g_failures);
        return 1;
    }

    if (bench_mode) {
        run_bench_ab(isas);
        if (g_failures != 0) {
            std::fprintf(stderr, "test_portable: %d failure(s) during --bench\n", g_failures);
            return 1;
        }
    }

    std::printf("test_portable: ALL PASSED\n");
    return 0;
}
