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
            return &cheetah_core::shard_ec::get_shard_ec_kernels_neon();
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

    // Verify formal_deriv_cantor_range == formal_deriv_cantor_row for n in {1, 2, 4, 8}
    // (specifically catching n == 1 zeroing row 0!)
    for (uint32_t dn : {1u, 2u, 4u, 8u}) {
        constexpr size_t stride = 192u;
        AlignedBuf init_slab(static_cast<size_t>(dn) * stride);
        rng.fill(init_slab.ptr, init_slab.size);
        AlignedBuf ref_row_slab(init_slab.size);
        std::memcpy(ref_row_slab.ptr, init_slab.ptr, init_slab.size);
        for (uint32_t r = 0u; r < dn; ++r) {
            ref32->formal_deriv_cantor_row(ref_row_slab.ptr, r, dn, stride);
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
    CHECK_TRUE(cheetah_init() == CHEETAH_SUCCESS, "cheetah_init");
    Rng64 rng(0xDEADBEEF12345678ULL);

    struct PubCase { uint32_t K; uint32_t R; size_t S; CheetahEngine eng; bool test_correct; };
    const PubCase cases[] = {
        {16u,    4u,  320u,  CHEETAH_ENGINE_DIRECT,    true},
        {24u,    8u,  1024u, CHEETAH_ENGINE_GF256_LCH, true},
        {20u,    6u,  512u,  CHEETAH_ENGINE_TOWER_LCH, true},
        {16u,    4u,  192u,  CHEETAH_ENGINE_AUTO,      true},
        // True N > 256 Direct16 & TowerLCH16 via public C API
        {250u,   8u,  512u,  CHEETAH_ENGINE_DIRECT,    true},
        {250u,   8u,  512u,  CHEETAH_ENGINE_TOWER_LCH, true},
        // True N > 65536 PhiLCH32 with 64B quarter-lane tail via public C API
        {65500u, 64u, 192u,  CHEETAH_ENGINE_TOWER_LCH, false},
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
        CHECK_TRUE(cheetah_plan_create(pc.K, pc.R, pc.S, &auto_opts, &auto_guard.plan) == CHEETAH_SUCCESS,
                   "auto plan");
        AlignedBuf ref_rec_slab(static_cast<size_t>(pc.R) * pc.S);
        std::vector<void*> ref_rptrs(pc.R);
        std::vector<const void*> ref_rcptrs(pc.R);
        for (uint32_t r = 0u; r < pc.R; ++r) {
            ref_rptrs[r] = ref_rec_slab.ptr + static_cast<size_t>(r) * pc.S;
            ref_rcptrs[r] = ref_rptrs[r];
        }
        AlignedBuf auto_ws(cheetah_plan_workspace_bytes(auto_guard.plan, pc.S));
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
            const CheetahResult cr = cheetah_plan_create(pc.K, pc.R, pc.S, &opts, &guard.plan);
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
            AlignedBuf ws(cheetah_plan_workspace_bytes(guard.plan, pc.S));
            CHECK_TRUE(cheetah_plan_encode(guard.plan, pc.S, optrs.data(), rptrs.data(),
                                           ws.ptr, ws.size) == CHEETAH_SUCCESS, "portable C API encode");
            CHECK_TRUE(std::memcmp(ref_rec_slab.ptr, rec_slab.ptr, ref_rec_slab.size) == 0,
                       "C API encode wire parity vs AUTO");

            // 2. Verify (positive + negative 1-byte flip)
            AlignedBuf vws(cheetah_plan_verify_workspace_bytes(guard.plan, pc.S));
            CHECK_TRUE(cheetah_plan_verify(guard.plan, pc.S, optrs.data(), rcptrs.data(),
                                           vws.ptr, vws.size) == CHEETAH_SUCCESS, "C API verify positive");
            rec_slab.ptr[rec_slab.size - 1u] ^= 0x5Au;
            CHECK_TRUE(cheetah_plan_verify(guard.plan, pc.S, optrs.data(), rcptrs.data(),
                                           vws.ptr, vws.size) == CHEETAH_DATA_CORRUPTED,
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
                CHECK_TRUE(cheetah_plan_decode(guard.plan, pc.S, d_orig.data(), rcptrs.data(),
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
                AlignedBuf cws(cheetah_plan_correct_workspace_bytes(guard.plan, pc.S));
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
                    rep.struct_size = sizeof(rep);
                    rep.error_indices = err_idx;
                    rep.max_locations = 4u;
                    CHECK_TRUE(cheetah_plan_correct(guard.plan, pc.S, mo_ptrs.data(), mr_ptrs.data(),
                                                    nullptr, nullptr, CHEETAH_CORRECT_ALL, &rep,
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

    // 1. has_legacy_schedule +0 B all-S' clamp (incl. S' = 4,608 B counterexample!)
    struct ClampCase {
        CodecFamily family;
        uint32_t sym_bits;
        uint32_t K;
        uint32_t M;
        uint32_t leg_nt;
        uint32_t leg_chunk;
        uint32_t new_nt;
        uint32_t new_chunk;
    };
    const ClampCase clamp_cases[] = {
        {CodecFamily::Regime1_LCH_GF256, 8u, 64u, 16u, 2u, 2048u, 1u, 8192u},
        {CodecFamily::Regime1_LCH_GF256, 8u, 64u, 16u, 2u, 4096u, 8u, 4096u},
        {CodecFamily::Regime1_LCH_GF256, 8u, 200u, 50u, 2u, 2048u, 1u, 8192u},
        {CodecFamily::Regime2B_TowerLCH, 16u, 256u, 32u, 2u, 2048u, 1u, 8192u},
    };
    const size_t clamp_sizes[] = {64u, 1408u, 4096u, 4608u, 65536u};

    for (const auto& cc : clamp_cases) {
        ScheduleConfig leg_sc{};
        leg_sc.N = cc.K + cc.M;
        leg_sc.K = cc.K;
        leg_sc.M = cc.M;
        leg_sc.family = cc.family;
        leg_sc.symbol_bits = cc.sym_bits;
        leg_sc.num_threads = cc.leg_nt;
        leg_sc.chunk_bytes = cc.leg_chunk;
        leg_sc.use_planar_layout = true;

        ScheduleConfig new_sc = leg_sc;
        new_sc.num_threads = cc.new_nt;
        new_sc.chunk_bytes = cc.new_chunk;
        new_sc.has_legacy_schedule = true;
        new_sc.legacy_num_threads = cc.leg_nt;
        new_sc.legacy_chunk_bytes = cc.leg_chunk;

        auto leg_c = make_portable_codec(leg_sc, isas.back().isa);
        auto new_c = make_portable_codec(new_sc, isas.back().isa);

        for (size_t S : clamp_sizes) {
            const size_t leg_ws = leg_c->workspace_bytes(S);
            const size_t new_ws = new_c->workspace_bytes(S);
            CHECK_TRUE(new_ws <= leg_ws, "legacy clamp workspace_bytes grew above legacy_ws");
            CHECK_TRUE(new_c->verify_workspace_bytes(S) <= leg_c->verify_workspace_bytes(S),
                       "legacy clamp verify_workspace_bytes grew above legacy_ws");

            if (S <= 4608u) {
                const uint32_t N = cc.K + cc.M;
                std::vector<AlignedBuf> shards(N), orig(N);
                std::vector<const uint8_t*> dptrs(cc.K);
                std::vector<uint8_t*> pptrs(cc.M), all_ptrs(N);
                std::vector<const void*> vd(cc.K), vr(cc.M);
                for (uint32_t i = 0u; i < N; ++i) {
                    shards[i] = AlignedBuf(S);
                    orig[i] = AlignedBuf(S);
                    if (i < cc.K) {
                        rng.fill(shards[i].ptr, S);
                        std::memcpy(orig[i].ptr, shards[i].ptr, S);
                        dptrs[i] = shards[i].ptr;
                        vd[i] = shards[i].ptr;
                    } else {
                        pptrs[i - cc.K] = shards[i].ptr;
                        vr[i - cc.K] = shards[i].ptr;
                    }
                    all_ptrs[i] = shards[i].ptr;
                }
                CodecWorkspace ws;
                ws.ensure(new_ws, false, false);
                CHECK_TRUE(new_c->encode(dptrs.data(), pptrs.data(), S, ws, pool.get()) == CodecStatus::Ok,
                           "legacy clamped encode failed");
                for (uint32_t r = 0u; r < cc.M; ++r) {
                    std::memcpy(orig[cc.K + r].ptr, shards[cc.K + r].ptr, S);
                }
                CodecWorkspace vws;
                vws.ensure(new_c->verify_workspace_bytes(S), false, false);
                bool match = false;
                CHECK_TRUE(new_c->verify_fused(vd.data(), vr.data(), S, vws, match, pool.get()) ==
                               CodecStatus::Ok && match,
                           "legacy clamped verify_fused clean failed");
                shards[cc.K].ptr[S - 1u] ^= 0x01u;
                match = true;
                CHECK_TRUE(new_c->verify_fused(vd.data(), vr.data(), S, vws, match, pool.get()) ==
                               CodecStatus::Ok && !match,
                           "legacy clamped verify_fused corrupt missed");
                shards[cc.K].ptr[S - 1u] ^= 0x01u;

                std::vector<uint8_t> mask(N, 0u);
                for (uint32_t i = 0u; i < std::min<uint32_t>(cc.M, 8u); ++i) {
                    const uint32_t idx = (i * 7u) % cc.K;
                    mask[idx] = 1u;
                    std::memset(shards[idx].ptr, 0xAB, S);
                }
                CHECK_TRUE(new_c->decode(all_ptrs.data(), mask.data(), S, ws, pool.get(),
                                         DecodeMode::RecoverAllErased) == CodecStatus::Ok,
                           "legacy clamped decode failed");
                for (uint32_t i = 0u; i < N; ++i) {
                    CHECK_TRUE(std::memcmp(shards[i].ptr, orig[i].ptr, S) == 0,
                               "legacy clamped decode mismatch");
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
    std::printf("  [PASS] Wave-1 has_legacy_schedule (+0 B all-S') & PortableTowerLCH q<=128 DS (%zu ISAs)\n",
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

    test_deinterleave_and_gf16_matmul(isas);
    test_fwht_mod65535(isas);
    test_r2b32_barycentric(isas);
    test_r2b32_toom7_many(isas);
    test_shard_ec_tables(isas);
    test_all_portable_codecs(isas);
    test_public_c_api_cross_isa(isas);
    test_wave1_legacy_clamp_and_portable_ds(isas);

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
