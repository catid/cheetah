// Baseline-ISA Shard-Level Verification & Errors-and-Erasures Orchestrator (v1.1+)
//   - Implements docs/shard_ec_design.md (V2.3) with 0 hot-path heap allocations,
//     0 non-baseline SIMD instructions, 0 mutable global state, and 100% 5-ISA parity.

#include "shard_ec/shard_ec.hpp"
#include "core/cpu_caps.hpp"
#include "core/parity_update.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"
#include "core/shard_layout.hpp"
#include "portable/portable_kernels.hpp"
#include "regime0/regime0_kernels_gfni.hpp"
#include "shard_ec/shard_ec_kernels.hpp"

namespace cheetah_core::shard_ec {

// ============================================================================
// Runtime ISA Kernel Table Dispatch (Defined ONLY in this Baseline-ISA TU)
// ============================================================================

const ShardECKernelTable& get_shard_ec_kernels(uint32_t isa_tier) noexcept {
    switch (static_cast<CheetahCpuIsa>(isa_tier)) {
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
# if defined(CHEETAH_HAS_AVX512_GFNI)
        case CHEETAH_ISA_AVX512_GFNI:
            return get_shard_ec_kernels_avx512_gfni();
# endif
        case CHEETAH_ISA_AVX2_GFNI:
            return get_shard_ec_kernels_gfni();
        case CHEETAH_ISA_AVX512:
# if defined(CHEETAH_HAS_AVX512_PORTABLE)
            return get_shard_ec_kernels_avx512();
# else
            return get_shard_ec_kernels_avx2();
# endif
        case CHEETAH_ISA_AVX2:
            return get_shard_ec_kernels_avx2();
        case CHEETAH_ISA_SSSE3:
            return get_shard_ec_kernels_ssse3();
#endif
#if (defined(CHEETAH_HAS_NEON) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64))
        case CHEETAH_ISA_NEON:
# if (defined(CHEETAH_HAS_ARM64_PMULL) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(_M_ARM64))
            if (cheetah_internal::arm64_has_pmull()) {
                return get_shard_ec_kernels_neon_pmull();
            }
# endif
            return get_shard_ec_kernels_neon_armv80();
# if (defined(CHEETAH_HAS_ARM64_SHA3) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(_M_ARM64))
        case CHEETAH_ISA_NEON_SHA3:
            return cheetah_internal::arm64_has_sha3()
                       ? get_shard_ec_kernels_neon_sha3()
                       : get_shard_ec_kernels_neon_armv80();
# endif
# if defined(CHEETAH_HAS_ARM64_SVE2) && defined(__aarch64__)
        case CHEETAH_ISA_SVE2:
            return cheetah_internal::arm64_has_sve2()
                       ? get_shard_ec_kernels_sve2()
                       : get_shard_ec_kernels_neon_armv80();
# endif
#endif
#if defined(__wasm__) && (defined(CHEETAH_HAS_WASM_SIMD128) || defined(__wasm_simd128__))
        case CHEETAH_ISA_WASM_SIMD128:
            return get_shard_ec_kernels_wasm_simd128();
#endif
        case CHEETAH_ISA_SCALAR:
        default:
            return get_shard_ec_kernels_scalar();
    }
}

namespace {

// ============================================================================
// Section 1: Constants, Compile-Time Field Tables, FastField & Parallel Helpers
// ============================================================================

constexpr uint32_t kPathAMaxTargets = 16u;
constexpr size_t   kDefaultCapSynBytes = size_t{64u} * 1024u * 1024u;
constexpr size_t   kMode1SliceMinBytes = size_t{4096u};
constexpr uint64_t kProjSalt = 0x5EED1234ULL;
constexpr uint64_t kDirectFmaCap = uint64_t{2000000u};
constexpr uint32_t kPrefixBmLen = 1024u;
constexpr uint32_t kHgcdLeafDeg = 64u;
constexpr uint32_t kMaxHgcdFrames = 20u;  // ceil(log2(2^24 / 64)) + 1 = 19; 20 gives +1 margin.

using cheetah_core::kCantor8;

inline bool is_aligned64(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & uintptr_t{63u}) == 0u;
}

inline constexpr uint64_t sat_mul_u64(uint64_t a, uint64_t b) noexcept {
    return (a != 0ull && b > std::numeric_limits<uint64_t>::max() / a)
               ? std::numeric_limits<uint64_t>::max()
               : (a * b);
}

// Footprint-aware, CCD-respecting worker thread cap for Shard-EC operations (XFER-11).
// Keeps modest L2 / single-CCD-L3 footprints serial or confined to CCD 0 (`ccd0_team_size`),
// eliminating multi-CCD barrier convoying and Infinity Fabric L3 ping-pong (such as the
// archived 10+4 @ 64 KiB 64T cliff) while preserving full multi-CCD scaling on large stripes.
inline uint32_t shard_ec_thread_cap(
    uint64_t work_bytes,
    PinnedThreadPool* pool,
    uint64_t min_parallel_bytes = uint64_t{65536u},
    uint64_t bytes_per_thread = uint64_t{16384u},
    uint64_t two_ccd_bytes = uint64_t{2u} * 1024u * 1024u,
    uint64_t four_ccd_bytes = uint64_t{4u} * 1024u * 1024u,
    uint64_t eight_ccd_bytes = uint64_t{8u} * 1024u * 1024u) noexcept {
    if (pool == nullptr || pool->num_threads() <= 1u || work_bytes < min_parallel_bytes) {
        return 1u;
    }
    const uint32_t pool_t = pool->num_threads();
    const uint32_t active_ccds = std::max<uint32_t>(1u, pool->num_active_ccds());
    const uint32_t ccd0_raw = pool->ccd0_team_size();
    // Derive single-CCD team cleanly even under taskset/cgroup pinning where ccd0_team_size()
    // may report 1 despite all `pool_t` threads residing on a single non-0 CCD!
    const uint32_t per_ccd =
        (active_ccds == 1u)
            ? pool_t
            : ((ccd0_raw > 1u)
                   ? ccd0_raw
                   : static_cast<uint32_t>(std::max<uint64_t>(
                         uint64_t{1u},
                         (static_cast<uint64_t>(pool_t) + static_cast<uint64_t>(active_ccds) -
                          uint64_t{1u}) /
                             static_cast<uint64_t>(active_ccds))));
    uint64_t ccd_cap = static_cast<uint64_t>(pool_t);
    if (work_bytes < two_ccd_bytes) {
        ccd_cap = static_cast<uint64_t>(per_ccd);
    } else if (work_bytes < four_ccd_bytes) {
        ccd_cap = std::max<uint64_t>(sat_mul_u64(uint64_t{2u}, static_cast<uint64_t>(per_ccd)),
                                     uint64_t{16u});
    } else if (work_bytes < eight_ccd_bytes) {
        ccd_cap = std::max<uint64_t>(sat_mul_u64(uint64_t{4u}, static_cast<uint64_t>(per_ccd)),
                                     uint64_t{32u});
    }
    const uint64_t work_cap =
        (bytes_per_thread > 0ull) ? std::max<uint64_t>(uint64_t{1u}, work_bytes / bytes_per_thread)
                                  : static_cast<uint64_t>(pool_t);
    return static_cast<uint32_t>(
        std::min<uint64_t>(static_cast<uint64_t>(pool_t), std::min<uint64_t>(ccd_cap, work_cap)));
}

inline void parallel_memset_slab(uint8_t* dst, size_t total_bytes, PinnedThreadPool* pool) noexcept {
    if (total_bytes == 0u) return;
    const uint32_t nt = shard_ec_thread_cap(static_cast<uint64_t>(total_bytes), pool);
    if (nt > 1u) {
        const size_t n64 = total_bytes >> 6u;
        (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
            const size_t lo = mul_div_size_safe(n64, tid, nthr) << 6u;
            const size_t hi = (tid + 1u == nthr)
                                  ? total_bytes
                                  : (mul_div_size_safe(n64, tid + 1u, nthr) << 6u);
            if (hi > lo) std::memset(dst + lo, 0, hi - lo);
        });
        return;
    }
    std::memset(dst, 0, total_bytes);
}

inline void parallel_memcpy_slab(uint8_t* dst,
                                 const uint8_t* src,
                                 size_t total_bytes,
                                 PinnedThreadPool* pool) noexcept {
    if (total_bytes == 0u || dst == src) return;
    const uint32_t nt = shard_ec_thread_cap(static_cast<uint64_t>(total_bytes), pool);
    if (nt > 1u) {
        const size_t n64 = total_bytes >> 6u;
        (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
            const size_t lo = mul_div_size_safe(n64, tid, nthr) << 6u;
            const size_t hi = (tid + 1u == nthr)
                                  ? total_bytes
                                  : (mul_div_size_safe(n64, tid + 1u, nthr) << 6u);
            if (hi > lo) std::memcpy(dst + lo, src + lo, hi - lo);
        });
        return;
    }
    std::memcpy(dst, src, total_bytes);
}

template <typename Fn>
inline void parallel_for_u32(uint32_t count,
                             uint32_t min_per_thread,
                             size_t bytes_per_item,
                             PinnedThreadPool* pool,
                             Fn&& fn) noexcept {
    if (count == 0u) return;
    const uint32_t mpt = std::max<uint32_t>(1u, min_per_thread);
    const uint64_t total_work =
        sat_mul_u64(static_cast<uint64_t>(count), static_cast<uint64_t>(bytes_per_item));
    if (pool != nullptr && pool->num_threads() > 1u && count >= 2u * mpt) {
        const uint32_t cap = shard_ec_thread_cap(
            total_work, pool, uint64_t{262144u}, uint64_t{65536u},
            uint64_t{2u} * 1024u * 1024u, uint64_t{4u} * 1024u * 1024u, uint64_t{8u} * 1024u * 1024u);
        const uint32_t nt = std::min<uint32_t>(cap, count / mpt);
        if (nt > 1u) {
            (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                const uint32_t lo = static_cast<uint32_t>((static_cast<uint64_t>(count) * tid) / nthr);
                const uint32_t hi = static_cast<uint32_t>((static_cast<uint64_t>(count) * (tid + 1u)) / nthr);
                if (hi > lo) fn(lo, hi);
            });
            return;
        }
    }
    fn(0u, count);
}

inline constexpr uint32_t next_pow2_u32(uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    return uint32_t{1u} << (32u - static_cast<uint32_t>(std::countl_zero(v - 1u)));
}

inline constexpr uint32_t log2_pow2_u32(uint32_t v) noexcept {
    return (v <= 1u) ? 0u : static_cast<uint32_t>(std::countr_zero(v));
}

inline constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Compile-time immutable Cantor-8 forward/inverse LUTs & Artin-Schreier GF(2^8) solver LUT.
struct CompileTimeGF8Tables {
    std::array<uint8_t, 256> cb8_fwd{};
    std::array<uint8_t, 256> cb8_inv{};
    std::array<uint8_t, 256> as_solve8{};  // For Tr(tau)==0, t^2 ^ t == tau.
    std::array<uint8_t, 256> exp_g3{};     // kGF256Generator^j (matches Regime0DirectGF256 RAID-6).
    std::array<uint8_t, 256> log_g3{};     // log_{kGF256Generator}(x) for x != 0.
    std::array<uint8_t, 256> sqrt8{};      // sqrt8[x^2] == x in GF(2^8).
    std::array<uint8_t, 256> cbrt8{};      // For nonzero cubes u, cbrt8[u]^3 == u; 0 otherwise.

    constexpr CompileTimeGF8Tables() noexcept {
        for (uint32_t idx = 0u; idx < 256u; ++idx) {
            uint8_t v = 0u;
            for (uint32_t b = 0u; b < 8u; ++b) {
                if ((idx >> b) & 1u) v ^= kCantor8[b];
            }
            cb8_fwd[idx] = v;
            cb8_inv[v] = static_cast<uint8_t>(idx);
        }
        for (uint32_t t = 0u; t < 256u; ++t) {
            const uint8_t tt = static_cast<uint8_t>(t);
            const uint8_t sq = gf256_square(tt);
            sqrt8[sq] = tt;
            const uint8_t cb = gf256_mul(sq, tt);
            if (cb != 0u && cbrt8[cb] == 0u) {
                cbrt8[cb] = tt;
            }
            const uint8_t tau = static_cast<uint8_t>(sq ^ tt);
            if (as_solve8[tau] == 0u && tau != 0u) {
                as_solve8[tau] = tt;
            }
        }
        as_solve8[0] = 0u;

        uint8_t cur = 1u;
        for (uint32_t j = 0u; j < 255u; ++j) {
            exp_g3[j] = cur;
            log_g3[cur] = static_cast<uint8_t>(j);
            cur = gf256_mul(cur, kGF256Generator);
        }
        exp_g3[255] = 1u;
        log_g3[0] = 0u;
    }
};

constexpr CompileTimeGF8Tables kGF8Tbl{};
static_assert(gf256_square(kF4_W) == kF4_W2 && gf256_mul(kF4_W, kF4_W2) == 1u);
static_assert(kGF8Tbl.sqrt8[gf256_square(0xA5u)] == 0xA5u);
static_assert(gf256_mul(gf256_square(kGF8Tbl.cbrt8[1u]), kGF8Tbl.cbrt8[1u]) == 1u);

// Uniform zero-overhead arithmetic adapter over GF(2^8), GF(2^16), and GF(2^32).
struct FieldOps {
    uint8_t  bits = 8u;
    uint8_t  sym_bytes = 1u;
    uint8_t  alpha = kDefaultTowerAlpha;
    uint16_t beta = kDefaultTower32Beta;

    static constexpr FieldOps make(uint8_t field_bits,
                                   uint8_t tower_alpha = kDefaultTowerAlpha,
                                   uint16_t tower_beta = kDefaultTower32Beta) noexcept {
        FieldOps f{};
        f.bits = field_bits;
        f.sym_bytes = static_cast<uint8_t>(field_bits >> 3u);
        f.alpha = tower_alpha;
        f.beta = tower_beta;
        return f;
    }

    inline uint32_t mask() const noexcept {
        return (bits == 32u) ? 0xFFFFFFFFu : ((uint32_t{1u} << bits) - 1u);
    }

    inline uint32_t max_fft_cap() const noexcept {
        if (bits == 8u) return 256u;
        if (bits == 16u) return 65536u;
        return 1u << 24u;
    }

    inline uint32_t mul(uint32_t a, uint32_t b) const noexcept {
        if (a == 0u || b == 0u) return 0u;
        if (a == 1u) return b;
        if (b == 1u) return a;
        if (bits == 8u) {
            return gf256_mul(static_cast<uint8_t>(a), static_cast<uint8_t>(b));
        }
        if (bits == 16u) {
            return tower_mul(static_cast<uint16_t>(a), static_cast<uint16_t>(b), alpha);
        }
        return tower32_mul(a, b, alpha, beta);
    }

    inline uint32_t sq(uint32_t a) const noexcept {
        if (a <= 1u) return a;
        if (bits == 8u) {
            return gf256_square(static_cast<uint8_t>(a));
        }
        if (bits == 16u) {
            return tower_square(static_cast<uint16_t>(a), alpha);
        }
        return tower32_square(a, alpha, beta);
    }

    inline uint32_t inv(uint32_t a) const noexcept {
        if (a <= 1u) return a;
        if (bits == 8u) {
            return gf256_inv(static_cast<uint8_t>(a));
        }
        if (bits == 16u) {
            return tower_inv(static_cast<uint16_t>(a), alpha);
        }
        return tower32_inv(a, alpha, beta);
    }

    inline uint32_t div(uint32_t a, uint32_t b) const noexcept {
        if (a == 0u || b == 0u) return 0u;
        if (b == 1u) return a;
        return mul(a, inv(b));
    }

    inline uint8_t trace(uint32_t x) const noexcept {
        if (bits == 8u) return gf256_trace(static_cast<uint8_t>(x));
        if (bits == 16u) return gf256_trace(static_cast<uint8_t>((x >> 8u) & 0xFFu));
        return gf256_trace(static_cast<uint8_t>((x >> 24u) & 0xFFu));
    }

    // Solve t^2 + t = tau in F_{2^bits}; returns true and writes one root (other is t ^ 1).
    inline bool artin_schreier_solve(uint32_t tau, uint32_t& out_t) const noexcept {
        if (bits == 8u) {
            const uint8_t t8 = static_cast<uint8_t>(tau);
            if (gf256_trace(t8) != 0u) return false;
            out_t = kGF8Tbl.as_solve8[t8];
            return true;
        }
        if (bits == 16u) {
            const uint8_t tau0 = static_cast<uint8_t>(tau & 0xFFu);
            const uint8_t tau1 = static_cast<uint8_t>((tau >> 8u) & 0xFFu);
            if (gf256_trace(tau1) != 0u) return false;
            uint8_t t1 = kGF8Tbl.as_solve8[tau1];
            uint8_t rhs0 = static_cast<uint8_t>(tau0 ^ gf256_mul(alpha, gf256_square(t1)));
            if (gf256_trace(rhs0) != 0u) {
                t1 ^= 1u;
                rhs0 ^= alpha;
            }
            const uint8_t t0 = kGF8Tbl.as_solve8[rhs0];
            out_t = static_cast<uint32_t>(t0) | (static_cast<uint32_t>(t1) << 8u);
            return true;
        }
        // GF(2^32) = GF(2^16)[v] / (v^2 + v + beta)
        const FieldOps f16 = FieldOps::make(16u, alpha, beta);
        const uint16_t T0 = static_cast<uint16_t>(tau & 0xFFFFu);
        const uint16_t T1 = static_cast<uint16_t>((tau >> 16u) & 0xFFFFu);
        if (f16.trace(T1) != 0u) return false;
        uint32_t t1_32 = 0u;
        if (!f16.artin_schreier_solve(T1, t1_32)) return false;
        uint16_t t1 = static_cast<uint16_t>(t1_32);
        uint16_t R0 = static_cast<uint16_t>(T0 ^ tower_mul(beta, tower_square(t1, alpha), alpha));
        if (f16.trace(R0) != 0u) {
            t1 ^= 1u;
            R0 ^= beta;
        }
        uint32_t t0_32 = 0u;
        if (!f16.artin_schreier_solve(R0, t0_32)) return false;
        out_t = (t0_32 & 0xFFFFu) | (static_cast<uint32_t>(t1) << 16u);
        return true;
    }

    // Solve X^2 + b*X + c = 0 for two distinct roots (r1, r2).
    inline bool solve_monic_quadratic(uint32_t b, uint32_t c,
                                      uint32_t& r1, uint32_t& r2) const noexcept {
        if (b == 0u) return false;
        if (c == 0u) {
            r1 = 0u;
            r2 = b;
            return true;
        }
        const uint32_t inv_b = inv(b);
        const uint32_t tau = mul(c, sq(inv_b));
        uint32_t t = 0u;
        if (!artin_schreier_solve(tau, t)) return false;
        r1 = mul(b, t);
        r2 = r1 ^ b;
        return true;
    }

    // Exact characteristic-2 square root (x^2 == y) for arbitrary valid tower (alpha, beta).
    inline uint32_t sqrt(uint32_t y) const noexcept {
        if (y <= 1u) return y;
        if (bits == 8u) {
            return kGF8Tbl.sqrt8[y & 0xFFu];
        }
        if (bits == 16u) {
            const uint8_t y0 = static_cast<uint8_t>(y & 0xFFu);
            const uint8_t y1 = static_cast<uint8_t>((y >> 8u) & 0xFFu);
            const uint8_t x1 = kGF8Tbl.sqrt8[y1];
            const uint8_t x0 = kGF8Tbl.sqrt8[static_cast<uint8_t>(y0 ^ gf256_mul(alpha, y1))];
            return static_cast<uint32_t>(x0) | (static_cast<uint32_t>(x1) << 8u);
        }
        const FieldOps f16 = FieldOps::make(16u, alpha, beta);
        const uint16_t y0 = static_cast<uint16_t>(y & 0xFFFFu);
        const uint16_t y1 = static_cast<uint16_t>((y >> 16u) & 0xFFFFu);
        const uint32_t x1 = f16.sqrt(y1);
        const uint32_t x0 = f16.sqrt(static_cast<uint16_t>(y0 ^ tower_mul(beta, y1, alpha)));
        return (x0 & 0xFFFFu) | (x1 << 16u);
    }

    // Exact checked cube root: returns true iff U is a cube in F_{2^bits} and sets out_u^3 == U.
    // Uses 1 LUT lookup (GF8), 4-mul chain e_3 = 7282 (GF16), and 6-mul chain e_3 = 954437177 (GF32).
    inline bool cbrt_checked(uint32_t U, uint32_t& out_u) const noexcept {
        if (U <= 1u) {
            out_u = U;
            return true;
        }
        if (bits == 8u) {
            const uint8_t u = kGF8Tbl.cbrt8[U & 0xFFu];
            if (u == 0u) return false;
            out_u = u;
            return true;
        }
        if (bits == 16u) {
            const uint16_t u16 = static_cast<uint16_t>(U);
            const uint16_t a = tower_square(u16, alpha);                        // u^2
            const uint16_t b = tower_mul(a, u16, alpha);                        // u^3
            const uint16_t c = tower_mul(tower_square(b, alpha), u16, alpha);   // u^7
            uint16_t d = c;
            for (int i = 0; i < 6; ++i) d = tower_square(d, alpha);
            d = tower_mul(d, c, alpha);                                         // u^(7*65)
            uint16_t e = d;
            for (int i = 0; i < 4; ++i) e = tower_square(e, alpha);
            const uint16_t r = tower_mul(e, a, alpha);                          // u^7282
            if (tower_mul(tower_square(r, alpha), r, alpha) != u16) return false;
            out_u = r;
            return true;
        }
        const uint32_t a = tower32_mul(tower32_square(U, alpha, beta), U, alpha, beta);  // U^3
        const uint32_t b = tower32_mul(tower32_square(a, alpha, beta), U, alpha, beta);  // U^7
        uint32_t c = b;
        for (int i = 0; i < 6; ++i) c = tower32_square(c, alpha, beta);
        c = tower32_mul(c, b, alpha, beta);
        uint32_t d = c;
        for (int i = 0; i < 12; ++i) d = tower32_square(d, alpha, beta);
        d = tower32_mul(d, c, alpha, beta);
        uint32_t e = d;
        for (int i = 0; i < 6; ++i) e = tower32_square(e, alpha, beta);
        e = tower32_mul(e, b, alpha, beta);
        for (int i = 0; i < 3; ++i) e = tower32_square(e, alpha, beta);
        const uint32_t r = tower32_mul(e, U, alpha, beta);                               // U^954437177
        if (tower32_mul(tower32_square(r, alpha, beta), r, alpha, beta) != U) return false;
        out_u = r;
        return true;
    }

    // Multiply by embedded GF(2^8) primitive cube root of unity zeta = kF4_W (zeta^2 = kF4_W2 = zeta ^ 1).
    // Acts componentwise across base GF(2^8) coordinates for every valid tower (alpha, beta).
    inline uint32_t mul_zeta(uint32_t x) const noexcept {
        constexpr uint8_t kZeta = kF4_W;
        if (bits == 8u) {
            return gf256_mul(kZeta, static_cast<uint8_t>(x));
        }
        if (bits == 16u) {
            const uint8_t b0 = gf256_mul(kZeta, static_cast<uint8_t>(x & 0xFFu));
            const uint8_t b1 = gf256_mul(kZeta, static_cast<uint8_t>((x >> 8u) & 0xFFu));
            return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8u);
        }
        const uint32_t b0 = gf256_mul(kZeta, static_cast<uint8_t>(x & 0xFFu));
        const uint32_t b1 = gf256_mul(kZeta, static_cast<uint8_t>((x >> 8u) & 0xFFu));
        const uint32_t b2 = gf256_mul(kZeta, static_cast<uint8_t>((x >> 16u) & 0xFFu));
        const uint32_t b3 = gf256_mul(kZeta, static_cast<uint8_t>((x >> 24u) & 0xFFu));
        return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }

    // Closed-form characteristic-2 cubic solver (R2-3B.3):
    // Solves X^3 + a*X^2 + b*X + c = 0 for 3 distinct roots in F_{2^bits}.
    inline bool solve_monic_cubic(uint32_t a, uint32_t b, uint32_t c,
                                  uint32_t& x0, uint32_t& x1, uint32_t& x2) const noexcept {
        if (c == 0u) {
            if (b == 0u) return false;
            uint32_t r1 = 0u, r2 = 0u;
            if (!solve_monic_quadratic(a, b, r1, r2)) return false;
            if (r1 == 0u || r2 == 0u || r1 == r2) return false;
            x0 = 0u;
            x1 = r1;
            x2 = r2;
            return true;
        }
        // Depress via X = Y ^ a => Y^3 + p*Y + q = 0, p = a^2 ^ b, q = a*b ^ c.
        const uint32_t p = sq(a) ^ b;
        const uint32_t q = mul(a, b) ^ c;
        if (q == 0u) return false;  // Y*(Y^2 + p) always has a repeated root in char 2.
        if (p == 0u) {
            uint32_t u = 0u;
            if (!cbrt_checked(q, u) || u == 0u) return false;
            const uint32_t zu = mul_zeta(u);
            const uint32_t z2u = zu ^ u;
            x0 = a ^ u;
            x1 = a ^ zu;
            x2 = a ^ z2u;
            return (x0 != x1 && x0 != x2 && x1 != x2);
        }
        const uint32_t p3 = mul(sq(p), p);
        uint32_t U1 = 0u, U2 = 0u;
        if (!solve_monic_quadratic(q, p3, U1, U2)) return false;
        uint32_t u = 0u;
        if (U1 == 0u || !cbrt_checked(U1, u) || u == 0u) return false;
        const uint32_t v = div(p, u);
        const uint32_t zu = mul_zeta(u);
        const uint32_t z2u = zu ^ u;
        const uint32_t zv = mul_zeta(v);
        const uint32_t z2v = zv ^ v;
        x0 = a ^ u ^ v;
        x1 = a ^ zu ^ z2v;
        x2 = a ^ z2u ^ zv;
        return (x0 != x1 && x0 != x2 && x1 != x2);
    }

    // Closed-form characteristic-2 Ferrari quartic solver (R2-3B.3):
    // Solves X^4 + a*X^3 + b*X^2 + c*X + d = 0 for 4 distinct roots in F_{2^bits}.
    inline bool solve_monic_quartic(uint32_t a, uint32_t b, uint32_t c, uint32_t d,
                                    uint32_t& x0, uint32_t& x1,
                                    uint32_t& x2, uint32_t& x3) const noexcept {
        if (d == 0u) {
            if (c == 0u) return false;
            uint32_t r1 = 0u, r2 = 0u, r3 = 0u;
            if (!solve_monic_cubic(a, b, c, r1, r2, r3)) return false;
            if (r1 == 0u || r2 == 0u || r3 == 0u || r1 == r2 || r1 == r3 || r2 == r3) return false;
            x0 = 0u;
            x1 = r1;
            x2 = r2;
            x3 = r3;
            return true;
        }
        bool using_recip = false;
        uint32_t h = 0u;
        uint32_t p = b;
        uint32_t q = c;
        uint32_t r = d;
        if (a != 0u) {
            // f'(h) = a*h^2 ^ c = 0 => h^2 = c/a; f(h) = h^4 ^ b*h^2 ^ d (since a*h^3 == c*h).
            using_recip = true;
            const uint32_t h2 = div(c, a);
            h = sqrt(h2);
            const uint32_t fh = sq(h2) ^ mul(b, h2) ^ d;
            if (fh == 0u) return false;  // f(h) == f'(h) == 0 => repeated root.
            const uint32_t inv_fh = inv(fh);
            p = mul(b ^ mul(a, h), inv_fh);
            q = mul(a, inv_fh);
            r = inv_fh;
        }
        if (q == 0u) return false;  // Z^4 + p*Z^2 + r is a perfect square in char 2.
        uint32_t d0 = 0u, d1 = 0u, d2 = 0u;
        if (!solve_monic_cubic(0u, p, q, d0, d1, d2) || d0 == 0u) return false;
        const uint32_t delta = d0;
        uint32_t w0 = 0u, w1 = 0u;
        if (!solve_monic_quadratic(div(q, delta), r, w0, w1)) return false;
        uint32_t z0 = 0u, z1 = 0u, z2 = 0u, z3 = 0u;
        if (!solve_monic_quadratic(delta, w0, z0, z1)) return false;
        if (!solve_monic_quadratic(delta, w1, z2, z3)) return false;
        if (using_recip) {
            if (z0 == 0u || z1 == 0u || z2 == 0u || z3 == 0u) return false;
            // Batch-invert {z0, z1, z2, z3} in 1 inversion + 9 muls.
            const uint32_t p01 = mul(z0, z1);
            const uint32_t p23 = mul(z2, z3);
            const uint32_t inv_all = inv(mul(p01, p23));
            const uint32_t inv_p01 = mul(inv_all, p23);
            const uint32_t inv_p23 = mul(inv_all, p01);
            x0 = h ^ mul(inv_p01, z1);
            x1 = h ^ mul(inv_p01, z0);
            x2 = h ^ mul(inv_p23, z3);
            x3 = h ^ mul(inv_p23, z2);
        } else {
            x0 = z0;
            x1 = z1;
            x2 = z2;
            x3 = z3;
        }
        return (x0 != x1 && x0 != x2 && x0 != x3 && x1 != x2 && x1 != x3 && x2 != x3);
    }

    // Element accessors on typed raw buffers (1B / 2B / 4B per symbol).
    inline uint32_t load_sym(const uint8_t* base, size_t idx) const noexcept {
        if (sym_bytes == 1u) return base[idx];
        if (sym_bytes == 2u) {
            uint16_t v = 0u;
            std::memcpy(&v, base + idx * 2u, 2u);
            return v;
        }
        uint32_t v = 0u;
        std::memcpy(&v, base + idx * 4u, 4u);
        return v;
    }

    inline void store_sym(uint8_t* base, size_t idx, uint32_t val) const noexcept {
        if (sym_bytes == 1u) {
            base[idx] = static_cast<uint8_t>(val);
        } else if (sym_bytes == 2u) {
            const uint16_t v = static_cast<uint16_t>(val);
            std::memcpy(base + idx * 2u, &v, 2u);
        } else {
            std::memcpy(base + idx * 4u, &val, 4u);
        }
    }

    inline void xor_sym(uint8_t* base, size_t idx, uint32_t val) const noexcept {
        if (val == 0u) return;
        store_sym(base, idx, load_sym(base, idx) ^ val);
    }

    // Montgomery batch inversion in-place or out-of-place (1 inversion + 3n muls, 0 heap allocs).
    // Specialized per field width via compile-time FastField<8/16/32> (zero inner-loop branching!).
    void batch_inv(const uint32_t* vals, uint32_t* out, uint32_t* scratch, size_t n) const noexcept {
        if (n == 0u) return;
        auto run = [&](auto ff) noexcept {
            uint32_t acc = 1u;
            for (size_t i = 0u; i < n; ++i) {
                scratch[i] = acc;
                const uint32_t v = vals[i];
                if (v != 0u) acc = ff.mul(acc, v);
            }
            uint32_t inv_acc = ff.inv(acc);
            for (size_t i = n; i > 0u; --i) {
                const size_t idx = i - 1u;
                const uint32_t v = vals[idx];
                if (v == 0u) {
                    out[idx] = 0u;
                } else {
                    out[idx] = ff.mul(inv_acc, scratch[idx]);
                    inv_acc = ff.mul(inv_acc, v);
                }
            }
        };
        if (bits == 8u) {
            struct F8 {
                inline uint32_t mul(uint32_t a, uint32_t b) const noexcept {
                    return gf256_mul(static_cast<uint8_t>(a), static_cast<uint8_t>(b));
                }
                inline uint32_t inv(uint32_t a) const noexcept {
                    return gf256_inv(static_cast<uint8_t>(a));
                }
            };
            run(F8{});
        } else if (bits == 16u) {
            struct F16 {
                uint8_t a;
                inline uint32_t mul(uint32_t x, uint32_t y) const noexcept {
                    return tower_mul(static_cast<uint16_t>(x), static_cast<uint16_t>(y), a);
                }
                inline uint32_t inv(uint32_t x) const noexcept {
                    return tower_inv(static_cast<uint16_t>(x), a);
                }
            };
            run(F16{alpha});
        } else {
            struct F32 {
                uint8_t a;
                uint16_t b;
                inline uint32_t mul(uint32_t x, uint32_t y) const noexcept {
                    return tower32_mul(x, y, a, b);
                }
                inline uint32_t inv(uint32_t x) const noexcept {
                    return tower32_inv(x, a, b);
                }
            };
            run(F32{alpha, beta});
        }
    }
};

// Compile-time field specialization (zero runtime field-bit branching in hot scalar loops!).
template <uint8_t Bits>
struct FastField {
    using Elem = std::conditional_t<Bits == 8u, uint8_t,
                 std::conditional_t<Bits == 16u, uint16_t, uint32_t>>;
    uint8_t  alpha = kDefaultTowerAlpha;
    uint16_t beta = kDefaultTower32Beta;

    static constexpr FastField from(const FieldOps& f) noexcept {
        return FastField{f.alpha, f.beta};
    }

    inline uint32_t mul(uint32_t a, uint32_t b) const noexcept {
        if (a == 0u || b == 0u) return 0u;
        if (a == 1u) return b;
        if (b == 1u) return a;
        if constexpr (Bits == 8u) {
            return gf256_mul(static_cast<uint8_t>(a), static_cast<uint8_t>(b));
        } else if constexpr (Bits == 16u) {
            return tower_mul(static_cast<uint16_t>(a), static_cast<uint16_t>(b), alpha);
        } else {
            return tower32_mul(a, b, alpha, beta);
        }
    }

    inline uint32_t sq(uint32_t a) const noexcept {
        if (a <= 1u) return a;
        if constexpr (Bits == 8u) {
            return gf256_square(static_cast<uint8_t>(a));
        } else if constexpr (Bits == 16u) {
            return tower_square(static_cast<uint16_t>(a), alpha);
        } else {
            return tower32_square(a, alpha, beta);
        }
    }

    inline uint32_t inv(uint32_t a) const noexcept {
        if (a <= 1u) return a;
        if constexpr (Bits == 8u) {
            return gf256_inv(static_cast<uint8_t>(a));
        } else if constexpr (Bits == 16u) {
            return tower_inv(static_cast<uint16_t>(a), alpha);
        } else {
            return tower32_inv(a, alpha, beta);
        }
    }

    inline uint32_t div(uint32_t a, uint32_t b) const noexcept {
        if (a == 0u || b == 0u) return 0u;
        if (b == 1u) return a;
        return mul(a, inv(b));
    }
};

// ============================================================================
// Section 2: Cantor Points, Dyadic Coset Products & Stack-Only FastCantorCtx
// ============================================================================

inline uint32_t cantor_point(uint8_t bits, uint32_t idx) noexcept {
    uint32_t p = kGF8Tbl.cb8_fwd[idx & 0xFFu];
    if (bits >= 16u) {
        p |= static_cast<uint32_t>(kGF8Tbl.cb8_fwd[(idx >> 8u) & 0xFFu]) << 8u;
    }
    if (bits >= 32u) {
        p |= static_cast<uint32_t>(kGF8Tbl.cb8_fwd[(idx >> 16u) & 0xFFu]) << 16u;
    }
    return p;
}

inline bool cantor_point_to_index(uint8_t bits, uint32_t pt, uint32_t n_par, uint32_t& out_idx) noexcept {
    if (bits == 32u && (pt >> 24u) != 0u) return false;
    uint32_t idx = kGF8Tbl.cb8_inv[pt & 0xFFu];
    if (bits >= 16u) {
        idx |= static_cast<uint32_t>(kGF8Tbl.cb8_inv[(pt >> 8u) & 0xFFu]) << 8u;
    }
    if (bits >= 32u) {
        idx |= static_cast<uint32_t>(kGF8Tbl.cb8_inv[(pt >> 16u) & 0xFFu]) << 16u;
    }
    if (idx >= n_par) return false;
    out_idx = idx;
    return true;
}

inline uint32_t eval_cantor_s_k(const FieldOps& f, uint32_t k, uint32_t x) noexcept {
    uint32_t y = x;
    for (uint32_t j = 0u; j < k; ++j) {
        y = f.sq(y) ^ y;
    }
    return y;
}

struct DyadicCoset {
    uint32_t packed = 0u;

    static constexpr DyadicCoset make(uint32_t base, uint8_t k) noexcept {
        return DyadicCoset{((base >> k) << 5u) | static_cast<uint32_t>(k)};
    }
    constexpr uint8_t k() const noexcept { return static_cast<uint8_t>(packed & 0x1Fu); }
    constexpr uint32_t base() const noexcept { return (packed >> 5u) << k(); }
};

// Fixed-capacity stack list of <= 48 aligned dyadic cosets partitioning [lo, hi) (hi <= 2^24).
struct DyadicInterval {
    std::array<DyadicCoset, 48> cosets{};
    uint32_t count = 0u;

    static DyadicInterval decompose(uint32_t lo, uint32_t hi) noexcept {
        DyadicInterval di{};
        uint32_t cur = lo;
        while (cur < hi && di.count < di.cosets.size()) {
            const uint32_t rem = hi - cur;
            uint8_t k = 0u;
            while (k < 24u) {
                const uint32_t next_sz = uint32_t{1u} << (k + 1u);
                if (next_sz > rem || (cur & (next_sz - 1u)) != 0u) break;
                ++k;
            }
            di.cosets[di.count++] = DyadicCoset::make(cur, k);
            cur += (uint32_t{1u} << k);
        }
        return di;
    }

    // Evaluate prod_{u in union(cosets)} (omega_{x_coord} ^ omega_u) (Cantor basis).
    // If deriv_at_root == true, omits the factor (x ^ x) inside the containing coset
    // (where s'_k(x ^ w_base) == 1 identically in Cantor basis!).
    uint32_t eval_cantor(const FieldOps& f, uint32_t x_coord, bool deriv_at_root) const noexcept {
        const uint32_t x_pt = cantor_point(f.bits, x_coord);
        uint32_t acc = 1u;
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t base = cosets[i].base();
            const uint32_t k = cosets[i].k();
            const uint32_t sz = uint32_t{1u} << k;
            if (deriv_at_root && x_coord >= base && x_coord < base + sz) {
                continue;
            }
            const uint32_t diff = x_pt ^ cantor_point(f.bits, base);
            acc = f.mul(acc, eval_cantor_s_k(f, k, diff));
        }
        return acc;
    }
};

// Standard binary-basis subspace polynomial context for DirectGF8/GF16 fast O(log^2 R) v_par!
// W_k = {0, 1, ..., 2^k - 1} spanned by {2^0, 2^1, ..., 2^{k-1}}.
struct StdSubspacePolyCtx {
    std::array<uint32_t, 16> p_basis{};  // p_j(2^j) for j = 0..15
    std::array<uint32_t, 17> p_deriv{};  // p'_k = prod_{j=0..k-1} p_j(2^j)

    void init(const FieldOps& f) noexcept {
        p_deriv[0] = 1u;
        const uint32_t lim = std::min<uint32_t>(16u, f.bits);
        for (uint32_t j = 0u; j < lim; ++j) {
            const uint32_t pj = eval_p(f, j, uint32_t{1u} << j);
            p_basis[j] = pj;
            p_deriv[j + 1u] = f.mul(p_deriv[j], pj);
        }
    }

    uint32_t eval_p(const FieldOps& f, uint32_t k, uint32_t x) const noexcept {
        uint32_t y = x;
        for (uint32_t j = 0u; j < k; ++j) {
            y = f.mul(y, y ^ p_basis[j]);
        }
        return y;
    }

    uint32_t eval_interval_deriv(const FieldOps& f,
                                 const DyadicInterval& di,
                                 uint32_t x_val) const noexcept {
        uint32_t acc = 1u;
        for (uint32_t i = 0u; i < di.count; ++i) {
            const uint32_t base = di.cosets[i].base();
            const uint32_t k = di.cosets[i].k();
            const uint32_t sz = uint32_t{1u} << k;
            if (x_val >= base && x_val < base + sz) {
                acc = f.mul(acc, p_deriv[k]);
            } else {
                acc = f.mul(acc, eval_p(f, k, x_val ^ base));
            }
        }
        return acc;
    }
};

// Zero-heap, ~2.4 KiB Cantor LCH-FFT context for ANY dim <= 24 and arbitrary gamma (placed in arena or caller scratch, 0 B on worker stacks)!
struct FastCantorCtx {
    FieldOps f{};
    uint32_t dim = 0u;
    uint32_t size = 1u;
    uint32_t gamma = 0u;
    std::array<uint32_t, 24> s_gamma{};
    std::array<std::array<uint32_t, 24>, 24> tw_diff{};

    void init(const FieldOps& field_ops, uint32_t m, uint32_t gamma_in = 0u) noexcept {
        f = field_ops;
        dim = m;
        size = uint32_t{1u} << m;
        gamma = gamma_in;
        std::array<uint32_t, 24> cur_b{};
        for (uint32_t j = 0u; j < m; ++j) {
            const uint32_t tier = j >> 3u;
            cur_b[j] = static_cast<uint32_t>(kCantor8[j & 7u]) << (8u * tier);
        }
        uint32_t cur_g = gamma_in;
        for (uint32_t s = 0u; s < m; ++s) {
            s_gamma[s] = cur_g;
            // Binary-increment prefix XOR table: tw_diff[s][k] = XOR_{j=0..k} cur_b[s+1+j]
            uint32_t acc = 0u;
            for (uint32_t k = 0u; s + 1u + k < m; ++k) {
                acc ^= cur_b[s + 1u + k];
                tw_diff[s][k] = acc;
            }
            // Advance Cantor subspace polynomial: y -> y^2 + y
            for (uint32_t j = 0u; j < m; ++j) {
                cur_b[j] = f.sq(cur_b[j]) ^ cur_b[j];
            }
            cur_g = f.sq(cur_g) ^ cur_g;
        }
    }

    inline uint32_t stage_twiddle_with(uint32_t s,
                                       uint32_t blk_idx,
                                       const uint32_t* sg_override) const noexcept {
        uint32_t tw = sg_override ? sg_override[s] : s_gamma[s];
        uint32_t v = blk_idx;
        while (v != 0u) {
            const uint32_t k = static_cast<uint32_t>(std::countr_zero(v));
            tw ^= tw_diff[s][k] ^ ((k > 0u) ? tw_diff[s][k - 1u] : 0u);
            v &= v - 1u;
        }
        return tw;
    }

    inline uint32_t stage_twiddle(uint32_t s, uint32_t blk_idx) const noexcept {
        return stage_twiddle_with(s, blk_idx, nullptr);
    }
};

// Pure-XOR SIMD + pool-parallel in-place Monomial <-> Cantor basis conversion
// (0 field multiplies, 0 heap allocs, endian-independent bytewise XOR!).
// For any block width `blk_bytes` and `D = 2^L >= 2`, `q = half / D`, `shift = half - q >= q`,
// every Taylor expand/unexpand step splits into 2 strictly disjoint contiguous XOR spans
// that dispatch directly to `kt->mem_xor` whenever 64B-aligned and `len % 64 == 0`!
inline void xor_bytes_fast(uint8_t* dst,
                           const uint8_t* src,
                           size_t len,
                           const ShardECKernelTable* kt,
                           PinnedThreadPool* pool) noexcept {
    if (len == 0u) return;
    if (kt != nullptr && (len & size_t{63u}) == 0u && is_aligned64(dst) && is_aligned64(src)) {
        const uint32_t nt = shard_ec_thread_cap(static_cast<uint64_t>(len), pool);
        if (nt > 1u) {
            const size_t n64 = len >> 6u;
            (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                const size_t lo = ((n64 * tid) / nthr) << 6u;
                const size_t hi = (tid + 1u == nthr) ? len : (((n64 * (tid + 1u)) / nthr) << 6u);
                if (hi > lo) kt->mem_xor(dst + lo, src + lo, hi - lo);
            });
            return;
        }
        kt->mem_xor(dst, src, len);
        return;
    }
    size_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t a = 0u, b = 0u;
        std::memcpy(&a, dst + i, 8u);
        std::memcpy(&b, src + i, 8u);
        a ^= b;
        std::memcpy(dst + i, &a, 8u);
    }
    for (; i < len; ++i) dst[i] ^= src[i];
}

void taylor_expand_blocked(uint8_t* base,
                           size_t blk_bytes,
                           size_t n,
                           size_t D,
                           const ShardECKernelTable* kt,
                           PinnedThreadPool* pool) noexcept {
    if (n <= D || D == 0u) return;
    for (size_t span = n; span > D; span >>= 1u) {
        const size_t half = span >> 1u;
        const size_t q = half / D;
        const size_t shift = half - q;
        for (size_t off = 0u; off < n; off += span) {
            uint8_t* sub = base + off * blk_bytes;
            xor_bytes_fast(sub + half * blk_bytes, sub + (half + shift) * blk_bytes,
                           q * blk_bytes, kt, pool);
            xor_bytes_fast(sub + q * blk_bytes, sub + half * blk_bytes,
                           shift * blk_bytes, kt, pool);
        }
    }
}

void taylor_unexpand_blocked(uint8_t* base,
                             size_t blk_bytes,
                             size_t n,
                             size_t D,
                             const ShardECKernelTable* kt,
                             PinnedThreadPool* pool) noexcept {
    if (n <= D || D == 0u) return;
    for (size_t span = D << 1u; span <= n; span <<= 1u) {
        const size_t half = span >> 1u;
        const size_t q = half / D;
        const size_t shift = half - q;
        for (size_t off = 0u; off < n; off += span) {
            uint8_t* sub = base + off * blk_bytes;
            xor_bytes_fast(sub + q * blk_bytes, sub + half * blk_bytes,
                           shift * blk_bytes, kt, pool);
            xor_bytes_fast(sub + half * blk_bytes, sub + (half + shift) * blk_bytes,
                           q * blk_bytes, kt, pool);
        }
    }
}

struct GaoMateerFrame {
    size_t byte_off;
    size_t blk;
    size_t cur_n;
    size_t D;
    size_t M_out;
    size_t q;
    uint8_t stage;
};

void m2c_serial_inplace(uint8_t* base,
                        size_t blk_bytes,
                        size_t n,
                        const ShardECKernelTable* kt) noexcept {
    if (n <= 2u) return;
    GaoMateerFrame st[8];
    uint32_t sp = 0u;
    st[sp++] = {0u, blk_bytes, n, 0u, 0u, 0u, 0u};
    while (sp > 0u) {
        GaoMateerFrame& fr = st[sp - 1u];
        if (fr.stage == 0u) {
            const uint32_t m = log2_pow2_u32(static_cast<uint32_t>(fr.cur_n));
            if (m <= 1u) {
                --sp;
                continue;
            }
            uint32_t L = 1u;
            while ((L << 1u) < m) L <<= 1u;
            fr.D = size_t{1u} << L;
            fr.M_out = fr.cur_n >> L;
            fr.q = 0u;
            fr.stage = 1u;
            taylor_expand_blocked(base + fr.byte_off, fr.blk, fr.cur_n, fr.D, kt, nullptr);
            if (fr.M_out > 2u) {
                st[sp++] = {fr.byte_off, fr.D * fr.blk, fr.M_out, 0u, 0u, 0u, 0u};
            }
        } else {
            if (fr.D <= 2u || fr.q >= fr.M_out) {
                --sp;
                continue;
            }
            const size_t q = fr.q++;
            st[sp++] = {fr.byte_off + q * fr.D * fr.blk, fr.blk, fr.D, 0u, 0u, 0u, 0u};
        }
    }
}

void m2c_blocked_inplace(uint8_t* base,
                         size_t blk_bytes,
                         size_t n,
                         const ShardECKernelTable* kt,
                         PinnedThreadPool* pool) noexcept {
    if (n <= 2u) return;
    if (pool == nullptr) {
        m2c_serial_inplace(base, blk_bytes, n, kt);
        return;
    }
    GaoMateerFrame st[8];
    uint32_t sp = 0u;
    st[sp++] = {0u, blk_bytes, n, 0u, 0u, 0u, 0u};
    while (sp > 0u) {
        GaoMateerFrame& fr = st[sp - 1u];
        if (fr.stage == 0u) {
            const uint32_t m = log2_pow2_u32(static_cast<uint32_t>(fr.cur_n));
            if (m <= 1u) {
                --sp;
                continue;
            }
            uint32_t L = 1u;
            while ((L << 1u) < m) L <<= 1u;
            fr.D = size_t{1u} << L;
            fr.M_out = fr.cur_n >> L;
            fr.q = 0u;
            fr.stage = 1u;
            taylor_expand_blocked(base + fr.byte_off, fr.blk, fr.cur_n, fr.D, kt, pool);
            if (fr.M_out > 2u) {
                st[sp++] = {fr.byte_off, fr.D * fr.blk, fr.M_out, 0u, 0u, 0u, 0u};
            }
        } else {
            if (fr.D <= 2u || fr.q >= fr.M_out) {
                --sp;
                continue;
            }
            const size_t sub_bytes = fr.D * fr.blk;
            if (fr.q == 0u && fr.M_out >= 2u) {
                const uint32_t m2c_cap = std::min<uint32_t>(
                    shard_ec_thread_cap(sat_mul_u64(static_cast<uint64_t>(fr.cur_n), fr.blk), pool,
                                        uint64_t{262144u}, uint64_t{65536u}),
                    static_cast<uint32_t>(std::min<size_t>(fr.M_out, std::numeric_limits<uint32_t>::max())));
                if (m2c_cap > 1u) {
                    uint8_t* const sub_base = base + fr.byte_off;
                    const size_t M_out = fr.M_out;
                    const size_t D = fr.D;
                    const size_t blk = fr.blk;
                    (void)pool->dispatch_subset(m2c_cap, [=](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                        const size_t q_lo = (M_out * tid) / nthr;
                        const size_t q_hi = (M_out * (tid + 1u)) / nthr;
                        for (size_t q = q_lo; q < q_hi; ++q) {
                            m2c_serial_inplace(sub_base + q * sub_bytes, blk, D, kt);
                        }
                    });
                    --sp;
                    continue;
                }
            }
            const size_t q = fr.q++;
            st[sp++] = {fr.byte_off + q * sub_bytes, fr.blk, fr.D, 0u, 0u, 0u, 0u};
        }
    }
}

void c2m_serial_inplace(uint8_t* base,
                        size_t blk_bytes,
                        size_t n,
                        const ShardECKernelTable* kt) noexcept {
    if (n <= 2u) return;
    GaoMateerFrame st[8];
    uint32_t sp = 0u;
    st[sp++] = {0u, blk_bytes, n, 0u, 0u, 0u, 0u};
    while (sp > 0u) {
        GaoMateerFrame& fr = st[sp - 1u];
        if (fr.stage == 0u) {
            const uint32_t m = log2_pow2_u32(static_cast<uint32_t>(fr.cur_n));
            if (m <= 1u) {
                --sp;
                continue;
            }
            uint32_t L = 1u;
            while ((L << 1u) < m) L <<= 1u;
            fr.D = size_t{1u} << L;
            fr.M_out = fr.cur_n >> L;
            fr.q = 0u;
            fr.stage = 1u;
        } else if (fr.stage == 1u) {
            const size_t sub_bytes = fr.D * fr.blk;
            if (fr.D > 2u && fr.q < fr.M_out) {
                const size_t q = fr.q++;
                st[sp++] = {fr.byte_off + q * sub_bytes, fr.blk, fr.D, 0u, 0u, 0u, 0u};
                continue;
            }
            fr.stage = 2u;
            if (fr.M_out > 2u) {
                st[sp++] = {fr.byte_off, sub_bytes, fr.M_out, 0u, 0u, 0u, 0u};
            }
        } else {
            taylor_unexpand_blocked(base + fr.byte_off, fr.blk, fr.cur_n, fr.D, kt, nullptr);
            --sp;
        }
    }
}

void c2m_blocked_inplace(uint8_t* base,
                         size_t blk_bytes,
                         size_t n,
                         const ShardECKernelTable* kt,
                         PinnedThreadPool* pool) noexcept {
    if (n <= 2u) return;
    if (pool == nullptr) {
        c2m_serial_inplace(base, blk_bytes, n, kt);
        return;
    }
    GaoMateerFrame st[8];
    uint32_t sp = 0u;
    st[sp++] = {0u, blk_bytes, n, 0u, 0u, 0u, 0u};
    while (sp > 0u) {
        GaoMateerFrame& fr = st[sp - 1u];
        if (fr.stage == 0u) {
            const uint32_t m = log2_pow2_u32(static_cast<uint32_t>(fr.cur_n));
            if (m <= 1u) {
                --sp;
                continue;
            }
            uint32_t L = 1u;
            while ((L << 1u) < m) L <<= 1u;
            fr.D = size_t{1u} << L;
            fr.M_out = fr.cur_n >> L;
            fr.q = 0u;
            fr.stage = 1u;
            if (fr.D > 2u && fr.M_out >= 2u) {
                const uint32_t c2m_cap = std::min<uint32_t>(
                    shard_ec_thread_cap(sat_mul_u64(static_cast<uint64_t>(fr.cur_n), fr.blk), pool,
                                        uint64_t{262144u}, uint64_t{65536u}),
                    static_cast<uint32_t>(std::min<size_t>(fr.M_out, std::numeric_limits<uint32_t>::max())));
                if (c2m_cap > 1u) {
                    uint8_t* const sub_base = base + fr.byte_off;
                    const size_t sub_bytes = fr.D * fr.blk;
                    const size_t M_out = fr.M_out;
                    const size_t D = fr.D;
                    const size_t blk = fr.blk;
                    (void)pool->dispatch_subset(c2m_cap, [=](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                        const size_t q_lo = (M_out * tid) / nthr;
                        const size_t q_hi = (M_out * (tid + 1u)) / nthr;
                        for (size_t q = q_lo; q < q_hi; ++q) {
                            c2m_serial_inplace(sub_base + q * sub_bytes, blk, D, kt);
                        }
                    });
                    fr.q = fr.M_out;
                }
            }
        } else if (fr.stage == 1u) {
            const size_t sub_bytes = fr.D * fr.blk;
            if (fr.D > 2u && fr.q < fr.M_out) {
                const size_t q = fr.q++;
                st[sp++] = {fr.byte_off + q * sub_bytes, fr.blk, fr.D, 0u, 0u, 0u, 0u};
                continue;
            }
            fr.stage = 2u;
            if (fr.M_out > 2u) {
                st[sp++] = {fr.byte_off, sub_bytes, fr.M_out, 0u, 0u, 0u, 0u};
            }
        } else {
            taylor_unexpand_blocked(base + fr.byte_off, fr.blk, fr.cur_n, fr.D, kt, pool);
            --sp;
        }
    }
}

CHEETAH_NOINLINE void monomial_to_cantor_inplace_typed(const FieldOps& f,
                                                       uint8_t* buf,
                                                       size_t n,
                                                       const ShardECKernelTable* kt = nullptr,
                                                       PinnedThreadPool* pool = nullptr) noexcept {
    if (n <= 2u) return;
    m2c_blocked_inplace(buf, f.sym_bytes, n, kt, pool);
}

CHEETAH_NOINLINE void cantor_to_monomial_inplace_typed(const FieldOps& f,
                                                       uint8_t* buf,
                                                       size_t n,
                                                       const ShardECKernelTable* kt = nullptr,
                                                       PinnedThreadPool* pool = nullptr) noexcept {
    if (n <= 2u) return;
    c2m_blocked_inplace(buf, f.sym_bytes, n, kt, pool);
}

// SIMD-vectorized + pool-parallelized in-place LCH forward & inverse FFT over typed buffers.
//   - Stages with `half * sizeof(Elem) >= 64` dispatch directly to `ShardECKernelTable`
//     (`scale_gf8` / `scale_gf16(planar=false)` / `scale_gf32_interleaved` + `mem_xor`)!
//   - Low stages (`half * sizeof(Elem) < 64`) use branch-free compile-time `FastField<Bits>`!
template <uint8_t Bits>
inline void scale_interleaved_simd(const FastField<Bits>& ff,
                                   const ShardECKernelTable& kt,
                                   uint8_t* dst,
                                   const uint8_t* src,
                                   size_t len,
                                   uint32_t tw,
                                   bool xor_acc) noexcept {
    if constexpr (Bits == 8u) {
        kt.scale_gf8(dst, src, len, static_cast<uint8_t>(tw), xor_acc);
    } else if constexpr (Bits == 16u) {
        kt.scale_gf16(dst, src, len, static_cast<uint16_t>(tw), ff.alpha, false, xor_acc);
    } else {
        kt.scale_gf32_interleaved(dst, src, len, tw, ff.alpha, ff.beta, xor_acc);
    }
}

template <uint8_t Bits, bool AllowPool = true>
void lch_fft_inplace_specialized(const FastCantorCtx& ctx,
                                 typename FastField<Bits>::Elem* a,
                                 const ShardECKernelTable* kt,
                                 PinnedThreadPool* pool,
                                 const uint32_t* s_gamma_override = nullptr) noexcept {
    using Elem = typename FastField<Bits>::Elem;
    const FastField<Bits> ff = FastField<Bits>::from(ctx.f);
    constexpr size_t kElemBytes = sizeof(Elem);
    const uint32_t n = ctx.size;
    uint8_t* const raw = reinterpret_cast<uint8_t*>(a);
    const bool simd_ok = (kt != nullptr) && is_aligned64(raw) &&
                         (Bits == 8u || std::endian::native == std::endian::little) &&
                         (Bits != 32u || kt->scale_gf32_interleaved != nullptr);
    const uint64_t fft_bytes = sat_mul_u64(static_cast<uint64_t>(n), kElemBytes);
    const uint32_t fft_cap = shard_ec_thread_cap(
        fft_bytes, pool, uint64_t{262144u}, uint64_t{65536u},
        uint64_t{2u} * 1024u * 1024u, uint64_t{4u} * 1024u * 1024u, uint64_t{8u} * 1024u * 1024u);
    const bool can_par = (fft_cap > 1u);

    for (uint32_t s = ctx.dim; s > 0u; --s) {
        const uint32_t st = s - 1u;
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_grps = n >> (st + 1u);
        const size_t half_bytes = static_cast<size_t>(half) * kElemBytes;

        if (simd_ok && half_bytes >= size_t{64u}) {
            auto run_group = [&](uint32_t blk_i, uint32_t tw) noexcept {
                uint8_t* lo = raw + static_cast<size_t>(blk_i) * step * kElemBytes;
                uint8_t* hi = lo + half_bytes;
                if (tw == 0u) {
                    kt->mem_xor(hi, lo, half_bytes);
                } else if (tw == 1u) {
                    kt->mem_xor(lo, hi, half_bytes);
                    kt->mem_xor(hi, lo, half_bytes);
                } else {
                    scale_interleaved_simd<Bits>(ff, *kt, lo, hi, half_bytes, tw, true);
                    kt->mem_xor(hi, lo, half_bytes);
                }
            };
            const uint32_t sg_st = s_gamma_override ? s_gamma_override[st] : ctx.s_gamma[st];
            if constexpr (AllowPool) {
                if (can_par && num_grps >= 2u) {
                    const uint32_t nt = std::min<uint32_t>(fft_cap, num_grps);
                    (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                        const uint32_t g_lo = static_cast<uint32_t>((static_cast<uint64_t>(num_grps) * tid) / nthr);
                        const uint32_t g_hi = static_cast<uint32_t>((static_cast<uint64_t>(num_grps) * (tid + 1u)) / nthr);
                        if (g_lo >= g_hi) return;
                        uint32_t tw = ctx.stage_twiddle_with(st, g_lo, s_gamma_override);
                        for (uint32_t blk_i = g_lo; blk_i < g_hi; ++blk_i) {
                            run_group(blk_i, tw);
                            if (blk_i + 1u < g_hi) {
                                tw ^= ctx.tw_diff[st][static_cast<uint32_t>(std::countr_zero(blk_i + 1u))];
                            }
                        }
                    });
                    continue;
                }
                if (can_par && num_grps == 1u && half_bytes >= size_t{131072u}) {
                    const uint32_t tw = sg_st;
                    const size_t n64 = half_bytes >> 6u;
                    const uint32_t nt = static_cast<uint32_t>(
                        std::min<size_t>(fft_cap, half_bytes / size_t{32768u}));
                    (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                        const size_t lo_off = ((n64 * tid) / nthr) << 6u;
                        const size_t hi_off = (tid + 1u == nthr) ? half_bytes : (((n64 * (tid + 1u)) / nthr) << 6u);
                        if (hi_off <= lo_off) return;
                        const size_t chunk = hi_off - lo_off;
                        uint8_t* lo = raw + lo_off;
                        uint8_t* hi = raw + half_bytes + lo_off;
                        if (tw == 0u) {
                            kt->mem_xor(hi, lo, chunk);
                        } else if (tw == 1u) {
                            kt->mem_xor(lo, hi, chunk);
                            kt->mem_xor(hi, lo, chunk);
                        } else {
                            scale_interleaved_simd<Bits>(ff, *kt, lo, hi, chunk, tw, true);
                            kt->mem_xor(hi, lo, chunk);
                        }
                    });
                    continue;
                }
            }
            {
                uint32_t tw = sg_st;
                for (uint32_t blk_i = 0u; blk_i < num_grps; ++blk_i) {
                    run_group(blk_i, tw);
                    if (blk_i + 1u < num_grps) {
                        tw ^= ctx.tw_diff[st][static_cast<uint32_t>(std::countr_zero(blk_i + 1u))];
                    }
                }
            }
            continue;
        }

        // Low stage (`half_bytes < 64`): SIMD-batched via `kt->pointwise_mul_gf*` on vector ISAs
        // for GF16/GF32 (GF8 stays on its 1-load L1d `FastField<8>` LUT!), or `FastField<Bits>` on Scalar.
        const bool use_simd_low =
            (Bits >= 16u) && (half_bytes < size_t{64u}) && (kt != nullptr) &&
            (std::endian::native == std::endian::little) &&
            !(kt->isa_name[0] == 'S' && kt->isa_name[1] == 'c');
        const uint32_t sg_low = s_gamma_override ? s_gamma_override[st] : ctx.s_gamma[st];
        auto run_scalar_range = [&](uint32_t g_lo, uint32_t g_hi) noexcept {
            if (g_lo >= g_hi) return;
            uint32_t tw = (g_lo == 0u) ? sg_low : ctx.stage_twiddle_with(st, g_lo, s_gamma_override);
            if (use_simd_low && (g_hi - g_lo) * half >= 32u) {
                constexpr uint32_t kBatchPairs = 128u;
                alignas(64) Elem hi_buf[kBatchPairs];
                alignas(64) Elem tw_buf[kBatchPairs];
                const uint32_t grps_per_batch = kBatchPairs / half;
                for (uint32_t blk_i = g_lo; blk_i < g_hi; blk_i += grps_per_batch) {
                    const uint32_t take = std::min<uint32_t>(grps_per_batch, g_hi - blk_i);
                    const uint32_t pairs = take * half;
                    uint32_t p = 0u;
                    for (uint32_t g = 0u; g < take; ++g) {
                        const Elem* hi_p = a + static_cast<size_t>(blk_i + g) * step + half;
                        const Elem tw_e = static_cast<Elem>(tw);
                        for (uint32_t i = 0u; i < half; ++i) {
                            hi_buf[p] = hi_p[i];
                            tw_buf[p] = tw_e;
                            ++p;
                        }
                        if (blk_i + g + 1u < g_hi) {
                            tw ^= ctx.tw_diff[st][static_cast<uint32_t>(std::countr_zero(blk_i + g + 1u))];
                        }
                    }
                    if constexpr (Bits == 8u) {
                        kt->pointwise_mul_gf8(hi_buf, tw_buf, pairs);
                    } else if constexpr (Bits == 16u) {
                        kt->pointwise_mul_gf16(hi_buf, tw_buf, pairs, ff.alpha);
                    } else {
                        kt->pointwise_mul_gf32(hi_buf, tw_buf, pairs, ff.alpha, ff.beta);
                    }
                    p = 0u;
                    for (uint32_t g = 0u; g < take; ++g) {
                        Elem* lo_p = a + static_cast<size_t>(blk_i + g) * step;
                        Elem* hi_p = lo_p + half;
                        for (uint32_t i = 0u; i < half; ++i) {
                            const Elem lo = static_cast<Elem>(lo_p[i] ^ hi_buf[p++]);
                            lo_p[i] = lo;
                            hi_p[i] = static_cast<Elem>(hi_p[i] ^ lo);
                        }
                    }
                }
                return;
            }
            for (uint32_t blk_i = g_lo; blk_i < g_hi; ++blk_i) {
                Elem* lo_p = a + static_cast<size_t>(blk_i) * step;
                Elem* hi_p = lo_p + half;
                if (tw == 0u) {
                    for (uint32_t i = 0u; i < half; ++i) hi_p[i] ^= lo_p[i];
                } else if (tw == 1u) {
                    for (uint32_t i = 0u; i < half; ++i) {
                        const Elem lo = static_cast<Elem>(lo_p[i] ^ hi_p[i]);
                        hi_p[i] = lo_p[i];
                        lo_p[i] = lo;
                    }
                } else {
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t hi = hi_p[i];
                        const Elem lo = static_cast<Elem>(lo_p[i] ^ (hi != 0u ? ff.mul(hi, tw) : 0u));
                        lo_p[i] = lo;
                        hi_p[i] = static_cast<Elem>(lo ^ hi);
                    }
                }
                if (blk_i + 1u < g_hi) {
                    tw ^= ctx.tw_diff[st][static_cast<uint32_t>(std::countr_zero(blk_i + 1u))];
                }
            }
        };
        if constexpr (AllowPool) {
            if (can_par && num_grps >= 64u) {
                const uint32_t nt = std::min<uint32_t>(fft_cap, num_grps / 32u);
                (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                    const uint32_t g_lo = static_cast<uint32_t>((static_cast<uint64_t>(num_grps) * tid) / nthr);
                    const uint32_t g_hi = static_cast<uint32_t>((static_cast<uint64_t>(num_grps) * (tid + 1u)) / nthr);
                    run_scalar_range(g_lo, g_hi);
                });
                continue;
            }
        }
        run_scalar_range(0u, num_grps);
    }
}

template <uint8_t Bits>
void lch_ifft_inplace_specialized(const FastCantorCtx& ctx,
                                  typename FastField<Bits>::Elem* a,
                                  const ShardECKernelTable* kt,
                                  PinnedThreadPool* pool) noexcept {
    using Elem = typename FastField<Bits>::Elem;
    const FastField<Bits> ff = FastField<Bits>::from(ctx.f);
    constexpr size_t kElemBytes = sizeof(Elem);
    const uint32_t n = ctx.size;
    uint8_t* const raw = reinterpret_cast<uint8_t*>(a);
    const bool simd_ok = (kt != nullptr) && is_aligned64(raw) &&
                         (Bits == 8u || std::endian::native == std::endian::little) &&
                         (Bits != 32u || kt->scale_gf32_interleaved != nullptr);
    const uint64_t fft_bytes = sat_mul_u64(static_cast<uint64_t>(n), kElemBytes);
    const uint32_t fft_cap = shard_ec_thread_cap(
        fft_bytes, pool, uint64_t{262144u}, uint64_t{65536u},
        uint64_t{2u} * 1024u * 1024u, uint64_t{4u} * 1024u * 1024u, uint64_t{8u} * 1024u * 1024u);
    const bool can_par = (fft_cap > 1u);

    for (uint32_t st = 0u; st < ctx.dim; ++st) {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t num_grps = n >> (st + 1u);
        const size_t half_bytes = static_cast<size_t>(half) * kElemBytes;

        if (simd_ok && half_bytes >= size_t{64u}) {
            auto run_group = [&](uint32_t blk_i, uint32_t tw) noexcept {
                uint8_t* lo = raw + static_cast<size_t>(blk_i) * step * kElemBytes;
                uint8_t* hi = lo + half_bytes;
                if (tw == 0u) {
                    kt->mem_xor(hi, lo, half_bytes);
                } else if (tw == 1u) {
                    kt->mem_xor(hi, lo, half_bytes);
                    kt->mem_xor(lo, hi, half_bytes);
                } else {
                    kt->mem_xor(hi, lo, half_bytes);
                    scale_interleaved_simd<Bits>(ff, *kt, lo, hi, half_bytes, tw, true);
                }
            };
            if (can_par && num_grps >= 2u) {
                const uint32_t nt = std::min<uint32_t>(fft_cap, num_grps);
                (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                    const uint32_t g_lo = static_cast<uint32_t>((static_cast<uint64_t>(num_grps) * tid) / nthr);
                    const uint32_t g_hi = static_cast<uint32_t>((static_cast<uint64_t>(num_grps) * (tid + 1u)) / nthr);
                    if (g_lo >= g_hi) return;
                    uint32_t tw = ctx.stage_twiddle(st, g_lo);
                    for (uint32_t blk_i = g_lo; blk_i < g_hi; ++blk_i) {
                        run_group(blk_i, tw);
                        if (blk_i + 1u < g_hi) {
                            tw ^= ctx.tw_diff[st][static_cast<uint32_t>(std::countr_zero(blk_i + 1u))];
                        }
                    }
                });
            } else if (can_par && num_grps == 1u && half_bytes >= size_t{131072u}) {
                const uint32_t tw = ctx.s_gamma[st];
                const size_t n64 = half_bytes >> 6u;
                const uint32_t nt = static_cast<uint32_t>(
                    std::min<size_t>(fft_cap, half_bytes / size_t{32768u}));
                (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                    const size_t lo_off = ((n64 * tid) / nthr) << 6u;
                    const size_t hi_off = (tid + 1u == nthr) ? half_bytes : (((n64 * (tid + 1u)) / nthr) << 6u);
                    if (hi_off <= lo_off) return;
                    const size_t chunk = hi_off - lo_off;
                    uint8_t* lo = raw + lo_off;
                    uint8_t* hi = raw + half_bytes + lo_off;
                    if (tw == 0u) {
                        kt->mem_xor(hi, lo, chunk);
                    } else if (tw == 1u) {
                        kt->mem_xor(hi, lo, chunk);
                        kt->mem_xor(lo, hi, chunk);
                    } else {
                        kt->mem_xor(hi, lo, chunk);
                        scale_interleaved_simd<Bits>(ff, *kt, lo, hi, chunk, tw, true);
                    }
                });
            } else {
                uint32_t tw = ctx.s_gamma[st];
                for (uint32_t blk_i = 0u; blk_i < num_grps; ++blk_i) {
                    run_group(blk_i, tw);
                    if (blk_i + 1u < num_grps) {
                        tw ^= ctx.tw_diff[st][static_cast<uint32_t>(std::countr_zero(blk_i + 1u))];
                    }
                }
            }
            continue;
        }

        const bool use_simd_low =
            (Bits >= 16u) && (half_bytes < size_t{64u}) && (kt != nullptr) &&
            (std::endian::native == std::endian::little) &&
            !(kt->isa_name[0] == 'S' && kt->isa_name[1] == 'c');
        auto run_scalar_range = [&](uint32_t g_lo, uint32_t g_hi) noexcept {
            if (g_lo >= g_hi) return;
            uint32_t tw = (g_lo == 0u) ? ctx.s_gamma[st] : ctx.stage_twiddle(st, g_lo);
            if (use_simd_low && (g_hi - g_lo) * half >= 32u) {
                constexpr uint32_t kBatchPairs = 128u;
                alignas(64) Elem hi_buf[kBatchPairs];
                alignas(64) Elem tw_buf[kBatchPairs];
                const uint32_t grps_per_batch = kBatchPairs / half;
                for (uint32_t blk_i = g_lo; blk_i < g_hi; blk_i += grps_per_batch) {
                    const uint32_t take = std::min<uint32_t>(grps_per_batch, g_hi - blk_i);
                    const uint32_t pairs = take * half;
                    uint32_t p = 0u;
                    for (uint32_t g = 0u; g < take; ++g) {
                        const Elem* lo_p = a + static_cast<size_t>(blk_i + g) * step;
                        Elem* hi_p = a + static_cast<size_t>(blk_i + g) * step + half;
                        const Elem tw_e = static_cast<Elem>(tw);
                        for (uint32_t i = 0u; i < half; ++i) {
                            const Elem hi_new = static_cast<Elem>(lo_p[i] ^ hi_p[i]);
                            hi_p[i] = hi_new;
                            hi_buf[p] = hi_new;
                            tw_buf[p] = tw_e;
                            ++p;
                        }
                        if (blk_i + g + 1u < g_hi) {
                            tw ^= ctx.tw_diff[st][static_cast<uint32_t>(std::countr_zero(blk_i + g + 1u))];
                        }
                    }
                    if constexpr (Bits == 8u) {
                        kt->pointwise_mul_gf8(hi_buf, tw_buf, pairs);
                    } else if constexpr (Bits == 16u) {
                        kt->pointwise_mul_gf16(hi_buf, tw_buf, pairs, ff.alpha);
                    } else {
                        kt->pointwise_mul_gf32(hi_buf, tw_buf, pairs, ff.alpha, ff.beta);
                    }
                    p = 0u;
                    for (uint32_t g = 0u; g < take; ++g) {
                        Elem* lo_p = a + static_cast<size_t>(blk_i + g) * step;
                        for (uint32_t i = 0u; i < half; ++i) {
                            lo_p[i] = static_cast<Elem>(lo_p[i] ^ hi_buf[p++]);
                        }
                    }
                }
                return;
            }
            for (uint32_t blk_i = g_lo; blk_i < g_hi; ++blk_i) {
                Elem* lo_p = a + static_cast<size_t>(blk_i) * step;
                Elem* hi_p = lo_p + half;
                if (tw == 0u) {
                    for (uint32_t i = 0u; i < half; ++i) hi_p[i] ^= lo_p[i];
                } else if (tw == 1u) {
                    for (uint32_t i = 0u; i < half; ++i) {
                        const Elem lo = lo_p[i];
                        const Elem hi = hi_p[i];
                        lo_p[i] = hi;
                        hi_p[i] = static_cast<Elem>(lo ^ hi);
                    }
                } else {
                    for (uint32_t i = 0u; i < half; ++i) {
                        const Elem lo = lo_p[i];
                        const Elem hi = static_cast<Elem>(lo ^ hi_p[i]);
                        hi_p[i] = hi;
                        lo_p[i] = static_cast<Elem>(lo ^ (hi != 0u ? ff.mul(hi, tw) : 0u));
                    }
                }
                if (blk_i + 1u < g_hi) {
                    tw ^= ctx.tw_diff[st][static_cast<uint32_t>(std::countr_zero(blk_i + 1u))];
                }
            }
        };
        if (can_par && num_grps >= 64u) {
            const uint32_t nt = std::min<uint32_t>(fft_cap, num_grps / 32u);
            (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                const uint32_t g_lo = static_cast<uint32_t>((static_cast<uint64_t>(num_grps) * tid) / nthr);
                const uint32_t g_hi = static_cast<uint32_t>((static_cast<uint64_t>(num_grps) * (tid + 1u)) / nthr);
                run_scalar_range(g_lo, g_hi);
            });
        } else {
            run_scalar_range(0u, num_grps);
        }
    }
}

inline void lch_fft_inplace_typed(const FastCantorCtx& ctx,
                                  uint8_t* buf,
                                  const ShardECKernelTable* kt = nullptr,
                                  PinnedThreadPool* pool = nullptr) noexcept {
    if (ctx.dim == 0u) return;
    if (ctx.f.sym_bytes == 1u) {
        lch_fft_inplace_specialized<8u>(ctx, buf, kt, pool);
    } else if (ctx.f.sym_bytes == 2u) {
        lch_fft_inplace_specialized<16u>(ctx, reinterpret_cast<uint16_t*>(buf), kt, pool);
    } else {
        lch_fft_inplace_specialized<32u>(ctx, reinterpret_cast<uint32_t*>(buf), kt, pool);
    }
}

inline void lch_ifft_inplace_typed(const FastCantorCtx& ctx,
                                   uint8_t* buf,
                                   const ShardECKernelTable* kt = nullptr,
                                   PinnedThreadPool* pool = nullptr) noexcept {
    if (ctx.dim == 0u) return;
    if (ctx.f.sym_bytes == 1u) {
        lch_ifft_inplace_specialized<8u>(ctx, buf, kt, pool);
    } else if (ctx.f.sym_bytes == 2u) {
        lch_ifft_inplace_specialized<16u>(ctx, reinterpret_cast<uint16_t*>(buf), kt, pool);
    } else {
        lch_ifft_inplace_specialized<32u>(ctx, reinterpret_cast<uint32_t*>(buf), kt, pool);
    }
}

// Non-inlined leaf wrapper confining `FastCantorCtx` (~2.4 KiB) to a single leaf stack frame
// so polynomial / Half-GCD / locator call chains never stack multiple `FastCantorCtx` copies.
CHEETAH_NOINLINE void run_fast_cantor_fft_leaf(const FieldOps& f,
                                               uint32_t dim,
                                               uint32_t shift_pt,
                                               uint8_t* buf,
                                               const ShardECKernelTable* kt,
                                               PinnedThreadPool* pool,
                                               bool inverse) noexcept {
    if (dim == 0u) return;
    FastCantorCtx ctx{};
    ctx.init(f, dim, shift_pt);
    if (inverse) {
        lch_ifft_inplace_typed(ctx, buf, kt, pool);
    } else {
        lch_fft_inplace_typed(ctx, buf, kt, pool);
    }
}

// 1T coset leaf evaluator sharing pre-initialized `base_ctx.tw_diff` (0 FastCantorCtx stack copy,
// 0 nested pool->dispatch_subset edge!).
CHEETAH_NOINLINE void run_fast_cantor_coset_leaf_1t(const FastCantorCtx& base_ctx,
                                                    uint32_t shift_pt,
                                                    uint8_t* buf,
                                                    const ShardECKernelTable* kt) noexcept {
    if (base_ctx.dim == 0u) return;
    uint32_t s_gamma[24]{};
    uint32_t cur_g = shift_pt;
    for (uint32_t s = 0u; s < base_ctx.dim; ++s) {
        s_gamma[s] = cur_g;
        cur_g = base_ctx.f.sq(cur_g) ^ cur_g;
    }
    if (base_ctx.f.sym_bytes == 1u) {
        lch_fft_inplace_specialized<8u, false>(base_ctx, buf, kt, nullptr, s_gamma);
    } else if (base_ctx.f.sym_bytes == 2u) {
        lch_fft_inplace_specialized<16u, false>(base_ctx, reinterpret_cast<uint16_t*>(buf), kt, nullptr, s_gamma);
    } else {
        lch_fft_inplace_specialized<32u, false>(base_ctx, reinterpret_cast<uint32_t*>(buf), kt, nullptr, s_gamma);
    }
}

// Compute the exact binary Laurent-division shifts {M - 2^j : sigma_{m,j} == 1, j < m}
// for s_m(X) = sum_{j=0}^m sigma_{m,j} X^{2^j} in O(m) bit ops (0 heap allocs!).
struct LaurentShifts {
    std::array<uint32_t, 25> shifts{};
    uint32_t count = 0u;

    static LaurentShifts compute(uint32_t m) noexcept {
        LaurentShifts out{};
        // Bitmask of active powers 2^j in s_k(X): s_0(X) = X^{2^0} => mask = 1u.
        // Recurrence s_{k+1}(X) = s_k(X)^2 ^ s_k(X) => mask ^= (mask << 1u)!
        uint32_t mask = 1u;
        for (uint32_t k = 0u; k < m; ++k) {
            mask ^= (mask << 1u);
        }
        const uint32_t M = uint32_t{1u} << m;
        // Iterate from highest j < m down to 0 so shifts (M - 2^j) are sorted ascending!
        for (uint32_t j = m; j > 0u; --j) {
            const uint32_t bit = j - 1u;
            if ((mask >> bit) & 1u) {
                out.shifts[out.count++] = M - (uint32_t{1u} << bit);
            }
        }
        return out;
    }
};

// ============================================================================
// Section 3: Zero-Allocation PolyArena, LCH-FFT Poly-Mul, Prefix-BM & Half-GCD
// ============================================================================

struct PolySpan {
    size_t off = 0u;
    size_t len = 0u;

    inline bool empty() const noexcept { return len == 0u; }
    inline int64_t deg() const noexcept { return static_cast<int64_t>(len) - 1; }
};

struct Mat2Span {
    PolySpan m00{};
    PolySpan m01{};
    PolySpan m10{};
    PolySpan m11{};
};

// Strictly caller-workspace-backed bump-and-compact polynomial arena (0 heap allocs!).
struct PolyArena {
    FieldOps f{};
    uint8_t* base = nullptr;
    size_t   cap_syms = 0u;
    size_t   top = 0u;
    bool     oom = false;

    void init(const FieldOps& field_ops, uint8_t* ptr, size_t byte_cap) noexcept {
        f = field_ops;
        base = ptr;
        cap_syms = (f.sym_bytes > 0u) ? (byte_cap / f.sym_bytes) : 0u;
        top = 0u;
        oom = false;
    }

    inline size_t mark() const noexcept { return top; }
    inline void restore(size_t m) noexcept { top = m; }

    inline uint8_t* ptr_of(size_t sym_off) const noexcept {
        return base + sym_off * f.sym_bytes;
    }

    inline uint32_t get(PolySpan p, size_t idx) const noexcept {
        return (idx < p.len) ? f.load_sym(base, p.off + idx) : 0u;
    }

    inline void set(PolySpan p, size_t idx, uint32_t v) const noexcept {
        f.store_sym(base, p.off + idx, v);
    }

    inline void xor_at(PolySpan p, size_t idx, uint32_t v) const noexcept {
        if (v != 0u) f.xor_sym(base, p.off + idx, v);
    }

    PolySpan alloc_zero(size_t len) noexcept {
        if (oom || len == 0u) return PolySpan{top, 0u};
        if (len > cap_syms - top) {
            oom = true;
            return PolySpan{0u, 0u};
        }
        const size_t off = top;
        top += len;
        std::memset(ptr_of(off), 0, len * f.sym_bytes);
        return PolySpan{off, len};
    }

    PolySpan alloc_uninit(size_t len) noexcept {
        if (oom || len == 0u) return PolySpan{top, 0u};
        if (len > cap_syms - top) {
            oom = true;
            return PolySpan{0u, 0u};
        }
        const size_t off = top;
        top += len;
        return PolySpan{off, len};
    }

    PolySpan trim(PolySpan p) const noexcept {
        while (p.len > 0u && get(p, p.len - 1u) == 0u) {
            --p.len;
        }
        return p;
    }

    PolySpan clone(PolySpan p) noexcept {
        p = trim(p);
        if (p.empty()) return PolySpan{top, 0u};
        PolySpan out = alloc_uninit(p.len);
        if (oom) return PolySpan{};
        std::memcpy(ptr_of(out.off), ptr_of(p.off), p.len * f.sym_bytes);
        return out;
    }

    PolySpan make_const(uint32_t c) noexcept {
        if (c == 0u) return PolySpan{top, 0u};
        PolySpan out = alloc_uninit(1u);
        if (!oom) set(out, 0u, c);
        return out;
    }

    PolySpan make_from_raw(const uint8_t* src, size_t len) noexcept {
        while (len > 0u && f.load_sym(src, len - 1u) == 0u) --len;
        if (len == 0u) return PolySpan{top, 0u};
        PolySpan out = alloc_uninit(len);
        if (oom) return PolySpan{};
        std::memcpy(ptr_of(out.off), src, len * f.sym_bytes);
        return out;
    }

    // Compact `p` down to `dst_mark` (requires dst_mark <= p.off or p.empty()).
    PolySpan compact_to(size_t dst_mark, PolySpan p) noexcept {
        p = trim(p);
        if (oom) return PolySpan{};
        if (p.empty()) {
            top = dst_mark;
            return PolySpan{dst_mark, 0u};
        }
        if (p.off != dst_mark) {
            std::memmove(ptr_of(dst_mark), ptr_of(p.off), p.len * f.sym_bytes);
        }
        top = dst_mark + p.len;
        return PolySpan{dst_mark, p.len};
    }

    // Compact 2 spans (requires dst_mark <= a.off <= b.off for non-empty spans).
    void compact_pair_to(size_t dst_mark, PolySpan& a, PolySpan& b) noexcept {
        a = trim(a);
        b = trim(b);
        if (oom) return;
        size_t cur = dst_mark;
        if (!a.empty()) {
            if (a.off != cur) std::memmove(ptr_of(cur), ptr_of(a.off), a.len * f.sym_bytes);
            a.off = cur;
            cur += a.len;
        } else {
            a.off = cur;
        }
        if (!b.empty()) {
            if (b.off != cur) std::memmove(ptr_of(cur), ptr_of(b.off), b.len * f.sym_bytes);
            b.off = cur;
            cur += b.len;
        } else {
            b.off = cur;
        }
        top = cur;
    }

    // Compact Mat2Span (requires dst_mark <= m00.off <= m01.off <= m10.off <= m11.off for non-empty).
    Mat2Span compact_mat2_to(size_t dst_mark, Mat2Span m) noexcept {
        PolySpan* ps[4] = {&m.m00, &m.m01, &m.m10, &m.m11};
        size_t cur = dst_mark;
        for (int i = 0; i < 4; ++i) {
            *ps[i] = trim(*ps[i]);
            if (oom) return Mat2Span{};
            if (!ps[i]->empty()) {
                if (ps[i]->off != cur) {
                    std::memmove(ptr_of(cur), ptr_of(ps[i]->off), ps[i]->len * f.sym_bytes);
                }
                ps[i]->off = cur;
                cur += ps[i]->len;
            } else {
                ps[i]->off = cur;
            }
        }
        top = cur;
        return m;
    }

    PolySpan add(PolySpan a, PolySpan b) noexcept {
        a = trim(a);
        b = trim(b);
        const size_t n = std::max(a.len, b.len);
        if (n == 0u) return PolySpan{top, 0u};
        PolySpan out = alloc_zero(n);
        if (oom) return PolySpan{};
        for (size_t i = 0u; i < a.len; ++i) set(out, i, get(a, i));
        for (size_t i = 0u; i < b.len; ++i) xor_at(out, i, get(b, i));
        out = trim(out);
        top = out.off + out.len;
        return out;
    }

    PolySpan scale(PolySpan a, uint32_t c) noexcept {
        a = trim(a);
        if (c == 0u || a.empty()) return PolySpan{top, 0u};
        if (c == 1u) return clone(a);
        PolySpan out = alloc_uninit(a.len);
        if (oom) return PolySpan{};
        for (size_t i = 0u; i < a.len; ++i) {
            set(out, i, f.mul(get(a, i), c));
        }
        return trim(out);
    }

    PolySpan shift_right(PolySpan a, size_t k) noexcept {
        a = trim(a);
        if (k == 0u) return clone(a);
        if (k >= a.len) return PolySpan{top, 0u};
        const size_t n = a.len - k;
        PolySpan out = alloc_uninit(n);
        if (oom) return PolySpan{};
        std::memcpy(ptr_of(out.off), ptr_of(a.off + k), n * f.sym_bytes);
        return trim(out);
    }

    PolySpan slice_low(PolySpan a, size_t max_len) noexcept {
        a = trim(a);
        const size_t n = std::min(a.len, max_len);
        if (n == 0u) return PolySpan{top, 0u};
        PolySpan out = alloc_uninit(n);
        if (oom) return PolySpan{};
        std::memcpy(ptr_of(out.off), ptr_of(a.off), n * f.sym_bytes);
        out = trim(out);
        top = out.off + out.len;
        return out;
    }

    PolySpan square_char2(PolySpan a) noexcept {
        a = trim(a);
        if (a.empty()) return PolySpan{top, 0u};
        const size_t n = 2u * a.len - 1u;
        PolySpan out = alloc_zero(n);
        if (oom) return PolySpan{};
        for (size_t i = 0u; i < a.len; ++i) {
            const uint32_t c = get(a, i);
            if (c != 0u) set(out, 2u * i, f.sq(c));
        }
        return trim(out);
    }

    uint32_t eval_horner(PolySpan p, uint32_t x) const noexcept {
        p = trim(p);
        uint32_t acc = 0u;
        for (size_t i = p.len; i > 0u; --i) {
            acc = f.mul(acc, x) ^ get(p, i - 1u);
        }
        return acc;
    }
};

// Strictly caller-workspace-backed FFT scratch (carved from Overlay 2.solv_fft_mul: 5 * align64(fft_sz * sb)).
struct FftMulScratch {
    FieldOps f{};
    uint8_t* buf[5]{};
    size_t   slot_syms = 0u;
    uint32_t max_cap = 256u;
    const ShardECKernelTable* kt = nullptr;
    PinnedThreadPool* pool = nullptr;

    void init(const FieldOps& field_ops,
              uint8_t* ptr,
              size_t slot_bytes_aligned,
              uint32_t fft_sz,
              const ShardECKernelTable* kernel_table = nullptr,
              PinnedThreadPool* thread_pool = nullptr) noexcept {
        f = field_ops;
        slot_syms = fft_sz;
        max_cap = field_ops.max_fft_cap();
        kt = kernel_table;
        pool = thread_pool;
        for (int i = 0; i < 5; ++i) {
            buf[i] = ptr + static_cast<size_t>(i) * slot_bytes_aligned;
        }
    }
};

template <uint8_t Bits>
inline void pointwise_mul_inplace_specialized(const FieldOps& f,
                                              uint8_t* dst,
                                              const uint8_t* src,
                                              uint32_t n,
                                              PinnedThreadPool* pool) noexcept {
    using Elem = typename FastField<Bits>::Elem;
    const FastField<Bits> ff = FastField<Bits>::from(f);
    Elem* a = reinterpret_cast<Elem*>(dst);
    const Elem* b = reinterpret_cast<const Elem*>(src);
    parallel_for_u32(n, 4096u, sizeof(Elem) * 4u, pool, [&](uint32_t lo, uint32_t hi) noexcept {
        for (uint32_t i = lo; i < hi; ++i) {
            const uint32_t va = a[i];
            const uint32_t vb = b[i];
            a[i] = static_cast<Elem>((va != 0u && vb != 0u) ? ff.mul(va, vb) : 0u);
        }
    });
}

inline void pointwise_mul_inplace_typed(const FieldOps& f,
                                        uint8_t* dst,
                                        const uint8_t* src,
                                        uint32_t n,
                                        const ShardECKernelTable* kt = nullptr,
                                        PinnedThreadPool* pool = nullptr) noexcept {
    if (n == 0u) return;
    if (kt != nullptr && (f.bits == 8u || std::endian::native == std::endian::little)) {
        // SIMD pointwise_mul is ~50-60x faster than scalar, so only dispatch to the
        // thread pool on large vectors (>= 32K elements / >= 256 KiB) to avoid wake overhead!
        if (f.bits == 8u) {
            auto* a = dst;
            const auto* b = src;
            parallel_for_u32(n, 32768u, size_t{1u}, pool, [&](uint32_t lo, uint32_t hi) noexcept {
                kt->pointwise_mul_gf8(a + lo, b + lo, static_cast<size_t>(hi - lo));
            });
            return;
        }
        if (f.bits == 16u) {
            auto* a = reinterpret_cast<uint16_t*>(dst);
            const auto* b = reinterpret_cast<const uint16_t*>(src);
            const uint8_t alpha = f.alpha;
            parallel_for_u32(n, 32768u, size_t{2u}, pool, [&](uint32_t lo, uint32_t hi) noexcept {
                kt->pointwise_mul_gf16(a + lo, b + lo, static_cast<size_t>(hi - lo), alpha);
            });
            return;
        }
        auto* a = reinterpret_cast<uint32_t*>(dst);
        const auto* b = reinterpret_cast<const uint32_t*>(src);
        const uint8_t alpha = f.alpha;
        const uint16_t beta = f.beta;
        parallel_for_u32(n, 16384u, size_t{4u}, pool, [&](uint32_t lo, uint32_t hi) noexcept {
            kt->pointwise_mul_gf32(a + lo, b + lo, static_cast<size_t>(hi - lo), alpha, beta);
        });
        return;
    }
    if (f.bits == 8u) {
        pointwise_mul_inplace_specialized<8u>(f, dst, src, n, pool);
    } else if (f.bits == 16u) {
        pointwise_mul_inplace_specialized<16u>(f, dst, src, n, pool);
    } else {
        pointwise_mul_inplace_specialized<32u>(f, dst, src, n, pool);
    }
}

PolySpan poly_mul_schoolbook(PolyArena& arena, PolySpan a, PolySpan b, size_t trunc_n = SIZE_MAX) noexcept {
    a = arena.trim(a);
    b = arena.trim(b);
    if (trunc_n < a.len) a = arena.trim(PolySpan{a.off, trunc_n});
    if (trunc_n < b.len) b = arena.trim(PolySpan{b.off, trunc_n});
    if (a.empty() || b.empty()) return PolySpan{arena.top, 0u};
    const size_t full_len = a.len + b.len - 1u;
    const size_t out_len = std::min(full_len, trunc_n);
    PolySpan out = arena.alloc_zero(out_len);
    if (arena.oom) return PolySpan{};
    const FieldOps& f = arena.f;
    for (size_t i = 0u; i < a.len; ++i) {
        const uint32_t ai = arena.get(a, i);
        if (ai == 0u) continue;
        const size_t j_lim = std::min(b.len, out_len - i);
        for (size_t j = 0u; j < j_lim; ++j) {
            const uint32_t bj = arena.get(b, j);
            if (bj != 0u) {
                arena.xor_at(out, i + j, f.mul(ai, bj));
            }
        }
    }
    out = arena.trim(out);
    arena.top = out.off + out.len;
    return out;
}

// Acquire `need_slots` (<= 8) strictly 64B-aligned size-`sz` FFT buffers WITHOUT EVER touching
// `fft.buf[2..4]` (which may hold live `erased_alphas` / `more_slots` / `v_par_cache` in Overlay 2!).
// First sub-slices `fft.buf[0..1]` (0 arena bytes); any remaining slots are carved from `PolyArena`
// ONLY if ample headroom exists (returning false otherwise for safe 2-buffer fallback).
struct TempFftSlots {
    uint8_t* ptr[8]{};
    size_t   arena_mark = 0u;
    bool     used_arena = false;

    bool acquire(PolyArena& arena,
                 const FftMulScratch& fft,
                 uint32_t sz,
                 uint32_t need_slots,
                 size_t reserve_extra_syms = 0u) noexcept {
        arena_mark = arena.mark();
        used_arena = false;
        const size_t sb = arena.f.sym_bytes;
        const size_t slot_bytes = (static_cast<size_t>(sz) * sb + size_t{63u}) & ~size_t{63u};
        const size_t fft_cap_bytes = fft.slot_syms * sb;
        const uint32_t per_buf = static_cast<uint32_t>(fft_cap_bytes / slot_bytes);
        uint32_t got = 0u;
        for (int b = 0; b < 2 && got < need_slots; ++b) {
            for (uint32_t k = 0u; k < per_buf && got < need_slots; ++k) {
                ptr[got++] = fft.buf[b] + static_cast<size_t>(k) * slot_bytes;
            }
        }
        if (got == need_slots) return true;

        const uint32_t rem = need_slots - got;
        const size_t slot_syms_al = slot_bytes / sb;
        const size_t al_syms = size_t{64u} / sb;
        const size_t aligned_top = (arena.top + al_syms - 1u) & ~(al_syms - 1u);
        if (arena.oom || aligned_top > arena.cap_syms) return false;
        const size_t pad_syms = aligned_top - arena.top;
        const size_t need_arena = pad_syms + static_cast<size_t>(rem) * slot_syms_al;
        if (need_arena > arena.cap_syms - arena.top ||
            reserve_extra_syms > (arena.cap_syms - arena.top) - need_arena) {
            return false;
        }
        (void)arena.alloc_uninit(need_arena);
        if (arena.oom) {
            arena.restore(arena_mark);
            return false;
        }
        used_arena = true;
        uint8_t* p = arena.ptr_of(aligned_top);
        for (uint32_t k = 0u; k < rem; ++k) {
            ptr[got++] = p + static_cast<size_t>(k) * slot_bytes;
        }
        return true;
    }

    void release(PolyArena& arena) noexcept {
        if (used_arena) {
            arena.restore(arena_mark);
            used_arena = false;
        }
    }
};

// Universal Cantor LCH-FFT polynomial multiplication (strictly `fft.buf[0..1]` + `PolyArena`!):
//   - `full_len <= cap`: 3-transform single LCH-FFT strictly in `fft.buf[0..1]`.
//   - `cap < full_len <= 2*cap`: pure-strided `y = x^2` (IACR 2026/1588 Thm. 1, K = F):
//     4 forward + 2 inverse size-`cap` transforms (1.67x fewer than 2x2 blocked chunks!) when
//     3 temporary `PolyArena` slots fit; otherwise safe 2-buffer blocked chunk fallback.
PolySpan poly_mul_lch(PolyArena& arena,
                      FftMulScratch& fft,
                      PolySpan a,
                      PolySpan b,
                      bool use_fft,
                      size_t trunc_n = SIZE_MAX) noexcept {
    a = arena.trim(a);
    b = arena.trim(b);
    if (trunc_n < a.len) a = arena.trim(PolySpan{a.off, trunc_n});
    if (trunc_n < b.len) b = arena.trim(PolySpan{b.off, trunc_n});
    if (a.empty() || b.empty()) return PolySpan{arena.top, 0u};
    const size_t full_len = a.len + b.len - 1u;
    const size_t out_len = std::min(full_len, trunc_n);
    if (!use_fft || std::min(a.len, b.len) <= 16u || out_len <= 32u) {
        return poly_mul_schoolbook(arena, a, b, trunc_n);
    }

    const FieldOps& f = arena.f;
    const size_t sb = f.sym_bytes;
    const uint32_t cap = std::min<uint32_t>(fft.max_cap, static_cast<uint32_t>(fft.slot_syms));

    if (full_len <= cap) {
        const uint32_t sz = next_pow2_u32(static_cast<uint32_t>(full_len));
        const uint32_t dim = log2_pow2_u32(sz);

        uint8_t* ea = fft.buf[0];
        uint8_t* eb = fft.buf[1];
        std::memcpy(ea, arena.ptr_of(a.off), a.len * sb);
        if (sz > a.len) std::memset(ea + a.len * sb, 0, (sz - a.len) * sb);
        monomial_to_cantor_inplace_typed(f, ea, sz, fft.kt, fft.pool);
        run_fast_cantor_fft_leaf(f, dim, 0u, ea, fft.kt, fft.pool, false);

        std::memcpy(eb, arena.ptr_of(b.off), b.len * sb);
        if (sz > b.len) std::memset(eb + b.len * sb, 0, (sz - b.len) * sb);
        monomial_to_cantor_inplace_typed(f, eb, sz, fft.kt, fft.pool);
        run_fast_cantor_fft_leaf(f, dim, 0u, eb, fft.kt, fft.pool, false);

        pointwise_mul_inplace_typed(f, ea, eb, sz, fft.kt, fft.pool);
        run_fast_cantor_fft_leaf(f, dim, 0u, ea, fft.kt, fft.pool, true);
        cantor_to_monomial_inplace_typed(f, ea, sz, fft.kt, fft.pool);

        size_t trimmed = out_len;
        while (trimmed > 0u && f.load_sym(ea, trimmed - 1u) == 0u) --trimmed;
        if (trimmed == 0u) return PolySpan{arena.top, 0u};
        PolySpan out = arena.alloc_uninit(trimmed);
        if (arena.oom) return PolySpan{};
        std::memcpy(arena.ptr_of(out.off), ea, trimmed * sb);
        return out;
    }

    // Pure-strided `y = x^2` LCH multiplication for `cap < full_len <= 2 * cap`:
    //   a(x) = a0(x^2) + x*a1(x^2), b(x) = b0(x^2) + x*b1(x^2),
    //   c0(y) = a0*b0 + y*(a1*b1),  c1(y) = a0*b1 + a1*b0, both deg_y < cap!
    // Uses 4 forward + 2 inverse size-`cap` transforms (vs 10 in 2x2 blocked chunks).
    if (full_len <= size_t{2u} * cap) {
        const size_t m0 = arena.mark();
        if (!arena.oom && out_len <= arena.cap_syms - arena.top) {
            PolySpan out = arena.alloc_uninit(out_len);
            TempFftSlots slots{};
            if (!arena.oom && slots.acquire(arena, fft, cap, 5u, 0u)) {
                uint8_t* fb0 = slots.ptr[0];
                uint8_t* fb1 = slots.ptr[1];
                uint8_t* pa0 = slots.ptr[2];
                uint8_t* pa1 = slots.ptr[3];
                uint8_t* pt  = slots.ptr[4];
                const size_t cap_bytes = static_cast<size_t>(cap) * sb;

                const size_t a0_len = (a.len + 1u) >> 1u;
                const size_t a1_len = a.len >> 1u;
                const size_t b0_len = (b.len + 1u) >> 1u;
                const size_t b1_len = b.len >> 1u;
                for (size_t j = 0u; j < a0_len; ++j) f.store_sym(pa0, j, arena.get(a, 2u * j));
                if (cap > a0_len) std::memset(pa0 + a0_len * sb, 0, (cap - a0_len) * sb);
                for (size_t j = 0u; j < a1_len; ++j) f.store_sym(pa1, j, arena.get(a, 2u * j + 1u));
                if (cap > a1_len) std::memset(pa1 + a1_len * sb, 0, (cap - a1_len) * sb);
                for (size_t j = 0u; j < b0_len; ++j) f.store_sym(fb0, j, arena.get(b, 2u * j));
                if (cap > b0_len) std::memset(fb0 + b0_len * sb, 0, (cap - b0_len) * sb);
                for (size_t j = 0u; j < b1_len; ++j) f.store_sym(fb1, j, arena.get(b, 2u * j + 1u));
                if (cap > b1_len) std::memset(fb1 + b1_len * sb, 0, (cap - b1_len) * sb);

                const uint32_t cap_dim = log2_pow2_u32(cap);
                monomial_to_cantor_inplace_typed(f, pa0, cap, fft.kt, fft.pool);
                run_fast_cantor_fft_leaf(f, cap_dim, 0u, pa0, fft.kt, fft.pool, false);
                monomial_to_cantor_inplace_typed(f, pa1, cap, fft.kt, fft.pool);
                run_fast_cantor_fft_leaf(f, cap_dim, 0u, pa1, fft.kt, fft.pool, false);
                monomial_to_cantor_inplace_typed(f, fb0, cap, fft.kt, fft.pool);
                run_fast_cantor_fft_leaf(f, cap_dim, 0u, fb0, fft.kt, fft.pool, false);
                monomial_to_cantor_inplace_typed(f, fb1, cap, fft.kt, fft.pool);
                run_fast_cantor_fft_leaf(f, cap_dim, 0u, fb1, fft.kt, fft.pool, false);

                // PT = A0*B0; FB0 = A1*B0; PA0 = A0*B1 ^ A1*B0 (C1!); PA1 = omega_i * A1*B1; PT ^= PA1 (C0!)
                parallel_memcpy_slab(pt, pa0, cap_bytes, fft.pool);
                pointwise_mul_inplace_typed(f, pt, fb0, cap, fft.kt, fft.pool);
                pointwise_mul_inplace_typed(f, fb0, pa1, cap, fft.kt, fft.pool);
                pointwise_mul_inplace_typed(f, pa0, fb1, cap, fft.kt, fft.pool);
                xor_bytes_fast(pa0, fb0, cap_bytes, fft.kt, fft.pool);
                pointwise_mul_inplace_typed(f, pa1, fb1, cap, fft.kt, fft.pool);
                parallel_for_u32(cap, 32768u, sb, fft.pool, [&](uint32_t lo, uint32_t hi) noexcept {
                    for (uint32_t i = lo; i < hi; ++i) {
                        f.store_sym(fb0, i, cantor_point(f.bits, i));
                    }
                });
                pointwise_mul_inplace_typed(f, pa1, fb0, cap, fft.kt, fft.pool);
                xor_bytes_fast(pt, pa1, cap_bytes, fft.kt, fft.pool);

                run_fast_cantor_fft_leaf(f, cap_dim, 0u, pt, fft.kt, fft.pool, true);
                cantor_to_monomial_inplace_typed(f, pt, cap, fft.kt, fft.pool);
                run_fast_cantor_fft_leaf(f, cap_dim, 0u, pa0, fft.kt, fft.pool, true);
                cantor_to_monomial_inplace_typed(f, pa0, cap, fft.kt, fft.pool);

                const size_t c0_lim = (out_len + 1u) >> 1u;
                const size_t c1_lim = out_len >> 1u;
                for (size_t j = 0u; j < c0_lim; ++j) arena.set(out, 2u * j, f.load_sym(pt, j));
                for (size_t j = 0u; j < c1_lim; ++j) arena.set(out, 2u * j + 1u, f.load_sym(pa0, j));

                slots.release(arena);
                out = arena.trim(out);
                arena.top = out.off + out.len;
                return out;
            }
            arena.restore(m0);
        }
    }

    // Blocked chunked convolution fallback: strictly 2 size-cap in-place FFT buffers (`ea`, `eb`)!
    const uint32_t B = cap >> 1u;
    const uint32_t n_a = static_cast<uint32_t>((a.len + B - 1u) / B);
    const uint32_t n_b = static_cast<uint32_t>((b.len + B - 1u) / B);
    const uint32_t cap_blk_dim = log2_pow2_u32(cap);

    PolySpan out = arena.alloc_zero(out_len);
    if (arena.oom) return PolySpan{};
    uint8_t* ea = fft.buf[0];
    uint8_t* eb = fft.buf[1];

    for (uint32_t i = 0u; i < n_a; ++i) {
        if (static_cast<size_t>(i) * B >= out_len) break;
        const size_t lo_a = static_cast<size_t>(i) * B;
        const size_t cnt_a = std::min<size_t>(B, a.len - lo_a);
        std::memcpy(ea, arena.ptr_of(a.off + lo_a), cnt_a * sb);
        std::memset(ea + cnt_a * sb, 0, (cap - cnt_a) * sb);
        monomial_to_cantor_inplace_typed(f, ea, cap, fft.kt, fft.pool);
        run_fast_cantor_fft_leaf(f, cap_blk_dim, 0u, ea, fft.kt, fft.pool, false);

        for (uint32_t j = 0u; j < n_b; ++j) {
            const size_t base_pos = static_cast<size_t>(i + j) * B;
            if (base_pos >= out_len) continue;
            const size_t lo_b = static_cast<size_t>(j) * B;
            const size_t cnt_b = std::min<size_t>(B, b.len - lo_b);
            std::memcpy(eb, arena.ptr_of(b.off + lo_b), cnt_b * sb);
            std::memset(eb + cnt_b * sb, 0, (cap - cnt_b) * sb);
            monomial_to_cantor_inplace_typed(f, eb, cap, fft.kt, fft.pool);
            run_fast_cantor_fft_leaf(f, cap_blk_dim, 0u, eb, fft.kt, fft.pool, false);

            pointwise_mul_inplace_typed(f, eb, ea, cap, fft.kt, fft.pool);
            run_fast_cantor_fft_leaf(f, cap_blk_dim, 0u, eb, fft.kt, fft.pool, true);
            cantor_to_monomial_inplace_typed(f, eb, cap, fft.kt, fft.pool);

            const size_t lim = std::min<size_t>(size_t{2u} * B - 1u, out_len - base_pos);
            for (size_t k = 0u; k < lim; ++k) {
                const uint32_t v = f.load_sym(eb, k);
                if (v != 0u) arena.xor_at(out, base_pos + k, v);
            }
        }
    }
    out = arena.trim(out);
    arena.top = out.off + out.len;
    return out;
}

// Schoolbook polynomial divmod in PolyArena. Compacted to `dst_mark` on return.
void poly_divmod_schoolbook(PolyArena& arena,
                            PolySpan a,
                            PolySpan b,
                            PolySpan& out_q,
                            PolySpan& out_r) noexcept {
    const size_t m0 = arena.mark();
    PolySpan r = arena.clone(a);
    b = arena.trim(b);
    if (arena.oom || b.empty()) {
        out_q = PolySpan{};
        out_r = PolySpan{};
        return;
    }
    const size_t db = b.len - 1u;
    if (r.len <= db) {
        out_q = PolySpan{m0, 0u};
        out_r = arena.compact_to(m0, r);
        return;
    }
    const FieldOps& f = arena.f;
    const uint32_t inv_lb = f.inv(arena.get(b, db));
    PolySpan q = arena.alloc_zero(r.len - db);
    if (arena.oom) return;

    while (r.len > db) {
        const size_t dr = r.len - 1u;
        const uint32_t coef = f.mul(arena.get(r, dr), inv_lb);
        const size_t sh = dr - db;
        arena.set(q, sh, coef);
        for (size_t j = 0u; j <= db; ++j) {
            const uint32_t bj = arena.get(b, j);
            if (bj != 0u) {
                arena.xor_at(r, sh + j, f.mul(coef, bj));
            }
        }
        r = arena.trim(r);
    }
    // Note: r was allocated BEFORE q! Swap-compact cleanly via temp or allocate q first!
    // Wait: copy q above r, or allocate q BEFORE r so q.off < r.off!
    // Let's preserve strict ascending order by copying r after q cleanly:
    PolySpan q_tr = arena.trim(q);
    PolySpan r_tr = arena.trim(r);
    // Since r.off == m0 and q.off >= m0 + original_r.len, move q to m0 + r_tr.len? No, just copy r_tr after q_tr!
    PolySpan r_copy = arena.clone(r_tr);
    arena.compact_pair_to(m0, q_tr, r_copy);
    out_q = q_tr;
    out_r = r_copy;
}

// Characteristic-2 Newton-reciprocal fast polynomial division:
//   g_{2k} = (rev(b) mod x^{2k}) * g_k(x)^2 mod x^{2k}  (1 poly mul per doubling step!)
//   r = a[:db] ^ (q * b[:db])[:db]  (half-width remainder!)
void poly_divmod_newton(PolyArena& arena,
                        FftMulScratch& fft,
                        PolySpan a,
                        PolySpan b,
                        bool use_fft,
                        PolySpan& out_q,
                        PolySpan& out_r) noexcept {
    a = arena.trim(a);
    b = arena.trim(b);
    if (arena.oom || b.empty()) {
        out_q = PolySpan{};
        out_r = PolySpan{};
        return;
    }
    const size_t m0 = arena.mark();
    if (a.len < b.len) {
        out_q = PolySpan{m0, 0u};
        out_r = arena.clone(a);
        return;
    }
    const size_t da = a.len - 1u;
    const size_t db = b.len - 1u;
    const size_t q_len = da - db + 1u;
    if (!use_fft || q_len < kHgcdLeafDeg || db < kHgcdLeafDeg) {
        poly_divmod_schoolbook(arena, a, b, out_q, out_r);
        return;
    }

    const FieldOps& f = arena.f;
    // Build rev_a[0..q_len-1] and rev_b[0..min(q_len, db+1)-1]
    PolySpan rev_a = arena.alloc_uninit(q_len);
    const size_t rb_len = std::min(q_len, db + 1u);
    PolySpan rev_b = arena.alloc_uninit(rb_len);
    if (arena.oom) return;
    for (size_t i = 0u; i < q_len; ++i) arena.set(rev_a, i, arena.get(a, da - i));
    for (size_t i = 0u; i < rb_len; ++i) arena.set(rev_b, i, arena.get(b, db - i));

    const size_t g_mark = arena.mark();
    PolySpan g = arena.make_const(f.inv(arena.get(rev_b, 0u)));
    size_t k = 1u;
    while (k < q_len && !arena.oom) {
        const size_t k2 = std::min(2u * k, q_len);
        const size_t g_sq_len = std::min(k2, 2u * g.len - 1u);
        PolySpan g_sq = arena.alloc_zero(g_sq_len);
        if (arena.oom) return;
        for (size_t i = 0u; i < g.len; ++i) {
            const size_t idx = 2u * i;
            if (idx >= g_sq_len) break;
            const uint32_t gi = arena.get(g, i);
            if (gi != 0u) arena.set(g_sq, idx, f.sq(gi));
        }
        // Release old g immediately by compacting g_sq down to g_mark!
        g_sq = arena.compact_to(g_mark, g_sq);
        const PolySpan rb_slice{rev_b.off, std::min(k2, rev_b.len)};
        PolySpan g_new = poly_mul_lch(arena, fft, rb_slice, g_sq, true, k2);
        g = arena.compact_to(g_mark, g_new);
        k = k2;
    }

    // Compute rev_q = rev_a * g mod x^{q_len}, then reverse into q at m0!
    PolySpan rev_q = poly_mul_lch(arena, fft, rev_a, g, true, q_len);
    if (arena.oom) return;
    // Reverse rev_q into fresh q right above rev_q, then compact q down to m0!
    PolySpan q_tmp = arena.alloc_zero(q_len);
    if (arena.oom) return;
    const size_t rq_lim = std::min(rev_q.len, q_len);
    for (size_t i = 0u; i < rq_lim; ++i) {
        arena.set(q_tmp, q_len - 1u - i, arena.get(rev_q, i));
    }
    PolySpan q = arena.compact_to(m0, q_tmp);

    // Half-width remainder: r = a[:db] ^ (q * b[:db])[:db]
    const size_t r_mark = arena.mark();
    const PolySpan b_lo{b.off, db};
    PolySpan qb_lo = poly_mul_lch(arena, fft, q, b_lo, true, db);
    if (arena.oom) return;
    PolySpan r_tmp = arena.alloc_zero(db);
    if (arena.oom) return;
    const size_t a_lim = std::min(a.len, db);
    for (size_t i = 0u; i < a_lim; ++i) arena.set(r_tmp, i, arena.get(a, i));
    const size_t qb_lim = std::min(qb_lo.len, db);
    for (size_t i = 0u; i < qb_lim; ++i) arena.xor_at(r_tmp, i, arena.get(qb_lo, i));
    PolySpan r = arena.compact_to(r_mark, r_tmp);

    out_q = q;
    out_r = r;
}

PolySpan poly_gcd(PolyArena& arena, PolySpan a, PolySpan b) noexcept {
    const size_t m0 = arena.mark();
    PolySpan r0 = arena.clone(a);
    PolySpan r1 = arena.clone(b);
    while (!r1.empty() && !arena.oom) {
        PolySpan q{}, r2{};
        poly_divmod_schoolbook(arena, r0, r1, q, r2);
        // Move (r1, r2) down to m0: r1.off <= r2.off always!
        r0 = r1;
        r1 = r2;
        arena.compact_pair_to(m0, r0, r1);
    }
    if (arena.oom || r0.empty()) return PolySpan{m0, 0u};
    const uint32_t inv_lead = arena.f.inv(arena.get(r0, r0.len - 1u));
    if (inv_lead != 1u) {
        for (size_t i = 0u; i < r0.len; ++i) {
            arena.set(r0, i, arena.f.mul(arena.get(r0, i), inv_lead));
        }
    }
    return arena.compact_to(m0, r0);
}

// Balanced binary product tree for Gamma(z) = prod_{a != 0} (1 + a*z) in O(s log^2 s) (0 heap allocs!).
// Uses a flat level-by-level layout inside PolyArena (total size at each level <= s + num_polys <= 2s)!
PolySpan build_gamma_product_tree(PolyArena& arena,
                                  FftMulScratch& fft,
                                  const uint32_t* erased_alphas,
                                  uint32_t s,
                                  bool use_fft) noexcept {
    const size_t m0 = arena.mark();
    // Collect nonzero erased alphas into consecutive degree-1 polynomials [1, a] at m0!
    uint32_t nz_cnt = 0u;
    for (uint32_t i = 0u; i < s; ++i) {
        if (erased_alphas[i] != 0u) ++nz_cnt;
    }
    if (nz_cnt == 0u) {
        return arena.make_const(1u);
    }
    // We store each level as packed polynomials of exact uniform stride `stride = step + 1`,
    // where `step` doubles each round (1 -> 2 -> 4 -> ...).
    // At level L, there are `cnt` polynomials, each stored in `slot_len = min(step + 1, nz_cnt + 1)`
    // (Wait: exact lengths vary only for the last odd polynomial! Track `cur_cnt` and exact
    // `cur_len_last` so ALL other polynomials have exact degree `step`!).
    // Even simpler: compute level-by-level into `next_mark`, then compact `next_level` down to `m0`!
    // Total memory at any time: cur_level (<= nz_cnt + cur_cnt <= 2*nz_cnt) + next_level (<= 2*nz_cnt)!
    // Fits trivially in <= 4*s <= 4*R inside PolyArena!
    PolySpan cur_buf = arena.alloc_uninit(size_t{2u} * nz_cnt);
    if (arena.oom) return PolySpan{};
    uint32_t pos = 0u;
    for (uint32_t i = 0u; i < s; ++i) {
        if (erased_alphas[i] != 0u) {
            arena.set(cur_buf, size_t{2u} * pos, 1u);
            arena.set(cur_buf, size_t{2u} * pos + 1u, erased_alphas[i]);
            ++pos;
        }
    }

    uint32_t cur_cnt = nz_cnt;
    size_t   reg_deg = 1u;   // Degree of every polynomial 0 .. cur_cnt - 2
    size_t   last_deg = 1u;  // Degree of polynomial cur_cnt - 1 (<= reg_deg)

    while (cur_cnt > 1u && !arena.oom) {
        const size_t reg_len = reg_deg + 1u;
        const uint32_t nxt_cnt = (cur_cnt + 1u) >> 1u;
        const size_t nxt_reg_deg = reg_deg * 2u;
        const size_t nxt_reg_len = nxt_reg_deg + 1u;
        const size_t nxt_last_deg =
            ((cur_cnt & 1u) == 0u) ? (reg_deg + last_deg) : last_deg;
        const size_t nxt_last_len = nxt_last_deg + 1u;
        const size_t nxt_total =
            static_cast<size_t>(nxt_cnt - 1u) * nxt_reg_len + nxt_last_len;

        PolySpan nxt_buf = arena.alloc_zero(nxt_total);
        if (arena.oom) return PolySpan{};

        for (uint32_t pair = 0u; pair < (cur_cnt >> 1u); ++pair) {
            const size_t off_a = cur_buf.off + static_cast<size_t>(2u * pair) * reg_len;
            const size_t off_b = cur_buf.off + static_cast<size_t>(2u * pair + 1u) * reg_len;
            const size_t deg_b = (2u * pair + 1u == cur_cnt - 1u) ? last_deg : reg_deg;
            const size_t dst_off = nxt_buf.off + static_cast<size_t>(pair) * nxt_reg_len;
            const size_t sb = arena.f.sym_bytes;

            // Unit-constant factorization:
            //   (1 + z*A(z)) * (1 + z*B(z)) = 1 + z*(A(z) ^ B(z)) ^ z^2*(A(z)*B(z))
            // Halves dyadic FFT size at every power-of-two level (e.g. deg=128: 512 -> 256) with 0 extra scratch!
            arena.set(PolySpan{dst_off, 1u}, 0u, 1u);
            const PolySpan span_a = (reg_deg > 0u) ? arena.trim(PolySpan{off_a + 1u, reg_deg}) : PolySpan{off_a, 0u};
            const PolySpan span_b = (deg_b > 0u) ? arena.trim(PolySpan{off_b + 1u, deg_b}) : PolySpan{off_b, 0u};
            if (!span_a.empty()) {
                std::memcpy(arena.ptr_of(dst_off + 1u), arena.ptr_of(span_a.off), span_a.len * sb);
            }
            if (!span_b.empty()) {
                uint8_t* dst_b = arena.ptr_of(dst_off + 1u);
                const uint8_t* src_b = arena.ptr_of(span_b.off);
                const size_t b_bytes = span_b.len * sb;
                for (size_t bi = 0u; bi < b_bytes; ++bi) dst_b[bi] ^= src_b[bi];
            }
            if (!span_a.empty() && !span_b.empty()) {
                const size_t tmp_m = arena.mark();
                PolySpan prod = poly_mul_lch(
                    arena, fft, span_a, span_b,
                    use_fft && (std::min(span_a.len, span_b.len) > 16u));
                if (arena.oom) return PolySpan{};
                if (!prod.empty()) {
                    uint8_t* dst_p = arena.ptr_of(dst_off + 2u);
                    const uint8_t* src_p = arena.ptr_of(prod.off);
                    const size_t p_bytes = prod.len * sb;
                    for (size_t pi = 0u; pi < p_bytes; ++pi) dst_p[pi] ^= src_p[pi];
                }
                arena.restore(tmp_m);
            }
        }
        if ((cur_cnt & 1u) != 0u) {
            const size_t src_off = cur_buf.off + static_cast<size_t>(cur_cnt - 1u) * reg_len;
            const size_t dst_off = static_cast<size_t>(nxt_cnt - 1u) * nxt_reg_len;
            std::memcpy(arena.ptr_of(nxt_buf.off + dst_off),
                        arena.ptr_of(src_off),
                        nxt_last_len * arena.f.sym_bytes);
        }
        // Compact nxt_buf down to m0!
        if (nxt_buf.off != m0) {
            std::memmove(arena.ptr_of(m0), arena.ptr_of(nxt_buf.off),
                         nxt_total * arena.f.sym_bytes);
        }
        cur_buf = PolySpan{m0, nxt_total};
        arena.top = m0 + nxt_total;
        cur_cnt = nxt_cnt;
        reg_deg = nxt_reg_deg;
        last_deg = nxt_last_deg;
    }
    return arena.trim(cur_buf);
}

// Tier 1: O(1) closed-form forward monic locator tilde_Lambda(X) for e <= 2.
// Writes monic polynomial [c0, ..., c_{L-1}, 1] into PolyArena; returns true if solved.
bool closed_form_small_errors(PolyArena& arena,
                              const uint8_t* T_raw,
                              uint32_t R_prime,
                              PolySpan& out_tlam) noexcept {
    const FieldOps& f = arena.f;
    bool all_zero = true;
    for (uint32_t i = 0u; i < R_prime; ++i) {
        if (f.load_sym(T_raw, i) != 0u) {
            all_zero = false;
            break;
        }
    }
    if (all_zero) {
        out_tlam = arena.make_const(1u);
        return true;
    }
    if (R_prime < 2u) return false;

    const uint32_t T0 = f.load_sym(T_raw, 0u);
    const uint32_t T1 = f.load_sym(T_raw, 1u);

    // Try e = 1:
    if (T0 != 0u) {
        bool rest_zero = true;
        for (uint32_t t = 1u; t < R_prime; ++t) {
            if (f.load_sym(T_raw, t) != 0u) {
                rest_zero = false;
                break;
            }
        }
        if (rest_zero) {
            out_tlam = arena.alloc_zero(2u);
            if (!arena.oom) arena.set(out_tlam, 1u, 1u);
            return !arena.oom;
        }
        if (T1 != 0u) {
            const uint32_t x1 = f.div(T1, T0);
            bool ok = true;
            for (uint32_t t = 2u; t < R_prime; ++t) {
                if (f.load_sym(T_raw, t) != f.mul(x1, f.load_sym(T_raw, t - 1u))) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                out_tlam = arena.alloc_uninit(2u);
                if (!arena.oom) {
                    arena.set(out_tlam, 0u, x1);
                    arena.set(out_tlam, 1u, 1u);
                }
                return !arena.oom;
            }
        }
    }

    if (R_prime < 4u) return false;

    // Try e = 2 (unified Delta_2 != 0 handles alpha_0 = 0 AND A == B -> T0 == 0!):
    const uint32_t T2 = f.load_sym(T_raw, 2u);
    const uint32_t T3 = f.load_sym(T_raw, 3u);
    const uint32_t det2 = f.mul(T0, T2) ^ f.sq(T1);
    if (det2 != 0u) {
        const uint32_t l1 = f.div(f.mul(T0, T3) ^ f.mul(T1, T2), det2);
        const uint32_t l2 = f.div(f.mul(T1, T3) ^ f.sq(T2), det2);
        bool ok = true;
        for (uint32_t t = 2u; t < R_prime; ++t) {
            const uint32_t lhs = f.load_sym(T_raw, t) ^
                                 f.mul(l1, f.load_sym(T_raw, t - 1u)) ^
                                 f.mul(l2, f.load_sym(T_raw, t - 2u));
            if (lhs != 0u) {
                ok = false;
                break;
            }
        }
        if (ok) {
            out_tlam = arena.alloc_uninit(3u);
            if (!arena.oom) {
                arena.set(out_tlam, 0u, l2);
                arena.set(out_tlam, 1u, l1);
                arena.set(out_tlam, 2u, 1u);
            }
            return !arena.oom;
        }
    }
    return false;
}

// Convert BM / Half-GCD connection polynomial (L, C) to forward monic locator tilde_Lambda(X) = X^L C(1/X).
PolySpan forward_locator_from_bm(PolyArena& arena, uint32_t L, PolySpan C) noexcept {
    PolySpan out = arena.alloc_zero(static_cast<size_t>(L) + 1u);
    if (arena.oom) return PolySpan{};
    const size_t lim = std::min<size_t>(static_cast<size_t>(L) + 1u, C.len);
    for (size_t k = 0u; k < lim; ++k) {
        arena.set(out, L - k, arena.get(C, k));
    }
    return out;
}

// Resumable scalar Berlekamp-Massey state backed strictly by PolyArena (ZERO large stack arrays!).
struct BmArenaState {
    PolySpan C{};
    PolySpan B{};
    PolySpan T_tmp{};
    uint32_t c_len = 1u;
    uint32_t b_len = 1u;
    uint32_t L = 0u;
    uint32_t m = 1u;
    uint32_t b_val = 1u;
    uint32_t i_cur = 0u;
    uint32_t cap = 0u;

    bool init(PolyArena& arena, uint32_t max_n) noexcept {
        cap = max_n + 2u;
        C = arena.alloc_zero(cap);
        B = arena.alloc_zero(cap);
        T_tmp = arena.alloc_zero(cap);
        if (arena.oom) return false;
        arena.set(C, 0u, 1u);
        arena.set(B, 0u, 1u);
        c_len = 1u;
        b_len = 1u;
        L = 0u;
        m = 1u;
        b_val = 1u;
        i_cur = 0u;
        return true;
    }
};

CHEETAH_NOINLINE void run_bm_gf16_kernel_with_scratch(const ShardECKernelTable* kt,
                                                      uint16_t* C,
                                                      uint16_t* B,
                                                      BmArenaState& st,
                                                      const uint16_t* S,
                                                      uint32_t n_target,
                                                      uint8_t alpha) noexcept {
    alignas(64) uint8_t bm_planar_scratch[6u * 640u];
    kt->berlekamp_massey_gf16(C, B, st.c_len, st.b_len, st.L, st.m, st.b_val, st.i_cur,
                              S, n_target, alpha, bm_planar_scratch);
}

template <uint8_t Bits>
void bm_advance_specialized(PolyArena& arena,
                            BmArenaState& st,
                            const uint8_t* S_raw,
                            uint32_t n_target,
                            const ShardECKernelTable* kt = nullptr,
                            const uint8_t* S_rev_raw = nullptr,
                            uint32_t s_rev_len = 0u) noexcept {
    using Elem = typename FastField<Bits>::Elem;
    const FastField<Bits> ff = FastField<Bits>::from(arena.f);
    const Elem* S = reinterpret_cast<const Elem*>(S_raw);
    const Elem* S_rev = reinterpret_cast<const Elem*>(S_rev_raw);
    Elem* C = reinterpret_cast<Elem*>(arena.ptr_of(st.C.off));
    Elem* B = reinterpret_cast<Elem*>(arena.ptr_of(st.B.off));
    Elem* T_tmp = reinterpret_cast<Elem*>(arena.ptr_of(st.T_tmp.off));

    if constexpr (Bits == 16u) {
        if (n_target <= 512u && st.c_len <= 513u && st.b_len <= 513u &&
            kt != nullptr && kt->berlekamp_massey_gf16 != nullptr) {
            run_bm_gf16_kernel_with_scratch(kt, C, B, st, S, n_target, ff.alpha);
            return;
        }
    }

    uint32_t c_len = st.c_len;
    uint32_t b_len = st.b_len;
    uint32_t L = st.L;
    uint32_t m = st.m;
    uint32_t b_val = st.b_val;

    for (uint32_t i = st.i_cur; i < n_target; ++i) {
        uint32_t d = S[i];
        if constexpr (Bits == 8u) {
            if (c_len >= 33u && kt != nullptr && kt->bm_dot_gf8 != nullptr && S_rev != nullptr) {
                d ^= kt->bm_dot_gf8(C + 1u, S_rev + (s_rev_len - i), c_len - 1u);
            } else {
                for (uint32_t j = 1u; j < c_len; ++j) {
                    const uint32_t cj = C[j];
                    if (cj != 0u) {
                        const uint32_t sij = S[i - j];
                        if (sij != 0u) d ^= ff.mul(cj, sij);
                    }
                }
            }
        } else if constexpr (Bits == 16u) {
            if (c_len >= 17u && kt != nullptr && kt->bm_dot_gf16 != nullptr && S_rev != nullptr) {
                d ^= kt->bm_dot_gf16(C + 1u, S_rev + (s_rev_len - i), c_len - 1u, ff.alpha);
            } else {
                for (uint32_t j = 1u; j < c_len; ++j) {
                    const uint32_t cj = C[j];
                    if (cj != 0u) {
                        const uint32_t sij = S[i - j];
                        if (sij != 0u) d ^= ff.mul(cj, sij);
                    }
                }
            }
        } else {
            if (c_len >= 17u && kt != nullptr && kt->bm_dot_gf32 != nullptr && S_rev != nullptr) {
                d ^= kt->bm_dot_gf32(C + 1u, S_rev + (s_rev_len - i), c_len - 1u, ff.alpha, ff.beta);
            } else {
                for (uint32_t j = 1u; j < c_len; ++j) {
                    const uint32_t cj = C[j];
                    if (cj != 0u) {
                        const uint32_t sij = S[i - j];
                        if (sij != 0u) d ^= ff.mul(cj, sij);
                    }
                }
            }
        }
        if (d == 0u) {
            ++m;
        } else {
            const uint32_t old_c_len = c_len;
            const bool grow_L = (2u * L <= i);
            if (grow_L && old_c_len > 0u) {
                std::memcpy(T_tmp, C, static_cast<size_t>(old_c_len) * sizeof(Elem));
            }
            const uint32_t coef = ff.div(d, b_val);
            const uint32_t need = b_len + m;
            if (c_len < need) {
                std::memset(C + c_len, 0, static_cast<size_t>(need - c_len) * sizeof(Elem));
                c_len = need;
            }
            if constexpr (Bits == 8u) {
                if (b_len >= 32u && kt != nullptr && kt->bm_axpy_gf8 != nullptr) {
                    kt->bm_axpy_gf8(C + m, B, b_len, static_cast<uint8_t>(coef));
                } else {
                    for (uint32_t j = 0u; j < b_len; ++j) {
                        const uint32_t bj = B[j];
                        if (bj != 0u) C[j + m] = static_cast<Elem>(C[j + m] ^ ff.mul(coef, bj));
                    }
                }
            } else if constexpr (Bits == 16u) {
                if (b_len >= 16u && kt != nullptr && kt->bm_axpy_gf16 != nullptr) {
                    kt->bm_axpy_gf16(C + m, B, b_len, static_cast<uint16_t>(coef), ff.alpha);
                } else {
                    for (uint32_t j = 0u; j < b_len; ++j) {
                        const uint32_t bj = B[j];
                        if (bj != 0u) C[j + m] = static_cast<Elem>(C[j + m] ^ ff.mul(coef, bj));
                    }
                }
            } else {
                if (b_len >= 16u && kt != nullptr && kt->bm_axpy_gf32 != nullptr) {
                    kt->bm_axpy_gf32(C + m, B, b_len, coef, ff.alpha, ff.beta);
                } else {
                    for (uint32_t j = 0u; j < b_len; ++j) {
                        const uint32_t bj = B[j];
                        if (bj != 0u) C[j + m] = static_cast<Elem>(C[j + m] ^ ff.mul(coef, bj));
                    }
                }
            }
            while (c_len > 0u && C[c_len - 1u] == 0u) --c_len;
            if (grow_L) {
                L = i + 1u - L;
                std::swap(B, T_tmp);
                std::swap(st.B.off, st.T_tmp.off);
                b_len = old_c_len;
                b_val = d;
                m = 1u;
            } else {
                ++m;
            }
        }
    }

    st.c_len = c_len;
    st.b_len = b_len;
    st.L = L;
    st.m = m;
    st.b_val = b_val;
    st.i_cur = n_target;
}

inline void bm_advance(PolyArena& arena,
                       BmArenaState& st,
                       const uint8_t* S_raw,
                       uint32_t n_target,
                       const ShardECKernelTable* kt = nullptr,
                       const uint8_t* S_rev_raw = nullptr,
                       uint32_t s_rev_len = 0u) noexcept {
    if (arena.f.bits == 8u) {
        bm_advance_specialized<8u>(arena, st, S_raw, n_target, kt, S_rev_raw, s_rev_len);
    } else if (arena.f.bits == 16u) {
        bm_advance_specialized<16u>(arena, st, S_raw, n_target, kt, S_rev_raw, s_rev_len);
    } else {
        bm_advance_specialized<32u>(arena, st, S_raw, n_target, kt, S_rev_raw, s_rev_len);
    }
}

template <uint8_t Bits>
bool verify_bm_tail_direct_specialized(const FieldOps& f,
                                       const uint8_t* C_raw,
                                       size_t c_len,
                                       const uint8_t* T_raw,
                                       uint32_t p,
                                       uint32_t R_prime) noexcept {
    using Elem = typename FastField<Bits>::Elem;
    const FastField<Bits> ff = FastField<Bits>::from(f);
    const Elem* C = reinterpret_cast<const Elem*>(C_raw);
    const Elem* T = reinterpret_cast<const Elem*>(T_raw);
    for (uint32_t i = p; i < R_prime; ++i) {
        uint32_t d = T[i];
        for (size_t j = 1u; j < c_len; ++j) {
            const uint32_t cj = C[j];
            if (cj != 0u) {
                const uint32_t tij = T[i - j];
                if (tij != 0u) d ^= ff.mul(cj, tij);
            }
        }
        if (d != 0u) return false;
    }
    return true;
}

// Verify C(z) * T(z) == 0 on [p, R_prime) using either direct scan (tiny tail work)
// or zero-padded overlap-save LCH-FFT strictly in `fft.buf[0..1]` (ZERO stack blowup!).
bool verify_key_eq_tail(const FieldOps& f,
                        FftMulScratch& fft,
                        const uint8_t* C_raw,
                        size_t c_len,
                        uint32_t L,
                        const uint8_t* T_raw,
                        uint32_t p,
                        uint32_t R_prime) noexcept {
    if (p >= R_prime) return true;
    const size_t sb = f.sym_bytes;
    const uint32_t deg_c = (c_len > 0u) ? static_cast<uint32_t>(c_len - 1u) : 0u;
    const uint32_t lag = std::max<uint32_t>(L, deg_c);
    const uint64_t tail_fmas = static_cast<uint64_t>(deg_c) * static_cast<uint64_t>(R_prime - p);
    const uint32_t max_cap = std::min<uint32_t>(fft.max_cap, static_cast<uint32_t>(fft.slot_syms));
    // Calibrated per-field scalar-vs-SIMD-FFT crossover (keep tiny e<=4 direct, SIMD-FFT for e>=16!).
    const uint64_t direct_cap = (f.bits == 8u) ? kDirectFmaCap : uint64_t{131072u};
    // Zero-pad FFT block to `>= 4 * lag` so `seg_cap = blk_sz - deg_c` satisfies
    // `deg(seg) + deg(C) < blk_sz` (ZERO wraparound mod s_m(X)!) AND `step >= 2 * lag`!
    const uint32_t blk_sz = std::min<uint32_t>(
        max_cap, next_pow2_u32(std::max<uint32_t>(64u, 4u * lag)));

    if (tail_fmas <= direct_cap || blk_sz <= lag + deg_c || f.bits == 8u) {
        if (f.bits == 8u) {
            return verify_bm_tail_direct_specialized<8u>(f, C_raw, c_len, T_raw, p, R_prime);
        }
        if (f.bits == 16u) {
            return verify_bm_tail_direct_specialized<16u>(f, C_raw, c_len, T_raw, p, R_prime);
        }
        return verify_bm_tail_direct_specialized<32u>(f, C_raw, c_len, T_raw, p, R_prime);
    }

    // Zero-padded overlap-save LCH-FFT verification strictly using `fft.buf[0]` (ec) & `fft.buf[1]` (es)!
    const uint32_t blk_dim = log2_pow2_u32(blk_sz);
    uint8_t* ec = fft.buf[0];
    std::memcpy(ec, C_raw, c_len * sb);
    if (blk_sz > c_len) {
        std::memset(ec + c_len * sb, 0, (blk_sz - c_len) * sb);
    }
    monomial_to_cantor_inplace_typed(f, ec, blk_sz, fft.kt, nullptr);
    run_fast_cantor_fft_leaf(f, blk_dim, 0u, ec, fft.kt, nullptr, false);

    const uint32_t seg_cap = blk_sz - deg_c;
    const uint32_t step = seg_cap - lag;
    const uint32_t start0 = (p > lag) ? (p - lag) : 0u;
    const uint32_t rem_tail = (R_prime > start0 + lag) ? (R_prime - (start0 + lag)) : 0u;
    const uint32_t num_chunks = (rem_tail + step - 1u) / step;

    auto check_chunk = [&](uint32_t c_idx, uint8_t* es, PinnedThreadPool* fft_pool) noexcept -> bool {
        const uint32_t start = start0 + c_idx * step;
        const uint32_t end = std::min<uint32_t>(R_prime, start + seg_cap);
        const uint32_t seg_len = end - start;
        std::memcpy(es, T_raw + static_cast<size_t>(start) * sb, static_cast<size_t>(seg_len) * sb);
        if (seg_len < blk_sz) {
            std::memset(es + static_cast<size_t>(seg_len) * sb, 0,
                        static_cast<size_t>(blk_sz - seg_len) * sb);
        }
        monomial_to_cantor_inplace_typed(f, es, blk_sz, fft.kt, fft_pool);
        run_fast_cantor_fft_leaf(f, blk_dim, 0u, es, fft.kt, fft_pool, false);
        pointwise_mul_inplace_typed(f, es, ec, blk_sz, fft.kt, fft_pool);
        run_fast_cantor_fft_leaf(f, blk_dim, 0u, es, fft.kt, fft_pool, true);
        cantor_to_monomial_inplace_typed(f, es, blk_sz, fft.kt, fft_pool);

        const uint32_t k_lo = std::max<uint32_t>(lag, (p > start) ? (p - start) : 0u);
        for (uint32_t k = k_lo; k < seg_len; ++k) {
            if (f.load_sym(es, k) != 0u) return false;
        }
        return true;
    };

    // Multi-threaded chunk-parallel path slicing `fft.buf[1]` across workers (0 B stack es_local!).
    const uint32_t buf1_slots = (blk_sz > 0u) ? static_cast<uint32_t>(fft.slot_syms / blk_sz) : 0u;
    if (fft.pool != nullptr && fft.pool->num_threads() > 1u &&
        num_chunks >= 4u && buf1_slots >= 2u) {
        std::atomic<bool> failed{false};
        const uint32_t nt = std::min<uint32_t>(buf1_slots, std::min<uint32_t>(fft.pool->num_threads(), num_chunks / 2u));
        if (nt > 1u) {
            (void)fft.pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                uint8_t* es_thr = fft.buf[1] + static_cast<size_t>(tid) * blk_sz * sb;
                const uint32_t c_lo = static_cast<uint32_t>((static_cast<uint64_t>(num_chunks) * tid) / nthr);
                const uint32_t c_hi = static_cast<uint32_t>((static_cast<uint64_t>(num_chunks) * (tid + 1u)) / nthr);
                for (uint32_t c_idx = c_lo; c_idx < c_hi; ++c_idx) {
                    if (failed.load(std::memory_order_relaxed)) return;
                    if (!check_chunk(c_idx, es_thr, nullptr)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            });
            return !failed.load(std::memory_order_acquire);
        }
    }

    uint8_t* es = fft.buf[1];
    for (uint32_t c_idx = 0u; c_idx < num_chunks; ++c_idx) {
        if (!check_chunk(c_idx, es, fft.pool)) return false;
    }
    return true;
}

// Tier 1.5: Incremental Adaptive Doubling Prefix-BM (`64 -> 256 -> 1024`).
// Runs resumable PolyArena-backed BM (0 large stack arrays!), stopping at the first checkpoint `p`
// where `2*L < p` and the full tail `[p, R')` passes zero-padded overlap-save verification!
bool adaptive_prefix_berlekamp_massey(PolyArena& arena,
                                      FftMulScratch& fft,
                                      const uint8_t* T_raw,
                                      uint32_t R_prime,
                                      uint32_t& out_L,
                                      PolySpan& out_C) noexcept {
    const size_t m0 = arena.mark();
    const uint32_t p_max = std::min<uint32_t>(R_prime, kPrefixBmLen);

    BmArenaState st{};
    if (!st.init(arena, p_max)) {
        arena.restore(m0);
        return false;
    }

    // Build contiguous reversed prefix `S_rev[k] = T_raw[p_max - 1 - k]` transiently in `PolyArena`
    // (0 B stack frame, +0 B workspace, auto-reclaimed by `compact_to(m0)` / `restore(m0)`, W4-P0-25 safe!).
    const uint8_t* s_rev_raw = nullptr;
    if (fft.kt != nullptr && p_max > 0u && arena.top + p_max <= arena.cap_syms) {
        uint8_t* const s_rev_storage = arena.ptr_of(arena.top);
        arena.top += p_max;
        if (arena.f.bits == 8u && fft.kt->bm_dot_gf8 != nullptr && p_max >= 33u) {
            uint8_t* rev8 = start_lifetime_array<uint8_t>(s_rev_storage, p_max);
            for (uint32_t k = 0u; k < p_max; ++k) rev8[k] = T_raw[p_max - 1u - k];
            s_rev_raw = rev8;
        } else if (arena.f.bits == 16u && fft.kt->bm_dot_gf16 != nullptr && p_max >= 17u &&
                   !(fft.kt->berlekamp_massey_gf16 != nullptr && p_max <= 512u)) {
            uint16_t* rev16 = start_lifetime_array<uint16_t>(s_rev_storage, p_max);
            for (uint32_t k = 0u; k < p_max; ++k) {
                uint16_t v = 0u;
                std::memcpy(&v, T_raw + static_cast<size_t>(p_max - 1u - k) * sizeof(uint16_t),
                            sizeof(uint16_t));
                rev16[k] = v;
            }
            s_rev_raw = reinterpret_cast<const uint8_t*>(rev16);
        } else if (arena.f.bits == 32u && fft.kt->bm_dot_gf32 != nullptr && p_max >= 17u) {
            uint32_t* rev32 = start_lifetime_array<uint32_t>(s_rev_storage, p_max);
            for (uint32_t k = 0u; k < p_max; ++k) {
                uint32_t v = 0u;
                std::memcpy(&v, T_raw + static_cast<size_t>(p_max - 1u - k) * sizeof(uint32_t),
                            sizeof(uint32_t));
                rev32[k] = v;
            }
            s_rev_raw = reinterpret_cast<const uint8_t*>(rev32);
        }
    }

    const uint32_t cps[3] = {64u, 256u, kPrefixBmLen};

    for (int ci = 0; ci < 3; ++ci) {
        const uint32_t p = std::min<uint32_t>(R_prime, cps[ci]);
        if (p <= st.i_cur) continue;
        bm_advance(arena, st, T_raw, p, fft.kt, s_rev_raw, p_max);
        if (p == R_prime) {
            if (st.L == 0u || st.L > (R_prime >> 1u)) {
                arena.restore(m0);
                return false;
            }
            out_L = st.L;
            out_C = arena.compact_to(m0, PolySpan{st.C.off, st.c_len});
            return !arena.oom;
        }
        if (st.L > 0u && 2u * st.L < p && st.L <= (R_prime >> 1u)) {
            if (verify_key_eq_tail(arena.f, fft, arena.ptr_of(st.C.off), st.c_len,
                                   st.L, T_raw, p, R_prime)) {
                out_L = st.L;
                out_C = arena.compact_to(m0, PolySpan{st.C.off, st.c_len});
                return !arena.oom;
            }
        }
    }

    arena.restore(m0);
    return false;
}

// Helper: 2x2 polynomial matrix multiplication A * B with cached forward LCH transforms!
//   - Cuts 24 transforms (16 FFT + 8 IFFT) down to 12 transforms (8 FFT + 4 IFFT) = 2.00x!
//   - Strictly uses `fft.buf[0..1]` + headroom-checked `PolyArena` (ZERO touch of `fft.buf[2..4]`).
Mat2Span mat2_mul(PolyArena& arena, FftMulScratch& fft, Mat2Span A, Mat2Span B, bool use_fft) noexcept {
    const size_t m0 = arena.mark();
    A.m00 = arena.trim(A.m00);
    A.m01 = arena.trim(A.m01);
    A.m10 = arena.trim(A.m10);
    A.m11 = arena.trim(A.m11);
    B.m00 = arena.trim(B.m00);
    B.m01 = arena.trim(B.m01);
    B.m10 = arena.trim(B.m10);
    B.m11 = arena.trim(B.m11);

    const PolySpan a_arr[2][2] = {{A.m00, A.m01}, {A.m10, A.m11}};
    const PolySpan b_arr[2][2] = {{B.m00, B.m01}, {B.m10, B.m11}};
    size_t out_lens[4]{};
    size_t max_prod = 0u;
    uint32_t fft_worthy_pairs = 0u;
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 2; ++c) {
            const size_t l0 = (!a_arr[r][0].empty() && !b_arr[0][c].empty())
                                  ? (a_arr[r][0].len + b_arr[0][c].len - 1u)
                                  : 0u;
            const size_t l1 = (!a_arr[r][1].empty() && !b_arr[1][c].empty())
                                  ? (a_arr[r][1].len + b_arr[1][c].len - 1u)
                                  : 0u;
            if (l0 > 32u && std::min(a_arr[r][0].len, b_arr[0][c].len) > 16u) ++fft_worthy_pairs;
            if (l1 > 32u && std::min(a_arr[r][1].len, b_arr[1][c].len) > 16u) ++fft_worthy_pairs;
            const size_t lm = std::max(l0, l1);
            out_lens[r * 2 + c] = lm;
            if (lm > max_prod) max_prod = lm;
        }
    }

    const FieldOps& f = arena.f;
    const size_t sb = f.sym_bytes;
    const uint32_t cap = std::min<uint32_t>(fft.max_cap, static_cast<uint32_t>(fft.slot_syms));

    if (use_fft && fft_worthy_pairs >= 4u && max_prod > 32u && max_prod <= cap) {
        const uint32_t sz = next_pow2_u32(static_cast<uint32_t>(max_prod));
        const size_t total_out_syms = out_lens[0] + out_lens[1] + out_lens[2] + out_lens[3];
        if (!arena.oom && total_out_syms <= arena.cap_syms - arena.top) {
            PolySpan out_sp[4]{};
            for (int i = 0; i < 4; ++i) {
                out_sp[i] = (out_lens[i] > 0u) ? arena.alloc_uninit(out_lens[i])
                                               : PolySpan{arena.top, 0u};
            }
            TempFftSlots slots{};
            if (!arena.oom && slots.acquire(arena, fft, sz, 8u, 0u)) {
                const uint32_t m2_dim = log2_pow2_u32(sz);
                const size_t sz_bytes = static_cast<size_t>(sz) * sb;
                uint8_t* fa[2] = {slots.ptr[0], slots.ptr[1]};
                uint8_t* fb[2][2] = {{slots.ptr[2], slots.ptr[3]},
                                     {slots.ptr[4], slots.ptr[5]}};
                uint8_t* t0 = slots.ptr[6];
                uint8_t* t1 = slots.ptr[7];

                auto fwd_load = [&](uint8_t* dst, PolySpan src) noexcept {
                    std::memcpy(dst, arena.ptr_of(src.off), src.len * sb);
                    if (sz > src.len) std::memset(dst + src.len * sb, 0, (sz - src.len) * sb);
                    monomial_to_cantor_inplace_typed(f, dst, sz, fft.kt, fft.pool);
                    run_fast_cantor_fft_leaf(f, m2_dim, 0u, dst, fft.kt, fft.pool, false);
                };

                bool fb_nz[2][2]{};
                for (int j = 0; j < 2; ++j) {
                    const bool a_col_nz = !a_arr[0][j].empty() || !a_arr[1][j].empty();
                    if (!a_col_nz) continue;
                    for (int c = 0; c < 2; ++c) {
                        if (!b_arr[j][c].empty()) {
                            fwd_load(fb[j][c], b_arr[j][c]);
                            fb_nz[j][c] = true;
                        }
                    }
                }

                auto emit_ifft = [&](uint8_t* buf, PolySpan& dst_sp) noexcept {
                    run_fast_cantor_fft_leaf(f, m2_dim, 0u, buf, fft.kt, fft.pool, true);
                    cantor_to_monomial_inplace_typed(f, buf, sz, fft.kt, fft.pool);
                    size_t tr = dst_sp.len;
                    while (tr > 0u && f.load_sym(buf, tr - 1u) == 0u) --tr;
                    dst_sp.len = tr;
                    if (tr > 0u) std::memcpy(arena.ptr_of(dst_sp.off), buf, tr * sb);
                };

                const bool b_row0_nz = fb_nz[0][0] || fb_nz[0][1];
                const bool b_row1_nz = fb_nz[1][0] || fb_nz[1][1];
                for (int r = 0; r < 2; ++r) {
                    const bool fa0_nz = !a_arr[r][0].empty() && b_row0_nz;
                    const bool fa1_nz = !a_arr[r][1].empty() && b_row1_nz;
                    if (fa0_nz) fwd_load(fa[0], a_arr[r][0]);
                    if (fa1_nz) fwd_load(fa[1], a_arr[r][1]);

                    // Column 0 (`c = 0`): on row 0 preserve FB[*,0] & FA[*]; on row 1 overwrite FB[*,0]!
                    {
                        const bool h0 = fa0_nz && fb_nz[0][0];
                        const bool h1 = fa1_nz && fb_nz[1][0];
                        PolySpan& dst = out_sp[r * 2 + 0];
                        if (!h0 && !h1) {
                            dst.len = 0u;
                        } else if (r == 0) {
                            if (h0 && h1) {
                                parallel_memcpy_slab(t0, fb[0][0], sz_bytes, fft.pool);
                                pointwise_mul_inplace_typed(f, t0, fa[0], sz, fft.kt, fft.pool);
                                parallel_memcpy_slab(t1, fb[1][0], sz_bytes, fft.pool);
                                pointwise_mul_inplace_typed(f, t1, fa[1], sz, fft.kt, fft.pool);
                                xor_bytes_fast(t0, t1, sz_bytes, fft.kt, fft.pool);
                                emit_ifft(t0, dst);
                            } else if (h0) {
                                parallel_memcpy_slab(t0, fb[0][0], sz_bytes, fft.pool);
                                pointwise_mul_inplace_typed(f, t0, fa[0], sz, fft.kt, fft.pool);
                                emit_ifft(t0, dst);
                            } else {
                                parallel_memcpy_slab(t0, fb[1][0], sz_bytes, fft.pool);
                                pointwise_mul_inplace_typed(f, t0, fa[1], sz, fft.kt, fft.pool);
                                emit_ifft(t0, dst);
                            }
                        } else {
                            if (h0 && h1) {
                                pointwise_mul_inplace_typed(f, fb[0][0], fa[0], sz, fft.kt, fft.pool);
                                pointwise_mul_inplace_typed(f, fb[1][0], fa[1], sz, fft.kt, fft.pool);
                                xor_bytes_fast(fb[0][0], fb[1][0], sz_bytes, fft.kt, fft.pool);
                                emit_ifft(fb[0][0], dst);
                            } else if (h0) {
                                pointwise_mul_inplace_typed(f, fb[0][0], fa[0], sz, fft.kt, fft.pool);
                                emit_ifft(fb[0][0], dst);
                            } else {
                                pointwise_mul_inplace_typed(f, fb[1][0], fa[1], sz, fft.kt, fft.pool);
                                emit_ifft(fb[1][0], dst);
                            }
                        }
                    }

                    // Column 1 (`c = 1`): FA[0..1] are dead after this, so always consume FA in-place!
                    {
                        const bool h0 = fa0_nz && fb_nz[0][1];
                        const bool h1 = fa1_nz && fb_nz[1][1];
                        PolySpan& dst = out_sp[r * 2 + 1];
                        if (!h0 && !h1) {
                            dst.len = 0u;
                        } else if (h0 && h1) {
                            pointwise_mul_inplace_typed(f, fa[0], fb[0][1], sz, fft.kt, fft.pool);
                            pointwise_mul_inplace_typed(f, fa[1], fb[1][1], sz, fft.kt, fft.pool);
                            xor_bytes_fast(fa[0], fa[1], sz_bytes, fft.kt, fft.pool);
                            emit_ifft(fa[0], dst);
                        } else if (h0) {
                            pointwise_mul_inplace_typed(f, fa[0], fb[0][1], sz, fft.kt, fft.pool);
                            emit_ifft(fa[0], dst);
                        } else {
                            pointwise_mul_inplace_typed(f, fa[1], fb[1][1], sz, fft.kt, fft.pool);
                            emit_ifft(fa[1], dst);
                        }
                    }
                }

                slots.release(arena);
                return arena.compact_mat2_to(m0, Mat2Span{out_sp[0], out_sp[1], out_sp[2], out_sp[3]});
            }
            arena.restore(m0);
        }
    }

    const PolySpan pairs[4][4] = {
        {A.m00, B.m00, A.m01, B.m10},
        {A.m00, B.m01, A.m01, B.m11},
        {A.m10, B.m00, A.m11, B.m10},
        {A.m10, B.m01, A.m11, B.m11},
    };
    PolySpan res[4]{};
    size_t cur_mark = m0;
    for (int i = 0; i < 4 && !arena.oom; ++i) {
        PolySpan t1 = poly_mul_lch(arena, fft, pairs[i][0], pairs[i][1], use_fft);
        PolySpan t2 = poly_mul_lch(arena, fft, pairs[i][2], pairs[i][3], use_fft);
        PolySpan c = arena.add(t1, t2);
        res[i] = arena.compact_to(cur_mark, c);
        cur_mark = arena.mark();
    }
    return Mat2Span{res[0], res[1], res[2], res[3]};
}

// Helper: 2x2 matrix-vector apply M * (x0, x1) with cached forward transforms of (x0, x1)!
//   - Cuts 12 transforms (8 FFT + 4 IFFT) down to 8 transforms (6 FFT + 2 IFFT) = 1.50x!
//   - Strictly uses `fft.buf[0..1]` + headroom-checked `PolyArena` (ZERO touch of `fft.buf[2..4]`).
void mat2_apply(PolyArena& arena,
                FftMulScratch& fft,
                Mat2Span M,
                PolySpan x0,
                PolySpan x1,
                bool use_fft,
                PolySpan& out_y0,
                PolySpan& out_y1) noexcept {
    const size_t m0 = arena.mark();
    M.m00 = arena.trim(M.m00);
    M.m01 = arena.trim(M.m01);
    M.m10 = arena.trim(M.m10);
    M.m11 = arena.trim(M.m11);
    x0 = arena.trim(x0);
    x1 = arena.trim(x1);

    const PolySpan m_arr[2][2] = {{M.m00, M.m01}, {M.m10, M.m11}};
    size_t y_lens[2]{};
    size_t max_prod = 0u;
    uint32_t fft_worthy_pairs = 0u;
    for (int r = 0; r < 2; ++r) {
        const size_t l0 = (!m_arr[r][0].empty() && !x0.empty()) ? (m_arr[r][0].len + x0.len - 1u) : 0u;
        const size_t l1 = (!m_arr[r][1].empty() && !x1.empty()) ? (m_arr[r][1].len + x1.len - 1u) : 0u;
        if (l0 > 32u && std::min(m_arr[r][0].len, x0.len) > 16u) ++fft_worthy_pairs;
        if (l1 > 32u && std::min(m_arr[r][1].len, x1.len) > 16u) ++fft_worthy_pairs;
        y_lens[r] = std::max(l0, l1);
        if (y_lens[r] > max_prod) max_prod = y_lens[r];
    }

    const FieldOps& f = arena.f;
    const size_t sb = f.sym_bytes;
    const uint32_t cap = std::min<uint32_t>(fft.max_cap, static_cast<uint32_t>(fft.slot_syms));

    if (use_fft && fft_worthy_pairs >= 2u && max_prod > 32u && max_prod <= cap) {
        const uint32_t sz = next_pow2_u32(static_cast<uint32_t>(max_prod));
        const size_t total_out_syms = y_lens[0] + y_lens[1];
        if (!arena.oom && total_out_syms <= arena.cap_syms - arena.top) {
            PolySpan y_sp[2]{};
            y_sp[0] = (y_lens[0] > 0u) ? arena.alloc_uninit(y_lens[0]) : PolySpan{arena.top, 0u};
            y_sp[1] = (y_lens[1] > 0u) ? arena.alloc_uninit(y_lens[1]) : PolySpan{arena.top, 0u};
            TempFftSlots slots{};
            if (!arena.oom && slots.acquire(arena, fft, sz, 4u, 0u)) {
                const uint32_t ma_dim = log2_pow2_u32(sz);
                const size_t sz_bytes = static_cast<size_t>(sz) * sb;
                uint8_t* w0 = slots.ptr[0];
                uint8_t* w1 = slots.ptr[1];
                uint8_t* fx0 = slots.ptr[2];
                uint8_t* fx1 = slots.ptr[3];

                auto fwd_load = [&](uint8_t* dst, PolySpan src) noexcept {
                    std::memcpy(dst, arena.ptr_of(src.off), src.len * sb);
                    if (sz > src.len) std::memset(dst + src.len * sb, 0, (sz - src.len) * sb);
                    monomial_to_cantor_inplace_typed(f, dst, sz, fft.kt, fft.pool);
                    run_fast_cantor_fft_leaf(f, ma_dim, 0u, dst, fft.kt, fft.pool, false);
                };

                const bool fx0_nz = !x0.empty() && (!m_arr[0][0].empty() || !m_arr[1][0].empty());
                const bool fx1_nz = !x1.empty() && (!m_arr[0][1].empty() || !m_arr[1][1].empty());
                if (fx0_nz) fwd_load(fx0, x0);
                if (fx1_nz) fwd_load(fx1, x1);

                for (int r = 0; r < 2; ++r) {
                    const bool h0 = fx0_nz && !m_arr[r][0].empty();
                    const bool h1 = fx1_nz && !m_arr[r][1].empty();
                    if (!h0 && !h1) {
                        y_sp[r].len = 0u;
                        continue;
                    }
                    uint8_t* acc = nullptr;
                    if (h0 && h1) {
                        fwd_load(w0, m_arr[r][0]);
                        pointwise_mul_inplace_typed(f, w0, fx0, sz, fft.kt, fft.pool);
                        fwd_load(w1, m_arr[r][1]);
                        pointwise_mul_inplace_typed(f, w1, fx1, sz, fft.kt, fft.pool);
                        xor_bytes_fast(w0, w1, sz_bytes, fft.kt, fft.pool);
                        acc = w0;
                    } else if (h0) {
                        fwd_load(w0, m_arr[r][0]);
                        pointwise_mul_inplace_typed(f, w0, fx0, sz, fft.kt, fft.pool);
                        acc = w0;
                    } else {
                        fwd_load(w1, m_arr[r][1]);
                        pointwise_mul_inplace_typed(f, w1, fx1, sz, fft.kt, fft.pool);
                        acc = w1;
                    }
                    run_fast_cantor_fft_leaf(f, ma_dim, 0u, acc, fft.kt, fft.pool, true);
                    cantor_to_monomial_inplace_typed(f, acc, sz, fft.kt, fft.pool);
                    size_t tr = y_sp[r].len;
                    while (tr > 0u && f.load_sym(acc, tr - 1u) == 0u) --tr;
                    y_sp[r].len = tr;
                    if (tr > 0u) std::memcpy(arena.ptr_of(y_sp[r].off), acc, tr * sb);
                }

                slots.release(arena);
                out_y0 = y_sp[0];
                out_y1 = y_sp[1];
                arena.compact_pair_to(m0, out_y0, out_y1);
                return;
            }
            arena.restore(m0);
        }
    }

    PolySpan t0a = poly_mul_lch(arena, fft, M.m00, x0, use_fft);
    PolySpan t0b = poly_mul_lch(arena, fft, M.m01, x1, use_fft);
    PolySpan y0 = arena.add(t0a, t0b);
    out_y0 = arena.compact_to(m0, y0);
    const size_t m1 = arena.mark();
    PolySpan t1a = poly_mul_lch(arena, fft, M.m10, x0, use_fft);
    PolySpan t1b = poly_mul_lch(arena, fft, M.m11, x1, use_fft);
    PolySpan y1 = arena.add(t1a, t1b);
    out_y1 = arena.compact_to(m1, y1);
}

template <typename Elem>
inline size_t hgcd_trim_arr(const Elem* a, size_t len) noexcept {
    while (len > 0u && a[len - 1u] == 0u) --len;
    return len;
}

template <typename Elem>
inline PolySpan hgcd_emit_poly(PolyArena& arena, const Elem* src, size_t len) noexcept {
    if (len == 0u) return PolySpan{arena.top, 0u};
    PolySpan sp = arena.alloc_uninit(len);
    if (!arena.oom) {
        std::memcpy(arena.ptr_of(sp.off), src, len * sizeof(Elem));
    }
    return sp;
}

template <uint8_t Bits>
inline size_t hgcd_add_mul_row(const FastField<Bits>& ff,
                               const typename FastField<Bits>::Elem* q, size_t l_q,
                               const typename FastField<Bits>::Elem* ma, size_t l_ma,
                               const typename FastField<Bits>::Elem* mb, size_t l_mb,
                               typename FastField<Bits>::Elem* dst) noexcept {
    using Elem = typename FastField<Bits>::Elem;
    const size_t prod_len = (l_q > 0u && l_mb > 0u) ? (l_q + l_mb - 1u) : 0u;
    const size_t out_l = std::max(l_ma, prod_len);
    for (size_t i = 0u; i < out_l; ++i) dst[i] = (i < l_ma) ? ma[i] : static_cast<Elem>(0u);
    for (size_t i = 0u; i < l_q; ++i) {
        const uint32_t qi = q[i];
        if (qi == 0u) continue;
        for (size_t j = 0u; j < l_mb; ++j) {
            const uint32_t mbj = mb[j];
            if (mbj != 0u) dst[i + j] = static_cast<Elem>(dst[i + j] ^ ff.mul(qi, mbj));
        }
    }
    return hgcd_trim_arr(dst, out_l);
}

// Concrete degree-64 Half-GCD leaf (100% stack-resident, compile-time FastField!).
template <uint8_t Bits>
CHEETAH_NOINLINE Mat2Span hgcd_leaf_64_specialized(PolyArena& arena, PolySpan r0_in, PolySpan r1_in) noexcept {
    using Elem = typename FastField<Bits>::Elem;
    const FastField<Bits> ff = FastField<Bits>::from(arena.f);
#if defined(__aarch64__) || defined(_M_ARM64)
    // Only the live prefixes are read. Rotate pointers after each division
    // instead of swapping all 68 coefficients of every row through the stack.
    Elem rows[6][68];
    Elem *b0 = rows[0], *b1 = rows[1], *m00 = rows[2], *m01 = rows[3];
    Elem *m10 = rows[4], *m11 = rows[5];
    Elem q[68];
#else
    std::array<Elem, 68> b0{}, b1{}, m00{}, m01{}, m10{}, m11{};
    std::array<Elem, 68> q{}, n00{}, n01{};
#endif

    size_t l_b0 = r0_in.len;
    size_t l_b1 = r1_in.len;
    if (l_b0 > 0u) std::memcpy(&b0[0], arena.ptr_of(r0_in.off), l_b0 * sizeof(Elem));
    if (l_b1 > 0u) std::memcpy(&b1[0], arena.ptr_of(r1_in.off), l_b1 * sizeof(Elem));
    l_b0 = hgcd_trim_arr(&b0[0], l_b0);
    l_b1 = hgcd_trim_arr(&b1[0], l_b1);
    const size_t d0 = l_b0 - 1u;
    const size_t m_deg = (d0 + 1u) >> 1u;

    m00[0] = static_cast<Elem>(1u); size_t l_m00 = 1u;
    size_t l_m01 = 0u;
    size_t l_m10 = 0u;
    m11[0] = static_cast<Elem>(1u); size_t l_m11 = 1u;

    while (l_b1 > m_deg) {
        const size_t db = l_b1 - 1u;
        const uint32_t inv_lb = ff.inv(b1[db]);
        const size_t q_cap = l_b0 - db;
        for (size_t i = 0u; i < q_cap; ++i) q[i] = static_cast<Elem>(0u);
        while (l_b0 > db) {
            const size_t dr = l_b0 - 1u;
            const uint32_t coef = ff.mul(b0[dr], inv_lb);
            const size_t sh = dr - db;
            q[sh] = static_cast<Elem>(coef);
            for (size_t j = 0u; j <= db; ++j) {
                const uint32_t b1j = b1[j];
                if (b1j != 0u) b0[sh + j] = static_cast<Elem>(b0[sh + j] ^ ff.mul(coef, b1j));
            }
            l_b0 = hgcd_trim_arr(&b0[0], l_b0);
        }
        const size_t l_q = hgcd_trim_arr(&q[0], q_cap);

#if defined(__aarch64__) || defined(_M_ARM64)
        // ma += q * mb can overwrite ma once the previous length is known.
        l_m00 = hgcd_add_mul_row<Bits>(ff, &q[0], l_q, m00, l_m00, m10, l_m10, m00);
        l_m01 = hgcd_add_mul_row<Bits>(ff, &q[0], l_q, m01, l_m01, m11, l_m11, m01);
        std::swap(b0, b1);
        std::swap(l_b0, l_b1);
        std::swap(m00, m10);
        std::swap(m01, m11);
        std::swap(l_m00, l_m10);
        std::swap(l_m01, l_m11);
#else
        const size_t l_n00 = hgcd_add_mul_row<Bits>(ff, &q[0], l_q, &m00[0], l_m00, &m10[0], l_m10, &n00[0]);
        const size_t l_n01 = hgcd_add_mul_row<Bits>(ff, &q[0], l_q, &m01[0], l_m01, &m11[0], l_m11, &n01[0]);

        std::swap(b0, b1);
        std::swap(l_b0, l_b1);
        m00 = m10; l_m00 = l_m10;
        m01 = m11; l_m01 = l_m11;
        m10 = n00; l_m10 = l_n00;
        m11 = n01; l_m11 = l_n01;
#endif
    }

    Mat2Span out{};
    out.m00 = hgcd_emit_poly(arena, &m00[0], l_m00);
    out.m01 = hgcd_emit_poly(arena, &m01[0], l_m01);
    out.m10 = hgcd_emit_poly(arena, &m10[0], l_m10);
    out.m11 = hgcd_emit_poly(arena, &m11[0], l_m11);
    return out;
}

CHEETAH_NOINLINE Mat2Span hgcd_leaf_64(PolyArena& arena, PolySpan r0_in, PolySpan r1_in) noexcept {
    if (arena.f.bits == 8u) return hgcd_leaf_64_specialized<8u>(arena, r0_in, r1_in);
    if (arena.f.bits == 16u) return hgcd_leaf_64_specialized<16u>(arena, r0_in, r1_in);
    return hgcd_leaf_64_specialized<32u>(arena, r0_in, r1_in);
}

inline bool is_identity_mat2(const PolyArena& arena, Mat2Span M) noexcept {
    return M.m00.len == 1u && arena.get(M.m00, 0u) == 1u &&
           M.m01.empty() && M.m10.empty() &&
           M.m11.len == 1u && arena.get(M.m11, 0u) == 1u;
}

// Explicit-stack iterative Half-GCD (ZERO recursion, <= 19 frames for N <= 2^24, mark-compacted!).
// Inputs `r0_init`, `r1_init` are cloned into the root frame; result is compacted to `entry_mark`.
CHEETAH_NOINLINE Mat2Span hgcd_iterative(PolyArena& arena,
                        FftMulScratch& fft,
                        PolySpan r0_init,
                        PolySpan r1_init,
                        bool use_fft) noexcept {
    struct Frame {
        uint8_t  stage = 0u;
        size_t   m = 0u;
        size_t   base_mark = 0u;
        PolySpan r0{};
        PolySpan r1{};
        Mat2Span QR{};
    };
    const size_t entry_mark = arena.mark();
    const uintptr_t raw_entry = reinterpret_cast<uintptr_t>(arena.ptr_of(entry_mark));
    const size_t pad_bytes =
        ((raw_entry + alignof(Frame) - 1u) & ~(alignof(Frame) - 1u)) - raw_entry;
    const size_t frame_bytes = pad_bytes + sizeof(Frame) * kMaxHgcdFrames;
    const size_t frame_syms = (frame_bytes + arena.f.sym_bytes - 1u) / arena.f.sym_bytes;
    if (arena.f.sym_bytes == 0u || arena.top + frame_syms > arena.cap_syms) {
        arena.oom = true;
        return Mat2Span{};
    }
    Frame* const stack =
        start_lifetime_array<Frame>(arena.ptr_of(entry_mark) + pad_bytes, kMaxHgcdFrames);
    for (uint32_t i = 0u; i < kMaxHgcdFrames; ++i) {
        stack[i] = Frame{};
    }
    arena.top += frame_syms;
    const size_t work_mark = arena.mark();
    uint32_t sp = 0u;

    Frame& root = stack[sp++];
    root.stage = 0u;
    root.base_mark = work_mark;
    root.r0 = arena.clone(r0_init);
    root.r1 = arena.clone(r1_init);

    Mat2Span ret_mat{};

    while (sp > 0u && !arena.oom) {
        Frame& fr = stack[sp - 1u];

        if (fr.stage == 0u) {
            const int64_t d0 = fr.r0.deg();
            const size_t m = static_cast<size_t>((d0 + 1) >> 1);
            if (fr.r1.deg() < static_cast<int64_t>(m)) {
                arena.restore(fr.base_mark);
                ret_mat = Mat2Span{arena.make_const(1u), PolySpan{arena.top, 0u},
                                   PolySpan{arena.top, 0u}, arena.make_const(1u)};
                --sp;
                continue;
            }
            if (d0 <= static_cast<int64_t>(kHgcdLeafDeg)) {
                Mat2Span leaf = hgcd_leaf_64(arena, fr.r0, fr.r1);
                ret_mat = arena.compact_mat2_to(fr.base_mark, leaf);
                --sp;
                continue;
            }
            if (sp >= kMaxHgcdFrames) {
                arena.restore(entry_mark);
                arena.oom = true;
                return Mat2Span{};
            }
            fr.stage = 1u;
            fr.m = m;
            const size_t ch_mark = arena.mark();
            PolySpan ch0 = arena.shift_right(fr.r0, m);
            PolySpan ch1 = arena.shift_right(fr.r1, m);
            Frame& ch = stack[sp++];
            ch.stage = 0u;
            ch.base_mark = ch_mark;
            ch.r0 = ch0;
            ch.r1 = ch1;
        } else if (fr.stage == 1u) {
            const Mat2Span R = ret_mat;
            const size_t m = fr.m;
            PolySpan b0{}, b1{};
            mat2_apply(arena, fft, R, fr.r0, fr.r1, use_fft, b0, b1);
            if (arena.oom) return Mat2Span{};

            if (b1.deg() < static_cast<int64_t>(m)) {
                // Free (fr.r0, fr.r1, b0, b1) by compacting R down to fr.base_mark!
                ret_mat = arena.compact_mat2_to(fr.base_mark, R);
                --sp;
                continue;
            }

            // Free (fr.r0, fr.r1) IMMEDIATELY by compacting (R, b0, b1) down to fr.base_mark!
            // Note: fr.base_mark <= R.m00.off <= ... <= R.m11.off <= b0.off <= b1.off!
            const Mat2Span R_c = arena.compact_mat2_to(fr.base_mark, R);
            const size_t b_mark = arena.mark();
            arena.compact_pair_to(b_mark, b0, b1);

            PolySpan q{}, c{};
            poly_divmod_newton(arena, fft, b0, b1, use_fft, q, c);
            if (arena.oom) return Mat2Span{};
            // Fast Q * R = [r10, r11; r00 + q*r10, r01 + q*r11] sharing FFT(q) across both products (0 extra bytes!)
            PolySpan n10{}, n11{};
            const PolySpan qt = arena.trim(q);
            const PolySpan r10t = arena.trim(R_c.m10);
            const PolySpan r11t = arena.trim(R_c.m11);
            const size_t l10 = (!qt.empty() && !r10t.empty()) ? (qt.len + r10t.len - 1u) : 0u;
            const size_t l11 = (!qt.empty() && !r11t.empty()) ? (qt.len + r11t.len - 1u) : 0u;
            const size_t lmax = std::max(l10, l11);
            const uint32_t cap_q = std::min<uint32_t>(fft.max_cap, static_cast<uint32_t>(fft.slot_syms));
            if (use_fft && qt.len > 16u && r10t.len > 16u && r11t.len > 16u && lmax <= cap_q) {
                const FieldOps& f = arena.f;
                const size_t sb = f.sym_bytes;
                const uint32_t sz = next_pow2_u32(static_cast<uint32_t>(lmax));
                const uint32_t qr_dim = log2_pow2_u32(sz);
                uint8_t* eq = fft.buf[0];
                uint8_t* eb = fft.buf[1];
                std::memcpy(eq, arena.ptr_of(qt.off), qt.len * sb);
                if (sz > qt.len) std::memset(eq + qt.len * sb, 0, (sz - qt.len) * sb);
                monomial_to_cantor_inplace_typed(f, eq, sz, fft.kt, fft.pool);
                run_fast_cantor_fft_leaf(f, qr_dim, 0u, eq, fft.kt, fft.pool, false);

                auto mul_add_row = [&](PolySpan r_in, PolySpan add_in, size_t prod_l) noexcept -> PolySpan {
                    std::memcpy(eb, arena.ptr_of(r_in.off), r_in.len * sb);
                    if (sz > r_in.len) std::memset(eb + r_in.len * sb, 0, (sz - r_in.len) * sb);
                    monomial_to_cantor_inplace_typed(f, eb, sz, fft.kt, fft.pool);
                    run_fast_cantor_fft_leaf(f, qr_dim, 0u, eb, fft.kt, fft.pool, false);
                    pointwise_mul_inplace_typed(f, eb, eq, sz, fft.kt, fft.pool);
                    run_fast_cantor_fft_leaf(f, qr_dim, 0u, eb, fft.kt, fft.pool, true);
                    cantor_to_monomial_inplace_typed(f, eb, sz, fft.kt, fft.pool);
                    const PolySpan a_tr = arena.trim(add_in);
                    const size_t out_l = std::max(prod_l, a_tr.len);
                    PolySpan dst = arena.alloc_zero(out_l);
                    if (arena.oom) return PolySpan{};
                    if (prod_l > 0u) std::memcpy(arena.ptr_of(dst.off), eb, prod_l * sb);
                    if (!a_tr.empty()) {
                        uint8_t* dp = arena.ptr_of(dst.off);
                        const uint8_t* add_p = arena.ptr_of(a_tr.off);
                        const size_t nb = a_tr.len * sb;
                        for (size_t bi = 0u; bi < nb; ++bi) dp[bi] ^= add_p[bi];
                    }
                    dst = arena.trim(dst);
                    arena.top = dst.off + dst.len;
                    return dst;
                };
                n10 = mul_add_row(r10t, R_c.m00, l10);
                n11 = mul_add_row(r11t, R_c.m01, l11);
            } else {
                const size_t n10_mark = arena.mark();
                PolySpan qr10 = poly_mul_lch(arena, fft, q, R_c.m10, use_fft);
                n10 = arena.compact_to(n10_mark, arena.add(R_c.m00, qr10));
                const size_t n11_mark = arena.mark();
                PolySpan qr11 = poly_mul_lch(arena, fft, q, R_c.m11, use_fft);
                n11 = arena.compact_to(n11_mark, arena.add(R_c.m01, qr11));
            }
            if (arena.oom) return Mat2Span{};

            // Ordering check: fr.base_mark <= R_c.m10.off <= R_c.m11.off <= b1.off <= c.off <= n10.off <= n11.off!
            Mat2Span QR{R_c.m10, R_c.m11, n10, n11};

            if (c.deg() < static_cast<int64_t>(m)) {
                ret_mat = arena.compact_mat2_to(fr.base_mark, QR);
                --sp;
                continue;
            }

            const size_t k = 2u * m - static_cast<size_t>(b1.deg());
            // Compute (c_hi0, c_hi1) BEFORE compacting QR (since b1, c sit between R_c.m11 and n10!).
            PolySpan c_hi0 = arena.shift_right(b1, k);
            PolySpan c_hi1 = arena.shift_right(c, k);
            // Now fr.base_mark <= R_c.m10 <= R_c.m11 <= n10 <= n11 <= c_hi0 <= c_hi1!
            // Compact QR down to fr.base_mark, then compact (c_hi0, c_hi1) right on top of QR!
            // Parent now holds ONLY QR!
            QR = arena.compact_mat2_to(fr.base_mark, QR);
            const size_t ch2_mark = arena.mark();
            arena.compact_pair_to(ch2_mark, c_hi0, c_hi1);

            if (sp >= kMaxHgcdFrames) {
                arena.restore(entry_mark);
                arena.oom = true;
                return Mat2Span{};
            }
            fr.stage = 2u;
            fr.QR = QR;
            Frame& ch2 = stack[sp++];
            ch2.stage = 0u;
            ch2.base_mark = ch2_mark;
            ch2.r0 = c_hi0;
            ch2.r1 = c_hi1;
        } else {  // stage == 2
            const Mat2Span S = ret_mat;
            Mat2Span res = mat2_mul(arena, fft, S, fr.QR, use_fft);
            ret_mat = arena.compact_mat2_to(fr.base_mark, res);
            --sp;
        }
    }
    if (arena.oom) {
        arena.restore(entry_mark);
        return Mat2Span{};
    }
    return arena.compact_mat2_to(entry_mark, ret_mat);
}

// Tier 2: Half-GCD key equation solver (e >= 256, R' > 512, 0 heap allocs!).
bool half_gcd_key_eq(PolyArena& arena,
                     FftMulScratch& fft,
                     const uint8_t* T_raw,
                     uint32_t R_prime,
                     bool use_fft,
                     uint32_t& out_L,
                     PolySpan& out_lam) noexcept {
    const size_t m0 = arena.mark();
    PolySpan r1 = arena.make_from_raw(T_raw, R_prime);
    if (r1.empty()) {
        out_L = 0u;
        out_lam = arena.make_const(1u);
        return !arena.oom;
    }
    const uint32_t e_max = R_prime >> 1u;
    if (e_max == 0u) return false;

    // Layout at m0: [r0 | r1 | v0 | v1] compacted after every outer step!
    PolySpan r0 = arena.alloc_zero(static_cast<size_t>(R_prime) + 1u);
    if (arena.oom) return false;
    arena.set(r0, R_prime, 1u);
    // Re-order so r0 comes before r1 at m0:
    PolySpan r1_copy = arena.clone(r1);
    arena.compact_pair_to(m0, r0, r1_copy);
    r1 = r1_copy;
    PolySpan v0{arena.top, 0u};
    PolySpan v1 = arena.make_const(1u);
    if (arena.oom) return false;

    auto compact_outer = [&]() noexcept {
        // Requires m0 <= r0.off <= r1.off <= v0.off <= v1.off!
        Mat2Span tmp{r0, r1, v0, v1};
        tmp = arena.compact_mat2_to(m0, tmp);
        r0 = tmp.m00;
        r1 = tmp.m01;
        v0 = tmp.m10;
        v1 = tmp.m11;
    };

    auto do_euclid_step = [&]() noexcept {
        PolySpan q{}, r2{};
        poly_divmod_newton(arena, fft, r0, r1, use_fft, q, r2);
        const size_t v2_mark = arena.mark();
        PolySpan qv1 = poly_mul_lch(arena, fft, q, v1, use_fft);
        PolySpan v2 = arena.compact_to(v2_mark, arena.add(v0, qv1));
        if (arena.oom) return;
        // Order: r1 <= v1 <= r2 <= v2; clone v1 after r2 so r1 <= r2 <= v1 <= v2!
        PolySpan v1_c = arena.clone(v1);
        PolySpan v2_c = arena.clone(v2);
        r0 = r1;
        r1 = r2;
        v0 = v1_c;
        v1 = v2_c;
        compact_outer();
    };

    while (r1.deg() >= static_cast<int64_t>(e_max) && !arena.oom) {
        const int64_t d0 = r0.deg();
        if (d0 - static_cast<int64_t>(e_max) <= 16) {
            do_euclid_step();
        } else {
            const size_t s = (2u * e_max > static_cast<uint32_t>(d0))
                                 ? static_cast<size_t>(2u * e_max - static_cast<uint32_t>(d0))
                                 : 0u;
            const size_t h_mark = arena.mark();
            PolySpan sh0 = arena.shift_right(r0, s);
            PolySpan sh1 = arena.shift_right(r1, s);
            Mat2Span M = hgcd_iterative(arena, fft, sh0, sh1, use_fft);
            M = arena.compact_mat2_to(h_mark, M);
            if (arena.oom) return false;
            if (is_identity_mat2(arena, M)) {
                arena.restore(h_mark);
                do_euclid_step();
            } else {
                // Apply M to (r0, r1) first, then to (v0, v1), then compact (nr0, nr1, nv0, nv1) -> m0!
                PolySpan nr0{}, nr1{}, nv0{}, nv1{};
                mat2_apply(arena, fft, M, r0, r1, use_fft, nr0, nr1);
                mat2_apply(arena, fft, M, v0, v1, use_fft, nv0, nv1);
                if (arena.oom) return false;
                r0 = nr0;
                r1 = nr1;
                v0 = nv0;
                v1 = nv1;
                compact_outer();
            }
        }
    }

    if (arena.oom || v1.empty() || arena.get(v1, 0u) == 0u) return false;
    const uint32_t inv_v0 = arena.f.inv(arena.get(v1, 0u));
    const int64_t deg_lam = v1.deg();
    const int64_t deg_omg = r1.deg();
    const int64_t L_s = std::max<int64_t>(deg_lam, deg_omg + 1);
    if (L_s <= 0 || L_s > static_cast<int64_t>(e_max)) return false;

    for (size_t i = 0u; i < v1.len; ++i) {
        arena.set(v1, i, arena.f.mul(arena.get(v1, i), inv_v0));
    }
    out_L = static_cast<uint32_t>(L_s);
    out_lam = arena.compact_to(m0, v1);
    return !arena.oom;
}

// Unified 4-tier key-equation solver (Closed-Form e<=2 -> BM / Tier 1.5 Prefix-BM -> Half-GCD).
// Inputs: GRS syndromes `S_raw[0..R-1]` (in Overlay 2.solv_syndrome), `erased_alphas[0..s-1]`.
// Outputs: forward monic locator `out_tlam` at offset 0 of `arena` (trimmed, monic, degree L <= (R-s)/2).
bool solve_key_equation(PolyArena& arena,
                        FftMulScratch& fft,
                        const uint8_t* S_raw,
                        uint32_t R,
                        const uint32_t* erased_alphas,
                        uint32_t s,
                        PolySpan& out_tlam) noexcept {
    arena.restore(0u);
    if (s > R) return false;
    if (s == R) {
        out_tlam = arena.make_const(1u);
        return !arena.oom;
    }
    const bool use_fft = (R > 256u);
    const FieldOps& f = arena.f;
    const size_t sb = f.sym_bytes;

    // 1. Build Gamma(z) and Xi(z) = Gamma(z) * S(z) mod z^R, extract T = Xi[s..R-1] at offset 0!
    PolySpan T_span{};
    const uint32_t R_prime = R - s;
    if (s == 0u) {
        T_span = arena.alloc_uninit(R_prime);
        if (arena.oom) return false;
        std::memcpy(arena.ptr_of(T_span.off), S_raw, static_cast<size_t>(R_prime) * sb);
    } else {
        PolySpan gamma = build_gamma_product_tree(arena, fft, erased_alphas, s, use_fft && (s > 32u));
        PolySpan S_sp = arena.make_from_raw(S_raw, R);
        PolySpan xi = poly_mul_lch(arena, fft, gamma, S_sp, use_fft, R);
        if (arena.oom) return false;
        // Extract T[0..R_prime-1] = xi[s..R-1] (zero-padded) and compact down to offset 0!
        PolySpan t_tmp = arena.alloc_zero(R_prime);
        if (arena.oom) return false;
        if (xi.len > s) {
            const size_t cp = std::min<size_t>(xi.len - s, R_prime);
            std::memcpy(arena.ptr_of(t_tmp.off), arena.ptr_of(xi.off + s), cp * sb);
        }
        // Compact T down to offset 0 (preserving exact length R_prime even with trailing zeros!)
        if (t_tmp.off != 0u) {
            std::memmove(arena.ptr_of(0u), arena.ptr_of(t_tmp.off), static_cast<size_t>(R_prime) * sb);
        }
        T_span = PolySpan{0u, R_prime};
        arena.top = R_prime;
    }

    const uint8_t* T_raw = arena.ptr_of(T_span.off);
    bool all_zero = true;
    for (uint32_t i = 0u; i < R_prime; ++i) {
        if (f.load_sym(T_raw, i) != 0u) {
            all_zero = false;
            break;
        }
    }
    if (all_zero) {
        arena.restore(0u);
        out_tlam = arena.make_const(1u);
        return !arena.oom;
    }
    if (R_prime < 2u) return false;

    // Tier 1: O(1) closed-form e <= 2
    {
        PolySpan cf{};
        if (closed_form_small_errors(arena, T_raw, R_prime, cf)) {
            out_tlam = arena.compact_to(0u, cf);
            return !arena.oom;
        }
    }

    // Tier 1.5: Incremental Adaptive Doubling Prefix-BM (`64 -> 256 -> 1024`)
    {
        uint32_t L = 0u;
        PolySpan C{};
        if (adaptive_prefix_berlekamp_massey(arena, fft, T_raw, R_prime, L, C)) {
            PolySpan fl = forward_locator_from_bm(arena, L, C);
            out_tlam = arena.compact_to(0u, fl);
            return !arena.oom;
        }
        // If R_prime was completely solved inside BM without finding a valid locator, stop early.
        if (R_prime <= kPrefixBmLen) return false;
    }

    // Tier 1.75: Adaptive Prefix-Half-GCD (`4x` jumps: `4096, 16384, ...` while `p <= R'/3`)!
    // Solves medium/large `e` (e.g. e = 512..2047 on R' >= 12288, or e <= 8191 on R' >= 49152)
    // with O(e log^2 e) prefix-solve work + O(R' log e) SIMD overlap-save tail verification,
    // keeping worst-case overhead on e ≈ R'/2 strictly <= ~12%!
    if (use_fft) {
        const size_t ph_mark = arena.mark();
        const uint32_t p_limit = R_prime / 3u;
        uint32_t p = 4096u;
        while (p <= p_limit) {
            uint32_t L = 0u;
            PolySpan lam{};
            if (half_gcd_key_eq(arena, fft, T_raw, p, true, L, lam)) {
                if (L > 0u && 2u * L < p && L <= (R_prime >> 1u) &&
                    verify_key_eq_tail(f, fft, arena.ptr_of(lam.off), lam.len, L, T_raw, p, R_prime)) {
                    PolySpan fl = forward_locator_from_bm(arena, L, lam);
                    out_tlam = arena.compact_to(0u, fl);
                    return !arena.oom;
                }
            }
            arena.restore(ph_mark);
            if (p > (p_limit >> 2u)) break;
            p <<= 2u;
        }
    }

    // Tier 2: Full Explicit-stack iterative Half-GCD
    uint32_t L = 0u;
    PolySpan lam{};
    if (!half_gcd_key_eq(arena, fft, T_raw, R_prime, use_fft, L, lam)) return false;
    if (L == 0u || L > (R_prime >> 1u)) return false;
    PolySpan fl = forward_locator_from_bm(arena, L, lam);
    out_tlam = arena.compact_to(0u, fl);
    return !arena.oom;
}

// ============================================================================
// Section 4: Tiered Deterministic `noexcept` Root Finders (Zero Heap Allocs)
// ============================================================================

// Compute Tr_{F/F_2}(c * X) mod mod_p using O(d) char-2 Frobenius squaring.
PolySpan trace_poly_mod_frobenius(PolyArena& arena, uint32_t c, PolySpan mod_p) noexcept {
    const size_t m0 = arena.mark();
    PolySpan cx = arena.alloc_zero(2u);
    if (arena.oom) return PolySpan{};
    arena.set(cx, 1u, c);
    PolySpan q_unused{}, cur{};
    poly_divmod_schoolbook(arena, cx, mod_p, q_unused, cur);
    cur = arena.compact_to(m0, cur);
    PolySpan acc = arena.clone(cur);
    if (arena.oom) return PolySpan{};

    for (uint8_t bit = 1u; bit < arena.f.bits && !arena.oom; ++bit) {
        const size_t step_m = arena.mark();
        PolySpan sq_p = arena.square_char2(cur);
        PolySpan rem{};
        poly_divmod_schoolbook(arena, sq_p, mod_p, q_unused, rem);
        rem = arena.compact_to(step_m, rem);
        PolySpan new_acc = arena.add(acc, rem);
        // Compact (rem, new_acc) down to m0!
        cur = rem;
        acc = new_acc;
        arena.compact_pair_to(m0, cur, acc);
    }
    return arena.compact_to(m0, acc);
}

// 100% Deterministic `noexcept` Cantor-Zassenhaus (32 SplitMix64 trials + provably terminating
// F_2-basis escape c = 2^0..2^{b-1}!). Writes sorted distinct field roots to `out_roots[0..d-1]`.
// Iterative O(N log N) heapsort with small-N insertion sort (0 recursion for verify_worker_stack.py!).
static inline void sort_u32_iterative(uint32_t* a, size_t n) noexcept {
    if (n <= 1u) return;
    if (n <= 24u) {
        for (size_t i = 1u; i < n; ++i) {
            const uint32_t v = a[i];
            size_t j = i;
            while (j > 0u && a[j - 1u] > v) {
                a[j] = a[j - 1u];
                --j;
            }
            a[j] = v;
        }
        return;
    }
    auto sift_down = [a](size_t root, size_t end) noexcept {
        for (;;) {
            size_t child = (root << 1u) + 1u;
            if (child >= end) break;
            if (child + 1u < end && a[child] < a[child + 1u]) ++child;
            if (a[root] >= a[child]) break;
            const uint32_t tmp = a[root];
            a[root] = a[child];
            a[child] = tmp;
            root = child;
        }
    };
    for (size_t i = (n >> 1u); i > 0u; --i) {
        sift_down(i - 1u, n);
    }
    for (size_t end = n - 1u; end > 0u; --end) {
        const uint32_t tmp = a[0];
        a[0] = a[end];
        a[end] = tmp;
        sift_down(0u, end);
    }
}

CHEETAH_NOINLINE bool cantor_zassenhaus_roots(PolyArena& arena,
                                              PolySpan poly_in,
                                              uint32_t* out_roots,
                                              uint32_t max_roots,
                                              uint32_t& out_count) noexcept {
    out_count = 0u;
    const FieldOps& f = arena.f;
    const size_t m0 = arena.mark();
    PolySpan p = arena.clone(poly_in);
    const int64_t d_s = p.deg();
    if (d_s < 0) return false;
    if (d_s == 0) return true;
    const uint32_t d = static_cast<uint32_t>(d_s);
    if (d > max_roots) return false;

    // Make monic
    const uint32_t inv_lc = f.inv(arena.get(p, p.len - 1u));
    if (inv_lc != 1u) {
        for (size_t i = 0u; i < p.len; ++i) arena.set(p, i, f.mul(arena.get(p, i), inv_lc));
    }

    // Factor out X = 0 if present (reject multiplicity >= 2 at 0!)
    if (arena.get(p, 0u) == 0u) {
        out_roots[out_count++] = 0u;
        PolySpan ps = arena.shift_right(p, 1u);
        p = arena.compact_to(m0, ps);
        if (!p.empty() && arena.get(p, 0u) == 0u) return false;
    }
    if (p.deg() == 0) return true;
    if (p.deg() == 1) {
        out_roots[out_count++] = arena.get(p, 0u);
        sort_u32_iterative(out_roots, out_count);
        return true;
    }

    // Exact splitting + square-free test: X^{2^b} == X (mod p) via O(d) Frobenius squaring!
    {
        const size_t test_m = arena.mark();
        PolySpan x_poly = arena.alloc_zero(2u);
        if (arena.oom) return false;
        arena.set(x_poly, 1u, 1u);
        PolySpan q_unused{}, x_rem{};
        poly_divmod_schoolbook(arena, x_poly, p, q_unused, x_rem);
        x_rem = arena.compact_to(test_m, x_rem);
        const size_t xq_m = arena.mark();
        PolySpan x_q = arena.clone(x_rem);
        for (uint8_t bit = 0u; bit < f.bits && !arena.oom; ++bit) {
            PolySpan sq_p = arena.square_char2(x_q);
            PolySpan rem{};
            poly_divmod_schoolbook(arena, sq_p, p, q_unused, rem);
            x_q = arena.compact_to(xq_m, rem);
        }
        PolySpan diff = arena.add(x_q, x_rem);
        const bool splits = diff.empty();
        arena.restore(test_m);
        if (!splits || arena.oom) return false;
    }

    // Explicit factor stack (sum of factor degrees <= d <= kCoordGcdMaxDeg = 128 => <= 128 active entries!).
    if (d > 128u) return false;
    std::array<PolySpan, 128> fstack{};
    uint32_t fsp = 0u;
    fstack[fsp++] = p;
    const uint32_t mask = f.mask();
    uint64_t sm_state = splitmix64(0xC0FFEEULL ^ (static_cast<uint64_t>(d) * 0x9E3779B97F4A7C15ULL));

    while (fsp > 0u && !arena.oom) {
        PolySpan cur_f = fstack[--fsp];
        const size_t cur_mark = cur_f.off;
        const int64_t df = cur_f.deg();
        if (df <= 0) {
            arena.restore(cur_mark);
            continue;
        }
        if (df == 1) {
            out_roots[out_count++] = arena.get(cur_f, 0u);
            arena.restore(cur_mark);
            continue;
        }
        if (df == 2) {
            uint32_t r1 = 0u, r2 = 0u;
            if (!f.solve_monic_quadratic(arena.get(cur_f, 1u), arena.get(cur_f, 0u), r1, r2)) {
                return false;
            }
            out_roots[out_count++] = r1;
            out_roots[out_count++] = r2;
            arena.restore(cur_mark);
            continue;
        }

        // Factor `cur_f` lives at the top of PolyArena (`cur_mark .. cur_mark + cur_f.len`)!
        bool split_done = false;
        auto try_split = [&](uint32_t c) noexcept -> bool {
            const size_t try_m = arena.mark();
            PolySpan tr = trace_poly_mod_frobenius(arena, c, cur_f);
            PolySpan g = poly_gcd(arena, cur_f, tr);
            const int64_t dg = g.deg();
            if (dg > 0 && dg < df && !arena.oom) {
                PolySpan h{}, rem{};
                poly_divmod_schoolbook(arena, cur_f, g, h, rem);
                if (!rem.empty() || arena.oom) {
                    arena.restore(try_m);
                    return false;
                }
                // Compact (g, h) directly over cur_f at cur_mark (cur_mark < try_m <= g.off <= h.off)!
                arena.compact_pair_to(cur_mark, g, h);
                if (fsp + 2u > fstack.size()) {
                    arena.oom = true;
                    return false;
                }
                fstack[fsp++] = g;
                fstack[fsp++] = h;
                return true;
            }
            arena.restore(try_m);
            return false;
        };

        for (int trial = 0; trial < 32 && !split_done && !arena.oom; ++trial) {
            sm_state = splitmix64(sm_state);
            const uint32_t c = static_cast<uint32_t>(sm_state & mask);
            split_done = try_split(c != 0u ? c : 1u);
        }
        // Provably terminating deterministic escape over the F_2-basis {2^0 .. 2^{b-1}}!
        for (uint8_t bit = 0u; bit < f.bits && !split_done && !arena.oom; ++bit) {
            split_done = try_split(uint32_t{1u} << bit);
        }
        if (!split_done || arena.oom) return false;
    }

    if (arena.oom || out_count != d) return false;
    sort_u32_iterative(out_roots, out_count);
    for (uint32_t i = 1u; i < out_count; ++i) {
        if (out_roots[i] == out_roots[i - 1u]) return false;
    }
    return true;
}

// ============================================================================
// Section 4b: R2-3B.5 Typed SmallPoly Engine, GF32 Subfield-GCD &
//             Cantor / Standard Coordinate-Bit Subspace-GCD Root Splitter
// ============================================================================

constexpr uint32_t kCoordGcdMaxDeg = 128u;

template <uint8_t Bits>
struct SmallPoly {
    using Elem = typename FastField<Bits>::Elem;
    static constexpr uint32_t kMaxLen = kCoordGcdMaxDeg + 1u;
    Elem     c[kMaxLen];
    uint32_t len = 0u;  // Strictly trimmed: len == 0 or c[len - 1] != 0.

    // GCD and exact division only consume c[0..len). Avoid moving two
    // full 129-element arrays through the AArch64 stack for a small factor.
    inline void copy_from(const SmallPoly& src) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
        len = src.len;
        std::memcpy(c, src.c, sizeof(Elem) * len);
#else
        *this = src;
#endif
    }

    inline int32_t deg() const noexcept { return static_cast<int32_t>(len) - 1; }
    inline void trim() noexcept {
        while (len > 0u && c[len - 1u] == 0u) --len;
    }
};

template <uint8_t Bits>
inline void small_poly_make_monic(const FastField<Bits>& ff, SmallPoly<Bits>& p) noexcept {
    using Elem = typename FastField<Bits>::Elem;
    p.trim();
    if (p.len == 0u) return;
    const uint32_t lc = p.c[p.len - 1u];
    if (lc == 1u) return;
    const uint32_t inv_lc = ff.inv(lc);
    for (uint32_t i = 0u; i + 1u < p.len; ++i) {
        const uint32_t v = p.c[i];
        if (v != 0u) p.c[i] = static_cast<Elem>(ff.mul(v, inv_lc));
    }
    p.c[p.len - 1u] = static_cast<Elem>(1u);
}

// Pre-folded scalar-polynomial AXPY: dst[0..count-1] ^= coef * src[0..count-1].
// Hoists tower twiddle constants (k0, k1, k2) and GF(2^8) log-table offsets out of the inner
// loop, reducing GF16 polynomial reduction from 4 to 3 GF8 table lookups with zero inner branches.
template <uint8_t Bits>
inline void small_poly_xor_mul_slice(const FastField<Bits>& ff,
                                     typename FastField<Bits>::Elem* __restrict dst,
                                     const typename FastField<Bits>::Elem* __restrict src,
                                     uint32_t count,
                                     uint32_t coef) noexcept {
    using Elem = typename FastField<Bits>::Elem;
    if (coef == 0u || count == 0u) return;
    if (coef == 1u) {
        for (uint32_t k = 0u; k < count; ++k) dst[k] = static_cast<Elem>(dst[k] ^ src[k]);
        return;
    }
    if constexpr (Bits == 16u) {
        const uint8_t* log_t = kGF256Tables.log_table;
        const uint8_t k0 = tower_lo(static_cast<uint16_t>(coef));
        const uint8_t c1 = tower_hi(static_cast<uint16_t>(coef));
        if (c1 == 0u) {
            const uint8_t* exp_k0 = &kGF256Tables.exp_table[log_t[k0]];
            for (uint32_t k = 0u; k < count; ++k) {
                const uint16_t s = src[k];
                if (s != 0u) {
                    const uint8_t s0 = tower_lo(s);
                    const uint8_t s1 = tower_hi(s);
                    const uint8_t p0 = s0 ? exp_k0[log_t[s0]] : 0u;
                    const uint8_t p1 = s1 ? exp_k0[log_t[s1]] : 0u;
                    dst[k] = static_cast<uint16_t>(dst[k] ^ tower_pack(p0, p1));
                }
            }
            return;
        }
        const uint8_t k1 = gf256_mul(ff.alpha, c1);
        const uint8_t k2 = static_cast<uint8_t>(k0 ^ c1);
        const uint8_t* exp_k0 = (k0 != 0u) ? &kGF256Tables.exp_table[log_t[k0]] : nullptr;
        const uint8_t* exp_k1 = (k1 != 0u) ? &kGF256Tables.exp_table[log_t[k1]] : nullptr;
        const uint8_t* exp_k2 = (k2 != 0u) ? &kGF256Tables.exp_table[log_t[k2]] : nullptr;
        for (uint32_t k = 0u; k < count; ++k) {
            const uint16_t s = src[k];
            if (s != 0u) {
                const uint8_t s0 = tower_lo(s);
                const uint8_t s1 = tower_hi(s);
                const uint8_t s01 = static_cast<uint8_t>(s0 ^ s1);
                const uint8_t p0 = (exp_k0 && s0) ? exp_k0[log_t[s0]] : 0u;
                const uint8_t p1 = (exp_k1 && s1) ? exp_k1[log_t[s1]] : 0u;
                const uint8_t p2 = (exp_k2 && s01) ? exp_k2[log_t[s01]] : 0u;
                dst[k] = static_cast<uint16_t>(
                    dst[k] ^ tower_pack(static_cast<uint8_t>(p0 ^ p1), static_cast<uint8_t>(p0 ^ p2)));
            }
        }
        return;
    } else if constexpr (Bits == 32u) {
        const uint16_t k0 = tower32_lo16(coef);
        const uint16_t c1 = tower32_hi16(coef);
        if (c1 == 0u) {
            for (uint32_t k = 0u; k < count; ++k) {
                const uint32_t s = src[k];
                if (s != 0u) {
                    const uint16_t p0 = tower_mul(tower32_lo16(s), k0, ff.alpha);
                    const uint16_t p1 = tower_mul(tower32_hi16(s), k0, ff.alpha);
                    dst[k] ^= tower32_pack(p0, p1);
                }
            }
            return;
        }
        const uint16_t k1 = tower_mul(ff.beta, c1, ff.alpha);
        const uint16_t k2 = static_cast<uint16_t>(k0 ^ c1);
        for (uint32_t k = 0u; k < count; ++k) {
            const uint32_t s = src[k];
            if (s != 0u) {
                const uint16_t s0 = tower32_lo16(s);
                const uint16_t s1 = tower32_hi16(s);
                const uint16_t p0 = tower_mul(s0, k0, ff.alpha);
                const uint16_t p1 = tower_mul(s1, k1, ff.alpha);
                const uint16_t p2 = tower_mul(static_cast<uint16_t>(s0 ^ s1), k2, ff.alpha);
                dst[k] ^= tower32_pack(static_cast<uint16_t>(p0 ^ p1), static_cast<uint16_t>(p0 ^ p2));
            }
        }
        return;
    } else {
        for (uint32_t k = 0u; k < count; ++k) {
            const uint32_t s = src[k];
            if (s != 0u) dst[k] = static_cast<Elem>(dst[k] ^ ff.mul(coef, s));
        }
    }
}

// In-place `a = a mod mod_p`, where `mod_p` is strictly monic with deg(mod_p) >= 1.
template <uint8_t Bits>
inline void small_poly_rem_monic_inplace(const FastField<Bits>& ff,
                                         SmallPoly<Bits>& a,
                                         const SmallPoly<Bits>& mod_p) noexcept {
    const uint32_t d = mod_p.len - 1u;
    a.trim();
    while (a.len > d) {
        const uint32_t hi = a.len - 1u;
        const uint32_t coef = a.c[hi];
        a.c[hi] = 0u;
        --a.len;
        if (coef != 0u) {
            small_poly_xor_mul_slice(ff, a.c + (hi - d), mod_p.c, d, coef);
        }
        a.trim();
    }
}

// Monic GCD via zero-copy ping-pong Euclidean remainder (0 heap/arena allocations).
template <uint8_t Bits>
inline void small_poly_gcd_monic(const FastField<Bits>& ff,
                                 const SmallPoly<Bits>& a_in,
                                 const SmallPoly<Bits>& b_in,
                                 SmallPoly<Bits>& out_g) noexcept {
    SmallPoly<Bits> r0, r1;
    r0.copy_from(a_in);
    r1.copy_from(b_in);
    r0.trim();
    r1.trim();
    SmallPoly<Bits>* p0 = &r0;
    SmallPoly<Bits>* p1 = &r1;
    while (p1->len > 0u) {
        small_poly_make_monic(ff, *p1);
        if (p1->len == 1u) {
            out_g.c[0] = 1u;
            out_g.len = 1u;
            return;
        }
        small_poly_rem_monic_inplace(ff, *p0, *p1);
        std::swap(p0, p1);
    }
    if (p0->len == 0u) {
        out_g.len = 0u;
        return;
    }
    small_poly_make_monic(ff, *p0);
    out_g.copy_from(*p0);
}

// Exact division `out_q = a / b`, where `b` is strictly monic with deg(b) >= 1.
// Returns true iff remainder is identically zero (works for both monic and non-monic `a`).
template <uint8_t Bits>
inline bool small_poly_div_exact_monic(const FastField<Bits>& ff,
                                       const SmallPoly<Bits>& a_in,
                                       const SmallPoly<Bits>& b,
                                       SmallPoly<Bits>& out_q) noexcept {
    using Elem = typename FastField<Bits>::Elem;
    if (b.len == 0u) return false;
    SmallPoly<Bits> rem;
    rem.copy_from(a_in);
    rem.trim();
    if (rem.len == 0u) {
        out_q.len = 0u;
        return true;
    }
    if (b.len == 1u) {
        out_q.copy_from(rem);
        return true;
    }
    const uint32_t d = b.len - 1u;
    if (rem.len <= d) return false;
    const uint32_t q_len = rem.len - d;
    out_q.len = q_len;
    for (uint32_t hi = rem.len - 1u; hi >= d; --hi) {
        const uint32_t coef = rem.c[hi];
        rem.c[hi] = 0u;
        const uint32_t sh = hi - d;
        out_q.c[sh] = static_cast<Elem>(coef);
        if (coef != 0u) {
            small_poly_xor_mul_slice(ff, rem.c + sh, b.c, d, coef);
        }
        if (hi == d) break;
    }
    for (uint32_t k = 0u; k < d; ++k) {
        if (rem.c[k] != 0u) return false;
    }
    out_q.trim();
    return true;
}

// Compute `out_r = (a(X)^2 ^ c_j * a(X)) mod mod_p`, where `mod_p` is strictly monic
// with 2 <= deg(mod_p) <= kCoordGcdMaxDeg and a.len <= deg(mod_p).
template <uint8_t Bits>
inline void small_poly_sq_plus_c_mod_monic(const FastField<Bits>& ff,
                                           const SmallPoly<Bits>& a,
                                           uint32_t c_j,
                                           const SmallPoly<Bits>& mod_p,
                                           SmallPoly<Bits>& out_r) noexcept {
    using Elem = typename FastField<Bits>::Elem;
    if (a.len == 0u) {
        out_r.len = 0u;
        return;
    }
    const uint32_t d = mod_p.len - 1u;
    const uint32_t sq_len = 2u * a.len - 1u;
    Elem buf[2u * kCoordGcdMaxDeg + 1u];
    std::memset(buf, 0, static_cast<size_t>(sq_len) * sizeof(Elem));
    for (uint32_t i = 0u; i < a.len; ++i) {
        const uint32_t ai = a.c[i];
        if (ai != 0u) buf[2u * i] = static_cast<Elem>(ff.sq(ai));
    }
    if (c_j == 1u) {
        for (uint32_t i = 0u; i < a.len; ++i) {
            buf[i] = static_cast<Elem>(buf[i] ^ a.c[i]);
        }
    } else if (c_j != 0u) {
        for (uint32_t i = 0u; i < a.len; ++i) {
            const uint32_t ai = a.c[i];
            if (ai != 0u) buf[i] = static_cast<Elem>(buf[i] ^ ff.mul(c_j, ai));
        }
    }
    if (sq_len > d) {
        for (uint32_t hi = sq_len - 1u; hi >= d; --hi) {
            const uint32_t coef = buf[hi];
            if (coef != 0u) {
                small_poly_xor_mul_slice(ff, buf + (hi - d), mod_p.c, d, coef);
            }
            if (hi == d) break;
        }
    }
    const uint32_t out_len = std::min<uint32_t>(sq_len, d);
    std::memcpy(out_r.c, buf, static_cast<size_t>(out_len) * sizeof(Elem));
    out_r.len = out_len;
    out_r.trim();
}

// Terminal closed-form solver for monic `p` with 0 <= deg(p) <= 4.
template <uint8_t Bits>
inline bool small_poly_solve_le4(const FieldOps& f,
                                 const SmallPoly<Bits>& p,
                                 uint32_t* out_roots,
                                 uint32_t max_roots,
                                 uint32_t& out_count) noexcept {
    const int32_t d = p.deg();
    if (d < 0) return false;
    if (d == 0) return true;
    const uint32_t du = static_cast<uint32_t>(d);
    if (out_count + du > max_roots) return false;
    if (du == 1u) {
        out_roots[out_count++] = static_cast<uint32_t>(p.c[0]);
        return true;
    }
    if (du == 2u) {
        uint32_t r0 = 0u, r1 = 0u;
        if (!f.solve_monic_quadratic(p.c[1], p.c[0], r0, r1)) return false;
        out_roots[out_count++] = r0;
        out_roots[out_count++] = r1;
        return true;
    }
    if (du == 3u) {
        uint32_t r0 = 0u, r1 = 0u, r2 = 0u;
        if (!f.solve_monic_cubic(p.c[2], p.c[1], p.c[0], r0, r1, r2)) return false;
        out_roots[out_count++] = r0;
        out_roots[out_count++] = r1;
        out_roots[out_count++] = r2;
        return true;
    }
    uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
    if (!f.solve_monic_quartic(p.c[3], p.c[2], p.c[1], p.c[0], r0, r1, r2, r3)) return false;
    out_roots[out_count++] = r0;
    out_roots[out_count++] = r1;
    out_roots[out_count++] = r2;
    out_roots[out_count++] = r3;
    return true;
}

// Coordinate-bit subspace-GCD root splitter for monic `root_poly` (5 <= deg <= 128) over
// coordinate span V_m = span(beta_0 .. beta_{m-1}) (m <= 24).
//   - Stores the ladder rho_0..rho_{m-1} transiently inside `PolyArena` (+0 B workspace, small stack).
//   - If `extract_partial_kernel` is true (GF32 interior G_16 path), non-zero `rho_m` splits
//     `G_int = gcd(root_poly, rho_m)` and writes `out_remainder = root_poly / G_int` (exterior
//     conjugate-pair factors) for GF32 solving instead of failing!
template <uint8_t Bits, typename RangeCheckFn>
CHEETAH_NOINLINE bool coord_gcd_split_roots(const FieldOps& f,
                                            PolyArena& arena,
                                            const SmallPoly<Bits>& root_poly,
                                            uint32_t m,
                                            bool is_cantor,
                                            const StdSubspacePolyCtx* std_sub,
                                            RangeCheckFn&& range_has_valid,
                                            uint32_t* out_roots,
                                            uint32_t max_roots,
                                            uint32_t& out_count,
                                            bool extract_partial_kernel,
                                            SmallPoly<Bits>* out_remainder,
                                            bool& out_arena_oom) noexcept {
    using Elem = typename FastField<Bits>::Elem;
    out_arena_oom = false;
    if (out_remainder) out_remainder->len = 0u;
    const int32_t d_root = root_poly.deg();
    if (d_root < 5 || d_root > static_cast<int32_t>(kCoordGcdMaxDeg) || m < 3u || m > 24u) {
        return false;
    }
    if (!is_cantor && (std_sub == nullptr || m > 16u)) return false;

    const FastField<Bits> ff = FastField<Bits>::from(f);
    const uint32_t stride = static_cast<uint32_t>(d_root);

    struct SplitFrame {
        SmallPoly<Bits> poly{};
        uint32_t        bit = 0u;
        uint32_t        prefix = 0u;
    };
    struct CoordGcdScratch {
        std::array<SplitFrame, 8> stack{};
        SmallPoly<Bits> rho_cur{};
        SmallPoly<Bits> rho_next{};
        SmallPoly<Bits> work_poly{};
        SmallPoly<Bits> g_int{};
        SmallPoly<Bits> cur{};
        SmallPoly<Bits> b_poly{};
        SmallPoly<Bits> a0{};
        SmallPoly<Bits> a1{};
    };

    // Reserve transient flat ladder buffer `rho[0..m-1]` + `CoordGcdScratch` inside PolyArena (+0 B stack!).
    const size_t m0 = arena.mark();
    const size_t total_elems = static_cast<size_t>(m) * static_cast<size_t>(stride);
    const size_t lad_bytes = (total_elems * sizeof(Elem) + alignof(CoordGcdScratch) - 1u) &
                             ~(alignof(CoordGcdScratch) - 1u);
    const size_t total_bytes = lad_bytes + sizeof(CoordGcdScratch) + alignof(CoordGcdScratch);
    const size_t arena_sb = arena.f.sym_bytes;
    const size_t need_arena_syms = (total_bytes + arena_sb - 1u) / arena_sb;
    if (arena.oom || need_arena_syms > arena.cap_syms - arena.top) {
        out_arena_oom = true;
        return false;
    }
    const PolySpan lad_span = arena.alloc_uninit(need_arena_syms);
    if (arena.oom) {
        arena.restore(m0);
        out_arena_oom = true;
        return false;
    }
    uint8_t* raw_base = arena.ptr_of(lad_span.off);
    const uintptr_t aligned_addr =
        (reinterpret_cast<uintptr_t>(raw_base) + alignof(CoordGcdScratch) - 1u) &
        ~static_cast<uintptr_t>(alignof(CoordGcdScratch) - 1u);
    uint8_t* aligned_base = reinterpret_cast<uint8_t*>(aligned_addr);
    Elem* ladder = start_lifetime_array<Elem>(aligned_base, total_elems);
    auto* cg_ws = new (aligned_base + lad_bytes) CoordGcdScratch{};
    auto& stack = cg_ws->stack;
    auto& rho_cur = cg_ws->rho_cur;
    auto& rho_next = cg_ws->rho_next;
    auto& work_poly = cg_ws->work_poly;
    auto& g_int = cg_ws->g_int;
    auto& cur = cg_ws->cur;
    auto& b_poly = cg_ws->b_poly;
    auto& a0 = cg_ws->a0;
    auto& a1 = cg_ws->a1;
    std::array<uint32_t, 24> rho_len{};

    auto get_cj = [&](uint32_t j) noexcept -> uint32_t {
        return is_cantor ? 1u : std_sub->p_basis[j];
    };
    auto eval_sj = [&](uint32_t j, uint32_t prefix) noexcept -> Elem {
        if (prefix == 0u) return static_cast<Elem>(0u);
        if (is_cantor) {
            return static_cast<Elem>(eval_cantor_s_k(f, j, cantor_point(Bits, prefix)));
        }
        return static_cast<Elem>(std_sub->eval_p(f, j, prefix));
    };

    // Step 1: Build subspace polynomial ladder rho_j = s_j(X) mod root_poly for j = 0..m-1
    // and compute rho_m = s_m(X) mod root_poly (exact square-free V_m-splitting witness!).
    rho_cur.c[0] = 0u;
    rho_cur.c[1] = 1u;
    rho_cur.len = 2u;  // s_0(X) = X (deg 1 < d_root)

    for (uint32_t j = 0u; j < m; ++j) {
        rho_len[j] = rho_cur.len;
        if (rho_cur.len > 0u) {
            std::memcpy(ladder + static_cast<size_t>(j) * stride,
                        rho_cur.c,
                        static_cast<size_t>(rho_cur.len) * sizeof(Elem));
        }
        small_poly_sq_plus_c_mod_monic(ff, rho_cur, get_cj(j), root_poly, rho_next);
        rho_cur = rho_next;
    }

    work_poly = root_poly;
    if (rho_cur.len != 0u) {
        if (!extract_partial_kernel || out_remainder == nullptr) {
            arena.restore(m0);
            return false;
        }
        // Extract exact V_m-kernel factor G_int = gcd(root_poly, rho_m) and pass remainder
        // G_conj = root_poly / G_int (exterior conjugate pairs) back to GF32 caller!
        small_poly_gcd_monic(ff, root_poly, rho_cur, g_int);
        if (g_int.deg() <= 0) {
            *out_remainder = root_poly;
            arena.restore(m0);
            return true;
        }
        if (!small_poly_div_exact_monic(ff, root_poly, g_int, *out_remainder)) {
            arena.restore(m0);
            return false;
        }
        work_poly = g_int;
        if (work_poly.deg() <= 4) {
            const bool ok = small_poly_solve_le4(f, work_poly, out_roots, max_roots, out_count);
            arena.restore(m0);
            return ok;
        }
    }

    // Step 2: Iterative top-down DFS bit splitting from bit j = m - 1 down to 0.
    // Pushing the larger >=5-deg sibling and descending into the smaller bounds stack depth <= 4!
    uint32_t fsp = 0u;
    cur = work_poly;
    uint32_t j = m - 1u;
    uint32_t prefix = 0u;

    for (;;) {
        // Invariant: cur is monic with deg(cur) >= 5; all roots have high bits `prefix` above bit `j`.
        const uint32_t d_cur = static_cast<uint32_t>(cur.deg());
        if (j <= 1u || d_cur > (uint32_t{1u} << (j + 1u))) {
            arena.restore(m0);
            return false;
        }

        const Elem shift = eval_sj(j, prefix);
        const uint32_t rlen = rho_len[j];
        if (rlen > 0u) {
            std::memcpy(b_poly.c, ladder + static_cast<size_t>(j) * stride,
                        static_cast<size_t>(rlen) * sizeof(Elem));
            b_poly.len = rlen;
            b_poly.c[0] = static_cast<Elem>(b_poly.c[0] ^ shift);
            b_poly.trim();
        } else if (shift != 0u) {
            b_poly.c[0] = shift;
            b_poly.len = 1u;
        } else {
            b_poly.len = 0u;
        }
        if (b_poly.len >= cur.len) {
            small_poly_rem_monic_inplace(ff, b_poly, cur);
        }

        const uint32_t bit_mask = uint32_t{1u} << j;
        const uint32_t cj = get_cj(j);

        // O(1) single-side shortcuts when all roots of `cur` share bit `j`!
        if (b_poly.len == 0u) {
            if (!range_has_valid(prefix, prefix + bit_mask)) {
                arena.restore(m0);
                return false;
            }
            --j;
            continue;
        }
        if (b_poly.len == 1u) {
            if (static_cast<uint32_t>(b_poly.c[0]) != cj) {
                arena.restore(m0);
                return false;
            }
            prefix |= bit_mask;
            if (!range_has_valid(prefix, prefix + bit_mask)) {
                arena.restore(m0);
                return false;
            }
            --j;
            continue;
        }

        // General split: A_0 = gcd(cur, rho_j ^ s_j(prefix)), A_1 = cur / A_0.
        small_poly_gcd_monic(ff, cur, b_poly, a0);
        const int32_t deg0 = a0.deg();
        if (deg0 < 0) {
            arena.restore(m0);
            return false;
        }
        if (deg0 == 0) {
            // All roots have bit j == 1.
            prefix |= bit_mask;
            if (!range_has_valid(prefix, prefix + bit_mask)) {
                arena.restore(m0);
                return false;
            }
            --j;
            continue;
        }
        if (static_cast<uint32_t>(deg0) == d_cur) {
            // All roots have bit j == 0.
            if (!range_has_valid(prefix, prefix + bit_mask)) {
                arena.restore(m0);
                return false;
            }
            --j;
            continue;
        }

        // True non-trivial split: 0 < deg(a0) < deg(cur).
        if (!small_poly_div_exact_monic(ff, cur, a0, a1)) {
            arena.restore(m0);
            return false;
        }
        const uint32_t p0 = prefix;
        const uint32_t p1 = prefix | bit_mask;
        if (!range_has_valid(p0, p0 + bit_mask) || !range_has_valid(p1, p1 + bit_mask)) {
            arena.restore(m0);
            return false;
        }

        const bool a0_leaf = (a0.deg() <= 4);
        const bool a1_leaf = (a1.deg() <= 4);
        if (a0_leaf && !small_poly_solve_le4(f, a0, out_roots, max_roots, out_count)) {
            arena.restore(m0);
            return false;
        }
        if (a1_leaf && !small_poly_solve_le4(f, a1, out_roots, max_roots, out_count)) {
            arena.restore(m0);
            return false;
        }

        if (a0_leaf && a1_leaf) {
            if (fsp == 0u) break;
            --fsp;
            cur = stack[fsp].poly;
            j = stack[fsp].bit;
            prefix = stack[fsp].prefix;
        } else if (!a0_leaf && a1_leaf) {
            cur = a0;
            prefix = p0;
            --j;
        } else if (a0_leaf && !a1_leaf) {
            cur = a1;
            prefix = p1;
            --j;
        } else {
            // Both children have deg >= 5: push the LARGER one, descend into the SMALLER one.
            if (fsp >= stack.size()) {
                arena.restore(m0);
                return false;
            }
            if (a0.deg() >= a1.deg()) {
                stack[fsp++] = SplitFrame{a0, j - 1u, p0};
                cur = a1;
                prefix = p1;
            } else {
                stack[fsp++] = SplitFrame{a1, j - 1u, p1};
                cur = a0;
                prefix = p0;
            }
            --j;
        }
    }

    arena.restore(m0);
    return true;
}

// ============================================================================
// Section 5: Wire-Exact GRS Descriptor Model (`ShardECModel`)
// ============================================================================

struct ShardECModel {
    ShardECWireDescriptor desc{};
    FieldOps f{};
    uint32_t K = 0u;
    uint32_t R = 0u;
    uint32_t N = 0u;
    uint32_t T = 1u;
    uint32_t t_dim = 0u;
    uint32_t n_par = 1u;
    uint32_t n_dim = 0u;
    uint32_t num_blocks = 1u;
    uint32_t d_gap = 0u;
    bool     is_direct = false;

    DyadicInterval punc_di{};
    DyadicInterval qd_di{};
    uint32_t       punc_lo = 0u;
    uint32_t       punc_hi = 0u;

    // For DirectGF8/GF16 NormCauchy fast O(log^2 R) v_par computation:
    StdSubspacePolyCtx std_sub{};
    DyadicInterval     direct_par_di{};

    void init(const ShardECWireDescriptor& d) noexcept {
        desc = d;
        f = FieldOps::make(d.field_bits, d.tower_alpha, d.tower_beta);
        K = d.K;
        R = d.R;
        N = d.N;
        is_direct = (d.family == ShardECFamily::DirectGF8 || d.family == ShardECFamily::DirectGF16);
        if (is_direct) {
            T = 1u;
            t_dim = 0u;
            n_par = std::max<uint32_t>(1u, N);
            n_dim = 0u;
            num_blocks = 1u;
            d_gap = 0u;
            if (!d.is_raid5 && !d.is_raid6 && R >= 2u) {
                std_sub.init(f);
                direct_par_di = DyadicInterval::decompose(K, K + R);
            }
        } else {
            T = std::max<uint32_t>(1u, d.T);
            t_dim = log2_pow2_u32(T);
            n_par = std::max<uint32_t>(T, d.n_par);
            n_dim = log2_pow2_u32(n_par);
            num_blocks = n_par / T;
            d_gap = d.is_highrate ? (T - R) : (T - K);
            if (d.is_highrate) {
                punc_lo = d.has_spillover ? 0u : R;
                punc_hi = d.has_spillover ? 0u : T;
            } else {
                punc_lo = d.has_spillover ? (K + d.spill_count) : (T + R);
                punc_hi = d.has_spillover ? T : n_par;
            }
            punc_di = DyadicInterval::decompose(punc_lo, punc_hi);
            if (d.has_spillover) {
                const uint32_t qd_lo = d.is_highrate ? R : K;
                qd_di = DyadicInterval::decompose(qd_lo, T);
            }
        }
    }

    inline uint32_t data_coord(uint32_t j) const noexcept {
        if (!desc.is_highrate) return j;
        if (!desc.has_spillover || j < desc.bulk_k) return T + j;
        return R + (j - desc.bulk_k);
    }

    inline uint32_t parity_coord(uint32_t r) const noexcept {
        if (desc.is_highrate) return r;
        if (!desc.has_spillover || r < desc.bulk_r) return T + r;
        return K + (r - desc.bulk_r);
    }

    inline bool coord_to_slot(uint32_t c, uint32_t& out_slot) const noexcept {
        if (desc.is_highrate) {
            if (c < R) {
                out_slot = K + c;
                return true;
            }
            if (c < T) {
                if (desc.has_spillover && c < R + desc.spill_count) {
                    out_slot = desc.bulk_k + (c - R);
                    return true;
                }
                return false;
            }
            const uint32_t j = c - T;
            if (j < desc.bulk_k) {
                out_slot = j;
                return true;
            }
            return false;
        }
        if (c < K) {
            out_slot = c;
            return true;
        }
        if (c < T) {
            if (desc.has_spillover && c < K + desc.spill_count) {
                out_slot = K + desc.bulk_r + (c - K);
                return true;
            }
            return false;
        }
        const uint32_t r = c - T;
        if (r < desc.bulk_r) {
            out_slot = K + r;
            return true;
        }
        return false;
    }

    inline uint32_t alpha_of(uint32_t slot) const noexcept {
        if (is_direct) {
            if (desc.is_raid6) {
                if (slot < K) {
                    return desc.raid6_q_coefs_8 ? desc.raid6_q_coefs_8[slot] : kGF8Tbl.exp_g3[slot];
                }
                return (slot == K) ? 0u : 0xFFFFFFFFu;
            }
            return slot;
        }
        const uint32_t c = (slot < K) ? data_coord(slot) : parity_coord(slot - K);
        return cantor_point(f.bits, c);
    }

    inline bool slot_of_alpha(uint32_t pt, uint32_t& out_slot) const noexcept {
        if (is_direct) {
            if (desc.is_raid6) {
                if (pt == 0u) {
                    out_slot = K;
                    return true;
                }
                if (pt == 0xFFFFFFFFu) {
                    out_slot = K + 1u;
                    return true;
                }
                if (pt >= 256u) return false;
                const uint32_t j = kGF8Tbl.log_g3[pt];
                if (j < K) {
                    out_slot = j;
                    return true;
                }
                return false;
            }
            if (pt < N) {
                out_slot = pt;
                return true;
            }
            return false;
        }
        uint32_t c = 0u;
        if (!cantor_point_to_index(f.bits, pt, n_par, c)) return false;
        return coord_to_slot(c, out_slot);
    }

    inline uint32_t mini_inv_lam_d_at(uint32_t idx) const noexcept {
        if (f.bits == 8u && desc.spill_mini_inv_lam_d_8) {
            return desc.spill_mini_inv_lam_d_8[idx];
        }
        if (f.bits == 16u) {
            if (desc.spill_mini_inv_lam_d_16) return desc.spill_mini_inv_lam_d_16[idx];
            if (desc.spill_mini_inv_lam_d_16_tw) {
                const TowerTwiddle& tw = desc.spill_mini_inv_lam_d_16_tw[idx];
                return tower_pack(tw.k0, static_cast<uint8_t>(tw.k0 ^ tw.k2));
            }
        }
        if (f.bits == 32u && desc.spill_mini_inv_lam_d_32) {
            return desc.spill_mini_inv_lam_d_32[idx];
        }
        return 0u;
    }

    inline uint32_t mini_lam_surv_at(uint32_t idx) const noexcept {
        if (f.bits == 8u && desc.spill_mini_lam_surv_8) {
            return desc.spill_mini_lam_surv_8[idx];
        }
        if (f.bits == 16u) {
            if (desc.spill_mini_lam_surv_16) return desc.spill_mini_lam_surv_16[idx];
            if (desc.spill_mini_lam_surv_16_tw) {
                const TowerTwiddle& tw = desc.spill_mini_lam_surv_16_tw[idx];
                return tower_pack(tw.k0, static_cast<uint8_t>(tw.k0 ^ tw.k2));
            }
        }
        if (f.bits == 32u && desc.spill_mini_lam_surv_32) {
            return desc.spill_mini_lam_surv_32[idx];
        }
        return 0u;
    }

    inline bool has_plan_mini_tables() const noexcept {
        if (!desc.use_minilch) return false;
        if (f.bits == 8u) return desc.spill_mini_lam_surv_8 && desc.spill_mini_inv_lam_d_8;
        if (f.bits == 16u) {
            return (desc.spill_mini_lam_surv_16 && desc.spill_mini_inv_lam_d_16) ||
                   (desc.spill_mini_lam_surv_16_tw && desc.spill_mini_inv_lam_d_16_tw);
        }
        return desc.spill_mini_lam_surv_32 && desc.spill_mini_inv_lam_d_32;
    }

    inline uint32_t dual_weight_parity(uint32_t r) const noexcept {
        if (is_direct) {
            if (desc.is_raid5 || desc.is_raid6) return 1u;
            const uint32_t xr = K + r;
            const uint32_t bp = std_sub.eval_interval_deriv(f, direct_par_di, xr);
            return f.div(K, f.mul(xr, bp));
        }
        if (punc_di.count == 0u) return 1u;
        return punc_di.eval_cantor(f, parity_coord(r), false);
    }

    // Exact O(1) / O(log^2 N) systematic generator matrix entry G[r, d] (NEVER dense on LCH!).
    inline uint32_t g_entry(uint32_t r, uint32_t d) const noexcept {
        if (is_direct) {
            if (desc.is_raid5) return 1u;
            if (desc.is_raid6) {
                if (r == 0u) return 1u;
                return desc.raid6_q_coefs_8 ? desc.raid6_q_coefs_8[d] : kGF8Tbl.exp_g3[d];
            }
            if (f.bits == 8u && desc.direct_parity_mat_8) {
                return desc.direct_parity_mat_8[static_cast<size_t>(r) * K + d];
            }
            if (f.bits == 16u && desc.direct_parity_mat_16) {
                return desc.direct_parity_mat_16[static_cast<size_t>(r) * K + d];
            }
            const uint32_t xr = K + r;
            const uint32_t num = f.mul(f.div(xr, K), K ^ d);
            return f.div(num, xr ^ d);
        }

        const uint32_t ar = alpha_of(K + r);
        const uint32_t ad = alpha_of(d);
        const uint32_t diff_inv = f.inv(ar ^ ad);
        if (!desc.has_spillover) {
            const uint32_t c_blk = desc.is_highrate ? data_coord(d) : parity_coord(r);
            const uint32_t blk = c_blk / T;
            const uint32_t st_val = eval_cantor_s_k(f, t_dim, cantor_point(f.bits, blk * T));
            return f.mul(st_val, diff_inv);
        }
        const bool have_mini = has_plan_mini_tables();
        if (desc.is_highrate) {
            const uint32_t cr = r;
            const uint32_t cd = data_coord(d);
            const uint32_t qd_r = have_mini ? mini_inv_lam_d_at(cr)
                                            : qd_di.eval_cantor(f, cr, false);
            uint32_t mp_d = 0u;
            if (cd < T) {
                mp_d = have_mini ? mini_lam_surv_at(cd - R)
                                 : f.inv(qd_di.eval_cantor(f, cd, true));
            } else {
                const uint32_t qd_d = qd_di.eval_cantor(f, cd, false);
                mp_d = f.div(eval_cantor_s_k(f, t_dim, ad), qd_d);
            }
            return f.mul(f.mul(mp_d, qd_r), diff_inv);
        }
        // LowRate Spillover
        const uint32_t cd = d;
        const uint32_t cr = parity_coord(r);
        const uint32_t qd_d = have_mini ? mini_lam_surv_at(cd)
                                        : qd_di.eval_cantor(f, cd, false);
        uint32_t ab_r = 0u;
        if (cr < T) {
            ab_r = have_mini ? mini_inv_lam_d_at(cr - K)
                             : f.inv(qd_di.eval_cantor(f, cr, true));
        } else {
            const uint32_t qd_r = qd_di.eval_cantor(f, cr, false);
            ab_r = f.div(eval_cantor_s_k(f, t_dim, ar), qd_r);
        }
        return f.mul(f.mul(ab_r, qd_d), diff_inv);
    }

    // Precompute per-target invariant `target_factor[b]` for Path A on-the-fly check-row batching!
    // In LCH HighRate: G[r, d] = target_factor[b] * row_factor(r) / (ar ^ ad)!
    // In LCH LowRate:  G[r, d] = target_factor[b] * row_factor(r) / (ar ^ ad)!
    // Reduces each check row r to O(1) row_factor + 1 Montgomery batch_inv across m_D <= 16 targets!
    void prepare_lch_target_factors(const uint32_t* u_data,
                                    uint32_t m_D,
                                    uint32_t* out_ad,
                                    uint32_t* out_tf) const noexcept {
        const bool have_mini = has_plan_mini_tables();
        for (uint32_t b = 0u; b < m_D; ++b) {
            const uint32_t d = u_data[b];
            const uint32_t ad = alpha_of(d);
            out_ad[b] = ad;
            if (!desc.has_spillover) {
                if (desc.is_highrate) {
                    const uint32_t blk = data_coord(d) / T;
                    out_tf[b] = eval_cantor_s_k(f, t_dim, cantor_point(f.bits, blk * T));
                } else {
                    out_tf[b] = 1u;
                }
            } else if (desc.is_highrate) {
                const uint32_t cd = data_coord(d);
                if (cd < T) {
                    out_tf[b] = have_mini ? mini_lam_surv_at(cd - R)
                                          : f.inv(qd_di.eval_cantor(f, cd, true));
                } else {
                    const uint32_t qd_d = qd_di.eval_cantor(f, cd, false);
                    out_tf[b] = f.div(eval_cantor_s_k(f, t_dim, ad), qd_d);
                }
            } else {
                out_tf[b] = have_mini ? mini_lam_surv_at(d)
                                      : qd_di.eval_cantor(f, d, false);
            }
        }
    }

    inline uint32_t lch_row_factor(uint32_t r) const noexcept {
        const bool have_mini = has_plan_mini_tables();
        if (!desc.has_spillover) {
            if (desc.is_highrate) return 1u;
            const uint32_t blk = parity_coord(r) / T;
            return eval_cantor_s_k(f, t_dim, cantor_point(f.bits, blk * T));
        }
        if (desc.is_highrate) {
            return have_mini ? mini_inv_lam_d_at(r) : qd_di.eval_cantor(f, r, false);
        }
        const uint32_t cr = parity_coord(r);
        if (cr < T) {
            return have_mini ? mini_inv_lam_d_at(cr - K)
                             : f.inv(qd_di.eval_cantor(f, cr, true));
        }
        const uint32_t ar = alpha_of(K + r);
        const uint32_t qd_r = qd_di.eval_cantor(f, cr, false);
        return f.div(eval_cantor_s_k(f, t_dim, ar), qd_r);
    }

    // Unified scaled-Cauchy row factor R(r) across Direct (!RAID-5/6) and ALL LCH profiles
    // (HighRate/LowRate x No-Spillover/Cauchy-Spillover/MiniLCH-Spillover) for ALGO-06:
    //   G[r, d] = R(r) * C(d) / (alpha(K + r) ^ alpha(d)).
    inline uint32_t cauchy_row_factor(uint32_t r) const noexcept {
        if (is_direct) {
            if (desc.is_raid5 || desc.is_raid6) return 1u;
            return f.div(K + r, K);
        }
        return lch_row_factor(r);
    }

    // Compute G[r, u_data[0..m_D-1]] into tiny stack array `out_g[0..m_D-1]` in 1 batch_inv!
    void eval_g_row_batch(uint32_t r,
                          const uint32_t* u_data,
                          uint32_t m_D,
                          const uint32_t* cached_ad,
                          const uint32_t* cached_tf,
                          uint32_t* out_g,
                          uint32_t* tmp_diffs,
                          uint32_t* tmp_inv,
                          uint32_t* tmp_scr) const noexcept {
        if (is_direct) {
            for (uint32_t b = 0u; b < m_D; ++b) {
                out_g[b] = g_entry(r, u_data[b]);
            }
            return;
        }
        const uint32_t ar = alpha_of(K + r);
        const uint32_t rf = lch_row_factor(r);
        for (uint32_t b = 0u; b < m_D; ++b) {
            tmp_diffs[b] = ar ^ cached_ad[b];
        }
        f.batch_inv(tmp_diffs, tmp_inv, tmp_scr, m_D);
        for (uint32_t b = 0u; b < m_D; ++b) {
            out_g[b] = f.mul(f.mul(cached_tf[b], rf), tmp_inv[b]);
        }
    }

    // Fast O(M log M log log M) GRS Syndrome Extraction (NO T <= 262,144 cutoff — works up to 2^24!).
    // Uses `syn_slot0` (size >= M_syn * sb) and writes S[0..out_n-1] into `out_S` (size >= R * sb).
    // Optionally caches `dual_weight_parity(r)` in `v_par_cache` across multi-column solves and
    // accelerates both dual-weight computation and LCH-IFFT via `(kt, pool)`.
    // When `skip_v == true`, `y_par` already carries the parity dual weight `v(y_r)` (e.g. Path B
    // live `lam_par`), preventing erroneous `v(y_r)^2` double-weighting on non-unit-weight codes.
    void compute_grs_syndromes(const uint8_t* y_par,
                               uint8_t* syn_slot0,
                               uint8_t* out_S,
                               uint8_t* opt_gf16_64k_buf,
                               const ShardECKernelTable* kt = nullptr,
                               PinnedThreadPool* pool = nullptr,
                               uint8_t* v_par_cache = nullptr,
                               bool* v_par_ready = nullptr,
                               bool skip_v = false,
                               uint32_t max_moments = 0u) const noexcept {
        const size_t sb = f.sym_bytes;
        const uint32_t out_n = (max_moments > 0u && max_moments < R) ? max_moments : R;
        const bool need_dual_weights =
            !skip_v && (is_direct ? (!desc.is_raid5 && !desc.is_raid6) : (punc_di.count > 0u));

        if (need_dual_weights && v_par_cache != nullptr && v_par_ready != nullptr && !(*v_par_ready)) {
            parallel_for_u32(R, 256u, size_t{64u}, pool, [&](uint32_t r_lo, uint32_t r_hi) noexcept {
                for (uint32_t r = r_lo; r < r_hi; ++r) {
                    f.store_sym(v_par_cache, r, dual_weight_parity(r));
                }
            });
            *v_par_ready = true;
        }
        const bool use_cache = (need_dual_weights && v_par_cache != nullptr &&
                                v_par_ready != nullptr && *v_par_ready);

        if (!is_direct && R > 32u) {
            const uint32_t M = desc.is_highrate ? T : n_par;
            const uint32_t m = desc.is_highrate ? t_dim : n_dim;
            parallel_memset_slab(syn_slot0, static_cast<size_t>(M) * sb, pool);
            parallel_for_u32(R, 256u, size_t{need_dual_weights ? 64u : 16u}, pool,
                             [&](uint32_t r_lo, uint32_t r_hi) noexcept {
                for (uint32_t r = r_lo; r < r_hi; ++r) {
                    const uint32_t yr = f.load_sym(y_par, r);
                    if (yr != 0u) {
                        const uint32_t c = desc.is_highrate ? r : parity_coord(r);
                        const uint32_t vp = !need_dual_weights
                                                ? 1u
                                                : (use_cache ? f.load_sym(v_par_cache, r)
                                                             : dual_weight_parity(r));
                        f.store_sym(syn_slot0, c, (vp == 1u) ? yr : f.mul(vp, yr));
                    }
                }
            });
            run_fast_cantor_fft_leaf(f, m, 0u, syn_slot0, kt, pool, true);
            cantor_to_monomial_inplace_typed(f, syn_slot0, M, kt, pool);
            const LaurentShifts ls = LaurentShifts::compute(m);
            for (uint32_t t = 0u; t < out_n; ++t) {
                uint32_t acc = f.load_sym(syn_slot0, M - 1u - t);
                for (uint32_t j = 0u; j < ls.count; ++j) {
                    const uint32_t sh = ls.shifts[j];
                    if (t >= sh) acc ^= f.load_sym(out_S, t - sh);
                }
                f.store_sym(out_S, t, acc);
            }
            return;
        }

        // Fast DirectGF16 large-R Cantor-bijection syndrome extraction (O(65536 log 65536) for R >= 3277!):
        if (is_direct && f.bits == 16u && R >= 3277u && opt_gf16_64k_buf != nullptr) {
            constexpr uint32_t M16 = 65536u;
            std::memset(opt_gf16_64k_buf, 0, size_t{M16} * 2u);
            parallel_for_u32(R, 256u, size_t{64u}, pool, [&](uint32_t r_lo, uint32_t r_hi) noexcept {
                for (uint32_t r = r_lo; r < r_hi; ++r) {
                    const uint32_t yr = f.load_sym(y_par, r);
                    if (yr != 0u) {
                        uint32_t c_idx = 0u;
                        (void)cantor_point_to_index(16u, K + r, M16, c_idx);
                        const uint32_t vp = !need_dual_weights
                                                ? 1u
                                                : (use_cache ? f.load_sym(v_par_cache, r)
                                                             : dual_weight_parity(r));
                        f.store_sym(opt_gf16_64k_buf, c_idx, (vp == 1u) ? yr : f.mul(vp, yr));
                    }
                }
            });
            run_fast_cantor_fft_leaf(f, 16u, 0u, opt_gf16_64k_buf, kt, pool, true);
            cantor_to_monomial_inplace_typed(f, opt_gf16_64k_buf, M16, kt, pool);
            // s_16(X) = X^65536 + X => Laurent shift = 65535 > R-1 (0 XORs for all t < 65535!).
            for (uint32_t t = 0u; t < out_n; ++t) {
                f.store_sym(out_S, t, f.load_sym(opt_gf16_64k_buf, M16 - 1u - t));
            }
            return;
        }

        // Direct R == 4 unrolled 4-moment fastpath (register-resident S0..S3, zero memset/xor_sym traffic).
        if (R == 4u) {
            uint32_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint32_t yr = f.load_sym(y_par, r);
                if (yr == 0u) continue;
                const uint32_t vp = !need_dual_weights
                                        ? 1u
                                        : (use_cache ? f.load_sym(v_par_cache, r)
                                                     : dual_weight_parity(r));
                const uint32_t w0 = (vp == 1u) ? yr : f.mul(vp, yr);
                s0 ^= w0;
                const uint32_t a = alpha_of(K + r);
                if (a != 0u) {
                    const uint32_t w1 = f.mul(w0, a);
                    const uint32_t w2 = f.mul(w1, a);
                    const uint32_t w3 = f.mul(w2, a);
                    s1 ^= w1;
                    s2 ^= w2;
                    s3 ^= w3;
                }
            }
            f.store_sym(out_S, 0u, s0);
            f.store_sym(out_S, 1u, s1);
            f.store_sym(out_S, 2u, s2);
            f.store_sym(out_S, 3u, s3);
            return;
        }

        // Direct small-R Vandermonde moment accumulation: S_t = XOR_r (v_par[r] * y_par[r]) * alpha_{K+r}^t
        std::memset(out_S, 0, static_cast<size_t>(out_n) * sb);
        for (uint32_t r = 0u; r < R; ++r) {
            const uint32_t yr = f.load_sym(y_par, r);
            if (yr == 0u) continue;
            const uint32_t vp = !need_dual_weights
                                    ? 1u
                                    : (use_cache ? f.load_sym(v_par_cache, r)
                                                 : dual_weight_parity(r));
            uint32_t term = (vp == 1u) ? yr : f.mul(vp, yr);
            const uint32_t a = alpha_of(K + r);
            f.xor_sym(out_S, 0u, term);
            for (uint32_t t = 1u; t < out_n; ++t) {
                term = f.mul(term, a);
                if (term == 0u) break;
                f.xor_sym(out_S, t, term);
            }
        }
    }

    // Helper: check whether coordinate interval [lo, hi) contains at least one valid wire coordinate.
    inline bool coord_range_has_valid(uint32_t lo, uint32_t hi) const noexcept {
        if (lo >= hi) return false;
        if (is_direct) {
            return lo < N;
        }
        if (desc.is_highrate) {
            const uint32_t b0_end = R + (desc.has_spillover ? desc.spill_count : 0u);
            return (lo < b0_end) || (lo < T + desc.bulk_k && hi > T);
        }
        const uint32_t b0_end = K + (desc.has_spillover ? desc.spill_count : 0u);
        return (lo < b0_end) || (lo < T + desc.bulk_r && hi > T);
    }

    // Tier 3c (R2-3B.5): GF32 Subfield-GCD + Cantor/Direct Coordinate-Bit Subspace-GCD root finder
    // for 5 <= L <= kCoordGcdMaxDeg (128) at N > 256. Sets `out_need_cz_fallback` only if arena
    // unexpectedly lacks ladder headroom or a non-standard basis is encountered.
    CHEETAH_NOINLINE bool locate_roots_coord_gcd(PolyArena& arena,
                                                 PolySpan tilde_lam,
                                                 uint32_t L,
                                                 uint32_t inv_lc,
                                                 uint32_t* out_roots,
                                                 uint32_t& out_count,
                                                 bool& out_need_cz_fallback) const noexcept {
        out_count = 0u;
        out_need_cz_fallback = false;
        if (L < 5u || L > kCoordGcdMaxDeg) return false;
        if (!is_direct && (!desc.use_standard_cantor || desc.gamma != 0u)) {
            out_need_cz_fallback = true;
            return false;
        }
        if (is_direct && (f.bits != 16u || desc.is_raid5 || desc.is_raid6)) {
            out_need_cz_fallback = true;
            return false;
        }

        auto range_ok = [&](uint32_t lo, uint32_t hi) noexcept -> bool {
            return coord_range_has_valid(lo, hi);
        };

        if (f.bits == 16u) {
            SmallPoly<16u> poly{};
            for (uint32_t i = 0u; i <= L; ++i) {
                const uint32_t c = arena.get(tilde_lam, i);
                poly.c[i] = static_cast<uint16_t>((inv_lc == 1u) ? c : f.mul(c, inv_lc));
            }
            poly.c[L] = 1u;
            poly.len = L + 1u;
            const uint32_t m = is_direct ? log2_pow2_u32(next_pow2_u32(N)) : n_dim;
            bool oom = false;
            const bool ok = coord_gcd_split_roots<16u>(
                f, arena, poly, m, !is_direct, is_direct ? &std_sub : nullptr,
                range_ok, out_roots, L, out_count, false, nullptr, oom);
            if (oom) {
                out_need_cz_fallback = true;
                return false;
            }
            return ok && out_count == L;
        }

        if (f.bits == 32u) {
            // GF32 Subfield-GCD: decompose monic tilde_lam(X) = P_0(X) + v * P_1(X) in GF(2^16)[X].
            const FieldOps f16 = FieldOps::make(16u, f.alpha, f.beta);
            const FastField<16u> ff16 = FastField<16u>::from(f16);
            SmallPoly<16u> p0{};
            SmallPoly<16u> p1{};
            for (uint32_t i = 0u; i <= L; ++i) {
                const uint32_t raw = arena.get(tilde_lam, i);
                const uint32_t c = (inv_lc == 1u) ? raw : f.mul(raw, inv_lc);
                p0.c[i] = tower32_lo16(c);
                p1.c[i] = tower32_hi16(c);
            }
            p0.c[L] = 1u;
            p1.c[L] = 0u;
            p0.len = L + 1u;
            p1.len = L;
            p1.trim();

            // If n_dim <= 16, all valid coordinates lie in GF(2^16) => P_1 must be identically 0.
            if (n_dim <= 16u && p1.len != 0u) return false;

            SmallPoly<16u> g16{};
            SmallPoly<32u> q_ext{};
            if (p1.len == 0u) {
                g16.copy_from(p0);
                q_ext.len = 0u;
            } else {
                small_poly_gcd_monic(ff16, p0, p1, g16);
                if (g16.deg() <= 0) {
                    g16.len = 0u;
                    for (uint32_t i = 0u; i <= L; ++i) {
                        const uint16_t lo = (i < p0.len) ? p0.c[i] : 0u;
                        const uint16_t hi = (i < p1.len) ? p1.c[i] : 0u;
                        q_ext.c[i] = tower32_pack(lo, hi);
                    }
                    q_ext.len = L + 1u;
                } else {
                    // Zero GF32 muls: Q_ext = (P_0 / G_16) + v * (P_1 / G_16) purely in 16-bit GF16!
                    SmallPoly<16u> q0{};
                    SmallPoly<16u> q1{};
                    if (!small_poly_div_exact_monic(ff16, p0, g16, q0) ||
                        !small_poly_div_exact_monic(ff16, p1, g16, q1)) {
                        return false;
                    }
                    const uint32_t q_len = q0.len;
                    for (uint32_t i = 0u; i < q_len; ++i) {
                        const uint16_t lo = q0.c[i];
                        const uint16_t hi = (i < q1.len) ? q1.c[i] : 0u;
                        q_ext.c[i] = tower32_pack(lo, hi);
                    }
                    q_ext.len = q_len;
                    q_ext.trim();
                }
            }

            // Step A: Solve interior/conjugate-pair factor G_16 purely in 16-bit GF16.
            SmallPoly<16u> g_conj{};
            if (g16.deg() > 0) {
                if (g16.deg() <= 4) {
                    const uint32_t saved_cnt = out_count;
                    if (!small_poly_solve_le4(f16, g16, out_roots, L, out_count)) {
                        // May contain exterior GF(2^32)/GF(2^16) conjugate pair(s); defer to GF32.
                        out_count = saved_cnt;
                        if (n_dim <= 16u) return false;
                        g_conj.copy_from(g16);
                    }
                } else {
                    const uint32_t m16 = std::min<uint32_t>(n_dim, 16u);
                    const bool allow_conj = (n_dim > 16u);
                    bool oom = false;
                    const bool ok = coord_gcd_split_roots<16u>(
                        f16, arena, g16, m16, true, nullptr, range_ok,
                        out_roots, L, out_count, allow_conj, allow_conj ? &g_conj : nullptr, oom);
                    if (oom) {
                        out_need_cz_fallback = true;
                        return false;
                    }
                    if (!ok) return false;
                }
            }

            // Step B: Solve any exterior conjugate-pair factor G_conj in GF32.
            if (g_conj.deg() > 0) {
                SmallPoly<32u> gc32{};
                for (uint32_t i = 0u; i < g_conj.len; ++i) gc32.c[i] = g_conj.c[i];
                gc32.len = g_conj.len;
                if (gc32.deg() <= 4) {
                    if (!small_poly_solve_le4(f, gc32, out_roots, L, out_count)) return false;
                } else {
                    bool oom = false;
                    const bool ok = coord_gcd_split_roots<32u>(
                        f, arena, gc32, n_dim, true, nullptr, range_ok,
                        out_roots, L, out_count, false, nullptr, oom);
                    if (oom) {
                        out_need_cz_fallback = true;
                        return false;
                    }
                    if (!ok) return false;
                }
            }

            // Step C: Solve remaining exterior factor Q_ext in GF32.
            if (q_ext.deg() > 0) {
                if (q_ext.deg() <= 4) {
                    if (!small_poly_solve_le4(f, q_ext, out_roots, L, out_count)) return false;
                } else {
                    bool oom = false;
                    const bool ok = coord_gcd_split_roots<32u>(
                        f, arena, q_ext, n_dim, true, nullptr, range_ok,
                        out_roots, L, out_count, false, nullptr, oom);
                    if (oom) {
                        out_need_cz_fallback = true;
                        return false;
                    }
                    if (!ok) return false;
                }
            }
            return out_count == L;
        }

        out_need_cz_fallback = true;
        return false;
    }

    // Tiered deterministic `noexcept` root finder & validator (0 heap allocations!).
    // Validates exactly L distinct surviving user slots in [0, N) \ erased_slots.
    // Writes sorted ascending slots into `out_slots[0..out_count-1]`.
    bool locate_roots(PolyArena& arena,
                      FftMulScratch& fft,
                      PolySpan tilde_lam,
                      const uint32_t* erased_d,
                      uint32_t s_D,
                      const uint32_t* erased_p,
                      uint32_t s_P,
                      uint32_t* out_slots,
                      uint32_t max_slots,
                      uint32_t& out_count,
                      uint8_t* extra_scratch = nullptr,
                      size_t extra_scratch_bytes = 0u) const noexcept {
        out_count = 0u;
        tilde_lam = arena.trim(tilde_lam);
        const int64_t L_s = tilde_lam.deg();
        if (L_s < 0) return false;
        if (L_s == 0) return true;
        const uint32_t L = static_cast<uint32_t>(L_s);
        if (L > max_slots) return false;

        const uint32_t lc = arena.get(tilde_lam, L);
        if (lc == 0u) return false;
        const uint32_t inv_lc = (lc == 1u) ? 1u : f.inv(lc);
        auto coeff = [&](uint32_t idx) noexcept -> uint32_t {
            const uint32_t c = arena.get(tilde_lam, idx);
            return (inv_lc == 1u) ? c : f.mul(c, inv_lc);
        };

        auto is_erased = [&](uint32_t slot) noexcept -> bool {
            if (slot < K) {
                return std::binary_search(erased_d, erased_d + s_D, slot);
            }
            return std::binary_search(erased_p, erased_p + s_P, slot - K);
        };

        // Tier 1: L == 1 -> O(1) lookup
        if (L == 1u) {
            uint32_t slot = 0u;
            if (!slot_of_alpha(coeff(0u), slot) || is_erased(slot)) return false;
            out_slots[0] = slot;
            out_count = 1u;
            return true;
        }

        // Tier 2a: L == 2 -> O(1) recursive Artin-Schreier quadratic solver
        if (L == 2u) {
            uint32_t r1 = 0u, r2 = 0u;
            if (!f.solve_monic_quadratic(coeff(1u), coeff(0u), r1, r2)) {
                return false;
            }
            uint32_t s1 = 0u, s2 = 0u;
            if (!slot_of_alpha(r1, s1) || !slot_of_alpha(r2, s2) || s1 == s2 ||
                is_erased(s1) || is_erased(s2)) {
                return false;
            }
            if (s1 > s2) std::swap(s1, s2);
            out_slots[0] = s1;
            out_slots[1] = s2;
            out_count = 2u;
            return true;
        }

        // Tier 2b (R2-3B.3): L == 3 -> O(1) closed-form characteristic-2 cubic solver (all N)
        if (L == 3u) {
            uint32_t r0 = 0u, r1 = 0u, r2 = 0u;
            if (!f.solve_monic_cubic(coeff(2u), coeff(1u), coeff(0u), r0, r1, r2)) {
                return false;
            }
            uint32_t s[3]{};
            if (!slot_of_alpha(r0, s[0]) || !slot_of_alpha(r1, s[1]) || !slot_of_alpha(r2, s[2]) ||
                is_erased(s[0]) || is_erased(s[1]) || is_erased(s[2])) {
                return false;
            }
            if (s[0] > s[1]) std::swap(s[0], s[1]);
            if (s[1] > s[2]) std::swap(s[1], s[2]);
            if (s[0] > s[1]) std::swap(s[0], s[1]);
            if (s[0] == s[1] || s[1] == s[2]) return false;
            out_slots[0] = s[0];
            out_slots[1] = s[1];
            out_slots[2] = s[2];
            out_count = 3u;
            return true;
        }

        // Tier 2c (R2-3B.3): L == 4 -> O(1) closed-form characteristic-2 Ferrari quartic (all N)
        if (L == 4u) {
            uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
            if (!f.solve_monic_quartic(coeff(3u), coeff(2u), coeff(1u), coeff(0u), r0, r1, r2, r3)) {
                return false;
            }
            uint32_t s[4]{};
            if (!slot_of_alpha(r0, s[0]) || !slot_of_alpha(r1, s[1]) ||
                !slot_of_alpha(r2, s[2]) || !slot_of_alpha(r3, s[3]) ||
                is_erased(s[0]) || is_erased(s[1]) || is_erased(s[2]) || is_erased(s[3])) {
                return false;
            }
            sort_u32_iterative(s, 4u);
            if (s[0] == s[1] || s[1] == s[2] || s[2] == s[3]) return false;
            out_slots[0] = s[0];
            out_slots[1] = s[1];
            out_slots[2] = s[2];
            out_slots[3] = s[3];
            out_count = 4u;
            return true;
        }

        // Tier 3a: Small N (N <= 256, L >= 5) -> SIMD 256-point GF8 Chien or scalar Horner search
        if (N <= 256u) {
            if (f.bits == 8u && fft.kt != nullptr && fft.kt->eval_poly_gf8_256 != nullptr &&
                tilde_lam.len >= 1u) {
                uint64_t rbits[4]{};
                fft.kt->eval_poly_gf8_256(arena.ptr_of(tilde_lam.off), tilde_lam.len, rbits);
                if ((rbits[0] | rbits[1] | rbits[2] | rbits[3]) == 0u) return false;
                for (uint32_t slot = 0u; slot < N; ++slot) {
                    if (is_erased(slot)) continue;
                    const uint32_t a = alpha_of(slot);
                    if (((rbits[a >> 6u] >> (a & 63u)) & 1u) != 0u) {
                        if (out_count >= L) return false;
                        out_slots[out_count++] = slot;
                    }
                }
                return out_count == L;
            }
            for (uint32_t slot = 0u; slot < N; ++slot) {
                if (is_erased(slot)) continue;
                if (arena.eval_horner(tilde_lam, alpha_of(slot)) == 0u) {
                    if (out_count >= L) return false;
                    out_slots[out_count++] = slot;
                }
            }
            return out_count == L;
        }

        // Tier 3b: Large L -> Input-pruned LCH-FFT in O(domain * log L), parallel across cosets!
        // Domain-aware crossover between scalar Coordinate-GCD (Tier 3c) and SIMD LCH-FFT (Tier 3b):
        //   - GF16 / small-GF32 (domain <= 65536):         Coord-GCD for L <= 64, SIMD FFT for L > 64
        //   - GF32 large domain > 65536 (e.g. 65537+1000): Subfield+Coord-GCD for L <= 128, SIMD FFT for L > 128
        // For DirectGF16 (`domain == 65536`), L > 64 => q_sz >= 128 => n_blks <= 512, pruning cosets strictly
        // via `kGF8Tbl.cb8_fwd[hb] <= ((N - 1) >> 8)` (guardrail: cb8_fwd[2] != 2).
        const uint32_t domain = is_direct ? (uint32_t{1u} << f.bits) : n_par;
        const uint32_t coord_gcd_cutoff =
            (f.bits == 32u && domain > 65536u) ? kCoordGcdMaxDeg : 64u;
        if (L > coord_gcd_cutoff) {
            const uint32_t q_sz = std::min<uint32_t>(domain, next_pow2_u32(L + 1u));
            const uint32_t q_dim = log2_pow2_u32(q_sz);
            if (q_sz > fft.slot_syms) return false;
            const size_t sb = f.sym_bytes;
            const size_t q_bytes = static_cast<size_t>(q_sz) * sb;
            uint8_t* cantor_c = fft.buf[0];
            uint8_t* blk_vals = fft.buf[1];
            std::memcpy(cantor_c, arena.ptr_of(tilde_lam.off), tilde_lam.len * sb);
            if (q_sz > tilde_lam.len) {
                std::memset(cantor_c + tilde_lam.len * sb, 0, (q_sz - tilde_lam.len) * sb);
            }
            monomial_to_cantor_inplace_typed(f, cantor_c, q_sz, fft.kt, fft.pool);

            const uint32_t n_blks = domain / q_sz;
            // For DirectGF16 (`n_blks <= 512` since L > 64 => q_sz >= 128), collect only cosets
            // containing at least one high byte `hb` with `cb8_fwd[hb] <= ((N - 1) >> 8)`!
            // Carve `direct_active[512]` from `arena` (+0 B stack!) when 1,024 GF16 symbols fit.
            const size_t da_mark = arena.mark();
            uint32_t* direct_active = nullptr;
            uint32_t work_blks = n_blks;
            bool use_direct_list = false;
            if (is_direct && f.bits == 16u && n_blks <= 512u && N > 0u) {
                const size_t align_pad = (arena.top & 1u);
                if (!arena.oom && arena.cap_syms - arena.top >= 1024u + align_pad) {
                    if (align_pad != 0u) (void)arena.alloc_uninit(align_pad);
                    PolySpan da_sp = arena.alloc_uninit(1024u);
                    direct_active = start_lifetime_array<uint32_t>(arena.ptr_of(da_sp.off), 512u);
                    use_direct_list = true;
                }
            }
            if (use_direct_list) {
                const uint32_t max_hi_val = (N - 1u) >> 8u;
                work_blks = 0u;
                for (uint32_t b = 0u; b < n_blks; ++b) {
                    const uint32_t base_c = b * q_sz;
                    bool has_valid_hi = false;
                    if (q_sz <= 256u) {
                        const uint32_t hb = (base_c >> 8u) & 0xFFu;
                        has_valid_hi = (kGF8Tbl.cb8_fwd[hb] <= max_hi_val);
                    } else {
                        const uint32_t hb_lo = (base_c >> 8u) & 0xFFu;
                        const uint32_t hb_cnt = q_sz >> 8u;
                        for (uint32_t k = 0u; k < hb_cnt; ++k) {
                            if (kGF8Tbl.cb8_fwd[hb_lo + k] <= max_hi_val) {
                                has_valid_hi = true;
                                break;
                            }
                        }
                    }
                    if (has_valid_hi) direct_active[work_blks++] = b;
                }
            }

            auto blk_of = [&](uint32_t idx) noexcept -> uint32_t {
                return use_direct_list ? direct_active[idx] : idx;
            };

            // Carve shared FastCantorCtx (+0 B stack!) from `arena` when space permits, else from
            // `extra_scratch` (`ws.collab_rank_buf`, idle throughout key-equation & root location).
            uint8_t* extra_cur = extra_scratch;
            size_t extra_rem = extra_scratch_bytes;
            if (extra_cur != nullptr && extra_rem > 0u) {
                const uintptr_t ep = reinterpret_cast<uintptr_t>(extra_cur);
                const uintptr_t ep_al = (ep + size_t{63u}) & ~size_t{63u};
                const size_t ep_pad = static_cast<size_t>(ep_al - ep);
                if (ep_pad < extra_rem) {
                    extra_cur += ep_pad;
                    extra_rem -= ep_pad;
                } else {
                    extra_cur = nullptr;
                    extra_rem = 0u;
                }
            }
            FastCantorCtx* shared_ctx = nullptr;
            {
                const size_t align_mask = (alignof(FastCantorCtx) / sb > 1u) ? (alignof(FastCantorCtx) / sb - 1u) : 0u;
                const size_t pad_syms = (align_mask != 0u) ? ((align_mask + 1u - (arena.top & align_mask)) & align_mask) : 0u;
                const size_t ctx_syms = (sizeof(FastCantorCtx) + sb - 1u) / sb;
                if (!arena.oom && arena.cap_syms - arena.top >= pad_syms + ctx_syms) {
                    if (pad_syms != 0u) (void)arena.alloc_uninit(pad_syms);
                    PolySpan ctx_sp = arena.alloc_uninit(ctx_syms);
                    shared_ctx = ::new (static_cast<void*>(arena.ptr_of(ctx_sp.off))) FastCantorCtx();
                } else if (extra_cur != nullptr) {
                    const size_t ctx_al = (sizeof(FastCantorCtx) + size_t{63u}) & ~size_t{63u};
                    if (extra_rem >= ctx_al) {
                        shared_ctx = ::new (static_cast<void*>(extra_cur)) FastCantorCtx();
                        extra_cur += ctx_al;
                        extra_rem -= ctx_al;
                    }
                }
                if (shared_ctx != nullptr) {
                    shared_ctx->init(f, q_dim, 0u);
                }
            }
            const size_t slot_stride = (q_bytes + size_t{63u}) & ~size_t{63u};
            const size_t fft_slot_bytes = fft.slot_syms * sb;
            const uint32_t b1_slots = (slot_stride > 0u) ? static_cast<uint32_t>(fft_slot_bytes / slot_stride) : 0u;
            const uintptr_t out_lo = reinterpret_cast<uintptr_t>(out_slots);
            const uintptr_t out_hi = out_lo + static_cast<size_t>(std::max<uint32_t>(1u, max_slots)) * sizeof(uint32_t);
            const bool b2_disjoint =
                (fft.buf[2] != nullptr) &&
                ((reinterpret_cast<uintptr_t>(fft.buf[2]) + fft_slot_bytes <= out_lo) ||
                 (out_hi <= reinterpret_cast<uintptr_t>(fft.buf[2])));
            const uint32_t b2_slots = b2_disjoint ? b1_slots : 0u;
            uint8_t* arena_blk_base = nullptr;
            uint32_t arena_slots = 0u;
            if (slot_stride > 0u && !arena.oom && arena.top < arena.cap_syms) {
                const uintptr_t cur_p = reinterpret_cast<uintptr_t>(arena.ptr_of(arena.top));
                const uintptr_t al_p = (cur_p + size_t{63u}) & ~size_t{63u};
                const size_t pad_s = static_cast<size_t>((al_p - cur_p + sb - 1u) / sb);
                if (arena.cap_syms - arena.top > pad_s) {
                    const size_t avail_b = (arena.cap_syms - arena.top - pad_s) * sb;
                    arena_slots = static_cast<uint32_t>(avail_b / slot_stride);
                    if (arena_slots > 0u) {
                        if (pad_s != 0u) (void)arena.alloc_uninit(pad_s);
                        const size_t take_syms = (static_cast<size_t>(arena_slots) * slot_stride) / sb;
                        PolySpan ab_sp = arena.alloc_uninit(take_syms);
                        arena_blk_base = arena.ptr_of(ab_sp.off);
                    }
                }
            }
            uint8_t* extra_blk_base = nullptr;
            uint32_t extra_slots = 0u;
            if (slot_stride > 0u && extra_cur != nullptr && extra_rem >= slot_stride) {
                extra_blk_base = extra_cur;
                extra_slots = static_cast<uint32_t>(extra_rem / slot_stride);
            }
            const uint32_t ws_par_slots = b1_slots + b2_slots + arena_slots + extra_slots;
            if (shared_ctx != nullptr && fft.pool != nullptr && fft.pool->num_threads() > 1u &&
                work_blks >= 4u && ws_par_slots >= 2u) {
                std::atomic<uint32_t> found_cnt{0u};
                std::atomic<bool> bad{false};
                const uint32_t nt = std::min<uint32_t>(
                    ws_par_slots, std::min<uint32_t>(fft.pool->num_threads(), work_blks / 2u));
                auto ws_blk_for_tid = [&](uint32_t tid) noexcept -> uint8_t* {
                    if (tid < b1_slots) {
                        return blk_vals + static_cast<size_t>(tid) * slot_stride;
                    }
                    const uint32_t r1 = tid - b1_slots;
                    if (r1 < b2_slots) {
                        return fft.buf[2] + static_cast<size_t>(r1) * slot_stride;
                    }
                    const uint32_t r2 = r1 - b2_slots;
                    if (r2 < arena_slots) {
                        return arena_blk_base + static_cast<size_t>(r2) * slot_stride;
                    }
                    return extra_blk_base + static_cast<size_t>(r2 - arena_slots) * slot_stride;
                };
                if (!fft.pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                        uint8_t* blk_thr = ws_blk_for_tid(tid);
                        const uint32_t w_lo = static_cast<uint32_t>((static_cast<uint64_t>(work_blks) * tid) / nthr);
                        const uint32_t w_hi = static_cast<uint32_t>((static_cast<uint64_t>(work_blks) * (tid + 1u)) / nthr);
                        for (uint32_t wi = w_lo; wi < w_hi; ++wi) {
                            if (bad.load(std::memory_order_relaxed)) return;
                            const uint32_t base_c = blk_of(wi) * q_sz;
                            std::memcpy(blk_thr, cantor_c, q_bytes);
                            run_fast_cantor_coset_leaf_1t(*shared_ctx, cantor_point(f.bits, base_c), blk_thr, fft.kt);
                            for (uint32_t i = 0u; i < q_sz; ++i) {
                                if (f.load_sym(blk_thr, i) == 0u) {
                                    const uint32_t c = base_c + i;
                                    uint32_t slot = 0u;
                                    const bool ok = is_direct ? slot_of_alpha(cantor_point(f.bits, c), slot)
                                                              : coord_to_slot(c, slot);
                                    if (!ok || is_erased(slot)) {
                                        bad.store(true, std::memory_order_relaxed);
                                        return;
                                    }
                                    const uint32_t pos = found_cnt.fetch_add(1u, std::memory_order_relaxed);
                                    if (pos >= L) {
                                        bad.store(true, std::memory_order_relaxed);
                                        return;
                                    }
                                    out_slots[pos] = slot;
                                }
                            }
                        }
                    })) {
                    arena.restore(da_mark);
                    return false;
                }
                arena.restore(da_mark);
                if (bad.load(std::memory_order_acquire)) return false;
                out_count = found_cnt.load(std::memory_order_acquire);
            } else {
                for (uint32_t wi = 0u; wi < work_blks; ++wi) {
                    const uint32_t base_c = blk_of(wi) * q_sz;
                    std::memcpy(blk_vals, cantor_c, q_bytes);
                    if (shared_ctx != nullptr) {
                        run_fast_cantor_coset_leaf_1t(*shared_ctx, cantor_point(f.bits, base_c), blk_vals, fft.kt);
                    } else {
                        run_fast_cantor_fft_leaf(f, q_dim, cantor_point(f.bits, base_c), blk_vals, fft.kt, fft.pool, false);
                    }
                    for (uint32_t i = 0u; i < q_sz; ++i) {
                        if (f.load_sym(blk_vals, i) == 0u) {
                            const uint32_t c = base_c + i;
                            uint32_t slot = 0u;
                            const bool ok = is_direct ? slot_of_alpha(cantor_point(f.bits, c), slot)
                                                      : coord_to_slot(c, slot);
                            if (!ok || is_erased(slot)) {
                                arena.restore(da_mark);
                                return false;
                            }
                            if (out_count >= L) {
                                arena.restore(da_mark);
                                return false;
                            }
                            out_slots[out_count++] = slot;
                        }
                    }
                }
                arena.restore(da_mark);
            }
            if (out_count != L) return false;
            sort_u32_iterative(out_slots, out_count);
            for (uint32_t i = 1u; i < out_count; ++i) {
                if (out_slots[i] == out_slots[i - 1u]) return false;
            }
            return true;
        }

        // Tier 3c (R2-3B.5): Outlined so raw_roots[128] never sits on Tier 3b's stack frame.
        return locate_roots_tier3c(arena, tilde_lam, L, inv_lc, erased_d, s_D, erased_p, s_P,
                                   out_slots, out_count);
    }

    CHEETAH_NOINLINE bool locate_roots_tier3c(PolyArena& arena,
                                              PolySpan tilde_lam,
                                              uint32_t L,
                                              uint32_t inv_lc,
                                              const uint32_t* erased_d,
                                              uint32_t s_D,
                                              const uint32_t* erased_p,
                                              uint32_t s_P,
                                              uint32_t* out_slots,
                                              uint32_t& out_count) const noexcept {
        auto is_erased = [&](uint32_t slot) noexcept -> bool {
            if (slot < K) {
                return std::binary_search(erased_d, erased_d + s_D, slot);
            }
            return std::binary_search(erased_p, erased_p + s_P, slot - K);
        };
        std::array<uint32_t, kCoordGcdMaxDeg> raw_roots{};
        uint32_t n_raw = 0u;
        bool need_cz_fallback = false;
        if (!locate_roots_coord_gcd(arena, tilde_lam, L, inv_lc, raw_roots.data(), n_raw, need_cz_fallback)) {
            if (!need_cz_fallback) return false;
            n_raw = 0u;
            if (!cantor_zassenhaus_roots(arena, tilde_lam, raw_roots.data(), kCoordGcdMaxDeg, n_raw) ||
                n_raw != L) {
                return false;
            }
        }
        for (uint32_t i = 0u; i < n_raw; ++i) {
            uint32_t slot = 0u;
            if (!slot_of_alpha(raw_roots[i], slot) || is_erased(slot)) return false;
            out_slots[out_count++] = slot;
        }
        sort_u32_iterative(out_slots, out_count);
        for (uint32_t i = 1u; i < out_count; ++i) {
            if (out_slots[i] == out_slots[i - 1u]) return false;
        }
        return out_count == L;
    }
};

// ============================================================================
// Section 6: Unified TilePartition & CheckedWorkspaceLayout (Sizing + Carving)
// ============================================================================

struct TilePartition {
    bool   is_mode1 = true;
    size_t pkt_bytes = 64u;
    size_t b_tile_cap = 64u;
    size_t b_tile = 64u;
    size_t exec_tile_bytes = 64u;
    size_t num_exec_tiles = 1u;
    size_t bitmap_bits = 1u;
};

TilePartition compute_tile_partition(const ShardECWireDescriptor& desc, size_t S) noexcept {
    TilePartition part{};
    const size_t pkt = (desc.sym_bytes == 4u) ? size_t{128u} : size_t{64u};
    const size_t R = std::max<size_t>(1u, static_cast<size_t>(desc.R));
    const size_t raw_cap = kDefaultCapSynBytes / R;
    const size_t b_tile_cap = (raw_cap >= pkt) ? ((raw_cap / pkt) * pkt) : pkt;
    const size_t b_tile = std::min<size_t>(S, b_tile_cap);
    const bool is_mode1 = (S <= b_tile_cap);
    // Scale Mode-1 slice size inversely with R (`clamp(4 MiB / R, min(4096, b_tile_cap), b_tile_cap)`),
    // independent of S so `bitmap_bits` is strictly monotonically non-decreasing in S!
    const size_t min_slice = std::min<size_t>(kMode1SliceMinBytes, b_tile_cap);
    const size_t raw_slice = (size_t{4u} * 1024u * 1024u) / R;
    const size_t clamped_slice = std::max<size_t>(min_slice, std::min<size_t>(raw_slice, b_tile_cap));
    const size_t b_slice_min = std::max<size_t>(pkt, (clamped_slice / pkt) * pkt);
    // CRITICAL: Do NOT floor min(S, b_slice_min) down to pkt!
    // When S <= b_slice_min (e.g. GF32 S=192..4032), [0, S) is ONE legal final slice.
    const size_t exec_tile = is_mode1 ? std::min<size_t>(S, b_slice_min) : b_tile_cap;
    const size_t num_exec = ceil_div_sz(S, exec_tile);
    const size_t bits_m1 = ceil_div_sz(b_tile, b_slice_min);
    const size_t bits_m2 = ceil_div_sz(S, b_tile_cap);

    part.is_mode1 = is_mode1;
    part.pkt_bytes = pkt;
    part.b_tile_cap = b_tile_cap;
    part.b_tile = b_tile;
    part.exec_tile_bytes = exec_tile;
    part.num_exec_tiles = num_exec;
    part.bitmap_bits = std::max(bits_m1, bits_m2);
    return part;
}

inline void carve_lch_setup_scratch(CheckedWorkspaceLayout& lay,
                                    const ShardECWireDescriptor& desc,
                                    uint8_t** out_loc_roots = nullptr,
                                    uint8_t** out_loc_lam_poly = nullptr,
                                    uint8_t** out_loc_scratch = nullptr,
                                    size_t*   out_loc_scratch_bytes = nullptr,
                                    uint8_t** out_loc_aux = nullptr,
                                    uint32_t** out_dirty_blk_list = nullptr,
                                    uint8_t** out_blk_erased_flag = nullptr) noexcept {
    const size_t sb = desc.sym_bytes;
    const size_t T = std::max<size_t>(1u, static_cast<size_t>(desc.T));
    const size_t n_par = std::max<size_t>(T, static_cast<size_t>(desc.n_par));
    const size_t num_blocks = std::max<size_t>(1u, n_par / T);

    auto mul_alloc = [&](size_t elems, size_t elem_sz) noexcept -> uint8_t* {
        size_t bytes = 0u;
        if (!checked_mul_sz(elems, elem_sz, bytes)) {
            lay.overflow = true;
            return nullptr;
        }
        return lay.alloc_bytes(bytes);
    };

    if (desc.is_highrate) {
        uint8_t* p_roots = mul_alloc(T, sb);
        uint8_t* p_lam = mul_alloc(T + 1u, sb);
        size_t scr_elems = 0u;
        size_t scr_bytes = 0u;
        if (!checked_mul_sz(size_t{5u}, T, scr_elems) ||
            !checked_add_sz(scr_elems, size_t{128u}, scr_elems) ||
            !checked_mul_sz(scr_elems, sb, scr_bytes)) {
            lay.overflow = true;
            return;
        }
        uint8_t* p_scr = lay.alloc_bytes(scr_bytes);
        uint8_t* p_aux = mul_alloc(size_t{2u} * T, sb);
        uint32_t* p_dbl = lay.alloc_array<uint32_t>(num_blocks);
        uint8_t* p_bef = lay.alloc_bytes(num_blocks);
        if (out_loc_roots) *out_loc_roots = p_roots;
        if (out_loc_lam_poly) *out_loc_lam_poly = p_lam;
        if (out_loc_scratch) *out_loc_scratch = p_scr;
        if (out_loc_scratch_bytes) *out_loc_scratch_bytes = scr_bytes;
        if (out_loc_aux) *out_loc_aux = p_aux;
        if (out_dirty_blk_list) *out_dirty_blk_list = p_dbl;
        if (out_blk_erased_flag) *out_blk_erased_flag = p_bef;
    } else {
        const size_t max_e = (n_par > desc.K) ? (n_par - desc.K) : size_t{1u};
        const size_t s_tree = next_pow2_u32(static_cast<uint32_t>(std::min<size_t>(max_e, uint32_t{1u} << 24u)));
        size_t w1 = 0u, w2 = 0u, w3 = 0u;
        if (!checked_mul_sz(size_t{5u}, s_tree, w1) || !checked_add_sz(w1, size_t{128u}, w1) ||
            !checked_mul_sz(size_t{5u}, n_par, w2) ||
            !checked_mul_sz(size_t{3u}, T, w3) || !checked_add_sz(n_par, w3, w3)) {
            lay.overflow = true;
            return;
        }
        const size_t scr_words = std::max(w1, std::max(w2, w3));
        size_t scr_bytes = 0u;
        if (!checked_mul_sz(scr_words, sb, scr_bytes)) {
            lay.overflow = true;
            return;
        }
        uint8_t* p_roots = mul_alloc(n_par, sb);
        uint8_t* p_lam = mul_alloc(n_par + 1u, sb);
        uint8_t* p_scr = lay.alloc_bytes(scr_bytes);
        if (out_loc_roots) *out_loc_roots = p_roots;
        if (out_loc_lam_poly) *out_loc_lam_poly = p_lam;
        if (out_loc_scratch) *out_loc_scratch = p_scr;
        if (out_loc_scratch_bytes) *out_loc_scratch_bytes = scr_bytes;
    }
}

struct HrDirtyItem {
    uint32_t data_idx;
    uint32_t u_data_pos;
};

struct ShardECWorkView {
    TilePartition part{};
    size_t total_bytes = 0u;
    size_t persist_end = 0u;

    // Region A (Persistent — NEVER clobbered by Overlays 1..3b!)
    uint8_t*   syn_buf = nullptr;
    uint8_t*   dirty_tile_bits = nullptr;
    uint8_t**  syn_ptrs = nullptr;
    uint32_t*  support_slot0 = nullptr;  // erased_d[0..s_D) | erased_p[s_D..s)
    uint32_t*  support_slot1 = nullptr;  // cand_err[0..e)
    uint32_t*  support_slot2 = nullptr;  // u_data[0..m_D) | u_par[m_D..m)
    uint32_t*  support_slot3 = nullptr;  // erased_slots_sorted / r_solve / scratch
    uint8_t*   proj_cols = nullptr;      // P_0 * R * sym_bytes
    uint8_t*   support_tables = nullptr; // Path A M_inv OR LCH lam_par[R] + inv_lam_u[T]
    size_t     support_tables_bytes = 0u;
    uint32_t*  hr_blk_offsets = nullptr; // CSR offsets [0..num_blocks] (HR LCH only)
    HrDirtyItem* hr_blk_items = nullptr; // CSR items [0..min(K,R)) (HR LCH only)
    size_t     hr_blk_items_bytes = 0u;
    ShardECModel* model_storage = nullptr;
    void**     surv_ptrs = nullptr;
    uint8_t*   collab_rank_buf = nullptr; // Persistent Region-A arena for multi-tile GlobalCollabRankCtx
    size_t     collab_rank_bytes = 0u;
    uint8_t*   state_blob = nullptr;     // Persistent 2048B slot for SupportState + Nw3Candidate

    uint32_t m_a_max = 1u;
    uint32_t p0 = 2u;
    size_t   r_tile_a = 64u;
    size_t   r_tile_bc = 64u;

    // Overlay 1 (Tile Encode)
    uint8_t* ov1_enc_ws = nullptr;
    size_t   ov1_enc_bytes = 0u;

    // Overlay 2 (Key-Equation Solver & Root Finder)
    uint8_t* ov2_syn_buf = nullptr;
    size_t   ov2_syn_slot_bytes = 0u;  // align64(M_syn * sb)
    uint8_t* ov2_arena = nullptr;
    size_t   ov2_arena_bytes = 0u;
    uint8_t* ov2_fft = nullptr;
    size_t   ov2_fft_slot_bytes = 0u;
    uint32_t ov2_fft_sz = 4u;

    // Overlay 3a (Support Setup)
    uint8_t*  ov3a_direct_m = nullptr;
    uint8_t*  ov3a_loc_roots = nullptr;
    uint8_t*  ov3a_loc_lam_poly = nullptr;
    uint8_t*  ov3a_loc_scratch = nullptr;
    size_t    ov3a_loc_scratch_bytes = 0u;
    uint8_t*  ov3a_loc_aux = nullptr;
    uint32_t* ov3a_dirty_blk_list = nullptr;
    uint8_t*  ov3a_blk_erased_flag = nullptr;

    // Overlay 3b (Tile Repair Slabs)
    uint8_t* ov3b_slabs = nullptr;
    size_t   ov3b_slab_stride_bc = 0u;  // align64(T * r_tile_bc)
};

// SINGLE authoritative sizing + carving routine (docs/shard_ec_design.md §6.3B).
// Pass `ws_base == nullptr` for pure sizing; pass caller buffer for carving.
inline bool shard_ec_phys_bytes(const ShardECWireDescriptor& desc,
                                size_t S,
                                size_t& out_phys) noexcept {
    out_phys = 0u;
    const size_t gran = std::max<size_t>(1u, static_cast<size_t>(desc.sym_bytes));
    const size_t pkt = (gran == 4u) ? size_t{128u} : size_t{64u};
    if (S == 0u || (S % gran) != 0u || S > (std::numeric_limits<size_t>::max() / 4u)) {
        return false;
    }
    const size_t rem = S % pkt;
    if (rem == 0u) {
        out_phys = S;
        return true;
    }
    if (!checked_add_sz(S, pkt - rem, out_phys)) {
        return false;
    }
    return true;
}

inline ShardTailLayout make_desc_tail_layout(const ShardECWireDescriptor& desc,
                                             size_t tail_bytes) noexcept {
    const uint8_t gran = desc.sym_bytes;
    const uint8_t pkt = (gran == 4u) ? uint8_t{128u} : uint8_t{64u};
    const bool planar = (gran == 4u) ? true : ((gran == 2u) ? desc.planar_altmap : false);
    return make_shard_tail_layout(tail_bytes, gran, pkt, planar);
}

static CHEETAH_NOINLINE bool query_desc_and_enc_ws_small(const IErasureCodec* codec,
                                                         size_t S,
                                                         ShardECWireDescriptor& out_desc,
                                                         size_t& out_enc_ws,
                                                         size_t& out_ver_ws) noexcept {
    if (!codec) return false;
    out_desc = codec->describe_shard_ec();
    if (!out_desc.supports_correct || out_desc.R == 0u || out_desc.K == 0u) return false;
    size_t s_phys = 0u;
    if (!shard_ec_phys_bytes(out_desc, S, s_phys)) return false;
    const TilePartition part = compute_tile_partition(out_desc, s_phys);
    out_enc_ws = codec->workspace_bytes(part.b_tile);
    if (out_enc_ws == kWorkspaceOverflow) return false;
    out_ver_ws = out_desc.supports_verify ? codec->verify_workspace_bytes(S) : size_t{0u};
    return out_ver_ws != kWorkspaceOverflow;
}

bool build_shard_ec_layout_pure(const ShardECWireDescriptor& desc,
                                size_t enc_ws,
                                size_t ver_ws,
                                size_t S,
                                uint8_t* ws_base,
                                size_t ws_cap,
                                ShardECWorkView& out) noexcept {
    out = ShardECWorkView{};
    if (enc_ws == kWorkspaceOverflow || ver_ws == kWorkspaceOverflow ||
        !desc.supports_correct || desc.R == 0u || desc.K == 0u) {
        return false;
    }
    size_t s_phys = 0u;
    if (!shard_ec_phys_bytes(desc, S, s_phys)) {
        return false;
    }

    const size_t K = desc.K;
    const size_t R = desc.R;
    const size_t sb = desc.sym_bytes;
    const bool is_direct = (desc.family == ShardECFamily::DirectGF8 ||
                            desc.family == ShardECFamily::DirectGF16);
    const TilePartition part = compute_tile_partition(desc, s_phys);
    const size_t pkt = part.pkt_bytes;
    const size_t b_tile = part.b_tile;
    const uint32_t p0 = (sb == 1u) ? 4u : 2u;

    out.part = part;
    out.p0 = p0;

    size_t syn_bytes = 0u;
    if (!checked_mul_sz(R, b_tile, syn_bytes)) return false;

    const uint32_t min_kr = static_cast<uint32_t>(std::min(K, R));
    const uint32_t m_a_max = is_direct
                                 ? min_kr
                                 : std::min<uint32_t>(kPathAMaxTargets, std::max<uint32_t>(1u, min_kr));
    out.m_a_max = m_a_max;

    size_t lch_tables = 0u;
    if (!is_direct) {
        size_t rt = 0u;
        if (!checked_add_sz(R, std::max<size_t>(1u, desc.T), rt) ||
            !checked_mul_sz(rt, sb, lch_tables)) {
            return false;
        }
    }
    size_t m_a_sq = 0u, path_a_tables = 0u;
    if (!checked_mul_sz(m_a_max, m_a_max, m_a_sq) ||
        !checked_mul_sz(m_a_sq, sb, path_a_tables)) {
        return false;
    }
    size_t lch_al = 0u, pa_al = 0u;
    if (!checked_align64_sz(lch_tables, lch_al) || !checked_align64_sz(path_a_tables, pa_al)) {
        return false;
    }
    const size_t support_tables_bytes = std::max(lch_al, pa_al);

    const size_t T_eff = std::max<size_t>(1u, static_cast<size_t>(desc.T));
    const size_t n_par_eff = std::max<size_t>(T_eff, static_cast<size_t>(desc.n_par));
    const size_t num_blocks = is_direct ? size_t{1u} : std::max<size_t>(1u, n_par_eff / T_eff);

    // --- Region A: Persistent ---
    CheckedWorkspaceLayout lay_p(ws_base, ws_cap);
    out.syn_buf = lay_p.alloc_bytes(syn_bytes);
    out.dirty_tile_bits = lay_p.alloc_bytes((part.bitmap_bits + 7u) / 8u);
    out.syn_ptrs = lay_p.alloc_array<uint8_t*>(R);

    out.support_slot0 = lay_p.alloc_array<uint32_t>(R);
    out.support_slot1 = lay_p.alloc_array<uint32_t>(R);
    out.support_slot2 = lay_p.alloc_array<uint32_t>(R);
    out.support_slot3 = lay_p.alloc_array<uint32_t>(R);

    size_t proj_bytes = 0u;
    if (!checked_mul_sz(static_cast<size_t>(p0), R, proj_bytes) ||
        !checked_mul_sz(proj_bytes, sb, proj_bytes)) {
        return false;
    }
    out.proj_cols = lay_p.alloc_bytes(proj_bytes);
    out.support_tables = lay_p.alloc_bytes(support_tables_bytes);
    out.support_tables_bytes = support_tables_bytes;

    if (!is_direct && desc.is_highrate) {
        out.hr_blk_offsets = lay_p.alloc_array<uint32_t>(num_blocks + 1u);
        out.hr_blk_items = lay_p.alloc_array<HrDirtyItem>(min_kr);
        out.hr_blk_items_bytes = static_cast<size_t>(min_kr) * sizeof(HrDirtyItem);
    }
    size_t kr_tot = 0u;
    if (!checked_add_sz(K, R, kr_tot)) return false;
    out.surv_ptrs = lay_p.alloc_array<void*>(kr_tot);
    out.model_storage = lay_p.alloc_array<ShardECModel>(1u);
    {
        const size_t ech_cap = std::min<size_t>(static_cast<size_t>(R), size_t{256u});
        const size_t r_sz = static_cast<size_t>(R);
        size_t r_plus4 = 0u, mseq_syms = 0u, three_r = 0u, ech_syms = 0u;
        if (!checked_add_sz(r_sz, size_t{4u}, r_plus4) ||
            !checked_mul_sz(size_t{18u}, r_plus4, mseq_syms) ||
            !checked_mul_sz(size_t{3u}, r_sz, three_r) ||
            !checked_add_sz(ech_cap * ech_cap, three_r + size_t{4u}, ech_syms)) {
            return false;
        }
        const size_t collab_syms = std::max(ech_syms, mseq_syms);
        const size_t piv_bytes = (ech_cap * sizeof(uint32_t) + size_t{63u}) & ~size_t{63u};
        size_t collab_raw = 0u, collab_arena_al = 0u, collab_al = 0u;
        if (!checked_mul_sz(collab_syms, sb, collab_raw) ||
            !checked_align64_sz(collab_raw, collab_arena_al) ||
            !checked_add_sz(piv_bytes, collab_arena_al, collab_al)) {
            return false;
        }
        out.collab_rank_buf = lay_p.alloc_bytes(collab_al);
        out.collab_rank_bytes = collab_al;
    }
    out.state_blob = lay_p.alloc_bytes(size_t{4096u});
    if (lay_p.overflow) return false;
    const size_t persist_end = lay_p.offset;
    out.persist_end = persist_end;

    auto make_overlay = [&]() noexcept -> CheckedWorkspaceLayout {
        CheckedWorkspaceLayout ov(ws_base, ws_cap);
        ov.offset = persist_end;
        return ov;
    };

    // --- Overlay 1: Live Codec Tile Encode Workspace ---
    CheckedWorkspaceLayout ov1 = make_overlay();
    out.ov1_enc_ws = ov1.alloc_bytes(enc_ws);
    out.ov1_enc_bytes = enc_ws;

    // --- Overlay 2: Key-Equation Solver & Root Finder ---
    const size_t M_syn = is_direct ? R : (desc.is_highrate ? T_eff : n_par_eff);
    const uint32_t max_cap = (sb == 4u) ? (uint32_t{1u} << 24u) : ((sb == 2u) ? 65536u : 256u);
    const uint32_t r_p2 = next_pow2_u32(std::max<uint32_t>(2u, desc.R));
    const uint32_t fft_sz = (r_p2 >= (max_cap >> 1u)) ? max_cap : (r_p2 << 1u);
    const size_t syn_cols = std::max<size_t>(2u, p0);

    size_t msyn_bytes = 0u, msyn_al = 0u, ov2_syn_tot = 0u;
    size_t rsb_bytes = 0u, rsb_al = 0u, ov2_arena_tot = 0u;
    size_t fft_bytes = 0u, fft_al = 0u, ov2_fft_tot = 0u;
    if (!checked_mul_sz(M_syn, sb, msyn_bytes) || !checked_align64_sz(msyn_bytes, msyn_al) ||
        !checked_mul_sz(syn_cols, msyn_al, ov2_syn_tot) ||
        !checked_mul_sz(R, sb, rsb_bytes) || !checked_align64_sz(rsb_bytes, rsb_al) ||
        !checked_mul_sz(size_t{20u}, rsb_al, ov2_arena_tot) ||
        !checked_mul_sz(fft_sz, sb, fft_bytes) || !checked_align64_sz(fft_bytes, fft_al) ||
        !checked_mul_sz(size_t{5u}, fft_al, ov2_fft_tot)) {
        return false;
    }
    CheckedWorkspaceLayout ov2 = make_overlay();
    out.ov2_syn_buf = ov2.alloc_bytes(ov2_syn_tot);
    out.ov2_syn_slot_bytes = msyn_al;
    out.ov2_arena = ov2.alloc_bytes(ov2_arena_tot);
    out.ov2_arena_bytes = ov2_arena_tot;
    out.ov2_fft = ov2.alloc_bytes(ov2_fft_tot);
    out.ov2_fft_slot_bytes = fft_al;
    out.ov2_fft_sz = fft_sz;

    // --- Overlay 3a: Support Setup ---
    CheckedWorkspaceLayout ov3a = make_overlay();
    if (is_direct) {
        out.ov3a_direct_m = ov3a.alloc_bytes(pa_al);
    } else {
        carve_lch_setup_scratch(ov3a, desc,
                                &out.ov3a_loc_roots,
                                &out.ov3a_loc_lam_poly,
                                &out.ov3a_loc_scratch,
                                &out.ov3a_loc_scratch_bytes,
                                &out.ov3a_loc_aux,
                                &out.ov3a_dirty_blk_list,
                                &out.ov3a_blk_erased_flag);
    }

    // --- Overlay 3b: Per-Tile Sub-Tiled Repair Slabs ---
    // Scale `r_tile_bc = min(b_tile, align_down_pkt(clamp(16 MiB / (2 * T), 256, 65536)))`
    // (fits inside existing Overlay 1/2 budget, unlocks 64T slab FFTs at small T, strictly monotone in S!).
    const size_t r_tile_a = std::min<size_t>(b_tile, std::max<size_t>(pkt, size_t{4096u}));
    const size_t two_t = (T_eff > (std::numeric_limits<size_t>::max() / size_t{2u}))
                             ? std::numeric_limits<size_t>::max()
                             : (size_t{2u} * T_eff);
    const size_t raw_bc = (size_t{16u} * 1024u * 1024u) / two_t;
    const size_t bc_clamped = std::max<size_t>(size_t{256u}, std::min<size_t>(raw_bc, size_t{65536u}));
    const size_t bc_cap = std::max<size_t>(pkt, (bc_clamped / pkt) * pkt);
    const size_t r_tile_bc = std::min<size_t>(b_tile, bc_cap);
    out.r_tile_a = r_tile_a;
    out.r_tile_bc = r_tile_bc;

    size_t pa_tile = 0u, pa_tile_al = 0u;
    if (!checked_mul_sz(m_a_max, r_tile_a, pa_tile) ||
        !checked_align64_sz(pa_tile, pa_tile_al)) {
        return false;
    }
    size_t bc_one = 0u, bc_one_al = 0u, bc_two = 0u;
    if (!is_direct) {
        if (!checked_mul_sz(T_eff, r_tile_bc, bc_one) ||
            !checked_align64_sz(bc_one, bc_one_al) ||
            !checked_mul_sz(size_t{2u}, bc_one_al, bc_two)) {
            return false;
        }
    }
    out.ov3b_slab_stride_bc = bc_one_al;
    CheckedWorkspaceLayout ov3b = make_overlay();
    out.ov3b_slabs = ov3b.alloc_bytes(std::max(pa_tile_al, bc_two));

    if (ov1.overflow || ov2.overflow || ov3a.overflow || ov3b.overflow) return false;
    const size_t corr_total = std::max(std::max(ov1.offset, ov2.offset),
                                       std::max(ov3a.offset, ov3b.offset));
    // Also ensure workspace accommodates speculative zero-write `verify_fused` when `s == 0`!
    out.total_bytes = std::max(corr_total, ver_ws);
    return true;
}

// ============================================================================
// Section 7: Wire-Packet Helpers, SplitMix64 Projection, Fallback LCH & Atomic Min-Key
// ============================================================================

// Non-owning RAII CodecWorkspace view (never frees caller memory).
struct NonOwningWs {
    CodecWorkspace ws{};
    NonOwningWs(uint8_t* ptr, size_t bytes) noexcept {
        ws.storage.ptr = ptr;
        ws.storage.size = bytes;
        ws.storage.capacity = bytes;
        ws.storage.raw_mapping = nullptr;
        ws.storage.raw_mapping_bytes = 0u;
        ws.storage.mmap_backed = false;
        ws.storage.hugepage_advised = false;
    }
    ~NonOwningWs() noexcept {
        ws.storage.ptr = nullptr;
        ws.storage.size = 0u;
        ws.storage.capacity = 0u;
    }
    NonOwningWs(const NonOwningWs&) = delete;
    NonOwningWs& operator=(const NonOwningWs&) = delete;
};

// Extract a single symbol at local symbol lane `ell` from a wire-packet buffer `buf[0..len)`.
inline uint32_t extract_wire_lane(const ShardECWireDescriptor& desc,
                                  const uint8_t* buf,
                                  size_t len,
                                  size_t ell) noexcept {
    if (desc.field_bits == 8u) {
        return buf[ell];
    }
    if (desc.field_bits == 16u) {
        if (desc.planar_altmap) {
            const size_t pkt = ell >> 5u;
            const size_t k = ell & 31u;
            const uint8_t lo = buf[pkt * 64u + k];
            const uint8_t hi = buf[pkt * 64u + 32u + k];
            return tower_pack(lo, hi);
        }
        return tower_pack(buf[2u * ell], buf[2u * ell + 1u]);
    }
    // GF(2^32): full 128B planar packets (32 lanes each) + optional final 64B tail (16 lanes)!
    const size_t full_bytes = len & ~size_t{127u};
    const size_t full_lanes = full_bytes >> 2u;
    if (ell < full_lanes) {
        const size_t pkt = ell >> 5u;
        const size_t k = ell & 31u;
        const uint8_t* p = buf + pkt * 128u;
        return static_cast<uint32_t>(p[k]) |
               (static_cast<uint32_t>(p[32u + k]) << 8u) |
               (static_cast<uint32_t>(p[64u + k]) << 16u) |
               (static_cast<uint32_t>(p[96u + k]) << 24u);
    }
    const size_t k = ell - full_lanes;  // 0..15 inside final 64B quarter-lane tail!
    const uint8_t* p = buf + full_bytes;
    return static_cast<uint32_t>(p[k]) |
           (static_cast<uint32_t>(p[16u + k]) << 8u) |
           (static_cast<uint32_t>(p[32u + k]) << 16u) |
           (static_cast<uint32_t>(p[48u + k]) << 24u);
}

// Dispatch helper for constant-scalar row multiply / multiply-accumulate (`len % 64 == 0`).
inline void dispatch_scale_row(const ShardECModel& model,
                               const ShardECKernelTable& kt,
                               uint8_t* dst,
                               const uint8_t* src,
                               size_t len,
                               uint32_t coef,
                               bool xor_acc) noexcept {
    if (coef == 0u) {
        if (!xor_acc) std::memset(dst, 0, len);
        return;
    }
    if (coef == 1u) {
        if (xor_acc) {
            kt.mem_xor(dst, src, len);
        } else if (dst != src) {
            std::memcpy(dst, src, len);
        }
        return;
    }
    if (model.f.bits == 8u) {
        kt.scale_gf8(dst, src, len, static_cast<uint8_t>(coef), xor_acc);
    } else if (model.f.bits == 16u) {
        kt.scale_gf16(dst, src, len, static_cast<uint16_t>(coef),
                      model.f.alpha, model.desc.planar_altmap, xor_acc);
    } else {
        kt.scale_gf32(dst, src, len, coef, model.f.alpha, model.f.beta, xor_acc);
    }
}

// Fused up-to-4-row constant-scalar multiply / multiply-accumulate from ONE shared `src`.
inline void dispatch_scale4_row(const ShardECModel& model,
                                const ShardECKernelTable& kt,
                                uint8_t* const dsts[4],
                                const uint32_t cs[4],
                                uint32_t n_dst,
                                const uint8_t* __restrict src,
                                size_t len,
                                bool xor_acc) noexcept {
    if (n_dst == 0u) return;
    if (n_dst == 1u) {
        dispatch_scale_row(model, kt, dsts[0], src, len, cs[0], xor_acc);
        return;
    }
    if (xor_acc) {
        uint8_t* p_dsts[4];
        uint32_t p_cs[4];
        uint32_t pn = 0u;
        for (uint32_t k = 0u; k < n_dst; ++k) {
            if (cs[k] != 0u) {
                p_dsts[pn] = dsts[k];
                p_cs[pn] = cs[k];
                ++pn;
            }
        }
        if (pn == 0u) return;
        if (pn == 1u) {
            dispatch_scale_row(model, kt, p_dsts[0], src, len, p_cs[0], true);
            return;
        }
        if (model.f.bits == 8u && kt.scale4_gf8 != nullptr) {
            const uint8_t c8[4] = {
                static_cast<uint8_t>(p_cs[0]),
                static_cast<uint8_t>(p_cs[1]),
                static_cast<uint8_t>(pn > 2u ? p_cs[2] : 0u),
                static_cast<uint8_t>(pn > 3u ? p_cs[3] : 0u)
            };
            kt.scale4_gf8(p_dsts, c8, pn, src, len, true);
            return;
        }
        if (model.f.bits == 16u && kt.scale4_gf16 != nullptr) {
            const uint16_t c16[4] = {
                static_cast<uint16_t>(p_cs[0]),
                static_cast<uint16_t>(p_cs[1]),
                static_cast<uint16_t>(pn > 2u ? p_cs[2] : 0u),
                static_cast<uint16_t>(pn > 3u ? p_cs[3] : 0u)
            };
            kt.scale4_gf16(p_dsts, c16, pn, src, len,
                           model.f.alpha, model.desc.planar_altmap, true);
            return;
        }
        if (model.f.bits == 32u && kt.scale4_gf32 != nullptr) {
            const uint32_t c32[4] = {
                p_cs[0],
                p_cs[1],
                (pn > 2u) ? p_cs[2] : 0u,
                (pn > 3u) ? p_cs[3] : 0u
            };
            kt.scale4_gf32(p_dsts, c32, pn, src, len, model.f.alpha, model.f.beta, true);
            return;
        }
        for (uint32_t k = 0u; k < pn; ++k) {
            dispatch_scale_row(model, kt, p_dsts[k], src, len, p_cs[k], true);
        }
        return;
    }
    if (model.f.bits == 8u && kt.scale4_gf8 != nullptr) {
        const uint8_t c8[4] = {
            static_cast<uint8_t>(cs[0]),
            static_cast<uint8_t>(cs[1]),
            static_cast<uint8_t>(n_dst > 2u ? cs[2] : 0u),
            static_cast<uint8_t>(n_dst > 3u ? cs[3] : 0u)
        };
        kt.scale4_gf8(dsts, c8, n_dst, src, len, false);
        return;
    }
    if (model.f.bits == 16u && kt.scale4_gf16 != nullptr) {
        const uint16_t c16[4] = {
            static_cast<uint16_t>(cs[0]),
            static_cast<uint16_t>(cs[1]),
            static_cast<uint16_t>(n_dst > 2u ? cs[2] : 0u),
            static_cast<uint16_t>(n_dst > 3u ? cs[3] : 0u)
        };
        kt.scale4_gf16(dsts, c16, n_dst, src, len,
                       model.f.alpha, model.desc.planar_altmap, false);
        return;
    }
    if (model.f.bits == 32u && kt.scale4_gf32 != nullptr) {
        const uint32_t c32[4] = {
            cs[0],
            cs[1],
            (n_dst > 2u) ? cs[2] : 0u,
            (n_dst > 3u) ? cs[3] : 0u
        };
        kt.scale4_gf32(dsts, c32, n_dst, src, len, model.f.alpha, model.f.beta, false);
        return;
    }
    for (uint32_t k = 0u; k < n_dst; ++k) {
        dispatch_scale_row(model, kt, dsts[k], src, len, cs[k], false);
    }
}

// Fused read-only check (`C-4a`): returns true iff `(coef * src) == cmp` across `[0, len)`.
// Dispatches `kt.scale_xor_cmp_gf{8,16,32}` with 1 KiB stack fallback when nullptr.
CHEETAH_NOINLINE bool scale_xor_cmp_fallback(const ShardECModel& model,
                                             const ShardECKernelTable& kt,
                                             const uint8_t* src,
                                             const uint8_t* cmp,
                                             size_t len,
                                             uint32_t coef) noexcept {
    alignas(64) uint8_t tmp[1024];
    const size_t pkt = (model.f.bits == 32u) ? size_t{128u} : size_t{64u};
    const size_t chunk_cap = (size_t{1024u} / pkt) * pkt;
    size_t pos = 0u;
    while (pos < len) {
        const size_t take = std::min<size_t>(chunk_cap, len - pos);
        dispatch_scale_row(model, kt, tmp, src + pos, take, coef, false);
        if (kt.xor_cmp_or_reduce(tmp, cmp + pos, take) != 0u) return false;
        pos += take;
    }
    return true;
}

inline bool dispatch_scale_xor_cmp(const ShardECModel& model,
                                   const ShardECKernelTable& kt,
                                   const uint8_t* src,
                                   const uint8_t* cmp,
                                   size_t len,
                                   uint32_t coef) noexcept {
    if (coef == 0u) {
        return kt.or_reduce(cmp, len) == 0u;
    }
    if (coef == 1u) {
        return kt.xor_cmp_or_reduce(src, cmp, len) == 0u;
    }
    if (model.f.bits == 8u) {
        if (kt.scale_xor_cmp_gf8 != nullptr) {
            return kt.scale_xor_cmp_gf8(src, cmp, len, static_cast<uint8_t>(coef)) == 0u;
        }
    } else if (model.f.bits == 16u) {
        if (kt.scale_xor_cmp_gf16 != nullptr) {
            return kt.scale_xor_cmp_gf16(src, cmp, len, static_cast<uint16_t>(coef),
                                         model.f.alpha, model.desc.planar_altmap) == 0u;
        }
    } else {
        if (kt.scale_xor_cmp_gf32 != nullptr) {
            return kt.scale_xor_cmp_gf32(src, cmp, len, coef, model.f.alpha, model.f.beta) == 0u;
        }
    }
    return scale_xor_cmp_fallback(model, kt, src, cmp, len, coef);
}

CHEETAH_NOINLINE bool scale2_xor_cmp_fallback(const ShardECModel& model,
                                              const ShardECKernelTable& kt,
                                              const uint8_t* src0,
                                              const uint8_t* src1,
                                              const uint8_t* cmp,
                                              size_t len,
                                              uint32_t c0,
                                              uint32_t c1) noexcept {
    alignas(64) uint8_t tmp[1024];
    const size_t pkt = (model.f.bits == 32u) ? size_t{128u} : size_t{64u};
    const size_t chunk_cap = (size_t{1024u} / pkt) * pkt;
    size_t pos = 0u;
    while (pos < len) {
        const size_t take = std::min<size_t>(chunk_cap, len - pos);
        dispatch_scale_row(model, kt, tmp, src0 + pos, take, c0, false);
        dispatch_scale_row(model, kt, tmp, src1 + pos, take, c1, true);
        if (kt.xor_cmp_or_reduce(tmp, cmp + pos, take) != 0u) return false;
        pos += take;
    }
    return true;
}

// Fused read-only 2-source check: returns true iff `(c0 * src0) ^ (c1 * src1) == cmp` across `[0, len)`.
inline bool dispatch_scale2_xor_cmp(const ShardECModel& model,
                                    const ShardECKernelTable& kt,
                                    const uint8_t* src0,
                                    const uint8_t* src1,
                                    const uint8_t* cmp,
                                    size_t len,
                                    uint32_t c0,
                                    uint32_t c1) noexcept {
    if (c0 == 0u) return dispatch_scale_xor_cmp(model, kt, src1, cmp, len, c1);
    if (c1 == 0u) return dispatch_scale_xor_cmp(model, kt, src0, cmp, len, c0);
    if (model.f.bits == 8u) {
        if (kt.scale2_xor_cmp_gf8 != nullptr) {
            return kt.scale2_xor_cmp_gf8(src0, src1, cmp, len,
                                         static_cast<uint8_t>(c0), static_cast<uint8_t>(c1)) == 0u;
        }
    } else if (model.f.bits == 16u) {
        if (kt.scale2_xor_cmp_gf16 != nullptr) {
            return kt.scale2_xor_cmp_gf16(src0, src1, cmp, len,
                                          static_cast<uint16_t>(c0), static_cast<uint16_t>(c1),
                                          model.f.alpha, model.desc.planar_altmap) == 0u;
        }
    } else {
        if (kt.scale2_xor_cmp_gf32 != nullptr) {
            return kt.scale2_xor_cmp_gf32(src0, src1, cmp, len, c0, c1,
                                          model.f.alpha, model.f.beta) == 0u;
        }
    }
    return scale2_xor_cmp_fallback(model, kt, src0, src1, cmp, len, c0, c1);
}

// Compile-time immutable wire-packet base vectors `lam_pkt[p]` (64B GF8/16, 128B GF32)
// and GF32 64B quarter-lane tail `lam_tail[p]` (0 runtime SplitMix64 work per call!).
struct CompileTimeProjLamPackets {
    alignas(64) uint8_t gf8[4][128]{};
    alignas(64) uint8_t gf16_planar[4][128]{};
    alignas(64) uint8_t gf16_inter[4][128]{};
    alignas(64) uint8_t gf32[4][128]{};
    alignas(64) uint8_t gf32_tail[4][64]{};

    constexpr CompileTimeProjLamPackets() noexcept {
        for (uint32_t p = 0u; p < 4u; ++p) {
            // GF8 (64 symbols per 64B packet)
            {
                uint64_t st = splitmix64(kProjSalt ^ (static_cast<uint64_t>(p) * 0xD1B54A32D192ED03ULL));
                for (size_t l = 0u; l < 64u; ++l) {
                    st = splitmix64(st);
                    const uint32_t v = static_cast<uint32_t>(st & 0xFFu);
                    gf8[p][l] = static_cast<uint8_t>((v != 0u) ? v : 1u);
                }
            }
            // GF16 (32 symbols per 64B packet, both planar and interleaved layouts)
            {
                uint64_t st = splitmix64(kProjSalt ^ (static_cast<uint64_t>(p) * 0xD1B54A32D192ED03ULL));
                for (size_t l = 0u; l < 32u; ++l) {
                    st = splitmix64(st);
                    const uint32_t v = static_cast<uint32_t>(st & 0xFFFFu);
                    const uint32_t sym = (v != 0u) ? v : 1u;
                    gf16_planar[p][l] = static_cast<uint8_t>(sym & 0xFFu);
                    gf16_planar[p][32u + l] = static_cast<uint8_t>((sym >> 8u) & 0xFFu);
                    gf16_inter[p][2u * l] = static_cast<uint8_t>(sym & 0xFFu);
                    gf16_inter[p][2u * l + 1u] = static_cast<uint8_t>((sym >> 8u) & 0xFFu);
                }
            }
            // GF32 (32 symbols per 128B packet + 16 symbols in 64B quarter-lane tail)
            {
                uint64_t st = splitmix64(kProjSalt ^ (static_cast<uint64_t>(p) * 0xD1B54A32D192ED03ULL));
                for (size_t l = 0u; l < 32u; ++l) {
                    st = splitmix64(st);
                    const uint32_t v = static_cast<uint32_t>(st & 0xFFFFFFFFu);
                    const uint32_t sym = (v != 0u) ? v : 1u;
                    gf32[p][l] = static_cast<uint8_t>(sym & 0xFFu);
                    gf32[p][32u + l] = static_cast<uint8_t>((sym >> 8u) & 0xFFu);
                    gf32[p][64u + l] = static_cast<uint8_t>((sym >> 16u) & 0xFFu);
                    gf32[p][96u + l] = static_cast<uint8_t>((sym >> 24u) & 0xFFu);
                    if (l < 16u) {
                        gf32_tail[p][l] = static_cast<uint8_t>(sym & 0xFFu);
                        gf32_tail[p][16u + l] = static_cast<uint8_t>((sym >> 8u) & 0xFFu);
                        gf32_tail[p][32u + l] = static_cast<uint8_t>((sym >> 16u) & 0xFFu);
                        gf32_tail[p][48u + l] = static_cast<uint8_t>((sym >> 24u) & 0xFFu);
                    }
                }
            }
        }
    }
};

constexpr CompileTimeProjLamPackets kConstProjLam{};

inline const uint8_t (*select_proj_lam_packets(const ShardECModel& model) noexcept)[128] {
    if (model.f.bits == 8u) return kConstProjLam.gf8;
    if (model.f.bits == 16u) {
        return model.desc.planar_altmap ? kConstProjLam.gf16_planar : kConstProjLam.gf16_inter;
    }
    return kConstProjLam.gf32;
}

// Fill wire-packet projection weight buffers `w_cols[0..P_0-1]` using SIMD `scale_gf*` (32x fewer ops!),
// bit-exact with prototypes/shard_ec_verify.py:4166-4193 across all 5 ISAs!
void fill_projection_weights_chunk(const ShardECModel& model,
                                   const ShardECKernelTable& kt,
                                   const uint8_t (*lam_pkt)[128],
                                   const uint8_t (*lam_tail)[64],
                                   size_t abs_off,
                                   size_t sub_len,
                                   uint32_t p0,
                                   uint8_t (*w_cols)[256]) noexcept {
    const FieldOps& f = model.f;
    const size_t pkt_bytes = (f.bits == 32u) ? size_t{128u} : size_t{64u};
    const uint32_t mask = f.mask();
    const size_t first_pkt = abs_off / pkt_bytes;

    for (uint32_t p = 0u; p < p0; ++p) {
        const uint64_t p_salt = kProjSalt ^ (static_cast<uint64_t>(p) * 0x9E3779B97F4A7C15ULL);
        uint8_t* dst = w_cols[p];
        const size_t n_pkts = sub_len / pkt_bytes;
        if (f.bits == 8u && kt.fill_proj_weights_gf8 != nullptr && n_pkts > 0u && n_pkts <= 64u) {
            uint8_t mus[64];
            for (size_t k = 0u; k < n_pkts; ++k) {
                const uint64_t h = splitmix64(
                    p_salt ^ (static_cast<uint64_t>(first_pkt + k) * 0xBF58476D1CE4E5B9ULL));
                const uint32_t raw_mu = static_cast<uint32_t>(h & 0xFFu);
                mus[k] = static_cast<uint8_t>((raw_mu != 0u) ? raw_mu : 1u);
            }
            kt.fill_proj_weights_gf8(dst, lam_pkt[p], mus, n_pkts);
            continue;
        }
        if (f.bits == 16u && kt.fill_proj_weights_gf16 != nullptr && n_pkts > 0u && n_pkts <= 64u) {
            uint16_t mus[64];
            for (size_t k = 0u; k < n_pkts; ++k) {
                const uint64_t h = splitmix64(
                    p_salt ^ (static_cast<uint64_t>(first_pkt + k) * 0xBF58476D1CE4E5B9ULL));
                const uint32_t raw_mu = static_cast<uint32_t>(h & 0xFFFFu);
                mus[k] = static_cast<uint16_t>((raw_mu != 0u) ? raw_mu : 1u);
            }
            kt.fill_proj_weights_gf16(dst, lam_pkt[p], mus, n_pkts, f.alpha, model.desc.planar_altmap);
            continue;
        }
        size_t off = 0u;
        size_t abs_p = first_pkt;
        while (off + pkt_bytes <= sub_len) {
            const uint64_t h = splitmix64(p_salt ^ (static_cast<uint64_t>(abs_p) * 0xBF58476D1CE4E5B9ULL));
            const uint32_t raw_mu = static_cast<uint32_t>(h & mask);
            const uint32_t mu = (raw_mu != 0u) ? raw_mu : 1u;
            dispatch_scale_row(model, kt, dst + off, lam_pkt[p], pkt_bytes, mu, false);
            off += pkt_bytes;
            ++abs_p;
        }
        // Final 64B quarter-lane tail on GF(2^32): 16 symbols [16B b0 | 16B b1 | 16B b2 | 16B b3]
        if (off < sub_len) {
            const uint64_t h = splitmix64(p_salt ^ (static_cast<uint64_t>(abs_p) * 0xBF58476D1CE4E5B9ULL));
            const uint32_t raw_mu = static_cast<uint32_t>(h & mask);
            const uint32_t mu = (raw_mu != 0u) ? raw_mu : 1u;
            dispatch_scale_row(model, kt, dst + off, lam_tail[p], size_t{64u}, mu, false);
        }
    }
}

// XOR-accumulate native-packet projection of `syn_rows[0..R-1]` (slice `[abs_off, abs_off + slen)`)
// into `proj_cols` (`p0` columns of `R` symbols each, stride `R * sb`).
// Uses ONE thread-pool dispatch per slice (byte-chunk parallel for small R, row-parallel for large R).
static inline void project_dot_row_into(const ShardECModel& model,
                                        const ShardECKernelTable& kt,
                                        uint32_t p0,
                                        const uint8_t* row,
                                        const uint8_t* const* w_ptrs,
                                        size_t take,
                                        uint32_t r,
                                        uint8_t* out_cols,
                                        uint32_t out_stride_r) noexcept {
    const FieldOps& f = model.f;
    const size_t sb = f.sym_bytes;
    if (f.bits == 8u) {
        uint8_t acc[4]{};
        kt.project_dot_gf8(row, w_ptrs, p0, take, acc);
        for (uint32_t p = 0u; p < p0; ++p) {
            out_cols[static_cast<size_t>(p) * out_stride_r + r] ^= acc[p];
        }
    } else if (f.bits == 16u) {
        uint16_t acc[2]{};
        kt.project_dot_gf16(row, w_ptrs, p0, take, f.alpha, model.desc.planar_altmap, acc);
        for (uint32_t p = 0u; p < p0; ++p) {
            f.xor_sym(out_cols + static_cast<size_t>(p) * out_stride_r * sb, r, acc[p]);
        }
    } else {
        uint32_t acc[2]{};
        kt.project_dot_gf32(row, w_ptrs, p0, take, f.alpha, f.beta, acc);
        for (uint32_t p = 0u; p < p0; ++p) {
            f.xor_sym(out_cols + static_cast<size_t>(p) * out_stride_r * sb, r, acc[p]);
        }
    }
}

static CHEETAH_NOINLINE void project_syn_slice_range_serial(const ShardECModel& model,
                                                            const ShardECKernelTable& kt,
                                                            const uint8_t* syn_buf,
                                                            size_t row_stride,
                                                            size_t row_rel_off,
                                                            size_t abs_off,
                                                            size_t pos_lo,
                                                            size_t pos_hi,
                                                            uint32_t r_lo,
                                                            uint32_t r_hi,
                                                            uint32_t p0,
                                                            uint8_t* out_cols) noexcept {
    const uint32_t R = model.R;
    const size_t pkt_bytes = (model.f.bits == 32u) ? size_t{128u} : size_t{64u};
    const size_t chunk_cap = (size_t{256u} / pkt_bytes) * pkt_bytes;
    const uint8_t (*const lam_pkt)[128] = select_proj_lam_packets(model);
    const uint8_t (*const lam_tail)[64] = kConstProjLam.gf32_tail;
    alignas(64) uint8_t w_cols[4][256];
    const uint8_t* w_ptrs[4] = {w_cols[0], w_cols[1], w_cols[2], w_cols[3]};
    size_t pos = pos_lo;
    while (pos < pos_hi) {
        const size_t take = std::min<size_t>(chunk_cap, pos_hi - pos);
        fill_projection_weights_chunk(model, kt, lam_pkt, lam_tail,
                                      abs_off + pos, take, p0, w_cols);
        for (uint32_t r = r_lo; r < r_hi; ++r) {
            const uint8_t* row = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + pos;
            project_dot_row_into(model, kt, p0, row, w_ptrs, take, r, out_cols, R);
        }
        pos += take;
    }
}

CHEETAH_NOINLINE void project_syn_slice_accumulate(const ShardECModel& model,
                                                   const ShardECKernelTable& kt,
                                                   const uint8_t* syn_buf,
                                                   size_t row_stride,
                                                   size_t row_rel_off,
                                                   size_t abs_off,
                                                   size_t slen,
                                                   uint32_t p0,
                                                   uint8_t* proj_cols,
                                                   PinnedThreadPool* pool) noexcept {
    const size_t sb = model.f.sym_bytes;
    const uint32_t R = model.R;
    const size_t pkt_bytes = (model.f.bits == 32u) ? size_t{128u} : size_t{64u};
    const size_t total_bytes = static_cast<size_t>(R) * slen;
    const uint32_t proj_cap = shard_ec_thread_cap(static_cast<uint64_t>(total_bytes), pool);
    const size_t acc_bytes = static_cast<size_t>(p0) * R * sb;

    if (proj_cap > 1u && R < 64u && slen >= size_t{8192u} && acc_bytes <= size_t{256u}) {
        const size_t total_pkts = slen / pkt_bytes;
        const uint32_t nt = static_cast<uint32_t>(std::min<size_t>(
            std::min<size_t>(proj_cap, size_t{8u}),
            std::min<size_t>(total_pkts, slen / size_t{2048u})));
        if (nt > 1u) {
            alignas(64) uint8_t worker_acc[8][256];
            struct ByteChunkProjCtx {
                const ShardECModel* model;
                const ShardECKernelTable* kt;
                const uint8_t* syn_buf;
                size_t row_stride;
                size_t row_rel_off;
                size_t abs_off;
                size_t slen;
                size_t total_pkts;
                size_t pkt_bytes;
                size_t acc_bytes;
                uint32_t R;
                uint32_t p0;
                uint8_t (*worker_acc)[256];
            };
            const ByteChunkProjCtx pctx{
                &model, &kt, syn_buf, row_stride, row_rel_off, abs_off, slen,
                total_pkts, pkt_bytes, acc_bytes, R, p0, worker_acc
            };
            struct ByteChunkProjTask {
                const ByteChunkProjCtx* c;
                void operator()(uint32_t tid, uint32_t nthr, const ThreadContext&) const noexcept {
                    const size_t pkt_lo = (c->total_pkts * tid) / nthr;
                    const size_t pkt_hi = (c->total_pkts * (tid + 1u)) / nthr;
                    const size_t pos_lo = pkt_lo * c->pkt_bytes;
                    const size_t pos_hi = (tid + 1u == nthr) ? c->slen : (pkt_hi * c->pkt_bytes);
                    uint8_t* w_acc = c->worker_acc[tid];
                    std::memset(w_acc, 0, c->acc_bytes);
                    if (pos_hi <= pos_lo) return;
                    project_syn_slice_range_serial(*c->model, *c->kt, c->syn_buf, c->row_stride,
                                                   c->row_rel_off, c->abs_off, pos_lo, pos_hi,
                                                   0u, c->R, c->p0, w_acc);
                }
            };
            (void)pool->dispatch_subset(nt, ByteChunkProjTask{&pctx});
            for (uint32_t tid = 0u; tid < nt; ++tid) {
                const uint8_t* w_acc = worker_acc[tid];
                for (size_t i = 0u; i < acc_bytes; ++i) proj_cols[i] ^= w_acc[i];
            }
            return;
        }
    }

    if (proj_cap > 1u && R >= 32u) {
        const uint32_t nt = std::min<uint32_t>(proj_cap, R / 8u);
        if (nt > 1u) {
            struct RowProjCtx {
                const ShardECModel* model;
                const ShardECKernelTable* kt;
                const uint8_t* syn_buf;
                size_t row_stride;
                size_t row_rel_off;
                size_t abs_off;
                size_t slen;
                uint32_t R;
                uint32_t p0;
                uint8_t* proj_cols;
            };
            const RowProjCtx rctx{
                &model, &kt, syn_buf, row_stride, row_rel_off, abs_off, slen, R, p0, proj_cols
            };
            struct RowProjTask {
                const RowProjCtx* c;
                void operator()(uint32_t tid, uint32_t nthr, const ThreadContext&) const noexcept {
                    const uint32_t r_lo = static_cast<uint32_t>((static_cast<uint64_t>(c->R) * tid) / nthr);
                    const uint32_t r_hi = static_cast<uint32_t>((static_cast<uint64_t>(c->R) * (tid + 1u)) / nthr);
                    if (r_lo >= r_hi) return;
                    project_syn_slice_range_serial(*c->model, *c->kt, c->syn_buf, c->row_stride,
                                                   c->row_rel_off, c->abs_off, 0u, c->slen,
                                                   r_lo, r_hi, c->p0, c->proj_cols);
                }
            };
            (void)pool->dispatch_subset(nt, RowProjTask{&rctx});
            return;
        }
    }

    project_syn_slice_range_serial(model, kt, syn_buf, row_stride, row_rel_off,
                                   abs_off, 0u, slen, 0u, R, p0, proj_cols);
}

inline size_t dispatch_first_nonzero_lane(const ShardECModel& model,
                                          const ShardECKernelTable& kt,
                                          const uint8_t* buf,
                                          size_t len) noexcept {
    if (model.f.bits == 8u) return kt.first_nonzero_lane_gf8(buf, len);
    if (model.f.bits == 16u) return kt.first_nonzero_lane_gf16(buf, len, model.desc.planar_altmap);
    return kt.first_nonzero_lane_gf32(buf, len);
}

inline size_t dispatch_first_diff_lane(const ShardECModel& model,
                                       const ShardECKernelTable& kt,
                                       const uint8_t* a,
                                       const uint8_t* b,
                                       size_t len) noexcept {
    if (model.f.bits == 8u) return kt.first_diff_lane_gf8(a, b, len);
    if (model.f.bits == 16u) return kt.first_diff_lane_gf16(a, b, len, model.desc.planar_altmap);
    return kt.first_diff_lane_gf32(a, b, len);
}

// Native-or-fallback slab LCH Block FFT / IFFT (`T` rows x `stride` bytes).
// Calls `codec->lch_block_fft` whenever `stride % packet_bytes == 0`; falls back cleanly to
// radix-2 LCH over `ShardECKernelTable` (which ALSO natively handles GF32 64B quarter-lane tails!).
CHEETAH_NOINLINE void slab_lch_block_fft_fallback(const ShardECModel& model,
                                                  const ShardECKernelTable& kt,
                                                  uint8_t* slab,
                                                  uint32_t block_idx,
                                                  size_t stride,
                                                  bool inverse) noexcept {
    if (model.t_dim == 0u) return;
    FastCantorCtx ctx{};
    ctx.init(model.f, model.t_dim, cantor_point(model.f.bits, block_idx * model.T));
    const uint32_t T = model.T;

    if (!inverse) {
        for (uint32_t s = model.t_dim; s > 0u; --s) {
            const uint32_t st = s - 1u;
            const uint32_t half = uint32_t{1u} << st;
            const uint32_t step = half << 1u;
            const uint32_t num_grps = T >> (st + 1u);
            uint32_t tw = ctx.s_gamma[st];
            for (uint32_t blk_i = 0u; blk_i < num_grps; ++blk_i) {
                const uint32_t blk = blk_i * step;
                for (uint32_t i = 0u; i < half; ++i) {
                    uint8_t* lo = slab + static_cast<size_t>(blk + i) * stride;
                    uint8_t* hi = slab + static_cast<size_t>(blk + half + i) * stride;
                    if (tw == 0u) {
                        kt.mem_xor(hi, lo, stride);
                    } else if (tw == 1u) {
                        kt.mem_xor(lo, hi, stride);
                        kt.mem_xor(hi, lo, stride);
                        // Wait: for tw==1: lo' = lo ^ hi, hi' = lo_orig = lo' ^ hi! Exact!
                    } else {
                        dispatch_scale_row(model, kt, lo, hi, stride, tw, true);
                        kt.mem_xor(hi, lo, stride);
                    }
                }
                if (blk_i + 1u < num_grps) {
                    tw ^= ctx.tw_diff[st][static_cast<uint32_t>(std::countr_zero(blk_i + 1u))];
                }
            }
        }
    } else {
        for (uint32_t st = 0u; st < model.t_dim; ++st) {
            const uint32_t half = uint32_t{1u} << st;
            const uint32_t step = half << 1u;
            const uint32_t num_grps = T >> (st + 1u);
            uint32_t tw = ctx.s_gamma[st];
            for (uint32_t blk_i = 0u; blk_i < num_grps; ++blk_i) {
                const uint32_t blk = blk_i * step;
                for (uint32_t i = 0u; i < half; ++i) {
                    uint8_t* lo = slab + static_cast<size_t>(blk + i) * stride;
                    uint8_t* hi = slab + static_cast<size_t>(blk + half + i) * stride;
                    if (tw == 0u) {
                        kt.mem_xor(hi, lo, stride);
                    } else if (tw == 1u) {
                        kt.mem_xor(hi, lo, stride);
                        kt.mem_xor(lo, hi, stride);
                        // Check: hi' = hi ^ lo, lo' = lo ^ (hi ^ lo) = hi_orig! Exact!
                    } else {
                        kt.mem_xor(hi, lo, stride);
                        dispatch_scale_row(model, kt, lo, hi, stride, tw, true);
                    }
                }
                if (blk_i + 1u < num_grps) {
                    tw ^= ctx.tw_diff[st][static_cast<uint32_t>(std::countr_zero(blk_i + 1u))];
                }
            }
        }
    }
}

void slab_lch_block_fft(const IErasureCodec* codec,
                        const ShardECModel& model,
                        const ShardECKernelTable& kt,
                        uint8_t* slab,
                        uint32_t block_idx,
                        size_t stride,
                        bool inverse,
                        PinnedThreadPool* pool) noexcept {
    const size_t pkt = (model.f.bits == 32u) ? size_t{128u} : size_t{64u};
    const uint64_t slab_bytes = sat_mul_u64(static_cast<uint64_t>(model.T), stride);
    PinnedThreadPool* fft_pool = (slab_bytes >= uint64_t{524288u}) ? pool : nullptr;
    if ((stride % pkt) == 0u &&
        codec->lch_block_fft(slab, block_idx, stride, inverse, fft_pool)) {
        return;
    }
    slab_lch_block_fft_fallback(model, kt, slab, block_idx, stride, inverse);
}

// Native-or-fallback slab Cantor formal derivative (`T` rows x `stride` bytes).
// Wait: Cantor formal derivative in-place: for popcount = 0..t_dim-1 (ascending Hamming weight!),
//   row[r] = XOR_{j: (r & (1<<j)) == 0} row[r | (1<<j)] (always reads strictly HIGHER popcount!).
void slab_lch_formal_deriv(const IErasureCodec* codec,
                           const ShardECModel& model,
                           const ShardECKernelTable& kt,
                           uint8_t* slab,
                           size_t stride,
                           PinnedThreadPool* pool) noexcept {
    const size_t pkt = (model.f.bits == 32u) ? size_t{128u} : size_t{64u};
    const uint64_t slab_bytes = sat_mul_u64(static_cast<uint64_t>(model.T), stride);
    PinnedThreadPool* deriv_pool = (slab_bytes >= uint64_t{524288u}) ? pool : nullptr;
    if ((stride % pkt) == 0u && codec->lch_formal_deriv(slab, stride, deriv_pool)) {
        return;
    }
    const uint32_t T = model.T;
    const uint32_t dim = model.t_dim;
    if (T <= 1u) {
        std::memset(slab, 0, stride);
        return;
    }
    // Iterate rows in ascending Hamming weight so row[r | bit] is NEVER overwritten before being read!
    for (uint32_t pop = 0u; pop < dim; ++pop) {
        for (uint32_t r = 0u; r < T; ++r) {
            if (static_cast<uint32_t>(std::popcount(r)) != pop) continue;
            uint8_t* dst = slab + static_cast<size_t>(r) * stride;
            bool first = true;
            for (uint32_t j = 0u; j < dim; ++j) {
                const uint32_t bit = uint32_t{1u} << j;
                if ((r & bit) == 0u) {
                    const uint8_t* src = slab + static_cast<size_t>(r | bit) * stride;
                    if (first) {
                        std::memcpy(dst, src, stride);
                        first = false;
                    } else {
                        kt.mem_xor(dst, src, stride);
                    }
                }
            }
        }
    }
    std::memset(slab + static_cast<size_t>(T - 1u) * stride, 0, stride);
}

// Arbitrary-dimension (`2^dim` rows), arbitrary-coset-shift (`shift_pt`) vector-slab LCH FFT / IFFT
// over `ShardECKernelTable` (natively supports GF8/GF16/GF32 incl. GF32 64B quarter-lane tails!).
// Coalesces contiguous `half * stride` butterfly spans when `(stride % pkt) == 0` AND blocks the
// bottom 4 stages (`16` rows) together per sub-block to keep them 100% L1d-resident!
CHEETAH_NOINLINE void slab_lch_sub_fft(const ShardECModel& model,
                      const ShardECKernelTable& kt,
                      uint8_t* slab,
                      uint32_t dim,
                      uint32_t shift_pt,
                      size_t stride,
                      bool inverse) noexcept {
    if (dim == 0u || dim > 24u) return;
    FastCantorCtx ctx{};
    ctx.init(model.f, dim, shift_pt);
    const uint32_t len = uint32_t{1u} << dim;
    const size_t pkt = (model.f.bits == 32u) ? size_t{128u} : size_t{64u};
    const bool can_coalesce = ((stride % pkt) == 0u);

    auto run_butterfly_grp = [&](uint8_t* base_lo, uint32_t half, uint32_t tw) noexcept {
        const size_t span = static_cast<size_t>(half) * stride;
        uint8_t* base_hi = base_lo + span;
        if (tw == 0u) {
            kt.mem_xor(base_hi, base_lo, span);
        } else if (tw == 1u) {
            if (!inverse) {
                kt.mem_xor(base_lo, base_hi, span);
                kt.mem_xor(base_hi, base_lo, span);
            } else {
                kt.mem_xor(base_hi, base_lo, span);
                kt.mem_xor(base_lo, base_hi, span);
            }
        } else if (can_coalesce) {
            if (model.f.bits == 8u && kt.r2_bfly_gf8 != nullptr) {
                kt.r2_bfly_gf8(base_lo, base_hi, span, static_cast<uint8_t>(tw), inverse);
            } else if (model.f.bits == 16u && kt.r2_bfly_gf16 != nullptr) {
                kt.r2_bfly_gf16(base_lo, base_hi, span, static_cast<uint16_t>(tw),
                                model.f.alpha, model.desc.planar_altmap, inverse);
            } else if (!inverse) {
                dispatch_scale_row(model, kt, base_lo, base_hi, span, tw, true);
                kt.mem_xor(base_hi, base_lo, span);
            } else {
                kt.mem_xor(base_hi, base_lo, span);
                dispatch_scale_row(model, kt, base_lo, base_hi, span, tw, true);
            }
        } else {
            for (uint32_t i = 0u; i < half; ++i) {
                uint8_t* lo = base_lo + static_cast<size_t>(i) * stride;
                uint8_t* hi = base_hi + static_cast<size_t>(i) * stride;
                if (model.f.bits == 8u && kt.r2_bfly_gf8 != nullptr) {
                    kt.r2_bfly_gf8(lo, hi, stride, static_cast<uint8_t>(tw), inverse);
                } else if (model.f.bits == 16u && kt.r2_bfly_gf16 != nullptr) {
                    kt.r2_bfly_gf16(lo, hi, stride, static_cast<uint16_t>(tw),
                                    model.f.alpha, model.desc.planar_altmap, inverse);
                } else if (!inverse) {
                    dispatch_scale_row(model, kt, lo, hi, stride, tw, true);
                    kt.mem_xor(hi, lo, stride);
                } else {
                    kt.mem_xor(hi, lo, stride);
                    dispatch_scale_row(model, kt, lo, hi, stride, tw, true);
                }
            }
        }
    };

    auto run_stage_range = [&](uint32_t st, uint32_t grp_lo, uint32_t grp_hi, uint32_t tw_init) noexcept {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        uint32_t tw = tw_init;
        for (uint32_t blk_i = grp_lo; blk_i < grp_hi; ++blk_i) {
            run_butterfly_grp(slab + static_cast<size_t>(blk_i * step) * stride, half, tw);
            if (blk_i + 1u < grp_hi) {
                tw ^= ctx.tw_diff[st][static_cast<uint32_t>(std::countr_zero(blk_i + 1u))];
            }
        }
    };

    constexpr uint32_t kL1Dim = 4u;  // 16-row L1d cache block
    if (!inverse) {
        const uint32_t top_lo = (dim > kL1Dim) ? kL1Dim : 0u;
        for (uint32_t s = dim; s > top_lo; --s) {
            const uint32_t st = s - 1u;
            run_stage_range(st, 0u, len >> (st + 1u), ctx.s_gamma[st]);
        }
        if (top_lo > 0u) {
            const uint32_t n_sub = len >> kL1Dim;
            uint32_t tw_sub[kL1Dim]{};
            for (uint32_t st = 0u; st < kL1Dim; ++st) tw_sub[st] = ctx.s_gamma[st];
            for (uint32_t sb_i = 0u; sb_i < n_sub; ++sb_i) {
                for (uint32_t s = kL1Dim; s > 0u; --s) {
                    const uint32_t st = s - 1u;
                    const uint32_t grps_per_sub = uint32_t{1u} << (kL1Dim - 1u - st);
                    const uint32_t g_lo = sb_i * grps_per_sub;
                    run_stage_range(st, g_lo, g_lo + grps_per_sub, tw_sub[st]);
                }
                if (sb_i + 1u < n_sub) {
                    const uint32_t tz = static_cast<uint32_t>(std::countr_zero(sb_i + 1u));
                    for (uint32_t st = 0u; st < kL1Dim; ++st) {
                        const uint32_t shift = kL1Dim - 1u - st;
                        const uint32_t mask = ctx.tw_diff[st][shift + tz] ^
                                              ((shift > 0u) ? ctx.tw_diff[st][shift - 1u] : 0u);
                        tw_sub[st] ^= mask;
                    }
                }
            }
        }
    } else {
        const uint32_t bot_hi = (dim > kL1Dim) ? kL1Dim : dim;
        if (dim > kL1Dim) {
            const uint32_t n_sub = len >> kL1Dim;
            uint32_t tw_sub[kL1Dim]{};
            for (uint32_t st = 0u; st < kL1Dim; ++st) tw_sub[st] = ctx.s_gamma[st];
            for (uint32_t sb_i = 0u; sb_i < n_sub; ++sb_i) {
                for (uint32_t st = 0u; st < kL1Dim; ++st) {
                    const uint32_t grps_per_sub = uint32_t{1u} << (kL1Dim - 1u - st);
                    const uint32_t g_lo = sb_i * grps_per_sub;
                    run_stage_range(st, g_lo, g_lo + grps_per_sub, tw_sub[st]);
                }
                if (sb_i + 1u < n_sub) {
                    const uint32_t tz = static_cast<uint32_t>(std::countr_zero(sb_i + 1u));
                    for (uint32_t st = 0u; st < kL1Dim; ++st) {
                        const uint32_t shift = kL1Dim - 1u - st;
                        const uint32_t mask = ctx.tw_diff[st][shift + tz] ^
                                              ((shift > 0u) ? ctx.tw_diff[st][shift - 1u] : 0u);
                        tw_sub[st] ^= mask;
                    }
                }
            }
            for (uint32_t st = kL1Dim; st < dim; ++st) {
                run_stage_range(st, 0u, len >> (st + 1u), ctx.s_gamma[st]);
            }
        } else {
            for (uint32_t st = 0u; st < bot_hi; ++st) {
                run_stage_range(st, 0u, len >> (st + 1u), ctx.s_gamma[st]);
            }
        }
    }
}

// ============================================================================
// NW-6 (R2-3B.6 / 3C.3-4): Transposed Spectral Error-Value Recovery (`U^T`) +
// One-Column Char-2 Derivative Normalization in High-Rate LCH Path B
// ============================================================================

constexpr uint32_t kNw6LeafMax = 8u;

struct Nw6Node {
    uint32_t lo;        // start index in `sup.u_data[0..m_D)`
    uint32_t cnt;       // number of targets in subtree
    uint32_t grid_sz;   // power-of-2 input grid size (root: q_obs; child: next_pow2(cnt))
    int32_t  left;      // child index (-1 iff leaf)
    int32_t  right;     // child index (-1 iff leaf)
    uint32_t tbl_off;   // symbol offset into `tree_syms`:
                        //   internal: [PL[0..grid_sz) | PR[0..grid_sz)] (2 * grid_sz syms)
                        //   leaf:     W[0..cnt-1][0..grid_sz-1]         (cnt * grid_sz syms)
};

struct Nw6TreeView {
    uint32_t m_D = 0u;
    uint32_t q_obs = 0u;
    uint32_t num_nodes = 0u;
    uint32_t max_live_rows = 0u;
    bool     all_w_obs_one = false;
    Nw6Node*  nodes = nullptr;
    uint32_t* b0_rows = nullptr;      // [0..m_D) ascending clean parity rows in V_{log2(q_obs)}
    uint8_t*  w_obs = nullptr;        // [0..q_obs) * sb: C(w_r) / row_factor(r) on B0, 0 elsewhere
    uint8_t*  post_scale = nullptr;   // [0..m_D) * sb: 1 / (target_factor(d) * (Z0[d])^2)
    uint8_t*  tree_syms = nullptr;    // flat node tables
};

// Exact recursive dry-run counter for NW-6 tree sizing, stack-row bound, and MAC cost model.
void nw6_count_layout_rec(uint32_t cnt,
                          uint32_t grid_sz,
                          uint32_t& io_nodes,
                          size_t& io_syms,
                          uint64_t& io_macs,
                          uint32_t& out_subtree_rows) noexcept {
    ++io_nodes;
    if (cnt <= kNw6LeafMax) {
        io_syms += static_cast<size_t>(cnt) * static_cast<size_t>(grid_sz);
        io_macs += static_cast<uint64_t>(cnt) * static_cast<uint64_t>(grid_sz);
        out_subtree_rows = grid_sz + 1u;  // +1 for leaf `row_out` scratch
        return;
    }
    const uint32_t mid = cnt >> 1u;
    const uint32_t cnt_l = mid;
    const uint32_t cnt_r = cnt - mid;
    const uint32_t f_l = next_pow2_u32(cnt_l);
    const uint32_t f_r = next_pow2_u32(cnt_r);

    io_syms += static_cast<size_t>(2u) * static_cast<size_t>(grid_sz);
    // Pointwise multiply by PL and PR on grid_sz
    io_macs += static_cast<uint64_t>(2u) * static_cast<uint64_t>(grid_sz);
    // Transposed restriction FFTs: for c = grid_sz / f > 1: (c-1) IFFTs + 1 FFT = c * (f/2) * log2(f)
    auto add_restrict_cost = [&](uint32_t f_ch) noexcept {
        if (f_ch < grid_sz && f_ch > 1u) {
            const uint32_t c = grid_sz / f_ch;
            const uint32_t d = log2_pow2_u32(f_ch);
            io_macs += static_cast<uint64_t>(c) * static_cast<uint64_t>(f_ch >> 1u) * static_cast<uint64_t>(d);
        }
    };
    add_restrict_cost(f_l);
    add_restrict_cost(f_r);

    uint32_t sub_l = 0u, sub_r = 0u;
    nw6_count_layout_rec(cnt_l, f_l, io_nodes, io_syms, io_macs, sub_l);
    nw6_count_layout_rec(cnt_r, f_r, io_nodes, io_syms, io_macs, sub_r);

    // During restriction to child f: need `f` (dst) + (`c == 2 ? f : 2*f`) scratch; before recursing,
    // scratch is freed leaving `dst` (`f`) + child's recursion stack (`sub_child - f`).
    auto child_peak = [&](uint32_t f_ch, uint32_t sub_ch) noexcept -> uint32_t {
        const uint32_t c = (f_ch > 0u) ? (grid_sz / f_ch) : 1u;
        const uint32_t restr_peak = (c == 1u) ? f_ch : ((c == 2u) ? (2u * f_ch) : (3u * f_ch));
        return std::max<uint32_t>(restr_peak, sub_ch);
    };
    out_subtree_rows = grid_sz + std::max<uint32_t>(child_peak(f_l, sub_l), child_peak(f_r, sub_r));
}

// Compute exact aligned byte size of the persistent NW-6 tree buffer at tail of `ws.ov3b_slabs`
// and exact temporary scalar build scratch needed at front of `slab2`.
bool nw6_compute_sizing(uint32_t m_D,
                        uint32_t q_obs,
                        size_t sb,
                        uint32_t& out_nodes,
                        size_t& out_syms,
                        uint64_t& out_macs,
                        uint32_t& out_max_live_rows,
                        size_t& out_tree_bytes,
                        size_t& out_build_bytes) noexcept {
    out_nodes = 0u;
    out_syms = 0u;
    out_macs = 0u;
    out_max_live_rows = 0u;
    out_tree_bytes = 0u;
    out_build_bytes = 0u;
    if (m_D == 0u || q_obs == 0u) return false;
    nw6_count_layout_rec(m_D, q_obs, out_nodes, out_syms, out_macs, out_max_live_rows);
    out_macs += static_cast<uint64_t>(2u) * static_cast<uint64_t>(m_D);  // input + post scales

    CheckedWorkspaceLayout tl(nullptr, 0u);
    (void)tl.alloc_array<Nw6Node>(out_nodes);
    (void)tl.alloc_array<uint32_t>(m_D);
    (void)tl.alloc_bytes(static_cast<size_t>(q_obs) * sb);
    (void)tl.alloc_bytes(static_cast<size_t>(m_D) * sb);
    (void)tl.alloc_bytes(out_syms * sb);
    if (tl.overflow || tl.offset > SIZE_MAX - size_t{63u}) return false;
    out_tree_bytes = (tl.offset + size_t{63u}) & ~size_t{63u};

    // Temporary build scratch:
    //   comp_roots (q_obs*sb) + comp_poly ((q_obs+1)*sb) + loc_scr ((5*q_obs+128)*sb)
    //   + p_stack ((2*q_obs + 4*next_pow2(m_D) + 16)*sb) + scalar_work (max_live_rows*sb)
    //   + u32 arrays (6 * max(q_obs, m_D) * 4)
    const size_t max_qm = std::max<size_t>(q_obs, m_D);
    const size_t p_stack_syms = static_cast<size_t>(2u) * q_obs +
                                static_cast<size_t>(4u) * next_pow2_u32(m_D) + size_t{64u};
    CheckedWorkspaceLayout bl(nullptr, 0u);
    (void)bl.alloc_bytes(static_cast<size_t>(q_obs) * sb);
    (void)bl.alloc_bytes((static_cast<size_t>(q_obs) + 1u) * sb);
    (void)bl.alloc_bytes((static_cast<size_t>(5u) * q_obs + size_t{128u}) * sb);
    (void)bl.alloc_bytes(p_stack_syms * sb);
    (void)bl.alloc_bytes(static_cast<size_t>(out_max_live_rows) * sb);
    (void)bl.alloc_array<uint32_t>(max_qm);
    (void)bl.alloc_array<uint32_t>(max_qm);
    (void)bl.alloc_array<uint32_t>(max_qm);
    (void)bl.alloc_array<uint32_t>(max_qm);
    (void)bl.alloc_array<uint32_t>(max_qm);
    (void)bl.alloc_array<uint32_t>(max_qm);
    if (bl.overflow || bl.offset > SIZE_MAX - size_t{63u}) return false;
    out_build_bytes = (bl.offset + size_t{63u}) & ~size_t{63u};
    return true;
}

bool nw6_carve_tree_view(uint8_t* tree_base,
                         size_t tree_bytes,
                         uint32_t m_D,
                         uint32_t q_obs,
                         uint32_t num_nodes,
                         size_t tree_syms,
                         uint32_t max_live_rows,
                         size_t sb,
                         Nw6TreeView& out) noexcept {
    out = Nw6TreeView{};
    CheckedWorkspaceLayout tl(tree_base, tree_bytes);
    out.nodes = tl.alloc_array<Nw6Node>(num_nodes);
    out.b0_rows = tl.alloc_array<uint32_t>(m_D);
    out.w_obs = tl.alloc_bytes(static_cast<size_t>(q_obs) * sb);
    out.post_scale = tl.alloc_bytes(static_cast<size_t>(m_D) * sb);
    out.tree_syms = tl.alloc_bytes(tree_syms * sb);
    if (tl.overflow) return false;
    out.m_D = m_D;
    out.q_obs = q_obs;
    out.num_nodes = num_nodes;
    out.max_live_rows = max_live_rows;
    return true;
}

// Non-inlined scalar sub-FFT leaf so iterative `nw6_build_tree` / `nw6_apply_ut_scalar`
// traversal keeps `FastCantorCtx` (~2.4 KiB) isolated in a leaf stack frame!
CHEETAH_NOINLINE void nw6_scalar_sub_fft(const FieldOps& f,
                                         const ShardECKernelTable& kt,
                                         uint8_t* buf,
                                         uint32_t dim,
                                         uint32_t shift_pt,
                                         bool inverse) noexcept {
    FastCantorCtx ctx{};
    ctx.init(f, dim, shift_pt);
    if (inverse) {
        lch_ifft_inplace_typed(ctx, buf, &kt, nullptr);
    } else {
        lch_fft_inplace_typed(ctx, buf, &kt, nullptr);
    }
}

// Scalar spectral extension of monic degree-`deg` polynomial `P_small[0..f_small)` from V_{log2(f_small)}
// onto V_{log2(f_big)} (`f_big >= f_small`), writing `out_big[0..f_big)`.
void nw6_extend_poly_scalar(const FieldOps& f,
                            const ShardECKernelTable& kt,
                            const uint8_t* p_small,
                            uint32_t deg,
                            uint32_t f_small,
                            uint32_t f_big,
                            uint8_t* tmp_c,
                            uint8_t* out_big) noexcept {
    const size_t sb = f.sym_bytes;
    std::memcpy(out_big, p_small, static_cast<size_t>(f_small) * sb);
    if (f_big <= f_small) return;

    const uint32_t d_s = log2_pow2_u32(f_small);
    std::memcpy(tmp_c, p_small, static_cast<size_t>(f_small) * sb);
    if (d_s > 0u) {
        nw6_scalar_sub_fft(f, kt, tmp_c, d_s, 0u, /*inverse=*/true);
    }
    const uint32_t num_c = f_big / f_small;
    for (uint32_t k = 1u; k < num_c; ++k) {
        uint8_t* dst = out_big + static_cast<size_t>(k) * f_small * sb;
        std::memcpy(dst, tmp_c, static_cast<size_t>(f_small) * sb);
        const uint32_t delta = cantor_point(f.bits, k * f_small);
        if (d_s > 0u) {
            nw6_scalar_sub_fft(f, kt, dst, d_s, delta, /*inverse=*/false);
        }
        if (deg == f_small) {
            const uint32_t sk = eval_cantor_s_k(f, d_s, delta);
            for (uint32_t i = 0u; i < f_small; ++i) {
                f.xor_sym(dst, i, sk);
            }
        }
    }
}

// Bottom-up scalar construction of binary spectral tree nodes and tables; writes node's `P_vals`
// on `grid_sz` into `out_p_vals[0..grid_sz)`.
CHEETAH_NOINLINE void nw6_build_leaf_table(const FieldOps& lf,
                                           const uint32_t* lu_x,
                                           uint32_t llo,
                                           uint32_t lcnt,
                                           uint32_t lgrid,
                                           uint8_t* lw_tbl,
                                           uint8_t* lout_p) noexcept {
    for (uint32_t b = 0u; b < lgrid; ++b) {
        const uint32_t wb = cantor_point(lf.bits, b);
        uint32_t pref[kNw6LeafMax]{};
        uint32_t p_all = 1u;
        for (uint32_t i = 0u; i < lcnt; ++i) {
            pref[i] = p_all;
            p_all = lf.mul(p_all, wb ^ lu_x[llo + i]);
        }
        lf.store_sym(lout_p, b, p_all);
        uint32_t suf = 1u;
        for (uint32_t i = lcnt; i > 0u; --i) {
            const uint32_t idx = i - 1u;
            lf.store_sym(lw_tbl, static_cast<size_t>(idx) * lgrid + b, lf.mul(pref[idx], suf));
            suf = lf.mul(suf, wb ^ lu_x[llo + idx]);
        }
    }
}

int32_t nw6_build_node_rec(const FieldOps& f,
                           const ShardECKernelTable& kt,
                           const uint32_t* u_x,
                           uint32_t root_lo,
                           uint32_t root_cnt,
                           uint32_t root_grid_sz,
                           Nw6TreeView& tv,
                           uint32_t& io_node_idx,
                           uint32_t& io_sym_off,
                           uint8_t* root_p_stack,
                           uint8_t* root_out_p_vals) noexcept {
    struct BuildFrame {
        int32_t  my_idx;
        uint32_t lo;
        uint32_t cnt;
        uint32_t grid_sz;
        uint8_t* p_stack;
        uint8_t* out_p_vals;
        uint8_t  stage;
    };
    const size_t sb = f.sym_bytes;
    BuildFrame st[20];
    uint32_t sp = 0u;
    int32_t last_ret = -1;
    st[sp++] = {-1, root_lo, root_cnt, root_grid_sz, root_p_stack, root_out_p_vals, 0u};

    while (sp > 0u) {
        BuildFrame& fr = st[sp - 1u];
        if (fr.stage == 0u) {
            const int32_t my_idx = static_cast<int32_t>(io_node_idx++);
            Nw6Node& nd = tv.nodes[my_idx];
            nd.lo = fr.lo;
            nd.cnt = fr.cnt;
            nd.grid_sz = fr.grid_sz;
            if (fr.cnt <= kNw6LeafMax) {
                nd.left = -1;
                nd.right = -1;
                nd.tbl_off = io_sym_off;
                io_sym_off += fr.cnt * fr.grid_sz;
                nw6_build_leaf_table(f, u_x, fr.lo, fr.cnt, fr.grid_sz,
                                     tv.tree_syms + static_cast<size_t>(nd.tbl_off) * sb, fr.out_p_vals);
                last_ret = my_idx;
                --sp;
                continue;
            }
            nd.tbl_off = io_sym_off;
            io_sym_off += 2u * fr.grid_sz;
            fr.my_idx = my_idx;
            fr.stage = 1u;
            const uint32_t cnt_l = fr.cnt >> 1u;
            const uint32_t f_l = next_pow2_u32(cnt_l);
            st[sp++] = {-1, fr.lo, cnt_l, f_l, fr.p_stack + static_cast<size_t>(f_l) * sb, fr.p_stack, 0u};
        } else if (fr.stage == 1u) {
            Nw6Node& nd = tv.nodes[fr.my_idx];
            nd.left = last_ret;
            const uint32_t cnt_l = fr.cnt >> 1u;
            const uint32_t cnt_r = fr.cnt - cnt_l;
            const uint32_t f_l = next_pow2_u32(cnt_l);
            const uint32_t f_r = next_pow2_u32(cnt_r);
            uint8_t* pl_big = tv.tree_syms + static_cast<size_t>(nd.tbl_off) * sb;
            nw6_extend_poly_scalar(f, kt, fr.p_stack, cnt_l, f_l, fr.grid_sz,
                                   fr.p_stack + static_cast<size_t>(f_l) * sb, pl_big);
            fr.stage = 2u;
            st[sp++] = {-1, fr.lo + cnt_l, cnt_r, f_r, fr.p_stack + static_cast<size_t>(f_r) * sb, fr.p_stack, 0u};
        } else {
            Nw6Node& nd = tv.nodes[fr.my_idx];
            nd.right = last_ret;
            const uint32_t cnt_l = fr.cnt >> 1u;
            const uint32_t cnt_r = fr.cnt - cnt_l;
            const uint32_t f_r = next_pow2_u32(cnt_r);
            uint8_t* pl_big = tv.tree_syms + static_cast<size_t>(nd.tbl_off) * sb;
            uint8_t* pr_big = pl_big + static_cast<size_t>(fr.grid_sz) * sb;
            nw6_extend_poly_scalar(f, kt, fr.p_stack, cnt_r, f_r, fr.grid_sz,
                                   fr.p_stack + static_cast<size_t>(f_r) * sb, pr_big);
            for (uint32_t b = 0u; b < fr.grid_sz; ++b) {
                f.store_sym(fr.out_p_vals, b, f.mul(f.load_sym(pl_big, b), f.load_sym(pr_big, b)));
            }
            last_ret = fr.my_idx;
            --sp;
        }
    }
    return last_ret;
}

// Scalar `U^T` traversal (used ONCE during build for §3C.4 1-column derivative normalization!).
void nw6_apply_ut_scalar_rec(const FieldOps& f,
                             const ShardECKernelTable& kt,
                             const Nw6TreeView& tv,
                             int32_t root_node_idx,
                             const uint8_t* root_eta_in,
                             uint8_t* root_work_top,
                             uint32_t* out_z) noexcept {
    struct UtFrame {
        int32_t        node_idx;
        const uint8_t* eta_in;
        uint8_t*       work_top;
        uint8_t        stage;
    };
    const size_t sb = f.sym_bytes;
    auto fold_child = [&](int32_t ch_idx, uint32_t g, const uint8_t* cur_eta,
                          uint8_t* cur_work, const uint8_t* p_sib) noexcept -> uint8_t* {
        const uint32_t f_ch = tv.nodes[ch_idx].grid_sz;
        uint8_t* eta_ch = cur_work;
        for (uint32_t i = 0u; i < f_ch; ++i) {
            f.store_sym(eta_ch, i, f.mul(f.load_sym(p_sib, i), f.load_sym(cur_eta, i)));
        }
        const uint32_t c = g / f_ch;
        if (c > 1u) {
            const uint32_t d_ch = log2_pow2_u32(f_ch);
            uint8_t* tmp = eta_ch + static_cast<size_t>(f_ch) * sb;
            if (c == 2u) {
                bool any_nz = false;
                for (uint32_t i = 0u; i < f_ch; ++i) {
                    const uint32_t v = f.mul(f.load_sym(p_sib, f_ch + i), f.load_sym(cur_eta, f_ch + i));
                    f.store_sym(tmp, i, v);
                    if (v != 0u) any_nz = true;
                }
                if (any_nz) {
                    if (d_ch > 0u) {
                        nw6_scalar_sub_fft(f, kt, tmp, d_ch, cantor_point(f.bits, f_ch), /*inverse=*/true);
                        nw6_scalar_sub_fft(f, kt, tmp, d_ch, 0u, /*inverse=*/false);
                    }
                    for (uint32_t i = 0u; i < f_ch; ++i) {
                        f.xor_sym(eta_ch, i, f.load_sym(tmp, i));
                    }
                }
            } else {
                uint8_t* acc = tmp + static_cast<size_t>(f_ch) * sb;
                std::memset(acc, 0, static_cast<size_t>(f_ch) * sb);
                bool acc_nz = false;
                for (uint32_t k = 1u; k < c; ++k) {
                    const uint32_t base = k * f_ch;
                    bool seg_nz = false;
                    for (uint32_t i = 0u; i < f_ch; ++i) {
                        const uint32_t v = f.mul(f.load_sym(p_sib, base + i), f.load_sym(cur_eta, base + i));
                        f.store_sym(tmp, i, v);
                        if (v != 0u) seg_nz = true;
                    }
                    if (seg_nz) {
                        if (d_ch > 0u) {
                            nw6_scalar_sub_fft(f, kt, tmp, d_ch, cantor_point(f.bits, base), /*inverse=*/true);
                        }
                        for (uint32_t i = 0u; i < f_ch; ++i) {
                            f.xor_sym(acc, i, f.load_sym(tmp, i));
                        }
                        acc_nz = true;
                    }
                }
                if (acc_nz) {
                    if (d_ch > 0u) {
                        nw6_scalar_sub_fft(f, kt, acc, d_ch, 0u, /*inverse=*/false);
                    }
                    for (uint32_t i = 0u; i < f_ch; ++i) {
                        f.xor_sym(eta_ch, i, f.load_sym(acc, i));
                    }
                }
            }
        }
        return eta_ch + static_cast<size_t>(f_ch) * sb;
    };

    UtFrame st[20];
    uint32_t sp = 0u;
    st[sp++] = {root_node_idx, root_eta_in, root_work_top, 0u};
    while (sp > 0u) {
        UtFrame& fr = st[sp - 1u];
        const Nw6Node& nd = tv.nodes[fr.node_idx];
        const uint32_t g = nd.grid_sz;
        if (nd.left < 0) {
            const uint8_t* w_tbl = tv.tree_syms + static_cast<size_t>(nd.tbl_off) * sb;
            for (uint32_t i = 0u; i < nd.cnt; ++i) {
                uint32_t acc = 0u;
                for (uint32_t b = 0u; b < g; ++b) {
                    const uint32_t ev = f.load_sym(fr.eta_in, b);
                    if (ev != 0u) {
                        const uint32_t wv = f.load_sym(w_tbl, static_cast<size_t>(i) * g + b);
                        if (wv != 0u) acc ^= f.mul(wv, ev);
                    }
                }
                out_z[nd.lo + i] = acc;
            }
            --sp;
            continue;
        }
        const uint8_t* pl_big = tv.tree_syms + static_cast<size_t>(nd.tbl_off) * sb;
        const uint8_t* pr_big = pl_big + static_cast<size_t>(g) * sb;
        if (fr.stage == 0u) {
            fr.stage = 1u;
            uint8_t* next_w = fold_child(nd.left, g, fr.eta_in, fr.work_top, pr_big);
            st[sp++] = {nd.left, fr.work_top, next_w, 0u};
        } else {
            uint8_t* cur_w = fr.work_top;
            uint8_t* next_w = fold_child(nd.right, g, fr.eta_in, cur_w, pl_big);
            fr = {nd.right, cur_w, next_w, 0u};
        }
    }
}

// Exact 4-step atomic min-key CAS helper (docs/shard_ec_design.md §3.3, & [P1-6]):
//   key = (uint64_t(local_lane) << 32) | uint32_t(r)
inline void atomic_min_key_update(std::atomic<uint64_t>& tile_min_key,
                                  size_t local_lane,
                                  uint32_t r) noexcept {
    const uint64_t cand = (static_cast<uint64_t>(local_lane) << 32u) | static_cast<uint64_t>(r);
    uint64_t cur = tile_min_key.load(std::memory_order_relaxed);
    while (cand < cur &&
           !tile_min_key.compare_exchange_strong(cur, cand,
                                                 std::memory_order_release,
                                                 std::memory_order_relaxed)) {
    }
}

// Bounded in-place zero-fill for clean tiles / clean stripes with s > 0 (0 second reads!).
void zero_erased_slice(void* const* recovered_original,
                       void* const* recovered_recovery,
                       const uint32_t* erased_d,
                       uint32_t s_D,
                       const uint32_t* erased_p,
                       uint32_t s_P,
                       bool correct_all,
                       bool locate_only,
                       size_t abs_off,
                       size_t slen,
                       size_t real_S = std::numeric_limits<size_t>::max()) noexcept {
    if (locate_only || (s_D == 0u && (!correct_all || s_P == 0u)) || abs_off >= real_S) return;
    const size_t nbytes = std::min<size_t>(slen, real_S - abs_off);
    if (nbytes == 0u) return;
    for (uint32_t i = 0u; i < s_D; ++i) {
        uint8_t* dst = static_cast<uint8_t*>(recovered_original[erased_d[i]]);
        std::memset(dst + abs_off, 0, nbytes);
    }
    if (correct_all) {
        for (uint32_t i = 0u; i < s_P; ++i) {
            uint8_t* dst = static_cast<uint8_t*>(recovered_recovery[erased_p[i]]);
            std::memset(dst + abs_off, 0, nbytes);
        }
    }
}

inline void emit_commit_out(void* base_ptr,
                            size_t byte_off,
                            const uint8_t* pkt_src,
                            size_t len,
                            bool is_xor,
                            const ShardECKernelTable& kt,
                            const ShardTailLayout* tail_tl) noexcept {
    uint8_t* dst = static_cast<uint8_t*>(base_ptr) + byte_off;
    if (tail_tl != nullptr) [[unlikely]] {
        if (is_xor) xor_tail_out(dst, pkt_src, *tail_tl);
        else commit_tail_out(dst, pkt_src, *tail_tl);
        return;
    }
    if (is_xor) kt.mem_xor(dst, pkt_src, len);
    else std::memcpy(dst, pkt_src, len);
}

inline void emit_scaled_commit_out(const ShardECModel& model,
                                   const ShardECKernelTable& kt,
                                   void* base_ptr,
                                   size_t byte_off,
                                   const uint8_t* pkt_src,
                                   size_t len,
                                   uint32_t scale,
                                   bool is_xor,
                                   const ShardTailLayout* tail_tl) noexcept {
    uint8_t* dst = static_cast<uint8_t*>(base_ptr) + byte_off;
    if (tail_tl != nullptr) [[unlikely]] {
        alignas(64) uint8_t tmp_pkt[128];
        dispatch_scale_row(model, kt, tmp_pkt, pkt_src, len, scale, false);
        if (is_xor) xor_tail_out(dst, tmp_pkt, *tail_tl);
        else commit_tail_out(dst, tmp_pkt, *tail_tl);
        return;
    }
    dispatch_scale_row(model, kt, dst, pkt_src, len, scale, is_xor);
}

// ============================================================================
// Section 8: Per-Support Table Setup (`Overlay 3a` -> `Region A.support_tables`)
// ============================================================================

struct SupportState {
    bool     valid = false;
    bool     commit_tables_ready = false;  // True iff derivative/NW6/commit tables match current (m_D, m_P)
    bool     use_path_bc = false;
    bool     lr_has_clean_blk = false;
    bool     hr_nw6_active = false;
    bool     hr_nw6_tree_built = false;
    bool     hr_nw6_all_w_one = false;
    uint32_t lr_clean_blk = 0u;
    uint32_t m_D = 0u;
    uint32_t m_P = 0u;
    uint32_t hr_nw6_q_obs = 0u;
    uint32_t hr_nw6_num_nodes = 0u;
    uint32_t hr_nw6_max_live_rows = 0u;
    size_t   hr_nw6_tree_syms = 0u;
    size_t   hr_nw6_tree_bytes = 0u;
    size_t   hr_nw6_build_bytes = 0u;
    uint32_t* u_data = nullptr;   // sorted ascending in [0..K), inside support_slot2
    uint32_t* u_par = nullptr;    // sorted ascending in [0..R), inside support_slot2 + m_D
    uint32_t* r_solve = nullptr;  // first m_D clean parity rows (Path A), inside support_slot3
    uint8_t*  path_a_g_cache = nullptr;  // Optional persistent Region-A Mode-2 LCH G[r, 0..m_D) cache
    uint32_t  path_a_g_start = 0u;
};

// Build monic monomial polynomial P(x) = prod_{i=0..E-1} (x ^ roots[i]) into `out_cantor[0..dom_sz-1]`
// (converted to Cantor basis) + `out_lead_st` (= 1 iff E == dom_sz, so P(x) == s_d(x) ^ out_cantor(x)!).
// Truncates `monomial_to_cantor` to `next_pow2(E + 1)` when `E < dom_sz` (up to 1000x faster!),
// and aligns internal FFT scratch to 64B so `lch_fft_inplace_typed` uses full SIMD!
void build_monic_locator_cantor(const FieldOps& f,
                                const uint8_t* roots_buf,
                                uint32_t E,
                                uint32_t dom_sz,
                                uint8_t* scratch,
                                uint8_t* out_cantor,
                                uint8_t& out_lead_st,
                                const ShardECKernelTable* kt = nullptr,
                                PinnedThreadPool* pool = nullptr) noexcept {
    const size_t sb = f.sym_bytes;
    out_lead_st = 0u;
    parallel_memset_slab(out_cantor, static_cast<size_t>(dom_sz) * sb, pool);
    if (E == 0u) {
        f.store_sym(out_cantor, 0u, 1u);
        return;
    }

    // Small E <= 64: direct O(E^2) monic linear product!
    if (E <= 64u) {
        f.store_sym(out_cantor, 0u, 1u);
        uint32_t cur_deg = 0u;
        for (uint32_t i = 0u; i < E; ++i) {
            const uint32_t rt = f.load_sym(roots_buf, i);
            const uint32_t nxt_deg = cur_deg + 1u;
            if (nxt_deg == dom_sz) {
                out_lead_st = 1u;
                for (uint32_t k = dom_sz - 1u; k > 0u; --k) {
                    const uint32_t prev = f.load_sym(out_cantor, k - 1u);
                    const uint32_t cur = f.load_sym(out_cantor, k);
                    f.store_sym(out_cantor, k, prev ^ f.mul(cur, rt));
                }
                f.store_sym(out_cantor, 0u, f.mul(f.load_sym(out_cantor, 0u), rt));
            } else {
                f.store_sym(out_cantor, nxt_deg, 1u);
                for (uint32_t k = cur_deg; k > 0u; --k) {
                    const uint32_t prev = f.load_sym(out_cantor, k - 1u);
                    const uint32_t cur = f.load_sym(out_cantor, k);
                    f.store_sym(out_cantor, k, prev ^ f.mul(cur, rt));
                }
                f.store_sym(out_cantor, 0u, f.mul(f.load_sym(out_cantor, 0u), rt));
            }
            cur_deg = nxt_deg;
        }
        uint32_t m2c_sz = dom_sz;
        if (out_lead_st != 0u) {
            const uint32_t m = log2_pow2_u32(dom_sz);
            const LaurentShifts ls = LaurentShifts::compute(m);
            for (uint32_t j = 0u; j < ls.count; ++j) {
                const uint32_t deg_term = dom_sz - ls.shifts[j];
                f.xor_sym(out_cantor, deg_term, 1u);
            }
        } else {
            m2c_sz = std::min<uint32_t>(dom_sz, next_pow2_u32(E + 1u));
        }
        monomial_to_cantor_inplace_typed(f, out_cantor, m2c_sz);
        return;
    }

    // General O(E log^2 E) monic binary subproduct tree inside `scratch` (all FFT slots 64B-aligned!).
    const uint32_t s_tree = next_pow2_u32(E);
    const size_t buf_stride = ((static_cast<size_t>(s_tree + 1u) * sb) + size_t{63u}) & ~size_t{63u};
    const size_t fft_stride = ((static_cast<size_t>(s_tree) * sb) + size_t{63u}) & ~size_t{63u};
    uint8_t* cur_buf = scratch;
    uint8_t* nxt_buf = cur_buf + buf_stride;
    uint8_t* ea = nxt_buf + buf_stride;
    uint8_t* eb = ea + fft_stride;

    std::memcpy(cur_buf, roots_buf, static_cast<size_t>(E) * sb);

    uint32_t cur_cnt = E;
    uint32_t reg_deg = 1u;
    uint32_t last_deg = 1u;

    while (cur_cnt > 1u) {
        const uint32_t pairs = cur_cnt >> 1u;
        for (uint32_t p = 0u; p < pairs; ++p) {
            const uint32_t da = reg_deg;
            const uint32_t db = (2u * p + 1u == cur_cnt - 1u) ? last_deg : reg_deg;
            const uint32_t dc = da + db;
            const uint8_t* pa = cur_buf + static_cast<size_t>(2u * p) * reg_deg * sb;
            const uint8_t* pb = cur_buf + static_cast<size_t>(2u * p + 1u) * reg_deg * sb;
            uint8_t* pc = nxt_buf + static_cast<size_t>(p) * (2u * reg_deg) * sb;

            std::memset(pc, 0, static_cast<size_t>(dc) * sb);
            for (uint32_t i = 0u; i < da; ++i) f.xor_sym(pc, i + db, f.load_sym(pa, i));
            for (uint32_t j = 0u; j < db; ++j) f.xor_sym(pc, j + da, f.load_sym(pb, j));

            if (da <= 16u || db <= 16u || dc <= 32u) {
                for (uint32_t i = 0u; i < da; ++i) {
                    const uint32_t ai = f.load_sym(pa, i);
                    if (ai == 0u) continue;
                    for (uint32_t j = 0u; j < db; ++j) {
                        const uint32_t bj = f.load_sym(pb, j);
                        if (bj != 0u) f.xor_sym(pc, i + j, f.mul(ai, bj));
                    }
                }
            } else {
                const uint32_t sz = next_pow2_u32(dc - 1u);
                const uint32_t dim = log2_pow2_u32(sz);
                std::memcpy(ea, pa, static_cast<size_t>(da) * sb);
                if (sz > da) std::memset(ea + static_cast<size_t>(da) * sb, 0, static_cast<size_t>(sz - da) * sb);
                monomial_to_cantor_inplace_typed(f, ea, sz, kt, pool);
                run_fast_cantor_fft_leaf(f, dim, 0u, ea, kt, pool, false);

                std::memcpy(eb, pb, static_cast<size_t>(db) * sb);
                if (sz > db) std::memset(eb + static_cast<size_t>(db) * sb, 0, static_cast<size_t>(sz - db) * sb);
                monomial_to_cantor_inplace_typed(f, eb, sz, kt, pool);
                run_fast_cantor_fft_leaf(f, dim, 0u, eb, kt, pool, false);

                pointwise_mul_inplace_typed(f, ea, eb, sz, kt, pool);
                run_fast_cantor_fft_leaf(f, dim, 0u, ea, kt, pool, true);
                cantor_to_monomial_inplace_typed(f, ea, sz, kt, pool);
                for (uint32_t k = 0u; k < dc - 1u; ++k) {
                    const uint32_t v = f.load_sym(ea, k);
                    if (v != 0u) f.xor_sym(pc, k, v);
                }
            }
        }
        if ((cur_cnt & 1u) != 0u) {
            const uint8_t* src_last = cur_buf + static_cast<size_t>(cur_cnt - 1u) * reg_deg * sb;
            uint8_t* dst_last = nxt_buf + static_cast<size_t>(pairs) * (2u * reg_deg) * sb;
            std::memcpy(dst_last, src_last, static_cast<size_t>(last_deg) * sb);
        }
        std::memcpy(cur_buf, nxt_buf, static_cast<size_t>(E) * sb);
        last_deg = ((cur_cnt & 1u) == 0u) ? (reg_deg + last_deg) : last_deg;
        reg_deg <<= 1u;
        cur_cnt = (cur_cnt + 1u) >> 1u;
    }

    // Final monic polynomial is x^E + cur_buf[0..E-1]!
    std::memcpy(out_cantor, cur_buf, static_cast<size_t>(E) * sb);
    uint32_t m2c_sz = dom_sz;
    if (E == dom_sz) {
        out_lead_st = 1u;
        const uint32_t m = log2_pow2_u32(dom_sz);
        const LaurentShifts ls = LaurentShifts::compute(m);
        for (uint32_t j = 0u; j < ls.count; ++j) {
            const uint32_t deg_term = dom_sz - ls.shifts[j];
            f.xor_sym(out_cantor, deg_term, 1u);
        }
    } else {
        f.store_sym(out_cantor, E, 1u);
        m2c_sz = std::min<uint32_t>(dom_sz, next_pow2_u32(E + 1u));
    }
    monomial_to_cantor_inplace_typed(f, out_cantor, m2c_sz, kt, pool);
}

// Build persistent NW-6 tree at `tree_base[0..tree_bytes)` using temporary `build_base[0..build_bytes)`.
CHEETAH_NOINLINE bool nw6_build_tree(const ShardECModel& model,
                                     const ShardECKernelTable& kt,
                                     const SupportState& sup,
                                     uint8_t* tree_base,
                                     size_t tree_bytes,
                                     uint8_t* build_base,
                                     size_t build_bytes,
                                     Nw6TreeView& out_tv) noexcept {
    const FieldOps& f = model.f;
    const size_t sb = f.sym_bytes;
    const uint32_t m_D = sup.m_D;
    const uint32_t m_P = sup.m_P;
    const uint32_t R = model.R;

    if (!nw6_carve_tree_view(tree_base, tree_bytes, m_D, sup.hr_nw6_q_obs,
                             sup.hr_nw6_num_nodes, sup.hr_nw6_tree_syms,
                             sup.hr_nw6_max_live_rows, sb, out_tv)) {
        return false;
    }
    const uint32_t q_obs = out_tv.q_obs;

    // Carve temporary build scratch
    const size_t max_qm = std::max<size_t>(q_obs, m_D);
    const size_t p_stack_syms = static_cast<size_t>(2u) * q_obs +
                                static_cast<size_t>(4u) * next_pow2_u32(m_D) + size_t{64u};
    CheckedWorkspaceLayout bl(build_base, build_bytes);
    uint8_t*  comp_roots = bl.alloc_bytes(static_cast<size_t>(q_obs) * sb);
    uint8_t*  comp_poly  = bl.alloc_bytes((static_cast<size_t>(q_obs) + 1u) * sb);
    uint8_t*  loc_scr    = bl.alloc_bytes((static_cast<size_t>(5u) * q_obs + size_t{128u}) * sb);
    uint8_t*  p_stack    = bl.alloc_bytes(p_stack_syms * sb);
    uint8_t*  scal_work  = bl.alloc_bytes(static_cast<size_t>(out_tv.max_live_rows) * sb);
    uint32_t* u_x        = bl.alloc_array<uint32_t>(max_qm);
    uint32_t* u_tf       = bl.alloc_array<uint32_t>(max_qm);
    uint32_t* b_vals     = bl.alloc_array<uint32_t>(max_qm);
    uint32_t* b_invs     = bl.alloc_array<uint32_t>(max_qm);
    uint32_t* b_scr      = bl.alloc_array<uint32_t>(max_qm);
    uint32_t* z0_out     = bl.alloc_array<uint32_t>(max_qm);
    if (bl.overflow) return false;

    // 1. Collect B0 = first m_D clean parity rows in [0, R) \ u_par.
    uint32_t b_cnt = 0u;
    uint32_t up_i = 0u;
    for (uint32_t r = 0u; r < R && b_cnt < m_D; ++r) {
        if (up_i < m_P && sup.u_par[up_i] == r) {
            ++up_i;
            continue;
        }
        out_tv.b0_rows[b_cnt++] = r;
    }
    if (b_cnt != m_D) return false;

    // 2. Precompute target coordinates `u_x` and target factors `u_tf` for ALL m_D targets.
    model.prepare_lch_target_factors(sup.u_data, m_D, u_x, u_tf);

    // 3. Build binary spectral tree bottom-up, obtaining `root_P[0..q_obs)` in `p_stack`.
    uint8_t* root_p = p_stack;
    uint8_t* child_stack = p_stack + static_cast<size_t>(q_obs) * sb;
    uint32_t node_cursor = 0u;
    uint32_t sym_cursor = 0u;
    (void)nw6_build_node_rec(f, kt, u_x, 0u, m_D, q_obs, out_tv,
                             node_cursor, sym_cursor, child_stack, root_p);

    // 4. Compute C(w_r) = 1 / D'(w_r) for all r in B0 (and w_obs[r] = C(w_r) / row_factor(r)).
    const uint32_t comp_cnt = q_obs - m_D;
    if (comp_cnt > 0u) {
        uint32_t cc = 0u;
        uint32_t bi = 0u;
        for (uint32_t u = 0u; u < q_obs; ++u) {
            if (bi < m_D && out_tv.b0_rows[bi] == u) {
                ++bi;
                continue;
            }
            f.store_sym(comp_roots, cc++, cantor_point(f.bits, u));
        }
        uint8_t lead_unused = 0u;
        build_monic_locator_cantor(f, comp_roots, comp_cnt, q_obs,
                                   loc_scr, comp_poly, lead_unused, &kt, nullptr);
        const uint32_t q_dim = log2_pow2_u32(q_obs);
        if (q_dim > 0u) {
            nw6_scalar_sub_fft(f, kt, comp_poly, q_dim, 0u, false);
        }
    }

    std::memset(out_tv.w_obs, 0, static_cast<size_t>(q_obs) * sb);
    bool all_one = true;
    if (!model.desc.has_spillover) {
        for (uint32_t i = 0u; i < m_D; ++i) {
            const uint32_t r = out_tv.b0_rows[i];
            const uint32_t cr = (comp_cnt == 0u) ? 1u : f.load_sym(comp_poly, r);
            if (cr == 0u) return false;
            f.store_sym(out_tv.w_obs, r, cr);
            if (cr != 1u) all_one = false;
        }
    } else {
        for (uint32_t i = 0u; i < m_D; ++i) {
            b_vals[i] = model.lch_row_factor(out_tv.b0_rows[i]);
            if (b_vals[i] == 0u) return false;
        }
        f.batch_inv(b_vals, b_invs, b_scr, m_D);
        for (uint32_t i = 0u; i < m_D; ++i) {
            const uint32_t r = out_tv.b0_rows[i];
            const uint32_t cr = (comp_cnt == 0u) ? 1u : f.load_sym(comp_poly, r);
            const uint32_t wr = f.mul(cr, b_invs[i]);
            if (wr == 0u) return false;
            f.store_sym(out_tv.w_obs, r, wr);
            if (wr != 1u) all_one = false;
        }
    }
    out_tv.all_w_obs_one = all_one;

    // 5. One-column char-2 derivative normalization (§3C.4):
    //      eta0[r] = sqrt(C(w_r) / P(w_r)) for r in B0, 0 elsewhere
    //      => (U^T eta0)[i]^2 == P'(x_i) / D(x_i)
    //      => post_scale[i] = 1 / (target_factor[i] * Z0[i]^2)!
    for (uint32_t i = 0u; i < m_D; ++i) {
        b_vals[i] = f.load_sym(root_p, out_tv.b0_rows[i]);
        if (b_vals[i] == 0u) return false;
    }
    f.batch_inv(b_vals, b_invs, b_scr, m_D);

    uint8_t* eta0 = scal_work;
    std::memset(eta0, 0, static_cast<size_t>(q_obs) * sb);
    for (uint32_t i = 0u; i < m_D; ++i) {
        const uint32_t r = out_tv.b0_rows[i];
        const uint32_t cr = (comp_cnt == 0u) ? 1u : f.load_sym(comp_poly, r);
        f.store_sym(eta0, r, f.sqrt(f.mul(cr, b_invs[i])));
    }
    nw6_apply_ut_scalar_rec(f, kt, out_tv, 0, eta0, eta0 + static_cast<size_t>(q_obs) * sb, z0_out);

    for (uint32_t i = 0u; i < m_D; ++i) {
        const uint32_t den = f.mul(u_tf[i], f.sq(z0_out[i]));
        if (den == 0u) return false;
        b_vals[i] = den;
    }
    f.batch_inv(b_vals, b_invs, b_scr, m_D);
    for (uint32_t i = 0u; i < m_D; ++i) {
        f.store_sym(out_tv.post_scale, i, b_invs[i]);
    }
    // Fold `post_scale[nd.lo + i]` directly into leaf matrices `W[i][b]` ONCE (0 leaf muls per chunk!).
    for (uint32_t ni = 0u; ni < out_tv.num_nodes; ++ni) {
        const Nw6Node& nd = out_tv.nodes[ni];
        if (nd.left >= 0) continue;
        uint8_t* w_tbl = out_tv.tree_syms + static_cast<size_t>(nd.tbl_off) * sb;
        for (uint32_t i = 0u; i < nd.cnt; ++i) {
            const uint32_t ps = b_invs[nd.lo + i];
            for (uint32_t b = 0u; b < nd.grid_sz; ++b) {
                const size_t idx = static_cast<size_t>(i) * nd.grid_sz + b;
                const uint32_t wv = f.load_sym(w_tbl, idx);
                f.store_sym(w_tbl, idx, (wv == 0u) ? 0u : f.mul(wv, ps));
            }
        }
    }
    return true;
}

// Vector-slab recursive `U^T` evaluation on `chunk_len` bytes, emitting directly into `orig`/`rec_orig`!
void nw6_apply_ut_vec_rec(const ShardECModel& model,
                          const ShardECKernelTable& kt,
                          const Nw6TreeView& tv,
                          const SupportState& sup,
                          int32_t node_idx,
                          const uint8_t* eta_in,
                          uint8_t* work_top,
                          size_t chunk_len,
                          size_t chunk_abs,
                          void* const* orig_shards,
                          void* const* rec_orig,
                          const ShardTailLayout* tail_tl = nullptr) noexcept {
    const FieldOps& f = model.f;
    const size_t sb = f.sym_bytes;
    const Nw6Node& nd = tv.nodes[node_idx];
    const uint32_t g = nd.grid_sz;

    if (nd.left < 0) {
        const uint8_t* w_tbl = tv.tree_syms + static_cast<size_t>(nd.tbl_off) * sb;
        uint32_t i = 0u;
        while (i < nd.cnt) {
            if (tail_tl == nullptr && i + 4u <= nd.cnt) {
                const uint32_t d0 = sup.u_data[nd.lo + i + 0u];
                const uint32_t d1 = sup.u_data[nd.lo + i + 1u];
                const uint32_t d2 = sup.u_data[nd.lo + i + 2u];
                const uint32_t d3 = sup.u_data[nd.lo + i + 3u];
                const bool all_present = (orig_shards[d0] != nullptr) && (orig_shards[d1] != nullptr) &&
                                         (orig_shards[d2] != nullptr) && (orig_shards[d3] != nullptr);
                const bool all_erased = (orig_shards[d0] == nullptr) && (orig_shards[d1] == nullptr) &&
                                        (orig_shards[d2] == nullptr) && (orig_shards[d3] == nullptr);
                if (all_present) {
                    uint8_t* dsts[4] = {
                        static_cast<uint8_t*>(orig_shards[d0]) + chunk_abs,
                        static_cast<uint8_t*>(orig_shards[d1]) + chunk_abs,
                        static_cast<uint8_t*>(orig_shards[d2]) + chunk_abs,
                        static_cast<uint8_t*>(orig_shards[d3]) + chunk_abs
                    };
                    for (uint32_t b = 0u; b < g; ++b) {
                        const uint32_t cs[4] = {
                            f.load_sym(w_tbl, static_cast<size_t>(i + 0u) * g + b),
                            f.load_sym(w_tbl, static_cast<size_t>(i + 1u) * g + b),
                            f.load_sym(w_tbl, static_cast<size_t>(i + 2u) * g + b),
                            f.load_sym(w_tbl, static_cast<size_t>(i + 3u) * g + b)
                        };
                        if ((cs[0] | cs[1] | cs[2] | cs[3]) == 0u) continue;
                        dispatch_scale4_row(model, kt, dsts, cs, 4u,
                                            eta_in + static_cast<size_t>(b) * chunk_len,
                                            chunk_len, /*xor_acc=*/true);
                    }
                    i += 4u;
                    continue;
                }
                if (all_erased) {
                    uint8_t* dsts[4] = {
                        static_cast<uint8_t*>(rec_orig[d0]) + chunk_abs,
                        static_cast<uint8_t*>(rec_orig[d1]) + chunk_abs,
                        static_cast<uint8_t*>(rec_orig[d2]) + chunk_abs,
                        static_cast<uint8_t*>(rec_orig[d3]) + chunk_abs
                    };
                    if (g == 0u) {
                        for (uint32_t k = 0u; k < 4u; ++k) std::memset(dsts[k], 0, chunk_len);
                    } else {
                        for (uint32_t b = 0u; b < g; ++b) {
                            const uint32_t cs[4] = {
                                f.load_sym(w_tbl, static_cast<size_t>(i + 0u) * g + b),
                                f.load_sym(w_tbl, static_cast<size_t>(i + 1u) * g + b),
                                f.load_sym(w_tbl, static_cast<size_t>(i + 2u) * g + b),
                                f.load_sym(w_tbl, static_cast<size_t>(i + 3u) * g + b)
                            };
                            if (b > 0u && (cs[0] | cs[1] | cs[2] | cs[3]) == 0u) continue;
                            dispatch_scale4_row(model, kt, dsts, cs, 4u,
                                                eta_in + static_cast<size_t>(b) * chunk_len,
                                                chunk_len, /*xor_acc=*/(b > 0u));
                        }
                    }
                    i += 4u;
                    continue;
                }
            }
            const uint32_t u_pos = nd.lo + i;
            const uint32_t d = sup.u_data[u_pos];
            if (tail_tl != nullptr) [[unlikely]] {
                alignas(64) uint8_t pkt_acc[128];
                bool first = true;
                for (uint32_t b = 0u; b < g; ++b) {
                    const uint32_t coef = f.load_sym(w_tbl, static_cast<size_t>(i) * g + b);
                    if (coef == 0u) continue;
                    dispatch_scale_row(model, kt, pkt_acc, eta_in + static_cast<size_t>(b) * chunk_len,
                                       chunk_len, coef, !first);
                    first = false;
                }
                if (first) std::memset(pkt_acc, 0, chunk_len);
                emit_commit_out(orig_shards[d] ? orig_shards[d] : rec_orig[d], chunk_abs,
                                pkt_acc, chunk_len, orig_shards[d] != nullptr, kt, tail_tl);
            } else if (orig_shards[d] != nullptr) {
                uint8_t* dst = static_cast<uint8_t*>(orig_shards[d]) + chunk_abs;
                for (uint32_t b = 0u; b < g; ++b) {
                    const uint32_t coef = f.load_sym(w_tbl, static_cast<size_t>(i) * g + b);
                    if (coef == 0u) continue;
                    dispatch_scale_row(model, kt, dst, eta_in + static_cast<size_t>(b) * chunk_len,
                                       chunk_len, coef, /*xor_acc=*/true);
                }
            } else {
                uint8_t* dst = static_cast<uint8_t*>(rec_orig[d]) + chunk_abs;
                bool first = true;
                for (uint32_t b = 0u; b < g; ++b) {
                    const uint32_t coef = f.load_sym(w_tbl, static_cast<size_t>(i) * g + b);
                    if (coef == 0u) continue;
                    dispatch_scale_row(model, kt, dst, eta_in + static_cast<size_t>(b) * chunk_len,
                                       chunk_len, coef, !first);
                    first = false;
                }
                if (first) std::memset(dst, 0, chunk_len);
            }
            ++i;
        }
        return;
    }

    const uint8_t* pl_big = tv.tree_syms + static_cast<size_t>(nd.tbl_off) * sb;
    const uint8_t* pr_big = pl_big + static_cast<size_t>(g) * sb;

    auto scale_copy = [&](uint8_t* dst, const uint8_t* src, uint32_t coef) noexcept {
        if (coef == 0u) {
            std::memset(dst, 0, chunk_len);
        } else if (coef == 1u) {
            std::memcpy(dst, src, chunk_len);
        } else {
            dispatch_scale_row(model, kt, dst, src, chunk_len, coef, false);
        }
    };

    auto run_child = [&](int32_t ch_idx, const uint8_t* p_sib) noexcept {
        const uint32_t f_ch = tv.nodes[ch_idx].grid_sz;
        const size_t f_bytes = static_cast<size_t>(f_ch) * chunk_len;
        uint8_t* eta_ch = work_top;
        for (uint32_t i = 0u; i < f_ch; ++i) {
            scale_copy(eta_ch + static_cast<size_t>(i) * chunk_len,
                       eta_in + static_cast<size_t>(i) * chunk_len,
                       f.load_sym(p_sib, i));
        }
        const uint32_t c = g / f_ch;
        if (c > 1u) {
            const uint32_t d_ch = log2_pow2_u32(f_ch);
            uint8_t* tmp = eta_ch + f_bytes;
            if (c == 2u) {
                for (uint32_t i = 0u; i < f_ch; ++i) {
                    scale_copy(tmp + static_cast<size_t>(i) * chunk_len,
                               eta_in + static_cast<size_t>(f_ch + i) * chunk_len,
                               f.load_sym(p_sib, f_ch + i));
                }
                if (d_ch > 0u) {
                    slab_lch_sub_fft(model, kt, tmp, d_ch, cantor_point(f.bits, f_ch), chunk_len, true);
                    slab_lch_sub_fft(model, kt, tmp, d_ch, 0u, chunk_len, false);
                }
                kt.mem_xor(eta_ch, tmp, f_bytes);
            } else {
                uint8_t* acc = tmp + f_bytes;
                std::memset(acc, 0, f_bytes);
                for (uint32_t k = 1u; k < c; ++k) {
                    const uint32_t base = k * f_ch;
                    for (uint32_t i = 0u; i < f_ch; ++i) {
                        scale_copy(tmp + static_cast<size_t>(i) * chunk_len,
                                   eta_in + static_cast<size_t>(base + i) * chunk_len,
                                   f.load_sym(p_sib, base + i));
                    }
                    if (d_ch > 0u) {
                        slab_lch_sub_fft(model, kt, tmp, d_ch, cantor_point(f.bits, base), chunk_len, true);
                    }
                    kt.mem_xor(acc, tmp, f_bytes);
                }
                if (d_ch > 0u) {
                    slab_lch_sub_fft(model, kt, acc, d_ch, 0u, chunk_len, false);
                }
                kt.mem_xor(eta_ch, acc, f_bytes);
            }
        }
        nw6_apply_ut_vec_rec(model, kt, tv, sup, ch_idx, eta_ch, eta_ch + f_bytes,
                             chunk_len, chunk_abs, orig_shards, rec_orig, tail_tl);
    };

    run_child(nd.left, pr_big);
    run_child(nd.right, pl_big);
}

// Exact O(n^2) Normalized Cauchy Matrix Inverse for DirectGF8/DirectGF16:
//   M[a, b] = u_a * v_b / (x_a ^ y_b) with x_a = K + r_solve[a], y_b = u_data[b],
//   u_a = x_a / K, v_b = K ^ y_b  =>  M_inv[b, a] = (A_b / v_b) * (B_a / u_a) / (x_a ^ y_b).
// Requires `scratch` >= 2 * n * sb bytes (`ov3a_direct_m` has >= n * n * sb bytes for n >= 2!).
bool cauchy_invert_direct(const ShardECModel& model,
                          const uint32_t* r_solve,
                          const uint32_t* u_data,
                          uint32_t n,
                          uint8_t* scratch,
                          uint8_t* mat_inv,
                          PinnedThreadPool* pool) noexcept {
    const FieldOps& f = model.f;
    const size_t sb = f.sym_bytes;
    const uint32_t K = model.K;
    const uint32_t inv_K = f.inv(K);
    uint8_t* a_sc = scratch;
    uint8_t* b_sc = scratch + static_cast<size_t>(n) * sb;

    parallel_for_u32(n, 32u, static_cast<size_t>(n) * 4u, pool, [&](uint32_t b_lo, uint32_t b_hi) noexcept {
        for (uint32_t b = b_lo; b < b_hi; ++b) {
            const uint32_t yb = u_data[b];
            uint32_t num = 1u;
            uint32_t den = K ^ yb;  // v_b
            for (uint32_t k = 0u; k < n; ++k) {
                num = f.mul(num, yb ^ (K + r_solve[k]));
                if (k != b) den = f.mul(den, yb ^ u_data[k]);
            }
            f.store_sym(a_sc, b, f.div(num, den));
        }
    });

    parallel_for_u32(n, 32u, static_cast<size_t>(n) * 4u, pool, [&](uint32_t a_lo, uint32_t a_hi) noexcept {
        for (uint32_t a = a_lo; a < a_hi; ++a) {
            const uint32_t xa = K + r_solve[a];
            uint32_t num = 1u;
            uint32_t den = f.mul(xa, inv_K);  // u_a
            for (uint32_t k = 0u; k < n; ++k) {
                num = f.mul(num, xa ^ u_data[k]);
                if (k != a) den = f.mul(den, xa ^ (K + r_solve[k]));
            }
            f.store_sym(b_sc, a, f.div(num, den));
        }
    });

    parallel_for_u32(n, 16u, static_cast<size_t>(n) * 8u, pool, [&](uint32_t b_lo, uint32_t b_hi) noexcept {
        // Each batch fills diffs[0..cnt), then batch_inv writes the same
        // prefix of invs and scr before any of their elements are read.
        std::array<uint32_t, 64> diffs, invs, scr;
        for (uint32_t b = b_lo; b < b_hi; ++b) {
            const uint32_t yb = u_data[b];
            const uint32_t ab = f.load_sym(a_sc, b);
            for (uint32_t a0 = 0u; a0 < n; a0 += 64u) {
                const uint32_t cnt = std::min<uint32_t>(64u, n - a0);
                for (uint32_t i = 0u; i < cnt; ++i) {
                    diffs[i] = (K + r_solve[a0 + i]) ^ yb;
                }
                f.batch_inv(diffs.data(), invs.data(), scr.data(), cnt);
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const uint32_t ba = f.load_sym(b_sc, a0 + i);
                    f.store_sym(mat_inv, static_cast<size_t>(b) * n + a0 + i,
                                f.mul(f.mul(ab, ba), invs[i]));
                }
            }
        }
    });
    return true;
}

// Gauss-Jordan matrix inversion of `m_D x m_D` matrix `M` -> `M_inv` (0 heap allocations!).
bool gauss_jordan_invert(const FieldOps& f,
                         uint8_t* mat_m,
                         uint8_t* mat_inv,
                         uint32_t n) noexcept {
    const size_t sb = f.sym_bytes;
    std::memset(mat_inv, 0, static_cast<size_t>(n) * n * sb);
    for (uint32_t i = 0u; i < n; ++i) {
        f.store_sym(mat_inv, static_cast<size_t>(i) * n + i, 1u);
    }
    for (uint32_t col = 0u; col < n; ++col) {
        uint32_t piv = col;
        while (piv < n && f.load_sym(mat_m, static_cast<size_t>(piv) * n + col) == 0u) ++piv;
        if (piv == n) return false;
        if (piv != col) {
            for (uint32_t j = 0u; j < n; ++j) {
                const uint32_t am = f.load_sym(mat_m, static_cast<size_t>(col) * n + j);
                const uint32_t bm = f.load_sym(mat_m, static_cast<size_t>(piv) * n + j);
                f.store_sym(mat_m, static_cast<size_t>(col) * n + j, bm);
                f.store_sym(mat_m, static_cast<size_t>(piv) * n + j, am);
                const uint32_t ai = f.load_sym(mat_inv, static_cast<size_t>(col) * n + j);
                const uint32_t bi = f.load_sym(mat_inv, static_cast<size_t>(piv) * n + j);
                f.store_sym(mat_inv, static_cast<size_t>(col) * n + j, bi);
                f.store_sym(mat_inv, static_cast<size_t>(piv) * n + j, ai);
            }
        }
        const uint32_t inv_p = f.inv(f.load_sym(mat_m, static_cast<size_t>(col) * n + col));
        if (inv_p != 1u) {
            for (uint32_t j = 0u; j < n; ++j) {
                f.store_sym(mat_m, static_cast<size_t>(col) * n + j,
                            f.mul(f.load_sym(mat_m, static_cast<size_t>(col) * n + j), inv_p));
                f.store_sym(mat_inv, static_cast<size_t>(col) * n + j,
                            f.mul(f.load_sym(mat_inv, static_cast<size_t>(col) * n + j), inv_p));
            }
        }
        for (uint32_t row = 0u; row < n; ++row) {
            if (row == col) continue;
            const uint32_t factor = f.load_sym(mat_m, static_cast<size_t>(row) * n + col);
            if (factor == 0u) continue;
            for (uint32_t j = col; j < n; ++j) {
                const uint32_t v = f.load_sym(mat_m, static_cast<size_t>(col) * n + j);
                if (v != 0u) {
                    f.xor_sym(mat_m, static_cast<size_t>(row) * n + j, f.mul(factor, v));
                }
            }
            for (uint32_t j = 0u; j < n; ++j) {
                const uint32_t v = f.load_sym(mat_inv, static_cast<size_t>(col) * n + j);
                if (v != 0u) {
                    f.xor_sym(mat_inv, static_cast<size_t>(row) * n + j, f.mul(factor, v));
                }
            }
        }
    }
    return true;
}

// Prepare per-support tables ONCE in Region A (`support_tables` + `hr_blk_meta`) using `Overlay 3a`.
// When `lam_par_only == true` on High-Rate Path B, builds ONLY `lam_par[0..R-1]` for exact
// verification + live residual discovery and sets `sup.commit_tables_ready = false` so derivative
// FFTs / NW-6 setup are deferred until discovery converges!
bool prepare_support_tables(const ShardECModel& model,
                            const ShardECKernelTable& kt,
                            ShardECWorkView& ws,
                            const uint32_t* erased_d,
                            uint32_t s_D,
                            const uint32_t* erased_p,
                            uint32_t s_P,
                            const uint32_t* cand_err,
                            uint32_t e_cnt,
                            SupportState& sup,
                            PinnedThreadPool* pool,
                            const uint8_t* cached_monic_lam = nullptr,
                            uint32_t cached_monic_deg = 0u,
                            bool lam_par_only = false) noexcept {
    const FieldOps& f = model.f;
    const size_t sb = f.sym_bytes;
    const uint32_t K = model.K;
    const uint32_t R = model.R;

    // Build sorted `u_data` and sorted `u_par` in `support_slot2`!
    uint32_t* u_data = ws.support_slot2;
    uint32_t m_D = 0u;
    for (uint32_t i = 0u; i < s_D; ++i) u_data[m_D++] = erased_d[i];
    for (uint32_t i = 0u; i < e_cnt; ++i) {
        if (cand_err[i] < K) u_data[m_D++] = cand_err[i];
    }
    sort_u32_iterative(u_data, m_D);

    uint32_t* u_par = ws.support_slot2 + m_D;
    uint32_t m_P = 0u;
    for (uint32_t i = 0u; i < s_P; ++i) u_par[m_P++] = erased_p[i];
    for (uint32_t i = 0u; i < e_cnt; ++i) {
        if (cand_err[i] >= K) u_par[m_P++] = cand_err[i] - K;
    }
    sort_u32_iterative(u_par, m_P);

    if (m_D + m_P > R) return false;

    sup.valid = true;
    sup.commit_tables_ready = false;
    sup.m_D = m_D;
    sup.m_P = m_P;
    sup.u_data = u_data;
    sup.u_par = u_par;
    sup.r_solve = ws.support_slot3;
    sup.lr_has_clean_blk = false;
    sup.lr_clean_blk = 0u;
    sup.path_a_g_cache = nullptr;
    sup.path_a_g_start = 0u;

    // Unconditional Path A cap: kPathAMaxTargets = 16 on ALL LCH codecs
    sup.use_path_bc = (!model.is_direct && m_D > kPathAMaxTargets);

    if (!sup.use_path_bc) {
        if (m_D == 0u) {
            sup.commit_tables_ready = true;
            return true;
        }
        // Collect first `m_D` clean parity rows into `sup.r_solve[0..m_D-1]`
        uint32_t rs_cnt = 0u;
        uint32_t up_i = 0u;
        for (uint32_t r = 0u; r < R && rs_cnt < m_D; ++r) {
            if (up_i < m_P && u_par[up_i] == r) {
                ++up_i;
                continue;
            }
            sup.r_solve[rs_cnt++] = r;
        }
        if (rs_cnt < m_D) return false;

        if (m_D == 1u) {
            const uint32_t g00 = model.g_entry(sup.r_solve[0], u_data[0]);
            if (g00 == 0u) return false;
            f.store_sym(ws.support_tables, 0u, f.inv(g00));
        } else if (model.is_direct && !model.desc.is_raid5 && !model.desc.is_raid6 && m_D > 4u) {
            // O(m_D^2) exact normalized Cauchy inverse for DirectGF8 (R>=3) & DirectGF16 (R>=2)!
            if (!cauchy_invert_direct(model, sup.r_solve, u_data, m_D,
                                      ws.ov3a_direct_m, ws.support_tables, pool)) {
                return false;
            }
        } else {
            // Build M[a][b] = G[r_solve[a], u_data[b]] and invert into Region A.support_tables!
            alignas(64) uint8_t stack_m[16u * 16u * 4u];  // 1 KiB stack for LCH (m_D <= 16!)
            uint8_t* mat_m = model.is_direct ? ws.ov3a_direct_m : stack_m;
            for (uint32_t a = 0u; a < m_D; ++a) {
                for (uint32_t b = 0u; b < m_D; ++b) {
                    f.store_sym(mat_m, static_cast<size_t>(a) * m_D + b,
                                model.g_entry(sup.r_solve[a], u_data[b]));
                }
            }
            if (!gauss_jordan_invert(f, mat_m, ws.support_tables, m_D)) return false;
        }

        // Mode-2 Path-A persistent Region-A `G[r, 0..m_D)` cache (ZERO overlay collision, 0 extra WS!):
        // Uses ONLY unused persistent Region-A space (`support_tables` tail or unused `hr_blk_items`).
        if (!ws.part.is_mode1 && !model.is_direct && R > m_D + m_P) {
            const uint32_t check_start = sup.r_solve[m_D - 1u] + 1u;
            const uint32_t check_cnt = (R > check_start) ? (R - check_start) : 0u;
            size_t m_inv_al = 0u;
            size_t need_g_bytes = 0u;
            if (check_cnt > 0u &&
                checked_align64_sz(static_cast<size_t>(m_D) * m_D * sb, m_inv_al) &&
                checked_mul_sz(check_cnt, static_cast<size_t>(m_D) * sb, need_g_bytes)) {
                uint8_t* g_cache = nullptr;
                if (ws.support_tables_bytes >= m_inv_al &&
                    need_g_bytes <= (ws.support_tables_bytes - m_inv_al)) {
                    g_cache = ws.support_tables + m_inv_al;
                } else if (ws.hr_blk_items != nullptr && need_g_bytes <= ws.hr_blk_items_bytes) {
                    g_cache = reinterpret_cast<uint8_t*>(ws.hr_blk_items);
                }
                if (g_cache != nullptr) {
                    std::array<uint32_t, kPathAMaxTargets> cached_ad{};
                    std::array<uint32_t, kPathAMaxTargets> cached_tf{};
                    model.prepare_lch_target_factors(u_data, m_D, cached_ad.data(), cached_tf.data());
                    const bool have_mini = model.has_plan_mini_tables();
                    const bool lch_need_rf_inv = model.desc.has_spillover && !model.desc.is_highrate;

                    parallel_for_u32(check_cnt, 128u, static_cast<size_t>(m_D) * 32u, pool,
                                     [&](uint32_t off_lo, uint32_t off_hi) noexcept {
                        constexpr uint32_t kRowBatch = 32u;
                        std::array<uint32_t, kRowBatch> b_rows{};
                        std::array<uint32_t, kRowBatch> b_rf_num{};
                        std::array<uint32_t, kRowBatch * (kPathAMaxTargets + 1u)> b_vals{};
                        std::array<uint32_t, kRowBatch * (kPathAMaxTargets + 1u)> b_invs{};
                        std::array<uint32_t, kRowBatch * (kPathAMaxTargets + 1u)> b_scr{};

                        const uint32_t r_lo = check_start + off_lo;
                        const uint32_t r_hi = check_start + off_hi;
                        uint32_t up_loc = static_cast<uint32_t>(
                            std::lower_bound(u_par, u_par + m_P, r_lo) - u_par);
                        uint32_t r = r_lo;
                        while (r < r_hi) {
                            uint32_t cnt = 0u;
                            while (r < r_hi && cnt < kRowBatch) {
                                if (up_loc < m_P && u_par[up_loc] == r) {
                                    ++up_loc;
                                    ++r;
                                    continue;
                                }
                                b_rows[cnt] = r;
                                const uint32_t ar = model.alpha_of(model.K + r);
                                for (uint32_t b = 0u; b < m_D; ++b) {
                                    b_vals[cnt * m_D + b] = ar ^ cached_ad[b];
                                }
                                if (!model.desc.has_spillover) {
                                    if (model.desc.is_highrate) {
                                        b_rf_num[cnt] = 1u;
                                    } else {
                                        const uint32_t blk = model.parity_coord(r) / model.T;
                                        b_rf_num[cnt] = eval_cantor_s_k(
                                            f, model.t_dim, cantor_point(f.bits, blk * model.T));
                                    }
                                } else if (model.desc.is_highrate) {
                                    b_rf_num[cnt] = have_mini ? model.mini_inv_lam_d_at(r)
                                                              : model.qd_di.eval_cantor(f, r, false);
                                }
                                ++cnt;
                                ++r;
                            }
                            if (cnt == 0u) break;
                            size_t tot_inv = static_cast<size_t>(cnt) * m_D;
                            if (lch_need_rf_inv) {
                                for (uint32_t i = 0u; i < cnt; ++i) {
                                    const uint32_t ri = b_rows[i];
                                    const uint32_t cr = model.parity_coord(ri);
                                    if (cr < model.T) {
                                        if (have_mini) {
                                            b_rf_num[i] = model.mini_inv_lam_d_at(cr - model.K);
                                            b_vals[tot_inv + i] = 1u;
                                        } else {
                                            b_rf_num[i] = 1u;
                                            b_vals[tot_inv + i] = model.qd_di.eval_cantor(f, cr, true);
                                        }
                                    } else {
                                        const uint32_t ar = model.alpha_of(model.K + ri);
                                        b_rf_num[i] = eval_cantor_s_k(f, model.t_dim, ar);
                                        b_vals[tot_inv + i] = model.qd_di.eval_cantor(f, cr, false);
                                    }
                                }
                                tot_inv += cnt;
                            }
                            f.batch_inv(b_vals.data(), b_invs.data(), b_scr.data(), tot_inv);
                            const size_t rf_off = static_cast<size_t>(cnt) * m_D;
                            for (uint32_t i = 0u; i < cnt; ++i) {
                                const uint32_t ri = b_rows[i];
                                const uint32_t rf = lch_need_rf_inv
                                                        ? f.mul(b_rf_num[i], b_invs[rf_off + i])
                                                        : b_rf_num[i];
                                const uint32_t* inv_row = b_invs.data() + static_cast<size_t>(i) * m_D;
                                const size_t row_base = static_cast<size_t>(ri - check_start) * m_D;
                                for (uint32_t b = 0u; b < m_D; ++b) {
                                    f.store_sym(g_cache, row_base + b,
                                                f.mul(f.mul(cached_tf[b], rf), inv_row[b]));
                                }
                            }
                        }
                    });
                    sup.path_a_g_cache = g_cache;
                    sup.path_a_g_start = check_start;
                }
            }
        }
        sup.commit_tables_ready = true;
        return true;
    }

    // --- Path B: High-Rate LCH Alg 5 Setup (O(T log^2 T), 0 heap allocs!) ---
    if (model.desc.is_highrate) {
        const uint32_t T = model.T;
        const uint32_t num_blocks = model.num_blocks;

        if (!lam_par_only) {
            std::memset(ws.hr_blk_offsets, 0, static_cast<size_t>(num_blocks + 1u) * sizeof(uint32_t));
            for (uint32_t idx = 0u; idx < m_D; ++idx) {
                const uint32_t cd = model.data_coord(u_data[idx]);
                const uint32_t blk = cd / T;
                ws.hr_blk_offsets[blk + 1u] += 1u;
            }
            for (uint32_t blk = 0u; blk < num_blocks; ++blk) {
                ws.hr_blk_offsets[blk + 1u] += ws.hr_blk_offsets[blk];
            }
            std::memcpy(ws.ov3a_dirty_blk_list, ws.hr_blk_offsets,
                        static_cast<size_t>(num_blocks) * sizeof(uint32_t));
            for (uint32_t idx = 0u; idx < m_D; ++idx) {
                const uint32_t d = u_data[idx];
                const uint32_t blk = model.data_coord(d) / T;
                const uint32_t dst = ws.ov3a_dirty_blk_list[blk]++;
                ws.hr_blk_items[dst] = HrDirtyItem{d, idx};
            }
        }

        uint32_t E = 0u;
        for (uint32_t i = 0u; i < m_D; ++i) {
            f.store_sym(ws.ov3a_loc_roots, E++, cantor_point(f.bits, model.data_coord(u_data[i])));
        }
        for (uint32_t i = 0u; i < m_P; ++i) {
            f.store_sym(ws.ov3a_loc_roots, E++, cantor_point(f.bits, u_par[i]));
        }
        if (!model.desc.has_spillover) {
            for (uint32_t c = R; c < T; ++c) {
                f.store_sym(ws.ov3a_loc_roots, E++, cantor_point(f.bits, c));
            }
        }

        uint8_t lead_st = 0u;
        if (cached_monic_lam != nullptr && cached_monic_deg == E && E > 0u && E < T &&
            s_D == 0u && s_P == 0u && !model.desc.has_spillover && R == T) {
            // Direct Monic Locator Reuse: `tilde_lam(X)` from single-shot BM+locate_roots is
            // already the exact monic polynomial `prod_{r in u_data U u_par} (X ^ alpha(r))`!
            // Skip the O(E log^2 E) subproduct tree completely and run one truncated M2C.
            const size_t copy_bytes = static_cast<size_t>(E + 1u) * sb;
            std::memcpy(ws.ov3a_loc_lam_poly, cached_monic_lam, copy_bytes);
            if (E + 1u < T) {
                std::memset(ws.ov3a_loc_lam_poly + copy_bytes, 0,
                            static_cast<size_t>(T - (E + 1u)) * sb);
            }
            const uint32_t m2c_sz = std::min<uint32_t>(T, next_pow2_u32(E + 1u));
            monomial_to_cantor_inplace_typed(f, ws.ov3a_loc_lam_poly, m2c_sz, &kt, pool);
        } else {
            build_monic_locator_cantor(f, ws.ov3a_loc_roots, E, T,
                                       ws.ov3a_loc_scratch, ws.ov3a_loc_lam_poly, lead_st, &kt, pool);
        }

        // Evaluate Lambda(w_r) on Block 0 -> Region A `lam_par[0..R-1]`
        uint8_t* aux = ws.ov3a_loc_aux;  // 2*T symbols
        parallel_memcpy_slab(aux, ws.ov3a_loc_lam_poly, static_cast<size_t>(T) * sb, pool);
        run_fast_cantor_fft_leaf(f, model.t_dim, 0u, aux, &kt, pool, false);

        uint8_t* lam_par = ws.support_tables;
        uint32_t up_i = 0u;
        for (uint32_t r = 0u; r < R; ++r) {
            if (up_i < m_P && u_par[up_i] == r) {
                f.store_sym(lam_par, r, 0u);
                ++up_i;
            } else {
                f.store_sym(lam_par, r, f.load_sym(aux, r));
            }
        }

        sup.hr_nw6_active = false;
        sup.hr_nw6_tree_built = false;
        sup.hr_nw6_all_w_one = false;
        sup.hr_nw6_q_obs = 0u;
        sup.hr_nw6_num_nodes = 0u;
        sup.hr_nw6_max_live_rows = 0u;
        sup.hr_nw6_tree_syms = 0u;
        sup.hr_nw6_tree_bytes = 0u;
        sup.hr_nw6_build_bytes = 0u;

        if (lam_par_only) {
            sup.commit_tables_ready = false;
            return true;
        }

        // Evaluate NW-6 (Transposed Spectral Error-Value Recovery `U^T`) cost model & headroom.
        // Uses ONLY `slab2` (`ws.ov3b_slab_stride_bc` bytes) so it never collides with `slab1`
        // AND eliminates all `num_blocks - 1` bulk derivative FFTs in `prepare_support_tables`!
        if (m_D > kPathAMaxTargets && m_D <= T) {
            uint32_t dirty_bulk_blks = 0u;
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                if (ws.hr_blk_offsets[blk] < ws.hr_blk_offsets[blk + 1u]) {
                    ++dirty_bulk_blks;
                }
            }
            if (dirty_bulk_blks >= 2u) {
                uint32_t r_last = 0u;
                uint32_t b_cnt = 0u;
                uint32_t up_i2 = 0u;
                for (uint32_t r = 0u; r < R && b_cnt < m_D; ++r) {
                    if (up_i2 < m_P && u_par[up_i2] == r) {
                        ++up_i2;
                        continue;
                    }
                    r_last = r;
                    ++b_cnt;
                }
                if (b_cnt == m_D) {
                    const uint32_t q_obs = next_pow2_u32(r_last + 1u);
                    uint32_t n_nodes = 0u;
                    size_t   n_syms = 0u;
                    uint64_t ut_macs = 0u;
                    uint32_t max_live = 0u;
                    size_t   t_bytes = 0u;
                    size_t   b_bytes = 0u;
                    if (q_obs <= T &&
                        nw6_compute_sizing(m_D, q_obs, sb, n_nodes, n_syms, ut_macs,
                                           max_live, t_bytes, b_bytes)) {
                        const size_t min_vec_bytes =
                            static_cast<size_t>(max_live) * ws.part.pkt_bytes;
                        const size_t req_slab2 = t_bytes + std::max<size_t>(b_bytes, min_vec_bytes);
                        const uint64_t base_bulk_macs =
                            static_cast<uint64_t>(dirty_bulk_blks) *
                            static_cast<uint64_t>(T >> 1u) *
                            static_cast<uint64_t>(model.t_dim);
                        // Dispatch NW-6 iff headroom fits cleanly in slab2 AND `ut_macs < 0.75 * base_bulk_macs`
                        if (req_slab2 <= ws.ov3b_slab_stride_bc &&
                            ut_macs * uint64_t{4u} < base_bulk_macs * uint64_t{3u}) {
                            sup.hr_nw6_active = true;
                            sup.hr_nw6_q_obs = q_obs;
                            sup.hr_nw6_num_nodes = n_nodes;
                            sup.hr_nw6_max_live_rows = max_live;
                            sup.hr_nw6_tree_syms = n_syms;
                            sup.hr_nw6_tree_bytes = t_bytes;
                            sup.hr_nw6_build_bytes = b_bytes;
                        }
                    }
                }
            }
        }

        // If NW-6 handles all data recovery (bulk + Block-0 spillover), we ONLY need `inv_lam_u`
        // for Block-0 dirty parities (`m_P > 0`) — skipping ALL `num_blocks - 1` bulk derivative FFTs!
        if (sup.hr_nw6_active) {
            if (m_P > 0u) {
                uint8_t* d_lam0 = ws.ov3a_loc_scratch;
                parallel_for_u32(T, 512u, size_t{32u}, pool, [&](uint32_t r_lo, uint32_t r_hi) noexcept {
                    for (uint32_t r = r_lo; r < r_hi; ++r) {
                        uint32_t acc = 0u;
                        for (uint32_t j = 0u; j < model.t_dim; ++j) {
                            const uint32_t bit = uint32_t{1u} << j;
                            if ((r & bit) == 0u) acc ^= f.load_sym(ws.ov3a_loc_lam_poly, r | bit);
                        }
                        f.store_sym(d_lam0, r, acc);
                    }
                });
                if (lead_st != 0u) f.xor_sym(d_lam0, 0u, 1u);
                parallel_memcpy_slab(aux, d_lam0, static_cast<size_t>(T) * sb, pool);
                run_fast_cantor_fft_leaf(f, model.t_dim, 0u, aux, &kt, pool, false);

                uint8_t* der_vals = ws.ov3a_loc_roots;
                for (uint32_t i = 0u; i < m_P; ++i) {
                    f.store_sym(der_vals, i, f.load_sym(aux, u_par[i]));
                }
                uint8_t* inv_lam_u = ws.support_tables + static_cast<size_t>(R) * sb;
                uint8_t* prefix_buf = aux;
                uint32_t acc = 1u;
                for (uint32_t i = 0u; i < m_P; ++i) {
                    f.store_sym(prefix_buf, i, acc);
                    const uint32_t v = f.load_sym(der_vals, i);
                    if (v != 0u) acc = f.mul(acc, v);
                }
                uint32_t inv_acc = f.inv(acc);
                for (uint32_t i = m_P; i > 0u; --i) {
                    const uint32_t idx = i - 1u;
                    const uint32_t v = f.load_sym(der_vals, idx);
                    if (v == 0u) {
                        f.store_sym(inv_lam_u, m_D + idx, 0u);
                    } else {
                        f.store_sym(inv_lam_u, m_D + idx, f.mul(inv_acc, f.load_sym(prefix_buf, idx)));
                        inv_acc = f.mul(inv_acc, v);
                    }
                }
            }
            sup.commit_tables_ready = true;
            return true;
        }

        // Compute Cantor formal derivative d_lam0[0..T-1] in `ov3a_loc_scratch[0..T-1]` (parallel!)
        uint8_t* d_lam0 = ws.ov3a_loc_scratch;
        parallel_for_u32(T, 512u, size_t{32u}, pool, [&](uint32_t r_lo, uint32_t r_hi) noexcept {
            for (uint32_t r = r_lo; r < r_hi; ++r) {
                uint32_t acc = 0u;
                for (uint32_t j = 0u; j < model.t_dim; ++j) {
                    const uint32_t bit = uint32_t{1u} << j;
                    if ((r & bit) == 0u) acc ^= f.load_sym(ws.ov3a_loc_lam_poly, r | bit);
                }
                f.store_sym(d_lam0, r, acc);
            }
        });
        if (lead_st != 0u) f.xor_sym(d_lam0, 0u, 1u);

        // Evaluate Lambda'(omega_ec) for Block-0 targets + dirty bulk blocks -> Montgomery batch_inv!
        uint8_t* der_vals = ws.ov3a_loc_roots;
        parallel_memcpy_slab(aux, d_lam0, static_cast<size_t>(T) * sb, pool);
        run_fast_cantor_fft_leaf(f, model.t_dim, 0u, aux, &kt, pool, false);
        for (uint32_t k = ws.hr_blk_offsets[0]; k < ws.hr_blk_offsets[1]; ++k) {
            const HrDirtyItem it = ws.hr_blk_items[k];
            const uint32_t cd = model.data_coord(it.data_idx);
            f.store_sym(der_vals, it.u_data_pos, f.load_sym(aux, cd));
        }
        for (uint32_t i = 0u; i < m_P; ++i) {
            f.store_sym(der_vals, m_D + i, f.load_sym(aux, u_par[i]));
        }
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            const uint32_t b_lo = ws.hr_blk_offsets[blk];
            const uint32_t b_hi = ws.hr_blk_offsets[blk + 1u];
            if (b_lo == b_hi) continue;
            parallel_memcpy_slab(aux, d_lam0, static_cast<size_t>(T) * sb, pool);
            run_fast_cantor_fft_leaf(f, model.t_dim, cantor_point(f.bits, blk * T), aux, &kt, pool, false);
            for (uint32_t k = b_lo; k < b_hi; ++k) {
                const HrDirtyItem it = ws.hr_blk_items[k];
                const uint32_t local_i = model.data_coord(it.data_idx) - blk * T;
                f.store_sym(der_vals, it.u_data_pos, f.load_sym(aux, local_i));
            }
        }

        // Montgomery batch inversion (1 inv + 3m muls) into Region A `support_tables + R * sb`!
        const uint32_t m_tot = m_D + m_P;
        uint8_t* inv_lam_u = ws.support_tables + static_cast<size_t>(R) * sb;
        uint8_t* prefix_buf = aux;  // T >= m_tot symbols
        uint32_t acc = 1u;
        for (uint32_t i = 0u; i < m_tot; ++i) {
            f.store_sym(prefix_buf, i, acc);
            const uint32_t v = f.load_sym(der_vals, i);
            if (v != 0u) acc = f.mul(acc, v);
        }
        uint32_t inv_acc = f.inv(acc);
        for (uint32_t i = m_tot; i > 0u; --i) {
            const uint32_t idx = i - 1u;
            const uint32_t v = f.load_sym(der_vals, idx);
            if (v == 0u) {
                f.store_sym(inv_lam_u, idx, 0u);
            } else {
                f.store_sym(inv_lam_u, idx, f.mul(inv_acc, f.load_sym(prefix_buf, idx)));
                inv_acc = f.mul(inv_acc, v);
            }
        }
        sup.commit_tables_ready = true;
        return true;
    }

    // --- Path C: Low-Rate LCH Clean-Block Shortcut & Alg 4 Setup ---
    const uint32_t T = model.T;
    const uint32_t num_blocks = model.num_blocks;
    {
        uint32_t up_i = 0u;
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            const uint32_t base = (blk - 1u) * T;
            if (base + T > model.desc.bulk_r) break;
            while (up_i < m_P && u_par[up_i] < base) ++up_i;
            if (up_i >= m_P || u_par[up_i] >= base + T) {
                sup.lr_has_clean_blk = true;
                sup.lr_clean_blk = blk;
                sup.commit_tables_ready = true;
                return true;
            }
        }
    }

    // General Alg 4 Fallback Setup: build monic locator over u_data U parity_coord(u_par) U punctured!
    const uint32_t n_par = model.n_par;
    uint32_t E = 0u;
    for (uint32_t i = 0u; i < m_D; ++i) {
        f.store_sym(ws.ov3a_loc_roots, E++, cantor_point(f.bits, u_data[i]));
    }
    for (uint32_t i = 0u; i < m_P; ++i) {
        f.store_sym(ws.ov3a_loc_roots, E++, cantor_point(f.bits, model.parity_coord(u_par[i])));
    }
    for (uint32_t c = model.punc_lo; c < model.punc_hi; ++c) {
        f.store_sym(ws.ov3a_loc_roots, E++, cantor_point(f.bits, c));
    }

    uint8_t lead_unused = 0u;
    build_monic_locator_cantor(f, ws.ov3a_loc_roots, E, n_par,
                               ws.ov3a_loc_scratch, ws.ov3a_loc_lam_poly, lead_unused, &kt, pool);

    // Compute Block-0 formal derivative coefficients d_lam_b0[0..T-1] BEFORE FFT overwrites lam_poly!
    uint8_t* d_lam_b0 = ws.ov3a_loc_scratch;
    parallel_for_u32(T, 512u, size_t{32u}, pool, [&](uint32_t r_lo, uint32_t r_hi) noexcept {
        for (uint32_t r = r_lo; r < r_hi; ++r) {
            uint32_t acc = 0u;
            for (uint32_t j = 0u; j < model.n_dim; ++j) {
                const uint32_t bit = uint32_t{1u} << j;
                if ((r & bit) == 0u) acc ^= f.load_sym(ws.ov3a_loc_lam_poly, r | bit);
            }
            f.store_sym(d_lam_b0, r, acc);
        }
    });
    run_fast_cantor_fft_leaf(f, model.t_dim, 0u, d_lam_b0, &kt, pool, false);

    // Montgomery batch_inv for `inv_lam_d[d]` (`d in u_data`) -> Region A `support_tables + R * sb`!
    uint8_t* inv_lam_d = ws.support_tables + static_cast<size_t>(R) * sb;
    std::memset(inv_lam_d, 0, static_cast<size_t>(T) * sb);
    uint8_t* prefix_buf = ws.ov3a_loc_scratch + static_cast<size_t>(T) * sb;
    uint32_t acc = 1u;
    for (uint32_t i = 0u; i < m_D; ++i) {
        f.store_sym(prefix_buf, i, acc);
        const uint32_t v = f.load_sym(d_lam_b0, u_data[i]);
        if (v != 0u) acc = f.mul(acc, v);
    }
    uint32_t inv_acc = f.inv(acc);
    for (uint32_t i = m_D; i > 0u; --i) {
        const uint32_t idx = i - 1u;
        const uint32_t d = u_data[idx];
        const uint32_t v = f.load_sym(d_lam_b0, d);
        if (v != 0u) {
            f.store_sym(inv_lam_d, d, f.mul(inv_acc, f.load_sym(prefix_buf, idx)));
            inv_acc = f.mul(inv_acc, v);
        }
    }

    // Full size-n_par LCH-FFT of `lam_poly` -> Region A `lam_par[0..R-1]`!
    run_fast_cantor_fft_leaf(f, model.n_dim, 0u, ws.ov3a_loc_lam_poly, &kt, pool, false);

    uint8_t* lam_par = ws.support_tables;
    uint32_t up_i = 0u;
    for (uint32_t r = 0u; r < R; ++r) {
        if (up_i < m_P && u_par[up_i] == r) {
            f.store_sym(lam_par, r, 0u);
            ++up_i;
        } else {
            f.store_sym(lam_par, r, f.load_sym(ws.ov3a_loc_lam_poly, model.parity_coord(r)));
        }
    }
    sup.commit_tables_ready = true;
    return true;
}

// CH-T1-CORE: Incrementally extend High-Rate Path B live `lam_par[0..R-1]` in-place by strictly
// disjoint newly discovered slots `new_slots_scratch[0..new_cnt)` (lives in `ws.support_slot3`,
// +0 B WS, 0 B stack!). Preserves `lam_par[r] == v(y_r) * Lambda_U(y_r)` (0 at `r in u_par`)
// across full, punctured, and spillover HR LCH engines while marking commit/NW-6 tables stale.
bool extend_hr_path_b_lam_par(const ShardECModel& model,
                              ShardECWorkView& ws,
                              const uint32_t* erased_d,
                              uint32_t s_D,
                              const uint32_t* erased_p,
                              uint32_t s_P,
                              const uint32_t* cand_err,
                              uint32_t e_cnt,
                              uint32_t* new_slots_scratch,
                              uint32_t new_cnt,
                              SupportState& sup,
                              PinnedThreadPool* pool) noexcept {
    if (!sup.valid || !sup.use_path_bc || model.is_direct || !model.desc.is_highrate ||
        new_cnt == 0u || new_slots_scratch == nullptr) {
        return false;
    }
    const FieldOps& f = model.f;
    const uint32_t K = model.K;
    const uint32_t R = model.R;

    // Rebuild sorted `u_data` and `u_par` in `ws.support_slot2` from (erased, cand_err).
    uint32_t* u_data = ws.support_slot2;
    uint32_t m_D = 0u;
    for (uint32_t i = 0u; i < s_D; ++i) u_data[m_D++] = erased_d[i];
    for (uint32_t i = 0u; i < e_cnt; ++i) {
        if (cand_err[i] < K) u_data[m_D++] = cand_err[i];
    }
    sort_u32_iterative(u_data, m_D);

    uint32_t* u_par = ws.support_slot2 + m_D;
    uint32_t m_P = 0u;
    for (uint32_t i = 0u; i < s_P; ++i) u_par[m_P++] = erased_p[i];
    for (uint32_t i = 0u; i < e_cnt; ++i) {
        if (cand_err[i] >= K) u_par[m_P++] = cand_err[i] - K;
    }
    sort_u32_iterative(u_par, m_P);

    if (m_D + m_P > R || m_D <= kPathAMaxTargets) return false;

    uint8_t* lam_par = ws.support_tables;
    // Zero any newly discovered parity locations in `lam_par`, then map slots -> field alphas in place.
    for (uint32_t i = 0u; i < new_cnt; ++i) {
        const uint32_t slot = new_slots_scratch[i];
        if (slot >= K) {
            const uint32_t p = slot - K;
            if (p < R) f.store_sym(lam_par, p, 0u);
        }
        new_slots_scratch[i] = model.alpha_of(slot);
    }

    const uint32_t* new_alphas = new_slots_scratch;
    auto apply_range = [&](uint32_t r_lo, uint32_t r_hi) noexcept {
        for (uint32_t r = r_lo; r < r_hi; ++r) {
            uint32_t lp = f.load_sym(lam_par, r);
            if (lp == 0u) continue;
            const uint32_t yr = cantor_point(f.bits, r);
            for (uint32_t i = 0u; i < new_cnt; ++i) {
                lp = f.mul(lp, yr ^ new_alphas[i]);
            }
            f.store_sym(lam_par, r, lp);
        }
    };
    if (pool != nullptr && static_cast<uint64_t>(R) * new_cnt >= uint64_t{4096u}) {
        parallel_for_u32(R, 128u, static_cast<size_t>(new_cnt) * size_t{8u}, pool, apply_range);
    } else {
        apply_range(0u, R);
    }

    sup.m_D = m_D;
    sup.m_P = m_P;
    sup.u_data = u_data;
    sup.u_par = u_par;
    sup.commit_tables_ready = false;
    sup.hr_nw6_active = false;
    sup.hr_nw6_tree_built = false;
    sup.hr_nw6_all_w_one = false;
    sup.hr_nw6_q_obs = 0u;
    sup.hr_nw6_num_nodes = 0u;
    sup.hr_nw6_max_live_rows = 0u;
    sup.hr_nw6_tree_syms = 0u;
    sup.hr_nw6_tree_bytes = 0u;
    sup.hr_nw6_build_bytes = 0u;
    sup.path_a_g_cache = nullptr;
    sup.path_a_g_start = 0u;
    return true;
}

// ============================================================================
// Section 9: 2-Phase Tiled Verify-Only & Direct-Emit Commit (Paths A, B, C)
// ============================================================================

constexpr size_t kNoBadLane = std::numeric_limits<size_t>::max();

// Packet-aware sub-tile step helper: splits `[0, slen)` into slices <= `max_sub`.
// On GF32 (`pkt == 128`), ensures interior slices are multiples of 128 AND splits any
// `rem > 64 && (rem & 127) == 64` cleanly into `floor_128(rem)` + trailing `64`!
inline size_t next_sub_tile_len(size_t pkt, size_t rem, size_t max_sub, bool split_gf32_tail) noexcept {
    if (rem <= max_sub) {
        if (split_gf32_tail && pkt == 128u && rem > 64u && (rem & 127u) == 64u) {
            return rem - 64u;
        }
        return rem;
    }
    return (max_sub / pkt) * pkt;
}

// --- Path A: Direct Submatrix Inverse (Verify-Only & Commit) ---

CHEETAH_NOINLINE size_t path_a_verify_only_tile(const ShardECModel& model,
                               const ShardECKernelTable& kt,
                               const ShardECWorkView& ws,
                               const SupportState& sup,
                               const uint8_t* syn_buf,
                               size_t row_stride,
                               size_t row_rel_off,
                               size_t slen,
                               PinnedThreadPool* pool,
                               bool& out_slab1_ready) noexcept {
    out_slab1_ready = false;
    const uint32_t R = model.R;
    const uint32_t m_D = sup.m_D;
    const uint32_t m_P = sup.m_P;
    const size_t sb = model.f.sym_bytes;
    const size_t pkt = ws.part.pkt_bytes;

    // OPT #1: Zero independent check rows when `m_D + m_P == R`!
    // Skip computing and discarding `ed_sub` across the entire tile (2x faster full-erasure Path A!).
    if (R <= m_D + m_P) return kNoBadLane;

    // Fastpath: m_D == 0 (parity-only) -> every clean parity row MUST be identically zero!
    const uint64_t ver_total_bytes = sat_mul_u64(static_cast<uint64_t>(R), slen);
    const uint32_t ver_cap = shard_ec_thread_cap(ver_total_bytes, pool);
    if (m_D == 0u) {
        std::atomic<uint64_t> tile_min_key{std::numeric_limits<uint64_t>::max()};
        if (ver_cap > 1u && R < 64u && slen >= size_t{16384u}) {
            const size_t total_pkts = slen / pkt;
            const uint32_t nt = static_cast<uint32_t>(std::min<size_t>(
                ver_cap, std::min<size_t>(total_pkts, slen / size_t{4096u})));
            if (nt > 1u) {
                (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                    const size_t rel_lo = ((total_pkts * tid) / nthr) * pkt;
                    const size_t rel_hi = (tid + 1u == nthr) ? slen : (((total_pkts * (tid + 1u)) / nthr) * pkt);
                    if (rel_hi <= rel_lo) return;
                    const size_t chunk = rel_hi - rel_lo;
                    const size_t base_lane = rel_lo / sb;
                    uint32_t up_i = 0u;
                    for (uint32_t r = 0u; r < R; ++r) {
                        if (up_i < m_P && sup.u_par[up_i] == r) {
                            ++up_i;
                            continue;
                        }
                        const uint8_t* row = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel_lo;
                        if (kt.or_reduce(row, chunk) != 0u) {
                            const size_t lane = dispatch_first_nonzero_lane(model, kt, row, chunk);
                            if (lane != kNoBadLane) atomic_min_key_update(tile_min_key, base_lane + lane, r);
                        }
                    }
                });
                const uint64_t best = tile_min_key.load(std::memory_order_acquire);
                return (best == std::numeric_limits<uint64_t>::max())
                           ? kNoBadLane
                           : static_cast<size_t>(best >> 32u);
            }
        }
        auto scan_range = [&](uint32_t r_lo, uint32_t r_hi) noexcept {
            uint32_t up_i = static_cast<uint32_t>(
                std::lower_bound(sup.u_par, sup.u_par + m_P, r_lo) - sup.u_par);
            for (uint32_t r = r_lo; r < r_hi; ++r) {
                if (up_i < m_P && sup.u_par[up_i] == r) {
                    ++up_i;
                    continue;
                }
                const uint8_t* row = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off;
                if (kt.or_reduce(row, slen) != 0u) {
                    const size_t lane = dispatch_first_nonzero_lane(model, kt, row, slen);
                    if (lane != kNoBadLane) atomic_min_key_update(tile_min_key, lane, r);
                }
            }
        };
        if (ver_cap > 1u && R >= 64u) {
            const uint32_t nt = std::min<uint32_t>(ver_cap, R / 32u);
            if (nt > 1u) {
                (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                    const uint32_t r_lo = static_cast<uint32_t>((static_cast<uint64_t>(R) * tid) / nthr);
                    const uint32_t r_hi = static_cast<uint32_t>((static_cast<uint64_t>(R) * (tid + 1u)) / nthr);
                    scan_range(r_lo, r_hi);
                });
            } else {
                scan_range(0u, R);
            }
        } else {
            scan_range(0u, R);
        }
        const uint64_t best = tile_min_key.load(std::memory_order_acquire);
        return (best == std::numeric_limits<uint64_t>::max())
                   ? kNoBadLane
                   : static_cast<size_t>(best >> 32u);
    }

    // Precompute per-target LCH factors on stack (m_D <= 16 on LCH!)
    std::array<uint32_t, kPathAMaxTargets> cached_ad{};
    std::array<uint32_t, kPathAMaxTargets> cached_tf{};
    if (!model.is_direct && sup.path_a_g_cache == nullptr) {
        model.prepare_lch_target_factors(sup.u_data, m_D, cached_ad.data(), cached_tf.data());
    }

    const uint8_t* m_inv = ws.support_tables;
    const uint32_t r_solve_last = sup.r_solve[m_D - 1u];
    const uint32_t check_start = r_solve_last + 1u;
    const bool have_mini = model.has_plan_mini_tables();
    const bool lch_need_rf_inv = !model.is_direct && model.desc.has_spillover && !model.desc.is_highrate;

    // Helper: check rows `[r_lo, r_hi)` against `ed_ptr` for `[rel, rel + sub_len)`, updating `min_key`
    // with `lane_bias + lane` (exact `1T == 64T` deterministic min-lane selection!).
    auto verify_rows_sub = [&](uint32_t r_lo, uint32_t r_hi,
                               const uint8_t* ed_ptr,
                               size_t rel, size_t sub_len, size_t lane_bias,
                               uint8_t* worker_row, size_t worker_row_cap,
                               std::atomic<uint64_t>& min_key) noexcept {
        uint32_t up_i = static_cast<uint32_t>(
            std::lower_bound(sup.u_par, sup.u_par + m_P, r_lo) - sup.u_par);
        const size_t strip_cap = (worker_row_cap >= size_t{4096u}) ? size_t{1024u} : ((worker_row_cap >= size_t{1024u}) ? size_t{256u} : size_t{128u});

        if (!model.is_direct && sup.path_a_g_cache != nullptr) {
            // Cached Mode-2 persistent Region-A G[r, 0..m_D) lookup (0 batch_inv, 0 Cantor eval!)
            uint32_t batch_r[4];
            size_t batch_base[4];
            uint32_t r = r_lo;
            while (r < r_hi) {
                if (m_D >= 2u && sub_len >= pkt) {
                    uint32_t cnt4 = 0u;
                    while (r < r_hi && cnt4 < 4u) {
                        if (up_i < m_P && sup.u_par[up_i] == r) { ++up_i; ++r; continue; }
                        batch_r[cnt4] = r;
                        batch_base[cnt4] = static_cast<size_t>(r - sup.path_a_g_start) * m_D;
                        ++cnt4;
                        ++r;
                    }
                    if (cnt4 == 0u) break;
                    if (cnt4 == 4u) {
                        uint8_t* wr[4] = {
                            worker_row + size_t{0u} * strip_cap,
                            worker_row + size_t{1u} * strip_cap,
                            worker_row + size_t{2u} * strip_cap,
                            worker_row + size_t{3u} * strip_cap
                        };
                        const uint8_t* syn4[4] = {
                            syn_buf + static_cast<size_t>(batch_r[0]) * row_stride + row_rel_off + rel,
                            syn_buf + static_cast<size_t>(batch_r[1]) * row_stride + row_rel_off + rel,
                            syn_buf + static_cast<size_t>(batch_r[2]) * row_stride + row_rel_off + rel,
                            syn_buf + static_cast<size_t>(batch_r[3]) * row_stride + row_rel_off + rel
                        };
                        for (size_t pos = 0u; pos < sub_len;) {
                            const size_t take = std::min<size_t>(strip_cap, sub_len - pos);
                            for (uint32_t b = 0u; b < m_D; ++b) {
                                const uint32_t g4[4] = {
                                    model.f.load_sym(sup.path_a_g_cache, batch_base[0] + b),
                                    model.f.load_sym(sup.path_a_g_cache, batch_base[1] + b),
                                    model.f.load_sym(sup.path_a_g_cache, batch_base[2] + b),
                                    model.f.load_sym(sup.path_a_g_cache, batch_base[3] + b)
                                };
                                if (b > 0u && (g4[0] | g4[1] | g4[2] | g4[3]) == 0u) continue;
                                dispatch_scale4_row(model, kt, wr, g4, 4u,
                                                    ed_ptr + static_cast<size_t>(b) * sub_len + pos,
                                                    take, /*xor_acc=*/(b > 0u));
                            }
                            for (uint32_t k = 0u; k < 4u; ++k) {
                                if (kt.xor_cmp_or_reduce(wr[k], syn4[k] + pos, take) != 0u) {
                                    const size_t lane = dispatch_first_diff_lane(model, kt, wr[k], syn4[k] + pos, take);
                                    if (lane != kNoBadLane) {
                                        atomic_min_key_update(min_key, lane_bias + (pos / sb) + lane, batch_r[k]);
                                    }
                                }
                            }
                            pos += take;
                        }
                        continue;
                    }
                    for (uint32_t k = 0u; k < cnt4; ++k) {
                        const uint32_t ri = batch_r[k];
                        const uint8_t* syn_r = syn_buf + static_cast<size_t>(ri) * row_stride + row_rel_off + rel;
                        bool first = true;
                        for (uint32_t b = 0u; b < m_D; ++b) {
                            const uint32_t g_rb = model.f.load_sym(sup.path_a_g_cache, batch_base[k] + b);
                            if (g_rb == 0u) continue;
                            dispatch_scale_row(model, kt, worker_row,
                                               ed_ptr + static_cast<size_t>(b) * sub_len,
                                               sub_len, g_rb, !first);
                            first = false;
                        }
                        if (first) std::memset(worker_row, 0, sub_len);
                        if (kt.xor_cmp_or_reduce(worker_row, syn_r, sub_len) != 0u) {
                            const size_t lane = dispatch_first_diff_lane(model, kt, worker_row, syn_r, sub_len);
                            if (lane != kNoBadLane) atomic_min_key_update(min_key, lane_bias + lane, ri);
                        }
                    }
                    continue;
                }
                if (up_i < m_P && sup.u_par[up_i] == r) { ++up_i; ++r; continue; }
                const uint8_t* syn_r = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel;
                const size_t row_base = static_cast<size_t>(r - sup.path_a_g_start) * m_D;
                const uint32_t g0 = model.f.load_sym(sup.path_a_g_cache, row_base);
                if (!dispatch_scale_xor_cmp(model, kt, ed_ptr, syn_r, sub_len, g0)) {
                    const uint8_t* cmp_ptr = worker_row;
                    if (g0 == 1u) {
                        cmp_ptr = ed_ptr;
                    } else {
                        dispatch_scale_row(model, kt, worker_row, ed_ptr, sub_len, g0, false);
                    }
                    const size_t lane = dispatch_first_diff_lane(model, kt, cmp_ptr, syn_r, sub_len);
                    if (lane != kNoBadLane) atomic_min_key_update(min_key, lane_bias + lane, r);
                }
                ++r;
            }
            return;
        }

        if (!model.is_direct) {
            constexpr uint32_t kRowBatch = 4u;
            std::array<uint32_t, kRowBatch> b_rows{};
            std::array<uint32_t, kRowBatch> b_rf_num{};
            std::array<uint32_t, kRowBatch * (kPathAMaxTargets + 1u)> b_vals{};
            std::array<uint32_t, kRowBatch * (kPathAMaxTargets + 1u)> b_invs{};
            std::array<uint32_t, kRowBatch * (kPathAMaxTargets + 1u)> b_scr{};

            uint32_t r = r_lo;
            while (r < r_hi) {
                uint32_t cnt = 0u;
                while (r < r_hi && cnt < kRowBatch) {
                    if (up_i < m_P && sup.u_par[up_i] == r) {
                        ++up_i;
                        ++r;
                        continue;
                    }
                    b_rows[cnt] = r;
                    const uint32_t ar = model.alpha_of(model.K + r);
                    for (uint32_t b = 0u; b < m_D; ++b) {
                        b_vals[cnt * m_D + b] = ar ^ cached_ad[b];
                    }
                    if (!model.desc.has_spillover) {
                        if (model.desc.is_highrate) {
                            b_rf_num[cnt] = 1u;
                        } else {
                            const uint32_t blk = model.parity_coord(r) / model.T;
                            b_rf_num[cnt] = eval_cantor_s_k(
                                model.f, model.t_dim, cantor_point(model.f.bits, blk * model.T));
                        }
                    } else if (model.desc.is_highrate) {
                        b_rf_num[cnt] = have_mini ? model.mini_inv_lam_d_at(r)
                                                  : model.qd_di.eval_cantor(model.f, r, false);
                    }
                    ++cnt;
                    ++r;
                }
                if (cnt == 0u) break;

                size_t tot_inv = static_cast<size_t>(cnt) * m_D;
                if (lch_need_rf_inv) {
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        const uint32_t ri = b_rows[i];
                        const uint32_t cr = model.parity_coord(ri);
                        if (cr < model.T) {
                            if (have_mini) {
                                b_rf_num[i] = model.mini_inv_lam_d_at(cr - model.K);
                                b_vals[tot_inv + i] = 1u;
                            } else {
                                b_rf_num[i] = 1u;
                                b_vals[tot_inv + i] = model.qd_di.eval_cantor(model.f, cr, true);
                            }
                        } else {
                            const uint32_t ar = model.alpha_of(model.K + ri);
                            b_rf_num[i] = eval_cantor_s_k(model.f, model.t_dim, ar);
                            b_vals[tot_inv + i] = model.qd_di.eval_cantor(model.f, cr, false);
                        }
                    }
                    tot_inv += cnt;
                }

                model.f.batch_inv(b_vals.data(), b_invs.data(), b_scr.data(), tot_inv);
                const size_t rf_off = static_cast<size_t>(cnt) * m_D;

                uint32_t i = 0u;
                if (m_D >= 2u && sub_len >= pkt) {
                    uint8_t* wr[4] = {
                        worker_row + size_t{0u} * strip_cap,
                        worker_row + size_t{1u} * strip_cap,
                        worker_row + size_t{2u} * strip_cap,
                        worker_row + size_t{3u} * strip_cap
                    };
                    while (i + 4u <= cnt) {
                        uint32_t rf4[4];
                        const uint8_t* syn4[4];
                        uint32_t g_mat[4][kPathAMaxTargets];
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const uint32_t ri = b_rows[i + k];
                            rf4[k] = lch_need_rf_inv
                                         ? model.f.mul(b_rf_num[i + k], b_invs[rf_off + i + k])
                                         : b_rf_num[i + k];
                            syn4[k] = syn_buf + static_cast<size_t>(ri) * row_stride + row_rel_off + rel;
                            const uint32_t* inv_row = b_invs.data() + static_cast<size_t>(i + k) * m_D;
                            for (uint32_t b = 0u; b < m_D; ++b) {
                                g_mat[k][b] = model.f.mul(model.f.mul(cached_tf[b], rf4[k]), inv_row[b]);
                            }
                        }
                        for (size_t pos = 0u; pos < sub_len;) {
                            const size_t take = std::min<size_t>(strip_cap, sub_len - pos);
                            for (uint32_t b = 0u; b < m_D; ++b) {
                                const uint32_t g4[4] = {g_mat[0][b], g_mat[1][b], g_mat[2][b], g_mat[3][b]};
                                if (b > 0u && (g4[0] | g4[1] | g4[2] | g4[3]) == 0u) continue;
                                dispatch_scale4_row(model, kt, wr, g4, 4u,
                                                    ed_ptr + static_cast<size_t>(b) * sub_len + pos,
                                                    take, /*xor_acc=*/(b > 0u));
                            }
                            for (uint32_t k = 0u; k < 4u; ++k) {
                                if (kt.xor_cmp_or_reduce(wr[k], syn4[k] + pos, take) != 0u) {
                                    const size_t lane = dispatch_first_diff_lane(model, kt, wr[k], syn4[k] + pos, take);
                                    if (lane != kNoBadLane) {
                                        atomic_min_key_update(min_key, lane_bias + (pos / sb) + lane, b_rows[i + k]);
                                    }
                                }
                            }
                            pos += take;
                        }
                        i += 4u;
                    }
                }
                for (; i < cnt; ++i) {
                    const uint32_t ri = b_rows[i];
                    const uint32_t rf = lch_need_rf_inv
                                            ? model.f.mul(b_rf_num[i], b_invs[rf_off + i])
                                            : b_rf_num[i];
                    const uint8_t* syn_r = syn_buf + static_cast<size_t>(ri) * row_stride + row_rel_off + rel;
                    const uint32_t* inv_row = b_invs.data() + static_cast<size_t>(i) * m_D;

                    if (m_D == 1u) {
                        const uint32_t g0 = model.f.mul(model.f.mul(cached_tf[0], rf), inv_row[0]);
                        if (!dispatch_scale_xor_cmp(model, kt, ed_ptr, syn_r, sub_len, g0)) {
                            const uint8_t* cmp_ptr = worker_row;
                            if (g0 == 1u) {
                                cmp_ptr = ed_ptr;
                            } else {
                                dispatch_scale_row(model, kt, worker_row, ed_ptr, sub_len, g0, false);
                            }
                            const size_t lane = dispatch_first_diff_lane(model, kt, cmp_ptr, syn_r, sub_len);
                            if (lane != kNoBadLane) atomic_min_key_update(min_key, lane_bias + lane, ri);
                        }
                    } else {
                        bool first = true;
                        for (uint32_t b = 0u; b < m_D; ++b) {
                            const uint32_t g_rb = model.f.mul(model.f.mul(cached_tf[b], rf), inv_row[b]);
                            if (g_rb == 0u) continue;
                            dispatch_scale_row(model, kt, worker_row,
                                               ed_ptr + static_cast<size_t>(b) * sub_len,
                                               sub_len, g_rb, !first);
                            first = false;
                        }
                        if (first) std::memset(worker_row, 0, sub_len);
                        if (kt.xor_cmp_or_reduce(worker_row, syn_r, sub_len) != 0u) {
                            const size_t lane = dispatch_first_diff_lane(model, kt, worker_row, syn_r, sub_len);
                            if (lane != kNoBadLane) atomic_min_key_update(min_key, lane_bias + lane, ri);
                        }
                    }
                }
            }
            return;
        }

        // DirectGF8 / DirectGF16 check rows
        uint32_t r = r_lo;
        while (r < r_hi) {
            if (m_D >= 2u && sub_len >= pkt) {
                uint32_t batch_r[4];
                uint32_t cnt4 = 0u;
                while (r < r_hi && cnt4 < 4u) {
                    if (up_i < m_P && sup.u_par[up_i] == r) { ++up_i; ++r; continue; }
                    batch_r[cnt4++] = r++;
                }
                if (cnt4 == 0u) break;
                if (cnt4 == 4u) {
                    uint8_t* wr[4] = {
                        worker_row + size_t{0u} * strip_cap,
                        worker_row + size_t{1u} * strip_cap,
                        worker_row + size_t{2u} * strip_cap,
                        worker_row + size_t{3u} * strip_cap
                    };
                    const uint8_t* syn4[4] = {
                        syn_buf + static_cast<size_t>(batch_r[0]) * row_stride + row_rel_off + rel,
                        syn_buf + static_cast<size_t>(batch_r[1]) * row_stride + row_rel_off + rel,
                        syn_buf + static_cast<size_t>(batch_r[2]) * row_stride + row_rel_off + rel,
                        syn_buf + static_cast<size_t>(batch_r[3]) * row_stride + row_rel_off + rel
                    };
                    for (size_t pos = 0u; pos < sub_len;) {
                        const size_t take = std::min<size_t>(strip_cap, sub_len - pos);
                        for (uint32_t b = 0u; b < m_D; ++b) {
                            const uint32_t g4[4] = {
                                model.g_entry(batch_r[0], sup.u_data[b]),
                                model.g_entry(batch_r[1], sup.u_data[b]),
                                model.g_entry(batch_r[2], sup.u_data[b]),
                                model.g_entry(batch_r[3], sup.u_data[b])
                            };
                            if (b > 0u && (g4[0] | g4[1] | g4[2] | g4[3]) == 0u) continue;
                            dispatch_scale4_row(model, kt, wr, g4, 4u,
                                                ed_ptr + static_cast<size_t>(b) * sub_len + pos,
                                                take, /*xor_acc=*/(b > 0u));
                        }
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            if (kt.xor_cmp_or_reduce(wr[k], syn4[k] + pos, take) != 0u) {
                                const size_t lane = dispatch_first_diff_lane(model, kt, wr[k], syn4[k] + pos, take);
                                if (lane != kNoBadLane) {
                                    atomic_min_key_update(min_key, lane_bias + (pos / sb) + lane, batch_r[k]);
                                }
                            }
                        }
                        pos += take;
                    }
                    continue;
                }
                for (uint32_t k = 0u; k < cnt4; ++k) {
                    const uint32_t ri = batch_r[k];
                    const uint8_t* syn_r = syn_buf + static_cast<size_t>(ri) * row_stride + row_rel_off + rel;
                    bool first = true;
                    for (uint32_t b = 0u; b < m_D; ++b) {
                        const uint32_t g_rb = model.g_entry(ri, sup.u_data[b]);
                        if (g_rb == 0u) continue;
                        dispatch_scale_row(model, kt, worker_row,
                                           ed_ptr + static_cast<size_t>(b) * sub_len,
                                           sub_len, g_rb, !first);
                        first = false;
                    }
                    if (first) std::memset(worker_row, 0, sub_len);
                    if (kt.xor_cmp_or_reduce(worker_row, syn_r, sub_len) != 0u) {
                        const size_t lane = dispatch_first_diff_lane(model, kt, worker_row, syn_r, sub_len);
                        if (lane != kNoBadLane) atomic_min_key_update(min_key, lane_bias + lane, ri);
                    }
                }
                continue;
            }
            if (up_i < m_P && sup.u_par[up_i] == r) { ++up_i; ++r; continue; }
            const uint8_t* syn_r = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel;
            const uint32_t g0 = model.g_entry(r, sup.u_data[0]);
            if (!dispatch_scale_xor_cmp(model, kt, ed_ptr, syn_r, sub_len, g0)) {
                const uint8_t* cmp_ptr = worker_row;
                if (g0 == 1u) {
                    cmp_ptr = ed_ptr;
                } else {
                    dispatch_scale_row(model, kt, worker_row, ed_ptr, sub_len, g0, false);
                }
                const size_t lane = dispatch_first_diff_lane(model, kt, cmp_ptr, syn_r, sub_len);
                if (lane != kNoBadLane) atomic_min_key_update(min_key, lane_bias + lane, r);
            }
            ++r;
        }
    };

    // [OPT-W2-2]: Byte-chunk parallel Verify-Only when R is small/medium and `slen` is large!
    // Each worker uses stack-local L1d scratch (0 Overlay-3b contention, 64T scaling on 10+4_1M / 200+50_64K!).
    if (ver_cap > 1u && m_D <= kPathAMaxTargets &&
        ((R < 64u && slen >= size_t{16384u}) || (R <= 256u && slen >= size_t{32768u}))) {
        const size_t total_pkts = slen / pkt;
        const uint32_t nt = static_cast<uint32_t>(std::min<size_t>(
            ver_cap, std::min<size_t>(total_pkts, slen / size_t{4096u})));
        if (nt > 1u) {
            const size_t w_sub_cap = std::min<size_t>(ws.r_tile_a, size_t{128u});
            std::atomic<uint64_t> global_min_key{std::numeric_limits<uint64_t>::max()};
            (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                const size_t rel_lo = ((total_pkts * tid) / nthr) * pkt;
                const size_t rel_hi = (tid + 1u == nthr) ? slen : (((total_pkts * (tid + 1u)) / nthr) * pkt);
                if (rel_hi <= rel_lo) return;
                alignas(64) uint8_t ed_local[kPathAMaxTargets * 128u];
                alignas(64) uint8_t worker_row[512u];
                size_t rel = rel_lo;
                while (rel < rel_hi) {
                    const size_t sub_base_lane = rel / sb;
                    const uint64_t cur_best = global_min_key.load(std::memory_order_relaxed);
                    if (cur_best != std::numeric_limits<uint64_t>::max() &&
                        static_cast<size_t>(cur_best >> 32u) <= sub_base_lane) {
                        break;
                    }
                    const size_t sub_len = next_sub_tile_len(pkt, rel_hi - rel, w_sub_cap, false);
                    if (m_D == 1u) {
                        const uint32_t c00 = model.f.load_sym(m_inv, 0u);
                        const uint8_t* src = syn_buf + static_cast<size_t>(sup.r_solve[0]) * row_stride + row_rel_off + rel;
                        dispatch_scale_row(model, kt, ed_local, src, sub_len, c00, false);
                    } else {
                        for (uint32_t b = 0u; b < m_D; ++b) {
                            uint8_t* dst = ed_local + static_cast<size_t>(b) * sub_len;
                            bool first = true;
                            for (uint32_t a = 0u; a < m_D; ++a) {
                                const uint32_t coef = model.f.load_sym(m_inv, static_cast<size_t>(b) * m_D + a);
                                if (coef == 0u) continue;
                                const uint8_t* src = syn_buf + static_cast<size_t>(sup.r_solve[a]) * row_stride + row_rel_off + rel;
                                dispatch_scale_row(model, kt, dst, src, sub_len, coef, !first);
                                first = false;
                            }
                            if (first) std::memset(dst, 0, sub_len);
                        }
                    }
                    if (R > check_start) {
                        verify_rows_sub(check_start, R, ed_local, rel, sub_len, sub_base_lane,
                                        worker_row, sizeof(worker_row), global_min_key);
                    }
                    rel += sub_len;
                }
            });
            const uint64_t best = global_min_key.load(std::memory_order_acquire);
            return (best == std::numeric_limits<uint64_t>::max())
                       ? kNoBadLane
                       : static_cast<size_t>(best >> 32u);
        }
    }

    uint8_t* ed_sub = ws.ov3b_slabs;  // m_D * sub_len <= Overlay 3b!
    const size_t r_sub_cap = std::min<size_t>(ws.r_tile_a, size_t{1024u});
    size_t rel = 0u;
    size_t num_subs = 0u;
    while (rel < slen) {
        const size_t sub_len = next_sub_tile_len(pkt, slen - rel, r_sub_cap, false);
        const size_t sub_base_lane = rel / sb;

        if (m_D == 1u) {
            const uint32_t c00 = model.f.load_sym(m_inv, 0u);
            const uint8_t* src = syn_buf + static_cast<size_t>(sup.r_solve[0]) * row_stride + row_rel_off + rel;
            dispatch_scale_row(model, kt, ed_sub, src, sub_len, c00, false);
        } else {
            parallel_for_u32(m_D, 4u, sub_len * m_D, pool, [&](uint32_t b_lo, uint32_t b_hi) noexcept {
                uint32_t b = b_lo;
                while (b + 4u <= b_hi) {
                    uint8_t* dsts[4] = {
                        ed_sub + static_cast<size_t>(b + 0u) * sub_len,
                        ed_sub + static_cast<size_t>(b + 1u) * sub_len,
                        ed_sub + static_cast<size_t>(b + 2u) * sub_len,
                        ed_sub + static_cast<size_t>(b + 3u) * sub_len
                    };
                    for (uint32_t a = 0u; a < m_D; ++a) {
                        const uint32_t cs[4] = {
                            model.f.load_sym(m_inv, static_cast<size_t>(b + 0u) * m_D + a),
                            model.f.load_sym(m_inv, static_cast<size_t>(b + 1u) * m_D + a),
                            model.f.load_sym(m_inv, static_cast<size_t>(b + 2u) * m_D + a),
                            model.f.load_sym(m_inv, static_cast<size_t>(b + 3u) * m_D + a)
                        };
                        if (a > 0u && (cs[0] | cs[1] | cs[2] | cs[3]) == 0u) continue;
                        const uint8_t* src = syn_buf + static_cast<size_t>(sup.r_solve[a]) * row_stride + row_rel_off + rel;
                        dispatch_scale4_row(model, kt, dsts, cs, 4u, src, sub_len, /*xor_acc=*/(a > 0u));
                    }
                    b += 4u;
                }
                for (; b < b_hi; ++b) {
                    uint8_t* dst = ed_sub + static_cast<size_t>(b) * sub_len;
                    bool first = true;
                    for (uint32_t a = 0u; a < m_D; ++a) {
                        const uint32_t coef = model.f.load_sym(m_inv, static_cast<size_t>(b) * m_D + a);
                        if (coef == 0u) continue;
                        const uint8_t* src = syn_buf + static_cast<size_t>(sup.r_solve[a]) * row_stride + row_rel_off + rel;
                        dispatch_scale_row(model, kt, dst, src, sub_len, coef, !first);
                        first = false;
                    }
                    if (first) std::memset(dst, 0, sub_len);
                }
            });
        }

        const uint32_t n_check_span = (R > check_start) ? (R - check_start) : 0u;
        if (n_check_span > 0u) {
            std::atomic<uint64_t> sub_min_key{std::numeric_limits<uint64_t>::max()};
            const uint32_t sub_cap = shard_ec_thread_cap(
                sat_mul_u64(static_cast<uint64_t>(n_check_span), sub_len), pool,
                uint64_t{262144u}, uint64_t{65536u});
            const uint32_t nt = (n_check_span >= 32u)
                                    ? std::min<uint32_t>(sub_cap, n_check_span / 16u)
                                    : 1u;
            if (nt > 1u) {
                (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                    alignas(64) uint8_t worker_row[1024];
                    const uint32_t r_lo = check_start +
                        static_cast<uint32_t>((static_cast<uint64_t>(n_check_span) * tid) / nthr);
                    const uint32_t r_hi = check_start +
                        static_cast<uint32_t>((static_cast<uint64_t>(n_check_span) * (tid + 1u)) / nthr);
                    verify_rows_sub(r_lo, r_hi, ed_sub, rel, sub_len, 0u, worker_row, sizeof(worker_row), sub_min_key);
                });
            } else {
                alignas(64) uint8_t worker_row[1024];
                verify_rows_sub(check_start, R, ed_sub, rel, sub_len, 0u, worker_row, sizeof(worker_row), sub_min_key);
            }
            const uint64_t best = sub_min_key.load(std::memory_order_acquire);
            if (best != std::numeric_limits<uint64_t>::max()) {
                return sub_base_lane + static_cast<size_t>(best >> 32u);
            }
        }
        rel += sub_len;
        ++num_subs;
    }
    out_slab1_ready = (num_subs == 1u && slen <= r_sub_cap);
    return kNoBadLane;
}

CHEETAH_NOINLINE void path_a_commit_tile(const ShardECModel& model,
                        const ShardECKernelTable& kt,
                        const ShardECWorkView& ws,
                        const SupportState& sup,
                        const uint8_t* syn_buf,
                        size_t row_stride,
                        size_t row_rel_off,
                        size_t abs_off,
                        size_t slen,
                        void* const* orig_shards,
                        void* const* par_shards,
                        void* const* rec_orig,
                        void* const* rec_par,
                        bool correct_all,
                        PinnedThreadPool* pool,
                        bool reuse_slab1 = false,
                        const ShardTailLayout* tail_tl = nullptr) noexcept {
    const uint32_t m_D = sup.m_D;
    const uint32_t m_P = sup.m_P;
    const size_t pkt = ws.part.pkt_bytes;

    // Fastpath: m_D == 0 (parity-only)
    if (m_D == 0u) {
        if (!correct_all) return;
        parallel_for_u32(m_P, 1u, slen, pool, [&](uint32_t i_lo, uint32_t i_hi) noexcept {
            for (uint32_t i = i_lo; i < i_hi; ++i) {
                const uint32_t p = sup.u_par[i];
                const uint8_t* src = syn_buf + static_cast<size_t>(p) * row_stride + row_rel_off;
                emit_commit_out(par_shards[p] ? par_shards[p] : rec_par[p], abs_off,
                                src, slen, par_shards[p] != nullptr, kt, tail_tl);
            }
        });
        return;
    }

    std::array<uint32_t, kPathAMaxTargets> cached_ad{};
    std::array<uint32_t, kPathAMaxTargets> cached_tf{};
    if (!model.is_direct) {
        model.prepare_lch_target_factors(sup.u_data, m_D, cached_ad.data(), cached_tf.data());
    }
    const uint8_t* m_inv = ws.support_tables;

    auto emit_par_range = [&](uint32_t p_lo, uint32_t p_hi,
                              const uint8_t* ed_ptr,
                              size_t rel, size_t sub_len, size_t sub_abs,
                              uint8_t* row_tmp) noexcept {
        std::array<uint32_t, kPathAMaxTargets> g_lch{};
        std::array<uint32_t, kPathAMaxTargets> t_diff{}, t_inv{}, t_scr{};
        for (uint32_t i = p_lo; i < p_hi; ++i) {
            const uint32_t p = sup.u_par[i];
            const uint8_t* syn_p = syn_buf + static_cast<size_t>(p) * row_stride + row_rel_off + rel;
            std::memcpy(row_tmp, syn_p, sub_len);
            if (!model.is_direct) {
                model.eval_g_row_batch(p, sup.u_data, m_D, cached_ad.data(), cached_tf.data(),
                                       g_lch.data(), t_diff.data(), t_inv.data(), t_scr.data());
                for (uint32_t b = 0u; b < m_D; ++b) {
                    if (g_lch[b] != 0u) {
                        dispatch_scale_row(model, kt, row_tmp,
                                           ed_ptr + static_cast<size_t>(b) * sub_len,
                                           sub_len, g_lch[b], true);
                    }
                }
            } else {
                for (uint32_t b = 0u; b < m_D; ++b) {
                    const uint32_t g_pb = model.g_entry(p, sup.u_data[b]);
                    if (g_pb != 0u) {
                        dispatch_scale_row(model, kt, row_tmp,
                                           ed_ptr + static_cast<size_t>(b) * sub_len,
                                           sub_len, g_pb, true);
                    }
                }
            }
            emit_commit_out(par_shards[p] ? par_shards[p] : rec_par[p], sub_abs,
                            row_tmp, sub_len, par_shards[p] != nullptr, kt, tail_tl);
        }
    };

    // Byte-range parallel commit for large slices when `m_D <= 16` (each worker uses ~2.3 KiB stack: ed_local[16*128] + row_tmp[256])
    const uint64_t commit_bytes =
        sat_mul_u64(static_cast<uint64_t>(m_D + (correct_all ? m_P : 0u)), slen);
    const uint32_t commit_cap = shard_ec_thread_cap(commit_bytes, pool);
    if (!reuse_slab1 && commit_cap > 1u && slen >= size_t{16384u} && m_D <= kPathAMaxTargets) {
        const size_t total_pkts = slen / pkt;
        const uint32_t nt = static_cast<uint32_t>(std::min<size_t>(
            commit_cap, std::min<size_t>(total_pkts, slen / size_t{4096u})));
        if (nt > 1u) {
            const size_t w_sub_cap = std::min<size_t>(ws.r_tile_a, size_t{128u});
            (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                const size_t pkt_lo = (total_pkts * tid) / nthr;
                const size_t pkt_hi = (total_pkts * (tid + 1u)) / nthr;
                const size_t rel_lo = pkt_lo * pkt;
                const size_t rel_hi = (tid + 1u == nthr) ? slen : (pkt_hi * pkt);
                if (rel_hi <= rel_lo) return;
                alignas(64) uint8_t ed_local[kPathAMaxTargets * 128u];
                alignas(64) uint8_t row_tmp[256u];
                size_t rel = rel_lo;
                while (rel < rel_hi) {
                    const size_t sub_len = next_sub_tile_len(pkt, rel_hi - rel, w_sub_cap, false);
                    const size_t sub_abs = abs_off + rel;
                    if (m_D == 1u) {
                        const uint32_t c00 = model.f.load_sym(m_inv, 0u);
                        const uint8_t* src = syn_buf + static_cast<size_t>(sup.r_solve[0]) * row_stride + row_rel_off + rel;
                        dispatch_scale_row(model, kt, ed_local, src, sub_len, c00, false);
                    } else {
                        for (uint32_t b = 0u; b < m_D; ++b) {
                            uint8_t* dst = ed_local + static_cast<size_t>(b) * sub_len;
                            bool first = true;
                            for (uint32_t a = 0u; a < m_D; ++a) {
                                const uint32_t coef = model.f.load_sym(m_inv, static_cast<size_t>(b) * m_D + a);
                                if (coef == 0u) continue;
                                const uint8_t* src = syn_buf + static_cast<size_t>(sup.r_solve[a]) * row_stride + row_rel_off + rel;
                                dispatch_scale_row(model, kt, dst, src, sub_len, coef, !first);
                                first = false;
                            }
                            if (first) std::memset(dst, 0, sub_len);
                        }
                    }
                    for (uint32_t b = 0u; b < m_D; ++b) {
                        const uint32_t d = sup.u_data[b];
                        const uint8_t* mask = ed_local + static_cast<size_t>(b) * sub_len;
                        if (orig_shards[d] == nullptr) {
                            std::memcpy(static_cast<uint8_t*>(rec_orig[d]) + sub_abs, mask, sub_len);
                        } else {
                            kt.mem_xor(static_cast<uint8_t*>(orig_shards[d]) + sub_abs, mask, sub_len);
                        }
                    }
                    if (correct_all && m_P > 0u) {
                        emit_par_range(0u, m_P, ed_local, rel, sub_len, sub_abs, row_tmp);
                    }
                    rel += sub_len;
                }
            });
            return;
        }
    }

    uint8_t* ed_sub = ws.ov3b_slabs;
    size_t rel = 0u;
    while (rel < slen) {
        const size_t sub_len = next_sub_tile_len(pkt, slen - rel, ws.r_tile_a, false);
        const size_t sub_abs = abs_off + rel;

        if (reuse_slab1 && rel == 0u && sub_len == slen) {
            // Reuse exact `ed_sub = M_inv * syn` already computed in `ws.ov3b_slabs` during Verify-Only!
            parallel_for_u32(m_D, 1u, sub_len, pool, [&](uint32_t b_lo, uint32_t b_hi) noexcept {
                for (uint32_t b = b_lo; b < b_hi; ++b) {
                    const uint8_t* dst = ed_sub + static_cast<size_t>(b) * sub_len;
                    const uint32_t d = sup.u_data[b];
                    emit_commit_out(orig_shards[d] ? orig_shards[d] : rec_orig[d], sub_abs,
                                    dst, sub_len, orig_shards[d] != nullptr, kt, tail_tl);
                }
            });
        } else if (m_D == 1u) {
            const uint32_t c00 = model.f.load_sym(m_inv, 0u);
            const uint8_t* src = syn_buf + static_cast<size_t>(sup.r_solve[0]) * row_stride + row_rel_off + rel;
            dispatch_scale_row(model, kt, ed_sub, src, sub_len, c00, false);
            const uint32_t d = sup.u_data[0];
            emit_commit_out(orig_shards[d] ? orig_shards[d] : rec_orig[d], sub_abs,
                            ed_sub, sub_len, orig_shards[d] != nullptr, kt, tail_tl);
        } else {
            parallel_for_u32(m_D, 4u, sub_len * m_D, pool, [&](uint32_t b_lo, uint32_t b_hi) noexcept {
                uint32_t b = b_lo;
                while (b + 4u <= b_hi) {
                    uint8_t* dsts[4] = {
                        ed_sub + static_cast<size_t>(b + 0u) * sub_len,
                        ed_sub + static_cast<size_t>(b + 1u) * sub_len,
                        ed_sub + static_cast<size_t>(b + 2u) * sub_len,
                        ed_sub + static_cast<size_t>(b + 3u) * sub_len
                    };
                    for (uint32_t a = 0u; a < m_D; ++a) {
                        const uint32_t cs[4] = {
                            model.f.load_sym(m_inv, static_cast<size_t>(b + 0u) * m_D + a),
                            model.f.load_sym(m_inv, static_cast<size_t>(b + 1u) * m_D + a),
                            model.f.load_sym(m_inv, static_cast<size_t>(b + 2u) * m_D + a),
                            model.f.load_sym(m_inv, static_cast<size_t>(b + 3u) * m_D + a)
                        };
                        if (a > 0u && (cs[0] | cs[1] | cs[2] | cs[3]) == 0u) continue;
                        const uint8_t* src = syn_buf + static_cast<size_t>(sup.r_solve[a]) * row_stride + row_rel_off + rel;
                        dispatch_scale4_row(model, kt, dsts, cs, 4u, src, sub_len, /*xor_acc=*/(a > 0u));
                    }
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t d = sup.u_data[b + k];
                        emit_commit_out(orig_shards[d] ? orig_shards[d] : rec_orig[d], sub_abs,
                                        dsts[k], sub_len, orig_shards[d] != nullptr, kt, tail_tl);
                    }
                    b += 4u;
                }
                for (; b < b_hi; ++b) {
                    uint8_t* dst = ed_sub + static_cast<size_t>(b) * sub_len;
                    bool first = true;
                    for (uint32_t a = 0u; a < m_D; ++a) {
                        const uint32_t coef = model.f.load_sym(m_inv, static_cast<size_t>(b) * m_D + a);
                        if (coef == 0u) continue;
                        const uint8_t* src = syn_buf + static_cast<size_t>(sup.r_solve[a]) * row_stride + row_rel_off + rel;
                        dispatch_scale_row(model, kt, dst, src, sub_len, coef, !first);
                        first = false;
                    }
                    if (first) std::memset(dst, 0, sub_len);
                    const uint32_t d = sup.u_data[b];
                    emit_commit_out(orig_shards[d] ? orig_shards[d] : rec_orig[d], sub_abs,
                                    dst, sub_len, orig_shards[d] != nullptr, kt, tail_tl);
                }
            });
        }

        if (correct_all && m_P > 0u) {
            parallel_for_u32(m_P, 4u, sub_len * m_D, pool,
                             [&](uint32_t p_lo, uint32_t p_hi) CHEETAH_NOINLINE {
                                 alignas(64) uint8_t row_tmp[4096];
                                 emit_par_range(p_lo, p_hi, ed_sub, rel, sub_len, sub_abs, row_tmp);
                             });
        }
        rel += sub_len;
    }
}

// --- Path B: High-Rate Syndrome-Domain Alg 5 + Zero-Tail Degree Theorem ---

// Deterministic strip-width chooser shared by `path_b_hr_verify_only_tile` and `path_b_hr_commit_tile`:
// keeps each strip `T * strip_len` strictly L1d/L2-hot (<= 32 KiB for T=64, <= 256 KiB for T=512)
// and exposes independent strips for single-barrier zero-snoop MT execution (+0 B workspace!).
inline size_t path_b_hr_choose_strip_len(uint32_t T,
                                         size_t sub_len,
                                         size_t pkt,
                                         PinnedThreadPool* pool) noexcept {
    const size_t min_strip = std::max<size_t>(pkt, size_t{256u});
    if (sub_len < size_t{2u} * min_strip || (sub_len % min_strip) != 0u) return sub_len;
    // Target per-strip `T * strip_len` <= 512 KiB on 1T (so half-degree `sub_t * strip_len` <= 256 KiB
    // in L2, and <= 32 KiB in L1d for T=64 with strip_len=1024, minimizing 4 KiB stride jumps!).
    // On MT, split down to `sub_len / nt` (512 B for 8T on S=4096) for single-barrier parallelism!
    size_t cap = size_t{524288u} / std::max<uint32_t>(1u, T);
    if (T <= 128u && cap > size_t{1024u}) {
        cap = size_t{1024u};
    }
    if (pool != nullptr && pool->num_threads() > 1u) {
        const size_t mt_cap = sub_len / pool->num_threads();
        if (mt_cap < cap) cap = mt_cap;
    }
    if (cap < min_strip) cap = min_strip;
    if (cap >= sub_len) return sub_len;
    size_t best = min_strip;
    for (size_t s = min_strip; s <= cap; s <<= 1u) {
        if ((sub_len % s) == 0u) best = s;
    }
    return best;
}

CHEETAH_NOINLINE size_t path_b_hr_verify_only_tile(const IErasureCodec* codec,
                                  const ShardECModel& model,
                                  const ShardECKernelTable& kt,
                                  const ShardECWorkView& ws,
                                  const SupportState& sup,
                                  const uint8_t* syn_buf,
                                  size_t row_stride,
                                  size_t row_rel_off,
                                  size_t slen,
                                  PinnedThreadPool* pool,
                                  bool& out_slab1_ready) noexcept {
    out_slab1_ready = false;
    const uint32_t R = model.R;
    const uint32_t T = model.T;
    const uint32_t m = sup.m_D + sup.m_P;
    if (m > R) return 0u;
    const uint32_t tail_start = T - (R - m);
    if (tail_start >= T) return kNoBadLane;

    const uint8_t* lam_par = ws.support_tables;
    uint8_t* slab1 = ws.ov3b_slabs;
    const size_t sb = model.f.sym_bytes;
    const size_t pkt = ws.part.pkt_bytes;

    // C-4c: Strictly inside High-Rate Mode-1 Verify-Only (`path_b_hr_verify_only_tile`) when
    // no cached NW-6 tree occupies `slab2`, widen `verify_max_sub` to `2 * r_tile_bc` if
    // `T * slen <= 2 * ov3b_slab_stride_bc` (16 MiB 1-pass on 12,288+4,096 @ 4 KiB).
    // `out_slab1_ready` requires `slen <= r_tile_bc` so `path_b_hr_commit_tile` never assumes
    // `slab2` remained free when borrowed. (Never applied in Low-Rate `path_c_lr_verify_only_tile`
    // where `slab1` and `slab2` are used simultaneously!)
    size_t verify_max_sub = ws.r_tile_bc;
    if (ws.part.is_mode1 && !sup.hr_nw6_tree_built && ws.ov3b_slab_stride_bc > 0u) {
        size_t need_bytes = 0u;
        size_t cap_bytes = 0u;
        size_t dbl_tile = 0u;
        if (checked_mul_sz(static_cast<size_t>(T), slen, need_bytes) &&
            checked_mul_sz(size_t{2u}, ws.ov3b_slab_stride_bc, cap_bytes) &&
            need_bytes <= cap_bytes &&
            checked_mul_sz(size_t{2u}, ws.r_tile_bc, dbl_tile)) {
            verify_max_sub = dbl_tile;
        }
    }

    size_t rel = 0u;
    size_t num_subs = 0u;
    while (rel < slen) {
        const size_t sub_len = next_sub_tile_len(pkt, slen - rel, verify_max_sub, true);
        const size_t sub_base_lane = rel / sb;
        const size_t strip_len = (!sup.hr_nw6_active)
                                     ? path_b_hr_choose_strip_len(T, sub_len, pkt, pool)
                                     : sub_len;
        if (strip_len < sub_len) {
            const size_t num_strips = sub_len / strip_len;
            const size_t strip_slab_bytes = static_cast<size_t>(T) * strip_len;
            std::atomic<uint64_t> sub_min_key{std::numeric_limits<uint64_t>::max()};
            auto run_strip = [&](size_t si) noexcept {
                const size_t pos = si * strip_len;
                const size_t lane_bias = pos / sb;
                uint8_t* slab1_s = slab1 + si * strip_slab_bytes;
                if (!codec->lch_block_scaled_ifft(slab1_s, syn_buf + row_rel_off + rel + pos,
                                                  row_stride, R, lam_par, strip_len)) {
                    for (uint32_t r = 0u; r < R; ++r) {
                        const uint32_t lp = model.f.load_sym(lam_par, r);
                        uint8_t* dst = slab1_s + static_cast<size_t>(r) * strip_len;
                        if (lp != 0u) {
                            const uint8_t* src =
                                syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel + pos;
                            dispatch_scale_row(model, kt, dst, src, strip_len, lp, false);
                        } else {
                            std::memset(dst, 0, strip_len);
                        }
                    }
                    if (R < T) {
                        std::memset(slab1_s + static_cast<size_t>(R) * strip_len, 0,
                                    static_cast<size_t>(T - R) * strip_len);
                    }
                    slab_lch_block_fft(codec, model, kt, slab1_s, 0u, strip_len, /*inverse=*/true, nullptr);
                }
                for (uint32_t k = tail_start; k < T; ++k) {
                    const uint8_t* row = slab1_s + static_cast<size_t>(k) * strip_len;
                    if (kt.or_reduce(row, strip_len) != 0u) {
                        const size_t lane = dispatch_first_nonzero_lane(model, kt, row, strip_len);
                        if (lane != kNoBadLane) {
                            atomic_min_key_update(sub_min_key, lane_bias + lane, k);
                        }
                    }
                }
            };
            const uint32_t ver_cap = shard_ec_thread_cap(
                sat_mul_u64(static_cast<uint64_t>(T), sub_len), pool,
                uint64_t{131072u}, uint64_t{32768u});
            const uint32_t nt = static_cast<uint32_t>(std::min<size_t>(ver_cap, num_strips));
            if (nt > 1u) {
                (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                    const size_t s_lo = (num_strips * tid) / nthr;
                    const size_t s_hi = (num_strips * (tid + 1u)) / nthr;
                    for (size_t si = s_lo; si < s_hi; ++si) {
                        run_strip(si);
                    }
                });
            } else {
                for (size_t si = 0u; si < num_strips; ++si) {
                    run_strip(si);
                }
            }
            const uint64_t best = sub_min_key.load(std::memory_order_acquire);
            if (best != std::numeric_limits<uint64_t>::max()) {
                return sub_base_lane + static_cast<size_t>(best >> 32u);
            }
            rel += sub_len;
            ++num_subs;
            continue;
        }

        // Zero only rows with lp == 0 and padding rows [R, T) (skip dead full-slab memset!).
        parallel_for_u32(R, 32u, sub_len, pool, [&](uint32_t r_lo, uint32_t r_hi) noexcept {
            for (uint32_t r = r_lo; r < r_hi; ++r) {
                const uint32_t lp = model.f.load_sym(lam_par, r);
                uint8_t* dst = slab1 + static_cast<size_t>(r) * sub_len;
                if (lp != 0u) {
                    const uint8_t* src = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel;
                    dispatch_scale_row(model, kt, dst, src, sub_len, lp, false);
                } else {
                    std::memset(dst, 0, sub_len);
                }
            }
        });
        if (R < T) {
            parallel_memset_slab(slab1 + static_cast<size_t>(R) * sub_len,
                                 static_cast<size_t>(T - R) * sub_len, pool);
        }
        slab_lch_block_fft(codec, model, kt, slab1, 0u, sub_len, /*inverse=*/true, pool);

        // Zero-Tail Degree Check: z[T - (R - m) .. T - 1] == 0 across all lanes!
        std::atomic<uint64_t> sub_min_key{std::numeric_limits<uint64_t>::max()};
        const uint32_t tail_cnt = T - tail_start;
        auto check_tail = [&](uint32_t k_lo, uint32_t k_hi) noexcept {
            for (uint32_t k = k_lo; k < k_hi; ++k) {
                const uint8_t* row = slab1 + static_cast<size_t>(k) * sub_len;
                if (kt.or_reduce(row, sub_len) != 0u) {
                    const size_t lane = dispatch_first_nonzero_lane(model, kt, row, sub_len);
                    if (lane != kNoBadLane) atomic_min_key_update(sub_min_key, lane, k);
                }
            }
        };
        const uint32_t tail_cap = shard_ec_thread_cap(
            sat_mul_u64(static_cast<uint64_t>(tail_cnt), sub_len), pool);
        const uint32_t tail_nt = (tail_cnt >= 64u) ? std::min<uint32_t>(tail_cap, tail_cnt / 32u) : 1u;
        if (tail_nt > 1u) {
            (void)pool->dispatch_subset(tail_nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                const uint32_t k_lo = tail_start +
                    static_cast<uint32_t>((static_cast<uint64_t>(tail_cnt) * tid) / nthr);
                const uint32_t k_hi = tail_start +
                    static_cast<uint32_t>((static_cast<uint64_t>(tail_cnt) * (tid + 1u)) / nthr);
                check_tail(k_lo, k_hi);
            });
        } else {
            check_tail(tail_start, T);
        }
        const uint64_t best = sub_min_key.load(std::memory_order_acquire);
        if (best != std::numeric_limits<uint64_t>::max()) {
            return sub_base_lane + static_cast<size_t>(best >> 32u);
        }
        rel += sub_len;
        ++num_subs;
    }
    out_slab1_ready = (num_subs == 1u && slen <= ws.r_tile_bc);
    return kNoBadLane;
}

CHEETAH_NOINLINE void path_b_hr_commit_tile(const IErasureCodec* codec,
                           const ShardECModel& model,
                           const ShardECKernelTable& kt,
                           const ShardECWorkView& ws,
                           SupportState& sup,
                           const uint8_t* syn_buf,
                           size_t row_stride,
                           size_t row_rel_off,
                           size_t abs_off,
                           size_t slen,
                           void* const* orig_shards,
                           void* const* par_shards,
                           void* const* rec_orig,
                           void* const* rec_par,
                           bool correct_all,
                           PinnedThreadPool* pool,
                           bool reuse_slab1,
                           const ShardTailLayout* tail_tl = nullptr) noexcept {
    const uint32_t R = model.R;
    const uint32_t T = model.T;
    const size_t sb = model.f.sym_bytes;
    const size_t pkt = ws.part.pkt_bytes;
    const uint8_t* lam_par = ws.support_tables;
    const uint8_t* inv_lam_u = ws.support_tables + static_cast<size_t>(R) * sb;
    uint8_t* slab1 = ws.ov3b_slabs;
    uint8_t* slab2 = ws.ov3b_slabs + ws.ov3b_slab_stride_bc;

    // --- NW-6 Fastpath: Transposed Spectral Error-Value Recovery (`U^T`) ---
    // Recovers ALL `sup.m_D` dirty data shards (bulk + Block-0 spillover) directly from `B_0`
    // in O(e log^2 e) L1d/L2-hot chunked passes without touching `num_blocks` full T-row FFTs!
    if (sup.hr_nw6_active) {
        const size_t total_ov3b = size_t{2u} * ws.ov3b_slab_stride_bc;
        uint8_t* tree_base = ws.ov3b_slabs + (total_ov3b - sup.hr_nw6_tree_bytes);
        Nw6TreeView tv{};
        bool tree_ok = false;
        if (sup.hr_nw6_tree_built) {
            tree_ok = nw6_carve_tree_view(tree_base, sup.hr_nw6_tree_bytes, sup.m_D,
                                          sup.hr_nw6_q_obs, sup.hr_nw6_num_nodes,
                                          sup.hr_nw6_tree_syms, sup.hr_nw6_max_live_rows, sb, tv);
            tv.all_w_obs_one = sup.hr_nw6_all_w_one;
        } else {
            tree_ok = nw6_build_tree(model, kt, sup, tree_base, sup.hr_nw6_tree_bytes,
                                     slab2, ws.ov3b_slab_stride_bc - sup.hr_nw6_tree_bytes, tv);
            if (tree_ok) {
                sup.hr_nw6_tree_built = true;
                sup.hr_nw6_all_w_one = tv.all_w_obs_one;
            }
        }
        // Invariant: `prepare_support_tables` pre-verified `b_cnt == m_D` and 64B-aligned
        // `t_bytes + max(b_bytes, min_vec_bytes) <= ws.ov3b_slab_stride_bc`, and distinct valid
        // data coordinates disjoint from `B_0` guarantee nonzero `C(w_r)`, `P(w_r)`, `u_tf[i]`,
        // and `Z0[i]`. Never fall through to legacy Path B where `inv_lam_u[0..m_D)` was skipped.
        if (!tree_ok) {
            return;
        }
        {
            const bool preserve_slab1 = (reuse_slab1 && correct_all && sup.m_P > 0u);
            uint8_t* work_base = preserve_slab1 ? slab2 : ws.ov3b_slabs;
            const size_t avail_work =
                (preserve_slab1 ? ws.ov3b_slab_stride_bc : total_ov3b) - sup.hr_nw6_tree_bytes;
            const size_t max_rows = static_cast<size_t>(tv.max_live_rows);
            // Target L2-resident chunk width (`max_live_rows * target_chunk <= 1 MiB` on Zen 4 L2):
            //   q_obs >= 512 (<=1024 live rows): 1024 B (<= 1 MiB)
            //   q_obs == 256 (<= 512 live rows): 2048 B (<= 1 MiB)
            //   q_obs <= 128 (<= 256 live rows): 4096 B (<= 1 MiB; 1 pass on S=4096B!)
            const size_t target_chunk =
                (tv.q_obs >= 512u) ? size_t{1024u} : ((tv.q_obs >= 256u) ? size_t{2048u} : size_t{4096u});
            const uint32_t nt_cap = shard_ec_thread_cap(
                sat_mul_u64(static_cast<uint64_t>(tv.m_D) * uint64_t{16u}, slen), pool);
            size_t mt_target = target_chunk;
            if (nt_cap > 1u && slen >= size_t{2u} * pkt) {
                const size_t min_mt_chunk = pkt;
                const size_t ideal_per_thr = ((slen / nt_cap) / pkt) * pkt;
                if (ideal_per_thr >= min_mt_chunk && ideal_per_thr < mt_target) {
                    mt_target = ideal_per_thr;
                } else if (slen >= size_t{2u} * min_mt_chunk && min_mt_chunk < mt_target) {
                    mt_target = min_mt_chunk;
                }
            }
            const size_t cap_chunk = std::min<size_t>(mt_target, avail_work / max_rows);
            const size_t max_chunk = std::max<size_t>(pkt, (cap_chunk / pkt) * pkt);
            const size_t per_worker_bytes = max_rows * max_chunk;

            auto run_chunk = [&](size_t rel_off, size_t chunk_len, uint8_t* w_buf) noexcept {
                const uint32_t q_obs = tv.q_obs;
                const uint32_t m_D = tv.m_D;
                uint8_t* eta_root = w_buf;
                if (m_D < q_obs) {
                    std::memset(eta_root, 0, static_cast<size_t>(q_obs) * chunk_len);
                }
                if (tv.all_w_obs_one) {
                    for (uint32_t i = 0u; i < m_D; ++i) {
                        const uint32_t r = tv.b0_rows[i];
                        const uint8_t* src =
                            syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel_off;
                        std::memcpy(eta_root + static_cast<size_t>(r) * chunk_len, src, chunk_len);
                    }
                } else {
                    for (uint32_t i = 0u; i < m_D; ++i) {
                        const uint32_t r = tv.b0_rows[i];
                        const uint8_t* src =
                            syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel_off;
                        const uint32_t wr = model.f.load_sym(tv.w_obs, r);
                        if (wr == 1u) {
                            std::memcpy(eta_root + static_cast<size_t>(r) * chunk_len, src, chunk_len);
                        } else {
                            dispatch_scale_row(model, kt, eta_root + static_cast<size_t>(r) * chunk_len,
                                               src, chunk_len, wr, false);
                        }
                    }
                }
                nw6_apply_ut_vec_rec(model, kt, tv, sup, 0, eta_root,
                                     eta_root + static_cast<size_t>(q_obs) * chunk_len,
                                     chunk_len, abs_off + rel_off, orig_shards, rec_orig, tail_tl);
            };

            const size_t full_chunks = slen / max_chunk;
            const size_t max_workers_mem = (per_worker_bytes > 0u) ? (avail_work / per_worker_bytes) : 1u;
            const uint32_t nt = (full_chunks >= 2u && max_workers_mem >= 2u && nt_cap >= 2u)
                                    ? static_cast<uint32_t>(std::min<size_t>(
                                          std::min<size_t>(nt_cap, max_workers_mem), full_chunks))
                                    : 1u;
            if (nt > 1u) {
                const size_t n_total_chunks = ceil_div_sz(slen, max_chunk);
                (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                    const size_t c_lo = (n_total_chunks * tid) / nthr;
                    const size_t c_hi = (n_total_chunks * (tid + 1u)) / nthr;
                    uint8_t* w_buf = work_base + static_cast<size_t>(tid) * per_worker_bytes;
                    for (size_t c_idx = c_lo; c_idx < c_hi; ++c_idx) {
                        const size_t rel_c = c_idx * max_chunk;
                        const size_t rem_c = slen - rel_c;
                        size_t cur = 0u;
                        const size_t limit = std::min<size_t>(max_chunk, rem_c);
                        while (cur < limit) {
                            const size_t clen = next_sub_tile_len(pkt, limit - cur, max_chunk, true);
                            run_chunk(rel_c + cur, clen, w_buf);
                            cur += clen;
                        }
                    }
                });
            } else {
                size_t rel_c = 0u;
                while (rel_c < slen) {
                    const size_t clen = next_sub_tile_len(pkt, slen - rel_c, max_chunk, true);
                    run_chunk(rel_c, clen, work_base);
                    rel_c += clen;
                }
            }

            // If `!correct_all || sup.m_P == 0u`, we are 100% done (ZERO Block-0 FFTs needed!).
            if (!correct_all || sup.m_P == 0u) return;

            // Otherwise emit dirty parities via Block-0 `deriv(z) + FFT_0` (only 1 Block-0 FFT!).
            // Note: because `slab2` may overwrite `tree_base` on large `sub_len == r_tile_bc`,
            // invalidate `hr_nw6_tree_built` if `T * sub_len > ws.ov3b_slab_stride_bc - tree_bytes`.
            size_t rel_p = 0u;
            while (rel_p < slen) {
                const size_t sub_len = next_sub_tile_len(pkt, slen - rel_p, ws.r_tile_bc, true);
                const size_t sub_abs = abs_off + rel_p;
                const size_t slab_bytes = static_cast<size_t>(T) * sub_len;
                if (slab_bytes > ws.ov3b_slab_stride_bc - sup.hr_nw6_tree_bytes) {
                    sup.hr_nw6_tree_built = false;
                }
                if (!(reuse_slab1 && rel_p == 0u && sub_len == slen)) {
                    parallel_for_u32(R, 32u, sub_len, pool, [&](uint32_t r_lo, uint32_t r_hi) noexcept {
                        for (uint32_t r = r_lo; r < r_hi; ++r) {
                            const uint32_t lp = model.f.load_sym(lam_par, r);
                            uint8_t* dst = slab1 + static_cast<size_t>(r) * sub_len;
                            if (lp != 0u) {
                                const uint8_t* src =
                                    syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel_p;
                                dispatch_scale_row(model, kt, dst, src, sub_len, lp, false);
                            } else {
                                std::memset(dst, 0, sub_len);
                            }
                        }
                    });
                    if (R < T) {
                        parallel_memset_slab(slab1 + static_cast<size_t>(R) * sub_len,
                                             static_cast<size_t>(T - R) * sub_len, pool);
                    }
                    slab_lch_block_fft(codec, model, kt, slab1, 0u, sub_len, /*inverse=*/true, pool);
                }
                // slab1 is dead after this sub-tile: run deriv + FFT_0 in-place (skip slab2 memcpy!).
                slab_lch_formal_deriv(codec, model, kt, slab1, sub_len, pool);
                slab_lch_block_fft(codec, model, kt, slab1, 0u, sub_len, /*inverse=*/false, pool);
                parallel_for_u32(sup.m_P, 16u, sub_len, pool, [&](uint32_t i_lo, uint32_t i_hi) noexcept {
                    for (uint32_t i = i_lo; i < i_hi; ++i) {
                        const uint32_t p = sup.u_par[i];
                        const uint32_t sc = model.f.load_sym(inv_lam_u, sup.m_D + i);
                        uint8_t* row = slab1 + static_cast<size_t>(p) * sub_len;
                        const uint8_t* syn_p =
                            syn_buf + static_cast<size_t>(p) * row_stride + row_rel_off + rel_p;
                        if (tail_tl == nullptr && par_shards[p] == nullptr) {
                            uint8_t* dst_p = static_cast<uint8_t*>(rec_par[p]) + sub_abs;
                            dispatch_scale_row(model, kt, dst_p, row, sub_len, sc, false);
                            kt.mem_xor(dst_p, syn_p, sub_len);
                        } else {
                            dispatch_scale_row(model, kt, row, row, sub_len, sc, false);
                            kt.mem_xor(row, syn_p, sub_len);
                            emit_commit_out(par_shards[p] ? par_shards[p] : rec_par[p], sub_abs,
                                            row, sub_len, par_shards[p] != nullptr, kt, tail_tl);
                        }
                    }
                });
                rel_p += sub_len;
            }
            return;
        }
    }

    const uint32_t blk0_lo = ws.hr_blk_offsets[0];
    const uint32_t blk0_hi = ws.hr_blk_offsets[1];
    const bool need_blk0_spill = (blk0_lo < blk0_hi);
    const bool need_step3 = need_blk0_spill || (correct_all && sup.m_P > 0u);
    uint32_t last_dirty_blk = 0u;
    if (!need_step3) {
        for (uint32_t blk = 1u; blk < model.num_blocks; ++blk) {
            if (ws.hr_blk_offsets[blk] < ws.hr_blk_offsets[blk + 1u]) {
                last_dirty_blk = blk;
            }
        }
    }

    size_t rel = 0u;
    while (rel < slen) {
        const size_t sub_len = next_sub_tile_len(pkt, slen - rel, ws.r_tile_bc, true);
        const size_t sub_abs = abs_off + rel;
        const size_t slab_bytes = static_cast<size_t>(T) * sub_len;
        const size_t strip_len = path_b_hr_choose_strip_len(T, sub_len, pkt, pool);

        if (strip_len < sub_len) {
            // Strip-Major L1d/L2-Resident Single-Barrier Path B Commit:
            //   - Each strip `si` owns `T * strip_len` bytes (<= 32 KiB L1d on T=64, <= 256 KiB L2 on T=512).
            //   - Copies ONLY `z_rows = T - (R - m)` nonzero rows of `z` (2x less copy when m <= R/2!)
            //     and clobbers `slab1_s` in-place on `last_dirty_blk` when `!need_step3`!
            //   - On MT, all `num_strips` strips run in ONE `dispatch_subset` barrier with ZERO cross-core snoops!
            const size_t num_strips = sub_len / strip_len;
            const size_t strip_slab_bytes = static_cast<size_t>(T) * strip_len;
            const uint32_t m_tot = sup.m_D + sup.m_P;
            const uint32_t z_rows = (m_tot <= R) ? (T - (R - m_tot)) : T;
            const uint32_t sub_t = next_pow2_u32(std::max<uint32_t>(1u, z_rows));
            const uint32_t n_sub = (sub_t < T) ? (T / sub_t) : 1u;
            const bool try_subblock = (sub_t < T && n_sub <= 64u && (strip_len % pkt) == 0u);
            const size_t z_copy_bytes = static_cast<size_t>(z_rows) * strip_len;
            const size_t z_zero_bytes = strip_slab_bytes - z_copy_bytes;
            const size_t sub_zero_bytes = static_cast<size_t>(sub_t - z_rows) * strip_len;
            const bool have_slab1 = (reuse_slab1 && rel == 0u && sub_len == slen);

            // Precompute `bf` once per dirty bulk block (cached on stack for `blk < 64`, 0 per-strip inv!).
            uint32_t dirty_blks = 0u;
            std::array<uint32_t, 64> bf_cache{};
            for (uint32_t blk = 1u; blk < model.num_blocks; ++blk) {
                if (ws.hr_blk_offsets[blk] < ws.hr_blk_offsets[blk + 1u]) {
                    ++dirty_blks;
                    if (blk < 64u) {
                        bf_cache[blk] = model.f.inv(
                            eval_cantor_s_k(model.f, model.t_dim, cantor_point(model.f.bits, blk * T)));
                    }
                }
            }

            auto run_commit_strip = [&](size_t si, uint8_t* slab2_t) noexcept {
                const size_t pos = si * strip_len;
                const size_t strip_abs = sub_abs + pos;
                uint8_t* slab1_s = slab1 + si * strip_slab_bytes;

                if (!have_slab1) {
                    if (!codec->lch_block_scaled_ifft(slab1_s, syn_buf + row_rel_off + rel + pos,
                                                      row_stride, R, lam_par, strip_len)) {
                        for (uint32_t r = 0u; r < R; ++r) {
                            const uint32_t lp = model.f.load_sym(lam_par, r);
                            uint8_t* dst = slab1_s + static_cast<size_t>(r) * strip_len;
                            if (lp != 0u) {
                                const uint8_t* src =
                                    syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel + pos;
                                dispatch_scale_row(model, kt, dst, src, strip_len, lp, false);
                            } else {
                                std::memset(dst, 0, strip_len);
                            }
                        }
                        if (R < T) {
                            std::memset(slab1_s + static_cast<size_t>(R) * strip_len, 0,
                                        static_cast<size_t>(T - R) * strip_len);
                        }
                        slab_lch_block_fft(codec, model, kt, slab1_s, 0u, strip_len, /*inverse=*/true, nullptr);
                    }
                }

                for (uint32_t blk = 1u; blk < model.num_blocks; ++blk) {
                    const uint32_t b_lo = ws.hr_blk_offsets[blk];
                    const uint32_t b_hi = ws.hr_blk_offsets[blk + 1u];
                    if (b_lo == b_hi) continue;
                    const uint32_t bf = (blk < 64u)
                                            ? bf_cache[blk]
                                            : model.f.inv(eval_cantor_s_k(
                                                  model.f, model.t_dim, cantor_point(model.f.bits, blk * T)));
                    if (model.f.bits == 8u && T == 64u) {
                        uint8_t* emit_ptrs[64]{};
                        uint8_t  emit_scales[64]{};
                        uint64_t emit_xor_mask = 0u;
                        for (uint32_t k = b_lo; k < b_hi; ++k) {
                            const HrDirtyItem it = ws.hr_blk_items[k];
                            const uint32_t local_i = model.data_coord(it.data_idx) - blk * T;
                            const uint32_t sc = model.f.mul(bf, model.f.load_sym(inv_lam_u, it.u_data_pos));
                            emit_scales[local_i] = static_cast<uint8_t>(sc);
                            if (orig_shards[it.data_idx] == nullptr) {
                                emit_ptrs[local_i] = static_cast<uint8_t*>(rec_orig[it.data_idx]) + strip_abs;
                            } else {
                                emit_ptrs[local_i] = static_cast<uint8_t*>(orig_shards[it.data_idx]) + strip_abs;
                                emit_xor_mask |= (uint64_t{1u} << local_i);
                            }
                        }
                        if (codec->lch_block_fft_emit(slab1_s, z_rows, blk, strip_len,
                                                      emit_ptrs, emit_scales, emit_xor_mask)) {
                            continue;
                        }
                    }
                    bool handled_sub = false;
                    if (try_subblock) {
                        // Half-degree (`z[sub_t..T-1] == 0`) sub-block FFT shortcut:
                        // skips all `log2(T / sub_t)` top stages, skips empty sub-blocks,
                        // halves L1d/L2 slab footprint, and clobbers `slab1_s` on final sub-block!
                        uint64_t sb_mask = 0u;
                        uint32_t last_sb = 0u;
                        for (uint32_t k = b_lo; k < b_hi; ++k) {
                            const uint32_t local_i = model.data_coord(ws.hr_blk_items[k].data_idx) - blk * T;
                            const uint32_t sb_i = local_i / sub_t;
                            sb_mask |= (uint64_t{1u} << sb_i);
                            if (sb_i > last_sb) last_sb = sb_i;
                        }
                        handled_sub = true;
                        uint64_t rem_mask = sb_mask;
                        while (rem_mask != 0u) {
                            const uint32_t sb_i = static_cast<uint32_t>(std::countr_zero(rem_mask));
                            rem_mask &= (rem_mask - 1u);
                            const bool in_place = (!need_step3 && blk == last_dirty_blk && sb_i == last_sb);
                            uint8_t* work_sub = in_place ? slab1_s : slab2_t;
                            if (!in_place) {
                                if (z_copy_bytes > 0u) std::memcpy(work_sub, slab1_s, z_copy_bytes);
                                if (sub_zero_bytes > 0u) std::memset(work_sub + z_copy_bytes, 0, sub_zero_bytes);
                            } else if (sub_zero_bytes > 0u) {
                                std::memset(work_sub + z_copy_bytes, 0, sub_zero_bytes);
                            }
                            if (!codec->lch_subblock_fft(work_sub, sub_t, blk * T + sb_i * sub_t,
                                                         strip_len, /*inverse=*/false)) {
                                handled_sub = false;
                                break;
                            }
                            const uint32_t sb_lo = sb_i * sub_t;
                            const uint32_t sb_hi = sb_lo + sub_t;
                            for (uint32_t k = b_lo; k < b_hi; ++k) {
                                const HrDirtyItem it = ws.hr_blk_items[k];
                                const uint32_t local_i = model.data_coord(it.data_idx) - blk * T;
                                if (local_i < sb_lo || local_i >= sb_hi) continue;
                                const uint32_t sc = model.f.mul(bf, model.f.load_sym(inv_lam_u, it.u_data_pos));
                                const uint8_t* row = work_sub + static_cast<size_t>(local_i - sb_lo) * strip_len;
                                if (orig_shards[it.data_idx] == nullptr) {
                                    dispatch_scale_row(model, kt,
                                                       static_cast<uint8_t*>(rec_orig[it.data_idx]) + strip_abs,
                                                       row, strip_len, sc, false);
                                } else {
                                    dispatch_scale_row(model, kt,
                                                       static_cast<uint8_t*>(orig_shards[it.data_idx]) + strip_abs,
                                                       row, strip_len, sc, true);
                                }
                            }
                        }
                    }
                    if (!handled_sub) {
                        uint8_t* work_slab = (!need_step3 && blk == last_dirty_blk) ? slab1_s : slab2_t;
                        if (work_slab != slab1_s) {
                            if (z_copy_bytes > 0u) std::memcpy(work_slab, slab1_s, z_copy_bytes);
                            if (z_zero_bytes > 0u) std::memset(work_slab + z_copy_bytes, 0, z_zero_bytes);
                        }
                        slab_lch_block_fft(codec, model, kt, work_slab, blk, strip_len, /*inverse=*/false, nullptr);
                        for (uint32_t k = b_lo; k < b_hi; ++k) {
                            const HrDirtyItem it = ws.hr_blk_items[k];
                            const uint32_t local_i = model.data_coord(it.data_idx) - blk * T;
                            const uint32_t sc = model.f.mul(bf, model.f.load_sym(inv_lam_u, it.u_data_pos));
                            const uint8_t* row = work_slab + static_cast<size_t>(local_i) * strip_len;
                            if (orig_shards[it.data_idx] == nullptr) {
                                dispatch_scale_row(model, kt,
                                                   static_cast<uint8_t*>(rec_orig[it.data_idx]) + strip_abs,
                                                   row, strip_len, sc, false);
                            } else {
                                dispatch_scale_row(model, kt,
                                                   static_cast<uint8_t*>(orig_shards[it.data_idx]) + strip_abs,
                                                   row, strip_len, sc, true);
                            }
                        }
                    }
                }

                if (need_step3) {
                    slab_lch_formal_deriv(codec, model, kt, slab1_s, strip_len, nullptr);
                    slab_lch_block_fft(codec, model, kt, slab1_s, 0u, strip_len, /*inverse=*/false, nullptr);
                    if (need_blk0_spill) {
                        for (uint32_t k = blk0_lo; k < blk0_hi; ++k) {
                            const HrDirtyItem it = ws.hr_blk_items[k];
                            const uint32_t cd = model.data_coord(it.data_idx);
                            const uint32_t sc = model.f.load_sym(inv_lam_u, it.u_data_pos);
                            const uint8_t* row = slab1_s + static_cast<size_t>(cd) * strip_len;
                            if (orig_shards[it.data_idx] == nullptr) {
                                dispatch_scale_row(model, kt,
                                                   static_cast<uint8_t*>(rec_orig[it.data_idx]) + strip_abs,
                                                   row, strip_len, sc, false);
                            } else {
                                dispatch_scale_row(model, kt,
                                                   static_cast<uint8_t*>(orig_shards[it.data_idx]) + strip_abs,
                                                   row, strip_len, sc, true);
                            }
                        }
                    }
                    if (correct_all && sup.m_P > 0u) {
                        for (uint32_t i = 0u; i < sup.m_P; ++i) {
                            const uint32_t p = sup.u_par[i];
                            const uint32_t sc = model.f.load_sym(inv_lam_u, sup.m_D + i);
                            uint8_t* row = slab1_s + static_cast<size_t>(p) * strip_len;
                            const uint8_t* syn_p =
                                syn_buf + static_cast<size_t>(p) * row_stride + row_rel_off + rel + pos;
                            if (par_shards[p] == nullptr) {
                                uint8_t* dst_p = static_cast<uint8_t*>(rec_par[p]) + strip_abs;
                                dispatch_scale_row(model, kt, dst_p, row, strip_len, sc, false);
                                kt.mem_xor(dst_p, syn_p, strip_len);
                            } else {
                                dispatch_scale_row(model, kt, row, row, strip_len, sc, false);
                                kt.mem_xor(row, syn_p, strip_len);
                                kt.mem_xor(static_cast<uint8_t*>(par_shards[p]) + strip_abs, row, strip_len);
                            }
                        }
                    }
                }
            };

            const uint64_t total_work =
                sat_mul_u64(static_cast<uint64_t>(std::max<uint32_t>(1u, dirty_blks + (need_step3 ? 1u : 0u))),
                            slab_bytes);
            const uint32_t com_cap =
                shard_ec_thread_cap(total_work, pool, uint64_t{131072u}, uint64_t{32768u});
            const uint32_t nt = static_cast<uint32_t>(std::min<size_t>(com_cap, num_strips));
            if (nt > 1u) {
                (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                    uint8_t* slab2_t = slab2 + static_cast<size_t>(tid) * strip_slab_bytes;
                    const size_t s_lo = (num_strips * tid) / nthr;
                    const size_t s_hi = (num_strips * (tid + 1u)) / nthr;
                    for (size_t si = s_lo; si < s_hi; ++si) {
                        run_commit_strip(si, slab2_t);
                    }
                });
            } else {
                for (size_t si = 0u; si < num_strips; ++si) {
                    run_commit_strip(si, slab2);
                }
            }
            rel += sub_len;
            continue;
        }

        // 1. Compute z = IFFT_0(Syn_sub * lam_par) into slab1 (or reuse from Mode-1 Verify-Only!).
        if (!(reuse_slab1 && rel == 0u && sub_len == slen)) {
            parallel_for_u32(R, 32u, sub_len, pool, [&](uint32_t r_lo, uint32_t r_hi) noexcept {
                for (uint32_t r = r_lo; r < r_hi; ++r) {
                    const uint32_t lp = model.f.load_sym(lam_par, r);
                    uint8_t* dst = slab1 + static_cast<size_t>(r) * sub_len;
                    if (lp != 0u) {
                        const uint8_t* src = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel;
                        dispatch_scale_row(model, kt, dst, src, sub_len, lp, false);
                    } else {
                        std::memset(dst, 0, sub_len);
                    }
                }
            });
            if (R < T) {
                parallel_memset_slab(slab1 + static_cast<size_t>(R) * sub_len,
                                     static_cast<size_t>(T - R) * sub_len, pool);
            }
            slab_lch_block_fft(codec, model, kt, slab1, 0u, sub_len, /*inverse=*/true, pool);
        }

        // 2. Emit dirty bulk data blocks via CSR hr_blk_meta (clobber dead slab1 on last block,
        //    and fuse scale+memcpy/mem_xor directly into destination shard!).
        for (uint32_t blk = 1u; blk < model.num_blocks; ++blk) {
            const uint32_t b_lo = ws.hr_blk_offsets[blk];
            const uint32_t b_hi = ws.hr_blk_offsets[blk + 1u];
            if (b_lo == b_hi) continue;
            uint8_t* work_slab = (!need_step3 && blk == last_dirty_blk) ? slab1 : slab2;
            if (work_slab != slab1) {
                parallel_memcpy_slab(work_slab, slab1, slab_bytes, pool);
            }
            slab_lch_block_fft(codec, model, kt, work_slab, blk, sub_len, /*inverse=*/false, pool);
            const uint32_t bf = model.f.inv(
                eval_cantor_s_k(model.f, model.t_dim, cantor_point(model.f.bits, blk * T)));
            const uint32_t b_cnt = b_hi - b_lo;
            parallel_for_u32(b_cnt, 16u, sub_len, pool, [&](uint32_t off_lo, uint32_t off_hi) noexcept {
                for (uint32_t k = b_lo + off_lo; k < b_lo + off_hi; ++k) {
                    const HrDirtyItem it = ws.hr_blk_items[k];
                    const uint32_t local_i = model.data_coord(it.data_idx) - blk * T;
                    const uint32_t sc = model.f.mul(bf, model.f.load_sym(inv_lam_u, it.u_data_pos));
                    const uint8_t* row = work_slab + static_cast<size_t>(local_i) * sub_len;
                    emit_scaled_commit_out(
                        model, kt,
                        orig_shards[it.data_idx] ? orig_shards[it.data_idx] : rec_orig[it.data_idx],
                        sub_abs, row, sub_len, sc, orig_shards[it.data_idx] != nullptr, tail_tl);
                }
            });
        }

        // 3. Emit Block-0 spillover data & dirty parities via in-place deriv(z) + FFT_0 on dead slab1!
        if (need_step3) {
            slab_lch_formal_deriv(codec, model, kt, slab1, sub_len, pool);
            slab_lch_block_fft(codec, model, kt, slab1, 0u, sub_len, /*inverse=*/false, pool);

            if (need_blk0_spill) {
                parallel_for_u32(blk0_hi - blk0_lo, 16u, sub_len, pool,
                                 [&](uint32_t off_lo, uint32_t off_hi) noexcept {
                    for (uint32_t k = blk0_lo + off_lo; k < blk0_lo + off_hi; ++k) {
                        const HrDirtyItem it = ws.hr_blk_items[k];
                        const uint32_t cd = model.data_coord(it.data_idx);
                        const uint32_t sc = model.f.load_sym(inv_lam_u, it.u_data_pos);
                        const uint8_t* row = slab1 + static_cast<size_t>(cd) * sub_len;
                        emit_scaled_commit_out(
                            model, kt,
                            orig_shards[it.data_idx] ? orig_shards[it.data_idx] : rec_orig[it.data_idx],
                            sub_abs, row, sub_len, sc, orig_shards[it.data_idx] != nullptr, tail_tl);
                    }
                });
            }
            if (correct_all && sup.m_P > 0u) {
                parallel_for_u32(sup.m_P, 16u, sub_len, pool, [&](uint32_t i_lo, uint32_t i_hi) noexcept {
                    for (uint32_t i = i_lo; i < i_hi; ++i) {
                        const uint32_t p = sup.u_par[i];
                        const uint32_t sc = model.f.load_sym(inv_lam_u, sup.m_D + i);
                        uint8_t* row = slab1 + static_cast<size_t>(p) * sub_len;
                        const uint8_t* syn_p = syn_buf + static_cast<size_t>(p) * row_stride + row_rel_off + rel;
                        if (tail_tl == nullptr && par_shards[p] == nullptr) {
                            uint8_t* dst_p = static_cast<uint8_t*>(rec_par[p]) + sub_abs;
                            dispatch_scale_row(model, kt, dst_p, row, sub_len, sc, false);
                            kt.mem_xor(dst_p, syn_p, sub_len);
                        } else {
                            dispatch_scale_row(model, kt, row, row, sub_len, sc, false);
                            kt.mem_xor(row, syn_p, sub_len);
                            emit_commit_out(par_shards[p] ? par_shards[p] : rec_par[p], sub_abs,
                                            row, sub_len, par_shards[p] != nullptr, kt, tail_tl);
                        }
                    }
                });
            }
        }
        rel += sub_len;
    }
}

// --- Path C: Low-Rate Clean-Block Shortcut & Streaming Syndrome-Domain Alg 4 ---

// Compute `b0` into `slab1` for sub-tile `[rel, rel + sub_len)`.
// - If Clean-Block Shortcut: ALSO leaves `coeffs` live in `slab2`, and in verify mode ALWAYS
//   populates BOTH `slab1` (`b0`) and `slab2` (`coeffs`) while accumulating minimum `bad_lane`
// across degree checks and clean-data checks.
// - If General Alg 4: MANDATORY full Block-0 clear (`memset(slab1, 0, T * sub_len)`) on EVERY
// sub-tile reuse before loading scaled surviving spillover parities, then
//   computes `b0` (incl. spillover extrapolation) into `slab1`.
size_t path_c_compute_b0_subtile(const IErasureCodec* codec,
                                 const ShardECModel& model,
                                 const ShardECKernelTable& kt,
                                 const ShardECWorkView& ws,
                                 const SupportState& sup,
                                 const uint8_t* syn_buf,
                                 size_t row_stride,
                                 size_t row_rel_off,
                                 size_t rel,
                                 size_t sub_len,
                                 bool verify_mode,
                                 PinnedThreadPool* pool) noexcept {
    const uint32_t K = model.K;
    const uint32_t R = model.R;
    const uint32_t T = model.T;
    const size_t sb = model.f.sym_bytes;
    const size_t slab_bytes = static_cast<size_t>(T) * sub_len;
    uint8_t* slab1 = ws.ov3b_slabs;
    uint8_t* slab2 = ws.ov3b_slabs + ws.ov3b_slab_stride_bc;

    if (sup.lr_has_clean_blk) {
        const uint32_t cb = sup.lr_clean_blk;
        const uint32_t base_cb = (cb - 1u) * T;
        parallel_for_u32(T, 32u, sub_len, pool, [&](uint32_t i_lo, uint32_t i_hi) noexcept {
            for (uint32_t i = i_lo; i < i_hi; ++i) {
                std::memcpy(slab2 + static_cast<size_t>(i) * sub_len,
                            syn_buf + static_cast<size_t>(base_cb + i) * row_stride + row_rel_off + rel,
                            sub_len);
            }
        });
        slab_lch_block_fft(codec, model, kt, slab2, cb, sub_len, /*inverse=*/true, pool);

        std::atomic<uint64_t> min_key{std::numeric_limits<uint64_t>::max()};
        if (verify_mode && model.desc.has_spillover && T > K) {
            const uint32_t deg_cnt = T - K;
            parallel_for_u32(deg_cnt, 32u, sub_len, pool, [&](uint32_t off_lo, uint32_t off_hi) noexcept {
                for (uint32_t i = K + off_lo; i < K + off_hi; ++i) {
                    const uint8_t* row = slab2 + static_cast<size_t>(i) * sub_len;
                    if (kt.or_reduce(row, sub_len) != 0u) {
                        const size_t lane = dispatch_first_nonzero_lane(model, kt, row, sub_len);
                        if (lane != kNoBadLane) atomic_min_key_update(min_key, lane, i);
                    }
                }
            });
            // Early-exit ONLY if lane 0 failed (no smaller lane can exist in this sub-tile!).
            const uint64_t best0 = min_key.load(std::memory_order_acquire);
            if (best0 != std::numeric_limits<uint64_t>::max() && (best0 >> 32u) == 0u) {
                return 0u;
            }
        }
        parallel_memcpy_slab(slab1, slab2, slab_bytes, pool);
        slab_lch_block_fft(codec, model, kt, slab1, 0u, sub_len, /*inverse=*/false, pool);

        if (verify_mode) {
            parallel_for_u32(K, 32u, sub_len, pool, [&](uint32_t j_lo, uint32_t j_hi) noexcept {
                uint32_t ud_i = static_cast<uint32_t>(
                    std::lower_bound(sup.u_data, sup.u_data + sup.m_D, j_lo) - sup.u_data);
                for (uint32_t j = j_lo; j < j_hi; ++j) {
                    if (ud_i < sup.m_D && sup.u_data[ud_i] == j) {
                        ++ud_i;
                        continue;
                    }
                    const uint8_t* row = slab1 + static_cast<size_t>(j) * sub_len;
                    if (kt.or_reduce(row, sub_len) != 0u) {
                        const size_t lane = dispatch_first_nonzero_lane(model, kt, row, sub_len);
                        if (lane != kNoBadLane) atomic_min_key_update(min_key, lane, j);
                    }
                }
            });
            if (!model.desc.has_spillover && T > K) {
                const uint32_t pad_cnt = T - K;
                parallel_for_u32(pad_cnt, 32u, sub_len, pool, [&](uint32_t off_lo, uint32_t off_hi) noexcept {
                    for (uint32_t j = K + off_lo; j < K + off_hi; ++j) {
                        const uint8_t* row = slab1 + static_cast<size_t>(j) * sub_len;
                        if (kt.or_reduce(row, sub_len) != 0u) {
                            const size_t lane = dispatch_first_nonzero_lane(model, kt, row, sub_len);
                            if (lane != kNoBadLane) atomic_min_key_update(min_key, lane, j);
                        }
                    }
                });
            }
            const uint64_t best = min_key.load(std::memory_order_acquire);
            if (best != std::numeric_limits<uint64_t>::max()) {
                return static_cast<size_t>(best >> 32u);
            }
        }
        return kNoBadLane;
    }

    // General Alg 4 Fallback: MANDATORY full Block-0 clear on EVERY sub-tile reuse
    const uint8_t* lam_par = ws.support_tables;
    const uint8_t* inv_lam_d = ws.support_tables + static_cast<size_t>(R) * sb;
    parallel_memset_slab(slab1, slab_bytes, pool);

    if (model.desc.has_spillover) {
        parallel_for_u32(model.desc.spill_count, 32u, sub_len, pool,
                         [&](uint32_t s_lo, uint32_t s_hi) noexcept {
            for (uint32_t s_i = s_lo; s_i < s_hi; ++s_i) {
                const uint32_t r = model.desc.bulk_r + s_i;
                const uint32_t lp = model.f.load_sym(lam_par, r);
                if (lp != 0u) {
                    const uint8_t* src = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel;
                    dispatch_scale_row(model, kt, slab1 + static_cast<size_t>(K + s_i) * sub_len,
                                       src, sub_len, lp, false);
                }
            }
        });
    }
    slab_lch_block_fft(codec, model, kt, slab1, 0u, sub_len, /*inverse=*/true, pool);
    slab_lch_formal_deriv(codec, model, kt, slab1, sub_len, pool);

    // Accumulate bulk parity blocks blk = 1 .. num_blocks - 1 into slab1 (using slab2)!
    for (uint32_t blk = 1u; blk < model.num_blocks; ++blk) {
        const uint32_t base = (blk - 1u) * T;
        if (base >= model.desc.bulk_r) break;
        const uint32_t cnt = std::min<uint32_t>(T, model.desc.bulk_r - base);
        parallel_memset_slab(slab2, slab_bytes, pool);
        std::atomic<uint32_t> any_nz{0u};
        parallel_for_u32(cnt, 32u, sub_len, pool, [&](uint32_t i_lo, uint32_t i_hi) noexcept {
            bool local_nz = false;
            for (uint32_t i = i_lo; i < i_hi; ++i) {
                const uint32_t r = base + i;
                const uint32_t lp = model.f.load_sym(lam_par, r);
                if (lp != 0u) {
                    const uint8_t* src = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel;
                    if (kt.or_reduce(src, sub_len) != 0u) {
                        dispatch_scale_row(model, kt, slab2 + static_cast<size_t>(i) * sub_len,
                                           src, sub_len, lp, false);
                        local_nz = true;
                    }
                }
            }
            if (local_nz) any_nz.store(1u, std::memory_order_relaxed);
        });
        if (any_nz.load(std::memory_order_acquire) == 0u) continue;
        slab_lch_block_fft(codec, model, kt, slab2, blk, sub_len, /*inverse=*/true, pool);
        const uint32_t bf = model.f.inv(
            eval_cantor_s_k(model.f, model.t_dim, cantor_point(model.f.bits, blk * T)));
        parallel_for_u32(T, 32u, sub_len, pool, [&](uint32_t i_lo, uint32_t i_hi) noexcept {
            for (uint32_t i = i_lo; i < i_hi; ++i) {
                dispatch_scale_row(model, kt, slab1 + static_cast<size_t>(i) * sub_len,
                                   slab2 + static_cast<size_t>(i) * sub_len, sub_len, bf, true);
            }
        });
    }

    // Evaluate ev0 = FFT_0(g) in-place in slab1, then extract b0[d] = ev0[d] * inv_lam_d[d]!
    slab_lch_block_fft(codec, model, kt, slab1, 0u, sub_len, /*inverse=*/false, pool);
    parallel_for_u32(T, 32u, sub_len, pool, [&](uint32_t j_lo, uint32_t j_hi) noexcept {
        uint32_t ud_i = static_cast<uint32_t>(
            std::lower_bound(sup.u_data, sup.u_data + sup.m_D, j_lo) - sup.u_data);
        for (uint32_t j = j_lo; j < j_hi; ++j) {
            uint8_t* row = slab1 + static_cast<size_t>(j) * sub_len;
            if (ud_i < sup.m_D && sup.u_data[ud_i] == j) {
                const uint32_t sc = model.f.load_sym(inv_lam_d, j);
                dispatch_scale_row(model, kt, row, row, sub_len, sc, false);
                ++ud_i;
            } else {
                std::memset(row, 0, sub_len);
            }
        }
    });

    // Extrapolate Block-0 spillover slots b0[K .. T-1] when LR Spillover!
    if (model.desc.has_spillover) {
        const uint32_t d_gap = model.d_gap;
        if (model.has_plan_mini_tables()) {
            parallel_memset_slab(slab2, slab_bytes, pool);
            parallel_for_u32(sup.m_D, 16u, sub_len, pool, [&](uint32_t i_lo, uint32_t i_hi) noexcept {
                for (uint32_t i = i_lo; i < i_hi; ++i) {
                    const uint32_t d = sup.u_data[i];
                    dispatch_scale_row(model, kt, slab2 + static_cast<size_t>(d) * sub_len,
                                       slab1 + static_cast<size_t>(d) * sub_len,
                                       sub_len, model.mini_lam_surv_at(d), false);
                }
            });
            slab_lch_block_fft(codec, model, kt, slab2, 0u, sub_len, /*inverse=*/true, pool);
            slab_lch_formal_deriv(codec, model, kt, slab2, sub_len, pool);
            slab_lch_block_fft(codec, model, kt, slab2, 0u, sub_len, /*inverse=*/false, pool);
            parallel_for_u32(d_gap, 16u, sub_len, pool, [&](uint32_t j_lo, uint32_t j_hi) noexcept {
                for (uint32_t j = j_lo; j < j_hi; ++j) {
                    dispatch_scale_row(model, kt, slab1 + static_cast<size_t>(K + j) * sub_len,
                                       slab2 + static_cast<size_t>(K + j) * sub_len,
                                       sub_len, model.mini_inv_lam_d_at(j), false);
                }
            });
        } else {
            for (uint32_t j = 0u; j < d_gap; ++j) {
                uint8_t* dst = slab1 + static_cast<size_t>(K + j) * sub_len;
                const uint32_t inv_qd_der = model.f.inv(model.qd_di.eval_cantor(model.f, K + j, true));
                const uint32_t w_kj = cantor_point(model.f.bits, K + j);
                for (uint32_t i = 0u; i < sup.m_D; ++i) {
                    const uint32_t d = sup.u_data[i];
                    const uint32_t qd_d = model.qd_di.eval_cantor(model.f, d, false);
                    const uint32_t coef = model.f.mul(
                        model.f.mul(inv_qd_der, qd_d),
                        model.f.inv(w_kj ^ cantor_point(model.f.bits, d)));
                    if (coef != 0u) {
                        dispatch_scale_row(model, kt, dst,
                                           slab1 + static_cast<size_t>(d) * sub_len,
                                           sub_len, coef, true);
                    }
                }
            }
        }
    }
    return kNoBadLane;
}

CHEETAH_NOINLINE size_t path_c_lr_verify_only_tile(const IErasureCodec* codec,
                                  const ShardECModel& model,
                                  const ShardECKernelTable& kt,
                                  const ShardECWorkView& ws,
                                  const SupportState& sup,
                                  const uint8_t* syn_buf,
                                  size_t row_stride,
                                  size_t row_rel_off,
                                  size_t slen,
                                  PinnedThreadPool* pool,
                                  bool& out_slab1_ready) noexcept {
    out_slab1_ready = false;
    const uint32_t K = model.K;
    const uint32_t T = model.T;
    const size_t sb = model.f.sym_bytes;
    const size_t pkt = ws.part.pkt_bytes;
    uint8_t* slab1 = ws.ov3b_slabs;
    uint8_t* slab2 = ws.ov3b_slabs + ws.ov3b_slab_stride_bc;

    size_t rel = 0u;
    size_t num_subs = 0u;
    while (rel < slen) {
        const size_t sub_len = next_sub_tile_len(pkt, slen - rel, ws.r_tile_bc, true);
        const size_t sub_base_lane = rel / sb;
        const size_t slab_bytes = static_cast<size_t>(T) * sub_len;

        size_t min_bad = path_c_compute_b0_subtile(
            codec, model, kt, ws, sup, syn_buf, row_stride, row_rel_off, rel, sub_len,
            /*verify_mode=*/true, pool);
        // Early-exit ONLY on lane 0; otherwise keep checking spillover + bulk blocks!
        if (min_bad == 0u) return sub_base_lane;

        // LIVE-b0 ORDERING: check clean Block-0 spillover parities WHILE b0 is live in slab1!
        if (model.desc.has_spillover && model.desc.spill_count > 0u) {
            std::atomic<uint64_t> spill_min{std::numeric_limits<uint64_t>::max()};
            parallel_for_u32(model.desc.spill_count, 32u, sub_len, pool,
                             [&](uint32_t s_lo, uint32_t s_hi) noexcept {
                uint32_t up_i = static_cast<uint32_t>(
                    std::lower_bound(sup.u_par, sup.u_par + sup.m_P, model.desc.bulk_r + s_lo) - sup.u_par);
                for (uint32_t s_i = s_lo; s_i < s_hi; ++s_i) {
                    const uint32_t r = model.desc.bulk_r + s_i;
                    if (up_i < sup.m_P && sup.u_par[up_i] == r) {
                        ++up_i;
                        continue;
                    }
                    const uint8_t* b0_row = slab1 + static_cast<size_t>(K + s_i) * sub_len;
                    const uint8_t* syn_r = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel;
                    if (kt.xor_cmp_or_reduce(b0_row, syn_r, sub_len) != 0u) {
                        const size_t lane = dispatch_first_diff_lane(model, kt, b0_row, syn_r, sub_len);
                        if (lane != kNoBadLane) atomic_min_key_update(spill_min, lane, r);
                    }
                }
            });
            const uint64_t sb_best = spill_min.load(std::memory_order_acquire);
            if (sb_best != std::numeric_limits<uint64_t>::max()) {
                const size_t l = static_cast<size_t>(sb_best >> 32u);
                if (l < min_bad) min_bad = l;
                if (min_bad == 0u) return sub_base_lane;
            }
        }

        // NOW obtain `coeffs` in slab1 (either copy from slab2 on clean-block, or in-place IFFT_0(b0))!
        if (sup.lr_has_clean_blk) {
            parallel_memcpy_slab(slab1, slab2, slab_bytes, pool);
        } else {
            slab_lch_block_fft(codec, model, kt, slab1, 0u, sub_len, /*inverse=*/true, pool);
        }

        // Stream bulk parity blocks into slab2, checking clean parities ONLY!
        uint32_t up_cursor = 0u;
        for (uint32_t blk = 1u; blk < model.num_blocks; ++blk) {
            const uint32_t base = (blk - 1u) * T;
            if (base >= model.desc.bulk_r) break;
            if (sup.lr_has_clean_blk && blk == sup.lr_clean_blk) continue;
            const uint32_t cnt = std::min<uint32_t>(T, model.desc.bulk_r - base);
            while (up_cursor < sup.m_P && sup.u_par[up_cursor] < base) ++up_cursor;

            uint32_t dirty_in_blk = 0u;
            for (uint32_t u = up_cursor; u < sup.m_P && sup.u_par[u] < base + cnt; ++u) ++dirty_in_blk;
            if (dirty_in_blk == cnt) continue;

            parallel_memcpy_slab(slab2, slab1, slab_bytes, pool);
            slab_lch_block_fft(codec, model, kt, slab2, blk, sub_len, /*inverse=*/false, pool);
            std::atomic<uint64_t> blk_min{std::numeric_limits<uint64_t>::max()};
            parallel_for_u32(cnt, 32u, sub_len, pool, [&](uint32_t i_lo, uint32_t i_hi) noexcept {
                uint32_t u_local = static_cast<uint32_t>(
                    std::lower_bound(sup.u_par, sup.u_par + sup.m_P, base + i_lo) - sup.u_par);
                for (uint32_t i = i_lo; i < i_hi; ++i) {
                    const uint32_t r = base + i;
                    if (u_local < sup.m_P && sup.u_par[u_local] == r) {
                        ++u_local;
                        continue;
                    }
                    const uint8_t* ev_i = slab2 + static_cast<size_t>(i) * sub_len;
                    const uint8_t* syn_r = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel;
                    if (kt.xor_cmp_or_reduce(ev_i, syn_r, sub_len) != 0u) {
                        const size_t lane = dispatch_first_diff_lane(model, kt, ev_i, syn_r, sub_len);
                        if (lane != kNoBadLane) atomic_min_key_update(blk_min, lane, r);
                    }
                }
            });
            const uint64_t bb = blk_min.load(std::memory_order_acquire);
            if (bb != std::numeric_limits<uint64_t>::max()) {
                const size_t l = static_cast<size_t>(bb >> 32u);
                if (l < min_bad) min_bad = l;
                if (min_bad == 0u) return sub_base_lane;
            }
        }
        if (min_bad != kNoBadLane) return sub_base_lane + min_bad;
        rel += sub_len;
        ++num_subs;
    }
    out_slab1_ready = (num_subs == 1u);  // slab1 holds exact `coeffs`!
    return kNoBadLane;
}

CHEETAH_NOINLINE void path_c_lr_commit_tile(const IErasureCodec* codec,
                           const ShardECModel& model,
                           const ShardECKernelTable& kt,
                           const ShardECWorkView& ws,
                           const SupportState& sup,
                           const uint8_t* syn_buf,
                           size_t row_stride,
                           size_t row_rel_off,
                           size_t abs_off,
                           size_t slen,
                           void* const* orig_shards,
                           void* const* par_shards,
                           void* const* rec_orig,
                           void* const* rec_par,
                           bool correct_all,
                           PinnedThreadPool* pool,
                           bool reuse_coeffs_in_slab1,
                           const ShardTailLayout* tail_tl = nullptr) noexcept {
    const uint32_t K = model.K;
    const uint32_t T = model.T;
    const size_t pkt = ws.part.pkt_bytes;
    uint8_t* slab1 = ws.ov3b_slabs;
    uint8_t* slab2 = ws.ov3b_slabs + ws.ov3b_slab_stride_bc;

    size_t rel = 0u;
    while (rel < slen) {
        const size_t sub_len = next_sub_tile_len(pkt, slen - rel, ws.r_tile_bc, true);
        const size_t sub_abs = abs_off + rel;
        const size_t slab_bytes = static_cast<size_t>(T) * sub_len;
        const bool fast_reuse = (reuse_coeffs_in_slab1 && rel == 0u && sub_len == slen);

        const uint8_t* b0_slab = slab1;
        if (fast_reuse) {
            // slab1 ALREADY holds exact `coeffs` from Mode-1 Verify-Only!
            // Compute b0 = FFT_0(coeffs) into slab2 while keeping `coeffs` live in slab1!
            parallel_memcpy_slab(slab2, slab1, slab_bytes, pool);
            slab_lch_block_fft(codec, model, kt, slab2, 0u, sub_len, /*inverse=*/false, pool);
            b0_slab = slab2;
        } else {
            (void)path_c_compute_b0_subtile(
                codec, model, kt, ws, sup, syn_buf, row_stride, row_rel_off, rel, sub_len,
                /*verify_mode=*/false, pool);
        }

        // LIVE-b0 ORDERING: emit dirty data AND dirty Block-0 spillover parities
        // (`Syn_sub[r] ^ b0[K + s_i]`, NEVER bare `b0[K + s_i]`!) BEFORE overwriting b0!
        parallel_for_u32(sup.m_D, 16u, sub_len, pool, [&](uint32_t i_lo, uint32_t i_hi) noexcept {
            for (uint32_t i = i_lo; i < i_hi; ++i) {
                const uint32_t d = sup.u_data[i];
                const uint8_t* b0_d = b0_slab + static_cast<size_t>(d) * sub_len;
                emit_commit_out(orig_shards[d] ? orig_shards[d] : rec_orig[d], sub_abs,
                                b0_d, sub_len, orig_shards[d] != nullptr, kt, tail_tl);
            }
        });

        if (correct_all && sup.m_P > 0u) {
            if (model.desc.has_spillover && model.desc.spill_count > 0u) {
                const uint32_t sp_lo = static_cast<uint32_t>(
                    std::lower_bound(sup.u_par, sup.u_par + sup.m_P, model.desc.bulk_r) - sup.u_par);
                const uint32_t sp_cnt = sup.m_P - sp_lo;
                if (sp_cnt > 0u) {
                    parallel_for_u32(sp_cnt, 16u, sub_len, pool, [&](uint32_t o_lo, uint32_t o_hi) noexcept {
                        for (uint32_t idx = sp_lo + o_lo; idx < sp_lo + o_hi; ++idx) {
                            const uint32_t r = sup.u_par[idx];
                            const uint32_t s_i = r - model.desc.bulk_r;
                            const uint8_t* b0_row = b0_slab + static_cast<size_t>(K + s_i) * sub_len;
                            const uint8_t* syn_r = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel;
                            if (tail_tl != nullptr) [[unlikely]] {
                                alignas(64) uint8_t tmp_pkt[128];
                                kt.mem_xor3(tmp_pkt, syn_r, b0_row, sub_len);
                                emit_commit_out(par_shards[r] ? par_shards[r] : rec_par[r], sub_abs,
                                                tmp_pkt, sub_len, par_shards[r] != nullptr, kt, tail_tl);
                            } else if (par_shards[r] == nullptr) {
                                kt.mem_xor3(static_cast<uint8_t*>(rec_par[r]) + sub_abs, syn_r, b0_row, sub_len);
                            } else {
                                uint8_t* dst = static_cast<uint8_t*>(par_shards[r]) + sub_abs;
                                kt.mem_xor(dst, syn_r, sub_len);
                                kt.mem_xor(dst, b0_row, sub_len);
                            }
                        }
                    });
                }
            }

            // Check if any dirty parity lies in bulk blocks [0 .. bulk_r)
            if (sup.u_par[0] < model.desc.bulk_r) {
                if (!fast_reuse) {
                    if (sup.lr_has_clean_blk) {
                        parallel_memcpy_slab(slab1, slab2, slab_bytes, pool);
                    } else {
                        slab_lch_block_fft(codec, model, kt, slab1, 0u, sub_len, /*inverse=*/true, pool);
                    }
                }

                uint32_t up_cursor = 0u;
                for (uint32_t blk = 1u; blk < model.num_blocks; ++blk) {
                    const uint32_t base = (blk - 1u) * T;
                    if (base >= model.desc.bulk_r) break;
                    if (sup.lr_has_clean_blk && blk == sup.lr_clean_blk) continue;
                    const uint32_t cnt = std::min<uint32_t>(T, model.desc.bulk_r - base);
                    while (up_cursor < sup.m_P && sup.u_par[up_cursor] < base) ++up_cursor;
                    if (up_cursor >= sup.m_P || sup.u_par[up_cursor] >= base + cnt) continue;
                    const uint32_t b_start = up_cursor;
                    while (up_cursor < sup.m_P && sup.u_par[up_cursor] < base + cnt) ++up_cursor;
                    const uint32_t b_cnt = up_cursor - b_start;

                    parallel_memcpy_slab(slab2, slab1, slab_bytes, pool);
                    slab_lch_block_fft(codec, model, kt, slab2, blk, sub_len, /*inverse=*/false, pool);
                    parallel_for_u32(b_cnt, 16u, sub_len, pool, [&](uint32_t o_lo, uint32_t o_hi) noexcept {
                        for (uint32_t idx = b_start + o_lo; idx < b_start + o_hi; ++idx) {
                            const uint32_t r = sup.u_par[idx];
                            const uint32_t i = r - base;
                            const uint8_t* ev_i = slab2 + static_cast<size_t>(i) * sub_len;
                            const uint8_t* syn_r = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel;
                            if (tail_tl != nullptr) [[unlikely]] {
                                alignas(64) uint8_t tmp_pkt[128];
                                kt.mem_xor3(tmp_pkt, syn_r, ev_i, sub_len);
                                emit_commit_out(par_shards[r] ? par_shards[r] : rec_par[r], sub_abs,
                                                tmp_pkt, sub_len, par_shards[r] != nullptr, kt, tail_tl);
                            } else if (par_shards[r] == nullptr) {
                                kt.mem_xor3(static_cast<uint8_t*>(rec_par[r]) + sub_abs, syn_r, ev_i, sub_len);
                            } else {
                                uint8_t* dst = static_cast<uint8_t*>(par_shards[r]) + sub_abs;
                                kt.mem_xor(dst, syn_r, sub_len);
                                kt.mem_xor(dst, ev_i, sub_len);
                            }
                        }
                    });
                }
            }
        }
        rel += sub_len;
    }
}

// ============================================================================
// Section 10: Drivers (Mode 1 & Mode 2) & Public Entry Points
// ============================================================================

inline void set_dirty_bit(uint8_t* bits, size_t idx) noexcept {
    bits[idx >> 3u] |= static_cast<uint8_t>(1u << (idx & 7u));
}

inline bool is_dirty_bit(const uint8_t* bits, size_t idx) noexcept {
    return (bits[idx >> 3u] & static_cast<uint8_t>(1u << (idx & 7u))) != 0u;
}

// Compute raw syndrome slice Syn[0..R-1][0..slen) for stripe byte range [abs_off, abs_off + slen)
// into `syn_buf + r * row_stride + row_rel_off`. Returns true iff ANY byte in the slice is nonzero.
// Dispatches `codec->encode_slice_zero_null` and maps CodecStatus cleanly.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
bool compute_syn_slice_aligned(const IErasureCodec* codec,
                               const ShardECModel& model,
                               const ShardECKernelTable& kt,
                               ShardECWorkView& ws,
                               const void* const* orig_shards,
                               const void* const* par_shards,
                               size_t row_stride,
                               size_t row_rel_off,
                               size_t abs_off,
                               size_t slen,
                               PinnedThreadPool* pool,
                               CodecStatus& out_st) {
    const uint32_t R = model.R;
    for (uint32_t r = 0u; r < R; ++r) {
        ws.syn_ptrs[r] = ws.syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off;
    }
    NonOwningWs enc_ws(ws.ov1_enc_ws, ws.ov1_enc_bytes);
    const uint64_t enc_bytes = sat_mul_u64(static_cast<uint64_t>(model.N), slen);
    PinnedThreadPool* enc_pool = (enc_bytes >= uint64_t{262144u}) ? pool : nullptr;
    out_st = codec->encode_slice_zero_null(orig_shards, abs_off, ws.syn_ptrs, slen, enc_ws.ws, enc_pool);
    if (out_st != CodecStatus::Ok) return false;

    std::atomic<uint32_t> any_nz{0u};
    const size_t total_bytes = static_cast<size_t>(R) * slen;
    const uint32_t syn_cap = shard_ec_thread_cap(static_cast<uint64_t>(total_bytes), pool);

    if (syn_cap > 1u && R < 64u && slen >= size_t{16384u}) {
        // Small R with large slice: split 64B-aligned byte chunks across workers!
        const size_t n64 = slen >> 6u;
        const uint32_t nt = static_cast<uint32_t>(std::min<size_t>(
            syn_cap, std::min<size_t>(n64, slen / size_t{4096u})));
        if (nt > 1u) {
            (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                const size_t b_lo = mul_div_size_safe(n64, tid, nthr) << 6u;
                const size_t b_hi = (tid + 1u == nthr)
                                        ? slen
                                        : (mul_div_size_safe(n64, tid + 1u, nthr) << 6u);
                if (b_hi <= b_lo) return;
                const size_t chunk = b_hi - b_lo;
                uint8_t local_or = 0u;
                for (uint32_t r = 0u; r < R; ++r) {
                    uint8_t* syn_r = ws.syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + b_lo;
                    if (par_shards[r] != nullptr) {
                        const uint8_t* p_r = static_cast<const uint8_t*>(par_shards[r]) + abs_off + b_lo;
                        local_or |= kt.xor_and_or_reduce(syn_r, p_r, chunk);
                    } else {
                        local_or |= kt.or_reduce(syn_r, chunk);
                    }
                }
                if (local_or != 0u) any_nz.store(1u, std::memory_order_relaxed);
            });
            return any_nz.load(std::memory_order_acquire) != 0u;
        }
    }

    auto xor_range = [&](uint32_t r_lo, uint32_t r_hi) noexcept {
        uint8_t local_or = 0u;
        for (uint32_t r = r_lo; r < r_hi; ++r) {
            uint8_t* syn_r = ws.syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off;
            if (par_shards[r] != nullptr) {
                const uint8_t* p_r = static_cast<const uint8_t*>(par_shards[r]) + abs_off;
                local_or |= kt.xor_and_or_reduce(syn_r, p_r, slen);
            } else {
                local_or |= kt.or_reduce(syn_r, slen);
            }
        }
        if (local_or != 0u) any_nz.store(1u, std::memory_order_relaxed);
    };

    if (syn_cap > 1u && R >= 8u) {
        const uint32_t nt = std::min<uint32_t>(syn_cap, std::max<uint32_t>(1u, R / 2u));
        if (nt > 1u) {
            (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                const uint32_t r_lo = static_cast<uint32_t>((static_cast<uint64_t>(R) * tid) / nthr);
                const uint32_t r_hi = static_cast<uint32_t>((static_cast<uint64_t>(R) * (tid + 1u)) / nthr);
                xor_range(r_lo, r_hi);
            });
        } else {
            xor_range(0u, R);
        }
    } else {
        xor_range(0u, R);
    }
    return any_nz.load(std::memory_order_acquire) != 0u;
}

bool compute_syn_slice(const IErasureCodec* codec,
                       const ShardECModel& model,
                       const ShardECKernelTable& kt,
                       ShardECWorkView& ws,
                       const void* const* orig_shards,
                       const void* const* par_shards,
                       size_t row_stride,
                       size_t row_rel_off,
                       size_t abs_off,
                       size_t slen,
                       size_t real_S,
                       PinnedThreadPool* pool,
                       CodecStatus& out_st) {
    if (abs_off + slen <= real_S) [[likely]] {
        return compute_syn_slice_aligned(codec, model, kt, ws, orig_shards, par_shards,
                                         row_stride, row_rel_off, abs_off, slen, pool, out_st);
    }
    const size_t pkt = ws.part.pkt_bytes;
    const size_t real_slen = real_S - abs_off;
    const size_t bulk_sub = (real_slen / pkt) * pkt;
    const size_t tail_bytes = real_slen - bulk_sub;
    bool bulk_nz = false;
    out_st = CodecStatus::Ok;
    if (bulk_sub > 0u) {
        bulk_nz = compute_syn_slice_aligned(codec, model, kt, ws, orig_shards, par_shards,
                                            row_stride, row_rel_off, abs_off, bulk_sub, pool, out_st);
        if (out_st != CodecStatus::Ok) return false;
    }
    const uint32_t R = model.R;
    const size_t abs_tail = abs_off + bulk_sub;
    for (uint32_t r = 0u; r < R; ++r) {
        ws.syn_ptrs[r] = ws.syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + bulk_sub;
    }
    NonOwningWs enc_ws(ws.ov1_enc_ws, ws.ov1_enc_bytes);
    out_st = codec->encode_slice_zero_null(orig_shards, abs_tail, ws.syn_ptrs, tail_bytes,
                                           enc_ws.ws, nullptr);
    if (out_st != CodecStatus::Ok) return false;

    const ShardTailLayout tl = make_desc_tail_layout(model.desc, tail_bytes);
    uint8_t tail_or = 0u;
    alignas(64) uint8_t enc_pkt[128];
    alignas(64) uint8_t rec_pkt[128];
    for (uint32_t r = 0u; r < R; ++r) {
        uint8_t* syn_r = ws.syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + bulk_sub;
        stage_tail_in(enc_pkt, syn_r, tl);
        if (par_shards[r] != nullptr) {
            stage_tail_in(rec_pkt, static_cast<const uint8_t*>(par_shards[r]) + abs_tail, tl);
            tail_or |= kt.xor_and_or_reduce(enc_pkt, rec_pkt, pkt);
        } else {
            tail_or |= kt.or_reduce(enc_pkt, pkt);
        }
        std::memcpy(syn_r, enc_pkt, pkt);
    }
    return bulk_nz || (tail_or != 0u);
}

// Infallible `noexcept` single-row syndrome recomputation for Mode-2 Pass-2 commit
// across ALL ShardEC families (RAID-5, RAID-6, Direct, HighRate/LowRate/Spillover LCH).
// Eliminates any fallible virtual hook call during Mode-2 Pass-2 commit (BUG-17).
void infallible_direct_syn_row_aligned(const ShardECModel& model,
                                       const ShardECKernelTable& kt,
                                       const void* const* orig_shards,
                                       const void* const* par_shards,
                                       uint32_t row_idx,
                                       size_t abs_off,
                                       size_t slen,
                                       uint8_t* dst,
                                       PinnedThreadPool* pool) noexcept {
    const uint32_t K = model.K;
    const size_t pkt = (model.f.bits == 32u) ? size_t{128u} : size_t{64u};
    const bool pure_xor =
        (row_idx == 0u) && model.is_direct &&
        (model.desc.is_raid5 || model.desc.is_raid6 || model.desc.direct_canonical_cauchy ||
         (model.desc.direct_parity_mat_8 == nullptr && model.desc.direct_parity_mat_16 == nullptr));

    auto run_range = [&](size_t b_lo, size_t b_hi) noexcept {
        if (b_hi <= b_lo) return;
        const size_t len = b_hi - b_lo;
        uint8_t* out = dst + b_lo;
        bool first = true;
        if (par_shards[row_idx] != nullptr) {
            std::memcpy(out, static_cast<const uint8_t*>(par_shards[row_idx]) + abs_off + b_lo, len);
            first = false;
        }
        for (uint32_t j = 0u; j < K; ++j) {
            if (orig_shards[j] == nullptr) continue;
            const uint8_t* src = static_cast<const uint8_t*>(orig_shards[j]) + abs_off + b_lo;
            if (pure_xor) {
                if (first) {
                    std::memcpy(out, src, len);
                    first = false;
                } else {
                    kt.mem_xor(out, src, len);
                }
            } else {
                const uint32_t coef = model.g_entry(row_idx, j);
                if (coef != 0u) {
                    dispatch_scale_row(model, kt, out, src, len, coef, !first);
                    first = false;
                }
            }
        }
        if (first) std::memset(out, 0, len);
    };

    const uint64_t row_work = sat_mul_u64(static_cast<uint64_t>(K) + uint64_t{1u}, slen);
    const uint32_t row_cap = shard_ec_thread_cap(row_work, pool);
    if (row_cap > 1u && slen >= size_t{32768u}) {
        const size_t total_pkts = slen / pkt;
        const uint32_t nt = static_cast<uint32_t>(std::min<size_t>(
            row_cap, std::min<size_t>(total_pkts, slen / size_t{8192u})));
        if (nt > 1u) {
            (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                const size_t b_lo = mul_div_size_safe(total_pkts, tid, nthr) * pkt;
                const size_t b_hi = (tid + 1u == nthr)
                                        ? slen
                                        : (mul_div_size_safe(total_pkts, tid + 1u, nthr) * pkt);
                run_range(b_lo, b_hi);
            });
            return;
        }
    }
    run_range(0u, slen);
}

void infallible_direct_syn_row(const ShardECModel& model,
                               const ShardECKernelTable& kt,
                               const void* const* orig_shards,
                               const void* const* par_shards,
                               uint32_t row_idx,
                               size_t abs_off,
                               size_t slen,
                               size_t real_S,
                               uint8_t* dst,
                               PinnedThreadPool* pool) noexcept {
    if (abs_off + slen <= real_S) [[likely]] {
        infallible_direct_syn_row_aligned(model, kt, orig_shards, par_shards, row_idx,
                                          abs_off, slen, dst, pool);
        return;
    }
    const size_t pkt = (model.f.bits == 32u) ? size_t{128u} : size_t{64u};
    const size_t real_slen = real_S - abs_off;
    const size_t bulk_sub = (real_slen / pkt) * pkt;
    const size_t tail_bytes = real_slen - bulk_sub;
    if (bulk_sub > 0u) {
        infallible_direct_syn_row_aligned(model, kt, orig_shards, par_shards, row_idx,
                                          abs_off, bulk_sub, dst, pool);
    }
    const bool pure_xor =
        (row_idx == 0u) && model.is_direct &&
        (model.desc.is_raid5 || model.desc.is_raid6 || model.desc.direct_canonical_cauchy ||
         (model.desc.direct_parity_mat_8 == nullptr && model.desc.direct_parity_mat_16 == nullptr));
    const ShardTailLayout tl = make_desc_tail_layout(model.desc, tail_bytes);
    const size_t abs_tail = abs_off + bulk_sub;
    uint8_t* out = dst + bulk_sub;
    bool first = true;
    if (par_shards[row_idx] != nullptr) {
        stage_tail_in(out, static_cast<const uint8_t*>(par_shards[row_idx]) + abs_tail, tl);
        first = false;
    }
    alignas(64) uint8_t src_pkt[128];
    for (uint32_t j = 0u; j < model.K; ++j) {
        if (orig_shards[j] == nullptr) continue;
        stage_tail_in(src_pkt, static_cast<const uint8_t*>(orig_shards[j]) + abs_tail, tl);
        if (pure_xor) {
            if (first) {
                std::memcpy(out, src_pkt, pkt);
                first = false;
            } else {
                kt.mem_xor(out, src_pkt, pkt);
            }
        } else {
            const uint32_t coef = model.g_entry(row_idx, j);
            if (coef != 0u) {
                dispatch_scale_row(model, kt, out, src_pkt, pkt, coef, !first);
                first = false;
            }
        }
    }
    if (first) std::memset(out, 0, pkt);
}

void infallible_replay_fallback_rows(const ShardECModel& model,
                                     const ShardECKernelTable& kt,
                                     ShardECWorkView& ws,
                                     const SupportState& sup,
                                     const void* const* orig_shards,
                                     const void* const* par_shards,
                                     size_t row_stride,
                                     size_t abs_off,
                                     size_t slen,
                                     size_t real_S,
                                     bool correct_all,
                                     PinnedThreadPool* pool) noexcept {
    if (!sup.use_path_bc) {
        for (uint32_t i = 0u; i < sup.m_D; ++i) {
            const uint32_t r = sup.r_solve[i];
            infallible_direct_syn_row(model, kt, orig_shards, par_shards, r, abs_off, slen, real_S,
                                      ws.syn_buf + static_cast<size_t>(r) * row_stride, pool);
        }
        if (correct_all) {
            for (uint32_t i = 0u; i < sup.m_P; ++i) {
                const uint32_t r = sup.u_par[i];
                infallible_direct_syn_row(model, kt, orig_shards, par_shards, r, abs_off, slen, real_S,
                                          ws.syn_buf + static_cast<size_t>(r) * row_stride, pool);
            }
        }
        return;
    }
    for (uint32_t r = 0u; r < model.R; ++r) {
        infallible_direct_syn_row(model, kt, orig_shards, par_shards, r, abs_off, slen, real_S,
                                  ws.syn_buf + static_cast<size_t>(r) * row_stride, pool);
    }
}

bool preflight_syn_slice(const IErasureCodec* codec,
                         const ShardECModel& model,
                         ShardECWorkView& ws,
                         const void* const* orig_shards,
                         size_t row_stride,
                         size_t abs_off,
                         size_t slen,
                         size_t real_S,
                         PinnedThreadPool* pool) noexcept {
    const uint32_t R = model.R;
    NonOwningWs enc_ws(ws.ov1_enc_ws, ws.ov1_enc_bytes);
    if (abs_off + slen <= real_S) [[likely]] {
        for (uint32_t r = 0u; r < R; ++r) {
            ws.syn_ptrs[r] = ws.syn_buf + static_cast<size_t>(r) * row_stride;
        }
        const uint64_t enc_bytes = sat_mul_u64(static_cast<uint64_t>(model.N), slen);
        PinnedThreadPool* enc_pool = (enc_bytes >= uint64_t{262144u}) ? pool : nullptr;
        return codec->preflight_encode_slice_zero_null(
            orig_shards, abs_off, ws.syn_ptrs, slen, enc_ws.ws, enc_pool, real_S);
    }
    const size_t pkt = ws.part.pkt_bytes;
    const size_t real_slen = real_S - abs_off;
    const size_t bulk_sub = (real_slen / pkt) * pkt;
    const size_t tail_bytes = real_slen - bulk_sub;
    if (bulk_sub > 0u) {
        for (uint32_t r = 0u; r < R; ++r) {
            ws.syn_ptrs[r] = ws.syn_buf + static_cast<size_t>(r) * row_stride;
        }
        const uint64_t enc_bytes = sat_mul_u64(static_cast<uint64_t>(model.N), bulk_sub);
        PinnedThreadPool* enc_pool = (enc_bytes >= uint64_t{262144u}) ? pool : nullptr;
        if (!codec->preflight_encode_slice_zero_null(
                orig_shards, abs_off, ws.syn_ptrs, bulk_sub, enc_ws.ws, enc_pool, real_S)) {
            return false;
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        ws.syn_ptrs[r] = ws.syn_buf + static_cast<size_t>(r) * row_stride + bulk_sub;
    }
    return codec->preflight_encode_slice_zero_null(
        orig_shards, abs_off + bulk_sub, ws.syn_ptrs, tail_bytes, enc_ws.ws, nullptr, real_S);
}

void replay_syn_slice_noexcept_aligned(const IErasureCodec* codec,
                                       const ShardECModel& model,
                                       const ShardECKernelTable& kt,
                                       ShardECWorkView& ws,
                                       const SupportState& sup,
                                       const void* const* orig_shards,
                                       const void* const* par_shards,
                                       size_t row_stride,
                                       size_t abs_off,
                                       size_t slen,
                                       size_t real_S,
                                       bool correct_all,
                                       PinnedThreadPool* pool) noexcept {
    const uint32_t R = model.R;
    for (uint32_t r = 0u; r < R; ++r) {
        ws.syn_ptrs[r] = ws.syn_buf + static_cast<size_t>(r) * row_stride;
    }
    NonOwningWs enc_ws(ws.ov1_enc_ws, ws.ov1_enc_bytes);
    const uint64_t enc_bytes = sat_mul_u64(static_cast<uint64_t>(model.N), slen);
    PinnedThreadPool* enc_pool = (enc_bytes >= uint64_t{262144u}) ? pool : nullptr;
    const CodecStatus st = codec->zero_null_slice_par_noexcept(
        orig_shards, abs_off, ws.syn_ptrs, slen, enc_ws.ws, enc_pool);
    if (st != CodecStatus::Ok) {
        infallible_replay_fallback_rows(model, kt, ws, sup, orig_shards, par_shards,
                                        row_stride, abs_off, slen, real_S, correct_all, pool);
        return;
    }
    const size_t total_bytes = static_cast<size_t>(R) * slen;
    const uint32_t syn_cap = shard_ec_thread_cap(static_cast<uint64_t>(total_bytes), pool);
    if (syn_cap > 1u && R < 64u && slen >= size_t{16384u}) {
        const size_t n64 = slen >> 6u;
        const uint32_t nt = static_cast<uint32_t>(std::min<size_t>(
            syn_cap, std::min<size_t>(n64, slen / size_t{4096u})));
        if (nt > 1u) {
            (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                const size_t b_lo = mul_div_size_safe(n64, tid, nthr) << 6u;
                const size_t b_hi = (tid + 1u == nthr)
                                        ? slen
                                        : (mul_div_size_safe(n64, tid + 1u, nthr) << 6u);
                if (b_hi <= b_lo) return;
                const size_t chunk = b_hi - b_lo;
                for (uint32_t r = 0u; r < R; ++r) {
                    if (par_shards[r] != nullptr) {
                        uint8_t* syn_r = ws.syn_buf + static_cast<size_t>(r) * row_stride + b_lo;
                        const uint8_t* p_r = static_cast<const uint8_t*>(par_shards[r]) + abs_off + b_lo;
                        kt.mem_xor(syn_r, p_r, chunk);
                    }
                }
            });
            return;
        }
    }
    auto xor_range = [&](uint32_t r_lo, uint32_t r_hi) noexcept {
        for (uint32_t r = r_lo; r < r_hi; ++r) {
            if (par_shards[r] != nullptr) {
                uint8_t* syn_r = ws.syn_buf + static_cast<size_t>(r) * row_stride;
                const uint8_t* p_r = static_cast<const uint8_t*>(par_shards[r]) + abs_off;
                kt.mem_xor(syn_r, p_r, slen);
            }
        }
    };
    if (syn_cap > 1u && R >= 8u) {
        const uint32_t nt = std::min<uint32_t>(syn_cap, std::max<uint32_t>(1u, R / 2u));
        if (nt > 1u) {
            (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                const uint32_t r_lo = static_cast<uint32_t>((static_cast<uint64_t>(R) * tid) / nthr);
                const uint32_t r_hi = static_cast<uint32_t>((static_cast<uint64_t>(R) * (tid + 1u)) / nthr);
                xor_range(r_lo, r_hi);
            });
            return;
        }
    }
    xor_range(0u, R);
}

void replay_syn_slice_noexcept(const IErasureCodec* codec,
                               const ShardECModel& model,
                               const ShardECKernelTable& kt,
                               ShardECWorkView& ws,
                               const SupportState& sup,
                               const void* const* orig_shards,
                               const void* const* par_shards,
                               size_t row_stride,
                               size_t abs_off,
                               size_t slen,
                               size_t real_S,
                               bool correct_all,
                               PinnedThreadPool* pool) noexcept {
    if (abs_off + slen <= real_S) [[likely]] {
        replay_syn_slice_noexcept_aligned(codec, model, kt, ws, sup, orig_shards, par_shards,
                                          row_stride, abs_off, slen, real_S, correct_all, pool);
        return;
    }
    const size_t pkt = ws.part.pkt_bytes;
    const size_t real_slen = real_S - abs_off;
    const size_t bulk_sub = (real_slen / pkt) * pkt;
    const size_t tail_bytes = real_slen - bulk_sub;
    if (bulk_sub > 0u) {
        replay_syn_slice_noexcept_aligned(codec, model, kt, ws, sup, orig_shards, par_shards,
                                          row_stride, abs_off, bulk_sub, real_S, correct_all, pool);
    }
    const uint32_t R = model.R;
    const size_t abs_tail = abs_off + bulk_sub;
    for (uint32_t r = 0u; r < R; ++r) {
        ws.syn_ptrs[r] = ws.syn_buf + static_cast<size_t>(r) * row_stride + bulk_sub;
    }
    NonOwningWs enc_ws(ws.ov1_enc_ws, ws.ov1_enc_bytes);
    const CodecStatus st = codec->zero_null_slice_par_noexcept(
        orig_shards, abs_tail, ws.syn_ptrs, tail_bytes, enc_ws.ws, nullptr);
    if (st != CodecStatus::Ok) {
        infallible_replay_fallback_rows(model, kt, ws, sup, orig_shards, par_shards,
                                        row_stride, abs_off, slen, real_S, correct_all, pool);
        return;
    }
    const ShardTailLayout tl = make_desc_tail_layout(model.desc, tail_bytes);
    alignas(64) uint8_t enc_pkt[128];
    alignas(64) uint8_t rec_pkt[128];
    for (uint32_t r = 0u; r < R; ++r) {
        uint8_t* syn_r = ws.syn_buf + static_cast<size_t>(r) * row_stride + bulk_sub;
        stage_tail_in(enc_pkt, syn_r, tl);
        if (par_shards[r] != nullptr) {
            stage_tail_in(rec_pkt, static_cast<const uint8_t*>(par_shards[r]) + abs_tail, tl);
            kt.mem_xor(enc_pkt, rec_pkt, pkt);
        }
        std::memcpy(syn_r, enc_pkt, pkt);
    }
}

inline void commit_raw_syn_to_wire(const ShardECWireDescriptor& desc,
                                   void* dst_base,
                                   const uint8_t* syn_src,
                                   size_t abs_off,
                                   size_t slen_phys,
                                   size_t real_S,
                                   bool is_xor,
                                   const ShardECKernelTable& kt,
                                   PinnedThreadPool* pool) noexcept {
    uint8_t* dst = static_cast<uint8_t*>(dst_base);
    if (abs_off + slen_phys <= real_S) [[likely]] {
        if (is_xor) kt.mem_xor(dst + abs_off, syn_src, slen_phys);
        else parallel_memcpy_slab(dst + abs_off, syn_src, slen_phys, pool);
        return;
    }
    const size_t pkt = (desc.sym_bytes == 4u) ? size_t{128u} : size_t{64u};
    const size_t real_slen = real_S - abs_off;
    const size_t bulk_sub = (real_slen / pkt) * pkt;
    const size_t tail_bytes = real_slen - bulk_sub;
    if (bulk_sub > 0u) {
        if (is_xor) kt.mem_xor(dst + abs_off, syn_src, bulk_sub);
        else parallel_memcpy_slab(dst + abs_off, syn_src, bulk_sub, pool);
    }
    const ShardTailLayout tl = make_desc_tail_layout(desc, tail_bytes);
    if (is_xor) xor_tail_out(dst + abs_off + bulk_sub, syn_src + bulk_sub, tl);
    else commit_tail_out(dst + abs_off + bulk_sub, syn_src + bulk_sub, tl);
}

// Merge sorted `more[0..more_cnt)` into sorted `cand[0..cand_cnt)` in O(cand_cnt + more_cnt)
// via 2-pass backward linear merge.
// Returns true if total <= e_max (sets `out_grew` iff new elements were added); leaves `cand`
// untouched if union size would exceed `e_max`.
bool union_sorted_errors(uint32_t* cand,
                         uint32_t& cand_cnt,
                         const uint32_t* more,
                         uint32_t more_cnt,
                         uint32_t e_max,
                         bool& out_grew) noexcept {
    out_grew = false;
    if (more_cnt == 0u) return true;

    uint32_t new_cnt = 0u;
    uint32_t i = 0u;
    uint32_t j = 0u;
    while (i < cand_cnt && j < more_cnt) {
        if (cand[i] < more[j]) {
            ++i;
        } else if (more[j] < cand[i]) {
            ++new_cnt;
            ++j;
        } else {
            ++i;
            ++j;
        }
    }
    new_cnt += (more_cnt - j);
    if (new_cnt == 0u) return true;
    if (cand_cnt > e_max || new_cnt > e_max - cand_cnt) return false;

    uint32_t out_k = cand_cnt + new_cnt;
    i = cand_cnt;
    j = more_cnt;
    while (i > 0u && j > 0u) {
        const uint32_t a = cand[i - 1u];
        const uint32_t b = more[j - 1u];
        if (a > b) {
            cand[--out_k] = a;
            --i;
        } else if (b > a) {
            cand[--out_k] = b;
            --j;
        } else {
            cand[--out_k] = a;
            --i;
            --j;
        }
    }
    while (j > 0u) {
        cand[--out_k] = more[--j];
    }
    cand_cnt += new_cnt;
    out_grew = true;
    return true;
}

inline bool sorted_arrays_disjoint(const uint32_t* a, uint32_t na,
                                   const uint32_t* b, uint32_t nb) noexcept {
    uint32_t i = 0u, j = 0u;
    while (i < na && j < nb) {
        if (a[i] == b[j]) return false;
        if (a[i] < b[j]) ++i;
        else ++j;
    }
    return true;
}

// Solve one projected or deterministic single-lane column `y_col[0..R-1]` (using Overlay 2 ONLY!)
// and union its roots into sorted `cand_err[0..e_cnt)`.
// CH-T1-CORE:
//   - When `live_lam_par != nullptr` (High-Rate Path B), forms residual column
//     `y_res[r] = y_col[r] * live_lam_par[r]` (already dual-weighted by `v(y_r)`!), extracts
//     `R_rem = R - (s + e_cnt)` moments with `skip_v = true`, solves with `s = 0` &
//     root cap `min(e_max - e_cnt, (R - s - e_cnt) / 2)`, and rejects any duplicate/already-known root.
//   - When `live_lam_par == nullptr && deflate_known_cand && e_cnt > 0u` (Path A / Path C / Direct / Mode 2),
//     deflates `U = erased U cand_err` (`s_tot = s + e_cnt`) with exact `start_lifetime_array(..., s_tot)`
//     and root cap `min(e_max - e_cnt, (R - s - e_cnt) / 2)`, rejecting any duplicate/already-known root.
bool solve_and_union_column(const ShardECModel& model,
                            const ShardECKernelTable& kt,
                            ShardECWorkView& ws,
                            const uint8_t* y_col,
                            const uint32_t* erased_d,
                            uint32_t s_D,
                            const uint32_t* erased_p,
                            uint32_t s_P,
                            uint32_t* cand_err,
                            uint32_t& e_cnt,
                            uint32_t e_max,
                            bool& out_grew,
                            PinnedThreadPool* pool,
                            bool* v_par_ready = nullptr,
                            uint8_t* out_monic_lam = nullptr,
                            uint32_t* out_monic_deg = nullptr,
                            const uint8_t* live_lam_par = nullptr,
                            bool deflate_known_cand = false,
                            uint32_t* out_new_slots = nullptr,
                            uint32_t* out_new_cnt = nullptr) noexcept {
    out_grew = false;
    if (out_monic_deg != nullptr) *out_monic_deg = 0u;
    if (out_new_cnt != nullptr) *out_new_cnt = 0u;
    const uint32_t s = s_D + s_P;
    const uint32_t R = model.R;

    PolyArena arena{};
    arena.init(model.f, ws.ov2_arena, ws.ov2_arena_bytes);
    FftMulScratch fft{};
    fft.init(model.f, ws.ov2_fft, ws.ov2_fft_slot_bytes, ws.ov2_fft_sz, &kt, pool);

    uint8_t* syn_slot0 = ws.ov2_syn_buf;
    uint8_t* S_out = ws.ov2_syn_buf + ws.ov2_syn_slot_bytes;
    uint8_t* gf16_64k = (model.is_direct && model.f.bits == 16u && ws.ov2_arena_bytes >= 131072u)
                            ? ws.ov2_arena
                            : nullptr;

    // Zero-alloc staging buffer (stack for GF8 R<=256; `erased_alphas` in `solve_key_equation` and
    // `more_slots` in `locate_roots` have strictly disjoint lifetimes; fft.buf[2..4] for GF16/GF32).
    std::array<uint32_t, 256> gf8_tmp_slots{};

    // Path 1: High-Rate Path B live `lam_par` residual discovery (`skip_v = true`, 0 Gamma rebuilds!).
    if (live_lam_par != nullptr) {
        if (e_cnt >= e_max || s + e_cnt >= R) return false;
        const uint32_t R_rem = R - (s + e_cnt);
        const uint32_t e_rem = e_max - e_cnt;
        uint8_t* y_res = ws.ov2_arena;  // Disjoint from y_col, live_lam_par, syn_slot0, S_out, fft.buf!
        const FieldOps& f = model.f;
        for (uint32_t r = 0u; r < R; ++r) {
            const uint32_t yr = f.load_sym(y_col, r);
            const uint32_t lp = f.load_sym(live_lam_par, r);
            f.store_sym(y_res, r, (yr == 0u || lp == 0u) ? 0u : f.mul(yr, lp));
        }
        model.compute_grs_syndromes(y_res, syn_slot0, S_out, nullptr, &kt, pool,
                                    nullptr, nullptr, /*skip_v=*/true, /*max_moments=*/R_rem);

        PolySpan tlam{};
        if (!solve_key_equation(arena, fft, S_out, R_rem, nullptr, 0u, tlam)) {
            return false;
        }
        const uint32_t col_e_lim = std::min<uint32_t>(e_rem, R_rem >> 1u);
        const uint32_t slot_cap = std::max<uint32_t>(1u, col_e_lim);
        uint32_t* more_slots = nullptr;
        if (model.f.bits == 8u) {
            more_slots = gf8_tmp_slots.data();
        } else if (model.f.bits == 16u) {
            more_slots = start_lifetime_array<uint32_t>(fft.buf[4], slot_cap);
        } else {
            more_slots = start_lifetime_array<uint32_t>(fft.buf[3], slot_cap);
        }
        uint32_t more_cnt = 0u;
        if (!model.locate_roots(arena, fft, tlam, erased_d, s_D, erased_p, s_P,
                                more_slots, col_e_lim, more_cnt,
                                ws.collab_rank_buf, ws.collab_rank_bytes)) {
            return false;
        }
        if (more_cnt == 0u) {
            out_grew = false;
            return true;
        }
        if (!sorted_arrays_disjoint(cand_err, e_cnt, more_slots, more_cnt)) {
            return false;
        }
        if (out_new_slots != nullptr && out_new_cnt != nullptr) {
            std::memcpy(out_new_slots, more_slots, static_cast<size_t>(more_cnt) * sizeof(uint32_t));
            *out_new_cnt = more_cnt;
        }
        return union_sorted_errors(cand_err, e_cnt, more_slots, more_cnt, e_max, out_grew);
    }

    // Disjoint per-field Overlay-2 cache slot for `dual_weight_parity(r)` across back-to-back solves:
    //   GF8:  ov2_syn_buf[2] (syn_cols == 4)
    //   GF16: fft.buf[3] when R <= 32768 (fft_sz >= 2*R -> buf[2] holds all 4*R erased_alphas!)
    //   GF32: fft.buf[4] (fft_sz >= R -> buf[2]=erased_alphas, buf[3]=more_slots, buf[4]=free!)
    uint8_t* v_par_cache = nullptr;
    if (v_par_ready != nullptr) {
        if (model.f.bits == 8u) {
            v_par_cache = ws.ov2_syn_buf + size_t{2u} * ws.ov2_syn_slot_bytes;
        } else if (model.f.bits == 16u && R <= 32768u) {
            v_par_cache = fft.buf[3];
        } else if (model.f.bits == 32u) {
            v_par_cache = fft.buf[4];
        }
    }

    model.compute_grs_syndromes(y_col, syn_slot0, S_out, gf16_64k, &kt, pool, v_par_cache, v_par_ready);

    // Path 2: General `known_alphas` deflation (`U = erased U cand_err`, exact lifetime `s_tot = s + e_cnt`).
    if (deflate_known_cand && e_cnt > 0u) {
        if (e_cnt >= e_max || s + e_cnt >= R) return false;
        const uint32_t s_tot = s + e_cnt;
        const uint32_t e_rem = e_max - e_cnt;
        const uint32_t col_e_lim = std::min<uint32_t>(e_rem, (R - s_tot) >> 1u);
        const uint32_t slot_cap = std::max<uint32_t>(1u, col_e_lim);
        uint32_t* erased_alphas = nullptr;
        uint32_t* more_slots = nullptr;
        if (model.f.bits == 8u) {
            erased_alphas = gf8_tmp_slots.data();
            more_slots = gf8_tmp_slots.data();
        } else if (model.f.bits == 16u) {
            erased_alphas = start_lifetime_array<uint32_t>(fft.buf[2], s_tot);
            more_slots = start_lifetime_array<uint32_t>(fft.buf[4], slot_cap);
        } else {
            erased_alphas = start_lifetime_array<uint32_t>(fft.buf[2], s_tot);
            more_slots = start_lifetime_array<uint32_t>(fft.buf[3], slot_cap);
        }
        for (uint32_t i = 0u; i < s_D; ++i) erased_alphas[i] = model.alpha_of(erased_d[i]);
        for (uint32_t i = 0u; i < s_P; ++i) erased_alphas[s_D + i] = model.alpha_of(model.K + erased_p[i]);
        for (uint32_t i = 0u; i < e_cnt; ++i) erased_alphas[s + i] = model.alpha_of(cand_err[i]);

        PolySpan tlam{};
        if (!solve_key_equation(arena, fft, S_out, R, erased_alphas, s_tot, tlam)) {
            return false;
        }
        uint32_t more_cnt = 0u;
        if (!model.locate_roots(arena, fft, tlam, erased_d, s_D, erased_p, s_P,
                                more_slots, col_e_lim, more_cnt,
                                ws.collab_rank_buf, ws.collab_rank_bytes)) {
            return false;
        }
        if (more_cnt == 0u) {
            out_grew = false;
            return true;
        }
        if (!sorted_arrays_disjoint(cand_err, e_cnt, more_slots, more_cnt)) {
            return false;
        }
        if (out_new_slots != nullptr && out_new_cnt != nullptr) {
            std::memcpy(out_new_slots, more_slots, static_cast<size_t>(more_cnt) * sizeof(uint32_t));
            *out_new_cnt = more_cnt;
        }
        return union_sorted_errors(cand_err, e_cnt, more_slots, more_cnt, e_max, out_grew);
    }

    // Path 3: Initial solve (`e_cnt == 0` or stock undeflated solve).
    const uint32_t col_e_lim = std::min<uint32_t>(e_max, (R > s) ? ((R - s) >> 1u) : 0u);
    const uint32_t slot_cap = std::max<uint32_t>(1u, col_e_lim);
    uint32_t* erased_alphas = nullptr;
    uint32_t* more_slots = nullptr;
    if (model.f.bits == 8u) {
        erased_alphas = gf8_tmp_slots.data();
        more_slots = gf8_tmp_slots.data();
    } else if (model.f.bits == 16u) {
        erased_alphas = start_lifetime_array<uint32_t>(fft.buf[2], s);      // buf[2..3] if R>32768, buf[2] if R<=32768
        more_slots = start_lifetime_array<uint32_t>(fft.buf[4], slot_cap);  // buf[4]: 2*fft_sz >= 4*(R/2) >= 4*col_e_lim
    } else {
        erased_alphas = start_lifetime_array<uint32_t>(fft.buf[2], s);      // buf[2]: 4*fft_sz >= 4*R >= 4*s
        more_slots = start_lifetime_array<uint32_t>(fft.buf[3], slot_cap);  // buf[3]: 4*fft_sz >= 4*col_e_lim
    }
    for (uint32_t i = 0u; i < s_D; ++i) erased_alphas[i] = model.alpha_of(erased_d[i]);
    for (uint32_t i = 0u; i < s_P; ++i) erased_alphas[s_D + i] = model.alpha_of(model.K + erased_p[i]);

    PolySpan tlam{};
    if (!solve_key_equation(arena, fft, S_out, R, erased_alphas, s, tlam)) {
        return false;
    }
    uint32_t more_cnt = 0u;
    if (!model.locate_roots(arena, fft, tlam, erased_d, s_D, erased_p, s_P,
                            more_slots, col_e_lim, more_cnt,
                            ws.collab_rank_buf, ws.collab_rank_bytes)) {
        return false;
    }
    if (out_monic_lam != nullptr && out_monic_deg != nullptr) {
        *out_monic_deg = 0u;
        tlam = arena.trim(tlam);
        if (e_cnt == 0u && s == 0u && more_cnt > 0u &&
            tlam.len == static_cast<size_t>(more_cnt) + 1u &&
            (tlam.len * model.f.sym_bytes) <= ws.support_tables_bytes) {
            const uint32_t lc = arena.get(tlam, more_cnt);
            if (lc == 1u) {
                std::memcpy(out_monic_lam, arena.ptr_of(tlam.off), tlam.len * model.f.sym_bytes);
                *out_monic_deg = more_cnt;
            } else if (lc != 0u) {
                const uint32_t inv_lc = model.f.inv(lc);
                for (uint32_t k = 0u; k <= more_cnt; ++k) {
                    model.f.store_sym(out_monic_lam, k, model.f.mul(arena.get(tlam, k), inv_lc));
                }
                *out_monic_deg = more_cnt;
            }
        }
    }
    return union_sorted_errors(cand_err, e_cnt, more_slots, more_cnt, e_max, out_grew);
}

// C-18 Part 2: Schmidt-Sidorenko-Bossert (2009) Multi-Sequence Collaborative irs-BM
// (CHEETAH_CORRECT_COLLABORATIVE_IRS), solving up to e <= R - s - 1 multi-lane random
// corruptions in PolyArena (0 heap allocations, < 2 KiB stack!).
// R5-P1-01: Zero-allocation F_{2^b} raw-column span filter (+0 B workspace growth).
// Because `y -> T(y)` (`compute_grs_syndromes` + `Gamma(z)` deflation) is F_{2^b}-linear for all
// `(s_D, s_P, known_e)`, any raw column `y` lying in the F_{2^b}-span of already-probed raw columns
// maps into the span of already-ingested `T(y)` sequences / Hankel rows and can never increase rank.
struct RawColSpanFilter {
    uint32_t* piv = nullptr;
    uint8_t*  scratch = nullptr;
    uint8_t*  basis = nullptr;
    size_t    stride = 0u;
    uint32_t  R = 0u;
    uint32_t  rank = 0u;
    uint32_t  cap = 0u;

    void init(uint8_t* buf, size_t buf_bytes, uint32_t r_in, size_t sb) noexcept {
        piv = nullptr;
        scratch = nullptr;
        basis = nullptr;
        stride = (static_cast<size_t>(r_in) * sb + size_t{63u}) & ~size_t{63u};
        R = r_in;
        rank = 0u;
        cap = 0u;
        if (buf == nullptr || r_in == 0u || stride == 0u) return;
        const uintptr_t p0 = reinterpret_cast<uintptr_t>(buf);
        const uintptr_t p_al = (p0 + size_t{63u}) & ~size_t{63u};
        const size_t pad = static_cast<size_t>(p_al - p0);
        if (buf_bytes <= pad + size_t{64u} + size_t{2u} * stride) return;
        uint8_t* cur = buf + pad;
        const size_t rem = buf_bytes - pad - size_t{64u} - stride;
        piv = start_lifetime_array<uint32_t>(cur, 16u);
        scratch = cur + size_t{64u};
        basis = scratch + stride;
        cap = static_cast<uint32_t>(std::min<size_t>(size_t{16u}, rem / stride));
    }

    size_t bytes_reserved(uint8_t* base_buf) const noexcept {
        if (cap == 0u || scratch == nullptr || base_buf == nullptr) return 0u;
        const size_t head = static_cast<size_t>(scratch - base_buf);
        return head + static_cast<size_t>(cap + 1u) * stride;
    }
};

CHEETAH_NOINLINE bool raw_col_filter_accept(RawColSpanFilter& flt,
                                            const FieldOps& f,
                                            const uint8_t* y_col) noexcept {
    if (flt.cap == 0u) return true;
    const size_t sb = f.sym_bytes;
    const uint32_t R = flt.R;
    std::memcpy(flt.scratch, y_col, static_cast<size_t>(R) * sb);
    for (uint32_t j = 0u; j < flt.rank; ++j) {
        const uint32_t pj = flt.piv[j];
        const uint32_t vj = f.load_sym(flt.scratch, pj);
        if (vj != 0u) {
            const uint8_t* brow = flt.basis + static_cast<size_t>(j) * flt.stride;
            f.store_sym(flt.scratch, pj, 0u);
            for (uint32_t c = pj + 1u; c < R; ++c) {
                const uint32_t bc = f.load_sym(brow, c);
                if (bc != 0u) {
                    f.store_sym(flt.scratch, c, f.load_sym(flt.scratch, c) ^ f.mul(vj, bc));
                }
            }
        }
    }
    uint32_t new_piv = UINT32_MAX;
    uint32_t lead = 0u;
    for (uint32_t c = 0u; c < R; ++c) {
        const uint32_t vc = f.load_sym(flt.scratch, c);
        if (vc != 0u) {
            new_piv = c;
            lead = vc;
            break;
        }
    }
    if (new_piv == UINT32_MAX) {
        return false;
    }
    if (flt.rank < flt.cap) {
        uint8_t* dst = flt.basis + static_cast<size_t>(flt.rank) * flt.stride;
        const uint32_t inv_lead = (lead == 1u) ? 1u : f.inv(lead);
        std::memset(dst, 0, static_cast<size_t>(new_piv) * sb);
        f.store_sym(dst, new_piv, 1u);
        for (uint32_t c = new_piv + 1u; c < R; ++c) {
            const uint32_t rc = f.load_sym(flt.scratch, c);
            f.store_sym(dst, c, (rc == 0u || inv_lead == 1u) ? rc : f.mul(rc, inv_lead));
        }
        flt.piv[flt.rank] = new_piv;
        ++flt.rank;
    }
    return true;
}

CHEETAH_NOINLINE bool try_solve_collaborative_bm(
    const ShardECModel& model,
    PolyArena& arena,
    FftMulScratch& fft,
    const PolySpan* T_seqs,
    uint32_t m_col,
    uint32_t R_prime,
    uint32_t e_rem,
    uint32_t known_e,
    size_t after_t_mark,
    bool preserve_t_seqs,
    const uint32_t* erased_d,
    uint32_t s_D,
    const uint32_t* erased_p,
    uint32_t s_P,
    uint32_t* more_slots,
    uint8_t* extra_scratch,
    size_t extra_scratch_bytes,
    uint32_t* cand_err,
    uint32_t& e_cnt,
    uint32_t e_max,
    bool* out_grew) noexcept {
    if (m_col == 0u) return false;
    const FieldOps& f = model.f;
    const size_t sb = f.sym_bytes;

    arena.restore(after_t_mark);
    PolySpan C = arena.alloc_zero(R_prime + 1u);
    PolySpan C_old = arena.alloc_zero(R_prime + 1u);
    PolySpan B_aux[16]{};
    for (uint32_t h = 0u; h < m_col; ++h) {
        B_aux[h] = arena.alloc_zero(R_prime + 1u);
    }
    if (arena.oom) return false;
    arena.set(C, 0u, 1u);

    uint32_t L = 0u;
    bool     has_aux[16]{};
    uint32_t L_aux[16]{};
    uint32_t n_aux[16]{};
    uint32_t d_aux[16]{};

    for (uint32_t n = 0u; n < R_prime; ++n) {
        for (uint32_t h = 0u; h < m_col; ++h) {
            if (n < L) continue;
            const uint8_t* seq_h = arena.ptr_of(T_seqs[h].off);
            uint32_t d = f.load_sym(seq_h, n);
            const uint8_t* c_ptr = arena.ptr_of(C.off);
            for (uint32_t j = 1u; j <= L; ++j) {
                const uint32_t cj = f.load_sym(c_ptr, j);
                if (cj != 0u) {
                    const uint32_t sv = f.load_sym(seq_h, n - j);
                    if (sv != 0u) d ^= f.mul(cj, sv);
                }
            }
            if (d == 0u) continue;

            const uint32_t L_old = L;
            std::memcpy(arena.ptr_of(C_old.off), c_ptr, static_cast<size_t>(L_old + 1u) * sb);
            if (!has_aux[h]) {
                std::memcpy(arena.ptr_of(B_aux[h].off), arena.ptr_of(C_old.off),
                            static_cast<size_t>(L_old + 1u) * sb);
                L_aux[h] = L_old;
                n_aux[h] = n;
                d_aux[h] = d;
                has_aux[h] = true;
                L = n + 1u;
            } else {
                const uint32_t delta = n - n_aux[h];
                const uint32_t scale = f.mul(d, f.inv(d_aux[h]));
                const uint32_t L_cand = L_aux[h] + delta;
                if (L_cand > R_prime) return false;
                uint8_t* cmut = arena.ptr_of(C.off);
                const uint8_t* bh_ptr = arena.ptr_of(B_aux[h].off);
                for (uint32_t j = 0u; j <= L_aux[h]; ++j) {
                    const uint32_t bj = f.load_sym(bh_ptr, j);
                    if (bj != 0u) {
                        const uint32_t prev = f.load_sym(cmut, j + delta);
                        f.store_sym(cmut, j + delta, prev ^ f.mul(scale, bj));
                    }
                }
                if (L_cand > L) {
                    std::memcpy(arena.ptr_of(B_aux[h].off), arena.ptr_of(C_old.off),
                                static_cast<size_t>(L_old + 1u) * sb);
                    L_aux[h] = L_old;
                    n_aux[h] = n;
                    d_aux[h] = d;
                    L = L_cand;
                }
            }
        }
    }

    if (L == 0u || L > e_rem || L >= R_prime) return false;
    // W4-P0-05: Exact Schmidt-Sidorenko simultaneous key-equation uniqueness certificate
    // (Theorem 2: H_L has full column rank == L iff m_col * (R_prime - L) >= L and every
    // active shift-register jump satisfies L_aux[h] + (R_prime - n_aux[h]) > L).
    if (static_cast<uint64_t>(m_col) * static_cast<uint64_t>(R_prime - L) <
        static_cast<uint64_t>(L)) {
        return false;
    }
    for (uint32_t h = 0u; h < m_col; ++h) {
        if (has_aux[h] && (L_aux[h] + (R_prime - n_aux[h]) <= L)) {
            return false;
        }
    }

    {
        const uint8_t* c_ptr = arena.ptr_of(C.off);
        for (uint32_t h = 0u; h < m_col; ++h) {
            const uint8_t* seq_h = arena.ptr_of(T_seqs[h].off);
            for (uint32_t n = L; n < R_prime; ++n) {
                uint32_t d = f.load_sym(seq_h, n);
                for (uint32_t j = 1u; j <= L; ++j) {
                    const uint32_t cj = f.load_sym(c_ptr, j);
                    if (cj != 0u) {
                        const uint32_t sv = f.load_sym(seq_h, n - j);
                        if (sv != 0u) d ^= f.mul(cj, sv);
                    }
                }
                if (d != 0u) return false;
            }
        }
    }

    PolySpan fl = forward_locator_from_bm(arena, L, PolySpan{C.off, L + 1u});
    PolySpan tlam = arena.compact_to(preserve_t_seqs ? after_t_mark : 0u, fl);
    if (arena.oom) return false;

    uint32_t more_cnt = 0u;
    if (!model.locate_roots(arena, fft, tlam, erased_d, s_D, erased_p, s_P,
                            more_slots, e_rem, more_cnt,
                            extra_scratch, extra_scratch_bytes)) {
        return false;
    }
    if (more_cnt != L) return false;
    if (known_e > 0u && !sorted_arrays_disjoint(cand_err, e_cnt, more_slots, more_cnt)) {
        return false;
    }
    bool grew = false;
    if (!union_sorted_errors(cand_err, e_cnt, more_slots, more_cnt, e_max, grew)) {
        return false;
    }
    if (out_grew != nullptr) *out_grew = grew;
    return true;
}

CHEETAH_NOINLINE bool solve_collaborative_irs_columns(const ShardECModel& model,
                                                      const ShardECKernelTable& kt,
                                                      ShardECWorkView& ws,
                                                      const uint8_t* syn_buf,
                                                      size_t row_stride,
                                                      size_t row_rel_off,
                                                      size_t slen,
                                                      const uint32_t* erased_d,
                                                      uint32_t s_D,
                                                      const uint32_t* erased_p,
                                                      uint32_t s_P,
                                                      uint32_t* cand_err,
                                                      uint32_t& e_cnt,
                                                      uint32_t e_max,
                                                      PinnedThreadPool* pool,
                                                      bool deflate_known_cand = false,
                                                      size_t hint_lane = kNoBadLane,
                                                      bool* out_grew = nullptr) noexcept {
    if (out_grew != nullptr) *out_grew = false;
    const uint32_t s = s_D + s_P;
    const uint32_t R = model.R;
    const uint32_t known_e = deflate_known_cand ? e_cnt : 0u;
    if (known_e > e_max || s + known_e >= R || e_max == 0u) return false;
    const uint32_t s_tot = s + known_e;
    const uint32_t e_rem = e_max - known_e;
    if (e_rem == 0u) return false;
    const uint32_t R_prime = R - s_tot;
    if (R_prime < 2u) return false;

    const FieldOps& f = model.f;
    const size_t sb = f.sym_bytes;
    const size_t total_lanes = slen / sb;
    if (total_lanes == 0u) return false;

    PolyArena arena{};
    arena.init(f, ws.ov2_arena, ws.ov2_arena_bytes);
    FftMulScratch fft{};
    fft.init(f, ws.ov2_fft, ws.ov2_fft_slot_bytes, ws.ov2_fft_sz, &kt, pool);

    const size_t arena_cap_syms = ws.ov2_arena_bytes / sb;
    const size_t per_col_need = static_cast<size_t>(2u) * static_cast<size_t>(R_prime + 2u);
    const size_t fixed_need = static_cast<size_t>(4u) * static_cast<size_t>(R + 4u);
    if (arena_cap_syms <= fixed_need + per_col_need) return false;
    const uint32_t max_arena_m =
        static_cast<uint32_t>((arena_cap_syms - fixed_need) / per_col_need);
    const uint32_t cap_m = (R_prime <= 16u) ? 15u : 8u;
    const uint32_t target_m =
        std::max<uint32_t>(1u, std::min<uint32_t>({cap_m, max_arena_m, R_prime - 1u, static_cast<uint32_t>(std::min<size_t>(total_lanes, size_t{16u}))}));

    uint32_t* erased_alphas = ws.support_slot3;
    for (uint32_t i = 0u; i < s_D; ++i) erased_alphas[i] = model.alpha_of(erased_d[i]);
    for (uint32_t i = 0u; i < s_P; ++i) erased_alphas[s_D + i] = model.alpha_of(model.K + erased_p[i]);
    for (uint32_t i = 0u; i < known_e; ++i) erased_alphas[s + i] = model.alpha_of(cand_err[i]);
    const bool use_fft = (R > 256u);
    PolySpan gamma{};
    if (s_tot > 0u) {
        gamma = build_gamma_product_tree(arena, fft, erased_alphas, s_tot, use_fft && (s_tot > 32u));
        if (arena.oom) return false;
    }

    PolySpan T_seqs[16]{};
    for (uint32_t h = 0u; h < target_m; ++h) {
        T_seqs[h] = arena.alloc_zero(R_prime);
        if (arena.oom) return false;
    }
    // Packed lower-triangular 16x16 inverse change-of-basis factor (136 u32s = 544 B, +0 B stack):
    // placed in idle `ws.collab_rank_buf` when >= 544 B (dead before `locate_roots`), else in `arena`.
    constexpr size_t kSeqLCount = 136u;
    constexpr size_t kSeqLBytes = kSeqLCount * sizeof(uint32_t);
    uint32_t* seq_L_tri = nullptr;
    if (ws.collab_rank_buf != nullptr && ws.collab_rank_bytes >= kSeqLBytes) {
        std::memset(ws.collab_rank_buf, 0, kSeqLBytes);
        seq_L_tri = start_lifetime_array<uint32_t>(ws.collab_rank_buf, kSeqLCount);
    } else {
        const size_t align_mask = (alignof(uint32_t) / sb > 1u) ? (alignof(uint32_t) / sb - 1u) : 0u;
        const size_t pad_syms = (align_mask != 0u) ? ((align_mask + 1u - (arena.top & align_mask)) & align_mask) : 0u;
        if (pad_syms != 0u) (void)arena.alloc_uninit(pad_syms);
        PolySpan sl_sp = arena.alloc_zero((kSeqLBytes + sb - 1u) / sb);
        if (arena.oom) return false;
        seq_L_tri = start_lifetime_array<uint32_t>(arena.ptr_of(sl_sp.off), kSeqLCount);
    }
    auto seq_L_at = [&](uint32_t j, uint32_t k) noexcept -> uint32_t& {
        return seq_L_tri[((j * (j + 1u)) >> 1u) + k];
    };
    const size_t after_t_mark = arena.mark();

    uint8_t* syn_slot0 = ws.ov2_syn_buf;
    uint8_t* S_out = ws.ov2_syn_buf + ws.ov2_syn_slot_bytes;
    uint8_t* raw_y = fft.buf[4];
    const size_t t_end_al = (after_t_mark * sb + size_t{63u}) & ~size_t{63u};
    const uintptr_t tail_lo = reinterpret_cast<uintptr_t>(ws.ov2_arena) + t_end_al;
    const uintptr_t tail_hi = reinterpret_cast<uintptr_t>(raw_y);
    uint8_t* gf16_64k =
        (model.is_direct && f.bits == 16u && tail_hi > tail_lo &&
         (tail_hi - tail_lo) >= size_t{131072u})
            ? (ws.ov2_arena + t_end_al)
            : nullptr;
    uint8_t* v_par_cache = nullptr;
    bool v_par_ready = false;
    if (!model.is_direct && model.desc.is_highrate) {
        if (f.bits == 8u) v_par_cache = ws.ov2_syn_buf + size_t{2u} * ws.ov2_syn_slot_bytes;
        else if (f.bits == 16u && R <= 32768u) v_par_cache = fft.buf[3];
        else if (f.bits == 32u) v_par_cache = fft.buf[3];
    }

    RawColSpanFilter raw_flt{};
    constexpr size_t kSeqLAl = (kSeqLBytes + size_t{63u}) & ~size_t{63u};
    if (ws.collab_rank_buf != nullptr && ws.collab_rank_bytes > kSeqLAl) {
        raw_flt.init(ws.collab_rank_buf + kSeqLAl, ws.collab_rank_bytes - kSeqLAl, R, sb);
    }
    const size_t flt_end_off =
        (raw_flt.cap > 0u) ? raw_flt.bytes_reserved(ws.collab_rank_buf) : kSeqLAl;
    uint8_t* early_extra_buf =
        (ws.collab_rank_buf != nullptr && ws.collab_rank_bytes > flt_end_off)
            ? (ws.collab_rank_buf + flt_end_off)
            : nullptr;
    const size_t early_extra_bytes =
        (early_extra_buf != nullptr) ? (ws.collab_rank_bytes - flt_end_off) : 0u;

    uint32_t seq_piv[16]{};
    auto build_one_t_seq = [&](const uint8_t* y_col, uint32_t dst_h) noexcept -> bool {
        if (!raw_col_filter_accept(raw_flt, f, y_col)) {
            return false;
        }
        arena.restore(after_t_mark);
        model.compute_grs_syndromes(y_col, syn_slot0, S_out, gf16_64k, &kt, pool, v_par_cache, &v_par_ready);
        uint8_t* t_dst = arena.ptr_of(T_seqs[dst_h].off);
        if (s_tot == 0u) {
            std::memcpy(t_dst, S_out, static_cast<size_t>(R_prime) * sb);
        } else {
            PolySpan S_sp = arena.make_from_raw(S_out, R);
            PolySpan xi = poly_mul_lch(arena, fft, gamma, S_sp, use_fft, R);
            if (arena.oom) return false;
            std::memset(t_dst, 0, static_cast<size_t>(R_prime) * sb);
            if (xi.len > s_tot) {
                const size_t cp = std::min<size_t>(xi.len - s_tot, R_prime);
                std::memcpy(t_dst, arena.ptr_of(xi.off + s_tot), cp * sb);
            }
        }
        arena.restore(after_t_mark);
        uint32_t c_comb[16]{};
        for (uint32_t j = 0u; j < dst_h; ++j) {
            const uint32_t pj = seq_piv[j];
            uint32_t beta = f.load_sym(t_dst, pj);
            for (uint32_t k = 0u; k < j; ++k) {
                const uint32_t ck = c_comb[k];
                if (ck != 0u) {
                    const uint8_t* tk = arena.ptr_of(T_seqs[k].off);
                    const uint32_t vk = f.load_sym(tk, pj);
                    if (vk != 0u) beta ^= f.mul(ck, vk);
                }
            }
            if (beta != 0u) {
                for (uint32_t k = 0u; k <= j; ++k) {
                    const uint32_t ljk = seq_L_at(j, k);
                    if (ljk != 0u) c_comb[k] ^= f.mul(beta, ljk);
                }
            }
        }
        uint32_t piv = UINT32_MAX;
        uint32_t eta = 0u;
        for (uint32_t i = 0u; i < R_prime; ++i) {
            uint32_t wi = f.load_sym(t_dst, i);
            for (uint32_t k = 0u; k < dst_h; ++k) {
                const uint32_t ck = c_comb[k];
                if (ck != 0u) {
                    const uint8_t* tk = arena.ptr_of(T_seqs[k].off);
                    const uint32_t vk = f.load_sym(tk, i);
                    if (vk != 0u) wi ^= f.mul(ck, vk);
                }
            }
            if (wi != 0u) {
                piv = i;
                eta = wi;
                break;
            }
        }
        if (piv == UINT32_MAX) {
            return false;
        }
        const uint32_t eta_inv = f.inv(eta);
        seq_piv[dst_h] = piv;
        for (uint32_t k = 0u; k < dst_h; ++k) {
            seq_L_at(dst_h, k) = (c_comb[k] == 0u) ? 0u : f.mul(eta_inv, c_comb[k]);
        }
        seq_L_at(dst_h, dst_h) = eta_inv;
        return true;
    };

    uint32_t m_col = 0u;
    std::memset(ws.proj_cols, 0, static_cast<size_t>(ws.p0) * R * sb);
    project_syn_slice_accumulate(model, kt, syn_buf, row_stride, row_rel_off, 0u, slen,
                                 ws.p0, ws.proj_cols, pool);
    for (uint32_t p = 0u; p < ws.p0 && m_col < target_m; ++p) {
        const uint8_t* p_col = ws.proj_cols + static_cast<size_t>(p) * R * sb;
        if (build_one_t_seq(p_col, m_col)) ++m_col;
    }
    auto probe_one_lane = [&](size_t lane) noexcept {
        bool any_nz_y = false;
        uint32_t ep_i = 0u;
        for (uint32_t r = 0u; r < R; ++r) {
            if (ep_i < s_P && erased_p[ep_i] == r) {
                ++ep_i;
                f.store_sym(raw_y, r, 0u);
                continue;
            }
            const uint8_t* row_r = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off;
            const uint32_t v = extract_wire_lane(model.desc, row_r, slen, lane);
            f.store_sym(raw_y, r, v);
            if (v != 0u) any_nz_y = true;
        }
        if (any_nz_y && build_one_t_seq(raw_y, m_col)) ++m_col;
    };
    if (hint_lane != kNoBadLane && hint_lane < total_lanes && m_col < target_m) {
        probe_one_lane(hint_lane);
    }
    const size_t max_probes = std::min<size_t>(total_lanes, size_t{64u});
    const size_t stride_lane = std::max<size_t>(1u, total_lanes / max_probes);
    for (size_t pr = 0u; pr < max_probes && m_col < target_m; ++pr) {
        const size_t lane = (pr * stride_lane) % total_lanes;
        if (lane == hint_lane) continue;
        probe_one_lane(lane);
    }
    const bool has_unprobed_lanes = (m_col < target_m && total_lanes > max_probes);
    if (m_col == 0u && !has_unprobed_lanes) {
        return true;
    }
    // R5-P1-01: Attempt certified Schmidt-Sidorenko solve immediately from projections + <= 64
    // strided probes before falling back to an exhaustive unvisited-lane scan.
    if (m_col > 0u) {
        if (try_solve_collaborative_bm(
                model, arena, fft, T_seqs, m_col, R_prime, e_rem, known_e,
                after_t_mark, /*preserve_t_seqs=*/has_unprobed_lanes,
                erased_d, s_D, erased_p, s_P, ws.support_slot3,
                has_unprobed_lanes ? early_extra_buf : ws.collab_rank_buf,
                has_unprobed_lanes ? early_extra_bytes : ws.collab_rank_bytes,
                cand_err, e_cnt, e_max, out_grew)) {
            return true;
        }
        if (!has_unprobed_lanes) {
            return false;
        }
    }

    if (has_unprobed_lanes) {
        for (size_t lane = 0u; lane < total_lanes && m_col < target_m; ++lane) {
            if (lane == hint_lane) continue;
            if ((lane % stride_lane) == 0u && (lane / stride_lane) < max_probes) continue;
            probe_one_lane(lane);
        }
    }

    if (m_col == 0u) return true;
    return try_solve_collaborative_bm(
        model, arena, fft, T_seqs, m_col, R_prime, e_rem, known_e,
        after_t_mark, /*preserve_t_seqs=*/false,
        erased_d, s_D, erased_p, s_P, ws.support_slot3,
        ws.collab_rank_buf, ws.collab_rank_bytes,
        cand_err, e_cnt, e_max, out_grew);
}

// R2-P0-04: Global undeflated Hankel full-column-rank uniqueness certificate for multi-tile
// collaborative IRS when combined error degree `L = e_cnt > floor((R - s) / 2)`.
// Annihilates ONLY caller-declared erasures `s = s_D + s_P` (never `cand_err`) and certifies
// that the stacked Hankel rows `(T_{L-1+r}(y), ..., T_r(y))` over dirty-tile columns `y`
// have full column rank `== L` over `F_{2^b}`, proving `Lambda(z)` of degree `<= L` is unique!
struct GlobalCollabRankCtx {
    PolyArena persist_arena{};   // Region A (ws.collab_rank_buf): survives Mode-2 compute_syn_slice!
    PolySpan  gamma{};
    PolySpan  t_tmp{};
    PolySpan  row_sp{};
    PolySpan  basis_sp{};
    PolySpan  t_seqs[16]{};
    uint32_t* pivots = nullptr;  // Region A (ws.collab_rank_buf[0..piv_bytes)) when use_echelon == true
    uint32_t* seq_piv = nullptr; // Region A (ws.collab_rank_buf) when use_echelon == false (+0 B stack!)
    uint32_t* seq_L_tri = nullptr;
    uint32_t* tile_lane_cursor = nullptr;
    bool      use_echelon = false;
    bool      use_fft = false;
    uint32_t  L = 0u;
    uint32_t  s = 0u;
    uint32_t  R_u = 0u;
    uint32_t  rank = 0u;
    uint32_t  m_col = 0u;
    uint32_t  target_m = 0u;

    inline uint32_t& seq_L_at(uint32_t j, uint32_t k) noexcept {
        return seq_L_tri[((j * (j + 1u)) >> 1u) + k];
    }
};

CHEETAH_NOINLINE bool init_global_collab_rank_ctx(GlobalCollabRankCtx& g,
                                                  const ShardECModel& model,
                                                  const ShardECKernelTable& kt,
                                                  ShardECWorkView& ws,
                                                  const uint32_t* erased_d,
                                                  uint32_t s_D,
                                                  const uint32_t* erased_p,
                                                  uint32_t s_P,
                                                  uint32_t e_cnt,
                                                  PinnedThreadPool* pool) noexcept {
    const uint32_t s = s_D + s_P;
    const uint32_t R = model.R;
    const size_t ech_cap = std::min<size_t>(static_cast<size_t>(R), size_t{256u});
    const size_t piv_bytes = (ech_cap * sizeof(uint32_t) + size_t{63u}) & ~size_t{63u};
    if (e_cnt == 0u || s >= R || e_cnt >= (R - s) || !ws.collab_rank_buf ||
        ws.collab_rank_bytes <= piv_bytes || !ws.support_slot3) {
        return false;
    }
    const uint32_t R_u = R - s;
    const FieldOps& f = model.f;
    const size_t sb = f.sym_bytes;

    g.pivots = nullptr;
    g.persist_arena.init(f, ws.collab_rank_buf + piv_bytes, ws.collab_rank_bytes - piv_bytes);
    g.L = e_cnt;
    g.s = s;
    g.R_u = R_u;
    g.rank = 0u;
    g.m_col = 0u;
    g.use_fft = (R > 256u);
    g.seq_piv = nullptr;
    g.seq_L_tri = nullptr;
    g.tile_lane_cursor = nullptr;

    uint32_t* erased_alphas = ws.support_slot3;
    for (uint32_t i = 0u; i < s_D; ++i) erased_alphas[i] = model.alpha_of(erased_d[i]);
    for (uint32_t i = 0u; i < s_P; ++i) erased_alphas[s_D + i] = model.alpha_of(model.K + erased_p[i]);
    if (s > 0u) {
        PolyArena tmp_arena{};
        FftMulScratch tmp_fft{};
        tmp_arena.init(f, ws.ov2_arena, ws.ov2_arena_bytes);
        tmp_fft.init(f, ws.ov2_fft, ws.ov2_fft_slot_bytes, ws.ov2_fft_sz, &kt, pool);
        PolySpan tmp_gamma =
            build_gamma_product_tree(tmp_arena, tmp_fft, erased_alphas, s, g.use_fft && (s > 32u));
        if (tmp_arena.oom) return false;
        g.gamma = g.persist_arena.alloc_zero(tmp_gamma.len);
        if (g.persist_arena.oom) return false;
        std::memcpy(g.persist_arena.ptr_of(g.gamma.off),
                    tmp_arena.ptr_of(tmp_gamma.off),
                    tmp_gamma.len * sb);
    }

    const size_t mark_after_gamma = g.persist_arena.mark();
    const size_t need_echelon =
        static_cast<size_t>(R_u) + static_cast<size_t>(e_cnt) +
        static_cast<size_t>(e_cnt) * static_cast<size_t>(e_cnt);
    if (e_cnt <= 256u && mark_after_gamma + need_echelon <= g.persist_arena.cap_syms) {
        g.use_echelon = true;
        g.t_tmp = g.persist_arena.alloc_zero(R_u);
        g.row_sp = g.persist_arena.alloc_zero(e_cnt);
        g.basis_sp = g.persist_arena.alloc_zero(static_cast<size_t>(e_cnt) * static_cast<size_t>(e_cnt));
        if (g.persist_arena.oom) return false;
        g.pivots = start_lifetime_array<uint32_t>(ws.collab_rank_buf, static_cast<size_t>(e_cnt));
        for (uint32_t i = 0u; i < e_cnt; ++i) g.pivots[i] = UINT32_MAX;
    } else {
        g.use_echelon = false;
        // Carve non-echelon metadata (16 seq_piv + 136 lower-triangular seq_L + 64 tile_lane_cursor
        // = 216 u32s = 864 B, +0 B stack!) from unused `ws.collab_rank_buf[0..piv_bytes)` header
        // (piv_bytes == 1024 B whenever R > 256), falling back to `g.persist_arena` if piv_bytes < 864 B.
        constexpr size_t kMetaU32s = 16u + 136u + 64u;
        constexpr size_t kMetaBytes = kMetaU32s * sizeof(uint32_t);
        uint32_t* meta_u32 = nullptr;
        if (piv_bytes >= kMetaBytes) {
            std::memset(ws.collab_rank_buf, 0, kMetaBytes);
            meta_u32 = start_lifetime_array<uint32_t>(ws.collab_rank_buf, kMetaU32s);
        } else {
            const size_t align_mask = (alignof(uint32_t) / sb > 1u) ? (alignof(uint32_t) / sb - 1u) : 0u;
            const size_t pad_syms =
                (align_mask != 0u) ? ((align_mask + 1u - (g.persist_arena.top & align_mask)) & align_mask) : 0u;
            if (pad_syms != 0u) (void)g.persist_arena.alloc_uninit(pad_syms);
            PolySpan meta_sp = g.persist_arena.alloc_zero((kMetaBytes + sb - 1u) / sb);
            if (g.persist_arena.oom) return false;
            meta_u32 = start_lifetime_array<uint32_t>(g.persist_arena.ptr_of(meta_sp.off), kMetaU32s);
        }
        g.seq_piv = meta_u32;
        g.seq_L_tri = meta_u32 + 16u;
        g.tile_lane_cursor = meta_u32 + 16u + 136u;
        const size_t mark_after_meta = g.persist_arena.mark();
        if (g.persist_arena.cap_syms <= mark_after_meta + R_u) return false;
        const uint32_t max_m = static_cast<uint32_t>(
            (g.persist_arena.cap_syms - mark_after_meta) / std::max<size_t>(1u, R_u));
        const uint32_t rem_u = R_u - e_cnt;
        const uint32_t min_needed_m =
            static_cast<uint32_t>((static_cast<uint64_t>(e_cnt) + rem_u - 1u) / rem_u);
        const uint32_t base_cap_m = (R_u <= 16u) ? 15u : 12u;
        const uint32_t cap_m =
            std::min<uint32_t>(16u, std::max<uint32_t>(base_cap_m, min_needed_m + 2u));
        g.target_m = std::max<uint32_t>(1u, std::min<uint32_t>({cap_m, max_m, R_u - 1u, 16u}));
        for (uint32_t h = 0u; h < g.target_m; ++h) {
            g.t_seqs[h] = g.persist_arena.alloc_zero(R_u);
            if (g.persist_arena.oom) return false;
        }
    }
    return true;
}

CHEETAH_NOINLINE void ingest_global_collab_column(GlobalCollabRankCtx& g,
                                                  const ShardECModel& model,
                                                  const ShardECKernelTable& kt,
                                                  ShardECWorkView& ws,
                                                  const uint8_t* y_col,
                                                  uint8_t* gf16_64k,
                                                  uint8_t* v_par_cache,
                                                  bool& v_par_ready,
                                                  PinnedThreadPool* pool) noexcept {
    if (g.use_echelon ? (g.rank >= g.L) : (g.m_col >= g.target_m)) return;
    const FieldOps& f = model.f;
    const size_t sb = f.sym_bytes;
    const uint32_t R = model.R;
    uint8_t* syn_slot0 = ws.ov2_syn_buf;
    uint8_t* S_out = ws.ov2_syn_buf + ws.ov2_syn_slot_bytes;

    model.compute_grs_syndromes(y_col, syn_slot0, S_out, gf16_64k, &kt, pool,
                                v_par_cache, &v_par_ready);
    PolySpan dst_sp = g.use_echelon ? g.t_tmp : g.t_seqs[g.m_col];
    uint8_t* t_dst = g.persist_arena.ptr_of(dst_sp.off);
    if (g.s == 0u) {
        std::memcpy(t_dst, S_out, static_cast<size_t>(g.R_u) * sb);
    } else {
        PolyArena tmp_arena{};
        FftMulScratch tmp_fft{};
        tmp_arena.init(f, ws.ov2_arena, std::min<size_t>(ws.ov2_arena_bytes, (size_t{4u} * (static_cast<size_t>(R) + 4u) * sb + size_t{63u}) & ~size_t{63u}));
        tmp_fft.init(f, ws.ov2_fft, ws.ov2_fft_slot_bytes, ws.ov2_fft_sz, &kt, pool);
        PolySpan g_sp = tmp_arena.make_from_raw(g.persist_arena.ptr_of(g.gamma.off), g.gamma.len);
        PolySpan S_sp = tmp_arena.make_from_raw(S_out, R);
        PolySpan xi = poly_mul_lch(tmp_arena, tmp_fft, g_sp, S_sp, g.use_fft, R);
        if (tmp_arena.oom) return;
        std::memset(t_dst, 0, static_cast<size_t>(g.R_u) * sb);
        if (xi.len > g.s) {
            const size_t cp = std::min<size_t>(xi.len - g.s, g.R_u);
            std::memcpy(t_dst, tmp_arena.ptr_of(xi.off + g.s), cp * sb);
        }
    }

    bool any_nz = false;
    for (uint32_t i = 0u; i < g.R_u; ++i) {
        if (f.load_sym(t_dst, i) != 0u) {
            any_nz = true;
            break;
        }
    }
    if (!any_nz) return;

    if (!g.use_echelon) {
        // Accept t_dst into g.t_seqs[g.m_col] ONLY if linearly independent of g.t_seqs[0..g.m_col),
        // keeping every stored g.t_seqs[h] completely unmodified for multi-sequence BM while never
        // wasting m_col budget on duplicate or linearly dependent columns across passes.
        const uint32_t m = g.m_col;
        uint32_t c_comb[16]{};
        for (uint32_t j = 0u; j < m; ++j) {
            const uint32_t pj = g.seq_piv[j];
            uint32_t beta = f.load_sym(t_dst, pj);
            for (uint32_t k = 0u; k < j; ++k) {
                const uint32_t ck = c_comb[k];
                if (ck != 0u) {
                    const uint8_t* tk = g.persist_arena.ptr_of(g.t_seqs[k].off);
                    const uint32_t vk = f.load_sym(tk, pj);
                    if (vk != 0u) beta ^= f.mul(ck, vk);
                }
            }
            if (beta != 0u) {
                for (uint32_t k = 0u; k <= j; ++k) {
                    const uint32_t ljk = g.seq_L_at(j, k);
                    if (ljk != 0u) c_comb[k] ^= f.mul(beta, ljk);
                }
            }
        }
        uint32_t piv = UINT32_MAX;
        uint32_t eta = 0u;
        for (uint32_t i = 0u; i < g.R_u; ++i) {
            uint32_t wi = f.load_sym(t_dst, i);
            for (uint32_t k = 0u; k < m; ++k) {
                const uint32_t ck = c_comb[k];
                if (ck != 0u) {
                    const uint8_t* tk = g.persist_arena.ptr_of(g.t_seqs[k].off);
                    const uint32_t vk = f.load_sym(tk, i);
                    if (vk != 0u) wi ^= f.mul(ck, vk);
                }
            }
            if (wi != 0u) {
                piv = i;
                eta = wi;
                break;
            }
        }
        if (piv == UINT32_MAX) {
            return;
        }
        const uint32_t eta_inv = f.inv(eta);
        g.seq_piv[m] = piv;
        for (uint32_t k = 0u; k < m; ++k) {
            g.seq_L_at(m, k) = (c_comb[k] == 0u) ? 0u : f.mul(eta_inv, c_comb[k]);
        }
        g.seq_L_at(m, m) = eta_inv;
        ++g.m_col;
        return;
    }

    const uint32_t L = g.L;
    const uint32_t rows = g.R_u - L;
    uint8_t* row = g.persist_arena.ptr_of(g.row_sp.off);
    uint8_t* basis = g.persist_arena.ptr_of(g.basis_sp.off);
    for (uint32_t r = 0u; r < rows && g.rank < L; ++r) {
        bool row_nz = false;
        for (uint32_t j = 0u; j < L; ++j) {
            const uint32_t v = f.load_sym(t_dst, L - 1u - j + r);
            f.store_sym(row, j, v);
            if (v != 0u) row_nz = true;
        }
        if (!row_nz) continue;
        for (uint32_t j = 0u; j < L; ++j) {
            const uint32_t vj = f.load_sym(row, j);
            if (vj == 0u) continue;
            const uint32_t piv_idx = g.pivots[j];
            if (piv_idx != UINT32_MAX) {
                const uint8_t* prow = basis + static_cast<size_t>(piv_idx) * static_cast<size_t>(L) * sb;
                for (uint32_t c = j; c < L; ++c) {
                    const uint32_t pc = f.load_sym(prow, c);
                    if (pc != 0u) {
                        f.store_sym(row, c, f.load_sym(row, c) ^ f.mul(vj, pc));
                    }
                }
            } else {
                const uint32_t inv_v = f.inv(vj);
                uint8_t* dst_prow = basis + static_cast<size_t>(g.rank) * static_cast<size_t>(L) * sb;
                std::memset(dst_prow, 0, static_cast<size_t>(j) * sb);
                f.store_sym(dst_prow, j, 1u);
                for (uint32_t c = j + 1u; c < L; ++c) {
                    const uint32_t rc = f.load_sym(row, c);
                    f.store_sym(dst_prow, c, (rc == 0u) ? 0u : f.mul(rc, inv_v));
                }
                g.pivots[j] = g.rank;
                ++g.rank;
                break;
            }
        }
    }
}

CHEETAH_NOINLINE void ingest_global_collab_tile(GlobalCollabRankCtx& g,
                                                const ShardECModel& model,
                                                const ShardECKernelTable& kt,
                                                ShardECWorkView& ws,
                                                const uint8_t* syn_buf,
                                                size_t row_stride,
                                                size_t row_rel_off,
                                                size_t slen,
                                                const uint32_t* erased_p,
                                                uint32_t s_P,
                                                PinnedThreadPool* pool,
                                                uint32_t max_add_cols = 16u,
                                                size_t tile_idx = std::numeric_limits<size_t>::max(),
                                                bool skip_proj = false,
                                                bool allow_exhaustive = false) noexcept {
    if (g.use_echelon ? (g.rank >= g.L) : (g.m_col >= g.target_m)) return;
    const FieldOps& f = model.f;
    const size_t sb = f.sym_bytes;
    const uint32_t R = model.R;
    const size_t total_lanes = slen / sb;
    if (total_lanes == 0u) return;

    // Carve temporary per-tile Overlay-2 helpers (never relied upon across compute_syn_slice calls!)
    FftMulScratch tmp_fft{};
    tmp_fft.init(f, ws.ov2_fft, ws.ov2_fft_slot_bytes, ws.ov2_fft_sz, &kt, pool);
    uint8_t* raw_y = tmp_fft.buf[4];
    const size_t ov2_used_lo =
        (static_cast<size_t>(4u) * (static_cast<size_t>(R) + 4u) * sb + size_t{63u}) & ~size_t{63u};
    const uintptr_t tail_lo = reinterpret_cast<uintptr_t>(ws.ov2_arena) + ov2_used_lo;
    const uintptr_t tail_hi = reinterpret_cast<uintptr_t>(raw_y);
    uint8_t* gf16_64k =
        (model.is_direct && f.bits == 16u && tail_hi > tail_lo &&
         (tail_hi - tail_lo) >= size_t{131072u})
            ? reinterpret_cast<uint8_t*>(tail_lo)
            : nullptr;
    RawColSpanFilter raw_flt{};
    if (gf16_64k == nullptr && ws.ov2_arena != nullptr && ws.ov2_arena_bytes > ov2_used_lo) {
        raw_flt.init(ws.ov2_arena + ov2_used_lo, ws.ov2_arena_bytes - ov2_used_lo, R, sb);
    }
    uint8_t* v_par_cache = nullptr;
    bool v_par_ready = false;
    if (!model.is_direct && model.desc.is_highrate) {
        if (f.bits == 8u) v_par_cache = ws.ov2_syn_buf + size_t{2u} * ws.ov2_syn_slot_bytes;
        else if (f.bits == 16u && R <= 32768u) v_par_cache = tmp_fft.buf[3];
        else if (f.bits == 32u) v_par_cache = tmp_fft.buf[3];
    }

    const uint32_t add_cap = std::max<uint32_t>(1u, max_add_cols);
    const uint32_t tile_m_cap =
        (!g.use_echelon && add_cap < g.target_m)
            ? std::min<uint32_t>(g.target_m, g.m_col + add_cap)
            : g.target_m;
    auto tile_done = [&]() noexcept -> bool {
        return g.use_echelon ? (g.rank >= g.L) : (g.m_col >= tile_m_cap);
    };

    if (!skip_proj) {
        std::memset(ws.proj_cols, 0, static_cast<size_t>(ws.p0) * R * sb);
        project_syn_slice_accumulate(model, kt, syn_buf, row_stride, row_rel_off, 0u, slen,
                                     ws.p0, ws.proj_cols, pool);
        for (uint32_t p = 0u; p < ws.p0; ++p) {
            if (tile_done()) return;
            const uint8_t* p_col = ws.proj_cols + static_cast<size_t>(p) * R * sb;
            if (raw_col_filter_accept(raw_flt, f, p_col)) {
                ingest_global_collab_column(g, model, kt, ws, p_col, gf16_64k, v_par_cache, v_par_ready, pool);
            }
        }
        if (tile_done()) return;
    }

    auto probe_lane = [&](size_t lane) noexcept {
        bool any_nz_y = false;
        uint32_t ep_i = 0u;
        for (uint32_t r = 0u; r < R; ++r) {
            if (ep_i < s_P && erased_p[ep_i] == r) {
                ++ep_i;
                f.store_sym(raw_y, r, 0u);
                continue;
            }
            const uint8_t* row_r = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off;
            const uint32_t v = extract_wire_lane(model.desc, row_r, slen, lane);
            f.store_sym(raw_y, r, v);
            if (v != 0u) any_nz_y = true;
        }
        if (any_nz_y && raw_col_filter_accept(raw_flt, f, raw_y)) {
            ingest_global_collab_column(g, model, kt, ws, raw_y, gf16_64k, v_par_cache, v_par_ready, pool);
        }
    };

    const size_t max_probes = std::min<size_t>(total_lanes, size_t{64u});
    const size_t stride_lane = std::max<size_t>(1u, total_lanes / max_probes);
    if (!allow_exhaustive) {
        for (size_t pr = 0u; pr < max_probes; ++pr) {
            if (tile_done()) return;
            probe_lane((pr * stride_lane) % total_lanes);
        }
        return;
    }
    if (total_lanes > max_probes) {
        size_t start_lane =
            (g.tile_lane_cursor != nullptr && tile_idx < 64u)
                ? static_cast<size_t>(g.tile_lane_cursor[tile_idx])
                : size_t{0u};
        size_t lane = start_lane;
        for (; lane < total_lanes && !tile_done(); ++lane) {
            if ((lane % stride_lane) == 0u && (lane / stride_lane) < max_probes) {
                continue;
            }
            probe_lane(lane);
        }
        if (g.tile_lane_cursor != nullptr && tile_idx < 64u) {
            g.tile_lane_cursor[tile_idx] =
                static_cast<uint32_t>(std::min<size_t>(lane, std::numeric_limits<uint32_t>::max()));
        }
    }
}

CHEETAH_NOINLINE bool finalize_global_collab_rank_ctx(GlobalCollabRankCtx& g,
                                                      const ShardECModel& model,
                                                      ShardECWorkView& ws) noexcept {
    if (g.use_echelon) {
        return g.rank == g.L;
    }
    if (g.m_col == 0u) return false;
    const FieldOps& f = model.f;
    const size_t sb = f.sym_bytes;
    const uint32_t R_prime = g.R_u;
    PolyArena bm_arena{};
    bm_arena.init(f, ws.ov2_arena, ws.ov2_arena_bytes);
    PolySpan C = bm_arena.alloc_zero(R_prime + 1u);
    PolySpan C_old = bm_arena.alloc_zero(R_prime + 1u);
    PolySpan B_aux[16]{};
    for (uint32_t h = 0u; h < g.m_col; ++h) {
        B_aux[h] = bm_arena.alloc_zero(R_prime + 1u);
    }
    if (bm_arena.oom) return false;
    bm_arena.set(C, 0u, 1u);

    uint32_t L = 0u;
    bool     has_aux[16]{};
    uint32_t L_aux[16]{};
    uint32_t n_aux[16]{};
    uint32_t d_aux[16]{};

    for (uint32_t n = 0u; n < R_prime; ++n) {
        for (uint32_t h = 0u; h < g.m_col; ++h) {
            if (n < L) continue;
            const uint8_t* seq_h = g.persist_arena.ptr_of(g.t_seqs[h].off);
            uint32_t d = f.load_sym(seq_h, n);
            const uint8_t* c_ptr = bm_arena.ptr_of(C.off);
            for (uint32_t j = 1u; j <= L; ++j) {
                const uint32_t cj = f.load_sym(c_ptr, j);
                if (cj != 0u) {
                    const uint32_t sv = f.load_sym(seq_h, n - j);
                    if (sv != 0u) d ^= f.mul(cj, sv);
                }
            }
            if (d == 0u) continue;

            const uint32_t L_old = L;
            std::memcpy(bm_arena.ptr_of(C_old.off), c_ptr, static_cast<size_t>(L_old + 1u) * sb);
            if (!has_aux[h]) {
                std::memcpy(bm_arena.ptr_of(B_aux[h].off), bm_arena.ptr_of(C_old.off),
                            static_cast<size_t>(L_old + 1u) * sb);
                L_aux[h] = L_old;
                n_aux[h] = n;
                d_aux[h] = d;
                has_aux[h] = true;
                L = n + 1u;
            } else {
                const uint32_t delta = n - n_aux[h];
                const uint32_t scale = f.mul(d, f.inv(d_aux[h]));
                const uint32_t L_cand = L_aux[h] + delta;
                if (L_cand > R_prime) return false;
                uint8_t* cmut = bm_arena.ptr_of(C.off);
                const uint8_t* bh_ptr = bm_arena.ptr_of(B_aux[h].off);
                for (uint32_t j = 0u; j <= L_aux[h]; ++j) {
                    const uint32_t bj = f.load_sym(bh_ptr, j);
                    if (bj != 0u) {
                        const uint32_t prev = f.load_sym(cmut, j + delta);
                        f.store_sym(cmut, j + delta, prev ^ f.mul(scale, bj));
                    }
                }
                if (L_cand > L) {
                    std::memcpy(bm_arena.ptr_of(B_aux[h].off), bm_arena.ptr_of(C_old.off),
                                static_cast<size_t>(L_old + 1u) * sb);
                    L_aux[h] = L_old;
                    n_aux[h] = n;
                    d_aux[h] = d;
                    L = L_cand;
                }
            }
        }
    }
    if (L != g.L) return false;
    uint32_t active_m = 0u;
    for (uint32_t h = 0u; h < g.m_col; ++h) {
        if (has_aux[h]) {
            ++active_m;
            if (L_aux[h] + (R_prime - n_aux[h]) <= L) {
                return false;
            }
        }
    }
    if (static_cast<uint64_t>(active_m) * static_cast<uint64_t>(R_prime - L) <
        static_cast<uint64_t>(L)) {
        return false;
    }
    return true;
}

// Dispatch Verify-Only across Path A / Path B / Path C for one dirty tile.
size_t verify_only_tile_dispatch(const IErasureCodec* codec,
                                 const ShardECModel& model,
                                 const ShardECKernelTable& kt,
                                 const ShardECWorkView& ws,
                                 const SupportState& sup,
                                 const uint8_t* syn_buf,
                                 size_t row_stride,
                                 size_t row_rel_off,
                                 size_t slen,
                                 PinnedThreadPool* pool,
                                 bool& out_slab1_ready) noexcept {
    out_slab1_ready = false;
    if (!sup.use_path_bc) {
        return path_a_verify_only_tile(model, kt, ws, sup, syn_buf, row_stride, row_rel_off,
                                       slen, pool, out_slab1_ready);
    }
    if (model.desc.is_highrate) {
        return path_b_hr_verify_only_tile(codec, model, kt, ws, sup, syn_buf, row_stride, row_rel_off,
                                          slen, pool, out_slab1_ready);
    }
    return path_c_lr_verify_only_tile(codec, model, kt, ws, sup, syn_buf, row_stride, row_rel_off,
                                      slen, pool, out_slab1_ready);
}

// Dispatch Infallible Direct-Emit Commit across Path A / Path B / Path C for one dirty tile.
void commit_tile_dispatch_impl(const IErasureCodec* codec,
                               const ShardECModel& model,
                               const ShardECKernelTable& kt,
                               const ShardECWorkView& ws,
                               SupportState& sup,
                               const uint8_t* syn_buf,
                               size_t row_stride,
                               size_t row_rel_off,
                               size_t abs_off,
                               size_t slen,
                               void* const* orig_shards,
                               void* const* par_shards,
                               void* const* rec_orig,
                               void* const* rec_par,
                               bool correct_all,
                               PinnedThreadPool* pool,
                               bool reuse_slab1,
                               const ShardTailLayout* tail_tl) noexcept {
    if (!sup.use_path_bc) {
        path_a_commit_tile(model, kt, ws, sup, syn_buf, row_stride, row_rel_off, abs_off, slen,
                           orig_shards, par_shards, rec_orig, rec_par, correct_all, pool, reuse_slab1, tail_tl);
    } else if (model.desc.is_highrate) {
        path_b_hr_commit_tile(codec, model, kt, ws, sup, syn_buf, row_stride, row_rel_off, abs_off, slen,
                              orig_shards, par_shards, rec_orig, rec_par, correct_all, pool, reuse_slab1, tail_tl);
    } else {
        path_c_lr_commit_tile(codec, model, kt, ws, sup, syn_buf, row_stride, row_rel_off, abs_off, slen,
                              orig_shards, par_shards, rec_orig, rec_par, correct_all, pool, reuse_slab1, tail_tl);
    }
}

void commit_tile_dispatch(const IErasureCodec* codec,
                          const ShardECModel& model,
                          const ShardECKernelTable& kt,
                          const ShardECWorkView& ws,
                          SupportState& sup,
                          const uint8_t* syn_buf,
                          size_t row_stride,
                          size_t row_rel_off,
                          size_t abs_off,
                          size_t slen,
                          size_t real_S,
                          void* const* orig_shards,
                          void* const* par_shards,
                          void* const* rec_orig,
                          void* const* rec_par,
                          bool correct_all,
                          PinnedThreadPool* pool,
                          bool reuse_slab1 = false) noexcept {
    if (abs_off + slen <= real_S) [[likely]] {
        commit_tile_dispatch_impl(codec, model, kt, ws, sup, syn_buf, row_stride, row_rel_off,
                                  abs_off, slen, orig_shards, par_shards, rec_orig, rec_par,
                                  correct_all, pool, reuse_slab1, nullptr);
        return;
    }
    const size_t pkt = ws.part.pkt_bytes;
    const size_t real_slen = real_S - abs_off;
    const size_t bulk_sub = (real_slen / pkt) * pkt;
    const size_t tail_bytes = real_slen - bulk_sub;
    if (bulk_sub > 0u) {
        commit_tile_dispatch_impl(codec, model, kt, ws, sup, syn_buf, row_stride, row_rel_off,
                                  abs_off, bulk_sub, orig_shards, par_shards, rec_orig, rec_par,
                                  correct_all, pool, /*reuse_slab1=*/false, nullptr);
    }
    const ShardTailLayout tl = make_desc_tail_layout(model.desc, tail_bytes);
    commit_tile_dispatch_impl(codec, model, kt, ws, sup, syn_buf, row_stride,
                              row_rel_off + bulk_sub, abs_off + bulk_sub, pkt,
                              orig_shards, par_shards, rec_orig, rec_par, correct_all,
                              /*pool=*/nullptr, /*reuse_slab1=*/(reuse_slab1 && bulk_sub == 0u), &tl);
}

// Extract single-lane column `Syn_tile[:, local_lane]` into `out_col[0..R-1]` (using wire layout!).
void extract_syn_column_lane(const ShardECModel& model,
                             const uint8_t* syn_buf,
                             size_t row_stride,
                             size_t row_rel_off,
                             size_t slen,
                             size_t local_lane,
                             uint8_t* out_col) noexcept {
    for (uint32_t r = 0u; r < model.R; ++r) {
        const uint8_t* row = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off;
        const uint32_t v = extract_wire_lane(model.desc, row, slen, local_lane);
        model.f.store_sym(out_col, r, v);
    }
}

// Helper: verify exact scaling relation `syn1 == coef * syn0` across `[0..slen)` using fused SIMD!
bool verify_scaled_pair(const ShardECModel& model,
                        const ShardECKernelTable& kt,
                        const uint8_t* syn0,
                        const uint8_t* syn1,
                        size_t slen,
                        uint32_t coef) noexcept {
    return dispatch_scale_xor_cmp(model, kt, syn0, syn1, slen, coef);
}

// ============================================================================
// ALGO-06: Deterministic Single-Error (e = 1, s = 0, R >= 3) Cauchy Syndrome
// Ratio Fast-Path + All-Row / All-Lane / All-Tile Residual Verification
// ============================================================================

struct Algo06Candidate {
    bool     valid = false;
    bool     is_parity = false;
    uint32_t slot = 0u;       // < K for data shard, K + p for parity shard
    uint32_t g0 = 1u;         // G[0, slot] (for data shard)
    uint32_t inv_g0 = 1u;     // G[0, slot]^{-1} (for data shard)
    uint32_t ad = 0u;         // alpha_of(slot) (for LCH data shard)
    uint32_t tf_scaled = 1u;  // target_factor(slot) * inv_g0 (for LCH data shard)
};

// Identify a deterministic single-error candidate from one dirty syndrome tile using the
// scaled-Cauchy ratio identity:
//   rho = (S_1[e0] * R(0)) / (S_0[e0] * R(1)) = (x_j ^ y_0) / (x_j ^ y_1)
//   => x_j = (y_0 ^ rho * y_1) / (1 ^ rho)
// Rejects immediately (O(1)) on non-Cauchy custom matrices or multi-error patterns via
// scalar row spot-checks before touching full-tile SIMD verification.
bool identify_algo06_candidate(const ShardECModel& model,
                               const ShardECKernelTable& kt,
                               const uint8_t* syn_buf,
                               size_t row_stride,
                               size_t row_rel_off,
                               size_t slen,
                               Algo06Candidate& out) noexcept {
    out = Algo06Candidate{};
    const uint32_t R = model.R;
    if (R < 3u || (model.is_direct && model.desc.is_raid6)) {
        return false;
    }

    const uint8_t* syn0 = syn_buf + row_rel_off;
    const uint8_t* syn1 = syn_buf + row_stride + row_rel_off;
    const size_t pkt = (model.f.bits == 32u) ? size_t{128u} : size_t{64u};
    const size_t scan_chunk = (size_t{4096u} / pkt) * pkt;
    const size_t sb = model.f.sym_bytes;

    // Lockstep 4 KiB scan of (syn0, syn1): stops on the first nonzero chunk of EITHER row
    // so equal-magnitude e >= 2 cancellations in syn0 (or parity-only errors on row 0/1)
    // never perform a single-threaded full-shard scan of the zero row!
    size_t e0 = kNoBadLane;
    size_t e1 = kNoBadLane;
    for (size_t pos = 0u; pos < slen;) {
        const size_t take = std::min<size_t>(scan_chunk, slen - pos);
        const size_t l0 = dispatch_first_nonzero_lane(model, kt, syn0 + pos, take);
        const size_t l1 = dispatch_first_nonzero_lane(model, kt, syn1 + pos, take);
        if (l0 != kNoBadLane || l1 != kNoBadLane) {
            const size_t base_lane = pos / sb;
            e0 = (l0 != kNoBadLane) ? (base_lane + l0) : kNoBadLane;
            e1 = (l1 != kNoBadLane) ? (base_lane + l1) : kNoBadLane;
            break;
        }
        pos += take;
    }

    const uint32_t spot_lim = std::min<uint32_t>(R, 5u);
    if (e0 == kNoBadLane && e1 == kNoBadLane) {
        // Both row 0 and row 1 are identically zero across [0, slen) -> candidate parity r >= 2.
        for (uint32_t r = 2u; r < R; ++r) {
            const uint8_t* syn_r = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off;
            if (kt.or_reduce(syn_r, slen) != 0u) {
                out.valid = true;
                out.is_parity = true;
                out.slot = model.K + r;
                return true;
            }
        }
        return false;
    }
    if (e0 != kNoBadLane && (e1 == kNoBadLane || e0 < e1)) {
        // syn0[e0] != 0 while syn1[e0] == 0: can ONLY be parity p* = 0; spot-check rows 2..4!
        for (uint32_t r = 2u; r < spot_lim; ++r) {
            const uint8_t* syn_r = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off;
            if (extract_wire_lane(model.desc, syn_r, slen, e0) != 0u) {
                return false;
            }
        }
        out.valid = true;
        out.is_parity = true;
        out.slot = model.K;
        return true;
    }
    if (e1 != kNoBadLane && (e0 == kNoBadLane || e1 < e0)) {
        // syn0[e1] == 0 while syn1[e1] != 0: can ONLY be parity p* = 1; spot-check rows 2..4!
        for (uint32_t r = 2u; r < spot_lim; ++r) {
            const uint8_t* syn_r = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off;
            if (extract_wire_lane(model.desc, syn_r, slen, e1) != 0u) {
                return false;
            }
        }
        out.valid = true;
        out.is_parity = true;
        out.slot = model.K + 1u;
        return true;
    }

    // Both row 0 and row 1 are nonzero at identical first lane `e0` -> solve Cauchy ratio.
    const uint32_t v0 = extract_wire_lane(model.desc, syn0, slen, e0);
    const uint32_t v1 = extract_wire_lane(model.desc, syn1, slen, e0);
    if (v0 == 0u || v1 == 0u) {
        return false;
    }
    const uint32_t r0 = model.cauchy_row_factor(0u);
    const uint32_t r1 = model.cauchy_row_factor(1u);
    if (r0 == 0u || r1 == 0u) {
        return false;
    }
    const uint32_t rho = model.f.div(model.f.mul(v1, r0), model.f.mul(v0, r1));
    const uint32_t denom = 1u ^ rho;
    if (denom == 0u) {
        return false;
    }
    const uint32_t y0 = model.alpha_of(model.K);
    const uint32_t y1 = model.alpha_of(model.K + 1u);
    const uint32_t x_cand = model.f.div(y0 ^ model.f.mul(rho, y1), denom);

    uint32_t j_star = 0u;
    if (!model.slot_of_alpha(x_cand, j_star) || j_star >= model.K) {
        return false;
    }
    const uint32_t g0 = model.g_entry(0u, j_star);
    if (g0 == 0u) {
        return false;
    }
    const uint32_t inv_g0 = model.f.inv(g0);
    const uint32_t delta_e0 = model.f.mul(v0, inv_g0);

    // O(1) scalar spot-check at lane `e0` across rows 1..min(R-1, 4): rejects e >= 2
    // and non-Cauchy custom Direct matrices in ~30 ns before any full-tile SIMD scan.
    for (uint32_t r = 1u; r < spot_lim; ++r) {
        const uint8_t* syn_r = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off;
        const uint32_t vr = extract_wire_lane(model.desc, syn_r, slen, e0);
        const uint32_t gr = model.g_entry(r, j_star);
        if (model.f.mul(gr, delta_e0) != vr) {
            return false;
        }
    }

    out.valid = true;
    out.is_parity = false;
    out.slot = j_star;
    out.g0 = g0;
    out.inv_g0 = inv_g0;
    if (!model.is_direct) {
        uint32_t ad = 0u;
        uint32_t tf = 1u;
        model.prepare_lch_target_factors(&j_star, 1u, &ad, &tf);
        out.ad = ad;
        out.tf_scaled = model.f.mul(tf, inv_g0);
    }
    return true;
}

// Deterministic full-row, full-lane verification of an `Algo06Candidate` on one dirty tile:
//   - Parity candidate `p*`: requires `Syn[r] == 0` for EVERY `r != p*` across `[0, slen)`.
//   - Data candidate `j*`:   requires `Syn[r] == (G[r, j*] / G[0, j*]) * Syn[0]` for EVERY
//     `r in [1, R)` across `[0, slen)`.
// Zero probabilistic acceptance (NOGO-25 compliant); early-exits on first mismatch.
bool verify_algo06_tile(const ShardECModel& model,
                        const ShardECKernelTable& kt,
                        const Algo06Candidate& cand,
                        const uint8_t* syn_buf,
                        size_t row_stride,
                        size_t row_rel_off,
                        size_t slen,
                        PinnedThreadPool* pool) noexcept {
    if (!cand.valid) return false;
    const uint32_t R = model.R;
    const size_t pkt = (model.f.bits == 32u) ? size_t{128u} : size_t{64u};
    const uint64_t ver_bytes = sat_mul_u64(static_cast<uint64_t>(R - 1u), slen);
    const uint32_t ver_cap = shard_ec_thread_cap(ver_bytes, pool);

    if (cand.is_parity) {
        const uint32_t p_star = cand.slot - model.K;
        if (ver_cap > 1u && R < 64u && slen >= size_t{16384u}) {
            const size_t total_pkts = slen / pkt;
            const uint32_t nt = static_cast<uint32_t>(std::min<size_t>(
                ver_cap, std::min<size_t>(total_pkts, slen / size_t{4096u})));
            if (nt > 1u) {
                std::atomic<uint32_t> failed{0u};
                (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                    const size_t rel_lo = ((total_pkts * tid) / nthr) * pkt;
                    const size_t rel_hi =
                        (tid + 1u == nthr) ? slen : (((total_pkts * (tid + 1u)) / nthr) * pkt);
                    if (rel_hi <= rel_lo) return;
                    const size_t chunk = rel_hi - rel_lo;
                    for (uint32_t r = 0u; r < R; ++r) {
                        if (r == p_star) continue;
                        if (failed.load(std::memory_order_relaxed) != 0u) return;
                        const uint8_t* row =
                            syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel_lo;
                        if (kt.or_reduce(row, chunk) != 0u) {
                            failed.store(1u, std::memory_order_relaxed);
                            return;
                        }
                    }
                });
                return failed.load(std::memory_order_acquire) == 0u;
            }
        }
        if (ver_cap > 1u && R >= 32u) {
            const uint32_t nt = std::min<uint32_t>(ver_cap, R / 16u);
            if (nt > 1u) {
                std::atomic<uint32_t> failed{0u};
                (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                    const uint32_t r_lo = static_cast<uint32_t>((static_cast<uint64_t>(R) * tid) / nthr);
                    const uint32_t r_hi =
                        static_cast<uint32_t>((static_cast<uint64_t>(R) * (tid + 1u)) / nthr);
                    for (uint32_t r = r_lo; r < r_hi; ++r) {
                        if (r == p_star) continue;
                        if (failed.load(std::memory_order_relaxed) != 0u) return;
                        const uint8_t* row = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off;
                        if (kt.or_reduce(row, slen) != 0u) {
                            failed.store(1u, std::memory_order_relaxed);
                            return;
                        }
                    }
                });
                return failed.load(std::memory_order_acquire) == 0u;
            }
        }
        for (uint32_t r = 0u; r < R; ++r) {
            if (r == p_star) continue;
            const uint8_t* row = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off;
            if (kt.or_reduce(row, slen) != 0u) return false;
        }
        return true;
    }

    // Data candidate `j* = cand.slot`: verify `Syn[r] == c_r * Syn[0]` for all r in [1, R).
    const uint8_t* syn0 = syn_buf + row_rel_off;
    const uint32_t j_star = cand.slot;
    const bool have_mini = model.has_plan_mini_tables();
    const bool lch_need_rf_inv = !model.is_direct && model.desc.has_spillover && !model.desc.is_highrate;

    // Small R (< 64): precompute c_arr[1..R-1] once on stack; keep `syn0` chunk L1d-hot across all rows!
    if (R < 64u) {
        std::array<uint32_t, 64> c_arr{};
        if (model.is_direct) {
            for (uint32_t r = 1u; r < R; ++r) {
                const uint32_t gr = model.g_entry(r, j_star);
                c_arr[r] = (cand.inv_g0 == 1u) ? gr : model.f.mul(gr, cand.inv_g0);
            }
        } else {
            const uint32_t cnt = R - 1u;
            std::array<uint32_t, 128> b_vals{}, b_invs{}, b_scr{};
            std::array<uint32_t, 64> b_rf_num{};
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t r = 1u + i;
                const uint32_t ar = model.alpha_of(model.K + r);
                b_vals[i] = ar ^ cand.ad;
                if (!model.desc.has_spillover) {
                    if (model.desc.is_highrate) {
                        b_rf_num[i] = 1u;
                    } else {
                        const uint32_t blk = model.parity_coord(r) / model.T;
                        b_rf_num[i] = eval_cantor_s_k(
                            model.f, model.t_dim, cantor_point(model.f.bits, blk * model.T));
                    }
                } else if (model.desc.is_highrate) {
                    b_rf_num[i] = have_mini ? model.mini_inv_lam_d_at(r)
                                            : model.qd_di.eval_cantor(model.f, r, false);
                } else {
                    const uint32_t cr = model.parity_coord(r);
                    if (cr < model.T) {
                        if (have_mini) {
                            b_rf_num[i] = model.mini_inv_lam_d_at(cr - model.K);
                            b_vals[cnt + i] = 1u;
                        } else {
                            b_rf_num[i] = 1u;
                            b_vals[cnt + i] = model.qd_di.eval_cantor(model.f, cr, true);
                        }
                    } else {
                        b_rf_num[i] = eval_cantor_s_k(model.f, model.t_dim, ar);
                        b_vals[cnt + i] = model.qd_di.eval_cantor(model.f, cr, false);
                    }
                }
            }
            const size_t tot_inv = lch_need_rf_inv ? (static_cast<size_t>(cnt) * 2u) : cnt;
            model.f.batch_inv(b_vals.data(), b_invs.data(), b_scr.data(), tot_inv);
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t rf =
                    lch_need_rf_inv ? model.f.mul(b_rf_num[i], b_invs[cnt + i]) : b_rf_num[i];
                c_arr[1u + i] = model.f.mul(model.f.mul(cand.tf_scaled, rf), b_invs[i]);
            }
        }

        auto check_chunk_range = [&](size_t rel_lo, size_t rel_hi,
                                     std::atomic<uint32_t>* failed_flag) noexcept -> bool {
            const size_t chunk_cap = (size_t{4096u} / pkt) * pkt;
            size_t pos = rel_lo;
            while (pos < rel_hi) {
                if (failed_flag && failed_flag->load(std::memory_order_relaxed) != 0u) return false;
                const size_t take = std::min<size_t>(chunk_cap, rel_hi - pos);
                const uint8_t* s0 = syn0 + pos;
                for (uint32_t r = 1u; r < R; ++r) {
                    const uint8_t* sr = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + pos;
                    if (!dispatch_scale_xor_cmp(model, kt, s0, sr, take, c_arr[r])) {
                        if (failed_flag) failed_flag->store(1u, std::memory_order_relaxed);
                        return false;
                    }
                }
                pos += take;
            }
            return true;
        };

        if (ver_cap > 1u && slen >= size_t{16384u}) {
            const size_t total_pkts = slen / pkt;
            const uint32_t nt = static_cast<uint32_t>(std::min<size_t>(
                ver_cap, std::min<size_t>(total_pkts, slen / size_t{4096u})));
            if (nt > 1u) {
                std::atomic<uint32_t> failed{0u};
                (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                    const size_t rel_lo = ((total_pkts * tid) / nthr) * pkt;
                    const size_t rel_hi =
                        (tid + 1u == nthr) ? slen : (((total_pkts * (tid + 1u)) / nthr) * pkt);
                    if (rel_hi > rel_lo) {
                        (void)check_chunk_range(rel_lo, rel_hi, &failed);
                    }
                });
                return failed.load(std::memory_order_acquire) == 0u;
            }
        }
        return check_chunk_range(0u, slen, nullptr);
    }

    // Large R (>= 64): row-batched verification with Montgomery batch_inv (64 rows/batch).
    auto check_row_range = [&](uint32_t r_lo, uint32_t r_hi,
                               std::atomic<uint32_t>* failed_flag) noexcept -> bool {
        if (model.is_direct) {
            for (uint32_t r = r_lo; r < r_hi; ++r) {
                if (failed_flag && failed_flag->load(std::memory_order_relaxed) != 0u) return false;
                const uint32_t gr = model.g_entry(r, j_star);
                const uint32_t cr = (cand.inv_g0 == 1u) ? gr : model.f.mul(gr, cand.inv_g0);
                const uint8_t* sr = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off;
                if (!verify_scaled_pair(model, kt, syn0, sr, slen, cr)) {
                    if (failed_flag) failed_flag->store(1u, std::memory_order_relaxed);
                    return false;
                }
            }
            return true;
        }
        constexpr uint32_t kBatch = 64u;
        std::array<uint32_t, kBatch * 2u> b_vals{}, b_invs{}, b_scr{};
        std::array<uint32_t, kBatch> b_rf_num{};
        for (uint32_t r0 = r_lo; r0 < r_hi; r0 += kBatch) {
            if (failed_flag && failed_flag->load(std::memory_order_relaxed) != 0u) return false;
            const uint32_t cnt = std::min<uint32_t>(kBatch, r_hi - r0);
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t r = r0 + i;
                const uint32_t ar = model.alpha_of(model.K + r);
                b_vals[i] = ar ^ cand.ad;
                if (!model.desc.has_spillover) {
                    if (model.desc.is_highrate) {
                        b_rf_num[i] = 1u;
                    } else {
                        const uint32_t blk = model.parity_coord(r) / model.T;
                        b_rf_num[i] = eval_cantor_s_k(
                            model.f, model.t_dim, cantor_point(model.f.bits, blk * model.T));
                    }
                } else if (model.desc.is_highrate) {
                    b_rf_num[i] = have_mini ? model.mini_inv_lam_d_at(r)
                                            : model.qd_di.eval_cantor(model.f, r, false);
                } else {
                    const uint32_t cr = model.parity_coord(r);
                    if (cr < model.T) {
                        if (have_mini) {
                            b_rf_num[i] = model.mini_inv_lam_d_at(cr - model.K);
                            b_vals[cnt + i] = 1u;
                        } else {
                            b_rf_num[i] = 1u;
                            b_vals[cnt + i] = model.qd_di.eval_cantor(model.f, cr, true);
                        }
                    } else {
                        b_rf_num[i] = eval_cantor_s_k(model.f, model.t_dim, ar);
                        b_vals[cnt + i] = model.qd_di.eval_cantor(model.f, cr, false);
                    }
                }
            }
            const size_t tot_inv = lch_need_rf_inv ? (static_cast<size_t>(cnt) * 2u) : cnt;
            model.f.batch_inv(b_vals.data(), b_invs.data(), b_scr.data(), tot_inv);
            for (uint32_t i = 0u; i < cnt; ++i) {
                if (failed_flag && failed_flag->load(std::memory_order_relaxed) != 0u) return false;
                const uint32_t r = r0 + i;
                const uint32_t rf =
                    lch_need_rf_inv ? model.f.mul(b_rf_num[i], b_invs[cnt + i]) : b_rf_num[i];
                const uint32_t cr = model.f.mul(model.f.mul(cand.tf_scaled, rf), b_invs[i]);
                const uint8_t* sr = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off;
                if (!verify_scaled_pair(model, kt, syn0, sr, slen, cr)) {
                    if (failed_flag) failed_flag->store(1u, std::memory_order_relaxed);
                    return false;
                }
            }
        }
        return true;
    };

    const uint32_t check_rows = R - 1u;
    const uint32_t nt = (ver_cap > 1u && check_rows >= 32u)
                            ? std::min<uint32_t>(ver_cap, check_rows / 4u)
                            : 1u;
    if (nt > 1u) {
        std::atomic<uint32_t> failed{0u};
        (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
            const uint32_t r_lo =
                1u + static_cast<uint32_t>((static_cast<uint64_t>(check_rows) * tid) / nthr);
            const uint32_t r_hi =
                1u + static_cast<uint32_t>((static_cast<uint64_t>(check_rows) * (tid + 1u)) / nthr);
            if (r_hi > r_lo) {
                (void)check_row_range(r_lo, r_hi, &failed);
            }
        });
        return failed.load(std::memory_order_acquire) == 0u;
    }
    return check_row_range(1u, R, nullptr);
}

// Infallible `noexcept` single-shard commit for a fully verified `Algo06Candidate`.
// Applies `dst[abs_off..abs_off+slen) ^= coef * syn_row[0..slen)` directly in one pass.
void commit_algo06_slice_aligned(const ShardECModel& model,
                                 const ShardECKernelTable& kt,
                                 const Algo06Candidate& cand,
                                 const uint8_t* syn_row_ptr,
                                 size_t abs_off,
                                 size_t slen,
                                 void* const* orig_shards,
                                 void* const* par_shards,
                                 PinnedThreadPool* pool) noexcept {
    uint8_t* dst = cand.is_parity
                       ? (static_cast<uint8_t*>(par_shards[cand.slot - model.K]) + abs_off)
                       : (static_cast<uint8_t*>(orig_shards[cand.slot]) + abs_off);
    const uint32_t coef = cand.is_parity ? 1u : cand.inv_g0;
    const size_t pkt = (model.f.bits == 32u) ? size_t{128u} : size_t{64u};
    const uint32_t cap = shard_ec_thread_cap(sat_mul_u64(uint64_t{3u}, slen), pool);
    if (cap > 1u && slen >= size_t{32768u}) {
        const size_t total_pkts = slen / pkt;
        const uint32_t nt = static_cast<uint32_t>(std::min<size_t>(
            cap, std::min<size_t>(total_pkts, slen / size_t{8192u})));
        if (nt > 1u) {
            (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                const size_t rel_lo = ((total_pkts * tid) / nthr) * pkt;
                const size_t rel_hi =
                    (tid + 1u == nthr) ? slen : (((total_pkts * (tid + 1u)) / nthr) * pkt);
                if (rel_hi > rel_lo) {
                    dispatch_scale_row(model, kt, dst + rel_lo, syn_row_ptr + rel_lo,
                                       rel_hi - rel_lo, coef, true);
                }
            });
            return;
        }
    }
    dispatch_scale_row(model, kt, dst, syn_row_ptr, slen, coef, true);
}

void commit_algo06_slice(const ShardECModel& model,
                         const ShardECKernelTable& kt,
                         const Algo06Candidate& cand,
                         const uint8_t* syn_row_ptr,
                         size_t abs_off,
                         size_t slen,
                         size_t real_S,
                         void* const* orig_shards,
                         void* const* par_shards,
                         PinnedThreadPool* pool) noexcept {
    if (abs_off + slen <= real_S) [[likely]] {
        commit_algo06_slice_aligned(model, kt, cand, syn_row_ptr, abs_off, slen,
                                    orig_shards, par_shards, pool);
        return;
    }
    const size_t pkt = (model.f.bits == 32u) ? size_t{128u} : size_t{64u};
    const size_t real_slen = real_S - abs_off;
    const size_t bulk_sub = (real_slen / pkt) * pkt;
    const size_t tail_bytes = real_slen - bulk_sub;
    if (bulk_sub > 0u) {
        commit_algo06_slice_aligned(model, kt, cand, syn_row_ptr, abs_off, bulk_sub,
                                    orig_shards, par_shards, pool);
    }
    void* base_ptr = cand.is_parity ? par_shards[cand.slot - model.K] : orig_shards[cand.slot];
    const uint32_t coef = cand.is_parity ? 1u : cand.inv_g0;
    const ShardTailLayout tl = make_desc_tail_layout(model.desc, tail_bytes);
    emit_scaled_commit_out(model, kt, base_ptr, abs_off + bulk_sub,
                           syn_row_ptr + bulk_sub, pkt, coef, /*is_xor=*/true, &tl);
}

// ============================================================================
// NW-3 (R2-3B.4): Deterministic Narrow-Prefix e <= 4 Multi-Row Discovery +
// Stacked Hankel Recurrence + Full-R Residual & Outside-Prefix Verification
// ============================================================================

constexpr uint32_t kNw3MaxH = 4u;
constexpr uint32_t kNw3MaxErasuresD = 8u;
constexpr uint32_t kNw3MaxM = 2u * kNw3MaxH + kNw3MaxErasuresD;  // 16
constexpr uint32_t kNw3MaxData = kNw3MaxH + kNw3MaxErasuresD;    // 12
constexpr uint32_t kNw3MaxExtraPar = 8u;

struct Nw3Candidate {
    bool     valid = false;
    uint32_t h_max = 0u;
    uint32_t m = 0u;
    uint32_t e_pref = 0u;
    uint32_t m_D = 0u;
    uint32_t e_P_pref = 0u;
    uint32_t extra_par_cnt = 0u;
    uint32_t B_rows[kNw3MaxM]{};
    uint32_t pref_slots[kNw3MaxH]{};
    uint32_t pref_par[kNw3MaxH]{};
    uint32_t u_data[kNw3MaxData]{};
    uint32_t r_solve[kNw3MaxData]{};
    uint32_t cached_ad[kNw3MaxData]{};
    uint32_t cached_tf[kNw3MaxData]{};
    uint32_t extra_par[kNw3MaxExtraPar]{};
    alignas(64) uint8_t m_inv[kNw3MaxData * kNw3MaxData * 4u]{};
};

inline bool direct_has_custom_non_cauchy_mat(const ShardECWireDescriptor& desc) noexcept {
    return !desc.direct_canonical_cauchy &&
           (desc.direct_parity_mat_8 != nullptr || desc.direct_parity_mat_16 != nullptr);
}

inline bool nw3_eligible_for_m(const ShardECModel& model,
                               uint32_t s_D,
                               uint32_t s_P,
                               uint32_t e_max,
                               uint32_t m) noexcept {
    if (e_max == 0u || s_D > kNw3MaxErasuresD || m <= s_D || m > kNw3MaxM) return false;
    if (model.is_direct &&
        (model.desc.is_raid5 || model.desc.is_raid6 ||
         direct_has_custom_non_cauchy_mat(model.desc))) {
        return false;
    }
    return (model.R > m) && (model.R - s_P >= m);
}

inline bool nw3_eligible(const ShardECModel& model,
                         uint32_t s_D,
                         uint32_t s_P,
                         uint32_t e_max) noexcept {
    const uint32_t h_max = std::min<uint32_t>(kNw3MaxH, e_max);
    const uint32_t m_full = 2u * h_max + s_D;
    if (model.R < m_full + 4u) return false;
    const uint32_t m_fast = h_max + 1u + s_D;
    return nw3_eligible_for_m(model, s_D, s_P, e_max, m_fast) ||
           nw3_eligible_for_m(model, s_D, s_P, e_max, m_full);
}

// Solve overdetermined `n_eq x u` system `A * x = rhs` (`1 <= u <= 4`) over `model.f`.
// Returns true iff column rank == u AND every equation holds with zero residual.
bool nw3_gauss_solve_overdet(const FieldOps& f,
                             uint32_t (*mat)[kNw3MaxH + 1u],
                             uint32_t n_eq,
                             uint32_t u,
                             uint32_t* out_sol) noexcept {
    if (u == 0u || u > kNw3MaxH || n_eq < u) return false;
    uint32_t row = 0u;
    for (uint32_t col = 0u; col < u; ++col) {
        uint32_t piv = row;
        while (piv < n_eq && mat[piv][col] == 0u) ++piv;
        if (piv == n_eq) return false;  // rank < u
        if (piv != row) {
            for (uint32_t c = col; c <= u; ++c) {
                std::swap(mat[row][c], mat[piv][c]);
            }
        }
        const uint32_t inv_p = f.inv(mat[row][col]);
        if (inv_p != 1u) {
            for (uint32_t c = col; c <= u; ++c) {
                mat[row][c] = f.mul(mat[row][c], inv_p);
            }
        }
        for (uint32_t r = 0u; r < n_eq; ++r) {
            if (r == row) continue;
            const uint32_t fac = mat[r][col];
            if (fac == 0u) continue;
            for (uint32_t c = col; c <= u; ++c) {
                const uint32_t v = mat[row][c];
                if (v != 0u) mat[r][c] ^= f.mul(fac, v);
            }
        }
        ++row;
    }
    for (uint32_t r = u; r < n_eq; ++r) {
        if (mat[r][u] != 0u) return false;  // inconsistent equation
    }
    for (uint32_t i = 0u; i < u; ++i) {
        out_sol[i] = mat[i][u];
    }
    return true;
}

// Identify deterministic narrow-prefix `e <= 4` candidate from `m = 2*h_max + s_D` surviving
// parity rows via streaming RCEF column-basis extraction + stacked Hankel recurrence + closed-form
// `L = 1..4` root solvers. Rejects full-rank `e >= 5` on the very first 64/128B packet (< 1 us).
CHEETAH_NOINLINE bool identify_nw3_candidate_with_m(const ShardECModel& model,
                                                    const ShardECKernelTable& kt,
                                                    const uint8_t* syn_buf,
                                                    size_t row_stride,
                                                    size_t row_rel_off,
                                                    size_t slen,
                                                    const uint32_t* erased_d,
                                                    uint32_t s_D,
                                                    const uint32_t* erased_p,
                                                    uint32_t s_P,
                                                    uint32_t e_max,
                                                    uint32_t m,
                                                    Nw3Candidate& out) noexcept {
    out = Nw3Candidate{};
    if (!nw3_eligible_for_m(model, s_D, s_P, e_max, m)) return false;

    const FieldOps& f = model.f;
    const uint32_t K = model.K;
    const uint32_t R = model.R;
    const uint32_t h_max = std::min<uint32_t>(kNw3MaxH, e_max);
    const uint32_t r_cap = h_max + s_D;  // <= 12

    // 1. Collect first `m` surviving parity rows `B_rows[0..m-1]` (skipping `erased_p`).
    uint32_t b_cnt = 0u;
    uint32_t ep_i = 0u;
    for (uint32_t r = 0u; r < R && b_cnt < m; ++r) {
        if (ep_i < s_P && erased_p[ep_i] == r) {
            ++ep_i;
            continue;
        }
        out.B_rows[b_cnt++] = r;
    }
    if (b_cnt < m) return false;
    out.h_max = h_max;
    out.m = m;

    // 2. Streaming RCEF column-basis extraction across `[0, slen)` (uses 4 KiB L1d stack scratch).
    //    Fast O(r_cap^3) scalar rank-(r_cap+1) precheck on leading lanes rejects full-rank `e >= 5`
    //    in ~100 ns instead of running 4 SIMD RCEF passes (~2.3 us) across packet 0!
    const size_t pkt = (f.bits == 32u) ? size_t{128u} : size_t{64u};
    const size_t sb = f.sym_bytes;
    {
        const uint32_t nc = r_cap + 1u;  // <= 13
        if (slen / sb >= static_cast<size_t>(nc)) {
            uint32_t qmat[kNw3MaxData + 1u][kNw3MaxM];
            uint32_t qpiv[kNw3MaxData + 1u];
            uint8_t  qused[kNw3MaxM]{};
            bool full_rank_exceeded = true;
            for (uint32_t c = 0u; c < nc; ++c) {
                for (uint32_t r = 0u; r < m; ++r) {
                    const uint8_t* row_r =
                        syn_buf + static_cast<size_t>(out.B_rows[r]) * row_stride + row_rel_off;
                    qmat[c][r] = extract_wire_lane(model.desc, row_r, slen, c);
                }
                for (uint32_t pc = 0u; pc < c; ++pc) {
                    const uint32_t factor = qmat[c][qpiv[pc]];
                    if (factor == 0u) continue;
                    for (uint32_t r = 0u; r < m; ++r) {
                        const uint32_t pv = qmat[pc][r];
                        if (pv != 0u) qmat[c][r] ^= f.mul(factor, pv);
                    }
                }
                uint32_t pr = m;
                for (uint32_t r = 0u; r < m; ++r) {
                    if (qused[r] == 0u && qmat[c][r] != 0u) {
                        pr = r;
                        break;
                    }
                }
                if (pr == m) {
                    full_rank_exceeded = false;
                    break;
                }
                qused[pr] = 1u;
                qpiv[c] = pr;
                const uint32_t inv_p = f.inv(qmat[c][pr]);
                if (inv_p != 1u) {
                    for (uint32_t r = 0u; r < m; ++r) {
                        if (qmat[c][r] != 0u) qmat[c][r] = f.mul(qmat[c][r], inv_p);
                    }
                }
            }
            if (full_rank_exceeded) return false;
        }
    }
    const size_t chunk_cap = (size_t{1024u} / pkt) * pkt;
    alignas(64) uint8_t res_buf[1024];

    uint32_t raw_cols[kNw3MaxData][kNw3MaxM]{};
    uint32_t U[kNw3MaxData][kNw3MaxM]{};
    uint32_t piv_rows[kNw3MaxData]{};
    uint8_t  is_piv[kNw3MaxM]{};
    uint32_t k = 0u;

    size_t pos = 0u;
    bool first_pkt = true;
    while (pos < slen) {
        const size_t take = first_pkt ? std::min<size_t>(pkt, slen - pos)
                                      : std::min<size_t>(chunk_cap, slen - pos);
        first_pkt = false;
        const size_t base_lane = pos / sb;

        bool chunk_done = false;
        while (!chunk_done) {
            chunk_done = true;
            for (uint32_t ri = 0u; ri < m; ++ri) {
                if (is_piv[ri] != 0u) continue;
                const uint8_t* syn_ri =
                    syn_buf + static_cast<size_t>(out.B_rows[ri]) * row_stride + row_rel_off + pos;
                size_t bad_local = kNoBadLane;
                if (k == 0u) {
                    if (kt.or_reduce(syn_ri, take) != 0u) {
                        bad_local = dispatch_first_nonzero_lane(model, kt, syn_ri, take);
                    }
                } else if (k == 1u) {
                    const uint32_t c0 = U[0][ri];
                    const uint8_t* syn_p0 =
                        syn_buf + static_cast<size_t>(out.B_rows[piv_rows[0]]) * row_stride +
                        row_rel_off + pos;
                    if (!dispatch_scale_xor_cmp(model, kt, syn_p0, syn_ri, take, c0)) {
                        if (c0 == 0u) {
                            bad_local = dispatch_first_nonzero_lane(model, kt, syn_ri, take);
                        } else {
                            dispatch_scale_row(model, kt, res_buf, syn_p0, take, c0, false);
                            bad_local = dispatch_first_diff_lane(model, kt, res_buf, syn_ri, take);
                        }
                    }
                } else if (k == 2u) {
                    const uint32_t c0 = U[0][ri];
                    const uint32_t c1 = U[1][ri];
                    const uint8_t* syn_p0 =
                        syn_buf + static_cast<size_t>(out.B_rows[piv_rows[0]]) * row_stride +
                        row_rel_off + pos;
                    const uint8_t* syn_p1 =
                        syn_buf + static_cast<size_t>(out.B_rows[piv_rows[1]]) * row_stride +
                        row_rel_off + pos;
                    if (!dispatch_scale2_xor_cmp(model, kt, syn_p0, syn_p1, syn_ri, take, c0, c1)) {
                        if (c0 == 0u && c1 == 0u) {
                            bad_local = dispatch_first_nonzero_lane(model, kt, syn_ri, take);
                        } else if (c0 == 0u) {
                            dispatch_scale_row(model, kt, res_buf, syn_p1, take, c1, false);
                            bad_local = dispatch_first_diff_lane(model, kt, res_buf, syn_ri, take);
                        } else if (c1 == 0u) {
                            dispatch_scale_row(model, kt, res_buf, syn_p0, take, c0, false);
                            bad_local = dispatch_first_diff_lane(model, kt, res_buf, syn_ri, take);
                        } else {
                            dispatch_scale_row(model, kt, res_buf, syn_p0, take, c0, false);
                            dispatch_scale_row(model, kt, res_buf, syn_p1, take, c1, true);
                            bad_local = dispatch_first_diff_lane(model, kt, res_buf, syn_ri, take);
                        }
                    }
                } else {
                    bool first_term = true;
                    for (uint32_t a = 0u; a < k; ++a) {
                        const uint32_t c = U[a][ri];
                        if (c == 0u) continue;
                        const uint8_t* syn_pa =
                            syn_buf + static_cast<size_t>(out.B_rows[piv_rows[a]]) * row_stride +
                            row_rel_off + pos;
                        dispatch_scale_row(model, kt, res_buf, syn_pa, take, c, !first_term);
                        first_term = false;
                    }
                    if (first_term) {
                        if (kt.or_reduce(syn_ri, take) != 0u) {
                            bad_local = dispatch_first_nonzero_lane(model, kt, syn_ri, take);
                        }
                    } else if (kt.xor_cmp_or_reduce(res_buf, syn_ri, take) != 0u) {
                        bad_local = dispatch_first_diff_lane(model, kt, res_buf, syn_ri, take);
                    }
                }
                if (bad_local != kNoBadLane) {
                    if (k >= r_cap) return false;  // rank > h_max + s_D => e >= 5!
                    const size_t lane = base_lane + bad_local;
                    uint32_t col[kNw3MaxM]{};
                    for (uint32_t i = 0u; i < m; ++i) {
                        const uint8_t* row_i =
                            syn_buf + static_cast<size_t>(out.B_rows[i]) * row_stride + row_rel_off;
                        const uint32_t v = extract_wire_lane(model.desc, row_i, slen, lane);
                        raw_cols[k][i] = v;
                        col[i] = v;
                    }
                    for (uint32_t a = 0u; a < k; ++a) {
                        const uint32_t fac = col[piv_rows[a]];
                        if (fac == 0u) continue;
                        for (uint32_t i = 0u; i < m; ++i) {
                            const uint32_t uai = U[a][i];
                            if (uai != 0u) col[i] ^= f.mul(fac, uai);
                        }
                    }
                    const uint32_t piv_v = col[ri];
                    if (piv_v == 0u) return false;
                    const uint32_t inv_p = f.inv(piv_v);
                    for (uint32_t i = 0u; i < m; ++i) {
                        U[k][i] = (inv_p == 1u) ? col[i] : f.mul(col[i], inv_p);
                    }
                    for (uint32_t a = 0u; a < k; ++a) {
                        const uint32_t fac = U[a][ri];
                        if (fac == 0u) continue;
                        for (uint32_t i = 0u; i < m; ++i) {
                            const uint32_t uki = U[k][i];
                            if (uki != 0u) U[a][i] ^= f.mul(fac, uki);
                        }
                    }
                    piv_rows[k] = ri;
                    is_piv[ri] = 1u;
                    ++k;
                    chunk_done = false;
                    break;
                }
            }
        }
        pos += take;
    }

    // 3. Partial-fraction row weights `w[i] = 1 / (beta[B_rows[i]] * Q'(b_i))` in 1 batch_inv.
    uint32_t b_pts[kNw3MaxM]{};
    uint32_t denoms[kNw3MaxM]{};
    uint32_t w_rows[kNw3MaxM]{};
    uint32_t inv_scr[kNw3MaxM]{};
    for (uint32_t i = 0u; i < m; ++i) {
        b_pts[i] = model.alpha_of(K + out.B_rows[i]);
    }
    for (uint32_t i = 0u; i < m; ++i) {
        const uint32_t bi = b_pts[i];
        const uint32_t beta_i = model.cauchy_row_factor(out.B_rows[i]);
        if (beta_i == 0u) return false;
        uint32_t qp = 1u;
        for (uint32_t j = 0u; j < m; ++j) {
            if (j != i) qp = f.mul(qp, bi ^ b_pts[j]);
        }
        denoms[i] = f.mul(beta_i, qp);
        if (denoms[i] == 0u) return false;
    }
    f.batch_inv(denoms, w_rows, inv_scr, m);

    // 4. Known-data-erasure annihilator `A(X) = prod_{d in erased_d} (X ^ alpha(d))`.
    uint32_t A_poly[kNw3MaxErasuresD + 1u]{};
    A_poly[0] = 1u;
    for (uint32_t i = 0u; i < s_D; ++i) {
        const uint32_t xd = model.alpha_of(erased_d[i]);
        for (uint32_t j = i + 1u; j > 0u; --j) {
            A_poly[j] = A_poly[j - 1u] ^ f.mul(A_poly[j], xd);
        }
        A_poly[0] = f.mul(A_poly[0], xd);
    }

    // 5. Compute annihilated narrow moments `T[c][0..m'-1]` (`m' = 2 * h_max`).
    const uint32_t m_p = m - s_D;
    uint32_t T_seqs[kNw3MaxData][2u * kNw3MaxH]{};
    uint32_t rho = 0u;
    for (uint32_t c = 0u; c < k; ++c) {
        uint32_t M_vec[kNw3MaxM]{};
        for (uint32_t i = 0u; i < m; ++i) {
            const uint32_t yv = raw_cols[c][i];
            if (yv == 0u) continue;
            uint32_t term = f.mul(w_rows[i], yv);
            const uint32_t bi = b_pts[i];
            M_vec[0] ^= term;
            if (bi != 0u) {
                for (uint32_t j = 1u; j < m; ++j) {
                    term = f.mul(term, bi);
                    M_vec[j] ^= term;
                }
            }
        }
        bool nz_t = false;
        for (uint32_t j = 0u; j < m_p; ++j) {
            uint32_t acc = 0u;
            for (uint32_t a = 0u; a <= s_D; ++a) {
                const uint32_t ca = A_poly[a];
                if (ca != 0u) acc ^= f.mul(ca, M_vec[j + a]);
            }
            T_seqs[rho][j] = acc;
            if (acc != 0u) nz_t = true;
        }
        if (nz_t) ++rho;
    }

    auto is_erased_d = [&](uint32_t d) noexcept -> bool {
        return std::binary_search(erased_d, erased_d + s_D, d);
    };
    auto in_prefix_B = [&](uint32_t r) noexcept -> bool {
        return std::binary_search(out.B_rows, out.B_rows + m, r);
    };

    // 6. Solve stacked Hankel recurrence for `u = 1 .. h_max` and extract closed-form roots!
    if (rho == 0u) {
        out.e_pref = 0u;
    } else {
        bool solved = false;
        for (uint32_t u = 1u; u <= h_max; ++u) {
            if (m_p <= u) continue;
            const uint32_t per_seq = m_p - u;
            const uint32_t n_eq = rho * per_seq;
            if (n_eq < u || n_eq > kNw3MaxData * (2u * kNw3MaxH)) continue;

            uint32_t mat[kNw3MaxData * (2u * kNw3MaxH)][kNw3MaxH + 1u]{};
            uint32_t eq = 0u;
            for (uint32_t c = 0u; c < rho; ++c) {
                for (uint32_t t = 0u; t < per_seq; ++t) {
                    for (uint32_t j = 0u; j < u; ++j) {
                        mat[eq][j] = T_seqs[c][t + j];
                    }
                    mat[eq][u] = T_seqs[c][t + u];
                    ++eq;
                }
            }

            uint32_t lam[kNw3MaxH]{};
            if (!nw3_gauss_solve_overdet(f, mat, n_eq, u, lam)) continue;

            uint32_t roots[kNw3MaxH]{};
            bool roots_ok = false;
            if (u == 1u) {
                roots[0] = lam[0];
                roots_ok = true;
            } else if (u == 2u) {
                roots_ok = f.solve_monic_quadratic(lam[1], lam[0], roots[0], roots[1]);
            } else if (u == 3u) {
                roots_ok = f.solve_monic_cubic(lam[2], lam[1], lam[0], roots[0], roots[1], roots[2]);
            } else {
                roots_ok = f.solve_monic_quartic(lam[3], lam[2], lam[1], lam[0],
                                                 roots[0], roots[1], roots[2], roots[3]);
            }
            if (!roots_ok) continue;

            uint32_t slots[kNw3MaxH]{};
            bool valid_slots = true;
            for (uint32_t i = 0u; i < u; ++i) {
                uint32_t sl = 0u;
                if (!model.slot_of_alpha(roots[i], sl)) {
                    valid_slots = false;
                    break;
                }
                if (sl < K) {
                    if (is_erased_d(sl)) {
                        valid_slots = false;
                        break;
                    }
                } else {
                    if (!in_prefix_B(sl - K)) {
                        valid_slots = false;
                        break;
                    }
                }
                slots[i] = sl;
            }
            if (!valid_slots) continue;
            sort_u32_iterative(slots, u);
            for (uint32_t i = 1u; i < u; ++i) {
                if (slots[i] == slots[i - 1u]) {
                    valid_slots = false;
                    break;
                }
            }
            if (!valid_slots) continue;

            for (uint32_t i = 0u; i < u; ++i) out.pref_slots[i] = slots[i];
            out.e_pref = u;
            solved = true;
            break;
        }
        if (!solved) return false;
    }

    // 7. Build sorted `u_data` (`erased_d U pref_data`), `pref_par`, `r_solve` inside `B_rows`,
    //    and invert `m_D x m_D` submatrix into `out.m_inv`.
    uint32_t m_D = 0u;
    for (uint32_t i = 0u; i < s_D; ++i) out.u_data[m_D++] = erased_d[i];
    uint32_t e_P_pref = 0u;
    for (uint32_t i = 0u; i < out.e_pref; ++i) {
        if (out.pref_slots[i] < K) {
            out.u_data[m_D++] = out.pref_slots[i];
        } else {
            out.pref_par[e_P_pref++] = out.pref_slots[i] - K;
        }
    }
    if (m_D > kNw3MaxData || m_D > model.R - s_P - e_P_pref) return false;
    sort_u32_iterative(out.u_data, m_D);
    sort_u32_iterative(out.pref_par, e_P_pref);
    out.m_D = m_D;
    out.e_P_pref = e_P_pref;

    if (m_D > 0u) {
        uint32_t rs_cnt = 0u;
        uint32_t pp_i = 0u;
        for (uint32_t i = 0u; i < m && rs_cnt < m_D; ++i) {
            const uint32_t r = out.B_rows[i];
            while (pp_i < e_P_pref && out.pref_par[pp_i] < r) ++pp_i;
            if (pp_i < e_P_pref && out.pref_par[pp_i] == r) continue;
            out.r_solve[rs_cnt++] = r;
        }
        if (rs_cnt < m_D) return false;

        if (m_D == 1u) {
            const uint32_t g00 = model.g_entry(out.r_solve[0], out.u_data[0]);
            if (g00 == 0u) return false;
            f.store_sym(out.m_inv, 0u, f.inv(g00));
        } else {
            alignas(64) uint8_t mat_m[kNw3MaxData * kNw3MaxData * 4u];
            for (uint32_t a = 0u; a < m_D; ++a) {
                for (uint32_t b = 0u; b < m_D; ++b) {
                    f.store_sym(mat_m, static_cast<size_t>(a) * m_D + b,
                                model.g_entry(out.r_solve[a], out.u_data[b]));
                }
            }
            if (!gauss_jordan_invert(f, mat_m, out.m_inv, m_D)) return false;
        }
        if (!model.is_direct) {
            model.prepare_lch_target_factors(out.u_data, m_D, out.cached_ad, out.cached_tf);
        }
    }

    out.valid = true;
    return true;
}

CHEETAH_NOINLINE bool identify_nw3_candidate(const ShardECModel& model,
                                             const ShardECKernelTable& kt,
                                             const uint8_t* syn_buf,
                                             size_t row_stride,
                                             size_t row_rel_off,
                                             size_t slen,
                                             const uint32_t* erased_d,
                                             uint32_t s_D,
                                             const uint32_t* erased_p,
                                             uint32_t s_P,
                                             uint32_t e_max,
                                             Nw3Candidate& out) noexcept {
    out = Nw3Candidate{};
    if (!nw3_eligible(model, s_D, s_P, e_max)) return false;
    const uint32_t h_max = std::min<uint32_t>(kNw3MaxH, e_max);
    const uint32_t m_fast = h_max + 1u + s_D;
    const uint32_t m_full = 2u * h_max + s_D;
    if (slen / model.f.sym_bytes >= size_t{64u} &&
        nw3_eligible_for_m(model, s_D, s_P, e_max, m_fast)) {
        if (identify_nw3_candidate_with_m(model, kt, syn_buf, row_stride, row_rel_off, slen,
                                          erased_d, s_D, erased_p, s_P, e_max, m_fast, out)) {
            return true;
        }
    }
    if (m_full != m_fast && nw3_eligible_for_m(model, s_D, s_P, e_max, m_full)) {
        return identify_nw3_candidate_with_m(model, kt, syn_buf, row_stride, row_rel_off, slen,
                                             erased_d, s_D, erased_p, s_P, e_max, m_full, out);
    }
    return false;
}

// Deterministic full-row, full-lane verification of an `Nw3Candidate` on one dirty tile:
//   - Every surviving non-`pref_par` row INSIDE prefix `B_rows` MUST match identically 0.
//   - Any surviving row OUTSIDE `B_rows` that mismatches is captured into `cand.extra_par`
//     (deduplicated across tiles) up to `min(e_max, cand.e_pref + kNw3MaxExtraPar)`; exceeding
//     the budget immediately aborts and rejects `NW-3` with zero buffer mutations.
CHEETAH_NOINLINE bool verify_nw3_tile(const ShardECModel& model,
                                      const ShardECKernelTable& kt,
                                      const ShardECWorkView& ws,
                                      Nw3Candidate& cand,
                                      const uint8_t* syn_buf,
                                      size_t row_stride,
                                      size_t row_rel_off,
                                      size_t slen,
                                      const uint32_t* erased_p,
                                      uint32_t s_P,
                                      uint32_t e_max,
                                      PinnedThreadPool* pool) noexcept {
    if (!cand.valid) return false;
    const uint32_t R = model.R;
    const uint32_t m_D = cand.m_D;
    const uint32_t m = cand.m;
    const uint32_t b_last = cand.B_rows[m - 1u];
    const uint32_t max_total_e = std::min<uint32_t>(e_max, cand.e_pref + kNw3MaxExtraPar);
    if (cand.e_pref + cand.extra_par_cnt > max_total_e) return false;
    const uint32_t rem_budget = max_total_e - cand.e_pref - cand.extra_par_cnt;
    const size_t pkt = ws.part.pkt_bytes;
    const bool have_mini = model.has_plan_mini_tables();
    const bool lch_need_rf_inv = !model.is_direct && model.desc.has_spillover && !model.desc.is_highrate;

    auto is_erased_p = [&](uint32_t r) noexcept -> bool {
        return std::binary_search(erased_p, erased_p + s_P, r);
    };
    auto is_pref_par = [&](uint32_t r) noexcept -> bool {
        return std::binary_search(cand.pref_par, cand.pref_par + cand.e_P_pref, r);
    };
    auto is_r_solve = [&](uint32_t r) noexcept -> bool {
        return std::binary_search(cand.r_solve, cand.r_solve + m_D, r);
    };
    auto is_known_extra = [&](uint32_t r) noexcept -> bool {
        for (uint32_t i = 0u; i < cand.extra_par_cnt; ++i) {
            if (cand.extra_par[i] == r) return true;
        }
        return false;
    };

    // Helper: collect newly mismatching outside-prefix rows across `[r_lo, r_hi)` into `out_new`.
    // Returns false if any prefix row mismatches or `out_cnt > budget`.
    auto scan_row_range = [&](uint32_t r_lo, uint32_t r_hi,
                              const uint8_t* ed_ptr,
                              size_t rel, size_t sub_len,
                              uint32_t* out_new,
                              uint32_t& out_cnt,
                              uint32_t budget,
                              std::atomic<uint32_t>* abort_flag) noexcept -> bool {
        alignas(64) uint8_t worker_row[1024];
        if (m_D == 0u) {
            for (uint32_t r = r_lo; r < r_hi; ++r) {
                if (abort_flag && abort_flag->load(std::memory_order_relaxed) != 0u) return false;
                if (is_erased_p(r) || is_pref_par(r) || is_known_extra(r)) continue;
                const uint8_t* syn_r = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel;
                if (kt.or_reduce(syn_r, sub_len) != 0u) {
                    if (r <= b_last) {
                        if (abort_flag) abort_flag->store(1u, std::memory_order_relaxed);
                        return false;
                    }
                    bool dup = false;
                    for (uint32_t j = 0u; j < out_cnt; ++j) {
                        if (out_new[j] == r) { dup = true; break; }
                    }
                    if (!dup) {
                        if (out_cnt >= budget) {
                            if (abort_flag) abort_flag->store(1u, std::memory_order_relaxed);
                            return false;
                        }
                        out_new[out_cnt++] = r;
                    }
                }
            }
            return true;
        }

        if (!model.is_direct) {
            constexpr uint32_t kRowBatch = 16u;
            std::array<uint32_t, kRowBatch> b_rows{};
            std::array<uint32_t, kRowBatch> b_rf_num{};
            std::array<uint32_t, kRowBatch * (kNw3MaxData + 1u)> b_vals{};
            std::array<uint32_t, kRowBatch * (kNw3MaxData + 1u)> b_invs{};
            std::array<uint32_t, kRowBatch * (kNw3MaxData + 1u)> b_scr{};

            uint32_t r = r_lo;
            while (r < r_hi) {
                if (abort_flag && abort_flag->load(std::memory_order_relaxed) != 0u) return false;
                uint32_t cnt = 0u;
                while (r < r_hi && cnt < kRowBatch) {
                    if (is_erased_p(r) || is_pref_par(r) || is_r_solve(r) || is_known_extra(r)) {
                        ++r;
                        continue;
                    }
                    b_rows[cnt] = r;
                    const uint32_t ar = model.alpha_of(model.K + r);
                    for (uint32_t b = 0u; b < m_D; ++b) {
                        b_vals[cnt * m_D + b] = ar ^ cand.cached_ad[b];
                    }
                    if (!model.desc.has_spillover) {
                        if (model.desc.is_highrate) {
                            b_rf_num[cnt] = 1u;
                        } else {
                            const uint32_t blk = model.parity_coord(r) / model.T;
                            b_rf_num[cnt] = eval_cantor_s_k(
                                model.f, model.t_dim, cantor_point(model.f.bits, blk * model.T));
                        }
                    } else if (model.desc.is_highrate) {
                        b_rf_num[cnt] = have_mini ? model.mini_inv_lam_d_at(r)
                                                  : model.qd_di.eval_cantor(model.f, r, false);
                    }
                    ++cnt;
                    ++r;
                }
                if (cnt == 0u) break;

                size_t tot_inv = static_cast<size_t>(cnt) * m_D;
                if (lch_need_rf_inv) {
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        const uint32_t ri = b_rows[i];
                        const uint32_t cr = model.parity_coord(ri);
                        if (cr < model.T) {
                            if (have_mini) {
                                b_rf_num[i] = model.mini_inv_lam_d_at(cr - model.K);
                                b_vals[tot_inv + i] = 1u;
                            } else {
                                b_rf_num[i] = 1u;
                                b_vals[tot_inv + i] = model.qd_di.eval_cantor(model.f, cr, true);
                            }
                        } else {
                            const uint32_t ar = model.alpha_of(model.K + ri);
                            b_rf_num[i] = eval_cantor_s_k(model.f, model.t_dim, ar);
                            b_vals[tot_inv + i] = model.qd_di.eval_cantor(model.f, cr, false);
                        }
                    }
                    tot_inv += cnt;
                }
                model.f.batch_inv(b_vals.data(), b_invs.data(), b_scr.data(), tot_inv);
                const size_t rf_off = static_cast<size_t>(cnt) * m_D;

                for (uint32_t i = 0u; i < cnt; ++i) {
                    if (abort_flag && abort_flag->load(std::memory_order_relaxed) != 0u) return false;
                    const uint32_t ri = b_rows[i];
                    const uint32_t rf = lch_need_rf_inv
                                            ? model.f.mul(b_rf_num[i], b_invs[rf_off + i])
                                            : b_rf_num[i];
                    const uint8_t* syn_r = syn_buf + static_cast<size_t>(ri) * row_stride + row_rel_off + rel;
                    const uint32_t* inv_row = b_invs.data() + static_cast<size_t>(i) * m_D;

                    bool mismatch = false;
                    if (m_D == 1u) {
                        const uint32_t g0 = model.f.mul(model.f.mul(cand.cached_tf[0], rf), inv_row[0]);
                        mismatch = !dispatch_scale_xor_cmp(model, kt, ed_ptr, syn_r, sub_len, g0);
                    } else if (m_D == 2u) {
                        const uint32_t g0 = model.f.mul(model.f.mul(cand.cached_tf[0], rf), inv_row[0]);
                        const uint32_t g1 = model.f.mul(model.f.mul(cand.cached_tf[1], rf), inv_row[1]);
                        mismatch = !dispatch_scale2_xor_cmp(
                            model, kt, ed_ptr, ed_ptr + sub_len, syn_r, sub_len, g0, g1);
                    } else {
                        bool first = true;
                        for (uint32_t b = 0u; b < m_D; ++b) {
                            const uint32_t g_rb =
                                model.f.mul(model.f.mul(cand.cached_tf[b], rf), inv_row[b]);
                            if (g_rb == 0u) continue;
                            dispatch_scale_row(model, kt, worker_row,
                                               ed_ptr + static_cast<size_t>(b) * sub_len,
                                               sub_len, g_rb, !first);
                            first = false;
                        }
                        if (first) std::memset(worker_row, 0, sub_len);
                        mismatch = (kt.xor_cmp_or_reduce(worker_row, syn_r, sub_len) != 0u);
                    }
                    if (mismatch) {
                        if (ri <= b_last) {
                            if (abort_flag) abort_flag->store(1u, std::memory_order_relaxed);
                            return false;
                        }
                        bool dup = false;
                        for (uint32_t j = 0u; j < out_cnt; ++j) {
                            if (out_new[j] == ri) { dup = true; break; }
                        }
                        if (!dup) {
                            if (out_cnt >= budget) {
                                if (abort_flag) abort_flag->store(1u, std::memory_order_relaxed);
                                return false;
                            }
                            out_new[out_cnt++] = ri;
                        }
                    }
                }
            }
            return true;
        }

        // DirectGF8 / DirectGF16 check rows
        for (uint32_t r = r_lo; r < r_hi; ++r) {
            if (abort_flag && abort_flag->load(std::memory_order_relaxed) != 0u) return false;
            if (is_erased_p(r) || is_pref_par(r) || is_r_solve(r) || is_known_extra(r)) continue;
            const uint8_t* syn_r = syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel;
            bool mismatch = false;
            if (m_D == 1u) {
                const uint32_t g0 = model.g_entry(r, cand.u_data[0]);
                mismatch = !dispatch_scale_xor_cmp(model, kt, ed_ptr, syn_r, sub_len, g0);
            } else if (m_D == 2u) {
                const uint32_t g0 = model.g_entry(r, cand.u_data[0]);
                const uint32_t g1 = model.g_entry(r, cand.u_data[1]);
                mismatch = !dispatch_scale2_xor_cmp(
                    model, kt, ed_ptr, ed_ptr + sub_len, syn_r, sub_len, g0, g1);
            } else {
                bool first = true;
                for (uint32_t b = 0u; b < m_D; ++b) {
                    const uint32_t g_rb = model.g_entry(r, cand.u_data[b]);
                    if (g_rb == 0u) continue;
                    dispatch_scale_row(model, kt, worker_row,
                                       ed_ptr + static_cast<size_t>(b) * sub_len,
                                       sub_len, g_rb, !first);
                    first = false;
                }
                if (first) std::memset(worker_row, 0, sub_len);
                mismatch = (kt.xor_cmp_or_reduce(worker_row, syn_r, sub_len) != 0u);
            }
            if (mismatch) {
                if (r <= b_last) {
                    if (abort_flag) abort_flag->store(1u, std::memory_order_relaxed);
                    return false;
                }
                bool dup = false;
                for (uint32_t j = 0u; j < out_cnt; ++j) {
                    if (out_new[j] == r) { dup = true; break; }
                }
                if (!dup) {
                    if (out_cnt >= budget) {
                        if (abort_flag) abort_flag->store(1u, std::memory_order_relaxed);
                        return false;
                    }
                    out_new[out_cnt++] = r;
                }
            }
        }
        return true;
    };

    uint32_t tile_new[kNw3MaxExtraPar]{};
    uint32_t tile_new_cnt = 0u;
    uint8_t* ed_sub = ws.ov3b_slabs;
    size_t rel = 0u;
    const size_t nw3_sub_cap = std::min<size_t>(ws.r_tile_a, size_t{1024u});
    while (rel < slen) {
        const size_t sub_len = next_sub_tile_len(pkt, slen - rel, nw3_sub_cap, false);
        if (m_D == 1u) {
            const uint32_t c00 = model.f.load_sym(cand.m_inv, 0u);
            const uint8_t* src =
                syn_buf + static_cast<size_t>(cand.r_solve[0]) * row_stride + row_rel_off + rel;
            dispatch_scale_row(model, kt, ed_sub, src, sub_len, c00, false);
        } else if (m_D > 1u) {
            parallel_for_u32(m_D, 1u, sub_len * m_D, pool, [&](uint32_t b_lo, uint32_t b_hi) noexcept {
                for (uint32_t b = b_lo; b < b_hi; ++b) {
                    uint8_t* dst = ed_sub + static_cast<size_t>(b) * sub_len;
                    bool first = true;
                    for (uint32_t a = 0u; a < m_D; ++a) {
                        const uint32_t coef =
                            model.f.load_sym(cand.m_inv, static_cast<size_t>(b) * m_D + a);
                        if (coef == 0u) continue;
                        const uint8_t* src = syn_buf +
                                             static_cast<size_t>(cand.r_solve[a]) * row_stride +
                                             row_rel_off + rel;
                        dispatch_scale_row(model, kt, dst, src, sub_len, coef, !first);
                        first = false;
                    }
                    if (first) std::memset(dst, 0, sub_len);
                }
            });
        }

        // First verify ALL remaining surviving prefix rows `r <= b_last` (instant rejection on wrong support!).
        {
            uint32_t dummy_new[1]{};
            uint32_t dummy_cnt = 0u;
            if (!scan_row_range(0u, b_last + 1u, ed_sub, rel, sub_len,
                                dummy_new, dummy_cnt, 0u, nullptr)) {
                return false;
            }
        }

        // Next verify all outside-prefix rows `[b_last + 1, R)`, capturing up to `rem_budget` parity errors.
        const uint32_t out_start = b_last + 1u;
        if (out_start < R) {
            const uint32_t out_span = R - out_start;
            const uint32_t sub_cap = shard_ec_thread_cap(
                sat_mul_u64(static_cast<uint64_t>(out_span), sub_len), pool,
                uint64_t{262144u}, uint64_t{65536u});
            const uint32_t nt = (out_span >= 32u)
                                    ? std::min<uint32_t>(std::min<uint32_t>(sub_cap, 32u), out_span / 16u)
                                    : 1u;
            if (nt > 1u) {
                std::atomic<uint32_t> aborted{0u};
                uint32_t w_new[32][kNw3MaxExtraPar]{};
                uint32_t w_cnt[32]{};
                (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                    const uint32_t r_lo = out_start +
                        static_cast<uint32_t>((static_cast<uint64_t>(out_span) * tid) / nthr);
                    const uint32_t r_hi = out_start +
                        static_cast<uint32_t>((static_cast<uint64_t>(out_span) * (tid + 1u)) / nthr);
                    (void)scan_row_range(r_lo, r_hi, ed_sub, rel, sub_len,
                                         w_new[tid], w_cnt[tid], rem_budget, &aborted);
                });
                if (aborted.load(std::memory_order_acquire) != 0u) return false;
                for (uint32_t tid = 0u; tid < nt; ++tid) {
                    for (uint32_t j = 0u; j < w_cnt[tid]; ++j) {
                        const uint32_t r = w_new[tid][j];
                        bool dup = false;
                        for (uint32_t q = 0u; q < tile_new_cnt; ++q) {
                            if (tile_new[q] == r) { dup = true; break; }
                        }
                        if (!dup) {
                            if (tile_new_cnt >= rem_budget) return false;
                            tile_new[tile_new_cnt++] = r;
                        }
                    }
                }
            } else {
                if (!scan_row_range(out_start, R, ed_sub, rel, sub_len,
                                    tile_new, tile_new_cnt, rem_budget, nullptr)) {
                    return false;
                }
            }
        }
        rel += sub_len;
    }

    for (uint32_t i = 0u; i < tile_new_cnt; ++i) {
        cand.extra_par[cand.extra_par_cnt++] = tile_new[i];
    }
    return true;
}

// Finalize a fully verified `Nw3Candidate` into sorted `cand_err` and a Path-A `SupportState`
// ready for infallible commit (0 extra matrix inversion!).
void finalize_nw3_support(const ShardECModel& model,
                          ShardECWorkView& ws,
                          const Nw3Candidate& cand,
                          const uint32_t* erased_p,
                          uint32_t s_P,
                          uint32_t* cand_err,
                          uint32_t& out_e_cnt,
                          SupportState& sup) noexcept {
    out_e_cnt = 0u;
    for (uint32_t i = 0u; i < cand.e_pref; ++i) {
        cand_err[out_e_cnt++] = cand.pref_slots[i];
    }
    for (uint32_t i = 0u; i < cand.extra_par_cnt; ++i) {
        cand_err[out_e_cnt++] = model.K + cand.extra_par[i];
    }
    sort_u32_iterative(cand_err, out_e_cnt);

    uint32_t* u_data = ws.support_slot2;
    for (uint32_t i = 0u; i < cand.m_D; ++i) u_data[i] = cand.u_data[i];
    uint32_t* u_par = ws.support_slot2 + cand.m_D;
    uint32_t m_P = 0u;
    for (uint32_t i = 0u; i < s_P; ++i) u_par[m_P++] = erased_p[i];
    for (uint32_t i = 0u; i < cand.e_P_pref; ++i) u_par[m_P++] = cand.pref_par[i];
    for (uint32_t i = 0u; i < cand.extra_par_cnt; ++i) u_par[m_P++] = cand.extra_par[i];
    sort_u32_iterative(u_par, m_P);

    uint32_t* r_solve = ws.support_slot3;
    for (uint32_t i = 0u; i < cand.m_D; ++i) r_solve[i] = cand.r_solve[i];

    if (cand.m_D > 0u) {
        std::memcpy(ws.support_tables, cand.m_inv,
                    static_cast<size_t>(cand.m_D) * cand.m_D * model.f.sym_bytes);
    }

    sup = SupportState{};
    sup.valid = true;
    sup.commit_tables_ready = true;
    sup.use_path_bc = false;
    sup.m_D = cand.m_D;
    sup.m_P = m_P;
    sup.u_data = u_data;
    sup.u_par = u_par;
    sup.r_solve = r_solve;
}

// ============================================================================
// Multi-Tier Bounded-Distance Error-Location & Verification Waterfall
// ============================================================================
//
//   Live Tile Syndromes `S[0..R-1]` (`ws.syn_buf`)
//         |
//         +---> [Tier 0.5: ALGO-06] (`s == 0, e == 1`)
//         |       2-row Cauchy/RAID-6 ratio -> full-R residual verify -> commit
//         |
//         +---> [Tier 0.75: NW-3] (`u_B <= 4, s_D <= 8`, `m_fast = h + 1 + s_D <= 16`)
//         |       Streaming RCEF + Stacked Hankel + closed-form degree 1..4 roots
//         |       -> scratch `ed_sub` (`ws.ov3b_slabs`) + remaining-row residual gate
//         |
//         +---> [Tier 1.0: Cauchy Prefix `Q_I = [C_{I,D} | Y_I]`] (`5 <= u_B <= 16`)
//         |       64B/128B dirty-packet slice inside isolated `PolyArena`:
//         |         1) Pull surviving parity rows `r in I` (`u_r = (K + r)/K`, `v_d = K ^ d`)
//         |            until the FIRST left dependency `w * Q_I = 0` (`|I| <= s_D + u_max + 1`).
//         |         2) `w * C_{I,D} = 0` annihilates declared data erasures `D`; remaining
//         |            roots of `f(z) = sum_{r in I} w_r / (x_r ^ z)` yield candidate `T'`.
//         |         3) NON-NEGOTIABLE SAFETY GATE (Theorem 6.1 MDS Uniqueness):
//         |            `Q_I` NEVER authorizes commit on its own (guards equal-error `Y_0 == 0`
//         |            cancellation, rank-2 3-shard XOR triples, `8+6` rank-deficient hiding,
//         |            and `Data 0 + Parity 1` innocent-clean-shard accusation!). Reconstruct
//         |            `D U T'` strictly in `ws.ov3b_slabs` scratch, verify ALL `R - s_P - m_D`
//         |            unconsumed surviving parity rows (`scale4_gf8`/`gf16`), require every
//         |            `j in T'` to have nonzero reconstructed error, and enforce
//         |            `2 * (|T'| + |P_dirty|) + |D| + |P_erased| <= R`.
//         |            Any discrepancy aborts with 0 caller mutations -> Tier 1.5/2.0!
//         |
//         +---> [Tier 1.5 / Tier 2.0: Adaptive Prefix-BM -> Full Stacked Hankel / Collab IRS]
//                 Multi-column dual-weight projections + monotonic 2-phase verify-then-commit
// ============================================================================

constexpr uint32_t kQ1MaxU = 16u;
constexpr uint32_t kQ1MaxErasuresD = 16u;
constexpr uint32_t kQ1MaxData = kQ1MaxErasuresD + kQ1MaxU;  // 32 (`m_inv` <= 2,048 B in GF8/GF16)
constexpr uint32_t kQ1MaxPref = kQ1MaxData + 1u;            // 33

struct Q1CauchyCandidate {
    bool     valid = false;
    uint32_t m = 0u;
    uint32_t tprime_cnt = 0u;
    uint32_t m_D = 0u;
    uint32_t clean_pref_cnt = 0u;
    uint32_t dirty_par_cnt = 0u;
    uint32_t tprime_udata_mask = 0u;
    uint32_t tprime_nz_mask = 0u;
    uint32_t B_rows[kQ1MaxPref]{};
    uint32_t clean_pref_rows[kQ1MaxPref]{};
    uint32_t tprime_slots[kQ1MaxU]{};
    uint32_t u_data[kQ1MaxData]{};
    uint32_t r_solve[kQ1MaxData]{};
    uint32_t dirty_par[kQ1MaxU]{};
};

inline bool q1_cauchy_eligible(const ShardECModel& model,
                               uint32_t s_D,
                               uint32_t s_P,
                               uint32_t e_bdd) noexcept {
    if (!model.is_direct || model.f.sym_bytes > 2u) return false;
    if (model.desc.is_raid5 || model.desc.is_raid6 ||
        direct_has_custom_non_cauchy_mat(model.desc)) {
        return false;
    }
    if (e_bdd == 0u || s_D > kQ1MaxErasuresD) return false;
    return (model.R > s_P) && (model.R - s_P >= s_D + 2u);
}

CHEETAH_NOINLINE bool identify_q1_cauchy_candidate(const ShardECModel& model,
                                                   const ShardECKernelTable& kt,
                                                   ShardECWorkView& ws,
                                                   const uint8_t* syn_buf,
                                                   size_t row_stride,
                                                   size_t row_rel_off,
                                                   size_t slen,
                                                   const uint32_t* erased_d,
                                                   uint32_t s_D,
                                                   const uint32_t* erased_p,
                                                   uint32_t s_P,
                                                   uint32_t e_bdd,
                                                   Q1CauchyCandidate& out) noexcept {
    out = Q1CauchyCandidate{};
    if (!q1_cauchy_eligible(model, s_D, s_P, e_bdd)) return false;

    const FieldOps& f = model.f;
    const uint32_t K = model.K;
    const uint32_t R = model.R;
    const uint32_t u_max = std::min<uint32_t>(kQ1MaxU, e_bdd);
    const uint32_t r_cap = s_D + u_max;
    const uint32_t surv_total = R - s_P;
    const uint32_t m_cap = std::min<uint32_t>(surv_total, r_cap + 1u);
    if (m_cap == 0u || m_cap > kQ1MaxPref) return false;

    uint32_t surv_rows[kQ1MaxPref]{};
    {
        uint32_t sc = 0u;
        uint32_t ep_i = 0u;
        for (uint32_t r = 0u; r < R && sc < m_cap; ++r) {
            while (ep_i < s_P && erased_p[ep_i] < r) ++ep_i;
            if (ep_i < s_P && erased_p[ep_i] == r) continue;
            surv_rows[sc++] = r;
        }
        if (sc == 0u) return false;
    }

    // Locate the first dirty 64 B packet across surviving parity rows so partial-tile corruptions
    // (e.g. clean `[0, 60 KiB)` + dirty `[60 KiB, 64 KiB)`) never inspect an all-zero head slice.
    const size_t pkt = ws.part.pkt_bytes;
    size_t disc_off = slen;
    for (size_t off_p = 0u; off_p < slen; off_p += pkt) {
        const size_t take = std::min<size_t>(pkt, slen - off_p);
        uint32_t ep_i = 0u;
        bool pkt_dirty = false;
        for (uint32_t r = 0u; r < R; ++r) {
            while (ep_i < s_P && erased_p[ep_i] < r) ++ep_i;
            if (ep_i < s_P && erased_p[ep_i] == r) continue;
            const uint8_t* syn_r =
                syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + off_p;
            if (kt.or_reduce(syn_r, take) != 0u) {
                pkt_dirty = true;
                break;
            }
        }
        if (pkt_dirty) {
            disc_off = off_p;
            break;
        }
    }

    // Pure parity-erasure case (`s_D == 0, e == 0, s_P > 0`): all surviving parity rows are 0.
    if (disc_off >= slen) {
        if (s_D != 0u) return false;
        out.m = 1u;
        out.B_rows[0] = surv_rows[0];
        out.clean_pref_cnt = 1u;
        out.clean_pref_rows[0] = surv_rows[0];
        out.valid = true;
        return true;
    }

    const size_t want_slice = (f.sym_bytes == 2u) ? size_t{128u} : size_t{64u};
    const size_t slice_bytes = std::min<size_t>(slen - disc_off, want_slice);
    const uint32_t n_lanes = static_cast<uint32_t>(slice_bytes / f.sym_bytes);
    if (n_lanes < 16u) return false;

    const size_t ov_bytes =
        (ws.total_bytes > ws.persist_end) ? (ws.total_bytes - ws.persist_end) : size_t{0u};
    if (ws.ov2_syn_buf == nullptr || ov_bytes == 0u) return false;

    PolyArena arena{};
    arena.init(f, ws.ov2_syn_buf, ov_bytes);
    const uint32_t W = s_D + n_lanes;
    const PolySpan basis_sp = arena.alloc_zero(static_cast<size_t>(r_cap) * W);
    const PolySpan comb_sp  = arena.alloc_zero(static_cast<size_t>(r_cap) * m_cap);
    const PolySpan cur_sp   = arena.alloc_zero(W);
    const PolySpan curw_sp  = arena.alloc_zero(m_cap);
    if (arena.oom) return false;

    uint32_t piv_col[kQ1MaxData]{};
    uint32_t rank = 0u;
    bool found_dep = false;
    uint32_t m_dep = 0u;

    for (uint32_t a = 0u; a < m_cap; ++a) {
        const uint32_t r = surv_rows[a];
        out.B_rows[a] = r;
        const uint32_t xr = K + r;
        const uint32_t u_r_inv = (r == 0u) ? 1u : f.div(K, xr);

        for (uint32_t i = 0u; i < s_D; ++i) {
            arena.set(cur_sp, i, f.inv(xr ^ erased_d[i]));
        }
        const uint8_t* syn_r =
            syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + disc_off;
        for (uint32_t l = 0u; l < n_lanes; ++l) {
            const uint32_t raw = extract_wire_lane(model.desc, syn_r, slice_bytes, l);
            arena.set(cur_sp, s_D + l, (raw == 0u) ? 0u : f.mul(raw, u_r_inv));
        }
        for (uint32_t i = 0u; i < a; ++i) arena.set(curw_sp, i, 0u);
        arena.set(curw_sp, a, 1u);

        for (uint32_t b = 0u; b < rank; ++b) {
            const uint32_t pc = piv_col[b];
            const uint32_t fac = arena.get(cur_sp, pc);
            if (fac == 0u) continue;
            const size_t b_base = static_cast<size_t>(b) * W;
            for (uint32_t c = pc; c < W; ++c) {
                const uint32_t bv = arena.get(basis_sp, b_base + c);
                if (bv != 0u) arena.xor_at(cur_sp, c, f.mul(fac, bv));
            }
            const size_t c_base = static_cast<size_t>(b) * m_cap;
            for (uint32_t i = 0u; i <= a; ++i) {
                const uint32_t cv = arena.get(comb_sp, c_base + i);
                if (cv != 0u) arena.xor_at(curw_sp, i, f.mul(fac, cv));
            }
        }

        uint32_t pcol = W;
        for (uint32_t c = 0u; c < W; ++c) {
            if (arena.get(cur_sp, c) != 0u) {
                pcol = c;
                break;
            }
        }

        if (pcol == W) {
            found_dep = true;
            m_dep = a + 1u;
            break;
        }
        if (rank >= r_cap) {
            return false;  // rank > s_D + u_max => actual error count exceeds u_max!
        }

        const uint32_t inv_piv = f.inv(arena.get(cur_sp, pcol));
        const size_t dst_b = static_cast<size_t>(rank) * W;
        for (uint32_t c = pcol; c < W; ++c) {
            const uint32_t v = arena.get(cur_sp, c);
            arena.set(basis_sp, dst_b + c, (v == 0u) ? 0u : f.mul(v, inv_piv));
        }
        const size_t dst_c = static_cast<size_t>(rank) * m_cap;
        for (uint32_t i = 0u; i <= a; ++i) {
            const uint32_t v = arena.get(curw_sp, i);
            arena.set(comb_sp, dst_c + i, (v == 0u) ? 0u : f.mul(v, inv_piv));
        }
        piv_col[rank] = pcol;
        ++rank;
    }

    if (!found_dep || m_dep == 0u) return false;
    out.m = m_dep;

    uint32_t nz_w_val[kQ1MaxPref]{};
    uint32_t nz_x_pole[kQ1MaxPref]{};
    uint32_t clean_cnt = 0u;
    for (uint32_t i = 0u; i < m_dep; ++i) {
        const uint32_t wi = arena.get(curw_sp, i);
        if (wi != 0u) {
            out.clean_pref_rows[clean_cnt] = out.B_rows[i];
            nz_w_val[clean_cnt] = wi;
            nz_x_pole[clean_cnt] = K + out.B_rows[i];
            ++clean_cnt;
        }
    }
    if (clean_cnt == 0u) return false;
    out.clean_pref_cnt = clean_cnt;

    // Evaluate rational Cauchy annihilator `f(j) = sum_{r in I_clean} w_r / (x_r ^ j)` over
    // surviving data coordinates `j in [0, K) minus D`.
    uint32_t tp_cnt = 0u;
    uint32_t ed_i = 0u;
    for (uint32_t j = 0u; j < K; ++j) {
        while (ed_i < s_D && erased_d[ed_i] < j) ++ed_i;
        if (ed_i < s_D && erased_d[ed_i] == j) continue;
        uint32_t fj = 0u;
        for (uint32_t i = 0u; i < clean_cnt; ++i) {
            fj ^= f.mul(nz_w_val[i], f.inv(nz_x_pole[i] ^ j));
        }
        if (fj == 0u) {
            if (tp_cnt >= u_max) return false;
            out.tprime_slots[tp_cnt++] = j;
        }
    }
    out.tprime_cnt = tp_cnt;

    const uint32_t m_D = s_D + tp_cnt;
    if (m_D > kQ1MaxData || m_D > ws.m_a_max || clean_cnt <= m_D) {
        return false;
    }
    if (2u * tp_cnt + s_D + s_P > R) {
        return false;
    }

    // Merge sorted `erased_d` and sorted `tprime_slots` into `u_data` while recording `tprime_udata_mask`.
    {
        uint32_t ia = 0u, ib = 0u, ic = 0u;
        uint32_t mask = 0u;
        while (ia < s_D || ib < tp_cnt) {
            if (ib >= tp_cnt || (ia < s_D && erased_d[ia] < out.tprime_slots[ib])) {
                out.u_data[ic++] = erased_d[ia++];
            } else {
                mask |= (uint32_t{1u} << ic);
                out.u_data[ic++] = out.tprime_slots[ib++];
            }
        }
        out.m_D = ic;
        out.tprime_udata_mask = mask;
    }

    for (uint32_t i = 0u; i < m_D; ++i) {
        out.r_solve[i] = out.clean_pref_rows[i];
    }

    if (m_D > 0u) {
        const size_t need_tbl = static_cast<size_t>(m_D) * m_D * f.sym_bytes;
        if (ws.support_tables == nullptr || ws.support_tables_bytes < need_tbl) {
            return false;
        }
        if (m_D == 1u) {
            const uint32_t g00 = model.g_entry(out.r_solve[0], out.u_data[0]);
            if (g00 == 0u) return false;
            f.store_sym(ws.support_tables, 0u, f.inv(g00));
        } else {
            const PolySpan mat_sp = arena.alloc_zero(static_cast<size_t>(m_D) * m_D);
            if (arena.oom) return false;
            uint8_t* mat_m = arena.ptr_of(mat_sp.off);
            for (uint32_t a = 0u; a < m_D; ++a) {
                for (uint32_t b = 0u; b < m_D; ++b) {
                    f.store_sym(mat_m, static_cast<size_t>(a) * m_D + b,
                                model.g_entry(out.r_solve[a], out.u_data[b]));
                }
            }
            if (!gauss_jordan_invert(f, mat_m, ws.support_tables, m_D)) return false;
        }
    }

    out.valid = true;
    return true;
}

// Scratch-isolated full-shard residual verifier for `Q1CauchyCandidate`:
//   - Reconstructs candidate `ed_sub` strictly inside `ws.ov3b_slabs` (0 caller mutations!).
//   - Verifies ALL `R - s_P - m_D` unconsumed surviving parity rows using 4-row batched
//     `scale4_gf8` / `scale4_gf16`:
//       * Any mismatch on a `w_r != 0` row (`clean_pref_rows[m_D .. clean_pref_cnt)`) is an
//         immediate contradiction (`return false`).
//       * Any mismatch on a `w_r == 0` prefix row or an outside-prefix row `[B_last + 1, R)`
//         is deduplicated into `cand.dirty_par`, strictly enforcing Theorem 6.1 BDD uniqueness:
//         `2 * (|T'| + |dirty_par|) + s_D + s_P <= R`.
//   - Tracks `cand.tprime_nz_mask` across subtiles and requires every `j in T'` to have strictly
//     nonzero reconstructed error on the discovery tile (`is_discovery_tile == true`).
CHEETAH_NOINLINE bool verify_q1_cauchy_tile(const ShardECModel& model,
                                            const ShardECKernelTable& kt,
                                            const ShardECWorkView& ws,
                                            Q1CauchyCandidate& cand,
                                            const uint8_t* syn_buf,
                                            size_t row_stride,
                                            size_t row_rel_off,
                                            size_t slen,
                                            uint32_t s_D,
                                            const uint32_t* erased_p,
                                            uint32_t s_P,
                                            uint32_t e_bdd,
                                            bool is_discovery_tile) noexcept {
    if (!cand.valid) return false;
    const uint32_t R = model.R;
    const uint32_t m_D = cand.m_D;
    const uint32_t max_dirty_p =
        (e_bdd >= cand.tprime_cnt)
            ? std::min<uint32_t>(kQ1MaxU - cand.tprime_cnt, e_bdd - cand.tprime_cnt)
            : 0u;
    if (cand.dirty_par_cnt > max_dirty_p) return false;
    if (2u * (cand.tprime_cnt + cand.dirty_par_cnt) + s_D + s_P > R) return false;

    // Stage transactional copies so any subtile / Mode-2 tile rejection leaves `cand` unpolluted.
    uint32_t staged_dirty_cnt = cand.dirty_par_cnt;
    uint32_t staged_dirty_par[kQ1MaxU]{};
    for (uint32_t i = 0u; i < staged_dirty_cnt; ++i) {
        staged_dirty_par[i] = cand.dirty_par[i];
    }
    uint32_t staged_nz_mask = cand.tprime_nz_mask;

    auto is_erased_p = [&](uint32_t r) noexcept -> bool {
        return std::binary_search(erased_p, erased_p + s_P, r);
    };
    auto is_r_solve = [&](uint32_t r) noexcept -> bool {
        return std::binary_search(cand.r_solve, cand.r_solve + m_D, r);
    };
    auto is_clean_pref = [&](uint32_t r) noexcept -> bool {
        return std::binary_search(cand.clean_pref_rows,
                                  cand.clean_pref_rows + cand.clean_pref_cnt, r);
    };
    auto record_dirty_par = [&](uint32_t r) noexcept -> bool {
        if (is_clean_pref(r)) return false;  // Contradiction on a `w_r != 0` prefix check row!
        for (uint32_t i = 0u; i < staged_dirty_cnt; ++i) {
            if (staged_dirty_par[i] == r) return true;
        }
        if (staged_dirty_cnt >= max_dirty_p) return false;
        if (2u * (cand.tprime_cnt + staged_dirty_cnt + 1u) + s_D + s_P > R) return false;
        staged_dirty_par[staged_dirty_cnt++] = r;
        return true;
    };

    // Collect all unconsumed surviving check rows (`R - s_P - m_D` rows).
    uint32_t check_rows[256];
    uint32_t n_check = 0u;
    if (R <= 256u) {
        for (uint32_t r = 0u; r < R; ++r) {
            if (is_erased_p(r) || is_r_solve(r)) continue;
            check_rows[n_check++] = r;
        }
    }

    const size_t pkt = ws.part.pkt_bytes;
    constexpr size_t kQ1SubCap = 256u;
    const size_t sub_cap = std::min<size_t>(ws.r_tile_a, kQ1SubCap);
    uint8_t* const ed_sub = ws.ov3b_slabs;
    alignas(64) uint8_t worker_rows[4][kQ1SubCap];

    auto scale4_batch = [&](uint8_t* const dsts[4],
                            const uint32_t cs[4],
                            uint32_t n_dst,
                            const uint8_t* src,
                            size_t len,
                            bool xor_acc) noexcept {
        if (model.f.bits == 8u && kt.scale4_gf8 != nullptr) {
            const uint8_t cs8[4] = {
                static_cast<uint8_t>(cs[0]), static_cast<uint8_t>(cs[1]),
                static_cast<uint8_t>(cs[2]), static_cast<uint8_t>(cs[3]),
            };
            kt.scale4_gf8(dsts, cs8, n_dst, src, len, xor_acc);
        } else if (model.f.bits == 16u && kt.scale4_gf16 != nullptr) {
            const uint16_t cs16[4] = {
                static_cast<uint16_t>(cs[0]), static_cast<uint16_t>(cs[1]),
                static_cast<uint16_t>(cs[2]), static_cast<uint16_t>(cs[3]),
            };
            kt.scale4_gf16(dsts, cs16, n_dst, src, len,
                           model.desc.tower_alpha, model.desc.planar_altmap, xor_acc);
        } else {
            for (uint32_t k = 0u; k < n_dst; ++k) {
                dispatch_scale_row(model, kt, dsts[k], src, len, cs[k], xor_acc);
            }
        }
    };

    size_t rel = 0u;
    while (rel < slen) {
        const size_t sub_len = next_sub_tile_len(pkt, slen - rel, sub_cap, false);

        // 1. Reconstruct candidate `ed_sub[0..m_D)` strictly in `ws.ov3b_slabs` scratch (4-row batched).
        if (m_D == 1u) {
            const uint32_t c00 = model.f.load_sym(ws.support_tables, 0u);
            const uint8_t* src =
                syn_buf + static_cast<size_t>(cand.r_solve[0]) * row_stride + row_rel_off + rel;
            dispatch_scale_row(model, kt, ed_sub, src, sub_len, c00, false);
        } else if (m_D > 1u) {
            for (uint32_t b0 = 0u; b0 < m_D; b0 += 4u) {
                const uint32_t b_take = std::min<uint32_t>(4u, m_D - b0);
                uint8_t* dsts[4] = {nullptr, nullptr, nullptr, nullptr};
                for (uint32_t k = 0u; k < b_take; ++k) {
                    dsts[k] = ed_sub + static_cast<size_t>(b0 + k) * sub_len;
                }
                bool first = true;
                for (uint32_t a = 0u; a < m_D; ++a) {
                    uint32_t cs[4] = {0u, 0u, 0u, 0u};
                    uint32_t any_c = 0u;
                    for (uint32_t k = 0u; k < b_take; ++k) {
                        cs[k] = model.f.load_sym(ws.support_tables,
                                                 static_cast<size_t>(b0 + k) * m_D + a);
                        any_c |= cs[k];
                    }
                    if (any_c == 0u) continue;
                    const uint8_t* src = syn_buf +
                                         static_cast<size_t>(cand.r_solve[a]) * row_stride +
                                         row_rel_off + rel;
                    scale4_batch(dsts, cs, b_take, src, sub_len, !first);
                    first = false;
                }
                if (first) {
                    for (uint32_t k = 0u; k < b_take; ++k) std::memset(dsts[k], 0, sub_len);
                }
            }
        }

        // Track strictly nonzero reconstructed error on every `T'` slot (staged until commit).
        uint32_t need_nz = cand.tprime_udata_mask & ~staged_nz_mask;
        while (need_nz != 0u) {
            const uint32_t b = static_cast<uint32_t>(std::countr_zero(need_nz));
            need_nz &= (need_nz - 1u);
            if (kt.or_reduce(ed_sub + static_cast<size_t>(b) * sub_len, sub_len) != 0u) {
                staged_nz_mask |= (uint32_t{1u} << b);
            }
        }

        // 2. Verify all unconsumed surviving parity rows.
        auto check_one_row = [&](uint32_t r) noexcept -> bool {
            const uint8_t* syn_r =
                syn_buf + static_cast<size_t>(r) * row_stride + row_rel_off + rel;
            bool mismatch = false;
            if (m_D == 0u) {
                mismatch = (kt.or_reduce(syn_r, sub_len) != 0u);
            } else if (m_D == 1u) {
                mismatch = !dispatch_scale_xor_cmp(
                    model, kt, ed_sub, syn_r, sub_len, model.g_entry(r, cand.u_data[0]));
            } else if (m_D == 2u) {
                mismatch = !dispatch_scale2_xor_cmp(
                    model, kt, ed_sub, ed_sub + sub_len, syn_r, sub_len,
                    model.g_entry(r, cand.u_data[0]), model.g_entry(r, cand.u_data[1]));
            } else {
                bool first = true;
                for (uint32_t b = 0u; b < m_D; ++b) {
                    const uint32_t g_rb = model.g_entry(r, cand.u_data[b]);
                    if (g_rb == 0u) continue;
                    dispatch_scale_row(model, kt, worker_rows[0],
                                       ed_sub + static_cast<size_t>(b) * sub_len,
                                       sub_len, g_rb, !first);
                    first = false;
                }
                if (first) std::memset(worker_rows[0], 0, sub_len);
                mismatch = (kt.xor_cmp_or_reduce(worker_rows[0], syn_r, sub_len) != 0u);
            }
            return !mismatch || record_dirty_par(r);
        };

        if (R <= 256u && m_D >= 3u) {
            uint8_t* const w_ptrs[4] = {
                worker_rows[0], worker_rows[1], worker_rows[2], worker_rows[3]
            };
            uint32_t ci = 0u;
            for (; ci + 4u <= n_check; ci += 4u) {
                const uint32_t r0 = check_rows[ci + 0u];
                const uint32_t r1 = check_rows[ci + 1u];
                const uint32_t r2 = check_rows[ci + 2u];
                const uint32_t r3 = check_rows[ci + 3u];
                bool first = true;
                for (uint32_t b = 0u; b < m_D; ++b) {
                    const uint32_t ub = cand.u_data[b];
                    const uint32_t cs[4] = {
                        model.g_entry(r0, ub), model.g_entry(r1, ub),
                        model.g_entry(r2, ub), model.g_entry(r3, ub),
                    };
                    if ((cs[0] | cs[1] | cs[2] | cs[3]) == 0u) continue;
                    scale4_batch(w_ptrs, cs, 4u,
                                 ed_sub + static_cast<size_t>(b) * sub_len, sub_len, !first);
                    first = false;
                }
                if (first) std::memset(worker_rows, 0, sizeof(worker_rows));
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t rk = check_rows[ci + k];
                    const uint8_t* syn_rk =
                        syn_buf + static_cast<size_t>(rk) * row_stride + row_rel_off + rel;
                    if (kt.xor_cmp_or_reduce(worker_rows[k], syn_rk, sub_len) != 0u) {
                        if (!record_dirty_par(rk)) return false;
                    }
                }
            }
            for (; ci < n_check; ++ci) {
                if (!check_one_row(check_rows[ci])) return false;
            }
        } else if (R <= 256u) {
            for (uint32_t ci = 0u; ci < n_check; ++ci) {
                if (!check_one_row(check_rows[ci])) return false;
            }
        } else {
            for (uint32_t r = 0u; r < R; ++r) {
                if (is_erased_p(r) || is_r_solve(r)) continue;
                if (!check_one_row(r)) return false;
            }
        }

        rel += sub_len;
    }

    if (is_discovery_tile && (staged_nz_mask != cand.tprime_udata_mask)) {
        return false;
    }
    for (uint32_t i = cand.dirty_par_cnt; i < staged_dirty_cnt; ++i) {
        cand.dirty_par[i] = staged_dirty_par[i];
    }
    cand.dirty_par_cnt = staged_dirty_cnt;
    cand.tprime_nz_mask = staged_nz_mask;
    return true;
}

void finalize_q1_cauchy_support(const ShardECModel& model,
                                ShardECWorkView& ws,
                                const Q1CauchyCandidate& cand,
                                const uint32_t* erased_p,
                                uint32_t s_P,
                                uint32_t* cand_err,
                                uint32_t& out_e_cnt,
                                SupportState& sup) noexcept {
    out_e_cnt = 0u;
    for (uint32_t i = 0u; i < cand.tprime_cnt; ++i) {
        cand_err[out_e_cnt++] = cand.tprime_slots[i];
    }
    for (uint32_t i = 0u; i < cand.dirty_par_cnt; ++i) {
        cand_err[out_e_cnt++] = model.K + cand.dirty_par[i];
    }
    sort_u32_iterative(cand_err, out_e_cnt);

    uint32_t* u_data = ws.support_slot2;
    for (uint32_t i = 0u; i < cand.m_D; ++i) u_data[i] = cand.u_data[i];
    uint32_t* u_par = ws.support_slot2 + cand.m_D;
    uint32_t m_P = 0u;
    for (uint32_t i = 0u; i < s_P; ++i) u_par[m_P++] = erased_p[i];
    for (uint32_t i = 0u; i < cand.dirty_par_cnt; ++i) u_par[m_P++] = cand.dirty_par[i];
    sort_u32_iterative(u_par, m_P);

    uint32_t* r_solve = ws.support_slot3;
    for (uint32_t i = 0u; i < cand.m_D; ++i) r_solve[i] = cand.r_solve[i];

    // `ws.support_tables` already holds `m_inv` from `identify_q1_cauchy_candidate`.
    sup = SupportState{};
    sup.valid = true;
    sup.commit_tables_ready = true;
    sup.use_path_bc = false;
    sup.m_D = cand.m_D;
    sup.m_P = m_P;
    sup.u_data = u_data;
    sup.u_par = u_par;
    sup.r_solve = r_solve;
}

inline void write_report_success(CheetahErrorReport* rep,
                                 const uint32_t* err_sorted,
                                 uint32_t num_errors,
                                 uint32_t num_erasures) noexcept {
    if (!rep) return;
    rep->num_errors = num_errors;
    rep->num_erasures = num_erasures;
    rep->flags_out = (num_errors > rep->max_locations) ? CHEETAH_REPORT_TRUNCATED : 0u;
    const uint32_t w = std::min<uint32_t>(num_errors, rep->max_locations);
    if (w > 0u && rep->error_indices != nullptr) {
        std::memcpy(rep->error_indices, err_sorted, static_cast<size_t>(w) * sizeof(uint32_t));
    }
}

inline void write_report_failure(CheetahErrorReport* rep, uint32_t num_erasures) noexcept {
    if (!rep) return;
    rep->num_errors = 0u;
    rep->num_erasures = num_erasures;
    rep->flags_out = 0u;
}

inline CheetahResult map_internal_codec_status(CodecStatus st) noexcept {
    switch (st) {
        case CodecStatus::Ok:                return CHEETAH_SUCCESS;
        case CodecStatus::InvalidArguments:  return CHEETAH_INVALID_ARGUMENT;
        case CodecStatus::TooManyErasures:   return CHEETAH_NEED_MORE_DATA;
        case CodecStatus::UnalignedBuffer:   return CHEETAH_BAD_ALIGNMENT;
        case CodecStatus::WorkspaceTooSmall: return CHEETAH_WORKSPACE_TOO_SMALL;
        case CodecStatus::UnsupportedConfig: return CHEETAH_UNSUPPORTED;
        case CodecStatus::InternalError:     return CHEETAH_INTERNAL_ERROR;
    }
    return CHEETAH_INTERNAL_ERROR;
}

// Map errors from internal slice/verify hooks inside `execute_plan_correct` AFTER Step 6
// preflight (`s <= R`): `TooManyErasures` is impossible here and must NEVER return
// `CHEETAH_NEED_MORE_DATA` with unwritten report fields.
inline CheetahResult map_slice_hook_error(CodecStatus st) noexcept {
    if (st == CodecStatus::TooManyErasures) return CHEETAH_INTERNAL_ERROR;
    return map_internal_codec_status(st);
}

inline bool is_valid_buffer_size(size_t S, size_t gran) noexcept {
    return S > 0u && gran > 0u && S <= (std::numeric_limits<size_t>::max() / 4u) &&
           (S % gran) == 0u;
}

// Compute next TilePartition slice `(abs_off, slen)` iteratively (zero array allocation!).
inline size_t next_partition_slice(const TilePartition& part, size_t S, size_t off) noexcept {
    const size_t rem = S - off;
    if (rem <= part.exec_tile_bytes) return rem;
    return (part.exec_tile_bytes / part.pkt_bytes) * part.pkt_bytes;
}

}  // namespace

// ============================================================================
// Exported Internal Entry Points (Called From src/cheetah.cpp)
// ============================================================================

bool layout_verify_workspace(const IErasureCodec* codec,
                             uint32_t K,
                             uint32_t R,
                             size_t buffer_bytes,
                             size_t& out_bytes) noexcept {
    out_bytes = 0u;
    if (!codec || K == 0u || R == 0u) return false;
    if (!is_valid_buffer_size(buffer_bytes, codec->shard_size_granularity())) return false;
    const ShardECWireDescriptor desc = codec->describe_shard_ec();
    if (!desc.supports_verify) return false;
    const size_t req = codec->verify_workspace_bytes(buffer_bytes);
    if (req == kWorkspaceOverflow) return false;
    out_bytes = req;
    return true;
}

static CHEETAH_NOINLINE bool compute_layout_total_pure(const ShardECWireDescriptor& desc,
                                                       size_t enc_ws,
                                                       size_t ver_ws,
                                                       size_t buffer_bytes,
                                                       size_t& out_bytes) noexcept {
    ShardECWorkView view{};
    if (!build_shard_ec_layout_pure(desc, enc_ws, ver_ws, buffer_bytes, nullptr, 0u, view)) return false;
    out_bytes = view.total_bytes;
    return true;
}

bool layout_correct_workspace(const IErasureCodec* codec,
                              uint32_t K,
                              uint32_t R,
                              size_t buffer_bytes,
                              size_t& out_bytes) noexcept {
    out_bytes = 0u;
    if (!codec || K == 0u || R == 0u) return false;
    if (!is_valid_buffer_size(buffer_bytes, codec->shard_size_granularity())) return false;
    ShardECWireDescriptor desc{};
    size_t enc_ws = 0u, ver_ws = 0u;
    if (!query_desc_and_enc_ws_small(codec, buffer_bytes, desc, enc_ws, ver_ws)) return false;
    if (desc.is_midrate_full || desc.has_gl8_conj || !desc.use_standard_cantor) {
        return false;
    }
    return compute_layout_total_pure(desc, enc_ws, ver_ws, buffer_bytes, out_bytes);
}

struct CorrectMetaSpans {
    overlap::ByteSpan ws{};
    overlap::ByteSpan rep{};
    overlap::ByteSpan idx{};
    overlap::ByteSpan orig_arr{};
    overlap::ByteSpan rec_arr{};
    overlap::ByteSpan out_orig_arr{};
    overlap::ByteSpan out_rec_arr{};
};

// Zero-alloc pre-Commit writable-shard disjointness check:
//   Verifies that the exact `W = m_D + (correct_all ? m_P : 0)` shards about to be mutated
//   are mutually non-overlapping AND disjoint from all unmodified surviving shards and active
//   pointer arrays, while preserving valid read-only zero-page deduplication among untouched shards.
//   Uses O(1) scratch on monotonic ascending/descending layouts (even at W = 524,288), stack
//   scratch for shuffled W <= 256, and `scratch_bytes` (setting `borrowed_scratch = true`) only
//   for shuffled W > 256.
bool validate_writable_commit_disjoint(uint32_t K,
                                       uint32_t R,
                                       size_t buffer_bytes,
                                       void* const* original_data,
                                       void* const* recovery_data,
                                       void* const* recovered_original,
                                       void* const* recovered_recovery,
                                       bool correct_all,
                                       const uint32_t* u_data,
                                       uint32_t m_D,
                                       const uint32_t* u_par,
                                       uint32_t m_P,
                                       const CorrectMetaSpans& meta,
                                       uint8_t* scratch_bytes,
                                       size_t scratch_cap,
                                       bool& borrowed_scratch) noexcept {
    using namespace cheetah_core::overlap;
    borrowed_scratch = false;
    const uint32_t w_par = correct_all ? m_P : 0u;
    const uint32_t W = m_D + w_par;
    if (W == 0u) return true;

    auto get_w_ptr = [&](uint32_t idx) noexcept -> const void* {
        if (idx < m_D) {
            const uint32_t j = u_data[idx];
            return (original_data[j] != nullptr) ? original_data[j] : recovered_original[j];
        }
        const uint32_t r = u_par[idx - m_D];
        return (recovery_data[r] != nullptr) ? recovery_data[r] : recovered_recovery[r];
    };

    bool mono_asc = true;
    bool mono_desc = true;
    uintptr_t prev_w = 0u;
    for (uint32_t wi = 0u; wi < W; ++wi) {
        const void* p = get_w_ptr(wi);
        const ByteSpan ws = make_span(p, buffer_bytes);
        if (spans_overlap(ws, meta.orig_arr) ||
            spans_overlap(ws, meta.rec_arr) ||
            spans_overlap(ws, meta.out_orig_arr) ||
            spans_overlap(ws, meta.out_rec_arr)) {
            return false;
        }
        if (wi > 0u) {
            if (!(ws.lo > prev_w && (ws.lo - prev_w) >= buffer_bytes)) mono_asc = false;
            if (!(prev_w > ws.lo && (prev_w - ws.lo) >= buffer_bytes)) mono_desc = false;
        }
        prev_w = ws.lo;
    }

    auto check_readable_against = [&](auto&& overlaps_fn) noexcept -> bool {
        uint32_t ud = 0u;
        for (uint32_t j = 0u; j < K; ++j) {
            if (ud < m_D && u_data[ud] == j) {
                ++ud;
                continue;
            }
            if (original_data[j] != nullptr &&
                overlaps_fn(reinterpret_cast<uintptr_t>(original_data[j]))) {
                return false;
            }
        }
        uint32_t up = 0u;
        for (uint32_t r = 0u; r < R; ++r) {
            if (correct_all && up < m_P && u_par[up] == r) {
                ++up;
                continue;
            }
            if (recovery_data[r] != nullptr &&
                overlaps_fn(reinterpret_cast<uintptr_t>(recovery_data[r]))) {
                return false;
            }
        }
        return true;
    };

    if (mono_asc) {
        const uintptr_t w_min = reinterpret_cast<uintptr_t>(get_w_ptr(0u));
        const uintptr_t w_max = reinterpret_cast<uintptr_t>(get_w_ptr(W - 1u));
        uint32_t w_cur = 0u;
        uintptr_t w_cur_addr = w_min;
        uintptr_t w_prev_addr = 0u;
        return check_readable_against([&](uintptr_t x) noexcept -> bool {
            if (x < w_min) return (w_min - x) < buffer_bytes;
            if (x >= w_max) return (x - w_max) < buffer_bytes;
            if (w_cur > 0u && x < w_prev_addr) {
                uint32_t lo = 0u;
                uint32_t hi = w_cur;
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1u);
                    if (reinterpret_cast<uintptr_t>(get_w_ptr(mid)) < x) {
                        lo = mid + 1u;
                    } else {
                        hi = mid;
                    }
                }
                w_cur = lo;
                w_cur_addr = (w_cur < W) ? reinterpret_cast<uintptr_t>(get_w_ptr(w_cur)) : 0u;
                w_prev_addr = (w_cur > 0u) ? reinterpret_cast<uintptr_t>(get_w_ptr(w_cur - 1u)) : 0u;
            } else {
                while (w_cur < W && w_cur_addr < x) {
                    w_prev_addr = w_cur_addr;
                    ++w_cur;
                    if (w_cur < W) w_cur_addr = reinterpret_cast<uintptr_t>(get_w_ptr(w_cur));
                }
            }
            if (w_cur < W && (w_cur_addr - x) < buffer_bytes) return true;
            if (w_cur > 0u && (x - w_prev_addr) < buffer_bytes) return true;
            return false;
        });
    }

    if (mono_desc) {
        const uintptr_t w_max = reinterpret_cast<uintptr_t>(get_w_ptr(0u));
        const uintptr_t w_min = reinterpret_cast<uintptr_t>(get_w_ptr(W - 1u));
        uint32_t w_cur = 0u;
        uintptr_t w_cur_addr = w_max;
        uintptr_t w_prev_addr = 0u;
        return check_readable_against([&](uintptr_t x) noexcept -> bool {
            if (x >= w_max) return (x - w_max) < buffer_bytes;
            if (x < w_min) return (w_min - x) < buffer_bytes;
            if (w_cur > 0u && x > w_prev_addr) {
                uint32_t lo = 0u;
                uint32_t hi = w_cur;
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1u);
                    if (reinterpret_cast<uintptr_t>(get_w_ptr(mid)) > x) {
                        lo = mid + 1u;
                    } else {
                        hi = mid;
                    }
                }
                w_cur = lo;
                w_cur_addr = (w_cur < W) ? reinterpret_cast<uintptr_t>(get_w_ptr(w_cur)) : 0u;
                w_prev_addr = (w_cur > 0u) ? reinterpret_cast<uintptr_t>(get_w_ptr(w_cur - 1u)) : 0u;
            } else {
                while (w_cur < W && w_cur_addr > x) {
                    w_prev_addr = w_cur_addr;
                    ++w_cur;
                    if (w_cur < W) w_cur_addr = reinterpret_cast<uintptr_t>(get_w_ptr(w_cur));
                }
            }
            if (w_cur < W && (x - w_cur_addr) < buffer_bytes) return true;
            if (w_cur > 0u && (w_prev_addr - x) < buffer_bytes) return true;
            return false;
        });
    }

    uintptr_t stack_w[256];
    uintptr_t* w = nullptr;
    if (W <= 256u) {
        w = stack_w;
    } else {
        if (!scratch_bytes || static_cast<size_t>(W) > (scratch_cap / sizeof(uintptr_t))) {
            return false;
        }
        borrowed_scratch = true;
        w = start_lifetime_array<uintptr_t>(scratch_bytes, W);
    }
    for (uint32_t wi = 0u; wi < W; ++wi) {
        w[wi] = reinterpret_cast<uintptr_t>(get_w_ptr(wi));
    }
    heapsort_uptr(w, W);
    for (uint32_t wi = 1u; wi < W; ++wi) {
        if ((w[wi] - w[wi - 1u]) < buffer_bytes) {
            return false;
        }
    }
    return check_readable_against([&](uintptr_t x) noexcept -> bool {
        return sorted_overlaps_point(w, W, buffer_bytes, x);
    });
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
CheetahResult execute_plan_verify(const IErasureCodec* codec,
                                  uint32_t K,
                                  uint32_t R,
                                  CheetahEngine /*resolved_engine*/,
                                  CheetahCpuIsa /*resolved_isa*/,
                                  size_t buffer_bytes,
                                  const void* const* original_data,
                                  const void* const* recovery_data,
                                  uint8_t* out_valid,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  PinnedThreadPool* pool) {
    if (!out_valid || !overlap::span_valid(out_valid, 1u)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    const overlap::ByteSpan valid_span = overlap::make_span(out_valid, 1u);
    // Step 2: Buffer size check (BEFORE R == 0!)
    const size_t gran = codec ? codec->shard_size_granularity() : size_t{1u};
    if (!is_valid_buffer_size(buffer_bytes, gran)) {
        return CHEETAH_INVALID_SIZE;
    }
    // Step 5: R == 0 & engine support check (BEFORE shard/workspace checks!)
    if (R == 0u || !codec) {
        return CHEETAH_UNSUPPORTED;
    }
    const ShardECWireDescriptor desc = codec->describe_shard_ec();
    if (!desc.supports_verify) {
        return CHEETAH_UNSUPPORTED;
    }
    // Step 6: Shard pointer & span wraparound preflight (1 B shard alignment; intact-stripe API!)
    overlap::ByteSpan orig_arr{};
    overlap::ByteSpan rec_arr{};
    if (!original_data || !recovery_data ||
        !overlap::ptr_array_span(original_data, K, orig_arr) ||
        !overlap::ptr_array_span(recovery_data, R, rec_arr) ||
        overlap::spans_overlap(valid_span, orig_arr) ||
        overlap::spans_overlap(valid_span, rec_arr)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    for (uint32_t j = 0u; j < K; ++j) {
        if (!original_data[j]) return CHEETAH_INVALID_ARGUMENT;
        if (!overlap::span_valid(original_data[j], buffer_bytes)) return CHEETAH_INVALID_ARGUMENT;
        if (overlap::spans_overlap(valid_span, overlap::make_span(original_data[j], buffer_bytes))) {
            return CHEETAH_INVALID_ARGUMENT;
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (!recovery_data[r]) return CHEETAH_INVALID_ARGUMENT;
        if (!overlap::span_valid(recovery_data[r], buffer_bytes)) return CHEETAH_INVALID_ARGUMENT;
        if (overlap::spans_overlap(valid_span, overlap::make_span(recovery_data[r], buffer_bytes))) {
            return CHEETAH_INVALID_ARGUMENT;
        }
    }
    // Step 7: Workspace check reusing validated `desc` (accepts (NULL, 0) for valid 0B codecs;
    // rejects bogus (NULL, >0) and misaligned workspace even when req_ws == 0 — !).
    const size_t req_ws = codec->verify_workspace_bytes(buffer_bytes);
    if (req_ws == kWorkspaceOverflow) {
        return CHEETAH_INVALID_SIZE;
    }
    if (!workspace && (req_ws > 0u || workspace_bytes > 0u)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (workspace != nullptr && !is_aligned64(workspace)) {
        return CHEETAH_BAD_ALIGNMENT;
    }
    if (workspace != nullptr && !overlap::span_valid(workspace, workspace_bytes)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (workspace_bytes < req_ws) {
        return CHEETAH_WORKSPACE_TOO_SMALL;
    }
    // Verify writable workspace is disjoint from pointer arrays and all input shards
    // (preserving valid read-only shard deduplication).
    if (workspace != nullptr && workspace_bytes > 0u) {
        const overlap::ByteSpan ws_span = overlap::make_span(workspace, workspace_bytes);
        if (overlap::spans_overlap(ws_span, orig_arr) ||
            overlap::spans_overlap(ws_span, rec_arr) ||
            overlap::spans_overlap(ws_span, valid_span)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        for (uint32_t j = 0u; j < K; ++j) {
            if (overlap::spans_overlap(ws_span, overlap::make_span(original_data[j], buffer_bytes))) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        for (uint32_t r = 0u; r < R; ++r) {
            if (overlap::spans_overlap(ws_span, overlap::make_span(recovery_data[r], buffer_bytes))) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
    }

    NonOwningWs ws_view(static_cast<uint8_t*>(workspace), workspace_bytes);
    bool match = false;
    const CodecStatus st = codec->verify_fused(original_data, recovery_data, buffer_bytes,
                                               ws_view.ws, match, pool, /*prevalidated=*/true);
    if (st != CodecStatus::Ok) {
        return map_internal_codec_status(st);
    }
    *out_valid = match ? uint8_t{1u} : uint8_t{0u};
    return CHEETAH_SUCCESS;
}

static inline bool ensure_correct_support_tables(const ShardECModel& model,
                                                 const ShardECKernelTable& kt,
                                                 ShardECWorkView& ws,
                                                 const uint32_t* erased_d,
                                                 uint32_t s_D,
                                                 const uint32_t* erased_p,
                                                 uint32_t s_P,
                                                 const uint32_t* cand_err,
                                                 uint32_t e_cnt,
                                                 SupportState& sup,
                                                 bool& tables_dirty,
                                                 PinnedThreadPool* pool,
                                                 bool need_commit) noexcept {
    if (!tables_dirty && sup.valid && (!need_commit || sup.commit_tables_ready)) return true;
    tables_dirty = false;
    return prepare_support_tables(model, kt, ws, erased_d, s_D, erased_p, s_P,
                                  cand_err, e_cnt, sup, pool, nullptr, 0u,
                                  /*lam_par_only=*/!need_commit);
}

static CHEETAH_NOINLINE void backfill_mode1_projections(const ShardECModel& model,
                                                        const ShardECKernelTable& kt,
                                                        const ShardECWorkView& ws,
                                                        size_t s_phys,
                                                        size_t syn_stride,
                                                        size_t up_to_tidx,
                                                        bool need_proj,
                                                        bool& proj_active,
                                                        PinnedThreadPool* pool) noexcept {
    if (!need_proj) return;
    std::memset(ws.proj_cols, 0, static_cast<size_t>(model.R) * model.f.sym_bytes);
    proj_active = true;
    size_t bt_idx = 0u;
    for (size_t boff = 0u; bt_idx <= up_to_tidx;) {
        const size_t bslen = next_partition_slice(ws.part, s_phys, boff);
        if (is_dirty_bit(ws.dirty_tile_bits, bt_idx)) {
            project_syn_slice_accumulate(model, kt, ws.syn_buf, syn_stride,
                                         boff, boff, bslen, 1u, ws.proj_cols, pool);
        }
        boff += bslen;
        ++bt_idx;
    }
}

struct PlanCorrectPreparedCtx {
    ShardECWorkView ws{};
    CorrectMetaSpans meta{};
    void* const* original_data = nullptr;
    void* const* recovery_data = nullptr;
    void* const* recovered_original = nullptr;
    void* const* recovered_recovery = nullptr;
    CheetahErrorReport* out_report = nullptr;
    size_t buffer_bytes = 0u;
    size_t s_phys = 0u;
    uint32_t s_D = 0u;
    uint32_t s_P = 0u;
    uint32_t s = 0u;
    uint32_t e_max = 0u;
    bool correct_all = false;
    bool locate_only = false;
    bool collaborative_irs = false;
    bool done_early = false;
};

static CHEETAH_NOINLINE void query_codec_gran_and_corr_ok(const IErasureCodec* codec,
                                                          size_t& out_gran,
                                                          bool& out_corr_ok) noexcept {
    if (!codec) {
        out_gran = 1u;
        out_corr_ok = false;
        return;
    }
    out_gran = codec->shard_size_granularity();
    const ShardECWireDescriptor desc = codec->describe_shard_ec();
    out_corr_ok = desc.supports_correct && !desc.is_midrate_full &&
                  !desc.has_gl8_conj && desc.use_standard_cantor;
}

static CHEETAH_NOINLINE bool compute_ws_and_spec_pure(const ShardECWireDescriptor& desc,
                                                      size_t enc_ws,
                                                      size_t ver_ws,
                                                      size_t buffer_bytes,
                                                      uint32_t s,
                                                      bool locate_only,
                                                      size_t& out_req_ws,
                                                      bool& out_speculate) noexcept {
    ShardECWorkView size_view{};
    if (!build_shard_ec_layout_pure(desc, enc_ws, ver_ws, buffer_bytes, nullptr, 0u, size_view)) {
        return false;
    }
    out_req_ws = size_view.total_bytes;
    const uint32_t e_max = (desc.R - s) >> 1u;
    const bool is_direct_family =
        (desc.family == ShardECFamily::DirectGF8 || desc.family == ShardECFamily::DirectGF16);
    out_speculate =
        (s == 0u) && desc.supports_verify &&
        (e_max == 0u || !size_view.part.is_mode1 ||
         (!locate_only && (is_direct_family ||
                           (desc.family == ShardECFamily::Regime1GF8LCH && buffer_bytes >= size_t{16384u}) ||
                           buffer_bytes > size_view.part.exec_tile_bytes)));
    return true;
}

static CHEETAH_NOINLINE bool query_correct_ws_and_spec(const IErasureCodec* codec,
                                                       size_t buffer_bytes,
                                                       uint32_t s,
                                                       bool locate_only,
                                                       size_t& out_req_ws,
                                                       bool& out_speculate) noexcept {
    ShardECWireDescriptor desc{};
    size_t enc_ws = 0u, ver_ws = 0u;
    if (!query_desc_and_enc_ws_small(codec, buffer_bytes, desc, enc_ws, ver_ws)) return false;
    return compute_ws_and_spec_pure(desc, enc_ws, ver_ws, buffer_bytes, s, locate_only,
                                    out_req_ws, out_speculate);
}

static CHEETAH_NOINLINE CheetahResult run_correct_speculate_verify(
    const IErasureCodec* codec,
    size_t buffer_bytes,
    const void* const* orig_c,
    const void* const* par_c,
    CheetahErrorReport* out_report,
    void* workspace,
    size_t workspace_bytes,
    PinnedThreadPool* pool,
    uint32_t e_max,
    bool& out_done_early) {
    out_done_early = false;
    NonOwningWs ver_ws_view(static_cast<uint8_t*>(workspace), workspace_bytes);
    bool match = false;
    const CodecStatus vst = codec->verify_fused(
        orig_c, par_c, buffer_bytes, ver_ws_view.ws, match, pool, /*prevalidated=*/true);
    if (vst != CodecStatus::Ok) {
        return map_slice_hook_error(vst);
    }
    if (match) {
        write_report_success(out_report, nullptr, 0u, 0u);
        out_done_early = true;
        return CHEETAH_SUCCESS;
    }
    if (e_max == 0u) {
        write_report_failure(out_report, 0u);
        out_done_early = true;
        return CHEETAH_UNCORRECTABLE;
    }
    return CHEETAH_SUCCESS;
}

static CHEETAH_NOINLINE CheetahResult materialize_layout_and_ctx_pure(
    const ShardECWireDescriptor* d_in_ws,
    size_t enc_ws,
    size_t ver_ws,
    size_t buffer_bytes,
    uint8_t* ws_u8,
    size_t workspace_bytes,
    ShardECWireDescriptor*& out_desc_s,
    PlanCorrectPreparedCtx*& out_ctx) noexcept {
    out_desc_s = nullptr;
    out_ctx = nullptr;
    // Copy d_in_ws onto this pure non-virtual leaf's stack and keep ShardECWorkView on stack too,
    // so placement-new into state_blob can NEVER alias d_local or v_local ([P0-CH-1]) while keeping
    // the caller's virtual-dispatch frame tiny for the <= 12,288 B worker stack gate!
    const ShardECWireDescriptor d_local = *d_in_ws;
    ShardECWorkView v_local{};
    if (!build_shard_ec_layout_pure(d_local, enc_ws, ver_ws, buffer_bytes, ws_u8, workspace_bytes, v_local) ||
        v_local.model_storage == nullptr || v_local.state_blob == nullptr) {
        return CHEETAH_INTERNAL_ERROR;
    }
    uint8_t* state_blob = v_local.state_blob;
    auto* desc_s = new (static_cast<void*>(state_blob)) ShardECWireDescriptor(d_local);
    static_assert(sizeof(PlanCorrectPreparedCtx) <= size_t{2048u},
                  "PlanCorrectPreparedCtx fits in state_blob + 2048");
    auto* ctx = new (static_cast<void*>(state_blob + size_t{2048u})) PlanCorrectPreparedCtx{};
    ctx->ws = v_local;
    out_desc_s = desc_s;
    out_ctx = ctx;
    return CHEETAH_SUCCESS;
}

struct CorrectCallBox {
    const IErasureCodec* codec;
    void* const* shards;
    const uint8_t* erased;
    CheetahErrorReport* out_report;
    void* workspace;
    PinnedThreadPool* pool;
    size_t buffer_bytes;
    size_t workspace_bytes;
    uint32_t K;
    uint32_t R;
    uint32_t correct_flags;
    CheetahEngine resolved_engine;
    bool locate_only;
};

static CHEETAH_NOINLINE CheetahResult preflight_correct_before_ws_pure(
    const CorrectCallBox* cb,
    size_t gran,
    bool corr_ok,
    CorrectMetaSpans& meta,
    uint32_t& out_s_D,
    uint32_t& out_s_P) noexcept {
    const uint32_t K = cb->K;
    const uint32_t R = cb->R;
    const uint32_t N = K + R;
    const size_t buffer_bytes = cb->buffer_bytes;
    void* const* shards = cb->shards;
    const uint8_t* erased = cb->erased;
    const uint32_t correct_flags = cb->correct_flags;
    const bool locate_only = cb->locate_only;
    CheetahErrorReport* out_report = cb->out_report;
    void* workspace = cb->workspace;
    const size_t workspace_bytes = cb->workspace_bytes;
    static_assert(((sizeof(SupportState) + size_t{63u}) & ~size_t{63u}) +
                      ((sizeof(Nw3Candidate) + size_t{63u}) & ~size_t{63u}) <=
                      size_t{2048u},
                  "ShardECWorkView::state_blob must fit SupportState + Nw3Candidate");
    meta = CorrectMetaSpans{};
    out_s_D = 0u;
    out_s_P = 0u;

    // Step 2: Buffer size check (BEFORE R == 0; NEVER touches out_report!)
    if (!is_valid_buffer_size(buffer_bytes, gran)) {
        return CHEETAH_INVALID_SIZE;
    }
    // Step 3: Flags validation
    const uint32_t allowed_flags =
        locate_only
            ? 0u
            : (CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS | CHEETAH_FLAG_PREVALIDATED);
    if ((correct_flags & ~allowed_flags) != 0u) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (locate_only && out_report == nullptr) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    const bool correct_all = !locate_only && ((correct_flags & CHEETAH_CORRECT_ALL) != 0u);
    const bool prevalidated = !locate_only && ((correct_flags & CHEETAH_FLAG_PREVALIDATED) != 0u);

    // Step 4: Report validation (NEVER touches out_report on error!)
    if (out_report != nullptr) {
        if (!overlap::span_valid(out_report, sizeof(CheetahErrorReport))) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        meta.rep = overlap::make_span(out_report, sizeof(CheetahErrorReport));
        if (out_report->max_locations > 0u) {
            if (out_report->error_indices == nullptr) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            size_t idx_bytes = 0u;
            if (!checked_mul_sz(static_cast<size_t>(out_report->max_locations),
                                sizeof(uint32_t), idx_bytes) ||
                !overlap::span_valid(out_report->error_indices, idx_bytes)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            meta.idx = overlap::make_span(out_report->error_indices, idx_bytes);
            if (overlap::spans_overlap(meta.rep, meta.idx)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
    }

    if (!shards || !overlap::ptr_array_span(shards, N, meta.orig_arr)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (erased != nullptr) {
        if (!overlap::span_valid(erased, N)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        meta.rec_arr = overlap::make_span(erased, N);
    }
    if (overlap::spans_overlap(meta.rep, meta.orig_arr) ||
        overlap::spans_overlap(meta.rep, meta.rec_arr) ||
        overlap::spans_overlap(meta.idx, meta.orig_arr) ||
        overlap::spans_overlap(meta.idx, meta.rec_arr)) {
        return CHEETAH_INVALID_ARGUMENT;
    }

    // Step 5: R == 0 check (NeedMoreData if erased > 0, else Unsupported!)
    if (R == 0u) {
        uint32_t s_D0 = 0u;
        for (uint32_t j = 0u; j < K; ++j) {
            const bool is_er = (erased != nullptr && erased[j] != 0u);
            if (is_er) {
                ++s_D0;
            } else if (!shards[j] || !overlap::span_valid(shards[j], buffer_bytes)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        if (!workspace && workspace_bytes > 0u) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (workspace != nullptr && !is_aligned64(workspace)) {
            return CHEETAH_BAD_ALIGNMENT;
        }
        if (workspace != nullptr && !overlap::span_valid(workspace, workspace_bytes)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (workspace != nullptr && workspace_bytes > 0u) {
            meta.ws = overlap::make_span(workspace, workspace_bytes);
            if (overlap::spans_overlap(meta.ws, meta.rep) ||
                overlap::spans_overlap(meta.ws, meta.idx) ||
                overlap::spans_overlap(meta.ws, meta.orig_arr) ||
                overlap::spans_overlap(meta.ws, meta.rec_arr)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        if (!prevalidated) {
            for (uint32_t j = 0u; j < K; ++j) {
                const bool is_er = (erased != nullptr && erased[j] != 0u);
                if (!is_er) {
                    const overlap::ByteSpan s_j = overlap::make_span(shards[j], buffer_bytes);
                    if (overlap::spans_overlap(s_j, meta.ws) ||
                        overlap::spans_overlap(s_j, meta.rep) ||
                        overlap::spans_overlap(s_j, meta.idx)) {
                        return CHEETAH_INVALID_ARGUMENT;
                    }
                }
            }
        }
        if (s_D0 > 0u) {
            write_report_failure(out_report, s_D0);
            return CHEETAH_NEED_MORE_DATA;
        }
        return CHEETAH_UNSUPPORTED;
    }
    if (!corr_ok) {
        return CHEETAH_UNSUPPORTED;
    }

    // Step 6: Surviving shard validation & erasure count BEFORE s > R check!
    uint32_t s_D = 0u;
    uint32_t s_P = 0u;
    for (uint32_t j = 0u; j < K; ++j) {
        const bool is_er = (erased != nullptr && erased[j] != 0u);
        if (is_er) {
            ++s_D;
        } else if (!shards[j] || !overlap::span_valid(shards[j], buffer_bytes)) {
            return CHEETAH_INVALID_ARGUMENT;
        } else if (!prevalidated) {
            const overlap::ByteSpan s_j = overlap::make_span(shards[j], buffer_bytes);
            if (overlap::spans_overlap(s_j, meta.rep) || overlap::spans_overlap(s_j, meta.idx)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        const uint32_t idx = K + r;
        const bool is_er = (erased != nullptr && erased[idx] != 0u);
        if (is_er) {
            ++s_P;
        } else if (!shards[idx] || !overlap::span_valid(shards[idx], buffer_bytes)) {
            return CHEETAH_INVALID_ARGUMENT;
        } else if (!prevalidated) {
            const overlap::ByteSpan s_r = overlap::make_span(shards[idx], buffer_bytes);
            if (overlap::spans_overlap(s_r, meta.rep) || overlap::spans_overlap(s_r, meta.idx)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
    }
    const uint32_t s = s_D + s_P;
    if (s > R) {
        if (out_report != nullptr && workspace != nullptr && workspace_bytes > 0u &&
            overlap::span_valid(workspace, workspace_bytes)) {
            const overlap::ByteSpan ws_tmp = overlap::make_span(workspace, workspace_bytes);
            if (overlap::spans_overlap(meta.rep, ws_tmp) ||
                overlap::spans_overlap(meta.idx, ws_tmp)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        write_report_failure(out_report, s);
        return CHEETAH_NEED_MORE_DATA;
    }

    if (!locate_only) {
        if (s_D > 0u) {
            for (uint32_t j = 0u; j < K; ++j) {
                if (erased != nullptr && erased[j] != 0u) {
                    if (!shards[j] || !overlap::span_valid(shards[j], buffer_bytes)) {
                        return CHEETAH_INVALID_ARGUMENT;
                    }
                    if (!prevalidated) {
                        const overlap::ByteSpan d_j = overlap::make_span(shards[j], buffer_bytes);
                        if (overlap::spans_overlap(d_j, meta.rep) ||
                            overlap::spans_overlap(d_j, meta.idx)) {
                            return CHEETAH_INVALID_ARGUMENT;
                        }
                    }
                }
            }
        }
        if (correct_all && s_P > 0u) {
            for (uint32_t r = 0u; r < R; ++r) {
                const uint32_t idx = K + r;
                if (erased != nullptr && erased[idx] != 0u) {
                    if (!shards[idx] || !overlap::span_valid(shards[idx], buffer_bytes)) {
                        return CHEETAH_INVALID_ARGUMENT;
                    }
                    if (!prevalidated) {
                        const overlap::ByteSpan d_r = overlap::make_span(shards[idx], buffer_bytes);
                        if (overlap::spans_overlap(d_r, meta.rep) ||
                            overlap::spans_overlap(d_r, meta.idx)) {
                            return CHEETAH_INVALID_ARGUMENT;
                        }
                    }
                }
            }
        }
    }

    out_s_D = s_D;
    out_s_P = s_P;
    return CHEETAH_SUCCESS;
}

static CHEETAH_NOINLINE CheetahResult validate_correct_ws_nonoverlap(
    uint32_t K,
    uint32_t R,
    size_t buffer_bytes,
    void* const* shards,
    const uint8_t* erased,
    bool locate_only,
    uint32_t correct_flags,
    size_t req_ws,
    void* workspace,
    size_t workspace_bytes,
    CorrectMetaSpans& meta) noexcept {
    if (!workspace) return CHEETAH_INVALID_ARGUMENT;
    if (!is_aligned64(workspace)) return CHEETAH_BAD_ALIGNMENT;
    if (!overlap::span_valid(workspace, workspace_bytes)) return CHEETAH_INVALID_ARGUMENT;
    if (workspace_bytes < req_ws) return CHEETAH_WORKSPACE_TOO_SMALL;
    const bool correct_all = !locate_only && ((correct_flags & CHEETAH_CORRECT_ALL) != 0u);
    const bool prevalidated = !locate_only && ((correct_flags & CHEETAH_FLAG_PREVALIDATED) != 0u);
    meta.ws = overlap::make_span(workspace, workspace_bytes);
    if (prevalidated) {
        return CHEETAH_SUCCESS;
    }
    if (overlap::spans_overlap(meta.ws, meta.rep) ||
        overlap::spans_overlap(meta.ws, meta.idx) ||
        overlap::spans_overlap(meta.ws, meta.orig_arr) ||
        overlap::spans_overlap(meta.ws, meta.rec_arr)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    for (uint32_t j = 0u; j < K; ++j) {
        const bool is_er = (erased != nullptr && erased[j] != 0u);
        if (!is_er || !locate_only) {
            if (overlap::spans_overlap(meta.ws, overlap::make_span(shards[j], buffer_bytes))) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        const uint32_t idx = K + r;
        const bool is_er = (erased != nullptr && erased[idx] != 0u);
        if (!is_er || (!locate_only && correct_all)) {
            if (overlap::spans_overlap(meta.ws, overlap::make_span(shards[idx], buffer_bytes))) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
    }
    return CHEETAH_SUCCESS;
}

static CHEETAH_NOINLINE CheetahResult execute_plan_correct_mode2(
    const IErasureCodec* codec,
    const ShardECKernelTable& kt,
    PinnedThreadPool* pool,
    PlanCorrectPreparedCtx& ctx) {
    ShardECWorkView& ws = ctx.ws;
    const ShardECModel& model = *ws.model_storage;
    const uint32_t K = model.K;
    const uint32_t R = model.R;
    const size_t buffer_bytes = ctx.buffer_bytes;
    void* const* original_data = ctx.original_data;
    void* const* recovery_data = ctx.recovery_data;
    void* const* recovered_original = ctx.recovered_original;
    void* const* recovered_recovery = ctx.recovered_recovery;
    CheetahErrorReport* out_report = ctx.out_report;
    const ShardECWireDescriptor& desc = model.desc;
    const TilePartition& part = ws.part;
    const CorrectMetaSpans& meta = ctx.meta;
    const size_t s_phys = ctx.s_phys;
    const uint32_t s_D = ctx.s_D;
    const uint32_t s_P = ctx.s_P;
    const uint32_t s = ctx.s;
    const uint32_t e_max = ctx.e_max;
    const bool correct_all = ctx.correct_all;
    const bool locate_only = ctx.locate_only;
    uint32_t* erased_d = ws.support_slot0;
    uint32_t* erased_p = ws.support_slot0 + s_D;
    const void* const* orig_c = static_cast<const void* const*>(original_data);
    const void* const* par_c = static_cast<const void* const*>(recovery_data);
    static constexpr size_t kM2Nw3Off = (sizeof(SupportState) + size_t{63u}) & ~size_t{63u};
    static constexpr size_t kM2A06Off = (kM2Nw3Off + sizeof(Nw3Candidate) + size_t{63u}) & ~size_t{63u};
    static constexpr size_t kM2Q1Off  = (kM2A06Off + sizeof(Algo06Candidate) + size_t{63u}) & ~size_t{63u};
    static_assert(kM2Q1Off + sizeof(Q1CauchyCandidate) <= size_t{2048u},
                  "Mode-2 state_blob fits SupportState + Nw3Candidate + Algo06Candidate + Q1CauchyCandidate");
    SupportState& sup = *::new (static_cast<void*>(ws.state_blob)) SupportState{};
    Nw3Candidate& nw3_cand = *::new (static_cast<void*>(ws.state_blob + kM2Nw3Off)) Nw3Candidate{};
    Q1CauchyCandidate& q1_cand = *::new (static_cast<void*>(ws.state_blob + kM2Q1Off)) Q1CauchyCandidate{};
    {
        const size_t syn_stride = part.b_tile;
        bool any_dirty = false;

        // --- Mode 2 Native Bounded RAID-5 (R == 1) ---
        if (R == 1u) {
            size_t t_idx = 0u;
            for (size_t off = 0u; off < s_phys;) {
                const size_t slen = next_partition_slice(part, s_phys, off);
                CodecStatus st = CodecStatus::Ok;
                const bool nz = compute_syn_slice(codec, model, kt, ws, orig_c, par_c,
                                                  syn_stride, 0u, off, slen, buffer_bytes, pool, st);
                if (st != CodecStatus::Ok) return map_slice_hook_error(st);
                if (nz) {
                    if (s == 0u) {
                        write_report_failure(out_report, s);
                        return CHEETAH_UNCORRECTABLE;
                    }
                    set_dirty_bit(ws.dirty_tile_bits, t_idx);
                    any_dirty = true;
                }
                off += slen;
                ++t_idx;
            }
            if (locate_only || (s_D == 0u && !correct_all)) {
                write_report_success(out_report, nullptr, 0u, s);
                return CHEETAH_SUCCESS;
            }
            if (!any_dirty) {
                zero_erased_slice(recovered_original, recovered_recovery,
                                  erased_d, s_D, erased_p, s_P, correct_all, false, 0u, buffer_bytes, buffer_bytes);
                write_report_success(out_report, nullptr, 0u, s);
                return CHEETAH_SUCCESS;
            }
            // Pass 2: 100% infallible `noexcept` direct XOR replay (zero fallible hook calls — !)
            t_idx = 0u;
            for (size_t off = 0u; off < s_phys;) {
                const size_t slen = next_partition_slice(part, s_phys, off);
                if (!is_dirty_bit(ws.dirty_tile_bits, t_idx)) {
                    zero_erased_slice(recovered_original, recovered_recovery,
                                      erased_d, s_D, erased_p, s_P, correct_all, false, off, slen, buffer_bytes);
                } else {
                    void* dst_base = (s_D > 0u) ? recovered_original[erased_d[0]]
                                                : recovered_recovery[erased_p[0]];
                    if (off + slen <= buffer_bytes) [[likely]] {
                        infallible_direct_syn_row(model, kt, orig_c, par_c, 0u, off, slen, buffer_bytes,
                                                  static_cast<uint8_t*>(dst_base) + off, pool);
                    } else {
                        infallible_direct_syn_row(model, kt, orig_c, par_c, 0u, off, slen, buffer_bytes,
                                                  ws.syn_buf, pool);
                        commit_raw_syn_to_wire(desc, dst_base, ws.syn_buf, off, slen, buffer_bytes,
                                               /*is_xor=*/false, kt, pool);
                    }
                }
                off += slen;
                ++t_idx;
            }
            write_report_success(out_report, nullptr, 0u, s);
            return CHEETAH_SUCCESS;
        }

        // --- Mode 2 Native Bounded O(1) RAID-6 (DirectGF8 R == 2) & DirectGF16 R == 2 when s == 0 ---
        if (model.is_direct && R == 2u && s == 0u && (desc.is_raid6 || model.f.bits == 16u)) {
            bool has_cand = false;
            uint32_t cand_slot = 0u;
            uint32_t coef_r1 = 0u;

            size_t t_idx = 0u;
            for (size_t off = 0u; off < s_phys;) {
                const size_t slen = next_partition_slice(part, s_phys, off);
                CodecStatus st = CodecStatus::Ok;
                const bool nz = compute_syn_slice(codec, model, kt, ws, orig_c, par_c,
                                                  syn_stride, 0u, off, slen, buffer_bytes, pool, st);
                if (st != CodecStatus::Ok) return map_slice_hook_error(st);
                if (nz) {
                    set_dirty_bit(ws.dirty_tile_bits, t_idx);
                    any_dirty = true;
                    const uint8_t* syn0 = ws.syn_buf;
                    const uint8_t* syn1 = ws.syn_buf + syn_stride;
                    if (!has_cand) {
                        const size_t e0 = dispatch_first_nonzero_lane(model, kt, syn0, slen);
                        const size_t e1 = dispatch_first_nonzero_lane(model, kt, syn1, slen);
                        if (e0 != kNoBadLane && e1 == kNoBadLane) {
                            has_cand = true;
                            cand_slot = K;
                        } else if (e0 == kNoBadLane && e1 != kNoBadLane) {
                            has_cand = true;
                            cand_slot = K + 1u;
                        } else {
                            const uint32_t v0 = extract_wire_lane(desc, syn0, slen, e0);
                            const uint32_t v1 = extract_wire_lane(desc, syn1, slen, e0);
                            if (v1 == 0u) {
                                write_report_failure(out_report, s);
                                return CHEETAH_UNCORRECTABLE;
                            }
                            if (desc.is_raid6) {
                                const uint8_t ratio = gf256_mul(static_cast<uint8_t>(v1),
                                                                gf256_inv(static_cast<uint8_t>(v0)));
                                const uint32_t j_star = kGF8Tbl.log_g3[ratio];
                                if (j_star >= K) {
                                    write_report_failure(out_report, s);
                                    return CHEETAH_UNCORRECTABLE;
                                }
                                has_cand = true;
                                cand_slot = j_star;
                                coef_r1 = desc.raid6_q_coefs_8 ? desc.raid6_q_coefs_8[j_star]
                                                               : kGF8Tbl.exp_g3[j_star];
                            } else {
                                const uint32_t rho = model.f.div(v1, v0);
                                const uint32_t t_val = 1u ^ model.f.mul(model.f.div(K, K + 1u), rho);
                                if (t_val == 0u) {
                                    write_report_failure(out_report, s);
                                    return CHEETAH_UNCORRECTABLE;
                                }
                                const uint32_t j_star = (K + 1u) ^ model.f.div(K ^ (K + 1u), t_val);
                                if (j_star >= K) {
                                    write_report_failure(out_report, s);
                                    return CHEETAH_UNCORRECTABLE;
                                }
                                has_cand = true;
                                cand_slot = j_star;
                                coef_r1 = model.g_entry(1u, j_star);
                            }
                        }
                    }
                    bool tile_ok = false;
                    if (cand_slot == K) {
                        tile_ok = (kt.or_reduce(syn1, slen) == 0u);
                    } else if (cand_slot == K + 1u) {
                        tile_ok = (kt.or_reduce(syn0, slen) == 0u);
                    } else {
                        tile_ok = verify_scaled_pair(model, kt, syn0, syn1, slen, coef_r1);
                    }
                    if (!tile_ok) {
                        write_report_failure(out_report, s);
                        return CHEETAH_UNCORRECTABLE;
                    }
                }
                off += slen;
                ++t_idx;
            }
            if (!has_cand) {
                write_report_success(out_report, nullptr, 0u, s);
                return CHEETAH_SUCCESS;
            }
            if (locate_only || (!correct_all && cand_slot >= K)) {
                write_report_success(out_report, &cand_slot, 1u, s);
                return CHEETAH_SUCCESS;
            }
            {
                const uint32_t ud_one = cand_slot;
                const uint32_t up_one = (cand_slot >= K) ? (cand_slot - K) : 0u;
                bool borrowed_unused = false;
                if (!validate_writable_commit_disjoint(
                        K, R, buffer_bytes, original_data, recovery_data,
                        recovered_original, recovered_recovery, correct_all,
                        (cand_slot < K) ? &ud_one : nullptr, (cand_slot < K) ? 1u : 0u,
                        (cand_slot >= K) ? &up_one : nullptr, (cand_slot >= K) ? 1u : 0u,
                        meta, nullptr, 0u, borrowed_unused)) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
            // Pass 2: 100% infallible `noexcept` direct single-row replay
            t_idx = 0u;
            for (size_t off = 0u; off < s_phys;) {
                const size_t slen = next_partition_slice(part, s_phys, off);
                if (is_dirty_bit(ws.dirty_tile_bits, t_idx)) {
                    const uint32_t row_need = (cand_slot == K + 1u) ? 1u : 0u;
                    infallible_direct_syn_row(model, kt, orig_c, par_c, row_need, off, slen, buffer_bytes,
                                              ws.syn_buf, pool);
                    void* dst_base = (cand_slot == K) ? recovery_data[0]
                                                      : ((cand_slot == K + 1u) ? recovery_data[1]
                                                                               : original_data[cand_slot]);
                    commit_raw_syn_to_wire(desc, dst_base, ws.syn_buf, off, slen, buffer_bytes,
                                           /*is_xor=*/true, kt, pool);
                }
                off += slen;
                ++t_idx;
            }
            write_report_success(out_report, &cand_slot, 1u, s);
            return CHEETAH_SUCCESS;
        }

        // --- Mode 2 General Unified 2-Phase Bounded-Tiled Driver ---
        uint32_t* cand_err = ws.support_slot1;
        uint32_t  e_cnt = 0u;
        bool      support_initialized = false;  // Explicit flag: NEVER re-project erasure-only!
        bool      tables_dirty = true;
        bool algo06_active = (s == 0u && R >= 3u && !(model.is_direct && desc.is_raid6));
        Algo06Candidate& algo06_cand =
            *::new (static_cast<void*>(ws.state_blob + kM2A06Off)) Algo06Candidate{};
        const uint32_t e_bdd = (R > s) ? ((R - s) >> 1u) : 0u;
        bool nw3_active = nw3_eligible(model, s_D, s_P, e_bdd);
        bool q1_active = q1_cauchy_eligible(model, s_D, s_P, e_bdd);

        // Pass 1: Certify EVERY tile privately in bounded R * B_tile scratch & union global support!
        size_t t_idx = 0u;
        size_t last_live_tile = std::numeric_limits<size_t>::max();
        size_t last_live_off = 0u;
        size_t last_live_slen = 0u;
        for (size_t off = 0u; off < s_phys;) {
            const size_t slen = next_partition_slice(part, s_phys, off);
            CodecStatus st = CodecStatus::Ok;
            const bool nz = compute_syn_slice(codec, model, kt, ws, orig_c, par_c,
                                              syn_stride, 0u, off, slen, buffer_bytes, pool, st);
            if (st != CodecStatus::Ok) return map_slice_hook_error(st);
            last_live_tile = t_idx;
            last_live_off = off;
            last_live_slen = slen;
            if (!nz) {
                off += slen;
                ++t_idx;
                continue;
            }
            set_dirty_bit(ws.dirty_tile_bits, t_idx);
            any_dirty = true;

            if (algo06_active) {
                if (!algo06_cand.valid) {
                    if (identify_algo06_candidate(model, kt, ws.syn_buf, syn_stride, 0u, slen,
                                                  algo06_cand) &&
                        verify_algo06_tile(model, kt, algo06_cand, ws.syn_buf, syn_stride, 0u,
                                           slen, pool)) {
                        off += slen;
                        ++t_idx;
                        continue;
                    }
                    // Tile 0 rejected e=1 (e.g. e >= 2 or non-Cauchy): fall straight through
                    // to NW-3 (e = 2..4) or general Mode-2 solver on this SAME live syndrome tile!
                    algo06_cand = Algo06Candidate{};
                    algo06_active = false;
                } else {
                    if (verify_algo06_tile(model, kt, algo06_cand, ws.syn_buf, syn_stride, 0u,
                                           slen, pool)) {
                        off += slen;
                        ++t_idx;
                        continue;
                    }
                    // Later dirty tile disagreed with prior single-error support `{algo06_cand.slot}`
                    // (Mode-2 split-tile error or e >= 2): all earlier dirty tiles ALREADY verified
                    // with zero residual under `{algo06_cand.slot}`, so seed `cand_err = {slot}`
                    // and fall through to general Mode-2 solver to union this tile's support!
                    cand_err[0] = algo06_cand.slot;
                    e_cnt = 1u;
                    support_initialized = true;
                    tables_dirty = true;
                    algo06_cand = Algo06Candidate{};
                    algo06_active = false;
                    nw3_active = false;
                    q1_active = false;
                }
            }

            if (nw3_active) {
                if (!nw3_cand.valid) {
                    if (identify_nw3_candidate(model, kt, ws.syn_buf, syn_stride, 0u, slen,
                                               erased_d, s_D, erased_p, s_P, e_bdd, nw3_cand) &&
                        verify_nw3_tile(model, kt, ws, nw3_cand, ws.syn_buf, syn_stride, 0u, slen,
                                        erased_p, s_P, e_bdd, pool)) {
                        q1_active = false;
                        off += slen;
                        ++t_idx;
                        continue;
                    }
                    nw3_cand = Nw3Candidate{};
                    nw3_active = false;
                } else {
                    if (verify_nw3_tile(model, kt, ws, nw3_cand, ws.syn_buf, syn_stride, 0u, slen,
                                        erased_p, s_P, e_bdd, pool)) {
                        off += slen;
                        ++t_idx;
                        continue;
                    }
                    // Earlier dirty tiles ALREADY verified identically zero under `nw3_cand`;
                    // seed `cand_err` with that certified support and hand off to general Mode-2!
                    finalize_nw3_support(model, ws, nw3_cand, erased_p, s_P, cand_err, e_cnt, sup);
                    support_initialized = true;
                    tables_dirty = true;
                    nw3_cand = Nw3Candidate{};
                    nw3_active = false;
                    q1_active = false;
                }
            }

            if (q1_active) {
                if (!q1_cand.valid) {
                    if (identify_q1_cauchy_candidate(model, kt, ws, ws.syn_buf, syn_stride, 0u, slen,
                                                     erased_d, s_D, erased_p, s_P, e_bdd, q1_cand) &&
                        verify_q1_cauchy_tile(model, kt, ws, q1_cand, ws.syn_buf, syn_stride, 0u, slen,
                                              s_D, erased_p, s_P, e_bdd, /*is_discovery_tile=*/true)) {
                        off += slen;
                        ++t_idx;
                        continue;
                    }
                    q1_cand = Q1CauchyCandidate{};
                    q1_active = false;
                } else {
                    if (verify_q1_cauchy_tile(model, kt, ws, q1_cand, ws.syn_buf, syn_stride, 0u, slen,
                                              s_D, erased_p, s_P, e_bdd, /*is_discovery_tile=*/false)) {
                        off += slen;
                        ++t_idx;
                        continue;
                    }
                    // Earlier dirty tiles ALREADY certified nonzero support + zero residuals under `q1_cand`;
                    // seed `cand_err` with that certified support and hand off to general Mode-2!
                    finalize_q1_cauchy_support(model, ws, q1_cand, erased_p, s_P, cand_err, e_cnt, sup);
                    support_initialized = true;
                    tables_dirty = true;
                    q1_cand = Q1CauchyCandidate{};
                    q1_active = false;
                }
            }

            bool tile_projected = false;

            if (!support_initialized) {
                support_initialized = true;
                // Gate projection & solver on `e_max > 0u`
                if (e_max > 0u && !(model.is_direct && desc.is_raid6)) {
                    tile_projected = true;
                    if (ctx.collaborative_irs) {
                        const uint32_t prev_e = e_cnt;
                        if (!solve_collaborative_irs_columns(model, kt, ws, ws.syn_buf, syn_stride,
                                                             0u, slen, erased_d, s_D, erased_p, s_P,
                                                             cand_err, e_cnt, e_max, pool)) {
                            write_report_failure(out_report, s);
                            return CHEETAH_UNCORRECTABLE;
                        }
                        if (e_cnt != prev_e) tables_dirty = true;
                    } else {
                        std::memset(ws.proj_cols, 0, static_cast<size_t>(R) * model.f.sym_bytes);
                        project_syn_slice_accumulate(model, kt, ws.syn_buf, syn_stride, 0u, off, slen,
                                                     1u, ws.proj_cols, pool);
                        bool v_par_ready = false;
                        bool grew = false;
                        if (!solve_and_union_column(model, kt, ws, ws.proj_cols, erased_d, s_D, erased_p, s_P,
                                                    cand_err, e_cnt, e_max, grew, pool, &v_par_ready)) {
                            write_report_failure(out_report, s);
                            return CHEETAH_UNCORRECTABLE;
                        }
                        if (grew) tables_dirty = true;
                    }
                }
            }

            // Verify-Only on this tile with per-tile verified prefix retention + live lam_par residual discovery!
            bool tile_verified = false;
            size_t tile_cert_off = 0u;
            const size_t lanes_per_pkt = part.pkt_bytes / model.f.sym_bytes;
            const uint32_t max_retries = e_max + ws.p0 + 3u;
            for (uint32_t retry = 0u; retry < max_retries; ++retry) {
                if (!ensure_correct_support_tables(model, kt, ws, erased_d, s_D, erased_p, s_P, cand_err, e_cnt, sup, tables_dirty, pool, /*need_commit=*/false)) {
                    write_report_failure(out_report, s);
                    return CHEETAH_UNCORRECTABLE;
                }
                const size_t scan_off = tile_cert_off;
                const size_t scan_len = slen - scan_off;
                bool slab1_unused = false;
                const size_t bad_lane = verify_only_tile_dispatch(
                    codec, model, kt, ws, sup, ws.syn_buf, syn_stride, scan_off, scan_len, pool, slab1_unused);
                if (bad_lane == kNoBadLane) {
                    tile_verified = true;
                    break;
                }
                tile_cert_off = scan_off + (bad_lane / lanes_per_pkt) * part.pkt_bytes;
                if (e_cnt >= e_max || (model.is_direct && desc.is_raid6)) {
                    write_report_failure(out_report, s);
                    return CHEETAH_UNCORRECTABLE;
                }
                if (ctx.collaborative_irs) {
                    bool collab_grew = false;
                    tables_dirty = true;
                    if (!solve_collaborative_irs_columns(model, kt, ws, ws.syn_buf, syn_stride,
                                                         scan_off, scan_len, erased_d, s_D,
                                                         erased_p, s_P, cand_err, e_cnt, e_max,
                                                         pool, /*deflate_known_cand=*/true,
                                                         /*hint_lane=*/bad_lane, &collab_grew) ||
                        !collab_grew) {
                        write_report_failure(out_report, s);
                        return CHEETAH_UNCORRECTABLE;
                    }
                    continue;
                }
                const bool can_live_lam =
                    (sup.valid && sup.use_path_bc && !model.is_direct && model.desc.is_highrate);
                if (!tile_projected) {
                    tile_projected = true;
                    bool v_par_ready = false;
                    std::memset(ws.proj_cols, 0, static_cast<size_t>(R) * model.f.sym_bytes);
                    project_syn_slice_accumulate(model, kt, ws.syn_buf, syn_stride, 0u, off, slen,
                                                 1u, ws.proj_cols, pool);
                    bool grew = false;
                    uint32_t new_cnt = 0u;
                    if (!solve_and_union_column(model, kt, ws, ws.proj_cols, erased_d, s_D, erased_p, s_P,
                                                cand_err, e_cnt, e_max, grew, pool, &v_par_ready,
                                                nullptr, nullptr,
                                                can_live_lam ? ws.support_tables : nullptr,
                                                /*deflate_known_cand=*/!can_live_lam,
                                                can_live_lam ? ws.support_slot3 : nullptr,
                                                can_live_lam ? &new_cnt : nullptr)) {
                        write_report_failure(out_report, s);
                        return CHEETAH_UNCORRECTABLE;
                    }
                    if (grew) {
                        if (can_live_lam && new_cnt > 0u &&
                            (new_cnt <= 64u || static_cast<uint64_t>(R) * new_cnt <= uint64_t{262144u}) &&
                            extend_hr_path_b_lam_par(model, ws, erased_d, s_D, erased_p, s_P,
                                                     cand_err, e_cnt, ws.support_slot3, new_cnt, sup, pool)) {
                            tables_dirty = false;
                        } else {
                            tables_dirty = true;
                        }
                        continue;
                    }
                }
                // Deterministic single-lane column solve directly against preserved `ws.syn_buf`!
                uint8_t* det_col = ws.proj_cols;
                extract_syn_column_lane(model, ws.syn_buf, syn_stride, scan_off, scan_len, bad_lane, det_col);
                bool grew = false;
                uint32_t new_cnt = 0u;
                if (!solve_and_union_column(model, kt, ws, det_col, erased_d, s_D, erased_p, s_P,
                                            cand_err, e_cnt, e_max, grew, pool, nullptr,
                                            nullptr, nullptr,
                                            can_live_lam ? ws.support_tables : nullptr,
                                            /*deflate_known_cand=*/!can_live_lam,
                                            can_live_lam ? ws.support_slot3 : nullptr,
                                            can_live_lam ? &new_cnt : nullptr) || !grew) {
                    write_report_failure(out_report, s);
                    return CHEETAH_UNCORRECTABLE;
                }
                if (can_live_lam && new_cnt > 0u &&
                    (new_cnt <= 64u || static_cast<uint64_t>(R) * new_cnt <= uint64_t{262144u}) &&
                    extend_hr_path_b_lam_par(model, ws, erased_d, s_D, erased_p, s_P,
                                             cand_err, e_cnt, ws.support_slot3, new_cnt, sup, pool)) {
                    tables_dirty = false;
                } else {
                    tables_dirty = true;
                }
            }
            if (!tile_verified) {
                write_report_failure(out_report, s);
                return CHEETAH_UNCORRECTABLE;
            }

            off += slen;
            ++t_idx;
        }

        // ALGO-06 Mode-2 Pass-2 Commit: EVERY dirty tile was deterministically verified against
        // `{algo06_cand.slot}` across all R rows & lanes!
        if (algo06_active && algo06_cand.valid) {
            if (locate_only || (!correct_all && algo06_cand.is_parity)) {
                write_report_success(out_report, &algo06_cand.slot, 1u, s);
                return CHEETAH_SUCCESS;
            }
            {
                const uint32_t ud_one = algo06_cand.slot;
                const uint32_t up_one = algo06_cand.is_parity ? (algo06_cand.slot - K) : 0u;
                bool borrowed_unused = false;
                if (!validate_writable_commit_disjoint(
                        K, R, buffer_bytes, original_data, recovery_data,
                        recovered_original, recovered_recovery, correct_all,
                        algo06_cand.is_parity ? nullptr : &ud_one,
                        algo06_cand.is_parity ? 0u : 1u,
                        algo06_cand.is_parity ? &up_one : nullptr,
                        algo06_cand.is_parity ? 1u : 0u,
                        meta, nullptr, 0u, borrowed_unused)) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
            const bool reuse_last_live =
                (last_live_tile != std::numeric_limits<size_t>::max() &&
                 is_dirty_bit(ws.dirty_tile_bits, last_live_tile));
            const bool use_single_row_replay = (model.is_direct || model.K <= 64u);
            if (!use_single_row_replay) {
                size_t pf_idx = 0u;
                for (size_t off = 0u; off < s_phys;) {
                    const size_t slen = next_partition_slice(part, s_phys, off);
                    if (is_dirty_bit(ws.dirty_tile_bits, pf_idx) &&
                        !(reuse_last_live && pf_idx == last_live_tile)) {
                        if (!preflight_syn_slice(codec, model, ws, orig_c, syn_stride,
                                                 off, slen, buffer_bytes, pool)) {
                            return CHEETAH_INTERNAL_ERROR;
                        }
                    }
                    off += slen;
                    ++pf_idx;
                }
            }
            // --- COMMIT BOUNDARY: 100% noexcept infallible ALGO-06 Pass-2 commit ---
            const uint32_t row_need = algo06_cand.is_parity ? (algo06_cand.slot - K) : 0u;
            if (reuse_last_live) {
                const uint8_t* live_row = ws.syn_buf + static_cast<size_t>(row_need) * syn_stride;
                commit_algo06_slice(model, kt, algo06_cand, live_row, last_live_off, last_live_slen,
                                    buffer_bytes, original_data, recovery_data, pool);
            }
            sup = SupportState{};
            sup.use_path_bc = true;
            t_idx = 0u;
            for (size_t off = 0u; off < s_phys;) {
                const size_t slen = next_partition_slice(part, s_phys, off);
                if (is_dirty_bit(ws.dirty_tile_bits, t_idx) &&
                    !(reuse_last_live && t_idx == last_live_tile)) {
                    if (use_single_row_replay) {
                        infallible_direct_syn_row(model, kt, orig_c, par_c, row_need, off, slen,
                                                  buffer_bytes, ws.syn_buf, pool);
                        commit_algo06_slice(model, kt, algo06_cand, ws.syn_buf, off, slen,
                                            buffer_bytes, original_data, recovery_data, pool);
                    } else {
                        replay_syn_slice_noexcept(codec, model, kt, ws, sup, orig_c, par_c,
                                                  syn_stride, off, slen, buffer_bytes, true, pool);
                        const uint8_t* syn_r = ws.syn_buf + static_cast<size_t>(row_need) * syn_stride;
                        commit_algo06_slice(model, kt, algo06_cand, syn_r, off, slen,
                                            buffer_bytes, original_data, recovery_data, pool);
                    }
                }
                off += slen;
                ++t_idx;
            }
            write_report_success(out_report, &algo06_cand.slot, 1u, s);
            return CHEETAH_SUCCESS;
        }

        if (nw3_active && nw3_cand.valid) {
            finalize_nw3_support(model, ws, nw3_cand, erased_p, s_P, cand_err, e_cnt, sup);
            tables_dirty = false;
        } else if (q1_active && q1_cand.valid) {
            finalize_q1_cauchy_support(model, ws, q1_cand, erased_p, s_P, cand_err, e_cnt, sup);
            tables_dirty = false;
        }

        if (any_dirty && ctx.collaborative_irs && e_cnt > ((R - s) >> 1u)) {
            GlobalCollabRankCtx gctx{};
            if (!init_global_collab_rank_ctx(gctx, model, kt, ws, erased_d, s_D, erased_p, s_P,
                                             e_cnt, pool)) {
                write_report_failure(out_report, s);
                return CHEETAH_UNCORRECTABLE;
            }
            auto collab_done = [](const GlobalCollabRankCtx& c) noexcept -> bool {
                return c.use_echelon ? (c.rank >= c.L) : (c.m_col >= c.target_m);
            };
            auto collab_can_try_finalize = [](const GlobalCollabRankCtx& c) noexcept -> bool {
                if (c.use_echelon) return c.rank == c.L;
                return c.m_col > 0u &&
                       static_cast<uint64_t>(c.m_col) * static_cast<uint64_t>(c.R_u - c.L) >=
                           static_cast<uint64_t>(c.L);
            };
            size_t m2_dirty_tiles = 0u;
            for (size_t ti = 0u; ti < part.num_exec_tiles; ++ti) {
                if (is_dirty_bit(ws.dirty_tile_bits, ti)) ++m2_dirty_tiles;
            }
            const uint32_t pass1_quota =
                (!gctx.use_echelon && m2_dirty_tiles > 1u)
                    ? std::max<uint32_t>(
                          2u, static_cast<uint32_t>((gctx.target_m + m2_dirty_tiles - 1u) / m2_dirty_tiles))
                    : gctx.target_m;
            // R5-P1-01 Stage 1 (fast): projections + <= 64 strided probes per dirty tile (`allow_exhaustive=false`).
            bool certified = false;
            for (uint32_t cpass = 0u; cpass < 2u && !certified && !collab_done(gctx); ++cpass) {
                if (cpass == 1u && (gctx.use_echelon || m2_dirty_tiles <= 1u)) break;
                const uint32_t quota = (cpass == 0u) ? pass1_quota : gctx.target_m;
                const size_t cur_live_tile =
                    (last_live_tile != std::numeric_limits<size_t>::max() &&
                     is_dirty_bit(ws.dirty_tile_bits, last_live_tile))
                        ? last_live_tile
                        : std::numeric_limits<size_t>::max();
                if (cur_live_tile != std::numeric_limits<size_t>::max()) {
                    ingest_global_collab_tile(gctx, model, kt, ws, ws.syn_buf, syn_stride, 0u,
                                              last_live_slen, erased_p, s_P, pool, quota,
                                              cur_live_tile, /*skip_proj=*/(cpass > 0u),
                                              /*allow_exhaustive=*/false);
                }
                size_t ct_idx = 0u;
                for (size_t off = 0u; off < s_phys && !collab_done(gctx);) {
                    const size_t slen = next_partition_slice(part, s_phys, off);
                    if (is_dirty_bit(ws.dirty_tile_bits, ct_idx) && ct_idx != cur_live_tile) {
                        CodecStatus cst = CodecStatus::Ok;
                        (void)compute_syn_slice(codec, model, kt, ws, orig_c, par_c, syn_stride,
                                                0u, off, slen, buffer_bytes, pool, cst);
                        tables_dirty = true;
                        if (cst != CodecStatus::Ok) {
                            last_live_tile = std::numeric_limits<size_t>::max();
                            last_live_off = 0u;
                            last_live_slen = 0u;
                            return map_slice_hook_error(cst);
                        }
                        last_live_tile = ct_idx;
                        last_live_off = off;
                        last_live_slen = slen;
                        ingest_global_collab_tile(gctx, model, kt, ws, ws.syn_buf, syn_stride, 0u,
                                                  slen, erased_p, s_P, pool, quota,
                                                  ct_idx, /*skip_proj=*/(cpass > 0u),
                                                  /*allow_exhaustive=*/false);
                    }
                    off += slen;
                    ++ct_idx;
                }
                if (collab_can_try_finalize(gctx)) {
                    certified = finalize_global_collab_rank_ctx(gctx, model, ws);
                }
            }
            // Stage 2 (exhaustive fallback): only if Stage 1 did not yet certify and m_col/rank < cap!
            if (!certified && !collab_done(gctx)) {
                const size_t stage2_live =
                    (last_live_tile != std::numeric_limits<size_t>::max() &&
                     is_dirty_bit(ws.dirty_tile_bits, last_live_tile))
                        ? last_live_tile
                        : std::numeric_limits<size_t>::max();
                if (stage2_live != std::numeric_limits<size_t>::max()) {
                    ingest_global_collab_tile(gctx, model, kt, ws, ws.syn_buf, syn_stride, 0u,
                                              last_live_slen, erased_p, s_P, pool, gctx.target_m,
                                              stage2_live, /*skip_proj=*/true,
                                              /*allow_exhaustive=*/true);
                }
                size_t ct_idx = 0u;
                for (size_t off = 0u; off < s_phys && !collab_done(gctx);) {
                    const size_t slen = next_partition_slice(part, s_phys, off);
                    if (is_dirty_bit(ws.dirty_tile_bits, ct_idx) && ct_idx != stage2_live) {
                        CodecStatus cst = CodecStatus::Ok;
                        (void)compute_syn_slice(codec, model, kt, ws, orig_c, par_c, syn_stride,
                                                0u, off, slen, buffer_bytes, pool, cst);
                        tables_dirty = true;
                        if (cst != CodecStatus::Ok) {
                            last_live_tile = std::numeric_limits<size_t>::max();
                            last_live_off = 0u;
                            last_live_slen = 0u;
                            return map_slice_hook_error(cst);
                        }
                        last_live_tile = ct_idx;
                        last_live_off = off;
                        last_live_slen = slen;
                        ingest_global_collab_tile(gctx, model, kt, ws, ws.syn_buf, syn_stride, 0u,
                                                  slen, erased_p, s_P, pool, gctx.target_m,
                                                  ct_idx, /*skip_proj=*/true,
                                                  /*allow_exhaustive=*/true);
                    }
                    off += slen;
                    ++ct_idx;
                }
                if (collab_can_try_finalize(gctx)) {
                    certified = finalize_global_collab_rank_ctx(gctx, model, ws);
                }
            }
            if (!certified) {
                write_report_failure(out_report, s);
                return CHEETAH_UNCORRECTABLE;
            }
            tables_dirty = true;
            sup.commit_tables_ready = false;
        }

        if (locate_only) {
            write_report_success(out_report, cand_err, e_cnt, s);
            return CHEETAH_SUCCESS;
        }
        if (!any_dirty) {
            zero_erased_slice(recovered_original, recovered_recovery,
                              erased_d, s_D, erased_p, s_P, correct_all, false, 0u, buffer_bytes);
            write_report_success(out_report, cand_err, e_cnt, s);
            return CHEETAH_SUCCESS;
        }

        // Pass 2: Strictly Atomic Verify-Then-Commit (BUG-17).
        // If DATA_ONLY mode has only parity errors/erasures (0 data mutations), skip Pass 2!
        if (!ensure_correct_support_tables(model, kt, ws, erased_d, s_D, erased_p, s_P, cand_err, e_cnt, sup, tables_dirty, pool, /*need_commit=*/true)) {
            write_report_failure(out_report, s);
            return CHEETAH_UNCORRECTABLE;
        }
        if (sup.m_D == 0u && (!correct_all || sup.m_P == 0u)) {
            write_report_success(out_report, cand_err, e_cnt, s);
            return CHEETAH_SUCCESS;
        }
        // Validate exact certified writable shards BEFORE Pass 2 mutates any buffer!
        {
            bool borrowed_unused = false;
            if (!validate_writable_commit_disjoint(
                    K, R, buffer_bytes, original_data, recovery_data,
                    recovered_original, recovered_recovery, correct_all,
                    sup.u_data, sup.m_D, sup.u_par, sup.m_P,
                    meta, ws.ov2_arena, ws.ov2_arena_bytes, borrowed_unused)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        // BUG-17: Preflight EVERY dirty tile requiring Pass-2 replay BEFORE crossing the commit
        // boundary (does NOT disturb `ws.syn_buf` holding `last_live_tile`!).
        const bool reuse_last_live =
            (last_live_tile != std::numeric_limits<size_t>::max() &&
             is_dirty_bit(ws.dirty_tile_bits, last_live_tile));
        {
            size_t pf_idx = 0u;
            for (size_t off = 0u; off < s_phys;) {
                const size_t slen = next_partition_slice(part, s_phys, off);
                if (is_dirty_bit(ws.dirty_tile_bits, pf_idx) &&
                    !(reuse_last_live && pf_idx == last_live_tile)) {
                    if (!preflight_syn_slice(codec, model, ws, orig_c, syn_stride,
                                             off, slen, buffer_bytes, pool)) {
                        return CHEETAH_INTERNAL_ERROR;
                    }
                }
                off += slen;
                ++pf_idx;
            }
        }
        // --- COMMIT BOUNDARY: 100% noexcept infallible Pass-2 commit (0 failure returns!) ---
        if (reuse_last_live) {
            commit_tile_dispatch(codec, model, kt, ws, sup, ws.syn_buf, syn_stride, 0u,
                                 last_live_off, last_live_slen, buffer_bytes,
                                 original_data, recovery_data, recovered_original, recovered_recovery,
                                 correct_all, pool);
        }
        t_idx = 0u;
        for (size_t off = 0u; off < s_phys;) {
            const size_t slen = next_partition_slice(part, s_phys, off);
            if (!is_dirty_bit(ws.dirty_tile_bits, t_idx)) {
                zero_erased_slice(recovered_original, recovered_recovery,
                                  erased_d, s_D, erased_p, s_P, correct_all, false, off, slen, buffer_bytes);
            } else if (!(reuse_last_live && t_idx == last_live_tile)) {
                replay_syn_slice_noexcept(codec, model, kt, ws, sup, orig_c, par_c,
                                          syn_stride, off, slen, buffer_bytes, correct_all, pool);
                sup.hr_nw6_tree_built = false;  // Overlay 1 replay clobbers Overlay 3b tail!
                commit_tile_dispatch(codec, model, kt, ws, sup, ws.syn_buf, syn_stride, 0u, off, slen,
                                     buffer_bytes, original_data, recovery_data,
                                     recovered_original, recovered_recovery, correct_all, pool);
            }
            off += slen;
            ++t_idx;
        }
        write_report_success(out_report, cand_err, e_cnt, s);
        return CHEETAH_SUCCESS;
    }
}

struct Mode1Pass1Outcome {
    Algo06Candidate algo06_cand{};
    size_t          dirty_tile_count = 0u;
    bool            any_nz = false;
    bool            algo06_alive = false;
    bool            nw3_alive = false;
    bool            q1_alive = false;
};

static inline CheetahResult run_mode1_pass1_scan(
    const IErasureCodec* codec,
    const ShardECModel& model,
    const ShardECKernelTable& kt,
    ShardECWorkView& ws,
    size_t buffer_bytes,
    const void* const* orig_c,
    const void* const* par_c,
    const PlanCorrectPreparedCtx& ctx,
    Nw3Candidate& nw3_m1_cand,
    Q1CauchyCandidate& q1_m1_cand,
    PinnedThreadPool* pool,
    Mode1Pass1Outcome& out_p1) {
    const ShardECWireDescriptor& desc = model.desc;
    const TilePartition& part = ws.part;
    const size_t s_phys = ctx.s_phys;
    const uint32_t R = model.R;
    const uint32_t s_D = ctx.s_D;
    const uint32_t s_P = ctx.s_P;
    const uint32_t s = ctx.s;
    const uint32_t e_max = ctx.e_max;
    const uint32_t* erased_d = ws.support_slot0;
    const uint32_t* erased_p = ws.support_slot0 + s_D;
    const size_t syn_stride = s_phys;
    const uint32_t e_bdd = (R > s) ? ((R - s) >> 1u) : 0u;
    const bool need_pass1_proj =
        (e_max > 0u && !ctx.collaborative_irs && !(model.is_direct && desc.is_raid6));
    const bool try_algo06_m1 = (s == 0u && R >= 3u && !(model.is_direct && desc.is_raid6));
    const bool try_nw3_m1 = nw3_eligible(model, s_D, s_P, e_bdd);
    const bool try_q1_m1 = q1_cauchy_eligible(model, s_D, s_P, e_bdd);
    bool algo06_m1_alive = try_algo06_m1;
    bool nw3_m1_alive = try_nw3_m1;
    bool q1_m1_alive = try_q1_m1;
    Algo06Candidate& algo06_m1_cand = out_p1.algo06_cand;
    algo06_m1_cand = Algo06Candidate{};
    bool proj_active = need_pass1_proj && !try_algo06_m1 && !try_nw3_m1 && !try_q1_m1;
    if (proj_active) {
        std::memset(ws.proj_cols, 0, static_cast<size_t>(R) * model.f.sym_bytes);
    }
    bool any_nz = false;
    size_t dirty_tile_count = 0u;
    {

        size_t t_idx = 0u;
        for (size_t off = 0u; off < s_phys;) {
            const size_t slen = next_partition_slice(part, s_phys, off);
            CodecStatus st = CodecStatus::Ok;
            const bool nz = compute_syn_slice(codec, model, kt, ws, orig_c, par_c,
                                              syn_stride, off, off, slen, buffer_bytes, pool, st);
            if (st != CodecStatus::Ok) return map_slice_hook_error(st);
            if (nz) {
                any_nz = true;
                ++dirty_tile_count;
                set_dirty_bit(ws.dirty_tile_bits, t_idx);
                bool handled_fast = false;
                if (algo06_m1_alive) {
                    if (!algo06_m1_cand.valid) {
                        if (identify_algo06_candidate(model, kt, ws.syn_buf, syn_stride,
                                                      off, slen, algo06_m1_cand) &&
                            verify_algo06_tile(model, kt, algo06_m1_cand, ws.syn_buf, syn_stride,
                                               off, slen, pool)) {
                            handled_fast = true;
                        } else {
                            algo06_m1_alive = false;
                            algo06_m1_cand = Algo06Candidate{};
                        }
                    } else if (verify_algo06_tile(model, kt, algo06_m1_cand, ws.syn_buf, syn_stride,
                                                  off, slen, pool)) {
                        handled_fast = true;
                    } else {
                        // Split-tile disagreement after prior ALGO-06 tile(s): backfill general path.
                        algo06_m1_alive = false;
                        algo06_m1_cand = Algo06Candidate{};
                        nw3_m1_alive = false;
                        q1_m1_alive = false;
                        backfill_mode1_projections(model, kt, ws, s_phys, syn_stride, t_idx, need_pass1_proj, proj_active, pool);
                        handled_fast = true;
                    }
                }
                if (!handled_fast && nw3_m1_alive) {
                    if (!nw3_m1_cand.valid) {
                        if (identify_nw3_candidate(model, kt, ws.syn_buf, syn_stride, off, slen,
                                                   erased_d, s_D, erased_p, s_P, e_bdd, nw3_m1_cand) &&
                            verify_nw3_tile(model, kt, ws, nw3_m1_cand, ws.syn_buf, syn_stride,
                                            off, slen, erased_p, s_P, e_bdd, pool)) {
                            q1_m1_alive = false;
                            handled_fast = true;
                        } else {
                            nw3_m1_alive = false;
                            nw3_m1_cand = Nw3Candidate{};
                            if (!q1_m1_alive && need_pass1_proj) {
                                std::memset(ws.proj_cols, 0,
                                            static_cast<size_t>(R) * model.f.sym_bytes);
                                proj_active = true;
                                project_syn_slice_accumulate(model, kt, ws.syn_buf, syn_stride,
                                                             off, off, slen, 1u, ws.proj_cols, pool);
                                handled_fast = true;
                            }
                        }
                    } else if (verify_nw3_tile(model, kt, ws, nw3_m1_cand, ws.syn_buf, syn_stride,
                                               off, slen, erased_p, s_P, e_bdd, pool)) {
                        handled_fast = true;
                    } else {
                        // Later dirty tile disagreed with prior NW-3 support: backfill general path!
                        nw3_m1_alive = false;
                        nw3_m1_cand = Nw3Candidate{};
                        q1_m1_alive = false;
                        backfill_mode1_projections(model, kt, ws, s_phys, syn_stride, t_idx, need_pass1_proj, proj_active, pool);
                        handled_fast = true;
                    }
                }
                if (!handled_fast && q1_m1_alive) {
                    if (!q1_m1_cand.valid) {
                        if (identify_q1_cauchy_candidate(model, kt, ws, ws.syn_buf, syn_stride,
                                                         off, slen, erased_d, s_D, erased_p, s_P,
                                                         e_bdd, q1_m1_cand) &&
                            verify_q1_cauchy_tile(model, kt, ws, q1_m1_cand, ws.syn_buf, syn_stride,
                                                  off, slen, s_D, erased_p, s_P, e_bdd,
                                                  /*is_discovery_tile=*/true)) {
                            handled_fast = true;
                        } else {
                            q1_m1_alive = false;
                            q1_m1_cand = Q1CauchyCandidate{};
                            if (need_pass1_proj) {
                                std::memset(ws.proj_cols, 0,
                                            static_cast<size_t>(R) * model.f.sym_bytes);
                                proj_active = true;
                                project_syn_slice_accumulate(model, kt, ws.syn_buf, syn_stride,
                                                             off, off, slen, 1u, ws.proj_cols, pool);
                                handled_fast = true;
                            }
                        }
                    } else if (verify_q1_cauchy_tile(model, kt, ws, q1_m1_cand, ws.syn_buf,
                                                     syn_stride, off, slen, s_D, erased_p, s_P,
                                                     e_bdd, /*is_discovery_tile=*/false)) {
                        handled_fast = true;
                    } else {
                        // Later dirty tile disagreed with prior Q1 Cauchy support: backfill general path!
                        q1_m1_alive = false;
                        q1_m1_cand = Q1CauchyCandidate{};
                        backfill_mode1_projections(model, kt, ws, s_phys, syn_stride, t_idx, need_pass1_proj, proj_active, pool);
                        handled_fast = true;
                    }
                }
                if (!handled_fast && !proj_active && need_pass1_proj) {
                    backfill_mode1_projections(model, kt, ws, s_phys, syn_stride, t_idx, need_pass1_proj, proj_active, pool);
                } else if (!handled_fast && proj_active) {
                    project_syn_slice_accumulate(model, kt, ws.syn_buf, syn_stride, off, off, slen,
                                                 1u, ws.proj_cols, pool);
                }
            }
            off += slen;
            ++t_idx;
        }
    }
    out_p1.dirty_tile_count = dirty_tile_count;
    out_p1.any_nz = any_nz;
    out_p1.algo06_alive = algo06_m1_alive;
    out_p1.nw3_alive = nw3_m1_alive;
    out_p1.q1_alive = q1_m1_alive;
    return CHEETAH_SUCCESS;
}

static constexpr size_t kMode1Nw3Off = (sizeof(SupportState) + size_t{63u}) & ~size_t{63u};
static constexpr size_t kMode1P1Off  = (kMode1Nw3Off + sizeof(Nw3Candidate) + size_t{63u}) & ~size_t{63u};
static constexpr size_t kMode1Q1Off  = (kMode1P1Off + sizeof(Mode1Pass1Outcome) + size_t{63u}) & ~size_t{63u};
static_assert(kMode1P1Off + sizeof(Mode1Pass1Outcome) <= size_t{2048u},
              "SupportState + Nw3Candidate + Mode1Pass1Outcome fit in state_blob[0..2048)");
static_assert(kMode1Q1Off + sizeof(Q1CauchyCandidate) <= size_t{2048u},
              "Mode-1 state_blob[0..4096) fits SupportState + Nw3Candidate + Mode1Pass1Outcome + Q1CauchyCandidate");

static CHEETAH_NOINLINE CheetahResult run_mode1_phase1_into_blob(
    const IErasureCodec* codec,
    const ShardECKernelTable& kt,
    PinnedThreadPool* pool,
    PlanCorrectPreparedCtx& ctx) {
    ShardECWorkView& ws = ctx.ws;
    (void)::new (static_cast<void*>(ws.state_blob)) SupportState{};
    Nw3Candidate& nw3_m1_cand =
        *::new (static_cast<void*>(ws.state_blob + kMode1Nw3Off)) Nw3Candidate{};
    Mode1Pass1Outcome& p1 =
        *::new (static_cast<void*>(ws.state_blob + kMode1P1Off)) Mode1Pass1Outcome{};
    Q1CauchyCandidate& q1_m1_cand =
        *::new (static_cast<void*>(ws.state_blob + kMode1Q1Off)) Q1CauchyCandidate{};
    return run_mode1_pass1_scan(
        codec, *ws.model_storage, kt, ws, ctx.buffer_bytes,
        static_cast<const void* const*>(ctx.original_data),
        static_cast<const void* const*>(ctx.recovery_data),
        ctx, nw3_m1_cand, q1_m1_cand, pool, p1);
}

static CHEETAH_NOINLINE CheetahResult finish_mode1_phase2_from_blob(
    const IErasureCodec* codec,
    const ShardECKernelTable& kt,
    PinnedThreadPool* pool,
    PlanCorrectPreparedCtx& ctx) {
    ShardECWorkView& ws = ctx.ws;
    const ShardECModel& model = *ws.model_storage;
    const uint32_t K = model.K;
    const uint32_t R = model.R;
    const size_t buffer_bytes = ctx.buffer_bytes;
    void* const* original_data = ctx.original_data;
    void* const* recovery_data = ctx.recovery_data;
    void* const* recovered_original = ctx.recovered_original;
    void* const* recovered_recovery = ctx.recovered_recovery;
    CheetahErrorReport* out_report = ctx.out_report;
    const ShardECWireDescriptor& desc = model.desc;
    const TilePartition& part = ws.part;
    const CorrectMetaSpans& meta = ctx.meta;
    const size_t s_phys = ctx.s_phys;
    const uint32_t s_D = ctx.s_D;
    const uint32_t s_P = ctx.s_P;
    const uint32_t s = ctx.s;
    const uint32_t e_max = ctx.e_max;
    const bool correct_all = ctx.correct_all;
    const bool locate_only = ctx.locate_only;
    uint32_t* erased_d = ws.support_slot0;
    uint32_t* erased_p = ws.support_slot0 + s_D;
    SupportState& sup = *reinterpret_cast<SupportState*>(ws.state_blob);
    Nw3Candidate& nw3_m1_cand = *reinterpret_cast<Nw3Candidate*>(ws.state_blob + kMode1Nw3Off);
    const Mode1Pass1Outcome& p1 = *reinterpret_cast<const Mode1Pass1Outcome*>(ws.state_blob + kMode1P1Off);
    Q1CauchyCandidate& q1_m1_cand = *reinterpret_cast<Q1CauchyCandidate*>(ws.state_blob + kMode1Q1Off);
    const size_t syn_stride = s_phys;
    const bool need_proj = (e_max > 0u && !(model.is_direct && desc.is_raid6));
    const bool any_nz = p1.any_nz;
    const size_t dirty_tile_count = p1.dirty_tile_count;
    const bool algo06_m1_alive = p1.algo06_alive;
    const bool nw3_m1_alive = p1.nw3_alive;
    const bool q1_m1_alive = p1.q1_alive;
    const Algo06Candidate& algo06_m1_cand = p1.algo06_cand;

    // Clean Happy Path (1 single pass, 0 DRAM re-reads!)
    if (!any_nz) {
        zero_erased_slice(recovered_original, recovered_recovery,
                          erased_d, s_D, erased_p, s_P, correct_all, locate_only, 0u, buffer_bytes);
        write_report_success(out_report, nullptr, 0u, s);
        return CHEETAH_SUCCESS;
    }

    // --- Mode 1 Fastpath 1: RAID-5 (R == 1) ---
    if (R == 1u) {
        if (s == 0u) {
            write_report_failure(out_report, s);
            return CHEETAH_UNCORRECTABLE;
        }
        if (!locate_only) {
            if (s_D > 0u) {
                commit_raw_syn_to_wire(desc, recovered_original[erased_d[0]],
                                       ws.syn_buf, 0u, s_phys, buffer_bytes, /*is_xor=*/false, kt, pool);
            } else if (correct_all && s_P > 0u) {
                commit_raw_syn_to_wire(desc, recovered_recovery[erased_p[0]],
                                       ws.syn_buf, 0u, s_phys, buffer_bytes, /*is_xor=*/false, kt, pool);
            }
        }
        write_report_success(out_report, nullptr, 0u, s);
        return CHEETAH_SUCCESS;
    }

    // --- Mode 1 Fastpath 2: DirectGF8 RAID-6 & DirectGF16 R == 2 when s == 0 ---
    if (model.is_direct && R == 2u && s == 0u && (desc.is_raid6 || model.f.bits == 16u)) {
        const uint8_t* syn0 = ws.syn_buf;
        const uint8_t* syn1 = ws.syn_buf + syn_stride;
        const size_t e0 = dispatch_first_nonzero_lane(model, kt, syn0, s_phys);
        const size_t e1 = dispatch_first_nonzero_lane(model, kt, syn1, s_phys);

        if (e0 != kNoBadLane && e1 == kNoBadLane) {
            const uint32_t err_idx = K;
            if (!locate_only && correct_all) {
                const uint32_t up_one = 0u;
                bool borrowed_unused = false;
                if (!validate_writable_commit_disjoint(
                        K, R, buffer_bytes, original_data, recovery_data,
                        recovered_original, recovered_recovery, true,
                        nullptr, 0u, &up_one, 1u, meta, nullptr, 0u, borrowed_unused)) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
                commit_raw_syn_to_wire(desc, recovery_data[0], syn0, 0u, s_phys, buffer_bytes,
                                       /*is_xor=*/true, kt, pool);
            }
            write_report_success(out_report, &err_idx, 1u, s);
            return CHEETAH_SUCCESS;
        }
        if (e0 == kNoBadLane && e1 != kNoBadLane) {
            const uint32_t err_idx = K + 1u;
            if (!locate_only && correct_all) {
                const uint32_t up_one = 1u;
                bool borrowed_unused = false;
                if (!validate_writable_commit_disjoint(
                        K, R, buffer_bytes, original_data, recovery_data,
                        recovered_original, recovered_recovery, true,
                        nullptr, 0u, &up_one, 1u, meta, nullptr, 0u, borrowed_unused)) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
                commit_raw_syn_to_wire(desc, recovery_data[1], syn1, 0u, s_phys, buffer_bytes,
                                       /*is_xor=*/true, kt, pool);
            }
            write_report_success(out_report, &err_idx, 1u, s);
            return CHEETAH_SUCCESS;
        }
        const uint32_t v0 = extract_wire_lane(desc, syn0, s_phys, e0);
        const uint32_t v1 = extract_wire_lane(desc, syn1, s_phys, e0);
        if (v1 == 0u) {
            write_report_failure(out_report, s);
            return CHEETAH_UNCORRECTABLE;
        }
        uint32_t j_star = 0u;
        uint32_t coef = 0u;
        if (desc.is_raid6) {
            const uint8_t ratio = gf256_mul(static_cast<uint8_t>(v1),
                                            gf256_inv(static_cast<uint8_t>(v0)));
            j_star = kGF8Tbl.log_g3[ratio];
            if (j_star >= K) {
                write_report_failure(out_report, s);
                return CHEETAH_UNCORRECTABLE;
            }
            coef = desc.raid6_q_coefs_8 ? desc.raid6_q_coefs_8[j_star] : kGF8Tbl.exp_g3[j_star];
        } else {
            const uint32_t rho = model.f.div(v1, v0);
            const uint32_t t_val = 1u ^ model.f.mul(model.f.div(K, K + 1u), rho);
            if (t_val == 0u) {
                write_report_failure(out_report, s);
                return CHEETAH_UNCORRECTABLE;
            }
            j_star = (K + 1u) ^ model.f.div(K ^ (K + 1u), t_val);
            if (j_star >= K) {
                write_report_failure(out_report, s);
                return CHEETAH_UNCORRECTABLE;
            }
            coef = model.g_entry(1u, j_star);
        }
        if (!verify_scaled_pair(model, kt, syn0, syn1, s_phys, coef)) {
            write_report_failure(out_report, s);
            return CHEETAH_UNCORRECTABLE;
        }
        if (!locate_only) {
            bool borrowed_unused = false;
            if (!validate_writable_commit_disjoint(
                    K, R, buffer_bytes, original_data, recovery_data,
                    recovered_original, recovered_recovery, correct_all,
                    &j_star, 1u, nullptr, 0u, meta, nullptr, 0u, borrowed_unused)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            commit_raw_syn_to_wire(desc, original_data[j_star], syn0, 0u, s_phys, buffer_bytes,
                                   /*is_xor=*/true, kt, pool);
        }
        write_report_success(out_report, &j_star, 1u, s);
        return CHEETAH_SUCCESS;
    }

    // --- Mode 1 Fastpath 3: ALGO-06 Deterministic `e = 1, s = 0, R >= 3` Cauchy Ratio ---
    if (algo06_m1_alive && algo06_m1_cand.valid) {
        const Algo06Candidate& cand = algo06_m1_cand;
        if (locate_only || (!correct_all && cand.is_parity)) {
            write_report_success(out_report, &cand.slot, 1u, s);
            return CHEETAH_SUCCESS;
        }
        {
            const uint32_t ud_one = cand.slot;
            const uint32_t up_one = cand.is_parity ? (cand.slot - K) : 0u;
            bool borrowed_unused = false;
            if (!validate_writable_commit_disjoint(
                    K, R, buffer_bytes, original_data, recovery_data,
                    recovered_original, recovered_recovery, correct_all,
                    cand.is_parity ? nullptr : &ud_one,
                    cand.is_parity ? 0u : 1u,
                    cand.is_parity ? &up_one : nullptr,
                    cand.is_parity ? 1u : 0u,
                    meta, nullptr, 0u, borrowed_unused)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        const uint32_t row_need = cand.is_parity ? (cand.slot - K) : 0u;
        const uint8_t* syn_row = ws.syn_buf + static_cast<size_t>(row_need) * syn_stride;
        if (dirty_tile_count == part.num_exec_tiles) {
            commit_algo06_slice(model, kt, cand, syn_row, 0u, s_phys, buffer_bytes,
                                original_data, recovery_data, pool);
        } else {
            size_t t_idx = 0u;
            for (size_t off = 0u; off < s_phys;) {
                const size_t slen = next_partition_slice(part, s_phys, off);
                if (is_dirty_bit(ws.dirty_tile_bits, t_idx)) {
                    commit_algo06_slice(model, kt, cand, syn_row + off, off, slen, buffer_bytes,
                                        original_data, recovery_data, pool);
                }
                off += slen;
                ++t_idx;
            }
        }
        write_report_success(out_report, &cand.slot, 1u, s);
        return CHEETAH_SUCCESS;
    }

    // --- Mode 1 Fastpath 4: NW-3 Deterministic Narrow-Prefix `e <= 4` Commit ---
    if (nw3_m1_alive && nw3_m1_cand.valid) {
        uint32_t* cand_err = ws.support_slot1;
        uint32_t  e_cnt = 0u;
        sup = SupportState{};
        finalize_nw3_support(model, ws, nw3_m1_cand, erased_p, s_P, cand_err, e_cnt, sup);
        if (locate_only) {
            write_report_success(out_report, cand_err, e_cnt, s);
            return CHEETAH_SUCCESS;
        }
        bool borrowed_unused = false;
        if (!validate_writable_commit_disjoint(
                K, R, buffer_bytes, original_data, recovery_data,
                recovered_original, recovered_recovery, correct_all,
                sup.u_data, sup.m_D, sup.u_par, sup.m_P,
                meta, ws.ov2_arena, ws.ov2_arena_bytes, borrowed_unused)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (dirty_tile_count == part.num_exec_tiles) {
            commit_tile_dispatch(codec, model, kt, ws, sup, ws.syn_buf, syn_stride, 0u, 0u, s_phys,
                                 buffer_bytes, original_data, recovery_data,
                                 recovered_original, recovered_recovery, correct_all, pool);
        } else {
            size_t t_idx = 0u;
            for (size_t off = 0u; off < s_phys;) {
                const size_t slen = next_partition_slice(part, s_phys, off);
                if (!is_dirty_bit(ws.dirty_tile_bits, t_idx)) {
                    zero_erased_slice(recovered_original, recovered_recovery,
                                      erased_d, s_D, erased_p, s_P, correct_all, false, off, slen, buffer_bytes);
                } else {
                    commit_tile_dispatch(codec, model, kt, ws, sup, ws.syn_buf, syn_stride, off, off, slen,
                                         buffer_bytes, original_data, recovery_data,
                                         recovered_original, recovered_recovery, correct_all, pool);
                }
                off += slen;
                ++t_idx;
            }
        }
        write_report_success(out_report, cand_err, e_cnt, s);
        return CHEETAH_SUCCESS;
    }

    // --- Mode 1 Fastpath 4b: Tier-1.0 Cauchy Prefix `Q_I = [C_{I,D} | Y_I]` (`5 <= u_B <= 16`) Commit ---
    if (q1_m1_alive && q1_m1_cand.valid) {
        uint32_t* cand_err = ws.support_slot1;
        uint32_t  e_cnt = 0u;
        sup = SupportState{};
        finalize_q1_cauchy_support(model, ws, q1_m1_cand, erased_p, s_P, cand_err, e_cnt, sup);
        if (locate_only) {
            write_report_success(out_report, cand_err, e_cnt, s);
            return CHEETAH_SUCCESS;
        }
        bool borrowed_unused = false;
        if (!validate_writable_commit_disjoint(
                K, R, buffer_bytes, original_data, recovery_data,
                recovered_original, recovered_recovery, correct_all,
                sup.u_data, sup.m_D, sup.u_par, sup.m_P,
                meta, ws.ov2_arena, ws.ov2_arena_bytes, borrowed_unused)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (dirty_tile_count == part.num_exec_tiles) {
            commit_tile_dispatch(codec, model, kt, ws, sup, ws.syn_buf, syn_stride, 0u, 0u, s_phys,
                                 buffer_bytes, original_data, recovery_data,
                                 recovered_original, recovered_recovery, correct_all, pool);
        } else {
            size_t t_idx = 0u;
            for (size_t off = 0u; off < s_phys;) {
                const size_t slen = next_partition_slice(part, s_phys, off);
                if (!is_dirty_bit(ws.dirty_tile_bits, t_idx)) {
                    zero_erased_slice(recovered_original, recovered_recovery,
                                      erased_d, s_D, erased_p, s_P, correct_all, false, off, slen, buffer_bytes);
                } else {
                    commit_tile_dispatch(codec, model, kt, ws, sup, ws.syn_buf, syn_stride, off, off, slen,
                                         buffer_bytes, original_data, recovery_data,
                                         recovered_original, recovered_recovery, correct_all, pool);
                }
                off += slen;
                ++t_idx;
            }
        }
        write_report_success(out_report, cand_err, e_cnt, s);
        return CHEETAH_SUCCESS;
    }

    // --- Mode 1 General Unified GRS Solver + 2-Phase Tiled Verify-Then-Commit ---
    uint32_t* cand_err = ws.support_slot1;
    uint32_t  e_cnt = 0u;
    uint32_t  cached_lam_deg = 0u;
    const bool can_cache_lam =
        (s == 0u && !model.is_direct && model.desc.is_highrate &&
         !model.desc.has_spillover && model.R == model.T);

    if (need_proj) {
        if (ctx.collaborative_irs) {
            if (!solve_collaborative_irs_columns(model, kt, ws, ws.syn_buf, syn_stride,
                                                 0u, s_phys, erased_d, s_D, erased_p, s_P,
                                                 cand_err, e_cnt, e_max, pool)) {
                write_report_failure(out_report, s);
                return CHEETAH_UNCORRECTABLE;
            }
        } else {
            bool v_par_ready = false;
            bool grew_unused = false;
            if (!solve_and_union_column(model, kt, ws, ws.proj_cols, erased_d, s_D, erased_p, s_P,
                                        cand_err, e_cnt, e_max, grew_unused, pool, &v_par_ready,
                                        can_cache_lam ? ws.support_tables : nullptr,
                                        can_cache_lam ? &cached_lam_deg : nullptr)) {
                write_report_failure(out_report, s);
                return CHEETAH_UNCORRECTABLE;
            }
        }
    }

    const uint32_t max_retries = e_max + ws.p0 + 2u;
    bool tables_dirty = true;
    size_t m1_cert_off = 0u;  // CH-T1-CORE: monotonic exact certified byte prefix [0, m1_cert_off)
    const size_t lanes_per_pkt = part.pkt_bytes / model.f.sym_bytes;

    for (uint32_t retry = 0u; retry < max_retries; ++retry) {
        if (tables_dirty || !sup.valid) {
            const uint8_t* lam_hint = (retry == 0u && cached_lam_deg > 0u && cached_lam_deg == e_cnt)
                                          ? ws.support_tables
                                          : nullptr;
            const uint32_t lam_hint_deg = (lam_hint != nullptr) ? cached_lam_deg : 0u;
            cached_lam_deg = 0u;
            // On retry 0 (!locate_only), prepare full commit tables so the 1-solve fastpath has
            // zero extra setup & preserves `single_slab1_ready`; on locate_only or retry > 0,
            // prepare only `lam_par` and defer derivative/NW-6 setup until discovery converges!
            const bool lam_par_only = (locate_only || retry > 0u);
            if (!prepare_support_tables(model, kt, ws, erased_d, s_D, erased_p, s_P,
                                        cand_err, e_cnt, sup, pool, lam_hint, lam_hint_deg,
                                        lam_par_only)) {
                write_report_failure(out_report, s);
                return CHEETAH_UNCORRECTABLE;
            }
            tables_dirty = false;
        } else {
            cached_lam_deg = 0u;
        }

        // Phase 2a: Verify-Only scan starting at monotonic certified prefix `m1_cert_off` (0 caller mutations!)
        bool   failed = false;
        size_t fail_off = 0u;
        size_t fail_slen = 0u;
        size_t fail_lane = kNoBadLane;
        bool   single_slab1_ready = false;

        size_t t_idx = 0u;
        for (size_t off = 0u; off < s_phys;) {
            const size_t slen = next_partition_slice(part, s_phys, off);
            const size_t tile_end = off + slen;
            if (tile_end <= m1_cert_off) {
                off = tile_end;
                ++t_idx;
                continue;
            }
            if (!is_dirty_bit(ws.dirty_tile_bits, t_idx)) {
                m1_cert_off = tile_end;
                off = tile_end;
                ++t_idx;
                continue;
            }
            size_t scan_off = (m1_cert_off > off) ? m1_cert_off : off;
            // CH-T1-EXP (gated M1-only adaptive retry window): strictly inactive on retry 0..1
            // (zero overhead on 0e/1e/2e/ordinary ramp/single-hidden/c4-reject); on multi-hidden
            // cancellation storms (retry >= 2), probe 1 KiB windows (1 step on MT to avoid barrier
            // storms, up to 4 steps on 1T) before widening back to full tile!
            const bool is_mt_pool = (pool != nullptr && pool->num_threads() > 1u);
            const uint32_t max_win_steps = is_mt_pool ? 1u : 4u;
            uint32_t win_steps = 0u;
            while (scan_off < tile_end) {
                const size_t rem = tile_end - scan_off;
                size_t scan_len = rem;
                if (retry >= 2u && win_steps < max_win_steps && rem > size_t{1024u}) {
                    scan_len = size_t{1024u};
                    ++win_steps;
                }
                bool slab1_ready = false;
                const size_t bl = verify_only_tile_dispatch(
                    codec, model, kt, ws, sup, ws.syn_buf, syn_stride, scan_off, scan_len, pool, slab1_ready);
                if (bl != kNoBadLane) {
                    const size_t cert_adv = (bl / lanes_per_pkt) * part.pkt_bytes;
                    if (scan_off + cert_adv > m1_cert_off) {
                        m1_cert_off = scan_off + cert_adv;
                    }
                    failed = true;
                    fail_off = scan_off;
                    fail_slen = scan_len;
                    fail_lane = bl;
                    break;
                }
                scan_off += scan_len;
                m1_cert_off = scan_off;
                single_slab1_ready = (retry == 0u && dirty_tile_count == 1u && scan_len == slen && slab1_ready);
            }
            if (failed) break;
            off = tile_end;
            ++t_idx;
        }

        if (!failed) {
            if (ctx.collaborative_irs && e_cnt > ((R - s) >> 1u)) {
                GlobalCollabRankCtx gctx{};
                if (!init_global_collab_rank_ctx(gctx, model, kt, ws, erased_d, s_D, erased_p, s_P,
                                                 e_cnt, pool)) {
                    write_report_failure(out_report, s);
                    return CHEETAH_UNCORRECTABLE;
                }
                auto collab_done = [](const GlobalCollabRankCtx& c) noexcept -> bool {
                    return c.use_echelon ? (c.rank >= c.L) : (c.m_col >= c.target_m);
                };
                auto collab_can_try_finalize = [](const GlobalCollabRankCtx& c) noexcept -> bool {
                    if (c.use_echelon) return c.rank == c.L;
                    return c.m_col > 0u &&
                           static_cast<uint64_t>(c.m_col) * static_cast<uint64_t>(c.R_u - c.L) >=
                               static_cast<uint64_t>(c.L);
                };
                const uint32_t pass1_quota =
                    (!gctx.use_echelon && dirty_tile_count > 1u)
                        ? std::max<uint32_t>(
                              2u, static_cast<uint32_t>((gctx.target_m + dirty_tile_count - 1u) / dirty_tile_count))
                        : gctx.target_m;
                // R5-P1-01 Stage 1 (fast): projections + <= 64 strided probes per dirty tile (`allow_exhaustive=false`).
                bool certified = false;
                for (uint32_t cpass = 0u; cpass < 2u && !certified && !collab_done(gctx); ++cpass) {
                    if (cpass == 1u && (gctx.use_echelon || dirty_tile_count <= 1u)) break;
                    const uint32_t quota = (cpass == 0u) ? pass1_quota : gctx.target_m;
                    size_t ct_idx = 0u;
                    for (size_t off = 0u; off < s_phys && !collab_done(gctx);) {
                        const size_t slen = next_partition_slice(part, s_phys, off);
                        if (is_dirty_bit(ws.dirty_tile_bits, ct_idx)) {
                            ingest_global_collab_tile(gctx, model, kt, ws, ws.syn_buf, syn_stride, off,
                                                      slen, erased_p, s_P, pool, quota,
                                                      ct_idx, /*skip_proj=*/(cpass > 0u),
                                                      /*allow_exhaustive=*/false);
                        }
                        off += slen;
                        ++ct_idx;
                    }
                    if (collab_can_try_finalize(gctx)) {
                        certified = finalize_global_collab_rank_ctx(gctx, model, ws);
                    }
                }
                // Stage 2 (exhaustive fallback): only if Stage 1 did not yet certify and m_col/rank < cap!
                if (!certified && !collab_done(gctx)) {
                    size_t ct_idx = 0u;
                    for (size_t off = 0u; off < s_phys && !collab_done(gctx);) {
                        const size_t slen = next_partition_slice(part, s_phys, off);
                        if (is_dirty_bit(ws.dirty_tile_bits, ct_idx)) {
                            ingest_global_collab_tile(gctx, model, kt, ws, ws.syn_buf, syn_stride, off,
                                                      slen, erased_p, s_P, pool, gctx.target_m,
                                                      ct_idx, /*skip_proj=*/true,
                                                      /*allow_exhaustive=*/true);
                        }
                        off += slen;
                        ++ct_idx;
                    }
                    if (collab_can_try_finalize(gctx)) {
                        certified = finalize_global_collab_rank_ctx(gctx, model, ws);
                    }
                }
                if (!certified) {
                    write_report_failure(out_report, s);
                    return CHEETAH_UNCORRECTABLE;
                }
                sup.commit_tables_ready = false;
                single_slab1_ready = false;
            }
            if (locate_only) {
                write_report_success(out_report, cand_err, e_cnt, s);
                return CHEETAH_SUCCESS;
            }
            // Validate exact certified writable shards BEFORE Phase 2b mutates any buffer!
            // Uses 0 scratch on monotonic layouts & W <= 256 (preserving `single_slab1_ready`); only
            // clears `single_slab1_ready` if shuffled W > 256 borrows `ws.ov2_arena`.
            bool borrowed_region_b = false;
            if (!validate_writable_commit_disjoint(
                    K, R, buffer_bytes, original_data, recovery_data,
                    recovered_original, recovered_recovery, correct_all,
                    sup.u_data, sup.m_D, sup.u_par, sup.m_P,
                    meta, ws.ov2_arena, ws.ov2_arena_bytes, borrowed_region_b)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            if (borrowed_region_b) {
                single_slab1_ready = false;
            }
            // Deferred commit-table rebuild after incremental Path B discovery converges!
            if (!sup.commit_tables_ready) {
                if (!prepare_support_tables(model, kt, ws, erased_d, s_D, erased_p, s_P,
                                            cand_err, e_cnt, sup, pool, nullptr, 0u,
                                            /*lam_par_only=*/false)) {
                    write_report_failure(out_report, s);
                    return CHEETAH_UNCORRECTABLE;
                }
                single_slab1_ready = false;  // Overlay 3a rebuild overwrites Overlay 3b slab1!
            }
            // Phase 2b: Infallible Direct-Emit Commit scan across ALL tiles
            // (reusing Verify-Only slab1 directly in Path B / Path C when single-sub-tile,
            // and coalescing full-dirty Mode-1 NW-6 commit into one L2-hot streaming pass!).
            if (sup.use_path_bc && model.desc.is_highrate && sup.hr_nw6_active &&
                dirty_tile_count == part.num_exec_tiles) {
                commit_tile_dispatch(codec, model, kt, ws, sup, ws.syn_buf, syn_stride, 0u, 0u,
                                     s_phys, buffer_bytes, original_data, recovery_data,
                                     recovered_original, recovered_recovery,
                                     correct_all, pool, single_slab1_ready);
            } else {
                t_idx = 0u;
                for (size_t off = 0u; off < s_phys;) {
                    const size_t slen = next_partition_slice(part, s_phys, off);
                    if (!is_dirty_bit(ws.dirty_tile_bits, t_idx)) {
                        zero_erased_slice(recovered_original, recovered_recovery,
                                          erased_d, s_D, erased_p, s_P, correct_all, false, off, slen, buffer_bytes);
                    } else {
                        commit_tile_dispatch(codec, model, kt, ws, sup, ws.syn_buf, syn_stride, off, off, slen,
                                             buffer_bytes, original_data, recovery_data, recovered_original, recovered_recovery,
                                             correct_all, pool, single_slab1_ready);
                    }
                    off += slen;
                    ++t_idx;
                }
            }
            write_report_success(out_report, cand_err, e_cnt, s);
            return CHEETAH_SUCCESS;
        }

        // Residual != 0 at (fail_off, fail_lane): extract deterministic single-lane column directly
        // from live `ws.syn_buf` and run live-`lam_par` (Path B) or deflated residual discovery!
        if (e_cnt >= e_max || (model.is_direct && desc.is_raid6)) {
            write_report_failure(out_report, s);
            return CHEETAH_UNCORRECTABLE;
        }
        if (ctx.collaborative_irs) {
            bool collab_grew = false;
            tables_dirty = true;
            if (!solve_collaborative_irs_columns(model, kt, ws, ws.syn_buf, syn_stride,
                                                 fail_off, fail_slen, erased_d, s_D,
                                                 erased_p, s_P, cand_err, e_cnt, e_max,
                                                 pool, /*deflate_known_cand=*/true,
                                                 /*hint_lane=*/fail_lane, &collab_grew) ||
                !collab_grew) {
                write_report_failure(out_report, s);
                return CHEETAH_UNCORRECTABLE;
            }
            continue;
        }
        uint8_t* det_col = ws.proj_cols;
        extract_syn_column_lane(model, ws.syn_buf, syn_stride, fail_off, fail_slen, fail_lane, det_col);
        const bool can_live_lam =
            (sup.valid && sup.use_path_bc && !model.is_direct && model.desc.is_highrate);
        bool grew = false;
        uint32_t new_cnt = 0u;
        if (!solve_and_union_column(model, kt, ws, det_col, erased_d, s_D, erased_p, s_P,
                                    cand_err, e_cnt, e_max, grew, pool, nullptr,
                                    nullptr, nullptr,
                                    can_live_lam ? ws.support_tables : nullptr,
                                    /*deflate_known_cand=*/!can_live_lam,
                                    can_live_lam ? ws.support_slot3 : nullptr,
                                    can_live_lam ? &new_cnt : nullptr) || !grew) {
            write_report_failure(out_report, s);
            return CHEETAH_UNCORRECTABLE;
        }
        if (can_live_lam && new_cnt > 0u &&
            (new_cnt <= 64u || static_cast<uint64_t>(R) * new_cnt <= uint64_t{262144u}) &&
            extend_hr_path_b_lam_par(model, ws, erased_d, s_D, erased_p, s_P,
                                     cand_err, e_cnt, ws.support_slot3, new_cnt, sup, pool)) {
            tables_dirty = false;
        } else {
            tables_dirty = true;
        }
    }

    write_report_failure(out_report, s);
    return CHEETAH_UNCORRECTABLE;
}

static CHEETAH_NOINLINE CheetahResult validate_correct_all_pure(
    const CorrectCallBox* cb,
    size_t gran,
    bool corr_ok,
    bool check_ws,
    size_t req_ws,
    CorrectMetaSpans* opt_out_meta,
    uint32_t& out_s_D,
    uint32_t& out_s_P) noexcept {
    CorrectMetaSpans local_meta{};
    CorrectMetaSpans& meta = (opt_out_meta != nullptr) ? *opt_out_meta : local_meta;
    if (const CheetahResult prc = preflight_correct_before_ws_pure(
            cb, gran, corr_ok, meta, out_s_D, out_s_P);
        prc != CHEETAH_SUCCESS) {
        return prc;
    }
    if (!check_ws) return CHEETAH_SUCCESS;
    return validate_correct_ws_nonoverlap(
        cb->K, cb->R, cb->buffer_bytes, cb->shards, cb->erased, cb->locate_only,
        cb->correct_flags, req_ws, cb->workspace, cb->workspace_bytes, meta);
}

static CHEETAH_NOINLINE CheetahResult carve_correct_ctx_from_box(
    const CorrectCallBox* cb,
    size_t gran,
    bool corr_ok,
    size_t req_ws,
    PlanCorrectPreparedCtx*& out_ctx) noexcept {
    out_ctx = nullptr;
    static_assert(sizeof(ShardECWireDescriptor) <= size_t{512u},
                  "Scratch descriptor fits in validated >=4 KiB workspace prefix");
    auto* ws_u8 = static_cast<uint8_t*>(cb->workspace);
    auto* d_ws = new (static_cast<void*>(ws_u8)) ShardECWireDescriptor{};
    size_t enc_ws = 0u, ver_ws = 0u;
    if (!query_desc_and_enc_ws_small(cb->codec, cb->buffer_bytes, *d_ws, enc_ws, ver_ws)) {
        return CHEETAH_INTERNAL_ERROR;
    }
    ShardECWireDescriptor* desc_s = nullptr;
    PlanCorrectPreparedCtx* ctx = nullptr;
    if (const CheetahResult mrc = materialize_layout_and_ctx_pure(
            d_ws, enc_ws, ver_ws, cb->buffer_bytes, ws_u8, cb->workspace_bytes, desc_s, ctx);
        mrc != CHEETAH_SUCCESS) {
        return mrc;
    }
    ctx->ws.model_storage->init(*desc_s);
    if (!shard_ec_phys_bytes(*desc_s, cb->buffer_bytes, ctx->s_phys)) {
        return CHEETAH_INVALID_SIZE;
    }
    uint32_t s_D = 0u, s_P = 0u;
    if (const CheetahResult vrc = validate_correct_all_pure(
            cb, gran, corr_ok, true, req_ws, &ctx->meta, s_D, s_P);
        vrc != CHEETAH_SUCCESS) {
        return vrc;
    }
    const bool locate_only = cb->locate_only;
    const bool correct_all = !locate_only && ((cb->correct_flags & CHEETAH_CORRECT_ALL) != 0u);
    const bool prevalidated = !locate_only && ((cb->correct_flags & CHEETAH_FLAG_PREVALIDATED) != 0u);
    uint32_t* erased_d = ctx->ws.support_slot0;
    uint32_t* erased_p = ctx->ws.support_slot0 + s_D;
    if (s_D > 0u) {
        uint32_t di = 0u;
        for (uint32_t j = 0u; j < cb->K; ++j) {
            if (cb->erased != nullptr && cb->erased[j] != 0u) erased_d[di++] = j;
        }
    }
    if (s_P > 0u) {
        uint32_t pi = 0u;
        for (uint32_t r = 0u; r < cb->R; ++r) {
            if (cb->erased != nullptr && cb->erased[cb->K + r] != 0u) erased_p[pi++] = r;
        }
    }
    if (s_D + s_P == 0u) {
        ctx->original_data = cb->shards;
        ctx->recovery_data = cb->shards + cb->K;
    } else {
        void** sp = ctx->ws.surv_ptrs;
        const uint32_t N = cb->K + cb->R;
        for (uint32_t i = 0u; i < N; ++i) {
            sp[i] = (cb->erased != nullptr && cb->erased[i] != 0u) ? nullptr : cb->shards[i];
        }
        ctx->original_data = sp;
        ctx->recovery_data = sp + cb->K;
    }
    ctx->recovered_original = cb->shards;
    ctx->recovered_recovery = cb->shards + cb->K;

    if (!locate_only && !prevalidated && (s_D > 0u || (correct_all && s_P > 0u))) {
        bool borrowed_unused = false;
        if (!validate_writable_commit_disjoint(cb->K, cb->R, cb->buffer_bytes,
                                               ctx->original_data, ctx->recovery_data,
                                               ctx->recovered_original, ctx->recovered_recovery,
                                               correct_all, erased_d, s_D, erased_p, s_P,
                                               ctx->meta, ctx->ws.ov2_arena, ctx->ws.ov2_arena_bytes,
                                               borrowed_unused)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
    }
    std::memset(ctx->ws.dirty_tile_bits, 0, (ctx->ws.part.bitmap_bits + 7u) / 8u);
    ctx->out_report = cb->out_report;
    ctx->buffer_bytes = cb->buffer_bytes;
    ctx->s_D = s_D;
    ctx->s_P = s_P;
    ctx->s = s_D + s_P;
    ctx->collaborative_irs = (cb->correct_flags & CHEETAH_CORRECT_COLLABORATIVE_IRS) != 0u;
    ctx->e_max = ctx->collaborative_irs
                     ? ((cb->R > ctx->s) ? (cb->R - ctx->s - 1u) : 0u)
                     : ((cb->R - ctx->s) >> 1u);
    ctx->correct_all = correct_all;
    ctx->locate_only = locate_only;
    out_ctx = ctx;
    return CHEETAH_SUCCESS;
}

static CHEETAH_NOINLINE CheetahResult setup_correct_ctx_box(
    const IErasureCodec* codec,
    uint32_t K,
    uint32_t R,
    CheetahEngine resolved_engine,
    size_t buffer_bytes,
    void* const* shards,
    const uint8_t* erased,
    bool locate_only,
    uint32_t correct_flags,
    CheetahErrorReport* out_report,
    void* workspace,
    size_t workspace_bytes,
    PinnedThreadPool* pool,
    bool& out_done_early,
    PlanCorrectPreparedCtx*& out_ctx) {
    out_done_early = false;
    out_ctx = nullptr;
    const CorrectCallBox cb{
        codec, shards, erased, out_report, workspace, pool,
        buffer_bytes, workspace_bytes, K, R, correct_flags, resolved_engine, locate_only
    };
    size_t gran = 1u;
    bool corr_ok = false;
    query_codec_gran_and_corr_ok(codec, gran, corr_ok);
    uint32_t s_D = 0u, s_P = 0u;
    if (const CheetahResult prc = validate_correct_all_pure(&cb, gran, corr_ok, false, 0u, nullptr, s_D, s_P);
        prc != CHEETAH_SUCCESS) {
        return prc;
    }
    size_t req_ws = 0u;
    bool speculate_verify = false;
    const uint32_t s = s_D + s_P;
    if (!query_correct_ws_and_spec(codec, buffer_bytes, s, locate_only, req_ws, speculate_verify)) {
        return CHEETAH_INVALID_SIZE;
    }
    if (const CheetahResult wrc = validate_correct_all_pure(&cb, gran, corr_ok, true, req_ws, nullptr, s_D, s_P);
        wrc != CHEETAH_SUCCESS) {
        return wrc;
    }
    if (speculate_verify) {
        const uint32_t e_max_spec =
            ((correct_flags & CHEETAH_CORRECT_COLLABORATIVE_IRS) != 0u)
                ? ((R > s) ? (R - s - 1u) : 0u)
                : ((R - s) >> 1u);
        const CheetahResult src = run_correct_speculate_verify(
            codec, buffer_bytes,
            static_cast<const void* const*>(shards),
            static_cast<const void* const*>(shards + K),
            out_report, workspace, workspace_bytes, pool, e_max_spec, out_done_early);
        if (src != CHEETAH_SUCCESS || out_done_early) {
            return src;
        }
    }
    return carve_correct_ctx_from_box(&cb, gran, corr_ok, req_ws, out_ctx);
}

CheetahResult execute_plan_correct(const IErasureCodec* codec,
                                   uint32_t K,
                                   uint32_t R,
                                   CheetahEngine resolved_engine,
                                   CheetahCpuIsa resolved_isa,
                                   size_t buffer_bytes,
                                   void* const* shards,
                                   const uint8_t* erased,
                                   bool locate_only,
                                   uint32_t correct_flags,
                                   CheetahErrorReport* out_report,
                                   void* workspace,
                                   size_t workspace_bytes,
                                   PinnedThreadPool* pool) {
    bool done_early = false;
    PlanCorrectPreparedCtx* ctx = nullptr;
    if (const CheetahResult prc = setup_correct_ctx_box(
            codec, K, R, resolved_engine, buffer_bytes,
            shards, erased, locate_only, correct_flags,
            out_report, workspace, workspace_bytes, pool,
            done_early, ctx);
        prc != CHEETAH_SUCCESS || done_early) {
        return prc;
    }
    const ShardECKernelTable& kt = get_shard_ec_kernels(static_cast<uint32_t>(resolved_isa));
    if (!ctx->ws.part.is_mode1) {
        return execute_plan_correct_mode2(codec, kt, pool, *ctx);
    }
    if (const CheetahResult p1_rc = run_mode1_phase1_into_blob(codec, kt, pool, *ctx);
        p1_rc != CHEETAH_SUCCESS) {
        return p1_rc;
    }
    return finish_mode1_phase2_from_blob(codec, kt, pool, *ctx);
}

// ============================================================================
// Strictly Internal Incremental Parity-Delta Updater (CH-5B, 0 ABI exports)
// ============================================================================

static CHEETAH_NOINLINE CheetahResult validate_update_parity_delta_args(
    size_t gran,
    overlap::ByteSpan codec_span,
    uint32_t K,
    uint32_t R,
    uint32_t shard_index,
    size_t buffer_bytes,
    const void* old_data,
    const void* new_data,
    void* const* recovery_data) noexcept {
    if (K == 0u || R == 0u || shard_index >= K ||
        old_data == nullptr || new_data == nullptr || recovery_data == nullptr) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (!is_valid_buffer_size(buffer_bytes, gran)) {
        return CHEETAH_INVALID_SIZE;
    }
    if (!overlap::span_valid(old_data, buffer_bytes) ||
        !overlap::span_valid(new_data, buffer_bytes)) {
        return CHEETAH_INVALID_ARGUMENT;
    }

    overlap::ByteSpan rec_arr{};
    if (!overlap::ptr_array_span(recovery_data, R, rec_arr)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    const overlap::ByteSpan old_span = overlap::make_span(old_data, buffer_bytes);
    const overlap::ByteSpan new_span = overlap::make_span(new_data, buffer_bytes);

    bool mono_asc = true;
    bool mono_desc = true;
    bool overlap_fail = false;
    uintptr_t prev_addr = 0u;
    for (uint32_t r = 0u; r < R; ++r) {
        const void* rp = recovery_data[r];
        if (rp == nullptr || !overlap::span_valid(rp, buffer_bytes)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        const overlap::ByteSpan rs = overlap::make_span(rp, buffer_bytes);
        if (overlap::spans_overlap(rs, old_span) ||
            overlap::spans_overlap(rs, new_span) ||
            overlap::spans_overlap(rs, rec_arr) ||
            overlap::spans_overlap(rs, codec_span)) {
            overlap_fail = true;
        }
        if (r > 0u) {
            if (rs.lo <= prev_addr || (rs.lo - prev_addr) < buffer_bytes) mono_asc = false;
            if (prev_addr <= rs.lo || (prev_addr - rs.lo) < buffer_bytes) mono_desc = false;
        }
        prev_addr = rs.lo;
    }
    if (overlap_fail) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (!mono_asc && !mono_desc && R > 1u) {
        constexpr uint32_t kChunk = 128u;
        uintptr_t w_chunk[kChunk];
        for (uint32_t base = 0u; base < R; base += kChunk) {
            const uint32_t cnt = std::min<uint32_t>(kChunk, R - base);
            for (uint32_t k = 0u; k < cnt; ++k) {
                w_chunk[k] = reinterpret_cast<uintptr_t>(recovery_data[base + k]);
            }
            overlap::heapsort_uptr(w_chunk, cnt);
            for (uint32_t k = 1u; k < cnt; ++k) {
                if ((w_chunk[k] - w_chunk[k - 1u]) < buffer_bytes) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
            for (uint32_t j = base + cnt; j < R; ++j) {
                if (overlap::sorted_overlaps_point(w_chunk, cnt, buffer_bytes,
                                                   reinterpret_cast<uintptr_t>(recovery_data[j]))) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
    }
    return CHEETAH_SUCCESS;
}

static constexpr uint8_t kUpdDirect   = 1u << 0;
static constexpr uint8_t kUpdRaid5    = 1u << 1;
static constexpr uint8_t kUpdRaid6    = 1u << 2;
static constexpr uint8_t kUpdHighRate = 1u << 3;
static constexpr uint8_t kUpdSpill    = 1u << 4;
static constexpr uint8_t kUpdHaveMini = 1u << 5;
static constexpr uint8_t kUpdMini16Tw = 1u << 6;

struct UpdateParityTinyMeta {
    uint8_t     bits = 8u;
    uint8_t     alpha = 0x20u;
    uint8_t     t_dim = 0u;
    uint8_t     flags = 0u;
    bool        planar_altmap = true;
    uint8_t     pad8 = 0u;
    uint16_t    beta = 0x2000u;
    uint32_t    shard_index = 0u;
    uint32_t    K = 0u;
    uint32_t    R = 0u;
    uint32_t    bulk_r = 0u;
    uint32_t    ad = 0u;
    uint32_t    tf = 0u;
    const void* mat_or_mini = nullptr;
    size_t      buffer_bytes = 0u;

    constexpr uint32_t T_val() const noexcept { return uint32_t{1u} << t_dim; }
    constexpr uint8_t sym_bytes_val() const noexcept { return static_cast<uint8_t>(bits >> 3u); }
    constexpr uint16_t pkt_val() const noexcept { return (bits == 32u) ? uint16_t{128u} : uint16_t{64u}; }
};
static_assert(sizeof(UpdateParityTinyMeta) == 32u + sizeof(void*) + sizeof(size_t),
              "UpdateParityTinyMeta must stay 48 B (64-bit) / 40 B (32-bit)");

static inline uint32_t upd_mini_inv_at(const UpdateParityTinyMeta& meta, uint32_t idx) noexcept {
    if (meta.bits == 8u) {
        return static_cast<const uint8_t*>(meta.mat_or_mini)[idx];
    }
    if (meta.bits == 16u) {
        if ((meta.flags & kUpdMini16Tw) != 0u) {
            const TowerTwiddle& tw = static_cast<const TowerTwiddle*>(meta.mat_or_mini)[idx];
            return tower_pack(tw.k0, static_cast<uint8_t>(tw.k0 ^ tw.k2));
        }
        return static_cast<const uint16_t*>(meta.mat_or_mini)[idx];
    }
    return static_cast<const uint32_t*>(meta.mat_or_mini)[idx];
}

// Pure scalar generator-window evaluator (ind == 0, zero codec calls, zero ShardECModel!).
static CHEETAH_NOINLINE void eval_update_g_window_pure(const UpdateParityTinyMeta& meta,
                                                       uint32_t shard_index,
                                                       uint32_t r0,
                                                       uint32_t cnt,
                                                       uint32_t* out_cs) noexcept {
    const FieldOps f = FieldOps::make(meta.bits, meta.alpha, meta.beta);
    if ((meta.flags & kUpdDirect) != 0u) {
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t r = r0 + i;
            if ((meta.flags & kUpdRaid5) != 0u) {
                out_cs[i] = 1u;
            } else if ((meta.flags & kUpdRaid6) != 0u) {
                out_cs[i] = (r == 0u) ? 1u : meta.tf;
            } else if (meta.bits == 8u && meta.mat_or_mini != nullptr) {
                out_cs[i] = static_cast<const uint8_t*>(meta.mat_or_mini)[static_cast<size_t>(r) * meta.K];
            } else if (meta.bits == 16u && meta.mat_or_mini != nullptr) {
                out_cs[i] = static_cast<const uint16_t*>(meta.mat_or_mini)[static_cast<size_t>(r) * meta.K];
            } else {
                const uint32_t xr = meta.K + r;
                const uint32_t num = f.mul(f.div(xr, meta.K), meta.K ^ shard_index);
                out_cs[i] = f.div(num, xr ^ shard_index);
            }
        }
        return;
    }
    const bool is_hr = (meta.flags & kUpdHighRate) != 0u;
    const bool has_sp = (meta.flags & kUpdSpill) != 0u;
    const bool have_mini = (meta.flags & kUpdHaveMini) != 0u;
    DyadicInterval qd_di{};
    const uint32_t T_m = meta.T_val();
    if (has_sp && !have_mini) {
        qd_di = DyadicInterval::decompose(is_hr ? meta.R : meta.K, T_m);
    }
    uint32_t diffs[8]{};
    uint32_t invs[8]{};
    uint32_t scr[8]{};
    uint32_t crs[8]{};
    uint32_t ars[8]{};
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint32_t r = r0 + i;
        const uint32_t cr = is_hr ? r : ((!has_sp || r < meta.bulk_r) ? (T_m + r) : (meta.K + (r - meta.bulk_r)));
        const uint32_t ar = cantor_point(meta.bits, cr);
        crs[i] = cr;
        ars[i] = ar;
        diffs[i] = ar ^ meta.ad;
    }
    f.batch_inv(diffs, invs, scr, cnt);
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint32_t r = r0 + i;
        const uint32_t cr = crs[i];
        uint32_t rf = 1u;
        if (!has_sp) {
            if (!is_hr) {
                const uint32_t blk = cr / T_m;
                rf = eval_cantor_s_k(f, meta.t_dim, cantor_point(meta.bits, blk * T_m));
            }
        } else if (is_hr) {
            rf = have_mini ? upd_mini_inv_at(meta, r) : qd_di.eval_cantor(f, r, false);
        } else if (cr < T_m) {
            rf = have_mini ? upd_mini_inv_at(meta, cr - meta.K) : f.inv(qd_di.eval_cantor(f, cr, true));
        } else {
            const uint32_t qd_r = qd_di.eval_cantor(f, cr, false);
            rf = f.div(eval_cantor_s_k(f, meta.t_dim, ars[i]), qd_r);
        }
        out_cs[i] = f.mul(f.mul(meta.tf, rf), invs[i]);
    }
}

static CHEETAH_NOINLINE bool init_update_tiny_from_desc(const ShardECWireDescriptor& desc,
                                                        uint32_t K,
                                                        uint32_t R,
                                                        uint32_t shard_index,
                                                        bool fill_g,
                                                        UpdateParityTinyMeta& meta) noexcept {
    if (!desc.supports_correct || desc.is_midrate_full || desc.has_gl8_conj ||
        !desc.use_standard_cantor || desc.K != K || desc.R != R) {
        return false;
    }
    meta.bits = desc.field_bits;
    meta.alpha = desc.tower_alpha;
    meta.planar_altmap = desc.planar_altmap;
    meta.beta = desc.tower_beta;
    meta.shard_index = shard_index;
    meta.K = K;
    meta.R = R;
    const bool is_direct =
        (desc.family == ShardECFamily::DirectGF8 || desc.family == ShardECFamily::DirectGF16);
    if (is_direct) {
        meta.flags = kUpdDirect |
                     (desc.is_raid5 ? kUpdRaid5 : 0u) |
                     (desc.is_raid6 ? kUpdRaid6 : 0u);
        if (desc.is_raid6) {
            meta.tf = desc.raid6_q_coefs_8 ? desc.raid6_q_coefs_8[shard_index]
                                           : kGF8Tbl.exp_g3[shard_index];
        } else if (meta.bits == 8u && desc.direct_parity_mat_8 != nullptr) {
            meta.mat_or_mini = desc.direct_parity_mat_8 + shard_index;
        } else if (meta.bits == 16u && desc.direct_parity_mat_16 != nullptr) {
            meta.mat_or_mini = desc.direct_parity_mat_16 + shard_index;
        }
    } else {
        const uint32_t T = std::max<uint32_t>(1u, desc.T);
        const uint8_t t_dim = static_cast<uint8_t>(log2_pow2_u32(T));
        meta.t_dim = t_dim;
        meta.bulk_r = desc.bulk_r;
        uint8_t fl = (desc.is_highrate ? kUpdHighRate : 0u) |
                     (desc.has_spillover ? kUpdSpill : 0u);
        bool have_mini = false;
        const void* mini_inv = nullptr;
        const void* mini_surv = nullptr;
        bool mini_tw = false;
        if (desc.use_minilch) {
            if (meta.bits == 8u && desc.spill_mini_lam_surv_8 && desc.spill_mini_inv_lam_d_8) {
                have_mini = true;
                mini_surv = desc.spill_mini_lam_surv_8;
                mini_inv = desc.spill_mini_inv_lam_d_8;
            } else if (meta.bits == 16u) {
                if (desc.spill_mini_lam_surv_16 && desc.spill_mini_inv_lam_d_16) {
                    have_mini = true;
                    mini_surv = desc.spill_mini_lam_surv_16;
                    mini_inv = desc.spill_mini_inv_lam_d_16;
                } else if (desc.spill_mini_lam_surv_16_tw && desc.spill_mini_inv_lam_d_16_tw) {
                    have_mini = true;
                    mini_tw = true;
                    mini_surv = desc.spill_mini_lam_surv_16_tw;
                    mini_inv = desc.spill_mini_inv_lam_d_16_tw;
                }
            } else if (meta.bits == 32u && desc.spill_mini_lam_surv_32 && desc.spill_mini_inv_lam_d_32) {
                have_mini = true;
                mini_surv = desc.spill_mini_lam_surv_32;
                mini_inv = desc.spill_mini_inv_lam_d_32;
            }
        }
        if (have_mini) fl |= kUpdHaveMini;
        if (mini_tw) fl |= kUpdMini16Tw;
        meta.flags = fl;
        meta.mat_or_mini = mini_inv;

        const FieldOps f = FieldOps::make(meta.bits, meta.alpha, meta.beta);
        const uint32_t cd = !desc.is_highrate
                                ? shard_index
                                : ((!desc.has_spillover || shard_index < desc.bulk_k)
                                       ? (T + shard_index)
                                       : (R + (shard_index - desc.bulk_k)));
        const uint32_t ad = cantor_point(meta.bits, cd);
        meta.ad = ad;
        auto mini_surv_at = [&](uint32_t idx) noexcept -> uint32_t {
            if (meta.bits == 8u) return static_cast<const uint8_t*>(mini_surv)[idx];
            if (meta.bits == 16u) {
                if (mini_tw) {
                    const TowerTwiddle& tw = static_cast<const TowerTwiddle*>(mini_surv)[idx];
                    return tower_pack(tw.k0, static_cast<uint8_t>(tw.k0 ^ tw.k2));
                }
                return static_cast<const uint16_t*>(mini_surv)[idx];
            }
            return static_cast<const uint32_t*>(mini_surv)[idx];
        };
        if (!desc.has_spillover) {
            if (desc.is_highrate) {
                const uint32_t blk = cd / T;
                meta.tf = eval_cantor_s_k(f, t_dim, cantor_point(meta.bits, blk * T));
            } else {
                meta.tf = 1u;
            }
        } else {
            const DyadicInterval qd_di =
                DyadicInterval::decompose(desc.is_highrate ? R : K, T);
            if (desc.is_highrate) {
                if (cd < T) {
                    meta.tf = have_mini ? mini_surv_at(cd - R)
                                        : f.inv(qd_di.eval_cantor(f, cd, true));
                } else {
                    const uint32_t qd_d = qd_di.eval_cantor(f, cd, false);
                    meta.tf = f.div(eval_cantor_s_k(f, t_dim, ad), qd_d);
                }
            } else {
                meta.tf = have_mini ? mini_surv_at(shard_index)
                                    : qd_di.eval_cantor(f, shard_index, false);
            }
        }
    }
    (void)fill_g;
    return true;
}



static inline void tiny_dispatch_scale_row(const UpdateParityTinyMeta& meta,
                                           const ShardECKernelTable& kt,
                                           uint8_t* dst,
                                           const uint8_t* src,
                                           size_t len,
                                           uint32_t c,
                                           bool xor_acc) noexcept {
    if (meta.bits == 8u) {
        kt.scale_gf8(dst, src, len, static_cast<uint8_t>(c), xor_acc);
    } else if (meta.bits == 16u) {
        kt.scale_gf16(dst, src, len, static_cast<uint16_t>(c), meta.alpha, meta.planar_altmap, xor_acc);
    } else {
        kt.scale_gf32(dst, src, len, c, meta.alpha, meta.beta, xor_acc);
    }
}

static inline void tiny_dispatch_scale4_row(const UpdateParityTinyMeta& meta,
                                            const ShardECKernelTable& kt,
                                            uint8_t* const* dsts,
                                            const uint32_t* cs,
                                            const uint8_t* src,
                                            size_t len,
                                            bool xor_acc) noexcept {
    if (meta.bits == 8u && kt.scale4_gf8 != nullptr) {
        const uint8_t c8[4] = {
            static_cast<uint8_t>(cs[0]), static_cast<uint8_t>(cs[1]),
            static_cast<uint8_t>(cs[2]), static_cast<uint8_t>(cs[3])
        };
        kt.scale4_gf8(dsts, c8, 4u, src, len, xor_acc);
        return;
    }
    if (meta.bits == 16u && kt.scale4_gf16 != nullptr) {
        const uint16_t c16[4] = {
            static_cast<uint16_t>(cs[0]), static_cast<uint16_t>(cs[1]),
            static_cast<uint16_t>(cs[2]), static_cast<uint16_t>(cs[3])
        };
        kt.scale4_gf16(dsts, c16, 4u, src, len, meta.alpha, meta.planar_altmap, xor_acc);
        return;
    }
    if (meta.bits == 32u && kt.scale4_gf32 != nullptr) {
        kt.scale4_gf32(dsts, cs, 4u, src, len, meta.alpha, meta.beta, xor_acc);
        return;
    }
    for (uint32_t k = 0u; k < 4u; ++k) {
        if (cs[k] != 0u) {
            tiny_dispatch_scale_row(meta, kt, dsts[k], src, len, cs[k], xor_acc);
        } else if (!xor_acc) {
            std::memset(dsts[k], 0, len);
        }
    }
}

static inline void tiny_apply_strip_rows_inline(const UpdateParityTinyMeta& meta,
                                                const ShardECKernelTable& kt,
                                                uint32_t shard_index,
                                                void* const* recovery_data,
                                                size_t off,
                                                size_t take,
                                                uint32_t r_lo,
                                                uint32_t r_hi,
                                                const uint8_t* delta_buf) noexcept {
    uint32_t r = r_lo;
    while (r + 4u <= r_hi) {
        uint8_t* dsts[4] = {
            static_cast<uint8_t*>(recovery_data[r + 0u]) + off,
            static_cast<uint8_t*>(recovery_data[r + 1u]) + off,
            static_cast<uint8_t*>(recovery_data[r + 2u]) + off,
            static_cast<uint8_t*>(recovery_data[r + 3u]) + off
        };
        uint32_t cs[4];
        eval_update_g_window_pure(meta, shard_index, r, 4u, cs);
        tiny_dispatch_scale4_row(meta, kt, dsts, cs, delta_buf, take, /*xor_acc=*/true);
        r += 4u;
    }
    if (r < r_hi) {
        const uint32_t rem = r_hi - r;
        uint32_t cs[4]{};
        eval_update_g_window_pure(meta, shard_index, r, rem, cs);
        for (uint32_t i = 0u; i < rem; ++i) {
            if (cs[i] != 0u) {
                tiny_dispatch_scale_row(meta, kt,
                                        static_cast<uint8_t*>(recovery_data[r + i]) + off,
                                        delta_buf, take, cs[i], /*xor_acc=*/true);
            }
        }
    }
}





struct UpdPreflightSlot {
    const void* old_data;
    const void* new_data;
    void* const* recovery_data;
    size_t buffer_bytes;
    uint32_t K;
    uint32_t R;
    uint32_t shard_index;
    uint32_t pad0;
};
static_assert(sizeof(UpdPreflightSlot) == 16u + 3u * sizeof(void*) + sizeof(size_t),
              "UpdPreflightSlot must stay 48 B (64-bit) / 32 B (32-bit)");

union UpdSlot56 {
    UpdPreflightSlot pre;
    UpdateParityTinyMeta meta;
    UpdSlot56() noexcept : meta{} {}
};
static_assert(sizeof(UpdSlot56) == sizeof(UpdateParityTinyMeta));

static CHEETAH_NOINLINE void query_upd_gran_and_span(const IErasureCodec* codec,
                                                     size_t& out_gran,
                                                     overlap::ByteSpan& out_span) noexcept {
    out_gran = codec->shard_size_granularity();
    out_span = codec->object_span();
}

static CHEETAH_NOINLINE CheetahResult preflight_upd_slot(const IErasureCodec* codec,
                                                         const UpdPreflightSlot* p) noexcept {
    if (codec == nullptr) return CHEETAH_INVALID_ARGUMENT;
    size_t gran = 1u;
    overlap::ByteSpan c_span{};
    query_upd_gran_and_span(codec, gran, c_span);
    return validate_update_parity_delta_args(
        gran, c_span, p->K, p->R, p->shard_index, p->buffer_bytes,
        p->old_data, p->new_data, p->recovery_data);
}

static CHEETAH_NOINLINE bool init_update_tiny_from_slot_pure(const ShardECWireDescriptor& desc,
                                                             UpdSlot56* s) noexcept {
    const uint32_t K = s->pre.K;
    const uint32_t R = s->pre.R;
    const uint32_t si = s->pre.shard_index;
    const size_t buf_bytes = s->pre.buffer_bytes;
    s->meta = UpdateParityTinyMeta{};
    if (!init_update_tiny_from_desc(desc, K, R, si, false, s->meta)) return false;
    s->meta.buffer_bytes = buf_bytes;
    return true;
}

static CHEETAH_NOINLINE bool fill_upd_meta_slot(const IErasureCodec* codec,
                                                UpdSlot56* s) noexcept {
    const ShardECWireDescriptor desc = codec->describe_shard_ec();
    return init_update_tiny_from_slot_pure(desc, s);
}

static CHEETAH_NOINLINE uint32_t eval_single_g_pure(const UpdateParityTinyMeta& m,
                                                    uint32_t r) noexcept {
    uint32_t g_rj = 0u;
    eval_update_g_window_pure(m, m.shard_index, r, 1u, &g_rj);
    return g_rj;
}

struct UpdMtDispCtx {
    const UpdateParityTinyMeta* meta;
    const ShardECKernelTable* kt;
    const uint8_t* old_u8;
    const uint8_t* new_u8;
    void* const* recovery_data;
    size_t bulk_bytes;
    bool by_strip;
};

static CHEETAH_NOINLINE void exec_upd_mt_worker(const UpdMtDispCtx* c,
                                                uint32_t tid,
                                                uint32_t nthr) noexcept {
    const size_t bulk_bytes = c->bulk_bytes;
    const size_t num_strips = (bulk_bytes + size_t{127u}) >> 7u;
    alignas(16) uint8_t delta_buf[128];
    if (c->by_strip) {
        const size_t s_lo = (num_strips * tid) / nthr;
        const size_t s_hi = (num_strips * (tid + 1u)) / nthr;
        for (size_t si = s_lo; si < s_hi; ++si) {
            const size_t off = si * size_t{128u};
            const size_t take = std::min<size_t>(size_t{128u}, bulk_bytes - off);
            c->kt->mem_xor3(delta_buf, c->old_u8 + off, c->new_u8 + off, take);
            if (c->kt->or_reduce(delta_buf, take) != 0u) {
                tiny_apply_strip_rows_inline(*c->meta, *c->kt, c->meta->shard_index,
                                             c->recovery_data, off, take, 0u, c->meta->R, delta_buf);
            }
        }
        return;
    }
    const uint32_t r_lo = static_cast<uint32_t>((static_cast<uint64_t>(c->meta->R) * tid) / nthr);
    const uint32_t r_hi = static_cast<uint32_t>((static_cast<uint64_t>(c->meta->R) * (tid + 1u)) / nthr);
    if (r_lo >= r_hi) return;
    for (size_t off = 0u; off < bulk_bytes; off += size_t{128u}) {
        const size_t take = std::min<size_t>(size_t{128u}, bulk_bytes - off);
        c->kt->mem_xor3(delta_buf, c->old_u8 + off, c->new_u8 + off, take);
        if (c->kt->or_reduce(delta_buf, take) != 0u) {
            tiny_apply_strip_rows_inline(*c->meta, *c->kt, c->meta->shard_index,
                                         c->recovery_data, off, take, r_lo, r_hi, delta_buf);
        }
    }
}

static CHEETAH_NOINLINE void dispatch_upd_mt_6reg(const UpdateParityTinyMeta* m,
                                                  const ShardECKernelTable* kt,
                                                  const uint8_t* old_u8,
                                                  const uint8_t* new_u8,
                                                  void* const* recovery_data,
                                                  PinnedThreadPool* pool) noexcept {
    const size_t bulk_bytes = m->buffer_bytes & ~(static_cast<size_t>(m->pkt_val()) - size_t{1u});
    const uint64_t total_bytes = sat_mul_u64(static_cast<uint64_t>(m->R), bulk_bytes);
    const uint32_t cap_nt =
        shard_ec_thread_cap(total_bytes, pool, uint64_t{262144u}, uint64_t{65536u});
    const size_t num_strips = (bulk_bytes + size_t{127u}) >> 7u;
    const uint32_t row_nt = std::min<uint32_t>(cap_nt, (m->R + 3u) / 4u);
    const bool by_strip = (num_strips >= static_cast<size_t>(cap_nt));
    const UpdMtDispCtx dc{m, kt, old_u8, new_u8, recovery_data, bulk_bytes, by_strip};
    struct UpdTask {
        const UpdMtDispCtx* ctx;
        void operator()(uint32_t tid, uint32_t nthr, const ThreadContext&) const noexcept {
            exec_upd_mt_worker(ctx, tid, nthr);
        }
    };
    (void)pool->dispatch_subset(by_strip ? cap_nt : row_nt, UpdTask{&dc});
}

static CHEETAH_NOINLINE void run_upd_1t_pkt64_5reg(const UpdateParityTinyMeta* m,
                                                   const ShardECKernelTable* kt,
                                                   const uint8_t* old_u8,
                                                   const uint8_t* new_u8,
                                                   void* const* recovery_data) noexcept {
    const size_t bulk_bytes = m->buffer_bytes & ~size_t{63u};
    alignas(16) uint8_t delta_pkt[64];
    for (size_t off = 0u; off < bulk_bytes; off += size_t{64u}) {
        kt->mem_xor3(delta_pkt, old_u8 + off, new_u8 + off, size_t{64u});
        if (kt->or_reduce(delta_pkt, size_t{64u}) != 0u) {
            tiny_apply_strip_rows_inline(*m, *kt, m->shard_index,
                                         recovery_data, off, size_t{64u}, 0u, m->R, delta_pkt);
        }
    }
}

static CHEETAH_NOINLINE void run_upd_1t_pkt128_5reg(const UpdateParityTinyMeta* m,
                                                    const ShardECKernelTable* kt,
                                                    const uint8_t* old_u8,
                                                    const uint8_t* new_u8,
                                                    void* const* recovery_data) noexcept {
    const size_t bulk_bytes = m->buffer_bytes & ~size_t{127u};
    const uint8_t alpha = m->alpha;
    const uint16_t beta = m->beta;
    const uint32_t R = m->R;
    for (uint32_t r = 0u; r < R; ++r) {
        const uint32_t g_rj = eval_single_g_pure(*m, r);
        if (g_rj == 0u) continue;
        auto* rec_r = static_cast<uint8_t*>(recovery_data[r]);
        for (size_t off = 0u; off < bulk_bytes; off += size_t{128u}) {
            if (std::memcmp(old_u8 + off, new_u8 + off, size_t{128u}) != 0) {
                kt->scale_gf32(rec_r + off, old_u8 + off, size_t{128u}, g_rj, alpha, beta, true);
                kt->scale_gf32(rec_r + off, new_u8 + off, size_t{128u}, g_rj, alpha, beta, true);
            }
        }
    }
}

static CHEETAH_NOINLINE uint8_t classify_upd_exec_mode_pure(const UpdateParityTinyMeta* m,
                                                            PinnedThreadPool* pool) noexcept {
    const size_t pkt = m->pkt_val();
    const size_t bulk_bytes = m->buffer_bytes & ~(pkt - size_t{1u});
    const uint8_t tail_bit = ((m->buffer_bytes & (pkt - size_t{1u})) != 0u) ? uint8_t{4u} : uint8_t{0u};
    if (bulk_bytes == 0u) return tail_bit;
    const uint64_t total_bytes = sat_mul_u64(static_cast<uint64_t>(m->R), bulk_bytes);
    const uint32_t cap_nt =
        shard_ec_thread_cap(total_bytes, pool, uint64_t{262144u}, uint64_t{65536u});
    const size_t num_strips = (bulk_bytes + size_t{127u}) >> 7u;
    const uint32_t row_nt = std::min<uint32_t>(cap_nt, (m->R + 3u) / 4u);
    if (cap_nt > 1u && (num_strips >= static_cast<size_t>(cap_nt) || row_nt > 1u)) {
        return static_cast<uint8_t>(tail_bit | 1u);
    }
    return static_cast<uint8_t>(tail_bit | ((pkt == size_t{64u}) ? 2u : 3u));
}

// Pure ind=0 scalar tail updater (0 indirect calls => 0 edges into BIG_SCC!).
static CHEETAH_NOINLINE void run_upd_tail_pure_4reg(const UpdateParityTinyMeta* m,
                                                    const uint8_t* old_u8,
                                                    const uint8_t* new_u8,
                                                    void* const* recovery_data) noexcept {
    const size_t pkt = m->pkt_val();
    const size_t bulk_bytes = m->buffer_bytes & ~(pkt - size_t{1u});
    const size_t tail_bytes = m->buffer_bytes - bulk_bytes;
#if defined(__aarch64__) || defined(_M_ARM64)
    // Work directly on compact wire planes. A GF32 tail longer than 64 B
    // has a full quarter-plane packet followed by a shorter four-plane packet.
    const uint8_t* a = old_u8 + bulk_bytes;
    const uint8_t* b = new_u8 + bulk_bytes;
    if (std::memcmp(a, b, tail_bytes) == 0) return;
    const FieldOps f = FieldOps::make(m->bits, m->alpha, m->beta);
    for (uint32_t r = 0; r < m->R; ++r) {
        const uint32_t g = eval_single_g_pure(*m, r);
        if (g == 0u) continue;
        auto* dst = static_cast<uint8_t*>(recovery_data[r]) + bulk_bytes;
        if (m->bits == 8u) {
            for (size_t k = 0; k < tail_bytes; ++k) {
                dst[k] ^= gf256_mul(static_cast<uint8_t>(a[k] ^ b[k]), static_cast<uint8_t>(g));
            }
        } else if (m->bits == 16u) {
            const size_t step = m->planar_altmap ? 1u : 2u;
            const size_t hi = m->planar_altmap ? tail_bytes / 2u : 1u;
            for (size_t i = 0; i < tail_bytes / 2u; ++i) {
                const size_t k = i * step;
                const uint16_t v = tower_pack(a[k] ^ b[k], a[k + hi] ^ b[k + hi]);
                const uint16_t p = tower_mul(v, static_cast<uint16_t>(g), f.alpha);
                dst[k] ^= tower_lo(p);
                dst[k + hi] ^= tower_hi(p);
            }
        } else {
            for (size_t off = 0; off < tail_bytes; off += 64u) {
                const size_t h = std::min<size_t>(64u, tail_bytes - off) / 4u;
                for (size_t k = off; k < off + h; ++k) {
                    uint32_t v = 0;
                    for (unsigned plane = 0; plane < 4; ++plane) {
                        const size_t j = k + plane * h;
                        v |= static_cast<uint32_t>(a[j] ^ b[j]) << (plane * 8u);
                    }
                    const uint32_t p = tower32_mul(v, g, f.alpha, f.beta);
                    for (unsigned plane = 0; plane < 4; ++plane) {
                        dst[k + plane * h] ^= static_cast<uint8_t>(p >> (plane * 8u));
                    }
                }
            }
        }
    }
#else
    const ShardTailLayout tl = make_shard_tail_layout(
        tail_bytes, m->sym_bytes_val(), static_cast<uint8_t>(pkt), m->planar_altmap);
    alignas(16) uint8_t base_delta[128];
    alignas(16) uint8_t scaled_pkt[128];
    stage_tail_in(base_delta, old_u8 + bulk_bytes, tl);
    stage_tail_in(scaled_pkt, new_u8 + bulk_bytes, tl);
    uint64_t any = 0u;
    for (size_t i = 0u; i < pkt; ++i) {
        base_delta[i] ^= scaled_pkt[i];
        any |= base_delta[i];
    }
    if (any == 0u) return;
    const FieldOps f = FieldOps::make(m->bits, m->alpha, m->beta);
    for (uint32_t r = 0u; r < m->R; ++r) {
        const uint32_t g_rj = eval_single_g_pure(*m, r);
        if (g_rj == 0u) continue;
        if (m->bits == 8u) {
            for (size_t k = 0u; k < 64u; ++k) {
                scaled_pkt[k] = static_cast<uint8_t>(f.mul(base_delta[k], g_rj));
            }
        } else if (m->bits == 16u) {
            if (m->planar_altmap) {
                for (size_t k = 0u; k < 32u; ++k) {
                    const uint32_t v = tower_pack(base_delta[k], base_delta[32u + k]);
                    const uint32_t p = f.mul(v, g_rj);
                    scaled_pkt[k] = tower_lo(static_cast<uint16_t>(p));
                    scaled_pkt[32u + k] = tower_hi(static_cast<uint16_t>(p));
                }
            } else {
                for (size_t k = 0u; k < 32u; ++k) {
                    const uint32_t v = tower_pack(base_delta[2u * k], base_delta[2u * k + 1u]);
                    const uint32_t p = f.mul(v, g_rj);
                    scaled_pkt[2u * k] = tower_lo(static_cast<uint16_t>(p));
                    scaled_pkt[2u * k + 1u] = tower_hi(static_cast<uint16_t>(p));
                }
            }
        } else {
            for (size_t k = 0u; k < 32u; ++k) {
                const uint32_t v = static_cast<uint32_t>(base_delta[k]) |
                                   (static_cast<uint32_t>(base_delta[32u + k]) << 8u) |
                                   (static_cast<uint32_t>(base_delta[64u + k]) << 16u) |
                                   (static_cast<uint32_t>(base_delta[96u + k]) << 24u);
                const uint32_t p = f.mul(v, g_rj);
                scaled_pkt[k] = static_cast<uint8_t>(p & 0xFFu);
                scaled_pkt[32u + k] = static_cast<uint8_t>((p >> 8u) & 0xFFu);
                scaled_pkt[64u + k] = static_cast<uint8_t>((p >> 16u) & 0xFFu);
                scaled_pkt[96u + k] = static_cast<uint8_t>((p >> 24u) & 0xFFu);
            }
        }
        xor_tail_out(static_cast<uint8_t*>(recovery_data[r]) + bulk_bytes, scaled_pkt, tl);
    }
#endif
}

CheetahResult update_parity_delta(const IErasureCodec* codec,
                                  uint32_t K,
                                  uint32_t R,
                                  CheetahCpuIsa resolved_isa,
                                  uint32_t shard_index,
                                  size_t buffer_bytes,
                                  const void* old_data,
                                  const void* new_data,
                                  void* const* recovery_data,
                                  PinnedThreadPool* pool) noexcept {
    UpdSlot56 slot{};
    slot.pre = UpdPreflightSlot{
        old_data, new_data, recovery_data, buffer_bytes, K, R, shard_index, 0u
    };
    if (const CheetahResult vrc = preflight_upd_slot(codec, &slot.pre); vrc != CHEETAH_SUCCESS) {
        return vrc;
    }
    if (!fill_upd_meta_slot(codec, &slot)) {
        return CHEETAH_UNSUPPORTED;
    }
    if (old_data == new_data) {
        return CHEETAH_SUCCESS;
    }
    const uint8_t mflags = classify_upd_exec_mode_pure(&slot.meta, pool);
    const uint8_t mode = static_cast<uint8_t>(mflags & 3u);
    const ShardECKernelTable& kt = get_shard_ec_kernels(static_cast<uint32_t>(resolved_isa));
    const auto* old_u8 = static_cast<const uint8_t*>(old_data);
    const auto* new_u8 = static_cast<const uint8_t*>(new_data);
    if (mode == 1u) {
        dispatch_upd_mt_6reg(&slot.meta, &kt, old_u8, new_u8, recovery_data, pool);
    } else if (mode == 2u) {
        run_upd_1t_pkt64_5reg(&slot.meta, &kt, old_u8, new_u8, recovery_data);
    } else if (mode == 3u) {
        run_upd_1t_pkt128_5reg(&slot.meta, &kt, old_u8, new_u8, recovery_data);
    }
    if ((mflags & 4u) != 0u) {
        run_upd_tail_pure_4reg(&slot.meta, old_u8, new_u8, recovery_data);
    }
    return CHEETAH_SUCCESS;
}


}  // namespace cheetah_core::shard_ec

namespace cheetah_core::parity_update::detail_pu_leaf {

CHEETAH_NOINLINE overlap::ByteSpan pu_codec_object_span(const IErasureCodec* codec) noexcept {
    return codec->object_span();
}

CHEETAH_NOINLINE ShardECWireDescriptor pu_codec_describe(const IErasureCodec* codec) noexcept {
    return codec->describe_shard_ec();
}

CHEETAH_NOINLINE uint32_t pu_codec_symbol_bits(const IErasureCodec* codec) noexcept {
    return codec->config().symbol_bits;
}

CHEETAH_NOINLINE void pu_kt_mem_xor(const shard_ec::ShardECKernelTable& kt,
                                    uint8_t* dst,
                                    const uint8_t* src,
                                    size_t len) noexcept {
    kt.mem_xor(dst, src, len);
}

CHEETAH_NOINLINE void pu_kt_mem_xor3(const shard_ec::ShardECKernelTable& kt,
                                     uint8_t* dst,
                                     const uint8_t* a,
                                     const uint8_t* b,
                                     size_t len) noexcept {
    kt.mem_xor3(dst, a, b, len);
}

CHEETAH_NOINLINE void pu_kt_mem_xor_acc2(const shard_ec::ShardECKernelTable& kt,
                                         uint8_t* dst,
                                         const uint8_t* a,
                                         const uint8_t* b,
                                         size_t len) noexcept {
    kt.mem_xor_acc2(dst, a, b, len);
}

CHEETAH_NOINLINE uint32_t pu_kt_or_reduce(const shard_ec::ShardECKernelTable& kt,
                                          const uint8_t* buf,
                                          size_t len) noexcept {
    return kt.or_reduce(buf, len);
}

CHEETAH_NOINLINE void pu_kt_scale1_acc(const ShardECWireDescriptor& desc,
                                       const shard_ec::ShardECKernelTable& kt,
                                       uint8_t* dst,
                                       const uint8_t* src,
                                       size_t len,
                                       uint32_t c) noexcept {
    if (c == 0u || len == 0u) return;
    if (c == 1u) {
        kt.mem_xor(dst, src, len);
        return;
    }
    if (desc.field_bits == 8u) {
        kt.scale_gf8(dst, src, len, static_cast<uint8_t>(c), true);
    } else if (desc.field_bits == 16u) {
        kt.scale_gf16(dst, src, len, static_cast<uint16_t>(c), desc.tower_alpha, desc.planar_altmap, true);
    } else {
        kt.scale_gf32(dst, src, len, c, desc.tower_alpha, desc.tower_beta, true);
    }
}

CHEETAH_NOINLINE void pu_kt_mac_rmw_4out_wide(const ShardECWireDescriptor& desc,
                                              const shard_ec::ShardECKernelTable& kt,
                                              uint8_t* const dsts[4],
                                              uint32_t num_dst,
                                              const uint8_t* const* srcs,
                                              uint32_t num_src,
                                              const uint32_t* row_major_mat,
                                              size_t len) noexcept {
    if (num_dst == 0u || num_dst > 4u || num_src == 0u || len == 0u) return;
    // Execute directly across the caller's 4 KiB L1D tile (4 * 4 KiB = 16 KiB <= 48 KiB L1D),
    // fusing 1..4 parity rows (including 1..3 tail rows!) in a single scale4_gf16 / scale4_gf32 pass.
    for (uint32_t u = 0u; u < num_src; ++u) {
        const uint32_t cs[4] = {
            row_major_mat[0u * num_src + u],
            (num_dst >= 2u) ? row_major_mat[1u * num_src + u] : 0u,
            (num_dst >= 3u) ? row_major_mat[2u * num_src + u] : 0u,
            (num_dst >= 4u) ? row_major_mat[3u * num_src + u] : 0u,
        };
        if ((cs[0] | cs[1] | cs[2] | cs[3]) == 0u) continue;
        if (desc.field_bits == 16u) {
            const uint16_t c16[4] = {
                static_cast<uint16_t>(cs[0]),
                static_cast<uint16_t>(cs[1]),
                static_cast<uint16_t>(cs[2]),
                static_cast<uint16_t>(cs[3]),
            };
            kt.scale4_gf16(dsts, c16, num_dst, srcs[u], len,
                           desc.tower_alpha, desc.planar_altmap, true);
        } else {
            kt.scale4_gf32(dsts, cs, num_dst, srcs[u], len,
                           desc.tower_alpha, desc.tower_beta, true);
        }
    }
}

CHEETAH_NOINLINE void pu_kt_scale4_acc(const ShardECWireDescriptor& desc,
                                       const shard_ec::ShardECKernelTable& kt,
                                       uint8_t* const dsts[4],
                                       const uint32_t cs[4],
                                       const uint8_t* src,
                                       size_t len) noexcept {
    if ((cs[0] | cs[1] | cs[2] | cs[3]) == 0u || len == 0u) return;
    if (desc.field_bits == 8u) {
        const uint8_t c8[4] = {
            static_cast<uint8_t>(cs[0]),
            static_cast<uint8_t>(cs[1]),
            static_cast<uint8_t>(cs[2]),
            static_cast<uint8_t>(cs[3]),
        };
        kt.scale4_gf8(dsts, c8, 4u, src, len, true);
    } else if (desc.field_bits == 16u) {
        const uint16_t c16[4] = {
            static_cast<uint16_t>(cs[0]),
            static_cast<uint16_t>(cs[1]),
            static_cast<uint16_t>(cs[2]),
            static_cast<uint16_t>(cs[3]),
        };
        kt.scale4_gf16(dsts, c16, 4u, src, len, desc.tower_alpha, desc.planar_altmap, true);
    } else {
        kt.scale4_gf32(dsts, cs, 4u, src, len, desc.tower_alpha, desc.tower_beta, true);
    }
}

CHEETAH_NOINLINE void pu_gf8_mac_rmw_1src_8out(uint32_t isa_tier,
                                               const shard_ec::ShardECKernelTable& kt,
                                               uint8_t* const dsts[8],
                                               uint32_t num_dst,
                                               const uint8_t* src,
                                               const uint8_t* src_xor,
                                               const uint8_t* coeffs,
                                               bool row0_is_ones,
                                               size_t len) noexcept {
    if (num_dst == 0u || !src || len == 0u) return;
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
# if defined(CHEETAH_HAS_AVX512_GFNI)
    if (isa_tier == 6u) {
        cheetah_core::r0_avx512_gfni::gf256_mac_rmw_1src_8out(
            dsts, num_dst, src, src_xor, coeffs, row0_is_ones, len);
        return;
    }
# endif
# if defined(CHEETAH_HAS_AVX512_PORTABLE)
    if (isa_tier == 7u || isa_tier == 6u) {
        portable::gf8_mac_rmw_1src_8out_avx512(
            dsts, num_dst, src, src_xor, coeffs, row0_is_ones, len);
        return;
    }
# endif
    if (isa_tier == 4u) {
        cheetah_core::r0_gfni::gf256_mac_rmw_1src_8out(
            dsts, num_dst, src, src_xor, coeffs, row0_is_ones, len);
        return;
    }
    if (isa_tier == 3u) {
        portable::gf8_mac_rmw_1src_8out_avx2(
            dsts, num_dst, src, src_xor, coeffs, row0_is_ones, len);
        return;
    }
#elif (defined(CHEETAH_HAS_NEON) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(_M_ARM64))
# if defined(CHEETAH_HAS_ARM64_SVE2) && defined(__aarch64__)
    if (isa_tier == CHEETAH_ISA_SVE2 && cheetah_internal::arm64_has_sve2()) {
        portable::gf8_delta_sve2(dsts, num_dst, src, src_xor, coeffs, row0_is_ones, len);
        return;
    }
# endif
# if defined(CHEETAH_HAS_ARM64_SHA3) || defined(CHEETAH_SWIFTPM_BUILD)
    if (isa_tier == CHEETAH_ISA_NEON_SHA3 && cheetah_internal::arm64_has_sha3()) {
        portable::gf8_delta_neon_sha3(dsts, num_dst, src, src_xor, coeffs, row0_is_ones, len);
        return;
    }
# endif
# if defined(CHEETAH_HAS_ARM64_PMULL) || defined(CHEETAH_SWIFTPM_BUILD)
    if ((isa_tier == CHEETAH_ISA_NEON || isa_tier == CHEETAH_ISA_NEON_SHA3 || isa_tier == CHEETAH_ISA_SVE2) &&
        cheetah_internal::arm64_has_pmull()) {
        portable::gf8_delta_neon_pmull(dsts, num_dst, src, src_xor, coeffs, row0_is_ones, len);
        return;
    }
# endif
    if (isa_tier == CHEETAH_ISA_NEON || isa_tier == CHEETAH_ISA_NEON_SHA3 || isa_tier == CHEETAH_ISA_SVE2) {
        portable::gf8_delta_neon_armv80(dsts, num_dst, src, src_xor, coeffs, row0_is_ones, len);
        return;
    }
    // Explicit scalar selection on AArch64. Keep the delta in a byte
    // instead of allocating the four-output adapter's XOR packet.
    for (uint32_t r = 0; r < num_dst; ++r) {
        const uint8_t c = (row0_is_ones && r == 0) ? uint8_t{1} : coeffs[r];
        for (size_t i = 0; i < len; ++i) {
            const uint8_t v = src[i] ^ (src_xor ? src_xor[i] : 0);
            dsts[r][i] ^= gf256_mul(v, c);
        }
    }
    return;
#endif
    if (src_xor != nullptr) {
        uint8_t xor_stage[64];
        const uint8_t* s1[1] = {xor_stage};
        for (size_t off = 0u; off < len; off += sizeof(xor_stage)) {
            const size_t chunk = (len - off > sizeof(xor_stage)) ? sizeof(xor_stage) : (len - off);
            for (size_t b = 0u; b < chunk; ++b) {
                xor_stage[b] = static_cast<uint8_t>(src[off + b] ^ src_xor[off + b]);
            }
            for (uint32_t rl = 0u; rl < num_dst; rl += 4u) {
                const uint32_t r_take = (num_dst - rl >= 4u) ? 4u : (num_dst - rl);
                uint8_t* sub_dsts[4] = {nullptr, nullptr, nullptr, nullptr};
                for (uint32_t k = 0u; k < r_take; ++k) {
                    sub_dsts[k] = dsts[rl + k] + off;
                }
                pu_gf8_mac_rmw_4out(isa_tier, kt, sub_dsts, r_take, s1, 1u,
                                    coeffs + rl, row0_is_ones && (rl == 0u), chunk);
            }
        }
        return;
    }
    const uint8_t* s1[1] = {src};
    for (uint32_t rl = 0u; rl < num_dst; rl += 4u) {
        const uint32_t r_take = (num_dst - rl >= 4u) ? 4u : (num_dst - rl);
        pu_gf8_mac_rmw_4out(isa_tier, kt, dsts + rl, r_take, s1, 1u,
                            coeffs + rl, row0_is_ones && (rl == 0u), len);
    }
}

#if defined(CHEETAH_HAS_X86_SIMD) && defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))
CHEETAH_NOINLINE void pu_gf8_mac_rmw_2src_8out(uint8_t* const dsts[8],
                                               uint32_t num_dst,
                                               const uint8_t* a0,
                                               const uint8_t* b0,
                                               const uint8_t* a1,
                                               const uint8_t* b1,
                                               const uint8_t* coeffs0,
                                               const uint8_t* coeffs1,
                                               bool row0_is_ones,
                                               size_t len) noexcept {
    cheetah_core::r0_avx512_gfni::gf256_mac_rmw_2src_8out(
        dsts, num_dst, a0, b0, a1, b1, coeffs0, coeffs1, row0_is_ones, len);
}

CHEETAH_NOINLINE void pu_gf8_mac_rmw_4src_8out(uint8_t* const dsts[8],
                                               uint32_t num_dst,
                                               const uint8_t* const a[4],
                                               const uint8_t* const b[4],
                                               uint32_t num_src,
                                               const uint8_t* row_major_coeffs,
                                               uint32_t coeff_stride,
                                               bool row0_is_ones,
                                               size_t len) noexcept {
    cheetah_core::r0_avx512_gfni::gf256_mac_rmw_4src_8out(
        dsts, num_dst, a, b, num_src, row_major_coeffs, coeff_stride, row0_is_ones, len);
}
#endif

CHEETAH_NOINLINE void pu_gf8_mac_rmw_4out(uint32_t isa_tier,
                                          const shard_ec::ShardECKernelTable& /*kt*/,
                                          uint8_t* const dsts[4],
                                          uint32_t num_dst,
                                          const uint8_t* const* srcs,
                                          uint32_t num_src,
                                          const uint8_t* row_major_mat,
                                          bool row0_is_ones,
                                          size_t len) noexcept {
    if (num_dst == 0u || num_src == 0u || len == 0u) return;
    (void)isa_tier;
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
# if defined(CHEETAH_HAS_AVX512_GFNI)
    if (isa_tier == 6u) {
        cheetah_core::r0_avx512_gfni::gf256_mac_rmw_4out(
            dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
        return;
    }
# endif
    if (isa_tier == 4u) {
        cheetah_core::r0_gfni::gf256_mac_rmw_4out(
            dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
        return;
    }
# if defined(CHEETAH_HAS_AVX512_PORTABLE)
    if (isa_tier == 7u || isa_tier == 6u) {
        portable::gf8_mac_rmw_4out_avx512(
            dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
        return;
    }
# endif
    if (isa_tier == 3u) {
        portable::gf8_mac_rmw_4out_avx2(
            dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
        return;
    }
    if (isa_tier == 2u) {
        portable::gf8_mac_rmw_4out_ssse3(
            dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
        return;
    }
#elif (defined(CHEETAH_HAS_NEON) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64))
# if defined(CHEETAH_HAS_ARM64_SVE2) && defined(__aarch64__)
    if (isa_tier == 9u && cheetah_internal::arm64_has_sve2()) {
        portable::gf8_mac_rmw_4out_sve2(
            dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
        return;
    }
# endif
# if (defined(CHEETAH_HAS_ARM64_SHA3) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(_M_ARM64))
    if (isa_tier == 8u && cheetah_internal::arm64_has_sha3()) {
        portable::gf8_mac_rmw_4out_neon_sha3(
            dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
        return;
    }
# endif
# if (defined(CHEETAH_HAS_ARM64_PMULL) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(_M_ARM64))
    if ((isa_tier == 5u || isa_tier == 8u || isa_tier == 9u) && cheetah_internal::arm64_has_pmull()) {
        portable::gf8_mac_rmw_4out_neon_pmull(
            dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
        return;
    }
# endif
    if (isa_tier == 5u || isa_tier == 8u || isa_tier == 9u) {
        portable::gf8_mac_rmw_4out_neon_armv80(
            dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
        return;
    }
#elif defined(__wasm__) && (defined(CHEETAH_HAS_WASM_SIMD128) || defined(__wasm_simd128__))
    if (isa_tier == 10u) {
        portable::gf8_mac_rmw_4out_wasm_simd128(
            dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
        return;
    }
#endif
    portable::gf8_mac_rmw_4out_scalar(
        dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
}


CHEETAH_NOINLINE void pu_kt_compact64_gf16(
    const shard_ec::ShardECKernelTable& kt,
    const shard_ec::PuCompact64Plan* plan,
    const shard_ec::PuUpdatePairPtrs* pairs,
    uint32_t num_updates,
    void* const* recovery_data,
    size_t slice_off,
    size_t slice_bytes,
    void* ws_shared,
    void* ws_worker) noexcept {
    kt.pu_compact64_gf16(plan, pairs, num_updates, recovery_data, slice_off, slice_bytes, ws_shared, ws_worker);
}

CHEETAH_NOINLINE void pu_kt_rational32_gf16(
    const shard_ec::ShardECKernelTable& kt,
    const shard_ec::PuRational32Plan* plan,
    const shard_ec::PuUpdatePairPtrs* pairs,
    void* const* recovery_data,
    size_t slice_off,
    size_t slice_bytes,
    void* ws_shared,
    void* ws_worker) noexcept {
    kt.pu_rational32_gf16(plan, pairs, recovery_data, slice_off, slice_bytes, ws_shared, ws_worker);
}

}  // namespace cheetah_core::parity_update::detail_pu_leaf
