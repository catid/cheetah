// Strictly pure-POD 512-bit AVX-512F/BW/VL + GFNI leaf kernels for Regime 2B
// (Subfield-Collapsed Quadratic Tower LCH-AFFT over GF(2^16)).
// Compiled with per-file -mavx2 -mavx512f -mavx512bw -mavx512vl -mgfni -mbmi
// -mbmi2 -mpopcnt -fno-exceptions; zero STL containers/templates.

#if defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))

#include "regime2b_kernels_gfni.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"

namespace cheetah_core::r2b_avx512_gfni {

namespace {

constexpr uint32_t kModulus16 = 65535u;

// ============================================================================
// Portable Bit-Scan / Popcount & 512-bit / 256-bit EVEX Primitives
// ============================================================================

inline uint32_t bsr64_leaf(uint64_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanReverse64(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return 63u - static_cast<uint32_t>(__builtin_clzll(x));
#endif
}

inline uint32_t bsr32_leaf(uint32_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanReverse(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return 31u - static_cast<uint32_t>(__builtin_clz(x));
#endif
}

inline uint32_t popcnt64_leaf(uint64_t x) noexcept {
    return static_cast<uint32_t>(_mm_popcnt_u64(x));
}

inline uint32_t log2_pow2_u32(uint32_t x) noexcept {
    uint32_t k = 0;
    while (x > 1u) {
        x >>= 1u;
        ++k;
    }
    return k;
}

static CHEETAH_FORCE_INLINE __m512i loadu512(const void* p) noexcept {
    return _mm512_loadu_si512(p);
}

static CHEETAH_FORCE_INLINE void storeu512(void* p, __m512i v) noexcept {
    _mm512_storeu_si512(p, v);
}

static CHEETAH_FORCE_INLINE void stream512(void* p, __m512i v) noexcept {
    _mm512_stream_si512(reinterpret_cast<__m512i*>(p), v);
}

static CHEETAH_FORCE_INLINE __m256i loadu256(const void* p) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}

static CHEETAH_FORCE_INLINE void storeu256(void* p, __m256i v) noexcept {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
}

static CHEETAH_FORCE_INLINE void stream256(void* p, __m256i v) noexcept {
    _mm256_stream_si256(reinterpret_cast<__m256i*>(p), v);
}

static CHEETAH_FORCE_INLINE __m512i bcast_u8_512(uint8_t c) noexcept {
    return gf256_mulmat_512(c);
}

static CHEETAH_FORCE_INLINE __m512i xor3_512(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi32(a, b, c, 0x96);
}

static CHEETAH_FORCE_INLINE __m256i xor3_256(__m256i a, __m256i b, __m256i c) noexcept {
    return _mm256_ternarylogic_epi32(a, b, c, 0x96);
}

// ============================================================================
// Exact Canonical Mod-65535 Arithmetic (Scalar, XMM, YMM, ZMM)
// ============================================================================

inline uint16_t canon_mod_65535_s(uint32_t a) noexcept {
    return static_cast<uint16_t>((a == kModulus16) ? 0u : a);
}

inline uint16_t add_mod_65535_s(uint32_t a, uint32_t b) noexcept {
    const uint32_t ca = (a == kModulus16) ? 0u : a;
    const uint32_t cb = (b == kModulus16) ? 0u : b;
    const uint32_t s = ca + cb;
    return static_cast<uint16_t>((s >= kModulus16) ? (s - kModulus16) : s);
}

inline uint16_t sub_mod_65535_s(uint32_t a, uint32_t b) noexcept {
    const uint32_t ca = (a == kModulus16) ? 0u : a;
    const uint32_t cb = (b == kModulus16) ? 0u : b;
    return static_cast<uint16_t>((ca >= cb) ? (ca - cb) : (ca + kModulus16 - cb));
}

inline uint16_t mul_mod_65535_s(uint16_t a, uint16_t b) noexcept {
    const uint32_t p = static_cast<uint32_t>(a) * static_cast<uint32_t>(b);
    uint32_t t = (p & 0xFFFFu) + (p >> 16);
    t = (t & 0xFFFFu) + (t >> 16);
    if (t >= kModulus16) t -= kModulus16;
    return static_cast<uint16_t>(t);
}

static CHEETAH_FORCE_INLINE __m128i canon_mod_65535_128(__m128i v, __m128i all_ones) noexcept {
    return _mm_maskz_mov_epi16(_mm_cmpneq_epi16_mask(v, all_ones), v);
}

static CHEETAH_FORCE_INLINE void fwht_bfly_mod65535_128(__m128i& a, __m128i& b,
                                                        __m128i all_ones, __m128i one) noexcept {
    const __m128i s = _mm_add_epi16(a, b);
    const __mmask8 ge = _mm_cmpeq_epi16_mask(_mm_adds_epu16(a, b), all_ones);
    const __m128i add_out = _mm_mask_add_epi16(s, ge, s, one);
    const __m128i d = _mm_sub_epi16(a, b);
    const __mmask8 lt = _mm_cmplt_epu16_mask(a, b);
    const __m128i sub_out = _mm_mask_sub_epi16(d, lt, d, one);
    a = add_out;
    b = sub_out;
}

static CHEETAH_FORCE_INLINE __m256i canon_mod_65535_256(__m256i v, __m256i all_ones) noexcept {
    return _mm256_maskz_mov_epi16(_mm256_cmpneq_epi16_mask(v, all_ones), v);
}

static CHEETAH_FORCE_INLINE __m256i add_mod_65535_256(__m256i a, __m256i b,
                                                      __m256i all_ones, __m256i one) noexcept {
    const __m256i s = _mm256_add_epi16(a, b);
    const __mmask16 ge = _mm256_cmpeq_epi16_mask(_mm256_adds_epu16(a, b), all_ones);
    return _mm256_mask_add_epi16(s, ge, s, one);
}

static CHEETAH_FORCE_INLINE __m256i sub_mod_65535_256(__m256i a, __m256i b,
                                                      __m256i one) noexcept {
    const __m256i d = _mm256_sub_epi16(a, b);
    const __mmask16 lt = _mm256_cmplt_epu16_mask(a, b);
    return _mm256_mask_sub_epi16(d, lt, d, one);
}

static CHEETAH_FORCE_INLINE void fwht_bfly_mod65535_256(__m256i& a, __m256i& b,
                                                        __m256i all_ones, __m256i one) noexcept {
    const __m256i add_out = add_mod_65535_256(a, b, all_ones, one);
    const __m256i sub_out = sub_mod_65535_256(a, b, one);
    a = add_out;
    b = sub_out;
}

static CHEETAH_FORCE_INLINE __m512i canon_mod_65535_512(__m512i v, __m512i all_ones) noexcept {
    return _mm512_maskz_mov_epi16(_mm512_cmpneq_epi16_mask(v, all_ones), v);
}

static CHEETAH_FORCE_INLINE __m512i add_mod_65535_512(__m512i a, __m512i b,
                                                      __m512i all_ones, __m512i one) noexcept {
    const __m512i s = _mm512_add_epi16(a, b);
    const __mmask32 ge = _mm512_cmpeq_epi16_mask(_mm512_adds_epu16(a, b), all_ones);
    return _mm512_mask_add_epi16(s, ge, s, one);
}

static CHEETAH_FORCE_INLINE __m512i sub_mod_65535_512(__m512i a, __m512i b,
                                                      __m512i one) noexcept {
    const __m512i d = _mm512_sub_epi16(a, b);
    const __mmask32 lt = _mm512_cmplt_epu16_mask(a, b);
    return _mm512_mask_sub_epi16(d, lt, d, one);
}

static CHEETAH_FORCE_INLINE void fwht_bfly_mod65535_512(__m512i& a, __m512i& b,
                                                        __m512i all_ones, __m512i one) noexcept {
    const __m512i add_out = add_mod_65535_512(a, b, all_ones, one);
    const __m512i sub_out = sub_mod_65535_512(a, b, one);
    a = add_out;
    b = sub_out;
}

alignas(64) constexpr uint8_t kFwhtShuf64[64] = {
    0,1, 4,5, 8,9, 12,13, 2,3, 6,7, 10,11, 14,15,
    0,1, 4,5, 8,9, 12,13, 2,3, 6,7, 10,11, 14,15,
    0,1, 4,5, 8,9, 12,13, 2,3, 6,7, 10,11, 14,15,
    0,1, 4,5, 8,9, 12,13, 2,3, 6,7, 10,11, 14,15,
};

// Fused 5-stage (dist = 1, 2, 4, 8, 16) mod-65535 FWHT on 32 u16 lanes (for n == 32).
static CHEETAH_FORCE_INLINE void fwht_r32_fused_mod65535(__m256i& v0, __m256i& v1,
                                                         __m256i shuf, __m256i all_ones,
                                                         __m256i one) noexcept {
    __m256i p0 = _mm256_shuffle_epi8(v0, shuf);
    __m256i p1 = _mm256_shuffle_epi8(v1, shuf);
    __m256i a = _mm256_unpacklo_epi64(p0, p1);
    __m256i b = _mm256_unpackhi_epi64(p0, p1);
    fwht_bfly_mod65535_256(a, b, all_ones, one);

    p0 = _mm256_shuffle_epi8(a, shuf);
    p1 = _mm256_shuffle_epi8(b, shuf);
    a = _mm256_unpacklo_epi64(p0, p1);
    b = _mm256_unpackhi_epi64(p0, p1);
    fwht_bfly_mod65535_256(a, b, all_ones, one);

    p0 = _mm256_shuffle_epi8(a, shuf);
    p1 = _mm256_shuffle_epi8(b, shuf);
    a = _mm256_unpacklo_epi64(p0, p1);
    b = _mm256_unpackhi_epi64(p0, p1);
    fwht_bfly_mod65535_256(a, b, all_ones, one);

    p0 = _mm256_shuffle_epi8(a, shuf);
    p1 = _mm256_shuffle_epi8(b, shuf);
    v0 = _mm256_unpacklo_epi64(p0, p1);
    v1 = _mm256_unpackhi_epi64(p0, p1);

    __m256i t0 = _mm256_permute2x128_si256(v0, v1, 0x20);
    __m256i t1 = _mm256_permute2x128_si256(v0, v1, 0x31);
    fwht_bfly_mod65535_256(t0, t1, all_ones, one);
    v0 = _mm256_permute2x128_si256(t0, t1, 0x20);
    v1 = _mm256_permute2x128_si256(t0, t1, 0x31);

    fwht_bfly_mod65535_256(v0, v1, all_ones, one);
}

// Fused 6-stage (dist = 1, 2, 4, 8, 16, 32) mod-65535 FWHT on 64 u16 lanes (2 ZMMs).
static CHEETAH_FORCE_INLINE void fwht_r64_fused_mod65535(__m512i& v0, __m512i& v1,
                                                         __m512i shuf, __m512i all_ones,
                                                         __m512i one) noexcept {
    // Stage dist = 1
    __m512i p0 = _mm512_shuffle_epi8(v0, shuf);
    __m512i p1 = _mm512_shuffle_epi8(v1, shuf);
    __m512i a = _mm512_unpacklo_epi64(p0, p1);
    __m512i b = _mm512_unpackhi_epi64(p0, p1);
    fwht_bfly_mod65535_512(a, b, all_ones, one);

    // Stage dist = 2
    p0 = _mm512_shuffle_epi8(a, shuf);
    p1 = _mm512_shuffle_epi8(b, shuf);
    a = _mm512_unpacklo_epi64(p0, p1);
    b = _mm512_unpackhi_epi64(p0, p1);
    fwht_bfly_mod65535_512(a, b, all_ones, one);

    // Stage dist = 4
    p0 = _mm512_shuffle_epi8(a, shuf);
    p1 = _mm512_shuffle_epi8(b, shuf);
    a = _mm512_unpacklo_epi64(p0, p1);
    b = _mm512_unpackhi_epi64(p0, p1);
    fwht_bfly_mod65535_512(a, b, all_ones, one);

    // Restore intra-128b-lane canonical order: v0 = [0..31], v1 = [32..63]
    p0 = _mm512_shuffle_epi8(a, shuf);
    p1 = _mm512_shuffle_epi8(b, shuf);
    v0 = _mm512_unpacklo_epi64(p0, p1);
    v1 = _mm512_unpackhi_epi64(p0, p1);

    // Stage dist = 8 (cross-128b lanes): t0=[A0,A2,B0,B2], t1=[A1,A3,B1,B3]
    __m512i t0 = _mm512_shuffle_i32x4(v0, v1, 0x88);
    __m512i t1 = _mm512_shuffle_i32x4(v0, v1, 0xDD);
    fwht_bfly_mod65535_512(t0, t1, all_ones, one);

    // Stage dist = 16: u0=[X0,Y0,X1,Y1], u1=[X2,Y2,X3,Y3]
    __m512i u0 = _mm512_shuffle_i32x4(t0, t1, 0x88);
    __m512i u1 = _mm512_shuffle_i32x4(t0, t1, 0xDD);
    fwht_bfly_mod65535_512(u0, u1, all_ones, one);

    // Stage dist = 32: restores canonical v0=[P0,P1,P2,P3], v1=[Q0,Q1,Q2,Q3]
    v0 = _mm512_shuffle_i32x4(u0, u1, 0x88);
    v1 = _mm512_shuffle_i32x4(u0, u1, 0xDD);
    fwht_bfly_mod65535_512(v0, v1, all_ones, one);
}

static inline void fwht_stages_from_64(uint16_t* data, uint32_t n, uint32_t start_dist,
                                       __m512i all_ones, __m512i one) noexcept {
    uint32_t dist = start_dist;
    for (; (dist << 2u) <= n; dist <<= 2u) {
        const uint32_t d1 = dist;
        const uint32_t d2 = dist << 1u;
        const uint32_t d3 = d1 + d2;
        const uint32_t step = dist << 2u;
        for (uint32_t base = 0u; base < n; base += step) {
            uint16_t* p0 = data + base;
            uint16_t* p1 = p0 + d1;
            uint16_t* p2 = p0 + d2;
            uint16_t* p3 = p0 + d3;
            for (uint32_t j = 0u; j < d1; j += 32u) {
                __m512i a = loadu512(p0 + j);
                __m512i b = loadu512(p1 + j);
                __m512i c = loadu512(p2 + j);
                __m512i d = loadu512(p3 + j);
                fwht_bfly_mod65535_512(a, b, all_ones, one);
                fwht_bfly_mod65535_512(c, d, all_ones, one);
                fwht_bfly_mod65535_512(a, c, all_ones, one);
                fwht_bfly_mod65535_512(b, d, all_ones, one);
                storeu512(p0 + j, a);
                storeu512(p1 + j, b);
                storeu512(p2 + j, c);
                storeu512(p3 + j, d);
            }
        }
    }
    for (; dist < n; dist <<= 1u) {
        const uint32_t step = dist << 1u;
        for (uint32_t base = 0u; base < n; base += step) {
            uint16_t* pa = data + base;
            uint16_t* pb = pa + dist;
            for (uint32_t j = 0u; j < dist; j += 64u) {
                __m512i a0 = loadu512(pa + j);
                __m512i b0 = loadu512(pb + j);
                __m512i a1 = loadu512(pa + j + 32u);
                __m512i b1 = loadu512(pb + j + 32u);
                fwht_bfly_mod65535_512(a0, b0, all_ones, one);
                fwht_bfly_mod65535_512(a1, b1, all_ones, one);
                storeu512(pa + j, a0);
                storeu512(pb + j, b0);
                storeu512(pa + j + 32u, a1);
                storeu512(pb + j + 32u, b1);
            }
        }
    }
}

struct XorPerm32Table {
    alignas(64) uint16_t rows[32][32]{};
    constexpr XorPerm32Table() noexcept {
        for (uint32_t e = 0; e < 32u; ++e) {
            for (uint32_t j = 0; j < 32u; ++j) {
                rows[e][j] = static_cast<uint16_t>(j ^ e);
            }
        }
    }
};

struct XorPerm16Table {
    alignas(32) uint16_t rows[16][16]{};
    constexpr XorPerm16Table() noexcept {
        for (uint32_t e = 0; e < 16u; ++e) {
            for (uint32_t j = 0; j < 16u; ++j) {
                rows[e][j] = static_cast<uint16_t>(j ^ e);
            }
        }
    }
};

constexpr XorPerm32Table kXorPerm32{};
constexpr XorPerm16Table kXorPerm16{};

// ============================================================================
// 512-bit Planar GF(2^16) Tower Primitives (2 x 64B Wire Packets = 64 Symbols)
// ============================================================================

struct PlanarVec64 {
    __m512i lo;  // [lo0 (32B) | lo1 (32B)]
    __m512i hi;  // [hi0 (32B) | hi1 (32B)]
};

static CHEETAH_FORCE_INLINE PlanarVec64 load_planar_128B(const uint8_t* ptr) noexcept {
    const __m512i p0 = loadu512(ptr);
    const __m512i p1 = loadu512(ptr + 64);
    return PlanarVec64{
        _mm512_shuffle_i64x2(p0, p1, 0x44),
        _mm512_shuffle_i64x2(p0, p1, 0xEE),
    };
}

static CHEETAH_FORCE_INLINE void store_planar_128B(uint8_t* ptr, PlanarVec64 v) noexcept {
    storeu512(ptr, _mm512_shuffle_i64x2(v.lo, v.hi, 0x44));
    storeu512(ptr + 64, _mm512_shuffle_i64x2(v.lo, v.hi, 0xEE));
}

static CHEETAH_FORCE_INLINE void stream_planar_128B(uint8_t* ptr, PlanarVec64 v) noexcept {
    stream512(ptr, _mm512_shuffle_i64x2(v.lo, v.hi, 0x44));
    stream512(ptr + 64, _mm512_shuffle_i64x2(v.lo, v.hi, 0xEE));
}

static CHEETAH_FORCE_INLINE void xor_store_planar_128B(uint8_t* ptr, PlanarVec64 v) noexcept {
    const __m512i o0 = _mm512_shuffle_i64x2(v.lo, v.hi, 0x44);
    const __m512i o1 = _mm512_shuffle_i64x2(v.lo, v.hi, 0xEE);
    storeu512(ptr, _mm512_xor_si512(loadu512(ptr), o0));
    storeu512(ptr + 64, _mm512_xor_si512(loadu512(ptr + 64), o1));
}

static CHEETAH_FORCE_INLINE PlanarVec64 tower_xor_512(PlanarVec64 a, PlanarVec64 b) noexcept {
    return PlanarVec64{_mm512_xor_si512(a.lo, b.lo), _mm512_xor_si512(a.hi, b.hi)};
}

template <TwiddleKind Kind>
static CHEETAH_FORCE_INLINE PlanarVec64 tower_mul_twiddle_512(
    PlanarVec64 a, __m512i vk0, __m512i vk1, __m512i vk2) noexcept {
    static_assert(Kind != TwiddleKind::Zero && Kind != TwiddleKind::One &&
                  Kind != TwiddleKind::Subfield && Kind != TwiddleKind::General,
                  "Zero/One/Subfield/General are handled by dedicated non-template fastpaths");
    if constexpr (Kind == TwiddleKind::ImaginaryUnitW1) {
        return PlanarVec64{gf256_mul_m512(a.hi, vk1), _mm512_xor_si512(a.lo, a.hi)};
    } else if constexpr (Kind == TwiddleKind::ImaginaryUnitK1) {
        const __m512i s = _mm512_xor_si512(a.lo, a.hi);
        return PlanarVec64{a.hi, gf256_mul_m512(s, vk2)};
    } else if constexpr (Kind == TwiddleKind::Imaginary) {
        const __m512i s = _mm512_xor_si512(a.lo, a.hi);
        return PlanarVec64{gf256_mul_m512(a.hi, vk1), gf256_mul_m512(s, vk2)};
    } else if constexpr (Kind == TwiddleKind::DiagonalUnit) {
        const __m512i p1 = gf256_mul_m512(a.hi, vk1);
        return PlanarVec64{_mm512_xor_si512(a.lo, p1), a.lo};
    } else if constexpr (Kind == TwiddleKind::DiagonalUnitK1) {
        const __m512i p0 = gf256_mul_m512(a.lo, vk0);
        return PlanarVec64{_mm512_xor_si512(p0, a.hi), p0};
    } else if constexpr (Kind == TwiddleKind::Diagonal) {
        const __m512i p0 = gf256_mul_m512(a.lo, vk0);
        const __m512i p1 = gf256_mul_m512(a.hi, vk1);
        return PlanarVec64{_mm512_xor_si512(p0, p1), p0};
    } else if constexpr (Kind == TwiddleKind::UnitK0K1) {
        const __m512i s = _mm512_xor_si512(a.lo, a.hi);
        const __m512i p2 = gf256_mul_m512(s, vk2);
        return PlanarVec64{s, _mm512_xor_si512(a.lo, p2)};
    } else if constexpr (Kind == TwiddleKind::UnitK1K2) {
        const __m512i p0 = gf256_mul_m512(a.lo, vk0);
        const __m512i c0 = _mm512_xor_si512(p0, a.hi);
        return PlanarVec64{c0, _mm512_xor_si512(c0, a.lo)};
    } else if constexpr (Kind == TwiddleKind::UnitK0) {
        const __m512i s = _mm512_xor_si512(a.lo, a.hi);
        const __m512i p1 = gf256_mul_m512(a.hi, vk1);
        const __m512i p2 = gf256_mul_m512(s, vk2);
        return PlanarVec64{_mm512_xor_si512(a.lo, p1), _mm512_xor_si512(a.lo, p2)};
    } else if constexpr (Kind == TwiddleKind::UnitK1) {
        const __m512i s = _mm512_xor_si512(a.lo, a.hi);
        const __m512i p0 = gf256_mul_m512(a.lo, vk0);
        const __m512i p2 = gf256_mul_m512(s, vk2);
        return PlanarVec64{_mm512_xor_si512(p0, a.hi), _mm512_xor_si512(p0, p2)};
    } else {
        static_assert(Kind == TwiddleKind::UnitK2);
        const __m512i s = _mm512_xor_si512(a.lo, a.hi);
        const __m512i p0 = gf256_mul_m512(a.lo, vk0);
        const __m512i p1 = gf256_mul_m512(a.hi, vk1);
        return PlanarVec64{_mm512_xor_si512(p0, p1), _mm512_xor_si512(p0, s)};
    }
}

// Fused Karatsuba MAC with vpternlogd (0x96): acc ^= x * tw.
static CHEETAH_FORCE_INLINE void tower_mul_xor_512(
    PlanarVec64& acc, PlanarVec64 x, __m512i vk0, __m512i vk1, __m512i vk2) noexcept {
    const __m512i s = _mm512_xor_si512(x.lo, x.hi);
    const __m512i p0 = gf256_mul_m512(x.lo, vk0);
    const __m512i p1 = gf256_mul_m512(x.hi, vk1);
    const __m512i p2 = gf256_mul_m512(s, vk2);
    acc.lo = xor3_512(acc.lo, p0, p1);
    acc.hi = xor3_512(acc.hi, p0, p2);
}

// Fused Karatsuba MAC reusing precomputed sx = x.lo ^ x.hi across multiple outputs.
static CHEETAH_FORCE_INLINE void tower_mul_xor_presum_512(
    PlanarVec64& acc, PlanarVec64 x, __m512i sx, __m512i vk0, __m512i vk1, __m512i vk2) noexcept {
    const __m512i p0 = gf256_mul_m512(x.lo, vk0);
    const __m512i p1 = gf256_mul_m512(x.hi, vk1);
    const __m512i p2 = gf256_mul_m512(sx, vk2);
    acc.lo = xor3_512(acc.lo, p0, p1);
    acc.hi = xor3_512(acc.hi, p0, p2);
}

// EVEX 256-bit fused Karatsuba MAC for 64B tail packets (32 YMMs, 0 spills).
static CHEETAH_FORCE_INLINE void tower_mul_xor_256(
    PlanarVec32& acc, PlanarVec32 x, __m256i vk0, __m256i vk1, __m256i vk2) noexcept {
    const __m256i s = _mm256_xor_si256(x.lo, x.hi);
    const __m256i p0 = gf256_mul_m256(x.lo, vk0);
    const __m256i p1 = gf256_mul_m256(x.hi, vk1);
    const __m256i p2 = gf256_mul_m256(s, vk2);
    acc.lo = xor3_256(acc.lo, p0, p1);
    acc.hi = xor3_256(acc.hi, p0, p2);
}

static CHEETAH_FORCE_INLINE void tower_mul_xor_presum_256(
    PlanarVec32& acc, PlanarVec32 x, __m256i sx, __m256i vk0, __m256i vk1, __m256i vk2) noexcept {
    const __m256i p0 = gf256_mul_m256(x.lo, vk0);
    const __m256i p1 = gf256_mul_m256(x.hi, vk1);
    const __m256i p2 = gf256_mul_m256(sx, vk2);
    acc.lo = xor3_256(acc.lo, p0, p1);
    acc.hi = xor3_256(acc.hi, p0, p2);
}

alignas(64) constexpr uint8_t kDeinterleaveShuf64[64] = {
    0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
    0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
    0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
    0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
};

alignas(64) constexpr uint8_t kInterleaveShuf64[64] = {
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
};

alignas(64) constexpr uint64_t kPlanarPermQ[8] = {0, 4, 2, 6, 1, 5, 3, 7};

}  // namespace

// ============================================================================
// Group 1: Locator / FWHT / Mask Kernels (11 Functions)
// ============================================================================

CHEETAH_NOINLINE void fwht_mod_65535_avx2(uint16_t* data, uint32_t n) noexcept {
    if (n == 0u) return;
    if (n == 1u) {
        data[0] = canon_mod_65535_s(data[0]);
        return;
    }
    if (n < 16u) {
        for (uint32_t i = 0; i < n; ++i) {
            data[i] = canon_mod_65535_s(data[i]);
        }
        for (uint32_t dist = 1u; dist < n; dist <<= 1) {
            const uint32_t step = dist << 1;
            for (uint32_t base = 0; base < n; base += step) {
                for (uint32_t j = 0; j < dist; ++j) {
                    const uint32_t a = data[base + j];
                    const uint32_t b = data[base + j + dist];
                    data[base + j] = add_mod_65535_s(a, b);
                    data[base + j + dist] = sub_mod_65535_s(a, b);
                }
            }
        }
        return;
    }
    if (n == 16u) {
        const __m128i shuf128 = _mm_load_si128(reinterpret_cast<const __m128i*>(kFwhtShuf64));
        const __m128i all_ones128 = _mm_set1_epi16(-1);
        const __m128i one128 = _mm_set1_epi16(1);
        __m128i v0 = canon_mod_65535_128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(data)), all_ones128);
        __m128i v1 = canon_mod_65535_128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 8)), all_ones128);
        __m128i p0 = _mm_shuffle_epi8(v0, shuf128);
        __m128i p1 = _mm_shuffle_epi8(v1, shuf128);
        __m128i a = _mm_unpacklo_epi64(p0, p1);
        __m128i b = _mm_unpackhi_epi64(p0, p1);
        fwht_bfly_mod65535_128(a, b, all_ones128, one128);
        p0 = _mm_shuffle_epi8(a, shuf128);
        p1 = _mm_shuffle_epi8(b, shuf128);
        a = _mm_unpacklo_epi64(p0, p1);
        b = _mm_unpackhi_epi64(p0, p1);
        fwht_bfly_mod65535_128(a, b, all_ones128, one128);
        p0 = _mm_shuffle_epi8(a, shuf128);
        p1 = _mm_shuffle_epi8(b, shuf128);
        a = _mm_unpacklo_epi64(p0, p1);
        b = _mm_unpackhi_epi64(p0, p1);
        fwht_bfly_mod65535_128(a, b, all_ones128, one128);
        p0 = _mm_shuffle_epi8(a, shuf128);
        p1 = _mm_shuffle_epi8(b, shuf128);
        v0 = _mm_unpacklo_epi64(p0, p1);
        v1 = _mm_unpackhi_epi64(p0, p1);
        fwht_bfly_mod65535_128(v0, v1, all_ones128, one128);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(data), v0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(data + 8), v1);
        return;
    }
    if (n == 32u) {
        const __m256i all_ones = _mm256_set1_epi16(-1);
        const __m256i one = _mm256_set1_epi16(1);
        const __m256i shuf = _mm256_load_si256(reinterpret_cast<const __m256i*>(kFwhtShuf64));
        __m256i v0 = canon_mod_65535_256(loadu256(data), all_ones);
        __m256i v1 = canon_mod_65535_256(loadu256(data + 16u), all_ones);
        fwht_r32_fused_mod65535(v0, v1, shuf, all_ones, one);
        storeu256(data, v0);
        storeu256(data + 16u, v1);
        return;
    }

    const __m512i all_ones = _mm512_set1_epi16(-1);
    const __m512i one = _mm512_set1_epi16(1);
    const __m512i shuf = _mm512_load_si512(kFwhtShuf64);
    const uint32_t tile_n = (n < 4096u) ? n : 4096u;
    for (uint32_t t_base = 0; t_base < n; t_base += tile_n) {
        uint16_t* tile = data + t_base;
        for (uint32_t base = 0; base < tile_n; base += 64u) {
            __m512i v0 = canon_mod_65535_512(loadu512(tile + base), all_ones);
            __m512i v1 = canon_mod_65535_512(loadu512(tile + base + 32u), all_ones);
            fwht_r64_fused_mod65535(v0, v1, shuf, all_ones, one);
            storeu512(tile + base, v0);
            storeu512(tile + base + 32u, v1);
        }
        if (tile_n > 64u) {
            fwht_stages_from_64(tile, tile_n, 64u, all_ones, one);
        }
    }
    if (n > tile_n) {
        fwht_stages_from_64(data, n, tile_n, all_ones, one);
    }
}

CHEETAH_NOINLINE void fwht_mod_65535_from_u8_avx2(const uint8_t* __restrict erased,
                                                  uint16_t* __restrict dst,
                                                  uint32_t n) noexcept {
    if (n == 0u) return;
    if (n < 32u) {
        for (uint32_t i = 0; i < n; ++i) {
            dst[i] = (erased[i] != 0u) ? uint16_t{1} : uint16_t{0};
        }
        fwht_mod_65535_avx2(dst, n);
        return;
    }
    if (n == 32u) {
        const __m256i e = loadu256(erased);
        const __mmask32 nz = _mm256_test_epi8_mask(e, e);
        if (nz == 0u) {
            storeu512(dst, _mm512_setzero_si512());
            return;
        }
        const __m256i all_ones = _mm256_set1_epi16(-1);
        const __m256i one = _mm256_set1_epi16(1);
        const __m256i shuf = _mm256_load_si256(reinterpret_cast<const __m256i*>(kFwhtShuf64));
        __m256i v0 = _mm256_maskz_mov_epi16(static_cast<__mmask16>(nz), one);
        __m256i v1 = _mm256_maskz_mov_epi16(static_cast<__mmask16>(nz >> 16u), one);
        fwht_r32_fused_mod65535(v0, v1, shuf, all_ones, one);
        storeu256(dst, v0);
        storeu256(dst + 16u, v1);
        return;
    }

    const __m512i zero = _mm512_setzero_si512();
    const __m512i all_ones = _mm512_set1_epi16(-1);
    const __m512i one = _mm512_set1_epi16(1);
    const __m512i shuf = _mm512_load_si512(kFwhtShuf64);
    const uint32_t tile_n = (n < 4096u) ? n : 4096u;
    uint64_t nz_mask = 0u;
    uint32_t t_idx = 0u;
    for (uint32_t t_base = 0; t_base < n; t_base += tile_n, ++t_idx) {
        uint16_t* tile = dst + t_base;
        bool any_nz = false;
        for (uint32_t base = 0; base < tile_n; base += 64u) {
            const __m512i e = loadu512(erased + t_base + base);
            const uint64_t nz = static_cast<uint64_t>(_mm512_test_epi8_mask(e, e));
            if (nz == 0u) {
                storeu512(tile + base, zero);
                storeu512(tile + base + 32u, zero);
            } else {
                any_nz = true;
                __m512i v0 = _mm512_maskz_mov_epi16(static_cast<__mmask32>(nz), one);
                __m512i v1 = _mm512_maskz_mov_epi16(static_cast<__mmask32>(nz >> 32u), one);
                fwht_r64_fused_mod65535(v0, v1, shuf, all_ones, one);
                storeu512(tile + base, v0);
                storeu512(tile + base + 32u, v1);
            }
        }
        if (any_nz) {
            if (t_idx < 64u) {
                nz_mask |= (uint64_t{1} << t_idx);
            }
            if (tile_n > 64u) {
                fwht_stages_from_64(tile, tile_n, 64u, all_ones, one);
            }
        }
    }
    if (n > tile_n) {
        if (n <= 65536u) {
            uint32_t block_tiles = 1u;
            for (uint32_t dist = tile_n; dist < n; dist <<= 1, block_tiles <<= 1) {
                const uint32_t step = dist << 1;
                const uint64_t span_mask = (uint64_t{1} << (block_tiles << 1)) - 1u;
                uint32_t base_tile = 0u;
                for (uint32_t base = 0; base < n; base += step, base_tile += (block_tiles << 1)) {
                    const uint64_t pair_bits = (nz_mask >> base_tile) & span_mask;
                    if (pair_bits == 0u) continue;
                    uint16_t* pa = dst + base;
                    uint16_t* pb = pa + dist;
                    for (uint32_t j = 0; j < dist; j += 64u) {
                        __m512i a0 = loadu512(pa + j);
                        __m512i b0 = loadu512(pb + j);
                        __m512i a1 = loadu512(pa + j + 32u);
                        __m512i b1 = loadu512(pb + j + 32u);
                        fwht_bfly_mod65535_512(a0, b0, all_ones, one);
                        fwht_bfly_mod65535_512(a1, b1, all_ones, one);
                        storeu512(pa + j, a0);
                        storeu512(pb + j, b0);
                        storeu512(pa + j + 32u, a1);
                        storeu512(pb + j + 32u, b1);
                    }
                    nz_mask |= (span_mask << base_tile);
                }
            }
        } else {
            fwht_stages_from_64(dst, n, tile_n, all_ones, one);
        }
    }
}

CHEETAH_NOINLINE void mul_mod_65535_array_avx2(uint16_t* __restrict dst,
                                               const uint16_t* __restrict rhs,
                                               uint32_t n) noexcept {
    const __m512i all_ones = _mm512_set1_epi16(-1);
    const __m512i one = _mm512_set1_epi16(1);
    uint32_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        const __m512i a = loadu512(dst + i);
        const __m512i b = loadu512(rhs + i);
        const __m512i lo = _mm512_mullo_epi16(a, b);
        const __m512i hi = _mm512_mulhi_epu16(a, b);
        const __m512i lo_red = canon_mod_65535_512(lo, all_ones);
        storeu512(dst + i, add_mod_65535_512(lo_red, hi, all_ones, one));
    }
    if (i + 16u <= n) {
        const __m256i all_ones256 = _mm512_castsi512_si256(all_ones);
        const __m256i one256 = _mm512_castsi512_si256(one);
        const __m256i a = loadu256(dst + i);
        const __m256i b = loadu256(rhs + i);
        const __m256i lo = _mm256_mullo_epi16(a, b);
        const __m256i hi = _mm256_mulhi_epu16(a, b);
        const __m256i lo_red = canon_mod_65535_256(lo, all_ones256);
        storeu256(dst + i, add_mod_65535_256(lo_red, hi, all_ones256, one256));
        i += 16u;
    }
    for (; i < n; ++i) {
        dst[i] = mul_mod_65535_s(dst[i], rhs[i]);
    }
}

CHEETAH_NOINLINE void add_subspace_log_xor_avx2(uint16_t* __restrict dst,
                                                const uint16_t* __restrict subspace_log,
                                                uint32_t out_len,
                                                const uint32_t* __restrict erasures,
                                                uint32_t num_e,
                                                bool init_zero) noexcept {
    const __m512i all_ones = _mm512_set1_epi16(-1);
    const __m512i one = _mm512_set1_epi16(1);
    uint32_t base = 0u;
    for (; base + 32u <= out_len; base += 32u) {
        __m512i acc = init_zero ? _mm512_setzero_si512()
                                : canon_mod_65535_512(loadu512(dst + base), all_ones);
        for (uint32_t m = 0; m < num_e; ++m) {
            const uint32_t e = erasures[m];
            const uint32_t e_hi = e & ~31u;
            const uint32_t e_lo = e & 31u;
            __m512i v = canon_mod_65535_512(loadu512(subspace_log + (base ^ e_hi)), all_ones);
            if (e_lo != 0u) {
                v = _mm512_permutexvar_epi16(_mm512_load_si512(kXorPerm32.rows[e_lo]), v);
            }
            acc = add_mod_65535_512(acc, v, all_ones, one);
        }
        storeu512(dst + base, acc);
    }
    if (base + 16u <= out_len) {
        const __m256i all_ones256 = _mm512_castsi512_si256(all_ones);
        const __m256i one256 = _mm512_castsi512_si256(one);
        __m256i acc = init_zero ? _mm256_setzero_si256()
                                : canon_mod_65535_256(loadu256(dst + base), all_ones256);
        for (uint32_t m = 0; m < num_e; ++m) {
            const uint32_t e = erasures[m];
            const uint32_t e_hi = e & ~15u;
            const uint32_t e_lo = e & 15u;
            __m256i v = canon_mod_65535_256(loadu256(subspace_log + (base ^ e_hi)), all_ones256);
            if (e_lo != 0u) {
                const __m256i perm = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(kXorPerm16.rows[e_lo]));
                v = _mm256_permutexvar_epi16(perm, v);
            }
            acc = add_mod_65535_256(acc, v, all_ones256, one256);
        }
        storeu256(dst + base, acc);
        base += 16u;
    }
    for (uint32_t i = base; i < out_len; ++i) {
        uint32_t acc = init_zero ? 0u : canon_mod_65535_s(dst[i]);
        for (uint32_t m = 0; m < num_e; ++m) {
            acc = add_mod_65535_s(acc, subspace_log[i ^ erasures[m]]);
        }
        dst[i] = static_cast<uint16_t>(acc);
    }
}

CHEETAH_NOINLINE void add_subspace_log_signed_xor_avx2(uint16_t* __restrict dst,
                                                       const uint16_t* __restrict subspace_log,
                                                       uint32_t base_offset,
                                                       uint32_t out_len,
                                                       const uint32_t* __restrict pos_e,
                                                       uint32_t num_pos,
                                                       const uint32_t* __restrict neg_e,
                                                       uint32_t num_neg,
                                                       bool init_zero) noexcept {
    uint32_t i = 0u;
    while (i < out_len && ((base_offset + i) & 15u) != 0u) {
        uint32_t acc = init_zero ? 0u : canon_mod_65535_s(dst[i]);
        const uint32_t idx = base_offset + i;
        for (uint32_t m = 0; m < num_pos; ++m) {
            acc = add_mod_65535_s(acc, subspace_log[idx ^ pos_e[m]]);
        }
        for (uint32_t m = 0; m < num_neg; ++m) {
            acc = sub_mod_65535_s(acc, subspace_log[idx ^ neg_e[m]]);
        }
        dst[i] = static_cast<uint16_t>(acc);
        ++i;
    }

    const __m512i all_ones = _mm512_set1_epi16(-1);
    const __m512i one = _mm512_set1_epi16(1);
    const __m256i all_ones256 = _mm512_castsi512_si256(all_ones);
    const __m256i one256 = _mm512_castsi512_si256(one);

    auto do_ymm_16 = [&](uint32_t off) noexcept {
        const uint32_t gbase = base_offset + off;
        __m256i acc = init_zero ? _mm256_setzero_si256()
                                : canon_mod_65535_256(loadu256(dst + off), all_ones256);
        for (uint32_t m = 0; m < num_pos; ++m) {
            const uint32_t e = pos_e[m];
            const uint32_t e_hi = e & ~15u;
            const uint32_t e_lo = e & 15u;
            __m256i v = canon_mod_65535_256(loadu256(subspace_log + (gbase ^ e_hi)), all_ones256);
            if (e_lo != 0u) {
                v = _mm256_permutexvar_epi16(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(kXorPerm16.rows[e_lo])), v);
            }
            acc = add_mod_65535_256(acc, v, all_ones256, one256);
        }
        for (uint32_t m = 0; m < num_neg; ++m) {
            const uint32_t e = neg_e[m];
            const uint32_t e_hi = e & ~15u;
            const uint32_t e_lo = e & 15u;
            __m256i v = canon_mod_65535_256(loadu256(subspace_log + (gbase ^ e_hi)), all_ones256);
            if (e_lo != 0u) {
                v = _mm256_permutexvar_epi16(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(kXorPerm16.rows[e_lo])), v);
            }
            acc = sub_mod_65535_256(acc, v, one256);
        }
        storeu256(dst + off, acc);
    };

    if (i + 16u <= out_len && ((base_offset + i) & 31u) != 0u) {
        do_ymm_16(i);
        i += 16u;
    }
    for (; i + 32u <= out_len; i += 32u) {
        const uint32_t gbase = base_offset + i;
        __m512i acc = init_zero ? _mm512_setzero_si512()
                                : canon_mod_65535_512(loadu512(dst + i), all_ones);
        for (uint32_t m = 0; m < num_pos; ++m) {
            const uint32_t e = pos_e[m];
            const uint32_t e_hi = e & ~31u;
            const uint32_t e_lo = e & 31u;
            __m512i v = canon_mod_65535_512(loadu512(subspace_log + (gbase ^ e_hi)), all_ones);
            if (e_lo != 0u) {
                v = _mm512_permutexvar_epi16(_mm512_load_si512(kXorPerm32.rows[e_lo]), v);
            }
            acc = add_mod_65535_512(acc, v, all_ones, one);
        }
        for (uint32_t m = 0; m < num_neg; ++m) {
            const uint32_t e = neg_e[m];
            const uint32_t e_hi = e & ~31u;
            const uint32_t e_lo = e & 31u;
            __m512i v = canon_mod_65535_512(loadu512(subspace_log + (gbase ^ e_hi)), all_ones);
            if (e_lo != 0u) {
                v = _mm512_permutexvar_epi16(_mm512_load_si512(kXorPerm32.rows[e_lo]), v);
            }
            acc = sub_mod_65535_512(acc, v, one);
        }
        storeu512(dst + i, acc);
    }
    if (i + 16u <= out_len) {
        do_ymm_16(i);
        i += 16u;
    }
    for (; i < out_len; ++i) {
        uint32_t acc = init_zero ? 0u : canon_mod_65535_s(dst[i]);
        const uint32_t idx = base_offset + i;
        for (uint32_t m = 0; m < num_pos; ++m) {
            acc = add_mod_65535_s(acc, subspace_log[idx ^ pos_e[m]]);
        }
        for (uint32_t m = 0; m < num_neg; ++m) {
            acc = sub_mod_65535_s(acc, subspace_log[idx ^ neg_e[m]]);
        }
        dst[i] = static_cast<uint16_t>(acc);
    }
}

CHEETAH_NOINLINE void splat_coset_consts_avx2(uint16_t* __restrict dst,
                                              const uint16_t* __restrict coset_const,
                                              uint32_t num_cosets,
                                              uint32_t coset_size,
                                              bool add_to_dst) noexcept {
    const __m512i all_ones = _mm512_set1_epi16(-1);
    const __m512i one = _mm512_set1_epi16(1);
    const __m256i all_ones256 = _mm512_castsi512_si256(all_ones);
    const __m256i one256 = _mm512_castsi512_si256(one);
    if (!add_to_dst) {
        for (uint32_t j = 0; j < num_cosets; ++j) {
            const uint16_t cv = canon_mod_65535_s(coset_const[j]);
            const __m512i c = _mm512_set1_epi16(static_cast<short>(cv));
            uint16_t* p = dst + static_cast<size_t>(j) * coset_size;
            uint32_t u = 0u;
            for (; u + 32u <= coset_size; u += 32u) {
                storeu512(p + u, c);
            }
            if (u + 16u <= coset_size) {
                storeu256(p + u, _mm512_castsi512_si256(c));
                u += 16u;
            }
            for (; u < coset_size; ++u) {
                p[u] = cv;
            }
        }
    } else {
        for (uint32_t j = 0; j < num_cosets; ++j) {
            const uint16_t cv = canon_mod_65535_s(coset_const[j]);
            const __m512i c = _mm512_set1_epi16(static_cast<short>(cv));
            uint16_t* p = dst + static_cast<size_t>(j) * coset_size;
            uint32_t u = 0u;
            for (; u + 32u <= coset_size; u += 32u) {
                const __m512i v = canon_mod_65535_512(loadu512(p + u), all_ones);
                storeu512(p + u, add_mod_65535_512(v, c, all_ones, one));
            }
            if (u + 16u <= coset_size) {
                const __m256i v = canon_mod_65535_256(loadu256(p + u), all_ones256);
                storeu256(p + u, add_mod_65535_256(v, _mm512_castsi512_si256(c), all_ones256, one256));
                u += 16u;
            }
            for (; u < coset_size; ++u) {
                p[u] = add_mod_65535_s(p[u], cv);
            }
        }
    }
}

CHEETAH_NOINLINE uint32_t scan_erased_cosets32_avx2(const uint8_t* __restrict erased,
                                                    uint32_t n_par,
                                                    uint8_t* __restrict coset_counts) noexcept {
    const uint32_t num_cosets = n_par >> 5u;
    uint32_t total = 0u;
    uint32_t c = 0u;
    for (; c + 2u <= num_cosets; c += 2u) {
        const __m512i v = loadu512(erased + (static_cast<size_t>(c) << 5u));
        const uint64_t m = static_cast<uint64_t>(_mm512_test_epi8_mask(v, v));
        const uint32_t nz0 = static_cast<uint32_t>(_mm_popcnt_u32(static_cast<uint32_t>(m)));
        const uint32_t nz1 = static_cast<uint32_t>(_mm_popcnt_u32(static_cast<uint32_t>(m >> 32u)));
        coset_counts[c] = static_cast<uint8_t>(nz0);
        coset_counts[c + 1u] = static_cast<uint8_t>(nz1);
        total += nz0 + nz1;
    }
    if (c < num_cosets) {
        const __m256i v = loadu256(erased + (static_cast<size_t>(c) << 5u));
        const uint32_t m = static_cast<uint32_t>(_mm256_test_epi8_mask(v, v));
        const uint32_t nz = static_cast<uint32_t>(_mm_popcnt_u32(m));
        coset_counts[c] = static_cast<uint8_t>(nz);
        total += nz;
    }
    return total;
}

CHEETAH_NOINLINE uint32_t count_nonzero_u8_avx2(const uint8_t* __restrict mask,
                                                uint32_t len,
                                                uint32_t* __restrict out_last_idx) noexcept {
    uint32_t total = 0u;
    uint32_t last_idx = 0u;
    uint32_t i = 0u;
    for (; i + 64u <= len; i += 64u) {
        const __m512i v = loadu512(mask + i);
        const uint64_t nz_mask = static_cast<uint64_t>(_mm512_test_epi8_mask(v, v));
        if (nz_mask != 0u) {
            total += popcnt64_leaf(nz_mask);
            if (out_last_idx != nullptr) {
                last_idx = i + bsr64_leaf(nz_mask);
            }
        }
    }
    if (i + 32u <= len) {
        const __m256i v = loadu256(mask + i);
        const uint32_t nz_mask = static_cast<uint32_t>(_mm256_test_epi8_mask(v, v));
        if (nz_mask != 0u) {
            total += static_cast<uint32_t>(_mm_popcnt_u32(nz_mask));
            if (out_last_idx != nullptr) {
                last_idx = i + bsr32_leaf(nz_mask);
            }
        }
        i += 32u;
    }
    for (; i < len; ++i) {
        if (mask[i] != 0u) {
            ++total;
            last_idx = i;
        }
    }
    if (out_last_idx != nullptr) *out_last_idx = last_idx;
    return total;
}

CHEETAH_NOINLINE uint32_t extract_erased_u32_avx2(const uint8_t* __restrict mask,
                                                  uint32_t len,
                                                  uint32_t* __restrict out_idx) noexcept {
    const __m512i idx_base = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i step16 = _mm512_set1_epi32(16);
    const __m512i step32 = _mm512_set1_epi32(32);
    const __m512i step48 = _mm512_set1_epi32(48);
    uint32_t cnt = 0u;
    uint32_t i = 0u;
    for (; i + 64u <= len; i += 64u) {
        const __m512i v = loadu512(mask + i);
        const uint64_t nz = static_cast<uint64_t>(_mm512_test_epi8_mask(v, v));
        if (nz == 0u) continue;
        const __m512i vi = _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(i)), idx_base);
        const __mmask16 m0 = static_cast<__mmask16>(nz);
        if (m0 != 0u) {
            _mm512_mask_compressstoreu_epi32(out_idx + cnt, m0, vi);
            cnt += static_cast<uint32_t>(_mm_popcnt_u32(m0));
        }
        const __mmask16 m1 = static_cast<__mmask16>(nz >> 16u);
        if (m1 != 0u) {
            _mm512_mask_compressstoreu_epi32(out_idx + cnt, m1, _mm512_add_epi32(vi, step16));
            cnt += static_cast<uint32_t>(_mm_popcnt_u32(m1));
        }
        const __mmask16 m2 = static_cast<__mmask16>(nz >> 32u);
        if (m2 != 0u) {
            _mm512_mask_compressstoreu_epi32(out_idx + cnt, m2, _mm512_add_epi32(vi, step32));
            cnt += static_cast<uint32_t>(_mm_popcnt_u32(m2));
        }
        const __mmask16 m3 = static_cast<__mmask16>(nz >> 48u);
        if (m3 != 0u) {
            _mm512_mask_compressstoreu_epi32(out_idx + cnt, m3, _mm512_add_epi32(vi, step48));
            cnt += static_cast<uint32_t>(_mm_popcnt_u32(m3));
        }
    }
    for (; i + 16u <= len; i += 16u) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mask + i));
        const __mmask16 m = _mm_test_epi8_mask(v, v);
        if (m != 0u) {
            const __m512i vi = _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(i)), idx_base);
            _mm512_mask_compressstoreu_epi32(out_idx + cnt, m, vi);
            cnt += static_cast<uint32_t>(_mm_popcnt_u32(m));
        }
    }
    for (; i < len; ++i) {
        if (mask[i] != 0u) out_idx[cnt++] = i;
    }
    return cnt;
}

CHEETAH_NOINLINE void lch_eval_cosets32_gfni(const uint16_t* __restrict poly,
                                             uint32_t tau,
                                             const uint32_t* __restrict coset_ids,
                                             uint32_t num_cosets,
                                             const uint16_t* const* __restrict stage_tw_raw,
                                             const uint16_t* __restrict sbar_gamma,
                                             const uint16_t* __restrict lead_s_vals,
                                             uint16_t subfield_stage_mask,
                                             uint8_t alpha,
                                             uint8_t* __restrict wc_buf64,
                                             uint8_t* __restrict out_lo,
                                             uint8_t* __restrict out_hi) noexcept {
    const uint32_t B = uint32_t{1} << tau;
    for (uint32_t u = 0; u < B; ++u) {
        const uint16_t v = poly[u];
        const uint8_t vlo = gf256_affine_eval_scalar(static_cast<uint8_t>(v & 0xFFu), kPascalIso11B11D, 0u);
        const uint8_t vhi = gf256_affine_eval_scalar(static_cast<uint8_t>(v >> 8u), kPascalIso11B11D, 0u);
        storeu256(out_lo + u * 32u, _mm256_set1_epi8(static_cast<char>(vlo)));
        storeu256(out_hi + u * 32u, _mm256_set1_epi8(static_cast<char>(vhi)));
    }
    if (lead_s_vals != nullptr) {
        for (uint32_t l = 0; l < num_cosets; ++l) {
            const uint16_t sv = lead_s_vals[l];
            out_lo[l] ^= gf256_affine_eval_scalar(static_cast<uint8_t>(sv & 0xFFu), kPascalIso11B11D, 0u);
            out_hi[l] ^= gf256_affine_eval_scalar(static_cast<uint8_t>(sv >> 8u), kPascalIso11B11D, 0u);
        }
    }

    const __m512i valpha512 = _mm512_set1_epi8(static_cast<char>(
        gf256_affine_eval_scalar(alpha, kPascalIso11B11D, 0u)));
    const __m256i valpha256 = _mm512_castsi512_si256(valpha512);
    uint8_t* wc_lo_arr = wc_buf64;
    uint8_t* wc_hi_arr = wc_buf64 + 32u;
    for (int st_i = static_cast<int>(tau) - 1; st_i >= 0; --st_i) {
        const uint32_t st = static_cast<uint32_t>(st_i);
        const uint32_t half = uint32_t{1} << st;
        const uint32_t step = half << 1;
        const uint32_t num_grps = B >> (st + 1u);
        const uint16_t* tw_row = stage_tw_raw[st];
        const uint16_t sg = sbar_gamma[st];

        for (uint32_t l = 0; l < num_cosets; ++l) {
            const uint16_t tw0 = tw_row[coset_ids[l] * num_grps];
            wc_lo_arr[l] = gf256_affine_eval_scalar(static_cast<uint8_t>(tw0 & 0xFFu), kPascalIso11B11D, 0u);
            wc_hi_arr[l] = gf256_affine_eval_scalar(static_cast<uint8_t>(tw0 >> 8u), kPascalIso11B11D, 0u);
        }
        const __m256i wc_lo = loadu256(wc_lo_arr);
        if ((subfield_stage_mask & (uint16_t{1u} << st)) != 0u) {
            if (half >= 2u) {
                const __m512i wc_lo512 = _mm512_broadcast_i64x4(wc_lo);
                for (uint32_t grp = 0; grp < num_grps; ++grp) {
                    const uint8_t dlo = gf256_affine_eval_scalar(
                        static_cast<uint8_t>((tw_row[grp] ^ sg) & 0xFFu), kPascalIso11B11D, 0u);
                    const __m512i wl = _mm512_xor_si512(wc_lo512, _mm512_set1_epi8(static_cast<char>(dlo)));
                    const uint32_t r = grp * step;
                    uint8_t* xlp = out_lo + r * 32u;
                    uint8_t* xhp = out_hi + r * 32u;
                    uint8_t* ylp = xlp + half * 32u;
                    uint8_t* yhp = xhp + half * 32u;
                    for (uint32_t off = 0; off < half; off += 2u) {
                        const __m512i xl = loadu512(xlp + off * 32u);
                        const __m512i xh = loadu512(xhp + off * 32u);
                        const __m512i yl = loadu512(ylp + off * 32u);
                        const __m512i yh = loadu512(yhp + off * 32u);
                        const __m512i pl = _mm512_gf2p8mul_epi8(yl, wl);
                        const __m512i ph = _mm512_gf2p8mul_epi8(yh, wl);
                        const __m512i nxl = _mm512_xor_si512(xl, pl);
                        const __m512i nxh = _mm512_xor_si512(xh, ph);
                        const __m512i nyl = xor3_512(xl, pl, yl);
                        const __m512i nyh = xor3_512(xh, ph, yh);
                        storeu512(xlp + off * 32u, nxl);
                        storeu512(xhp + off * 32u, nxh);
                        storeu512(ylp + off * 32u, nyl);
                        storeu512(yhp + off * 32u, nyh);
                    }
                }
            } else {
                for (uint32_t grp = 0; grp < num_grps; ++grp) {
                    const uint8_t dlo = gf256_affine_eval_scalar(
                        static_cast<uint8_t>((tw_row[grp] ^ sg) & 0xFFu), kPascalIso11B11D, 0u);
                    const __m256i wl = _mm256_xor_si256(wc_lo, _mm256_set1_epi8(static_cast<char>(dlo)));
                    const uint32_t r = grp * 2u;
                    uint8_t* xlp = out_lo + r * 32u;
                    uint8_t* xhp = out_hi + r * 32u;
                    uint8_t* ylp = xlp + 32u;
                    uint8_t* yhp = xhp + 32u;
                    const __m256i xl = loadu256(xlp);
                    const __m256i xh = loadu256(xhp);
                    const __m256i yl = loadu256(ylp);
                    const __m256i yh = loadu256(yhp);
                    const __m256i pl = _mm256_gf2p8mul_epi8(yl, wl);
                    const __m256i ph = _mm256_gf2p8mul_epi8(yh, wl);
                    storeu256(xlp, _mm256_xor_si256(xl, pl));
                    storeu256(xhp, _mm256_xor_si256(xh, ph));
                    storeu256(ylp, xor3_256(xl, pl, yl));
                    storeu256(yhp, xor3_256(xh, ph, yh));
                }
            }
        } else {
            const __m256i wc_hi = loadu256(wc_hi_arr);
            if (half >= 2u) {
                const __m512i wc_lo512 = _mm512_broadcast_i64x4(wc_lo);
                const __m512i wc_hi512 = _mm512_broadcast_i64x4(wc_hi);
                for (uint32_t grp = 0; grp < num_grps; ++grp) {
                    const uint16_t d = static_cast<uint16_t>(tw_row[grp] ^ sg);
                    const uint8_t dlo = gf256_affine_eval_scalar(static_cast<uint8_t>(d & 0xFFu), kPascalIso11B11D, 0u);
                    const uint8_t dhi = gf256_affine_eval_scalar(static_cast<uint8_t>(d >> 8u), kPascalIso11B11D, 0u);
                    const __m512i wl = _mm512_xor_si512(wc_lo512, _mm512_set1_epi8(static_cast<char>(dlo)));
                    const __m512i wh = _mm512_xor_si512(wc_hi512, _mm512_set1_epi8(static_cast<char>(dhi)));
                    const __m512i wlh = _mm512_xor_si512(wl, wh);
                    const uint32_t r = grp * step;
                    uint8_t* xlp = out_lo + r * 32u;
                    uint8_t* xhp = out_hi + r * 32u;
                    uint8_t* ylp = xlp + half * 32u;
                    uint8_t* yhp = xhp + half * 32u;
                    for (uint32_t off = 0; off < half; off += 2u) {
                        const __m512i xl = loadu512(xlp + off * 32u);
                        const __m512i xh = loadu512(xhp + off * 32u);
                        const __m512i yl = loadu512(ylp + off * 32u);
                        const __m512i yh = loadu512(yhp + off * 32u);
                        const __m512i p0 = _mm512_gf2p8mul_epi8(yl, wl);
                        const __m512i p1 = _mm512_gf2p8mul_epi8(yh, wh);
                        const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(yl, yh), wlh);
                        const __m512i p1a = _mm512_gf2p8mul_epi8(p1, valpha512);
                        const __m512i nxl = xor3_512(xl, p0, p1a);
                        const __m512i nxh = xor3_512(xh, p0, p2);
                        storeu512(xlp + off * 32u, nxl);
                        storeu512(xhp + off * 32u, nxh);
                        storeu512(ylp + off * 32u, _mm512_xor_si512(nxl, yl));
                        storeu512(yhp + off * 32u, _mm512_xor_si512(nxh, yh));
                    }
                }
            } else {
                for (uint32_t grp = 0; grp < num_grps; ++grp) {
                    const uint16_t d = static_cast<uint16_t>(tw_row[grp] ^ sg);
                    const uint8_t dlo = gf256_affine_eval_scalar(static_cast<uint8_t>(d & 0xFFu), kPascalIso11B11D, 0u);
                    const uint8_t dhi = gf256_affine_eval_scalar(static_cast<uint8_t>(d >> 8u), kPascalIso11B11D, 0u);
                    const __m256i wl = _mm256_xor_si256(wc_lo, _mm256_set1_epi8(static_cast<char>(dlo)));
                    const __m256i wh = _mm256_xor_si256(wc_hi, _mm256_set1_epi8(static_cast<char>(dhi)));
                    const __m256i wlh = _mm256_xor_si256(wl, wh);
                    const uint32_t r = grp * 2u;
                    uint8_t* xlp = out_lo + r * 32u;
                    uint8_t* xhp = out_hi + r * 32u;
                    uint8_t* ylp = xlp + 32u;
                    uint8_t* yhp = xhp + 32u;
                    const __m256i xl = loadu256(xlp);
                    const __m256i xh = loadu256(xhp);
                    const __m256i yl = loadu256(ylp);
                    const __m256i yh = loadu256(yhp);
                    const __m256i p0 = _mm256_gf2p8mul_epi8(yl, wl);
                    const __m256i p1 = _mm256_gf2p8mul_epi8(yh, wh);
                    const __m256i p2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(yl, yh), wlh);
                    const __m256i p1a = _mm256_gf2p8mul_epi8(p1, valpha256);
                    const __m256i nxl = xor3_256(xl, p0, p1a);
                    const __m256i nxh = xor3_256(xh, p0, p2);
                    storeu256(xlp, nxl);
                    storeu256(xhp, nxh);
                    storeu256(ylp, _mm256_xor_si256(nxl, yl));
                    storeu256(yhp, _mm256_xor_si256(nxh, yh));
                }
            }
        }
    }
    const __m512i viso512 = _mm512_set1_epi64(static_cast<long long>(kPascalIso11B11D));
    uint32_t u = 0u;
    for (; u + 2u <= B; u += 2u) {
        storeu512(out_lo + u * 32u, _mm512_gf2p8affine_epi64_epi8(loadu512(out_lo + u * 32u), viso512, 0));
        storeu512(out_hi + u * 32u, _mm512_gf2p8affine_epi64_epi8(loadu512(out_hi + u * 32u), viso512, 0));
    }
    if (u < B) {
        const __m256i viso256 = _mm512_castsi512_si256(viso512);
        storeu256(out_lo + u * 32u, _mm256_gf2p8affine_epi64_epi8(loadu256(out_lo + u * 32u), viso256, 0));
        storeu256(out_hi + u * 32u, _mm256_gf2p8affine_epi64_epi8(loadu256(out_hi + u * 32u), viso256, 0));
    }
}

// Single-pass 512-bit ZMM 8x8 transpose across all 32 cosets (half the loads of AVX2!).
CHEETAH_NOINLINE void transpose_cosets32_to_u16_avx2(const uint8_t* __restrict in_lo,
                                                     const uint8_t* __restrict in_hi,
                                                     uint32_t coset_size,
                                                     uint32_t num_cosets,
                                                     const uint32_t* __restrict coset_ids,
                                                     uint16_t* __restrict dst_vals) noexcept {
    if (coset_size == 0u || num_cosets == 0u) return;

    auto store_col4 = [&](__m512i col_vec, uint32_t c_off, uint32_t u_base) noexcept {
        if (c_off < num_cosets) {
            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(dst_vals + static_cast<size_t>(coset_ids[c_off]) * coset_size + u_base),
                _mm512_castsi512_si128(col_vec));
        }
        const uint32_t c8 = 8u + c_off;
        if (c8 < num_cosets) {
            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(dst_vals + static_cast<size_t>(coset_ids[c8]) * coset_size + u_base),
                _mm512_extracti32x4_epi32(col_vec, 2));
        }
        const uint32_t c16 = 16u + c_off;
        if (c16 < num_cosets) {
            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(dst_vals + static_cast<size_t>(coset_ids[c16]) * coset_size + u_base),
                _mm512_extracti32x4_epi32(col_vec, 1));
        }
        const uint32_t c24 = 24u + c_off;
        if (c24 < num_cosets) {
            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(dst_vals + static_cast<size_t>(coset_ids[c24]) * coset_size + u_base),
                _mm512_extracti32x4_epi32(col_vec, 3));
        }
    };

    for (uint32_t u = 0; u < coset_size; u += 8u) {
        const uint8_t* pl = in_lo + static_cast<size_t>(u) * 32u;
        const uint8_t* ph = in_hi + static_cast<size_t>(u) * 32u;

        auto load_row_pair = [&](size_t byte_off, __m512i& ra, __m512i& rb) noexcept {
            const __m512i l = loadu512(pl + byte_off);
            const __m512i h = loadu512(ph + byte_off);
            const __m512i ul = _mm512_unpacklo_epi8(l, h);
            const __m512i uh = _mm512_unpackhi_epi8(l, h);
            ra = _mm512_shuffle_i64x2(ul, uh, 0x44);
            rb = _mm512_shuffle_i64x2(ul, uh, 0xEE);
        };

        __m512i r0, r1, r2, r3, r4, r5, r6, r7;
        load_row_pair(0u, r0, r1);
        load_row_pair(64u, r2, r3);
        load_row_pair(128u, r4, r5);
        load_row_pair(192u, r6, r7);

        {
            const __m512i t0 = _mm512_unpacklo_epi16(r0, r1);
            const __m512i t2 = _mm512_unpacklo_epi16(r2, r3);
            const __m512i t4 = _mm512_unpacklo_epi16(r4, r5);
            const __m512i t6 = _mm512_unpacklo_epi16(r6, r7);
            const __m512i s0 = _mm512_unpacklo_epi32(t0, t2);
            const __m512i s1 = _mm512_unpackhi_epi32(t0, t2);
            const __m512i s4 = _mm512_unpacklo_epi32(t4, t6);
            const __m512i s5 = _mm512_unpackhi_epi32(t4, t6);
            store_col4(_mm512_unpacklo_epi64(s0, s4), 0u, u);
            store_col4(_mm512_unpackhi_epi64(s0, s4), 1u, u);
            store_col4(_mm512_unpacklo_epi64(s1, s5), 2u, u);
            store_col4(_mm512_unpackhi_epi64(s1, s5), 3u, u);
        }
        {
            const __m512i t1 = _mm512_unpackhi_epi16(r0, r1);
            const __m512i t3 = _mm512_unpackhi_epi16(r2, r3);
            const __m512i t5 = _mm512_unpackhi_epi16(r4, r5);
            const __m512i t7 = _mm512_unpackhi_epi16(r6, r7);
            const __m512i s2 = _mm512_unpacklo_epi32(t1, t3);
            const __m512i s3 = _mm512_unpackhi_epi32(t1, t3);
            const __m512i s6 = _mm512_unpacklo_epi32(t5, t7);
            const __m512i s7 = _mm512_unpackhi_epi32(t5, t7);
            store_col4(_mm512_unpacklo_epi64(s2, s6), 4u, u);
            store_col4(_mm512_unpackhi_epi64(s2, s6), 5u, u);
            store_col4(_mm512_unpacklo_epi64(s3, s7), 6u, u);
            store_col4(_mm512_unpackhi_epi64(s3, s7), 7u, u);
        }
    }
}

// ============================================================================
// Group 2: Memory, Strided, Planar Pack/Unpack, GL_8 Affine, XOR, RAID-5 (10)
// ============================================================================

CHEETAH_NOINLINE void copy_mem_avx2(uint8_t* __restrict dst,
                                    const uint8_t* __restrict src,
                                    size_t bytes) noexcept {
    if (dst == src || bytes == 0u) return;
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i v0 = loadu512(src + pos);
        const __m512i v1 = loadu512(src + pos + 64u);
        const __m512i v2 = loadu512(src + pos + 128u);
        const __m512i v3 = loadu512(src + pos + 192u);
        storeu512(dst + pos, v0);
        storeu512(dst + pos + 64u, v1);
        storeu512(dst + pos + 128u, v2);
        storeu512(dst + pos + 192u, v3);
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        storeu512(dst + pos, loadu512(src + pos));
    }
    if (pos + 32u <= bytes) {
        storeu256(dst + pos, loadu256(src + pos));
    }
}

CHEETAH_NOINLINE void store_mem_nt_avx2(uint8_t* __restrict dst,
                                        const uint8_t* __restrict src,
                                        size_t bytes) noexcept {
    if (bytes == 0u) return;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    if ((addr & 31u) != 0u) {
        copy_mem_avx2(dst, src, bytes);
        return;
    }
    size_t pos = 0u;
    if ((addr & 63u) != 0u && bytes >= 32u) {
        stream256(dst, loadu256(src));
        pos = 32u;
    }
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i v0 = loadu512(src + pos);
        const __m512i v1 = loadu512(src + pos + 64u);
        const __m512i v2 = loadu512(src + pos + 128u);
        const __m512i v3 = loadu512(src + pos + 192u);
        stream512(dst + pos, v0);
        stream512(dst + pos + 64u, v1);
        stream512(dst + pos + 128u, v2);
        stream512(dst + pos + 192u, v3);
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        stream512(dst + pos, loadu512(src + pos));
    }
    if (pos + 32u <= bytes) {
        stream256(dst + pos, loadu256(src + pos));
    }
}

namespace {

template <bool DoNt64, bool DoNt32>
static CHEETAH_NOINLINE void scatter_strided_512_impl(uint8_t* __restrict dst,
                                                      const uint8_t* __restrict src,
                                                      uint32_t num_runs,
                                                      size_t run_bytes,
                                                      size_t run_stride) noexcept {
    constexpr uint32_t kPfDist = 6u;
    if constexpr (!DoNt64 && !DoNt32) {
        const uint32_t prime = (num_runs < kPfDist) ? num_runs : kPfDist;
        for (uint32_t p = 0u; p < prime; ++p) {
            const uint8_t* pfp = dst + static_cast<size_t>(p) * run_stride;
            for (size_t off = 0u; off < run_bytes; off += 64u) {
                _mm_prefetch(reinterpret_cast<const char*>(pfp + off), _MM_HINT_T0);
            }
        }
    }
    for (uint32_t m = 0u; m < num_runs; ++m) {
        if constexpr (!DoNt64 && !DoNt32) {
            if (m + kPfDist < num_runs) {
                const uint8_t* pfp = dst + static_cast<size_t>(m + kPfDist) * run_stride;
                for (size_t off = 0u; off < run_bytes; off += 64u) {
                    _mm_prefetch(reinterpret_cast<const char*>(pfp + off), _MM_HINT_T0);
                }
            }
        }
        uint8_t* dp = dst + static_cast<size_t>(m) * run_stride;
        const uint8_t* sp = src + static_cast<size_t>(m) * run_bytes;
        size_t pos = 0u;
        if constexpr (DoNt64) {
            for (; pos + 256u <= run_bytes; pos += 256u) {
                const __m512i v0 = loadu512(sp + pos);
                const __m512i v1 = loadu512(sp + pos + 64u);
                const __m512i v2 = loadu512(sp + pos + 128u);
                const __m512i v3 = loadu512(sp + pos + 192u);
                stream512(dp + pos, v0);
                stream512(dp + pos + 64u, v1);
                stream512(dp + pos + 128u, v2);
                stream512(dp + pos + 192u, v3);
            }
            for (; pos + 64u <= run_bytes; pos += 64u) {
                stream512(dp + pos, loadu512(sp + pos));
            }
        } else if constexpr (DoNt32) {
            for (; pos + 128u <= run_bytes; pos += 128u) {
                const __m256i v0 = loadu256(sp + pos);
                const __m256i v1 = loadu256(sp + pos + 32u);
                const __m256i v2 = loadu256(sp + pos + 64u);
                const __m256i v3 = loadu256(sp + pos + 96u);
                stream256(dp + pos, v0);
                stream256(dp + pos + 32u, v1);
                stream256(dp + pos + 64u, v2);
                stream256(dp + pos + 96u, v3);
            }
            for (; pos + 32u <= run_bytes; pos += 32u) {
                stream256(dp + pos, loadu256(sp + pos));
            }
        } else {
            for (; pos + 256u <= run_bytes; pos += 256u) {
                const __m512i v0 = loadu512(sp + pos);
                const __m512i v1 = loadu512(sp + pos + 64u);
                const __m512i v2 = loadu512(sp + pos + 128u);
                const __m512i v3 = loadu512(sp + pos + 192u);
                storeu512(dp + pos, v0);
                storeu512(dp + pos + 64u, v1);
                storeu512(dp + pos + 128u, v2);
                storeu512(dp + pos + 192u, v3);
            }
            for (; pos + 64u <= run_bytes; pos += 64u) {
                storeu512(dp + pos, loadu512(sp + pos));
            }
            if (pos + 32u <= run_bytes) {
                storeu256(dp + pos, loadu256(sp + pos));
                pos += 32u;
            }
            for (; pos < run_bytes; ++pos) {
                dp[pos] = sp[pos];
            }
        }
    }
}

}  // namespace

CHEETAH_NOINLINE void gather_strided_avx2(uint8_t* __restrict dst,
                                          const uint8_t* __restrict src,
                                          uint32_t num_runs,
                                          size_t run_bytes,
                                          size_t run_stride) noexcept {
    constexpr uint32_t kPfDist = 6u;
    const uint32_t prime = (num_runs < kPfDist) ? num_runs : kPfDist;
    for (uint32_t p = 0u; p < prime; ++p) {
        const uint8_t* pfp = src + static_cast<size_t>(p) * run_stride;
        for (size_t off = 0u; off < run_bytes; off += 64u) {
            _mm_prefetch(reinterpret_cast<const char*>(pfp + off), _MM_HINT_T0);
        }
    }
    for (uint32_t m = 0u; m < num_runs; ++m) {
        if (m + kPfDist < num_runs) {
            const uint8_t* pfp = src + static_cast<size_t>(m + kPfDist) * run_stride;
            for (size_t off = 0u; off < run_bytes; off += 64u) {
                _mm_prefetch(reinterpret_cast<const char*>(pfp + off), _MM_HINT_T0);
            }
        }
        uint8_t* dp = dst + static_cast<size_t>(m) * run_bytes;
        const uint8_t* sp = src + static_cast<size_t>(m) * run_stride;
        size_t pos = 0u;
        for (; pos + 256u <= run_bytes; pos += 256u) {
            const __m512i v0 = loadu512(sp + pos);
            const __m512i v1 = loadu512(sp + pos + 64u);
            const __m512i v2 = loadu512(sp + pos + 128u);
            const __m512i v3 = loadu512(sp + pos + 192u);
            storeu512(dp + pos, v0);
            storeu512(dp + pos + 64u, v1);
            storeu512(dp + pos + 128u, v2);
            storeu512(dp + pos + 192u, v3);
        }
        for (; pos + 64u <= run_bytes; pos += 64u) {
            storeu512(dp + pos, loadu512(sp + pos));
        }
        if (pos + 32u <= run_bytes) {
            storeu256(dp + pos, loadu256(sp + pos));
            pos += 32u;
        }
        for (; pos < run_bytes; ++pos) {
            dp[pos] = sp[pos];
        }
    }
}

CHEETAH_NOINLINE void scatter_strided_avx2(uint8_t* __restrict dst,
                                           const uint8_t* __restrict src,
                                           uint32_t num_runs,
                                           size_t run_bytes,
                                           size_t run_stride,
                                           bool nt_store) noexcept {
    if (nt_store &&
        ((reinterpret_cast<uintptr_t>(dst) & 63u) == 0u) &&
        ((run_bytes & 63u) == 0u) &&
        ((run_stride & 63u) == 0u)) {
        scatter_strided_512_impl<true, false>(dst, src, num_runs, run_bytes, run_stride);
    } else if (nt_store &&
               ((reinterpret_cast<uintptr_t>(dst) & 31u) == 0u) &&
               ((run_bytes & 31u) == 0u) &&
               ((run_stride & 31u) == 0u)) {
        scatter_strided_512_impl<false, true>(dst, src, num_runs, run_bytes, run_stride);
    } else {
        scatter_strided_512_impl<false, false>(dst, src, num_runs, run_bytes, run_stride);
    }
}

CHEETAH_NOINLINE void scatter_xor_strided_avx2(uint8_t* __restrict acc,
                                               const uint8_t* __restrict src,
                                               uint32_t num_runs,
                                               size_t run_bytes,
                                               size_t run_stride) noexcept {
    constexpr uint32_t kPfDist = 6u;
    const uint32_t prime = (num_runs < kPfDist) ? num_runs : kPfDist;
    for (uint32_t p = 0u; p < prime; ++p) {
        const uint8_t* pfp = acc + static_cast<size_t>(p) * run_stride;
        for (size_t off = 0u; off < run_bytes; off += 64u) {
            _mm_prefetch(reinterpret_cast<const char*>(pfp + off), _MM_HINT_T0);
        }
    }
    for (uint32_t m = 0u; m < num_runs; ++m) {
        if (m + kPfDist < num_runs) {
            const uint8_t* pfp = acc + static_cast<size_t>(m + kPfDist) * run_stride;
            for (size_t off = 0u; off < run_bytes; off += 64u) {
                _mm_prefetch(reinterpret_cast<const char*>(pfp + off), _MM_HINT_T0);
            }
        }
        uint8_t* ap = acc + static_cast<size_t>(m) * run_stride;
        const uint8_t* sp = src + static_cast<size_t>(m) * run_bytes;
        size_t pos = 0u;
        for (; pos + 256u <= run_bytes; pos += 256u) {
            const __m512i d0 = _mm512_xor_si512(loadu512(ap + pos), loadu512(sp + pos));
            const __m512i d1 = _mm512_xor_si512(loadu512(ap + pos + 64u), loadu512(sp + pos + 64u));
            const __m512i d2 = _mm512_xor_si512(loadu512(ap + pos + 128u), loadu512(sp + pos + 128u));
            const __m512i d3 = _mm512_xor_si512(loadu512(ap + pos + 192u), loadu512(sp + pos + 192u));
            storeu512(ap + pos, d0);
            storeu512(ap + pos + 64u, d1);
            storeu512(ap + pos + 128u, d2);
            storeu512(ap + pos + 192u, d3);
        }
        for (; pos + 64u <= run_bytes; pos += 64u) {
            storeu512(ap + pos, _mm512_xor_si512(loadu512(ap + pos), loadu512(sp + pos)));
        }
        if (pos + 32u <= run_bytes) {
            storeu256(ap + pos, _mm256_xor_si256(loadu256(ap + pos), loadu256(sp + pos)));
            pos += 32u;
        }
        for (; pos < run_bytes; ++pos) {
            ap[pos] ^= sp[pos];
        }
    }
}

CHEETAH_NOINLINE void copy_deinterleave_64B(uint8_t* __restrict dst_planar,
                                            const uint8_t* __restrict src_interleaved,
                                            size_t bytes) noexcept {
    const __m512i shuf = _mm512_load_si512(kDeinterleaveShuf64);
    const __m512i perm = _mm512_load_si512(kPlanarPermQ);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const __m512i t0 = _mm512_shuffle_epi8(loadu512(src_interleaved + pos), shuf);
        const __m512i t1 = _mm512_shuffle_epi8(loadu512(src_interleaved + pos + 64u), shuf);
        storeu512(dst_planar + pos, _mm512_permutexvar_epi64(perm, t0));
        storeu512(dst_planar + pos + 64u, _mm512_permutexvar_epi64(perm, t1));
    }
    if (pos + 64u <= bytes) {
        const __m512i t0 = _mm512_shuffle_epi8(loadu512(src_interleaved + pos), shuf);
        storeu512(dst_planar + pos, _mm512_permutexvar_epi64(perm, t0));
    }
}

CHEETAH_NOINLINE void copy_interleave_64B(uint8_t* __restrict dst_interleaved,
                                          const uint8_t* __restrict src_planar,
                                          size_t bytes,
                                          bool nt_store) noexcept {
    const __m512i perm = _mm512_load_si512(kPlanarPermQ);
    const __m512i shuf = _mm512_load_si512(kInterleaveShuf64);
    const bool use_nt64 = nt_store && ((reinterpret_cast<uintptr_t>(dst_interleaved) & 63u) == 0u);
    if (use_nt64) {
        size_t pos = 0u;
        for (; pos + 128u <= bytes; pos += 128u) {
            const __m512i u0 = _mm512_permutexvar_epi64(perm, loadu512(src_planar + pos));
            const __m512i u1 = _mm512_permutexvar_epi64(perm, loadu512(src_planar + pos + 64u));
            stream512(dst_interleaved + pos, _mm512_shuffle_epi8(u0, shuf));
            stream512(dst_interleaved + pos + 64u, _mm512_shuffle_epi8(u1, shuf));
        }
        if (pos + 64u <= bytes) {
            const __m512i u0 = _mm512_permutexvar_epi64(perm, loadu512(src_planar + pos));
            stream512(dst_interleaved + pos, _mm512_shuffle_epi8(u0, shuf));
        }
    } else {
        size_t pos = 0u;
        for (; pos + 128u <= bytes; pos += 128u) {
            const __m512i u0 = _mm512_permutexvar_epi64(perm, loadu512(src_planar + pos));
            const __m512i u1 = _mm512_permutexvar_epi64(perm, loadu512(src_planar + pos + 64u));
            storeu512(dst_interleaved + pos, _mm512_shuffle_epi8(u0, shuf));
            storeu512(dst_interleaved + pos + 64u, _mm512_shuffle_epi8(u1, shuf));
        }
        if (pos + 64u <= bytes) {
            const __m512i u0 = _mm512_permutexvar_epi64(perm, loadu512(src_planar + pos));
            storeu512(dst_interleaved + pos, _mm512_shuffle_epi8(u0, shuf));
        }
    }
}

CHEETAH_NOINLINE void apply_gl8_affine_inplace(uint8_t* __restrict buf,
                                               uint64_t mat,
                                               size_t bytes) noexcept {
    const __m512i vm = _mm512_set1_epi64(static_cast<long long>(mat));
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i v0 = _mm512_gf2p8affine_epi64_epi8(loadu512(buf + pos), vm, 0);
        const __m512i v1 = _mm512_gf2p8affine_epi64_epi8(loadu512(buf + pos + 64u), vm, 0);
        const __m512i v2 = _mm512_gf2p8affine_epi64_epi8(loadu512(buf + pos + 128u), vm, 0);
        const __m512i v3 = _mm512_gf2p8affine_epi64_epi8(loadu512(buf + pos + 192u), vm, 0);
        storeu512(buf + pos, v0);
        storeu512(buf + pos + 64u, v1);
        storeu512(buf + pos + 128u, v2);
        storeu512(buf + pos + 192u, v3);
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        storeu512(buf + pos, _mm512_gf2p8affine_epi64_epi8(loadu512(buf + pos), vm, 0));
    }
    if (pos + 32u <= bytes) {
        const __m256i vm256 = _mm512_castsi512_si256(vm);
        storeu256(buf + pos, _mm256_gf2p8affine_epi64_epi8(loadu256(buf + pos), vm256, 0));
    }
}

CHEETAH_NOINLINE void xor_mem_avx2(uint8_t* __restrict dst,
                                   const uint8_t* __restrict src,
                                   size_t bytes) noexcept {
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i d0 = _mm512_xor_si512(loadu512(dst + pos), loadu512(src + pos));
        const __m512i d1 = _mm512_xor_si512(loadu512(dst + pos + 64u), loadu512(src + pos + 64u));
        const __m512i d2 = _mm512_xor_si512(loadu512(dst + pos + 128u), loadu512(src + pos + 128u));
        const __m512i d3 = _mm512_xor_si512(loadu512(dst + pos + 192u), loadu512(src + pos + 192u));
        storeu512(dst + pos, d0);
        storeu512(dst + pos + 64u, d1);
        storeu512(dst + pos + 128u, d2);
        storeu512(dst + pos + 192u, d3);
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        storeu512(dst + pos, _mm512_xor_si512(loadu512(dst + pos), loadu512(src + pos)));
    }
    if (pos + 32u <= bytes) {
        storeu256(dst + pos, _mm256_xor_si256(loadu256(dst + pos), loadu256(src + pos)));
    }
}

namespace {

template <bool UseNt>
static CHEETAH_NOINLINE void raid5_xor_batch_512_impl(uint8_t* __restrict dst,
                                                      const uint8_t* const* __restrict srcs,
                                                      uint32_t num_src,
                                                      size_t offset,
                                                      size_t len,
                                                      bool first_batch) noexcept {
    size_t pos = 0u;
    for (; pos + 256u <= len; pos += 256u) {
        const size_t cur = offset + pos;
        __m512i v0, v1, v2, v3;
        uint32_t j = 0u;
        if (first_batch) {
            const uint8_t* s0 = srcs[0] + cur;
            v0 = loadu512(s0);
            v1 = loadu512(s0 + 64u);
            v2 = loadu512(s0 + 128u);
            v3 = loadu512(s0 + 192u);
            j = 1u;
        } else {
            const uint8_t* d0 = dst + cur;
            v0 = loadu512(d0);
            v1 = loadu512(d0 + 64u);
            v2 = loadu512(d0 + 128u);
            v3 = loadu512(d0 + 192u);
        }
        for (; j + 1u < num_src; j += 2u) {
            const uint8_t* sa = srcs[j] + cur;
            const uint8_t* sb = srcs[j + 1u] + cur;
            v0 = xor3_512(v0, loadu512(sa), loadu512(sb));
            v1 = xor3_512(v1, loadu512(sa + 64u), loadu512(sb + 64u));
            v2 = xor3_512(v2, loadu512(sa + 128u), loadu512(sb + 128u));
            v3 = xor3_512(v3, loadu512(sa + 192u), loadu512(sb + 192u));
        }
        if (j < num_src) {
            const uint8_t* sj = srcs[j] + cur;
            v0 = _mm512_xor_si512(v0, loadu512(sj));
            v1 = _mm512_xor_si512(v1, loadu512(sj + 64u));
            v2 = _mm512_xor_si512(v2, loadu512(sj + 128u));
            v3 = _mm512_xor_si512(v3, loadu512(sj + 192u));
        }
        uint8_t* dp = dst + cur;
        if constexpr (UseNt) {
            stream512(dp, v0);
            stream512(dp + 64u, v1);
            stream512(dp + 128u, v2);
            stream512(dp + 192u, v3);
        } else {
            storeu512(dp, v0);
            storeu512(dp + 64u, v1);
            storeu512(dp + 128u, v2);
            storeu512(dp + 192u, v3);
        }
    }
    for (; pos + 64u <= len; pos += 64u) {
        const size_t cur = offset + pos;
        __m512i v = first_batch ? loadu512(srcs[0] + cur) : loadu512(dst + cur);
        uint32_t j = first_batch ? 1u : 0u;
        for (; j + 1u < num_src; j += 2u) {
            v = xor3_512(v, loadu512(srcs[j] + cur), loadu512(srcs[j + 1u] + cur));
        }
        if (j < num_src) {
            v = _mm512_xor_si512(v, loadu512(srcs[j] + cur));
        }
        if constexpr (UseNt) stream512(dst + cur, v);
        else storeu512(dst + cur, v);
    }
    if (pos + 32u <= len) {
        const size_t cur = offset + pos;
        __m256i v = first_batch ? loadu256(srcs[0] + cur) : loadu256(dst + cur);
        uint32_t j = first_batch ? 1u : 0u;
        for (; j + 1u < num_src; j += 2u) {
            v = xor3_256(v, loadu256(srcs[j] + cur), loadu256(srcs[j + 1u] + cur));
        }
        if (j < num_src) {
            v = _mm256_xor_si256(v, loadu256(srcs[j] + cur));
        }
        if constexpr (UseNt) stream256(dst + cur, v);
        else storeu256(dst + cur, v);
    }
}

}  // namespace

CHEETAH_NOINLINE void raid5_xor_batch_avx2(uint8_t* __restrict dst,
                                           const uint8_t* const* __restrict srcs,
                                           uint32_t num_src,
                                           size_t offset,
                                           size_t len,
                                           bool first_batch,
                                           bool nt_store) noexcept {
    if (num_src == 0u || len == 0u) {
        if (first_batch && len > 0u) std::memset(dst + offset, 0, len);
        return;
    }
    const bool use_nt64 = nt_store && ((reinterpret_cast<uintptr_t>(dst + offset) & 63u) == 0u);
    if (use_nt64) {
        raid5_xor_batch_512_impl<true>(dst, srcs, num_src, offset, len, first_batch);
    } else {
        raid5_xor_batch_512_impl<false>(dst, srcs, num_src, offset, len, first_batch);
    }
}

// ============================================================================
// Group 3: Pure-GF(2^8) Subfield Butterflies (64B = 1 ZMM, ZERO Shuffles!)
// ============================================================================

namespace {

static CHEETAH_NOINLINE void unit_bfly_fwd_512(uint8_t* __restrict x,
                                               uint8_t* __restrict y,
                                               size_t bytes) noexcept {
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i x0 = loadu512(x + pos);
        const __m512i y0 = loadu512(y + pos);
        const __m512i x1 = loadu512(x + pos + 64u);
        const __m512i y1 = loadu512(y + pos + 64u);
        const __m512i x2 = loadu512(x + pos + 128u);
        const __m512i y2 = loadu512(y + pos + 128u);
        const __m512i x3 = loadu512(x + pos + 192u);
        const __m512i y3 = loadu512(y + pos + 192u);
        storeu512(x + pos, _mm512_xor_si512(x0, y0));
        storeu512(y + pos, x0);
        storeu512(x + pos + 64u, _mm512_xor_si512(x1, y1));
        storeu512(y + pos + 64u, x1);
        storeu512(x + pos + 128u, _mm512_xor_si512(x2, y2));
        storeu512(y + pos + 128u, x2);
        storeu512(x + pos + 192u, _mm512_xor_si512(x3, y3));
        storeu512(y + pos + 192u, x3);
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        const __m512i vx = loadu512(x + pos);
        const __m512i vy = loadu512(y + pos);
        storeu512(x + pos, _mm512_xor_si512(vx, vy));
        storeu512(y + pos, vx);
    }
    if (pos + 32u <= bytes) {
        const __m256i vx = loadu256(x + pos);
        const __m256i vy = loadu256(y + pos);
        storeu256(x + pos, _mm256_xor_si256(vx, vy));
        storeu256(y + pos, vx);
    }
}

static CHEETAH_NOINLINE void unit_bfly_inv_512(uint8_t* __restrict x,
                                               uint8_t* __restrict y,
                                               size_t bytes) noexcept {
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i x0 = loadu512(x + pos);
        const __m512i y0 = loadu512(y + pos);
        const __m512i x1 = loadu512(x + pos + 64u);
        const __m512i y1 = loadu512(y + pos + 64u);
        const __m512i x2 = loadu512(x + pos + 128u);
        const __m512i y2 = loadu512(y + pos + 128u);
        const __m512i x3 = loadu512(x + pos + 192u);
        const __m512i y3 = loadu512(y + pos + 192u);
        storeu512(x + pos, y0);
        storeu512(y + pos, _mm512_xor_si512(x0, y0));
        storeu512(x + pos + 64u, y1);
        storeu512(y + pos + 64u, _mm512_xor_si512(x1, y1));
        storeu512(x + pos + 128u, y2);
        storeu512(y + pos + 128u, _mm512_xor_si512(x2, y2));
        storeu512(x + pos + 192u, y3);
        storeu512(y + pos + 192u, _mm512_xor_si512(x3, y3));
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        const __m512i vx = loadu512(x + pos);
        const __m512i vy = loadu512(y + pos);
        storeu512(x + pos, vy);
        storeu512(y + pos, _mm512_xor_si512(vx, vy));
    }
    if (pos + 32u <= bytes) {
        const __m256i vx = loadu256(x + pos);
        const __m256i vy = loadu256(y + pos);
        storeu256(x + pos, vy);
        storeu256(y + pos, _mm256_xor_si256(vx, vy));
    }
}

template <bool DoPrefetch>
static CHEETAH_NOINLINE void sub_r2_fwd_512_impl(uint8_t* __restrict x,
                                                 uint8_t* __restrict y,
                                                 uint8_t w8,
                                                 size_t bytes,
                                                 size_t pf_bytes,
                                                 uint8_t unroll) noexcept {
    const __m512i vw = bcast_u8_512(w8);
    const size_t pf_limit = (DoPrefetch && pf_bytes < bytes) ? (bytes - pf_bytes) : 0u;
    size_t pos = 0u;
    if (unroll >= 2u) {
        for (; pos + 256u <= bytes; pos += 256u) {
            if constexpr (DoPrefetch) {
                if (pos + 192u < pf_limit) {
                    _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(x + pos + 64u + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(y + pos + 64u + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(x + pos + 128u + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(y + pos + 128u + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(x + pos + 192u + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(y + pos + 192u + pf_bytes), _MM_HINT_T0);
                }
            }
            const __m512i y0 = loadu512(y + pos);
            const __m512i y1 = loadu512(y + pos + 64u);
            const __m512i y2 = loadu512(y + pos + 128u);
            const __m512i y3 = loadu512(y + pos + 192u);
            const __m512i x0 = loadu512(x + pos);
            const __m512i x1 = loadu512(x + pos + 64u);
            const __m512i x2 = loadu512(x + pos + 128u);
            const __m512i x3 = loadu512(x + pos + 192u);
            const __m512i p0 = gf256_mul_m512(y0, vw);
            const __m512i p1 = gf256_mul_m512(y1, vw);
            const __m512i p2 = gf256_mul_m512(y2, vw);
            const __m512i p3 = gf256_mul_m512(y3, vw);
            storeu512(x + pos, _mm512_xor_si512(x0, p0));
            storeu512(x + pos + 64u, _mm512_xor_si512(x1, p1));
            storeu512(x + pos + 128u, _mm512_xor_si512(x2, p2));
            storeu512(x + pos + 192u, _mm512_xor_si512(x3, p3));
            storeu512(y + pos, xor3_512(x0, p0, y0));
            storeu512(y + pos + 64u, xor3_512(x1, p1, y1));
            storeu512(y + pos + 128u, xor3_512(x2, p2, y2));
            storeu512(y + pos + 192u, xor3_512(x3, p3, y3));
        }
    }
    for (; pos + 128u <= bytes; pos += 128u) {
        if constexpr (DoPrefetch) {
            if (pos + 64u < pf_limit) {
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + 64u + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + 64u + pf_bytes), _MM_HINT_T0);
            }
        }
        const __m512i y0 = loadu512(y + pos);
        const __m512i y1 = loadu512(y + pos + 64u);
        const __m512i x0 = loadu512(x + pos);
        const __m512i x1 = loadu512(x + pos + 64u);
        const __m512i p0 = gf256_mul_m512(y0, vw);
        const __m512i p1 = gf256_mul_m512(y1, vw);
        storeu512(x + pos, _mm512_xor_si512(x0, p0));
        storeu512(x + pos + 64u, _mm512_xor_si512(x1, p1));
        storeu512(y + pos, xor3_512(x0, p0, y0));
        storeu512(y + pos + 64u, xor3_512(x1, p1, y1));
    }
    if (pos + 64u <= bytes) {
        const __m512i y0 = loadu512(y + pos);
        const __m512i x0 = loadu512(x + pos);
        const __m512i p0 = gf256_mul_m512(y0, vw);
        storeu512(x + pos, _mm512_xor_si512(x0, p0));
        storeu512(y + pos, xor3_512(x0, p0, y0));
    }
}

template <bool DoPrefetch>
static CHEETAH_NOINLINE void sub_r2_inv_512_impl(uint8_t* __restrict x,
                                                 uint8_t* __restrict y,
                                                 uint8_t w8,
                                                 size_t bytes,
                                                 size_t pf_bytes,
                                                 uint8_t unroll) noexcept {
    const __m512i vw = bcast_u8_512(w8);
    const size_t pf_limit = (DoPrefetch && pf_bytes < bytes) ? (bytes - pf_bytes) : 0u;
    size_t pos = 0u;
    if (unroll >= 2u) {
        for (; pos + 256u <= bytes; pos += 256u) {
            if constexpr (DoPrefetch) {
                if (pos + 192u < pf_limit) {
                    _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(x + pos + 64u + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(y + pos + 64u + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(x + pos + 128u + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(y + pos + 128u + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(x + pos + 192u + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(y + pos + 192u + pf_bytes), _MM_HINT_T0);
                }
            }
            const __m512i x0 = loadu512(x + pos);
            const __m512i x1 = loadu512(x + pos + 64u);
            const __m512i x2 = loadu512(x + pos + 128u);
            const __m512i x3 = loadu512(x + pos + 192u);
            const __m512i y0 = _mm512_xor_si512(x0, loadu512(y + pos));
            const __m512i y1 = _mm512_xor_si512(x1, loadu512(y + pos + 64u));
            const __m512i y2 = _mm512_xor_si512(x2, loadu512(y + pos + 128u));
            const __m512i y3 = _mm512_xor_si512(x3, loadu512(y + pos + 192u));
            storeu512(y + pos, y0);
            storeu512(y + pos + 64u, y1);
            storeu512(y + pos + 128u, y2);
            storeu512(y + pos + 192u, y3);
            storeu512(x + pos, _mm512_xor_si512(x0, gf256_mul_m512(y0, vw)));
            storeu512(x + pos + 64u, _mm512_xor_si512(x1, gf256_mul_m512(y1, vw)));
            storeu512(x + pos + 128u, _mm512_xor_si512(x2, gf256_mul_m512(y2, vw)));
            storeu512(x + pos + 192u, _mm512_xor_si512(x3, gf256_mul_m512(y3, vw)));
        }
    }
    for (; pos + 128u <= bytes; pos += 128u) {
        if constexpr (DoPrefetch) {
            if (pos + 64u < pf_limit) {
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + 64u + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + 64u + pf_bytes), _MM_HINT_T0);
            }
        }
        const __m512i x0 = loadu512(x + pos);
        const __m512i x1 = loadu512(x + pos + 64u);
        const __m512i y0 = _mm512_xor_si512(x0, loadu512(y + pos));
        const __m512i y1 = _mm512_xor_si512(x1, loadu512(y + pos + 64u));
        storeu512(y + pos, y0);
        storeu512(y + pos + 64u, y1);
        storeu512(x + pos, _mm512_xor_si512(x0, gf256_mul_m512(y0, vw)));
        storeu512(x + pos + 64u, _mm512_xor_si512(x1, gf256_mul_m512(y1, vw)));
    }
    if (pos + 64u <= bytes) {
        const __m512i x0 = loadu512(x + pos);
        const __m512i y0 = _mm512_xor_si512(x0, loadu512(y + pos));
        storeu512(y + pos, y0);
        storeu512(x + pos, _mm512_xor_si512(x0, gf256_mul_m512(y0, vw)));
    }
}

static inline void sub_r2_fwd_512(uint8_t* x, uint8_t* y, uint8_t w8,
                                  size_t bytes, size_t pf_bytes, uint8_t unroll) noexcept {
    if (w8 == 0u) {
        xor_mem_avx2(y, x, bytes);
    } else if (w8 == 1u) {
        unit_bfly_fwd_512(x, y, bytes);
    } else if (pf_bytes > 0u) {
        sub_r2_fwd_512_impl<true>(x, y, w8, bytes, pf_bytes, unroll);
    } else {
        sub_r2_fwd_512_impl<false>(x, y, w8, bytes, 0u, unroll);
    }
}

static inline void sub_r2_inv_512(uint8_t* x, uint8_t* y, uint8_t w8,
                                  size_t bytes, size_t pf_bytes, uint8_t unroll) noexcept {
    if (w8 == 0u) {
        xor_mem_avx2(y, x, bytes);
    } else if (w8 == 1u) {
        unit_bfly_inv_512(x, y, bytes);
    } else if (pf_bytes > 0u) {
        sub_r2_inv_512_impl<true>(x, y, w8, bytes, pf_bytes, unroll);
    } else {
        sub_r2_inv_512_impl<false>(x, y, w8, bytes, 0u, unroll);
    }
}

static CHEETAH_NOINLINE void sub_r2_fwd_lo_only_512(uint8_t* __restrict x,
                                                    const uint8_t* __restrict y,
                                                    uint8_t w8,
                                                    size_t bytes) noexcept {
    if (w8 == 0u) return;
    if (w8 == 1u) {
        xor_mem_avx2(x, y, bytes);
        return;
    }
    const __m512i vw = bcast_u8_512(w8);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        storeu512(x + pos, _mm512_xor_si512(loadu512(x + pos), gf256_mul_m512(loadu512(y + pos), vw)));
        storeu512(x + pos + 64u, _mm512_xor_si512(loadu512(x + pos + 64u), gf256_mul_m512(loadu512(y + pos + 64u), vw)));
        storeu512(x + pos + 128u, _mm512_xor_si512(loadu512(x + pos + 128u), gf256_mul_m512(loadu512(y + pos + 128u), vw)));
        storeu512(x + pos + 192u, _mm512_xor_si512(loadu512(x + pos + 192u), gf256_mul_m512(loadu512(y + pos + 192u), vw)));
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        storeu512(x + pos, _mm512_xor_si512(loadu512(x + pos), gf256_mul_m512(loadu512(y + pos), vw)));
    }
    if (pos + 32u <= bytes) {
        const __m256i vw256 = _mm512_castsi512_si256(vw);
        storeu256(x + pos, _mm256_xor_si256(loadu256(x + pos), gf256_mul_m256(loadu256(y + pos), vw256)));
    }
}

static CHEETAH_NOINLINE void sub_r2_inv_zero_hi_512(uint8_t* __restrict x,
                                                    uint8_t* __restrict y,
                                                    uint8_t w8,
                                                    size_t bytes) noexcept {
    if (w8 == 0u) {
        copy_mem_avx2(y, x, bytes);
        return;
    }
    if (w8 == 1u) {
        copy_mem_avx2(y, x, bytes);
        std::memset(x, 0, bytes);
        return;
    }
    const __m512i vw = bcast_u8_512(static_cast<uint8_t>(1u ^ w8));
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i v0 = loadu512(x + pos);
        const __m512i v1 = loadu512(x + pos + 64u);
        const __m512i v2 = loadu512(x + pos + 128u);
        const __m512i v3 = loadu512(x + pos + 192u);
        storeu512(y + pos, v0);
        storeu512(y + pos + 64u, v1);
        storeu512(y + pos + 128u, v2);
        storeu512(y + pos + 192u, v3);
        storeu512(x + pos, gf256_mul_m512(v0, vw));
        storeu512(x + pos + 64u, gf256_mul_m512(v1, vw));
        storeu512(x + pos + 128u, gf256_mul_m512(v2, vw));
        storeu512(x + pos + 192u, gf256_mul_m512(v3, vw));
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        const __m512i v0 = loadu512(x + pos);
        storeu512(y + pos, v0);
        storeu512(x + pos, gf256_mul_m512(v0, vw));
    }
    if (pos + 32u <= bytes) {
        const __m256i v0 = loadu256(x + pos);
        storeu256(y + pos, v0);
        storeu256(x + pos, gf256_mul_m256(v0, _mm512_castsi512_si256(vw)));
    }
}

// 2x-unrolled 128B/iter ZMM + 64B ZMM tail Subfield Cantor Radix-4 (11/32 ZMMs, 0 spills!)
template <bool Z02, bool Z01, bool Z23>
static CHEETAH_NOINLINE void sub_r4_cantor_fwd_512_t(uint8_t* __restrict p0,
                                                     uint8_t* __restrict p1,
                                                     uint8_t* __restrict p2,
                                                     uint8_t* __restrict p3,
                                                     uint8_t m02,
                                                     uint8_t m01,
                                                     uint8_t m23,
                                                     size_t bytes) noexcept {
    const __m512i v02 = bcast_u8_512(m02);
    const __m512i v01 = bcast_u8_512(m01);
    const __m512i v23 = bcast_u8_512(m23);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        __m512i a0 = loadu512(p0 + pos);
        __m512i a1 = loadu512(p1 + pos);
        __m512i a2 = loadu512(p2 + pos);
        __m512i a3 = loadu512(p3 + pos);
        __m512i b0 = loadu512(p0 + pos + 64u);
        __m512i b1 = loadu512(p1 + pos + 64u);
        __m512i b2 = loadu512(p2 + pos + 64u);
        __m512i b3 = loadu512(p3 + pos + 64u);

        if constexpr (!Z02) {
            a0 = _mm512_xor_si512(a0, gf256_mul_m512(a2, v02));
            b0 = _mm512_xor_si512(b0, gf256_mul_m512(b2, v02));
            a1 = _mm512_xor_si512(a1, gf256_mul_m512(a3, v02));
            b1 = _mm512_xor_si512(b1, gf256_mul_m512(b3, v02));
        }
        a2 = _mm512_xor_si512(a2, a0);
        b2 = _mm512_xor_si512(b2, b0);
        a3 = _mm512_xor_si512(a3, a1);
        b3 = _mm512_xor_si512(b3, b1);

        if constexpr (!Z01) {
            a0 = _mm512_xor_si512(a0, gf256_mul_m512(a1, v01));
            b0 = _mm512_xor_si512(b0, gf256_mul_m512(b1, v01));
        }
        a1 = _mm512_xor_si512(a1, a0);
        b1 = _mm512_xor_si512(b1, b0);

        if constexpr (!Z23) {
            a2 = _mm512_xor_si512(a2, gf256_mul_m512(a3, v23));
            b2 = _mm512_xor_si512(b2, gf256_mul_m512(b3, v23));
        }
        a3 = _mm512_xor_si512(a3, a2);
        b3 = _mm512_xor_si512(b3, b2);

        storeu512(p0 + pos, a0);
        storeu512(p1 + pos, a1);
        storeu512(p2 + pos, a2);
        storeu512(p3 + pos, a3);
        storeu512(p0 + pos + 64u, b0);
        storeu512(p1 + pos + 64u, b1);
        storeu512(p2 + pos + 64u, b2);
        storeu512(p3 + pos + 64u, b3);
    }
    if (pos + 64u <= bytes) {
        __m512i a0 = loadu512(p0 + pos);
        __m512i a1 = loadu512(p1 + pos);
        __m512i a2 = loadu512(p2 + pos);
        __m512i a3 = loadu512(p3 + pos);
        if constexpr (!Z02) {
            a0 = _mm512_xor_si512(a0, gf256_mul_m512(a2, v02));
            a1 = _mm512_xor_si512(a1, gf256_mul_m512(a3, v02));
        }
        a2 = _mm512_xor_si512(a2, a0);
        a3 = _mm512_xor_si512(a3, a1);
        if constexpr (!Z01) {
            a0 = _mm512_xor_si512(a0, gf256_mul_m512(a1, v01));
        }
        a1 = _mm512_xor_si512(a1, a0);
        if constexpr (!Z23) {
            a2 = _mm512_xor_si512(a2, gf256_mul_m512(a3, v23));
        }
        a3 = _mm512_xor_si512(a3, a2);
        storeu512(p0 + pos, a0);
        storeu512(p1 + pos, a1);
        storeu512(p2 + pos, a2);
        storeu512(p3 + pos, a3);
    }
}

template <bool Z02, bool Z01, bool Z23>
static CHEETAH_NOINLINE void sub_r4_cantor_inv_512_t(uint8_t* __restrict p0,
                                                     uint8_t* __restrict p1,
                                                     uint8_t* __restrict p2,
                                                     uint8_t* __restrict p3,
                                                     uint8_t m02,
                                                     uint8_t m01,
                                                     uint8_t m23,
                                                     size_t bytes) noexcept {
    const __m512i v02 = bcast_u8_512(m02);
    const __m512i v01 = bcast_u8_512(m01);
    const __m512i v23 = bcast_u8_512(m23);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        __m512i a0 = loadu512(p0 + pos);
        __m512i a1 = loadu512(p1 + pos);
        __m512i a2 = loadu512(p2 + pos);
        __m512i a3 = loadu512(p3 + pos);
        __m512i b0 = loadu512(p0 + pos + 64u);
        __m512i b1 = loadu512(p1 + pos + 64u);
        __m512i b2 = loadu512(p2 + pos + 64u);
        __m512i b3 = loadu512(p3 + pos + 64u);

        a1 = _mm512_xor_si512(a1, a0);
        b1 = _mm512_xor_si512(b1, b0);
        if constexpr (!Z01) {
            a0 = _mm512_xor_si512(a0, gf256_mul_m512(a1, v01));
            b0 = _mm512_xor_si512(b0, gf256_mul_m512(b1, v01));
        }

        a3 = _mm512_xor_si512(a3, a2);
        b3 = _mm512_xor_si512(b3, b2);
        if constexpr (!Z23) {
            a2 = _mm512_xor_si512(a2, gf256_mul_m512(a3, v23));
            b2 = _mm512_xor_si512(b2, gf256_mul_m512(b3, v23));
        }

        a2 = _mm512_xor_si512(a2, a0);
        b2 = _mm512_xor_si512(b2, b0);
        a3 = _mm512_xor_si512(a3, a1);
        b3 = _mm512_xor_si512(b3, b1);
        if constexpr (!Z02) {
            a0 = _mm512_xor_si512(a0, gf256_mul_m512(a2, v02));
            b0 = _mm512_xor_si512(b0, gf256_mul_m512(b2, v02));
            a1 = _mm512_xor_si512(a1, gf256_mul_m512(a3, v02));
            b1 = _mm512_xor_si512(b1, gf256_mul_m512(b3, v02));
        }

        storeu512(p0 + pos, a0);
        storeu512(p1 + pos, a1);
        storeu512(p2 + pos, a2);
        storeu512(p3 + pos, a3);
        storeu512(p0 + pos + 64u, b0);
        storeu512(p1 + pos + 64u, b1);
        storeu512(p2 + pos + 64u, b2);
        storeu512(p3 + pos + 64u, b3);
    }
    if (pos + 64u <= bytes) {
        __m512i a0 = loadu512(p0 + pos);
        __m512i a1 = loadu512(p1 + pos);
        __m512i a2 = loadu512(p2 + pos);
        __m512i a3 = loadu512(p3 + pos);
        a1 = _mm512_xor_si512(a1, a0);
        if constexpr (!Z01) {
            a0 = _mm512_xor_si512(a0, gf256_mul_m512(a1, v01));
        }
        a3 = _mm512_xor_si512(a3, a2);
        if constexpr (!Z23) {
            a2 = _mm512_xor_si512(a2, gf256_mul_m512(a3, v23));
        }
        a2 = _mm512_xor_si512(a2, a0);
        a3 = _mm512_xor_si512(a3, a1);
        if constexpr (!Z02) {
            a0 = _mm512_xor_si512(a0, gf256_mul_m512(a2, v02));
            a1 = _mm512_xor_si512(a1, gf256_mul_m512(a3, v02));
        }
        storeu512(p0 + pos, a0);
        storeu512(p1 + pos, a1);
        storeu512(p2 + pos, a2);
        storeu512(p3 + pos, a3);
    }
}

template <bool AllWrite, bool NtStore>
static CHEETAH_NOINLINE void sub_r4_cantor_fwd_to_ptrs_512_t(const uint8_t* __restrict src_base,
                                                             size_t src_stride,
                                                             uint8_t* const* __restrict dst4,
                                                             uint8_t write_mask,
                                                             uint8_t m02,
                                                             uint8_t m01,
                                                             uint8_t m23,
                                                             size_t bytes) noexcept {
    const __m512i v02 = bcast_u8_512(m02);
    const __m512i v01 = bcast_u8_512(m01);
    const __m512i v23 = bcast_u8_512(m23);
    const uint8_t* s0 = src_base;
    const uint8_t* s1 = s0 + src_stride;
    const uint8_t* s2 = s1 + src_stride;
    const uint8_t* s3 = s2 + src_stride;

    auto out512 = [](uint8_t* p, __m512i v) noexcept {
        if constexpr (NtStore) stream512(p, v);
        else storeu512(p, v);
    };
    auto out256 = [](uint8_t* p, __m256i v) noexcept {
        if constexpr (NtStore) stream256(p, v);
        else storeu256(p, v);
    };

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        __m512i a0 = loadu512(s0 + pos);
        __m512i a1 = loadu512(s1 + pos);
        __m512i a2 = loadu512(s2 + pos);
        __m512i a3 = loadu512(s3 + pos);
        __m512i b0 = loadu512(s0 + pos + 64u);
        __m512i b1 = loadu512(s1 + pos + 64u);
        __m512i b2 = loadu512(s2 + pos + 64u);
        __m512i b3 = loadu512(s3 + pos + 64u);

        a0 = _mm512_xor_si512(a0, gf256_mul_m512(a2, v02));
        b0 = _mm512_xor_si512(b0, gf256_mul_m512(b2, v02));
        a1 = _mm512_xor_si512(a1, gf256_mul_m512(a3, v02));
        b1 = _mm512_xor_si512(b1, gf256_mul_m512(b3, v02));
        a2 = _mm512_xor_si512(a2, a0);
        b2 = _mm512_xor_si512(b2, b0);
        a3 = _mm512_xor_si512(a3, a1);
        b3 = _mm512_xor_si512(b3, b1);

        a0 = _mm512_xor_si512(a0, gf256_mul_m512(a1, v01));
        b0 = _mm512_xor_si512(b0, gf256_mul_m512(b1, v01));
        a1 = _mm512_xor_si512(a1, a0);
        b1 = _mm512_xor_si512(b1, b0);

        a2 = _mm512_xor_si512(a2, gf256_mul_m512(a3, v23));
        b2 = _mm512_xor_si512(b2, gf256_mul_m512(b3, v23));
        a3 = _mm512_xor_si512(a3, a2);
        b3 = _mm512_xor_si512(b3, b2);

        if constexpr (AllWrite) {
            out512(dst4[0] + pos, a0); out512(dst4[0] + pos + 64u, b0);
            out512(dst4[1] + pos, a1); out512(dst4[1] + pos + 64u, b1);
            out512(dst4[2] + pos, a2); out512(dst4[2] + pos + 64u, b2);
            out512(dst4[3] + pos, a3); out512(dst4[3] + pos + 64u, b3);
        } else {
            if (write_mask & 1u) { out512(dst4[0] + pos, a0); out512(dst4[0] + pos + 64u, b0); }
            if (write_mask & 2u) { out512(dst4[1] + pos, a1); out512(dst4[1] + pos + 64u, b1); }
            if (write_mask & 4u) { out512(dst4[2] + pos, a2); out512(dst4[2] + pos + 64u, b2); }
            if (write_mask & 8u) { out512(dst4[3] + pos, a3); out512(dst4[3] + pos + 64u, b3); }
        }
    }
    if (pos + 64u <= bytes) {
        __m512i a0 = loadu512(s0 + pos);
        __m512i a1 = loadu512(s1 + pos);
        __m512i a2 = loadu512(s2 + pos);
        __m512i a3 = loadu512(s3 + pos);
        a0 = _mm512_xor_si512(a0, gf256_mul_m512(a2, v02));
        a1 = _mm512_xor_si512(a1, gf256_mul_m512(a3, v02));
        a2 = _mm512_xor_si512(a2, a0);
        a3 = _mm512_xor_si512(a3, a1);
        a0 = _mm512_xor_si512(a0, gf256_mul_m512(a1, v01));
        a1 = _mm512_xor_si512(a1, a0);
        a2 = _mm512_xor_si512(a2, gf256_mul_m512(a3, v23));
        a3 = _mm512_xor_si512(a3, a2);
        if constexpr (AllWrite) {
            out512(dst4[0] + pos, a0);
            out512(dst4[1] + pos, a1);
            out512(dst4[2] + pos, a2);
            out512(dst4[3] + pos, a3);
        } else {
            if (write_mask & 1u) out512(dst4[0] + pos, a0);
            if (write_mask & 2u) out512(dst4[1] + pos, a1);
            if (write_mask & 4u) out512(dst4[2] + pos, a2);
            if (write_mask & 8u) out512(dst4[3] + pos, a3);
        }
        pos += 64u;
    }
    if (pos + 32u <= bytes) {
        const __m256i y02 = _mm512_castsi512_si256(v02);
        const __m256i y01 = _mm512_castsi512_si256(v01);
        const __m256i y23 = _mm512_castsi512_si256(v23);
        __m256i d0 = loadu256(s0 + pos);
        __m256i d1 = loadu256(s1 + pos);
        __m256i d2 = loadu256(s2 + pos);
        __m256i d3 = loadu256(s3 + pos);
        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, y02));
        d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, y02));
        d2 = _mm256_xor_si256(d2, d0);
        d3 = _mm256_xor_si256(d3, d1);
        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, y01));
        d1 = _mm256_xor_si256(d1, d0);
        d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, y23));
        d3 = _mm256_xor_si256(d3, d2);
        if constexpr (AllWrite) {
            out256(dst4[0] + pos, d0);
            out256(dst4[1] + pos, d1);
            out256(dst4[2] + pos, d2);
            out256(dst4[3] + pos, d3);
        } else {
            if (write_mask & 1u) out256(dst4[0] + pos, d0);
            if (write_mask & 2u) out256(dst4[1] + pos, d1);
            if (write_mask & 4u) out256(dst4[2] + pos, d2);
            if (write_mask & 8u) out256(dst4[3] + pos, d3);
        }
    }
}

template <bool AllPresent>
static CHEETAH_NOINLINE void sub_r4_cantor_inv_from_ptrs_512_t(uint8_t* __restrict dst_base,
                                                               size_t dst_stride,
                                                               const uint8_t* const* __restrict src4,
                                                               uint8_t present_mask,
                                                               uint8_t m02,
                                                               uint8_t m01,
                                                               uint8_t m23,
                                                               size_t bytes) noexcept {
    const __m512i v02 = bcast_u8_512(m02);
    const __m512i v01 = bcast_u8_512(m01);
    const __m512i v23 = bcast_u8_512(m23);
    const __m512i z512 = _mm512_setzero_si512();
    uint8_t* d0p = dst_base;
    uint8_t* d1p = d0p + dst_stride;
    uint8_t* d2p = d1p + dst_stride;
    uint8_t* d3p = d2p + dst_stride;

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        __m512i a0, a1, a2, a3, b0, b1, b2, b3;
        if constexpr (AllPresent) {
            a0 = loadu512(src4[0] + pos); b0 = loadu512(src4[0] + pos + 64u);
            a1 = loadu512(src4[1] + pos); b1 = loadu512(src4[1] + pos + 64u);
            a2 = loadu512(src4[2] + pos); b2 = loadu512(src4[2] + pos + 64u);
            a3 = loadu512(src4[3] + pos); b3 = loadu512(src4[3] + pos + 64u);
        } else {
            a0 = (present_mask & 1u) ? loadu512(src4[0] + pos) : z512;
            b0 = (present_mask & 1u) ? loadu512(src4[0] + pos + 64u) : z512;
            a1 = (present_mask & 2u) ? loadu512(src4[1] + pos) : z512;
            b1 = (present_mask & 2u) ? loadu512(src4[1] + pos + 64u) : z512;
            a2 = (present_mask & 4u) ? loadu512(src4[2] + pos) : z512;
            b2 = (present_mask & 4u) ? loadu512(src4[2] + pos + 64u) : z512;
            a3 = (present_mask & 8u) ? loadu512(src4[3] + pos) : z512;
            b3 = (present_mask & 8u) ? loadu512(src4[3] + pos + 64u) : z512;
        }
        a1 = _mm512_xor_si512(a1, a0); b1 = _mm512_xor_si512(b1, b0);
        a0 = _mm512_xor_si512(a0, gf256_mul_m512(a1, v01));
        b0 = _mm512_xor_si512(b0, gf256_mul_m512(b1, v01));
        a3 = _mm512_xor_si512(a3, a2); b3 = _mm512_xor_si512(b3, b2);
        a2 = _mm512_xor_si512(a2, gf256_mul_m512(a3, v23));
        b2 = _mm512_xor_si512(b2, gf256_mul_m512(b3, v23));
        a2 = _mm512_xor_si512(a2, a0); b2 = _mm512_xor_si512(b2, b0);
        a3 = _mm512_xor_si512(a3, a1); b3 = _mm512_xor_si512(b3, b1);
        a0 = _mm512_xor_si512(a0, gf256_mul_m512(a2, v02));
        b0 = _mm512_xor_si512(b0, gf256_mul_m512(b2, v02));
        a1 = _mm512_xor_si512(a1, gf256_mul_m512(a3, v02));
        b1 = _mm512_xor_si512(b1, gf256_mul_m512(b3, v02));

        storeu512(d0p + pos, a0); storeu512(d0p + pos + 64u, b0);
        storeu512(d1p + pos, a1); storeu512(d1p + pos + 64u, b1);
        storeu512(d2p + pos, a2); storeu512(d2p + pos + 64u, b2);
        storeu512(d3p + pos, a3); storeu512(d3p + pos + 64u, b3);
    }
    if (pos + 64u <= bytes) {
        __m512i a0, a1, a2, a3;
        if constexpr (AllPresent) {
            a0 = loadu512(src4[0] + pos);
            a1 = loadu512(src4[1] + pos);
            a2 = loadu512(src4[2] + pos);
            a3 = loadu512(src4[3] + pos);
        } else {
            a0 = (present_mask & 1u) ? loadu512(src4[0] + pos) : z512;
            a1 = (present_mask & 2u) ? loadu512(src4[1] + pos) : z512;
            a2 = (present_mask & 4u) ? loadu512(src4[2] + pos) : z512;
            a3 = (present_mask & 8u) ? loadu512(src4[3] + pos) : z512;
        }
        a1 = _mm512_xor_si512(a1, a0);
        a0 = _mm512_xor_si512(a0, gf256_mul_m512(a1, v01));
        a3 = _mm512_xor_si512(a3, a2);
        a2 = _mm512_xor_si512(a2, gf256_mul_m512(a3, v23));
        a2 = _mm512_xor_si512(a2, a0);
        a3 = _mm512_xor_si512(a3, a1);
        a0 = _mm512_xor_si512(a0, gf256_mul_m512(a2, v02));
        a1 = _mm512_xor_si512(a1, gf256_mul_m512(a3, v02));
        storeu512(d0p + pos, a0);
        storeu512(d1p + pos, a1);
        storeu512(d2p + pos, a2);
        storeu512(d3p + pos, a3);
        pos += 64u;
    }
    if (pos + 32u <= bytes) {
        const __m256i y02 = _mm512_castsi512_si256(v02);
        const __m256i y01 = _mm512_castsi512_si256(v01);
        const __m256i y23 = _mm512_castsi512_si256(v23);
        const __m256i z256 = _mm256_setzero_si256();
        __m256i d0 = (AllPresent || (present_mask & 1u)) ? loadu256(src4[0] + pos) : z256;
        __m256i d1 = (AllPresent || (present_mask & 2u)) ? loadu256(src4[1] + pos) : z256;
        __m256i d2 = (AllPresent || (present_mask & 4u)) ? loadu256(src4[2] + pos) : z256;
        __m256i d3 = (AllPresent || (present_mask & 8u)) ? loadu256(src4[3] + pos) : z256;
        d1 = _mm256_xor_si256(d1, d0);
        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, y01));
        d3 = _mm256_xor_si256(d3, d2);
        d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, y23));
        d2 = _mm256_xor_si256(d2, d0);
        d3 = _mm256_xor_si256(d3, d1);
        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, y02));
        d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, y02));
        storeu256(d0p + pos, d0);
        storeu256(d1p + pos, d1);
        storeu256(d2p + pos, d2);
        storeu256(d3p + pos, d3);
    }
}

}  // namespace

void sub_r4_cantor_fwd_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                            uint8_t m02, uint8_t m01, uint8_t m23, size_t bytes) noexcept {
    const uint32_t mask = (m02 == 0u ? 4u : 0u) | (m01 == 0u ? 2u : 0u) | (m23 == 0u ? 1u : 0u);
    switch (mask) {
        case 0u: sub_r4_cantor_fwd_512_t<false, false, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 1u: sub_r4_cantor_fwd_512_t<false, false, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 2u: sub_r4_cantor_fwd_512_t<false, true, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 3u: sub_r4_cantor_fwd_512_t<false, true, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 4u: sub_r4_cantor_fwd_512_t<true, false, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 5u: sub_r4_cantor_fwd_512_t<true, false, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 6u: sub_r4_cantor_fwd_512_t<true, true, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        default: sub_r4_cantor_fwd_512_t<true, true, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
    }
}

void sub_r4_cantor_inv_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                            uint8_t m02, uint8_t m01, uint8_t m23, size_t bytes) noexcept {
    const uint32_t mask = (m02 == 0u ? 4u : 0u) | (m01 == 0u ? 2u : 0u) | (m23 == 0u ? 1u : 0u);
    switch (mask) {
        case 0u: sub_r4_cantor_inv_512_t<false, false, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 1u: sub_r4_cantor_inv_512_t<false, false, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 2u: sub_r4_cantor_inv_512_t<false, true, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 3u: sub_r4_cantor_inv_512_t<false, true, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 4u: sub_r4_cantor_inv_512_t<true, false, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 5u: sub_r4_cantor_inv_512_t<true, false, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 6u: sub_r4_cantor_inv_512_t<true, true, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        default: sub_r4_cantor_inv_512_t<true, true, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
    }
}

void sub_r4_cantor_fwd_to_ptrs_gfni(const uint8_t* src_base,
                                    size_t src_stride,
                                    uint8_t* const* dst4,
                                    uint8_t write_mask,
                                    uint8_t m02,
                                    uint8_t m01,
                                    uint8_t m23,
                                    size_t bytes,
                                    bool nt_store) noexcept {
    if (write_mask == 0u) return;
    bool aligned64 = nt_store;
    if (aligned64) {
        for (int k = 0; k < 4; ++k) {
            if (((write_mask >> k) & 1u) && (reinterpret_cast<uintptr_t>(dst4[k]) & 63u) != 0u) {
                aligned64 = false;
                break;
            }
        }
    }
    if ((write_mask & 0x0Fu) == 0x0Fu) {
        if (aligned64) sub_r4_cantor_fwd_to_ptrs_512_t<true, true>(src_base, src_stride, dst4, 0x0Fu, m02, m01, m23, bytes);
        else sub_r4_cantor_fwd_to_ptrs_512_t<true, false>(src_base, src_stride, dst4, 0x0Fu, m02, m01, m23, bytes);
    } else {
        if (aligned64) sub_r4_cantor_fwd_to_ptrs_512_t<false, true>(src_base, src_stride, dst4, write_mask, m02, m01, m23, bytes);
        else sub_r4_cantor_fwd_to_ptrs_512_t<false, false>(src_base, src_stride, dst4, write_mask, m02, m01, m23, bytes);
    }
}

void sub_r4_cantor_inv_from_ptrs_gfni(uint8_t* __restrict dst_base,
                                      size_t dst_stride,
                                      const uint8_t* const* __restrict src4,
                                      uint8_t present_mask,
                                      uint8_t m02,
                                      uint8_t m01,
                                      uint8_t m23,
                                      size_t bytes) noexcept {
    if (bytes == 0u) return;
    if (present_mask == 0u) {
        for (uint32_t r = 0u; r < 4u; ++r) std::memset(dst_base + r * dst_stride, 0, bytes);
        return;
    }
    if ((present_mask & 0x0Fu) == 0x0Fu) {
        sub_r4_cantor_inv_from_ptrs_512_t<true>(dst_base, dst_stride, src4, 0x0Fu, m02, m01, m23, bytes);
    } else {
        sub_r4_cantor_inv_from_ptrs_512_t<false>(dst_base, dst_stride, src4, present_mask, m02, m01, m23, bytes);
    }
}

CHEETAH_NOINLINE void sub_r4_cantor_inv_xor_acc_gfni(uint8_t* __restrict acc_base,
                                                     const uint8_t* __restrict tmp_base,
                                                     size_t row_step,
                                                     uint8_t m02,
                                                     uint8_t m01,
                                                     uint8_t m23,
                                                     size_t bytes) noexcept {
    const __m512i v02 = bcast_u8_512(m02);
    const __m512i v01 = bcast_u8_512(m01);
    const __m512i v23 = bcast_u8_512(m23);
    const uint8_t* s0 = tmp_base;
    const uint8_t* s1 = s0 + row_step;
    const uint8_t* s2 = s1 + row_step;
    const uint8_t* s3 = s2 + row_step;
    uint8_t* q0 = acc_base;
    uint8_t* q1 = q0 + row_step;
    uint8_t* q2 = q1 + row_step;
    uint8_t* q3 = q2 + row_step;

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        __m512i a0 = loadu512(s0 + pos); __m512i b0 = loadu512(s0 + pos + 64u);
        __m512i a1 = loadu512(s1 + pos); __m512i b1 = loadu512(s1 + pos + 64u);
        __m512i a2 = loadu512(s2 + pos); __m512i b2 = loadu512(s2 + pos + 64u);
        __m512i a3 = loadu512(s3 + pos); __m512i b3 = loadu512(s3 + pos + 64u);

        a1 = _mm512_xor_si512(a1, a0); b1 = _mm512_xor_si512(b1, b0);
        a0 = _mm512_xor_si512(a0, gf256_mul_m512(a1, v01));
        b0 = _mm512_xor_si512(b0, gf256_mul_m512(b1, v01));
        a3 = _mm512_xor_si512(a3, a2); b3 = _mm512_xor_si512(b3, b2);
        a2 = _mm512_xor_si512(a2, gf256_mul_m512(a3, v23));
        b2 = _mm512_xor_si512(b2, gf256_mul_m512(b3, v23));
        a2 = _mm512_xor_si512(a2, a0); b2 = _mm512_xor_si512(b2, b0);
        a3 = _mm512_xor_si512(a3, a1); b3 = _mm512_xor_si512(b3, b1);
        a0 = _mm512_xor_si512(a0, gf256_mul_m512(a2, v02));
        b0 = _mm512_xor_si512(b0, gf256_mul_m512(b2, v02));
        a1 = _mm512_xor_si512(a1, gf256_mul_m512(a3, v02));
        b1 = _mm512_xor_si512(b1, gf256_mul_m512(b3, v02));

        storeu512(q0 + pos, _mm512_xor_si512(loadu512(q0 + pos), a0));
        storeu512(q0 + pos + 64u, _mm512_xor_si512(loadu512(q0 + pos + 64u), b0));
        storeu512(q1 + pos, _mm512_xor_si512(loadu512(q1 + pos), a1));
        storeu512(q1 + pos + 64u, _mm512_xor_si512(loadu512(q1 + pos + 64u), b1));
        storeu512(q2 + pos, _mm512_xor_si512(loadu512(q2 + pos), a2));
        storeu512(q2 + pos + 64u, _mm512_xor_si512(loadu512(q2 + pos + 64u), b2));
        storeu512(q3 + pos, _mm512_xor_si512(loadu512(q3 + pos), a3));
        storeu512(q3 + pos + 64u, _mm512_xor_si512(loadu512(q3 + pos + 64u), b3));
    }
    if (pos + 64u <= bytes) {
        __m512i a0 = loadu512(s0 + pos);
        __m512i a1 = loadu512(s1 + pos);
        __m512i a2 = loadu512(s2 + pos);
        __m512i a3 = loadu512(s3 + pos);
        a1 = _mm512_xor_si512(a1, a0);
        a0 = _mm512_xor_si512(a0, gf256_mul_m512(a1, v01));
        a3 = _mm512_xor_si512(a3, a2);
        a2 = _mm512_xor_si512(a2, gf256_mul_m512(a3, v23));
        a2 = _mm512_xor_si512(a2, a0);
        a3 = _mm512_xor_si512(a3, a1);
        a0 = _mm512_xor_si512(a0, gf256_mul_m512(a2, v02));
        a1 = _mm512_xor_si512(a1, gf256_mul_m512(a3, v02));
        storeu512(q0 + pos, _mm512_xor_si512(loadu512(q0 + pos), a0));
        storeu512(q1 + pos, _mm512_xor_si512(loadu512(q1 + pos), a1));
        storeu512(q2 + pos, _mm512_xor_si512(loadu512(q2 + pos), a2));
        storeu512(q3 + pos, _mm512_xor_si512(loadu512(q3 + pos), a3));
        pos += 64u;
    }
    if (pos + 32u <= bytes) {
        const __m256i y02 = _mm512_castsi512_si256(v02);
        const __m256i y01 = _mm512_castsi512_si256(v01);
        const __m256i y23 = _mm512_castsi512_si256(v23);
        __m256i d0 = loadu256(s0 + pos);
        __m256i d1 = loadu256(s1 + pos);
        __m256i d2 = loadu256(s2 + pos);
        __m256i d3 = loadu256(s3 + pos);
        d1 = _mm256_xor_si256(d1, d0);
        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, y01));
        d3 = _mm256_xor_si256(d3, d2);
        d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, y23));
        d2 = _mm256_xor_si256(d2, d0);
        d3 = _mm256_xor_si256(d3, d1);
        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, y02));
        d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, y02));
        storeu256(q0 + pos, _mm256_xor_si256(loadu256(q0 + pos), d0));
        storeu256(q1 + pos, _mm256_xor_si256(loadu256(q1 + pos), d1));
        storeu256(q2 + pos, _mm256_xor_si256(loadu256(q2 + pos), d2));
        storeu256(q3 + pos, _mm256_xor_si256(loadu256(q3 + pos), d3));
    }
}

// ============================================================================
// Group 4: Pure-GF(2^8) Fused Radix-8 Kernels (2x-Unrolled 128B/iter ZMM, 0 Spills!)
//   16 row ZMMs + 7 hoisted twiddle ZMMs = 23/32 ZMMs!
// ============================================================================

namespace {

template <bool ZHi>
static CHEETAH_FORCE_INLINE void r8_fwd_core_512(
    __m512i& d0, __m512i& d1, __m512i& d2, __m512i& d3,
    __m512i& d4, __m512i& d5, __m512i& d6, __m512i& d7,
    __m512i vhi, __m512i vm0, __m512i vm1,
    __m512i vl0, __m512i vl1, __m512i vl2, __m512i vl3) noexcept {
    if constexpr (!ZHi) {
        d0 = _mm512_xor_si512(d0, gf256_mul_m512(d4, vhi));
        d1 = _mm512_xor_si512(d1, gf256_mul_m512(d5, vhi));
        d2 = _mm512_xor_si512(d2, gf256_mul_m512(d6, vhi));
        d3 = _mm512_xor_si512(d3, gf256_mul_m512(d7, vhi));
    }
    d4 = _mm512_xor_si512(d4, d0);
    d5 = _mm512_xor_si512(d5, d1);
    d6 = _mm512_xor_si512(d6, d2);
    d7 = _mm512_xor_si512(d7, d3);

    d0 = _mm512_xor_si512(d0, gf256_mul_m512(d2, vm0));
    d1 = _mm512_xor_si512(d1, gf256_mul_m512(d3, vm0));
    d4 = _mm512_xor_si512(d4, gf256_mul_m512(d6, vm1));
    d5 = _mm512_xor_si512(d5, gf256_mul_m512(d7, vm1));
    d2 = _mm512_xor_si512(d2, d0);
    d3 = _mm512_xor_si512(d3, d1);
    d6 = _mm512_xor_si512(d6, d4);
    d7 = _mm512_xor_si512(d7, d5);

    d0 = _mm512_xor_si512(d0, gf256_mul_m512(d1, vl0));
    d2 = _mm512_xor_si512(d2, gf256_mul_m512(d3, vl1));
    d4 = _mm512_xor_si512(d4, gf256_mul_m512(d5, vl2));
    d6 = _mm512_xor_si512(d6, gf256_mul_m512(d7, vl3));
    d1 = _mm512_xor_si512(d1, d0);
    d3 = _mm512_xor_si512(d3, d2);
    d5 = _mm512_xor_si512(d5, d4);
    d7 = _mm512_xor_si512(d7, d6);
}

template <bool ZHi>
static CHEETAH_FORCE_INLINE void r8_inv_core_512(
    __m512i& d0, __m512i& d1, __m512i& d2, __m512i& d3,
    __m512i& d4, __m512i& d5, __m512i& d6, __m512i& d7,
    __m512i vhi, __m512i vm0, __m512i vm1,
    __m512i vl0, __m512i vl1, __m512i vl2, __m512i vl3) noexcept {
    d1 = _mm512_xor_si512(d1, d0);
    d3 = _mm512_xor_si512(d3, d2);
    d5 = _mm512_xor_si512(d5, d4);
    d7 = _mm512_xor_si512(d7, d6);
    d0 = _mm512_xor_si512(d0, gf256_mul_m512(d1, vl0));
    d2 = _mm512_xor_si512(d2, gf256_mul_m512(d3, vl1));
    d4 = _mm512_xor_si512(d4, gf256_mul_m512(d5, vl2));
    d6 = _mm512_xor_si512(d6, gf256_mul_m512(d7, vl3));

    d2 = _mm512_xor_si512(d2, d0);
    d3 = _mm512_xor_si512(d3, d1);
    d6 = _mm512_xor_si512(d6, d4);
    d7 = _mm512_xor_si512(d7, d5);
    d0 = _mm512_xor_si512(d0, gf256_mul_m512(d2, vm0));
    d1 = _mm512_xor_si512(d1, gf256_mul_m512(d3, vm0));
    d4 = _mm512_xor_si512(d4, gf256_mul_m512(d6, vm1));
    d5 = _mm512_xor_si512(d5, gf256_mul_m512(d7, vm1));

    d4 = _mm512_xor_si512(d4, d0);
    d5 = _mm512_xor_si512(d5, d1);
    d6 = _mm512_xor_si512(d6, d2);
    d7 = _mm512_xor_si512(d7, d3);
    if constexpr (!ZHi) {
        d0 = _mm512_xor_si512(d0, gf256_mul_m512(d4, vhi));
        d1 = _mm512_xor_si512(d1, gf256_mul_m512(d5, vhi));
        d2 = _mm512_xor_si512(d2, gf256_mul_m512(d6, vhi));
        d3 = _mm512_xor_si512(d3, gf256_mul_m512(d7, vhi));
    }
}

template <bool ZHi>
static CHEETAH_FORCE_INLINE void r8_fwd_core_256(
    __m256i& d0, __m256i& d1, __m256i& d2, __m256i& d3,
    __m256i& d4, __m256i& d5, __m256i& d6, __m256i& d7,
    __m256i vhi, __m256i vm0, __m256i vm1,
    __m256i vl0, __m256i vl1, __m256i vl2, __m256i vl3) noexcept {
    if constexpr (!ZHi) {
        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
        d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
        d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
        d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
    }
    d4 = _mm256_xor_si256(d4, d0);
    d5 = _mm256_xor_si256(d5, d1);
    d6 = _mm256_xor_si256(d6, d2);
    d7 = _mm256_xor_si256(d7, d3);

    d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
    d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
    d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
    d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
    d2 = _mm256_xor_si256(d2, d0);
    d3 = _mm256_xor_si256(d3, d1);
    d6 = _mm256_xor_si256(d6, d4);
    d7 = _mm256_xor_si256(d7, d5);

    d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
    d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
    d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
    d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
    d1 = _mm256_xor_si256(d1, d0);
    d3 = _mm256_xor_si256(d3, d2);
    d5 = _mm256_xor_si256(d5, d4);
    d7 = _mm256_xor_si256(d7, d6);
}

template <bool ZHi>
static CHEETAH_FORCE_INLINE void r8_inv_core_256(
    __m256i& d0, __m256i& d1, __m256i& d2, __m256i& d3,
    __m256i& d4, __m256i& d5, __m256i& d6, __m256i& d7,
    __m256i vhi, __m256i vm0, __m256i vm1,
    __m256i vl0, __m256i vl1, __m256i vl2, __m256i vl3) noexcept {
    d1 = _mm256_xor_si256(d1, d0);
    d3 = _mm256_xor_si256(d3, d2);
    d5 = _mm256_xor_si256(d5, d4);
    d7 = _mm256_xor_si256(d7, d6);
    d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
    d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
    d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
    d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));

    d2 = _mm256_xor_si256(d2, d0);
    d3 = _mm256_xor_si256(d3, d1);
    d6 = _mm256_xor_si256(d6, d4);
    d7 = _mm256_xor_si256(d7, d5);
    d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
    d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
    d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
    d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));

    d4 = _mm256_xor_si256(d4, d0);
    d5 = _mm256_xor_si256(d5, d1);
    d6 = _mm256_xor_si256(d6, d2);
    d7 = _mm256_xor_si256(d7, d3);
    if constexpr (!ZHi) {
        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
        d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
        d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
        d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
    }
}

template <bool ZHi>
static CHEETAH_NOINLINE void sub_r8_fwd_512_t(uint8_t* __restrict base,
                                              size_t row_step,
                                              const uint8_t* __restrict tw7,
                                              size_t bytes) noexcept {
    const __m512i vhi = bcast_u8_512(tw7[0]);
    const __m512i vm0 = bcast_u8_512(tw7[1]);
    const __m512i vm1 = bcast_u8_512(tw7[2]);
    const __m512i vl0 = bcast_u8_512(tw7[3]);
    const __m512i vl1 = bcast_u8_512(tw7[4]);
    const __m512i vl2 = bcast_u8_512(tw7[5]);
    const __m512i vl3 = bcast_u8_512(tw7[6]);

    uint8_t* p0 = base;
    uint8_t* p1 = p0 + row_step;
    uint8_t* p2 = p1 + row_step;
    uint8_t* p3 = p2 + row_step;
    uint8_t* p4 = p3 + row_step;
    uint8_t* p5 = p4 + row_step;
    uint8_t* p6 = p5 + row_step;
    uint8_t* p7 = p6 + row_step;

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        {
            __m512i a0 = loadu512(p0 + pos), a1 = loadu512(p1 + pos);
            __m512i a2 = loadu512(p2 + pos), a3 = loadu512(p3 + pos);
            __m512i a4 = loadu512(p4 + pos), a5 = loadu512(p5 + pos);
            __m512i a6 = loadu512(p6 + pos), a7 = loadu512(p7 + pos);
            r8_fwd_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
            storeu512(p0 + pos, a0); storeu512(p1 + pos, a1);
            storeu512(p2 + pos, a2); storeu512(p3 + pos, a3);
            storeu512(p4 + pos, a4); storeu512(p5 + pos, a5);
            storeu512(p6 + pos, a6); storeu512(p7 + pos, a7);
        }
        {
            __m512i b0 = loadu512(p0 + pos + 64u), b1 = loadu512(p1 + pos + 64u);
            __m512i b2 = loadu512(p2 + pos + 64u), b3 = loadu512(p3 + pos + 64u);
            __m512i b4 = loadu512(p4 + pos + 64u), b5 = loadu512(p5 + pos + 64u);
            __m512i b6 = loadu512(p6 + pos + 64u), b7 = loadu512(p7 + pos + 64u);
            r8_fwd_core_512<ZHi>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
            storeu512(p0 + pos + 64u, b0); storeu512(p1 + pos + 64u, b1);
            storeu512(p2 + pos + 64u, b2); storeu512(p3 + pos + 64u, b3);
            storeu512(p4 + pos + 64u, b4); storeu512(p5 + pos + 64u, b5);
            storeu512(p6 + pos + 64u, b6); storeu512(p7 + pos + 64u, b7);
        }
    }
    if (pos + 64u <= bytes) {
        __m512i a0 = loadu512(p0 + pos); __m512i a1 = loadu512(p1 + pos);
        __m512i a2 = loadu512(p2 + pos); __m512i a3 = loadu512(p3 + pos);
        __m512i a4 = loadu512(p4 + pos); __m512i a5 = loadu512(p5 + pos);
        __m512i a6 = loadu512(p6 + pos); __m512i a7 = loadu512(p7 + pos);
        r8_fwd_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
        storeu512(p0 + pos, a0); storeu512(p1 + pos, a1);
        storeu512(p2 + pos, a2); storeu512(p3 + pos, a3);
        storeu512(p4 + pos, a4); storeu512(p5 + pos, a5);
        storeu512(p6 + pos, a6); storeu512(p7 + pos, a7);
        pos += 64u;
    }
    if (pos + 32u <= bytes) {
        __m256i d0 = loadu256(p0 + pos); __m256i d1 = loadu256(p1 + pos);
        __m256i d2 = loadu256(p2 + pos); __m256i d3 = loadu256(p3 + pos);
        __m256i d4 = loadu256(p4 + pos); __m256i d5 = loadu256(p5 + pos);
        __m256i d6 = loadu256(p6 + pos); __m256i d7 = loadu256(p7 + pos);
        r8_fwd_core_256<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7,
                             _mm512_castsi512_si256(vhi), _mm512_castsi512_si256(vm0),
                             _mm512_castsi512_si256(vm1), _mm512_castsi512_si256(vl0),
                             _mm512_castsi512_si256(vl1), _mm512_castsi512_si256(vl2),
                             _mm512_castsi512_si256(vl3));
        storeu256(p0 + pos, d0); storeu256(p1 + pos, d1);
        storeu256(p2 + pos, d2); storeu256(p3 + pos, d3);
        storeu256(p4 + pos, d4); storeu256(p5 + pos, d5);
        storeu256(p6 + pos, d6); storeu256(p7 + pos, d7);
    }
}

template <bool ZHi>
static CHEETAH_NOINLINE void sub_r8_inv_512_t(uint8_t* __restrict base,
                                              size_t row_step,
                                              const uint8_t* __restrict tw7,
                                              size_t bytes) noexcept {
    const __m512i vhi = bcast_u8_512(tw7[0]);
    const __m512i vm0 = bcast_u8_512(tw7[1]);
    const __m512i vm1 = bcast_u8_512(tw7[2]);
    const __m512i vl0 = bcast_u8_512(tw7[3]);
    const __m512i vl1 = bcast_u8_512(tw7[4]);
    const __m512i vl2 = bcast_u8_512(tw7[5]);
    const __m512i vl3 = bcast_u8_512(tw7[6]);

    uint8_t* p0 = base;
    uint8_t* p1 = p0 + row_step;
    uint8_t* p2 = p1 + row_step;
    uint8_t* p3 = p2 + row_step;
    uint8_t* p4 = p3 + row_step;
    uint8_t* p5 = p4 + row_step;
    uint8_t* p6 = p5 + row_step;
    uint8_t* p7 = p6 + row_step;

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        {
            __m512i a0 = loadu512(p0 + pos), a1 = loadu512(p1 + pos);
            __m512i a2 = loadu512(p2 + pos), a3 = loadu512(p3 + pos);
            __m512i a4 = loadu512(p4 + pos), a5 = loadu512(p5 + pos);
            __m512i a6 = loadu512(p6 + pos), a7 = loadu512(p7 + pos);
            r8_inv_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
            storeu512(p0 + pos, a0); storeu512(p1 + pos, a1);
            storeu512(p2 + pos, a2); storeu512(p3 + pos, a3);
            storeu512(p4 + pos, a4); storeu512(p5 + pos, a5);
            storeu512(p6 + pos, a6); storeu512(p7 + pos, a7);
        }
        {
            __m512i b0 = loadu512(p0 + pos + 64u), b1 = loadu512(p1 + pos + 64u);
            __m512i b2 = loadu512(p2 + pos + 64u), b3 = loadu512(p3 + pos + 64u);
            __m512i b4 = loadu512(p4 + pos + 64u), b5 = loadu512(p5 + pos + 64u);
            __m512i b6 = loadu512(p6 + pos + 64u), b7 = loadu512(p7 + pos + 64u);
            r8_inv_core_512<ZHi>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
            storeu512(p0 + pos + 64u, b0); storeu512(p1 + pos + 64u, b1);
            storeu512(p2 + pos + 64u, b2); storeu512(p3 + pos + 64u, b3);
            storeu512(p4 + pos + 64u, b4); storeu512(p5 + pos + 64u, b5);
            storeu512(p6 + pos + 64u, b6); storeu512(p7 + pos + 64u, b7);
        }
    }
    if (pos + 64u <= bytes) {
        __m512i a0 = loadu512(p0 + pos); __m512i a1 = loadu512(p1 + pos);
        __m512i a2 = loadu512(p2 + pos); __m512i a3 = loadu512(p3 + pos);
        __m512i a4 = loadu512(p4 + pos); __m512i a5 = loadu512(p5 + pos);
        __m512i a6 = loadu512(p6 + pos); __m512i a7 = loadu512(p7 + pos);
        r8_inv_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
        storeu512(p0 + pos, a0); storeu512(p1 + pos, a1);
        storeu512(p2 + pos, a2); storeu512(p3 + pos, a3);
        storeu512(p4 + pos, a4); storeu512(p5 + pos, a5);
        storeu512(p6 + pos, a6); storeu512(p7 + pos, a7);
        pos += 64u;
    }
    if (pos + 32u <= bytes) {
        __m256i d0 = loadu256(p0 + pos); __m256i d1 = loadu256(p1 + pos);
        __m256i d2 = loadu256(p2 + pos); __m256i d3 = loadu256(p3 + pos);
        __m256i d4 = loadu256(p4 + pos); __m256i d5 = loadu256(p5 + pos);
        __m256i d6 = loadu256(p6 + pos); __m256i d7 = loadu256(p7 + pos);
        r8_inv_core_256<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7,
                             _mm512_castsi512_si256(vhi), _mm512_castsi512_si256(vm0),
                             _mm512_castsi512_si256(vm1), _mm512_castsi512_si256(vl0),
                             _mm512_castsi512_si256(vl1), _mm512_castsi512_si256(vl2),
                             _mm512_castsi512_si256(vl3));
        storeu256(p0 + pos, d0); storeu256(p1 + pos, d1);
        storeu256(p2 + pos, d2); storeu256(p3 + pos, d3);
        storeu256(p4 + pos, d4); storeu256(p5 + pos, d5);
        storeu256(p6 + pos, d6); storeu256(p7 + pos, d7);
    }
}

template <bool ZHi>
static CHEETAH_NOINLINE void sub_r8_fwd_oop_512_t(uint8_t* __restrict dst_base,
                                                  const uint8_t* __restrict src_base,
                                                  size_t row_step,
                                                  const uint8_t* __restrict tw7,
                                                  size_t bytes) noexcept {
    const __m512i vhi = bcast_u8_512(tw7[0]);
    const __m512i vm0 = bcast_u8_512(tw7[1]);
    const __m512i vm1 = bcast_u8_512(tw7[2]);
    const __m512i vl0 = bcast_u8_512(tw7[3]);
    const __m512i vl1 = bcast_u8_512(tw7[4]);
    const __m512i vl2 = bcast_u8_512(tw7[5]);
    const __m512i vl3 = bcast_u8_512(tw7[6]);

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const uint8_t* sp = src_base + pos;
        __m512i a0 = loadu512(sp); __m512i b0 = loadu512(sp + 64u); sp += row_step;
        __m512i a1 = loadu512(sp); __m512i b1 = loadu512(sp + 64u); sp += row_step;
        __m512i a2 = loadu512(sp); __m512i b2 = loadu512(sp + 64u); sp += row_step;
        __m512i a3 = loadu512(sp); __m512i b3 = loadu512(sp + 64u); sp += row_step;
        __m512i a4 = loadu512(sp); __m512i b4 = loadu512(sp + 64u); sp += row_step;
        __m512i a5 = loadu512(sp); __m512i b5 = loadu512(sp + 64u); sp += row_step;
        __m512i a6 = loadu512(sp); __m512i b6 = loadu512(sp + 64u); sp += row_step;
        __m512i a7 = loadu512(sp); __m512i b7 = loadu512(sp + 64u);

        r8_fwd_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
        r8_fwd_core_512<ZHi>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);

        uint8_t* dp = dst_base + pos;
        storeu512(dp, a0); storeu512(dp + 64u, b0); dp += row_step;
        storeu512(dp, a1); storeu512(dp + 64u, b1); dp += row_step;
        storeu512(dp, a2); storeu512(dp + 64u, b2); dp += row_step;
        storeu512(dp, a3); storeu512(dp + 64u, b3); dp += row_step;
        storeu512(dp, a4); storeu512(dp + 64u, b4); dp += row_step;
        storeu512(dp, a5); storeu512(dp + 64u, b5); dp += row_step;
        storeu512(dp, a6); storeu512(dp + 64u, b6); dp += row_step;
        storeu512(dp, a7); storeu512(dp + 64u, b7);
    }
    if (pos + 64u <= bytes) {
        const uint8_t* sp = src_base + pos;
        __m512i a0 = loadu512(sp); sp += row_step;
        __m512i a1 = loadu512(sp); sp += row_step;
        __m512i a2 = loadu512(sp); sp += row_step;
        __m512i a3 = loadu512(sp); sp += row_step;
        __m512i a4 = loadu512(sp); sp += row_step;
        __m512i a5 = loadu512(sp); sp += row_step;
        __m512i a6 = loadu512(sp); sp += row_step;
        __m512i a7 = loadu512(sp);
        r8_fwd_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
        uint8_t* dp = dst_base + pos;
        storeu512(dp, a0); dp += row_step;
        storeu512(dp, a1); dp += row_step;
        storeu512(dp, a2); dp += row_step;
        storeu512(dp, a3); dp += row_step;
        storeu512(dp, a4); dp += row_step;
        storeu512(dp, a5); dp += row_step;
        storeu512(dp, a6); dp += row_step;
        storeu512(dp, a7);
        pos += 64u;
    }
    if (pos + 32u <= bytes) {
        const uint8_t* sp = src_base + pos;
        __m256i d0 = loadu256(sp); sp += row_step;
        __m256i d1 = loadu256(sp); sp += row_step;
        __m256i d2 = loadu256(sp); sp += row_step;
        __m256i d3 = loadu256(sp); sp += row_step;
        __m256i d4 = loadu256(sp); sp += row_step;
        __m256i d5 = loadu256(sp); sp += row_step;
        __m256i d6 = loadu256(sp); sp += row_step;
        __m256i d7 = loadu256(sp);
        r8_fwd_core_256<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7,
                             _mm512_castsi512_si256(vhi), _mm512_castsi512_si256(vm0),
                             _mm512_castsi512_si256(vm1), _mm512_castsi512_si256(vl0),
                             _mm512_castsi512_si256(vl1), _mm512_castsi512_si256(vl2),
                             _mm512_castsi512_si256(vl3));
        uint8_t* dp = dst_base + pos;
        storeu256(dp, d0); dp += row_step;
        storeu256(dp, d1); dp += row_step;
        storeu256(dp, d2); dp += row_step;
        storeu256(dp, d3); dp += row_step;
        storeu256(dp, d4); dp += row_step;
        storeu256(dp, d5); dp += row_step;
        storeu256(dp, d6); dp += row_step;
        storeu256(dp, d7);
    }
}

template <bool ZHi, bool AllWrite, bool NtStore>
static CHEETAH_NOINLINE void sub_r8_fwd_to_ptrs_512_t(const uint8_t* __restrict src_base,
                                                      size_t src_stride,
                                                      uint8_t* const* __restrict dst8,
                                                      uint8_t write_mask,
                                                      const uint8_t* __restrict tw7,
                                                      size_t bytes) noexcept {
    const __m512i vhi = bcast_u8_512(tw7[0]);
    const __m512i vm0 = bcast_u8_512(tw7[1]);
    const __m512i vm1 = bcast_u8_512(tw7[2]);
    const __m512i vl0 = bcast_u8_512(tw7[3]);
    const __m512i vl1 = bcast_u8_512(tw7[4]);
    const __m512i vl2 = bcast_u8_512(tw7[5]);
    const __m512i vl3 = bcast_u8_512(tw7[6]);

    auto out512 = [](uint8_t* p, __m512i v) noexcept {
        if constexpr (NtStore) stream512(p, v);
        else storeu512(p, v);
    };
    auto out256 = [](uint8_t* p, __m256i v) noexcept {
        if constexpr (NtStore) stream256(p, v);
        else storeu256(p, v);
    };

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const uint8_t* sp = src_base + pos;
        __m512i a0 = loadu512(sp); __m512i b0 = loadu512(sp + 64u); sp += src_stride;
        __m512i a1 = loadu512(sp); __m512i b1 = loadu512(sp + 64u); sp += src_stride;
        __m512i a2 = loadu512(sp); __m512i b2 = loadu512(sp + 64u); sp += src_stride;
        __m512i a3 = loadu512(sp); __m512i b3 = loadu512(sp + 64u); sp += src_stride;
        __m512i a4 = loadu512(sp); __m512i b4 = loadu512(sp + 64u); sp += src_stride;
        __m512i a5 = loadu512(sp); __m512i b5 = loadu512(sp + 64u); sp += src_stride;
        __m512i a6 = loadu512(sp); __m512i b6 = loadu512(sp + 64u); sp += src_stride;
        __m512i a7 = loadu512(sp); __m512i b7 = loadu512(sp + 64u);

        if constexpr (AllWrite) {
            r8_fwd_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
            r8_fwd_core_512<ZHi>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
            out512(dst8[0] + pos, a0); out512(dst8[0] + pos + 64u, b0);
            out512(dst8[1] + pos, a1); out512(dst8[1] + pos + 64u, b1);
            out512(dst8[2] + pos, a2); out512(dst8[2] + pos + 64u, b2);
            out512(dst8[3] + pos, a3); out512(dst8[3] + pos + 64u, b3);
            out512(dst8[4] + pos, a4); out512(dst8[4] + pos + 64u, b4);
            out512(dst8[5] + pos, a5); out512(dst8[5] + pos + 64u, b5);
            out512(dst8[6] + pos, a6); out512(dst8[6] + pos + 64u, b6);
            out512(dst8[7] + pos, a7); out512(dst8[7] + pos + 64u, b7);
        } else {
            if constexpr (!ZHi) {
                a0 = _mm512_xor_si512(a0, gf256_mul_m512(a4, vhi));
                b0 = _mm512_xor_si512(b0, gf256_mul_m512(b4, vhi));
                a1 = _mm512_xor_si512(a1, gf256_mul_m512(a5, vhi));
                b1 = _mm512_xor_si512(b1, gf256_mul_m512(b5, vhi));
                a2 = _mm512_xor_si512(a2, gf256_mul_m512(a6, vhi));
                b2 = _mm512_xor_si512(b2, gf256_mul_m512(b6, vhi));
                a3 = _mm512_xor_si512(a3, gf256_mul_m512(a7, vhi));
                b3 = _mm512_xor_si512(b3, gf256_mul_m512(b7, vhi));
            }
            a4 = _mm512_xor_si512(a4, a0); b4 = _mm512_xor_si512(b4, b0);
            a5 = _mm512_xor_si512(a5, a1); b5 = _mm512_xor_si512(b5, b1);
            a6 = _mm512_xor_si512(a6, a2); b6 = _mm512_xor_si512(b6, b2);
            a7 = _mm512_xor_si512(a7, a3); b7 = _mm512_xor_si512(b7, b3);

            if (write_mask & 0x0Fu) {
                a0 = _mm512_xor_si512(a0, gf256_mul_m512(a2, vm0));
                b0 = _mm512_xor_si512(b0, gf256_mul_m512(b2, vm0));
                a1 = _mm512_xor_si512(a1, gf256_mul_m512(a3, vm0));
                b1 = _mm512_xor_si512(b1, gf256_mul_m512(b3, vm0));
                a2 = _mm512_xor_si512(a2, a0); b2 = _mm512_xor_si512(b2, b0);
                a3 = _mm512_xor_si512(a3, a1); b3 = _mm512_xor_si512(b3, b1);

                a0 = _mm512_xor_si512(a0, gf256_mul_m512(a1, vl0));
                b0 = _mm512_xor_si512(b0, gf256_mul_m512(b1, vl0));
                a2 = _mm512_xor_si512(a2, gf256_mul_m512(a3, vl1));
                b2 = _mm512_xor_si512(b2, gf256_mul_m512(b3, vl1));
                a1 = _mm512_xor_si512(a1, a0); b1 = _mm512_xor_si512(b1, b0);
                a3 = _mm512_xor_si512(a3, a2); b3 = _mm512_xor_si512(b3, b2);

                if (write_mask & 0x01u) { out512(dst8[0] + pos, a0); out512(dst8[0] + pos + 64u, b0); }
                if (write_mask & 0x02u) { out512(dst8[1] + pos, a1); out512(dst8[1] + pos + 64u, b1); }
                if (write_mask & 0x04u) { out512(dst8[2] + pos, a2); out512(dst8[2] + pos + 64u, b2); }
                if (write_mask & 0x08u) { out512(dst8[3] + pos, a3); out512(dst8[3] + pos + 64u, b3); }
            }
            if (write_mask & 0xF0u) {
                a4 = _mm512_xor_si512(a4, gf256_mul_m512(a6, vm1));
                b4 = _mm512_xor_si512(b4, gf256_mul_m512(b6, vm1));
                a5 = _mm512_xor_si512(a5, gf256_mul_m512(a7, vm1));
                b5 = _mm512_xor_si512(b5, gf256_mul_m512(b7, vm1));
                a6 = _mm512_xor_si512(a6, a4); b6 = _mm512_xor_si512(b6, b4);
                a7 = _mm512_xor_si512(a7, a5); b7 = _mm512_xor_si512(b7, b5);

                a4 = _mm512_xor_si512(a4, gf256_mul_m512(a5, vl2));
                b4 = _mm512_xor_si512(b4, gf256_mul_m512(b5, vl2));
                a6 = _mm512_xor_si512(a6, gf256_mul_m512(a7, vl3));
                b6 = _mm512_xor_si512(b6, gf256_mul_m512(b7, vl3));
                a5 = _mm512_xor_si512(a5, a4); b5 = _mm512_xor_si512(b5, b4);
                a7 = _mm512_xor_si512(a7, a6); b7 = _mm512_xor_si512(b7, b6);

                if (write_mask & 0x10u) { out512(dst8[4] + pos, a4); out512(dst8[4] + pos + 64u, b4); }
                if (write_mask & 0x20u) { out512(dst8[5] + pos, a5); out512(dst8[5] + pos + 64u, b5); }
                if (write_mask & 0x40u) { out512(dst8[6] + pos, a6); out512(dst8[6] + pos + 64u, b6); }
                if (write_mask & 0x80u) { out512(dst8[7] + pos, a7); out512(dst8[7] + pos + 64u, b7); }
            }
        }
    }
    if (pos + 64u <= bytes) {
        const uint8_t* sp = src_base + pos;
        __m512i a0 = loadu512(sp); sp += src_stride;
        __m512i a1 = loadu512(sp); sp += src_stride;
        __m512i a2 = loadu512(sp); sp += src_stride;
        __m512i a3 = loadu512(sp); sp += src_stride;
        __m512i a4 = loadu512(sp); sp += src_stride;
        __m512i a5 = loadu512(sp); sp += src_stride;
        __m512i a6 = loadu512(sp); sp += src_stride;
        __m512i a7 = loadu512(sp);
        r8_fwd_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
        if constexpr (AllWrite) {
            out512(dst8[0] + pos, a0); out512(dst8[1] + pos, a1);
            out512(dst8[2] + pos, a2); out512(dst8[3] + pos, a3);
            out512(dst8[4] + pos, a4); out512(dst8[5] + pos, a5);
            out512(dst8[6] + pos, a6); out512(dst8[7] + pos, a7);
        } else {
            if (write_mask & 0x01u) out512(dst8[0] + pos, a0);
            if (write_mask & 0x02u) out512(dst8[1] + pos, a1);
            if (write_mask & 0x04u) out512(dst8[2] + pos, a2);
            if (write_mask & 0x08u) out512(dst8[3] + pos, a3);
            if (write_mask & 0x10u) out512(dst8[4] + pos, a4);
            if (write_mask & 0x20u) out512(dst8[5] + pos, a5);
            if (write_mask & 0x40u) out512(dst8[6] + pos, a6);
            if (write_mask & 0x80u) out512(dst8[7] + pos, a7);
        }
        pos += 64u;
    }
    if (pos + 32u <= bytes) {
        const uint8_t* sp = src_base + pos;
        __m256i d0 = loadu256(sp); sp += src_stride;
        __m256i d1 = loadu256(sp); sp += src_stride;
        __m256i d2 = loadu256(sp); sp += src_stride;
        __m256i d3 = loadu256(sp); sp += src_stride;
        __m256i d4 = loadu256(sp); sp += src_stride;
        __m256i d5 = loadu256(sp); sp += src_stride;
        __m256i d6 = loadu256(sp); sp += src_stride;
        __m256i d7 = loadu256(sp);
        r8_fwd_core_256<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7,
                             _mm512_castsi512_si256(vhi), _mm512_castsi512_si256(vm0),
                             _mm512_castsi512_si256(vm1), _mm512_castsi512_si256(vl0),
                             _mm512_castsi512_si256(vl1), _mm512_castsi512_si256(vl2),
                             _mm512_castsi512_si256(vl3));
        if constexpr (AllWrite) {
            out256(dst8[0] + pos, d0); out256(dst8[1] + pos, d1);
            out256(dst8[2] + pos, d2); out256(dst8[3] + pos, d3);
            out256(dst8[4] + pos, d4); out256(dst8[5] + pos, d5);
            out256(dst8[6] + pos, d6); out256(dst8[7] + pos, d7);
        } else {
            if (write_mask & 0x01u) out256(dst8[0] + pos, d0);
            if (write_mask & 0x02u) out256(dst8[1] + pos, d1);
            if (write_mask & 0x04u) out256(dst8[2] + pos, d2);
            if (write_mask & 0x08u) out256(dst8[3] + pos, d3);
            if (write_mask & 0x10u) out256(dst8[4] + pos, d4);
            if (write_mask & 0x20u) out256(dst8[5] + pos, d5);
            if (write_mask & 0x40u) out256(dst8[6] + pos, d6);
            if (write_mask & 0x80u) out256(dst8[7] + pos, d7);
        }
    }
}

template <bool ZHi, bool AllPresent>
static CHEETAH_NOINLINE void sub_r8_inv_from_ptrs_512_t(uint8_t* __restrict dst_base,
                                                        size_t dst_stride,
                                                        const uint8_t* const* __restrict src8,
                                                        uint8_t present_mask,
                                                        const uint8_t* __restrict tw7,
                                                        size_t bytes) noexcept {
    const __m512i vhi = bcast_u8_512(tw7[0]);
    const __m512i vm0 = bcast_u8_512(tw7[1]);
    const __m512i vm1 = bcast_u8_512(tw7[2]);
    const __m512i vl0 = bcast_u8_512(tw7[3]);
    const __m512i vl1 = bcast_u8_512(tw7[4]);
    const __m512i vl2 = bcast_u8_512(tw7[5]);
    const __m512i vl3 = bcast_u8_512(tw7[6]);
    const __m512i z512 = _mm512_setzero_si512();

    size_t pos = 0u;
    for (; pos + 64u <= bytes; ) {
        __m512i a0, a1, a2, a3, a4, a5, a6, a7;
        if constexpr (AllPresent) {
            a0 = loadu512(src8[0] + pos); a1 = loadu512(src8[1] + pos);
            a2 = loadu512(src8[2] + pos); a3 = loadu512(src8[3] + pos);
            a4 = loadu512(src8[4] + pos); a5 = loadu512(src8[5] + pos);
            a6 = loadu512(src8[6] + pos); a7 = loadu512(src8[7] + pos);
        } else {
            a0 = (present_mask & 0x01u) ? loadu512(src8[0] + pos) : z512;
            a1 = (present_mask & 0x02u) ? loadu512(src8[1] + pos) : z512;
            a2 = (present_mask & 0x04u) ? loadu512(src8[2] + pos) : z512;
            a3 = (present_mask & 0x08u) ? loadu512(src8[3] + pos) : z512;
            a4 = (present_mask & 0x10u) ? loadu512(src8[4] + pos) : z512;
            a5 = (present_mask & 0x20u) ? loadu512(src8[5] + pos) : z512;
            a6 = (present_mask & 0x40u) ? loadu512(src8[6] + pos) : z512;
            a7 = (present_mask & 0x80u) ? loadu512(src8[7] + pos) : z512;
        }
        r8_inv_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
        uint8_t* dp = dst_base + pos;
        storeu512(dp, a0); dp += dst_stride;
        storeu512(dp, a1); dp += dst_stride;
        storeu512(dp, a2); dp += dst_stride;
        storeu512(dp, a3); dp += dst_stride;
        storeu512(dp, a4); dp += dst_stride;
        storeu512(dp, a5); dp += dst_stride;
        storeu512(dp, a6); dp += dst_stride;
        storeu512(dp, a7);
        pos += 64u;
    }
    if (pos + 32u <= bytes) {
        const __m256i z256 = _mm256_setzero_si256();
        __m256i d0 = (AllPresent || (present_mask & 0x01u)) ? loadu256(src8[0] + pos) : z256;
        __m256i d1 = (AllPresent || (present_mask & 0x02u)) ? loadu256(src8[1] + pos) : z256;
        __m256i d2 = (AllPresent || (present_mask & 0x04u)) ? loadu256(src8[2] + pos) : z256;
        __m256i d3 = (AllPresent || (present_mask & 0x08u)) ? loadu256(src8[3] + pos) : z256;
        __m256i d4 = (AllPresent || (present_mask & 0x10u)) ? loadu256(src8[4] + pos) : z256;
        __m256i d5 = (AllPresent || (present_mask & 0x20u)) ? loadu256(src8[5] + pos) : z256;
        __m256i d6 = (AllPresent || (present_mask & 0x40u)) ? loadu256(src8[6] + pos) : z256;
        __m256i d7 = (AllPresent || (present_mask & 0x80u)) ? loadu256(src8[7] + pos) : z256;
        r8_inv_core_256<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7,
                             _mm512_castsi512_si256(vhi), _mm512_castsi512_si256(vm0),
                             _mm512_castsi512_si256(vm1), _mm512_castsi512_si256(vl0),
                             _mm512_castsi512_si256(vl1), _mm512_castsi512_si256(vl2),
                             _mm512_castsi512_si256(vl3));
        uint8_t* dp = dst_base + pos;
        storeu256(dp, d0); dp += dst_stride;
        storeu256(dp, d1); dp += dst_stride;
        storeu256(dp, d2); dp += dst_stride;
        storeu256(dp, d3); dp += dst_stride;
        storeu256(dp, d4); dp += dst_stride;
        storeu256(dp, d5); dp += dst_stride;
        storeu256(dp, d6); dp += dst_stride;
        storeu256(dp, d7);
    }
}

template <bool ZHi>
static CHEETAH_NOINLINE void sub_r8_inv_xor_acc_512_t(uint8_t* __restrict acc_base,
                                                      const uint8_t* __restrict tmp_base,
                                                      size_t row_step,
                                                      const uint8_t* __restrict tw7,
                                                      size_t bytes) noexcept {
    const __m512i vhi = bcast_u8_512(tw7[0]);
    const __m512i vm0 = bcast_u8_512(tw7[1]);
    const __m512i vm1 = bcast_u8_512(tw7[2]);
    const __m512i vl0 = bcast_u8_512(tw7[3]);
    const __m512i vl1 = bcast_u8_512(tw7[4]);
    const __m512i vl2 = bcast_u8_512(tw7[5]);
    const __m512i vl3 = bcast_u8_512(tw7[6]);

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        for (size_t sub = 0u; sub < 128u; sub += 64u) {
            const uint8_t* sp = tmp_base + pos + sub;
            __m512i a0 = loadu512(sp); sp += row_step;
            __m512i a1 = loadu512(sp); sp += row_step;
            __m512i a2 = loadu512(sp); sp += row_step;
            __m512i a3 = loadu512(sp); sp += row_step;
            __m512i a4 = loadu512(sp); sp += row_step;
            __m512i a5 = loadu512(sp); sp += row_step;
            __m512i a6 = loadu512(sp); sp += row_step;
            __m512i a7 = loadu512(sp);
            r8_inv_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
            uint8_t* ap = acc_base + pos + sub;
            storeu512(ap, _mm512_xor_si512(loadu512(ap), a0)); ap += row_step;
            storeu512(ap, _mm512_xor_si512(loadu512(ap), a1)); ap += row_step;
            storeu512(ap, _mm512_xor_si512(loadu512(ap), a2)); ap += row_step;
            storeu512(ap, _mm512_xor_si512(loadu512(ap), a3)); ap += row_step;
            storeu512(ap, _mm512_xor_si512(loadu512(ap), a4)); ap += row_step;
            storeu512(ap, _mm512_xor_si512(loadu512(ap), a5)); ap += row_step;
            storeu512(ap, _mm512_xor_si512(loadu512(ap), a6)); ap += row_step;
            storeu512(ap, _mm512_xor_si512(loadu512(ap), a7));
        }
    }
    if (pos + 64u <= bytes) {
        const uint8_t* sp = tmp_base + pos;
        __m512i a0 = loadu512(sp); sp += row_step;
        __m512i a1 = loadu512(sp); sp += row_step;
        __m512i a2 = loadu512(sp); sp += row_step;
        __m512i a3 = loadu512(sp); sp += row_step;
        __m512i a4 = loadu512(sp); sp += row_step;
        __m512i a5 = loadu512(sp); sp += row_step;
        __m512i a6 = loadu512(sp); sp += row_step;
        __m512i a7 = loadu512(sp);
        r8_inv_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
        uint8_t* ap = acc_base + pos;
        storeu512(ap, _mm512_xor_si512(loadu512(ap), a0)); ap += row_step;
        storeu512(ap, _mm512_xor_si512(loadu512(ap), a1)); ap += row_step;
        storeu512(ap, _mm512_xor_si512(loadu512(ap), a2)); ap += row_step;
        storeu512(ap, _mm512_xor_si512(loadu512(ap), a3)); ap += row_step;
        storeu512(ap, _mm512_xor_si512(loadu512(ap), a4)); ap += row_step;
        storeu512(ap, _mm512_xor_si512(loadu512(ap), a5)); ap += row_step;
        storeu512(ap, _mm512_xor_si512(loadu512(ap), a6)); ap += row_step;
        storeu512(ap, _mm512_xor_si512(loadu512(ap), a7));
        pos += 64u;
    }
    if (pos + 32u <= bytes) {
        const uint8_t* sp = tmp_base + pos;
        __m256i d0 = loadu256(sp); sp += row_step;
        __m256i d1 = loadu256(sp); sp += row_step;
        __m256i d2 = loadu256(sp); sp += row_step;
        __m256i d3 = loadu256(sp); sp += row_step;
        __m256i d4 = loadu256(sp); sp += row_step;
        __m256i d5 = loadu256(sp); sp += row_step;
        __m256i d6 = loadu256(sp); sp += row_step;
        __m256i d7 = loadu256(sp);
        r8_inv_core_256<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7,
                             _mm512_castsi512_si256(vhi), _mm512_castsi512_si256(vm0),
                             _mm512_castsi512_si256(vm1), _mm512_castsi512_si256(vl0),
                             _mm512_castsi512_si256(vl1), _mm512_castsi512_si256(vl2),
                             _mm512_castsi512_si256(vl3));
        uint8_t* ap = acc_base + pos;
        storeu256(ap, _mm256_xor_si256(loadu256(ap), d0)); ap += row_step;
        storeu256(ap, _mm256_xor_si256(loadu256(ap), d1)); ap += row_step;
        storeu256(ap, _mm256_xor_si256(loadu256(ap), d2)); ap += row_step;
        storeu256(ap, _mm256_xor_si256(loadu256(ap), d3)); ap += row_step;
        storeu256(ap, _mm256_xor_si256(loadu256(ap), d4)); ap += row_step;
        storeu256(ap, _mm256_xor_si256(loadu256(ap), d5)); ap += row_step;
        storeu256(ap, _mm256_xor_si256(loadu256(ap), d6)); ap += row_step;
        storeu256(ap, _mm256_xor_si256(loadu256(ap), d7));
    }
}

}  // namespace

void sub_r8_fwd_gfni(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
    if (tw7[0] == 0u) sub_r8_fwd_512_t<true>(base, row_step, tw7, bytes);
    else sub_r8_fwd_512_t<false>(base, row_step, tw7, bytes);
}

void sub_r8_inv_gfni(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
    if (tw7[0] == 0u) sub_r8_inv_512_t<true>(base, row_step, tw7, bytes);
    else sub_r8_inv_512_t<false>(base, row_step, tw7, bytes);
}

void sub_r8_fwd_oop_gfni(uint8_t* dst_base, const uint8_t* src_base,
                         size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
    if (tw7[0] == 0u) sub_r8_fwd_oop_512_t<true>(dst_base, src_base, row_step, tw7, bytes);
    else sub_r8_fwd_oop_512_t<false>(dst_base, src_base, row_step, tw7, bytes);
}

void sub_r8_fwd_to_ptrs_gfni(const uint8_t* src_base, size_t src_stride, uint8_t* const* dst8,
                             uint8_t write_mask, const uint8_t* tw7, size_t bytes, bool nt_store) noexcept {
    if (write_mask == 0u) return;
    bool aligned64 = nt_store;
    if (aligned64) {
        for (int k = 0; k < 8; ++k) {
            if (((write_mask >> k) & 1u) && (reinterpret_cast<uintptr_t>(dst8[k]) & 63u) != 0u) {
                aligned64 = false;
                break;
            }
        }
    }
    const bool zhi = (tw7[0] == 0u);
    if (write_mask == 0xFFu) {
        if (aligned64) {
            if (zhi) sub_r8_fwd_to_ptrs_512_t<true, true, true>(src_base, src_stride, dst8, 0xFFu, tw7, bytes);
            else sub_r8_fwd_to_ptrs_512_t<false, true, true>(src_base, src_stride, dst8, 0xFFu, tw7, bytes);
        } else {
            if (zhi) sub_r8_fwd_to_ptrs_512_t<true, true, false>(src_base, src_stride, dst8, 0xFFu, tw7, bytes);
            else sub_r8_fwd_to_ptrs_512_t<false, true, false>(src_base, src_stride, dst8, 0xFFu, tw7, bytes);
        }
    } else {
        if (aligned64) {
            if (zhi) sub_r8_fwd_to_ptrs_512_t<true, false, true>(src_base, src_stride, dst8, write_mask, tw7, bytes);
            else sub_r8_fwd_to_ptrs_512_t<false, false, true>(src_base, src_stride, dst8, write_mask, tw7, bytes);
        } else {
            if (zhi) sub_r8_fwd_to_ptrs_512_t<true, false, false>(src_base, src_stride, dst8, write_mask, tw7, bytes);
            else sub_r8_fwd_to_ptrs_512_t<false, false, false>(src_base, src_stride, dst8, write_mask, tw7, bytes);
        }
    }
}

void sub_r8_inv_from_ptrs_gfni(uint8_t* dst_base, size_t dst_stride, const uint8_t* const* src8,
                               uint8_t present_mask, const uint8_t* tw7, size_t bytes) noexcept {
    if (bytes == 0u) return;
    if (present_mask == 0u) {
        for (uint32_t r = 0u; r < 8u; ++r) std::memset(dst_base + r * dst_stride, 0, bytes);
        return;
    }
    if (present_mask == 0xFFu) {
        if (tw7[0] == 0u) sub_r8_inv_from_ptrs_512_t<true, true>(dst_base, dst_stride, src8, 0xFFu, tw7, bytes);
        else sub_r8_inv_from_ptrs_512_t<false, true>(dst_base, dst_stride, src8, 0xFFu, tw7, bytes);
    } else {
        if (tw7[0] == 0u) sub_r8_inv_from_ptrs_512_t<true, false>(dst_base, dst_stride, src8, present_mask, tw7, bytes);
        else sub_r8_inv_from_ptrs_512_t<false, false>(dst_base, dst_stride, src8, present_mask, tw7, bytes);
    }
}

void sub_r8_inv_xor_acc_gfni(uint8_t* acc_base, const uint8_t* tmp_base,
                             size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
    if (tw7[0] == 0u) sub_r8_inv_xor_acc_512_t<true>(acc_base, tmp_base, row_step, tw7, bytes);
    else sub_r8_inv_xor_acc_512_t<false>(acc_base, tmp_base, row_step, tw7, bytes);
}

// ============================================================================
// Group 5A: Tower GF(2^16) Scale Kernels (4 Functions, 128B ZMM + 64B Tail)
// ============================================================================

namespace {

template <bool NtStore>
static CHEETAH_NOINLINE void tower_scale_subfield_512(uint8_t* dst,
                                                      const uint8_t* src,
                                                      uint8_t k0,
                                                      size_t bytes) noexcept {
    const __m512i vk0 = bcast_u8_512(k0);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i v0 = gf256_mul_m512(loadu512(src + pos), vk0);
        const __m512i v1 = gf256_mul_m512(loadu512(src + pos + 64u), vk0);
        const __m512i v2 = gf256_mul_m512(loadu512(src + pos + 128u), vk0);
        const __m512i v3 = gf256_mul_m512(loadu512(src + pos + 192u), vk0);
        if constexpr (NtStore) {
            stream512(dst + pos, v0);
            stream512(dst + pos + 64u, v1);
            stream512(dst + pos + 128u, v2);
            stream512(dst + pos + 192u, v3);
        } else {
            storeu512(dst + pos, v0);
            storeu512(dst + pos + 64u, v1);
            storeu512(dst + pos + 128u, v2);
            storeu512(dst + pos + 192u, v3);
        }
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        const __m512i v0 = gf256_mul_m512(loadu512(src + pos), vk0);
        if constexpr (NtStore) stream512(dst + pos, v0);
        else storeu512(dst + pos, v0);
    }
}

template <TwiddleKind Kind, bool NtStore>
static CHEETAH_NOINLINE void tower_scale_mem_512_k(uint8_t* dst,
                                                   const uint8_t* src,
                                                   TowerTwiddle tw,
                                                   size_t bytes) noexcept {
    const __m512i vk0 = bcast_u8_512(tw.k0);
    const __m512i vk1 = bcast_u8_512(tw.k1);
    const __m512i vk2 = bcast_u8_512(tw.k2);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const PlanarVec64 in = load_planar_128B(src + pos);
        const PlanarVec64 out = tower_mul_twiddle_512<Kind>(in, vk0, vk1, vk2);
        if constexpr (NtStore) stream_planar_128B(dst + pos, out);
        else store_planar_128B(dst + pos, out);
    }
    if (pos + 64u <= bytes) {
        const PlanarVec32 in{loadu256(src + pos), loadu256(src + pos + 32u)};
        const PlanarVec32 out = tower_mul_twiddle_vec<Kind>(
            in, _mm512_castsi512_si256(vk0), _mm512_castsi512_si256(vk1), _mm512_castsi512_si256(vk2));
        if constexpr (NtStore) {
            stream256(dst + pos, out.lo);
            stream256(dst + pos + 32u, out.hi);
        } else {
            storeu256(dst + pos, out.lo);
            storeu256(dst + pos + 32u, out.hi);
        }
    }
}

static CHEETAH_NOINLINE void tower_scale_xor_subfield_512(uint8_t* dst,
                                                          const uint8_t* src,
                                                          uint8_t k0,
                                                          size_t bytes) noexcept {
    const __m512i vk0 = bcast_u8_512(k0);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i p0 = gf256_mul_m512(loadu512(src + pos), vk0);
        const __m512i p1 = gf256_mul_m512(loadu512(src + pos + 64u), vk0);
        const __m512i p2 = gf256_mul_m512(loadu512(src + pos + 128u), vk0);
        const __m512i p3 = gf256_mul_m512(loadu512(src + pos + 192u), vk0);
        storeu512(dst + pos, _mm512_xor_si512(loadu512(dst + pos), p0));
        storeu512(dst + pos + 64u, _mm512_xor_si512(loadu512(dst + pos + 64u), p1));
        storeu512(dst + pos + 128u, _mm512_xor_si512(loadu512(dst + pos + 128u), p2));
        storeu512(dst + pos + 192u, _mm512_xor_si512(loadu512(dst + pos + 192u), p3));
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        const __m512i p0 = gf256_mul_m512(loadu512(src + pos), vk0);
        storeu512(dst + pos, _mm512_xor_si512(loadu512(dst + pos), p0));
    }
}

template <TwiddleKind Kind>
static CHEETAH_NOINLINE void tower_scale_xor_mem_512_k(uint8_t* dst,
                                                       const uint8_t* src,
                                                       TowerTwiddle tw,
                                                       size_t bytes) noexcept {
    const __m512i vk0 = bcast_u8_512(tw.k0);
    const __m512i vk1 = bcast_u8_512(tw.k1);
    const __m512i vk2 = bcast_u8_512(tw.k2);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const PlanarVec64 in = load_planar_128B(src + pos);
        const PlanarVec64 prod = tower_mul_twiddle_512<Kind>(in, vk0, vk1, vk2);
        xor_store_planar_128B(dst + pos, prod);
    }
    if (pos + 64u <= bytes) {
        const PlanarVec32 in{loadu256(src + pos), loadu256(src + pos + 32u)};
        const PlanarVec32 prod = tower_mul_twiddle_vec<Kind>(
            in, _mm512_castsi512_si256(vk0), _mm512_castsi512_si256(vk1), _mm512_castsi512_si256(vk2));
        storeu256(dst + pos, _mm256_xor_si256(loadu256(dst + pos), prod.lo));
        storeu256(dst + pos + 32u, _mm256_xor_si256(loadu256(dst + pos + 32u), prod.hi));
    }
}

static CHEETAH_NOINLINE void tower_xor_scale_subfield_512(uint8_t* dst,
                                                          const uint8_t* xor_src,
                                                          uint8_t k0,
                                                          size_t bytes) noexcept {
    const __m512i vk0 = bcast_u8_512(k0);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i t0 = _mm512_xor_si512(loadu512(dst + pos), loadu512(xor_src + pos));
        const __m512i t1 = _mm512_xor_si512(loadu512(dst + pos + 64u), loadu512(xor_src + pos + 64u));
        const __m512i t2 = _mm512_xor_si512(loadu512(dst + pos + 128u), loadu512(xor_src + pos + 128u));
        const __m512i t3 = _mm512_xor_si512(loadu512(dst + pos + 192u), loadu512(xor_src + pos + 192u));
        storeu512(dst + pos, gf256_mul_m512(t0, vk0));
        storeu512(dst + pos + 64u, gf256_mul_m512(t1, vk0));
        storeu512(dst + pos + 128u, gf256_mul_m512(t2, vk0));
        storeu512(dst + pos + 192u, gf256_mul_m512(t3, vk0));
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        const __m512i t0 = _mm512_xor_si512(loadu512(dst + pos), loadu512(xor_src + pos));
        storeu512(dst + pos, gf256_mul_m512(t0, vk0));
    }
}

template <TwiddleKind Kind>
static CHEETAH_NOINLINE void tower_xor_scale_inplace_512_k(uint8_t* dst,
                                                           const uint8_t* xor_src,
                                                           TowerTwiddle tw,
                                                           size_t bytes) noexcept {
    const __m512i vk0 = bcast_u8_512(tw.k0);
    const __m512i vk1 = bcast_u8_512(tw.k1);
    const __m512i vk2 = bcast_u8_512(tw.k2);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const __m512i t0 = _mm512_xor_si512(loadu512(dst + pos), loadu512(xor_src + pos));
        const __m512i t1 = _mm512_xor_si512(loadu512(dst + pos + 64u), loadu512(xor_src + pos + 64u));
        const PlanarVec64 in{
            _mm512_shuffle_i64x2(t0, t1, 0x44),
            _mm512_shuffle_i64x2(t0, t1, 0xEE),
        };
        const PlanarVec64 out = tower_mul_twiddle_512<Kind>(in, vk0, vk1, vk2);
        store_planar_128B(dst + pos, out);
    }
    if (pos + 64u <= bytes) {
        const PlanarVec32 in{
            _mm256_xor_si256(loadu256(dst + pos), loadu256(xor_src + pos)),
            _mm256_xor_si256(loadu256(dst + pos + 32u), loadu256(xor_src + pos + 32u)),
        };
        const PlanarVec32 out = tower_mul_twiddle_vec<Kind>(
            in, _mm512_castsi512_si256(vk0), _mm512_castsi512_si256(vk1), _mm512_castsi512_si256(vk2));
        storeu256(dst + pos, out.lo);
        storeu256(dst + pos + 32u, out.hi);
    }
}


// ============================================================================
// Split-Half 64B-Altmap ZMM Twiddle Operator (0 output shuffles, 4..5 insns/64B!)
// ============================================================================
// For a 64B-Altmap vector y = [32B y_lo | 32B y_hi] and pre-folded Karatsuba (k0, k1, k2):
//   yw_lo = k0*y_lo ^ k1*y_hi
//   yw_hi = (k0 ^ k2)*y_lo ^ k2*y_hi
// By F_2-linearity of VGF2P8AFFINEQB, mat(k0 ^ k2) == mat(k0) ^ mat(k2), so two per-half
// 512-bit affine matrices evaluate w * y directly in 64B-Altmap layout with ZERO output shuffles:
//   m_same  = [4x mat(k0) | 4x mat(k2)]
//   m_cross = [4x mat(k1) | 4x mat(k0 ^ k2)]
// Used across all single-twiddle (Radix-2 & scale) kernels where 2 GFNI + 1 VSHUFI64X2 beats
// 4x VSHUFI64X2 unpack/repack + 3 GFNI by +21%, while fused multi-twiddle Radix-4 (9 GFNI) and
// Radix-8 (21 GFNI) retain 128B unpack-once/repack-once (saving 25% GFNI instructions).
struct SplitHalfTw512 {
    __m512i m_same;
    __m512i m_cross;
};

static CHEETAH_FORCE_INLINE SplitHalfTw512 make_split_half_tw512(const TowerTwiddle& tw) noexcept {
    const __m256i mk0 = _mm256_set1_epi64x(static_cast<long long>(kGF256MulMat11D[tw.k0]));
    const __m256i mk1 = _mm256_set1_epi64x(static_cast<long long>(kGF256MulMat11D[tw.k1]));
    const __m256i mk2 = _mm256_set1_epi64x(static_cast<long long>(kGF256MulMat11D[tw.k2]));
    const __m256i mw1 = _mm256_xor_si256(mk0, mk2);
    return SplitHalfTw512{
        _mm512_inserti64x4(_mm512_castsi256_si512(mk0), mk2, 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(mk1), mw1, 1),
    };
}

static CHEETAH_FORCE_INLINE __m512i split_half_mul_512(__m512i y, const SplitHalfTw512& t) noexcept {
#if defined(__GNUC__) && !defined(_MSC_VER)
    __asm__ volatile("" : "+v"(y));
#endif
    const __m512i y_sw = _mm512_shuffle_i64x2(y, y, 0x4E);
    return _mm512_xor_si512(
        _mm512_gf2p8affine_epi64_epi8(y,    t.m_same,  0),
        _mm512_gf2p8affine_epi64_epi8(y_sw, t.m_cross, 0));
}

static CHEETAH_FORCE_INLINE __m512i split_half_mul_xor_512(__m512i acc, __m512i y,
                                                           const SplitHalfTw512& t) noexcept {
#if defined(__GNUC__) && !defined(_MSC_VER)
    __asm__ volatile("" : "+v"(y));
#endif
    const __m512i y_sw = _mm512_shuffle_i64x2(y, y, 0x4E);
    return _mm512_ternarylogic_epi64(
        acc,
        _mm512_gf2p8affine_epi64_epi8(y,    t.m_same,  0),
        _mm512_gf2p8affine_epi64_epi8(y_sw, t.m_cross, 0),
        0x96);
}

template <bool Inverse>
static CHEETAH_FORCE_INLINE void split_half_bfly_512(__m512i& x, __m512i& y,
                                                     const SplitHalfTw512& t) noexcept {
    if constexpr (!Inverse) {
        const __m512i nx = split_half_mul_xor_512(x, y, t);
        y = _mm512_xor_si512(y, nx);
        x = nx;
    } else {
        y = _mm512_xor_si512(y, x);
        x = split_half_mul_xor_512(x, y, t);
    }
}

template <bool NtStore>
static CHEETAH_NOINLINE void tower_scale_mem_split_512(uint8_t* __restrict dst,
                                                       const uint8_t* __restrict src,
                                                       TowerTwiddle tw,
                                                       size_t bytes) noexcept {
    const SplitHalfTw512 st = make_split_half_tw512(tw);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i o0 = split_half_mul_512(loadu512(src + pos),        st);
        const __m512i o1 = split_half_mul_512(loadu512(src + pos + 64u),  st);
        const __m512i o2 = split_half_mul_512(loadu512(src + pos + 128u), st);
        const __m512i o3 = split_half_mul_512(loadu512(src + pos + 192u), st);
        if constexpr (NtStore) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos),        o0);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 64u),  o1);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 128u), o2);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 192u), o3);
        } else {
            storeu512(dst + pos,        o0);
            storeu512(dst + pos + 64u,  o1);
            storeu512(dst + pos + 128u, o2);
            storeu512(dst + pos + 192u, o3);
        }
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        const __m512i o0 = split_half_mul_512(loadu512(src + pos), st);
        if constexpr (NtStore) _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos), o0);
        else storeu512(dst + pos, o0);
    }
}

static CHEETAH_NOINLINE void tower_scale_xor_mem_split_512(uint8_t* __restrict dst,
                                                           const uint8_t* __restrict src,
                                                           TowerTwiddle tw,
                                                           size_t bytes) noexcept {
    const SplitHalfTw512 st = make_split_half_tw512(tw);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        storeu512(dst + pos,        split_half_mul_xor_512(loadu512(dst + pos),        loadu512(src + pos),        st));
        storeu512(dst + pos + 64u,  split_half_mul_xor_512(loadu512(dst + pos + 64u),  loadu512(src + pos + 64u),  st));
        storeu512(dst + pos + 128u, split_half_mul_xor_512(loadu512(dst + pos + 128u), loadu512(src + pos + 128u), st));
        storeu512(dst + pos + 192u, split_half_mul_xor_512(loadu512(dst + pos + 192u), loadu512(src + pos + 192u), st));
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        storeu512(dst + pos, split_half_mul_xor_512(loadu512(dst + pos), loadu512(src + pos), st));
    }
}

static CHEETAH_NOINLINE void tower_xor_scale_inplace_split_512(uint8_t* __restrict dst,
                                                               const uint8_t* __restrict xor_src,
                                                               TowerTwiddle tw,
                                                               size_t bytes) noexcept {
    const SplitHalfTw512 st = make_split_half_tw512(tw);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        storeu512(dst + pos,        split_half_mul_512(_mm512_xor_si512(loadu512(dst + pos),        loadu512(xor_src + pos)),        st));
        storeu512(dst + pos + 64u,  split_half_mul_512(_mm512_xor_si512(loadu512(dst + pos + 64u),  loadu512(xor_src + pos + 64u)),  st));
        storeu512(dst + pos + 128u, split_half_mul_512(_mm512_xor_si512(loadu512(dst + pos + 128u), loadu512(xor_src + pos + 128u)), st));
        storeu512(dst + pos + 192u, split_half_mul_512(_mm512_xor_si512(loadu512(dst + pos + 192u), loadu512(xor_src + pos + 192u)), st));
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        storeu512(dst + pos, split_half_mul_512(_mm512_xor_si512(loadu512(dst + pos), loadu512(xor_src + pos)), st));
    }
}

}  // namespace

void tower_scale_mem_gfni(uint8_t* dst, const uint8_t* src,
                          const TowerTwiddle& tw, size_t bytes) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: std::memset(dst, 0, bytes); return;
        case TwiddleKind::One: copy_mem_avx2(dst, src, bytes); return;
        case TwiddleKind::Subfield: tower_scale_subfield_512<false>(dst, src, tw.k0, bytes); return;
        case TwiddleKind::ImaginaryUnitW1: tower_scale_mem_512_k<TwiddleKind::ImaginaryUnitW1, false>(dst, src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower_scale_mem_512_k<TwiddleKind::ImaginaryUnitK1, false>(dst, src, tw, bytes); return;
        case TwiddleKind::Imaginary: tower_scale_mem_512_k<TwiddleKind::Imaginary, false>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower_scale_mem_512_k<TwiddleKind::DiagonalUnit, false>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower_scale_mem_512_k<TwiddleKind::DiagonalUnitK1, false>(dst, src, tw, bytes); return;
        case TwiddleKind::Diagonal: tower_scale_mem_512_k<TwiddleKind::Diagonal, false>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower_scale_mem_512_k<TwiddleKind::UnitK0K1, false>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower_scale_mem_512_k<TwiddleKind::UnitK1K2, false>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0: tower_scale_mem_512_k<TwiddleKind::UnitK0, false>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1: tower_scale_mem_512_k<TwiddleKind::UnitK1, false>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK2: tower_scale_mem_512_k<TwiddleKind::UnitK2, false>(dst, src, tw, bytes); return;
        case TwiddleKind::General:
        default: tower_scale_mem_split_512<false>(dst, src, tw, bytes); return;
    }
}

void tower_scale_store_gfni(uint8_t* dst, const uint8_t* src,
                            const TowerTwiddle& tw, size_t bytes, bool nt_store) noexcept {
    const bool use_nt64 = nt_store && ((reinterpret_cast<uintptr_t>(dst) & 63u) == 0u);
    if (!use_nt64) {
        tower_scale_mem_gfni(dst, src, tw, bytes);
        return;
    }
    switch (tw.kind) {
        case TwiddleKind::Zero: std::memset(dst, 0, bytes); return;
        case TwiddleKind::One: store_mem_nt_avx2(dst, src, bytes); return;
        case TwiddleKind::Subfield: tower_scale_subfield_512<true>(dst, src, tw.k0, bytes); return;
        case TwiddleKind::ImaginaryUnitW1: tower_scale_mem_512_k<TwiddleKind::ImaginaryUnitW1, true>(dst, src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower_scale_mem_512_k<TwiddleKind::ImaginaryUnitK1, true>(dst, src, tw, bytes); return;
        case TwiddleKind::Imaginary: tower_scale_mem_512_k<TwiddleKind::Imaginary, true>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower_scale_mem_512_k<TwiddleKind::DiagonalUnit, true>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower_scale_mem_512_k<TwiddleKind::DiagonalUnitK1, true>(dst, src, tw, bytes); return;
        case TwiddleKind::Diagonal: tower_scale_mem_512_k<TwiddleKind::Diagonal, true>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower_scale_mem_512_k<TwiddleKind::UnitK0K1, true>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower_scale_mem_512_k<TwiddleKind::UnitK1K2, true>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0: tower_scale_mem_512_k<TwiddleKind::UnitK0, true>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1: tower_scale_mem_512_k<TwiddleKind::UnitK1, true>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK2: tower_scale_mem_512_k<TwiddleKind::UnitK2, true>(dst, src, tw, bytes); return;
        case TwiddleKind::General:
        default: tower_scale_mem_split_512<true>(dst, src, tw, bytes); return;
    }
}

void tower_scale_xor_mem_gfni(uint8_t* dst, const uint8_t* src,
                              const TowerTwiddle& tw, size_t bytes) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: return;
        case TwiddleKind::One: xor_mem_avx2(dst, src, bytes); return;
        case TwiddleKind::Subfield: tower_scale_xor_subfield_512(dst, src, tw.k0, bytes); return;
        case TwiddleKind::ImaginaryUnitW1: tower_scale_xor_mem_512_k<TwiddleKind::ImaginaryUnitW1>(dst, src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower_scale_xor_mem_512_k<TwiddleKind::ImaginaryUnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::Imaginary: tower_scale_xor_mem_512_k<TwiddleKind::Imaginary>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower_scale_xor_mem_512_k<TwiddleKind::DiagonalUnit>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower_scale_xor_mem_512_k<TwiddleKind::DiagonalUnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::Diagonal: tower_scale_xor_mem_512_k<TwiddleKind::Diagonal>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower_scale_xor_mem_512_k<TwiddleKind::UnitK0K1>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower_scale_xor_mem_512_k<TwiddleKind::UnitK1K2>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0: tower_scale_xor_mem_512_k<TwiddleKind::UnitK0>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1: tower_scale_xor_mem_512_k<TwiddleKind::UnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK2: tower_scale_xor_mem_512_k<TwiddleKind::UnitK2>(dst, src, tw, bytes); return;
        case TwiddleKind::General:
        default: tower_scale_xor_mem_split_512(dst, src, tw, bytes); return;
    }
}

void tower_xor_scale_inplace_gfni(uint8_t* dst, const uint8_t* xor_src,
                                  const TowerTwiddle& tw, size_t bytes) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: std::memset(dst, 0, bytes); return;
        case TwiddleKind::One: xor_mem_avx2(dst, xor_src, bytes); return;
        case TwiddleKind::Subfield: tower_xor_scale_subfield_512(dst, xor_src, tw.k0, bytes); return;
        case TwiddleKind::ImaginaryUnitW1: tower_xor_scale_inplace_512_k<TwiddleKind::ImaginaryUnitW1>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower_xor_scale_inplace_512_k<TwiddleKind::ImaginaryUnitK1>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::Imaginary: tower_xor_scale_inplace_512_k<TwiddleKind::Imaginary>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower_xor_scale_inplace_512_k<TwiddleKind::DiagonalUnit>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower_xor_scale_inplace_512_k<TwiddleKind::DiagonalUnitK1>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::Diagonal: tower_xor_scale_inplace_512_k<TwiddleKind::Diagonal>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower_xor_scale_inplace_512_k<TwiddleKind::UnitK0K1>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower_xor_scale_inplace_512_k<TwiddleKind::UnitK1K2>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::UnitK0: tower_xor_scale_inplace_512_k<TwiddleKind::UnitK0>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::UnitK1: tower_xor_scale_inplace_512_k<TwiddleKind::UnitK1>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::UnitK2: tower_xor_scale_inplace_512_k<TwiddleKind::UnitK2>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::General:
        default: tower_xor_scale_inplace_split_512(dst, xor_src, tw, bytes); return;
    }
}

// ============================================================================
// Group 5B: Tower GF(2^16) Radix-2 Butterflies (8 Functions, 4-Shuffle ZMM!)
// ============================================================================

namespace {

template <TwiddleKind Kind>
static CHEETAH_NOINLINE void tower_r2_fwd_512_k(uint8_t* __restrict x,
                                                uint8_t* __restrict y,
                                                TowerTwiddle tw,
                                                size_t bytes) noexcept {
    const __m512i vk0 = bcast_u8_512(tw.k0);
    const __m512i vk1 = bcast_u8_512(tw.k1);
    const __m512i vk2 = bcast_u8_512(tw.k2);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const __m512i x0 = loadu512(x + pos);
        const __m512i x1 = loadu512(x + pos + 64u);
        const __m512i y0 = loadu512(y + pos);
        const __m512i y1 = loadu512(y + pos + 64u);
        const PlanarVec64 py{
            _mm512_shuffle_i64x2(y0, y1, 0x44),
            _mm512_shuffle_i64x2(y0, y1, 0xEE),
        };
        const PlanarVec64 yw = tower_mul_twiddle_512<Kind>(py, vk0, vk1, vk2);
        const __m512i yw0 = _mm512_shuffle_i64x2(yw.lo, yw.hi, 0x44);
        const __m512i yw1 = _mm512_shuffle_i64x2(yw.lo, yw.hi, 0xEE);
        storeu512(x + pos, _mm512_xor_si512(x0, yw0));
        storeu512(x + pos + 64u, _mm512_xor_si512(x1, yw1));
        storeu512(y + pos, xor3_512(x0, yw0, y0));
        storeu512(y + pos + 64u, xor3_512(x1, yw1, y1));
    }
    if (pos + 64u <= bytes) {
        PlanarVec32 vx{loadu256(x + pos), loadu256(x + pos + 32u)};
        PlanarVec32 vy{loadu256(y + pos), loadu256(y + pos + 32u)};
        tower_butterfly_fwd_vec<Kind>(
            vx, vy, _mm512_castsi512_si256(vk0), _mm512_castsi512_si256(vk1), _mm512_castsi512_si256(vk2));
        storeu256(x + pos, vx.lo);
        storeu256(x + pos + 32u, vx.hi);
        storeu256(y + pos, vy.lo);
        storeu256(y + pos + 32u, vy.hi);
    }
}

template <TwiddleKind Kind>
static CHEETAH_NOINLINE void tower_r2_inv_512_k(uint8_t* __restrict x,
                                                uint8_t* __restrict y,
                                                TowerTwiddle tw,
                                                size_t bytes) noexcept {
    const __m512i vk0 = bcast_u8_512(tw.k0);
    const __m512i vk1 = bcast_u8_512(tw.k1);
    const __m512i vk2 = bcast_u8_512(tw.k2);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const __m512i x0 = loadu512(x + pos);
        const __m512i x1 = loadu512(x + pos + 64u);
        const __m512i ny0 = _mm512_xor_si512(x0, loadu512(y + pos));
        const __m512i ny1 = _mm512_xor_si512(x1, loadu512(y + pos + 64u));
        storeu512(y + pos, ny0);
        storeu512(y + pos + 64u, ny1);
        const PlanarVec64 pny{
            _mm512_shuffle_i64x2(ny0, ny1, 0x44),
            _mm512_shuffle_i64x2(ny0, ny1, 0xEE),
        };
        const PlanarVec64 yw = tower_mul_twiddle_512<Kind>(pny, vk0, vk1, vk2);
        const __m512i yw0 = _mm512_shuffle_i64x2(yw.lo, yw.hi, 0x44);
        const __m512i yw1 = _mm512_shuffle_i64x2(yw.lo, yw.hi, 0xEE);
        storeu512(x + pos, _mm512_xor_si512(x0, yw0));
        storeu512(x + pos + 64u, _mm512_xor_si512(x1, yw1));
    }
    if (pos + 64u <= bytes) {
        PlanarVec32 vx{loadu256(x + pos), loadu256(x + pos + 32u)};
        PlanarVec32 vy{loadu256(y + pos), loadu256(y + pos + 32u)};
        tower_butterfly_inv_vec<Kind>(
            vx, vy, _mm512_castsi512_si256(vk0), _mm512_castsi512_si256(vk1), _mm512_castsi512_si256(vk2));
        storeu256(x + pos, vx.lo);
        storeu256(x + pos + 32u, vx.hi);
        storeu256(y + pos, vy.lo);
        storeu256(y + pos + 32u, vy.hi);
    }
}

template <bool DoPrefetch>
static CHEETAH_NOINLINE void tower_r2_fwd_general_512_u2(uint8_t* __restrict x,
                                                         uint8_t* __restrict y,
                                                         TowerTwiddle tw,
                                                         size_t bytes,
                                                         size_t pf_bytes) noexcept {
    const SplitHalfTw512 st = make_split_half_tw512(tw);
    const size_t pf_limit = (DoPrefetch && pf_bytes < bytes) ? (bytes - pf_bytes) : 0u;
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        if constexpr (DoPrefetch) {
            if (pos + 192u < pf_limit) {
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + 64u + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + 64u + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + 128u + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + 128u + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + 192u + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + 192u + pf_bytes), _MM_HINT_T0);
            }
        }
        __m512i x0 = loadu512(x + pos),        y0 = loadu512(y + pos);
        __m512i x1 = loadu512(x + pos + 64u),  y1 = loadu512(y + pos + 64u);
        __m512i x2 = loadu512(x + pos + 128u), y2 = loadu512(y + pos + 128u);
        __m512i x3 = loadu512(x + pos + 192u), y3 = loadu512(y + pos + 192u);
        split_half_bfly_512<false>(x0, y0, st);
        split_half_bfly_512<false>(x1, y1, st);
        split_half_bfly_512<false>(x2, y2, st);
        split_half_bfly_512<false>(x3, y3, st);
        storeu512(x + pos,        x0); storeu512(y + pos,        y0);
        storeu512(x + pos + 64u,  x1); storeu512(y + pos + 64u,  y1);
        storeu512(x + pos + 128u, x2); storeu512(y + pos + 128u, y2);
        storeu512(x + pos + 192u, x3); storeu512(y + pos + 192u, y3);
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        if constexpr (DoPrefetch) {
            if (pos < pf_limit) {
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
            }
        }
        __m512i x0 = loadu512(x + pos), y0 = loadu512(y + pos);
        split_half_bfly_512<false>(x0, y0, st);
        storeu512(x + pos, x0); storeu512(y + pos, y0);
    }
}

template <bool DoPrefetch>
static CHEETAH_NOINLINE void tower_r2_inv_general_512_u2(uint8_t* __restrict x,
                                                         uint8_t* __restrict y,
                                                         TowerTwiddle tw,
                                                         size_t bytes,
                                                         size_t pf_bytes) noexcept {
    const SplitHalfTw512 st = make_split_half_tw512(tw);
    const size_t pf_limit = (DoPrefetch && pf_bytes < bytes) ? (bytes - pf_bytes) : 0u;
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        if constexpr (DoPrefetch) {
            if (pos + 192u < pf_limit) {
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + 64u + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + 64u + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + 128u + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + 128u + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + 192u + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + 192u + pf_bytes), _MM_HINT_T0);
            }
        }
        __m512i x0 = loadu512(x + pos),        y0 = loadu512(y + pos);
        __m512i x1 = loadu512(x + pos + 64u),  y1 = loadu512(y + pos + 64u);
        __m512i x2 = loadu512(x + pos + 128u), y2 = loadu512(y + pos + 128u);
        __m512i x3 = loadu512(x + pos + 192u), y3 = loadu512(y + pos + 192u);
        split_half_bfly_512<true>(x0, y0, st);
        split_half_bfly_512<true>(x1, y1, st);
        split_half_bfly_512<true>(x2, y2, st);
        split_half_bfly_512<true>(x3, y3, st);
        storeu512(x + pos,        x0); storeu512(y + pos,        y0);
        storeu512(x + pos + 64u,  x1); storeu512(y + pos + 64u,  y1);
        storeu512(x + pos + 128u, x2); storeu512(y + pos + 128u, y2);
        storeu512(x + pos + 192u, x3); storeu512(y + pos + 192u, y3);
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        if constexpr (DoPrefetch) {
            if (pos < pf_limit) {
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
            }
        }
        __m512i x0 = loadu512(x + pos), y0 = loadu512(y + pos);
        split_half_bfly_512<true>(x0, y0, st);
        storeu512(x + pos, x0); storeu512(y + pos, y0);
    }
}

static CHEETAH_NOINLINE void tower_r2_inv_zero_hi_general_512(uint8_t* __restrict x,
                                                              uint8_t* __restrict y,
                                                              TowerTwiddle tw_1m,
                                                              size_t bytes) noexcept {
    const SplitHalfTw512 st = make_split_half_tw512(tw_1m);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const __m512i p0 = loadu512(x + pos);
        const __m512i p1 = loadu512(x + pos + 64u);
        storeu512(y + pos,       p0);
        storeu512(y + pos + 64u, p1);
        storeu512(x + pos,       split_half_mul_512(p0, st));
        storeu512(x + pos + 64u, split_half_mul_512(p1, st));
    }
    if (pos + 64u <= bytes) {
        const __m512i p0 = loadu512(x + pos);
        storeu512(y + pos, p0);
        storeu512(x + pos, split_half_mul_512(p0, st));
    }
}

static CHEETAH_NOINLINE void sub_r2_fwd_oop_512(uint8_t* __restrict dx,
                                                uint8_t* __restrict dy,
                                                const uint8_t* __restrict sx,
                                                const uint8_t* __restrict sy,
                                                uint8_t w8,
                                                size_t bytes) noexcept {
    const __m512i vw = bcast_u8_512(w8);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const __m512i y0 = loadu512(sy + pos);
        const __m512i y1 = loadu512(sy + pos + 64u);
        const __m512i x0 = loadu512(sx + pos);
        const __m512i x1 = loadu512(sx + pos + 64u);
        const __m512i p0 = gf256_mul_m512(y0, vw);
        const __m512i p1 = gf256_mul_m512(y1, vw);
        storeu512(dx + pos, _mm512_xor_si512(x0, p0));
        storeu512(dx + pos + 64u, _mm512_xor_si512(x1, p1));
        storeu512(dy + pos, xor3_512(x0, p0, y0));
        storeu512(dy + pos + 64u, xor3_512(x1, p1, y1));
    }
    if (pos + 64u <= bytes) {
        const __m512i y0 = loadu512(sy + pos);
        const __m512i x0 = loadu512(sx + pos);
        const __m512i p0 = gf256_mul_m512(y0, vw);
        storeu512(dx + pos, _mm512_xor_si512(x0, p0));
        storeu512(dy + pos, xor3_512(x0, p0, y0));
    }
}

static CHEETAH_NOINLINE void zero_bfly_fwd_oop_512(uint8_t* __restrict dx,
                                                   uint8_t* __restrict dy,
                                                   const uint8_t* __restrict sx,
                                                   const uint8_t* __restrict sy,
                                                   size_t bytes) noexcept {
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const __m512i x0 = loadu512(sx + pos);
        const __m512i x1 = loadu512(sx + pos + 64u);
        storeu512(dx + pos, x0);
        storeu512(dx + pos + 64u, x1);
        storeu512(dy + pos, _mm512_xor_si512(x0, loadu512(sy + pos)));
        storeu512(dy + pos + 64u, _mm512_xor_si512(x1, loadu512(sy + pos + 64u)));
    }
    if (pos + 64u <= bytes) {
        const __m512i x0 = loadu512(sx + pos);
        storeu512(dx + pos, x0);
        storeu512(dy + pos, _mm512_xor_si512(x0, loadu512(sy + pos)));
    }
}

static CHEETAH_NOINLINE void unit_bfly_fwd_oop_512(uint8_t* __restrict dx,
                                                   uint8_t* __restrict dy,
                                                   const uint8_t* __restrict sx,
                                                   const uint8_t* __restrict sy,
                                                   size_t bytes) noexcept {
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const __m512i x0 = loadu512(sx + pos);
        const __m512i x1 = loadu512(sx + pos + 64u);
        storeu512(dx + pos, _mm512_xor_si512(x0, loadu512(sy + pos)));
        storeu512(dx + pos + 64u, _mm512_xor_si512(x1, loadu512(sy + pos + 64u)));
        storeu512(dy + pos, x0);
        storeu512(dy + pos + 64u, x1);
    }
    if (pos + 64u <= bytes) {
        const __m512i x0 = loadu512(sx + pos);
        storeu512(dx + pos, _mm512_xor_si512(x0, loadu512(sy + pos)));
        storeu512(dy + pos, x0);
    }
}

static CHEETAH_NOINLINE void tower_r2_fwd_oop_general_512(uint8_t* __restrict dx,
                                                          uint8_t* __restrict dy,
                                                          const uint8_t* __restrict sx,
                                                          const uint8_t* __restrict sy,
                                                          TowerTwiddle tw,
                                                          size_t bytes) noexcept {
    const SplitHalfTw512 st = make_split_half_tw512(tw);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        __m512i x0 = loadu512(sx + pos),       y0 = loadu512(sy + pos);
        __m512i x1 = loadu512(sx + pos + 64u), y1 = loadu512(sy + pos + 64u);
        split_half_bfly_512<false>(x0, y0, st);
        split_half_bfly_512<false>(x1, y1, st);
        storeu512(dx + pos,       x0); storeu512(dy + pos,       y0);
        storeu512(dx + pos + 64u, x1); storeu512(dy + pos + 64u, y1);
    }
    if (pos + 64u <= bytes) {
        __m512i x0 = loadu512(sx + pos), y0 = loadu512(sy + pos);
        split_half_bfly_512<false>(x0, y0, st);
        storeu512(dx + pos, x0); storeu512(dy + pos, y0);
    }
}

static CHEETAH_NOINLINE void xor_oop_512(uint8_t* __restrict dx,
                                         const uint8_t* __restrict sx,
                                         const uint8_t* __restrict sy,
                                         size_t bytes) noexcept {
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        storeu512(dx + pos, _mm512_xor_si512(loadu512(sx + pos), loadu512(sy + pos)));
        storeu512(dx + pos + 64u, _mm512_xor_si512(loadu512(sx + pos + 64u), loadu512(sy + pos + 64u)));
    }
    if (pos + 64u <= bytes) {
        storeu512(dx + pos, _mm512_xor_si512(loadu512(sx + pos), loadu512(sy + pos)));
    }
}

static CHEETAH_NOINLINE void sub_r2_fwd_lo_only_oop_512(uint8_t* __restrict dx,
                                                        const uint8_t* __restrict sx,
                                                        const uint8_t* __restrict sy,
                                                        uint8_t w8,
                                                        size_t bytes) noexcept {
    const __m512i vw = bcast_u8_512(w8);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        storeu512(dx + pos, _mm512_xor_si512(loadu512(sx + pos), gf256_mul_m512(loadu512(sy + pos), vw)));
        storeu512(dx + pos + 64u, _mm512_xor_si512(loadu512(sx + pos + 64u), gf256_mul_m512(loadu512(sy + pos + 64u), vw)));
    }
    if (pos + 64u <= bytes) {
        storeu512(dx + pos, _mm512_xor_si512(loadu512(sx + pos), gf256_mul_m512(loadu512(sy + pos), vw)));
    }
}

static CHEETAH_NOINLINE void tower_r2_fwd_lo_only_oop_general_512(uint8_t* __restrict dx,
                                                                  const uint8_t* __restrict sx,
                                                                  const uint8_t* __restrict sy,
                                                                  TowerTwiddle tw,
                                                                  size_t bytes) noexcept {
    const SplitHalfTw512 st = make_split_half_tw512(tw);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        storeu512(dx + pos,       split_half_mul_xor_512(loadu512(sx + pos),       loadu512(sy + pos),       st));
        storeu512(dx + pos + 64u, split_half_mul_xor_512(loadu512(sx + pos + 64u), loadu512(sy + pos + 64u), st));
    }
    if (pos + 64u <= bytes) {
        storeu512(dx + pos, split_half_mul_xor_512(loadu512(sx + pos), loadu512(sy + pos), st));
    }
}

static CHEETAH_NOINLINE void sub_r2_inv_xor_acc_512(uint8_t* __restrict ax,
                                                    uint8_t* __restrict ay,
                                                    const uint8_t* __restrict tx,
                                                    const uint8_t* __restrict ty,
                                                    uint8_t w8,
                                                    size_t bytes) noexcept {
    const __m512i vw = bcast_u8_512(w8);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const __m512i x0 = loadu512(tx + pos);
        const __m512i x1 = loadu512(tx + pos + 64u);
        const __m512i y0 = _mm512_xor_si512(x0, loadu512(ty + pos));
        const __m512i y1 = _mm512_xor_si512(x1, loadu512(ty + pos + 64u));
        const __m512i p0 = gf256_mul_m512(y0, vw);
        const __m512i p1 = gf256_mul_m512(y1, vw);
        storeu512(ax + pos, xor3_512(loadu512(ax + pos), x0, p0));
        storeu512(ax + pos + 64u, xor3_512(loadu512(ax + pos + 64u), x1, p1));
        storeu512(ay + pos, _mm512_xor_si512(loadu512(ay + pos), y0));
        storeu512(ay + pos + 64u, _mm512_xor_si512(loadu512(ay + pos + 64u), y1));
    }
    if (pos + 64u <= bytes) {
        const __m512i x0 = loadu512(tx + pos);
        const __m512i y0 = _mm512_xor_si512(x0, loadu512(ty + pos));
        const __m512i p0 = gf256_mul_m512(y0, vw);
        storeu512(ax + pos, xor3_512(loadu512(ax + pos), x0, p0));
        storeu512(ay + pos, _mm512_xor_si512(loadu512(ay + pos), y0));
    }
}

static CHEETAH_NOINLINE void tower_r2_inv_xor_acc_general_512(uint8_t* __restrict ax,
                                                              uint8_t* __restrict ay,
                                                              const uint8_t* __restrict tx,
                                                              const uint8_t* __restrict ty,
                                                              TowerTwiddle tw,
                                                              size_t bytes) noexcept {
    const SplitHalfTw512 st = make_split_half_tw512(tw);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        __m512i x0 = loadu512(tx + pos),       y0 = loadu512(ty + pos);
        __m512i x1 = loadu512(tx + pos + 64u), y1 = loadu512(ty + pos + 64u);
        split_half_bfly_512<true>(x0, y0, st);
        split_half_bfly_512<true>(x1, y1, st);
        storeu512(ax + pos,       _mm512_xor_si512(loadu512(ax + pos),       x0));
        storeu512(ax + pos + 64u, _mm512_xor_si512(loadu512(ax + pos + 64u), x1));
        storeu512(ay + pos,       _mm512_xor_si512(loadu512(ay + pos),       y0));
        storeu512(ay + pos + 64u, _mm512_xor_si512(loadu512(ay + pos + 64u), y1));
    }
    if (pos + 64u <= bytes) {
        __m512i x0 = loadu512(tx + pos), y0 = loadu512(ty + pos);
        split_half_bfly_512<true>(x0, y0, st);
        storeu512(ax + pos, _mm512_xor_si512(loadu512(ax + pos), x0));
        storeu512(ay + pos, _mm512_xor_si512(loadu512(ay + pos), y0));
    }
}

static CHEETAH_NOINLINE void sub_r2_inv_zero_hi_xor_acc_512(uint8_t* __restrict ax,
                                                            uint8_t* __restrict ay,
                                                            const uint8_t* __restrict tx,
                                                            uint8_t w8,
                                                            size_t bytes) noexcept {
    const __m512i vw = bcast_u8_512(static_cast<uint8_t>(1u ^ w8));
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const __m512i v0 = loadu512(tx + pos);
        const __m512i v1 = loadu512(tx + pos + 64u);
        storeu512(ay + pos, _mm512_xor_si512(loadu512(ay + pos), v0));
        storeu512(ay + pos + 64u, _mm512_xor_si512(loadu512(ay + pos + 64u), v1));
        storeu512(ax + pos, _mm512_xor_si512(loadu512(ax + pos), gf256_mul_m512(v0, vw)));
        storeu512(ax + pos + 64u, _mm512_xor_si512(loadu512(ax + pos + 64u), gf256_mul_m512(v1, vw)));
    }
    if (pos + 64u <= bytes) {
        const __m512i v0 = loadu512(tx + pos);
        storeu512(ay + pos, _mm512_xor_si512(loadu512(ay + pos), v0));
        storeu512(ax + pos, _mm512_xor_si512(loadu512(ax + pos), gf256_mul_m512(v0, vw)));
    }
}

static CHEETAH_NOINLINE void tower_r2_inv_zero_hi_xor_acc_general_512(uint8_t* __restrict ax,
                                                                      uint8_t* __restrict ay,
                                                                      const uint8_t* __restrict tx,
                                                                      TowerTwiddle tw_1m,
                                                                      size_t bytes) noexcept {
    const SplitHalfTw512 st = make_split_half_tw512(tw_1m);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const __m512i p0 = loadu512(tx + pos);
        const __m512i p1 = loadu512(tx + pos + 64u);
        storeu512(ay + pos,       _mm512_xor_si512(loadu512(ay + pos),       p0));
        storeu512(ay + pos + 64u, _mm512_xor_si512(loadu512(ay + pos + 64u), p1));
        storeu512(ax + pos,       split_half_mul_xor_512(loadu512(ax + pos),       p0, st));
        storeu512(ax + pos + 64u, split_half_mul_xor_512(loadu512(ax + pos + 64u), p1, st));
    }
    if (pos + 64u <= bytes) {
        const __m512i p0 = loadu512(tx + pos);
        storeu512(ay + pos, _mm512_xor_si512(loadu512(ay + pos), p0));
        storeu512(ax + pos, split_half_mul_xor_512(loadu512(ax + pos), p0, st));
    }
}

}  // namespace

void tower_r2_fwd_gfni(uint8_t* x, uint8_t* y, const TowerTwiddle& tw,
                       size_t bytes, size_t pf_bytes, uint8_t unroll) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: xor_mem_avx2(y, x, bytes); return;
        case TwiddleKind::One: unit_bfly_fwd_512(x, y, bytes); return;
        case TwiddleKind::Subfield: sub_r2_fwd_512(x, y, tw.k0, bytes, pf_bytes, unroll); return;
        case TwiddleKind::ImaginaryUnitW1: tower_r2_fwd_512_k<TwiddleKind::ImaginaryUnitW1>(x, y, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower_r2_fwd_512_k<TwiddleKind::ImaginaryUnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::Imaginary: tower_r2_fwd_512_k<TwiddleKind::Imaginary>(x, y, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower_r2_fwd_512_k<TwiddleKind::DiagonalUnit>(x, y, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower_r2_fwd_512_k<TwiddleKind::DiagonalUnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::Diagonal: tower_r2_fwd_512_k<TwiddleKind::Diagonal>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower_r2_fwd_512_k<TwiddleKind::UnitK0K1>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower_r2_fwd_512_k<TwiddleKind::UnitK1K2>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK0: tower_r2_fwd_512_k<TwiddleKind::UnitK0>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK1: tower_r2_fwd_512_k<TwiddleKind::UnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK2: tower_r2_fwd_512_k<TwiddleKind::UnitK2>(x, y, tw, bytes); return;
        case TwiddleKind::General:
        default:
            if (pf_bytes > 0u) tower_r2_fwd_general_512_u2<true>(x, y, tw, bytes, pf_bytes);
            else tower_r2_fwd_general_512_u2<false>(x, y, tw, bytes, 0u);
            return;
    }
}

void tower_r2_inv_gfni(uint8_t* x, uint8_t* y, const TowerTwiddle& tw,
                       size_t bytes, size_t pf_bytes, uint8_t unroll) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: xor_mem_avx2(y, x, bytes); return;
        case TwiddleKind::One: unit_bfly_inv_512(x, y, bytes); return;
        case TwiddleKind::Subfield: sub_r2_inv_512(x, y, tw.k0, bytes, pf_bytes, unroll); return;
        case TwiddleKind::ImaginaryUnitW1: tower_r2_inv_512_k<TwiddleKind::ImaginaryUnitW1>(x, y, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower_r2_inv_512_k<TwiddleKind::ImaginaryUnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::Imaginary: tower_r2_inv_512_k<TwiddleKind::Imaginary>(x, y, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower_r2_inv_512_k<TwiddleKind::DiagonalUnit>(x, y, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower_r2_inv_512_k<TwiddleKind::DiagonalUnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::Diagonal: tower_r2_inv_512_k<TwiddleKind::Diagonal>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower_r2_inv_512_k<TwiddleKind::UnitK0K1>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower_r2_inv_512_k<TwiddleKind::UnitK1K2>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK0: tower_r2_inv_512_k<TwiddleKind::UnitK0>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK1: tower_r2_inv_512_k<TwiddleKind::UnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK2: tower_r2_inv_512_k<TwiddleKind::UnitK2>(x, y, tw, bytes); return;
        case TwiddleKind::General:
        default:
            if (pf_bytes > 0u) tower_r2_inv_general_512_u2<true>(x, y, tw, bytes, pf_bytes);
            else tower_r2_inv_general_512_u2<false>(x, y, tw, bytes, 0u);
            return;
    }
}

void tower_r2_fwd_lo_only_gfni(uint8_t* x, const uint8_t* y,
                               const TowerTwiddle& tw, size_t bytes) noexcept {
    if (tw.kind == TwiddleKind::Subfield) {
        sub_r2_fwd_lo_only_512(x, y, tw.k0, bytes);
    } else {
        tower_scale_xor_mem_gfni(x, y, tw, bytes);
    }
}

static CHEETAH_NOINLINE void sub_r2_inv_lo_only_512(uint8_t* __restrict x,
                                                    const uint8_t* __restrict y,
                                                    uint8_t w8,
                                                    size_t bytes) noexcept {
    const __m512i vw = bcast_u8_512(w8);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i x0 = loadu512(x + pos);
        const __m512i x1 = loadu512(x + pos + 64u);
        const __m512i x2 = loadu512(x + pos + 128u);
        const __m512i x3 = loadu512(x + pos + 192u);
        const __m512i d0 = _mm512_xor_si512(x0, loadu512(y + pos));
        const __m512i d1 = _mm512_xor_si512(x1, loadu512(y + pos + 64u));
        const __m512i d2 = _mm512_xor_si512(x2, loadu512(y + pos + 128u));
        const __m512i d3 = _mm512_xor_si512(x3, loadu512(y + pos + 192u));
        storeu512(x + pos, _mm512_xor_si512(x0, gf256_mul_m512(d0, vw)));
        storeu512(x + pos + 64u, _mm512_xor_si512(x1, gf256_mul_m512(d1, vw)));
        storeu512(x + pos + 128u, _mm512_xor_si512(x2, gf256_mul_m512(d2, vw)));
        storeu512(x + pos + 192u, _mm512_xor_si512(x3, gf256_mul_m512(d3, vw)));
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        const __m512i x0 = loadu512(x + pos);
        const __m512i d0 = _mm512_xor_si512(x0, loadu512(y + pos));
        storeu512(x + pos, _mm512_xor_si512(x0, gf256_mul_m512(d0, vw)));
    }
}

static CHEETAH_NOINLINE void tower_r2_inv_lo_only_general_512(uint8_t* __restrict x,
                                                              const uint8_t* __restrict y,
                                                              TowerTwiddle tw,
                                                              size_t bytes) noexcept {
    const SplitHalfTw512 st = make_split_half_tw512(tw);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i x0 = loadu512(x + pos),        x1 = loadu512(x + pos + 64u);
        const __m512i x2 = loadu512(x + pos + 128u), x3 = loadu512(x + pos + 192u);
        storeu512(x + pos,        split_half_mul_xor_512(x0, _mm512_xor_si512(x0, loadu512(y + pos)),        st));
        storeu512(x + pos + 64u,  split_half_mul_xor_512(x1, _mm512_xor_si512(x1, loadu512(y + pos + 64u)),  st));
        storeu512(x + pos + 128u, split_half_mul_xor_512(x2, _mm512_xor_si512(x2, loadu512(y + pos + 128u)), st));
        storeu512(x + pos + 192u, split_half_mul_xor_512(x3, _mm512_xor_si512(x3, loadu512(y + pos + 192u)), st));
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        const __m512i x0 = loadu512(x + pos);
        storeu512(x + pos, split_half_mul_xor_512(x0, _mm512_xor_si512(x0, loadu512(y + pos)), st));
    }
}

void tower_r2_inv_lo_only_gfni(uint8_t* __restrict x,
                               const uint8_t* __restrict y,
                               const TowerTwiddle& tw,
                               size_t bytes) noexcept {
    if (tw.kind == TwiddleKind::Zero || bytes == 0u) return;
    if (tw.kind == TwiddleKind::One) {
        copy_mem_avx2(x, y, bytes);
        return;
    }
    if (tw.kind == TwiddleKind::Subfield) {
        sub_r2_inv_lo_only_512(x, y, tw.k0, bytes);
    } else {
        tower_r2_inv_lo_only_general_512(x, y, tw, bytes);
    }
}

void tower_r2_inv_zero_hi_gfni(uint8_t* x, uint8_t* y, const TowerTwiddle& tw,
                               uint8_t alpha, size_t bytes) noexcept {
    if (tw.kind == TwiddleKind::Zero) {
        copy_mem_avx2(y, x, bytes);
        return;
    }
    if (tw.kind == TwiddleKind::One) {
        copy_mem_avx2(y, x, bytes);
        std::memset(x, 0, bytes);
        return;
    }
    if (tw.kind == TwiddleKind::Subfield) {
        sub_r2_inv_zero_hi_512(x, y, tw.k0, bytes);
        return;
    }
    (void)alpha;
    const TowerTwiddle tw_1m{static_cast<uint8_t>(tw.k0 ^ 1u), tw.k1,
                             static_cast<uint8_t>(tw.k2 ^ 1u), TwiddleKind::General};
    tower_r2_inv_zero_hi_general_512(x, y, tw_1m, bytes);
}

void tower_r2_fwd_oop_gfni(uint8_t* dx, uint8_t* dy, const uint8_t* sx, const uint8_t* sy,
                           const TowerTwiddle& tw, size_t bytes) noexcept {
    if (tw.kind == TwiddleKind::Zero) {
        zero_bfly_fwd_oop_512(dx, dy, sx, sy, bytes);
    } else if (tw.kind == TwiddleKind::One) {
        unit_bfly_fwd_oop_512(dx, dy, sx, sy, bytes);
    } else if (tw.kind == TwiddleKind::Subfield) {
        sub_r2_fwd_oop_512(dx, dy, sx, sy, tw.k0, bytes);
    } else {
        tower_r2_fwd_oop_general_512(dx, dy, sx, sy, tw, bytes);
    }
}

void tower_r2_fwd_lo_only_oop_gfni(uint8_t* dx, const uint8_t* sx, const uint8_t* sy,
                                   const TowerTwiddle& tw, size_t bytes) noexcept {
    if (tw.kind == TwiddleKind::Zero) {
        copy_mem_avx2(dx, sx, bytes);
    } else if (tw.kind == TwiddleKind::One) {
        xor_oop_512(dx, sx, sy, bytes);
    } else if (tw.kind == TwiddleKind::Subfield) {
        sub_r2_fwd_lo_only_oop_512(dx, sx, sy, tw.k0, bytes);
    } else {
        tower_r2_fwd_lo_only_oop_general_512(dx, sx, sy, tw, bytes);
    }
}

void tower_r2_inv_xor_acc_gfni(uint8_t* ax, uint8_t* ay, const uint8_t* tx, const uint8_t* ty,
                               const TowerTwiddle& tw, size_t bytes) noexcept {
    if (tw.kind == TwiddleKind::Zero) {
        sub_r2_inv_xor_acc_512(ax, ay, tx, ty, 0u, bytes);
    } else if (tw.kind == TwiddleKind::Subfield || tw.kind == TwiddleKind::One) {
        sub_r2_inv_xor_acc_512(ax, ay, tx, ty, tw.k0, bytes);
    } else {
        tower_r2_inv_xor_acc_general_512(ax, ay, tx, ty, tw, bytes);
    }
}

void tower_r2_inv_zero_hi_xor_acc_gfni(uint8_t* ax, uint8_t* ay, const uint8_t* tx,
                                       const TowerTwiddle& tw, uint8_t alpha, size_t bytes) noexcept {
    if (tw.kind == TwiddleKind::Zero) {
        xor_mem_avx2(ax, tx, bytes);
        xor_mem_avx2(ay, tx, bytes);
    } else if (tw.kind == TwiddleKind::One) {
        xor_mem_avx2(ay, tx, bytes);
    } else if (tw.kind == TwiddleKind::Subfield) {
        sub_r2_inv_zero_hi_xor_acc_512(ax, ay, tx, tw.k0, bytes);
    } else {
        (void)alpha;
        const TowerTwiddle tw_1m{static_cast<uint8_t>(tw.k0 ^ 1u), tw.k1,
                                 static_cast<uint8_t>(tw.k2 ^ 1u), TwiddleKind::General};
        tower_r2_inv_zero_hi_xor_acc_general_512(ax, ay, tx, tw_1m, bytes);
    }
}

// ============================================================================
// Group 5C: Tower GF(2^16) Radix-4 Cantor & Stage-Decoupled F_4 (5 Functions)
//   Repack ONCE on entry -> BOTH stages in 512-bit ZMM (all twiddles hoisted,
//   <= 18/32 ZMMs, 0 spills!) -> repack ONCE on exit!
// ============================================================================

namespace {

template <bool Z02, bool Sub02>
static CHEETAH_NOINLINE void tower_r4_cantor_fwd_512_t(uint8_t* __restrict p0,
                                                       uint8_t* __restrict p1,
                                                       uint8_t* __restrict p2,
                                                       uint8_t* __restrict p3,
                                                       TowerTwiddle tw02,
                                                       TowerTwiddle tw01,
                                                       TowerTwiddle tw23,
                                                       size_t bytes) noexcept {
    const __m512i v02_0 = bcast_u8_512(tw02.k0);
    const __m512i v02_1 = bcast_u8_512(tw02.k1);
    const __m512i v02_2 = bcast_u8_512(tw02.k2);
    const __m512i v01_0 = bcast_u8_512(tw01.k0);
    const __m512i v01_1 = bcast_u8_512(tw01.k1);
    const __m512i v01_2 = bcast_u8_512(tw01.k2);
    const __m512i v23_0 = bcast_u8_512(tw23.k0);
    const __m512i v23_1 = bcast_u8_512(tw23.k1);
    const __m512i v23_2 = bcast_u8_512(tw23.k2);

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        PlanarVec64 a0 = load_planar_128B(p0 + pos);
        PlanarVec64 a1 = load_planar_128B(p1 + pos);
        PlanarVec64 a2 = load_planar_128B(p2 + pos);
        PlanarVec64 a3 = load_planar_128B(p3 + pos);

        // Stage hi (tw02): (a0, a2), (a1, a3)
        if constexpr (Z02) {
            a2 = tower_xor_512(a2, a0);
            a3 = tower_xor_512(a3, a1);
        } else if constexpr (Sub02) {
            a0.lo = _mm512_xor_si512(a0.lo, gf256_mul_m512(a2.lo, v02_0));
            a0.hi = _mm512_xor_si512(a0.hi, gf256_mul_m512(a2.hi, v02_0));
            a2 = tower_xor_512(a2, a0);
            a1.lo = _mm512_xor_si512(a1.lo, gf256_mul_m512(a3.lo, v02_0));
            a1.hi = _mm512_xor_si512(a1.hi, gf256_mul_m512(a3.hi, v02_0));
            a3 = tower_xor_512(a3, a1);
        } else {
            tower_mul_xor_512(a0, a2, v02_0, v02_1, v02_2);
            tower_mul_xor_512(a1, a3, v02_0, v02_1, v02_2);
            a2 = tower_xor_512(a2, a0);
            a3 = tower_xor_512(a3, a1);
        }

        // Stage lo (tw01, tw23): (a0, a1), (a2, a3)
        tower_mul_xor_512(a0, a1, v01_0, v01_1, v01_2);
        a1 = tower_xor_512(a1, a0);
        tower_mul_xor_512(a2, a3, v23_0, v23_1, v23_2);
        a3 = tower_xor_512(a3, a2);

        store_planar_128B(p0 + pos, a0);
        store_planar_128B(p1 + pos, a1);
        store_planar_128B(p2 + pos, a2);
        store_planar_128B(p3 + pos, a3);
    }
    if (pos + 64u <= bytes) {
        PlanarVec32 a0{loadu256(p0 + pos), loadu256(p0 + pos + 32u)};
        PlanarVec32 a1{loadu256(p1 + pos), loadu256(p1 + pos + 32u)};
        PlanarVec32 a2{loadu256(p2 + pos), loadu256(p2 + pos + 32u)};
        PlanarVec32 a3{loadu256(p3 + pos), loadu256(p3 + pos + 32u)};

        if constexpr (Z02) {
            a2 = tower_xor_vec(a2, a0);
            a3 = tower_xor_vec(a3, a1);
        } else if constexpr (Sub02) {
            const __m256i y02_0 = _mm512_castsi512_si256(v02_0);
            a0.lo = _mm256_xor_si256(a0.lo, gf256_mul_m256(a2.lo, y02_0));
            a0.hi = _mm256_xor_si256(a0.hi, gf256_mul_m256(a2.hi, y02_0));
            a2 = tower_xor_vec(a2, a0);
            a1.lo = _mm256_xor_si256(a1.lo, gf256_mul_m256(a3.lo, y02_0));
            a1.hi = _mm256_xor_si256(a1.hi, gf256_mul_m256(a3.hi, y02_0));
            a3 = tower_xor_vec(a3, a1);
        } else {
            tower_mul_xor_256(a0, a2, _mm512_castsi512_si256(v02_0),
                              _mm512_castsi512_si256(v02_1), _mm512_castsi512_si256(v02_2));
            tower_mul_xor_256(a1, a3, _mm512_castsi512_si256(v02_0),
                              _mm512_castsi512_si256(v02_1), _mm512_castsi512_si256(v02_2));
            a2 = tower_xor_vec(a2, a0);
            a3 = tower_xor_vec(a3, a1);
        }

        tower_mul_xor_256(a0, a1, _mm512_castsi512_si256(v01_0),
                          _mm512_castsi512_si256(v01_1), _mm512_castsi512_si256(v01_2));
        a1 = tower_xor_vec(a1, a0);
        tower_mul_xor_256(a2, a3, _mm512_castsi512_si256(v23_0),
                          _mm512_castsi512_si256(v23_1), _mm512_castsi512_si256(v23_2));
        a3 = tower_xor_vec(a3, a2);

        storeu256(p0 + pos, a0.lo); storeu256(p0 + pos + 32u, a0.hi);
        storeu256(p1 + pos, a1.lo); storeu256(p1 + pos + 32u, a1.hi);
        storeu256(p2 + pos, a2.lo); storeu256(p2 + pos + 32u, a2.hi);
        storeu256(p3 + pos, a3.lo); storeu256(p3 + pos + 32u, a3.hi);
    }
}

template <bool Z02, bool Sub02>
static CHEETAH_NOINLINE void tower_r4_cantor_inv_512_t(uint8_t* __restrict p0,
                                                       uint8_t* __restrict p1,
                                                       uint8_t* __restrict p2,
                                                       uint8_t* __restrict p3,
                                                       TowerTwiddle tw02,
                                                       TowerTwiddle tw01,
                                                       TowerTwiddle tw23,
                                                       size_t bytes) noexcept {
    const __m512i v02_0 = bcast_u8_512(tw02.k0);
    const __m512i v02_1 = bcast_u8_512(tw02.k1);
    const __m512i v02_2 = bcast_u8_512(tw02.k2);
    const __m512i v01_0 = bcast_u8_512(tw01.k0);
    const __m512i v01_1 = bcast_u8_512(tw01.k1);
    const __m512i v01_2 = bcast_u8_512(tw01.k2);
    const __m512i v23_0 = bcast_u8_512(tw23.k0);
    const __m512i v23_1 = bcast_u8_512(tw23.k1);
    const __m512i v23_2 = bcast_u8_512(tw23.k2);

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        PlanarVec64 a0 = load_planar_128B(p0 + pos);
        PlanarVec64 a1 = load_planar_128B(p1 + pos);
        PlanarVec64 a2 = load_planar_128B(p2 + pos);
        PlanarVec64 a3 = load_planar_128B(p3 + pos);

        // Stage lo inverse
        a1 = tower_xor_512(a1, a0);
        tower_mul_xor_512(a0, a1, v01_0, v01_1, v01_2);
        a3 = tower_xor_512(a3, a2);
        tower_mul_xor_512(a2, a3, v23_0, v23_1, v23_2);

        // Stage hi inverse
        a2 = tower_xor_512(a2, a0);
        a3 = tower_xor_512(a3, a1);
        if constexpr (Z02) {
            // Done
        } else if constexpr (Sub02) {
            a0.lo = _mm512_xor_si512(a0.lo, gf256_mul_m512(a2.lo, v02_0));
            a0.hi = _mm512_xor_si512(a0.hi, gf256_mul_m512(a2.hi, v02_0));
            a1.lo = _mm512_xor_si512(a1.lo, gf256_mul_m512(a3.lo, v02_0));
            a1.hi = _mm512_xor_si512(a1.hi, gf256_mul_m512(a3.hi, v02_0));
        } else {
            tower_mul_xor_512(a0, a2, v02_0, v02_1, v02_2);
            tower_mul_xor_512(a1, a3, v02_0, v02_1, v02_2);
        }

        store_planar_128B(p0 + pos, a0);
        store_planar_128B(p1 + pos, a1);
        store_planar_128B(p2 + pos, a2);
        store_planar_128B(p3 + pos, a3);
    }
    if (pos + 64u <= bytes) {
        PlanarVec32 a0{loadu256(p0 + pos), loadu256(p0 + pos + 32u)};
        PlanarVec32 a1{loadu256(p1 + pos), loadu256(p1 + pos + 32u)};
        PlanarVec32 a2{loadu256(p2 + pos), loadu256(p2 + pos + 32u)};
        PlanarVec32 a3{loadu256(p3 + pos), loadu256(p3 + pos + 32u)};

        a1 = tower_xor_vec(a1, a0);
        tower_mul_xor_256(a0, a1, _mm512_castsi512_si256(v01_0),
                          _mm512_castsi512_si256(v01_1), _mm512_castsi512_si256(v01_2));
        a3 = tower_xor_vec(a3, a2);
        tower_mul_xor_256(a2, a3, _mm512_castsi512_si256(v23_0),
                          _mm512_castsi512_si256(v23_1), _mm512_castsi512_si256(v23_2));
        a2 = tower_xor_vec(a2, a0);
        a3 = tower_xor_vec(a3, a1);
        if constexpr (Z02) {
            // Done
        } else if constexpr (Sub02) {
            const __m256i y02_0 = _mm512_castsi512_si256(v02_0);
            a0.lo = _mm256_xor_si256(a0.lo, gf256_mul_m256(a2.lo, y02_0));
            a0.hi = _mm256_xor_si256(a0.hi, gf256_mul_m256(a2.hi, y02_0));
            a1.lo = _mm256_xor_si256(a1.lo, gf256_mul_m256(a3.lo, y02_0));
            a1.hi = _mm256_xor_si256(a1.hi, gf256_mul_m256(a3.hi, y02_0));
        } else {
            tower_mul_xor_256(a0, a2, _mm512_castsi512_si256(v02_0),
                              _mm512_castsi512_si256(v02_1), _mm512_castsi512_si256(v02_2));
            tower_mul_xor_256(a1, a3, _mm512_castsi512_si256(v02_0),
                              _mm512_castsi512_si256(v02_1), _mm512_castsi512_si256(v02_2));
        }

        storeu256(p0 + pos, a0.lo); storeu256(p0 + pos + 32u, a0.hi);
        storeu256(p1 + pos, a1.lo); storeu256(p1 + pos + 32u, a1.hi);
        storeu256(p2 + pos, a2.lo); storeu256(p2 + pos + 32u, a2.hi);
        storeu256(p3 + pos, a3.lo); storeu256(p3 + pos + 32u, a3.hi);
    }
}

template <bool Z02, bool Sub02>
static CHEETAH_NOINLINE void tower_r4_cantor_inv_xor_acc_512_t(uint8_t* __restrict acc_base,
                                                               const uint8_t* __restrict tmp_base,
                                                               size_t row_step,
                                                               TowerTwiddle tw02,
                                                               TowerTwiddle tw01,
                                                               TowerTwiddle tw23,
                                                               size_t bytes) noexcept {
    const __m512i v02_0 = bcast_u8_512(tw02.k0);
    const __m512i v02_1 = bcast_u8_512(tw02.k1);
    const __m512i v02_2 = bcast_u8_512(tw02.k2);
    const __m512i v01_0 = bcast_u8_512(tw01.k0);
    const __m512i v01_1 = bcast_u8_512(tw01.k1);
    const __m512i v01_2 = bcast_u8_512(tw01.k2);
    const __m512i v23_0 = bcast_u8_512(tw23.k0);
    const __m512i v23_1 = bcast_u8_512(tw23.k1);
    const __m512i v23_2 = bcast_u8_512(tw23.k2);

    const uint8_t* s0 = tmp_base;
    const uint8_t* s1 = s0 + row_step;
    const uint8_t* s2 = s1 + row_step;
    const uint8_t* s3 = s2 + row_step;
    uint8_t* d0 = acc_base;
    uint8_t* d1 = d0 + row_step;
    uint8_t* d2 = d1 + row_step;
    uint8_t* d3 = d2 + row_step;

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        PlanarVec64 a0 = load_planar_128B(s0 + pos);
        PlanarVec64 a1 = load_planar_128B(s1 + pos);
        PlanarVec64 a2 = load_planar_128B(s2 + pos);
        PlanarVec64 a3 = load_planar_128B(s3 + pos);

        a1 = tower_xor_512(a1, a0);
        tower_mul_xor_512(a0, a1, v01_0, v01_1, v01_2);
        a3 = tower_xor_512(a3, a2);
        tower_mul_xor_512(a2, a3, v23_0, v23_1, v23_2);

        a2 = tower_xor_512(a2, a0);
        a3 = tower_xor_512(a3, a1);
        if constexpr (Z02) {
            // Done
        } else if constexpr (Sub02) {
            a0.lo = _mm512_xor_si512(a0.lo, gf256_mul_m512(a2.lo, v02_0));
            a0.hi = _mm512_xor_si512(a0.hi, gf256_mul_m512(a2.hi, v02_0));
            a1.lo = _mm512_xor_si512(a1.lo, gf256_mul_m512(a3.lo, v02_0));
            a1.hi = _mm512_xor_si512(a1.hi, gf256_mul_m512(a3.hi, v02_0));
        } else {
            tower_mul_xor_512(a0, a2, v02_0, v02_1, v02_2);
            tower_mul_xor_512(a1, a3, v02_0, v02_1, v02_2);
        }

        xor_store_planar_128B(d0 + pos, a0);
        xor_store_planar_128B(d1 + pos, a1);
        xor_store_planar_128B(d2 + pos, a2);
        xor_store_planar_128B(d3 + pos, a3);
    }
    if (pos + 64u <= bytes) {
        PlanarVec32 a0{loadu256(s0 + pos), loadu256(s0 + pos + 32u)};
        PlanarVec32 a1{loadu256(s1 + pos), loadu256(s1 + pos + 32u)};
        PlanarVec32 a2{loadu256(s2 + pos), loadu256(s2 + pos + 32u)};
        PlanarVec32 a3{loadu256(s3 + pos), loadu256(s3 + pos + 32u)};

        a1 = tower_xor_vec(a1, a0);
        tower_mul_xor_256(a0, a1, _mm512_castsi512_si256(v01_0),
                          _mm512_castsi512_si256(v01_1), _mm512_castsi512_si256(v01_2));
        a3 = tower_xor_vec(a3, a2);
        tower_mul_xor_256(a2, a3, _mm512_castsi512_si256(v23_0),
                          _mm512_castsi512_si256(v23_1), _mm512_castsi512_si256(v23_2));
        a2 = tower_xor_vec(a2, a0);
        a3 = tower_xor_vec(a3, a1);
        if constexpr (Z02) {
            // Done
        } else if constexpr (Sub02) {
            const __m256i y02_0 = _mm512_castsi512_si256(v02_0);
            a0.lo = _mm256_xor_si256(a0.lo, gf256_mul_m256(a2.lo, y02_0));
            a0.hi = _mm256_xor_si256(a0.hi, gf256_mul_m256(a2.hi, y02_0));
            a1.lo = _mm256_xor_si256(a1.lo, gf256_mul_m256(a3.lo, y02_0));
            a1.hi = _mm256_xor_si256(a1.hi, gf256_mul_m256(a3.hi, y02_0));
        } else {
            tower_mul_xor_256(a0, a2, _mm512_castsi512_si256(v02_0),
                              _mm512_castsi512_si256(v02_1), _mm512_castsi512_si256(v02_2));
            tower_mul_xor_256(a1, a3, _mm512_castsi512_si256(v02_0),
                              _mm512_castsi512_si256(v02_1), _mm512_castsi512_si256(v02_2));
        }

        storeu256(d0 + pos, _mm256_xor_si256(loadu256(d0 + pos), a0.lo));
        storeu256(d0 + pos + 32u, _mm256_xor_si256(loadu256(d0 + pos + 32u), a0.hi));
        storeu256(d1 + pos, _mm256_xor_si256(loadu256(d1 + pos), a1.lo));
        storeu256(d1 + pos + 32u, _mm256_xor_si256(loadu256(d1 + pos + 32u), a1.hi));
        storeu256(d2 + pos, _mm256_xor_si256(loadu256(d2 + pos), a2.lo));
        storeu256(d2 + pos + 32u, _mm256_xor_si256(loadu256(d2 + pos + 32u), a2.hi));
        storeu256(d3 + pos, _mm256_xor_si256(loadu256(d3 + pos), a3.lo));
        storeu256(d3 + pos + 32u, _mm256_xor_si256(loadu256(d3 + pos + 32u), a3.hi));
    }
}

static CHEETAH_NOINLINE void sub_r4_f4_zero_fwd_512(uint8_t* __restrict p0,
                                                    uint8_t* __restrict p1,
                                                    uint8_t* __restrict p2,
                                                    uint8_t* __restrict p3,
                                                    uint8_t omega,
                                                    size_t bytes) noexcept {
    const __m512i vom = bcast_u8_512(omega);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const __m512i a0 = loadu512(p0 + pos);
        const __m512i a1 = loadu512(p1 + pos);
        const __m512i a2 = loadu512(p2 + pos);
        const __m512i a3 = loadu512(p3 + pos);
        const __m512i b0 = loadu512(p0 + pos + 64u);
        const __m512i b1 = loadu512(p1 + pos + 64u);
        const __m512i b2 = loadu512(p2 + pos + 64u);
        const __m512i b3 = loadu512(p3 + pos + 64u);

        const __m512i sa = _mm512_xor_si512(a1, a3);
        const __m512i sb = _mm512_xor_si512(b1, b3);
        const __m512i wsa = gf256_mul_m512(sa, vom);
        const __m512i wsb = gf256_mul_m512(sb, vom);
        const __m512i y2a = xor3_512(a0, a2, wsa);
        const __m512i y2b = xor3_512(b0, b2, wsb);

        storeu512(p1 + pos, _mm512_xor_si512(a0, a1));
        storeu512(p2 + pos, y2a);
        storeu512(p3 + pos, _mm512_xor_si512(y2a, sa));
        storeu512(p1 + pos + 64u, _mm512_xor_si512(b0, b1));
        storeu512(p2 + pos + 64u, y2b);
        storeu512(p3 + pos + 64u, _mm512_xor_si512(y2b, sb));
    }
    if (pos + 64u <= bytes) {
        const __m512i a0 = loadu512(p0 + pos);
        const __m512i a1 = loadu512(p1 + pos);
        const __m512i a2 = loadu512(p2 + pos);
        const __m512i a3 = loadu512(p3 + pos);
        const __m512i sa = _mm512_xor_si512(a1, a3);
        const __m512i y2a = xor3_512(a0, a2, gf256_mul_m512(sa, vom));
        storeu512(p1 + pos, _mm512_xor_si512(a0, a1));
        storeu512(p2 + pos, y2a);
        storeu512(p3 + pos, _mm512_xor_si512(y2a, sa));
    }
}

static CHEETAH_NOINLINE void sub_r4_f4_zero_inv_512(uint8_t* __restrict p0,
                                                    uint8_t* __restrict p1,
                                                    uint8_t* __restrict p2,
                                                    uint8_t* __restrict p3,
                                                    uint8_t omega,
                                                    size_t bytes) noexcept {
    const __m512i vom = bcast_u8_512(omega);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const __m512i y0a = loadu512(p0 + pos);
        const __m512i y1a = loadu512(p1 + pos);
        const __m512i y2a = loadu512(p2 + pos);
        const __m512i y3a = loadu512(p3 + pos);
        const __m512i y0b = loadu512(p0 + pos + 64u);
        const __m512i y1b = loadu512(p1 + pos + 64u);
        const __m512i y2b = loadu512(p2 + pos + 64u);
        const __m512i y3b = loadu512(p3 + pos + 64u);

        const __m512i u1a = _mm512_xor_si512(y0a, y1a);
        const __m512i u1b = _mm512_xor_si512(y0b, y1b);
        const __m512i sa = _mm512_xor_si512(y2a, y3a);
        const __m512i sb = _mm512_xor_si512(y2b, y3b);
        const __m512i wsa = gf256_mul_m512(sa, vom);
        const __m512i wsb = gf256_mul_m512(sb, vom);

        storeu512(p1 + pos, u1a);
        storeu512(p2 + pos, xor3_512(y0a, y2a, wsa));
        storeu512(p3 + pos, _mm512_xor_si512(u1a, sa));
        storeu512(p1 + pos + 64u, u1b);
        storeu512(p2 + pos + 64u, xor3_512(y0b, y2b, wsb));
        storeu512(p3 + pos + 64u, _mm512_xor_si512(u1b, sb));
    }
    if (pos + 64u <= bytes) {
        const __m512i y0a = loadu512(p0 + pos);
        const __m512i y1a = loadu512(p1 + pos);
        const __m512i y2a = loadu512(p2 + pos);
        const __m512i y3a = loadu512(p3 + pos);
        const __m512i u1a = _mm512_xor_si512(y0a, y1a);
        const __m512i sa = _mm512_xor_si512(y2a, y3a);
        storeu512(p1 + pos, u1a);
        storeu512(p2 + pos, xor3_512(y0a, y2a, gf256_mul_m512(sa, vom)));
        storeu512(p3 + pos, _mm512_xor_si512(u1a, sa));
    }
}

static CHEETAH_NOINLINE void sub_r4_f4_gen_fwd_512(uint8_t* __restrict p0,
                                                   uint8_t* __restrict p1,
                                                   uint8_t* __restrict p2,
                                                   uint8_t* __restrict p3,
                                                   uint8_t mu0,
                                                   uint8_t omega,
                                                   size_t bytes) noexcept {
    const uint8_t k2 = static_cast<uint8_t>(gf256_mul(mu0, mu0) ^ mu0);
    const uint8_t k3 = gf256_mul(mu0, k2);
    const __m512i vmu = bcast_u8_512(mu0);
    const __m512i vk2 = bcast_u8_512(k2);
    const __m512i vk3 = bcast_u8_512(k3);
    const __m512i vom = bcast_u8_512(omega);

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        for (size_t sub = 0u; sub < 128u; sub += 64u) {
            const size_t cur = pos + sub;
            const __m512i a0 = loadu512(p0 + cur);
            const __m512i a1 = loadu512(p1 + cur);
            const __m512i a2 = loadu512(p2 + cur);
            const __m512i a3 = loadu512(p3 + cur);

            const __m512i m1 = gf256_mul_m512(a1, vmu);
            const __m512i m2 = gf256_mul_m512(a2, vk2);
            const __m512i m3 = gf256_mul_m512(a3, vk2);
            const __m512i m4 = gf256_mul_m512(a3, vk3);
            const __m512i m5 = gf256_mul_m512(a3, vmu);

            const __m512i u0 = xor3_512(_mm512_xor_si512(a0, m1), m2, m4);
            const __m512i u1 = _mm512_xor_si512(a1, m3);
            const __m512i u2 = _mm512_xor_si512(a2, m5);

            const __m512i s = _mm512_xor_si512(u1, a3);
            const __m512i y2 = xor3_512(u0, u2, gf256_mul_m512(s, vom));

            storeu512(p0 + cur, u0);
            storeu512(p1 + cur, _mm512_xor_si512(u0, u1));
            storeu512(p2 + cur, y2);
            storeu512(p3 + cur, _mm512_xor_si512(y2, s));
        }
    }
    if (pos + 64u <= bytes) {
        const __m512i a0 = loadu512(p0 + pos);
        const __m512i a1 = loadu512(p1 + pos);
        const __m512i a2 = loadu512(p2 + pos);
        const __m512i a3 = loadu512(p3 + pos);

        const __m512i m1 = gf256_mul_m512(a1, vmu);
        const __m512i m2 = gf256_mul_m512(a2, vk2);
        const __m512i m3 = gf256_mul_m512(a3, vk2);
        const __m512i m4 = gf256_mul_m512(a3, vk3);
        const __m512i m5 = gf256_mul_m512(a3, vmu);

        const __m512i u0 = xor3_512(_mm512_xor_si512(a0, m1), m2, m4);
        const __m512i u1 = _mm512_xor_si512(a1, m3);
        const __m512i u2 = _mm512_xor_si512(a2, m5);

        const __m512i s = _mm512_xor_si512(u1, a3);
        const __m512i y2 = xor3_512(u0, u2, gf256_mul_m512(s, vom));

        storeu512(p0 + pos, u0);
        storeu512(p1 + pos, _mm512_xor_si512(u0, u1));
        storeu512(p2 + pos, y2);
        storeu512(p3 + pos, _mm512_xor_si512(y2, s));
        pos += 64u;
    }
    if (pos + 32u <= bytes) {
        const __m256i ymu = _mm512_castsi512_si256(vmu);
        const __m256i yk2 = _mm512_castsi512_si256(vk2);
        const __m256i yk3 = _mm512_castsi512_si256(vk3);
        const __m256i yom = _mm512_castsi512_si256(vom);
        const __m256i a0 = loadu256(p0 + pos);
        const __m256i a1 = loadu256(p1 + pos);
        const __m256i a2 = loadu256(p2 + pos);
        const __m256i a3 = loadu256(p3 + pos);

        const __m256i m1 = gf256_mul_m256(a1, ymu);
        const __m256i m2 = gf256_mul_m256(a2, yk2);
        const __m256i m3 = gf256_mul_m256(a3, yk2);
        const __m256i m4 = gf256_mul_m256(a3, yk3);
        const __m256i m5 = gf256_mul_m256(a3, ymu);

        const __m256i u0 = xor3_256(_mm256_xor_si256(a0, m1), m2, m4);
        const __m256i u1 = _mm256_xor_si256(a1, m3);
        const __m256i u2 = _mm256_xor_si256(a2, m5);

        const __m256i s = _mm256_xor_si256(u1, a3);
        const __m256i y2 = xor3_256(u0, u2, gf256_mul_m256(s, yom));

        storeu256(p0 + pos, u0);
        storeu256(p1 + pos, _mm256_xor_si256(u0, u1));
        storeu256(p2 + pos, y2);
        storeu256(p3 + pos, _mm256_xor_si256(y2, s));
    }
}

static CHEETAH_NOINLINE void sub_r4_f4_gen_inv_512(uint8_t* __restrict p0,
                                                   uint8_t* __restrict p1,
                                                   uint8_t* __restrict p2,
                                                   uint8_t* __restrict p3,
                                                   uint8_t mu0,
                                                   uint8_t omega,
                                                   size_t bytes) noexcept {
    const uint8_t k2 = static_cast<uint8_t>(gf256_mul(mu0, mu0) ^ mu0);
    const uint8_t k3 = gf256_mul(mu0, k2);
    const __m512i vmu = bcast_u8_512(mu0);
    const __m512i vk2 = bcast_u8_512(k2);
    const __m512i vk3 = bcast_u8_512(k3);
    const __m512i vom = bcast_u8_512(omega);

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        for (size_t sub = 0u; sub < 128u; sub += 64u) {
            const size_t cur = pos + sub;
            const __m512i y0 = loadu512(p0 + cur);
            const __m512i y1 = loadu512(p1 + cur);
            const __m512i y2 = loadu512(p2 + cur);
            const __m512i y3 = loadu512(p3 + cur);

            const __m512i u1 = _mm512_xor_si512(y0, y1);
            const __m512i s = _mm512_xor_si512(y2, y3);
            const __m512i u2 = xor3_512(y0, y2, gf256_mul_m512(s, vom));
            const __m512i u3 = _mm512_xor_si512(u1, s);

            const __m512i m1 = gf256_mul_m512(u1, vmu);
            const __m512i m2 = gf256_mul_m512(u2, vk2);
            const __m512i m3 = gf256_mul_m512(u3, vk2);
            const __m512i m4 = gf256_mul_m512(u3, vk3);
            const __m512i m5 = gf256_mul_m512(u3, vmu);

            storeu512(p0 + cur, xor3_512(_mm512_xor_si512(y0, m1), m2, m4));
            storeu512(p1 + cur, _mm512_xor_si512(u1, m3));
            storeu512(p2 + cur, _mm512_xor_si512(u2, m5));
            storeu512(p3 + cur, u3);
        }
    }
    if (pos + 64u <= bytes) {
        const __m512i y0 = loadu512(p0 + pos);
        const __m512i y1 = loadu512(p1 + pos);
        const __m512i y2 = loadu512(p2 + pos);
        const __m512i y3 = loadu512(p3 + pos);

        const __m512i u1 = _mm512_xor_si512(y0, y1);
        const __m512i s = _mm512_xor_si512(y2, y3);
        const __m512i u2 = xor3_512(y0, y2, gf256_mul_m512(s, vom));
        const __m512i u3 = _mm512_xor_si512(u1, s);

        const __m512i m1 = gf256_mul_m512(u1, vmu);
        const __m512i m2 = gf256_mul_m512(u2, vk2);
        const __m512i m3 = gf256_mul_m512(u3, vk2);
        const __m512i m4 = gf256_mul_m512(u3, vk3);
        const __m512i m5 = gf256_mul_m512(u3, vmu);

        storeu512(p0 + pos, xor3_512(_mm512_xor_si512(y0, m1), m2, m4));
        storeu512(p1 + pos, _mm512_xor_si512(u1, m3));
        storeu512(p2 + pos, _mm512_xor_si512(u2, m5));
        storeu512(p3 + pos, u3);
        pos += 64u;
    }
    if (pos + 32u <= bytes) {
        const __m256i ymu = _mm512_castsi512_si256(vmu);
        const __m256i yk2 = _mm512_castsi512_si256(vk2);
        const __m256i yk3 = _mm512_castsi512_si256(vk3);
        const __m256i yom = _mm512_castsi512_si256(vom);
        const __m256i y0 = loadu256(p0 + pos);
        const __m256i y1 = loadu256(p1 + pos);
        const __m256i y2 = loadu256(p2 + pos);
        const __m256i y3 = loadu256(p3 + pos);

        const __m256i u1 = _mm256_xor_si256(y0, y1);
        const __m256i s = _mm256_xor_si256(y2, y3);
        const __m256i u2 = xor3_256(y0, y2, gf256_mul_m256(s, yom));
        const __m256i u3 = _mm256_xor_si256(u1, s);

        const __m256i m1 = gf256_mul_m256(u1, ymu);
        const __m256i m2 = gf256_mul_m256(u2, yk2);
        const __m256i m3 = gf256_mul_m256(u3, yk2);
        const __m256i m4 = gf256_mul_m256(u3, yk3);
        const __m256i m5 = gf256_mul_m256(u3, ymu);

        storeu256(p0 + pos, xor3_256(_mm256_xor_si256(y0, m1), m2, m4));
        storeu256(p1 + pos, _mm256_xor_si256(u1, m3));
        storeu256(p2 + pos, _mm256_xor_si256(u2, m5));
        storeu256(p3 + pos, u3);
    }
}

static CHEETAH_NOINLINE void tower_r4_f4_gen_fwd_512(uint8_t* __restrict p0,
                                                     uint8_t* __restrict p1,
                                                     uint8_t* __restrict p2,
                                                     uint8_t* __restrict p3,
                                                     const TowerTwiddle* __restrict tw3,
                                                     uint8_t omega,
                                                     size_t bytes) noexcept {
    const __m512i t0_0 = bcast_u8_512(tw3[0].k0);
    const __m512i t0_1 = bcast_u8_512(tw3[0].k1);
    const __m512i t0_2 = bcast_u8_512(tw3[0].k2);
    const __m512i t1_0 = bcast_u8_512(tw3[1].k0);
    const __m512i t1_1 = bcast_u8_512(tw3[1].k1);
    const __m512i t1_2 = bcast_u8_512(tw3[1].k2);
    const __m512i t2_0 = bcast_u8_512(tw3[2].k0);
    const __m512i t2_1 = bcast_u8_512(tw3[2].k1);
    const __m512i t2_2 = bcast_u8_512(tw3[2].k2);
    const __m512i vom = bcast_u8_512(omega);

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        PlanarVec64 a0 = load_planar_128B(p0 + pos);
        PlanarVec64 a1 = load_planar_128B(p1 + pos);
        PlanarVec64 a2 = load_planar_128B(p2 + pos);
        const PlanarVec64 a3 = load_planar_128B(p3 + pos);
        const __m512i s3 = _mm512_xor_si512(a3.lo, a3.hi);

        // Exact Depth-1 S(mu0): read original a1, a2 before mutating them.
        tower_mul_xor_512(a0, a1, t0_0, t0_1, t0_2);
        tower_mul_xor_512(a0, a2, t1_0, t1_1, t1_2);
        tower_mul_xor_presum_512(a1, a3, s3, t1_0, t1_1, t1_2);
        tower_mul_xor_presum_512(a0, a3, s3, t2_0, t2_1, t2_2);
        tower_mul_xor_presum_512(a2, a3, s3, t0_0, t0_1, t0_2);

        // Fixed F_4-DFT
        const PlanarVec64 y1 = tower_xor_512(a0, a1);
        const PlanarVec64 s = tower_xor_512(a1, a3);
        const PlanarVec64 y2{
            xor3_512(a0.lo, a2.lo, gf256_mul_m512(s.lo, vom)),
            xor3_512(a0.hi, a2.hi, gf256_mul_m512(s.hi, vom)),
        };
        const PlanarVec64 y3 = tower_xor_512(y2, s);

        store_planar_128B(p0 + pos, a0);
        store_planar_128B(p1 + pos, y1);
        store_planar_128B(p2 + pos, y2);
        store_planar_128B(p3 + pos, y3);
    }
    if (pos + 64u <= bytes) {
        PlanarVec32 a0{loadu256(p0 + pos), loadu256(p0 + pos + 32u)};
        PlanarVec32 a1{loadu256(p1 + pos), loadu256(p1 + pos + 32u)};
        PlanarVec32 a2{loadu256(p2 + pos), loadu256(p2 + pos + 32u)};
        const PlanarVec32 a3{loadu256(p3 + pos), loadu256(p3 + pos + 32u)};
        const __m256i s3 = _mm256_xor_si256(a3.lo, a3.hi);

        tower_mul_xor_256(a0, a1, _mm512_castsi512_si256(t0_0),
                          _mm512_castsi512_si256(t0_1), _mm512_castsi512_si256(t0_2));
        tower_mul_xor_256(a0, a2, _mm512_castsi512_si256(t1_0),
                          _mm512_castsi512_si256(t1_1), _mm512_castsi512_si256(t1_2));
        tower_mul_xor_presum_256(a1, a3, s3, _mm512_castsi512_si256(t1_0),
                                 _mm512_castsi512_si256(t1_1), _mm512_castsi512_si256(t1_2));
        tower_mul_xor_presum_256(a0, a3, s3, _mm512_castsi512_si256(t2_0),
                                 _mm512_castsi512_si256(t2_1), _mm512_castsi512_si256(t2_2));
        tower_mul_xor_presum_256(a2, a3, s3, _mm512_castsi512_si256(t0_0),
                                 _mm512_castsi512_si256(t0_1), _mm512_castsi512_si256(t0_2));

        const PlanarVec32 y1 = tower_xor_vec(a0, a1);
        const PlanarVec32 s = tower_xor_vec(a1, a3);
        const __m256i yom = _mm512_castsi512_si256(vom);
        const PlanarVec32 y2{
            xor3_256(a0.lo, a2.lo, gf256_mul_m256(s.lo, yom)),
            xor3_256(a0.hi, a2.hi, gf256_mul_m256(s.hi, yom)),
        };
        const PlanarVec32 y3 = tower_xor_vec(y2, s);

        storeu256(p0 + pos, a0.lo); storeu256(p0 + pos + 32u, a0.hi);
        storeu256(p1 + pos, y1.lo); storeu256(p1 + pos + 32u, y1.hi);
        storeu256(p2 + pos, y2.lo); storeu256(p2 + pos + 32u, y2.hi);
        storeu256(p3 + pos, y3.lo); storeu256(p3 + pos + 32u, y3.hi);
    }
}

static CHEETAH_NOINLINE void tower_r4_f4_gen_inv_512(uint8_t* __restrict p0,
                                                     uint8_t* __restrict p1,
                                                     uint8_t* __restrict p2,
                                                     uint8_t* __restrict p3,
                                                     const TowerTwiddle* __restrict tw3,
                                                     uint8_t omega,
                                                     size_t bytes) noexcept {
    const __m512i t0_0 = bcast_u8_512(tw3[0].k0);
    const __m512i t0_1 = bcast_u8_512(tw3[0].k1);
    const __m512i t0_2 = bcast_u8_512(tw3[0].k2);
    const __m512i t1_0 = bcast_u8_512(tw3[1].k0);
    const __m512i t1_1 = bcast_u8_512(tw3[1].k1);
    const __m512i t1_2 = bcast_u8_512(tw3[1].k2);
    const __m512i t2_0 = bcast_u8_512(tw3[2].k0);
    const __m512i t2_1 = bcast_u8_512(tw3[2].k1);
    const __m512i t2_2 = bcast_u8_512(tw3[2].k2);
    const __m512i vom = bcast_u8_512(omega);

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        PlanarVec64 a0 = load_planar_128B(p0 + pos);
        PlanarVec64 a1 = load_planar_128B(p1 + pos);
        PlanarVec64 a2 = load_planar_128B(p2 + pos);
        PlanarVec64 a3 = load_planar_128B(p3 + pos);

        // Inverse F_4-DFT -> (a0=u0, a1=u1, a2=u2, a3=u3)
        a1 = tower_xor_512(a0, a1);
        const PlanarVec64 s = tower_xor_512(a2, a3);
        a2.lo = xor3_512(a0.lo, a2.lo, gf256_mul_m512(s.lo, vom));
        a2.hi = xor3_512(a0.hi, a2.hi, gf256_mul_m512(s.hi, vom));
        a3 = tower_xor_512(a1, s);
        const __m512i s3 = _mm512_xor_si512(a3.lo, a3.hi);

        // Exact involution S(mu0)^(-1) = S(mu0)
        tower_mul_xor_512(a0, a1, t0_0, t0_1, t0_2);
        tower_mul_xor_512(a0, a2, t1_0, t1_1, t1_2);
        tower_mul_xor_presum_512(a1, a3, s3, t1_0, t1_1, t1_2);
        tower_mul_xor_presum_512(a0, a3, s3, t2_0, t2_1, t2_2);
        tower_mul_xor_presum_512(a2, a3, s3, t0_0, t0_1, t0_2);

        store_planar_128B(p0 + pos, a0);
        store_planar_128B(p1 + pos, a1);
        store_planar_128B(p2 + pos, a2);
        store_planar_128B(p3 + pos, a3);
    }
    if (pos + 64u <= bytes) {
        PlanarVec32 a0{loadu256(p0 + pos), loadu256(p0 + pos + 32u)};
        PlanarVec32 a1{loadu256(p1 + pos), loadu256(p1 + pos + 32u)};
        PlanarVec32 a2{loadu256(p2 + pos), loadu256(p2 + pos + 32u)};
        PlanarVec32 a3{loadu256(p3 + pos), loadu256(p3 + pos + 32u)};

        const __m256i yom = _mm512_castsi512_si256(vom);
        a1 = tower_xor_vec(a0, a1);
        const PlanarVec32 s = tower_xor_vec(a2, a3);
        a2.lo = xor3_256(a0.lo, a2.lo, gf256_mul_m256(s.lo, yom));
        a2.hi = xor3_256(a0.hi, a2.hi, gf256_mul_m256(s.hi, yom));
        a3 = tower_xor_vec(a1, s);
        const __m256i s3 = _mm256_xor_si256(a3.lo, a3.hi);

        tower_mul_xor_256(a0, a1, _mm512_castsi512_si256(t0_0),
                          _mm512_castsi512_si256(t0_1), _mm512_castsi512_si256(t0_2));
        tower_mul_xor_256(a0, a2, _mm512_castsi512_si256(t1_0),
                          _mm512_castsi512_si256(t1_1), _mm512_castsi512_si256(t1_2));
        tower_mul_xor_presum_256(a1, a3, s3, _mm512_castsi512_si256(t1_0),
                                 _mm512_castsi512_si256(t1_1), _mm512_castsi512_si256(t1_2));
        tower_mul_xor_presum_256(a0, a3, s3, _mm512_castsi512_si256(t2_0),
                                 _mm512_castsi512_si256(t2_1), _mm512_castsi512_si256(t2_2));
        tower_mul_xor_presum_256(a2, a3, s3, _mm512_castsi512_si256(t0_0),
                                 _mm512_castsi512_si256(t0_1), _mm512_castsi512_si256(t0_2));

        storeu256(p0 + pos, a0.lo); storeu256(p0 + pos + 32u, a0.hi);
        storeu256(p1 + pos, a1.lo); storeu256(p1 + pos + 32u, a1.hi);
        storeu256(p2 + pos, a2.lo); storeu256(p2 + pos + 32u, a2.hi);
        storeu256(p3 + pos, a3.lo); storeu256(p3 + pos + 32u, a3.hi);
    }
}

}  // namespace

void tower_r4_cantor_fwd_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                              const TowerTwiddle& tw02, const TowerTwiddle& tw01,
                              const TowerTwiddle& tw23, size_t bytes) noexcept {
    if (tw02.kind == TwiddleKind::Zero) {
        tower_r4_cantor_fwd_512_t<true, false>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    } else if (tw02.kind == TwiddleKind::Subfield || tw02.kind == TwiddleKind::One) {
        tower_r4_cantor_fwd_512_t<false, true>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    } else {
        tower_r4_cantor_fwd_512_t<false, false>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    }
}

void tower_r4_cantor_inv_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                              const TowerTwiddle& tw02, const TowerTwiddle& tw01,
                              const TowerTwiddle& tw23, size_t bytes) noexcept {
    if (tw02.kind == TwiddleKind::Zero) {
        tower_r4_cantor_inv_512_t<true, false>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    } else if (tw02.kind == TwiddleKind::Subfield || tw02.kind == TwiddleKind::One) {
        tower_r4_cantor_inv_512_t<false, true>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    } else {
        tower_r4_cantor_inv_512_t<false, false>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    }
}

void tower_r4_cantor_inv_xor_acc_gfni(uint8_t* acc_base, const uint8_t* tmp_base,
                                      size_t row_step, const TowerTwiddle& tw02,
                                      const TowerTwiddle& tw01, const TowerTwiddle& tw23,
                                      size_t bytes) noexcept {
    if (tw02.kind == TwiddleKind::Zero) {
        tower_r4_cantor_inv_xor_acc_512_t<true, false>(acc_base, tmp_base, row_step, tw02, tw01, tw23, bytes);
    } else if (tw02.kind == TwiddleKind::Subfield || tw02.kind == TwiddleKind::One) {
        tower_r4_cantor_inv_xor_acc_512_t<false, true>(acc_base, tmp_base, row_step, tw02, tw01, tw23, bytes);
    } else {
        tower_r4_cantor_inv_xor_acc_512_t<false, false>(acc_base, tmp_base, row_step, tw02, tw01, tw23, bytes);
    }
}

void tower_r4_decoupled_f4_fwd_prepared(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                        const DecoupledF4Prepared& prep, size_t bytes) noexcept {
    if (prep.is_zero) {
        sub_r4_f4_zero_fwd_512(p0, p1, p2, p3, prep.omega, bytes);
    } else if (prep.is_subfield) {
        sub_r4_f4_gen_fwd_512(p0, p1, p2, p3, tower_lo(prep.mu0), prep.omega, bytes);
    } else {
        tower_r4_f4_gen_fwd_512(p0, p1, p2, p3, prep.tw3, prep.omega, bytes);
    }
}

void tower_r4_decoupled_f4_inv_prepared(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                        const DecoupledF4Prepared& prep, size_t bytes) noexcept {
    if (prep.is_zero) {
        sub_r4_f4_zero_inv_512(p0, p1, p2, p3, prep.omega, bytes);
    } else if (prep.is_subfield) {
        sub_r4_f4_gen_inv_512(p0, p1, p2, p3, tower_lo(prep.mu0), prep.omega, bytes);
    } else {
        tower_r4_f4_gen_inv_512(p0, p1, p2, p3, prep.tw3, prep.omega, bytes);
    }
}

// ============================================================================
// Group 5C-2: General GF(2^16) Fused Radix-8 (3-Stage) Kernels (AVX-512 GFNI)
// Peak live ZMMs = 16 (rows a0..a7 lo/hi) + 3 (stage twiddle) + 3 (temps) = 22/32
// -> LITERAL 0 ZMM spills while cutting 512-row slab passes from 6 to 3!
// ============================================================================

namespace {

static CHEETAH_FORCE_INLINE const TowerTwiddle* pin_tw7_ptr(const TowerTwiddle* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm("" : "+r"(p));
#endif
    return p;
}

static CHEETAH_FORCE_INLINE void tower_r8_bfly_fwd_512(
    PlanarVec64& x, PlanarVec64& y, __m512i vk0, __m512i vk1, __m512i vk2) noexcept {
    tower_mul_xor_512(x, y, vk0, vk1, vk2);
    y = tower_xor_512(y, x);
}

static CHEETAH_FORCE_INLINE void tower_r8_bfly_inv_512(
    PlanarVec64& x, PlanarVec64& y, __m512i vk0, __m512i vk1, __m512i vk2) noexcept {
    y = tower_xor_512(y, x);
    tower_mul_xor_512(x, y, vk0, vk1, vk2);
}

static CHEETAH_FORCE_INLINE void tower_r8_bfly_fwd_256(
    PlanarVec32& x, PlanarVec32& y, __m256i vk0, __m256i vk1, __m256i vk2) noexcept {
    tower_mul_xor_256(x, y, vk0, vk1, vk2);
    y = tower_xor_vec(y, x);
}

static CHEETAH_FORCE_INLINE void tower_r8_bfly_inv_256(
    PlanarVec32& x, PlanarVec32& y, __m256i vk0, __m256i vk1, __m256i vk2) noexcept {
    y = tower_xor_vec(y, x);
    tower_mul_xor_256(x, y, vk0, vk1, vk2);
}

template <bool ZHi, bool SubHi>
static CHEETAH_FORCE_INLINE void tower_r8_fwd_core_512(
    PlanarVec64& a0, PlanarVec64& a1, PlanarVec64& a2, PlanarVec64& a3,
    PlanarVec64& a4, PlanarVec64& a5, PlanarVec64& a6, PlanarVec64& a7,
    const TowerTwiddle* tw7) noexcept {
    const TowerTwiddle* tp = pin_tw7_ptr(tw7);
    // Stage hi (tw7[0]): (a0,a4), (a1,a5), (a2,a6), (a3,a7)
    if constexpr (ZHi) {
        a4 = tower_xor_512(a4, a0);
        a5 = tower_xor_512(a5, a1);
        a6 = tower_xor_512(a6, a2);
        a7 = tower_xor_512(a7, a3);
    } else if constexpr (SubHi) {
        const __m512i k0 = bcast_u8_512(tp[0].k0);
        a0.lo = _mm512_xor_si512(a0.lo, gf256_mul_m512(a4.lo, k0));
        a0.hi = _mm512_xor_si512(a0.hi, gf256_mul_m512(a4.hi, k0));
        a4 = tower_xor_512(a4, a0);
        a1.lo = _mm512_xor_si512(a1.lo, gf256_mul_m512(a5.lo, k0));
        a1.hi = _mm512_xor_si512(a1.hi, gf256_mul_m512(a5.hi, k0));
        a5 = tower_xor_512(a5, a1);
        a2.lo = _mm512_xor_si512(a2.lo, gf256_mul_m512(a6.lo, k0));
        a2.hi = _mm512_xor_si512(a2.hi, gf256_mul_m512(a6.hi, k0));
        a6 = tower_xor_512(a6, a2);
        a3.lo = _mm512_xor_si512(a3.lo, gf256_mul_m512(a7.lo, k0));
        a3.hi = _mm512_xor_si512(a3.hi, gf256_mul_m512(a7.hi, k0));
        a7 = tower_xor_512(a7, a3);
    } else {
        const __m512i k0 = bcast_u8_512(tp[0].k0);
        const __m512i k1 = bcast_u8_512(tp[0].k1);
        const __m512i k2 = bcast_u8_512(tp[0].k2);
        tower_r8_bfly_fwd_512(a0, a4, k0, k1, k2);
        tower_r8_bfly_fwd_512(a1, a5, k0, k1, k2);
        tower_r8_bfly_fwd_512(a2, a6, k0, k1, k2);
        tower_r8_bfly_fwd_512(a3, a7, k0, k1, k2);
    }
    // Stage mid (tw7[1], tw7[2]): (a0,a2),(a1,a3) and (a4,a6),(a5,a7)
    tp = pin_tw7_ptr(tp);
    {
        const __m512i k0 = bcast_u8_512(tp[1].k0);
        const __m512i k1 = bcast_u8_512(tp[1].k1);
        const __m512i k2 = bcast_u8_512(tp[1].k2);
        tower_r8_bfly_fwd_512(a0, a2, k0, k1, k2);
        tower_r8_bfly_fwd_512(a1, a3, k0, k1, k2);
    }
    tp = pin_tw7_ptr(tp);
    {
        const __m512i k0 = bcast_u8_512(tp[2].k0);
        const __m512i k1 = bcast_u8_512(tp[2].k1);
        const __m512i k2 = bcast_u8_512(tp[2].k2);
        tower_r8_bfly_fwd_512(a4, a6, k0, k1, k2);
        tower_r8_bfly_fwd_512(a5, a7, k0, k1, k2);
    }
    // Stage lo (tw7[3..6]): (a0,a1), (a2,a3), (a4,a5), (a6,a7)
    tp = pin_tw7_ptr(tp);
    tower_r8_bfly_fwd_512(a0, a1, bcast_u8_512(tp[3].k0), bcast_u8_512(tp[3].k1), bcast_u8_512(tp[3].k2));
    tp = pin_tw7_ptr(tp);
    tower_r8_bfly_fwd_512(a2, a3, bcast_u8_512(tp[4].k0), bcast_u8_512(tp[4].k1), bcast_u8_512(tp[4].k2));
    tp = pin_tw7_ptr(tp);
    tower_r8_bfly_fwd_512(a4, a5, bcast_u8_512(tp[5].k0), bcast_u8_512(tp[5].k1), bcast_u8_512(tp[5].k2));
    tp = pin_tw7_ptr(tp);
    tower_r8_bfly_fwd_512(a6, a7, bcast_u8_512(tp[6].k0), bcast_u8_512(tp[6].k1), bcast_u8_512(tp[6].k2));
}

template <bool ZHi, bool SubHi>
static CHEETAH_FORCE_INLINE void tower_r8_inv_core_512(
    PlanarVec64& a0, PlanarVec64& a1, PlanarVec64& a2, PlanarVec64& a3,
    PlanarVec64& a4, PlanarVec64& a5, PlanarVec64& a6, PlanarVec64& a7,
    const TowerTwiddle* tw7) noexcept {
    const TowerTwiddle* tp = pin_tw7_ptr(tw7);
    // Stage lo inverse (tw7[3..6])
    tower_r8_bfly_inv_512(a0, a1, bcast_u8_512(tp[3].k0), bcast_u8_512(tp[3].k1), bcast_u8_512(tp[3].k2));
    tp = pin_tw7_ptr(tp);
    tower_r8_bfly_inv_512(a2, a3, bcast_u8_512(tp[4].k0), bcast_u8_512(tp[4].k1), bcast_u8_512(tp[4].k2));
    tp = pin_tw7_ptr(tp);
    tower_r8_bfly_inv_512(a4, a5, bcast_u8_512(tp[5].k0), bcast_u8_512(tp[5].k1), bcast_u8_512(tp[5].k2));
    tp = pin_tw7_ptr(tp);
    tower_r8_bfly_inv_512(a6, a7, bcast_u8_512(tp[6].k0), bcast_u8_512(tp[6].k1), bcast_u8_512(tp[6].k2));
    // Stage mid inverse (tw7[1], tw7[2])
    tp = pin_tw7_ptr(tp);
    {
        const __m512i k0 = bcast_u8_512(tp[1].k0);
        const __m512i k1 = bcast_u8_512(tp[1].k1);
        const __m512i k2 = bcast_u8_512(tp[1].k2);
        tower_r8_bfly_inv_512(a0, a2, k0, k1, k2);
        tower_r8_bfly_inv_512(a1, a3, k0, k1, k2);
    }
    tp = pin_tw7_ptr(tp);
    {
        const __m512i k0 = bcast_u8_512(tp[2].k0);
        const __m512i k1 = bcast_u8_512(tp[2].k1);
        const __m512i k2 = bcast_u8_512(tp[2].k2);
        tower_r8_bfly_inv_512(a4, a6, k0, k1, k2);
        tower_r8_bfly_inv_512(a5, a7, k0, k1, k2);
    }
    // Stage hi inverse (tw7[0])
    tp = pin_tw7_ptr(tp);
    a4 = tower_xor_512(a4, a0);
    a5 = tower_xor_512(a5, a1);
    a6 = tower_xor_512(a6, a2);
    a7 = tower_xor_512(a7, a3);
    if constexpr (ZHi) {
        // Done
    } else if constexpr (SubHi) {
        const __m512i k0 = bcast_u8_512(tp[0].k0);
        a0.lo = _mm512_xor_si512(a0.lo, gf256_mul_m512(a4.lo, k0));
        a0.hi = _mm512_xor_si512(a0.hi, gf256_mul_m512(a4.hi, k0));
        a1.lo = _mm512_xor_si512(a1.lo, gf256_mul_m512(a5.lo, k0));
        a1.hi = _mm512_xor_si512(a1.hi, gf256_mul_m512(a5.hi, k0));
        a2.lo = _mm512_xor_si512(a2.lo, gf256_mul_m512(a6.lo, k0));
        a2.hi = _mm512_xor_si512(a2.hi, gf256_mul_m512(a6.hi, k0));
        a3.lo = _mm512_xor_si512(a3.lo, gf256_mul_m512(a7.lo, k0));
        a3.hi = _mm512_xor_si512(a3.hi, gf256_mul_m512(a7.hi, k0));
    } else {
        const __m512i k0 = bcast_u8_512(tp[0].k0);
        const __m512i k1 = bcast_u8_512(tp[0].k1);
        const __m512i k2 = bcast_u8_512(tp[0].k2);
        tower_mul_xor_512(a0, a4, k0, k1, k2);
        tower_mul_xor_512(a1, a5, k0, k1, k2);
        tower_mul_xor_512(a2, a6, k0, k1, k2);
        tower_mul_xor_512(a3, a7, k0, k1, k2);
    }
}

template <bool ZHi, bool SubHi>
static CHEETAH_FORCE_INLINE void tower_r8_fwd_core_256(
    PlanarVec32& a0, PlanarVec32& a1, PlanarVec32& a2, PlanarVec32& a3,
    PlanarVec32& a4, PlanarVec32& a5, PlanarVec32& a6, PlanarVec32& a7,
    const TowerTwiddle* tw7) noexcept {
    auto bc256 = [](uint8_t c) noexcept { return gf256_mulmat_256(c); };
    const TowerTwiddle* tp = pin_tw7_ptr(tw7);
    if constexpr (ZHi) {
        a4 = tower_xor_vec(a4, a0);
        a5 = tower_xor_vec(a5, a1);
        a6 = tower_xor_vec(a6, a2);
        a7 = tower_xor_vec(a7, a3);
    } else if constexpr (SubHi) {
        const __m256i k0 = bc256(tp[0].k0);
        a0.lo = _mm256_xor_si256(a0.lo, gf256_mul_m256(a4.lo, k0));
        a0.hi = _mm256_xor_si256(a0.hi, gf256_mul_m256(a4.hi, k0));
        a4 = tower_xor_vec(a4, a0);
        a1.lo = _mm256_xor_si256(a1.lo, gf256_mul_m256(a5.lo, k0));
        a1.hi = _mm256_xor_si256(a1.hi, gf256_mul_m256(a5.hi, k0));
        a5 = tower_xor_vec(a5, a1);
        a2.lo = _mm256_xor_si256(a2.lo, gf256_mul_m256(a6.lo, k0));
        a2.hi = _mm256_xor_si256(a2.hi, gf256_mul_m256(a6.hi, k0));
        a6 = tower_xor_vec(a6, a2);
        a3.lo = _mm256_xor_si256(a3.lo, gf256_mul_m256(a7.lo, k0));
        a3.hi = _mm256_xor_si256(a3.hi, gf256_mul_m256(a7.hi, k0));
        a7 = tower_xor_vec(a7, a3);
    } else {
        const __m256i k0 = bc256(tp[0].k0), k1 = bc256(tp[0].k1), k2 = bc256(tp[0].k2);
        tower_r8_bfly_fwd_256(a0, a4, k0, k1, k2);
        tower_r8_bfly_fwd_256(a1, a5, k0, k1, k2);
        tower_r8_bfly_fwd_256(a2, a6, k0, k1, k2);
        tower_r8_bfly_fwd_256(a3, a7, k0, k1, k2);
    }
    tp = pin_tw7_ptr(tp);
    {
        const __m256i k0 = bc256(tp[1].k0), k1 = bc256(tp[1].k1), k2 = bc256(tp[1].k2);
        tower_r8_bfly_fwd_256(a0, a2, k0, k1, k2);
        tower_r8_bfly_fwd_256(a1, a3, k0, k1, k2);
    }
    tp = pin_tw7_ptr(tp);
    {
        const __m256i k0 = bc256(tp[2].k0), k1 = bc256(tp[2].k1), k2 = bc256(tp[2].k2);
        tower_r8_bfly_fwd_256(a4, a6, k0, k1, k2);
        tower_r8_bfly_fwd_256(a5, a7, k0, k1, k2);
    }
    tp = pin_tw7_ptr(tp);
    tower_r8_bfly_fwd_256(a0, a1, bc256(tp[3].k0), bc256(tp[3].k1), bc256(tp[3].k2));
    tp = pin_tw7_ptr(tp);
    tower_r8_bfly_fwd_256(a2, a3, bc256(tp[4].k0), bc256(tp[4].k1), bc256(tp[4].k2));
    tp = pin_tw7_ptr(tp);
    tower_r8_bfly_fwd_256(a4, a5, bc256(tp[5].k0), bc256(tp[5].k1), bc256(tp[5].k2));
    tp = pin_tw7_ptr(tp);
    tower_r8_bfly_fwd_256(a6, a7, bc256(tp[6].k0), bc256(tp[6].k1), bc256(tp[6].k2));
}

template <bool ZHi, bool SubHi>
static CHEETAH_FORCE_INLINE void tower_r8_inv_core_256(
    PlanarVec32& a0, PlanarVec32& a1, PlanarVec32& a2, PlanarVec32& a3,
    PlanarVec32& a4, PlanarVec32& a5, PlanarVec32& a6, PlanarVec32& a7,
    const TowerTwiddle* tw7) noexcept {
    auto bc256 = [](uint8_t c) noexcept { return gf256_mulmat_256(c); };
    const TowerTwiddle* tp = pin_tw7_ptr(tw7);
    tower_r8_bfly_inv_256(a0, a1, bc256(tp[3].k0), bc256(tp[3].k1), bc256(tp[3].k2));
    tp = pin_tw7_ptr(tp);
    tower_r8_bfly_inv_256(a2, a3, bc256(tp[4].k0), bc256(tp[4].k1), bc256(tp[4].k2));
    tp = pin_tw7_ptr(tp);
    tower_r8_bfly_inv_256(a4, a5, bc256(tp[5].k0), bc256(tp[5].k1), bc256(tp[5].k2));
    tp = pin_tw7_ptr(tp);
    tower_r8_bfly_inv_256(a6, a7, bc256(tp[6].k0), bc256(tp[6].k1), bc256(tp[6].k2));
    tp = pin_tw7_ptr(tp);
    {
        const __m256i k0 = bc256(tp[1].k0), k1 = bc256(tp[1].k1), k2 = bc256(tp[1].k2);
        tower_r8_bfly_inv_256(a0, a2, k0, k1, k2);
        tower_r8_bfly_inv_256(a1, a3, k0, k1, k2);
    }
    tp = pin_tw7_ptr(tp);
    {
        const __m256i k0 = bc256(tp[2].k0), k1 = bc256(tp[2].k1), k2 = bc256(tp[2].k2);
        tower_r8_bfly_inv_256(a4, a6, k0, k1, k2);
        tower_r8_bfly_inv_256(a5, a7, k0, k1, k2);
    }
    tp = pin_tw7_ptr(tp);
    a4 = tower_xor_vec(a4, a0);
    a5 = tower_xor_vec(a5, a1);
    a6 = tower_xor_vec(a6, a2);
    a7 = tower_xor_vec(a7, a3);
    if constexpr (ZHi) {
        // Done
    } else if constexpr (SubHi) {
        const __m256i k0 = bc256(tp[0].k0);
        a0.lo = _mm256_xor_si256(a0.lo, gf256_mul_m256(a4.lo, k0));
        a0.hi = _mm256_xor_si256(a0.hi, gf256_mul_m256(a4.hi, k0));
        a1.lo = _mm256_xor_si256(a1.lo, gf256_mul_m256(a5.lo, k0));
        a1.hi = _mm256_xor_si256(a1.hi, gf256_mul_m256(a5.hi, k0));
        a2.lo = _mm256_xor_si256(a2.lo, gf256_mul_m256(a6.lo, k0));
        a2.hi = _mm256_xor_si256(a2.hi, gf256_mul_m256(a6.hi, k0));
        a3.lo = _mm256_xor_si256(a3.lo, gf256_mul_m256(a7.lo, k0));
        a3.hi = _mm256_xor_si256(a3.hi, gf256_mul_m256(a7.hi, k0));
    } else {
        const __m256i k0 = bc256(tp[0].k0), k1 = bc256(tp[0].k1), k2 = bc256(tp[0].k2);
        tower_mul_xor_256(a0, a4, k0, k1, k2);
        tower_mul_xor_256(a1, a5, k0, k1, k2);
        tower_mul_xor_256(a2, a6, k0, k1, k2);
        tower_mul_xor_256(a3, a7, k0, k1, k2);
    }
}

template <bool ZHi, bool SubHi>
static CHEETAH_NOINLINE void tower_r8_fwd_512_t(uint8_t* __restrict base,
                                                size_t row_step,
                                                const TowerTwiddle* __restrict tw7,
                                                size_t bytes) noexcept {
    uint8_t* p0 = base;
    uint8_t* p1 = p0 + row_step;
    uint8_t* p2 = p1 + row_step;
    uint8_t* p3 = p2 + row_step;
    uint8_t* p4 = p3 + row_step;
    uint8_t* p5 = p4 + row_step;
    uint8_t* p6 = p5 + row_step;
    uint8_t* p7 = p6 + row_step;

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        PlanarVec64 a0 = load_planar_128B(p0 + pos);
        PlanarVec64 a1 = load_planar_128B(p1 + pos);
        PlanarVec64 a2 = load_planar_128B(p2 + pos);
        PlanarVec64 a3 = load_planar_128B(p3 + pos);
        PlanarVec64 a4 = load_planar_128B(p4 + pos);
        PlanarVec64 a5 = load_planar_128B(p5 + pos);
        PlanarVec64 a6 = load_planar_128B(p6 + pos);
        PlanarVec64 a7 = load_planar_128B(p7 + pos);
        tower_r8_fwd_core_512<ZHi, SubHi>(a0, a1, a2, a3, a4, a5, a6, a7, tw7);
        store_planar_128B(p0 + pos, a0);
        store_planar_128B(p1 + pos, a1);
        store_planar_128B(p2 + pos, a2);
        store_planar_128B(p3 + pos, a3);
        store_planar_128B(p4 + pos, a4);
        store_planar_128B(p5 + pos, a5);
        store_planar_128B(p6 + pos, a6);
        store_planar_128B(p7 + pos, a7);
    }
    if (pos + 64u <= bytes) {
        PlanarVec32 a0{loadu256(p0 + pos), loadu256(p0 + pos + 32u)};
        PlanarVec32 a1{loadu256(p1 + pos), loadu256(p1 + pos + 32u)};
        PlanarVec32 a2{loadu256(p2 + pos), loadu256(p2 + pos + 32u)};
        PlanarVec32 a3{loadu256(p3 + pos), loadu256(p3 + pos + 32u)};
        PlanarVec32 a4{loadu256(p4 + pos), loadu256(p4 + pos + 32u)};
        PlanarVec32 a5{loadu256(p5 + pos), loadu256(p5 + pos + 32u)};
        PlanarVec32 a6{loadu256(p6 + pos), loadu256(p6 + pos + 32u)};
        PlanarVec32 a7{loadu256(p7 + pos), loadu256(p7 + pos + 32u)};
        tower_r8_fwd_core_256<ZHi, SubHi>(a0, a1, a2, a3, a4, a5, a6, a7, tw7);
        storeu256(p0 + pos, a0.lo); storeu256(p0 + pos + 32u, a0.hi);
        storeu256(p1 + pos, a1.lo); storeu256(p1 + pos + 32u, a1.hi);
        storeu256(p2 + pos, a2.lo); storeu256(p2 + pos + 32u, a2.hi);
        storeu256(p3 + pos, a3.lo); storeu256(p3 + pos + 32u, a3.hi);
        storeu256(p4 + pos, a4.lo); storeu256(p4 + pos + 32u, a4.hi);
        storeu256(p5 + pos, a5.lo); storeu256(p5 + pos + 32u, a5.hi);
        storeu256(p6 + pos, a6.lo); storeu256(p6 + pos + 32u, a6.hi);
        storeu256(p7 + pos, a7.lo); storeu256(p7 + pos + 32u, a7.hi);
    }
}

template <bool ZHi, bool SubHi>
static CHEETAH_NOINLINE void tower_r8_inv_512_t(uint8_t* __restrict base,
                                                size_t row_step,
                                                const TowerTwiddle* __restrict tw7,
                                                size_t bytes) noexcept {
    uint8_t* p0 = base;
    uint8_t* p1 = p0 + row_step;
    uint8_t* p2 = p1 + row_step;
    uint8_t* p3 = p2 + row_step;
    uint8_t* p4 = p3 + row_step;
    uint8_t* p5 = p4 + row_step;
    uint8_t* p6 = p5 + row_step;
    uint8_t* p7 = p6 + row_step;

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        PlanarVec64 a0 = load_planar_128B(p0 + pos);
        PlanarVec64 a1 = load_planar_128B(p1 + pos);
        PlanarVec64 a2 = load_planar_128B(p2 + pos);
        PlanarVec64 a3 = load_planar_128B(p3 + pos);
        PlanarVec64 a4 = load_planar_128B(p4 + pos);
        PlanarVec64 a5 = load_planar_128B(p5 + pos);
        PlanarVec64 a6 = load_planar_128B(p6 + pos);
        PlanarVec64 a7 = load_planar_128B(p7 + pos);
        tower_r8_inv_core_512<ZHi, SubHi>(a0, a1, a2, a3, a4, a5, a6, a7, tw7);
        store_planar_128B(p0 + pos, a0);
        store_planar_128B(p1 + pos, a1);
        store_planar_128B(p2 + pos, a2);
        store_planar_128B(p3 + pos, a3);
        store_planar_128B(p4 + pos, a4);
        store_planar_128B(p5 + pos, a5);
        store_planar_128B(p6 + pos, a6);
        store_planar_128B(p7 + pos, a7);
    }
    if (pos + 64u <= bytes) {
        PlanarVec32 a0{loadu256(p0 + pos), loadu256(p0 + pos + 32u)};
        PlanarVec32 a1{loadu256(p1 + pos), loadu256(p1 + pos + 32u)};
        PlanarVec32 a2{loadu256(p2 + pos), loadu256(p2 + pos + 32u)};
        PlanarVec32 a3{loadu256(p3 + pos), loadu256(p3 + pos + 32u)};
        PlanarVec32 a4{loadu256(p4 + pos), loadu256(p4 + pos + 32u)};
        PlanarVec32 a5{loadu256(p5 + pos), loadu256(p5 + pos + 32u)};
        PlanarVec32 a6{loadu256(p6 + pos), loadu256(p6 + pos + 32u)};
        PlanarVec32 a7{loadu256(p7 + pos), loadu256(p7 + pos + 32u)};
        tower_r8_inv_core_256<ZHi, SubHi>(a0, a1, a2, a3, a4, a5, a6, a7, tw7);
        storeu256(p0 + pos, a0.lo); storeu256(p0 + pos + 32u, a0.hi);
        storeu256(p1 + pos, a1.lo); storeu256(p1 + pos + 32u, a1.hi);
        storeu256(p2 + pos, a2.lo); storeu256(p2 + pos + 32u, a2.hi);
        storeu256(p3 + pos, a3.lo); storeu256(p3 + pos + 32u, a3.hi);
        storeu256(p4 + pos, a4.lo); storeu256(p4 + pos + 32u, a4.hi);
        storeu256(p5 + pos, a5.lo); storeu256(p5 + pos + 32u, a5.hi);
        storeu256(p6 + pos, a6.lo); storeu256(p6 + pos + 32u, a6.hi);
        storeu256(p7 + pos, a7.lo); storeu256(p7 + pos + 32u, a7.hi);
    }
}

template <bool ZHi, bool SubHi>
static CHEETAH_NOINLINE void tower_r8_fwd_oop_512_t(uint8_t* __restrict dst_base,
                                                    const uint8_t* __restrict src_base,
                                                    size_t row_step,
                                                    const TowerTwiddle* __restrict tw7,
                                                    size_t bytes) noexcept {
    const uint8_t* s0 = src_base;
    const uint8_t* s1 = s0 + row_step;
    const uint8_t* s2 = s1 + row_step;
    const uint8_t* s3 = s2 + row_step;
    const uint8_t* s4 = s3 + row_step;
    const uint8_t* s5 = s4 + row_step;
    const uint8_t* s6 = s5 + row_step;
    const uint8_t* s7 = s6 + row_step;
    uint8_t* d0 = dst_base;
    uint8_t* d1 = d0 + row_step;
    uint8_t* d2 = d1 + row_step;
    uint8_t* d3 = d2 + row_step;
    uint8_t* d4 = d3 + row_step;
    uint8_t* d5 = d4 + row_step;
    uint8_t* d6 = d5 + row_step;
    uint8_t* d7 = d6 + row_step;

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        PlanarVec64 a0 = load_planar_128B(s0 + pos);
        PlanarVec64 a1 = load_planar_128B(s1 + pos);
        PlanarVec64 a2 = load_planar_128B(s2 + pos);
        PlanarVec64 a3 = load_planar_128B(s3 + pos);
        PlanarVec64 a4 = load_planar_128B(s4 + pos);
        PlanarVec64 a5 = load_planar_128B(s5 + pos);
        PlanarVec64 a6 = load_planar_128B(s6 + pos);
        PlanarVec64 a7 = load_planar_128B(s7 + pos);
        tower_r8_fwd_core_512<ZHi, SubHi>(a0, a1, a2, a3, a4, a5, a6, a7, tw7);
        store_planar_128B(d0 + pos, a0);
        store_planar_128B(d1 + pos, a1);
        store_planar_128B(d2 + pos, a2);
        store_planar_128B(d3 + pos, a3);
        store_planar_128B(d4 + pos, a4);
        store_planar_128B(d5 + pos, a5);
        store_planar_128B(d6 + pos, a6);
        store_planar_128B(d7 + pos, a7);
    }
    if (pos + 64u <= bytes) {
        PlanarVec32 a0{loadu256(s0 + pos), loadu256(s0 + pos + 32u)};
        PlanarVec32 a1{loadu256(s1 + pos), loadu256(s1 + pos + 32u)};
        PlanarVec32 a2{loadu256(s2 + pos), loadu256(s2 + pos + 32u)};
        PlanarVec32 a3{loadu256(s3 + pos), loadu256(s3 + pos + 32u)};
        PlanarVec32 a4{loadu256(s4 + pos), loadu256(s4 + pos + 32u)};
        PlanarVec32 a5{loadu256(s5 + pos), loadu256(s5 + pos + 32u)};
        PlanarVec32 a6{loadu256(s6 + pos), loadu256(s6 + pos + 32u)};
        PlanarVec32 a7{loadu256(s7 + pos), loadu256(s7 + pos + 32u)};
        tower_r8_fwd_core_256<ZHi, SubHi>(a0, a1, a2, a3, a4, a5, a6, a7, tw7);
        storeu256(d0 + pos, a0.lo); storeu256(d0 + pos + 32u, a0.hi);
        storeu256(d1 + pos, a1.lo); storeu256(d1 + pos + 32u, a1.hi);
        storeu256(d2 + pos, a2.lo); storeu256(d2 + pos + 32u, a2.hi);
        storeu256(d3 + pos, a3.lo); storeu256(d3 + pos + 32u, a3.hi);
        storeu256(d4 + pos, a4.lo); storeu256(d4 + pos + 32u, a4.hi);
        storeu256(d5 + pos, a5.lo); storeu256(d5 + pos + 32u, a5.hi);
        storeu256(d6 + pos, a6.lo); storeu256(d6 + pos + 32u, a6.hi);
        storeu256(d7 + pos, a7.lo); storeu256(d7 + pos + 32u, a7.hi);
    }
}

template <bool ZHi, bool SubHi>
static CHEETAH_NOINLINE void tower_r8_inv_xor_acc_512_t(uint8_t* __restrict acc_base,
                                                        const uint8_t* __restrict tmp_base,
                                                        size_t row_step,
                                                        const TowerTwiddle* __restrict tw7,
                                                        size_t bytes) noexcept {
    const uint8_t* s0 = tmp_base;
    const uint8_t* s1 = s0 + row_step;
    const uint8_t* s2 = s1 + row_step;
    const uint8_t* s3 = s2 + row_step;
    const uint8_t* s4 = s3 + row_step;
    const uint8_t* s5 = s4 + row_step;
    const uint8_t* s6 = s5 + row_step;
    const uint8_t* s7 = s6 + row_step;
    uint8_t* d0 = acc_base;
    uint8_t* d1 = d0 + row_step;
    uint8_t* d2 = d1 + row_step;
    uint8_t* d3 = d2 + row_step;
    uint8_t* d4 = d3 + row_step;
    uint8_t* d5 = d4 + row_step;
    uint8_t* d6 = d5 + row_step;
    uint8_t* d7 = d6 + row_step;

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        PlanarVec64 a0 = load_planar_128B(s0 + pos);
        PlanarVec64 a1 = load_planar_128B(s1 + pos);
        PlanarVec64 a2 = load_planar_128B(s2 + pos);
        PlanarVec64 a3 = load_planar_128B(s3 + pos);
        PlanarVec64 a4 = load_planar_128B(s4 + pos);
        PlanarVec64 a5 = load_planar_128B(s5 + pos);
        PlanarVec64 a6 = load_planar_128B(s6 + pos);
        PlanarVec64 a7 = load_planar_128B(s7 + pos);
        tower_r8_inv_core_512<ZHi, SubHi>(a0, a1, a2, a3, a4, a5, a6, a7, tw7);
        xor_store_planar_128B(d0 + pos, a0);
        xor_store_planar_128B(d1 + pos, a1);
        xor_store_planar_128B(d2 + pos, a2);
        xor_store_planar_128B(d3 + pos, a3);
        xor_store_planar_128B(d4 + pos, a4);
        xor_store_planar_128B(d5 + pos, a5);
        xor_store_planar_128B(d6 + pos, a6);
        xor_store_planar_128B(d7 + pos, a7);
    }
    if (pos + 64u <= bytes) {
        PlanarVec32 a0{loadu256(s0 + pos), loadu256(s0 + pos + 32u)};
        PlanarVec32 a1{loadu256(s1 + pos), loadu256(s1 + pos + 32u)};
        PlanarVec32 a2{loadu256(s2 + pos), loadu256(s2 + pos + 32u)};
        PlanarVec32 a3{loadu256(s3 + pos), loadu256(s3 + pos + 32u)};
        PlanarVec32 a4{loadu256(s4 + pos), loadu256(s4 + pos + 32u)};
        PlanarVec32 a5{loadu256(s5 + pos), loadu256(s5 + pos + 32u)};
        PlanarVec32 a6{loadu256(s6 + pos), loadu256(s6 + pos + 32u)};
        PlanarVec32 a7{loadu256(s7 + pos), loadu256(s7 + pos + 32u)};
        tower_r8_inv_core_256<ZHi, SubHi>(a0, a1, a2, a3, a4, a5, a6, a7, tw7);
        auto xst64 = [](uint8_t* dp, PlanarVec32 v) noexcept {
            storeu256(dp, _mm256_xor_si256(loadu256(dp), v.lo));
            storeu256(dp + 32u, _mm256_xor_si256(loadu256(dp + 32u), v.hi));
        };
        xst64(d0 + pos, a0); xst64(d1 + pos, a1); xst64(d2 + pos, a2); xst64(d3 + pos, a3);
        xst64(d4 + pos, a4); xst64(d5 + pos, a5); xst64(d6 + pos, a6); xst64(d7 + pos, a7);
    }
}

template <bool AllPresent>
static CHEETAH_NOINLINE void tower_r8_inv_from_ptrs_512_t(uint8_t* __restrict dst_base,
                                                          size_t dst_stride,
                                                          const uint8_t* const* __restrict src8,
                                                          uint8_t present_mask,
                                                          const TowerTwiddle* __restrict tw7,
                                                          size_t bytes) noexcept {
    size_t pos = 0u;
    if constexpr (AllPresent) {
        const uint8_t* s0 = src8[0]; const uint8_t* s1 = src8[1];
        const uint8_t* s2 = src8[2]; const uint8_t* s3 = src8[3];
        const uint8_t* s4 = src8[4]; const uint8_t* s5 = src8[5];
        const uint8_t* s6 = src8[6]; const uint8_t* s7 = src8[7];
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; pos + 128u <= bytes; pos += 128u) {
            PlanarVec64 a0 = load_planar_128B(s0 + pos);
            PlanarVec64 a1 = load_planar_128B(s1 + pos);
            PlanarVec64 a2 = load_planar_128B(s2 + pos);
            PlanarVec64 a3 = load_planar_128B(s3 + pos);
            PlanarVec64 a4 = load_planar_128B(s4 + pos);
            PlanarVec64 a5 = load_planar_128B(s5 + pos);
            PlanarVec64 a6 = load_planar_128B(s6 + pos);
            PlanarVec64 a7 = load_planar_128B(s7 + pos);
            tower_r8_inv_core_512<false, false>(a0, a1, a2, a3, a4, a5, a6, a7, tw7);
            uint8_t* dp = dst_base + pos;
            store_planar_128B(dp, a0); dp += dst_stride;
            store_planar_128B(dp, a1); dp += dst_stride;
            store_planar_128B(dp, a2); dp += dst_stride;
            store_planar_128B(dp, a3); dp += dst_stride;
            store_planar_128B(dp, a4); dp += dst_stride;
            store_planar_128B(dp, a5); dp += dst_stride;
            store_planar_128B(dp, a6); dp += dst_stride;
            store_planar_128B(dp, a7);
        }
    }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (; pos + 64u <= bytes; pos += 64u) {
        const uint8_t* s0 = src8[0]; const uint8_t* s1 = src8[1];
        const uint8_t* s2 = src8[2]; const uint8_t* s3 = src8[3];
        const uint8_t* s4 = src8[4]; const uint8_t* s5 = src8[5];
        const uint8_t* s6 = src8[6]; const uint8_t* s7 = src8[7];
        uint8_t* d0 = dst_base;
        uint8_t* d1 = d0 + dst_stride;
        uint8_t* d2 = d1 + dst_stride;
        uint8_t* d3 = d2 + dst_stride;
        uint8_t* d4 = d3 + dst_stride;
        uint8_t* d5 = d4 + dst_stride;
        uint8_t* d6 = d5 + dst_stride;
        uint8_t* d7 = d6 + dst_stride;
        const __m256i z256 = _mm256_setzero_si256();
        auto ld64 = [&](const uint8_t* sp, uint8_t bit) noexcept -> PlanarVec32 {
            if (AllPresent || (present_mask & bit)) {
                return PlanarVec32{loadu256(sp + pos), loadu256(sp + pos + 32u)};
            }
            return PlanarVec32{z256, z256};
        };
        PlanarVec32 a0 = ld64(s0, 0x01u); PlanarVec32 a1 = ld64(s1, 0x02u);
        PlanarVec32 a2 = ld64(s2, 0x04u); PlanarVec32 a3 = ld64(s3, 0x08u);
        PlanarVec32 a4 = ld64(s4, 0x10u); PlanarVec32 a5 = ld64(s5, 0x20u);
        PlanarVec32 a6 = ld64(s6, 0x40u); PlanarVec32 a7 = ld64(s7, 0x80u);
        tower_r8_inv_core_256<false, false>(a0, a1, a2, a3, a4, a5, a6, a7, tw7);
        storeu256(d0 + pos, a0.lo); storeu256(d0 + pos + 32u, a0.hi);
        storeu256(d1 + pos, a1.lo); storeu256(d1 + pos + 32u, a1.hi);
        storeu256(d2 + pos, a2.lo); storeu256(d2 + pos + 32u, a2.hi);
        storeu256(d3 + pos, a3.lo); storeu256(d3 + pos + 32u, a3.hi);
        storeu256(d4 + pos, a4.lo); storeu256(d4 + pos + 32u, a4.hi);
        storeu256(d5 + pos, a5.lo); storeu256(d5 + pos + 32u, a5.hi);
        storeu256(d6 + pos, a6.lo); storeu256(d6 + pos + 32u, a6.hi);
        storeu256(d7 + pos, a7.lo); storeu256(d7 + pos + 32u, a7.hi);
    }
}

template <bool AllWrite, bool UseNt>
static CHEETAH_NOINLINE void tower_r8_fwd_to_ptrs_512_t(const uint8_t* __restrict src_base,
                                                        size_t src_stride,
                                                        uint8_t* const* __restrict dst8,
                                                        uint8_t write_mask,
                                                        const TowerTwiddle* __restrict tw7,
                                                        size_t bytes) noexcept {
    const uint8_t* s0 = src_base;
    const uint8_t* s1 = s0 + src_stride;
    const uint8_t* s2 = s1 + src_stride;
    const uint8_t* s3 = s2 + src_stride;
    const uint8_t* s4 = s3 + src_stride;
    const uint8_t* s5 = s4 + src_stride;
    const uint8_t* s6 = s5 + src_stride;
    const uint8_t* s7 = s6 + src_stride;
    uint8_t* d0 = dst8[0]; uint8_t* d1 = dst8[1];
    uint8_t* d2 = dst8[2]; uint8_t* d3 = dst8[3];
    uint8_t* d4 = dst8[4]; uint8_t* d5 = dst8[5];
    uint8_t* d6 = dst8[6]; uint8_t* d7 = dst8[7];

    auto st128 = [](uint8_t* dp, PlanarVec64 v) noexcept {
        if constexpr (UseNt) {
            stream_planar_128B(dp, v);
        } else {
            store_planar_128B(dp, v);
        }
    };
    auto st64 = [](uint8_t* dp, PlanarVec32 v) noexcept {
        if constexpr (UseNt) {
            stream256(dp, v.lo);
            stream256(dp + 32u, v.hi);
        } else {
            storeu256(dp, v.lo);
            storeu256(dp + 32u, v.hi);
        }
    };

    size_t pos = 0u;
    if constexpr (AllWrite) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; pos + 128u <= bytes; pos += 128u) {
            PlanarVec64 a0 = load_planar_128B(s0 + pos);
            PlanarVec64 a1 = load_planar_128B(s1 + pos);
            PlanarVec64 a2 = load_planar_128B(s2 + pos);
            PlanarVec64 a3 = load_planar_128B(s3 + pos);
            PlanarVec64 a4 = load_planar_128B(s4 + pos);
            PlanarVec64 a5 = load_planar_128B(s5 + pos);
            PlanarVec64 a6 = load_planar_128B(s6 + pos);
            PlanarVec64 a7 = load_planar_128B(s7 + pos);
            tower_r8_fwd_core_512<false, false>(a0, a1, a2, a3, a4, a5, a6, a7, tw7);
            st128(d0 + pos, a0);
            st128(d1 + pos, a1);
            st128(d2 + pos, a2);
            st128(d3 + pos, a3);
            st128(d4 + pos, a4);
            st128(d5 + pos, a5);
            st128(d6 + pos, a6);
            st128(d7 + pos, a7);
        }
    }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (; pos + 64u <= bytes; pos += 64u) {
        PlanarVec32 a0{loadu256(s0 + pos), loadu256(s0 + pos + 32u)};
        PlanarVec32 a1{loadu256(s1 + pos), loadu256(s1 + pos + 32u)};
        PlanarVec32 a2{loadu256(s2 + pos), loadu256(s2 + pos + 32u)};
        PlanarVec32 a3{loadu256(s3 + pos), loadu256(s3 + pos + 32u)};
        PlanarVec32 a4{loadu256(s4 + pos), loadu256(s4 + pos + 32u)};
        PlanarVec32 a5{loadu256(s5 + pos), loadu256(s5 + pos + 32u)};
        PlanarVec32 a6{loadu256(s6 + pos), loadu256(s6 + pos + 32u)};
        PlanarVec32 a7{loadu256(s7 + pos), loadu256(s7 + pos + 32u)};
        tower_r8_fwd_core_256<false, false>(a0, a1, a2, a3, a4, a5, a6, a7, tw7);
        if (AllWrite || (write_mask & 0x01u)) st64(d0 + pos, a0);
        if (AllWrite || (write_mask & 0x02u)) st64(d1 + pos, a1);
        if (AllWrite || (write_mask & 0x04u)) st64(d2 + pos, a2);
        if (AllWrite || (write_mask & 0x08u)) st64(d3 + pos, a3);
        if (AllWrite || (write_mask & 0x10u)) st64(d4 + pos, a4);
        if (AllWrite || (write_mask & 0x20u)) st64(d5 + pos, a5);
        if (AllWrite || (write_mask & 0x40u)) st64(d6 + pos, a6);
        if (AllWrite || (write_mask & 0x80u)) st64(d7 + pos, a7);
    }
}

}  // namespace

void tower_r8_fwd_gfni(uint8_t* base, size_t row_step, const TowerTwiddle* tw7, size_t bytes) noexcept {
    if (tw7[0].kind == TwiddleKind::Zero) {
        tower_r8_fwd_512_t<true, false>(base, row_step, tw7, bytes);
    } else if (tw7[0].kind == TwiddleKind::Subfield || tw7[0].kind == TwiddleKind::One) {
        tower_r8_fwd_512_t<false, true>(base, row_step, tw7, bytes);
    } else {
        tower_r8_fwd_512_t<false, false>(base, row_step, tw7, bytes);
    }
}

void tower_r8_inv_gfni(uint8_t* base, size_t row_step, const TowerTwiddle* tw7, size_t bytes) noexcept {
    if (tw7[0].kind == TwiddleKind::Zero) {
        tower_r8_inv_512_t<true, false>(base, row_step, tw7, bytes);
    } else if (tw7[0].kind == TwiddleKind::Subfield || tw7[0].kind == TwiddleKind::One) {
        tower_r8_inv_512_t<false, true>(base, row_step, tw7, bytes);
    } else {
        tower_r8_inv_512_t<false, false>(base, row_step, tw7, bytes);
    }
}

void tower_r8_fwd_oop_gfni(uint8_t* dst_base, const uint8_t* src_base, size_t row_step,
                           const TowerTwiddle* tw7, size_t bytes) noexcept {
    if (tw7[0].kind == TwiddleKind::Zero) {
        tower_r8_fwd_oop_512_t<true, false>(dst_base, src_base, row_step, tw7, bytes);
    } else if (tw7[0].kind == TwiddleKind::Subfield || tw7[0].kind == TwiddleKind::One) {
        tower_r8_fwd_oop_512_t<false, true>(dst_base, src_base, row_step, tw7, bytes);
    } else {
        tower_r8_fwd_oop_512_t<false, false>(dst_base, src_base, row_step, tw7, bytes);
    }
}

void tower_r8_inv_xor_acc_gfni(uint8_t* acc_base, const uint8_t* tmp_base, size_t row_step,
                               const TowerTwiddle* tw7, size_t bytes) noexcept {
    if (tw7[0].kind == TwiddleKind::Zero) {
        tower_r8_inv_xor_acc_512_t<true, false>(acc_base, tmp_base, row_step, tw7, bytes);
    } else if (tw7[0].kind == TwiddleKind::Subfield || tw7[0].kind == TwiddleKind::One) {
        tower_r8_inv_xor_acc_512_t<false, true>(acc_base, tmp_base, row_step, tw7, bytes);
    } else {
        tower_r8_inv_xor_acc_512_t<false, false>(acc_base, tmp_base, row_step, tw7, bytes);
    }
}

void tower_r8_inv_from_ptrs_gfni(uint8_t* dst_base, size_t dst_stride, const uint8_t* const* src8,
                                 uint8_t present_mask, const TowerTwiddle* tw7, size_t bytes) noexcept {
    if (present_mask == 0xFFu) {
        tower_r8_inv_from_ptrs_512_t<true>(dst_base, dst_stride, src8, 0xFFu, tw7, bytes);
    } else {
        tower_r8_inv_from_ptrs_512_t<false>(dst_base, dst_stride, src8, present_mask, tw7, bytes);
    }
}

void tower_r8_fwd_to_ptrs_gfni(const uint8_t* src_base, size_t src_stride, uint8_t* const* dst8,
                               uint8_t write_mask, const TowerTwiddle* tw7, size_t bytes,
                               bool nt_store) noexcept {
    if (write_mask == 0u) return;
    bool aligned_nt = nt_store;
    if (aligned_nt) {
        for (uint32_t k = 0u; k < 8u; ++k) {
            if ((write_mask & (1u << k)) != 0u &&
                (reinterpret_cast<uintptr_t>(dst8[k]) & uintptr_t(63u)) != 0u) {
                aligned_nt = false;
                break;
            }
        }
    }
    if (write_mask == 0xFFu) {
        if (aligned_nt) {
            tower_r8_fwd_to_ptrs_512_t<true, true>(src_base, src_stride, dst8, 0xFFu, tw7, bytes);
        } else {
            tower_r8_fwd_to_ptrs_512_t<true, false>(src_base, src_stride, dst8, 0xFFu, tw7, bytes);
        }
    } else {
        if (aligned_nt) {
            tower_r8_fwd_to_ptrs_512_t<false, true>(src_base, src_stride, dst8, write_mask, tw7, bytes);
        } else {
            tower_r8_fwd_to_ptrs_512_t<false, false>(src_base, src_stride, dst8, write_mask, tw7, bytes);
        }
    }
}

// ============================================================================
// Group 5D: Direct Light-Loss Barycentric Accumulators (1..4 Outputs, 512-bit ZMM)
// ============================================================================

namespace {

template <bool UseNt>
static CHEETAH_NOINLINE void bary_accum_1_512_impl(uint8_t* __restrict dst0,
                                                   const uint8_t* const* __restrict srcs,
                                                   const TowerTwiddle* __restrict tw0,
                                                   uint32_t count,
                                                   size_t off,
                                                   size_t len,
                                                   bool first_batch) noexcept {
    size_t pos = 0u;
    for (; pos + 256u <= len; pos += 256u) {
        const size_t cur = off + pos;
        PlanarVec64 a0, a1;
        if (first_batch) {
            const __m512i z = _mm512_setzero_si512();
            a0 = {z, z};
            a1 = {z, z};
        } else {
            a0 = load_planar_128B(dst0 + cur);
            a1 = load_planar_128B(dst0 + cur + 128u);
        }
        for (uint32_t j = 0u; j < count; ++j) {
            const uint8_t* sp = srcs[j] + cur;
            const __m512i vk0 = bcast_u8_512(tw0[j].k0);
            const __m512i vk1 = bcast_u8_512(tw0[j].k1);
            const __m512i vk2 = bcast_u8_512(tw0[j].k2);
            const PlanarVec64 x0 = load_planar_128B(sp);
            const PlanarVec64 x1 = load_planar_128B(sp + 128u);
            tower_mul_xor_512(a0, x0, vk0, vk1, vk2);
            tower_mul_xor_512(a1, x1, vk0, vk1, vk2);
        }
        if constexpr (UseNt) {
            stream_planar_128B(dst0 + cur, a0);
            stream_planar_128B(dst0 + cur + 128u, a1);
        } else {
            store_planar_128B(dst0 + cur, a0);
            store_planar_128B(dst0 + cur + 128u, a1);
        }
    }
    if (pos + 128u <= len) {
        const size_t cur = off + pos;
        PlanarVec64 a0;
        if (first_batch) {
            const __m512i z = _mm512_setzero_si512();
            a0 = {z, z};
        } else {
            a0 = load_planar_128B(dst0 + cur);
        }
        for (uint32_t j = 0u; j < count; ++j) {
            const PlanarVec64 x0 = load_planar_128B(srcs[j] + cur);
            tower_mul_xor_512(a0, x0, bcast_u8_512(tw0[j].k0),
                              bcast_u8_512(tw0[j].k1), bcast_u8_512(tw0[j].k2));
        }
        if constexpr (UseNt) stream_planar_128B(dst0 + cur, a0);
        else store_planar_128B(dst0 + cur, a0);
        pos += 128u;
    }
    if (pos + 64u <= len) {
        const size_t cur = off + pos;
        PlanarVec32 a0;
        if (first_batch) {
            const __m256i z = _mm256_setzero_si256();
            a0 = {z, z};
        } else {
            a0 = {loadu256(dst0 + cur), loadu256(dst0 + cur + 32u)};
        }
        for (uint32_t j = 0u; j < count; ++j) {
            const PlanarVec32 x0{loadu256(srcs[j] + cur), loadu256(srcs[j] + cur + 32u)};
            tower_mul_xor_256(a0, x0, gf256_mulmat_256(tw0[j].k0),
                              gf256_mulmat_256(tw0[j].k1), gf256_mulmat_256(tw0[j].k2));
        }
        if constexpr (UseNt) {
            stream256(dst0 + cur, a0.lo);
            stream256(dst0 + cur + 32u, a0.hi);
        } else {
            storeu256(dst0 + cur, a0.lo);
            storeu256(dst0 + cur + 32u, a0.hi);
        }
    }
}

template <bool UseNt>
static CHEETAH_NOINLINE void bary_accum_2_512_impl(uint8_t* __restrict dst0,
                                                   uint8_t* __restrict dst1,
                                                   const uint8_t* const* __restrict srcs,
                                                   const TowerTwiddle* __restrict tw0,
                                                   const TowerTwiddle* __restrict tw1,
                                                   uint32_t count,
                                                   size_t off,
                                                   size_t len,
                                                   bool first_batch) noexcept {
    size_t pos = 0u;
    for (; pos + 256u <= len; pos += 256u) {
        const size_t cur = off + pos;
        PlanarVec64 a0, a1, b0, b1;
        if (first_batch) {
            const __m512i z = _mm512_setzero_si512();
            a0 = {z, z}; a1 = {z, z};
            b0 = {z, z}; b1 = {z, z};
        } else {
            a0 = load_planar_128B(dst0 + cur);
            a1 = load_planar_128B(dst0 + cur + 128u);
            b0 = load_planar_128B(dst1 + cur);
            b1 = load_planar_128B(dst1 + cur + 128u);
        }
        for (uint32_t j = 0u; j < count; ++j) {
            const uint8_t* sp = srcs[j] + cur;
            const PlanarVec64 x0 = load_planar_128B(sp);
            const PlanarVec64 x1 = load_planar_128B(sp + 128u);
            const __m512i sx0 = _mm512_xor_si512(x0.lo, x0.hi);
            const __m512i sx1 = _mm512_xor_si512(x1.lo, x1.hi);
            {
                const __m512i vk0 = bcast_u8_512(tw0[j].k0);
                const __m512i vk1 = bcast_u8_512(tw0[j].k1);
                const __m512i vk2 = bcast_u8_512(tw0[j].k2);
                tower_mul_xor_presum_512(a0, x0, sx0, vk0, vk1, vk2);
                tower_mul_xor_presum_512(a1, x1, sx1, vk0, vk1, vk2);
            }
            {
                const __m512i vk0 = bcast_u8_512(tw1[j].k0);
                const __m512i vk1 = bcast_u8_512(tw1[j].k1);
                const __m512i vk2 = bcast_u8_512(tw1[j].k2);
                tower_mul_xor_presum_512(b0, x0, sx0, vk0, vk1, vk2);
                tower_mul_xor_presum_512(b1, x1, sx1, vk0, vk1, vk2);
            }
        }
        if constexpr (UseNt) {
            stream_planar_128B(dst0 + cur, a0);
            stream_planar_128B(dst0 + cur + 128u, a1);
            stream_planar_128B(dst1 + cur, b0);
            stream_planar_128B(dst1 + cur + 128u, b1);
        } else {
            store_planar_128B(dst0 + cur, a0);
            store_planar_128B(dst0 + cur + 128u, a1);
            store_planar_128B(dst1 + cur, b0);
            store_planar_128B(dst1 + cur + 128u, b1);
        }
    }
    if (pos + 128u <= len) {
        const size_t cur = off + pos;
        PlanarVec64 a0, b0;
        if (first_batch) {
            const __m512i z = _mm512_setzero_si512();
            a0 = {z, z};
            b0 = {z, z};
        } else {
            a0 = load_planar_128B(dst0 + cur);
            b0 = load_planar_128B(dst1 + cur);
        }
        for (uint32_t j = 0u; j < count; ++j) {
            const PlanarVec64 x = load_planar_128B(srcs[j] + cur);
            const __m512i sx = _mm512_xor_si512(x.lo, x.hi);
            tower_mul_xor_presum_512(a0, x, sx, bcast_u8_512(tw0[j].k0),
                                     bcast_u8_512(tw0[j].k1), bcast_u8_512(tw0[j].k2));
            tower_mul_xor_presum_512(b0, x, sx, bcast_u8_512(tw1[j].k0),
                                     bcast_u8_512(tw1[j].k1), bcast_u8_512(tw1[j].k2));
        }
        if constexpr (UseNt) {
            stream_planar_128B(dst0 + cur, a0);
            stream_planar_128B(dst1 + cur, b0);
        } else {
            store_planar_128B(dst0 + cur, a0);
            store_planar_128B(dst1 + cur, b0);
        }
        pos += 128u;
    }
    if (pos + 64u <= len) {
        const size_t cur = off + pos;
        PlanarVec32 a0, b0;
        if (first_batch) {
            const __m256i z = _mm256_setzero_si256();
            a0 = {z, z};
            b0 = {z, z};
        } else {
            a0 = {loadu256(dst0 + cur), loadu256(dst0 + cur + 32u)};
            b0 = {loadu256(dst1 + cur), loadu256(dst1 + cur + 32u)};
        }
        for (uint32_t j = 0u; j < count; ++j) {
            const PlanarVec32 x{loadu256(srcs[j] + cur), loadu256(srcs[j] + cur + 32u)};
            const __m256i sx = _mm256_xor_si256(x.lo, x.hi);
            tower_mul_xor_presum_256(a0, x, sx, gf256_mulmat_256(tw0[j].k0),
                                     gf256_mulmat_256(tw0[j].k1), gf256_mulmat_256(tw0[j].k2));
            tower_mul_xor_presum_256(b0, x, sx, gf256_mulmat_256(tw1[j].k0),
                                     gf256_mulmat_256(tw1[j].k1), gf256_mulmat_256(tw1[j].k2));
        }
        if constexpr (UseNt) {
            stream256(dst0 + cur, a0.lo); stream256(dst0 + cur + 32u, a0.hi);
            stream256(dst1 + cur, b0.lo); stream256(dst1 + cur + 32u, b0.hi);
        } else {
            storeu256(dst0 + cur, a0.lo); storeu256(dst0 + cur + 32u, a0.hi);
            storeu256(dst1 + cur, b0.lo); storeu256(dst1 + cur + 32u, b0.hi);
        }
    }
}

template <bool UseNt>
static CHEETAH_NOINLINE void bary_accum_3_512_impl(uint8_t* __restrict d0p,
                                                   uint8_t* __restrict d1p,
                                                   uint8_t* __restrict d2p,
                                                   const uint8_t* const* __restrict srcs,
                                                   const TowerTwiddle* __restrict tw0,
                                                   const TowerTwiddle* __restrict tw1,
                                                   const TowerTwiddle* __restrict tw2,
                                                   uint32_t count,
                                                   size_t off,
                                                   size_t len,
                                                   bool first_batch) noexcept {
    size_t pos = 0u;
    for (; pos + 128u <= len; pos += 128u) {
        PlanarVec64 a0, a1, a2;
        if (first_batch) {
            const __m512i z = _mm512_setzero_si512();
            a0 = {z, z}; a1 = {z, z}; a2 = {z, z};
        } else {
            a0 = load_planar_128B(d0p + pos);
            a1 = load_planar_128B(d1p + pos);
            a2 = load_planar_128B(d2p + pos);
        }
        const size_t cur = off + pos;
        for (uint32_t j = 0u; j < count; ++j) {
            const PlanarVec64 x = load_planar_128B(srcs[j] + cur);
            const __m512i sx = _mm512_xor_si512(x.lo, x.hi);
            tower_mul_xor_presum_512(a0, x, sx, bcast_u8_512(tw0[j].k0),
                                     bcast_u8_512(tw0[j].k1), bcast_u8_512(tw0[j].k2));
            tower_mul_xor_presum_512(a1, x, sx, bcast_u8_512(tw1[j].k0),
                                     bcast_u8_512(tw1[j].k1), bcast_u8_512(tw1[j].k2));
            tower_mul_xor_presum_512(a2, x, sx, bcast_u8_512(tw2[j].k0),
                                     bcast_u8_512(tw2[j].k1), bcast_u8_512(tw2[j].k2));
        }
        if constexpr (UseNt) {
            stream_planar_128B(d0p + pos, a0);
            stream_planar_128B(d1p + pos, a1);
            stream_planar_128B(d2p + pos, a2);
        } else {
            store_planar_128B(d0p + pos, a0);
            store_planar_128B(d1p + pos, a1);
            store_planar_128B(d2p + pos, a2);
        }
    }
    if (pos + 64u <= len) {
        PlanarVec32 a0, a1, a2;
        if (first_batch) {
            const __m256i z = _mm256_setzero_si256();
            a0 = {z, z}; a1 = {z, z}; a2 = {z, z};
        } else {
            a0 = {loadu256(d0p + pos), loadu256(d0p + pos + 32u)};
            a1 = {loadu256(d1p + pos), loadu256(d1p + pos + 32u)};
            a2 = {loadu256(d2p + pos), loadu256(d2p + pos + 32u)};
        }
        const size_t cur = off + pos;
        for (uint32_t j = 0u; j < count; ++j) {
            const PlanarVec32 x{loadu256(srcs[j] + cur), loadu256(srcs[j] + cur + 32u)};
            const __m256i sx = _mm256_xor_si256(x.lo, x.hi);
            tower_mul_xor_presum_256(a0, x, sx, gf256_mulmat_256(tw0[j].k0),
                                     gf256_mulmat_256(tw0[j].k1), gf256_mulmat_256(tw0[j].k2));
            tower_mul_xor_presum_256(a1, x, sx, gf256_mulmat_256(tw1[j].k0),
                                     gf256_mulmat_256(tw1[j].k1), gf256_mulmat_256(tw1[j].k2));
            tower_mul_xor_presum_256(a2, x, sx, gf256_mulmat_256(tw2[j].k0),
                                     gf256_mulmat_256(tw2[j].k1), gf256_mulmat_256(tw2[j].k2));
        }
        if constexpr (UseNt) {
            stream256(d0p + pos, a0.lo); stream256(d0p + pos + 32u, a0.hi);
            stream256(d1p + pos, a1.lo); stream256(d1p + pos + 32u, a1.hi);
            stream256(d2p + pos, a2.lo); stream256(d2p + pos + 32u, a2.hi);
        } else {
            storeu256(d0p + pos, a0.lo); storeu256(d0p + pos + 32u, a0.hi);
            storeu256(d1p + pos, a1.lo); storeu256(d1p + pos + 32u, a1.hi);
            storeu256(d2p + pos, a2.lo); storeu256(d2p + pos + 32u, a2.hi);
        }
    }
}

template <bool UseNt>
static CHEETAH_NOINLINE void bary_accum_4_512_impl(uint8_t* __restrict d0p,
                                                   uint8_t* __restrict d1p,
                                                   uint8_t* __restrict d2p,
                                                   uint8_t* __restrict d3p,
                                                   const uint8_t* const* __restrict srcs,
                                                   const TowerTwiddle* __restrict tw0,
                                                   const TowerTwiddle* __restrict tw1,
                                                   const TowerTwiddle* __restrict tw2,
                                                   const TowerTwiddle* __restrict tw3,
                                                   uint32_t count,
                                                   size_t off,
                                                   size_t len,
                                                   bool first_batch) noexcept {
    uint8_t* dst_arr[4] = {d0p, d1p, d2p, d3p};
    const TowerTwiddle* tw_arr[4] = {tw0, tw1, tw2, tw3};
    size_t pos = 0u;
    for (; pos + 128u <= len; pos += 128u) {
        uint8_t* const* dstp = dst_arr;
        CHEETAH_ASM_KEEP("+r"(dstp));
        PlanarVec64 a0, a1, a2, a3;
        if (first_batch) {
            const __m512i z = _mm512_setzero_si512();
            a0 = {z, z}; a1 = {z, z}; a2 = {z, z}; a3 = {z, z};
        } else {
            a0 = load_planar_128B(dstp[0] + pos);
            a1 = load_planar_128B(dstp[1] + pos);
            a2 = load_planar_128B(dstp[2] + pos);
            a3 = load_planar_128B(dstp[3] + pos);
        }
        const size_t cur = off + pos;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t j = 0u; j < count; ++j) {
            const TowerTwiddle* const* twp = tw_arr;
            const uint8_t* const* sp = srcs;
            CHEETAH_ASM_KEEP("+r"(twp), "+r"(sp));
            const PlanarVec64 x = load_planar_128B(sp[j] + cur);
            const __m512i sx = _mm512_xor_si512(x.lo, x.hi);
            const TowerTwiddle t0 = twp[0][j];
            const TowerTwiddle t1 = twp[1][j];
            const TowerTwiddle t2 = twp[2][j];
            const TowerTwiddle t3 = twp[3][j];
            tower_mul_xor_presum_512(a0, x, sx, bcast_u8_512(t0.k0),
                                     bcast_u8_512(t0.k1), bcast_u8_512(t0.k2));
            tower_mul_xor_presum_512(a1, x, sx, bcast_u8_512(t1.k0),
                                     bcast_u8_512(t1.k1), bcast_u8_512(t1.k2));
            tower_mul_xor_presum_512(a2, x, sx, bcast_u8_512(t2.k0),
                                     bcast_u8_512(t2.k1), bcast_u8_512(t2.k2));
            tower_mul_xor_presum_512(a3, x, sx, bcast_u8_512(t3.k0),
                                     bcast_u8_512(t3.k1), bcast_u8_512(t3.k2));
        }
        dstp = dst_arr;
        CHEETAH_ASM_KEEP("+r"(dstp));
        if constexpr (UseNt) {
            stream_planar_128B(dstp[0] + pos, a0);
            stream_planar_128B(dstp[1] + pos, a1);
            stream_planar_128B(dstp[2] + pos, a2);
            stream_planar_128B(dstp[3] + pos, a3);
        } else {
            store_planar_128B(dstp[0] + pos, a0);
            store_planar_128B(dstp[1] + pos, a1);
            store_planar_128B(dstp[2] + pos, a2);
            store_planar_128B(dstp[3] + pos, a3);
        }
    }
    if (pos + 64u <= len) {
        PlanarVec32 a0, a1, a2, a3;
        if (first_batch) {
            const __m256i z = _mm256_setzero_si256();
            a0 = {z, z}; a1 = {z, z}; a2 = {z, z}; a3 = {z, z};
        } else {
            a0 = {loadu256(d0p + pos), loadu256(d0p + pos + 32u)};
            a1 = {loadu256(d1p + pos), loadu256(d1p + pos + 32u)};
            a2 = {loadu256(d2p + pos), loadu256(d2p + pos + 32u)};
            a3 = {loadu256(d3p + pos), loadu256(d3p + pos + 32u)};
        }
        const size_t cur = off + pos;
        for (uint32_t j = 0u; j < count; ++j) {
            const PlanarVec32 x{loadu256(srcs[j] + cur), loadu256(srcs[j] + cur + 32u)};
            const __m256i sx = _mm256_xor_si256(x.lo, x.hi);
            tower_mul_xor_presum_256(a0, x, sx, gf256_mulmat_256(tw0[j].k0),
                                     gf256_mulmat_256(tw0[j].k1), gf256_mulmat_256(tw0[j].k2));
            tower_mul_xor_presum_256(a1, x, sx, gf256_mulmat_256(tw1[j].k0),
                                     gf256_mulmat_256(tw1[j].k1), gf256_mulmat_256(tw1[j].k2));
            tower_mul_xor_presum_256(a2, x, sx, gf256_mulmat_256(tw2[j].k0),
                                     gf256_mulmat_256(tw2[j].k1), gf256_mulmat_256(tw2[j].k2));
            tower_mul_xor_presum_256(a3, x, sx, gf256_mulmat_256(tw3[j].k0),
                                     gf256_mulmat_256(tw3[j].k1), gf256_mulmat_256(tw3[j].k2));
        }
        if constexpr (UseNt) {
            stream256(d0p + pos, a0.lo); stream256(d0p + pos + 32u, a0.hi);
            stream256(d1p + pos, a1.lo); stream256(d1p + pos + 32u, a1.hi);
            stream256(d2p + pos, a2.lo); stream256(d2p + pos + 32u, a2.hi);
            stream256(d3p + pos, a3.lo); stream256(d3p + pos + 32u, a3.hi);
        } else {
            storeu256(d0p + pos, a0.lo); storeu256(d0p + pos + 32u, a0.hi);
            storeu256(d1p + pos, a1.lo); storeu256(d1p + pos + 32u, a1.hi);
            storeu256(d2p + pos, a2.lo); storeu256(d2p + pos + 32u, a2.hi);
            storeu256(d3p + pos, a3.lo); storeu256(d3p + pos + 32u, a3.hi);
        }
    }
}


static CHEETAH_NOINLINE void bary_accum_8_512_impl(uint8_t* const* __restrict dsts_in,
                                                   const uint8_t* const* __restrict srcs,
                                                   const TowerTwiddle* const* __restrict tw8_in,
                                                   uint32_t count,
                                                   size_t off,
                                                   size_t len,
                                                   bool first_batch) noexcept {
    uint8_t* dst_arr[8] = {
        dsts_in[0] + off, dsts_in[1] + off, dsts_in[2] + off, dsts_in[3] + off,
        dsts_in[4] + off, dsts_in[5] + off, dsts_in[6] + off, dsts_in[7] + off
    };
    const TowerTwiddle* tw_arr[8] = {
        tw8_in[0], tw8_in[1], tw8_in[2], tw8_in[3],
        tw8_in[4], tw8_in[5], tw8_in[6], tw8_in[7]
    };
    size_t pos = 0u;
    for (; pos + 128u <= len; pos += 128u) {
        uint8_t* const* dstp = dst_arr;
        CHEETAH_ASM_KEEP("+r"(dstp));
        PlanarVec64 a0, a1, a2, a3, a4, a5, a6, a7;
        if (first_batch) {
            const __m512i z = _mm512_setzero_si512();
            a0 = {z, z}; a1 = {z, z}; a2 = {z, z}; a3 = {z, z};
            a4 = {z, z}; a5 = {z, z}; a6 = {z, z}; a7 = {z, z};
        } else {
            a0 = load_planar_128B(dstp[0] + pos); a1 = load_planar_128B(dstp[1] + pos);
            a2 = load_planar_128B(dstp[2] + pos); a3 = load_planar_128B(dstp[3] + pos);
            a4 = load_planar_128B(dstp[4] + pos); a5 = load_planar_128B(dstp[5] + pos);
            a6 = load_planar_128B(dstp[6] + pos); a7 = load_planar_128B(dstp[7] + pos);
        }
        const size_t cur = off + pos;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t j = 0u; j < count; ++j) {
            const TowerTwiddle* const* twp = tw_arr;
            const uint8_t* const* sp = srcs;
            CHEETAH_ASM_KEEP("+r"(twp), "+r"(sp));
            const PlanarVec64 x = load_planar_128B(sp[j] + cur);
            const __m512i sx = _mm512_xor_si512(x.lo, x.hi);
            __m512i p0 = _mm512_undefined_epi32();
            __m512i p1 = _mm512_undefined_epi32();
            __m512i p2 = _mm512_undefined_epi32();
            auto mac_one = [&](PlanarVec64& acc, uint32_t idx) noexcept {
                CHEETAH_ASM_KEEP("+v"(p0), "+v"(p1), "+v"(p2), "+r"(twp));
                const TowerTwiddle tw = twp[idx][j];
                p0 = gf256_mul_m512(x.lo, bcast_u8_512(tw.k0));
                p1 = gf256_mul_m512(x.hi, bcast_u8_512(tw.k1));
                p2 = gf256_mul_m512(sx,   bcast_u8_512(tw.k2));
                acc.lo = xor3_512(acc.lo, p0, p1);
                acc.hi = xor3_512(acc.hi, p0, p2);
            };
            mac_one(a0, 0u);
            mac_one(a1, 1u);
            mac_one(a2, 2u);
            mac_one(a3, 3u);
            mac_one(a4, 4u);
            mac_one(a5, 5u);
            mac_one(a6, 6u);
            mac_one(a7, 7u);
        }
        dstp = dst_arr;
        CHEETAH_ASM_KEEP("+r"(dstp));
        store_planar_128B(dstp[0] + pos, a0); store_planar_128B(dstp[1] + pos, a1);
        store_planar_128B(dstp[2] + pos, a2); store_planar_128B(dstp[3] + pos, a3);
        store_planar_128B(dstp[4] + pos, a4); store_planar_128B(dstp[5] + pos, a5);
        store_planar_128B(dstp[6] + pos, a6); store_planar_128B(dstp[7] + pos, a7);
    }
    if (pos + 64u <= len) {
        bary_accum_4_512_impl<false>(dst_arr[0] + pos, dst_arr[1] + pos, dst_arr[2] + pos, dst_arr[3] + pos,
                                     srcs, tw_arr[0], tw_arr[1], tw_arr[2], tw_arr[3],
                                     count, off + pos, 64u, first_batch);
        bary_accum_4_512_impl<false>(dst_arr[4] + pos, dst_arr[5] + pos, dst_arr[6] + pos, dst_arr[7] + pos,
                                     srcs, tw_arr[4], tw_arr[5], tw_arr[6], tw_arr[7],
                                     count, off + pos, 64u, first_batch);
    }
}
}  // namespace

void bary_accum_1_gfni(uint8_t* __restrict dst0,
                       const uint8_t* const* __restrict srcs,
                       const TowerTwiddle* __restrict tw0,
                       uint32_t count,
                       size_t off,
                       size_t len,
                       bool first_batch,
                       bool nt_store) noexcept {
    const bool use_nt64 = nt_store && ((reinterpret_cast<uintptr_t>(dst0 + off) & 63u) == 0u);
    if (use_nt64) bary_accum_1_512_impl<true>(dst0, srcs, tw0, count, off, len, first_batch);
    else bary_accum_1_512_impl<false>(dst0, srcs, tw0, count, off, len, first_batch);
}

void bary_accum_2_gfni(uint8_t* __restrict dst0,
                       uint8_t* __restrict dst1,
                       const uint8_t* const* __restrict srcs,
                       const TowerTwiddle* __restrict tw0,
                       const TowerTwiddle* __restrict tw1,
                       uint32_t count,
                       size_t off,
                       size_t len,
                       bool first_batch,
                       bool nt_store) noexcept {
    const bool use_nt64 = nt_store &&
                          (((reinterpret_cast<uintptr_t>(dst0 + off) |
                             reinterpret_cast<uintptr_t>(dst1 + off)) & 63u) == 0u);
    if (use_nt64) bary_accum_2_512_impl<true>(dst0, dst1, srcs, tw0, tw1, count, off, len, first_batch);
    else bary_accum_2_512_impl<false>(dst0, dst1, srcs, tw0, tw1, count, off, len, first_batch);
}

void bary_accum_3_gfni(uint8_t* const* __restrict dsts,
                       const uint8_t* const* __restrict srcs,
                       const TowerTwiddle* __restrict tw0,
                       const TowerTwiddle* __restrict tw1,
                       const TowerTwiddle* __restrict tw2,
                       uint32_t count,
                       size_t off,
                       size_t len,
                       bool first_batch,
                       bool nt_store) noexcept {
    uint8_t* d0p = dsts[0] + off;
    uint8_t* d1p = dsts[1] + off;
    uint8_t* d2p = dsts[2] + off;
    const bool use_nt64 = nt_store &&
                          (((reinterpret_cast<uintptr_t>(d0p) |
                             reinterpret_cast<uintptr_t>(d1p) |
                             reinterpret_cast<uintptr_t>(d2p)) & 63u) == 0u);
    if (use_nt64) bary_accum_3_512_impl<true>(d0p, d1p, d2p, srcs, tw0, tw1, tw2, count, off, len, first_batch);
    else bary_accum_3_512_impl<false>(d0p, d1p, d2p, srcs, tw0, tw1, tw2, count, off, len, first_batch);
}

void bary_accum_4_gfni(uint8_t* const* __restrict dsts,
                       const uint8_t* const* __restrict srcs,
                       const TowerTwiddle* __restrict tw0,
                       const TowerTwiddle* __restrict tw1,
                       const TowerTwiddle* __restrict tw2,
                       const TowerTwiddle* __restrict tw3,
                       uint32_t count,
                       size_t off,
                       size_t len,
                       bool first_batch,
                       bool nt_store) noexcept {
    uint8_t* d0p = dsts[0] + off;
    uint8_t* d1p = dsts[1] + off;
    uint8_t* d2p = dsts[2] + off;
    uint8_t* d3p = dsts[3] + off;
    const bool use_nt64 = nt_store &&
                          (((reinterpret_cast<uintptr_t>(d0p) |
                             reinterpret_cast<uintptr_t>(d1p) |
                             reinterpret_cast<uintptr_t>(d2p) |
                             reinterpret_cast<uintptr_t>(d3p)) & 63u) == 0u);
    if (use_nt64) bary_accum_4_512_impl<true>(d0p, d1p, d2p, d3p, srcs, tw0, tw1, tw2, tw3, count, off, len, first_batch);
    else bary_accum_4_512_impl<false>(d0p, d1p, d2p, d3p, srcs, tw0, tw1, tw2, tw3, count, off, len, first_batch);
}

void bary_accum_8_gfni(uint8_t* const* __restrict dsts,
                       const uint8_t* const* __restrict srcs,
                       const TowerTwiddle* const* __restrict tw8,
                       uint32_t count,
                       size_t off,
                       size_t len,
                       bool first_batch) noexcept {
    bary_accum_8_512_impl(dsts, srcs, tw8, count, off, len, first_batch);
}

// ============================================================================
// Group 6: Formal Derivative Kernels & Memory Fence (4 Functions)
// ============================================================================

namespace {

static CHEETAH_NOINLINE void xor_sources_range_512(uint8_t* __restrict dst,
                                                   const uint8_t* const* __restrict srcs,
                                                   uint32_t cnt,
                                                   size_t off_begin,
                                                   size_t off_end) noexcept {
    size_t off = off_begin;
    for (; off + 128u <= off_end; off += 128u) {
        const uint8_t* s0 = srcs[0] + off;
        __m512i a0 = loadu512(s0);
        __m512i a1 = loadu512(s0 + 64u);
        uint32_t k = 1u;
        for (; k + 1u < cnt; k += 2u) {
            const uint8_t* sa = srcs[k] + off;
            const uint8_t* sb = srcs[k + 1u] + off;
            a0 = xor3_512(a0, loadu512(sa), loadu512(sb));
            a1 = xor3_512(a1, loadu512(sa + 64u), loadu512(sb + 64u));
        }
        if (k < cnt) {
            const uint8_t* sk = srcs[k] + off;
            a0 = _mm512_xor_si512(a0, loadu512(sk));
            a1 = _mm512_xor_si512(a1, loadu512(sk + 64u));
        }
        storeu512(dst + off, a0);
        storeu512(dst + off + 64u, a1);
    }
    if (off + 64u <= off_end) {
        __m512i a0 = loadu512(srcs[0] + off);
        uint32_t k = 1u;
        for (; k + 1u < cnt; k += 2u) {
            a0 = xor3_512(a0, loadu512(srcs[k] + off), loadu512(srcs[k + 1u] + off));
        }
        if (k < cnt) {
            a0 = _mm512_xor_si512(a0, loadu512(srcs[k] + off));
        }
        storeu512(dst + off, a0);
        off += 64u;
    }
    if (off + 32u <= off_end) {
        __m256i a0 = loadu256(srcs[0] + off);
        uint32_t k = 1u;
        for (; k + 1u < cnt; k += 2u) {
            a0 = xor3_256(a0, loadu256(srcs[k] + off), loadu256(srcs[k + 1u] + off));
        }
        if (k < cnt) {
            a0 = _mm256_xor_si256(a0, loadu256(srcs[k] + off));
        }
        storeu256(dst + off, a0);
    }
}

static CHEETAH_NOINLINE void formal_deriv_general_accum_sub_512(uint8_t* __restrict dst,
                                                                size_t len,
                                                                const uint8_t* const* __restrict one_srcs,
                                                                uint32_t n_one,
                                                                const uint8_t* const* __restrict sub_srcs,
                                                                const uint8_t* __restrict sub_k0,
                                                                uint32_t n_sub) noexcept {
    size_t pos = 0u;
    for (; pos + 128u <= len; pos += 128u) {
        __m512i a0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512();
        uint32_t k = 0u;
        for (; k + 1u < n_one; k += 2u) {
            a0 = xor3_512(a0, loadu512(one_srcs[k] + pos), loadu512(one_srcs[k + 1u] + pos));
            a1 = xor3_512(a1, loadu512(one_srcs[k] + pos + 64u), loadu512(one_srcs[k + 1u] + pos + 64u));
        }
        if (k < n_one) {
            a0 = _mm512_xor_si512(a0, loadu512(one_srcs[k] + pos));
            a1 = _mm512_xor_si512(a1, loadu512(one_srcs[k] + pos + 64u));
        }
        for (uint32_t s = 0u; s < n_sub; ++s) {
            const __m512i vk0 = bcast_u8_512(sub_k0[s]);
            a0 = _mm512_xor_si512(a0, gf256_mul_m512(loadu512(sub_srcs[s] + pos), vk0));
            a1 = _mm512_xor_si512(a1, gf256_mul_m512(loadu512(sub_srcs[s] + pos + 64u), vk0));
        }
        storeu512(dst + pos, a0);
        storeu512(dst + pos + 64u, a1);
    }
    if (pos + 64u <= len) {
        __m512i a0 = _mm512_setzero_si512();
        uint32_t k = 0u;
        for (; k + 1u < n_one; k += 2u) {
            a0 = xor3_512(a0, loadu512(one_srcs[k] + pos), loadu512(one_srcs[k + 1u] + pos));
        }
        if (k < n_one) {
            a0 = _mm512_xor_si512(a0, loadu512(one_srcs[k] + pos));
        }
        for (uint32_t s = 0u; s < n_sub; ++s) {
            a0 = _mm512_xor_si512(a0, gf256_mul_m512(loadu512(sub_srcs[s] + pos), bcast_u8_512(sub_k0[s])));
        }
        storeu512(dst + pos, a0);
    }
}

static CHEETAH_NOINLINE void formal_deriv_general_accum_512(uint8_t* __restrict dst,
                                                            size_t len,
                                                            const uint8_t* const* __restrict one_srcs,
                                                            uint32_t n_one,
                                                            const uint8_t* const* __restrict sub_srcs,
                                                            const uint8_t* __restrict sub_k0,
                                                            uint32_t n_sub,
                                                            const uint8_t* const* __restrict gen_srcs,
                                                            const TowerTwiddle* const* __restrict gen_tw,
                                                            uint32_t n_gen) noexcept {
    size_t pos = 0u;
    for (; pos + 128u <= len; pos += 128u) {
        __m512i r0 = _mm512_setzero_si512();
        __m512i r1 = _mm512_setzero_si512();
        uint32_t k = 0u;
        for (; k + 1u < n_one; k += 2u) {
            r0 = xor3_512(r0, loadu512(one_srcs[k] + pos), loadu512(one_srcs[k + 1u] + pos));
            r1 = xor3_512(r1, loadu512(one_srcs[k] + pos + 64u), loadu512(one_srcs[k + 1u] + pos + 64u));
        }
        if (k < n_one) {
            r0 = _mm512_xor_si512(r0, loadu512(one_srcs[k] + pos));
            r1 = _mm512_xor_si512(r1, loadu512(one_srcs[k] + pos + 64u));
        }
        for (uint32_t s = 0u; s < n_sub; ++s) {
            const __m512i vk0 = bcast_u8_512(sub_k0[s]);
            r0 = _mm512_xor_si512(r0, gf256_mul_m512(loadu512(sub_srcs[s] + pos), vk0));
            r1 = _mm512_xor_si512(r1, gf256_mul_m512(loadu512(sub_srcs[s] + pos + 64u), vk0));
        }
        PlanarVec64 acc{_mm512_setzero_si512(), _mm512_setzero_si512()};
        for (uint32_t g = 0u; g < n_gen; ++g) {
            const PlanarVec64 x = load_planar_128B(gen_srcs[g] + pos);
            tower_mul_xor_512(acc, x, bcast_u8_512(gen_tw[g]->k0),
                              bcast_u8_512(gen_tw[g]->k1), bcast_u8_512(gen_tw[g]->k2));
        }
        const __m512i g0 = _mm512_shuffle_i64x2(acc.lo, acc.hi, 0x44);
        const __m512i g1 = _mm512_shuffle_i64x2(acc.lo, acc.hi, 0xEE);
        storeu512(dst + pos, _mm512_xor_si512(r0, g0));
        storeu512(dst + pos + 64u, _mm512_xor_si512(r1, g1));
    }
    if (pos + 64u <= len) {
        PlanarVec32 acc{_mm256_setzero_si256(), _mm256_setzero_si256()};
        for (uint32_t k = 0u; k < n_one; ++k) {
            acc.lo = _mm256_xor_si256(acc.lo, loadu256(one_srcs[k] + pos));
            acc.hi = _mm256_xor_si256(acc.hi, loadu256(one_srcs[k] + pos + 32u));
        }
        for (uint32_t s = 0u; s < n_sub; ++s) {
            const __m256i vk0 = gf256_mulmat_256(sub_k0[s]);
            acc.lo = _mm256_xor_si256(acc.lo, gf256_mul_m256(loadu256(sub_srcs[s] + pos), vk0));
            acc.hi = _mm256_xor_si256(acc.hi, gf256_mul_m256(loadu256(sub_srcs[s] + pos + 32u), vk0));
        }
        for (uint32_t g = 0u; g < n_gen; ++g) {
            const PlanarVec32 x{loadu256(gen_srcs[g] + pos), loadu256(gen_srcs[g] + pos + 32u)};
            tower_mul_xor_256(acc, x, gf256_mulmat_256(gen_tw[g]->k0),
                              gf256_mulmat_256(gen_tw[g]->k1), gf256_mulmat_256(gen_tw[g]->k2));
        }
        storeu256(dst + pos, acc.lo);
        storeu256(dst + pos + 32u, acc.hi);
    }
}

}  // namespace

CHEETAH_NOINLINE void formal_deriv_cantor_range_avx2(uint8_t* slab,
                                                     uint32_t n,
                                                     size_t stride,
                                                     size_t col_begin,
                                                     size_t col_end) noexcept {
    if (!slab || n <= 1u || (n & (n - 1u)) != 0u || col_begin >= col_end) return;
    const size_t vec_bytes = (col_end - col_begin) & ~size_t(31u);
    if (vec_bytes == 0u) return;
    const size_t vec_end = col_begin + vec_bytes;
    const uint8_t* srcs[32];
    for (uint32_t r = 0u; r < n; ++r) {
        uint32_t cnt = 0u;
        for (uint32_t j = 0u; j < 31u; ++j) {
            const uint32_t bit = uint32_t{1} << j;
            if (bit >= n) break;
            if ((r & bit) == 0u) {
                srcs[cnt++] = slab + static_cast<size_t>(r | bit) * stride;
            }
        }
        uint8_t* dst = slab + static_cast<size_t>(r) * stride;
        if (cnt == 0u) {
            std::memset(dst + col_begin, 0, vec_bytes);
            continue;
        }
        xor_sources_range_512(dst, srcs, cnt, col_begin, vec_end);
    }
}

CHEETAH_NOINLINE void formal_deriv_cantor_row_avx2(uint8_t* slab,
                                                   uint32_t r,
                                                   uint32_t n,
                                                   size_t stride) noexcept {
    if (!slab || n == 0u || (n & (n - 1u)) != 0u || r >= n) return;
    const size_t vec_bytes = stride & ~size_t(31u);
    if (vec_bytes == 0u) return;
    const uint8_t* srcs[32];
    uint32_t cnt = 0u;
    for (uint32_t j = 0u; j < 31u; ++j) {
        const uint32_t bit = uint32_t{1} << j;
        if (bit >= n) break;
        if ((r & bit) == 0u) {
            srcs[cnt++] = slab + static_cast<size_t>(r | bit) * stride;
        }
    }
    uint8_t* dst = slab + static_cast<size_t>(r) * stride;
    if (cnt == 0u) {
        std::memset(dst, 0, vec_bytes);
        return;
    }
    xor_sources_range_512(dst, srcs, cnt, 0u, vec_bytes);
}

CHEETAH_NOINLINE void formal_deriv_general_row_gfni(uint8_t* slab,
                                                    uint32_t r,
                                                    uint32_t n,
                                                    size_t stride,
                                                    size_t col_begin,
                                                    size_t col_end,
                                                    const TowerTwiddle* deriv_tw) noexcept {
    if (col_begin >= col_end) return;
    uint8_t* dst = slab + static_cast<size_t>(r) * stride + col_begin;
    const size_t len = col_end - col_begin;
    const uint32_t log_n = log2_pow2_u32(n);

    // Non-64B-multiple length fallback preserves exact reference behavior.
    if ((len & 63u) != 0u) {
        std::memset(dst, 0, len);
        for (uint32_t j = 0u; j < log_n; ++j) {
            const uint32_t bit = uint32_t{1} << j;
            if ((r & bit) == 0u) {
                const uint8_t* src = slab + static_cast<size_t>(r | bit) * stride + col_begin;
                tower_scale_xor_mem_gfni(dst, src, deriv_tw[j], len);
            }
        }
        return;
    }

    const uint8_t* one_srcs[32];
    const uint8_t* sub_srcs[32];
    uint8_t sub_k0[32];
    const uint8_t* gen_srcs[32];
    const TowerTwiddle* gen_tw[32];
    uint32_t n_one = 0u;
    uint32_t n_sub = 0u;
    uint32_t n_gen = 0u;

    for (uint32_t j = 0u; j < log_n; ++j) {
        const uint32_t bit = uint32_t{1} << j;
        if ((r & bit) == 0u) {
            const TowerTwiddle& tw = deriv_tw[j];
            if (tw.kind == TwiddleKind::Zero) continue;
            const uint8_t* src = slab + static_cast<size_t>(r | bit) * stride + col_begin;
            if (tw.kind == TwiddleKind::One) {
                one_srcs[n_one++] = src;
            } else if (tw.kind == TwiddleKind::Subfield) {
                sub_srcs[n_sub] = src;
                sub_k0[n_sub] = tw.k0;
                ++n_sub;
            } else {
                gen_srcs[n_gen] = src;
                gen_tw[n_gen] = &tw;
                ++n_gen;
            }
        }
    }

    if (n_one == 0u && n_sub == 0u && n_gen == 0u) {
        std::memset(dst, 0, len);
        return;
    }
    if (n_gen == 0u) {
        formal_deriv_general_accum_sub_512(dst, len, one_srcs, n_one, sub_srcs, sub_k0, n_sub);
        return;
    }
    formal_deriv_general_accum_512(dst, len, one_srcs, n_one, sub_srcs, sub_k0, n_sub, gen_srcs, gen_tw, n_gen);
}

void sfence_x86() noexcept {
    _mm_sfence();
}


CHEETAH_NOINLINE void quotient_strip_byte_gfni(uint8_t* const dsts[4],
                              uint32_t num_dst,
                              const uint8_t* const* shards,
                              const uint32_t* dirty_slots,
                              const uint16_t dirty_off[4],
                              const uint16_t dirty_cnt[4],
                              const uint32_t* clean_slots,
                              const uint32_t* batch_off,
                              const uint8_t* batch_cnt,
                              const uint8_t* q_byte_col4,
                              uint32_t num_batches,
                              size_t sub,
                              size_t slen) noexcept {
    if (num_dst == 0u || num_dst > 4u || slen == 0u) return;

    for (uint32_t ei = 0u; ei < num_dst; ++ei) {
        uint8_t* dp = dsts[ei] + sub;
        const uint32_t dcnt = dirty_cnt[ei];
        if (dcnt == 0u) {
            std::memset(dp, 0, slen);
            continue;
        }
        const uint32_t base_d = dirty_off[ei];
        for (uint32_t p = 0u; p < dcnt; p += 16u) {
            const uint32_t c = ((dcnt - p) < 16u) ? (dcnt - p) : 16u;
            const uint8_t* sb[16];
            for (uint32_t k = 0u; k < c; ++k) sb[k] = shards[dirty_slots[base_d + p + k]] + sub;
            for (size_t off = 0u; off < slen; off += 64u) {
                const uint8_t* const* sbp = sb;
                CHEETAH_ASM_KEEP("+r"(sbp));
                __m512i u = loadu512(sbp[0] + off);
                uint32_t k = 1u;
                for (; k + 1u < c; k += 2u) {
                    u = xor3_512(u, loadu512(sbp[k] + off), loadu512(sbp[k + 1u] + off));
                }
                if (k < c) u = _mm512_xor_si512(u, loadu512(sbp[k] + off));
                if (p == 0u) storeu512(dp + off, u);
                else storeu512(dp + off, _mm512_xor_si512(loadu512(dp + off), u));
            }
        }
    }

    uint8_t* const d0 = dsts[0] + sub;
    uint8_t* const d1 = (num_dst > 1u) ? (dsts[1] + sub) : nullptr;
    uint8_t* const d2 = (num_dst > 2u) ? (dsts[2] + sub) : nullptr;
    uint8_t* const d3 = (num_dst > 3u) ? (dsts[3] + sub) : nullptr;

    for (uint32_t b = 0u; b < num_batches; ++b) {
        const uint32_t cnt = batch_cnt[b];
        const uint32_t boff = batch_off[b];
        const uint8_t* fb[32];
        for (uint32_t k = 0u; k < cnt; ++k) fb[k] = shards[clean_slots[boff + k]] + sub;
        const uint8_t* qb = q_byte_col4 + static_cast<size_t>(b) * 4u;

        const __m512i m0 = bcast_u8_512(qb[0]);
        const __m512i m1 = (num_dst > 1u) ? bcast_u8_512(qb[1]) : _mm512_setzero_si512();
        const __m512i m2 = (num_dst > 2u) ? bcast_u8_512(qb[2]) : _mm512_setzero_si512();
        const __m512i m3 = (num_dst > 3u) ? bcast_u8_512(qb[3]) : _mm512_setzero_si512();

        const size_t slen128 = slen & ~size_t{127u};
        size_t off = 0u;
        for (; off < slen128; off += 128u) {
            const uint8_t* const* fbp = fb;
            CHEETAH_ASM_KEEP("+r"(fbp));
            __m512i fa = loadu512(fbp[0] + off);
            __m512i fbv = loadu512(fbp[0] + off + 64u);
            uint32_t k = 1u;
            for (; k + 1u < cnt; k += 2u) {
                fa = xor3_512(fa, loadu512(fbp[k] + off), loadu512(fbp[k + 1u] + off));
                fbv = xor3_512(fbv, loadu512(fbp[k] + off + 64u), loadu512(fbp[k + 1u] + off + 64u));
            }
            if (k < cnt) {
                fa = _mm512_xor_si512(fa, loadu512(fbp[k] + off));
                fbv = _mm512_xor_si512(fbv, loadu512(fbp[k] + off + 64u));
            }

            storeu512(d0 + off, _mm512_xor_si512(loadu512(d0 + off), gf256_mul_m512(fa, m0)));
            storeu512(d0 + off + 64u, _mm512_xor_si512(loadu512(d0 + off + 64u), gf256_mul_m512(fbv, m0)));
            if (num_dst > 1u) {
                storeu512(d1 + off, _mm512_xor_si512(loadu512(d1 + off), gf256_mul_m512(fa, m1)));
                storeu512(d1 + off + 64u, _mm512_xor_si512(loadu512(d1 + off + 64u), gf256_mul_m512(fbv, m1)));
            }
            if (num_dst > 2u) {
                storeu512(d2 + off, _mm512_xor_si512(loadu512(d2 + off), gf256_mul_m512(fa, m2)));
                storeu512(d2 + off + 64u, _mm512_xor_si512(loadu512(d2 + off + 64u), gf256_mul_m512(fbv, m2)));
            }
            if (num_dst > 3u) {
                storeu512(d3 + off, _mm512_xor_si512(loadu512(d3 + off), gf256_mul_m512(fa, m3)));
                storeu512(d3 + off + 64u, _mm512_xor_si512(loadu512(d3 + off + 64u), gf256_mul_m512(fbv, m3)));
            }
        }
        if (off < slen) {
            const uint8_t* const* fbp = fb;
            CHEETAH_ASM_KEEP("+r"(fbp));
            __m512i f = loadu512(fbp[0] + off);
            uint32_t k = 1u;
            for (; k + 1u < cnt; k += 2u) {
                f = xor3_512(f, loadu512(fbp[k] + off), loadu512(fbp[k + 1u] + off));
            }
            if (k < cnt) f = _mm512_xor_si512(f, loadu512(fbp[k] + off));

            storeu512(d0 + off, _mm512_xor_si512(loadu512(d0 + off), gf256_mul_m512(f, m0)));
            if (num_dst > 1u) {
                storeu512(d1 + off, _mm512_xor_si512(loadu512(d1 + off), gf256_mul_m512(f, m1)));
            }
            if (num_dst > 2u) {
                storeu512(d2 + off, _mm512_xor_si512(loadu512(d2 + off), gf256_mul_m512(f, m2)));
            }
            if (num_dst > 3u) {
                storeu512(d3 + off, _mm512_xor_si512(loadu512(d3 + off), gf256_mul_m512(f, m3)));
            }
        }
    }
}

void quotient_strip_tower_gfni(uint8_t* const dsts[4],
                               uint32_t num_dst,
                               const uint8_t* const* shards,
                               const uint32_t* dirty_slots,
                               const uint16_t dirty_off[4],
                               const uint16_t dirty_cnt[4],
                               const uint32_t* clean_slots,
                               const uint32_t* batch_off,
                               const uint8_t* batch_cnt,
                               const TowerTwiddle* q_tw_col4,
                               uint32_t num_batches,
                               size_t sub,
                               size_t slen) noexcept {
    if (num_dst == 0u || num_dst > 4u || slen == 0u) return;

    const size_t slen128 = slen & ~size_t{127u};
    const bool has_tail64 = ((slen & size_t{64u}) != 0u);

    // Step 1: Dirty sibling XOR-fold (keep internal 128B-planar if num_batches > 0!).
    for (uint32_t ei = 0u; ei < num_dst; ++ei) {
        uint8_t* dp = dsts[ei] + sub;
        const uint32_t dcnt = dirty_cnt[ei];
        if (dcnt == 0u) {
            std::memset(dp, 0, slen);
            continue;
        }
        const uint32_t base_d = dirty_off[ei];
        for (uint32_t p = 0u; p < dcnt; p += 16u) {
            const uint32_t c = ((dcnt - p) < 16u) ? (dcnt - p) : 16u;
            const bool is_last_dirty = (p + c >= dcnt);
            const uint8_t* sb[16];
            for (uint32_t k = 0u; k < c; ++k) sb[k] = shards[dirty_slots[base_d + p + k]] + sub;

            for (size_t off = 0u; off < slen128; off += 128u) {
                const uint8_t* const* sbp = sb;
                CHEETAH_ASM_KEEP("+r"(sbp));
                __m512i u0 = loadu512(sbp[0] + off);
                __m512i u1 = loadu512(sbp[0] + off + 64u);
                uint32_t k = 1u;
                for (; k + 1u < c; k += 2u) {
                    u0 = xor3_512(u0, loadu512(sbp[k] + off), loadu512(sbp[k + 1u] + off));
                    u1 = xor3_512(u1, loadu512(sbp[k] + off + 64u), loadu512(sbp[k + 1u] + off + 64u));
                }
                if (k < c) {
                    u0 = _mm512_xor_si512(u0, loadu512(sbp[k] + off));
                    u1 = _mm512_xor_si512(u1, loadu512(sbp[k] + off + 64u));
                }
                PlanarVec64 pv{_mm512_shuffle_i64x2(u0, u1, 0x44),
                               _mm512_shuffle_i64x2(u0, u1, 0xEE)};
                if (p > 0u) {
                    pv.lo = _mm512_xor_si512(pv.lo, loadu512(dp + off));
                    pv.hi = _mm512_xor_si512(pv.hi, loadu512(dp + off + 64u));
                }
                if (num_batches == 0u && is_last_dirty) {
                    store_planar_128B(dp + off, pv);
                } else {
                    storeu512(dp + off, pv.lo);
                    storeu512(dp + off + 64u, pv.hi);
                }
            }
            if (has_tail64) {
                const uint8_t* const* sbp = sb;
                CHEETAH_ASM_KEEP("+r"(sbp));
                __m512i u = loadu512(sbp[0] + slen128);
                uint32_t k = 1u;
                for (; k + 1u < c; k += 2u) {
                    u = xor3_512(u, loadu512(sbp[k] + slen128), loadu512(sbp[k + 1u] + slen128));
                }
                if (k < c) u = _mm512_xor_si512(u, loadu512(sbp[k] + slen128));
                if (p == 0u) storeu512(dp + slen128, u);
                else storeu512(dp + slen128, _mm512_xor_si512(loadu512(dp + slen128), u));
            }
        }
    }

    uint8_t* dst_sub[4] = {
        dsts[0] + sub,
        (num_dst > 1u) ? (dsts[1] + sub) : nullptr,
        (num_dst > 2u) ? (dsts[2] + sub) : nullptr,
        (num_dst > 3u) ? (dsts[3] + sub) : nullptr,
    };

    for (uint32_t b = 0u; b < num_batches; ++b) {
        const uint32_t cnt = batch_cnt[b];
        const bool is_last = (b + 1u == num_batches);
        const uint32_t boff = batch_off[b];
        const uint8_t* fb[32];
        for (uint32_t k = 0u; k < cnt; ++k) fb[k] = shards[clean_slots[boff + k]] + sub;
        const TowerTwiddle* tw = q_tw_col4 + static_cast<size_t>(b) * 4u;

        for (size_t off = 0u; off < slen128; off += 128u) {
            const uint8_t* const* fbp = fb;
            CHEETAH_ASM_KEEP("+r"(fbp));
            __m512i f0 = loadu512(fbp[0] + off);
            __m512i f1 = loadu512(fbp[0] + off + 64u);
            uint32_t k = 1u;
            for (; k + 1u < cnt; k += 2u) {
                f0 = xor3_512(f0, loadu512(fbp[k] + off), loadu512(fbp[k + 1u] + off));
                f1 = xor3_512(f1, loadu512(fbp[k] + off + 64u), loadu512(fbp[k + 1u] + off + 64u));
            }
            if (k < cnt) {
                f0 = _mm512_xor_si512(f0, loadu512(fbp[k] + off));
                f1 = _mm512_xor_si512(f1, loadu512(fbp[k] + off + 64u));
            }
            const PlanarVec64 x{_mm512_shuffle_i64x2(f0, f1, 0x44),
                                _mm512_shuffle_i64x2(f0, f1, 0xEE)};
            const __m512i sx = _mm512_xor_si512(x.lo, x.hi);

            uint8_t* const* dp_arr = dst_sub;
            const TowerTwiddle* twp = tw;
            CHEETAH_ASM_KEEP("+r"(dp_arr), "+r"(twp));
            for (uint32_t ei = 0u; ei < num_dst; ++ei) {
                uint8_t* dp = dp_arr[ei] + off;
                PlanarVec64 a{loadu512(dp), loadu512(dp + 64u)};
                const TowerTwiddle te = twp[ei];
                tower_mul_xor_presum_512(a, x, sx, bcast_u8_512(te.k0),
                                         bcast_u8_512(te.k1), bcast_u8_512(te.k2));
                if (!is_last) {
                    storeu512(dp, a.lo);
                    storeu512(dp + 64u, a.hi);
                } else {
                    store_planar_128B(dp, a);
                }
            }
        }

        if (has_tail64) {
            const uint8_t* const* fbp = fb;
            CHEETAH_ASM_KEEP("+r"(fbp));
            __m256i xlo = loadu256(fbp[0] + slen128);
            __m256i xhi = loadu256(fbp[0] + slen128 + 32u);
            for (uint32_t k = 1u; k < cnt; ++k) {
                xlo = _mm256_xor_si256(xlo, loadu256(fbp[k] + slen128));
                xhi = _mm256_xor_si256(xhi, loadu256(fbp[k] + slen128 + 32u));
            }
            const PlanarVec32 x{xlo, xhi};
            const __m256i sx = _mm256_xor_si256(x.lo, x.hi);
            for (uint32_t ei = 0u; ei < num_dst; ++ei) {
                uint8_t* dp = dst_sub[ei] + slen128;
                PlanarVec32 a{loadu256(dp), loadu256(dp + 32u)};
                const TowerTwiddle te = tw[ei];
                tower_mul_xor_presum_256(a, x, sx, gf256_mulmat_256(te.k0),
                                         gf256_mulmat_256(te.k1), gf256_mulmat_256(te.k2));
                storeu256(dp, a.lo);
                storeu256(dp + 32u, a.hi);
            }
        }
    }
}

}  // namespace cheetah_core::r2b_avx512_gfni

#endif  // defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))
