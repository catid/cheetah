// Strictly pure-POD AVX2 + VEX GFNI leaf kernels for Regime 2B (Tower LCH-AFFT).
// ZERO STL containers/templates -> ZERO COMDAT symbol poisoning across baseline TUs!

#if defined(__x86_64__) || defined(_M_X64)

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

namespace cheetah_core::r2b_gfni {

namespace {

constexpr uint32_t kModulus16 = 65535u;

inline uint32_t ctz32_leaf(uint32_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctz(x));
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

inline uint32_t log2_pow2_u32(uint32_t x) noexcept {
    uint32_t k = 0;
    while (x > 1u) { x >>= 1u; ++k; }
    return k;
}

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

inline __m256i canon_mod_65535_vec(__m256i v, __m256i all_ones) noexcept {
    return _mm256_andnot_si256(_mm256_cmpeq_epi16(v, all_ones), v);
}

inline __m128i canon_mod_65535_128(__m128i v, __m128i all_ones) noexcept {
    return _mm_andnot_si128(_mm_cmpeq_epi16(v, all_ones), v);
}

inline uint16_t mul_mod_65535(uint16_t a, uint16_t b) noexcept {
    const uint32_t p = static_cast<uint32_t>(a) * static_cast<uint32_t>(b);
    uint32_t t = (p & 0xFFFFu) + (p >> 16);
    t = (t & 0xFFFFu) + (t >> 16);
    if (t >= kModulus16) t -= kModulus16;
    return static_cast<uint16_t>(t);
}

inline __m256i add_mod_65535_vec(__m256i a, __m256i b, __m256i all_ones) noexcept {
    const __m256i s = _mm256_add_epi16(a, b);
    const __m256i ge = _mm256_cmpeq_epi16(_mm256_adds_epu16(a, b), all_ones);
    return _mm256_sub_epi16(s, ge);
}

inline __m256i sub_mod_65535_vec(__m256i a, __m256i b, __m256i one) noexcept {
    const __m256i d = _mm256_sub_epi16(a, b);
    const __m256i bor = _mm256_min_epu16(_mm256_subs_epu16(b, a), one);
    return _mm256_sub_epi16(d, bor);
}

inline void fwht_bfly_mod65535_vec(__m256i& a, __m256i& b,
                                   __m256i all_ones, __m256i one) noexcept {
    const __m256i add_out = add_mod_65535_vec(a, b, all_ones);
    const __m256i sub_out = sub_mod_65535_vec(a, b, one);
    a = add_out;
    b = sub_out;
}

inline void fwht_bfly_mod65535_128(__m128i& a, __m128i& b,
                                   __m128i all_ones, __m128i one) noexcept {
    const __m128i s = _mm_add_epi16(a, b);
    const __m128i ge = _mm_cmpeq_epi16(_mm_adds_epu16(a, b), all_ones);
    const __m128i add_out = _mm_sub_epi16(s, ge);
    const __m128i d = _mm_sub_epi16(a, b);
    const __m128i bor = _mm_min_epu16(_mm_subs_epu16(b, a), one);
    const __m128i sub_out = _mm_sub_epi16(d, bor);
    a = add_out;
    b = sub_out;
}

// Fused 5-stage (dist = 1, 2, 4, 8, 16) exact canonical mod-65535 FWHT on 32 u16 lanes.
// Peak live YMMs: 10 (0 spills under GCC & Clang!).
inline void fwht_r32_fused_mod65535(__m256i& v0, __m256i& v1,
                                    __m256i shuf, __m256i all_ones, __m256i one) noexcept {
    // Stage dist = 1
    __m256i p0 = _mm256_shuffle_epi8(v0, shuf);
    __m256i p1 = _mm256_shuffle_epi8(v1, shuf);
    __m256i a = _mm256_unpacklo_epi64(p0, p1);
    __m256i b = _mm256_unpackhi_epi64(p0, p1);
    fwht_bfly_mod65535_vec(a, b, all_ones, one);

    // Stage dist = 2
    p0 = _mm256_shuffle_epi8(a, shuf);
    p1 = _mm256_shuffle_epi8(b, shuf);
    a = _mm256_unpacklo_epi64(p0, p1);
    b = _mm256_unpackhi_epi64(p0, p1);
    fwht_bfly_mod65535_vec(a, b, all_ones, one);

    // Stage dist = 4
    p0 = _mm256_shuffle_epi8(a, shuf);
    p1 = _mm256_shuffle_epi8(b, shuf);
    a = _mm256_unpacklo_epi64(p0, p1);
    b = _mm256_unpackhi_epi64(p0, p1);
    fwht_bfly_mod65535_vec(a, b, all_ones, one);

    // Unshuffle back to canonical order [0..15], [16..31]
    p0 = _mm256_shuffle_epi8(a, shuf);
    p1 = _mm256_shuffle_epi8(b, shuf);
    v0 = _mm256_unpacklo_epi64(p0, p1);
    v1 = _mm256_unpackhi_epi64(p0, p1);

    // Stage dist = 8 (cross-128-bit lane within 16-word blocks)
    __m256i t0 = _mm256_permute2x128_si256(v0, v1, 0x20);
    __m256i t1 = _mm256_permute2x128_si256(v0, v1, 0x31);
    fwht_bfly_mod65535_vec(t0, t1, all_ones, one);
    v0 = _mm256_permute2x128_si256(t0, t1, 0x20);
    v1 = _mm256_permute2x128_si256(t0, t1, 0x31);

    // Stage dist = 16
    fwht_bfly_mod65535_vec(v0, v1, all_ones, one);
}

inline void fwht_stages_from_32(uint16_t* data, uint32_t n, uint32_t start_dist,
                                __m256i all_ones, __m256i one) noexcept {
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
            for (uint32_t j = 0u; j < d1; j += 16u) {
                __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j));
                __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j));
                __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + j));
                __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + j));
                fwht_bfly_mod65535_vec(a, b, all_ones, one);
                fwht_bfly_mod65535_vec(c, d, all_ones, one);
                fwht_bfly_mod65535_vec(a, c, all_ones, one);
                fwht_bfly_mod65535_vec(b, d, all_ones, one);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j), a);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j), b);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + j), c);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + j), d);
            }
        }
    }
    for (; dist < n; dist <<= 1u) {
        const uint32_t step = dist << 1u;
        for (uint32_t base = 0u; base < n; base += step) {
            uint16_t* pa = data + base;
            uint16_t* pb = pa + dist;
            for (uint32_t j = 0u; j < dist; j += 16u) {
                __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + j));
                __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + j));
                fwht_bfly_mod65535_vec(a, b, all_ones, one);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(pa + j), a);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(pb + j), b);
            }
        }
    }
}

alignas(32) constexpr uint8_t kXorWordShuf[8][32] = {
    { 0,1,  2,3,  4,5,  6,7,  8,9, 10,11, 12,13, 14,15,  0,1,  2,3,  4,5,  6,7,  8,9, 10,11, 12,13, 14,15},
    { 2,3,  0,1,  6,7,  4,5, 10,11, 8,9, 14,15, 12,13,  2,3,  0,1,  6,7,  4,5, 10,11, 8,9, 14,15, 12,13},
    { 4,5,  6,7,  0,1,  2,3, 12,13,14,15, 8,9, 10,11,  4,5,  6,7,  0,1,  2,3, 12,13,14,15, 8,9, 10,11},
    { 6,7,  4,5,  2,3,  0,1, 14,15,12,13,10,11,  8,9,  6,7,  4,5,  2,3,  0,1, 14,15,12,13,10,11,  8,9},
    { 8,9, 10,11,12,13,14,15, 0,1,  2,3,  4,5,  6,7,   8,9, 10,11,12,13,14,15, 0,1,  2,3,  4,5,  6,7},
    {10,11, 8,9, 14,15,12,13, 2,3,  0,1,  6,7,  4,5,  10,11, 8,9, 14,15,12,13, 2,3,  0,1,  6,7,  4,5},
    {12,13,14,15, 8,9, 10,11, 4,5,  6,7,  0,1,  2,3,  12,13,14,15, 8,9, 10,11, 4,5,  6,7,  0,1,  2,3},
    {14,15,12,13,10,11, 8,9,  6,7,  4,5,  2,3,  0,1,  14,15,12,13,10,11, 8,9,  6,7,  4,5,  2,3,  0,1},
};

}  // namespace

// Full-stage (dist = 1..n/2) spill-free VEX AVX2 mod-65535 FWHT with fused dist=1..16
// and 4096-element (8 KiB) L1d cache blocking!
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
        const __m128i shuf128 = _mm_setr_epi8(0,1, 4,5, 8,9, 12,13, 2,3, 6,7, 10,11, 14,15);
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

    const __m256i all_ones = _mm256_set1_epi16(-1);
    const __m256i one = _mm256_set1_epi16(1);
    const __m256i shuf = _mm256_setr_epi8(
        0,1, 4,5, 8,9, 12,13, 2,3, 6,7, 10,11, 14,15,
        0,1, 4,5, 8,9, 12,13, 2,3, 6,7, 10,11, 14,15);
    const uint32_t tile_n = (n < 4096u) ? n : 4096u;
    for (uint32_t t_base = 0; t_base < n; t_base += tile_n) {
        uint16_t* tile = data + t_base;
        for (uint32_t base = 0; base < tile_n; base += 32u) {
            __m256i v0 = canon_mod_65535_vec(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + base)), all_ones);
            __m256i v1 = canon_mod_65535_vec(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + base + 16u)), all_ones);
            fwht_r32_fused_mod65535(v0, v1, shuf, all_ones, one);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(tile + base), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(tile + base + 16u), v1);
        }
        if (tile_n > 32u) {
            fwht_stages_from_32(tile, tile_n, 32u, all_ones, one);
        }
    }
    if (n > tile_n) {
        fwht_stages_from_32(data, n, tile_n, all_ones, one);
    }
}

// Sparse-pruned u8-mask -> u16 forward FWHT (skips zero 32B chunks & zero 4096-pt L1d tiles!).
CHEETAH_NOINLINE void fwht_mod_65535_from_u8_avx2(const uint8_t* __restrict erased,
                                                  uint16_t* __restrict dst,
                                                  uint32_t n) noexcept {
    if (n == 0u) return;
    if (n < 32u) {
        for (uint32_t i = 0; i < n; ++i) dst[i] = (erased[i] != 0u) ? uint16_t{1} : uint16_t{0};
        fwht_mod_65535_avx2(dst, n);
        return;
    }
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one_u8 = _mm256_set1_epi8(1);
    const __m256i all_ones = _mm256_set1_epi16(-1);
    const __m256i one = _mm256_set1_epi16(1);
    const __m256i shuf = _mm256_setr_epi8(
        0,1, 4,5, 8,9, 12,13, 2,3, 6,7, 10,11, 14,15,
        0,1, 4,5, 8,9, 12,13, 2,3, 6,7, 10,11, 14,15);
    const uint32_t tile_n = (n < 4096u) ? n : 4096u;
    uint64_t nz_mask = 0u;
    uint32_t t_idx = 0u;
    for (uint32_t t_base = 0; t_base < n; t_base += tile_n, ++t_idx) {
        uint16_t* tile = dst + t_base;
        bool any_nz = false;
        for (uint32_t base = 0; base < tile_n; base += 32u) {
            const __m256i e = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(erased + t_base + base));
            if (_mm256_testz_si256(e, e)) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(tile + base), zero);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(tile + base + 16u), zero);
            } else {
                any_nz = true;
                const __m256i e1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(e, zero), one_u8);
                __m256i v0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(e1));
                __m256i v1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(e1, 1));
                fwht_r32_fused_mod65535(v0, v1, shuf, all_ones, one);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(tile + base), v0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(tile + base + 16u), v1);
            }
        }
        if (any_nz) {
            if (t_idx < 64u) {
                nz_mask |= (uint64_t{1} << t_idx);
            }
            if (tile_n > 32u) {
                fwht_stages_from_32(tile, tile_n, 32u, all_ones, one);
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
                    for (uint32_t j = 0; j < dist; j += 16u) {
                        __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + j));
                        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + j));
                        fwht_bfly_mod65535_vec(a, b, all_ones, one);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(pa + j), a);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(pb + j), b);
                    }
                    nz_mask |= (span_mask << base_tile);
                }
            }
        } else {
            fwht_stages_from_32(dst, n, tile_n, all_ones, one);
        }
    }
}

// 16-lane exact pointwise mod-65535 multiplication (6 ops/vector, 6 YMMs live, 0 spills!).
CHEETAH_NOINLINE void mul_mod_65535_array_avx2(uint16_t* __restrict dst,
                                               const uint16_t* __restrict rhs,
                                               uint32_t n) noexcept {
    const __m256i all_ones = _mm256_set1_epi16(-1);
    uint32_t i = 0;
    for (; i + 16u <= n; i += 16u) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + i));
        const __m256i lo = _mm256_mullo_epi16(a, b);
        const __m256i hi = _mm256_mulhi_epu16(a, b);
        const __m256i lo_red = _mm256_andnot_si256(_mm256_cmpeq_epi16(lo, all_ones), lo);
        const __m256i s = _mm256_add_epi16(lo_red, hi);
        const __m256i ge = _mm256_cmpeq_epi16(_mm256_adds_epu16(lo_red, hi), all_ones);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_sub_epi16(s, ge));
    }
    for (; i < n; ++i) {
        dst[i] = mul_mod_65535(dst[i], rhs[i]);
    }
}

// Vectorized direct XOR-log sum: dst[i] (+)= sum_{e} subspace_log[i ^ e] mod 65535.
// Single memory pass over dst[0..out_len-1]; handles arbitrary out_len & raw 0xFFFF!
CHEETAH_NOINLINE void add_subspace_log_xor_avx2(uint16_t* __restrict dst,
                                                const uint16_t* __restrict subspace_log,
                                                uint32_t out_len,
                                                const uint32_t* __restrict erasures,
                                                uint32_t num_e,
                                                bool init_zero) noexcept {
    const __m256i all_ones = _mm256_set1_epi16(-1);
    uint32_t base = 0u;
    for (; base + 16u <= out_len; base += 16u) {
        __m256i acc = init_zero
            ? _mm256_setzero_si256()
            : canon_mod_65535_vec(
                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + base)), all_ones);
        for (uint32_t m = 0; m < num_e; ++m) {
            const uint32_t e = erasures[m];
            const uint32_t e_hi = e & ~15u;
            const uint32_t e_lo = e & 15u;
            __m256i v = canon_mod_65535_vec(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(subspace_log + (base ^ e_hi))),
                all_ones);
            if ((e_lo & 8u) != 0u) {
                v = _mm256_permute2x128_si256(v, v, 0x01);
            }
            if ((e_lo & 7u) != 0u) {
                const __m256i sh = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(kXorWordShuf[e_lo & 7u]));
                v = _mm256_shuffle_epi8(v, sh);
            }
            acc = add_mod_65535_vec(acc, v, all_ones);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + base), acc);
    }
    for (uint32_t i = base; i < out_len; ++i) {
        uint32_t acc = init_zero ? 0u : canon_mod_65535_s(dst[i]);
        for (uint32_t m = 0; m < num_e; ++m) {
            acc = add_mod_65535_s(acc, subspace_log[i ^ erasures[m]]);
        }
        dst[i] = static_cast<uint16_t>(acc);
    }
}

// Vectorized signed XOR-log sum: dst[i] (+)= sum_{pos} log[(base_offset+i)^p] - sum_{neg} log[(base_offset+i)^q] mod 65535.
// Handles arbitrary base_offset, arbitrary out_len, and raw 0xFFFF inputs cleanly!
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
    const __m256i all_ones = _mm256_set1_epi16(-1);
    const __m256i one = _mm256_set1_epi16(1);
    for (; i + 16u <= out_len; i += 16u) {
        const uint32_t gbase = base_offset + i;
        __m256i acc = init_zero
            ? _mm256_setzero_si256()
            : canon_mod_65535_vec(
                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), all_ones);
        for (uint32_t m = 0; m < num_pos; ++m) {
            const uint32_t e = pos_e[m];
            const uint32_t e_hi = e & ~15u;
            const uint32_t e_lo = e & 15u;
            __m256i v = canon_mod_65535_vec(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(subspace_log + (gbase ^ e_hi))),
                all_ones);
            if ((e_lo & 8u) != 0u) v = _mm256_permute2x128_si256(v, v, 0x01);
            if ((e_lo & 7u) != 0u) {
                v = _mm256_shuffle_epi8(v, _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(kXorWordShuf[e_lo & 7u])));
            }
            acc = add_mod_65535_vec(acc, v, all_ones);
        }
        for (uint32_t m = 0; m < num_neg; ++m) {
            const uint32_t e = neg_e[m];
            const uint32_t e_hi = e & ~15u;
            const uint32_t e_lo = e & 15u;
            __m256i v = canon_mod_65535_vec(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(subspace_log + (gbase ^ e_hi))),
                all_ones);
            if ((e_lo & 8u) != 0u) v = _mm256_permute2x128_si256(v, v, 0x01);
            if ((e_lo & 7u) != 0u) {
                v = _mm256_shuffle_epi8(v, _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(kXorWordShuf[e_lo & 7u])));
            }
            acc = sub_mod_65535_vec(acc, v, one);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), acc);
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

// Broadcast-store or mod-65535 add coset_const[j] across dst[j*coset_size .. (j+1)*coset_size-1].
// Handles arbitrary coset_size and canonicalizes raw 0xFFFF inputs cleanly!
CHEETAH_NOINLINE void splat_coset_consts_avx2(uint16_t* __restrict dst,
                                              const uint16_t* __restrict coset_const,
                                              uint32_t num_cosets,
                                              uint32_t coset_size,
                                              bool add_to_dst) noexcept {
    const __m256i all_ones = _mm256_set1_epi16(-1);
    if (!add_to_dst) {
        for (uint32_t j = 0; j < num_cosets; ++j) {
            const uint16_t cv = canon_mod_65535_s(coset_const[j]);
            const __m256i c = _mm256_set1_epi16(static_cast<short>(cv));
            uint16_t* p = dst + static_cast<size_t>(j) * coset_size;
            uint32_t u = 0u;
            for (; u + 16u <= coset_size; u += 16u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + u), c);
            }
            for (; u < coset_size; ++u) {
                p[u] = cv;
            }
        }
    } else {
        for (uint32_t j = 0; j < num_cosets; ++j) {
            const uint16_t cv = canon_mod_65535_s(coset_const[j]);
            const __m256i c = _mm256_set1_epi16(static_cast<short>(cv));
            uint16_t* p = dst + static_cast<size_t>(j) * coset_size;
            uint32_t u = 0u;
            for (; u + 16u <= coset_size; u += 16u) {
                const __m256i v = canon_mod_65535_vec(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + u)), all_ones);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + u), add_mod_65535_vec(v, c, all_ones));
            }
            for (; u < coset_size; ++u) {
                p[u] = add_mod_65535_s(p[u], cv);
            }
        }
    }
}

// Fast AVX2 popcount scan of erased[0..n_par-1] in 32-byte cosets (n_par >= 32, power of 2).
// Returns total erasure count and fills coset_counts[0 .. n_par/32 - 1] in [0, 32].
CHEETAH_NOINLINE uint32_t scan_erased_cosets32_avx2(const uint8_t* __restrict erased,
                                                    uint32_t n_par,
                                                    uint8_t* __restrict coset_counts) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    const uint32_t num_cosets = n_par >> 5u;
    uint32_t total = 0u;
    for (uint32_t c = 0; c < num_cosets; ++c) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(erased + (c << 5u)));
        const uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, zero)));
        const uint32_t nz = 32u - static_cast<uint32_t>(_mm_popcnt_u32(m));
        coset_counts[c] = static_cast<uint8_t>(nz);
        total += nz;
    }
    return total;
}

// Branch-free AVX2 nonzero-byte count + optional last nonzero index (0..len-1).
CHEETAH_NOINLINE uint32_t count_nonzero_u8_avx2(const uint8_t* __restrict mask,
                                                uint32_t len,
                                                uint32_t* __restrict out_last_idx) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    uint32_t total = 0u;
    uint32_t last_idx = 0u;
    uint32_t i = 0u;
    for (; i + 32u <= len; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mask + i));
        const uint32_t nz_mask = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, zero)));
        if (nz_mask != 0u) {
            total += static_cast<uint32_t>(_mm_popcnt_u32(nz_mask));
            if (out_last_idx != nullptr) {
                last_idx = i + bsr32_leaf(nz_mask);
            }
        }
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

// Branch-free 32-byte AVX2 extraction of all indices i in [0, len) with mask[i] != 0.
CHEETAH_NOINLINE uint32_t extract_erased_u32_avx2(const uint8_t* __restrict mask,
                                                  uint32_t len,
                                                  uint32_t* __restrict out_idx) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    uint32_t cnt = 0u;
    uint32_t i = 0u;
    for (; i + 32u <= len; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mask + i));
        uint32_t m = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, zero)));
        while (m != 0u) {
            out_idx[cnt++] = i + ctz32_leaf(m);
            m &= (m - 1u);
        }
    }
    for (; i < len; ++i) {
        if (mask[i] != 0u) out_idx[cnt++] = i;
    }
    return cnt;
}

// 32-coset-wide VEX GFNI LCH-FFT evaluator for Tang-Han-Chen (arXiv:2611.39008) polynomial bridge.
// Evaluates novel-basis poly[0..B-1] (B = 1<<tau, 4 <= tau <= 9) on `num_cosets` (1..32) arbitrary
// cosets simultaneously in planar [B][32] layout (out_lo, out_hi).
// Pure-GF(2^8) subfield stages use 2 vgf2p8mulb/32 butterflies (6 YMMs); general tower stages
// use 4 vgf2p8mulb/32 butterflies (12 YMMs, 0 spills!).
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
    const auto t_iso = [](uint8_t x) noexcept -> uint8_t {
        return gf256_affine_eval_scalar(x, kPascalIso11B11D, 0u);
    };
    const uint32_t B = uint32_t{1} << tau;
    for (uint32_t u = 0; u < B; ++u) {
        const uint16_t v = poly[u];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_lo + u * 32u),
                            _mm256_set1_epi8(static_cast<char>(t_iso(static_cast<uint8_t>(v & 0xFFu)))));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_hi + u * 32u),
                            _mm256_set1_epi8(static_cast<char>(t_iso(static_cast<uint8_t>(v >> 8u)))));
    }
    if (lead_s_vals != nullptr) {
        for (uint32_t l = 0; l < num_cosets; ++l) {
            const uint16_t sv = lead_s_vals[l];
            out_lo[l] ^= t_iso(static_cast<uint8_t>(sv & 0xFFu));
            out_hi[l] ^= t_iso(static_cast<uint8_t>(sv >> 8u));
        }
    }

    const __m256i valpha = _mm256_set1_epi8(static_cast<char>(t_iso(alpha)));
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
            wc_lo_arr[l] = t_iso(static_cast<uint8_t>(tw0 & 0xFFu));
            wc_hi_arr[l] = t_iso(static_cast<uint8_t>(tw0 >> 8u));
        }
        const __m256i wc_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc_lo_arr));
        if ((subfield_stage_mask & (uint16_t{1u} << st)) != 0u) {
            for (uint32_t grp = 0; grp < num_grps; ++grp) {
                const uint8_t dlo = t_iso(static_cast<uint8_t>((tw_row[grp] ^ sg) & 0xFFu));
                const __m256i wl = _mm256_xor_si256(wc_lo, _mm256_set1_epi8(static_cast<char>(dlo)));
                const uint32_t r = grp * step;
                uint8_t* xlp = out_lo + r * 32u;
                uint8_t* xhp = out_hi + r * 32u;
                uint8_t* ylp = xlp + half * 32u;
                uint8_t* yhp = xhp + half * 32u;
                for (uint32_t off = 0; off < half; ++off) {
                    const __m256i xl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xlp + off * 32u));
                    const __m256i xh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xhp + off * 32u));
                    const __m256i yl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ylp + off * 32u));
                    const __m256i yh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yhp + off * 32u));
                    const __m256i nxl = _mm256_xor_si256(xl, _mm256_gf2p8mul_epi8(yl, wl));
                    const __m256i nxh = _mm256_xor_si256(xh, _mm256_gf2p8mul_epi8(yh, wl));
                    const __m256i nyl = _mm256_xor_si256(nxl, yl);
                    const __m256i nyh = _mm256_xor_si256(nxh, yh);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(xlp + off * 32u), nxl);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(xhp + off * 32u), nxh);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ylp + off * 32u), nyl);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(yhp + off * 32u), nyh);
                }
            }
        } else {
            const __m256i wc_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc_hi_arr));
            for (uint32_t grp = 0; grp < num_grps; ++grp) {
                const uint16_t d = static_cast<uint16_t>(tw_row[grp] ^ sg);
                const __m256i wl = _mm256_xor_si256(
                    wc_lo, _mm256_set1_epi8(static_cast<char>(t_iso(static_cast<uint8_t>(d & 0xFFu)))));
                const __m256i wh = _mm256_xor_si256(
                    wc_hi, _mm256_set1_epi8(static_cast<char>(t_iso(static_cast<uint8_t>(d >> 8u)))));
                const __m256i wlh = _mm256_xor_si256(wl, wh);
                const uint32_t r = grp * step;
                uint8_t* xlp = out_lo + r * 32u;
                uint8_t* xhp = out_hi + r * 32u;
                uint8_t* ylp = xlp + half * 32u;
                uint8_t* yhp = xhp + half * 32u;
                for (uint32_t off = 0; off < half; ++off) {
                    const __m256i xl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xlp + off * 32u));
                    const __m256i xh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xhp + off * 32u));
                    const __m256i yl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ylp + off * 32u));
                    const __m256i yh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yhp + off * 32u));
                    const __m256i p0 = _mm256_gf2p8mul_epi8(yl, wl);
                    const __m256i p1 = _mm256_gf2p8mul_epi8(yh, wh);
                    const __m256i p2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(yl, yh), wlh);
                    const __m256i ml = _mm256_xor_si256(p0, _mm256_gf2p8mul_epi8(p1, valpha));
                    const __m256i mh = _mm256_xor_si256(p0, p2);
                    const __m256i nxl = _mm256_xor_si256(xl, ml);
                    const __m256i nxh = _mm256_xor_si256(xh, mh);
                    const __m256i nyl = _mm256_xor_si256(nxl, yl);
                    const __m256i nyh = _mm256_xor_si256(nxh, yh);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(xlp + off * 32u), nxl);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(xhp + off * 32u), nxh);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ylp + off * 32u), nyl);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(yhp + off * 32u), nyh);
                }
            }
        }
    }
    const __m256i viso = _mm256_set1_epi64x(static_cast<long long>(kPascalIso11B11D));
    for (uint32_t u = 0; u < B; ++u) {
        auto* lo_p = reinterpret_cast<__m256i*>(out_lo + u * 32u);
        auto* hi_p = reinterpret_cast<__m256i*>(out_hi + u * 32u);
        _mm256_storeu_si256(lo_p, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(lo_p), viso, 0));
        _mm256_storeu_si256(hi_p, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(hi_p), viso, 0));
    }
}

namespace {

inline void transpose8x8_store_cols_u16(const __m256i r0, const __m256i r1,
                                        const __m256i r2, const __m256i r3,
                                        const __m256i r4, const __m256i r5,
                                        const __m256i r6, const __m256i r7,
                                        uint32_t col_base,
                                        uint32_t num_cosets,
                                        uint32_t coset_size,
                                        uint32_t u_base,
                                        const uint32_t* __restrict coset_ids,
                                        uint16_t* __restrict dst_vals) noexcept {
    auto store_pair = [&](__m256i col_vec, uint32_t c_off) noexcept {
        const uint32_t c_lo = col_base + c_off;
        if (c_lo < num_cosets) {
            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(dst_vals + static_cast<size_t>(coset_ids[c_lo]) * coset_size + u_base),
                _mm256_castsi256_si128(col_vec));
        }
        const uint32_t c_hi = col_base + 16u + c_off;
        if (c_hi < num_cosets) {
            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(dst_vals + static_cast<size_t>(coset_ids[c_hi]) * coset_size + u_base),
                _mm256_extracti128_si256(col_vec, 1));
        }
    };
    // Low 4 columns (c_off = 0..3) — keeps peak live YMMs <= 12 (0 spills!)
    {
        const __m256i t0 = _mm256_unpacklo_epi16(r0, r1);
        const __m256i t2 = _mm256_unpacklo_epi16(r2, r3);
        const __m256i t4 = _mm256_unpacklo_epi16(r4, r5);
        const __m256i t6 = _mm256_unpacklo_epi16(r6, r7);
        const __m256i s0 = _mm256_unpacklo_epi32(t0, t2);
        const __m256i s1 = _mm256_unpackhi_epi32(t0, t2);
        const __m256i s4 = _mm256_unpacklo_epi32(t4, t6);
        const __m256i s5 = _mm256_unpackhi_epi32(t4, t6);
        store_pair(_mm256_unpacklo_epi64(s0, s4), 0u);
        store_pair(_mm256_unpackhi_epi64(s0, s4), 1u);
        store_pair(_mm256_unpacklo_epi64(s1, s5), 2u);
        store_pair(_mm256_unpackhi_epi64(s1, s5), 3u);
    }
    // High 4 columns (c_off = 4..7)
    {
        const __m256i t1 = _mm256_unpackhi_epi16(r0, r1);
        const __m256i t3 = _mm256_unpackhi_epi16(r2, r3);
        const __m256i t5 = _mm256_unpackhi_epi16(r4, r5);
        const __m256i t7 = _mm256_unpackhi_epi16(r6, r7);
        const __m256i s2 = _mm256_unpacklo_epi32(t1, t3);
        const __m256i s3 = _mm256_unpackhi_epi32(t1, t3);
        const __m256i s6 = _mm256_unpacklo_epi32(t5, t7);
        const __m256i s7 = _mm256_unpackhi_epi32(t5, t7);
        store_pair(_mm256_unpacklo_epi64(s2, s6), 4u);
        store_pair(_mm256_unpackhi_epi64(s2, s6), 5u);
        store_pair(_mm256_unpacklo_epi64(s3, s7), 6u);
        store_pair(_mm256_unpackhi_epi64(s3, s7), 7u);
    }
}

}  // namespace

// Fast AVX2 8x8 transpose from planar [coset_size][32] bytes to packed u16 coset slices.
// Two separate L1d passes (0..7 & 16..23, then 8..15 & 24..31) guarantee 0 YMM spills on GCC & Clang!
CHEETAH_NOINLINE void transpose_cosets32_to_u16_avx2(const uint8_t* __restrict in_lo,
                                                     const uint8_t* __restrict in_hi,
                                                     uint32_t coset_size,
                                                     uint32_t num_cosets,
                                                     const uint32_t* __restrict coset_ids,
                                                     uint16_t* __restrict dst_vals) noexcept {
    // Pass 0: cosets 0..7 & 16..23
    for (uint32_t u = 0; u < coset_size; u += 8u) {
        const uint8_t* pl = in_lo + u * 32u;
        const uint8_t* ph = in_hi + u * 32u;
        const __m256i r0 = _mm256_unpacklo_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 0u * 32u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ph + 0u * 32u)));
        const __m256i r1 = _mm256_unpacklo_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 1u * 32u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ph + 1u * 32u)));
        const __m256i r2 = _mm256_unpacklo_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 2u * 32u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ph + 2u * 32u)));
        const __m256i r3 = _mm256_unpacklo_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 3u * 32u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ph + 3u * 32u)));
        const __m256i r4 = _mm256_unpacklo_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 4u * 32u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ph + 4u * 32u)));
        const __m256i r5 = _mm256_unpacklo_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 5u * 32u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ph + 5u * 32u)));
        const __m256i r6 = _mm256_unpacklo_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 6u * 32u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ph + 6u * 32u)));
        const __m256i r7 = _mm256_unpacklo_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 7u * 32u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ph + 7u * 32u)));
        transpose8x8_store_cols_u16(r0, r1, r2, r3, r4, r5, r6, r7,
                                    0u, num_cosets, coset_size, u, coset_ids, dst_vals);
    }
    // Pass 1: cosets 8..15 & 24..31 (only if num_cosets > 8!)
    if (num_cosets > 8u) {
        for (uint32_t u = 0; u < coset_size; u += 8u) {
            const uint8_t* pl = in_lo + u * 32u;
            const uint8_t* ph = in_hi + u * 32u;
            const __m256i r0 = _mm256_unpackhi_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 0u * 32u)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ph + 0u * 32u)));
            const __m256i r1 = _mm256_unpackhi_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 1u * 32u)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ph + 1u * 32u)));
            const __m256i r2 = _mm256_unpackhi_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 2u * 32u)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ph + 2u * 32u)));
            const __m256i r3 = _mm256_unpackhi_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 3u * 32u)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ph + 3u * 32u)));
            const __m256i r4 = _mm256_unpackhi_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 4u * 32u)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ph + 4u * 32u)));
            const __m256i r5 = _mm256_unpackhi_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 5u * 32u)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ph + 5u * 32u)));
            const __m256i r6 = _mm256_unpackhi_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 6u * 32u)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ph + 6u * 32u)));
            const __m256i r7 = _mm256_unpackhi_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 7u * 32u)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ph + 7u * 32u)));
            transpose8x8_store_cols_u16(r0, r1, r2, r3, r4, r5, r6, r7,
                                        8u, num_cosets, coset_size, u, coset_ids, dst_vals);
        }
    }
}

CHEETAH_NOINLINE void copy_mem_avx2(uint8_t* __restrict dst,
                                             const uint8_t* __restrict src,
                                             size_t bytes) noexcept {
    if (dst == src || bytes == 0) return;
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 96));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), v1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 64), v2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 96), v3);
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), v);
    }
}

CHEETAH_NOINLINE void store_mem_nt_avx2(uint8_t* __restrict dst,
                                                 const uint8_t* __restrict src,
                                                 size_t bytes) noexcept {
    if ((reinterpret_cast<uintptr_t>(dst) & 31u) != 0) {
        copy_mem_avx2(dst, src, bytes);
        return;
    }
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 64), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 96), v3);
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), v);
    }
}

namespace {

template <bool DoNt>
static CHEETAH_NOINLINE void scatter_strided_avx2_impl(uint8_t* __restrict dst,
                                                       const uint8_t* __restrict src,
                                                       uint32_t num_runs,
                                                       size_t run_bytes,
                                                       size_t run_stride) noexcept {
    constexpr uint32_t kPfDist = 6u;
    if constexpr (!DoNt) {
        const uint32_t prime = (num_runs < kPfDist) ? num_runs : kPfDist;
        for (uint32_t p = 0u; p < prime; ++p) {
            const uint8_t* pfp = dst + static_cast<size_t>(p) * run_stride;
            for (size_t off = 0u; off < run_bytes; off += 64u) {
                _mm_prefetch(reinterpret_cast<const char*>(pfp + off), _MM_HINT_T0);
            }
        }
    }
    for (uint32_t m = 0u; m < num_runs; ++m) {
        if constexpr (!DoNt) {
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
        for (; pos + 128u <= run_bytes; pos += 128u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos + 32u));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos + 64u));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos + 96u));
            if constexpr (DoNt) {
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dp + pos), v0);
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dp + pos + 32u), v1);
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dp + pos + 64u), v2);
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dp + pos + 96u), v3);
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos), v0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos + 32u), v1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos + 64u), v2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos + 96u), v3);
            }
        }
        for (; pos + 32u <= run_bytes; pos += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos));
            if constexpr (DoNt) {
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dp + pos), v);
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos), v);
            }
        }
        if constexpr (!DoNt) {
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
        for (; pos + 128u <= run_bytes; pos += 128u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos + 32u));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos + 64u));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos + 96u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos + 32u), v1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos + 64u), v2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos + 96u), v3);
        }
        for (; pos + 32u <= run_bytes; pos += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos), v);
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
    const bool do_nt = nt_store &&
                       ((reinterpret_cast<uintptr_t>(dst) & 31u) == 0u) &&
                       ((run_bytes & 31u) == 0u) &&
                       ((run_stride & 31u) == 0u);
    if (do_nt) {
        scatter_strided_avx2_impl<true>(dst, src, num_runs, run_bytes, run_stride);
    } else {
        scatter_strided_avx2_impl<false>(dst, src, num_runs, run_bytes, run_stride);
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
        for (; pos + 128u <= run_bytes; pos += 128u) {
            auto* dp = reinterpret_cast<__m256i*>(ap + pos);
            const auto* qp = reinterpret_cast<const __m256i*>(sp + pos);
            const __m256i d0 = _mm256_xor_si256(_mm256_loadu_si256(dp), _mm256_loadu_si256(qp));
            const __m256i d1 = _mm256_xor_si256(_mm256_loadu_si256(dp + 1), _mm256_loadu_si256(qp + 1));
            const __m256i d2 = _mm256_xor_si256(_mm256_loadu_si256(dp + 2), _mm256_loadu_si256(qp + 2));
            const __m256i d3 = _mm256_xor_si256(_mm256_loadu_si256(dp + 3), _mm256_loadu_si256(qp + 3));
            _mm256_storeu_si256(dp, d0);
            _mm256_storeu_si256(dp + 1, d1);
            _mm256_storeu_si256(dp + 2, d2);
            _mm256_storeu_si256(dp + 3, d3);
        }
        for (; pos + 32u <= run_bytes; pos += 32u) {
            auto* dp = reinterpret_cast<__m256i*>(ap + pos);
            const auto* qp = reinterpret_cast<const __m256i*>(sp + pos);
            _mm256_storeu_si256(dp, _mm256_xor_si256(_mm256_loadu_si256(dp), _mm256_loadu_si256(qp)));
        }
        for (; pos < run_bytes; ++pos) {
            ap[pos] ^= sp[pos];
        }
    }
}

CHEETAH_NOINLINE void copy_deinterleave_64B(uint8_t* __restrict dst_planar,
                                                     const uint8_t* __restrict src_interleaved,
                                                     size_t bytes) noexcept {
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* sp = reinterpret_cast<const __m256i*>(src_interleaved + pos);
        auto* dp = reinterpret_cast<__m256i*>(dst_planar + pos);
        const PlanarVec32 p =
            tower_deinterleave_inlane_64B(_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1));
        _mm256_storeu_si256(dp, p.lo);
        _mm256_storeu_si256(dp + 1, p.hi);
    }
}

CHEETAH_NOINLINE void copy_interleave_64B(uint8_t* __restrict dst_interleaved,
                                                   const uint8_t* __restrict src_planar,
                                                   size_t bytes,
                                                   bool nt_store) noexcept {
    const bool use_nt = nt_store && ((reinterpret_cast<uintptr_t>(dst_interleaved) & 31u) == 0);
    if (use_nt) {
        for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
            const auto* sp = reinterpret_cast<const __m256i*>(src_planar + pos);
            auto* dp = reinterpret_cast<__m256i*>(dst_interleaved + pos);
            __m256i o0, o1;
            tower_interleave_inlane_64B(
                PlanarVec32{_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1)}, o0, o1);
            _mm256_stream_si256(dp, o0);
            _mm256_stream_si256(dp + 1, o1);
        }
    } else {
        for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
            const auto* sp = reinterpret_cast<const __m256i*>(src_planar + pos);
            auto* dp = reinterpret_cast<__m256i*>(dst_interleaved + pos);
            __m256i o0, o1;
            tower_interleave_inlane_64B(
                PlanarVec32{_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1)}, o0, o1);
            _mm256_storeu_si256(dp, o0);
            _mm256_storeu_si256(dp + 1, o1);
        }
    }
}

CHEETAH_NOINLINE void apply_gl8_affine_inplace(uint8_t* __restrict buf,
                                                        uint64_t mat,
                                                        size_t bytes) noexcept {
    const __m256i vm = gf256_affine_broadcast(mat);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        auto* p = reinterpret_cast<__m256i*>(buf + pos);
        const __m256i v0 = gf256_linear_vec(_mm256_loadu_si256(p), vm);
        const __m256i v1 = gf256_linear_vec(_mm256_loadu_si256(p + 1), vm);
        const __m256i v2 = gf256_linear_vec(_mm256_loadu_si256(p + 2), vm);
        const __m256i v3 = gf256_linear_vec(_mm256_loadu_si256(p + 3), vm);
        _mm256_storeu_si256(p, v0);
        _mm256_storeu_si256(p + 1, v1);
        _mm256_storeu_si256(p + 2, v2);
        _mm256_storeu_si256(p + 3, v3);
    }
    for (; pos + 32 <= bytes; pos += 32) {
        auto* p = reinterpret_cast<__m256i*>(buf + pos);
        _mm256_storeu_si256(p, gf256_linear_vec(_mm256_loadu_si256(p), vm));
    }
}

CHEETAH_NOINLINE void xor_mem_avx2(uint8_t* __restrict dst,
                                            const uint8_t* __restrict src,
                                            size_t bytes) noexcept {
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const auto* sp = reinterpret_cast<const __m256i*>(src + pos);
        const __m256i d0 = _mm256_xor_si256(_mm256_loadu_si256(dp), _mm256_loadu_si256(sp));
        const __m256i d1 = _mm256_xor_si256(_mm256_loadu_si256(dp + 1), _mm256_loadu_si256(sp + 1));
        const __m256i d2 = _mm256_xor_si256(_mm256_loadu_si256(dp + 2), _mm256_loadu_si256(sp + 2));
        const __m256i d3 = _mm256_xor_si256(_mm256_loadu_si256(dp + 3), _mm256_loadu_si256(sp + 3));
        _mm256_storeu_si256(dp, d0);
        _mm256_storeu_si256(dp + 1, d1);
        _mm256_storeu_si256(dp + 2, d2);
        _mm256_storeu_si256(dp + 3, d3);
    }
    for (; pos + 32 <= bytes; pos += 32) {
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const auto* sp = reinterpret_cast<const __m256i*>(src + pos);
        _mm256_storeu_si256(dp, _mm256_xor_si256(_mm256_loadu_si256(dp), _mm256_loadu_si256(sp)));
    }
}

static CHEETAH_NOINLINE void unit_bfly_fwd_avx2(uint8_t* __restrict x,
                                                  uint8_t* __restrict y,
                                                  size_t bytes) noexcept {
    // x' = x ^ y, y' = x (0 muls, 1 XOR + swap!)
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i x0 = _mm256_loadu_si256(xp);
        const __m256i y0 = _mm256_loadu_si256(yp);
        const __m256i x1 = _mm256_loadu_si256(xp + 1);
        const __m256i y1 = _mm256_loadu_si256(yp + 1);
        const __m256i x2 = _mm256_loadu_si256(xp + 2);
        const __m256i y2 = _mm256_loadu_si256(yp + 2);
        const __m256i x3 = _mm256_loadu_si256(xp + 3);
        const __m256i y3 = _mm256_loadu_si256(yp + 3);
        _mm256_storeu_si256(xp, _mm256_xor_si256(x0, y0));
        _mm256_storeu_si256(yp, x0);
        _mm256_storeu_si256(xp + 1, _mm256_xor_si256(x1, y1));
        _mm256_storeu_si256(yp + 1, x1);
        _mm256_storeu_si256(xp + 2, _mm256_xor_si256(x2, y2));
        _mm256_storeu_si256(yp + 2, x2);
        _mm256_storeu_si256(xp + 3, _mm256_xor_si256(x3, y3));
        _mm256_storeu_si256(yp + 3, x3);
    }
    for (; pos + 32 <= bytes; pos += 32) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i vx = _mm256_loadu_si256(xp);
        const __m256i vy = _mm256_loadu_si256(yp);
        _mm256_storeu_si256(xp, _mm256_xor_si256(vx, vy));
        _mm256_storeu_si256(yp, vx);
    }
}

static CHEETAH_NOINLINE void unit_bfly_inv_avx2(uint8_t* __restrict x,
                                                  uint8_t* __restrict y,
                                                  size_t bytes) noexcept {
    // y' = x ^ y, x' = old_y (0 muls, 1 XOR + swap!)
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i x0 = _mm256_loadu_si256(xp);
        const __m256i y0 = _mm256_loadu_si256(yp);
        const __m256i x1 = _mm256_loadu_si256(xp + 1);
        const __m256i y1 = _mm256_loadu_si256(yp + 1);
        const __m256i x2 = _mm256_loadu_si256(xp + 2);
        const __m256i y2 = _mm256_loadu_si256(yp + 2);
        const __m256i x3 = _mm256_loadu_si256(xp + 3);
        const __m256i y3 = _mm256_loadu_si256(yp + 3);
        _mm256_storeu_si256(xp, y0);
        _mm256_storeu_si256(yp, _mm256_xor_si256(x0, y0));
        _mm256_storeu_si256(xp + 1, y1);
        _mm256_storeu_si256(yp + 1, _mm256_xor_si256(x1, y1));
        _mm256_storeu_si256(xp + 2, y2);
        _mm256_storeu_si256(yp + 2, _mm256_xor_si256(x2, y2));
        _mm256_storeu_si256(xp + 3, y3);
        _mm256_storeu_si256(yp + 3, _mm256_xor_si256(x3, y3));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i vx = _mm256_loadu_si256(xp);
        const __m256i vy = _mm256_loadu_si256(yp);
        _mm256_storeu_si256(xp, vy);
        _mm256_storeu_si256(yp, _mm256_xor_si256(vx, vy));
    }
}

CHEETAH_NOINLINE void raid5_xor_batch_avx2(uint8_t* __restrict dst,
                                                    const uint8_t* const* __restrict srcs,
                                                    uint32_t num_src,
                                                    size_t offset,
                                                    size_t len,
                                                    bool first_batch,
                                                    bool nt_store) noexcept {
    if (num_src == 0 || len == 0) {
        if (first_batch && len > 0) std::memset(dst + offset, 0, len);
        return;
    }
    const bool use_nt = nt_store && ((reinterpret_cast<uintptr_t>(dst + offset) & 31u) == 0);
    size_t pos = 0;
    for (; pos + 128 <= len; pos += 128) {
        const size_t cur = offset + pos;
        __m256i v0, v1, v2, v3;
        uint32_t j_start = 0;
        if (first_batch) {
            const auto* s0 = reinterpret_cast<const __m256i*>(srcs[0] + cur);
            v0 = _mm256_loadu_si256(s0);
            v1 = _mm256_loadu_si256(s0 + 1);
            v2 = _mm256_loadu_si256(s0 + 2);
            v3 = _mm256_loadu_si256(s0 + 3);
            j_start = 1;
        } else {
            const auto* d0 = reinterpret_cast<const __m256i*>(dst + cur);
            v0 = _mm256_loadu_si256(d0);
            v1 = _mm256_loadu_si256(d0 + 1);
            v2 = _mm256_loadu_si256(d0 + 2);
            v3 = _mm256_loadu_si256(d0 + 3);
        }
        for (uint32_t j = j_start; j < num_src; ++j) {
            const auto* sj = reinterpret_cast<const __m256i*>(srcs[j] + cur);
            v0 = _mm256_xor_si256(v0, _mm256_loadu_si256(sj));
            v1 = _mm256_xor_si256(v1, _mm256_loadu_si256(sj + 1));
            v2 = _mm256_xor_si256(v2, _mm256_loadu_si256(sj + 2));
            v3 = _mm256_xor_si256(v3, _mm256_loadu_si256(sj + 3));
        }
        auto* dp = reinterpret_cast<__m256i*>(dst + cur);
        if (use_nt) {
            _mm256_stream_si256(dp, v0);
            _mm256_stream_si256(dp + 1, v1);
            _mm256_stream_si256(dp + 2, v2);
            _mm256_stream_si256(dp + 3, v3);
        } else {
            _mm256_storeu_si256(dp, v0);
            _mm256_storeu_si256(dp + 1, v1);
            _mm256_storeu_si256(dp + 2, v2);
            _mm256_storeu_si256(dp + 3, v3);
        }
    }
    for (; pos + 32 <= len; pos += 32) {
        const size_t cur = offset + pos;
        __m256i v = first_batch
                        ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + cur))
                        : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + cur));
        for (uint32_t j = first_batch ? 1u : 0u; j < num_src; ++j) {
            v = _mm256_xor_si256(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur)));
        }
        auto* dp = reinterpret_cast<__m256i*>(dst + cur);
        if (use_nt) _mm256_stream_si256(dp, v);
        else _mm256_storeu_si256(dp, v);
    }
}

// ============================================================================
// Pure-GF(2^8) Subfield Butterflies (Plane-Decoupled on 64B ALTMAP, 0 Spills)
// ============================================================================

template <bool DoPrefetch>
static CHEETAH_NOINLINE void sub_r2_fwd_gfni_impl(uint8_t* __restrict x,
                                                    uint8_t* __restrict y,
                                                    uint8_t w8,
                                                    size_t bytes,
                                                    size_t pf_bytes,
                                                    uint8_t unroll) noexcept {
    const __m256i vw = gf256_mulmat_256(w8);
    size_t pos = 0;
    if (unroll >= 2u) {
        for (; pos + 128 <= bytes; pos += 128) {
            if constexpr (DoPrefetch) {
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + 64 + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + 64 + pf_bytes), _MM_HINT_T0);
            }
            auto* xp = reinterpret_cast<__m256i*>(x + pos);
            auto* yp = reinterpret_cast<__m256i*>(y + pos);
            const __m256i y0 = _mm256_loadu_si256(yp);
            const __m256i y1 = _mm256_loadu_si256(yp + 1);
            const __m256i y2 = _mm256_loadu_si256(yp + 2);
            const __m256i y3 = _mm256_loadu_si256(yp + 3);
            const __m256i x0 = _mm256_xor_si256(_mm256_loadu_si256(xp), gf256_mul_m256(y0, vw));
            const __m256i x1 = _mm256_xor_si256(_mm256_loadu_si256(xp + 1), gf256_mul_m256(y1, vw));
            const __m256i x2 = _mm256_xor_si256(_mm256_loadu_si256(xp + 2), gf256_mul_m256(y2, vw));
            const __m256i x3 = _mm256_xor_si256(_mm256_loadu_si256(xp + 3), gf256_mul_m256(y3, vw));
            _mm256_storeu_si256(xp, x0);
            _mm256_storeu_si256(xp + 1, x1);
            _mm256_storeu_si256(xp + 2, x2);
            _mm256_storeu_si256(xp + 3, x3);
            _mm256_storeu_si256(yp, _mm256_xor_si256(x0, y0));
            _mm256_storeu_si256(yp + 1, _mm256_xor_si256(x1, y1));
            _mm256_storeu_si256(yp + 2, _mm256_xor_si256(x2, y2));
            _mm256_storeu_si256(yp + 3, _mm256_xor_si256(x3, y3));
        }
    }
    for (; pos + 64 <= bytes; pos += 64) {
        if constexpr (DoPrefetch) {
            _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
        }
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i y0 = _mm256_loadu_si256(yp);
        const __m256i y1 = _mm256_loadu_si256(yp + 1);
        const __m256i x0 = _mm256_xor_si256(_mm256_loadu_si256(xp), gf256_mul_m256(y0, vw));
        const __m256i x1 = _mm256_xor_si256(_mm256_loadu_si256(xp + 1), gf256_mul_m256(y1, vw));
        _mm256_storeu_si256(xp, x0);
        _mm256_storeu_si256(xp + 1, x1);
        _mm256_storeu_si256(yp, _mm256_xor_si256(x0, y0));
        _mm256_storeu_si256(yp + 1, _mm256_xor_si256(x1, y1));
    }
}

template <bool DoPrefetch>
static CHEETAH_NOINLINE void sub_r2_inv_gfni_impl(uint8_t* __restrict x,
                                                    uint8_t* __restrict y,
                                                    uint8_t w8,
                                                    size_t bytes,
                                                    size_t pf_bytes,
                                                    uint8_t unroll) noexcept {
    const __m256i vw = gf256_mulmat_256(w8);
    size_t pos = 0;
    if (unroll >= 2u) {
        for (; pos + 128 <= bytes; pos += 128) {
            if constexpr (DoPrefetch) {
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + 64 + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + 64 + pf_bytes), _MM_HINT_T0);
            }
            auto* xp = reinterpret_cast<__m256i*>(x + pos);
            auto* yp = reinterpret_cast<__m256i*>(y + pos);
            const __m256i x0 = _mm256_loadu_si256(xp);
            const __m256i x1 = _mm256_loadu_si256(xp + 1);
            const __m256i x2 = _mm256_loadu_si256(xp + 2);
            const __m256i x3 = _mm256_loadu_si256(xp + 3);
            const __m256i y0 = _mm256_xor_si256(x0, _mm256_loadu_si256(yp));
            const __m256i y1 = _mm256_xor_si256(x1, _mm256_loadu_si256(yp + 1));
            const __m256i y2 = _mm256_xor_si256(x2, _mm256_loadu_si256(yp + 2));
            const __m256i y3 = _mm256_xor_si256(x3, _mm256_loadu_si256(yp + 3));
            _mm256_storeu_si256(yp, y0);
            _mm256_storeu_si256(yp + 1, y1);
            _mm256_storeu_si256(yp + 2, y2);
            _mm256_storeu_si256(yp + 3, y3);
            _mm256_storeu_si256(xp, _mm256_xor_si256(x0, gf256_mul_m256(y0, vw)));
            _mm256_storeu_si256(xp + 1, _mm256_xor_si256(x1, gf256_mul_m256(y1, vw)));
            _mm256_storeu_si256(xp + 2, _mm256_xor_si256(x2, gf256_mul_m256(y2, vw)));
            _mm256_storeu_si256(xp + 3, _mm256_xor_si256(x3, gf256_mul_m256(y3, vw)));
        }
    }
    for (; pos + 64 <= bytes; pos += 64) {
        if constexpr (DoPrefetch) {
            _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
        }
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i x0 = _mm256_loadu_si256(xp);
        const __m256i x1 = _mm256_loadu_si256(xp + 1);
        const __m256i y0 = _mm256_xor_si256(x0, _mm256_loadu_si256(yp));
        const __m256i y1 = _mm256_xor_si256(x1, _mm256_loadu_si256(yp + 1));
        _mm256_storeu_si256(yp, y0);
        _mm256_storeu_si256(yp + 1, y1);
        _mm256_storeu_si256(xp, _mm256_xor_si256(x0, gf256_mul_m256(y0, vw)));
        _mm256_storeu_si256(xp + 1, _mm256_xor_si256(x1, gf256_mul_m256(y1, vw)));
    }
}

static inline void sub_r2_fwd_gfni(uint8_t* x,
                            uint8_t* y,
                            uint8_t w8,
                            size_t bytes,
                            size_t pf_bytes,
                            uint8_t unroll) noexcept {
    if (w8 == 0) {
        xor_mem_avx2(y, x, bytes);
    } else if (w8 == 1) {
        unit_bfly_fwd_avx2(x, y, bytes);
    } else if (pf_bytes > 0) {
        sub_r2_fwd_gfni_impl<true>(x, y, w8, bytes, pf_bytes, unroll);
    } else {
        sub_r2_fwd_gfni_impl<false>(x, y, w8, bytes, 0, unroll);
    }
}

static inline void sub_r2_inv_gfni(uint8_t* x,
                            uint8_t* y,
                            uint8_t w8,
                            size_t bytes,
                            size_t pf_bytes,
                            uint8_t unroll) noexcept {
    if (w8 == 0) {
        xor_mem_avx2(y, x, bytes);
    } else if (w8 == 1) {
        unit_bfly_inv_avx2(x, y, bytes);
    } else if (pf_bytes > 0) {
        sub_r2_inv_gfni_impl<true>(x, y, w8, bytes, pf_bytes, unroll);
    } else {
        sub_r2_inv_gfni_impl<false>(x, y, w8, bytes, 0, unroll);
    }
}

static CHEETAH_NOINLINE void sub_r2_fwd_lo_only_gfni(uint8_t* __restrict x,
                                                       const uint8_t* __restrict y,
                                                       uint8_t w8,
                                                       size_t bytes) noexcept {
    if (w8 == 0) return;
    if (w8 == 1) {
        xor_mem_avx2(x, y, bytes);
        return;
    }
    const __m256i vw = gf256_mulmat_256(w8);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        const auto* yp = reinterpret_cast<const __m256i*>(y + pos);
        _mm256_storeu_si256(xp, _mm256_xor_si256(_mm256_loadu_si256(xp),
                                                 gf256_mul_m256(_mm256_loadu_si256(yp), vw)));
        _mm256_storeu_si256(xp + 1, _mm256_xor_si256(_mm256_loadu_si256(xp + 1),
                                                     gf256_mul_m256(_mm256_loadu_si256(yp + 1), vw)));
        _mm256_storeu_si256(xp + 2, _mm256_xor_si256(_mm256_loadu_si256(xp + 2),
                                                     gf256_mul_m256(_mm256_loadu_si256(yp + 2), vw)));
        _mm256_storeu_si256(xp + 3, _mm256_xor_si256(_mm256_loadu_si256(xp + 3),
                                                     gf256_mul_m256(_mm256_loadu_si256(yp + 3), vw)));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        const auto* yp = reinterpret_cast<const __m256i*>(y + pos);
        _mm256_storeu_si256(xp, _mm256_xor_si256(_mm256_loadu_si256(xp),
                                                 gf256_mul_m256(_mm256_loadu_si256(yp), vw)));
    }
}

static CHEETAH_NOINLINE void sub_r2_inv_zero_hi_gfni(uint8_t* __restrict x,
                                                       uint8_t* __restrict y,
                                                       uint8_t w8,
                                                       size_t bytes) noexcept {
    // Input is (x, 0) -> y = x, x' = x ^ (w8 * x) = (1 ^ w8) * x.
    if (w8 == 0) {
        copy_mem_avx2(y, x, bytes);
        return;
    }
    if (w8 == 1) {
        copy_mem_avx2(y, x, bytes);
        std::memset(x, 0, bytes);
        return;
    }
    const __m256i vw = gf256_mulmat_256(static_cast<uint8_t>(1u ^ w8));
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i v0 = _mm256_loadu_si256(xp);
        const __m256i v1 = _mm256_loadu_si256(xp + 1);
        const __m256i v2 = _mm256_loadu_si256(xp + 2);
        const __m256i v3 = _mm256_loadu_si256(xp + 3);
        _mm256_storeu_si256(yp, v0);
        _mm256_storeu_si256(yp + 1, v1);
        _mm256_storeu_si256(yp + 2, v2);
        _mm256_storeu_si256(yp + 3, v3);
        _mm256_storeu_si256(xp, gf256_mul_m256(v0, vw));
        _mm256_storeu_si256(xp + 1, gf256_mul_m256(v1, vw));
        _mm256_storeu_si256(xp + 2, gf256_mul_m256(v2, vw));
        _mm256_storeu_si256(xp + 3, gf256_mul_m256(v3, vw));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i v0 = _mm256_loadu_si256(xp);
        _mm256_storeu_si256(yp, v0);
        _mm256_storeu_si256(xp, gf256_mul_m256(v0, vw));
    }
}

// Simultaneous 2-plane (64B = lo + hi) Pure-GF(2^8) Cantor Radix-4 (13 YMMs, 0 spills!).
template <bool Z02, bool Z01, bool Z23>
static CHEETAH_NOINLINE void sub_r4_cantor_fwd_gfni_t(uint8_t* __restrict p0,
                                                        uint8_t* __restrict p1,
                                                        uint8_t* __restrict p2,
                                                        uint8_t* __restrict p3,
                                                        uint8_t m02,
                                                        uint8_t m01,
                                                        uint8_t m23,
                                                        size_t bytes) noexcept {
    const __m256i v02 = gf256_mulmat_256(m02);
    const __m256i v01 = gf256_mulmat_256(m01);
    const __m256i v23 = gf256_mulmat_256(m23);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        __m256i a0 = _mm256_loadu_si256(q0);
        __m256i a1 = _mm256_loadu_si256(q1);
        __m256i a2 = _mm256_loadu_si256(q2);
        __m256i a3 = _mm256_loadu_si256(q3);
        __m256i b0 = _mm256_loadu_si256(q0 + 1);
        __m256i b1 = _mm256_loadu_si256(q1 + 1);
        __m256i b2 = _mm256_loadu_si256(q2 + 1);
        __m256i b3 = _mm256_loadu_si256(q3 + 1);

        // Stage hi (m02): (0,2), (1,3)
        if constexpr (!Z02) {
            a0 = _mm256_xor_si256(a0, gf256_mul_m256(a2, v02));
            b0 = _mm256_xor_si256(b0, gf256_mul_m256(b2, v02));
            a1 = _mm256_xor_si256(a1, gf256_mul_m256(a3, v02));
            b1 = _mm256_xor_si256(b1, gf256_mul_m256(b3, v02));
        }
        a2 = _mm256_xor_si256(a2, a0);
        b2 = _mm256_xor_si256(b2, b0);
        a3 = _mm256_xor_si256(a3, a1);
        b3 = _mm256_xor_si256(b3, b1);

        // Stage lo (m01, m23): (0,1), (2,3)
        if constexpr (!Z01) {
            a0 = _mm256_xor_si256(a0, gf256_mul_m256(a1, v01));
            b0 = _mm256_xor_si256(b0, gf256_mul_m256(b1, v01));
        }
        a1 = _mm256_xor_si256(a1, a0);
        b1 = _mm256_xor_si256(b1, b0);

        if constexpr (!Z23) {
            a2 = _mm256_xor_si256(a2, gf256_mul_m256(a3, v23));
            b2 = _mm256_xor_si256(b2, gf256_mul_m256(b3, v23));
        }
        a3 = _mm256_xor_si256(a3, a2);
        b3 = _mm256_xor_si256(b3, b2);

        _mm256_storeu_si256(q0, a0);
        _mm256_storeu_si256(q1, a1);
        _mm256_storeu_si256(q2, a2);
        _mm256_storeu_si256(q3, a3);
        _mm256_storeu_si256(q0 + 1, b0);
        _mm256_storeu_si256(q1 + 1, b1);
        _mm256_storeu_si256(q2 + 1, b2);
        _mm256_storeu_si256(q3 + 1, b3);
    }
}

template <bool Z02, bool Z01, bool Z23>
static CHEETAH_NOINLINE void sub_r4_cantor_inv_gfni_t(uint8_t* __restrict p0,
                                                        uint8_t* __restrict p1,
                                                        uint8_t* __restrict p2,
                                                        uint8_t* __restrict p3,
                                                        uint8_t m02,
                                                        uint8_t m01,
                                                        uint8_t m23,
                                                        size_t bytes) noexcept {
    const __m256i v02 = gf256_mulmat_256(m02);
    const __m256i v01 = gf256_mulmat_256(m01);
    const __m256i v23 = gf256_mulmat_256(m23);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        __m256i a0 = _mm256_loadu_si256(q0);
        __m256i a1 = _mm256_loadu_si256(q1);
        __m256i a2 = _mm256_loadu_si256(q2);
        __m256i a3 = _mm256_loadu_si256(q3);
        __m256i b0 = _mm256_loadu_si256(q0 + 1);
        __m256i b1 = _mm256_loadu_si256(q1 + 1);
        __m256i b2 = _mm256_loadu_si256(q2 + 1);
        __m256i b3 = _mm256_loadu_si256(q3 + 1);

        // Stage lo inverse: y' = x ^ y, x' = x ^ m * y'
        a1 = _mm256_xor_si256(a1, a0);
        b1 = _mm256_xor_si256(b1, b0);
        if constexpr (!Z01) {
            a0 = _mm256_xor_si256(a0, gf256_mul_m256(a1, v01));
            b0 = _mm256_xor_si256(b0, gf256_mul_m256(b1, v01));
        }

        a3 = _mm256_xor_si256(a3, a2);
        b3 = _mm256_xor_si256(b3, b2);
        if constexpr (!Z23) {
            a2 = _mm256_xor_si256(a2, gf256_mul_m256(a3, v23));
            b2 = _mm256_xor_si256(b2, gf256_mul_m256(b3, v23));
        }

        // Stage hi inverse
        a2 = _mm256_xor_si256(a2, a0);
        b2 = _mm256_xor_si256(b2, b0);
        a3 = _mm256_xor_si256(a3, a1);
        b3 = _mm256_xor_si256(b3, b1);
        if constexpr (!Z02) {
            a0 = _mm256_xor_si256(a0, gf256_mul_m256(a2, v02));
            b0 = _mm256_xor_si256(b0, gf256_mul_m256(b2, v02));
            a1 = _mm256_xor_si256(a1, gf256_mul_m256(a3, v02));
            b1 = _mm256_xor_si256(b1, gf256_mul_m256(b3, v02));
        }

        _mm256_storeu_si256(q0, a0);
        _mm256_storeu_si256(q1, a1);
        _mm256_storeu_si256(q2, a2);
        _mm256_storeu_si256(q3, a3);
        _mm256_storeu_si256(q0 + 1, b0);
        _mm256_storeu_si256(q1 + 1, b1);
        _mm256_storeu_si256(q2 + 1, b2);
        _mm256_storeu_si256(q3 + 1, b3);
    }
}

void sub_r4_cantor_fwd_gfni(uint8_t* p0,
                                   uint8_t* p1,
                                   uint8_t* p2,
                                   uint8_t* p3,
                                   uint8_t m02,
                                   uint8_t m01,
                                   uint8_t m23,
                                   size_t bytes) noexcept {
    const uint32_t mask = (m02 == 0 ? 4u : 0u) | (m01 == 0 ? 2u : 0u) | (m23 == 0 ? 1u : 0u);
    switch (mask) {
        case 0u: sub_r4_cantor_fwd_gfni_t<false, false, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 1u: sub_r4_cantor_fwd_gfni_t<false, false, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 2u: sub_r4_cantor_fwd_gfni_t<false, true, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 3u: sub_r4_cantor_fwd_gfni_t<false, true, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 4u: sub_r4_cantor_fwd_gfni_t<true, false, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 5u: sub_r4_cantor_fwd_gfni_t<true, false, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 6u: sub_r4_cantor_fwd_gfni_t<true, true, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        default: sub_r4_cantor_fwd_gfni_t<true, true, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
    }
}

void sub_r4_cantor_inv_gfni(uint8_t* p0,
                                   uint8_t* p1,
                                   uint8_t* p2,
                                   uint8_t* p3,
                                   uint8_t m02,
                                   uint8_t m01,
                                   uint8_t m23,
                                   size_t bytes) noexcept {
    const uint32_t mask = (m02 == 0 ? 4u : 0u) | (m01 == 0 ? 2u : 0u) | (m23 == 0 ? 1u : 0u);
    switch (mask) {
        case 0u: sub_r4_cantor_inv_gfni_t<false, false, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 1u: sub_r4_cantor_inv_gfni_t<false, false, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 2u: sub_r4_cantor_inv_gfni_t<false, true, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 3u: sub_r4_cantor_inv_gfni_t<false, true, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 4u: sub_r4_cantor_inv_gfni_t<true, false, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 5u: sub_r4_cantor_inv_gfni_t<true, false, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 6u: sub_r4_cantor_inv_gfni_t<true, true, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        default: sub_r4_cantor_inv_gfni_t<true, true, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
    }
}

// Pure-GF(2^8) Stage-Decoupled Depth-1 F_4 Radix-4 (mu0 == 0 fastpath: 1 omega mul/32B, 11 YMMs!).
static CHEETAH_NOINLINE void sub_r4_f4_zero_fwd_gfni(uint8_t* __restrict p0,
                                                       uint8_t* __restrict p1,
                                                       uint8_t* __restrict p2,
                                                       uint8_t* __restrict p3,
                                                       uint8_t omega,
                                                       size_t bytes) noexcept {
    const __m256i vom = gf256_mulmat_256(omega);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        const __m256i a0 = _mm256_loadu_si256(q0);
        const __m256i a1 = _mm256_loadu_si256(q1);
        const __m256i a2 = _mm256_loadu_si256(q2);
        const __m256i a3 = _mm256_loadu_si256(q3);
        const __m256i b0 = _mm256_loadu_si256(q0 + 1);
        const __m256i b1 = _mm256_loadu_si256(q1 + 1);
        const __m256i b2 = _mm256_loadu_si256(q2 + 1);
        const __m256i b3 = _mm256_loadu_si256(q3 + 1);

        const __m256i sa = _mm256_xor_si256(a1, a3);
        const __m256i sb = _mm256_xor_si256(b1, b3);
        const __m256i wsa = gf256_mul_m256(sa, vom);
        const __m256i wsb = gf256_mul_m256(sb, vom);
        const __m256i y2a = _mm256_xor_si256(_mm256_xor_si256(a0, a2), wsa);
        const __m256i y2b = _mm256_xor_si256(_mm256_xor_si256(b0, b2), wsb);

        _mm256_storeu_si256(q1, _mm256_xor_si256(a0, a1));
        _mm256_storeu_si256(q2, y2a);
        _mm256_storeu_si256(q3, _mm256_xor_si256(y2a, sa));
        _mm256_storeu_si256(q1 + 1, _mm256_xor_si256(b0, b1));
        _mm256_storeu_si256(q2 + 1, y2b);
        _mm256_storeu_si256(q3 + 1, _mm256_xor_si256(y2b, sb));
    }
}

static CHEETAH_NOINLINE void sub_r4_f4_zero_inv_gfni(uint8_t* __restrict p0,
                                                       uint8_t* __restrict p1,
                                                       uint8_t* __restrict p2,
                                                       uint8_t* __restrict p3,
                                                       uint8_t omega,
                                                       size_t bytes) noexcept {
    const __m256i vom = gf256_mulmat_256(omega);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        const __m256i y0a = _mm256_loadu_si256(q0);
        const __m256i y1a = _mm256_loadu_si256(q1);
        const __m256i y2a = _mm256_loadu_si256(q2);
        const __m256i y3a = _mm256_loadu_si256(q3);
        const __m256i y0b = _mm256_loadu_si256(q0 + 1);
        const __m256i y1b = _mm256_loadu_si256(q1 + 1);
        const __m256i y2b = _mm256_loadu_si256(q2 + 1);
        const __m256i y3b = _mm256_loadu_si256(q3 + 1);

        const __m256i u1a = _mm256_xor_si256(y0a, y1a);
        const __m256i u1b = _mm256_xor_si256(y0b, y1b);
        const __m256i sa = _mm256_xor_si256(y2a, y3a);
        const __m256i sb = _mm256_xor_si256(y2b, y3b);
        const __m256i wsa = gf256_mul_m256(sa, vom);
        const __m256i wsb = gf256_mul_m256(sb, vom);

        _mm256_storeu_si256(q1, u1a);
        _mm256_storeu_si256(q2, _mm256_xor_si256(_mm256_xor_si256(y0a, y2a), wsa));
        _mm256_storeu_si256(q3, _mm256_xor_si256(u1a, sa));
        _mm256_storeu_si256(q1 + 1, u1b);
        _mm256_storeu_si256(q2 + 1, _mm256_xor_si256(_mm256_xor_si256(y0b, y2b), wsb));
        _mm256_storeu_si256(q3 + 1, _mm256_xor_si256(u1b, sb));
    }
}

// General mu0 != 0 Pure-GF(2^8) Depth-1 F_4 Radix-4 (12 YMMs live, 0 spills!).
static CHEETAH_NOINLINE void sub_r4_f4_gen_fwd_gfni(uint8_t* __restrict p0,
                                                      uint8_t* __restrict p1,
                                                      uint8_t* __restrict p2,
                                                      uint8_t* __restrict p3,
                                                      uint8_t mu0,
                                                      uint8_t omega,
                                                      size_t bytes) noexcept {
    const uint8_t k2 = static_cast<uint8_t>(gf256_mul(mu0, mu0) ^ mu0);
    const uint8_t k3 = gf256_mul(mu0, k2);
    const __m256i vmu = gf256_mulmat_256(mu0);
    const __m256i vk2 = gf256_mulmat_256(k2);
    const __m256i vk3 = gf256_mulmat_256(k3);
    const __m256i vom = gf256_mulmat_256(omega);

    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        const __m256i a0 = _mm256_loadu_si256(q0);
        const __m256i a1 = _mm256_loadu_si256(q1);
        const __m256i a2 = _mm256_loadu_si256(q2);
        const __m256i a3 = _mm256_loadu_si256(q3);

        // Depth-1 parallel shift S(mu0): all 5 muls independent!
        const __m256i m1 = gf256_mul_m256(a1, vmu);
        const __m256i m2 = gf256_mul_m256(a2, vk2);
        const __m256i m3 = gf256_mul_m256(a3, vk2);
        const __m256i m4 = gf256_mul_m256(a3, vk3);
        const __m256i m5 = gf256_mul_m256(a3, vmu);

        const __m256i u0 = _mm256_xor_si256(_mm256_xor_si256(a0, m1), _mm256_xor_si256(m2, m4));
        const __m256i u1 = _mm256_xor_si256(a1, m3);
        const __m256i u2 = _mm256_xor_si256(a2, m5);

        // Fixed F_4-DFT
        const __m256i s = _mm256_xor_si256(u1, a3);
        const __m256i ws = gf256_mul_m256(s, vom);
        const __m256i y2 = _mm256_xor_si256(_mm256_xor_si256(u0, u2), ws);

        _mm256_storeu_si256(q0, u0);
        _mm256_storeu_si256(q1, _mm256_xor_si256(u0, u1));
        _mm256_storeu_si256(q2, y2);
        _mm256_storeu_si256(q3, _mm256_xor_si256(y2, s));
    }
}

static CHEETAH_NOINLINE void sub_r4_f4_gen_inv_gfni(uint8_t* __restrict p0,
                                                      uint8_t* __restrict p1,
                                                      uint8_t* __restrict p2,
                                                      uint8_t* __restrict p3,
                                                      uint8_t mu0,
                                                      uint8_t omega,
                                                      size_t bytes) noexcept {
    const uint8_t k2 = static_cast<uint8_t>(gf256_mul(mu0, mu0) ^ mu0);
    const uint8_t k3 = gf256_mul(mu0, k2);
    const __m256i vmu = gf256_mulmat_256(mu0);
    const __m256i vk2 = gf256_mulmat_256(k2);
    const __m256i vk3 = gf256_mulmat_256(k3);
    const __m256i vom = gf256_mulmat_256(omega);

    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        const __m256i y0 = _mm256_loadu_si256(q0);
        const __m256i y1 = _mm256_loadu_si256(q1);
        const __m256i y2 = _mm256_loadu_si256(q2);
        const __m256i y3 = _mm256_loadu_si256(q3);

        // Fixed inverse F_4-DFT
        const __m256i u1 = _mm256_xor_si256(y0, y1);
        const __m256i s = _mm256_xor_si256(y2, y3);
        const __m256i ws = gf256_mul_m256(s, vom);
        const __m256i u2 = _mm256_xor_si256(_mm256_xor_si256(y0, y2), ws);
        const __m256i u3 = _mm256_xor_si256(u1, s);

        // Exact involution S(mu0)^(-1) = S(mu0)
        const __m256i m1 = gf256_mul_m256(u1, vmu);
        const __m256i m2 = gf256_mul_m256(u2, vk2);
        const __m256i m3 = gf256_mul_m256(u3, vk2);
        const __m256i m4 = gf256_mul_m256(u3, vk3);
        const __m256i m5 = gf256_mul_m256(u3, vmu);

        _mm256_storeu_si256(q0, _mm256_xor_si256(_mm256_xor_si256(y0, m1), _mm256_xor_si256(m2, m4)));
        _mm256_storeu_si256(q1, _mm256_xor_si256(u1, m3));
        _mm256_storeu_si256(q2, _mm256_xor_si256(u2, m5));
        _mm256_storeu_si256(q3, u3);
    }
}

// Pure-GF(2^8) 3-stage Fused Radix-8 (3 stages in 1 memory pass, <= 13 YMMs live, 0 spills!).
// Takes contiguous `base` + `row_step` (avoids 8-pointer stack array vectorization in callers!).
// tw7 layout: {m_hi, m_mid0, m_mid1, m_lo0, m_lo1, m_lo2, m_lo3}.
template <bool ZHi>
static CHEETAH_NOINLINE void sub_r8_fwd_gfni_t(uint8_t* __restrict base,
                                                 size_t row_step,
                                                 const uint8_t* __restrict tw7,
                                                 size_t bytes) noexcept {
    uint8_t* p0 = base;
    uint8_t* p1 = p0 + row_step;
    uint8_t* p2 = p1 + row_step;
    uint8_t* p3 = p2 + row_step;
    uint8_t* p4 = p3 + row_step;
    uint8_t* p5 = p4 + row_step;
    uint8_t* p6 = p5 + row_step;
    uint8_t* p7 = p6 + row_step;
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        CHEETAH_ASM_KEEP("+r"(tw));  // Prevent LICM from hoisting all 7 YMM broadcasts simultaneously.

        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p4 + pos));
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p5 + pos));
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p6 + pos));
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p7 + pos));

        // Stage +2 (stride 4): m_hi = tw[0]
        if constexpr (!ZHi) {
            const __m256i vhi = gf256_mulmat_256(tw[0]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
            d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
        }
        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);

        // Stage +1 (stride 2): m_mid0 = tw[1], m_mid1 = tw[2]
        {
            const __m256i vm0 = gf256_mulmat_256(tw[1]);
            const __m256i vm1 = gf256_mulmat_256(tw[2]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
            d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
        }

        // Stage +0 (stride 1): m_lo0..m_lo3 = tw[3..6] (2 pairs at a time -> <= 12 YMMs!)
        {
            const __m256i vl0 = gf256_mulmat_256(tw[3]);
            const __m256i vl1 = gf256_mulmat_256(tw[4]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
        }
        {
            const __m256i vl2 = gf256_mulmat_256(tw[5]);
            const __m256i vl3 = gf256_mulmat_256(tw[6]);
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
            d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos), d0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), d1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), d2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), d3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p4 + pos), d4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p5 + pos), d5);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p6 + pos), d6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p7 + pos), d7);
    }
}

template <bool ZHi>
static CHEETAH_NOINLINE void sub_r8_inv_gfni_t(uint8_t* __restrict base,
                                                 size_t row_step,
                                                 const uint8_t* __restrict tw7,
                                                 size_t bytes) noexcept {
    uint8_t* p0 = base;
    uint8_t* p1 = p0 + row_step;
    uint8_t* p2 = p1 + row_step;
    uint8_t* p3 = p2 + row_step;
    uint8_t* p4 = p3 + row_step;
    uint8_t* p5 = p4 + row_step;
    uint8_t* p6 = p5 + row_step;
    uint8_t* p7 = p6 + row_step;
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        CHEETAH_ASM_KEEP("+r"(tw));

        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p4 + pos));
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p5 + pos));
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p6 + pos));
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p7 + pos));

        // Stage +0 inverse
        {
            const __m256i vl0 = gf256_mulmat_256(tw[3]);
            const __m256i vl1 = gf256_mulmat_256(tw[4]);
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
        }
        {
            const __m256i vl2 = gf256_mulmat_256(tw[5]);
            const __m256i vl3 = gf256_mulmat_256(tw[6]);
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
            d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
        }

        // Stage +1 inverse
        {
            const __m256i vm0 = gf256_mulmat_256(tw[1]);
            const __m256i vm1 = gf256_mulmat_256(tw[2]);
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
            d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
        }

        // Stage +2 inverse
        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);
        if constexpr (!ZHi) {
            const __m256i vhi = gf256_mulmat_256(tw[0]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
            d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos), d0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), d1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), d2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), d3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p4 + pos), d4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p5 + pos), d5);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p6 + pos), d6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p7 + pos), d7);
    }
}

void sub_r8_fwd_gfni(uint8_t* base,
                            size_t row_step,
                            const uint8_t* tw7,
                            size_t bytes) noexcept {
    if (tw7[0] == 0) sub_r8_fwd_gfni_t<true>(base, row_step, tw7, bytes);
    else sub_r8_fwd_gfni_t<false>(base, row_step, tw7, bytes);
}

void sub_r8_inv_gfni(uint8_t* base,
                            size_t row_step,
                            const uint8_t* tw7,
                            size_t bytes) noexcept {
    if (tw7[0] == 0) sub_r8_inv_gfni_t<true>(base, row_step, tw7, bytes);
    else sub_r8_inv_gfni_t<false>(base, row_step, tw7, bytes);
}

// ============================================================================
// Full GF(2^16) Planar Tower Kernels (All 15 TwiddleKind Loci, 0 Spills!)
// ============================================================================

template <TwiddleKind Kind>
static CHEETAH_NOINLINE void tower_scale_mem_k(uint8_t* dst,
                                                 const uint8_t* src,
                                                 TowerTwiddle tw,
                                                 size_t bytes) noexcept {
    const __m256i vk0 = gf256_mulmat_256(tw.k0);
    const __m256i vk1 = gf256_mulmat_256(tw.k1);
    const __m256i vk2 = gf256_mulmat_256(tw.k2);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* sp = reinterpret_cast<const __m256i*>(src + pos);
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const PlanarVec32 in{_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1)};
        const PlanarVec32 out = tower_mul_twiddle_vec<Kind>(in, vk0, vk1, vk2);
        _mm256_storeu_si256(dp, out.lo);
        _mm256_storeu_si256(dp + 1, out.hi);
    }
}

template <TwiddleKind Kind>
static CHEETAH_NOINLINE void tower_scale_xor_mem_k(uint8_t* __restrict dst,
                                                     const uint8_t* __restrict src,
                                                     TowerTwiddle tw,
                                                     size_t bytes) noexcept {
    const __m256i vk0 = gf256_mulmat_256(tw.k0);
    const __m256i vk1 = gf256_mulmat_256(tw.k1);
    const __m256i vk2 = gf256_mulmat_256(tw.k2);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* sp = reinterpret_cast<const __m256i*>(src + pos);
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const PlanarVec32 in{_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1)};
        const PlanarVec32 prod = tower_mul_twiddle_vec<Kind>(in, vk0, vk1, vk2);
        _mm256_storeu_si256(dp, _mm256_xor_si256(_mm256_loadu_si256(dp), prod.lo));
        _mm256_storeu_si256(dp + 1, _mm256_xor_si256(_mm256_loadu_si256(dp + 1), prod.hi));
    }
}

void tower_scale_mem_gfni(uint8_t* dst,
                          const uint8_t* src,
                          const TowerTwiddle& tw,
                          size_t bytes) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: std::memset(dst, 0, bytes); return;
        case TwiddleKind::One: copy_mem_avx2(dst, src, bytes); return;
        case TwiddleKind::Subfield: tower_scale_mem_k<TwiddleKind::Subfield>(dst, src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitW1: tower_scale_mem_k<TwiddleKind::ImaginaryUnitW1>(dst, src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower_scale_mem_k<TwiddleKind::ImaginaryUnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::Imaginary: tower_scale_mem_k<TwiddleKind::Imaginary>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower_scale_mem_k<TwiddleKind::DiagonalUnit>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower_scale_mem_k<TwiddleKind::DiagonalUnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::Diagonal: tower_scale_mem_k<TwiddleKind::Diagonal>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower_scale_mem_k<TwiddleKind::UnitK0K1>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower_scale_mem_k<TwiddleKind::UnitK1K2>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0: tower_scale_mem_k<TwiddleKind::UnitK0>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1: tower_scale_mem_k<TwiddleKind::UnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK2: tower_scale_mem_k<TwiddleKind::UnitK2>(dst, src, tw, bytes); return;
        case TwiddleKind::General:
        default: tower_scale_mem_k<TwiddleKind::General>(dst, src, tw, bytes); return;
    }
}

template <TwiddleKind Kind>
static CHEETAH_NOINLINE void tower_scale_mem_nt_k(uint8_t* __restrict dst,
                                                    const uint8_t* __restrict src,
                                                    TowerTwiddle tw,
                                                    size_t bytes) noexcept {
    const __m256i vk0 = gf256_mulmat_256(tw.k0);
    const __m256i vk1 = gf256_mulmat_256(tw.k1);
    const __m256i vk2 = gf256_mulmat_256(tw.k2);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* sp = reinterpret_cast<const __m256i*>(src + pos);
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const PlanarVec32 in{_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1)};
        const PlanarVec32 out = tower_mul_twiddle_vec<Kind>(in, vk0, vk1, vk2);
        _mm256_stream_si256(dp, out.lo);
        _mm256_stream_si256(dp + 1, out.hi);
    }
}

template <TwiddleKind Kind>
static CHEETAH_NOINLINE void tower_xor_scale_inplace_k(uint8_t* __restrict dst,
                                                         const uint8_t* __restrict xor_src,
                                                         TowerTwiddle tw,
                                                         size_t bytes) noexcept {
    const __m256i vk0 = gf256_mulmat_256(tw.k0);
    const __m256i vk1 = gf256_mulmat_256(tw.k1);
    const __m256i vk2 = gf256_mulmat_256(tw.k2);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const auto* sp = reinterpret_cast<const __m256i*>(xor_src + pos);
        const PlanarVec32 in{
            _mm256_xor_si256(_mm256_loadu_si256(dp), _mm256_loadu_si256(sp)),
            _mm256_xor_si256(_mm256_loadu_si256(dp + 1), _mm256_loadu_si256(sp + 1))};
        const PlanarVec32 out = tower_mul_twiddle_vec<Kind>(in, vk0, vk1, vk2);
        _mm256_storeu_si256(dp, out.lo);
        _mm256_storeu_si256(dp + 1, out.hi);
    }
}

void tower_scale_store_gfni(uint8_t* dst,
                            const uint8_t* src,
                            const TowerTwiddle& tw,
                            size_t bytes,
                            bool nt_store) noexcept {
    const bool use_nt = nt_store && ((reinterpret_cast<uintptr_t>(dst) & 31u) == 0);
    if (!use_nt) {
        tower_scale_mem_gfni(dst, src, tw, bytes);
        return;
    }
    switch (tw.kind) {
        case TwiddleKind::Zero: std::memset(dst, 0, bytes); return;
        case TwiddleKind::One: store_mem_nt_avx2(dst, src, bytes); return;
        case TwiddleKind::Subfield: tower_scale_mem_nt_k<TwiddleKind::Subfield>(dst, src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitW1: tower_scale_mem_nt_k<TwiddleKind::ImaginaryUnitW1>(dst, src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower_scale_mem_nt_k<TwiddleKind::ImaginaryUnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::Imaginary: tower_scale_mem_nt_k<TwiddleKind::Imaginary>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower_scale_mem_nt_k<TwiddleKind::DiagonalUnit>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower_scale_mem_nt_k<TwiddleKind::DiagonalUnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::Diagonal: tower_scale_mem_nt_k<TwiddleKind::Diagonal>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower_scale_mem_nt_k<TwiddleKind::UnitK0K1>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower_scale_mem_nt_k<TwiddleKind::UnitK1K2>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0: tower_scale_mem_nt_k<TwiddleKind::UnitK0>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1: tower_scale_mem_nt_k<TwiddleKind::UnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK2: tower_scale_mem_nt_k<TwiddleKind::UnitK2>(dst, src, tw, bytes); return;
        case TwiddleKind::General:
        default: tower_scale_mem_nt_k<TwiddleKind::General>(dst, src, tw, bytes); return;
    }
}

void tower_xor_scale_inplace_gfni(uint8_t* dst,
                                  const uint8_t* xor_src,
                                  const TowerTwiddle& tw,
                                  size_t bytes) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: std::memset(dst, 0, bytes); return;
        case TwiddleKind::One: xor_mem_avx2(dst, xor_src, bytes); return;
        case TwiddleKind::Subfield: tower_xor_scale_inplace_k<TwiddleKind::Subfield>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitW1: tower_xor_scale_inplace_k<TwiddleKind::ImaginaryUnitW1>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower_xor_scale_inplace_k<TwiddleKind::ImaginaryUnitK1>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::Imaginary: tower_xor_scale_inplace_k<TwiddleKind::Imaginary>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower_xor_scale_inplace_k<TwiddleKind::DiagonalUnit>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower_xor_scale_inplace_k<TwiddleKind::DiagonalUnitK1>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::Diagonal: tower_xor_scale_inplace_k<TwiddleKind::Diagonal>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower_xor_scale_inplace_k<TwiddleKind::UnitK0K1>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower_xor_scale_inplace_k<TwiddleKind::UnitK1K2>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::UnitK0: tower_xor_scale_inplace_k<TwiddleKind::UnitK0>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::UnitK1: tower_xor_scale_inplace_k<TwiddleKind::UnitK1>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::UnitK2: tower_xor_scale_inplace_k<TwiddleKind::UnitK2>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::General:
        default: tower_xor_scale_inplace_k<TwiddleKind::General>(dst, xor_src, tw, bytes); return;
    }
}

void tower_scale_xor_mem_gfni(uint8_t* dst,
                              const uint8_t* src,
                              const TowerTwiddle& tw,
                              size_t bytes) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: return;
        case TwiddleKind::One: xor_mem_avx2(dst, src, bytes); return;
        case TwiddleKind::Subfield: tower_scale_xor_mem_k<TwiddleKind::Subfield>(dst, src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitW1: tower_scale_xor_mem_k<TwiddleKind::ImaginaryUnitW1>(dst, src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower_scale_xor_mem_k<TwiddleKind::ImaginaryUnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::Imaginary: tower_scale_xor_mem_k<TwiddleKind::Imaginary>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower_scale_xor_mem_k<TwiddleKind::DiagonalUnit>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower_scale_xor_mem_k<TwiddleKind::DiagonalUnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::Diagonal: tower_scale_xor_mem_k<TwiddleKind::Diagonal>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower_scale_xor_mem_k<TwiddleKind::UnitK0K1>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower_scale_xor_mem_k<TwiddleKind::UnitK1K2>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0: tower_scale_xor_mem_k<TwiddleKind::UnitK0>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1: tower_scale_xor_mem_k<TwiddleKind::UnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK2: tower_scale_xor_mem_k<TwiddleKind::UnitK2>(dst, src, tw, bytes); return;
        case TwiddleKind::General:
        default: tower_scale_xor_mem_k<TwiddleKind::General>(dst, src, tw, bytes); return;
    }
}

// All-15 TwiddleKind Planar Radix-2 Butterflies (11 YMMs live, 0 spills!).
template <TwiddleKind Kind>
static CHEETAH_NOINLINE void tower_r2_fwd_k(uint8_t* __restrict x,
                                              uint8_t* __restrict y,
                                              TowerTwiddle tw,
                                              size_t bytes) noexcept {
    const __m256i vk0 = gf256_mulmat_256(tw.k0);
    const __m256i vk1 = gf256_mulmat_256(tw.k1);
    const __m256i vk2 = gf256_mulmat_256(tw.k2);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        PlanarVec32 vx{_mm256_loadu_si256(xp), _mm256_loadu_si256(xp + 1)};
        PlanarVec32 vy{_mm256_loadu_si256(yp), _mm256_loadu_si256(yp + 1)};
        tower_butterfly_fwd_vec<Kind>(vx, vy, vk0, vk1, vk2);
        _mm256_storeu_si256(xp, vx.lo);
        _mm256_storeu_si256(xp + 1, vx.hi);
        _mm256_storeu_si256(yp, vy.lo);
        _mm256_storeu_si256(yp + 1, vy.hi);
    }
}

template <TwiddleKind Kind>
static CHEETAH_NOINLINE void tower_r2_inv_k(uint8_t* __restrict x,
                                              uint8_t* __restrict y,
                                              TowerTwiddle tw,
                                              size_t bytes) noexcept {
    const __m256i vk0 = gf256_mulmat_256(tw.k0);
    const __m256i vk1 = gf256_mulmat_256(tw.k1);
    const __m256i vk2 = gf256_mulmat_256(tw.k2);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        PlanarVec32 vx{_mm256_loadu_si256(xp), _mm256_loadu_si256(xp + 1)};
        PlanarVec32 vy{_mm256_loadu_si256(yp), _mm256_loadu_si256(yp + 1)};
        tower_butterfly_inv_vec<Kind>(vx, vy, vk0, vk1, vk2);
        _mm256_storeu_si256(xp, vx.lo);
        _mm256_storeu_si256(xp + 1, vx.hi);
        _mm256_storeu_si256(yp, vy.lo);
        _mm256_storeu_si256(yp + 1, vy.hi);
    }
}

// 2x-unrolled General Planar Radix-2 (14-15 YMMs live, hides 3-cy GFNI latency!).
template <bool DoPrefetch>
static CHEETAH_NOINLINE void tower_r2_fwd_general_u2(uint8_t* __restrict x,
                                                       uint8_t* __restrict y,
                                                       TowerTwiddle tw,
                                                       size_t bytes,
                                                       size_t pf_bytes) noexcept {
    const __m256i vk0 = gf256_mulmat_256(tw.k0);
    const __m256i vk1 = gf256_mulmat_256(tw.k1);
    const __m256i vk2 = gf256_mulmat_256(tw.k2);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        if constexpr (DoPrefetch) {
            _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(x + pos + 64 + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(y + pos + 64 + pf_bytes), _MM_HINT_T0);
        }
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        PlanarVec32 vx0{_mm256_loadu_si256(xp), _mm256_loadu_si256(xp + 1)};
        PlanarVec32 vy0{_mm256_loadu_si256(yp), _mm256_loadu_si256(yp + 1)};
        PlanarVec32 vx1{_mm256_loadu_si256(xp + 2), _mm256_loadu_si256(xp + 3)};
        PlanarVec32 vy1{_mm256_loadu_si256(yp + 2), _mm256_loadu_si256(yp + 3)};
        tower_butterfly_fwd_vec<TwiddleKind::General>(vx0, vy0, vk0, vk1, vk2);
        tower_butterfly_fwd_vec<TwiddleKind::General>(vx1, vy1, vk0, vk1, vk2);
        _mm256_storeu_si256(xp, vx0.lo);
        _mm256_storeu_si256(xp + 1, vx0.hi);
        _mm256_storeu_si256(yp, vy0.lo);
        _mm256_storeu_si256(yp + 1, vy0.hi);
        _mm256_storeu_si256(xp + 2, vx1.lo);
        _mm256_storeu_si256(xp + 3, vx1.hi);
        _mm256_storeu_si256(yp + 2, vy1.lo);
        _mm256_storeu_si256(yp + 3, vy1.hi);
    }
    for (; pos + 64 <= bytes; pos += 64) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        PlanarVec32 vx{_mm256_loadu_si256(xp), _mm256_loadu_si256(xp + 1)};
        PlanarVec32 vy{_mm256_loadu_si256(yp), _mm256_loadu_si256(yp + 1)};
        tower_butterfly_fwd_vec<TwiddleKind::General>(vx, vy, vk0, vk1, vk2);
        _mm256_storeu_si256(xp, vx.lo);
        _mm256_storeu_si256(xp + 1, vx.hi);
        _mm256_storeu_si256(yp, vy.lo);
        _mm256_storeu_si256(yp + 1, vy.hi);
    }
}

template <bool DoPrefetch>
static CHEETAH_NOINLINE void tower_r2_inv_general_u2(uint8_t* __restrict x,
                                                       uint8_t* __restrict y,
                                                       TowerTwiddle tw,
                                                       size_t bytes,
                                                       size_t pf_bytes) noexcept {
    const __m256i vk0 = gf256_mulmat_256(tw.k0);
    const __m256i vk1 = gf256_mulmat_256(tw.k1);
    const __m256i vk2 = gf256_mulmat_256(tw.k2);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        if constexpr (DoPrefetch) {
            _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(x + pos + 64 + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(y + pos + 64 + pf_bytes), _MM_HINT_T0);
        }
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        PlanarVec32 vx0{_mm256_loadu_si256(xp), _mm256_loadu_si256(xp + 1)};
        PlanarVec32 vy0{_mm256_loadu_si256(yp), _mm256_loadu_si256(yp + 1)};
        PlanarVec32 vx1{_mm256_loadu_si256(xp + 2), _mm256_loadu_si256(xp + 3)};
        PlanarVec32 vy1{_mm256_loadu_si256(yp + 2), _mm256_loadu_si256(yp + 3)};
        tower_butterfly_inv_vec<TwiddleKind::General>(vx0, vy0, vk0, vk1, vk2);
        tower_butterfly_inv_vec<TwiddleKind::General>(vx1, vy1, vk0, vk1, vk2);
        _mm256_storeu_si256(xp, vx0.lo);
        _mm256_storeu_si256(xp + 1, vx0.hi);
        _mm256_storeu_si256(yp, vy0.lo);
        _mm256_storeu_si256(yp + 1, vy0.hi);
        _mm256_storeu_si256(xp + 2, vx1.lo);
        _mm256_storeu_si256(xp + 3, vx1.hi);
        _mm256_storeu_si256(yp + 2, vy1.lo);
        _mm256_storeu_si256(yp + 3, vy1.hi);
    }
    for (; pos + 64 <= bytes; pos += 64) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        PlanarVec32 vx{_mm256_loadu_si256(xp), _mm256_loadu_si256(xp + 1)};
        PlanarVec32 vy{_mm256_loadu_si256(yp), _mm256_loadu_si256(yp + 1)};
        tower_butterfly_inv_vec<TwiddleKind::General>(vx, vy, vk0, vk1, vk2);
        _mm256_storeu_si256(xp, vx.lo);
        _mm256_storeu_si256(xp + 1, vx.hi);
        _mm256_storeu_si256(yp, vy.lo);
        _mm256_storeu_si256(yp + 1, vy.hi);
    }
}

void tower_r2_fwd_gfni(uint8_t* x,
                       uint8_t* y,
                       const TowerTwiddle& tw,
                       size_t bytes,
                       size_t pf_bytes,
                       uint8_t unroll) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: xor_mem_avx2(y, x, bytes); return;
        case TwiddleKind::One: unit_bfly_fwd_avx2(x, y, bytes); return;
        case TwiddleKind::Subfield: sub_r2_fwd_gfni(x, y, tw.k0, bytes, pf_bytes, unroll); return;
        case TwiddleKind::ImaginaryUnitW1: tower_r2_fwd_k<TwiddleKind::ImaginaryUnitW1>(x, y, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower_r2_fwd_k<TwiddleKind::ImaginaryUnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::Imaginary: tower_r2_fwd_k<TwiddleKind::Imaginary>(x, y, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower_r2_fwd_k<TwiddleKind::DiagonalUnit>(x, y, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower_r2_fwd_k<TwiddleKind::DiagonalUnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::Diagonal: tower_r2_fwd_k<TwiddleKind::Diagonal>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower_r2_fwd_k<TwiddleKind::UnitK0K1>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower_r2_fwd_k<TwiddleKind::UnitK1K2>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK0: tower_r2_fwd_k<TwiddleKind::UnitK0>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK1: tower_r2_fwd_k<TwiddleKind::UnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK2: tower_r2_fwd_k<TwiddleKind::UnitK2>(x, y, tw, bytes); return;
        case TwiddleKind::General:
        default:
            if (unroll >= 2u && bytes >= 128u) {
                if (pf_bytes > 0) tower_r2_fwd_general_u2<true>(x, y, tw, bytes, pf_bytes);
                else tower_r2_fwd_general_u2<false>(x, y, tw, bytes, 0);
            } else {
                tower_r2_fwd_k<TwiddleKind::General>(x, y, tw, bytes);
            }
            return;
    }
}

void tower_r2_inv_gfni(uint8_t* x,
                       uint8_t* y,
                       const TowerTwiddle& tw,
                       size_t bytes,
                       size_t pf_bytes,
                       uint8_t unroll) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: xor_mem_avx2(y, x, bytes); return;
        case TwiddleKind::One: unit_bfly_inv_avx2(x, y, bytes); return;
        case TwiddleKind::Subfield: sub_r2_inv_gfni(x, y, tw.k0, bytes, pf_bytes, unroll); return;
        case TwiddleKind::ImaginaryUnitW1: tower_r2_inv_k<TwiddleKind::ImaginaryUnitW1>(x, y, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower_r2_inv_k<TwiddleKind::ImaginaryUnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::Imaginary: tower_r2_inv_k<TwiddleKind::Imaginary>(x, y, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower_r2_inv_k<TwiddleKind::DiagonalUnit>(x, y, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower_r2_inv_k<TwiddleKind::DiagonalUnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::Diagonal: tower_r2_inv_k<TwiddleKind::Diagonal>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower_r2_inv_k<TwiddleKind::UnitK0K1>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower_r2_inv_k<TwiddleKind::UnitK1K2>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK0: tower_r2_inv_k<TwiddleKind::UnitK0>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK1: tower_r2_inv_k<TwiddleKind::UnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK2: tower_r2_inv_k<TwiddleKind::UnitK2>(x, y, tw, bytes); return;
        case TwiddleKind::General:
        default:
            if (unroll >= 2u && bytes >= 128u) {
                if (pf_bytes > 0) tower_r2_inv_general_u2<true>(x, y, tw, bytes, pf_bytes);
                else tower_r2_inv_general_u2<false>(x, y, tw, bytes, 0);
            } else {
                tower_r2_inv_k<TwiddleKind::General>(x, y, tw, bytes);
            }
            return;
    }
}

void tower_r2_fwd_lo_only_gfni(uint8_t* x,
                                      const uint8_t* y,
                                      const TowerTwiddle& tw,
                                      size_t bytes) noexcept {
    if (tw.kind == TwiddleKind::Subfield) {
        sub_r2_fwd_lo_only_gfni(x, y, tw.k0, bytes);
    } else {
        tower_scale_xor_mem_gfni(x, y, tw, bytes);
    }
}

static CHEETAH_NOINLINE void sub_r2_inv_lo_only_gfni(uint8_t* __restrict x,
                                                     const uint8_t* __restrict y,
                                                     uint8_t w8,
                                                     size_t bytes) noexcept {
    const __m256i vw = gf256_mulmat_256(w8);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        const auto* yp = reinterpret_cast<const __m256i*>(y + pos);
        const __m256i x0 = _mm256_loadu_si256(xp);
        const __m256i x1 = _mm256_loadu_si256(xp + 1);
        const __m256i d0 = _mm256_xor_si256(x0, _mm256_loadu_si256(yp));
        const __m256i d1 = _mm256_xor_si256(x1, _mm256_loadu_si256(yp + 1));
        _mm256_storeu_si256(xp, _mm256_xor_si256(x0, gf256_mul_m256(d0, vw)));
        _mm256_storeu_si256(xp + 1, _mm256_xor_si256(x1, gf256_mul_m256(d1, vw)));
    }
}

static CHEETAH_NOINLINE void tower_r2_inv_lo_only_general_gfni(uint8_t* __restrict x,
                                                               const uint8_t* __restrict y,
                                                               TowerTwiddle tw,
                                                               size_t bytes) noexcept {
    const __m256i vk0 = gf256_mulmat_256(tw.k0);
    const __m256i vk1 = gf256_mulmat_256(tw.k1);
    const __m256i vk2 = gf256_mulmat_256(tw.k2);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        const auto* yp = reinterpret_cast<const __m256i*>(y + pos);
        const PlanarVec32 vx{_mm256_loadu_si256(xp), _mm256_loadu_si256(xp + 1)};
        const PlanarVec32 vd{_mm256_xor_si256(vx.lo, _mm256_loadu_si256(yp)),
                             _mm256_xor_si256(vx.hi, _mm256_loadu_si256(yp + 1))};
        const PlanarVec32 p = tower_mul_twiddle_vec<TwiddleKind::General>(vd, vk0, vk1, vk2);
        _mm256_storeu_si256(xp, _mm256_xor_si256(vx.lo, p.lo));
        _mm256_storeu_si256(xp + 1, _mm256_xor_si256(vx.hi, p.hi));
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
        sub_r2_inv_lo_only_gfni(x, y, tw.k0, bytes);
    } else {
        tower_r2_inv_lo_only_general_gfni(x, y, tw, bytes);
    }
}

static CHEETAH_NOINLINE void tower_r2_inv_zero_hi_general_1pass(uint8_t* __restrict x,
                                                                  uint8_t* __restrict y,
                                                                  TowerTwiddle tw_1m,
                                                                  size_t bytes) noexcept {
    const __m256i vk0 = gf256_mulmat_256(tw_1m.k0);
    const __m256i vk1 = gf256_mulmat_256(tw_1m.k1);
    const __m256i vk2 = gf256_mulmat_256(tw_1m.k2);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const PlanarVec32 vx{_mm256_loadu_si256(xp), _mm256_loadu_si256(xp + 1)};
        _mm256_storeu_si256(yp, vx.lo);
        _mm256_storeu_si256(yp + 1, vx.hi);
        const PlanarVec32 out = tower_mul_twiddle_vec<TwiddleKind::General>(vx, vk0, vk1, vk2);
        _mm256_storeu_si256(xp, out.lo);
        _mm256_storeu_si256(xp + 1, out.hi);
    }
}

void tower_r2_inv_zero_hi_gfni(uint8_t* x,
                                      uint8_t* y,
                                      const TowerTwiddle& tw,
                                      uint8_t alpha,
                                      size_t bytes) noexcept {
    // Input is (x, 0) -> y = x, x' = x ^ (tw * x) = (1 ^ tw) * x!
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
        sub_r2_inv_zero_hi_gfni(x, y, tw.k0, bytes);
        return;
    }
    // Recover w0 = k0, w1 = k0 ^ k2, so (1 ^ w) has w0' = 1 ^ k0, w1' = w1.
    (void)alpha;
    const TowerTwiddle tw_1m{static_cast<uint8_t>(tw.k0 ^ 1u), tw.k1,
                             static_cast<uint8_t>(tw.k2 ^ 1u), TwiddleKind::General};
    tower_r2_inv_zero_hi_general_1pass(x, y, tw_1m, bytes);
}

// Accumulate acc ^= x * tw using <= 3 scratch YMMs (1 broadcast at a time -> 0 spills!).
static CHEETAH_FORCE_INLINE void tower_mul_xor_lowreg(PlanarVec32& acc,
                                                      PlanarVec32 x,
                                                      const TowerTwiddle* tw) noexcept {
    const __m256i p0 = gf256_mul_m256(x.lo, gf256_mulmat_256(tw->k0));
    acc.lo = _mm256_xor_si256(acc.lo, p0);
    acc.hi = _mm256_xor_si256(acc.hi, p0);
    const __m256i p1 = gf256_mul_m256(x.hi, gf256_mulmat_256(tw->k1));
    acc.lo = _mm256_xor_si256(acc.lo, p1);
    const __m256i s = _mm256_xor_si256(x.lo, x.hi);
    const __m256i p2 = gf256_mul_m256(s, gf256_mulmat_256(tw->k2));
    acc.hi = _mm256_xor_si256(acc.hi, p2);
}

// Two simultaneous Karatsuba MACs sharing one twiddle, 1 broadcast at a time (<= 11 YMMs live!).
static CHEETAH_FORCE_INLINE void tower_mul2_xor_lowreg(PlanarVec32& acc0,
                                                       PlanarVec32 x0,
                                                       PlanarVec32& acc1,
                                                       PlanarVec32 x1,
                                                       const TowerTwiddle* tw) noexcept {
    {
        const __m256i vk0 = gf256_mulmat_256(tw->k0);
        const __m256i p0 = gf256_mul_m256(x0.lo, vk0);
        const __m256i q0 = gf256_mul_m256(x1.lo, vk0);
        acc0.lo = _mm256_xor_si256(acc0.lo, p0);
        acc0.hi = _mm256_xor_si256(acc0.hi, p0);
        acc1.lo = _mm256_xor_si256(acc1.lo, q0);
        acc1.hi = _mm256_xor_si256(acc1.hi, q0);
    }
    {
        const __m256i vk1 = gf256_mulmat_256(tw->k1);
        acc0.lo = _mm256_xor_si256(acc0.lo, gf256_mul_m256(x0.hi, vk1));
        acc1.lo = _mm256_xor_si256(acc1.lo, gf256_mul_m256(x1.hi, vk1));
    }
    {
        const __m256i vk2 = gf256_mulmat_256(tw->k2);
        acc0.hi = _mm256_xor_si256(
            acc0.hi, gf256_mul_m256(_mm256_xor_si256(x0.lo, x0.hi), vk2));
        acc1.hi = _mm256_xor_si256(
            acc1.hi, gf256_mul_m256(_mm256_xor_si256(x1.lo, x1.hi), vk2));
    }
}

// Planar GF(2^16) 2-stage Fused Cantor Radix-4 (<= 11 YMMs live, 0 spills on GCC 13 & Clang 20!).
// tw3[0] = m02 (stage hi), tw3[1] = m01 (stage lo half 0), tw3[2] = m23 (stage lo half 1).
template <bool Z02, bool Sub02>
static CHEETAH_NOINLINE void tower_r4_cantor_fwd_gfni_t(uint8_t* __restrict p0,
                                                          uint8_t* __restrict p1,
                                                          uint8_t* __restrict p2,
                                                          uint8_t* __restrict p3,
                                                          const TowerTwiddle* __restrict tw3,
                                                          size_t bytes) noexcept {
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const TowerTwiddle* tw = tw3;
        CHEETAH_ASM_KEEP("+r"(tw), "+r"(pos));

        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        PlanarVec32 a0{_mm256_loadu_si256(q0), _mm256_loadu_si256(q0 + 1)};
        PlanarVec32 a1{_mm256_loadu_si256(q1), _mm256_loadu_si256(q1 + 1)};
        PlanarVec32 a2{_mm256_loadu_si256(q2), _mm256_loadu_si256(q2 + 1)};
        PlanarVec32 a3{_mm256_loadu_si256(q3), _mm256_loadu_si256(q3 + 1)};

        // Stage hi (tw[0]): (a0, a2), (a1, a3)
        if constexpr (Z02) {
            a2 = tower_xor_vec(a2, a0);
            a3 = tower_xor_vec(a3, a1);
        } else if constexpr (Sub02) {
            const __m256i vk0 = gf256_mulmat_256(tw[0].k0);
            a0.lo = _mm256_xor_si256(a0.lo, gf256_mul_m256(a2.lo, vk0));
            a0.hi = _mm256_xor_si256(a0.hi, gf256_mul_m256(a2.hi, vk0));
            a2 = tower_xor_vec(a2, a0);
            a1.lo = _mm256_xor_si256(a1.lo, gf256_mul_m256(a3.lo, vk0));
            a1.hi = _mm256_xor_si256(a1.hi, gf256_mul_m256(a3.hi, vk0));
            a3 = tower_xor_vec(a3, a1);
        } else {
            tower_mul2_xor_lowreg(a0, a2, a1, a3, &tw[0]);
            a2 = tower_xor_vec(a2, a0);
            a3 = tower_xor_vec(a3, a1);
        }

        // Stage lo half 0 (tw[1]): (a0, a1) — store immediately so a0, a1 free 4 YMMs!
        CHEETAH_ASM_KEEP("+r"(tw), "+x"(a0.lo), "+x"(a0.hi), "+x"(a1.lo), "+x"(a1.hi));
        tower_mul_xor_lowreg(a0, a1, &tw[1]);
        a1 = tower_xor_vec(a1, a0);
        _mm256_storeu_si256(q0, a0.lo);
        _mm256_storeu_si256(q0 + 1, a0.hi);
        _mm256_storeu_si256(q1, a1.lo);
        _mm256_storeu_si256(q1 + 1, a1.hi);

        // Stage lo half 1 (tw[2]): (a2, a3) — only 4 data YMMs live!
        CHEETAH_ASM_KEEP("+r"(tw), "+x"(a2.lo), "+x"(a2.hi), "+x"(a3.lo), "+x"(a3.hi));
        tower_mul_xor_lowreg(a2, a3, &tw[2]);
        a3 = tower_xor_vec(a3, a2);
        _mm256_storeu_si256(q2, a2.lo);
        _mm256_storeu_si256(q2 + 1, a2.hi);
        _mm256_storeu_si256(q3, a3.lo);
        _mm256_storeu_si256(q3 + 1, a3.hi);
    }
}

template <bool Z02, bool Sub02>
static CHEETAH_NOINLINE void tower_r4_cantor_inv_gfni_t(uint8_t* __restrict p0,
                                                          uint8_t* __restrict p1,
                                                          uint8_t* __restrict p2,
                                                          uint8_t* __restrict p3,
                                                          const TowerTwiddle* __restrict tw3,
                                                          size_t bytes) noexcept {
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const TowerTwiddle* tw = tw3;
        CHEETAH_ASM_KEEP("+r"(tw), "+r"(pos));

        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        // Stage lo inverse half 0 (tw[1]): load only (a0, a1) -> peak 7 YMMs!
        PlanarVec32 a0{_mm256_loadu_si256(q0), _mm256_loadu_si256(q0 + 1)};
        PlanarVec32 a1{_mm256_loadu_si256(q1), _mm256_loadu_si256(q1 + 1)};
        a1 = tower_xor_vec(a1, a0);
        tower_mul_xor_lowreg(a0, a1, &tw[1]);

        // Stage lo inverse half 1 (tw[2]): load (a2, a3) -> peak 11 YMMs!
        CHEETAH_ASM_KEEP("+r"(tw), "+x"(a0.lo), "+x"(a0.hi), "+x"(a1.lo), "+x"(a1.hi));
        PlanarVec32 a2{_mm256_loadu_si256(q2), _mm256_loadu_si256(q2 + 1)};
        PlanarVec32 a3{_mm256_loadu_si256(q3), _mm256_loadu_si256(q3 + 1)};
        a3 = tower_xor_vec(a3, a2);
        tower_mul_xor_lowreg(a2, a3, &tw[2]);

        // Stage hi inverse (tw[0]): (a0, a2), (a1, a3)
        CHEETAH_ASM_KEEP("+r"(tw), "+x"(a2.lo), "+x"(a2.hi), "+x"(a3.lo), "+x"(a3.hi));
        a2 = tower_xor_vec(a2, a0);
        a3 = tower_xor_vec(a3, a1);
        if constexpr (Z02) {
            // Done: a2 ^= a0, a3 ^= a1
        } else if constexpr (Sub02) {
            const __m256i vk0 = gf256_mulmat_256(tw[0].k0);
            a0.lo = _mm256_xor_si256(a0.lo, gf256_mul_m256(a2.lo, vk0));
            a0.hi = _mm256_xor_si256(a0.hi, gf256_mul_m256(a2.hi, vk0));
            a1.lo = _mm256_xor_si256(a1.lo, gf256_mul_m256(a3.lo, vk0));
            a1.hi = _mm256_xor_si256(a1.hi, gf256_mul_m256(a3.hi, vk0));
        } else {
            tower_mul2_xor_lowreg(a0, a2, a1, a3, &tw[0]);
        }

        _mm256_storeu_si256(q0, a0.lo);
        _mm256_storeu_si256(q0 + 1, a0.hi);
        _mm256_storeu_si256(q1, a1.lo);
        _mm256_storeu_si256(q1 + 1, a1.hi);
        _mm256_storeu_si256(q2, a2.lo);
        _mm256_storeu_si256(q2 + 1, a2.hi);
        _mm256_storeu_si256(q3, a3.lo);
        _mm256_storeu_si256(q3 + 1, a3.hi);
    }
}

void tower_r4_cantor_fwd_gfni(uint8_t* p0,
                                     uint8_t* p1,
                                     uint8_t* p2,
                                     uint8_t* p3,
                                     const TowerTwiddle& tw02,
                                     const TowerTwiddle& tw01,
                                     const TowerTwiddle& tw23,
                                     size_t bytes) noexcept {
    const TowerTwiddle tw3[3] = {tw02, tw01, tw23};
    if (tw02.kind == TwiddleKind::Zero) {
        tower_r4_cantor_fwd_gfni_t<true, false>(p0, p1, p2, p3, tw3, bytes);
    } else if (tw02.kind == TwiddleKind::Subfield || tw02.kind == TwiddleKind::One) {
        tower_r4_cantor_fwd_gfni_t<false, true>(p0, p1, p2, p3, tw3, bytes);
    } else {
        tower_r4_cantor_fwd_gfni_t<false, false>(p0, p1, p2, p3, tw3, bytes);
    }
}

void tower_r4_cantor_inv_gfni(uint8_t* p0,
                                     uint8_t* p1,
                                     uint8_t* p2,
                                     uint8_t* p3,
                                     const TowerTwiddle& tw02,
                                     const TowerTwiddle& tw01,
                                     const TowerTwiddle& tw23,
                                     size_t bytes) noexcept {
    const TowerTwiddle tw3[3] = {tw02, tw01, tw23};
    if (tw02.kind == TwiddleKind::Zero) {
        tower_r4_cantor_inv_gfni_t<true, false>(p0, p1, p2, p3, tw3, bytes);
    } else if (tw02.kind == TwiddleKind::Subfield || tw02.kind == TwiddleKind::One) {
        tower_r4_cantor_inv_gfni_t<false, true>(p0, p1, p2, p3, tw3, bytes);
    } else {
        tower_r4_cantor_inv_gfni_t<false, false>(p0, p1, p2, p3, tw3, bytes);
    }
}

// Planar GF(2^16) Stage-Decoupled Depth-1 F_4 Radix-4 (mu0 == 0 uses sub_r4_f4_zero_*!
// General mu0 != 0 uses <= 12 YMMs live, true Depth-1 S(mu0) + fixed F_4-DFT, 0 spills!).
// tw3 layout: {tw_mu0, tw_k2, tw_k3}.
static CHEETAH_NOINLINE void tower_r4_f4_gen_fwd_gfni(uint8_t* __restrict p0,
                                                        uint8_t* __restrict p1,
                                                        uint8_t* __restrict p2,
                                                        uint8_t* __restrict p3,
                                                        const TowerTwiddle* __restrict tw3,
                                                        uint8_t omega,
                                                        size_t bytes) noexcept {
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const TowerTwiddle* tw = tw3;
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        PlanarVec32 a0{_mm256_loadu_si256(q0), _mm256_loadu_si256(q0 + 1)};
        PlanarVec32 a1{_mm256_loadu_si256(q1), _mm256_loadu_si256(q1 + 1)};
        PlanarVec32 a2{_mm256_loadu_si256(q2), _mm256_loadu_si256(q2 + 1)};
        const PlanarVec32 a3{_mm256_loadu_si256(q3), _mm256_loadu_si256(q3 + 1)};

        // Exact Depth-1 S(mu0): every mul reads original (a1, a2, a3), max 11 YMMs live!
        CHEETAH_ASM_KEEP("+r"(tw), "+x"(a0.lo), "+x"(a0.hi), "+x"(a1.lo), "+x"(a1.hi), "+x"(a2.lo), "+x"(a2.hi));
        tower_mul_xor_lowreg(a0, a1, &tw[0]);
        CHEETAH_ASM_KEEP("+r"(tw), "+x"(a0.lo), "+x"(a0.hi));
        tower_mul_xor_lowreg(a0, a2, &tw[1]);
        CHEETAH_ASM_KEEP("+r"(tw), "+x"(a1.lo), "+x"(a1.hi));
        tower_mul_xor_lowreg(a1, a3, &tw[1]);
        CHEETAH_ASM_KEEP("+r"(tw), "+x"(a0.lo), "+x"(a0.hi));
        tower_mul_xor_lowreg(a0, a3, &tw[2]);
        CHEETAH_ASM_KEEP("+r"(tw), "+x"(a2.lo), "+x"(a2.hi));
        tower_mul_xor_lowreg(a2, a3, &tw[0]);

        // Store y0 = u0 and y1 = u0 ^ u1 early to keep peak live YMMs <= 12!
        _mm256_storeu_si256(q0, a0.lo);
        _mm256_storeu_si256(q0 + 1, a0.hi);
        _mm256_storeu_si256(q1, _mm256_xor_si256(a0.lo, a1.lo));
        _mm256_storeu_si256(q1 + 1, _mm256_xor_si256(a0.hi, a1.hi));

        // Fixed F_4-DFT: s = u1 ^ u3, ws = omega * s (subfield 2 muls!)
        a1.lo = _mm256_xor_si256(a1.lo, a3.lo);
        a1.hi = _mm256_xor_si256(a1.hi, a3.hi);
        const __m256i vom = gf256_mulmat_256(omega);
        a2.lo = _mm256_xor_si256(_mm256_xor_si256(a0.lo, a2.lo), gf256_mul_m256(a1.lo, vom));
        a2.hi = _mm256_xor_si256(_mm256_xor_si256(a0.hi, a2.hi), gf256_mul_m256(a1.hi, vom));
        _mm256_storeu_si256(q2, a2.lo);
        _mm256_storeu_si256(q2 + 1, a2.hi);
        _mm256_storeu_si256(q3, _mm256_xor_si256(a2.lo, a1.lo));
        _mm256_storeu_si256(q3 + 1, _mm256_xor_si256(a2.hi, a1.hi));
    }
}

static CHEETAH_NOINLINE void tower_r4_f4_gen_inv_gfni(uint8_t* __restrict p0,
                                                        uint8_t* __restrict p1,
                                                        uint8_t* __restrict p2,
                                                        uint8_t* __restrict p3,
                                                        const TowerTwiddle* __restrict tw3,
                                                        uint8_t omega,
                                                        size_t bytes) noexcept {
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const TowerTwiddle* tw = tw3;
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        PlanarVec32 a0{_mm256_loadu_si256(q0), _mm256_loadu_si256(q0 + 1)};
        PlanarVec32 a1{_mm256_loadu_si256(q1), _mm256_loadu_si256(q1 + 1)};
        PlanarVec32 a2{_mm256_loadu_si256(q2), _mm256_loadu_si256(q2 + 1)};
        PlanarVec32 a3{_mm256_loadu_si256(q3), _mm256_loadu_si256(q3 + 1)};

        // In-place inverse F_4-DFT -> (a0=u0, a1=u1, a2=u2, a3=u3) using <= 11 YMMs!
        a1 = tower_xor_vec(a0, a1);
        a3 = tower_xor_vec(a2, a3);  // s = y2 ^ y3
        uint8_t om = omega;
        CHEETAH_ASM_KEEP("+r"(om));
        const __m256i vom = gf256_mulmat_256(om);
        a2.lo = _mm256_xor_si256(_mm256_xor_si256(a0.lo, a2.lo), gf256_mul_m256(a3.lo, vom));
        a2.hi = _mm256_xor_si256(_mm256_xor_si256(a0.hi, a2.hi), gf256_mul_m256(a3.hi, vom));
        a3 = tower_xor_vec(a1, a3);  // u3 = u1 ^ s (unchanged by S(mu0), store immediately!)
        _mm256_storeu_si256(q3, a3.lo);
        _mm256_storeu_si256(q3 + 1, a3.hi);

        // Exact involution S(mu0)^(-1) = S(mu0): serialize schedule with 0-cycle barriers
        // so GCC pre-RA scheduler never hoists all 15 products live simultaneously (<= 12 YMMs!).
        CHEETAH_ASM_KEEP("+r"(tw), "+x"(a0.lo), "+x"(a0.hi), "+x"(a1.lo), "+x"(a1.hi), "+x"(a2.lo), "+x"(a2.hi));
        tower_mul_xor_lowreg(a0, a1, &tw[0]);
        CHEETAH_ASM_KEEP("+r"(tw), "+x"(a0.lo), "+x"(a0.hi));
        tower_mul_xor_lowreg(a0, a2, &tw[1]);
        CHEETAH_ASM_KEEP("+r"(tw), "+x"(a0.lo), "+x"(a0.hi));
        tower_mul_xor_lowreg(a1, a3, &tw[1]);
        _mm256_storeu_si256(q1, a1.lo);
        _mm256_storeu_si256(q1 + 1, a1.hi);
        CHEETAH_ASM_KEEP("+r"(tw), "+x"(a0.lo), "+x"(a0.hi));
        tower_mul_xor_lowreg(a0, a3, &tw[2]);
        _mm256_storeu_si256(q0, a0.lo);
        _mm256_storeu_si256(q0 + 1, a0.hi);
        CHEETAH_ASM_KEEP("+r"(tw), "+x"(a2.lo), "+x"(a2.hi));
        tower_mul_xor_lowreg(a2, a3, &tw[0]);
        _mm256_storeu_si256(q2, a2.lo);
        _mm256_storeu_si256(q2 + 1, a2.hi);
    }
}


void tower_r4_decoupled_f4_fwd_prepared(uint8_t* p0,
                                               uint8_t* p1,
                                               uint8_t* p2,
                                               uint8_t* p3,
                                               const DecoupledF4Prepared& prep,
                                               size_t bytes) noexcept {
    if (prep.is_zero) {
        sub_r4_f4_zero_fwd_gfni(p0, p1, p2, p3, prep.omega, bytes);
    } else if (prep.is_subfield) {
        sub_r4_f4_gen_fwd_gfni(p0, p1, p2, p3, tower_lo(prep.mu0), prep.omega, bytes);
    } else {
        tower_r4_f4_gen_fwd_gfni(p0, p1, p2, p3, prep.tw3, prep.omega, bytes);
    }
}

void tower_r4_decoupled_f4_inv_prepared(uint8_t* p0,
                                               uint8_t* p1,
                                               uint8_t* p2,
                                               uint8_t* p3,
                                               const DecoupledF4Prepared& prep,
                                               size_t bytes) noexcept {
    if (prep.is_zero) {
        sub_r4_f4_zero_inv_gfni(p0, p1, p2, p3, prep.omega, bytes);
    } else if (prep.is_subfield) {
        sub_r4_f4_gen_inv_gfni(p0, p1, p2, p3, tower_lo(prep.mu0), prep.omega, bytes);
    } else {
        tower_r4_f4_gen_inv_gfni(p0, p1, p2, p3, prep.tw3, prep.omega, bytes);
    }
}

// ============================================================================
// Zero-Copy Fused Kernels ([OPT-3] + [OPT-6.1], Strictly VEX AVX2+GFNI, 0 Spills)
//   - Out-of-place forward top-stage (immutable h_later / coeffs)
//   - Leaf-ingress zero-copy IFFT directly from caller shard pointers
//   - Top-stage fused IFFT XOR-into-acc (eliminating xor_mem_avx2 + 1 barrier)
//   - Leaf-egress zero-copy FFT directly into caller parity pointers
//   - Direct barycentric 1..4-loss single-pass streaming accumulators
// ============================================================================

template <bool ZHi>
static CHEETAH_NOINLINE void sub_r8_fwd_oop_gfni_t(uint8_t* __restrict dst_base,
                                                     const uint8_t* __restrict src_base,
                                                     size_t row_step,
                                                     const uint8_t* __restrict tw7,
                                                     size_t bytes) noexcept {
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        CHEETAH_ASM_KEEP("+r"(tw), "+r"(pos));

        const uint8_t* sp = src_base + pos;
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));

        if constexpr (!ZHi) {
            const __m256i vhi = gf256_mulmat_256(tw[0]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
            d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
        }
        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);

        {
            CHEETAH_ASM_KEEP("+r"(tw));
            const __m256i vm0 = gf256_mulmat_256(tw[1]);
            const __m256i vm1 = gf256_mulmat_256(tw[2]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
            d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
        }
        {
            CHEETAH_ASM_KEEP("+r"(tw));
            const __m256i vl0 = gf256_mulmat_256(tw[3]);
            const __m256i vl1 = gf256_mulmat_256(tw[4]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
        }
        {
            CHEETAH_ASM_KEEP("+r"(tw));
            const __m256i vl2 = gf256_mulmat_256(tw[5]);
            const __m256i vl3 = gf256_mulmat_256(tw[6]);
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
            d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
        }

        uint8_t* dp = dst_base + pos;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d0); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d1); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d2); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d3); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d4); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d5); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d6); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d7);
    }
}

void sub_r8_fwd_oop_gfni(uint8_t* dst_base,
                                const uint8_t* src_base,
                                size_t row_step,
                                const uint8_t* tw7,
                                size_t bytes) noexcept {
    if (tw7[0] == 0) sub_r8_fwd_oop_gfni_t<true>(dst_base, src_base, row_step, tw7, bytes);
    else sub_r8_fwd_oop_gfni_t<false>(dst_base, src_base, row_step, tw7, bytes);
}

static CHEETAH_NOINLINE void sub_r2_fwd_oop_gfni(uint8_t* __restrict dx,
                                                   uint8_t* __restrict dy,
                                                   const uint8_t* __restrict sx,
                                                   const uint8_t* __restrict sy,
                                                   uint8_t w8,
                                                   size_t bytes) noexcept {
    const __m256i vw = gf256_mulmat_256(w8);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* sxp = reinterpret_cast<const __m256i*>(sx + pos);
        const auto* syp = reinterpret_cast<const __m256i*>(sy + pos);
        auto* dxp = reinterpret_cast<__m256i*>(dx + pos);
        auto* dyp = reinterpret_cast<__m256i*>(dy + pos);
        const __m256i y0 = _mm256_loadu_si256(syp);
        const __m256i y1 = _mm256_loadu_si256(syp + 1);
        const __m256i x0 = _mm256_xor_si256(_mm256_loadu_si256(sxp), gf256_mul_m256(y0, vw));
        const __m256i x1 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 1), gf256_mul_m256(y1, vw));
        _mm256_storeu_si256(dxp, x0);
        _mm256_storeu_si256(dxp + 1, x1);
        _mm256_storeu_si256(dyp, _mm256_xor_si256(x0, y0));
        _mm256_storeu_si256(dyp + 1, _mm256_xor_si256(x1, y1));
    }
}

static CHEETAH_NOINLINE void zero_bfly_fwd_oop_avx2(uint8_t* __restrict dx,
                                                      uint8_t* __restrict dy,
                                                      const uint8_t* __restrict sx,
                                                      const uint8_t* __restrict sy,
                                                      size_t bytes) noexcept {
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* sxp = reinterpret_cast<const __m256i*>(sx + pos);
        const auto* syp = reinterpret_cast<const __m256i*>(sy + pos);
        auto* dxp = reinterpret_cast<__m256i*>(dx + pos);
        auto* dyp = reinterpret_cast<__m256i*>(dy + pos);
        const __m256i x0 = _mm256_loadu_si256(sxp);
        const __m256i x1 = _mm256_loadu_si256(sxp + 1);
        _mm256_storeu_si256(dxp, x0);
        _mm256_storeu_si256(dxp + 1, x1);
        _mm256_storeu_si256(dyp, _mm256_xor_si256(x0, _mm256_loadu_si256(syp)));
        _mm256_storeu_si256(dyp + 1, _mm256_xor_si256(x1, _mm256_loadu_si256(syp + 1)));
    }
}

static CHEETAH_NOINLINE void unit_bfly_fwd_oop_avx2(uint8_t* __restrict dx,
                                                      uint8_t* __restrict dy,
                                                      const uint8_t* __restrict sx,
                                                      const uint8_t* __restrict sy,
                                                      size_t bytes) noexcept {
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* sxp = reinterpret_cast<const __m256i*>(sx + pos);
        const auto* syp = reinterpret_cast<const __m256i*>(sy + pos);
        auto* dxp = reinterpret_cast<__m256i*>(dx + pos);
        auto* dyp = reinterpret_cast<__m256i*>(dy + pos);
        const __m256i x0 = _mm256_loadu_si256(sxp);
        const __m256i x1 = _mm256_loadu_si256(sxp + 1);
        _mm256_storeu_si256(dxp, _mm256_xor_si256(x0, _mm256_loadu_si256(syp)));
        _mm256_storeu_si256(dxp + 1, _mm256_xor_si256(x1, _mm256_loadu_si256(syp + 1)));
        _mm256_storeu_si256(dyp, x0);
        _mm256_storeu_si256(dyp + 1, x1);
    }
}

static CHEETAH_NOINLINE void tower_r2_fwd_oop_general(uint8_t* __restrict dx,
                                                        uint8_t* __restrict dy,
                                                        const uint8_t* __restrict sx,
                                                        const uint8_t* __restrict sy,
                                                        TowerTwiddle tw,
                                                        size_t bytes) noexcept {
    const __m256i vk0 = gf256_mulmat_256(tw.k0);
    const __m256i vk1 = gf256_mulmat_256(tw.k1);
    const __m256i vk2 = gf256_mulmat_256(tw.k2);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* sxp = reinterpret_cast<const __m256i*>(sx + pos);
        const auto* syp = reinterpret_cast<const __m256i*>(sy + pos);
        auto* dxp = reinterpret_cast<__m256i*>(dx + pos);
        auto* dyp = reinterpret_cast<__m256i*>(dy + pos);
        PlanarVec32 vx{_mm256_loadu_si256(sxp), _mm256_loadu_si256(sxp + 1)};
        PlanarVec32 vy{_mm256_loadu_si256(syp), _mm256_loadu_si256(syp + 1)};
        tower_butterfly_fwd_vec<TwiddleKind::General>(vx, vy, vk0, vk1, vk2);
        _mm256_storeu_si256(dxp, vx.lo);
        _mm256_storeu_si256(dxp + 1, vx.hi);
        _mm256_storeu_si256(dyp, vy.lo);
        _mm256_storeu_si256(dyp + 1, vy.hi);
    }
}

void tower_r2_fwd_oop_gfni(uint8_t* dx,
                                  uint8_t* dy,
                                  const uint8_t* sx,
                                  const uint8_t* sy,
                                  const TowerTwiddle& tw,
                                  size_t bytes) noexcept {
    if (tw.kind == TwiddleKind::Zero) {
        zero_bfly_fwd_oop_avx2(dx, dy, sx, sy, bytes);
    } else if (tw.kind == TwiddleKind::One) {
        unit_bfly_fwd_oop_avx2(dx, dy, sx, sy, bytes);
    } else if (tw.kind == TwiddleKind::Subfield) {
        sub_r2_fwd_oop_gfni(dx, dy, sx, sy, tw.k0, bytes);
    } else {
        tower_r2_fwd_oop_general(dx, dy, sx, sy, tw, bytes);
    }
}

static CHEETAH_NOINLINE void sub_r2_fwd_lo_only_oop_gfni(uint8_t* __restrict dx,
                                                           const uint8_t* __restrict sx,
                                                           const uint8_t* __restrict sy,
                                                           uint8_t w8,
                                                           size_t bytes) noexcept {
    const __m256i vw = gf256_mulmat_256(w8);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* sxp = reinterpret_cast<const __m256i*>(sx + pos);
        const auto* syp = reinterpret_cast<const __m256i*>(sy + pos);
        auto* dxp = reinterpret_cast<__m256i*>(dx + pos);
        _mm256_storeu_si256(dxp, _mm256_xor_si256(_mm256_loadu_si256(sxp),
                                                  gf256_mul_m256(_mm256_loadu_si256(syp), vw)));
        _mm256_storeu_si256(dxp + 1, _mm256_xor_si256(_mm256_loadu_si256(sxp + 1),
                                                      gf256_mul_m256(_mm256_loadu_si256(syp + 1), vw)));
    }
}

static CHEETAH_NOINLINE void tower_r2_fwd_lo_only_oop_general(uint8_t* __restrict dx,
                                                                const uint8_t* __restrict sx,
                                                                const uint8_t* __restrict sy,
                                                                TowerTwiddle tw,
                                                                size_t bytes) noexcept {
    const __m256i vk0 = gf256_mulmat_256(tw.k0);
    const __m256i vk1 = gf256_mulmat_256(tw.k1);
    const __m256i vk2 = gf256_mulmat_256(tw.k2);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* sxp = reinterpret_cast<const __m256i*>(sx + pos);
        const auto* syp = reinterpret_cast<const __m256i*>(sy + pos);
        auto* dxp = reinterpret_cast<__m256i*>(dx + pos);
        const PlanarVec32 vy{_mm256_loadu_si256(syp), _mm256_loadu_si256(syp + 1)};
        const PlanarVec32 prod = tower_mul_twiddle_vec<TwiddleKind::General>(vy, vk0, vk1, vk2);
        _mm256_storeu_si256(dxp, _mm256_xor_si256(_mm256_loadu_si256(sxp), prod.lo));
        _mm256_storeu_si256(dxp + 1, _mm256_xor_si256(_mm256_loadu_si256(sxp + 1), prod.hi));
    }
}

static CHEETAH_NOINLINE void xor_oop_avx2(uint8_t* __restrict dx,
                                            const uint8_t* __restrict sx,
                                            const uint8_t* __restrict sy,
                                            size_t bytes) noexcept {
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* sxp = reinterpret_cast<const __m256i*>(sx + pos);
        const auto* syp = reinterpret_cast<const __m256i*>(sy + pos);
        auto* dxp = reinterpret_cast<__m256i*>(dx + pos);
        _mm256_storeu_si256(dxp, _mm256_xor_si256(_mm256_loadu_si256(sxp), _mm256_loadu_si256(syp)));
        _mm256_storeu_si256(dxp + 1, _mm256_xor_si256(_mm256_loadu_si256(sxp + 1), _mm256_loadu_si256(syp + 1)));
    }
}

void tower_r2_fwd_lo_only_oop_gfni(uint8_t* dx,
                                          const uint8_t* sx,
                                          const uint8_t* sy,
                                          const TowerTwiddle& tw,
                                          size_t bytes) noexcept {
    if (tw.kind == TwiddleKind::Zero) {
        copy_mem_avx2(dx, sx, bytes);
    } else if (tw.kind == TwiddleKind::One) {
        xor_oop_avx2(dx, sx, sy, bytes);
    } else if (tw.kind == TwiddleKind::Subfield) {
        sub_r2_fwd_lo_only_oop_gfni(dx, sx, sy, tw.k0, bytes);
    } else {
        tower_r2_fwd_lo_only_oop_general(dx, sx, sy, tw, bytes);
    }
}

// Leaf-Ingress Zero-Copy Subfield Radix-8 IFFT reading directly from 8 shard pointers!
template <bool ZHi, bool AllPresent>
static CHEETAH_NOINLINE void sub_r8_inv_from_ptrs_t(uint8_t* __restrict dst_base,
                                                      size_t dst_stride,
                                                      const uint8_t* const* __restrict src8,
                                                      uint8_t present_mask,
                                                      const uint8_t* __restrict tw7,
                                                      size_t bytes) noexcept {
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        const uint8_t* const* s = src8;
        CHEETAH_ASM_KEEP("+r"(tw), "+r"(s));

        __m256i d0, d1, d2, d3, d4, d5, d6, d7;
        if constexpr (AllPresent) {
            d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[0] + pos));
            d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[1] + pos));
            d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[2] + pos));
            d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[3] + pos));
            d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[4] + pos));
            d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[5] + pos));
            d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[6] + pos));
            d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[7] + pos));
        } else {
            d0 = (present_mask & 0x01u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[0] + pos)) : _mm256_setzero_si256();
            d1 = (present_mask & 0x02u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[1] + pos)) : _mm256_setzero_si256();
            d2 = (present_mask & 0x04u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[2] + pos)) : _mm256_setzero_si256();
            d3 = (present_mask & 0x08u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[3] + pos)) : _mm256_setzero_si256();
            d4 = (present_mask & 0x10u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[4] + pos)) : _mm256_setzero_si256();
            d5 = (present_mask & 0x20u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[5] + pos)) : _mm256_setzero_si256();
            d6 = (present_mask & 0x40u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[6] + pos)) : _mm256_setzero_si256();
            d7 = (present_mask & 0x80u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[7] + pos)) : _mm256_setzero_si256();
        }

        // Stage +0 inverse
        {
            const __m256i vl0 = gf256_mulmat_256(tw[3]);
            const __m256i vl1 = gf256_mulmat_256(tw[4]);
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
        }
        {
            const __m256i vl2 = gf256_mulmat_256(tw[5]);
            const __m256i vl3 = gf256_mulmat_256(tw[6]);
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
            d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
        }
        // Stage +1 inverse
        {
            const __m256i vm0 = gf256_mulmat_256(tw[1]);
            const __m256i vm1 = gf256_mulmat_256(tw[2]);
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
            d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
        }
        // Stage +2 inverse
        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);
        if constexpr (!ZHi) {
            const __m256i vhi = gf256_mulmat_256(tw[0]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
            d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
        }

        uint8_t* dp = dst_base + pos;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d0); dp += dst_stride;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d1); dp += dst_stride;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d2); dp += dst_stride;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d3); dp += dst_stride;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d4); dp += dst_stride;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d5); dp += dst_stride;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d6); dp += dst_stride;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d7);
    }
}

void sub_r8_inv_from_ptrs_gfni(uint8_t* dst_base,
                                      size_t dst_stride,
                                      const uint8_t* const* src8,
                                      uint8_t present_mask,
                                      const uint8_t* tw7,
                                      size_t bytes) noexcept {
    if (bytes == 0u) return;
    if (present_mask == 0u) {
        for (uint32_t r = 0u; r < 8u; ++r) std::memset(dst_base + r * dst_stride, 0, bytes);
        return;
    }
    if (present_mask == 0xFFu) {
        if (tw7[0] == 0) sub_r8_inv_from_ptrs_t<true, true>(dst_base, dst_stride, src8, 0xFFu, tw7, bytes);
        else sub_r8_inv_from_ptrs_t<false, true>(dst_base, dst_stride, src8, 0xFFu, tw7, bytes);
    } else {
        if (tw7[0] == 0) sub_r8_inv_from_ptrs_t<true, false>(dst_base, dst_stride, src8, present_mask, tw7, bytes);
        else sub_r8_inv_from_ptrs_t<false, false>(dst_base, dst_stride, src8, present_mask, tw7, bytes);
    }
}

// Leaf-Ingress Zero-Copy Subfield Radix-4 IFFT (9 YMMs live, 0 spills!).
CHEETAH_NOINLINE void sub_r4_cantor_inv_from_ptrs_gfni(uint8_t* __restrict dst_base,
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
    const __m256i v02 = gf256_mulmat_256(m02);
    const __m256i v01 = gf256_mulmat_256(m01);
    const __m256i v23 = gf256_mulmat_256(m23);
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* const* s = src4;
        __m256i d0 = (present_mask & 1u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[0] + pos)) : _mm256_setzero_si256();
        __m256i d1 = (present_mask & 2u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[1] + pos)) : _mm256_setzero_si256();
        __m256i d2 = (present_mask & 4u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[2] + pos)) : _mm256_setzero_si256();
        __m256i d3 = (present_mask & 8u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[3] + pos)) : _mm256_setzero_si256();
        d1 = _mm256_xor_si256(d1, d0);
        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, v01));
        d3 = _mm256_xor_si256(d3, d2);
        d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, v23));
        d2 = _mm256_xor_si256(d2, d0);
        d3 = _mm256_xor_si256(d3, d1);
        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, v02));
        d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, v02));
        uint8_t* dp = dst_base + pos;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d0); dp += dst_stride;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d1); dp += dst_stride;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d2); dp += dst_stride;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d3);
    }
}

// Top-Stage Fused Subfield Radix-8 IFFT + XOR into `acc` (ZERO writes to `tmp`, ZERO xor_mem_avx2!).
template <bool ZHi>
static CHEETAH_NOINLINE void sub_r8_inv_xor_acc_gfni_t(uint8_t* __restrict acc_base,
                                                         const uint8_t* __restrict tmp_base,
                                                         size_t row_step,
                                                         const uint8_t* __restrict tw7,
                                                         size_t bytes) noexcept {
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        CHEETAH_ASM_KEEP("+r"(tw), "+r"(pos));

        const uint8_t* sp = tmp_base + pos;
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));

        {
            const __m256i vl0 = gf256_mulmat_256(tw[3]);
            const __m256i vl1 = gf256_mulmat_256(tw[4]);
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
        }
        {
            CHEETAH_ASM_KEEP("+r"(tw));
            const __m256i vl2 = gf256_mulmat_256(tw[5]);
            const __m256i vl3 = gf256_mulmat_256(tw[6]);
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
            d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
        }
        {
            CHEETAH_ASM_KEEP("+r"(tw));
            const __m256i vm0 = gf256_mulmat_256(tw[1]);
            const __m256i vm1 = gf256_mulmat_256(tw[2]);
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
            d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
        }
        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);
        if constexpr (!ZHi) {
            CHEETAH_ASM_KEEP("+r"(tw));
            const __m256i vhi = gf256_mulmat_256(tw[0]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
            d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
        }

        uint8_t* ap = acc_base + pos;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d0)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d1)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d2)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d3)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d4)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d5)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d6)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d7));
    }
}

void sub_r8_inv_xor_acc_gfni(uint8_t* acc_base,
                                    const uint8_t* tmp_base,
                                    size_t row_step,
                                    const uint8_t* tw7,
                                    size_t bytes) noexcept {
    if (tw7[0] == 0) sub_r8_inv_xor_acc_gfni_t<true>(acc_base, tmp_base, row_step, tw7, bytes);
    else sub_r8_inv_xor_acc_gfni_t<false>(acc_base, tmp_base, row_step, tw7, bytes);
}

// Top-Stage Fused Subfield Radix-4 IFFT + XOR into `acc` (9 YMMs live, 0 spills!).
CHEETAH_NOINLINE void sub_r4_cantor_inv_xor_acc_gfni(uint8_t* __restrict acc_base,
                                                              const uint8_t* __restrict tmp_base,
                                                              size_t row_step,
                                                              uint8_t m02,
                                                              uint8_t m01,
                                                              uint8_t m23,
                                                              size_t bytes) noexcept {
    const __m256i v02 = gf256_mulmat_256(m02);
    const __m256i v01 = gf256_mulmat_256(m01);
    const __m256i v23 = gf256_mulmat_256(m23);
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* sp = tmp_base + pos;
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));

        d1 = _mm256_xor_si256(d1, d0);
        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, v01));
        d3 = _mm256_xor_si256(d3, d2);
        d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, v23));
        d2 = _mm256_xor_si256(d2, d0);
        d3 = _mm256_xor_si256(d3, d1);
        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, v02));
        d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, v02));

        uint8_t* ap = acc_base + pos;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d0)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d1)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d2)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d3));
    }
}

// Top-Stage Fused Tower Cantor Radix-4 IFFT + XOR into `acc` (<= 11 YMMs, 0 spills on GCC 13 & Clang 20!).
template <bool Z02, bool Sub02>
static CHEETAH_NOINLINE void tower_r4_cantor_inv_xor_acc_gfni_t(uint8_t* __restrict acc_base,
                                                                  const uint8_t* __restrict tmp_base,
                                                                  size_t row_step,
                                                                  const TowerTwiddle* __restrict tw3,
                                                                  size_t bytes) noexcept {
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const TowerTwiddle* tw = tw3;
        CHEETAH_ASM_KEEP("+r"(tw), "+r"(pos));

        const uint8_t* sp = tmp_base + pos;
        PlanarVec32 a0{_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)),
                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32))}; sp += row_step;
        PlanarVec32 a1{_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)),
                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32))}; sp += row_step;
        a1 = tower_xor_vec(a1, a0);
        tower_mul_xor_lowreg(a0, a1, &tw[1]);

        CHEETAH_ASM_KEEP("+r"(tw), "+x"(a0.lo), "+x"(a0.hi), "+x"(a1.lo), "+x"(a1.hi));
        PlanarVec32 a2{_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)),
                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32))}; sp += row_step;
        PlanarVec32 a3{_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)),
                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32))};
        a3 = tower_xor_vec(a3, a2);
        tower_mul_xor_lowreg(a2, a3, &tw[2]);

        CHEETAH_ASM_KEEP("+r"(tw), "+x"(a2.lo), "+x"(a2.hi), "+x"(a3.lo), "+x"(a3.hi));
        a2 = tower_xor_vec(a2, a0);
        a3 = tower_xor_vec(a3, a1);
        if constexpr (Z02) {
            // Done: a2 ^= a0, a3 ^= a1
        } else if constexpr (Sub02) {
            const __m256i vk0 = gf256_mulmat_256(tw[0].k0);
            a0.lo = _mm256_xor_si256(a0.lo, gf256_mul_m256(a2.lo, vk0));
            a0.hi = _mm256_xor_si256(a0.hi, gf256_mul_m256(a2.hi, vk0));
            a1.lo = _mm256_xor_si256(a1.lo, gf256_mul_m256(a3.lo, vk0));
            a1.hi = _mm256_xor_si256(a1.hi, gf256_mul_m256(a3.hi, vk0));
        } else {
            tower_mul2_xor_lowreg(a0, a2, a1, a3, &tw[0]);
        }

        uint8_t* ap = acc_base + pos;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), a0.lo));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap + 32), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap + 32)), a0.hi)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), a1.lo));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap + 32), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap + 32)), a1.hi)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), a2.lo));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap + 32), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap + 32)), a2.hi)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), a3.lo));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap + 32), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap + 32)), a3.hi));
    }
}

void tower_r4_cantor_inv_xor_acc_gfni(uint8_t* acc_base,
                                             const uint8_t* tmp_base,
                                             size_t row_step,
                                             const TowerTwiddle& tw02,
                                             const TowerTwiddle& tw01,
                                             const TowerTwiddle& tw23,
                                             size_t bytes) noexcept {
    const TowerTwiddle tw3[3] = {tw02, tw01, tw23};
    if (tw02.kind == TwiddleKind::Zero) {
        tower_r4_cantor_inv_xor_acc_gfni_t<true, false>(acc_base, tmp_base, row_step, tw3, bytes);
    } else if (tw02.kind == TwiddleKind::Subfield || tw02.kind == TwiddleKind::One) {
        tower_r4_cantor_inv_xor_acc_gfni_t<false, true>(acc_base, tmp_base, row_step, tw3, bytes);
    } else {
        tower_r4_cantor_inv_xor_acc_gfni_t<false, false>(acc_base, tmp_base, row_step, tw3, bytes);
    }
}

// Top-Stage Fused Radix-2 IFFT + XOR into `acc` (both full and zero-hi pruned!).
static CHEETAH_NOINLINE void sub_r2_inv_xor_acc_gfni(uint8_t* __restrict ax,
                                                       uint8_t* __restrict ay,
                                                       const uint8_t* __restrict tx,
                                                       const uint8_t* __restrict ty,
                                                       uint8_t w8,
                                                       size_t bytes) noexcept {
    const __m256i vw = gf256_mulmat_256(w8);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* txp = reinterpret_cast<const __m256i*>(tx + pos);
        const auto* typ = reinterpret_cast<const __m256i*>(ty + pos);
        auto* axp = reinterpret_cast<__m256i*>(ax + pos);
        auto* ayp = reinterpret_cast<__m256i*>(ay + pos);
        const __m256i x0 = _mm256_loadu_si256(txp);
        const __m256i x1 = _mm256_loadu_si256(txp + 1);
        const __m256i y0 = _mm256_xor_si256(x0, _mm256_loadu_si256(typ));
        const __m256i y1 = _mm256_xor_si256(x1, _mm256_loadu_si256(typ + 1));
        const __m256i ox0 = _mm256_xor_si256(x0, gf256_mul_m256(y0, vw));
        const __m256i ox1 = _mm256_xor_si256(x1, gf256_mul_m256(y1, vw));
        _mm256_storeu_si256(axp, _mm256_xor_si256(_mm256_loadu_si256(axp), ox0));
        _mm256_storeu_si256(axp + 1, _mm256_xor_si256(_mm256_loadu_si256(axp + 1), ox1));
        _mm256_storeu_si256(ayp, _mm256_xor_si256(_mm256_loadu_si256(ayp), y0));
        _mm256_storeu_si256(ayp + 1, _mm256_xor_si256(_mm256_loadu_si256(ayp + 1), y1));
    }
}

static CHEETAH_NOINLINE void tower_r2_inv_xor_acc_general(uint8_t* __restrict ax,
                                                            uint8_t* __restrict ay,
                                                            const uint8_t* __restrict tx,
                                                            const uint8_t* __restrict ty,
                                                            TowerTwiddle tw,
                                                            size_t bytes) noexcept {
    const __m256i vk0 = gf256_mulmat_256(tw.k0);
    const __m256i vk1 = gf256_mulmat_256(tw.k1);
    const __m256i vk2 = gf256_mulmat_256(tw.k2);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* txp = reinterpret_cast<const __m256i*>(tx + pos);
        const auto* typ = reinterpret_cast<const __m256i*>(ty + pos);
        auto* axp = reinterpret_cast<__m256i*>(ax + pos);
        auto* ayp = reinterpret_cast<__m256i*>(ay + pos);
        PlanarVec32 vx{_mm256_loadu_si256(txp), _mm256_loadu_si256(txp + 1)};
        PlanarVec32 vy{_mm256_loadu_si256(typ), _mm256_loadu_si256(typ + 1)};
        tower_butterfly_inv_vec<TwiddleKind::General>(vx, vy, vk0, vk1, vk2);
        _mm256_storeu_si256(axp, _mm256_xor_si256(_mm256_loadu_si256(axp), vx.lo));
        _mm256_storeu_si256(axp + 1, _mm256_xor_si256(_mm256_loadu_si256(axp + 1), vx.hi));
        _mm256_storeu_si256(ayp, _mm256_xor_si256(_mm256_loadu_si256(ayp), vy.lo));
        _mm256_storeu_si256(ayp + 1, _mm256_xor_si256(_mm256_loadu_si256(ayp + 1), vy.hi));
    }
}

void tower_r2_inv_xor_acc_gfni(uint8_t* ax,
                                      uint8_t* ay,
                                      const uint8_t* tx,
                                      const uint8_t* ty,
                                      const TowerTwiddle& tw,
                                      size_t bytes) noexcept {
    if (tw.kind == TwiddleKind::Zero) {
        // x' = tx, y' = tx ^ ty -> ax ^= tx, ay ^= tx ^ ty
        sub_r2_inv_xor_acc_gfni(ax, ay, tx, ty, 0u, bytes);
    } else if (tw.kind == TwiddleKind::Subfield || tw.kind == TwiddleKind::One) {
        sub_r2_inv_xor_acc_gfni(ax, ay, tx, ty, tw.k0, bytes);
    } else {
        tower_r2_inv_xor_acc_general(ax, ay, tx, ty, tw, bytes);
    }
}

static CHEETAH_NOINLINE void tower_r2_inv_zero_hi_xor_acc_general(uint8_t* __restrict ax,
                                                                    uint8_t* __restrict ay,
                                                                    const uint8_t* __restrict tx,
                                                                    TowerTwiddle tw_1m,
                                                                    size_t bytes) noexcept {
    const __m256i vk0 = gf256_mulmat_256(tw_1m.k0);
    const __m256i vk1 = gf256_mulmat_256(tw_1m.k1);
    const __m256i vk2 = gf256_mulmat_256(tw_1m.k2);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* txp = reinterpret_cast<const __m256i*>(tx + pos);
        auto* axp = reinterpret_cast<__m256i*>(ax + pos);
        auto* ayp = reinterpret_cast<__m256i*>(ay + pos);
        const PlanarVec32 vx{_mm256_loadu_si256(txp), _mm256_loadu_si256(txp + 1)};
        _mm256_storeu_si256(ayp, _mm256_xor_si256(_mm256_loadu_si256(ayp), vx.lo));
        _mm256_storeu_si256(ayp + 1, _mm256_xor_si256(_mm256_loadu_si256(ayp + 1), vx.hi));
        const PlanarVec32 ox = tower_mul_twiddle_vec<TwiddleKind::General>(vx, vk0, vk1, vk2);
        _mm256_storeu_si256(axp, _mm256_xor_si256(_mm256_loadu_si256(axp), ox.lo));
        _mm256_storeu_si256(axp + 1, _mm256_xor_si256(_mm256_loadu_si256(axp + 1), ox.hi));
    }
}

static CHEETAH_NOINLINE void sub_r2_inv_zero_hi_xor_acc_gfni(uint8_t* __restrict ax,
                                                               uint8_t* __restrict ay,
                                                               const uint8_t* __restrict tx,
                                                               uint8_t w8,
                                                               size_t bytes) noexcept {
    const __m256i vw = gf256_mulmat_256(static_cast<uint8_t>(1u ^ w8));
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* txp = reinterpret_cast<const __m256i*>(tx + pos);
        auto* axp = reinterpret_cast<__m256i*>(ax + pos);
        auto* ayp = reinterpret_cast<__m256i*>(ay + pos);
        const __m256i v0 = _mm256_loadu_si256(txp);
        const __m256i v1 = _mm256_loadu_si256(txp + 1);
        _mm256_storeu_si256(ayp, _mm256_xor_si256(_mm256_loadu_si256(ayp), v0));
        _mm256_storeu_si256(ayp + 1, _mm256_xor_si256(_mm256_loadu_si256(ayp + 1), v1));
        _mm256_storeu_si256(axp, _mm256_xor_si256(_mm256_loadu_si256(axp), gf256_mul_m256(v0, vw)));
        _mm256_storeu_si256(axp + 1, _mm256_xor_si256(_mm256_loadu_si256(axp + 1), gf256_mul_m256(v1, vw)));
    }
}

void tower_r2_inv_zero_hi_xor_acc_gfni(uint8_t* ax,
                                              uint8_t* ay,
                                              const uint8_t* tx,
                                              const TowerTwiddle& tw,
                                              uint8_t alpha,
                                              size_t bytes) noexcept {
    if (tw.kind == TwiddleKind::Zero) {
        xor_mem_avx2(ax, tx, bytes);
        xor_mem_avx2(ay, tx, bytes);
    } else if (tw.kind == TwiddleKind::One) {
        xor_mem_avx2(ay, tx, bytes);
    } else if (tw.kind == TwiddleKind::Subfield) {
        sub_r2_inv_zero_hi_xor_acc_gfni(ax, ay, tx, tw.k0, bytes);
    } else {
        (void)alpha;
        const TowerTwiddle tw_1m{static_cast<uint8_t>(tw.k0 ^ 1u), tw.k1,
                                 static_cast<uint8_t>(tw.k2 ^ 1u), TwiddleKind::General};
        tower_r2_inv_zero_hi_xor_acc_general(ax, ay, tx, tw_1m, bytes);
    }
}

// Leaf-Egress Zero-Copy Subfield Radix-8 FFT writing directly to 8 parity shard pointers!
static inline void r2b_flush_nt_64b_burst(uint8_t* __restrict dst,
                                          const uint8_t* __restrict src,
                                          size_t cur) noexcept {
    size_t j = 0;
    for (; j + 64 <= cur; j += 64) {
        const __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + j));
        const __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + j + 32));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + j), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + j + 32), v1);
    }
    if (j + 32 <= cur) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + j),
                            _mm256_load_si256(reinterpret_cast<const __m256i*>(src + j)));
    }
}

template <bool ZHi, bool AllWrite, bool NtStore>
static CHEETAH_NOINLINE void sub_r8_fwd_to_ptrs_t(const uint8_t* __restrict src_base,
                                                    size_t src_stride,
                                                    uint8_t* const* __restrict dst8,
                                                    uint8_t write_mask,
                                                    const uint8_t* __restrict tw7,
                                                    size_t bytes) noexcept {
    if constexpr (NtStore) {
        constexpr size_t kStageB = 256u;
        alignas(64) uint8_t stage[8u * kStageB];
        uint8_t* stg = stage;
        CHEETAH_ASM_KEEP("+r"(stg));
        for (size_t base = 0; base + 32 <= bytes; ) {
            const size_t rem = (bytes - base) & ~size_t(31u);
            const size_t cur = (rem < kStageB) ? rem : kStageB;
            const uint8_t* sbase = src_base + base;
            for (size_t i = 0; i < cur; i += 32) {
                const uint8_t* tw = tw7;
                CHEETAH_ASM_KEEP("+r"(tw), "+r"(i));

                const uint8_t* sp = sbase + i;
                __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
                __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
                __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
                __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
                __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
                __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
                __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
                __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));

                if constexpr (!ZHi) {
                    const __m256i vhi = gf256_mulmat_256(tw[0]);
                    d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
                    d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
                    d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
                    d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
                }
                d4 = _mm256_xor_si256(d4, d0);
                d5 = _mm256_xor_si256(d5, d1);
                d6 = _mm256_xor_si256(d6, d2);
                d7 = _mm256_xor_si256(d7, d3);

                {
                    CHEETAH_ASM_KEEP("+r"(tw));
                    const __m256i vm0 = gf256_mulmat_256(tw[1]);
                    const __m256i vm1 = gf256_mulmat_256(tw[2]);
                    d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
                    d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
                    d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
                    d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
                    d2 = _mm256_xor_si256(d2, d0);
                    d3 = _mm256_xor_si256(d3, d1);
                    d6 = _mm256_xor_si256(d6, d4);
                    d7 = _mm256_xor_si256(d7, d5);
                }
                if constexpr (AllWrite) {
                    {
                        CHEETAH_ASM_KEEP("+r"(tw));
                        const __m256i vl0 = gf256_mulmat_256(tw[3]);
                        const __m256i vl1 = gf256_mulmat_256(tw[4]);
                        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
                        d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
                        d1 = _mm256_xor_si256(d1, d0);
                        d3 = _mm256_xor_si256(d3, d2);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 0u * kStageB + i), d0);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 1u * kStageB + i), d1);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 2u * kStageB + i), d2);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 3u * kStageB + i), d3);
                    }
                    {
                        CHEETAH_ASM_KEEP("+r"(tw));
                        const __m256i vl2 = gf256_mulmat_256(tw[5]);
                        const __m256i vl3 = gf256_mulmat_256(tw[6]);
                        d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
                        d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
                        d5 = _mm256_xor_si256(d5, d4);
                        d7 = _mm256_xor_si256(d7, d6);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 4u * kStageB + i), d4);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 5u * kStageB + i), d5);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 6u * kStageB + i), d6);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 7u * kStageB + i), d7);
                    }
                } else {
                    if (write_mask & 0x0Fu) {
                        CHEETAH_ASM_KEEP("+r"(tw));
                        const __m256i vl0 = gf256_mulmat_256(tw[3]);
                        const __m256i vl1 = gf256_mulmat_256(tw[4]);
                        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
                        d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
                        d1 = _mm256_xor_si256(d1, d0);
                        d3 = _mm256_xor_si256(d3, d2);
                        if (write_mask & 0x01u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 0u * kStageB + i), d0);
                        if (write_mask & 0x02u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 1u * kStageB + i), d1);
                        if (write_mask & 0x04u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 2u * kStageB + i), d2);
                        if (write_mask & 0x08u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 3u * kStageB + i), d3);
                    }
                    if (write_mask & 0xF0u) {
                        CHEETAH_ASM_KEEP("+r"(tw));
                        const __m256i vl2 = gf256_mulmat_256(tw[5]);
                        const __m256i vl3 = gf256_mulmat_256(tw[6]);
                        d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
                        d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
                        d5 = _mm256_xor_si256(d5, d4);
                        d7 = _mm256_xor_si256(d7, d6);
                        if (write_mask & 0x10u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 4u * kStageB + i), d4);
                        if (write_mask & 0x20u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 5u * kStageB + i), d5);
                        if (write_mask & 0x40u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 6u * kStageB + i), d6);
                        if (write_mask & 0x80u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 7u * kStageB + i), d7);
                    }
                }
            }
            if constexpr (AllWrite) {
                for (uint32_t k = 0; k < 8u; ++k) {
                    r2b_flush_nt_64b_burst(dst8[k] + base, stg + static_cast<size_t>(k) * kStageB, cur);
                }
            } else {
                for (uint32_t k = 0; k < 8u; ++k) {
                    if ((write_mask >> k) & 1u) {
                        r2b_flush_nt_64b_burst(dst8[k] + base, stg + static_cast<size_t>(k) * kStageB, cur);
                    }
                }
            }
            base += cur;
        }
        return;
    }
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        uint8_t* const* d = dst8;
        CHEETAH_ASM_KEEP("+r"(tw), "+r"(d), "+r"(pos));

        const uint8_t* sp = src_base + pos;
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));

        if constexpr (!ZHi) {
            const __m256i vhi = gf256_mulmat_256(tw[0]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
            d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
        }
        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);

        {
            CHEETAH_ASM_KEEP("+r"(tw));
            const __m256i vm0 = gf256_mulmat_256(tw[1]);
            const __m256i vm1 = gf256_mulmat_256(tw[2]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
            d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
        }
        {
            CHEETAH_ASM_KEEP("+r"(tw));
            const __m256i vl0 = gf256_mulmat_256(tw[3]);
            const __m256i vl1 = gf256_mulmat_256(tw[4]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
        }
        {
            CHEETAH_ASM_KEEP("+r"(tw));
            const __m256i vl2 = gf256_mulmat_256(tw[5]);
            const __m256i vl3 = gf256_mulmat_256(tw[6]);
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
            d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
        }

        auto store_lane = [&](uint8_t* ptr, __m256i v) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + pos), v);
        };
        if constexpr (AllWrite) {
            store_lane(d[0], d0); store_lane(d[1], d1); store_lane(d[2], d2); store_lane(d[3], d3);
            store_lane(d[4], d4); store_lane(d[5], d5); store_lane(d[6], d6); store_lane(d[7], d7);
        } else {
            if (write_mask & 0x01u) store_lane(d[0], d0);
            if (write_mask & 0x02u) store_lane(d[1], d1);
            if (write_mask & 0x04u) store_lane(d[2], d2);
            if (write_mask & 0x08u) store_lane(d[3], d3);
            if (write_mask & 0x10u) store_lane(d[4], d4);
            if (write_mask & 0x20u) store_lane(d[5], d5);
            if (write_mask & 0x40u) store_lane(d[6], d6);
            if (write_mask & 0x80u) store_lane(d[7], d7);
        }
    }
}

void sub_r8_fwd_to_ptrs_gfni(const uint8_t* src_base,
                                    size_t src_stride,
                                    uint8_t* const* dst8,
                                    uint8_t write_mask,
                                    const uint8_t* tw7,
                                    size_t bytes,
                                    bool nt_store) noexcept {
    if (write_mask == 0u) return;
    bool all_aligned = nt_store;
    if (all_aligned) {
        for (int k = 0; k < 8; ++k) {
            if (((write_mask >> k) & 1u) && (reinterpret_cast<uintptr_t>(dst8[k]) & 31u) != 0) {
                all_aligned = false;
                break;
            }
        }
    }
    const bool zhi = (tw7[0] == 0);
    if (write_mask == 0xFFu) {
        if (all_aligned) {
            if (zhi) sub_r8_fwd_to_ptrs_t<true, true, true>(src_base, src_stride, dst8, 0xFFu, tw7, bytes);
            else sub_r8_fwd_to_ptrs_t<false, true, true>(src_base, src_stride, dst8, 0xFFu, tw7, bytes);
        } else {
            if (zhi) sub_r8_fwd_to_ptrs_t<true, true, false>(src_base, src_stride, dst8, 0xFFu, tw7, bytes);
            else sub_r8_fwd_to_ptrs_t<false, true, false>(src_base, src_stride, dst8, 0xFFu, tw7, bytes);
        }
    } else {
        if (all_aligned) {
            if (zhi) sub_r8_fwd_to_ptrs_t<true, false, true>(src_base, src_stride, dst8, write_mask, tw7, bytes);
            else sub_r8_fwd_to_ptrs_t<false, false, true>(src_base, src_stride, dst8, write_mask, tw7, bytes);
        } else {
            if (zhi) sub_r8_fwd_to_ptrs_t<true, false, false>(src_base, src_stride, dst8, write_mask, tw7, bytes);
            else sub_r8_fwd_to_ptrs_t<false, false, false>(src_base, src_stride, dst8, write_mask, tw7, bytes);
        }
    }
}

template <bool NtStore>
static CHEETAH_NOINLINE void sub_r4_cantor_fwd_to_ptrs_t(const uint8_t* __restrict src_base,
                                                           size_t src_stride,
                                                           uint8_t* const* __restrict dst4,
                                                           uint8_t write_mask,
                                                           uint8_t m02,
                                                           uint8_t m01,
                                                           uint8_t m23,
                                                           size_t bytes) noexcept {
    const __m256i v02 = gf256_mulmat_256(m02);
    const __m256i v01 = gf256_mulmat_256(m01);
    const __m256i v23 = gf256_mulmat_256(m23);
    if constexpr (NtStore) {
        constexpr size_t kStageB = 256u;
        alignas(64) uint8_t stage[4u * kStageB];
        uint8_t* stg = stage;
        CHEETAH_ASM_KEEP("+r"(stg));
        for (size_t base = 0; base + 32 <= bytes; ) {
            const size_t rem = (bytes - base) & ~size_t(31u);
            const size_t cur = (rem < kStageB) ? rem : kStageB;
            const uint8_t* sbase = src_base + base;
            for (size_t i = 0; i < cur; i += 32) {
                const uint8_t* sp = sbase + i;
                __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
                __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
                __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
                __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
                d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, v02));
                d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, v02));
                d2 = _mm256_xor_si256(d2, d0);
                d3 = _mm256_xor_si256(d3, d1);
                d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, v01));
                d1 = _mm256_xor_si256(d1, d0);
                d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, v23));
                d3 = _mm256_xor_si256(d3, d2);
                if (write_mask & 1u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 0u * kStageB + i), d0);
                if (write_mask & 2u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 1u * kStageB + i), d1);
                if (write_mask & 4u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 2u * kStageB + i), d2);
                if (write_mask & 8u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 3u * kStageB + i), d3);
            }
            if (write_mask & 1u) r2b_flush_nt_64b_burst(dst4[0] + base, stg + 0u * kStageB, cur);
            if (write_mask & 2u) r2b_flush_nt_64b_burst(dst4[1] + base, stg + 1u * kStageB, cur);
            if (write_mask & 4u) r2b_flush_nt_64b_burst(dst4[2] + base, stg + 2u * kStageB, cur);
            if (write_mask & 8u) r2b_flush_nt_64b_burst(dst4[3] + base, stg + 3u * kStageB, cur);
            base += cur;
        }
        return;
    }
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* sp = src_base + pos;
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_stride;
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, v02));
        d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, v02));
        d2 = _mm256_xor_si256(d2, d0);
        d3 = _mm256_xor_si256(d3, d1);
        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, v01));
        d1 = _mm256_xor_si256(d1, d0);
        d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, v23));
        d3 = _mm256_xor_si256(d3, d2);
        auto st = [&](uint8_t* ptr, __m256i v) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + pos), v);
        };
        if (write_mask & 1u) st(dst4[0], d0);
        if (write_mask & 2u) st(dst4[1], d1);
        if (write_mask & 4u) st(dst4[2], d2);
        if (write_mask & 8u) st(dst4[3], d3);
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
    bool aligned = nt_store;
    if (aligned) {
        for (int k = 0; k < 4; ++k) {
            if (((write_mask >> k) & 1u) && (reinterpret_cast<uintptr_t>(dst4[k]) & 31u) != 0) {
                aligned = false;
                break;
            }
        }
    }
    if (aligned) sub_r4_cantor_fwd_to_ptrs_t<true>(src_base, src_stride, dst4, write_mask, m02, m01, m23, bytes);
    else sub_r4_cantor_fwd_to_ptrs_t<false>(src_base, src_stride, dst4, write_mask, m02, m01, m23, bytes);
}

// ============================================================================
// Direct Light-Loss Barycentric Repair Accumulators (1 <= E_data <= 4, 0 Spills!)
// Streams 1 pass over `K` surviving shards into 1..4 missing outputs in registers.
// ============================================================================

CHEETAH_NOINLINE void bary_accum_1_gfni(uint8_t* __restrict dst0,
                                                 const uint8_t* const* __restrict srcs,
                                                 const TowerTwiddle* __restrict tw0,
                                                 uint32_t count,
                                                 size_t off,
                                                 size_t len,
                                                 bool first_batch,
                                                 bool nt_store) noexcept {
    const bool use_nt = nt_store && ((reinterpret_cast<uintptr_t>(dst0 + off) & 31u) == 0);
    size_t pos = 0;
    for (; pos + 128 <= len; pos += 128) {
        const size_t cur = off + pos;
        PlanarVec32 a0, a1;
        if (first_batch) {
            a0 = {_mm256_setzero_si256(), _mm256_setzero_si256()};
            a1 = {_mm256_setzero_si256(), _mm256_setzero_si256()};
        } else {
            const auto* dp = reinterpret_cast<const __m256i*>(dst0 + cur);
            a0 = {_mm256_loadu_si256(dp), _mm256_loadu_si256(dp + 1)};
            a1 = {_mm256_loadu_si256(dp + 2), _mm256_loadu_si256(dp + 3)};
        }
        for (uint32_t j = 0; j < count; ++j) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + cur);
            const TowerTwiddle* tw = &tw0[j];
            CHEETAH_ASM_KEEP("+r"(tw));
            const PlanarVec32 x0{_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1)};
            const PlanarVec32 x1{_mm256_loadu_si256(sp + 2), _mm256_loadu_si256(sp + 3)};
            tower_mul_xor_lowreg(a0, x0, tw);
            tower_mul_xor_lowreg(a1, x1, tw);
        }
        auto* dp = reinterpret_cast<__m256i*>(dst0 + cur);
        if (use_nt) {
            _mm256_stream_si256(dp, a0.lo);
            _mm256_stream_si256(dp + 1, a0.hi);
            _mm256_stream_si256(dp + 2, a1.lo);
            _mm256_stream_si256(dp + 3, a1.hi);
        } else {
            _mm256_storeu_si256(dp, a0.lo);
            _mm256_storeu_si256(dp + 1, a0.hi);
            _mm256_storeu_si256(dp + 2, a1.lo);
            _mm256_storeu_si256(dp + 3, a1.hi);
        }
    }
    for (; pos + 64 <= len; pos += 64) {
        const size_t cur = off + pos;
        PlanarVec32 a0;
        if (first_batch) {
            a0 = {_mm256_setzero_si256(), _mm256_setzero_si256()};
        } else {
            const auto* dp = reinterpret_cast<const __m256i*>(dst0 + cur);
            a0 = {_mm256_loadu_si256(dp), _mm256_loadu_si256(dp + 1)};
        }
        for (uint32_t j = 0; j < count; ++j) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + cur);
            const TowerTwiddle* tw = &tw0[j];
            CHEETAH_ASM_KEEP("+r"(tw));
            const PlanarVec32 x0{_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1)};
            tower_mul_xor_lowreg(a0, x0, tw);
        }
        auto* dp = reinterpret_cast<__m256i*>(dst0 + cur);
        if (use_nt) {
            _mm256_stream_si256(dp, a0.lo);
            _mm256_stream_si256(dp + 1, a0.hi);
        } else {
            _mm256_storeu_si256(dp, a0.lo);
            _mm256_storeu_si256(dp + 1, a0.hi);
        }
    }
}

CHEETAH_NOINLINE void bary_accum_2_gfni(uint8_t* __restrict dst0,
                                                 uint8_t* __restrict dst1,
                                                 const uint8_t* const* __restrict srcs,
                                                 const TowerTwiddle* __restrict tw0,
                                                 const TowerTwiddle* __restrict tw1,
                                                 uint32_t count,
                                                 size_t off,
                                                 size_t len,
                                                 bool first_batch,
                                                 bool nt_store) noexcept {
    const bool use_nt = nt_store &&
                        ((reinterpret_cast<uintptr_t>(dst0 + off) & 31u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(dst1 + off) & 31u) == 0);
    for (size_t pos = 0; pos + 64 <= len; pos += 64) {
        const size_t cur = off + pos;
        PlanarVec32 a0, a1;
        if (first_batch) {
            a0 = {_mm256_setzero_si256(), _mm256_setzero_si256()};
            a1 = {_mm256_setzero_si256(), _mm256_setzero_si256()};
        } else {
            const auto* d0 = reinterpret_cast<const __m256i*>(dst0 + cur);
            const auto* d1 = reinterpret_cast<const __m256i*>(dst1 + cur);
            a0 = {_mm256_loadu_si256(d0), _mm256_loadu_si256(d0 + 1)};
            a1 = {_mm256_loadu_si256(d1), _mm256_loadu_si256(d1 + 1)};
        }
        for (uint32_t j = 0; j < count; ++j) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + cur);
            const PlanarVec32 x{_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1)};
            const TowerTwiddle* p0 = &tw0[j];
            const TowerTwiddle* p1 = &tw1[j];
            CHEETAH_ASM_KEEP("+r"(p0), "+r"(p1));
            tower_mul_xor_lowreg(a0, x, p0);
            tower_mul_xor_lowreg(a1, x, p1);
        }
        auto* d0 = reinterpret_cast<__m256i*>(dst0 + cur);
        auto* d1 = reinterpret_cast<__m256i*>(dst1 + cur);
        if (use_nt) {
            _mm256_stream_si256(d0, a0.lo); _mm256_stream_si256(d0 + 1, a0.hi);
            _mm256_stream_si256(d1, a1.lo); _mm256_stream_si256(d1 + 1, a1.hi);
        } else {
            _mm256_storeu_si256(d0, a0.lo); _mm256_storeu_si256(d0 + 1, a0.hi);
            _mm256_storeu_si256(d1, a1.lo); _mm256_storeu_si256(d1 + 1, a1.hi);
        }
    }
}

CHEETAH_NOINLINE void bary_accum_3_gfni(uint8_t* const* __restrict dsts,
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
    const bool use_nt = nt_store &&
                        (((reinterpret_cast<uintptr_t>(d0p) | reinterpret_cast<uintptr_t>(d1p) |
                           reinterpret_cast<uintptr_t>(d2p)) & 31u) == 0);
    for (size_t pos = 0; pos + 64 <= len; pos += 64) {
        PlanarVec32 a0, a1, a2;
        if (first_batch) {
            a0 = {_mm256_setzero_si256(), _mm256_setzero_si256()};
            a1 = {_mm256_setzero_si256(), _mm256_setzero_si256()};
            a2 = {_mm256_setzero_si256(), _mm256_setzero_si256()};
        } else {
            a0 = {_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0p + pos)),
                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0p + pos + 32))};
            a1 = {_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1p + pos)),
                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1p + pos + 32))};
            a2 = {_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2p + pos)),
                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2p + pos + 32))};
        }
        const size_t cur = off + pos;
        for (uint32_t j = 0; j < count; ++j) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + cur);
            const PlanarVec32 x{_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1)};
            const TowerTwiddle* p0 = &tw0[j];
            const TowerTwiddle* p1 = &tw1[j];
            const TowerTwiddle* p2 = &tw2[j];
            CHEETAH_ASM_KEEP("+r"(p0), "+r"(p1), "+r"(p2));
            tower_mul_xor_lowreg(a0, x, p0);
            tower_mul_xor_lowreg(a1, x, p1);
            tower_mul_xor_lowreg(a2, x, p2);
        }
        if (use_nt) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d0p + pos), a0.lo);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d0p + pos + 32), a0.hi);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d1p + pos), a1.lo);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d1p + pos + 32), a1.hi);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d2p + pos), a2.lo);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d2p + pos + 32), a2.hi);
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0p + pos), a0.lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0p + pos + 32), a0.hi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1p + pos), a1.lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1p + pos + 32), a1.hi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2p + pos), a2.lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2p + pos + 32), a2.hi);
        }
    }
}

CHEETAH_NOINLINE void bary_accum_4_gfni(uint8_t* const* __restrict dsts,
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
    const bool use_nt = nt_store &&
                        (((reinterpret_cast<uintptr_t>(d0p) | reinterpret_cast<uintptr_t>(d1p) |
                           reinterpret_cast<uintptr_t>(d2p) | reinterpret_cast<uintptr_t>(d3p)) & 31u) == 0);
    for (size_t pos = 0; pos + 64 <= len; pos += 64) {
        PlanarVec32 a0, a1, a2, a3;
        if (first_batch) {
            a0 = {_mm256_setzero_si256(), _mm256_setzero_si256()};
            a1 = {_mm256_setzero_si256(), _mm256_setzero_si256()};
            a2 = {_mm256_setzero_si256(), _mm256_setzero_si256()};
            a3 = {_mm256_setzero_si256(), _mm256_setzero_si256()};
        } else {
            a0 = {_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0p + pos)),
                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0p + pos + 32))};
            a1 = {_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1p + pos)),
                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1p + pos + 32))};
            a2 = {_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2p + pos)),
                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2p + pos + 32))};
            a3 = {_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3p + pos)),
                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3p + pos + 32))};
        }
        const size_t cur = off + pos;
        for (uint32_t j = 0; j < count; ++j) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + cur);
            const PlanarVec32 x{_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1)};
            const TowerTwiddle* p0 = &tw0[j];
            const TowerTwiddle* p1 = &tw1[j];
            const TowerTwiddle* p2 = &tw2[j];
            const TowerTwiddle* p3 = &tw3[j];
            CHEETAH_ASM_KEEP("+r"(p0), "+r"(p1), "+r"(p2), "+r"(p3));
            tower_mul_xor_lowreg(a0, x, p0);
            tower_mul_xor_lowreg(a1, x, p1);
            tower_mul_xor_lowreg(a2, x, p2);
            tower_mul_xor_lowreg(a3, x, p3);
        }
        if (use_nt) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d0p + pos), a0.lo);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d0p + pos + 32), a0.hi);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d1p + pos), a1.lo);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d1p + pos + 32), a1.hi);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d2p + pos), a2.lo);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d2p + pos + 32), a2.hi);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d3p + pos), a3.lo);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d3p + pos + 32), a3.hi);
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0p + pos), a0.lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0p + pos + 32), a0.hi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1p + pos), a1.lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1p + pos + 32), a1.hi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2p + pos), a2.lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2p + pos + 32), a2.hi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3p + pos), a3.lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3p + pos + 32), a3.hi);
        }
    }
}

// ============================================================================
// Exact General-Basis Formal Derivative (Cantor 0-mul & Arbitrary Non-Cantor!)
//   d[r] = XOR_{bit_j(r) == 0} (c_j / b_j) * c[r | 2^j],   d[n-1] = 0.
// ============================================================================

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
        size_t off = col_begin;
        for (; off + 64u <= vec_end; off += 64u) {
            const uint8_t* s0 = srcs[0] + off;
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32u));
            for (uint32_t k = 1u; k < cnt; ++k) {
                const uint8_t* sk = srcs[k] + off;
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sk)));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sk + 32u)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), a1);
        }
        if (off + 32u <= vec_end) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + off));
            for (uint32_t k = 1u; k < cnt; ++k) {
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[k] + off)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
        }
    }
}

CHEETAH_NOINLINE void formal_deriv_general_row_gfni(uint8_t* slab,
                                                             uint32_t r,
                                                             uint32_t n,
                                                             size_t stride,
                                                             size_t col_begin,
                                                             size_t col_end,
                                                             const TowerTwiddle* deriv_tw) noexcept {
    uint8_t* dst = slab + static_cast<size_t>(r) * stride + col_begin;
    const size_t len = col_end - col_begin;
    std::memset(dst, 0, len);
    const uint32_t log_n = log2_pow2_u32(n);
    for (uint32_t j = 0; j < log_n; ++j) {
        const uint32_t bit = uint32_t{1} << j;
        if ((r & bit) == 0) {
            const uint8_t* src = slab + static_cast<size_t>(r | bit) * stride + col_begin;
            tower_scale_xor_mem_gfni(dst, src, deriv_tw[j], len);
        }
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
    size_t off = 0u;
    for (; off + 64u <= vec_bytes; off += 64u) {
        const uint8_t* s0 = srcs[0] + off;
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32u));
        for (uint32_t k = 1u; k < cnt; ++k) {
            const uint8_t* sk = srcs[k] + off;
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sk)));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sk + 32u)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), a1);
    }
    if (off + 32u <= vec_bytes) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + off));
        for (uint32_t k = 1u; k < cnt; ++k) {
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[k] + off)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
    }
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
            for (size_t off = 0u; off + 64u <= slen; off += 64u) {
                __m256i u0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb[0] + off));
                __m256i u1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb[0] + off + 32u));
                for (uint32_t k = 1u; k < c; ++k) {
                    u0 = _mm256_xor_si256(u0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb[k] + off)));
                    u1 = _mm256_xor_si256(u1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb[k] + off + 32u)));
                }
                if (p == 0u) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + off), u0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + off + 32u), u1);
                } else {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + off),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + off)), u0));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + off + 32u),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + off + 32u)), u1));
                }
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
        if (cnt == 0u) continue;
        const uint32_t boff = batch_off[b];
        const uint8_t* fb[32];
        for (uint32_t k = 0u; k < cnt; ++k) fb[k] = shards[clean_slots[boff + k]] + sub;
        const uint8_t* qb = q_byte_col4 + static_cast<size_t>(b) * 4u;
        const __m256i m0 = gf256_mulmat_256(qb[0]);
        const __m256i m1 = gf256_mulmat_256(qb[1]);
        const __m256i m2 = gf256_mulmat_256(qb[2]);
        const __m256i m3 = gf256_mulmat_256(qb[3]);

        for (size_t off = 0u; off + 64u <= slen; off += 64u) {
            __m256i f0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fb[0] + off));
            __m256i f1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fb[0] + off + 32u));
            for (uint32_t k = 1u; k < cnt; ++k) {
                f0 = _mm256_xor_si256(f0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fb[k] + off)));
                f1 = _mm256_xor_si256(f1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fb[k] + off + 32u)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_sub[0] + off),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_sub[0] + off)), gf256_mul_m256(f0, m0)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_sub[0] + off + 32u),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_sub[0] + off + 32u)), gf256_mul_m256(f1, m0)));
            if (num_dst > 1u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_sub[1] + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_sub[1] + off)), gf256_mul_m256(f0, m1)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_sub[1] + off + 32u),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_sub[1] + off + 32u)), gf256_mul_m256(f1, m1)));
                if (num_dst > 2u) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_sub[2] + off),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_sub[2] + off)), gf256_mul_m256(f0, m2)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_sub[2] + off + 32u),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_sub[2] + off + 32u)), gf256_mul_m256(f1, m2)));
                    if (num_dst > 3u) {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_sub[3] + off),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_sub[3] + off)), gf256_mul_m256(f0, m3)));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_sub[3] + off + 32u),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_sub[3] + off + 32u)), gf256_mul_m256(f1, m3)));
                    }
                }
            }
        }
    }
}

CHEETAH_NOINLINE void quotient_strip_tower_gfni(uint8_t* const dsts[4],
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
            for (size_t off = 0u; off + 64u <= slen; off += 64u) {
                __m256i u0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb[0] + off));
                __m256i u1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb[0] + off + 32u));
                for (uint32_t k = 1u; k < c; ++k) {
                    u0 = _mm256_xor_si256(u0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb[k] + off)));
                    u1 = _mm256_xor_si256(u1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb[k] + off + 32u)));
                }
                if (p == 0u) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + off), u0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + off + 32u), u1);
                } else {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + off),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + off)), u0));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + off + 32u),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + off + 32u)), u1));
                }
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
        if (cnt == 0u) continue;
        const uint32_t boff = batch_off[b];
        const uint8_t* fb[32];
        for (uint32_t k = 0u; k < cnt; ++k) fb[k] = shards[clean_slots[boff + k]] + sub;
        const TowerTwiddle* tw = q_tw_col4 + static_cast<size_t>(b) * 4u;

        for (size_t off = 0u; off + 64u <= slen; off += 64u) {
            __m256i xlo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fb[0] + off));
            __m256i xhi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fb[0] + off + 32u));
            for (uint32_t k = 1u; k < cnt; ++k) {
                xlo = _mm256_xor_si256(xlo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fb[k] + off)));
                xhi = _mm256_xor_si256(xhi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fb[k] + off + 32u)));
            }
            const PlanarVec32 x{xlo, xhi};
            uint8_t* const* dp_arr = dst_sub;
            const TowerTwiddle* twp = tw;
            CHEETAH_ASM_KEEP("+r"(dp_arr), "+r"(twp));
            for (uint32_t ei = 0u; ei < num_dst; ++ei) {
                uint8_t* dp = dp_arr[ei] + off;
                PlanarVec32 a{
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 32u)),
                };
                const TowerTwiddle* te = twp + ei;
                CHEETAH_ASM_KEEP("+r"(te));
                tower_mul_xor_lowreg(a, x, te);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), a.lo);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + 32u), a.hi);
            }
        }
    }
}

}  // namespace cheetah_core::r2b_gfni

#endif  // defined(__x86_64__) || defined(_M_X64)
