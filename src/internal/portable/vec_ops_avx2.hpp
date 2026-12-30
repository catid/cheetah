#pragma once

// Pure x86 AVX2 (WITHOUT GFNI!) VecOps (32B vpshufb split-nibble LUT over 0x11D).
// Compiled with -mavx2 -mno-gfni -mno-avx512* -mno-bmi -mno-bmi2 -mno-popcnt.
// Targets Haswell, Broadwell, Skylake, Coffee Lake, AMD Zen 1/2/3 (no GFNI).
// Strictly <= 10 YMMs live per inner loop -> 0 YMM spills, 0 GFNI/BMI/POPCNT/EVEX,
// 0 STL, 0 COMDAT.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "cheetah_compiler.hpp"
#include "core/gf65536_tower.hpp"
#include "split_nibble_tables.hpp"

namespace {

template <typename T>
CHEETAH_FORCE_INLINE const T* avx2_pin_ptr(const T* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(p));
#endif
    return p;
}

CHEETAH_FORCE_INLINE __m256i avx2_broadcast_16B(const uint8_t* ptr) noexcept {
    return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)));
}

CHEETAH_FORCE_INLINE __m256i avx2_gf_mul_vec(
    __m256i x, __m256i lo_tbl, __m256i hi_tbl, __m256i mask_0f) noexcept {
    const __m256i lo_nib = _mm256_and_si256(x, mask_0f);
    const __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
    return _mm256_xor_si256(_mm256_shuffle_epi8(lo_tbl, lo_nib),
                            _mm256_shuffle_epi8(hi_tbl, hi_nib));
}

CHEETAH_FORCE_INLINE __m256i avx2_gf_mul_byte(
    __m256i x, uint8_t c, __m256i mask_0f) noexcept {
    const NibblePair& np = kNibblePairTbl.entry[c];
    const __m256i lo_tbl = avx2_broadcast_16B(np.lo);
    const __m256i hi_tbl = avx2_broadcast_16B(np.hi);
    return avx2_gf_mul_vec(x, lo_tbl, hi_tbl, mask_0f);
}

CHEETAH_FORCE_INLINE __m256i avx2_gf_mul_nibbles(
    __m256i lo_nib, __m256i hi_nib, uint8_t c) noexcept {
    const NibblePair& np = kNibblePairTbl.entry[c];
    const __m256i lo_tbl = avx2_broadcast_16B(np.lo);
    const __m256i hi_tbl = avx2_broadcast_16B(np.hi);
    return _mm256_xor_si256(_mm256_shuffle_epi8(lo_tbl, lo_nib),
                            _mm256_shuffle_epi8(hi_tbl, hi_nib));
}

CHEETAH_FORCE_INLINE __m128i avx2_gf_mul_vec_128(
    __m128i x, __m128i lo_tbl, __m128i hi_tbl, __m128i mask_0f) noexcept {
    const __m128i lo_nib = _mm_and_si128(x, mask_0f);
    const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
    return _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, lo_nib),
                         _mm_shuffle_epi8(hi_tbl, hi_nib));
}

CHEETAH_FORCE_INLINE __m128i avx2_gf_mul_byte_128(
    __m128i x, uint8_t c, __m128i mask_0f) noexcept {
    const NibblePair& np = kNibblePairTbl.entry[c];
    const __m128i lo_tbl = _mm_load_si128(reinterpret_cast<const __m128i*>(np.lo));
    const __m128i hi_tbl = _mm_load_si128(reinterpret_cast<const __m128i*>(np.hi));
    return avx2_gf_mul_vec_128(x, lo_tbl, hi_tbl, mask_0f);
}

alignas(32) static constexpr int8_t kAvx2DeinterleaveShuf[32] = {
    0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
    0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15};
alignas(32) static constexpr int8_t kAvx2InterleaveShuf[32] = {
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15};
alignas(32) static constexpr int8_t kAvx2FwhtShuf32[32] = {
    0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
    0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15};

CHEETAH_FORCE_INLINE void avx2_deinterleave_64B_regs(
    const uint8_t* src, __m256i shuf_de, __m256i& out_lo, __m256i& out_hi) noexcept {
    const __m256i t0 = _mm256_shuffle_epi8(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)), shuf_de);
    const __m256i t1 = _mm256_shuffle_epi8(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32u)), shuf_de);
    out_lo = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(t0, t1), 0xD8);
    out_hi = _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(t0, t1), 0xD8);
}

CHEETAH_FORCE_INLINE void avx2_interleave_64B_regs(
    uint8_t* dst, __m256i lo, __m256i hi, __m256i shuf_re) noexcept {
    const __m256i p0 = _mm256_permute4x64_epi64(lo, 0xD8);
    const __m256i p1 = _mm256_permute4x64_epi64(hi, 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),
                        _mm256_shuffle_epi8(_mm256_unpacklo_epi64(p0, p1), shuf_re));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32u),
                        _mm256_shuffle_epi8(_mm256_unpackhi_epi64(p0, p1), shuf_re));
}

CHEETAH_FORCE_INLINE void avx2_gf16_acc_one_256(
    __m256i v0, __m256i v1, const cheetah_core::TowerTwiddle& m,
    __m256i mask_0f, __m256i& d0, __m256i& d1) noexcept {
    if (m.k0 != 0u) {
        const __m256i p0 = avx2_gf_mul_byte(v0, m.k0, mask_0f);
        d0 = _mm256_xor_si256(d0, p0);
        d1 = _mm256_xor_si256(d1, p0);
    }
    if (m.k1 != 0u) {
        d0 = _mm256_xor_si256(d0, avx2_gf_mul_byte(v1, m.k1, mask_0f));
    }
    if (m.k2 != 0u) {
        d1 = _mm256_xor_si256(d1, avx2_gf_mul_byte(_mm256_xor_si256(v0, v1), m.k2, mask_0f));
    }
}

CHEETAH_FORCE_INLINE void avx2_gf16_acc_both_256(
    __m256i v0, __m256i v1, const cheetah_core::TowerTwiddle& m,
    __m256i mask_0f, __m256i& a0, __m256i& a1, __m256i& a2, __m256i& a3) noexcept {
    if (m.k0 != 0u) {
        const __m256i p0 = avx2_gf_mul_byte(v0, m.k0, mask_0f);
        a0 = _mm256_xor_si256(a0, p0);
        a1 = _mm256_xor_si256(a1, p0);
        a2 = _mm256_xor_si256(a2, p0);
        a3 = _mm256_xor_si256(a3, p0);
    }
    if (m.k1 != 0u) {
        const __m256i p1 = avx2_gf_mul_byte(v1, m.k1, mask_0f);
        a0 = _mm256_xor_si256(a0, p1);
        a2 = _mm256_xor_si256(a2, p1);
    }
    if (m.k2 != 0u) {
        const __m256i p2 = avx2_gf_mul_byte(_mm256_xor_si256(v0, v1), m.k2, mask_0f);
        a1 = _mm256_xor_si256(a1, p2);
        a3 = _mm256_xor_si256(a3, p2);
    }
}

CHEETAH_FORCE_INLINE void avx2_gf16_acc_one_128(
    __m128i v0, __m128i v1, const cheetah_core::TowerTwiddle& m,
    __m128i mask_0f, __m128i& d0, __m128i& d1) noexcept {
    if (m.k0 != 0u) {
        const __m128i p0 = avx2_gf_mul_byte_128(v0, m.k0, mask_0f);
        d0 = _mm_xor_si128(d0, p0);
        d1 = _mm_xor_si128(d1, p0);
    }
    if (m.k1 != 0u) {
        d0 = _mm_xor_si128(d0, avx2_gf_mul_byte_128(v1, m.k1, mask_0f));
    }
    if (m.k2 != 0u) {
        d1 = _mm_xor_si128(d1, avx2_gf_mul_byte_128(_mm_xor_si128(v0, v1), m.k2, mask_0f));
    }
}

CHEETAH_FORCE_INLINE void avx2_gf16_acc_both_128(
    __m128i v0, __m128i v1, const cheetah_core::TowerTwiddle& m,
    __m128i mask_0f, __m128i& a0, __m128i& a1, __m128i& a2, __m128i& a3) noexcept {
    if (m.k0 != 0u) {
        const __m128i p0 = avx2_gf_mul_byte_128(v0, m.k0, mask_0f);
        a0 = _mm_xor_si128(a0, p0);
        a1 = _mm_xor_si128(a1, p0);
        a2 = _mm_xor_si128(a2, p0);
        a3 = _mm_xor_si128(a3, p0);
    }
    if (m.k1 != 0u) {
        const __m128i p1 = avx2_gf_mul_byte_128(v1, m.k1, mask_0f);
        a0 = _mm_xor_si128(a0, p1);
        a2 = _mm_xor_si128(a2, p1);
    }
    if (m.k2 != 0u) {
        const __m128i p2 = avx2_gf_mul_byte_128(_mm_xor_si128(v0, v1), m.k2, mask_0f);
        a1 = _mm_xor_si128(a1, p2);
        a3 = _mm_xor_si128(a3, p2);
    }
}

// Pure-AVX2 mod-65535 arithmetic (zero EVEX/GFNI).
CHEETAH_FORCE_INLINE __m256i avx2_canon_mod65535_256(__m256i x, __m256i all_ones) noexcept {
    return _mm256_andnot_si256(_mm256_cmpeq_epi16(x, all_ones), x);
}

CHEETAH_FORCE_INLINE __m256i avx2_add_mod65535_256(__m256i a, __m256i b, __m256i all_ones) noexcept {
    const __m256i sum = _mm256_add_epi16(a, b);
    const __m256i sat = _mm256_adds_epu16(a, b);
    const __m256i ge_65535 = _mm256_cmpeq_epi16(sat, all_ones);
    return _mm256_sub_epi16(sum, ge_65535);
}

CHEETAH_FORCE_INLINE void avx2_fwht_bfly_256(__m256i& a, __m256i& b, __m256i all_ones) noexcept {
    const __m256i nb = _mm256_xor_si256(b, all_ones);
    const __m256i s = avx2_add_mod65535_256(a, b, all_ones);
    const __m256i d = avx2_add_mod65535_256(a, nb, all_ones);
    a = s;
    b = d;
}

CHEETAH_FORCE_INLINE __m128i avx2_canon_mod65535_128(__m128i x, __m128i all_ones) noexcept {
    return _mm_andnot_si128(_mm_cmpeq_epi16(x, all_ones), x);
}

CHEETAH_FORCE_INLINE __m128i avx2_add_mod65535_128(__m128i a, __m128i b, __m128i all_ones) noexcept {
    const __m128i sum = _mm_add_epi16(a, b);
    const __m128i sat = _mm_adds_epu16(a, b);
    const __m128i ge_65535 = _mm_cmpeq_epi16(sat, all_ones);
    return _mm_sub_epi16(sum, ge_65535);
}

CHEETAH_FORCE_INLINE void avx2_fwht_bfly_128(__m128i& a, __m128i& b, __m128i all_ones) noexcept {
    const __m128i nb = _mm_xor_si128(b, all_ones);
    const __m128i s = avx2_add_mod65535_128(a, b, all_ones);
    const __m128i d = avx2_add_mod65535_128(a, nb, all_ones);
    a = s;
    b = d;
}

struct Avx2LutOps {
    static constexpr const char* kName = "AVX2";
    static constexpr bool kHasSimdProjectDot = true;
    static constexpr bool kHasSimdEvalPolyGf8 = true;
    static constexpr bool kHasSimdBary32 = true;
    static constexpr bool kHasSimdDeinterleave = true;
    static constexpr bool kHasSimdGf16Matmul = true;
    static constexpr bool kHasSimdFwht65535 = true;
    static constexpr bool kHasSimdEvalLocatorGf8 = true;
    static constexpr bool kHasSimdGf8R8 = true;
    static constexpr bool kHasSimdTower32Fused = true;

    CHEETAH_NOINLINE static void deinterleave_64B(uint8_t* __restrict dst_planar,
                                                  const uint8_t* __restrict src_interleaved,
                                                  size_t bytes) noexcept {
        const __m256i shuf = _mm256_load_si256(reinterpret_cast<const __m256i*>(kAvx2DeinterleaveShuf));
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            __m256i lo, hi;
            avx2_deinterleave_64B_regs(src_interleaved + off, shuf, lo, hi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_planar + off), lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_planar + off + 32u), hi);
        }
    }

    CHEETAH_NOINLINE static void interleave_64B(uint8_t* __restrict dst_interleaved,
                                                const uint8_t* __restrict src_planar,
                                                size_t bytes) noexcept {
        const __m256i shuf = _mm256_load_si256(reinterpret_cast<const __m256i*>(kAvx2InterleaveShuf));
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_planar + off));
            const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_planar + off + 32u));
            avx2_interleave_64B_regs(dst_interleaved + off, lo, hi, shuf);
        }
    }

    static void sfence() noexcept {
        _mm_sfence();
    }

    CHEETAH_NOINLINE static void xor_buf(uint8_t* __restrict dst,
                                          const uint8_t* __restrict src,
                                          size_t nbytes) noexcept {
        size_t i = 0;
        for (; i + 128u <= nbytes; i += 128u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
            const __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64));
            const __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96));
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32));
            const __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 64));
            const __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 96));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d0, s0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32), _mm256_xor_si256(d1, s1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64), _mm256_xor_si256(d2, s2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96), _mm256_xor_si256(d3, s3));
        }
        for (; i + 32u <= nbytes; i += 32u) {
            const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d, s));
        }
        for (; i < nbytes; ++i) {
            dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
        }
    }

    CHEETAH_NOINLINE static void scale_buf(uint8_t* dst,
                                            const uint8_t* src,
                                            size_t nbytes,
                                            uint8_t c) noexcept {
        if (nbytes == 0u) return;
        if (c == 0u) {
            std::memset(dst, 0, nbytes);
            return;
        }
        if (c == 1u) {
            if (dst != src) std::memcpy(dst, src, nbytes);
            return;
        }
        const __m256i lo_tbl = avx2_broadcast_16B(kNibblePairTbl.entry[c].lo);
        const __m256i hi_tbl = avx2_broadcast_16B(kNibblePairTbl.entry[c].hi);
        [[maybe_unused]] const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        size_t i = 0;
        for (; i + 64u <= nbytes; i += 64u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                avx2_gf_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32),
                                avx2_gf_mul_vec(v1, lo_tbl, hi_tbl, mask_0f));
        }
        for (; i + 32u <= nbytes; i += 32u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                avx2_gf_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
        }
        for (; i < nbytes; ++i) {
            const uint8_t x = src[i];
            dst[i] = static_cast<uint8_t>(kNibblePairTbl.entry[c].lo[x & 0x0F] ^ kNibblePairTbl.entry[c].hi[x >> 4]);
        }
    }

    CHEETAH_NOINLINE static void scale_xor_buf(uint8_t* __restrict dst,
                                                const uint8_t* __restrict src,
                                                size_t nbytes,
                                                uint8_t c) noexcept {
        if (c == 0u) return;
        if (c == 1u) {
            xor_buf(dst, src, nbytes);
            return;
        }
        const __m256i lo_tbl = avx2_broadcast_16B(kNibblePairTbl.entry[c].lo);
        const __m256i hi_tbl = avx2_broadcast_16B(kNibblePairTbl.entry[c].hi);
        [[maybe_unused]] const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        size_t i = 0;
        for (; i + 64u <= nbytes; i += 64u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                _mm256_xor_si256(d0, avx2_gf_mul_vec(s0, lo_tbl, hi_tbl, mask_0f)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32),
                                _mm256_xor_si256(d1, avx2_gf_mul_vec(s1, lo_tbl, hi_tbl, mask_0f)));
        }
        for (; i + 32u <= nbytes; i += 32u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                _mm256_xor_si256(d0, avx2_gf_mul_vec(s0, lo_tbl, hi_tbl, mask_0f)));
        }
        for (; i < nbytes; ++i) {
            const uint8_t x = src[i];
            dst[i] = static_cast<uint8_t>(
                dst[i] ^ kNibblePairTbl.entry[c].lo[x & 0x0F] ^ kNibblePairTbl.entry[c].hi[x >> 4]);
        }
    }

    CHEETAH_NOINLINE static void affine_inplace(uint8_t* __restrict buf,
                                                 uint64_t mat,
                                                 size_t nbytes) noexcept {
        if (mat == 0x0102040810204080ULL) return;
        alignas(16) uint8_t lo[16], hi[16];
        build_affine_nibble_tables(mat, lo, hi);
        const __m256i lo_tbl = avx2_broadcast_16B(lo);
        const __m256i hi_tbl = avx2_broadcast_16B(hi);
        [[maybe_unused]] const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        size_t i = 0;
        for (; i + 64u <= nbytes; i += 64u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf + i),
                                avx2_gf_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf + i + 32),
                                avx2_gf_mul_vec(v1, lo_tbl, hi_tbl, mask_0f));
        }
        for (; i + 32u <= nbytes; i += 32u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf + i),
                                avx2_gf_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
        }
        for (; i < nbytes; ++i) {
            const uint8_t x = buf[i];
            buf[i] = static_cast<uint8_t>(lo[x & 0x0F] ^ hi[x >> 4]);
        }
    }

    CHEETAH_NOINLINE static void gf8_r2_fwd(uint8_t* __restrict x,
                                             uint8_t* __restrict y,
                                             size_t nbytes,
                                             uint8_t w) noexcept {
        if (w == 0u) {
            xor_buf(y, x, nbytes);
            return;
        }
        if (w == 1u) {
            size_t i = 0;
            for (; i + 64u <= nbytes; i += 64u) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 32));
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i + 32));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i), _mm256_xor_si256(a0, b0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i + 32), _mm256_xor_si256(a1, b1));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i + 32), a1);
            }
            for (; i + 32u <= nbytes; i += 32u) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i), _mm256_xor_si256(a0, b0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), a0);
            }
            for (; i < nbytes; ++i) {
                const uint8_t a = x[i];
                x[i] = static_cast<uint8_t>(a ^ y[i]);
                y[i] = a;
            }
            return;
        }
        const __m256i lo_tbl = avx2_broadcast_16B(kNibblePairTbl.entry[w].lo);
        const __m256i hi_tbl = avx2_broadcast_16B(kNibblePairTbl.entry[w].hi);
        [[maybe_unused]] const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        size_t i = 0;
        for (; i + 64u <= nbytes; i += 64u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 32));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i + 32));
            const __m256i nx0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(b0, lo_tbl, hi_tbl, mask_0f));
            const __m256i nx1 = _mm256_xor_si256(a1, avx2_gf_mul_vec(b1, lo_tbl, hi_tbl, mask_0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i), nx0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), _mm256_xor_si256(nx0, b0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i + 32), nx1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i + 32), _mm256_xor_si256(nx1, b1));
        }
        for (; i + 32u <= nbytes; i += 32u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
            const __m256i nx0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(b0, lo_tbl, hi_tbl, mask_0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i), nx0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), _mm256_xor_si256(nx0, b0));
        }
        for (; i < nbytes; ++i) {
            const uint8_t a = x[i];
            const uint8_t b = y[i];
            const uint8_t nx = static_cast<uint8_t>(
                a ^ kNibblePairTbl.entry[w].lo[b & 0x0F] ^ kNibblePairTbl.entry[w].hi[b >> 4]);
            x[i] = nx;
            y[i] = static_cast<uint8_t>(nx ^ b);
        }
    }

    CHEETAH_NOINLINE static void gf8_r2_inv(uint8_t* __restrict x,
                                             uint8_t* __restrict y,
                                             size_t nbytes,
                                             uint8_t w) noexcept {
        if (w == 0u) {
            xor_buf(y, x, nbytes);
            return;
        }
        if (w == 1u) {
            size_t i = 0;
            for (; i + 64u <= nbytes; i += 64u) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 32));
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i + 32));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i), b0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), _mm256_xor_si256(a0, b0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i + 32), b1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i + 32), _mm256_xor_si256(a1, b1));
            }
            for (; i + 32u <= nbytes; i += 32u) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i), b0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), _mm256_xor_si256(a0, b0));
            }
            for (; i < nbytes; ++i) {
                const uint8_t a = x[i];
                const uint8_t b = y[i];
                x[i] = b;
                y[i] = static_cast<uint8_t>(a ^ b);
            }
            return;
        }
        const __m256i lo_tbl = avx2_broadcast_16B(kNibblePairTbl.entry[w].lo);
        const __m256i hi_tbl = avx2_broadcast_16B(kNibblePairTbl.entry[w].hi);
        [[maybe_unused]] const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        size_t i = 0;
        for (; i + 64u <= nbytes; i += 64u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 32));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i + 32));
            const __m256i ny0 = _mm256_xor_si256(a0, b0);
            const __m256i ny1 = _mm256_xor_si256(a1, b1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), ny0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i),
                                _mm256_xor_si256(a0, avx2_gf_mul_vec(ny0, lo_tbl, hi_tbl, mask_0f)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i + 32), ny1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i + 32),
                                _mm256_xor_si256(a1, avx2_gf_mul_vec(ny1, lo_tbl, hi_tbl, mask_0f)));
        }
        for (; i + 32u <= nbytes; i += 32u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
            const __m256i ny0 = _mm256_xor_si256(a0, b0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), ny0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i),
                                _mm256_xor_si256(a0, avx2_gf_mul_vec(ny0, lo_tbl, hi_tbl, mask_0f)));
        }
        for (; i < nbytes; ++i) {
            const uint8_t a = x[i];
            const uint8_t ny = static_cast<uint8_t>(a ^ y[i]);
            y[i] = ny;
            x[i] = static_cast<uint8_t>(
                a ^ kNibblePairTbl.entry[w].lo[ny & 0x0F] ^ kNibblePairTbl.entry[w].hi[ny >> 4]);
        }
    }

    CHEETAH_NOINLINE_NOVEC static void gf8_r4_fwd_tail(
        uint8_t* __restrict p0, uint8_t* __restrict p1,
        uint8_t* __restrict p2, uint8_t* __restrict p3,
        size_t i, size_t nbytes,
        uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        const uint8_t* lo02 = kNibblePairTbl.entry[tw02].lo;
        const uint8_t* hi02 = kNibblePairTbl.entry[tw02].hi;
        const uint8_t* lo01 = kNibblePairTbl.entry[tw01].lo;
        const uint8_t* hi01 = kNibblePairTbl.entry[tw01].hi;
        const uint8_t* lo23 = kNibblePairTbl.entry[tw23].lo;
        const uint8_t* hi23 = kNibblePairTbl.entry[tw23].hi;
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (; i < nbytes; ++i) {
            uint8_t a0 = p0[i], a1 = p1[i], a2 = p2[i], a3 = p3[i];
            if (tw02 != 0u) {
                a0 = static_cast<uint8_t>(a0 ^ lo02[a2 & 0x0F] ^ hi02[a2 >> 4]);
                a1 = static_cast<uint8_t>(a1 ^ lo02[a3 & 0x0F] ^ hi02[a3 >> 4]);
            }
            a2 = static_cast<uint8_t>(a2 ^ a0);
            a3 = static_cast<uint8_t>(a3 ^ a1);
            if (tw01 != 0u) a0 = static_cast<uint8_t>(a0 ^ lo01[a1 & 0x0F] ^ hi01[a1 >> 4]);
            a1 = static_cast<uint8_t>(a1 ^ a0);
            if (tw23 != 0u) a2 = static_cast<uint8_t>(a2 ^ lo23[a3 & 0x0F] ^ hi23[a3 >> 4]);
            a3 = static_cast<uint8_t>(a3 ^ a2);
            p0[i] = a0; p1[i] = a1; p2[i] = a2; p3[i] = a3;
        }
    }

    CHEETAH_NOINLINE_NOVEC static void gf8_r4_inv_tail(
        uint8_t* __restrict p0, uint8_t* __restrict p1,
        uint8_t* __restrict p2, uint8_t* __restrict p3,
        size_t i, size_t nbytes,
        uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        const uint8_t* lo02 = kNibblePairTbl.entry[tw02].lo;
        const uint8_t* hi02 = kNibblePairTbl.entry[tw02].hi;
        const uint8_t* lo01 = kNibblePairTbl.entry[tw01].lo;
        const uint8_t* hi01 = kNibblePairTbl.entry[tw01].hi;
        const uint8_t* lo23 = kNibblePairTbl.entry[tw23].lo;
        const uint8_t* hi23 = kNibblePairTbl.entry[tw23].hi;
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (; i < nbytes; ++i) {
            uint8_t a0 = p0[i], a1 = p1[i], a2 = p2[i], a3 = p3[i];
            a1 = static_cast<uint8_t>(a1 ^ a0);
            if (tw01 != 0u) a0 = static_cast<uint8_t>(a0 ^ lo01[a1 & 0x0F] ^ hi01[a1 >> 4]);
            a3 = static_cast<uint8_t>(a3 ^ a2);
            if (tw23 != 0u) a2 = static_cast<uint8_t>(a2 ^ lo23[a3 & 0x0F] ^ hi23[a3 >> 4]);
            a2 = static_cast<uint8_t>(a2 ^ a0);
            a3 = static_cast<uint8_t>(a3 ^ a1);
            if (tw02 != 0u) {
                a0 = static_cast<uint8_t>(a0 ^ lo02[a2 & 0x0F] ^ hi02[a2 >> 4]);
                a1 = static_cast<uint8_t>(a1 ^ lo02[a3 & 0x0F] ^ hi02[a3 >> 4]);
            }
            p0[i] = a0; p1[i] = a1; p2[i] = a2; p3[i] = a3;
        }
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void gf8_r4_fwd_t(uint8_t* __restrict p0,
                                              uint8_t* __restrict p1,
                                              uint8_t* __restrict p2,
                                              uint8_t* __restrict p3,
                                              size_t nbytes,
                                              uint8_t tw02,
                                              uint8_t tw01,
                                              uint8_t tw23) noexcept {
        [[maybe_unused]] const __m256i lo02 = Z02 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw02].lo);
        [[maybe_unused]] const __m256i hi02 = Z02 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw02].hi);
        [[maybe_unused]] const __m256i lo01 = Z01 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw01].lo);
        [[maybe_unused]] const __m256i hi01 = Z01 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw01].hi);
        const __m256i lo23 = avx2_broadcast_16B(kNibblePairTbl.entry[tw23].lo);
        const __m256i hi23 = avx2_broadcast_16B(kNibblePairTbl.entry[tw23].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        size_t i = 0u;
        for (; i + 32u <= nbytes; i += 32u) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + i));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + i));
            __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + i));
            __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + i));
            if constexpr (!Z02) {
                a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a2, lo02, hi02, mask_0f));
                a1 = _mm256_xor_si256(a1, avx2_gf_mul_vec(a3, lo02, hi02, mask_0f));
            }
            a2 = _mm256_xor_si256(a2, a0);
            a3 = _mm256_xor_si256(a3, a1);
            if constexpr (!Z01) {
                a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a1, lo01, hi01, mask_0f));
            }
            a1 = _mm256_xor_si256(a1, a0);
            a2 = _mm256_xor_si256(a2, avx2_gf_mul_vec(a3, lo23, hi23, mask_0f));
            a3 = _mm256_xor_si256(a3, a2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + i), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + i), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + i), a2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + i), a3);
        }
        if (i < nbytes) gf8_r4_fwd_tail(p0, p1, p2, p3, i, nbytes, tw02, tw01, tw23);
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void gf8_r4_inv_t(uint8_t* __restrict p0,
                                              uint8_t* __restrict p1,
                                              uint8_t* __restrict p2,
                                              uint8_t* __restrict p3,
                                              size_t nbytes,
                                              uint8_t tw02,
                                              uint8_t tw01,
                                              uint8_t tw23) noexcept {
        [[maybe_unused]] const __m256i lo02 = Z02 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw02].lo);
        [[maybe_unused]] const __m256i hi02 = Z02 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw02].hi);
        [[maybe_unused]] const __m256i lo01 = Z01 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw01].lo);
        [[maybe_unused]] const __m256i hi01 = Z01 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw01].hi);
        const __m256i lo23 = avx2_broadcast_16B(kNibblePairTbl.entry[tw23].lo);
        const __m256i hi23 = avx2_broadcast_16B(kNibblePairTbl.entry[tw23].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        size_t i = 0u;
        for (; i + 32u <= nbytes; i += 32u) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + i));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + i));
            __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + i));
            __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + i));
            a1 = _mm256_xor_si256(a1, a0);
            if constexpr (!Z01) {
                a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a1, lo01, hi01, mask_0f));
            }
            a3 = _mm256_xor_si256(a3, a2);
            a2 = _mm256_xor_si256(a2, avx2_gf_mul_vec(a3, lo23, hi23, mask_0f));
            a2 = _mm256_xor_si256(a2, a0);
            a3 = _mm256_xor_si256(a3, a1);
            if constexpr (!Z02) {
                a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a2, lo02, hi02, mask_0f));
                a1 = _mm256_xor_si256(a1, avx2_gf_mul_vec(a3, lo02, hi02, mask_0f));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + i), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + i), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + i), a2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + i), a3);
        }
        if (i < nbytes) gf8_r4_inv_tail(p0, p1, p2, p3, i, nbytes, tw02, tw01, tw23);
    }

    static void gf8_r4_fwd(uint8_t* __restrict p0,
                           uint8_t* __restrict p1,
                           uint8_t* __restrict p2,
                           uint8_t* __restrict p3,
                           size_t nbytes,
                           uint8_t tw02,
                           uint8_t tw01,
                           uint8_t tw23) noexcept {
        if (tw02 == 0u) {
            if (tw01 == 0u) gf8_r4_fwd_t<true, true>(p0, p1, p2, p3, nbytes, 0u, 0u, tw23);
            else gf8_r4_fwd_t<true, false>(p0, p1, p2, p3, nbytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) gf8_r4_fwd_t<false, true>(p0, p1, p2, p3, nbytes, tw02, 0u, tw23);
            else gf8_r4_fwd_t<false, false>(p0, p1, p2, p3, nbytes, tw02, tw01, tw23);
        }
    }

    static void gf8_r4_inv(uint8_t* __restrict p0,
                           uint8_t* __restrict p1,
                           uint8_t* __restrict p2,
                           uint8_t* __restrict p3,
                           size_t nbytes,
                           uint8_t tw02,
                           uint8_t tw01,
                           uint8_t tw23) noexcept {
        if (tw02 == 0u) {
            if (tw01 == 0u) gf8_r4_inv_t<true, true>(p0, p1, p2, p3, nbytes, 0u, 0u, tw23);
            else gf8_r4_inv_t<true, false>(p0, p1, p2, p3, nbytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) gf8_r4_inv_t<false, true>(p0, p1, p2, p3, nbytes, tw02, 0u, tw23);
            else gf8_r4_inv_t<false, false>(p0, p1, p2, p3, nbytes, tw02, tw01, tw23);
        }
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void gf8_r4_fwd_batch_t(uint8_t* base, uint32_t quarter,
                                                    size_t row_stride, size_t nbytes,
                                                    uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        [[maybe_unused]] const __m256i lo02 = Z02 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw02].lo);
        [[maybe_unused]] const __m256i hi02 = Z02 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw02].hi);
        [[maybe_unused]] const __m256i lo01 = Z01 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw01].lo);
        [[maybe_unused]] const __m256i hi01 = Z01 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw01].hi);
        const __m256i lo23 = avx2_broadcast_16B(kNibblePairTbl.entry[tw23].lo);
        const __m256i hi23 = avx2_broadcast_16B(kNibblePairTbl.entry[tw23].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        const size_t vec_end = nbytes & ~size_t{31u};
        if (vec_end > 0u) {
            for (uint32_t r = 0u; r < quarter; ++r) {
                uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
                uint8_t* p0 = row_base;
                uint8_t* p1 = row_base + q_step;
                uint8_t* p2 = row_base + 2u * q_step;
                uint8_t* p3 = row_base + 3u * q_step;
                for (size_t i = 0u; i < vec_end; i += 32u) {
                    __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + i));
                    __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + i));
                    __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + i));
                    __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + i));
                    if constexpr (!Z02) {
                        a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a2, lo02, hi02, mask_0f));
                        a1 = _mm256_xor_si256(a1, avx2_gf_mul_vec(a3, lo02, hi02, mask_0f));
                    }
                    a2 = _mm256_xor_si256(a2, a0);
                    a3 = _mm256_xor_si256(a3, a1);
                    if constexpr (!Z01) {
                        a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a1, lo01, hi01, mask_0f));
                    }
                    a1 = _mm256_xor_si256(a1, a0);
                    a2 = _mm256_xor_si256(a2, avx2_gf_mul_vec(a3, lo23, hi23, mask_0f));
                    a3 = _mm256_xor_si256(a3, a2);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + i), a0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + i), a1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + i), a2);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + i), a3);
                }
            }
        }
        if (vec_end < nbytes) {
            for (uint32_t r = 0u; r < quarter; ++r) {
                uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
                gf8_r4_fwd_tail(row_base, row_base + q_step,
                                row_base + 2u * q_step, row_base + 3u * q_step,
                                vec_end, nbytes, tw02, tw01, tw23);
            }
        }
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void gf8_r4_inv_batch_t(uint8_t* base, uint32_t quarter,
                                                    size_t row_stride, size_t nbytes,
                                                    uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        [[maybe_unused]] const __m256i lo02 = Z02 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw02].lo);
        [[maybe_unused]] const __m256i hi02 = Z02 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw02].hi);
        [[maybe_unused]] const __m256i lo01 = Z01 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw01].lo);
        [[maybe_unused]] const __m256i hi01 = Z01 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw01].hi);
        const __m256i lo23 = avx2_broadcast_16B(kNibblePairTbl.entry[tw23].lo);
        const __m256i hi23 = avx2_broadcast_16B(kNibblePairTbl.entry[tw23].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        const size_t vec_end = nbytes & ~size_t{31u};
        if (vec_end > 0u) {
            for (uint32_t r = 0u; r < quarter; ++r) {
                uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
                uint8_t* p0 = row_base;
                uint8_t* p1 = row_base + q_step;
                uint8_t* p2 = row_base + 2u * q_step;
                uint8_t* p3 = row_base + 3u * q_step;
                for (size_t i = 0u; i < vec_end; i += 32u) {
                    __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + i));
                    __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + i));
                    __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + i));
                    __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + i));
                    a1 = _mm256_xor_si256(a1, a0);
                    if constexpr (!Z01) {
                        a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a1, lo01, hi01, mask_0f));
                    }
                    a3 = _mm256_xor_si256(a3, a2);
                    a2 = _mm256_xor_si256(a2, avx2_gf_mul_vec(a3, lo23, hi23, mask_0f));
                    a2 = _mm256_xor_si256(a2, a0);
                    a3 = _mm256_xor_si256(a3, a1);
                    if constexpr (!Z02) {
                        a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a2, lo02, hi02, mask_0f));
                        a1 = _mm256_xor_si256(a1, avx2_gf_mul_vec(a3, lo02, hi02, mask_0f));
                    }
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + i), a0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + i), a1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + i), a2);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + i), a3);
                }
            }
        }
        if (vec_end < nbytes) {
            for (uint32_t r = 0u; r < quarter; ++r) {
                uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
                gf8_r4_inv_tail(row_base, row_base + q_step,
                                row_base + 2u * q_step, row_base + 3u * q_step,
                                vec_end, nbytes, tw02, tw01, tw23);
            }
        }
    }

    static void gf8_r4_fwd_batch(uint8_t* base, uint32_t quarter,
                                 size_t row_stride, size_t nbytes,
                                 uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        if (tw02 == 0u) {
            if (tw01 == 0u) gf8_r4_fwd_batch_t<true, true>(base, quarter, row_stride, nbytes, 0u, 0u, tw23);
            else gf8_r4_fwd_batch_t<true, false>(base, quarter, row_stride, nbytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) gf8_r4_fwd_batch_t<false, true>(base, quarter, row_stride, nbytes, tw02, 0u, tw23);
            else gf8_r4_fwd_batch_t<false, false>(base, quarter, row_stride, nbytes, tw02, tw01, tw23);
        }
    }

    static void gf8_r4_inv_batch(uint8_t* base, uint32_t quarter,
                                 size_t row_stride, size_t nbytes,
                                 uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        if (tw02 == 0u) {
            if (tw01 == 0u) gf8_r4_inv_batch_t<true, true>(base, quarter, row_stride, nbytes, 0u, 0u, tw23);
            else gf8_r4_inv_batch_t<true, false>(base, quarter, row_stride, nbytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) gf8_r4_inv_batch_t<false, true>(base, quarter, row_stride, nbytes, tw02, 0u, tw23);
            else gf8_r4_inv_batch_t<false, false>(base, quarter, row_stride, nbytes, tw02, tw01, tw23);
        }
    }

    template <int Rows, bool Row0Ones>
    CHEETAH_NOINLINE static void gf8_matmul_4out_t(uint8_t* const* __restrict dsts,
                                                   const uint8_t* const* __restrict srcs,
                                                   uint32_t num_src,
                                                   const uint8_t* __restrict row_major_mat,
                                                   bool col0_is_ones,
                                                   size_t offset,
                                                   size_t len) noexcept {
        const uint32_t j_start = col0_is_ones ? 1u : 0u;
        size_t pos = 0;

        if constexpr (Row0Ones && Rows == 1) {
            auto ptrs_aliased = [](const uint8_t* p0, const uint8_t* p1,
                                   const uint8_t* p2, const uint8_t* p3) noexcept -> bool {
                const uintptr_t a0 = reinterpret_cast<uintptr_t>(p0);
                const uintptr_t a1 = reinterpret_cast<uintptr_t>(p1);
                const uintptr_t a2 = reinterpret_cast<uintptr_t>(p2);
                const uintptr_t a3 = reinterpret_cast<uintptr_t>(p3);
                const uint32_t c01 = (((a0 ^ a1) & uintptr_t{0x3FFFu}) == 0u) ? 1u : 0u;
                const uint32_t c12 = (((a1 ^ a2) & uintptr_t{0x3FFFu}) == 0u) ? 1u : 0u;
                const uint32_t c23 = (((a2 ^ a3) & uintptr_t{0x3FFFu}) == 0u) ? 1u : 0u;
                return (c01 + c12 + c23) >= 2u;
            };
            auto xor_batch = [&](const uint8_t* const* bsrcs, uint32_t bcnt,
                                 bool first_b, bool c0_ones) noexcept {
                size_t p = 0u;
                const uint32_t js = (first_b && c0_ones) ? 1u : 0u;
                for (; p + 128u <= len; p += 128u) {
                    const size_t cur = offset + p;
                    __m256i a0, a1, a2, a3;
                    if (first_b) {
                        if (c0_ones) {
                            const uint8_t* s0 = bsrcs[0] + cur;
                            a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0));
                            a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32u));
                            a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 64u));
                            a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 96u));
                        } else {
                            const __m256i z = _mm256_setzero_si256();
                            a0 = z; a1 = z; a2 = z; a3 = z;
                        }
                    } else {
                        const uint8_t* d0 = dsts[0] + cur;
                        a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0));
                        a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + 32u));
                        a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + 64u));
                        a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + 96u));
                    }
                    uint32_t j = js;
                    for (; j + 2u <= bcnt; j += 2u) {
                        const uint8_t* sa = bsrcs[j] + cur;
                        const uint8_t* sb = bsrcs[j + 1u] + cur;
                        a0 = _mm256_xor_si256(a0, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sa)),        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb))));
                        a1 = _mm256_xor_si256(a1, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sa + 32u)),  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + 32u))));
                        a2 = _mm256_xor_si256(a2, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sa + 64u)),  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + 64u))));
                        a3 = _mm256_xor_si256(a3, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sa + 96u)),  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + 96u))));
                    }
                    if (j < bcnt) {
                        const uint8_t* sj = bsrcs[j] + cur;
                        a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj)));
                        a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 32u)));
                        a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 64u)));
                        a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 96u)));
                    }
                    uint8_t* d0 = dsts[0] + cur;
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0), a0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + 32u), a1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + 64u), a2);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + 96u), a3);
                }
                for (; p + 32u <= len; p += 32u) {
                    const size_t cur = offset + p;
                    __m256i a = first_b
                                    ? (c0_ones
                                           ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bsrcs[0] + cur))
                                           : _mm256_setzero_si256())
                                    : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[0] + cur));
                    for (uint32_t j = js; j < bcnt; ++j) {
                        a = _mm256_xor_si256(
                            a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bsrcs[j] + cur)));
                    }
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[0] + cur), a);
                }
                return p;
            };
            if (num_src > 8u && len >= 1024u &&
                ptrs_aliased(srcs[0], srcs[1], srcs[2], srcs[3])) [[unlikely]] {
                for (uint32_t jb = 0u; jb < num_src; ) {
                    const uint32_t jcnt = (num_src - jb > 8u) ? 8u : (num_src - jb);
                    pos = xor_batch(srcs + jb, jcnt, jb == 0u, jb == 0u ? col0_is_ones : false);
                    jb += jcnt;
                }
            } else {
                pos = xor_batch(srcs, num_src, true, col0_is_ones);
            }
        } else {
            // Clean-room register-resident 2-Vec (64B = 2xYMM) / 4-Vec (128B = 4xYMM) AVX2 vpshufb
            // accumulator kernel: 0 stack loads/stores, <= 15/16 YMMs live (0 spills).
            // Attribution: Correspondence with Jeff Reid.
            constexpr int kMulStart = Row0Ones ? 1 : 0;
            constexpr int kMulRows = Rows - kMulStart;
            const __m256i mask_0f = _mm256_set1_epi8(0x0F);
            constexpr size_t kTileBytes = 512u;
            alignas(32) uint8_t acc_tile[Rows][kTileBytes];

            if (len > size_t{4096u}) {
                // DRAM-resident (> 1.5 MiB) stripe (cb = 4608 B): 1-stream 512 B j-outer cache tile
                // with 32 B inner step (<= 12/16 YMMs, 0 spills, avoids 64 KiB set-alias MSHR stalls).
                for (; pos + 32u <= len; ) {
                    const size_t rem_vec = (len - pos) & ~size_t{31u};
                    const size_t tlen = (rem_vec < kTileBytes) ? rem_vec : kTileBytes;
                    const size_t cur = offset + pos;

                    uint32_t j = j_start;
                    if (col0_is_ones) {
                        const uint8_t* s0 = srcs[0] + cur;
                        for (size_t k = 0u; k < tlen; k += 32u) {
                            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + k));
                            for (int r = 0; r < Rows; ++r) {
                                _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[r] + k), v0);
                            }
                        }
                    } else if (j < num_src) {
                        const uint8_t* s0 = srcs[j] + cur;
                        __m256i lo_tbl[kMulRows];
                        __m256i hi_tbl[kMulRows];
                        for (int m = 0; m < kMulRows; ++m) {
                            const uint8_t c =
                                row_major_mat[static_cast<size_t>(kMulStart + m) * num_src + j];
                            lo_tbl[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].lo);
                            hi_tbl[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].hi);
                        }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (size_t k = 0u; k < tlen; k += 32u) {
                            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + k));
                            if constexpr (Row0Ones) {
                                _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[0] + k), x);
                            }
                            const __m256i lo_nib = _mm256_and_si256(x, mask_0f);
                            const __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
                            for (int m = 0; m < kMulRows; ++m) {
                                const __m256i prod = _mm256_xor_si256(
                                    _mm256_shuffle_epi8(lo_tbl[m], lo_nib),
                                    _mm256_shuffle_epi8(hi_tbl[m], hi_nib));
                                _mm256_store_si256(
                                    reinterpret_cast<__m256i*>(acc_tile[kMulStart + m] + k), prod);
                            }
                        }
                        ++j;
                    } else {
                        const __m256i z = _mm256_setzero_si256();
                        for (int r = 0; r < Rows; ++r) {
                            for (size_t k = 0u; k < tlen; k += 32u) {
                                _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[r] + k), z);
                            }
                        }
                    }

                    for (; j < num_src; ++j) {
                        const uint8_t* sj = srcs[j] + cur;
                        __m256i lo_tbl[kMulRows];
                        __m256i hi_tbl[kMulRows];
                        for (int m = 0; m < kMulRows; ++m) {
                            const uint8_t c =
                                row_major_mat[static_cast<size_t>(kMulStart + m) * num_src + j];
                            lo_tbl[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].lo);
                            hi_tbl[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].hi);
                        }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (size_t k = 0u; k < tlen; k += 32u) {
                            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + k));
                            if constexpr (Row0Ones) {
                                auto* a0p = reinterpret_cast<__m256i*>(acc_tile[0] + k);
                                _mm256_store_si256(a0p, _mm256_xor_si256(_mm256_load_si256(a0p), x));
                            }
                            const __m256i lo_nib = _mm256_and_si256(x, mask_0f);
                            const __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
                            for (int m = 0; m < kMulRows; ++m) {
                                auto* ap = reinterpret_cast<__m256i*>(acc_tile[kMulStart + m] + k);
                                const __m256i a = _mm256_load_si256(ap);
                                const __m256i prod = _mm256_xor_si256(
                                    _mm256_shuffle_epi8(lo_tbl[m], lo_nib),
                                    _mm256_shuffle_epi8(hi_tbl[m], hi_nib));
                                _mm256_store_si256(ap, _mm256_xor_si256(a, prod));
                            }
                        }
                    }

                    for (int r = 0; r < Rows; ++r) {
                        uint8_t* dr = dsts[r] + cur;
                        for (size_t k = 0u; k < tlen; k += 32u) {
                            _mm256_storeu_si256(
                                reinterpret_cast<__m256i*>(dr + k),
                                _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_tile[r] + k)));
                        }
                    }
                    pos += tlen;
                }
            } else if constexpr (kMulRows == 1) {
                for (; pos + 128u <= len; pos += 128u) {
                    const size_t cur = offset + pos;
                    __m256i a0[Rows], a1[Rows], a2[Rows], a3[Rows];
                    if (col0_is_ones) {
                        const uint8_t* s0 = srcs[0] + cur;
                        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0));
                        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32u));
                        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 64u));
                        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 96u));
                        for (int r = 0; r < Rows; ++r) {
                            a0[r] = v0; a1[r] = v1; a2[r] = v2; a3[r] = v3;
                        }
                    } else {
                        const __m256i z = _mm256_setzero_si256();
                        for (int r = 0; r < Rows; ++r) {
                            a0[r] = z; a1[r] = z; a2[r] = z; a3[r] = z;
                        }
                    }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                    for (uint32_t j = j_start; j < num_src; ++j) {
                        const uint8_t* sj = srcs[j] + cur;
                        const uint8_t c = row_major_mat[static_cast<size_t>(kMulStart) * num_src + j];
                        const __m256i tbl_lo = avx2_broadcast_16B(kNibblePairTbl.entry[c].lo);
                        const __m256i tbl_hi = avx2_broadcast_16B(kNibblePairTbl.entry[c].hi);

                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj));
                        if constexpr (Row0Ones) a0[0] = _mm256_xor_si256(a0[0], x0);
                        a0[kMulStart] = _mm256_xor_si256(
                            a0[kMulStart],
                            _mm256_xor_si256(
                                _mm256_shuffle_epi8(tbl_lo, _mm256_and_si256(x0, mask_0f)),
                                _mm256_shuffle_epi8(tbl_hi, _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f))));

                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 32u));
                        if constexpr (Row0Ones) a1[0] = _mm256_xor_si256(a1[0], x1);
                        a1[kMulStart] = _mm256_xor_si256(
                            a1[kMulStart],
                            _mm256_xor_si256(
                                _mm256_shuffle_epi8(tbl_lo, _mm256_and_si256(x1, mask_0f)),
                                _mm256_shuffle_epi8(tbl_hi, _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask_0f))));

                        const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 64u));
                        if constexpr (Row0Ones) a2[0] = _mm256_xor_si256(a2[0], x2);
                        a2[kMulStart] = _mm256_xor_si256(
                            a2[kMulStart],
                            _mm256_xor_si256(
                                _mm256_shuffle_epi8(tbl_lo, _mm256_and_si256(x2, mask_0f)),
                                _mm256_shuffle_epi8(tbl_hi, _mm256_and_si256(_mm256_srli_epi16(x2, 4), mask_0f))));

                        const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 96u));
                        if constexpr (Row0Ones) a3[0] = _mm256_xor_si256(a3[0], x3);
                        a3[kMulStart] = _mm256_xor_si256(
                            a3[kMulStart],
                            _mm256_xor_si256(
                                _mm256_shuffle_epi8(tbl_lo, _mm256_and_si256(x3, mask_0f)),
                                _mm256_shuffle_epi8(tbl_hi, _mm256_and_si256(_mm256_srli_epi16(x3, 4), mask_0f))));
                    }
                    for (int r = 0; r < Rows; ++r) {
                        uint8_t* dr = dsts[r] + cur;
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr), a0[r]);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + 32u), a1[r]);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + 64u), a2[r]);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + 96u), a3[r]);
                    }
                }
            } else if constexpr (kMulRows == 2) {
                // kMulRows == 2 (e.g. RS(10+6) Pass 2 <2, false> and R == 3 <3, true>), len <= 4096 B:
                // 512 B j-outer cache tile with 2-Column (j, j+1) pairing and k += 32u inner step.
                //   - Process col j (x0 -> ln0/hn0 -> p0/p1) before loading col j+1 (x1 -> ln1/hn1)
                //     so peak live YMMs stay <= 15/16 (9 LUT/mask + <= 6 scratch, 0 spills on GCC & Clang).
                //   - Direct first-pair seed eliminates memset(0) + first 2 RMW passes over acc_tile,
                //     cutting acc_tile L1D traffic by > 2x while avoiding k += 64u MSHR stalls.
                for (; pos + 32u <= len; ) {
                    const size_t rem_vec = (len - pos) & ~size_t{31u};
                    const size_t tlen = (rem_vec < kTileBytes) ? rem_vec : kTileBytes;
                    const size_t cur = offset + pos;

                    uint32_t j = j_start;
                    if (col0_is_ones) {
                        const uint8_t* s0 = srcs[0] + cur;
                        if (j < num_src) {
                            const uint8_t* s1 = srcs[j] + cur;
                            __m256i lo_tbl[2], hi_tbl[2];
                            for (int m = 0; m < 2; ++m) {
                                const uint8_t c =
                                    row_major_mat[static_cast<size_t>(kMulStart + m) * num_src + j];
                                lo_tbl[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].lo);
                                hi_tbl[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].hi);
                            }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                            for (size_t k = 0u; k < tlen; k += 32u) {
                                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + k));
                                const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + k));
                                if constexpr (Row0Ones) {
                                    _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[0] + k),
                                                       _mm256_xor_si256(v0, x));
                                }
                                const __m256i ln = _mm256_and_si256(x, mask_0f);
                                const __m256i hn = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
                                for (int m = 0; m < 2; ++m) {
                                    const __m256i prod = _mm256_xor_si256(
                                        _mm256_shuffle_epi8(lo_tbl[m], ln),
                                        _mm256_shuffle_epi8(hi_tbl[m], hn));
                                    _mm256_store_si256(
                                        reinterpret_cast<__m256i*>(acc_tile[kMulStart + m] + k),
                                        _mm256_xor_si256(v0, prod));
                                }
                            }
                            ++j;
                        } else {
                            for (size_t k = 0u; k < tlen; k += 32u) {
                                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + k));
                                for (int r = 0; r < Rows; ++r) {
                                    _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[r] + k), v0);
                                }
                            }
                        }
                    } else if (j + 1u < num_src) {
                        const uint8_t* sj0 = srcs[j] + cur;
                        const uint8_t* sj1 = srcs[j + 1u] + cur;
                        __m256i lo0[2], hi0[2], lo1[2], hi1[2];
                        for (int m = 0; m < 2; ++m) {
                            const uint8_t c0 =
                                row_major_mat[static_cast<size_t>(kMulStart + m) * num_src + j];
                            const uint8_t c1 =
                                row_major_mat[static_cast<size_t>(kMulStart + m) * num_src + (j + 1u)];
                            lo0[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c0].lo);
                            hi0[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c0].hi);
                            lo1[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c1].lo);
                            hi1[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c1].hi);
                        }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (size_t k = 0u; k < tlen; k += 32u) {
                            // Process col j before loading col j+1 so ln0/hn0 die before x1/ln1/hn1 go live.
                            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj0 + k));
                            const __m256i ln0 = _mm256_and_si256(x0, mask_0f);
                            const __m256i hn0 = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
                            __m256i p0 = _mm256_xor_si256(
                                _mm256_shuffle_epi8(lo0[0], ln0),
                                _mm256_shuffle_epi8(hi0[0], hn0));
                            __m256i p1 = _mm256_xor_si256(
                                _mm256_shuffle_epi8(lo0[1], ln0),
                                _mm256_shuffle_epi8(hi0[1], hn0));
                            const uint8_t* sj1_k = sj1 + k;
#if defined(__GNUC__) || defined(__clang__)
                            asm volatile("" : "+r"(sj1_k) : "x"(p0), "x"(p1));
#endif
                            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj1_k));
                            if constexpr (Row0Ones) {
                                _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[0] + k),
                                                   _mm256_xor_si256(x0, x1));
                            }
                            const __m256i ln1 = _mm256_and_si256(x1, mask_0f);
                            const __m256i hn1 = _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask_0f);
                            p0 = _mm256_xor_si256(p0, _mm256_shuffle_epi8(lo1[0], ln1));
                            p0 = _mm256_xor_si256(p0, _mm256_shuffle_epi8(hi1[0], hn1));
                            _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[kMulStart + 0] + k), p0);
                            p1 = _mm256_xor_si256(p1, _mm256_shuffle_epi8(lo1[1], ln1));
                            p1 = _mm256_xor_si256(p1, _mm256_shuffle_epi8(hi1[1], hn1));
                            _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[kMulStart + 1] + k), p1);
                        }
                        j += 2u;
                    } else if (j < num_src) {
                        const uint8_t* s0 = srcs[j] + cur;
                        __m256i lo_tbl[2], hi_tbl[2];
                        for (int m = 0; m < 2; ++m) {
                            const uint8_t c =
                                row_major_mat[static_cast<size_t>(kMulStart + m) * num_src + j];
                            lo_tbl[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].lo);
                            hi_tbl[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].hi);
                        }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (size_t k = 0u; k < tlen; k += 32u) {
                            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + k));
                            if constexpr (Row0Ones) {
                                _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[0] + k), x);
                            }
                            const __m256i ln = _mm256_and_si256(x, mask_0f);
                            const __m256i hn = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
                            for (int m = 0; m < 2; ++m) {
                                const __m256i prod = _mm256_xor_si256(
                                    _mm256_shuffle_epi8(lo_tbl[m], ln),
                                    _mm256_shuffle_epi8(hi_tbl[m], hn));
                                _mm256_store_si256(
                                    reinterpret_cast<__m256i*>(acc_tile[kMulStart + m] + k), prod);
                            }
                        }
                        ++j;
                    } else {
                        const __m256i z = _mm256_setzero_si256();
                        for (int r = 0; r < Rows; ++r) {
                            for (size_t k = 0u; k < tlen; k += 32u) {
                                _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[r] + k), z);
                            }
                        }
                    }

                    for (; j + 1u < num_src; j += 2u) {
                        const uint8_t* sj0 = srcs[j] + cur;
                        const uint8_t* sj1 = srcs[j + 1u] + cur;
                        __m256i lo0[2], hi0[2], lo1[2], hi1[2];
                        for (int m = 0; m < 2; ++m) {
                            const uint8_t c0 =
                                row_major_mat[static_cast<size_t>(kMulStart + m) * num_src + j];
                            const uint8_t c1 =
                                row_major_mat[static_cast<size_t>(kMulStart + m) * num_src + (j + 1u)];
                            lo0[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c0].lo);
                            hi0[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c0].hi);
                            lo1[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c1].lo);
                            hi1[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c1].hi);
                        }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (size_t k = 0u; k < tlen; k += 32u) {
                            // Process col j before loading col j+1 so ln0/hn0 die before x1/ln1/hn1 go live.
                            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj0 + k));
                            const __m256i ln0 = _mm256_and_si256(x0, mask_0f);
                            const __m256i hn0 = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
                            __m256i p0 = _mm256_xor_si256(
                                _mm256_shuffle_epi8(lo0[0], ln0),
                                _mm256_shuffle_epi8(hi0[0], hn0));
                            __m256i p1 = _mm256_xor_si256(
                                _mm256_shuffle_epi8(lo0[1], ln0),
                                _mm256_shuffle_epi8(hi0[1], hn0));
                            const uint8_t* sj1_k = sj1 + k;
#if defined(__GNUC__) || defined(__clang__)
                            asm volatile("" : "+r"(sj1_k) : "x"(p0), "x"(p1));
#endif
                            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj1_k));
                            if constexpr (Row0Ones) {
                                auto* a0p = reinterpret_cast<__m256i*>(acc_tile[0] + k);
                                _mm256_store_si256(
                                    a0p, _mm256_xor_si256(_mm256_load_si256(a0p),
                                                          _mm256_xor_si256(x0, x1)));
                            }
                            const __m256i ln1 = _mm256_and_si256(x1, mask_0f);
                            const __m256i hn1 = _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask_0f);
                            auto* ap0 = reinterpret_cast<__m256i*>(acc_tile[kMulStart + 0] + k);
                            p0 = _mm256_xor_si256(p0, _mm256_shuffle_epi8(lo1[0], ln1));
                            p0 = _mm256_xor_si256(p0, _mm256_shuffle_epi8(hi1[0], hn1));
                            _mm256_store_si256(ap0, _mm256_xor_si256(_mm256_load_si256(ap0), p0));
                            auto* ap1 = reinterpret_cast<__m256i*>(acc_tile[kMulStart + 1] + k);
                            p1 = _mm256_xor_si256(p1, _mm256_shuffle_epi8(lo1[1], ln1));
                            p1 = _mm256_xor_si256(p1, _mm256_shuffle_epi8(hi1[1], hn1));
                            _mm256_store_si256(ap1, _mm256_xor_si256(_mm256_load_si256(ap1), p1));
                        }
                    }

                    for (; j < num_src; ++j) {
                        const uint8_t* sj = srcs[j] + cur;
                        __m256i lo_tbl[2], hi_tbl[2];
                        for (int m = 0; m < 2; ++m) {
                            const uint8_t c =
                                row_major_mat[static_cast<size_t>(kMulStart + m) * num_src + j];
                            lo_tbl[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].lo);
                            hi_tbl[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].hi);
                        }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (size_t k = 0u; k < tlen; k += 32u) {
                            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + k));
                            if constexpr (Row0Ones) {
                                auto* a0p = reinterpret_cast<__m256i*>(acc_tile[0] + k);
                                _mm256_store_si256(a0p, _mm256_xor_si256(_mm256_load_si256(a0p), x));
                            }
                            const __m256i ln = _mm256_and_si256(x, mask_0f);
                            const __m256i hn = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
                            for (int m = 0; m < 2; ++m) {
                                auto* ap = reinterpret_cast<__m256i*>(acc_tile[kMulStart + m] + k);
                                const __m256i prod = _mm256_xor_si256(
                                    _mm256_shuffle_epi8(lo_tbl[m], ln),
                                    _mm256_shuffle_epi8(hi_tbl[m], hn));
                                _mm256_store_si256(ap, _mm256_xor_si256(_mm256_load_si256(ap), prod));
                            }
                        }
                    }

                    for (int r = 0; r < Rows; ++r) {
                        uint8_t* dr = dsts[r] + cur;
                        for (size_t k = 0u; k < tlen; k += 32u) {
                            _mm256_storeu_si256(
                                reinterpret_cast<__m256i*>(dr + k),
                                _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_tile[r] + k)));
                        }
                    }
                    pos += tlen;
                }
            } else {
                // kMulRows >= 3 (<4, true> and <4, false>), len <= 4096 B (cache-resident & sub-512 B / odd-S chunks):
                // 512 B j-outer cache tile wrapping a fused-seed 2-Vec (64 B = 2xYMM) inner loop
                // (<= 14/16 YMMs live => 0 spills).
                for (; pos + 64u <= len; ) {
                    const size_t rem_vec = (len - pos) & ~size_t{63u};
                    const size_t tlen = (rem_vec < kTileBytes) ? rem_vec : kTileBytes;
                    const size_t cur = offset + pos;

                    uint32_t j = j_start;
                    if (col0_is_ones) {
                        const uint8_t* s0 = srcs[0] + cur;
                        if (j < num_src) {
                            const uint8_t* s1 = srcs[j] + cur;
                            __m256i lo_tbl[kMulRows];
                            __m256i hi_tbl[kMulRows];
                            for (int m = 0; m < kMulRows; ++m) {
                                const uint8_t c =
                                    row_major_mat[static_cast<size_t>(kMulStart + m) * num_src + j];
                                lo_tbl[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].lo);
                                hi_tbl[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].hi);
                            }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                            for (size_t k = 0u; k < tlen; k += 64u) {
                                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + k));
                                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + k));
                                if constexpr (Row0Ones) {
                                    _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[0] + k),
                                                       _mm256_xor_si256(v0, x0));
                                }
                                const __m256i lo0 = _mm256_and_si256(x0, mask_0f);
                                const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
                                for (int m = 0; m < kMulRows; ++m) {
                                    const __m256i p0 = _mm256_xor_si256(
                                        _mm256_shuffle_epi8(lo_tbl[m], lo0),
                                        _mm256_shuffle_epi8(hi_tbl[m], hi0));
                                    _mm256_store_si256(
                                        reinterpret_cast<__m256i*>(acc_tile[kMulStart + m] + k),
                                        _mm256_xor_si256(v0, p0));
                                }

                                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + k + 32u));
                                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + k + 32u));
                                if constexpr (Row0Ones) {
                                    _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[0] + k + 32u),
                                                       _mm256_xor_si256(v1, x1));
                                }
                                const __m256i lo1 = _mm256_and_si256(x1, mask_0f);
                                const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask_0f);
                                for (int m = 0; m < kMulRows; ++m) {
                                    const __m256i p1 = _mm256_xor_si256(
                                        _mm256_shuffle_epi8(lo_tbl[m], lo1),
                                        _mm256_shuffle_epi8(hi_tbl[m], hi1));
                                    _mm256_store_si256(
                                        reinterpret_cast<__m256i*>(acc_tile[kMulStart + m] + k + 32u),
                                        _mm256_xor_si256(v1, p1));
                                }
                            }
                            ++j;
                        } else {
                            for (size_t k = 0u; k < tlen; k += 64u) {
                                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + k));
                                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + k + 32u));
                                for (int r = 0; r < Rows; ++r) {
                                    _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[r] + k), v0);
                                    _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[r] + k + 32u), v1);
                                }
                            }
                        }
                    } else if (j < num_src) {
                        const uint8_t* s0 = srcs[j] + cur;
                        __m256i lo_tbl[kMulRows];
                        __m256i hi_tbl[kMulRows];
                        for (int m = 0; m < kMulRows; ++m) {
                            const uint8_t c =
                                row_major_mat[static_cast<size_t>(kMulStart + m) * num_src + j];
                            lo_tbl[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].lo);
                            hi_tbl[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].hi);
                        }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (size_t k = 0u; k < tlen; k += 64u) {
                            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + k));
                            if constexpr (Row0Ones) {
                                _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[0] + k), x0);
                            }
                            const __m256i lo0 = _mm256_and_si256(x0, mask_0f);
                            const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
                            for (int m = 0; m < kMulRows; ++m) {
                                const __m256i p0 = _mm256_xor_si256(
                                    _mm256_shuffle_epi8(lo_tbl[m], lo0),
                                    _mm256_shuffle_epi8(hi_tbl[m], hi0));
                                _mm256_store_si256(
                                    reinterpret_cast<__m256i*>(acc_tile[kMulStart + m] + k), p0);
                            }

                            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + k + 32u));
                            if constexpr (Row0Ones) {
                                _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[0] + k + 32u), x1);
                            }
                            const __m256i lo1 = _mm256_and_si256(x1, mask_0f);
                            const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask_0f);
                            for (int m = 0; m < kMulRows; ++m) {
                                const __m256i p1 = _mm256_xor_si256(
                                    _mm256_shuffle_epi8(lo_tbl[m], lo1),
                                    _mm256_shuffle_epi8(hi_tbl[m], hi1));
                                _mm256_store_si256(
                                    reinterpret_cast<__m256i*>(acc_tile[kMulStart + m] + k + 32u), p1);
                            }
                        }
                        ++j;
                    } else {
                        const __m256i z = _mm256_setzero_si256();
                        for (int r = 0; r < Rows; ++r) {
                            for (size_t k = 0u; k < tlen; k += 64u) {
                                _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[r] + k), z);
                                _mm256_store_si256(reinterpret_cast<__m256i*>(acc_tile[r] + k + 32u), z);
                            }
                        }
                    }

                    for (; j < num_src; ++j) {
                        const uint8_t* sj = srcs[j] + cur;
                        __m256i lo_tbl[kMulRows];
                        __m256i hi_tbl[kMulRows];
                        for (int m = 0; m < kMulRows; ++m) {
                            const uint8_t c =
                                row_major_mat[static_cast<size_t>(kMulStart + m) * num_src + j];
                            lo_tbl[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].lo);
                            hi_tbl[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].hi);
                        }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (size_t k = 0u; k < tlen; k += 64u) {
                            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + k));
                            if constexpr (Row0Ones) {
                                auto* a0p0 = reinterpret_cast<__m256i*>(acc_tile[0] + k);
                                _mm256_store_si256(a0p0, _mm256_xor_si256(_mm256_load_si256(a0p0), x0));
                            }
                            const __m256i lo0 = _mm256_and_si256(x0, mask_0f);
                            const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
                            for (int m = 0; m < kMulRows; ++m) {
                                auto* ap0 = reinterpret_cast<__m256i*>(acc_tile[kMulStart + m] + k);
                                const __m256i p0 = _mm256_xor_si256(
                                    _mm256_shuffle_epi8(lo_tbl[m], lo0),
                                    _mm256_shuffle_epi8(hi_tbl[m], hi0));
                                _mm256_store_si256(ap0, _mm256_xor_si256(_mm256_load_si256(ap0), p0));
                            }

                            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + k + 32u));
                            if constexpr (Row0Ones) {
                                auto* a0p1 = reinterpret_cast<__m256i*>(acc_tile[0] + k + 32u);
                                _mm256_store_si256(a0p1, _mm256_xor_si256(_mm256_load_si256(a0p1), x1));
                            }
                            const __m256i lo1 = _mm256_and_si256(x1, mask_0f);
                            const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask_0f);
                            for (int m = 0; m < kMulRows; ++m) {
                                auto* ap1 = reinterpret_cast<__m256i*>(acc_tile[kMulStart + m] + k + 32u);
                                const __m256i p1 = _mm256_xor_si256(
                                    _mm256_shuffle_epi8(lo_tbl[m], lo1),
                                    _mm256_shuffle_epi8(hi_tbl[m], hi1));
                                _mm256_store_si256(ap1, _mm256_xor_si256(_mm256_load_si256(ap1), p1));
                            }
                        }
                    }

                    for (int r = 0; r < Rows; ++r) {
                        uint8_t* dr = dsts[r] + cur;
                        for (size_t k = 0u; k < tlen; k += 64u) {
                            _mm256_storeu_si256(
                                reinterpret_cast<__m256i*>(dr + k),
                                _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_tile[r] + k)));
                            _mm256_storeu_si256(
                                reinterpret_cast<__m256i*>(dr + k + 32u),
                                _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_tile[r] + k + 32u)));
                        }
                    }
                    pos += tlen;
                }
            }

            for (; pos + 32u <= len; pos += 32u) {
                const size_t cur = offset + pos;
                __m256i a0[Rows];
                if (col0_is_ones) {
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + cur));
                    for (int r = 0; r < Rows; ++r) a0[r] = v0;
                } else {
                    const __m256i z = _mm256_setzero_si256();
                    for (int r = 0; r < Rows; ++r) a0[r] = z;
                }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (uint32_t j = j_start; j < num_src; ++j) {
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur));
                    if constexpr (Row0Ones) a0[0] = _mm256_xor_si256(a0[0], x0);
                    const __m256i lo0 = _mm256_and_si256(x0, mask_0f);
                    const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
                    for (int m = 0; m < kMulRows; ++m) {
                        const uint8_t c =
                            row_major_mat[static_cast<size_t>(kMulStart + m) * num_src + j];
                        const __m256i tbl_lo = avx2_broadcast_16B(kNibblePairTbl.entry[c].lo);
                        const __m256i tbl_hi = avx2_broadcast_16B(kNibblePairTbl.entry[c].hi);
                        a0[kMulStart + m] = _mm256_xor_si256(
                            a0[kMulStart + m],
                            _mm256_xor_si256(_mm256_shuffle_epi8(tbl_lo, lo0),
                                             _mm256_shuffle_epi8(tbl_hi, hi0)));
                    }
                }
                for (int r = 0; r < Rows; ++r) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[r] + cur), a0[r]);
                }
            }
        }
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (; pos < len; ++pos) {
            const size_t cur = offset + pos;
            uint8_t acc[Rows];
            const uint8_t init_v = col0_is_ones ? srcs[0][cur] : uint8_t{0};
            for (int r = 0; r < Rows; ++r) acc[r] = init_v;
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
            for (uint32_t j = j_start; j < num_src; ++j) {
                const uint8_t x = srcs[j][cur];
                if constexpr (Row0Ones) acc[0] = static_cast<uint8_t>(acc[0] ^ x);
                if constexpr (!Row0Ones || Rows > 1) {
                    const uint8_t lo_n = static_cast<uint8_t>(x & 0x0F);
                    const uint8_t hi_n = static_cast<uint8_t>(x >> 4);
                    for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                        const uint8_t c = row_major_mat[static_cast<size_t>(r) * num_src + j];
                        acc[r] = static_cast<uint8_t>(
                            acc[r] ^ kNibblePairTbl.entry[c].lo[lo_n] ^ kNibblePairTbl.entry[c].hi[hi_n]);
                    }
                }
            }
            for (int r = 0; r < Rows; ++r) dsts[r][cur] = acc[r];
        }
        (void)row_major_mat;
    }

    static void gf8_matmul_4out(uint8_t* const* __restrict dsts,
                                uint32_t num_dst,
                                const uint8_t* const* __restrict srcs,
                                uint32_t num_src,
                                const uint8_t* __restrict row_major_mat,
                                bool row0_is_ones,
                                bool col0_is_ones,
                                size_t offset,
                                size_t len) noexcept {
        if (num_dst == 0u || len == 0u) return;
        if (num_src == 0u) {
            for (uint32_t r = 0; r < num_dst; ++r) std::memset(dsts[r] + offset, 0, len);
            return;
        }
        for (uint32_t r0 = 0; r0 < num_dst; r0 += 4u) {
            const uint32_t rcnt = (num_dst - r0 >= 4u) ? 4u : (num_dst - r0);
            const bool blk_row0 = row0_is_ones && (r0 == 0u);
            uint8_t* const* d = dsts + r0;
            const uint8_t* m = row_major_mat + static_cast<size_t>(r0) * num_src;
            if (blk_row0) {
                switch (rcnt) {
                    case 4: gf8_matmul_4out_t<4, true>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 3: gf8_matmul_4out_t<3, true>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 2: gf8_matmul_4out_t<2, true>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 1: gf8_matmul_4out_t<1, true>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    default: break;
                }
            } else {
                switch (rcnt) {
                    case 4: gf8_matmul_4out_t<4, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 3: gf8_matmul_4out_t<3, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 2: gf8_matmul_4out_t<2, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 1: gf8_matmul_4out_t<1, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    default: break;
                }
            }
        }
    }

    template <int Rows, bool Row0Ones, bool HasXorSrc = false>
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((aligned(64)))
#endif
    CHEETAH_NOINLINE static void gf8_mac_rmw_1src_8out_ymm(uint8_t* const* __restrict dsts,
                                                           const uint8_t* __restrict s0,
                                                           const uint8_t* __restrict s1,
                                                           const uint8_t* __restrict coeffs,
                                                           size_t len) noexcept {
        constexpr int kMulStart = Row0Ones ? 1 : 0;
        constexpr int kMulRows = Rows - kMulStart;
        static_assert(Rows >= 1 && kMulRows <= 5, "<= 16 YMMs live -> 0 spills");
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        size_t pos = 0u;
        if constexpr (kMulRows <= 4) {
            if (len >= 64u) {
                __m256i t_lo[(kMulRows > 0) ? kMulRows : 1];
                __m256i t_hi[(kMulRows > 0) ? kMulRows : 1];
                if constexpr (kMulRows > 0) {
                    for (int m = 0; m < kMulRows; ++m) {
                        const uint8_t c = coeffs[kMulStart + m];
                        t_lo[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].lo);
                        t_hi[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].hi);
                    }
                }
                for (; pos + 64u <= len; pos += 64u) {
                    __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos));
                    __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos + 32u));
                    if constexpr (HasXorSrc) {
                        x0 = _mm256_xor_si256(x0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos)));
                        x1 = _mm256_xor_si256(x1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos + 32u)));
                    }
                    if constexpr (Row0Ones) {
                        uint8_t* __restrict d0 = dsts[0] + pos;
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0)), x0));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + 32u),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + 32u)), x1));
                    }
                    if constexpr (kMulRows > 0) {
                        const __m256i lo0 = _mm256_and_si256(x0, mask_0f);
                        const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
                        const __m256i lo1 = _mm256_and_si256(x1, mask_0f);
                        const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask_0f);
                        for (int m = 0; m < kMulRows; ++m) {
                            uint8_t* __restrict dr = dsts[kMulStart + m] + pos;
                            const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(t_lo[m], lo0),
                                                                _mm256_shuffle_epi8(t_hi[m], hi0));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr)), p0));
                            const __m256i p1 = _mm256_xor_si256(_mm256_shuffle_epi8(t_lo[m], lo1),
                                                                _mm256_shuffle_epi8(t_hi[m], hi1));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + 32u),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + 32u)), p1));
                        }
                    }
                }
            }
            if (pos + 32u <= len) {
                __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos));
                if constexpr (HasXorSrc) {
                    x0 = _mm256_xor_si256(x0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos)));
                }
                if constexpr (Row0Ones) {
                    uint8_t* __restrict d0 = dsts[0] + pos;
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0)), x0));
                }
                if constexpr (kMulRows > 0) {
                    const uint8_t* pc = avx2_pin_ptr(coeffs);
                    const __m256i lo0 = _mm256_and_si256(x0, mask_0f);
                    const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
                    for (int m = 0; m < kMulRows; ++m) {
                        uint8_t* __restrict dr = dsts[kMulStart + m] + pos;
                        const __m256i p0 = avx2_gf_mul_nibbles(lo0, hi0, pc[kMulStart + m]);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr)), p0));
                    }
                }
                pos += 32u;
            }
        } else {
            __m256i t_lo[kMulRows];
            __m256i t_hi[kMulRows];
            for (int m = 0; m < kMulRows; ++m) {
                const uint8_t c = coeffs[kMulStart + m];
                t_lo[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].lo);
                t_hi[m] = avx2_broadcast_16B(kNibblePairTbl.entry[c].hi);
            }
            for (; pos + 64u <= len; pos += 64u) {
                {
                    __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos));
                    if constexpr (HasXorSrc) {
                        x0 = _mm256_xor_si256(x0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos)));
                    }
                    if constexpr (Row0Ones) {
                        uint8_t* __restrict d0 = dsts[0] + pos;
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0)), x0));
                    }
                    const __m256i lo0 = _mm256_and_si256(x0, mask_0f);
                    const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
                    for (int m = 0; m < kMulRows; ++m) {
                        uint8_t* __restrict dr = dsts[kMulStart + m] + pos;
                        const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(t_lo[m], lo0),
                                                            _mm256_shuffle_epi8(t_hi[m], hi0));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr)), p0));
                    }
                }
                {
                    __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos + 32u));
                    if constexpr (HasXorSrc) {
                        x1 = _mm256_xor_si256(x1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos + 32u)));
                    }
                    if constexpr (Row0Ones) {
                        uint8_t* __restrict d0 = dsts[0] + pos + 32u;
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0)), x1));
                    }
                    const __m256i lo1 = _mm256_and_si256(x1, mask_0f);
                    const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask_0f);
                    for (int m = 0; m < kMulRows; ++m) {
                        uint8_t* __restrict dr = dsts[kMulStart + m] + pos + 32u;
                        const __m256i p1 = _mm256_xor_si256(_mm256_shuffle_epi8(t_lo[m], lo1),
                                                            _mm256_shuffle_epi8(t_hi[m], hi1));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr)), p1));
                    }
                }
            }
            for (; pos + 32u <= len; pos += 32u) {
                __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos));
                if constexpr (HasXorSrc) {
                    x0 = _mm256_xor_si256(x0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos)));
                }
                if constexpr (Row0Ones) {
                    uint8_t* __restrict d0 = dsts[0] + pos;
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0)), x0));
                }
                const __m256i lo0 = _mm256_and_si256(x0, mask_0f);
                const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
                for (int m = 0; m < kMulRows; ++m) {
                    uint8_t* __restrict dr = dsts[kMulStart + m] + pos;
                    const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(t_lo[m], lo0),
                                                        _mm256_shuffle_epi8(t_hi[m], hi0));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr)), p0));
                }
            }
        }
        for (; pos < len; ++pos) {
            uint8_t x = s0[pos];
            if constexpr (HasXorSrc) x ^= s1[pos];
            if constexpr (Row0Ones) dsts[0][pos] ^= x;
            if constexpr (kMulRows > 0) {
                const uint8_t lo = x & 0x0Fu;
                const uint8_t hi = x >> 4u;
                for (int m = 0; m < kMulRows; ++m) {
                    const uint8_t c = coeffs[kMulStart + m];
                    dsts[kMulStart + m][pos] ^=
                        static_cast<uint8_t>(kNibblePairTbl.entry[c].lo[lo] ^ kNibblePairTbl.entry[c].hi[hi]);
                }
            }
        }
        (void)s1;
        (void)coeffs;
    }

    static void gf8_mac_rmw_1src_8out(uint8_t* const dsts[8],
                                      uint32_t num_dst,
                                      const uint8_t* __restrict src,
                                      const uint8_t* __restrict src_xor,
                                      const uint8_t* __restrict coeffs,
                                      bool row0_is_ones,
                                      size_t len) noexcept {
        if (num_dst == 0u || num_dst > 8u || !src || len == 0u) return;
        auto dispatch_sub = [&](uint8_t* const* d, uint32_t nd, const uint8_t* s_a,
                                const uint8_t* s_b, const uint8_t* cf, bool r0,
                                size_t slen) noexcept {
            if (s_b != nullptr) {
                if (r0) {
                    switch (nd) {
                        case 6u: gf8_mac_rmw_1src_8out_ymm<6, true, true>(d, s_a, s_b, cf, slen); break;
                        case 5u: gf8_mac_rmw_1src_8out_ymm<5, true, true>(d, s_a, s_b, cf, slen); break;
                        case 4u: gf8_mac_rmw_1src_8out_ymm<4, true, true>(d, s_a, s_b, cf, slen); break;
                        case 3u: gf8_mac_rmw_1src_8out_ymm<3, true, true>(d, s_a, s_b, cf, slen); break;
                        case 2u: gf8_mac_rmw_1src_8out_ymm<2, true, true>(d, s_a, s_b, cf, slen); break;
                        case 1u: gf8_mac_rmw_1src_8out_ymm<1, true, true>(d, s_a, s_b, cf, slen); break;
                        default: break;
                    }
                } else {
                    switch (nd) {
                        case 5u: gf8_mac_rmw_1src_8out_ymm<5, false, true>(d, s_a, s_b, cf, slen); break;
                        case 4u: gf8_mac_rmw_1src_8out_ymm<4, false, true>(d, s_a, s_b, cf, slen); break;
                        case 3u: gf8_mac_rmw_1src_8out_ymm<3, false, true>(d, s_a, s_b, cf, slen); break;
                        case 2u: gf8_mac_rmw_1src_8out_ymm<2, false, true>(d, s_a, s_b, cf, slen); break;
                        case 1u: gf8_mac_rmw_1src_8out_ymm<1, false, true>(d, s_a, s_b, cf, slen); break;
                        default: break;
                    }
                }
            } else {
                if (r0) {
                    switch (nd) {
                        case 6u: gf8_mac_rmw_1src_8out_ymm<6, true, false>(d, s_a, nullptr, cf, slen); break;
                        case 5u: gf8_mac_rmw_1src_8out_ymm<5, true, false>(d, s_a, nullptr, cf, slen); break;
                        case 4u: gf8_mac_rmw_1src_8out_ymm<4, true, false>(d, s_a, nullptr, cf, slen); break;
                        case 3u: gf8_mac_rmw_1src_8out_ymm<3, true, false>(d, s_a, nullptr, cf, slen); break;
                        case 2u: gf8_mac_rmw_1src_8out_ymm<2, true, false>(d, s_a, nullptr, cf, slen); break;
                        case 1u: xor_buf(d[0], s_a, slen); break;
                        default: break;
                    }
                } else {
                    switch (nd) {
                        case 5u: gf8_mac_rmw_1src_8out_ymm<5, false, false>(d, s_a, nullptr, cf, slen); break;
                        case 4u: gf8_mac_rmw_1src_8out_ymm<4, false, false>(d, s_a, nullptr, cf, slen); break;
                        case 3u: gf8_mac_rmw_1src_8out_ymm<3, false, false>(d, s_a, nullptr, cf, slen); break;
                        case 2u: gf8_mac_rmw_1src_8out_ymm<2, false, false>(d, s_a, nullptr, cf, slen); break;
                        case 1u: gf8_mac_rmw_1src_8out_ymm<1, false, false>(d, s_a, nullptr, cf, slen); break;
                        default: break;
                    }
                }
            }
        };
        const uint32_t first_cap = row0_is_ones ? 6u : 5u;
        if (num_dst <= first_cap) {
            dispatch_sub(dsts, num_dst, src, src_xor, coeffs, row0_is_ones, len);
            return;
        }
        constexpr size_t kSubStrip = 4096u;
        for (size_t sub = 0u; sub < len; sub += kSubStrip) {
            const size_t slen = (len - sub < kSubStrip) ? (len - sub) : kSubStrip;
            uint8_t* d_off[8];
            for (uint32_t k = 0u; k < num_dst; ++k) d_off[k] = dsts[k] + sub;
            const uint8_t* s_a = src + sub;
            const uint8_t* s_b = (src_xor != nullptr) ? (src_xor + sub) : nullptr;
            uint32_t rl = 0u;
            while (rl < num_dst) {
                const bool blk_r0 = row0_is_ones && (rl == 0u);
                const uint32_t rem_r = num_dst - rl;
                const uint32_t cap = (blk_r0 && rem_r < 6u) ? 5u : 4u;
                const uint32_t take = (rem_r > cap) ? cap : rem_r;
                dispatch_sub(d_off + rl, take, s_a, s_b, coeffs + rl, blk_r0, slen);
                rl += take;
            }
        }
    }

    template <int Rows, bool Row0Ones>
    CHEETAH_NOINLINE static void gf8_mac_rmw_4out_t(uint8_t* const dsts[4],
                                                    const uint8_t* const* __restrict srcs,
                                                    uint32_t num_src,
                                                    const uint8_t* __restrict row_major_mat,
                                                    size_t len) noexcept {
        if (num_src == 1u) {
            gf8_mac_rmw_1src_8out_ymm<Rows, Row0Ones, false>(dsts, srcs[0], nullptr, row_major_mat, len);
            return;
        }
        constexpr int kMulStart = Row0Ones ? 1 : 0;
        constexpr int kMulRows = Rows - kMulStart;
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        size_t pos = 0u;
        for (; pos + 64u <= len; pos += 64u) {
            __m256i a0[Rows], a1[Rows];
            for (int r = 0; r < Rows; ++r) {
                a0[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[r] + pos));
                a1[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[r] + pos + 32u));
            }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (uint32_t u = 0u; u < num_src; ++u) {
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[u] + pos));
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[u] + pos + 32u));
                if constexpr (Row0Ones) {
                    a0[0] = _mm256_xor_si256(a0[0], x0);
                    a1[0] = _mm256_xor_si256(a1[0], x1);
                }
                if constexpr (kMulRows > 0) {
                    const __m256i lo0 = _mm256_and_si256(x0, mask_0f);
                    const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
                    const __m256i lo1 = _mm256_and_si256(x1, mask_0f);
                    const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask_0f);
                    for (int m = 0; m < kMulRows; ++m) {
                        const uint8_t c = row_major_mat[static_cast<size_t>(kMulStart + m) * num_src + u];
                        const __m256i tbl_lo = avx2_broadcast_16B(kNibblePairTbl.entry[c].lo);
                        a0[kMulStart + m] = _mm256_xor_si256(a0[kMulStart + m], _mm256_shuffle_epi8(tbl_lo, lo0));
                        a1[kMulStart + m] = _mm256_xor_si256(a1[kMulStart + m], _mm256_shuffle_epi8(tbl_lo, lo1));
                        const __m256i tbl_hi = avx2_broadcast_16B(kNibblePairTbl.entry[c].hi);
                        a0[kMulStart + m] = _mm256_xor_si256(a0[kMulStart + m], _mm256_shuffle_epi8(tbl_hi, hi0));
                        a1[kMulStart + m] = _mm256_xor_si256(a1[kMulStart + m], _mm256_shuffle_epi8(tbl_hi, hi1));
                    }
                }
            }
            for (int r = 0; r < Rows; ++r) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[r] + pos), a0[r]);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[r] + pos + 32u), a1[r]);
            }
        }
        for (; pos + 32u <= len; pos += 32u) {
            __m256i a0[Rows];
            for (int r = 0; r < Rows; ++r) {
                a0[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[r] + pos));
            }
            for (uint32_t u = 0u; u < num_src; ++u) {
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[u] + pos));
                if constexpr (Row0Ones) a0[0] = _mm256_xor_si256(a0[0], x0);
                if constexpr (kMulRows > 0) {
                    const __m256i lo0 = _mm256_and_si256(x0, mask_0f);
                    const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
                    for (int m = 0; m < kMulRows; ++m) {
                        const uint8_t c = row_major_mat[static_cast<size_t>(kMulStart + m) * num_src + u];
                        const __m256i tbl_lo = avx2_broadcast_16B(kNibblePairTbl.entry[c].lo);
                        const __m256i tbl_hi = avx2_broadcast_16B(kNibblePairTbl.entry[c].hi);
                        a0[kMulStart + m] = _mm256_xor_si256(
                            a0[kMulStart + m],
                            _mm256_xor_si256(_mm256_shuffle_epi8(tbl_lo, lo0),
                                             _mm256_shuffle_epi8(tbl_hi, hi0)));
                    }
                }
            }
            for (int r = 0; r < Rows; ++r) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[r] + pos), a0[r]);
            }
        }
        for (; pos < len; ++pos) {
            uint8_t acc[Rows];
            for (int r = 0; r < Rows; ++r) acc[r] = dsts[r][pos];
            for (uint32_t u = 0u; u < num_src; ++u) {
                const uint8_t x = srcs[u][pos];
                if constexpr (Row0Ones) acc[0] = static_cast<uint8_t>(acc[0] ^ x);
                if constexpr (kMulRows > 0) {
                    const uint8_t lo_n = static_cast<uint8_t>(x & 0x0Fu);
                    const uint8_t hi_n = static_cast<uint8_t>(x >> 4u);
                    for (int m = 0; m < kMulRows; ++m) {
                        const uint8_t c = row_major_mat[static_cast<size_t>(kMulStart + m) * num_src + u];
                        acc[kMulStart + m] = static_cast<uint8_t>(
                            acc[kMulStart + m] ^ kNibblePairTbl.entry[c].lo[lo_n] ^ kNibblePairTbl.entry[c].hi[hi_n]);
                    }
                }
            }
            for (int r = 0; r < Rows; ++r) dsts[r][pos] = acc[r];
        }
        (void)row_major_mat;
    }

    static void gf8_mac_rmw_4out(uint8_t* const dsts[4],
                                 uint32_t num_dst,
                                 const uint8_t* const* __restrict srcs,
                                 uint32_t num_src,
                                 const uint8_t* __restrict row_major_mat,
                                 bool row0_is_ones,
                                 size_t len) noexcept {
        if (num_dst == 0u || num_src == 0u || len == 0u) return;
        if (row0_is_ones) {
            switch (num_dst) {
                case 4u: gf8_mac_rmw_4out_t<4, true>(dsts, srcs, num_src, row_major_mat, len); break;
                case 3u: gf8_mac_rmw_4out_t<3, true>(dsts, srcs, num_src, row_major_mat, len); break;
                case 2u: gf8_mac_rmw_4out_t<2, true>(dsts, srcs, num_src, row_major_mat, len); break;
                case 1u: gf8_mac_rmw_4out_t<1, true>(dsts, srcs, num_src, row_major_mat, len); break;
                default: break;
            }
        } else {
            switch (num_dst) {
                case 4u: gf8_mac_rmw_4out_t<4, false>(dsts, srcs, num_src, row_major_mat, len); break;
                case 3u: gf8_mac_rmw_4out_t<3, false>(dsts, srcs, num_src, row_major_mat, len); break;
                case 2u: gf8_mac_rmw_4out_t<2, false>(dsts, srcs, num_src, row_major_mat, len); break;
                case 1u: gf8_mac_rmw_4out_t<1, false>(dsts, srcs, num_src, row_major_mat, len); break;
                default: break;
            }
        }
    }

    CHEETAH_NOINLINE static void tower_scale_planar_general(uint8_t* dst, const uint8_t* src,
                                                             uint8_t k0, uint8_t k1, uint8_t k2,
                                                             size_t bytes) noexcept {
        const __m256i lo0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].lo);
        const __m256i hi0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].hi);
        const __m256i lo1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].lo);
        const __m256i hi1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].hi);
        const __m256i lo2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].lo);
        const __m256i hi2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].hi);
        [[maybe_unused]] const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
            const __m256i lo_a = _mm256_and_si256(a0, mask_0f);
            const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(a0, 4), mask_0f);
            const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a),
                                                _mm256_shuffle_epi8(hi0, hi_a));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32u));
            const __m256i lo_b = _mm256_and_si256(a1, mask_0f);
            const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(a1, 4), mask_0f);
            const __m256i p1 = _mm256_xor_si256(_mm256_shuffle_epi8(lo1, lo_b),
                                                _mm256_shuffle_epi8(hi1, hi_b));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_xor_si256(p0, p1));
            const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
            const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
            const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                                _mm256_shuffle_epi8(hi2, hi_s));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), _mm256_xor_si256(p0, p2));
        }
    }

    CHEETAH_NOINLINE static void tower_scale_xor_planar_general(uint8_t* __restrict dst,
                                                                 const uint8_t* __restrict src,
                                                                 uint8_t k0, uint8_t k1, uint8_t k2,
                                                                 size_t bytes) noexcept {
        const __m256i lo0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].lo);
        const __m256i hi0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].hi);
        const __m256i lo1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].lo);
        const __m256i hi1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].hi);
        const __m256i lo2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].lo);
        const __m256i hi2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].hi);
        [[maybe_unused]] const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
            const __m256i lo_a = _mm256_and_si256(a0, mask_0f);
            const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(a0, 4), mask_0f);
            const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a),
                                                _mm256_shuffle_epi8(hi0, hi_a));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32u));
            const __m256i lo_b = _mm256_and_si256(a1, mask_0f);
            const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(a1, 4), mask_0f);
            const __m256i p1 = _mm256_xor_si256(_mm256_shuffle_epi8(lo1, lo_b),
                                                _mm256_shuffle_epi8(hi1, hi_b));
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off),
                                _mm256_xor_si256(d0, _mm256_xor_si256(p0, p1)));
            const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
            const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
            const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                                _mm256_shuffle_epi8(hi2, hi_s));
            const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 32u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u),
                                _mm256_xor_si256(d1, _mm256_xor_si256(p0, p2)));
        }
    }

    static CHEETAH_FORCE_INLINE void avx2_tower_r2_fwd_step64(
        uint8_t* __restrict x, uint8_t* __restrict y, size_t off,
        __m256i lo0, __m256i hi0, __m256i lo1, __m256i hi1,
        __m256i lo2, __m256i hi2, __m256i mask_0f) noexcept {
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + off));
        const __m256i lo_a = _mm256_and_si256(y0, mask_0f);
        const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(y0, 4), mask_0f);
        const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a),
                                            _mm256_shuffle_epi8(hi0, hi_a));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + off + 32u));
        const __m256i lo_b = _mm256_and_si256(y1, mask_0f);
        const __m256i p1_lo = _mm256_shuffle_epi8(lo1, lo_b);
        const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
        const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(y1, 4), mask_0f);
        const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(hi1, hi_b));
        const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + off));
        const __m256i nx0 = _mm256_xor_si256(x0, _mm256_xor_si256(p0, p1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + off), nx0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + off), _mm256_xor_si256(nx0, y0));
        const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                            _mm256_shuffle_epi8(hi2, hi_s));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + off + 32u));
        const __m256i nx1 = _mm256_xor_si256(x1, _mm256_xor_si256(p0, p2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + off + 32u), nx1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + off + 32u), _mm256_xor_si256(nx1, y1));
    }

    static CHEETAH_FORCE_INLINE void avx2_tower_r2_inv_step64(
        uint8_t* __restrict x, uint8_t* __restrict y, size_t off,
        __m256i lo0, __m256i hi0, __m256i lo1, __m256i hi1,
        __m256i lo2, __m256i hi2, __m256i mask_0f) noexcept {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + off));
        const __m256i ny0 = _mm256_xor_si256(
            x0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + off)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + off), ny0);
        const __m256i lo_a = _mm256_and_si256(ny0, mask_0f);
        const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(ny0, 4), mask_0f);
        const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a),
                                            _mm256_shuffle_epi8(hi0, hi_a));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + off + 32u));
        const __m256i ny1 = _mm256_xor_si256(
            x1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + off + 32u)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + off + 32u), ny1);
        const __m256i lo_b = _mm256_and_si256(ny1, mask_0f);
        const __m256i p1_lo = _mm256_shuffle_epi8(lo1, lo_b);
        const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
        const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(ny1, 4), mask_0f);
        const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(hi1, hi_b));
        const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + off),
                            _mm256_xor_si256(x0, _mm256_xor_si256(p0, p1)));
        const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                            _mm256_shuffle_epi8(hi2, hi_s));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + off + 32u),
                            _mm256_xor_si256(x1, _mm256_xor_si256(p0, p2)));
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_planar_general(uint8_t* __restrict x,
                                                             uint8_t* __restrict y,
                                                             uint8_t k0, uint8_t k1, uint8_t k2,
                                                             size_t bytes) noexcept {
        const __m256i lo0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].lo);
        const __m256i hi0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].hi);
        const __m256i lo1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].lo);
        const __m256i hi1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].hi);
        const __m256i lo2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].lo);
        const __m256i hi2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            avx2_tower_r2_fwd_step64(x, y, off, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_planar_general(uint8_t* __restrict x,
                                                             uint8_t* __restrict y,
                                                             uint8_t k0, uint8_t k1, uint8_t k2,
                                                             size_t bytes) noexcept {
        const __m256i lo0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].lo);
        const __m256i hi0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].hi);
        const __m256i lo1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].lo);
        const __m256i hi1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].hi);
        const __m256i lo2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].lo);
        const __m256i hi2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            avx2_tower_r2_inv_step64(x, y, off, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
        }
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_2pair_planar_general(
        uint8_t* __restrict x0, uint8_t* __restrict y0,
        uint8_t* __restrict x1, uint8_t* __restrict y1,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const __m256i lo0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].lo);
        const __m256i hi0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].hi);
        const __m256i lo1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].lo);
        const __m256i hi1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].hi);
        const __m256i lo2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].lo);
        const __m256i hi2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            avx2_tower_r2_fwd_step64(x0, y0, off, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
        }
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            avx2_tower_r2_fwd_step64(x1, y1, off, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_2pair_planar_general(
        uint8_t* __restrict x0, uint8_t* __restrict y0,
        uint8_t* __restrict x1, uint8_t* __restrict y1,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const __m256i lo0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].lo);
        const __m256i hi0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].hi);
        const __m256i lo1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].lo);
        const __m256i hi1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].hi);
        const __m256i lo2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].lo);
        const __m256i hi2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            avx2_tower_r2_inv_step64(x0, y0, off, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
        }
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            avx2_tower_r2_inv_step64(x1, y1, off, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
        }
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_planar_general_batch(
        uint8_t* base, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const __m256i lo0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].lo);
        const __m256i hi0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].hi);
        const __m256i lo1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].lo);
        const __m256i hi1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].hi);
        const __m256i lo2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].lo);
        const __m256i hi2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                avx2_tower_r2_fwd_step64(x, y, off, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_planar_general_batch(
        uint8_t* base, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const __m256i lo0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].lo);
        const __m256i hi0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].hi);
        const __m256i lo1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].lo);
        const __m256i hi1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].hi);
        const __m256i lo2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].lo);
        const __m256i hi2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                avx2_tower_r2_inv_step64(x, y, off, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_2batch_planar_general(
        uint8_t* base0, uint8_t* base1, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const __m256i lo0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].lo);
        const __m256i hi0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].hi);
        const __m256i lo1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].lo);
        const __m256i hi1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].hi);
        const __m256i lo2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].lo);
        const __m256i hi2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base0 + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                avx2_tower_r2_fwd_step64(x, y, off, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base1 + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                avx2_tower_r2_fwd_step64(x, y, off, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_2batch_planar_general(
        uint8_t* base0, uint8_t* base1, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const __m256i lo0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].lo);
        const __m256i hi0 = avx2_broadcast_16B(kNibblePairTbl.entry[k0].hi);
        const __m256i lo1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].lo);
        const __m256i hi1 = avx2_broadcast_16B(kNibblePairTbl.entry[k1].hi);
        const __m256i lo2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].lo);
        const __m256i hi2 = avx2_broadcast_16B(kNibblePairTbl.entry[k2].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base0 + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                avx2_tower_r2_inv_step64(x, y, off, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base1 + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                avx2_tower_r2_inv_step64(x, y, off, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
    }

    static CHEETAH_FORCE_INLINE uint8_t avx2_h_or_u8(__m256i v) noexcept {
        __m128i x = _mm_or_si128(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        x = _mm_or_si128(x, _mm_srli_si128(x, 8));
        uint64_t w = static_cast<uint64_t>(_mm_cvtsi128_si64(x));
        w |= (w >> 32u);
        w |= (w >> 16u);
        w |= (w >> 8u);
        return static_cast<uint8_t>(w & 0xFFu);
    }

    CHEETAH_NOINLINE static uint8_t or_reduce(const uint8_t* __restrict buf, size_t nbytes) noexcept {
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        size_t i = 0u;
        for (; i + 128u <= nbytes; i += 128u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 32u));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 64u));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 96u));
            a0 = _mm256_or_si256(a0, _mm256_or_si256(v0, v2));
            a1 = _mm256_or_si256(a1, _mm256_or_si256(v1, v3));
        }
        for (; i + 32u <= nbytes; i += 32u) {
            a0 = _mm256_or_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i)));
        }
        uint8_t out = avx2_h_or_u8(_mm256_or_si256(a0, a1));
        for (; i < nbytes; ++i) out = static_cast<uint8_t>(out | buf[i]);
        return out;
    }

    CHEETAH_NOINLINE static uint8_t xor_and_or_reduce(uint8_t* __restrict dst,
                                                      const uint8_t* __restrict src,
                                                      size_t nbytes) noexcept {
        if (src == nullptr) return or_reduce(dst, nbytes);
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        size_t i = 0u;
        for (; i + 64u <= nbytes; i += 64u) {
            const __m256i r0 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
            const __m256i r1 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), r1);
            a0 = _mm256_or_si256(a0, r0);
            a1 = _mm256_or_si256(a1, r1);
        }
        for (; i + 32u <= nbytes; i += 32u) {
            const __m256i r0 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), r0);
            a0 = _mm256_or_si256(a0, r0);
        }
        uint8_t out = avx2_h_or_u8(_mm256_or_si256(a0, a1));
        for (; i < nbytes; ++i) {
            const uint8_t r = static_cast<uint8_t>(dst[i] ^ src[i]);
            dst[i] = r;
            out = static_cast<uint8_t>(out | r);
        }
        return out;
    }

    CHEETAH_NOINLINE static uint8_t xor_cmp_or_reduce(const uint8_t* __restrict a,
                                                      const uint8_t* __restrict b,
                                                      size_t nbytes) noexcept {
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        size_t i = 0u;
        for (; i + 64u <= nbytes; i += 64u) {
            const __m256i x0 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
            const __m256i x1 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32u)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32u)));
            a0 = _mm256_or_si256(a0, x0);
            a1 = _mm256_or_si256(a1, x1);
        }
        for (; i + 32u <= nbytes; i += 32u) {
            a0 = _mm256_or_si256(a0, _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i))));
        }
        uint8_t out = avx2_h_or_u8(_mm256_or_si256(a0, a1));
        for (; i < nbytes; ++i) out = static_cast<uint8_t>(out | static_cast<uint8_t>(a[i] ^ b[i]));
        return out;
    }

    CHEETAH_NOINLINE static uint32_t scale_xor_cmp_gf8(const uint8_t* src,
                                                       const uint8_t* cmp,
                                                       size_t nbytes,
                                                       uint8_t c) noexcept {
        if (nbytes == 0u) return 0u;
        if (c == 0u) return or_reduce(cmp, nbytes);
        if (c == 1u) return xor_cmp_or_reduce(src, cmp, nbytes);
        const __m256i lo_tbl = avx2_broadcast_16B(kNibblePairTbl.entry[c].lo);
        const __m256i hi_tbl = avx2_broadcast_16B(kNibblePairTbl.entry[c].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        size_t i = 0u;
        for (; i + 64u <= nbytes; i += 64u) {
            const __m256i m0 = avx2_gf_mul_vec(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), lo_tbl, hi_tbl, mask_0f);
            const __m256i m1 = avx2_gf_mul_vec(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), lo_tbl, hi_tbl, mask_0f);
            a0 = _mm256_or_si256(a0, _mm256_xor_si256(
                m0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i))));
            a1 = _mm256_or_si256(a1, _mm256_xor_si256(
                m1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 32u))));
        }
        for (; i + 32u <= nbytes; i += 32u) {
            const __m256i m0 = avx2_gf_mul_vec(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), lo_tbl, hi_tbl, mask_0f);
            a0 = _mm256_or_si256(a0, _mm256_xor_si256(
                m0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i))));
        }
        uint8_t out = avx2_h_or_u8(_mm256_or_si256(a0, a1));
        const uint8_t* lo_p = kNibblePairTbl.entry[c].lo;
        const uint8_t* hi_p = kNibblePairTbl.entry[c].hi;
        for (; i < nbytes; ++i) {
            const uint8_t prod = static_cast<uint8_t>(lo_p[src[i] & 0x0Fu] ^ hi_p[src[i] >> 4u]);
            out = static_cast<uint8_t>(out | static_cast<uint8_t>(prod ^ cmp[i]));
        }
        return out;
    }

    CHEETAH_NOINLINE static void xor3_buf(uint8_t* __restrict dst,
                                          const uint8_t* __restrict a,
                                          const uint8_t* __restrict b,
                                          size_t nbytes) noexcept {
        size_t i = 0u;
        for (; i + 128u <= nbytes; i += 128u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32u));
            const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 64u));
            const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 96u));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32u));
            const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 64u));
            const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 96u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(a0, b0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_xor_si256(a1, b1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), _mm256_xor_si256(a2, b2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), _mm256_xor_si256(a3, b3));
        }
        for (; i + 32u <= nbytes; i += 32u) {
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i))));
        }
        for (; i < nbytes; ++i) dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }

    CHEETAH_NOINLINE static void xor_accum_multi(uint8_t* __restrict dst,
                                                 const uint8_t* const* __restrict srcs,
                                                 uint32_t count,
                                                 size_t nbytes,
                                                 bool first_batch) noexcept {
        if (nbytes == 0u) return;
        if (count == 0u) {
            if (first_batch) std::memset(dst, 0, nbytes);
            return;
        }
        if (nbytes == 64u) {
            __m256i a0 = first_batch ? _mm256_setzero_si256()
                                     : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst));
            __m256i a1 = first_batch ? _mm256_setzero_si256()
                                     : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 32u));
            for (uint32_t j = 0u; j < count; ++j) {
                const uint8_t* sp = srcs[j];
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32u), a1);
            return;
        }
        uint32_t jb = 0u;
        for (; count - jb >= 4u; jb += 4u) {
            const bool fb = first_batch && (jb == 0u);
            const uint8_t* s0 = srcs[jb];
            const uint8_t* s1 = srcs[jb + 1u];
            const uint8_t* s2 = srcs[jb + 2u];
            const uint8_t* s3 = srcs[jb + 3u];
            size_t pos = 0u;
            for (; nbytes - pos >= 128u; pos += 128u) {
                __m256i a0 = fb ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos))
                                : _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos)),
                                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos)));
                __m256i a1 = fb ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos + 32u))
                                : _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos + 32u)),
                                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos + 32u)));
                __m256i a2 = fb ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos + 64u))
                                : _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos + 64u)),
                                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos + 64u)));
                __m256i a3 = fb ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos + 96u))
                                : _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos + 96u)),
                                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos + 96u)));
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos)));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos + 32u)));
                a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos + 64u)));
                a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos + 96u)));
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + pos)));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + pos + 32u)));
                a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + pos + 64u)));
                a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + pos + 96u)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos),
                                    _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + pos))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32u),
                                    _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + pos + 32u))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 64u),
                                    _mm256_xor_si256(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + pos + 64u))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 96u),
                                    _mm256_xor_si256(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + pos + 96u))));
            }
            for (; nbytes - pos >= 32u; pos += 32u) {
                __m256i a0 = fb ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos)));
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos)));
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + pos)));
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + pos)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), a0);
            }
            for (; pos < nbytes; ++pos) {
                const uint8_t b = fb ? uint8_t{0u} : dst[pos];
                dst[pos] = static_cast<uint8_t>(b ^ s0[pos] ^ s1[pos] ^ s2[pos] ^ s3[pos]);
            }
        }
        if (jb < count) {
            const bool fb = first_batch && (jb == 0u);
            size_t pos = 0u;
            for (; nbytes - pos >= 32u; pos += 32u) {
                __m256i a0 = fb ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
                for (uint32_t j = jb; j < count; ++j) {
                    a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + pos)));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), a0);
            }
            for (; pos < nbytes; ++pos) {
                uint8_t acc = fb ? uint8_t{0u} : dst[pos];
                for (uint32_t j = jb; j < count; ++j) acc ^= srcs[j][pos];
                dst[pos] = acc;
            }
        }
    }

    // ========================================================================
    // Multi-Row GF(2^16) Matmul (XFER-02: M*K -> K hoisted deinterleave, <=11 YMMs)
    // ========================================================================

    struct Avx2Tw16Bytes {
        uint8_t k0;
        uint8_t k1;
        uint8_t k2;
    };

    template <uint32_t NR>
    CHEETAH_NOINLINE static void gf16_matmul_tile_ymm(uint8_t* const (&dp)[NR],
                                                      const uint8_t* const* sp,
                                                      uint32_t jb,
                                                      const Avx2Tw16Bytes (*mt)[NR],
                                                      size_t tlen,
                                                      bool load_dst,
                                                      bool load_interleaved,
                                                      bool store_interleaved) noexcept {
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (size_t off = 0u; off + 64u <= tlen; off += 64u) {
            __m256i a0[NR], a1[NR];
            if (load_dst) {
                if (load_interleaved) {
                    const __m256i shuf_de = _mm256_load_si256(
                        reinterpret_cast<const __m256i*>(kAvx2DeinterleaveShuf));
                    for (uint32_t r = 0u; r < NR; ++r) {
                        avx2_deinterleave_64B_regs(dp[r] + off, shuf_de, a0[r], a1[r]);
                    }
                } else {
                    for (uint32_t r = 0u; r < NR; ++r) {
                        a0[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp[r] + off));
                        a1[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp[r] + off + 32u));
                    }
                }
            } else {
                const __m256i z = _mm256_setzero_si256();
                for (uint32_t r = 0u; r < NR; ++r) {
                    a0[r] = z;
                    a1[r] = z;
                }
            }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t j = 0u; j < jb; ++j) {
                const __m256i v0 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(sp[j] + off));
                const __m256i v1 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(sp[j] + off + 32u));
                // Pass 0: v0 * k0 -> a0[r], a1[r]
                {
                    const __m256i lo_n = _mm256_and_si256(v0, mask_0f);
                    const __m256i hi_n = _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask_0f);
                    for (uint32_t r = 0u; r < NR; ++r) {
                        const __m256i p0 = avx2_gf_mul_nibbles(lo_n, hi_n, mt[j][r].k0);
                        a0[r] = _mm256_xor_si256(a0[r], p0);
                        a1[r] = _mm256_xor_si256(a1[r], p0);
                    }
                }
                // Pass 1: v1 * k1 -> a0[r]
                {
                    const __m256i lo_n = _mm256_and_si256(v1, mask_0f);
                    const __m256i hi_n = _mm256_and_si256(_mm256_srli_epi16(v1, 4), mask_0f);
                    for (uint32_t r = 0u; r < NR; ++r) {
                        a0[r] = _mm256_xor_si256(
                            a0[r], avx2_gf_mul_nibbles(lo_n, hi_n, mt[j][r].k1));
                    }
                }
                // Pass 2: (v0 ^ v1) * k2 -> a1[r]
                {
                    const __m256i vs = _mm256_xor_si256(v0, v1);
                    const __m256i lo_n = _mm256_and_si256(vs, mask_0f);
                    const __m256i hi_n = _mm256_and_si256(_mm256_srli_epi16(vs, 4), mask_0f);
                    for (uint32_t r = 0u; r < NR; ++r) {
                        a1[r] = _mm256_xor_si256(
                            a1[r], avx2_gf_mul_nibbles(lo_n, hi_n, mt[j][r].k2));
                    }
                }
            }
            if (store_interleaved) {
                const __m256i shuf_re = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(kAvx2InterleaveShuf));
                for (uint32_t r = 0u; r < NR; ++r) {
                    avx2_interleave_64B_regs(dp[r] + off, a0[r], a1[r], shuf_re);
                }
            } else {
                for (uint32_t r = 0u; r < NR; ++r) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp[r] + off), a0[r]);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp[r] + off + 32u), a1[r]);
                }
            }
        }
    }

    CHEETAH_NOINLINE static void gf16_matmul(uint8_t* const* __restrict dsts,
                                             uint32_t num_dst,
                                             size_t dst_offset,
                                             const uint8_t* const* __restrict srcs,
                                             uint32_t num_src,
                                             size_t src_offset,
                                             const cheetah_core::TowerTwiddle* __restrict row_major_tw,
                                             size_t len,
                                             bool src_planar,
                                             bool dst_planar,
                                             bool xor_acc) noexcept {
        if (num_dst == 0u || len == 0u) return;
        if (num_src == 0u) {
            if (!xor_acc) {
                for (uint32_t r = 0u; r < num_dst; ++r) std::memset(dsts[r] + dst_offset, 0, len);
            }
            return;
        }
        constexpr uint32_t kSrcBatch = 8u;
        constexpr size_t kTileBytes = 256u;
        alignas(32) uint8_t src_pack[kSrcBatch][kTileBytes];
        const uint8_t* s_ptrs[kSrcBatch];

        for (size_t pos = 0u; pos < len; pos += kTileBytes) {
            const size_t tlen = ((len - pos) < kTileBytes) ? (len - pos) : kTileBytes;
            for (uint32_t cb = 0u; cb < num_src;) {
                const uint32_t jb = ((num_src - cb) < kSrcBatch) ? (num_src - cb) : kSrcBatch;
                const bool is_first_cb = (cb == 0u);
                const bool is_last_cb = (cb + jb == num_src);
                const bool load_dst = xor_acc || !is_first_cb;
                const bool load_interleaved = load_dst && is_first_cb && !dst_planar;
                const bool store_interleaved = is_last_cb && !dst_planar;

                if (!src_planar) {
                    for (uint32_t j = 0u; j < jb; ++j) {
                        deinterleave_64B(src_pack[j], srcs[cb + j] + src_offset + pos, tlen);
                        s_ptrs[j] = src_pack[j];
                    }
                } else {
                    for (uint32_t j = 0u; j < jb; ++j) {
                        s_ptrs[j] = srcs[cb + j] + src_offset + pos;
                    }
                }

                uint32_t r0 = 0u;
                for (; num_dst - r0 >= 2u; r0 += 2u) {
                    uint8_t* dp[2] = {dsts[r0] + dst_offset + pos,
                                      dsts[r0 + 1u] + dst_offset + pos};
                    Avx2Tw16Bytes mt[kSrcBatch][2];
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        const cheetah_core::TowerTwiddle* trow =
                            row_major_tw + static_cast<size_t>(r0 + r) * num_src + cb;
                        for (uint32_t j = 0u; j < jb; ++j) {
                            mt[j][r] = Avx2Tw16Bytes{trow[j].k0, trow[j].k1, trow[j].k2};
                        }
                    }
                    gf16_matmul_tile_ymm<2u>(dp, s_ptrs, jb, mt, tlen,
                                             load_dst, load_interleaved, store_interleaved);
                }
                if (r0 < num_dst) {
                    uint8_t* dp[1] = {dsts[r0] + dst_offset + pos};
                    Avx2Tw16Bytes mt[kSrcBatch][1];
                    const cheetah_core::TowerTwiddle* trow =
                        row_major_tw + static_cast<size_t>(r0) * num_src + cb;
                    for (uint32_t j = 0u; j < jb; ++j) {
                        mt[j][0] = Avx2Tw16Bytes{trow[j].k0, trow[j].k1, trow[j].k2};
                    }
                    gf16_matmul_tile_ymm<1u>(dp, s_ptrs, jb, mt, tlen,
                                             load_dst, load_interleaved, store_interleaved);
                }
                cb += jb;
            }
        }
    }

    // ========================================================================
    // Register-Resident GF(2^32) Barycentric Row (XFER-08: 11/16 YMMs on 128B,
    // native 11/16 XMMs on terminal 64B [16B x 4] tail, 0 spills!)
    // ========================================================================

    CHEETAH_NOINLINE static void bary_accum_gf32_128_row(
        uint8_t* __restrict dst,
        const uint8_t* const* __restrict srcs,
        const cheetah_core::Tower32Twiddle* __restrict tw_row,
        uint32_t count,
        size_t cur,
        bool first_batch) noexcept {
        using cheetah_core::Twiddle32Kind;
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        __m256i a0, a1, a2, a3;
        if (first_batch) {
            a0 = _mm256_setzero_si256();
            a1 = _mm256_setzero_si256();
            a2 = _mm256_setzero_si256();
            a3 = _mm256_setzero_si256();
        } else {
            const uint8_t* dp = dst + cur;
            a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp));
            a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 32u));
            a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 64u));
            a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 96u));
        }

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t j = 0u; j < count; ++j) {
            const cheetah_core::Tower32Twiddle& tw = tw_row[j];
            if (tw.kind == Twiddle32Kind::Zero) continue;
            const uint8_t* s = srcs[j] + cur;
            if (tw.kind == Twiddle32Kind::One) {
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s)));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32u)));
                a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64u)));
                a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96u)));
                continue;
            }
            if (tw.kind == Twiddle32Kind::GF256) {
                const NibblePair& np = kNibblePairTbl.entry[tw.m0.k0];
                const __m256i lo_t = avx2_broadcast_16B(np.lo);
                const __m256i hi_t = avx2_broadcast_16B(np.hi);
                a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s)), lo_t, hi_t, mask_0f));
                a1 = _mm256_xor_si256(a1, avx2_gf_mul_vec(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32u)), lo_t, hi_t, mask_0f));
                a2 = _mm256_xor_si256(a2, avx2_gf_mul_vec(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64u)), lo_t, hi_t, mask_0f));
                a3 = _mm256_xor_si256(a3, avx2_gf_mul_vec(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96u)), lo_t, hi_t, mask_0f));
                continue;
            }
            if (tw.kind == Twiddle32Kind::GF65536) {
                {
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
                    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32u));
                    avx2_gf16_acc_one_256(v0, v1, tw.m0, mask_0f, a0, a1);
                }
                {
                    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64u));
                    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96u));
                    avx2_gf16_acc_one_256(v2, v3, tw.m0, mask_0f, a2, a3);
                }
                continue;
            }
            if (tw.kind == Twiddle32Kind::ImaginaryV) {
                {
                    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64u));
                    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96u));
                    avx2_gf16_acc_one_256(v2, v3, tw.m1, mask_0f, a0, a1);
                }
                {
                    const __m256i s0 = _mm256_xor_si256(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64u)));
                    const __m256i s1 = _mm256_xor_si256(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32u)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96u)));
                    avx2_gf16_acc_one_256(s0, s1, tw.m2, mask_0f, a2, a3);
                }
                continue;
            }
            // DiagonalV or General32: 3 sequential Karatsuba phases (<=11/16 YMMs, 0 spills).
            {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32u));
                avx2_gf16_acc_both_256(v0, v1, tw.m0, mask_0f, a0, a1, a2, a3);
            }
            {
                const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64u));
                const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96u));
                avx2_gf16_acc_one_256(v2, v3, tw.m1, mask_0f, a0, a1);
            }
            if (tw.kind == Twiddle32Kind::General32) {
                const __m256i s0 = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64u)));
                const __m256i s1 = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32u)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96u)));
                avx2_gf16_acc_one_256(s0, s1, tw.m2, mask_0f, a2, a3);
            }
        }

        uint8_t* dp = dst + cur;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + 32u), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + 64u), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + 96u), a3);
    }

    CHEETAH_NOINLINE static void bary_accum_gf32_64_tail(
        uint8_t* __restrict dst,
        const uint8_t* const* __restrict srcs,
        const cheetah_core::Tower32Twiddle* __restrict tw_row,
        uint32_t count,
        size_t cur,
        bool first_batch) noexcept {
        using cheetah_core::Twiddle32Kind;
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        __m128i a0, a1, a2, a3;
        if (first_batch) {
            a0 = _mm_setzero_si128();
            a1 = _mm_setzero_si128();
            a2 = _mm_setzero_si128();
            a3 = _mm_setzero_si128();
        } else {
            const uint8_t* dp = dst + cur;
            a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp));
            a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + 16u));
            a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + 32u));
            a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + 48u));
        }

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t j = 0u; j < count; ++j) {
            const cheetah_core::Tower32Twiddle& tw = tw_row[j];
            if (tw.kind == Twiddle32Kind::Zero) continue;
            const uint8_t* s = srcs[j] + cur;
            if (tw.kind == Twiddle32Kind::One) {
                a0 = _mm_xor_si128(a0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(s)));
                a1 = _mm_xor_si128(a1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16u)));
                a2 = _mm_xor_si128(a2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32u)));
                a3 = _mm_xor_si128(a3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48u)));
                continue;
            }
            if (tw.kind == Twiddle32Kind::GF256) {
                const NibblePair& np = kNibblePairTbl.entry[tw.m0.k0];
                const __m128i lo_t = _mm_load_si128(reinterpret_cast<const __m128i*>(np.lo));
                const __m128i hi_t = _mm_load_si128(reinterpret_cast<const __m128i*>(np.hi));
                a0 = _mm_xor_si128(a0, avx2_gf_mul_vec_128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s)), lo_t, hi_t, mask_0f));
                a1 = _mm_xor_si128(a1, avx2_gf_mul_vec_128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16u)), lo_t, hi_t, mask_0f));
                a2 = _mm_xor_si128(a2, avx2_gf_mul_vec_128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32u)), lo_t, hi_t, mask_0f));
                a3 = _mm_xor_si128(a3, avx2_gf_mul_vec_128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48u)), lo_t, hi_t, mask_0f));
                continue;
            }
            if (tw.kind == Twiddle32Kind::GF65536) {
                {
                    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
                    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16u));
                    avx2_gf16_acc_one_128(v0, v1, tw.m0, mask_0f, a0, a1);
                }
                {
                    const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32u));
                    const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48u));
                    avx2_gf16_acc_one_128(v2, v3, tw.m0, mask_0f, a2, a3);
                }
                continue;
            }
            if (tw.kind == Twiddle32Kind::ImaginaryV) {
                {
                    const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32u));
                    const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48u));
                    avx2_gf16_acc_one_128(v2, v3, tw.m1, mask_0f, a0, a1);
                }
                {
                    const __m128i s0 = _mm_xor_si128(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(s)),
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32u)));
                    const __m128i s1 = _mm_xor_si128(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16u)),
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48u)));
                    avx2_gf16_acc_one_128(s0, s1, tw.m2, mask_0f, a2, a3);
                }
                continue;
            }
            {
                const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
                const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16u));
                avx2_gf16_acc_both_128(v0, v1, tw.m0, mask_0f, a0, a1, a2, a3);
            }
            {
                const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32u));
                const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48u));
                avx2_gf16_acc_one_128(v2, v3, tw.m1, mask_0f, a0, a1);
            }
            if (tw.kind == Twiddle32Kind::General32) {
                const __m128i s0 = _mm_xor_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32u)));
                const __m128i s1 = _mm_xor_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16u)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48u)));
                avx2_gf16_acc_one_128(s0, s1, tw.m2, mask_0f, a2, a3);
            }
        }

        uint8_t* dp = dst + cur;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 16u), a1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 32u), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 48u), a3);
    }

    CHEETAH_NOINLINE static void bary_accum_gf32(
        uint32_t k_out,
        uint8_t* const* __restrict dsts,
        const uint8_t* const* __restrict srcs,
        const cheetah_core::Tower32Twiddle* const* __restrict tws,
        uint32_t count,
        size_t off,
        size_t len,
        bool first_batch) noexcept {
        if (k_out == 0u || len == 0u) return;
        if (count == 0u) {
            if (first_batch) {
                for (uint32_t d = 0u; d < k_out; ++d) std::memset(dsts[d] + off, 0, len);
            }
            return;
        }
        const size_t full128 = len & ~size_t{127u};
        constexpr uint32_t kSrcBatch = 32u;
        for (uint32_t cb = 0u; cb < count; cb += kSrcBatch) {
            const uint32_t jb = ((count - cb) < kSrcBatch) ? (count - cb) : kSrcBatch;
            const bool fb = first_batch && (cb == 0u);
            for (uint32_t d = 0u; d < k_out; ++d) {
                for (size_t pos = 0u; pos < full128; pos += 128u) {
                    bary_accum_gf32_128_row(dsts[d], srcs + cb, tws[d] + cb, jb, off + pos, fb);
                }
                if ((len & size_t{64u}) != 0u) {
                    bary_accum_gf32_64_tail(dsts[d], srcs + cb, tws[d] + cb, jb, off + full128, fb);
                }
            }
        }
    }

    // ========================================================================
    // Pure-AVX2 FWHT mod 65535 (XFER-14, fused r32 + L1d-tiled stages)
    // ========================================================================

    CHEETAH_NOINLINE static void fwht_stages_from_32(uint16_t* data, uint32_t n,
                                                     uint32_t start_dist,
                                                     __m256i all_ones) noexcept {
        for (uint32_t dist = start_dist; dist < n; dist <<= 1u) {
            const uint32_t step = dist << 1u;
            for (uint32_t base = 0u; base < n; base += step) {
                uint16_t* pa = data + base;
                uint16_t* pb = pa + dist;
                for (uint32_t j = 0u; j < dist; j += 32u) {
                    __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + j));
                    __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + j));
                    __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + j + 16u));
                    __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + j + 16u));
                    avx2_fwht_bfly_256(a0, b0, all_ones);
                    avx2_fwht_bfly_256(a1, b1, all_ones);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(pa + j), a0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(pb + j), b0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(pa + j + 16u), a1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(pb + j + 16u), b1);
                }
            }
        }
    }

    CHEETAH_NOINLINE static void fwht_mod65535_u16(uint16_t* data, uint32_t n) noexcept {
        if (n == 0u || (n & (n - 1u)) != 0u) return;
        if (n < 16u) {
            for (uint32_t i = 0u; i < n; ++i) {
                if (data[i] == 65535u) data[i] = 0u;
            }
            const auto stage_small = [data, n](uint32_t dist) noexcept {
                const uint32_t step = dist << 1u;
                for (uint32_t base = 0u; base < n; base += step) {
                    for (uint32_t j = 0u; j < dist; ++j) {
                        const uint32_t a = data[base + j];
                        const uint32_t b = data[base + j + dist];
                        uint32_t s = a + b;
                        if (s >= 65535u) s -= 65535u;
                        const uint32_t d = (a >= b) ? (a - b) : (a + 65535u - b);
                        data[base + j] = static_cast<uint16_t>(s);
                        data[base + j + dist] = static_cast<uint16_t>(d);
                    }
                }
            };
            if (n >= 2u) stage_small(1u);
            if (n >= 4u) stage_small(2u);
            if (n >= 8u) stage_small(4u);
            return;
        }
        if (n == 16u) {
            const __m128i all_ones = _mm_set1_epi16(-1);
            const __m128i shuf = _mm_load_si128(reinterpret_cast<const __m128i*>(kAvx2FwhtShuf32));
            __m128i v0 = avx2_canon_mod65535_128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(data)), all_ones);
            __m128i v1 = avx2_canon_mod65535_128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 8u)), all_ones);
            __m128i p0 = _mm_shuffle_epi8(v0, shuf);
            __m128i p1 = _mm_shuffle_epi8(v1, shuf);
            __m128i a = _mm_unpacklo_epi64(p0, p1);
            __m128i b = _mm_unpackhi_epi64(p0, p1);
            avx2_fwht_bfly_128(a, b, all_ones);
            p0 = _mm_shuffle_epi8(a, shuf);
            p1 = _mm_shuffle_epi8(b, shuf);
            a = _mm_unpacklo_epi64(p0, p1);
            b = _mm_unpackhi_epi64(p0, p1);
            avx2_fwht_bfly_128(a, b, all_ones);
            p0 = _mm_shuffle_epi8(a, shuf);
            p1 = _mm_shuffle_epi8(b, shuf);
            a = _mm_unpacklo_epi64(p0, p1);
            b = _mm_unpackhi_epi64(p0, p1);
            avx2_fwht_bfly_128(a, b, all_ones);
            p0 = _mm_shuffle_epi8(a, shuf);
            p1 = _mm_shuffle_epi8(b, shuf);
            v0 = _mm_unpacklo_epi64(p0, p1);
            v1 = _mm_unpackhi_epi64(p0, p1);
            avx2_fwht_bfly_128(v0, v1, all_ones);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(data), v0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(data + 8u), v1);
            return;
        }
        const __m256i all_ones = _mm256_set1_epi16(-1);
        const __m256i shuf = _mm256_load_si256(reinterpret_cast<const __m256i*>(kAvx2FwhtShuf32));
        const uint32_t tile_n = (n < 4096u) ? n : 4096u;
        for (uint32_t t_base = 0u; t_base < n; t_base += tile_n) {
            uint16_t* tile = data + t_base;
            for (uint32_t base = 0u; base < tile_n; base += 32u) {
                __m256i v0 = avx2_canon_mod65535_256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + base)), all_ones);
                __m256i v1 = avx2_canon_mod65535_256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + base + 16u)), all_ones);
                __m256i p0 = _mm256_shuffle_epi8(v0, shuf);
                __m256i p1 = _mm256_shuffle_epi8(v1, shuf);
                __m256i a = _mm256_unpacklo_epi64(p0, p1);
                __m256i b = _mm256_unpackhi_epi64(p0, p1);
                avx2_fwht_bfly_256(a, b, all_ones);
                p0 = _mm256_shuffle_epi8(a, shuf);
                p1 = _mm256_shuffle_epi8(b, shuf);
                a = _mm256_unpacklo_epi64(p0, p1);
                b = _mm256_unpackhi_epi64(p0, p1);
                avx2_fwht_bfly_256(a, b, all_ones);
                p0 = _mm256_shuffle_epi8(a, shuf);
                p1 = _mm256_shuffle_epi8(b, shuf);
                a = _mm256_unpacklo_epi64(p0, p1);
                b = _mm256_unpackhi_epi64(p0, p1);
                avx2_fwht_bfly_256(a, b, all_ones);
                p0 = _mm256_shuffle_epi8(a, shuf);
                p1 = _mm256_shuffle_epi8(b, shuf);
                v0 = _mm256_unpacklo_epi64(p0, p1);
                v1 = _mm256_unpackhi_epi64(p0, p1);
                __m256i t0 = _mm256_permute2x128_si256(v0, v1, 0x20);
                __m256i t1 = _mm256_permute2x128_si256(v0, v1, 0x31);
                avx2_fwht_bfly_256(t0, t1, all_ones);
                v0 = _mm256_permute2x128_si256(t0, t1, 0x20);
                v1 = _mm256_permute2x128_si256(t0, t1, 0x31);
                avx2_fwht_bfly_256(v0, v1, all_ones);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(tile + base), v0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(tile + base + 16u), v1);
            }
            if (tile_n > 32u) {
                fwht_stages_from_32(tile, tile_n, 32u, all_ones);
            }
        }
        if (n > tile_n) {
            fwht_stages_from_32(data, n, tile_n, all_ones);
        }
    }

    CHEETAH_NOINLINE static void fwht_mul_mod65535_u16(uint16_t* __restrict dst,
                                                       const uint16_t* __restrict ker,
                                                       uint32_t n) noexcept {
        const __m256i all_ones = _mm256_set1_epi16(-1);
        uint32_t i = 0u;
        for (; n - i >= 32u; i += 32u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ker + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 16u));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ker + i + 16u));
            const __m256i lo0 = _mm256_mullo_epi16(a0, b0);
            const __m256i hi0 = _mm256_mulhi_epu16(a0, b0);
            const __m256i lo1 = _mm256_mullo_epi16(a1, b1);
            const __m256i hi1 = _mm256_mulhi_epu16(a1, b1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                avx2_add_mod65535_256(lo0, hi0, all_ones));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 16u),
                                avx2_add_mod65535_256(lo1, hi1, all_ones));
        }
        for (; n - i >= 16u; i += 16u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ker + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                avx2_add_mod65535_256(_mm256_mullo_epi16(a0, b0),
                                                      _mm256_mulhi_epu16(a0, b0), all_ones));
        }
        for (; i < n; ++i) {
            const uint32_t p = static_cast<uint32_t>(dst[i]) * static_cast<uint32_t>(ker[i]);
            uint32_t r = (p & 65535u) + (p >> 16u);
            r = (r & 65535u) + (r >> 16u);
            if (r >= 65535u) r -= 65535u;
            dst[i] = static_cast<uint16_t>(r);
        }
    }

    static CHEETAH_FORCE_INLINE __m256i avx2_fwht8_i32(__m256i v,
                                                       __m256i neg_odd,
                                                       __m256i neg_hi2,
                                                       __m256i neg_hi4) noexcept {
        v = _mm256_add_epi32(_mm256_sign_epi32(v, neg_odd),
                             _mm256_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1)));
        v = _mm256_add_epi32(_mm256_sign_epi32(v, neg_hi2),
                             _mm256_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
        v = _mm256_add_epi32(_mm256_sign_epi32(v, neg_hi4),
                             _mm256_permute2x128_si256(v, v, 0x01));
        return v;
    }

    CHEETAH_NOINLINE static void eval_locator_logs_gf8(const uint8_t* __restrict erased_parent,
                                                       const int32_t* __restrict fwht_log_g32,
                                                       uint32_t n_par,
                                                       uint32_t n_dim,
                                                       uint8_t* __restrict out_logs) noexcept {
        if (n_par == 0u || n_par > 256u || (n_par & (n_par - 1u)) != 0u) return;
        if (n_par < 8u) {
            int32_t f[8];
            for (uint32_t i = 0u; i < n_par; ++i) f[i] = (erased_parent[i] != 0u) ? 1 : 0;
            for (uint32_t len = 1u; len < n_par; len <<= 1u) {
                for (uint32_t i = 0u; i < n_par; i += (len << 1u)) {
                    for (uint32_t j = 0u; j < len; ++j) {
                        const int32_t u = f[i + j], v = f[i + j + len];
                        f[i + j] = u + v;
                        f[i + j + len] = u - v;
                    }
                }
            }
            for (uint32_t i = 0u; i < n_par; ++i) f[i] *= fwht_log_g32[i];
            for (uint32_t len = 1u; len < n_par; len <<= 1u) {
                for (uint32_t i = 0u; i < n_par; i += (len << 1u)) {
                    for (uint32_t j = 0u; j < len; ++j) {
                        const int32_t u = f[i + j], v = f[i + j + len];
                        f[i + j] = u + v;
                        f[i + j + len] = u - v;
                    }
                }
            }
            for (uint32_t i = 0u; i < n_par; ++i) {
                uint32_t x = static_cast<uint32_t>(f[i] >> n_dim);
                x = (x & 255u) + (x >> 8u);
                x = (x & 255u) + (x >> 8u);
                if (x == 255u) x = 0u;
                out_logs[i] = static_cast<uint8_t>(x);
            }
            return;
        }
        alignas(32) int32_t f[256];
        const __m256i zero = _mm256_setzero_si256();
        const __m256i one = _mm256_set1_epi32(1);
        const __m256i neg_odd = _mm256_setr_epi32(1, -1, 1, -1, 1, -1, 1, -1);
        const __m256i neg_hi2 = _mm256_setr_epi32(1, 1, -1, -1, 1, 1, -1, -1);
        const __m256i neg_hi4 = _mm256_setr_epi32(1, 1, 1, 1, -1, -1, -1, -1);
        for (uint32_t i = 0u; i < n_par; i += 8u) {
            const __m128i e8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(erased_parent + i));
            const __m256i e32 = _mm256_cvtepu8_epi32(e8);
            const __m256i v = _mm256_and_si256(_mm256_cmpgt_epi32(e32, zero), one);
            _mm256_store_si256(reinterpret_cast<__m256i*>(f + i),
                               avx2_fwht8_i32(v, neg_odd, neg_hi2, neg_hi4));
        }
        for (uint32_t len = 8u; len < n_par; len <<= 1u) {
            const uint32_t step = len << 1u;
            for (uint32_t i = 0u; i < n_par; i += step) {
                for (uint32_t j = 0u; j < len; j += 8u) {
                    const __m256i u = _mm256_load_si256(reinterpret_cast<const __m256i*>(f + i + j));
                    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(f + i + j + len));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(f + i + j), _mm256_add_epi32(u, w));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(f + i + j + len), _mm256_sub_epi32(u, w));
                }
            }
        }
        for (uint32_t i = 0u; i < n_par; i += 8u) {
            const __m256i u = _mm256_load_si256(reinterpret_cast<const __m256i*>(f + i));
            const __m256i g = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fwht_log_g32 + i));
            _mm256_store_si256(reinterpret_cast<__m256i*>(f + i),
                               avx2_fwht8_i32(_mm256_mullo_epi32(u, g), neg_odd, neg_hi2, neg_hi4));
        }
        for (uint32_t len = 8u; len < n_par; len <<= 1u) {
            const uint32_t step = len << 1u;
            for (uint32_t i = 0u; i < n_par; i += step) {
                for (uint32_t j = 0u; j < len; j += 8u) {
                    const __m256i u = _mm256_load_si256(reinterpret_cast<const __m256i*>(f + i + j));
                    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(f + i + j + len));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(f + i + j), _mm256_add_epi32(u, w));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(f + i + j + len), _mm256_sub_epi32(u, w));
                }
            }
        }
        const __m128i vshift = _mm_cvtsi32_si128(static_cast<int>(n_dim));
        const __m256i v255 = _mm256_set1_epi32(255);
        for (uint32_t i = 0u; i < n_par; i += 8u) {
            __m256i v = _mm256_srl_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(f + i)), vshift);
            v = _mm256_add_epi32(_mm256_and_si256(v, v255), _mm256_srli_epi32(v, 8));
            v = _mm256_add_epi32(_mm256_and_si256(v, v255), _mm256_srli_epi32(v, 8));
            v = _mm256_andnot_si256(_mm256_cmpeq_epi32(v, v255), v);
            const __m128i lo = _mm256_castsi256_si128(v);
            const __m128i hi = _mm256_extracti128_si256(v, 1);
            const __m128i p16 = _mm_packus_epi32(lo, hi);
            const __m128i p8 = _mm_packus_epi16(p16, p16);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(out_logs + i), p8);
        }
    }

    // ========================================================================
    // 1-Pass Register-Resident GF(2^8) Radix-8 & Pointer-Fused Radix-4 (0 spills)
    // ========================================================================

    CHEETAH_NOINLINE static void avx2_gf8_r2_inv_oop(
        uint8_t* __restrict dx, uint8_t* __restrict dy,
        const uint8_t* __restrict sx, const uint8_t* __restrict sy,
        size_t nbytes, uint8_t w) noexcept {
        if (w == 0u) {
            size_t i = 0u;
            for (; i + 64u <= nbytes; i += 64u) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i));
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i + 32u));
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i + 32u));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i), a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i), _mm256_xor_si256(a0, b0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i + 32u), a1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i + 32u), _mm256_xor_si256(a1, b1));
            }
            for (; i + 32u <= nbytes; i += 32u) {
                const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i));
                const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i), a);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i), _mm256_xor_si256(a, b));
            }
            for (; i < nbytes; ++i) { dx[i] = sx[i]; dy[i] = static_cast<uint8_t>(sx[i] ^ sy[i]); }
            return;
        }
        const __m256i lo = avx2_broadcast_16B(kNibblePairTbl.entry[w].lo);
        const __m256i hi = avx2_broadcast_16B(kNibblePairTbl.entry[w].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        size_t i = 0u;
        for (; i + 64u <= nbytes; i += 64u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i + 32u));
            const __m256i ny0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i)));
            const __m256i ny1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i + 32u)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i), ny0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i + 32u), ny1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i),
                                _mm256_xor_si256(a0, avx2_gf_mul_vec(ny0, lo, hi, mask_0f)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i + 32u),
                                _mm256_xor_si256(a1, avx2_gf_mul_vec(ny1, lo, hi, mask_0f)));
        }
        for (; i + 32u <= nbytes; i += 32u) {
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i));
            const __m256i ny = _mm256_xor_si256(a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i), ny);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i),
                                _mm256_xor_si256(a, avx2_gf_mul_vec(ny, lo, hi, mask_0f)));
        }
        for (; i < nbytes; ++i) {
            const uint8_t ny = static_cast<uint8_t>(sx[i] ^ sy[i]);
            dy[i] = ny;
            dx[i] = static_cast<uint8_t>(sx[i] ^ kNibblePairTbl.entry[w].lo[ny & 0x0Fu] ^
                                         kNibblePairTbl.entry[w].hi[ny >> 4u]);
        }
    }

    CHEETAH_NOINLINE static void avx2_gf8_r2_fwd_oop(
        uint8_t* __restrict dx, uint8_t* __restrict dy,
        const uint8_t* __restrict sx, const uint8_t* __restrict sy,
        size_t nbytes, uint8_t w) noexcept {
        if (w == 0u) {
            size_t i = 0u;
            for (; i + 64u <= nbytes; i += 64u) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i));
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i + 32u));
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i + 32u));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i), a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i), _mm256_xor_si256(a0, b0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i + 32u), a1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i + 32u), _mm256_xor_si256(a1, b1));
            }
            for (; i + 32u <= nbytes; i += 32u) {
                const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i));
                const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i), a);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i), _mm256_xor_si256(a, b));
            }
            for (; i < nbytes; ++i) { dx[i] = sx[i]; dy[i] = static_cast<uint8_t>(sx[i] ^ sy[i]); }
            return;
        }
        const __m256i lo = avx2_broadcast_16B(kNibblePairTbl.entry[w].lo);
        const __m256i hi = avx2_broadcast_16B(kNibblePairTbl.entry[w].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        size_t i = 0u;
        for (; i + 64u <= nbytes; i += 64u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i + 32u));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i + 32u));
            const __m256i nx0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(b0, lo, hi, mask_0f));
            const __m256i nx1 = _mm256_xor_si256(a1, avx2_gf_mul_vec(b1, lo, hi, mask_0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i), nx0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i), _mm256_xor_si256(nx0, b0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i + 32u), nx1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i + 32u), _mm256_xor_si256(nx1, b1));
        }
        for (; i + 32u <= nbytes; i += 32u) {
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i));
            const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i));
            const __m256i nx = _mm256_xor_si256(a, avx2_gf_mul_vec(b, lo, hi, mask_0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i), nx);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i), _mm256_xor_si256(nx, b));
        }
        for (; i < nbytes; ++i) {
            const uint8_t b = sy[i];
            const uint8_t nx = static_cast<uint8_t>(sx[i] ^ kNibblePairTbl.entry[w].lo[b & 0x0Fu] ^
                                                    kNibblePairTbl.entry[w].hi[b >> 4u]);
            dx[i] = nx;
            dy[i] = static_cast<uint8_t>(nx ^ b);
        }
    }

    static void gf8_r8_fwd(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
        uint8_t* p[8];
        for (size_t i = 0u; i < 8u; ++i) p[i] = base + i * row_step;
        constexpr size_t kStrip = 512u;
        for (size_t off = 0u; off < bytes; off += kStrip) {
            const size_t chunk = (bytes - off < kStrip) ? (bytes - off) : kStrip;
            gf8_r4_fwd(p[0] + off, p[2] + off, p[4] + off, p[6] + off, chunk, tw7[0], tw7[1], tw7[2]);
            gf8_r4_fwd(p[1] + off, p[3] + off, p[5] + off, p[7] + off, chunk, tw7[0], tw7[1], tw7[2]);
            gf8_r2_fwd(p[0] + off, p[1] + off, chunk, tw7[3]);
            gf8_r2_fwd(p[2] + off, p[3] + off, chunk, tw7[4]);
            gf8_r2_fwd(p[4] + off, p[5] + off, chunk, tw7[5]);
            gf8_r2_fwd(p[6] + off, p[7] + off, chunk, tw7[6]);
        }
    }

    static void gf8_r8_inv(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
        uint8_t* p[8];
        for (size_t i = 0u; i < 8u; ++i) p[i] = base + i * row_step;
        constexpr size_t kStrip = 512u;
        for (size_t off = 0u; off < bytes; off += kStrip) {
            const size_t chunk = (bytes - off < kStrip) ? (bytes - off) : kStrip;
            gf8_r2_inv(p[0] + off, p[1] + off, chunk, tw7[3]);
            gf8_r2_inv(p[2] + off, p[3] + off, chunk, tw7[4]);
            gf8_r2_inv(p[4] + off, p[5] + off, chunk, tw7[5]);
            gf8_r2_inv(p[6] + off, p[7] + off, chunk, tw7[6]);
            gf8_r4_inv(p[0] + off, p[2] + off, p[4] + off, p[6] + off, chunk, tw7[0], tw7[1], tw7[2]);
            gf8_r4_inv(p[1] + off, p[3] + off, p[5] + off, p[7] + off, chunk, tw7[0], tw7[1], tw7[2]);
        }
    }

    static void gf8_r8_fwd_oop(uint8_t* dst_base, const uint8_t* src_base, size_t row_step,
                               const uint8_t* tw7, size_t bytes) noexcept {
        constexpr size_t kStrip = 256u;
        alignas(64) uint8_t buf[8u * kStrip];
        for (size_t off = 0u; off < bytes; off += kStrip) {
            const size_t chunk = (bytes - off < kStrip) ? (bytes - off) : kStrip;
            for (size_t r = 0u; r < 8u; ++r) {
                std::memcpy(buf + r * kStrip, src_base + r * row_step + off, chunk);
            }
            gf8_r4_fwd(buf + 0u * kStrip, buf + 2u * kStrip, buf + 4u * kStrip, buf + 6u * kStrip, chunk, tw7[0], tw7[1], tw7[2]);
            gf8_r4_fwd(buf + 1u * kStrip, buf + 3u * kStrip, buf + 5u * kStrip, buf + 7u * kStrip, chunk, tw7[0], tw7[1], tw7[2]);
            avx2_gf8_r2_fwd_oop(dst_base + 0u * row_step + off, dst_base + 1u * row_step + off, buf + 0u * kStrip, buf + 1u * kStrip, chunk, tw7[3]);
            avx2_gf8_r2_fwd_oop(dst_base + 2u * row_step + off, dst_base + 3u * row_step + off, buf + 2u * kStrip, buf + 3u * kStrip, chunk, tw7[4]);
            avx2_gf8_r2_fwd_oop(dst_base + 4u * row_step + off, dst_base + 5u * row_step + off, buf + 4u * kStrip, buf + 5u * kStrip, chunk, tw7[5]);
            avx2_gf8_r2_fwd_oop(dst_base + 6u * row_step + off, dst_base + 7u * row_step + off, buf + 6u * kStrip, buf + 7u * kStrip, chunk, tw7[6]);
        }
    }

    static void gf8_r8_inv_xor_acc(uint8_t* acc_base, const uint8_t* tmp_base, size_t row_step,
                                   const uint8_t* tw7, size_t bytes) noexcept {
        constexpr size_t kStrip = 256u;
        alignas(64) uint8_t buf[8u * kStrip];
        for (size_t off = 0u; off < bytes; off += kStrip) {
            const size_t chunk = (bytes - off < kStrip) ? (bytes - off) : kStrip;
            avx2_gf8_r2_inv_oop(buf + 0u * kStrip, buf + 1u * kStrip, tmp_base + 0u * row_step + off, tmp_base + 1u * row_step + off, chunk, tw7[3]);
            avx2_gf8_r2_inv_oop(buf + 2u * kStrip, buf + 3u * kStrip, tmp_base + 2u * row_step + off, tmp_base + 3u * row_step + off, chunk, tw7[4]);
            avx2_gf8_r2_inv_oop(buf + 4u * kStrip, buf + 5u * kStrip, tmp_base + 4u * row_step + off, tmp_base + 5u * row_step + off, chunk, tw7[5]);
            avx2_gf8_r2_inv_oop(buf + 6u * kStrip, buf + 7u * kStrip, tmp_base + 6u * row_step + off, tmp_base + 7u * row_step + off, chunk, tw7[6]);
            gf8_r4_inv_xor_acc_strided(acc_base + 0u * row_step + off, 2u * row_step,
                                       buf + 0u * kStrip, 2u * kStrip, tw7[0], tw7[1], tw7[2], chunk);
            gf8_r4_inv_xor_acc_strided(acc_base + 1u * row_step + off, 2u * row_step,
                                       buf + 1u * kStrip, 2u * kStrip, tw7[0], tw7[1], tw7[2], chunk);
        }
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void avx2_gf8_r4_inv_xor_acc_strided_t(
        uint8_t* __restrict acc_base, size_t acc_step,
        const uint8_t* __restrict tmp_base, size_t tmp_step,
        size_t bytes, uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        [[maybe_unused]] const __m256i lo02 = Z02 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw02].lo);
        [[maybe_unused]] const __m256i hi02 = Z02 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw02].hi);
        [[maybe_unused]] const __m256i lo01 = Z01 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw01].lo);
        [[maybe_unused]] const __m256i hi01 = Z01 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw01].hi);
        const __m256i lo23 = avx2_broadcast_16B(kNibblePairTbl.entry[tw23].lo);
        const __m256i hi23 = avx2_broadcast_16B(kNibblePairTbl.entry[tw23].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const uint8_t* s0 = tmp_base;
        const uint8_t* s1 = tmp_base + tmp_step;
        const uint8_t* s2 = tmp_base + 2u * tmp_step;
        const uint8_t* s3 = tmp_base + 3u * tmp_step;
        uint8_t* d0 = acc_base;
        uint8_t* d1 = acc_base + acc_step;
        uint8_t* d2 = acc_base + 2u * acc_step;
        uint8_t* d3 = acc_base + 3u * acc_step;
        size_t i = 0u;
        for (; i + 32u <= bytes; i += 32u) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i));
            __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + i));
            __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + i));
            a1 = _mm256_xor_si256(a1, a0);
            if constexpr (!Z01) a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a1, lo01, hi01, mask_0f));
            a3 = _mm256_xor_si256(a3, a2);
            a2 = _mm256_xor_si256(a2, avx2_gf_mul_vec(a3, lo23, hi23, mask_0f));
            a2 = _mm256_xor_si256(a2, a0);
            a3 = _mm256_xor_si256(a3, a1);
            if constexpr (!Z02) {
                a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a2, lo02, hi02, mask_0f));
                a1 = _mm256_xor_si256(a1, avx2_gf_mul_vec(a3, lo02, hi02, mask_0f));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i)), a0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i)), a1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i)), a2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + i)), a3));
        }
        if (i < bytes) {
            const NibblePair& e02 = kNibblePairTbl.entry[tw02];
            const NibblePair& e01 = kNibblePairTbl.entry[tw01];
            const NibblePair& e23 = kNibblePairTbl.entry[tw23];
            for (; i < bytes; ++i) {
                uint8_t a0 = s0[i], a1 = s1[i], a2 = s2[i], a3 = s3[i];
                a1 ^= a0;
                if constexpr (!Z01) a0 = static_cast<uint8_t>(a0 ^ e01.lo[a1 & 0x0Fu] ^ e01.hi[a1 >> 4u]);
                a3 ^= a2;
                a2 = static_cast<uint8_t>(a2 ^ e23.lo[a3 & 0x0Fu] ^ e23.hi[a3 >> 4u]);
                a2 ^= a0; a3 ^= a1;
                if constexpr (!Z02) {
                    a0 = static_cast<uint8_t>(a0 ^ e02.lo[a2 & 0x0Fu] ^ e02.hi[a2 >> 4u]);
                    a1 = static_cast<uint8_t>(a1 ^ e02.lo[a3 & 0x0Fu] ^ e02.hi[a3 >> 4u]);
                }
                d0[i] ^= a0; d1[i] ^= a1; d2[i] ^= a2; d3[i] ^= a3;
            }
        }
    }

    static void gf8_r4_inv_xor_acc_strided(uint8_t* __restrict acc_base, size_t acc_step,
                                           const uint8_t* __restrict tmp_base, size_t tmp_step,
                                           uint8_t tw02, uint8_t tw01, uint8_t tw23,
                                           size_t bytes) noexcept {
        if (tw02 == 0u) {
            if (tw01 == 0u) avx2_gf8_r4_inv_xor_acc_strided_t<true, true>(acc_base, acc_step, tmp_base, tmp_step, bytes, 0u, 0u, tw23);
            else avx2_gf8_r4_inv_xor_acc_strided_t<true, false>(acc_base, acc_step, tmp_base, tmp_step, bytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) avx2_gf8_r4_inv_xor_acc_strided_t<false, true>(acc_base, acc_step, tmp_base, tmp_step, bytes, tw02, 0u, tw23);
            else avx2_gf8_r4_inv_xor_acc_strided_t<false, false>(acc_base, acc_step, tmp_base, tmp_step, bytes, tw02, tw01, tw23);
        }
    }

    static void gf8_r4_inv_xor_acc(uint8_t* __restrict acc_base, const uint8_t* __restrict tmp_base,
                                   size_t row_step, uint8_t tw02, uint8_t tw01, uint8_t tw23,
                                   size_t bytes) noexcept {
        gf8_r4_inv_xor_acc_strided(acc_base, row_step, tmp_base, row_step, tw02, tw01, tw23, bytes);
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void avx2_gf8_r4_inv_from_ptrs_t(
        uint8_t* __restrict dst_base, size_t dst_row_step,
        const uint8_t* const s[4], size_t src_off, size_t bytes,
        uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        [[maybe_unused]] const __m256i lo02 = Z02 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw02].lo);
        [[maybe_unused]] const __m256i hi02 = Z02 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw02].hi);
        [[maybe_unused]] const __m256i lo01 = Z01 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw01].lo);
        [[maybe_unused]] const __m256i hi01 = Z01 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw01].hi);
        const __m256i lo23 = avx2_broadcast_16B(kNibblePairTbl.entry[tw23].lo);
        const __m256i hi23 = avx2_broadcast_16B(kNibblePairTbl.entry[tw23].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const uint8_t* s0 = s[0] ? (s[0] + src_off) : nullptr;
        const uint8_t* s1 = s[1] ? (s[1] + src_off) : nullptr;
        const uint8_t* s2 = s[2] ? (s[2] + src_off) : nullptr;
        const uint8_t* s3 = s[3] ? (s[3] + src_off) : nullptr;
        uint8_t* p0 = dst_base;
        uint8_t* p1 = dst_base + dst_row_step;
        uint8_t* p2 = dst_base + 2u * dst_row_step;
        uint8_t* p3 = dst_base + 3u * dst_row_step;
        size_t i = 0u;
        if (s0 && s1 && s2 && s3) {
            for (; i + 32u <= bytes; i += 32u) {
                __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i));
                __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i));
                __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + i));
                __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + i));
                a1 = _mm256_xor_si256(a1, a0);
                if constexpr (!Z01) a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a1, lo01, hi01, mask_0f));
                a3 = _mm256_xor_si256(a3, a2);
                a2 = _mm256_xor_si256(a2, avx2_gf_mul_vec(a3, lo23, hi23, mask_0f));
                a2 = _mm256_xor_si256(a2, a0);
                a3 = _mm256_xor_si256(a3, a1);
                if constexpr (!Z02) {
                    a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a2, lo02, hi02, mask_0f));
                    a1 = _mm256_xor_si256(a1, avx2_gf_mul_vec(a3, lo02, hi02, mask_0f));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + i), a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + i), a1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + i), a2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + i), a3);
            }
        } else {
            const __m256i z = _mm256_setzero_si256();
            for (; i + 32u <= bytes; i += 32u) {
                __m256i a0 = s0 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i)) : z;
                __m256i a1 = s1 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i)) : z;
                __m256i a2 = s2 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + i)) : z;
                __m256i a3 = s3 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + i)) : z;
                a1 = _mm256_xor_si256(a1, a0);
                if constexpr (!Z01) a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a1, lo01, hi01, mask_0f));
                a3 = _mm256_xor_si256(a3, a2);
                a2 = _mm256_xor_si256(a2, avx2_gf_mul_vec(a3, lo23, hi23, mask_0f));
                a2 = _mm256_xor_si256(a2, a0);
                a3 = _mm256_xor_si256(a3, a1);
                if constexpr (!Z02) {
                    a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a2, lo02, hi02, mask_0f));
                    a1 = _mm256_xor_si256(a1, avx2_gf_mul_vec(a3, lo02, hi02, mask_0f));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + i), a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + i), a1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + i), a2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + i), a3);
            }
        }
        if (i < bytes) {
            const NibblePair& e02 = kNibblePairTbl.entry[tw02];
            const NibblePair& e01 = kNibblePairTbl.entry[tw01];
            const NibblePair& e23 = kNibblePairTbl.entry[tw23];
            for (; i < bytes; ++i) {
                uint8_t a0 = s0 ? s0[i] : 0u;
                uint8_t a1 = s1 ? s1[i] : 0u;
                uint8_t a2 = s2 ? s2[i] : 0u;
                uint8_t a3 = s3 ? s3[i] : 0u;
                a1 ^= a0;
                if constexpr (!Z01) a0 = static_cast<uint8_t>(a0 ^ e01.lo[a1 & 0x0Fu] ^ e01.hi[a1 >> 4u]);
                a3 ^= a2;
                a2 = static_cast<uint8_t>(a2 ^ e23.lo[a3 & 0x0Fu] ^ e23.hi[a3 >> 4u]);
                a2 ^= a0; a3 ^= a1;
                if constexpr (!Z02) {
                    a0 = static_cast<uint8_t>(a0 ^ e02.lo[a2 & 0x0Fu] ^ e02.hi[a2 >> 4u]);
                    a1 = static_cast<uint8_t>(a1 ^ e02.lo[a3 & 0x0Fu] ^ e02.hi[a3 >> 4u]);
                }
                p0[i] = a0; p1[i] = a1; p2[i] = a2; p3[i] = a3;
            }
        }
    }

    static void gf8_r4_inv_from_ptrs(uint8_t* __restrict dst_base, size_t dst_row_step,
                                     const uint8_t* const s[4], size_t src_off, size_t bytes,
                                     uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        if (tw02 == 0u) {
            if (tw01 == 0u) avx2_gf8_r4_inv_from_ptrs_t<true, true>(dst_base, dst_row_step, s, src_off, bytes, 0u, 0u, tw23);
            else avx2_gf8_r4_inv_from_ptrs_t<true, false>(dst_base, dst_row_step, s, src_off, bytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) avx2_gf8_r4_inv_from_ptrs_t<false, true>(dst_base, dst_row_step, s, src_off, bytes, tw02, 0u, tw23);
            else avx2_gf8_r4_inv_from_ptrs_t<false, false>(dst_base, dst_row_step, s, src_off, bytes, tw02, tw01, tw23);
        }
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void avx2_gf8_r4_fwd_to_ptrs_t(
        uint8_t* const d[4], size_t dst_off,
        const uint8_t* __restrict src_base, size_t src_row_step, size_t bytes,
        uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        [[maybe_unused]] const __m256i lo02 = Z02 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw02].lo);
        [[maybe_unused]] const __m256i hi02 = Z02 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw02].hi);
        [[maybe_unused]] const __m256i lo01 = Z01 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw01].lo);
        [[maybe_unused]] const __m256i hi01 = Z01 ? _mm256_setzero_si256() : avx2_broadcast_16B(kNibblePairTbl.entry[tw01].hi);
        const __m256i lo23 = avx2_broadcast_16B(kNibblePairTbl.entry[tw23].lo);
        const __m256i hi23 = avx2_broadcast_16B(kNibblePairTbl.entry[tw23].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const uint8_t* p0 = src_base;
        const uint8_t* p1 = src_base + src_row_step;
        const uint8_t* p2 = src_base + 2u * src_row_step;
        const uint8_t* p3 = src_base + 3u * src_row_step;
        uint8_t* d0 = d[0] ? (d[0] + dst_off) : nullptr;
        uint8_t* d1 = d[1] ? (d[1] + dst_off) : nullptr;
        uint8_t* d2 = d[2] ? (d[2] + dst_off) : nullptr;
        uint8_t* d3 = d[3] ? (d[3] + dst_off) : nullptr;
        size_t i = 0u;
        if (d0 && d1 && d2 && d3) {
            for (; i + 32u <= bytes; i += 32u) {
                __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + i));
                __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + i));
                __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + i));
                __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + i));
                if constexpr (!Z02) {
                    a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a2, lo02, hi02, mask_0f));
                    a1 = _mm256_xor_si256(a1, avx2_gf_mul_vec(a3, lo02, hi02, mask_0f));
                }
                a2 = _mm256_xor_si256(a2, a0);
                a3 = _mm256_xor_si256(a3, a1);
                if constexpr (!Z01) a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a1, lo01, hi01, mask_0f));
                a1 = _mm256_xor_si256(a1, a0);
                a2 = _mm256_xor_si256(a2, avx2_gf_mul_vec(a3, lo23, hi23, mask_0f));
                a3 = _mm256_xor_si256(a3, a2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), a1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i), a2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i), a3);
            }
        } else {
            for (; i + 32u <= bytes; i += 32u) {
                __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + i));
                __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + i));
                __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + i));
                __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + i));
                if constexpr (!Z02) {
                    a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a2, lo02, hi02, mask_0f));
                    a1 = _mm256_xor_si256(a1, avx2_gf_mul_vec(a3, lo02, hi02, mask_0f));
                }
                a2 = _mm256_xor_si256(a2, a0);
                a3 = _mm256_xor_si256(a3, a1);
                if constexpr (!Z01) a0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(a1, lo01, hi01, mask_0f));
                a1 = _mm256_xor_si256(a1, a0);
                a2 = _mm256_xor_si256(a2, avx2_gf_mul_vec(a3, lo23, hi23, mask_0f));
                a3 = _mm256_xor_si256(a3, a2);
                if (d0) _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), a0);
                if (d1) _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), a1);
                if (d2) _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i), a2);
                if (d3) _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i), a3);
            }
        }
        if (i < bytes) {
            const NibblePair& e02 = kNibblePairTbl.entry[tw02];
            const NibblePair& e01 = kNibblePairTbl.entry[tw01];
            const NibblePair& e23 = kNibblePairTbl.entry[tw23];
            for (; i < bytes; ++i) {
                uint8_t a0 = p0[i], a1 = p1[i], a2 = p2[i], a3 = p3[i];
                if constexpr (!Z02) {
                    a0 = static_cast<uint8_t>(a0 ^ e02.lo[a2 & 0x0Fu] ^ e02.hi[a2 >> 4u]);
                    a1 = static_cast<uint8_t>(a1 ^ e02.lo[a3 & 0x0Fu] ^ e02.hi[a3 >> 4u]);
                }
                a2 ^= a0; a3 ^= a1;
                if constexpr (!Z01) a0 = static_cast<uint8_t>(a0 ^ e01.lo[a1 & 0x0Fu] ^ e01.hi[a1 >> 4u]);
                a1 ^= a0;
                a2 = static_cast<uint8_t>(a2 ^ e23.lo[a3 & 0x0Fu] ^ e23.hi[a3 >> 4u]);
                a3 ^= a2;
                if (d0) d0[i] = a0;
                if (d1) d1[i] = a1;
                if (d2) d2[i] = a2;
                if (d3) d3[i] = a3;
            }
        }
    }

    static void gf8_r4_fwd_to_ptrs(uint8_t* const d[4], size_t dst_off,
                                   const uint8_t* __restrict src_base, size_t src_row_step,
                                   size_t bytes, uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        if (tw02 == 0u) {
            if (tw01 == 0u) avx2_gf8_r4_fwd_to_ptrs_t<true, true>(d, dst_off, src_base, src_row_step, bytes, 0u, 0u, tw23);
            else avx2_gf8_r4_fwd_to_ptrs_t<true, false>(d, dst_off, src_base, src_row_step, bytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) avx2_gf8_r4_fwd_to_ptrs_t<false, true>(d, dst_off, src_base, src_row_step, bytes, tw02, 0u, tw23);
            else avx2_gf8_r4_fwd_to_ptrs_t<false, false>(d, dst_off, src_base, src_row_step, bytes, tw02, tw01, tw23);
        }
    }

    // ========================================================================
    // 1-Pass Zero-Spill GF(2^32) / GF(2^16) Tower Butterflies & Scale Kernels
    // ========================================================================

    static CHEETAH_FORCE_INLINE void avx2_gf16_mul_256_onthefly(
        __m256i a0, __m256i a1, const NibblePair* tbl,
        const cheetah_core::TowerTwiddle& m, __m256i mask_0f,
        __m256i& out0, __m256i& out1) noexcept {
        const __m256i lo_a = _mm256_and_si256(a0, mask_0f);
        const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(a0, 4), mask_0f);
        const __m256i p0 = _mm256_xor_si256(
            _mm256_shuffle_epi8(avx2_broadcast_16B(tbl[m.k0].lo), lo_a),
            _mm256_shuffle_epi8(avx2_broadcast_16B(tbl[m.k0].hi), hi_a));
        const __m256i lo_b = _mm256_and_si256(a1, mask_0f);
        const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(a1, 4), mask_0f);
        const __m256i p1 = _mm256_xor_si256(
            _mm256_shuffle_epi8(avx2_broadcast_16B(tbl[m.k1].lo), lo_b),
            _mm256_shuffle_epi8(avx2_broadcast_16B(tbl[m.k1].hi), hi_b));
        out0 = _mm256_xor_si256(p0, p1);
        const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
        const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
        const __m256i p2 = _mm256_xor_si256(
            _mm256_shuffle_epi8(avx2_broadcast_16B(tbl[m.k2].lo), lo_s),
            _mm256_shuffle_epi8(avx2_broadcast_16B(tbl[m.k2].hi), hi_s));
        out1 = _mm256_xor_si256(p0, p2);
    }

    static CHEETAH_FORCE_INLINE void avx2_tw32_mul_256(
        __m256i a0, __m256i a1, __m256i a2, __m256i a3,
        const NibblePair* tbl, const cheetah_core::Tower32Twiddle& tw, __m256i mask_0f,
        __m256i& c0, __m256i& c1, __m256i& c2, __m256i& c3) noexcept {
        tbl = avx2_pin_ptr(tbl);
        if (tw.kind == cheetah_core::Twiddle32Kind::ImaginaryV) {
            const __m256i s0 = _mm256_xor_si256(a0, a2);
            const __m256i s1 = _mm256_xor_si256(a1, a3);
            avx2_gf16_mul_256_onthefly(a2, a3, tbl, tw.m1, mask_0f, c0, c1);
            avx2_gf16_mul_256_onthefly(s0, s1, tbl, tw.m2, mask_0f, c2, c3);
            return;
        }
        __m256i p0_lo, p0_hi;
        avx2_gf16_mul_256_onthefly(a0, a1, tbl, tw.m0, mask_0f, p0_lo, p0_hi);
        a0 = _mm256_xor_si256(a0, a2);
        a1 = _mm256_xor_si256(a1, a3);
        __m256i p1_lo, p1_hi;
        avx2_gf16_mul_256_onthefly(a2, a3, tbl, tw.m1, mask_0f, p1_lo, p1_hi);
        c0 = _mm256_xor_si256(p0_lo, p1_lo);
        c1 = _mm256_xor_si256(p0_hi, p1_hi);
        if (tw.kind == cheetah_core::Twiddle32Kind::DiagonalV) {
            c2 = p0_lo;
            c3 = p0_hi;
            return;
        }
        __m256i p2_lo, p2_hi;
        avx2_gf16_mul_256_onthefly(a0, a1, tbl, tw.m2, mask_0f, p2_lo, p2_hi);
        c2 = _mm256_xor_si256(p0_lo, p2_lo);
        c3 = _mm256_xor_si256(p0_hi, p2_hi);
    }

    CHEETAH_NOINLINE static void tower32_scale(uint8_t* dst, const uint8_t* src,
                                               const cheetah_core::Tower32Twiddle& tw,
                                               size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) { std::memset(dst, 0, bytes); return; }
        if (tw.kind == Twiddle32Kind::One) { if (dst != src) std::memcpy(dst, src, bytes); return; }
        if (tw.kind == Twiddle32Kind::GF256) { scale_buf(dst, src, bytes, tw.m0.k0); return; }
        if (tw.kind == Twiddle32Kind::GF65536) {
            tower_scale_planar_general(dst, src, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            const auto* sp = reinterpret_cast<const __m256i*>(src + off);
            auto* dp = reinterpret_cast<__m256i*>(dst + off);
            __m256i c0, c1, c2, c3;
            avx2_tw32_mul_256(_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1),
                              _mm256_loadu_si256(sp + 2), _mm256_loadu_si256(sp + 3),
                              tbl, tw, mask_0f, c0, c1, c2, c3);
            _mm256_storeu_si256(dp, c0);
            _mm256_storeu_si256(dp + 1, c1);
            _mm256_storeu_si256(dp + 2, c2);
            _mm256_storeu_si256(dp + 3, c3);
        }
    }

    CHEETAH_NOINLINE static void tower32_scale_xor(uint8_t* __restrict dst,
                                                   const uint8_t* __restrict src,
                                                   const cheetah_core::Tower32Twiddle& tw,
                                                   size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) return;
        if (tw.kind == Twiddle32Kind::One) { xor_buf(dst, src, bytes); return; }
        if (tw.kind == Twiddle32Kind::GF256) { scale_xor_buf(dst, src, bytes, tw.m0.k0); return; }
        if (tw.kind == Twiddle32Kind::GF65536) {
            tower_scale_xor_planar_general(dst, src, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            const auto* sp = reinterpret_cast<const __m256i*>(src + off);
            auto* dp = reinterpret_cast<__m256i*>(dst + off);
            __m256i c0, c1, c2, c3;
            avx2_tw32_mul_256(_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1),
                              _mm256_loadu_si256(sp + 2), _mm256_loadu_si256(sp + 3),
                              tbl, tw, mask_0f, c0, c1, c2, c3);
            _mm256_storeu_si256(dp, _mm256_xor_si256(_mm256_loadu_si256(dp), c0));
            _mm256_storeu_si256(dp + 1, _mm256_xor_si256(_mm256_loadu_si256(dp + 1), c1));
            _mm256_storeu_si256(dp + 2, _mm256_xor_si256(_mm256_loadu_si256(dp + 2), c2));
            _mm256_storeu_si256(dp + 3, _mm256_xor_si256(_mm256_loadu_si256(dp + 3), c3));
        }
    }

    CHEETAH_NOINLINE static void tower32_r2_fwd(uint8_t* __restrict x, uint8_t* __restrict y,
                                                const cheetah_core::Tower32Twiddle& tw,
                                                size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) { xor_buf(y, x, bytes); return; }
        if (tw.kind == Twiddle32Kind::One) { gf8_r2_fwd(x, y, bytes, 1u); return; }
        if (tw.kind == Twiddle32Kind::GF256) { gf8_r2_fwd(x, y, bytes, tw.m0.k0); return; }
        if (tw.kind == Twiddle32Kind::GF65536) {
            tower_r2_fwd_planar_general(x, y, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            auto* xp = reinterpret_cast<__m256i*>(x + off);
            auto* yp = reinterpret_cast<__m256i*>(y + off);
            __m256i c0, c1, c2, c3;
            avx2_tw32_mul_256(_mm256_loadu_si256(yp), _mm256_loadu_si256(yp + 1),
                              _mm256_loadu_si256(yp + 2), _mm256_loadu_si256(yp + 3),
                              tbl, tw, mask_0f, c0, c1, c2, c3);
            const __m256i nx0 = _mm256_xor_si256(_mm256_loadu_si256(xp), c0);
            _mm256_storeu_si256(xp, nx0);
            _mm256_storeu_si256(yp, _mm256_xor_si256(nx0, _mm256_loadu_si256(yp)));
            const __m256i nx1 = _mm256_xor_si256(_mm256_loadu_si256(xp + 1), c1);
            _mm256_storeu_si256(xp + 1, nx1);
            _mm256_storeu_si256(yp + 1, _mm256_xor_si256(nx1, _mm256_loadu_si256(yp + 1)));
            const __m256i nx2 = _mm256_xor_si256(_mm256_loadu_si256(xp + 2), c2);
            _mm256_storeu_si256(xp + 2, nx2);
            _mm256_storeu_si256(yp + 2, _mm256_xor_si256(nx2, _mm256_loadu_si256(yp + 2)));
            const __m256i nx3 = _mm256_xor_si256(_mm256_loadu_si256(xp + 3), c3);
            _mm256_storeu_si256(xp + 3, nx3);
            _mm256_storeu_si256(yp + 3, _mm256_xor_si256(nx3, _mm256_loadu_si256(yp + 3)));
        }
    }

    CHEETAH_NOINLINE static void tower32_r2_inv(uint8_t* __restrict x, uint8_t* __restrict y,
                                                const cheetah_core::Tower32Twiddle& tw,
                                                size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) { xor_buf(y, x, bytes); return; }
        if (tw.kind == Twiddle32Kind::One) { gf8_r2_inv(x, y, bytes, 1u); return; }
        if (tw.kind == Twiddle32Kind::GF256) { gf8_r2_inv(x, y, bytes, tw.m0.k0); return; }
        if (tw.kind == Twiddle32Kind::GF65536) {
            tower_r2_inv_planar_general(x, y, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            auto* xp = reinterpret_cast<__m256i*>(x + off);
            auto* yp = reinterpret_cast<__m256i*>(y + off);
            const __m256i ny0 = _mm256_xor_si256(_mm256_loadu_si256(xp), _mm256_loadu_si256(yp));
            const __m256i ny1 = _mm256_xor_si256(_mm256_loadu_si256(xp + 1), _mm256_loadu_si256(yp + 1));
            const __m256i ny2 = _mm256_xor_si256(_mm256_loadu_si256(xp + 2), _mm256_loadu_si256(yp + 2));
            const __m256i ny3 = _mm256_xor_si256(_mm256_loadu_si256(xp + 3), _mm256_loadu_si256(yp + 3));
            _mm256_storeu_si256(yp, ny0);
            _mm256_storeu_si256(yp + 1, ny1);
            _mm256_storeu_si256(yp + 2, ny2);
            _mm256_storeu_si256(yp + 3, ny3);
            __m256i c0, c1, c2, c3;
            avx2_tw32_mul_256(ny0, ny1, ny2, ny3, tbl, tw, mask_0f, c0, c1, c2, c3);
            _mm256_storeu_si256(xp, _mm256_xor_si256(_mm256_loadu_si256(xp), c0));
            _mm256_storeu_si256(xp + 1, _mm256_xor_si256(_mm256_loadu_si256(xp + 1), c1));
            _mm256_storeu_si256(xp + 2, _mm256_xor_si256(_mm256_loadu_si256(xp + 2), c2));
            _mm256_storeu_si256(xp + 3, _mm256_xor_si256(_mm256_loadu_si256(xp + 3), c3));
        }
    }

    CHEETAH_NOINLINE static void tower32_st0_inv_pair(uint8_t* __restrict dx, uint8_t* __restrict dy,
                                                      const uint8_t* __restrict sx, const uint8_t* __restrict sy,
                                                      const cheetah_core::Tower32Twiddle& tw,
                                                      size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) {
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off + 32u));
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off));
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off + 32u));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off), a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off), _mm256_xor_si256(a0, b0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off + 32u), a1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off + 32u), _mm256_xor_si256(a1, b1));
            }
            return;
        }
        if (tw.kind == Twiddle32Kind::One) {
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off + 32u));
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off));
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off + 32u));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off), b0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off), _mm256_xor_si256(a0, b0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off + 32u), b1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off + 32u), _mm256_xor_si256(a1, b1));
            }
            return;
        }
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        if (tw.kind == Twiddle32Kind::GF256) {
            const __m256i lo = avx2_broadcast_16B(kNibblePairTbl.entry[tw.m0.k0].lo);
            const __m256i hi = avx2_broadcast_16B(kNibblePairTbl.entry[tw.m0.k0].hi);
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off + 32u));
                const __m256i ny0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off)));
                const __m256i ny1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off + 32u)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off), ny0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off), _mm256_xor_si256(a0, avx2_gf_mul_vec(ny0, lo, hi, mask_0f)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off + 32u), ny1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off + 32u), _mm256_xor_si256(a1, avx2_gf_mul_vec(ny1, lo, hi, mask_0f)));
            }
            return;
        }
        if (tw.kind == Twiddle32Kind::GF65536) {
            const __m256i lo0 = avx2_broadcast_16B(kNibblePairTbl.entry[tw.m0.k0].lo);
            const __m256i hi0 = avx2_broadcast_16B(kNibblePairTbl.entry[tw.m0.k0].hi);
            const __m256i lo1 = avx2_broadcast_16B(kNibblePairTbl.entry[tw.m0.k1].lo);
            const __m256i hi1 = avx2_broadcast_16B(kNibblePairTbl.entry[tw.m0.k1].hi);
            const __m256i lo2 = avx2_broadcast_16B(kNibblePairTbl.entry[tw.m0.k2].lo);
            const __m256i hi2 = avx2_broadcast_16B(kNibblePairTbl.entry[tw.m0.k2].hi);
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                const __m256i ny0 = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off), ny0);
                const __m256i lo_a = _mm256_and_si256(ny0, mask_0f);
                const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(ny0, 4), mask_0f);
                const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a), _mm256_shuffle_epi8(hi0, hi_a));
                const __m256i ny1 = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off + 32u)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off + 32u)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off + 32u), ny1);
                const __m256i lo_b = _mm256_and_si256(ny1, mask_0f);
                const __m256i p1_lo = _mm256_shuffle_epi8(lo1, lo_b);
                const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
                const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(ny1, 4), mask_0f);
                const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(hi1, hi_b));
                const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off),
                                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off)),
                                                     _mm256_xor_si256(p0, p1)));
                const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s), _mm256_shuffle_epi8(hi2, hi_s));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off + 32u),
                                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off + 32u)),
                                                     _mm256_xor_si256(p0, p2)));
            }
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            const auto* sxp = reinterpret_cast<const __m256i*>(sx + off);
            const auto* syp = reinterpret_cast<const __m256i*>(sy + off);
            auto* dxp = reinterpret_cast<__m256i*>(dx + off);
            auto* dyp = reinterpret_cast<__m256i*>(dy + off);
            const __m256i ny0 = _mm256_xor_si256(_mm256_loadu_si256(sxp), _mm256_loadu_si256(syp));
            const __m256i ny1 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 1), _mm256_loadu_si256(syp + 1));
            const __m256i ny2 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 2), _mm256_loadu_si256(syp + 2));
            const __m256i ny3 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 3), _mm256_loadu_si256(syp + 3));
            _mm256_storeu_si256(dyp, ny0);
            _mm256_storeu_si256(dyp + 1, ny1);
            _mm256_storeu_si256(dyp + 2, ny2);
            _mm256_storeu_si256(dyp + 3, ny3);
            __m256i c0, c1, c2, c3;
            avx2_tw32_mul_256(ny0, ny1, ny2, ny3, tbl, tw, mask_0f, c0, c1, c2, c3);
            _mm256_storeu_si256(dxp, _mm256_xor_si256(_mm256_loadu_si256(sxp), c0));
            _mm256_storeu_si256(dxp + 1, _mm256_xor_si256(_mm256_loadu_si256(sxp + 1), c1));
            _mm256_storeu_si256(dxp + 2, _mm256_xor_si256(_mm256_loadu_si256(sxp + 2), c2));
            _mm256_storeu_si256(dxp + 3, _mm256_xor_si256(_mm256_loadu_si256(sxp + 3), c3));
        }
    }

    CHEETAH_NOINLINE static void tower32_st0_fwd_pair(uint8_t* __restrict dx, uint8_t* __restrict dy,
                                                      const uint8_t* __restrict sx, const uint8_t* __restrict sy,
                                                      const cheetah_core::Tower32Twiddle& tw,
                                                      size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) {
            if (!dy) { std::memcpy(dx, sx, bytes); return; }
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off + 32u));
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off));
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off + 32u));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off), a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off), _mm256_xor_si256(a0, b0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off + 32u), a1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off + 32u), _mm256_xor_si256(a1, b1));
            }
            return;
        }
        if (tw.kind == Twiddle32Kind::One) {
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off + 32u));
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off));
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off + 32u));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off), _mm256_xor_si256(a0, b0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off + 32u), _mm256_xor_si256(a1, b1));
                if (dy) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off), a0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off + 32u), a1);
                }
            }
            return;
        }
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        if (tw.kind == Twiddle32Kind::GF256) {
            const __m256i lo = avx2_broadcast_16B(kNibblePairTbl.entry[tw.m0.k0].lo);
            const __m256i hi = avx2_broadcast_16B(kNibblePairTbl.entry[tw.m0.k0].hi);
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off + 32u));
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off));
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off + 32u));
                const __m256i nx0 = _mm256_xor_si256(a0, avx2_gf_mul_vec(b0, lo, hi, mask_0f));
                const __m256i nx1 = _mm256_xor_si256(a1, avx2_gf_mul_vec(b1, lo, hi, mask_0f));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off), nx0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off + 32u), nx1);
                if (dy) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off), _mm256_xor_si256(nx0, b0));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off + 32u), _mm256_xor_si256(nx1, b1));
                }
            }
            return;
        }
        if (tw.kind == Twiddle32Kind::GF65536) {
            const __m256i lo0 = avx2_broadcast_16B(kNibblePairTbl.entry[tw.m0.k0].lo);
            const __m256i hi0 = avx2_broadcast_16B(kNibblePairTbl.entry[tw.m0.k0].hi);
            const __m256i lo1 = avx2_broadcast_16B(kNibblePairTbl.entry[tw.m0.k1].lo);
            const __m256i hi1 = avx2_broadcast_16B(kNibblePairTbl.entry[tw.m0.k1].hi);
            const __m256i lo2 = avx2_broadcast_16B(kNibblePairTbl.entry[tw.m0.k2].lo);
            const __m256i hi2 = avx2_broadcast_16B(kNibblePairTbl.entry[tw.m0.k2].hi);
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off));
                const __m256i lo_a = _mm256_and_si256(y0, mask_0f);
                const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(y0, 4), mask_0f);
                const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a), _mm256_shuffle_epi8(hi0, hi_a));
                const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off + 32u));
                const __m256i lo_b = _mm256_and_si256(y1, mask_0f);
                const __m256i p1_lo = _mm256_shuffle_epi8(lo1, lo_b);
                const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
                const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(y1, 4), mask_0f);
                const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(hi1, hi_b));
                const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
                const __m256i nx0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off)), _mm256_xor_si256(p0, p1));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off), nx0);
                if (dy) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off), _mm256_xor_si256(nx0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off))));
                const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s), _mm256_shuffle_epi8(hi2, hi_s));
                const __m256i nx1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off + 32u)), _mm256_xor_si256(p0, p2));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off + 32u), nx1);
                if (dy) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off + 32u), _mm256_xor_si256(nx1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off + 32u))));
            }
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            const auto* sxp = reinterpret_cast<const __m256i*>(sx + off);
            const auto* syp = reinterpret_cast<const __m256i*>(sy + off);
            auto* dxp = reinterpret_cast<__m256i*>(dx + off);
            __m256i c0, c1, c2, c3;
            avx2_tw32_mul_256(_mm256_loadu_si256(syp), _mm256_loadu_si256(syp + 1),
                              _mm256_loadu_si256(syp + 2), _mm256_loadu_si256(syp + 3),
                              tbl, tw, mask_0f, c0, c1, c2, c3);
            const __m256i nx0 = _mm256_xor_si256(_mm256_loadu_si256(sxp), c0);
            _mm256_storeu_si256(dxp, nx0);
            if (dy) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off), _mm256_xor_si256(nx0, _mm256_loadu_si256(syp)));
            const __m256i nx1 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 1), c1);
            _mm256_storeu_si256(dxp + 1, nx1);
            if (dy) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off + 32u), _mm256_xor_si256(nx1, _mm256_loadu_si256(syp + 1)));
            const __m256i nx2 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 2), c2);
            _mm256_storeu_si256(dxp + 2, nx2);
            if (dy) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off + 64u), _mm256_xor_si256(nx2, _mm256_loadu_si256(syp + 2)));
            const __m256i nx3 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 3), c3);
            _mm256_storeu_si256(dxp + 3, nx3);
            if (dy) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off + 96u), _mm256_xor_si256(nx3, _mm256_loadu_si256(syp + 3)));
        }
    }

    // ========================================================================
    // M-CH-5A: Pure-AVX2 Deferred-Reduction Bit-Sliced Shard-EC Dot Products
    //          (0 GFNI, 0 PCLMULQDQ, 0 inner-loop polynomial reductions, 0 spills!)
    // ========================================================================

    static CHEETAH_FORCE_INLINE uint8_t avx2_s_gf8_mul(uint8_t a, uint8_t b) noexcept {
        uint8_t r = 0u;
        for (int bit = 0; bit < 8; ++bit) {
            if (b & 1u) r ^= a;
            const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
            a = static_cast<uint8_t>(a << 1u);
            if (hi) a ^= 0x1Du;
            b >>= 1u;
        }
        return r;
    }

    static CHEETAH_FORCE_INLINE uint16_t avx2_s_gf16_mul(uint16_t a, uint16_t b, uint8_t alpha) noexcept {
        const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu), a1 = static_cast<uint8_t>(a >> 8u);
        const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu), b1 = static_cast<uint8_t>(b >> 8u);
        const uint8_t p0 = avx2_s_gf8_mul(a0, b0);
        const uint8_t p1 = avx2_s_gf8_mul(a1, b1);
        const uint8_t p2 = avx2_s_gf8_mul(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
        return static_cast<uint16_t>(
            static_cast<uint8_t>(p0 ^ avx2_s_gf8_mul(alpha, p1)) |
            (static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ p2)) << 8u));
    }

    static CHEETAH_FORCE_INLINE uint8_t avx2_h_xor_u8(__m256i v) noexcept {
        __m128i x = _mm_xor_si128(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        x = _mm_xor_si128(x, _mm_srli_si128(x, 8));
        x = _mm_xor_si128(x, _mm_srli_si128(x, 4));
        x = _mm_xor_si128(x, _mm_srli_si128(x, 2));
        x = _mm_xor_si128(x, _mm_srli_si128(x, 1));
        return static_cast<uint8_t>(_mm_cvtsi128_si32(x));
    }

    static CHEETAH_FORCE_INLINE void avx2_bs_accum(__m256i s, __m256i w, __m256i zero,
                                                   __m256i& a7, __m256i& a6, __m256i& a5, __m256i& a4,
                                                   __m256i& a3, __m256i& a2, __m256i& a1, __m256i& a0) noexcept {
        a7 = _mm256_xor_si256(a7, _mm256_and_si256(s, _mm256_cmpgt_epi8(zero, w))); w = _mm256_add_epi8(w, w);
        a6 = _mm256_xor_si256(a6, _mm256_and_si256(s, _mm256_cmpgt_epi8(zero, w))); w = _mm256_add_epi8(w, w);
        a5 = _mm256_xor_si256(a5, _mm256_and_si256(s, _mm256_cmpgt_epi8(zero, w))); w = _mm256_add_epi8(w, w);
        a4 = _mm256_xor_si256(a4, _mm256_and_si256(s, _mm256_cmpgt_epi8(zero, w))); w = _mm256_add_epi8(w, w);
        a3 = _mm256_xor_si256(a3, _mm256_and_si256(s, _mm256_cmpgt_epi8(zero, w))); w = _mm256_add_epi8(w, w);
        a2 = _mm256_xor_si256(a2, _mm256_and_si256(s, _mm256_cmpgt_epi8(zero, w))); w = _mm256_add_epi8(w, w);
        a1 = _mm256_xor_si256(a1, _mm256_and_si256(s, _mm256_cmpgt_epi8(zero, w))); w = _mm256_add_epi8(w, w);
        a0 = _mm256_xor_si256(a0, _mm256_and_si256(s, _mm256_cmpgt_epi8(zero, w)));
    }

    static CHEETAH_FORCE_INLINE uint8_t avx2_bs_reduce8(__m256i a7, __m256i a6, __m256i a5, __m256i a4,
                                                        __m256i a3, __m256i a2, __m256i a1, __m256i a0) noexcept {
        auto xt = [](uint8_t x) noexcept -> uint8_t {
            return static_cast<uint8_t>((x << 1u) ^ ((x & 0x80u) ? 0x1Du : 0u));
        };
        uint8_t r = avx2_h_xor_u8(a7);
        r = static_cast<uint8_t>(xt(r) ^ avx2_h_xor_u8(a6));
        r = static_cast<uint8_t>(xt(r) ^ avx2_h_xor_u8(a5));
        r = static_cast<uint8_t>(xt(r) ^ avx2_h_xor_u8(a4));
        r = static_cast<uint8_t>(xt(r) ^ avx2_h_xor_u8(a3));
        r = static_cast<uint8_t>(xt(r) ^ avx2_h_xor_u8(a2));
        r = static_cast<uint8_t>(xt(r) ^ avx2_h_xor_u8(a1));
        r = static_cast<uint8_t>(xt(r) ^ avx2_h_xor_u8(a0));
        return r;
    }

    // Helper: bit-sliced dot product over strided 32B slices (`syn[i + off_a]`, `wc[i + off_a]`, step `stride`).
    // Mode 0: dot(s[off0], w[off0]); Mode 1: dot(s[off0]^s[off1], w[off0]^w[off1]);
    // Mode 2: dot(s[0]^s[32]^s[64]^s[96], w[0]^w[32]^w[64]^w[96]).
    template <int Mode>
    static CHEETAH_NOINLINE uint8_t avx2_bs_dot_strided(const uint8_t* __restrict syn,
                                                        const uint8_t* __restrict wc,
                                                        size_t len,
                                                        size_t stride,
                                                        size_t off0,
                                                        size_t off1) noexcept {
        const __m256i zero = _mm256_setzero_si256();
        __m256i a7 = zero, a6 = zero, a5 = zero, a4 = zero;
        __m256i a3 = zero, a2 = zero, a1 = zero, a0 = zero;
        for (size_t i = 0u; i + stride <= len; i += stride) {
            __m256i s, w;
            if constexpr (Mode == 0) {
                s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn + i + off0));
                w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + off0));
            } else if constexpr (Mode == 1) {
                s = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn + i + off0)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn + i + off1)));
                w = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + off0)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + off1)));
            } else {
                const __m256i s0 = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn + i)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn + i + 32u)));
                const __m256i s1 = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn + i + 64u)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn + i + 96u)));
                const __m256i w0 = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + 32u)));
                const __m256i w1 = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + 64u)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + 96u)));
                s = _mm256_xor_si256(s0, s1);
                w = _mm256_xor_si256(w0, w1);
            }
            avx2_bs_accum(s, w, zero, a7, a6, a5, a4, a3, a2, a1, a0);
        }
        return avx2_bs_reduce8(a7, a6, a5, a4, a3, a2, a1, a0);
    }

    CHEETAH_NOINLINE static void project_dot_gf8(const uint8_t* __restrict syn_row,
                                                 const uint8_t* const* __restrict weight_cols,
                                                 uint32_t num_cols,
                                                 size_t len,
                                                 uint8_t* __restrict acc_out) noexcept {
        const size_t vec_len = len & ~size_t{31u};
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            uint8_t r = (vec_len > 0u) ? avx2_bs_dot_strided<0>(syn_row, wc, vec_len, 32u, 0u, 0u) : 0u;
            for (size_t i = vec_len; i < len; ++i) r = static_cast<uint8_t>(r ^ avx2_s_gf8_mul(syn_row[i], wc[i]));
            acc_out[c] ^= r;
        }
    }

    CHEETAH_NOINLINE static void project_dot_gf16(const uint8_t* __restrict syn_row,
                                                  const uint8_t* const* __restrict weight_cols,
                                                  uint32_t num_cols,
                                                  size_t len,
                                                  uint8_t alpha,
                                                  bool planar_altmap,
                                                  uint16_t* __restrict acc_out) noexcept {
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            uint8_t r0 = 0u, r1 = 0u, r2 = 0u;
            if (planar_altmap) {
                r0 = avx2_bs_dot_strided<0>(syn_row, wc, len, 64u, 0u, 0u);
                r1 = avx2_bs_dot_strided<0>(syn_row, wc, len, 64u, 32u, 0u);
                r2 = avx2_bs_dot_strided<1>(syn_row, wc, len, 64u, 0u, 32u);
            } else {
                const __m256i shuf = _mm256_load_si256(reinterpret_cast<const __m256i*>(kAvx2DeinterleaveShuf));
                alignas(32) uint8_t tmp_s[512];
                alignas(32) uint8_t tmp_w[512];
                size_t i = 0u;
                for (; i + 64u <= len; ) {
                    size_t chunk = len - i;
                    if (chunk > 512u) chunk = 512u;
                    chunk &= ~size_t{63u};
                    for (size_t k = 0u; k < chunk; k += 64u) {
                        __m256i slo, shi, wlo, whi;
                        avx2_deinterleave_64B_regs(syn_row + i + k, shuf, slo, shi);
                        avx2_deinterleave_64B_regs(wc + i + k, shuf, wlo, whi);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_s + k), slo);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_s + k + 32u), shi);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_w + k), wlo);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_w + k + 32u), whi);
                    }
                    r0 ^= avx2_bs_dot_strided<0>(tmp_s, tmp_w, chunk, 64u, 0u, 0u);
                    r1 ^= avx2_bs_dot_strided<0>(tmp_s, tmp_w, chunk, 64u, 32u, 0u);
                    r2 ^= avx2_bs_dot_strided<1>(tmp_s, tmp_w, chunk, 64u, 0u, 32u);
                    i += chunk;
                }
                for (; i + 2u <= len; i += 2u) {
                    const uint8_t a0 = syn_row[i], a1 = syn_row[i + 1u];
                    const uint8_t b0 = wc[i], b1 = wc[i + 1u];
                    r0 ^= avx2_s_gf8_mul(a0, b0);
                    r1 ^= avx2_s_gf8_mul(a1, b1);
                    r2 ^= avx2_s_gf8_mul(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
                }
            }
            acc_out[c] ^= static_cast<uint16_t>(
                static_cast<uint8_t>(r0 ^ avx2_s_gf8_mul(alpha, r1)) |
                (static_cast<uint16_t>(static_cast<uint8_t>(r0 ^ r2)) << 8u));
        }
    }

    CHEETAH_NOINLINE static void project_dot_gf32(const uint8_t* __restrict syn_row,
                                                  const uint8_t* const* __restrict weight_cols,
                                                  uint32_t num_cols,
                                                  size_t len,
                                                  uint8_t alpha,
                                                  uint16_t beta,
                                                  uint32_t* __restrict acc_out) noexcept {
        const size_t full_len = len & ~size_t{127u};
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            uint8_t s00 = avx2_bs_dot_strided<0>(syn_row, wc, full_len, 128u, 0u, 0u);
            uint8_t s01 = avx2_bs_dot_strided<0>(syn_row, wc, full_len, 128u, 32u, 0u);
            uint8_t s02 = avx2_bs_dot_strided<1>(syn_row, wc, full_len, 128u, 0u, 32u);
            uint8_t s10 = avx2_bs_dot_strided<0>(syn_row, wc, full_len, 128u, 64u, 0u);
            uint8_t s11 = avx2_bs_dot_strided<0>(syn_row, wc, full_len, 128u, 96u, 0u);
            uint8_t s12 = avx2_bs_dot_strided<1>(syn_row, wc, full_len, 128u, 64u, 96u);
            uint8_t s20 = avx2_bs_dot_strided<1>(syn_row, wc, full_len, 128u, 0u, 64u);
            uint8_t s21 = avx2_bs_dot_strided<1>(syn_row, wc, full_len, 128u, 32u, 96u);
            uint8_t s22 = avx2_bs_dot_strided<2>(syn_row, wc, full_len, 128u, 0u, 0u);
            if (full_len + 64u <= len) {
                const uint8_t* sp = syn_row + full_len;
                const uint8_t* wp = wc + full_len;
                for (size_t k = 0u; k < 16u; ++k) {
                    const uint8_t a0 = sp[k], a1 = sp[16u + k], a2 = sp[32u + k], a3 = sp[48u + k];
                    const uint8_t b0 = wp[k], b1 = wp[16u + k], b2 = wp[32u + k], b3 = wp[48u + k];
                    const uint8_t u0 = static_cast<uint8_t>(a0 ^ a2), u1 = static_cast<uint8_t>(a1 ^ a3);
                    const uint8_t v0 = static_cast<uint8_t>(b0 ^ b2), v1 = static_cast<uint8_t>(b1 ^ b3);
                    s00 ^= avx2_s_gf8_mul(a0, b0);
                    s01 ^= avx2_s_gf8_mul(a1, b1);
                    s02 ^= avx2_s_gf8_mul(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
                    s10 ^= avx2_s_gf8_mul(a2, b2);
                    s11 ^= avx2_s_gf8_mul(a3, b3);
                    s12 ^= avx2_s_gf8_mul(static_cast<uint8_t>(a2 ^ a3), static_cast<uint8_t>(b2 ^ b3));
                    s20 ^= avx2_s_gf8_mul(u0, v0);
                    s21 ^= avx2_s_gf8_mul(u1, v1);
                    s22 ^= avx2_s_gf8_mul(static_cast<uint8_t>(u0 ^ u1), static_cast<uint8_t>(v0 ^ v1));
                }
            }
            const auto fold16 = [alpha](uint8_t r0, uint8_t r1, uint8_t r2) noexcept -> uint16_t {
                return static_cast<uint16_t>(
                    static_cast<uint8_t>(r0 ^ avx2_s_gf8_mul(alpha, r1)) |
                    (static_cast<uint16_t>(static_cast<uint8_t>(r0 ^ r2)) << 8u));
            };
            const uint16_t q_lo = fold16(s00, s01, s02);
            const uint16_t q_hi = fold16(s10, s11, s12);
            const uint16_t q_sm = fold16(s20, s21, s22);
            acc_out[c] ^= static_cast<uint32_t>(
                              static_cast<uint16_t>(q_lo ^ avx2_s_gf16_mul(beta, q_hi, alpha))) |
                          (static_cast<uint32_t>(static_cast<uint16_t>(q_lo ^ q_sm)) << 16u);
        }
    }

    static CHEETAH_FORCE_INLINE __m256i avx2_gf8_mul_dyn(__m256i a, __m256i b, __m256i zero, __m256i poly) noexcept {
        __m256i res = zero;
        for (int bit = 0; bit < 8; ++bit) {
            const __m256i m_res = _mm256_cmpgt_epi8(zero, res);
            res = _mm256_xor_si256(_mm256_add_epi8(res, res), _mm256_and_si256(m_res, poly));
            res = _mm256_xor_si256(res, _mm256_and_si256(a, _mm256_cmpgt_epi8(zero, b)));
            b = _mm256_add_epi8(b, b);
        }
        return res;
    }

    CHEETAH_NOINLINE static void eval_poly_gf8_256(const uint8_t* coeffs,
                                                   size_t len,
                                                   uint64_t root_bits[4]) noexcept {
        if (len == 0u) {
            root_bits[0] = root_bits[1] = root_bits[2] = root_bits[3] = ~uint64_t{0u};
            return;
        }
        alignas(32) static constexpr uint8_t kElems[256] = {
              0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
             16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
             32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
             48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
             64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
             80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
             96, 97, 98, 99,100,101,102,103,104,105,106,107,108,109,110,111,
            112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,
            128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,
            144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,
            160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,
            176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,
            192,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,
            208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,
            224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,
            240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255
        };
        const __m256i zero = _mm256_setzero_si256();
        const __m256i poly = _mm256_set1_epi8(0x1D);
        for (uint32_t q = 0u; q < 4u; ++q) {
            const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kElems + q * 64u));
            const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kElems + q * 64u + 32u));
            __m256i a0 = _mm256_set1_epi8(static_cast<char>(coeffs[len - 1u]));
            __m256i a1 = a0;
            for (size_t j = len - 1u; j-- > 0u;) {
                const __m256i c = _mm256_set1_epi8(static_cast<char>(coeffs[j]));
                a0 = _mm256_xor_si256(avx2_gf8_mul_dyn(a0, x0, zero, poly), c);
                a1 = _mm256_xor_si256(avx2_gf8_mul_dyn(a1, x1, zero, poly), c);
            }
            const uint32_t lo_m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a0, zero)));
            const uint32_t hi_m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a1, zero)));
            root_bits[q] = static_cast<uint64_t>(lo_m) | (static_cast<uint64_t>(hi_m) << 32u);
        }
    }
};

}  // namespace
