#pragma once

// Pure x86 SSSE3 VecOps (16B pshufb split-nibble LUT over 0x11B).
// Compiled with -mssse3 -mno-avx -mno-avx2 -mno-gfni -mno-bmi -mno-bmi2 -mno-popcnt.
// Zero AVX/AVX2/GFNI/BMI/POPCNT instructions, zero STL, zero COMDAT.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <tmmintrin.h>

#include "cheetah_compiler.hpp"
#include "core/gf65536_tower.hpp"
#include "split_nibble_tables.hpp"

namespace {

CHEETAH_FORCE_INLINE __m128i ssse3_gf_mul_vec(
    __m128i x, __m128i lo_tbl, __m128i hi_tbl, __m128i mask_0f) noexcept {
    const __m128i lo_nib = _mm_and_si128(x, mask_0f);
    const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
    return _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, lo_nib),
                         _mm_shuffle_epi8(hi_tbl, hi_nib));
}

CHEETAH_FORCE_INLINE __m128i ssse3_gf_mul_byte(
    __m128i x, uint8_t c, __m128i mask_0f) noexcept {
    const NibblePair& np = kNibblePairTbl.entry[c];
    const __m128i lo_tbl = _mm_load_si128(reinterpret_cast<const __m128i*>(np.lo));
    const __m128i hi_tbl = _mm_load_si128(reinterpret_cast<const __m128i*>(np.hi));
    return ssse3_gf_mul_vec(x, lo_tbl, hi_tbl, mask_0f);
}

CHEETAH_FORCE_INLINE __m128i ssse3_gf_mul_nibbles(
    __m128i lo_nib, __m128i hi_nib, uint8_t c) noexcept {
    const NibblePair& np = kNibblePairTbl.entry[c];
    const __m128i lo_tbl = _mm_load_si128(reinterpret_cast<const __m128i*>(np.lo));
    const __m128i hi_tbl = _mm_load_si128(reinterpret_cast<const __m128i*>(np.hi));
    return _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, lo_nib),
                         _mm_shuffle_epi8(hi_tbl, hi_nib));
}

// Pure-SSE2/SSSE3 mod-65535 arithmetic (ZERO SSE4.1 pmaxuw/pminuw!).
// Exact for all a in [0, 65535], b in [0, 65534] (and a, b in [0, 65534]).
CHEETAH_FORCE_INLINE __m128i ssse3_canon_mod65535(__m128i x, __m128i all_ones) noexcept {
    const __m128i is_ffff = _mm_cmpeq_epi16(x, all_ones);
    return _mm_andnot_si128(is_ffff, x);
}

CHEETAH_FORCE_INLINE __m128i ssse3_add_mod65535(__m128i a, __m128i b, __m128i all_ones) noexcept {
    const __m128i sum = _mm_add_epi16(a, b);
    const __m128i sat = _mm_adds_epu16(a, b);
    const __m128i ge_65535 = _mm_cmpeq_epi16(sat, all_ones);
    return _mm_sub_epi16(sum, ge_65535);
}

CHEETAH_FORCE_INLINE void ssse3_fwht_bfly(__m128i& a, __m128i& b, __m128i all_ones) noexcept {
    // Since a, b in [0, 65534], (65535 - b) = ~b in [1, 65535] and a <= 65534,
    // so add_mod65535(a, ~b) == (a - b) mod 65535 in [0, 65534] for ALL inputs!
    const __m128i nb = _mm_xor_si128(b, all_ones);
    const __m128i s = ssse3_add_mod65535(a, b, all_ones);
    const __m128i d = ssse3_add_mod65535(a, nb, all_ones);
    a = s;
    b = d;
}

alignas(16) static constexpr int8_t kSsse3DeinterleaveShuf[16] = {
    0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15};
alignas(16) static constexpr int8_t kSsse3InterleaveShuf[16] = {
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15};
alignas(16) static constexpr int8_t kSsse3FwhtShuf16[16] = {
    0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15};

CHEETAH_FORCE_INLINE void ssse3_gf16_acc_one(
    __m128i v0, __m128i v1, const cheetah_core::TowerTwiddle& m,
    __m128i mask_0f, __m128i& d0, __m128i& d1) noexcept {
    if (m.k0 != 0u) {
        const __m128i p0 = ssse3_gf_mul_byte(v0, m.k0, mask_0f);
        d0 = _mm_xor_si128(d0, p0);
        d1 = _mm_xor_si128(d1, p0);
    }
    if (m.k1 != 0u) {
        d0 = _mm_xor_si128(d0, ssse3_gf_mul_byte(v1, m.k1, mask_0f));
    }
    if (m.k2 != 0u) {
        d1 = _mm_xor_si128(d1, ssse3_gf_mul_byte(_mm_xor_si128(v0, v1), m.k2, mask_0f));
    }
}

CHEETAH_FORCE_INLINE void ssse3_gf16_acc_both(
    __m128i v0, __m128i v1, const cheetah_core::TowerTwiddle& m,
    __m128i mask_0f, __m128i& a0, __m128i& a1, __m128i& a2, __m128i& a3) noexcept {
    if (m.k0 != 0u) {
        const __m128i p0 = ssse3_gf_mul_byte(v0, m.k0, mask_0f);
        a0 = _mm_xor_si128(a0, p0);
        a1 = _mm_xor_si128(a1, p0);
        a2 = _mm_xor_si128(a2, p0);
        a3 = _mm_xor_si128(a3, p0);
    }
    if (m.k1 != 0u) {
        const __m128i p1 = ssse3_gf_mul_byte(v1, m.k1, mask_0f);
        a0 = _mm_xor_si128(a0, p1);
        a2 = _mm_xor_si128(a2, p1);
    }
    if (m.k2 != 0u) {
        const __m128i p2 = ssse3_gf_mul_byte(_mm_xor_si128(v0, v1), m.k2, mask_0f);
        a1 = _mm_xor_si128(a1, p2);
        a3 = _mm_xor_si128(a3, p2);
    }
}

struct Ssse3Ops {
    static constexpr const char* kName = "SSSE3";
    static constexpr bool kHasSimdProjectDot = false;
    static constexpr bool kHasSimdBary32 = true;
    static constexpr bool kHasSimdDeinterleave = true;
    static constexpr bool kHasSimdGf16Matmul = true;
    static constexpr bool kHasSimdFwht65535 = true;

    CHEETAH_NOINLINE static void deinterleave_64B(uint8_t* __restrict dst_planar,
                                                  const uint8_t* __restrict src_interleaved,
                                                  size_t bytes) noexcept {
        const __m128i shuf = _mm_load_si128(reinterpret_cast<const __m128i*>(kSsse3DeinterleaveShuf));
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            const uint8_t* s = src_interleaved + off;
            uint8_t* d = dst_planar + off;
            const __m128i t0 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(s)), shuf);
            const __m128i t1 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16u)), shuf);
            const __m128i t2 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32u)), shuf);
            const __m128i t3 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48u)), shuf);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d), _mm_unpacklo_epi64(t0, t1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 16u), _mm_unpacklo_epi64(t2, t3));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 32u), _mm_unpackhi_epi64(t0, t1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 48u), _mm_unpackhi_epi64(t2, t3));
        }
    }

    CHEETAH_NOINLINE static void interleave_64B(uint8_t* __restrict dst_interleaved,
                                                const uint8_t* __restrict src_planar,
                                                size_t bytes) noexcept {
        const __m128i shuf = _mm_load_si128(reinterpret_cast<const __m128i*>(kSsse3InterleaveShuf));
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            const uint8_t* s = src_planar + off;
            uint8_t* d = dst_interleaved + off;
            const __m128i lo0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
            const __m128i lo1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16u));
            const __m128i hi0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32u));
            const __m128i hi1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48u));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d),
                             _mm_shuffle_epi8(_mm_unpacklo_epi64(lo0, hi0), shuf));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 16u),
                             _mm_shuffle_epi8(_mm_unpackhi_epi64(lo0, hi0), shuf));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 32u),
                             _mm_shuffle_epi8(_mm_unpacklo_epi64(lo1, hi1), shuf));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 48u),
                             _mm_shuffle_epi8(_mm_unpackhi_epi64(lo1, hi1), shuf));
        }
    }

    static void sfence() noexcept {
        _mm_sfence();
    }

    CHEETAH_NOINLINE static void xor_buf(uint8_t* __restrict dst,
                                          const uint8_t* __restrict src,
                                          size_t nbytes) noexcept {
        size_t i = 0;
        for (; i + 64u <= nbytes; i += 64u) {
            const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            const __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16));
            const __m128i s2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 32));
            const __m128i s3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 48));
            const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
            const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 16));
            const __m128i d2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 32));
            const __m128i d3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 48));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(d0, s0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16), _mm_xor_si128(d1, s1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 32), _mm_xor_si128(d2, s2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 48), _mm_xor_si128(d3, s3));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(d, s));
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
        const __m128i lo_tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[c]));
        const __m128i hi_tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[c]));
        [[maybe_unused]] const __m128i mask_0f = _mm_set1_epi8(0x0F);
        size_t i = 0;
        for (; i + 32u <= nbytes; i += 32u) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                             ssse3_gf_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16),
                             ssse3_gf_mul_vec(v1, lo_tbl, hi_tbl, mask_0f));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                             ssse3_gf_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
        }
        for (; i < nbytes; ++i) {
            const uint8_t x = src[i];
            dst[i] = static_cast<uint8_t>(kSplitNibbleTbl.lo[c][x & 0x0F] ^ kSplitNibbleTbl.hi[c][x >> 4]);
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
        const __m128i lo_tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[c]));
        const __m128i hi_tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[c]));
        [[maybe_unused]] const __m128i mask_0f = _mm_set1_epi8(0x0F);
        size_t i = 0;
        for (; i + 32u <= nbytes; i += 32u) {
            const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            const __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16));
            const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
            const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 16));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                             _mm_xor_si128(d0, ssse3_gf_mul_vec(s0, lo_tbl, hi_tbl, mask_0f)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16),
                             _mm_xor_si128(d1, ssse3_gf_mul_vec(s1, lo_tbl, hi_tbl, mask_0f)));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                             _mm_xor_si128(d0, ssse3_gf_mul_vec(s0, lo_tbl, hi_tbl, mask_0f)));
        }
        for (; i < nbytes; ++i) {
            const uint8_t x = src[i];
            dst[i] = static_cast<uint8_t>(
                dst[i] ^ kSplitNibbleTbl.lo[c][x & 0x0F] ^ kSplitNibbleTbl.hi[c][x >> 4]);
        }
    }

    CHEETAH_NOINLINE static void affine_inplace(uint8_t* __restrict buf,
                                                 uint64_t mat,
                                                 size_t nbytes) noexcept {
        if (mat == 0x0102040810204080ULL) return;
        alignas(16) uint8_t lo[16], hi[16];
        build_affine_nibble_tables(mat, lo, hi);
        const __m128i lo_tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo));
        const __m128i hi_tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi));
        [[maybe_unused]] const __m128i mask_0f = _mm_set1_epi8(0x0F);
        size_t i = 0;
        for (; i + 32u <= nbytes; i += 32u) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i + 16));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(buf + i),
                             ssse3_gf_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(buf + i + 16),
                             ssse3_gf_mul_vec(v1, lo_tbl, hi_tbl, mask_0f));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(buf + i),
                             ssse3_gf_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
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
            for (; i + 32u <= nbytes; i += 32u) {
                const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
                const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
                const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 16));
                const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i + 16));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i), _mm_xor_si128(a0, b0));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), a0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i + 16), _mm_xor_si128(a1, b1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i + 16), a1);
            }
            for (; i + 16u <= nbytes; i += 16u) {
                const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
                const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i), _mm_xor_si128(a0, b0));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), a0);
            }
            for (; i < nbytes; ++i) {
                const uint8_t a = x[i];
                x[i] = static_cast<uint8_t>(a ^ y[i]);
                y[i] = a;
            }
            return;
        }
        const __m128i lo_tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[w]));
        const __m128i hi_tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[w]));
        [[maybe_unused]] const __m128i mask_0f = _mm_set1_epi8(0x0F);
        size_t i = 0;
        for (; i + 32u <= nbytes; i += 32u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
            const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 16));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i + 16));
            const __m128i nx0 = _mm_xor_si128(a0, ssse3_gf_mul_vec(b0, lo_tbl, hi_tbl, mask_0f));
            const __m128i nx1 = _mm_xor_si128(a1, ssse3_gf_mul_vec(b1, lo_tbl, hi_tbl, mask_0f));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i), nx0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), _mm_xor_si128(nx0, b0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i + 16), nx1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i + 16), _mm_xor_si128(nx1, b1));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
            const __m128i nx0 = _mm_xor_si128(a0, ssse3_gf_mul_vec(b0, lo_tbl, hi_tbl, mask_0f));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i), nx0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), _mm_xor_si128(nx0, b0));
        }
        for (; i < nbytes; ++i) {
            const uint8_t a = x[i];
            const uint8_t b = y[i];
            const uint8_t nx = static_cast<uint8_t>(
                a ^ kSplitNibbleTbl.lo[w][b & 0x0F] ^ kSplitNibbleTbl.hi[w][b >> 4]);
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
            for (; i + 32u <= nbytes; i += 32u) {
                const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
                const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
                const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 16));
                const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i + 16));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i), b0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), _mm_xor_si128(a0, b0));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i + 16), b1);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i + 16), _mm_xor_si128(a1, b1));
            }
            for (; i + 16u <= nbytes; i += 16u) {
                const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
                const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i), b0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), _mm_xor_si128(a0, b0));
            }
            for (; i < nbytes; ++i) {
                const uint8_t a = x[i];
                const uint8_t b = y[i];
                x[i] = b;
                y[i] = static_cast<uint8_t>(a ^ b);
            }
            return;
        }
        const __m128i lo_tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[w]));
        const __m128i hi_tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[w]));
        [[maybe_unused]] const __m128i mask_0f = _mm_set1_epi8(0x0F);
        size_t i = 0;
        for (; i + 32u <= nbytes; i += 32u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
            const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 16));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i + 16));
            const __m128i ny0 = _mm_xor_si128(a0, b0);
            const __m128i ny1 = _mm_xor_si128(a1, b1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), ny0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i),
                             _mm_xor_si128(a0, ssse3_gf_mul_vec(ny0, lo_tbl, hi_tbl, mask_0f)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i + 16), ny1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i + 16),
                             _mm_xor_si128(a1, ssse3_gf_mul_vec(ny1, lo_tbl, hi_tbl, mask_0f)));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
            const __m128i ny0 = _mm_xor_si128(a0, b0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), ny0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i),
                             _mm_xor_si128(a0, ssse3_gf_mul_vec(ny0, lo_tbl, hi_tbl, mask_0f)));
        }
        for (; i < nbytes; ++i) {
            const uint8_t a = x[i];
            const uint8_t ny = static_cast<uint8_t>(a ^ y[i]);
            y[i] = ny;
            x[i] = static_cast<uint8_t>(
                a ^ kSplitNibbleTbl.lo[w][ny & 0x0F] ^ kSplitNibbleTbl.hi[w][ny >> 4]);
        }
    }

    CHEETAH_NOINLINE_NOVEC static void gf8_r4_fwd_tail(
        uint8_t* __restrict p0, uint8_t* __restrict p1,
        uint8_t* __restrict p2, uint8_t* __restrict p3,
        size_t i, size_t nbytes,
        uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        const uint8_t* lo02 = kSplitNibbleTbl.lo[tw02];
        const uint8_t* hi02 = kSplitNibbleTbl.hi[tw02];
        const uint8_t* lo01 = kSplitNibbleTbl.lo[tw01];
        const uint8_t* hi01 = kSplitNibbleTbl.hi[tw01];
        const uint8_t* lo23 = kSplitNibbleTbl.lo[tw23];
        const uint8_t* hi23 = kSplitNibbleTbl.hi[tw23];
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
        const uint8_t* lo02 = kSplitNibbleTbl.lo[tw02];
        const uint8_t* hi02 = kSplitNibbleTbl.hi[tw02];
        const uint8_t* lo01 = kSplitNibbleTbl.lo[tw01];
        const uint8_t* hi01 = kSplitNibbleTbl.hi[tw01];
        const uint8_t* lo23 = kSplitNibbleTbl.lo[tw23];
        const uint8_t* hi23 = kSplitNibbleTbl.hi[tw23];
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
        [[maybe_unused]] const __m128i lo02 = Z02 ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[tw02]));
        [[maybe_unused]] const __m128i hi02 = Z02 ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[tw02]));
        [[maybe_unused]] const __m128i lo01 = Z01 ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[tw01]));
        [[maybe_unused]] const __m128i hi01 = Z01 ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[tw01]));
        const __m128i lo23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[tw23]));
        const __m128i hi23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[tw23]));
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        size_t i = 0u;
        for (; i + 16u <= nbytes; i += 16u) {
            __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
            __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
            __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
            __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));
            if constexpr (!Z02) {
                a0 = _mm_xor_si128(a0, ssse3_gf_mul_vec(a2, lo02, hi02, mask_0f));
                a1 = _mm_xor_si128(a1, ssse3_gf_mul_vec(a3, lo02, hi02, mask_0f));
            }
            a2 = _mm_xor_si128(a2, a0);
            a3 = _mm_xor_si128(a3, a1);
            if constexpr (!Z01) {
                a0 = _mm_xor_si128(a0, ssse3_gf_mul_vec(a1, lo01, hi01, mask_0f));
            }
            a1 = _mm_xor_si128(a1, a0);
            a2 = _mm_xor_si128(a2, ssse3_gf_mul_vec(a3, lo23, hi23, mask_0f));
            a3 = _mm_xor_si128(a3, a2);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + i), a0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + i), a1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p2 + i), a2);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p3 + i), a3);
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
        [[maybe_unused]] const __m128i lo02 = Z02 ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[tw02]));
        [[maybe_unused]] const __m128i hi02 = Z02 ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[tw02]));
        [[maybe_unused]] const __m128i lo01 = Z01 ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[tw01]));
        [[maybe_unused]] const __m128i hi01 = Z01 ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[tw01]));
        const __m128i lo23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[tw23]));
        const __m128i hi23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[tw23]));
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        size_t i = 0u;
        for (; i + 16u <= nbytes; i += 16u) {
            __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
            __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
            __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
            __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));
            a1 = _mm_xor_si128(a1, a0);
            if constexpr (!Z01) {
                a0 = _mm_xor_si128(a0, ssse3_gf_mul_vec(a1, lo01, hi01, mask_0f));
            }
            a3 = _mm_xor_si128(a3, a2);
            a2 = _mm_xor_si128(a2, ssse3_gf_mul_vec(a3, lo23, hi23, mask_0f));
            a2 = _mm_xor_si128(a2, a0);
            a3 = _mm_xor_si128(a3, a1);
            if constexpr (!Z02) {
                a0 = _mm_xor_si128(a0, ssse3_gf_mul_vec(a2, lo02, hi02, mask_0f));
                a1 = _mm_xor_si128(a1, ssse3_gf_mul_vec(a3, lo02, hi02, mask_0f));
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + i), a0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + i), a1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p2 + i), a2);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p3 + i), a3);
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
        [[maybe_unused]] const __m128i lo02 = Z02 ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[tw02]));
        [[maybe_unused]] const __m128i hi02 = Z02 ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[tw02]));
        [[maybe_unused]] const __m128i lo01 = Z01 ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[tw01]));
        [[maybe_unused]] const __m128i hi01 = Z01 ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[tw01]));
        const __m128i lo23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[tw23]));
        const __m128i hi23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[tw23]));
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        const size_t vec_end = nbytes & ~size_t{15u};
        if (vec_end > 0u) {
            for (uint32_t r = 0u; r < quarter; ++r) {
                uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
                uint8_t* p0 = row_base;
                uint8_t* p1 = row_base + q_step;
                uint8_t* p2 = row_base + 2u * q_step;
                uint8_t* p3 = row_base + 3u * q_step;
                for (size_t i = 0u; i < vec_end; i += 16u) {
                    __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
                    __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
                    __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
                    __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));
                    if constexpr (!Z02) {
                        a0 = _mm_xor_si128(a0, ssse3_gf_mul_vec(a2, lo02, hi02, mask_0f));
                        a1 = _mm_xor_si128(a1, ssse3_gf_mul_vec(a3, lo02, hi02, mask_0f));
                    }
                    a2 = _mm_xor_si128(a2, a0);
                    a3 = _mm_xor_si128(a3, a1);
                    if constexpr (!Z01) {
                        a0 = _mm_xor_si128(a0, ssse3_gf_mul_vec(a1, lo01, hi01, mask_0f));
                    }
                    a1 = _mm_xor_si128(a1, a0);
                    a2 = _mm_xor_si128(a2, ssse3_gf_mul_vec(a3, lo23, hi23, mask_0f));
                    a3 = _mm_xor_si128(a3, a2);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + i), a0);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + i), a1);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(p2 + i), a2);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(p3 + i), a3);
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
        [[maybe_unused]] const __m128i lo02 = Z02 ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[tw02]));
        [[maybe_unused]] const __m128i hi02 = Z02 ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[tw02]));
        [[maybe_unused]] const __m128i lo01 = Z01 ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[tw01]));
        [[maybe_unused]] const __m128i hi01 = Z01 ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[tw01]));
        const __m128i lo23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[tw23]));
        const __m128i hi23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[tw23]));
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        const size_t vec_end = nbytes & ~size_t{15u};
        if (vec_end > 0u) {
            for (uint32_t r = 0u; r < quarter; ++r) {
                uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
                uint8_t* p0 = row_base;
                uint8_t* p1 = row_base + q_step;
                uint8_t* p2 = row_base + 2u * q_step;
                uint8_t* p3 = row_base + 3u * q_step;
                for (size_t i = 0u; i < vec_end; i += 16u) {
                    __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
                    __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
                    __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
                    __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));
                    a1 = _mm_xor_si128(a1, a0);
                    if constexpr (!Z01) {
                        a0 = _mm_xor_si128(a0, ssse3_gf_mul_vec(a1, lo01, hi01, mask_0f));
                    }
                    a3 = _mm_xor_si128(a3, a2);
                    a2 = _mm_xor_si128(a2, ssse3_gf_mul_vec(a3, lo23, hi23, mask_0f));
                    a2 = _mm_xor_si128(a2, a0);
                    a3 = _mm_xor_si128(a3, a1);
                    if constexpr (!Z02) {
                        a0 = _mm_xor_si128(a0, ssse3_gf_mul_vec(a2, lo02, hi02, mask_0f));
                        a1 = _mm_xor_si128(a1, ssse3_gf_mul_vec(a3, lo02, hi02, mask_0f));
                    }
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + i), a0);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + i), a1);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(p2 + i), a2);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(p3 + i), a3);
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
        [[maybe_unused]] const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const uint32_t j_start = col0_is_ones ? 1u : 0u;
        size_t pos = 0;
        for (; pos + 16u <= len; pos += 16u) {
            const size_t cur = offset + pos;
            __m128i acc[Rows];
            if (col0_is_ones) {
                const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[0] + cur));
                for (int r = 0; r < Rows; ++r) acc[r] = s0;
            } else {
                for (int r = 0; r < Rows; ++r) acc[r] = _mm_setzero_si128();
            }
            for (uint32_t j = j_start; j < num_src; ++j) {
                const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[j] + cur));
                if constexpr (Row0Ones) {
                    acc[0] = _mm_xor_si128(acc[0], x);
                }
                if constexpr (!Row0Ones || Rows > 1) {
                    const __m128i lo_nib = _mm_and_si128(x, mask_0f);
                    const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
                    for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                        const uint8_t c = row_major_mat[static_cast<size_t>(r) * num_src + j];
                        const __m128i lo_tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[c]));
                        const __m128i hi_tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[c]));
                        const __m128i prod = _mm_xor_si128(
                            _mm_shuffle_epi8(lo_tbl, lo_nib),
                            _mm_shuffle_epi8(hi_tbl, hi_nib));
                        acc[r] = _mm_xor_si128(acc[r], prod);
                    }
                }
            }
            for (int r = 0; r < Rows; ++r) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dsts[r] + cur), acc[r]);
            }
        }
        for (; pos < len; ++pos) {
            const size_t cur = offset + pos;
            uint8_t acc[Rows];
            const uint8_t init_v = col0_is_ones ? srcs[0][cur] : uint8_t{0};
            for (int r = 0; r < Rows; ++r) acc[r] = init_v;
            for (uint32_t j = j_start; j < num_src; ++j) {
                const uint8_t x = srcs[j][cur];
                if constexpr (Row0Ones) acc[0] = static_cast<uint8_t>(acc[0] ^ x);
                if constexpr (!Row0Ones || Rows > 1) {
                    const uint8_t lo_n = static_cast<uint8_t>(x & 0x0F);
                    const uint8_t hi_n = static_cast<uint8_t>(x >> 4);
                    for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                        const uint8_t c = row_major_mat[static_cast<size_t>(r) * num_src + j];
                        acc[r] = static_cast<uint8_t>(
                            acc[r] ^ kSplitNibbleTbl.lo[c][lo_n] ^ kSplitNibbleTbl.hi[c][hi_n]);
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

    CHEETAH_NOINLINE static void tower_scale_planar_general(uint8_t* dst, const uint8_t* src,
                                                             uint8_t k0, uint8_t k1, uint8_t k2,
                                                             size_t bytes) noexcept {
        const __m128i lo0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k0]));
        const __m128i hi0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k0]));
        const __m128i lo1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k1]));
        const __m128i hi1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k1]));
        const __m128i lo2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k2]));
        const __m128i hi2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k2]));
        [[maybe_unused]] const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0; lane < 32u; lane += 16u) {
                const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off + lane));
                const __m128i lo_a = _mm_and_si128(a0, mask_0f);
                const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(a0, 4), mask_0f);
                const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo0, lo_a),
                                                 _mm_shuffle_epi8(hi0, hi_a));
                const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off + 32u + lane));
                const __m128i lo_b = _mm_and_si128(a1, mask_0f);
                const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(a1, 4), mask_0f);
                const __m128i p1 = _mm_xor_si128(_mm_shuffle_epi8(lo1, lo_b),
                                                 _mm_shuffle_epi8(hi1, hi_b));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off + lane), _mm_xor_si128(p0, p1));
                const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
                const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
                const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(lo2, lo_s),
                                                 _mm_shuffle_epi8(hi2, hi_s));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off + 32u + lane), _mm_xor_si128(p0, p2));
            }
        }
    }

    CHEETAH_NOINLINE static void tower_scale_xor_planar_general(uint8_t* __restrict dst,
                                                                 const uint8_t* __restrict src,
                                                                 uint8_t k0, uint8_t k1, uint8_t k2,
                                                                 size_t bytes) noexcept {
        const __m128i lo0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k0]));
        const __m128i hi0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k0]));
        const __m128i lo1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k1]));
        const __m128i hi1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k1]));
        const __m128i lo2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k2]));
        const __m128i hi2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k2]));
        [[maybe_unused]] const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0; lane < 32u; lane += 16u) {
                const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off + lane));
                const __m128i lo_a = _mm_and_si128(a0, mask_0f);
                const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(a0, 4), mask_0f);
                const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo0, lo_a),
                                                 _mm_shuffle_epi8(hi0, hi_a));
                const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off + 32u + lane));
                const __m128i lo_b = _mm_and_si128(a1, mask_0f);
                const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(a1, 4), mask_0f);
                const __m128i p1 = _mm_xor_si128(_mm_shuffle_epi8(lo1, lo_b),
                                                 _mm_shuffle_epi8(hi1, hi_b));
                const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + off + lane));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off + lane),
                                 _mm_xor_si128(d0, _mm_xor_si128(p0, p1)));
                const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
                const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
                const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(lo2, lo_s),
                                                 _mm_shuffle_epi8(hi2, hi_s));
                const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + off + 32u + lane));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off + 32u + lane),
                                 _mm_xor_si128(d1, _mm_xor_si128(p0, p2)));
            }
        }
    }

    static CHEETAH_FORCE_INLINE void ssse3_tower_r2_fwd_step16(
        uint8_t* __restrict x, uint8_t* __restrict y, size_t off, size_t lane,
        __m128i lo0, __m128i hi0, __m128i lo1, __m128i hi1,
        __m128i lo2, __m128i hi2, __m128i mask_0f) noexcept {
        const __m128i y0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + off + lane));
        const __m128i lo_a = _mm_and_si128(y0, mask_0f);
        const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(y0, 4), mask_0f);
        const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo0, lo_a),
                                         _mm_shuffle_epi8(hi0, hi_a));
        const __m128i y1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + off + 32u + lane));
        const __m128i lo_b = _mm_and_si128(y1, mask_0f);
        const __m128i p1_lo = _mm_shuffle_epi8(lo1, lo_b);
        const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
        const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(y1, 4), mask_0f);
        const __m128i p1 = _mm_xor_si128(p1_lo, _mm_shuffle_epi8(hi1, hi_b));
        const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
        const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + off + lane));
        const __m128i nx0 = _mm_xor_si128(x0, _mm_xor_si128(p0, p1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x + off + lane), nx0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + off + lane), _mm_xor_si128(nx0, y0));
        const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(lo2, lo_s),
                                         _mm_shuffle_epi8(hi2, hi_s));
        const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + off + 32u + lane));
        const __m128i nx1 = _mm_xor_si128(x1, _mm_xor_si128(p0, p2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x + off + 32u + lane), nx1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + off + 32u + lane), _mm_xor_si128(nx1, y1));
    }

    static CHEETAH_FORCE_INLINE void ssse3_tower_r2_inv_step16(
        uint8_t* __restrict x, uint8_t* __restrict y, size_t off, size_t lane,
        __m128i lo0, __m128i hi0, __m128i lo1, __m128i hi1,
        __m128i lo2, __m128i hi2, __m128i mask_0f) noexcept {
        const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + off + lane));
        const __m128i ny0 = _mm_xor_si128(
            x0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + off + lane)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + off + lane), ny0);
        const __m128i lo_a = _mm_and_si128(ny0, mask_0f);
        const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(ny0, 4), mask_0f);
        const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo0, lo_a),
                                         _mm_shuffle_epi8(hi0, hi_a));
        const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + off + 32u + lane));
        const __m128i ny1 = _mm_xor_si128(
            x1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + off + 32u + lane)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + off + 32u + lane), ny1);
        const __m128i lo_b = _mm_and_si128(ny1, mask_0f);
        const __m128i p1_lo = _mm_shuffle_epi8(lo1, lo_b);
        const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
        const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(ny1, 4), mask_0f);
        const __m128i p1 = _mm_xor_si128(p1_lo, _mm_shuffle_epi8(hi1, hi_b));
        const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x + off + lane),
                         _mm_xor_si128(x0, _mm_xor_si128(p0, p1)));
        const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(lo2, lo_s),
                                         _mm_shuffle_epi8(hi2, hi_s));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x + off + 32u + lane),
                         _mm_xor_si128(x1, _mm_xor_si128(p0, p2)));
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_planar_general(uint8_t* __restrict x,
                                                             uint8_t* __restrict y,
                                                             uint8_t k0, uint8_t k1, uint8_t k2,
                                                             size_t bytes) noexcept {
        const __m128i lo0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k0]));
        const __m128i hi0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k0]));
        const __m128i lo1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k1]));
        const __m128i hi1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k1]));
        const __m128i lo2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k2]));
        const __m128i hi2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k2]));
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                ssse3_tower_r2_fwd_step16(x, y, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_planar_general(uint8_t* __restrict x,
                                                             uint8_t* __restrict y,
                                                             uint8_t k0, uint8_t k1, uint8_t k2,
                                                             size_t bytes) noexcept {
        const __m128i lo0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k0]));
        const __m128i hi0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k0]));
        const __m128i lo1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k1]));
        const __m128i hi1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k1]));
        const __m128i lo2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k2]));
        const __m128i hi2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k2]));
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                ssse3_tower_r2_inv_step16(x, y, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_2pair_planar_general(
        uint8_t* __restrict x0, uint8_t* __restrict y0,
        uint8_t* __restrict x1, uint8_t* __restrict y1,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const __m128i lo0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k0]));
        const __m128i hi0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k0]));
        const __m128i lo1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k1]));
        const __m128i hi1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k1]));
        const __m128i lo2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k2]));
        const __m128i hi2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k2]));
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                ssse3_tower_r2_fwd_step16(x0, y0, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                ssse3_tower_r2_fwd_step16(x1, y1, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_2pair_planar_general(
        uint8_t* __restrict x0, uint8_t* __restrict y0,
        uint8_t* __restrict x1, uint8_t* __restrict y1,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const __m128i lo0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k0]));
        const __m128i hi0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k0]));
        const __m128i lo1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k1]));
        const __m128i hi1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k1]));
        const __m128i lo2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k2]));
        const __m128i hi2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k2]));
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                ssse3_tower_r2_inv_step16(x0, y0, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                ssse3_tower_r2_inv_step16(x1, y1, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_planar_general_batch(
        uint8_t* base, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const __m128i lo0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k0]));
        const __m128i hi0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k0]));
        const __m128i lo1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k1]));
        const __m128i hi1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k1]));
        const __m128i lo2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k2]));
        const __m128i hi2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k2]));
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    ssse3_tower_r2_fwd_step16(x, y, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
                }
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_planar_general_batch(
        uint8_t* base, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const __m128i lo0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k0]));
        const __m128i hi0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k0]));
        const __m128i lo1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k1]));
        const __m128i hi1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k1]));
        const __m128i lo2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k2]));
        const __m128i hi2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k2]));
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    ssse3_tower_r2_inv_step16(x, y, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
                }
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_2batch_planar_general(
        uint8_t* base0, uint8_t* base1, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const __m128i lo0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k0]));
        const __m128i hi0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k0]));
        const __m128i lo1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k1]));
        const __m128i hi1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k1]));
        const __m128i lo2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k2]));
        const __m128i hi2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k2]));
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base0 + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    ssse3_tower_r2_fwd_step16(x, y, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
                }
            }
        }
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base1 + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    ssse3_tower_r2_fwd_step16(x, y, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
                }
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_2batch_planar_general(
        uint8_t* base0, uint8_t* base1, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const __m128i lo0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k0]));
        const __m128i hi0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k0]));
        const __m128i lo1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k1]));
        const __m128i hi1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k1]));
        const __m128i lo2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k2]));
        const __m128i hi2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k2]));
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base0 + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    ssse3_tower_r2_inv_step16(x, y, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
                }
            }
        }
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base1 + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    ssse3_tower_r2_inv_step16(x, y, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
                }
            }
        }
    }

    static CHEETAH_FORCE_INLINE uint8_t ssse3_h_or_u8(__m128i x) noexcept {
        x = _mm_or_si128(x, _mm_srli_si128(x, 8));
        uint64_t w = static_cast<uint64_t>(_mm_cvtsi128_si64(x));
        w |= (w >> 32u);
        w |= (w >> 16u);
        w |= (w >> 8u);
        return static_cast<uint8_t>(w & 0xFFu);
    }

    CHEETAH_NOINLINE static uint8_t or_reduce(const uint8_t* __restrict buf, size_t nbytes) noexcept {
        __m128i a0 = _mm_setzero_si128();
        __m128i a1 = _mm_setzero_si128();
        size_t i = 0u;
        for (; i + 64u <= nbytes; i += 64u) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i + 16u));
            const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i + 32u));
            const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i + 48u));
            a0 = _mm_or_si128(a0, _mm_or_si128(v0, v2));
            a1 = _mm_or_si128(a1, _mm_or_si128(v1, v3));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            a0 = _mm_or_si128(a0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i)));
        }
        uint8_t out = ssse3_h_or_u8(_mm_or_si128(a0, a1));
        for (; i < nbytes; ++i) out = static_cast<uint8_t>(out | buf[i]);
        return out;
    }

    CHEETAH_NOINLINE static uint8_t xor_and_or_reduce(uint8_t* __restrict dst,
                                                      const uint8_t* __restrict src,
                                                      size_t nbytes) noexcept {
        if (src == nullptr) return or_reduce(dst, nbytes);
        __m128i a0 = _mm_setzero_si128();
        __m128i a1 = _mm_setzero_si128();
        size_t i = 0u;
        for (; i + 32u <= nbytes; i += 32u) {
            const __m128i r0 = _mm_xor_si128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
            const __m128i r1 = _mm_xor_si128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 16u)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), r0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u), r1);
            a0 = _mm_or_si128(a0, r0);
            a1 = _mm_or_si128(a1, r1);
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const __m128i r0 = _mm_xor_si128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), r0);
            a0 = _mm_or_si128(a0, r0);
        }
        uint8_t out = ssse3_h_or_u8(_mm_or_si128(a0, a1));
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
        __m128i a0 = _mm_setzero_si128();
        __m128i a1 = _mm_setzero_si128();
        size_t i = 0u;
        for (; i + 32u <= nbytes; i += 32u) {
            const __m128i x0 = _mm_xor_si128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
            const __m128i x1 = _mm_xor_si128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 16u)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 16u)));
            a0 = _mm_or_si128(a0, x0);
            a1 = _mm_or_si128(a1, x1);
        }
        for (; i + 16u <= nbytes; i += 16u) {
            a0 = _mm_or_si128(a0, _mm_xor_si128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i))));
        }
        uint8_t out = ssse3_h_or_u8(_mm_or_si128(a0, a1));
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
        const __m128i lo_tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[c]));
        const __m128i hi_tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[c]));
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        __m128i a0 = _mm_setzero_si128();
        __m128i a1 = _mm_setzero_si128();
        size_t i = 0u;
        for (; i + 32u <= nbytes; i += 32u) {
            const __m128i m0 = ssse3_gf_mul_vec(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), lo_tbl, hi_tbl, mask_0f);
            const __m128i m1 = ssse3_gf_mul_vec(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u)), lo_tbl, hi_tbl, mask_0f);
            a0 = _mm_or_si128(a0, _mm_xor_si128(
                m0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(cmp + i))));
            a1 = _mm_or_si128(a1, _mm_xor_si128(
                m1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(cmp + i + 16u))));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const __m128i m0 = ssse3_gf_mul_vec(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), lo_tbl, hi_tbl, mask_0f);
            a0 = _mm_or_si128(a0, _mm_xor_si128(
                m0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(cmp + i))));
        }
        uint8_t out = ssse3_h_or_u8(_mm_or_si128(a0, a1));
        const uint8_t* lo_p = kSplitNibbleTbl.lo[c];
        const uint8_t* hi_p = kSplitNibbleTbl.hi[c];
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
        for (; i + 64u <= nbytes; i += 64u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
            const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 16u));
            const __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 32u));
            const __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 48u));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 16u));
            const __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 32u));
            const __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 48u));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(a0, b0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u), _mm_xor_si128(a1, b1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 32u), _mm_xor_si128(a2, b2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 48u), _mm_xor_si128(a3, b3));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(dst + i),
                _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)),
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i))));
        }
        for (; i < nbytes; ++i) dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }

    // ========================================================================
    // Multi-Row GF(2^16) Matmul (XFER-02: M*K -> K hoisted deinterleave, <=11 XMMs)
    // ========================================================================

    struct Ssse3Tw16Bytes {
        uint8_t k0;
        uint8_t k1;
        uint8_t k2;
    };

    template <uint32_t NR>
    CHEETAH_NOINLINE static void gf16_matmul_tile_xmm(uint8_t* const (&dp)[NR],
                                                      const uint8_t* const* sp,
                                                      uint32_t jb,
                                                      const Ssse3Tw16Bytes (*mt)[NR],
                                                      size_t tlen,
                                                      bool load_dst,
                                                      bool load_interleaved,
                                                      bool store_interleaved) noexcept {
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        alignas(16) uint8_t dtmp[NR][64];
        for (size_t off = 0u; off + 64u <= tlen; off += 64u) {
            if (load_dst && load_interleaved) {
                for (uint32_t r = 0u; r < NR; ++r) {
                    deinterleave_64B(dtmp[r], dp[r] + off, 64u);
                }
            }
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                __m128i a0[NR], a1[NR];
                if (load_dst) {
                    for (uint32_t r = 0u; r < NR; ++r) {
                        const uint8_t* src_d = load_interleaved ? dtmp[r] : (dp[r] + off);
                        a0[r] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_d + lane));
                        a1[r] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_d + 32u + lane));
                    }
                } else {
                    const __m128i z = _mm_setzero_si128();
                    for (uint32_t r = 0u; r < NR; ++r) {
                        a0[r] = z;
                        a1[r] = z;
                    }
                }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                for (uint32_t j = 0u; j < jb; ++j) {
                    const __m128i v0 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(sp[j] + off + lane));
                    const __m128i v1 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(sp[j] + off + 32u + lane));
                    // Pass 0: v0 * k0 -> a0[r], a1[r]
                    {
                        const __m128i lo_n = _mm_and_si128(v0, mask_0f);
                        const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(v0, 4), mask_0f);
                        for (uint32_t r = 0u; r < NR; ++r) {
                            const __m128i p0 = ssse3_gf_mul_nibbles(lo_n, hi_n, mt[j][r].k0);
                            a0[r] = _mm_xor_si128(a0[r], p0);
                            a1[r] = _mm_xor_si128(a1[r], p0);
                        }
                    }
                    // Pass 1: v1 * k1 -> a0[r]
                    {
                        const __m128i lo_n = _mm_and_si128(v1, mask_0f);
                        const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(v1, 4), mask_0f);
                        for (uint32_t r = 0u; r < NR; ++r) {
                            a0[r] = _mm_xor_si128(
                                a0[r], ssse3_gf_mul_nibbles(lo_n, hi_n, mt[j][r].k1));
                        }
                    }
                    // Pass 2: (v0 ^ v1) * k2 -> a1[r]
                    {
                        const __m128i vs = _mm_xor_si128(v0, v1);
                        const __m128i lo_n = _mm_and_si128(vs, mask_0f);
                        const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(vs, 4), mask_0f);
                        for (uint32_t r = 0u; r < NR; ++r) {
                            a1[r] = _mm_xor_si128(
                                a1[r], ssse3_gf_mul_nibbles(lo_n, hi_n, mt[j][r].k2));
                        }
                    }
                }
                for (uint32_t r = 0u; r < NR; ++r) {
                    uint8_t* out_d = store_interleaved ? dtmp[r] : (dp[r] + off);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(out_d + lane), a0[r]);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(out_d + 32u + lane), a1[r]);
                }
            }
            if (store_interleaved) {
                for (uint32_t r = 0u; r < NR; ++r) {
                    interleave_64B(dp[r] + off, dtmp[r], 64u);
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
        constexpr uint32_t kSrcBatch = 16u;
        constexpr size_t kTileBytes = 512u;
        alignas(16) uint8_t src_pack[kSrcBatch][kTileBytes];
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
                    Ssse3Tw16Bytes mt[kSrcBatch][2];
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        const cheetah_core::TowerTwiddle* trow =
                            row_major_tw + static_cast<size_t>(r0 + r) * num_src + cb;
                        for (uint32_t j = 0u; j < jb; ++j) {
                            mt[j][r] = Ssse3Tw16Bytes{trow[j].k0, trow[j].k1, trow[j].k2};
                        }
                    }
                    gf16_matmul_tile_xmm<2u>(dp, s_ptrs, jb, mt, tlen,
                                             load_dst, load_interleaved, store_interleaved);
                }
                if (r0 < num_dst) {
                    uint8_t* dp[1] = {dsts[r0] + dst_offset + pos};
                    Ssse3Tw16Bytes mt[kSrcBatch][1];
                    const cheetah_core::TowerTwiddle* trow =
                        row_major_tw + static_cast<size_t>(r0) * num_src + cb;
                    for (uint32_t j = 0u; j < jb; ++j) {
                        mt[j][0] = Ssse3Tw16Bytes{trow[j].k0, trow[j].k1, trow[j].k2};
                    }
                    gf16_matmul_tile_xmm<1u>(dp, s_ptrs, jb, mt, tlen,
                                             load_dst, load_interleaved, store_interleaved);
                }
                cb += jb;
            }
        }
    }

    // ========================================================================
    // Register-Resident GF(2^32) Barycentric Row (XFER-08: 11/16 XMMs, 0 spills,
    // native 64B [16B x 4] tail!)
    // ========================================================================

    CHEETAH_NOINLINE static void bary_accum_gf32_16_row(
        uint8_t* __restrict dst,
        const uint8_t* const* __restrict srcs,
        const cheetah_core::Tower32Twiddle* __restrict tw_row,
        uint32_t count,
        size_t cur,
        size_t plane_step,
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
            a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + plane_step));
            a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + 2u * plane_step));
            a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + 3u * plane_step));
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
                a1 = _mm_xor_si128(a1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + plane_step)));
                a2 = _mm_xor_si128(a2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 2u * plane_step)));
                a3 = _mm_xor_si128(a3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 3u * plane_step)));
                continue;
            }
            if (tw.kind == Twiddle32Kind::GF256) {
                const NibblePair& np = kNibblePairTbl.entry[tw.m0.k0];
                const __m128i lo_t = _mm_load_si128(reinterpret_cast<const __m128i*>(np.lo));
                const __m128i hi_t = _mm_load_si128(reinterpret_cast<const __m128i*>(np.hi));
                a0 = _mm_xor_si128(a0, ssse3_gf_mul_vec(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s)), lo_t, hi_t, mask_0f));
                a1 = _mm_xor_si128(a1, ssse3_gf_mul_vec(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + plane_step)), lo_t, hi_t, mask_0f));
                a2 = _mm_xor_si128(a2, ssse3_gf_mul_vec(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 2u * plane_step)), lo_t, hi_t, mask_0f));
                a3 = _mm_xor_si128(a3, ssse3_gf_mul_vec(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 3u * plane_step)), lo_t, hi_t, mask_0f));
                continue;
            }
            if (tw.kind == Twiddle32Kind::GF65536) {
                {
                    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
                    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + plane_step));
                    ssse3_gf16_acc_one(v0, v1, tw.m0, mask_0f, a0, a1);
                }
                {
                    const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 2u * plane_step));
                    const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 3u * plane_step));
                    ssse3_gf16_acc_one(v2, v3, tw.m0, mask_0f, a2, a3);
                }
                continue;
            }
            if (tw.kind == Twiddle32Kind::ImaginaryV) {
                {
                    const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 2u * plane_step));
                    const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 3u * plane_step));
                    ssse3_gf16_acc_one(v2, v3, tw.m1, mask_0f, a0, a1);
                }
                {
                    const __m128i s0 = _mm_xor_si128(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(s)),
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 2u * plane_step)));
                    const __m128i s1 = _mm_xor_si128(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + plane_step)),
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 3u * plane_step)));
                    ssse3_gf16_acc_one(s0, s1, tw.m2, mask_0f, a2, a3);
                }
                continue;
            }
            // DiagonalV or General32: 3 sequential Karatsuba phases (<=11/16 XMMs, 0 spills).
            {
                const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
                const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + plane_step));
                ssse3_gf16_acc_both(v0, v1, tw.m0, mask_0f, a0, a1, a2, a3);
            }
            {
                const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 2u * plane_step));
                const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 3u * plane_step));
                ssse3_gf16_acc_one(v2, v3, tw.m1, mask_0f, a0, a1);
            }
            if (tw.kind == Twiddle32Kind::General32) {
                const __m128i s0 = _mm_xor_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 2u * plane_step)));
                const __m128i s1 = _mm_xor_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + plane_step)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 3u * plane_step)));
                ssse3_gf16_acc_one(s0, s1, tw.m2, mask_0f, a2, a3);
            }
        }

        uint8_t* dp = dst + cur;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + plane_step), a1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 2u * plane_step), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 3u * plane_step), a3);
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
                    bary_accum_gf32_16_row(dsts[d], srcs + cb, tws[d] + cb, jb,
                                           off + pos, 32u, fb);
                    bary_accum_gf32_16_row(dsts[d], srcs + cb, tws[d] + cb, jb,
                                           off + pos + 16u, 32u, fb);
                }
                if ((len & size_t{64u}) != 0u) {
                    bary_accum_gf32_16_row(dsts[d], srcs + cb, tws[d] + cb, jb,
                                           off + full128, 16u, fb);
                }
            }
        }
    }

    // ========================================================================
    // Pure-SSE2/SSSE3 FWHT mod 65535 (XFER-14, ZERO SSE4.1!)
    // ========================================================================

    CHEETAH_NOINLINE static void fwht_stages_from_16(uint16_t* data, uint32_t n,
                                                     uint32_t start_dist,
                                                     __m128i all_ones) noexcept {
        for (uint32_t dist = start_dist; dist < n; dist <<= 1u) {
            const uint32_t step = dist << 1u;
            for (uint32_t base = 0u; base < n; base += step) {
                uint16_t* pa = data + base;
                uint16_t* pb = pa + dist;
                for (uint32_t j = 0u; j < dist; j += 16u) {
                    __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pa + j));
                    __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb + j));
                    __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pa + j + 8u));
                    __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb + j + 8u));
                    ssse3_fwht_bfly(a0, b0, all_ones);
                    ssse3_fwht_bfly(a1, b1, all_ones);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(pa + j), a0);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(pb + j), b0);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(pa + j + 8u), a1);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(pb + j + 8u), b1);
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
        const __m128i all_ones = _mm_set1_epi16(-1);
        const __m128i shuf = _mm_load_si128(reinterpret_cast<const __m128i*>(kSsse3FwhtShuf16));
        const uint32_t tile_n = (n < 4096u) ? n : 4096u;
        for (uint32_t t_base = 0u; t_base < n; t_base += tile_n) {
            uint16_t* tile = data + t_base;
            for (uint32_t base = 0u; base < tile_n; base += 16u) {
                __m128i v0 = ssse3_canon_mod65535(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + base)), all_ones);
                __m128i v1 = ssse3_canon_mod65535(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + base + 8u)), all_ones);
                __m128i p0 = _mm_shuffle_epi8(v0, shuf);
                __m128i p1 = _mm_shuffle_epi8(v1, shuf);
                __m128i a = _mm_unpacklo_epi64(p0, p1);
                __m128i b = _mm_unpackhi_epi64(p0, p1);
                ssse3_fwht_bfly(a, b, all_ones);
                p0 = _mm_shuffle_epi8(a, shuf);
                p1 = _mm_shuffle_epi8(b, shuf);
                a = _mm_unpacklo_epi64(p0, p1);
                b = _mm_unpackhi_epi64(p0, p1);
                ssse3_fwht_bfly(a, b, all_ones);
                p0 = _mm_shuffle_epi8(a, shuf);
                p1 = _mm_shuffle_epi8(b, shuf);
                a = _mm_unpacklo_epi64(p0, p1);
                b = _mm_unpackhi_epi64(p0, p1);
                ssse3_fwht_bfly(a, b, all_ones);
                p0 = _mm_shuffle_epi8(a, shuf);
                p1 = _mm_shuffle_epi8(b, shuf);
                v0 = _mm_unpacklo_epi64(p0, p1);
                v1 = _mm_unpackhi_epi64(p0, p1);
                ssse3_fwht_bfly(v0, v1, all_ones);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tile + base), v0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tile + base + 8u), v1);
            }
            if (tile_n > 16u) {
                fwht_stages_from_16(tile, tile_n, 16u, all_ones);
            }
        }
        if (n > tile_n) {
            fwht_stages_from_16(data, n, tile_n, all_ones);
        }
    }

    CHEETAH_NOINLINE static void fwht_mul_mod65535_u16(uint16_t* __restrict dst,
                                                       const uint16_t* __restrict ker,
                                                       uint32_t n) noexcept {
        const __m128i all_ones = _mm_set1_epi16(-1);
        uint32_t i = 0u;
        for (; n - i >= 16u; i += 16u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ker + i));
            const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 8u));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ker + i + 8u));
            const __m128i lo0 = _mm_mullo_epi16(a0, b0);
            const __m128i hi0 = _mm_mulhi_epu16(a0, b0);
            const __m128i lo1 = _mm_mullo_epi16(a1, b1);
            const __m128i hi1 = _mm_mulhi_epu16(a1, b1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                             ssse3_add_mod65535(lo0, hi0, all_ones));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 8u),
                             ssse3_add_mod65535(lo1, hi1, all_ones));
        }
        for (; n - i >= 8u; i += 8u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ker + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                             ssse3_add_mod65535(_mm_mullo_epi16(a0, b0),
                                                _mm_mulhi_epu16(a0, b0), all_ones));
        }
        for (; i < n; ++i) {
            const uint32_t p = static_cast<uint32_t>(dst[i]) * static_cast<uint32_t>(ker[i]);
            uint32_t r = (p & 65535u) + (p >> 16u);
            r = (r & 65535u) + (r >> 16u);
            if (r >= 65535u) r -= 65535u;
            dst[i] = static_cast<uint16_t>(r);
        }
    }
};

}  // namespace
