#pragma once

// Pure x86 SSSE3 VecOps (16B pshufb split-nibble LUT over 0x11B).
// Compiled with -mssse3 -mno-avx -mno-avx2 -mno-gfni -mno-bmi -mno-bmi2 -mno-popcnt.
// Zero AVX/AVX2/GFNI/BMI/POPCNT instructions, zero STL, zero COMDAT.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <tmmintrin.h>

#include "cheetah_compiler.hpp"
#include "split_nibble_tables.hpp"

namespace {

CHEETAH_FORCE_INLINE __m128i ssse3_gf_mul_vec(
    __m128i x, __m128i lo_tbl, __m128i hi_tbl, __m128i mask_0f) noexcept {
    const __m128i lo_nib = _mm_and_si128(x, mask_0f);
    const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
    return _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, lo_nib),
                         _mm_shuffle_epi8(hi_tbl, hi_nib));
}

struct Ssse3Ops {
    static constexpr const char* kName = "SSSE3";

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
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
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
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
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
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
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
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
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
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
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

    CHEETAH_NOINLINE static void tower_scale_planar_general(uint8_t* dst, const uint8_t* src,
                                                             uint8_t k0, uint8_t k1, uint8_t k2,
                                                             size_t bytes) noexcept {
        const __m128i lo0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k0]));
        const __m128i hi0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k0]));
        const __m128i lo1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k1]));
        const __m128i hi1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k1]));
        const __m128i lo2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k2]));
        const __m128i hi2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k2]));
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0; lane < 32u; lane += 16u) {
                const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off + lane));
                const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off + 32u + lane));
                const __m128i s = _mm_xor_si128(a0, a1);
                const __m128i p0 = ssse3_gf_mul_vec(a0, lo0, hi0, mask_0f);
                const __m128i p1 = ssse3_gf_mul_vec(a1, lo1, hi1, mask_0f);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off + lane), _mm_xor_si128(p0, p1));
                const __m128i p2 = ssse3_gf_mul_vec(s, lo2, hi2, mask_0f);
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
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0; lane < 32u; lane += 16u) {
                const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off + lane));
                const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off + 32u + lane));
                const __m128i s = _mm_xor_si128(a0, a1);
                const __m128i p0 = ssse3_gf_mul_vec(a0, lo0, hi0, mask_0f);
                const __m128i p1 = ssse3_gf_mul_vec(a1, lo1, hi1, mask_0f);
                const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + off + lane));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off + lane),
                                 _mm_xor_si128(d0, _mm_xor_si128(p0, p1)));
                const __m128i p2 = ssse3_gf_mul_vec(s, lo2, hi2, mask_0f);
                const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + off + 32u + lane));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off + 32u + lane),
                                 _mm_xor_si128(d1, _mm_xor_si128(p0, p2)));
            }
        }
    }
};

}  // namespace
