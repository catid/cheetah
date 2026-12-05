#pragma once

// Pure x86 AVX2 (WITHOUT GFNI!) VecOps (32B vpshufb split-nibble LUT over 0x11B).
// Compiled with -mavx2 -mno-gfni -mno-avx512* -mno-bmi -mno-bmi2 -mno-popcnt.
// Targets Haswell, Broadwell, Skylake, Coffee Lake, AMD Zen 1/2/3 (no GFNI).
// Strictly <= 10 YMMs live per inner loop -> 0 YMM spills, 0 GFNI/BMI/POPCNT/EVEX,
// 0 STL, 0 COMDAT.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "cheetah_compiler.hpp"
#include "split_nibble_tables.hpp"

namespace {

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

struct Avx2LutOps {
    static constexpr const char* kName = "AVX2";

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
        if (c == 0u) {
            std::memset(dst, 0, nbytes);
            return;
        }
        if (c == 1u) {
            if (dst != src) std::memcpy(dst, src, nbytes);
            return;
        }
        const __m256i lo_tbl = avx2_broadcast_16B(kSplitNibbleTbl.lo[c]);
        const __m256i hi_tbl = avx2_broadcast_16B(kSplitNibbleTbl.hi[c]);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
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
        const __m256i lo_tbl = avx2_broadcast_16B(kSplitNibbleTbl.lo[c]);
        const __m256i hi_tbl = avx2_broadcast_16B(kSplitNibbleTbl.hi[c]);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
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
                dst[i] ^ kSplitNibbleTbl.lo[c][x & 0x0F] ^ kSplitNibbleTbl.hi[c][x >> 4]);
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
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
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
        const __m256i lo_tbl = avx2_broadcast_16B(kSplitNibbleTbl.lo[w]);
        const __m256i hi_tbl = avx2_broadcast_16B(kSplitNibbleTbl.hi[w]);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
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
        const __m256i lo_tbl = avx2_broadcast_16B(kSplitNibbleTbl.lo[w]);
        const __m256i hi_tbl = avx2_broadcast_16B(kSplitNibbleTbl.hi[w]);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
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
                a ^ kSplitNibbleTbl.lo[w][ny & 0x0F] ^ kSplitNibbleTbl.hi[w][ny >> 4]);
        }
    }

    CHEETAH_NOINLINE static void tower_scale_planar_general(uint8_t* dst, const uint8_t* src,
                                                             uint8_t k0, uint8_t k1, uint8_t k2,
                                                             size_t bytes) noexcept {
        const __m256i lo0 = avx2_broadcast_16B(kSplitNibbleTbl.lo[k0]);
        const __m256i hi0 = avx2_broadcast_16B(kSplitNibbleTbl.hi[k0]);
        const __m256i lo1 = avx2_broadcast_16B(kSplitNibbleTbl.lo[k1]);
        const __m256i hi1 = avx2_broadcast_16B(kSplitNibbleTbl.hi[k1]);
        const __m256i lo2 = avx2_broadcast_16B(kSplitNibbleTbl.lo[k2]);
        const __m256i hi2 = avx2_broadcast_16B(kSplitNibbleTbl.hi[k2]);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32u));
            const __m256i s = _mm256_xor_si256(a0, a1);
            const __m256i p0 = avx2_gf_mul_vec(a0, lo0, hi0, mask_0f);
            const __m256i p1 = avx2_gf_mul_vec(a1, lo1, hi1, mask_0f);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_xor_si256(p0, p1));
            const __m256i p2 = avx2_gf_mul_vec(s, lo2, hi2, mask_0f);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), _mm256_xor_si256(p0, p2));
        }
    }

    CHEETAH_NOINLINE static void tower_scale_xor_planar_general(uint8_t* __restrict dst,
                                                                 const uint8_t* __restrict src,
                                                                 uint8_t k0, uint8_t k1, uint8_t k2,
                                                                 size_t bytes) noexcept {
        const __m256i lo0 = avx2_broadcast_16B(kSplitNibbleTbl.lo[k0]);
        const __m256i hi0 = avx2_broadcast_16B(kSplitNibbleTbl.hi[k0]);
        const __m256i lo1 = avx2_broadcast_16B(kSplitNibbleTbl.lo[k1]);
        const __m256i hi1 = avx2_broadcast_16B(kSplitNibbleTbl.hi[k1]);
        const __m256i lo2 = avx2_broadcast_16B(kSplitNibbleTbl.lo[k2]);
        const __m256i hi2 = avx2_broadcast_16B(kSplitNibbleTbl.hi[k2]);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32u));
            const __m256i s = _mm256_xor_si256(a0, a1);
            const __m256i p0 = avx2_gf_mul_vec(a0, lo0, hi0, mask_0f);
            const __m256i p1 = avx2_gf_mul_vec(a1, lo1, hi1, mask_0f);
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off),
                                _mm256_xor_si256(d0, _mm256_xor_si256(p0, p1)));
            const __m256i p2 = avx2_gf_mul_vec(s, lo2, hi2, mask_0f);
            const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 32u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u),
                                _mm256_xor_si256(d1, _mm256_xor_si256(p0, p2)));
        }
    }
};

}  // namespace
