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
        const __m256i lo_tbl = avx2_broadcast_16B(kSplitNibbleTbl.lo[w]);
        const __m256i hi_tbl = avx2_broadcast_16B(kSplitNibbleTbl.hi[w]);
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
                a ^ kSplitNibbleTbl.lo[w][ny & 0x0F] ^ kSplitNibbleTbl.hi[w][ny >> 4]);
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
        [[maybe_unused]] const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const uint32_t j_start = col0_is_ones ? 1u : 0u;
        size_t pos = 0;
        for (; pos + 32u <= len; pos += 32u) {
            const size_t cur = offset + pos;
            __m256i acc[Rows];
            if (col0_is_ones) {
                const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + cur));
                for (int r = 0; r < Rows; ++r) acc[r] = s0;
            } else {
                for (int r = 0; r < Rows; ++r) acc[r] = _mm256_setzero_si256();
            }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t j = j_start; j < num_src; ++j) {
                const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur));
                if constexpr (Row0Ones) {
                    acc[0] = _mm256_xor_si256(acc[0], x);
                }
                if constexpr (!Row0Ones || Rows > 1) {
                    const __m256i lo_nib = _mm256_and_si256(x, mask_0f);
                    const __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
                    for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                        const uint8_t c = row_major_mat[static_cast<size_t>(r) * num_src + j];
                        const __m256i lo_tbl = avx2_broadcast_16B(kSplitNibbleTbl.lo[c]);
                        const __m256i hi_tbl = avx2_broadcast_16B(kSplitNibbleTbl.hi[c]);
                        const __m256i prod = _mm256_xor_si256(
                            _mm256_shuffle_epi8(lo_tbl, lo_nib),
                            _mm256_shuffle_epi8(hi_tbl, hi_nib));
                        acc[r] = _mm256_xor_si256(acc[r], prod);
                    }
                }
            }
            for (int r = 0; r < Rows; ++r) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[r] + cur), acc[r]);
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
        const __m256i lo0 = avx2_broadcast_16B(kSplitNibbleTbl.lo[k0]);
        const __m256i hi0 = avx2_broadcast_16B(kSplitNibbleTbl.hi[k0]);
        const __m256i lo1 = avx2_broadcast_16B(kSplitNibbleTbl.lo[k1]);
        const __m256i hi1 = avx2_broadcast_16B(kSplitNibbleTbl.hi[k1]);
        const __m256i lo2 = avx2_broadcast_16B(kSplitNibbleTbl.lo[k2]);
        const __m256i hi2 = avx2_broadcast_16B(kSplitNibbleTbl.hi[k2]);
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
        const __m256i lo0 = avx2_broadcast_16B(kSplitNibbleTbl.lo[k0]);
        const __m256i hi0 = avx2_broadcast_16B(kSplitNibbleTbl.hi[k0]);
        const __m256i lo1 = avx2_broadcast_16B(kSplitNibbleTbl.lo[k1]);
        const __m256i hi1 = avx2_broadcast_16B(kSplitNibbleTbl.hi[k1]);
        const __m256i lo2 = avx2_broadcast_16B(kSplitNibbleTbl.lo[k2]);
        const __m256i hi2 = avx2_broadcast_16B(kSplitNibbleTbl.hi[k2]);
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
};

}  // namespace
