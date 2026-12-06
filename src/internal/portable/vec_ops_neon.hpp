#pragma once

// Pure ARM NEON VecOps (AArch64 vqtbl1q_u8 / ARMv7+ vtbl2_u8 split-nibble LUT over 0x11B).
// Targets Raspberry Pi 3/4/5, Apple Silicon (M1-M4), AWS Graviton, Snapdragon ARM64.
// Zero STL, zero COMDAT.

#if defined(_MSC_VER) && defined(_M_ARM64)
# include <arm64_neon.h>
#else
# include <arm_neon.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "cheetah_compiler.hpp"
#include "split_nibble_tables.hpp"

namespace {

#if defined(__aarch64__) || defined(_M_ARM64)
struct NeonTbl {
    uint8x16_t lo;
    uint8x16_t hi;
};

CHEETAH_FORCE_INLINE NeonTbl neon_load_tbl(const uint8_t* lo_ptr,
                                                            const uint8_t* hi_ptr) noexcept {
    return NeonTbl{vld1q_u8(lo_ptr), vld1q_u8(hi_ptr)};
}

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_nibbles(
    uint8x16_t lo_nib, uint8x16_t hi_nib, NeonTbl tbl) noexcept {
    return veorq_u8(vqtbl1q_u8(tbl.lo, lo_nib), vqtbl1q_u8(tbl.hi, hi_nib));
}

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_vec(
    uint8x16_t x, NeonTbl tbl, uint8x16_t mask_0f) noexcept {
    const uint8x16_t lo_nib = vandq_u8(x, mask_0f);
    const uint8x16_t hi_nib = vshrq_n_u8(x, 4);
    return neon_gf_mul_nibbles(lo_nib, hi_nib, tbl);
}
#else
// ARMv7 32-bit NEON uses vtbl2_u8 (8x2 table -> 8-byte result, twice per 16B vector).
struct NeonTbl {
    uint8x8x2_t lo;
    uint8x8x2_t hi;
};

CHEETAH_FORCE_INLINE NeonTbl neon_load_tbl(const uint8_t* lo_ptr,
                                                            const uint8_t* hi_ptr) noexcept {
    NeonTbl t;
    t.lo.val[0] = vld1_u8(lo_ptr);
    t.lo.val[1] = vld1_u8(lo_ptr + 8);
    t.hi.val[0] = vld1_u8(hi_ptr);
    t.hi.val[1] = vld1_u8(hi_ptr + 8);
    return t;
}

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_nibbles(
    uint8x16_t lo_nib, uint8x16_t hi_nib, NeonTbl tbl) noexcept {
    const uint8x8_t r0 = veor_u8(vtbl2_u8(tbl.lo, vget_low_u8(lo_nib)),
                                 vtbl2_u8(tbl.hi, vget_low_u8(hi_nib)));
    const uint8x8_t r1 = veor_u8(vtbl2_u8(tbl.lo, vget_high_u8(lo_nib)),
                                 vtbl2_u8(tbl.hi, vget_high_u8(hi_nib)));
    return vcombine_u8(r0, r1);
}

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_vec(
    uint8x16_t x, NeonTbl tbl, uint8x16_t mask_0f) noexcept {
    const uint8x16_t lo_nib = vandq_u8(x, mask_0f);
    const uint8x16_t hi_nib = vshrq_n_u8(x, 4);
    return neon_gf_mul_nibbles(lo_nib, hi_nib, tbl);
}
#endif

struct NeonOps {
    static constexpr const char* kName = "NEON";

    static void sfence() noexcept {}

    static void xor_buf(uint8_t* __restrict dst,
                        const uint8_t* __restrict src,
                        size_t nbytes) noexcept {
        size_t i = 0;
        for (; i + 64u <= nbytes; i += 64u) {
            const uint8x16_t s0 = vld1q_u8(src + i);
            const uint8x16_t s1 = vld1q_u8(src + i + 16);
            const uint8x16_t s2 = vld1q_u8(src + i + 32);
            const uint8x16_t s3 = vld1q_u8(src + i + 48);
            const uint8x16_t d0 = vld1q_u8(dst + i);
            const uint8x16_t d1 = vld1q_u8(dst + i + 16);
            const uint8x16_t d2 = vld1q_u8(dst + i + 32);
            const uint8x16_t d3 = vld1q_u8(dst + i + 48);
            vst1q_u8(dst + i, veorq_u8(d0, s0));
            vst1q_u8(dst + i + 16, veorq_u8(d1, s1));
            vst1q_u8(dst + i + 32, veorq_u8(d2, s2));
            vst1q_u8(dst + i + 48, veorq_u8(d3, s3));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            vst1q_u8(dst + i, veorq_u8(vld1q_u8(dst + i), vld1q_u8(src + i)));
        }
        for (; i < nbytes; ++i) {
            dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
        }
    }

    static void scale_buf(uint8_t* dst,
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
        const NeonTbl tbl = neon_load_tbl(kSplitNibbleTbl.lo[c], kSplitNibbleTbl.hi[c]);
        [[maybe_unused]] const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        size_t i = 0;
        for (; i + 32u <= nbytes; i += 32u) {
            const uint8x16_t v0 = vld1q_u8(src + i);
            const uint8x16_t v1 = vld1q_u8(src + i + 16);
            vst1q_u8(dst + i, neon_gf_mul_vec(v0, tbl, mask_0f));
            vst1q_u8(dst + i + 16, neon_gf_mul_vec(v1, tbl, mask_0f));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            vst1q_u8(dst + i, neon_gf_mul_vec(vld1q_u8(src + i), tbl, mask_0f));
        }
        for (; i < nbytes; ++i) {
            const uint8_t x = src[i];
            dst[i] = static_cast<uint8_t>(kSplitNibbleTbl.lo[c][x & 0x0F] ^ kSplitNibbleTbl.hi[c][x >> 4]);
        }
    }

    static void scale_xor_buf(uint8_t* __restrict dst,
                              const uint8_t* __restrict src,
                              size_t nbytes,
                              uint8_t c) noexcept {
        if (c == 0u) return;
        if (c == 1u) {
            xor_buf(dst, src, nbytes);
            return;
        }
        const NeonTbl tbl = neon_load_tbl(kSplitNibbleTbl.lo[c], kSplitNibbleTbl.hi[c]);
        [[maybe_unused]] const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        size_t i = 0;
        for (; i + 32u <= nbytes; i += 32u) {
            const uint8x16_t s0 = vld1q_u8(src + i);
            const uint8x16_t s1 = vld1q_u8(src + i + 16);
            const uint8x16_t d0 = vld1q_u8(dst + i);
            const uint8x16_t d1 = vld1q_u8(dst + i + 16);
            vst1q_u8(dst + i, veorq_u8(d0, neon_gf_mul_vec(s0, tbl, mask_0f)));
            vst1q_u8(dst + i + 16, veorq_u8(d1, neon_gf_mul_vec(s1, tbl, mask_0f)));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            vst1q_u8(dst + i, veorq_u8(vld1q_u8(dst + i), neon_gf_mul_vec(vld1q_u8(src + i), tbl, mask_0f)));
        }
        for (; i < nbytes; ++i) {
            const uint8_t x = src[i];
            dst[i] = static_cast<uint8_t>(
                dst[i] ^ kSplitNibbleTbl.lo[c][x & 0x0F] ^ kSplitNibbleTbl.hi[c][x >> 4]);
        }
    }

    static void affine_inplace(uint8_t* __restrict buf,
                               uint64_t mat,
                               size_t nbytes) noexcept {
        if (mat == 0x0102040810204080ULL) return;
        alignas(16) uint8_t lo[16], hi[16];
        build_affine_nibble_tables(mat, lo, hi);
        const NeonTbl tbl = neon_load_tbl(lo, hi);
        [[maybe_unused]] const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        size_t i = 0;
        for (; i + 32u <= nbytes; i += 32u) {
            const uint8x16_t v0 = vld1q_u8(buf + i);
            const uint8x16_t v1 = vld1q_u8(buf + i + 16);
            vst1q_u8(buf + i, neon_gf_mul_vec(v0, tbl, mask_0f));
            vst1q_u8(buf + i + 16, neon_gf_mul_vec(v1, tbl, mask_0f));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            vst1q_u8(buf + i, neon_gf_mul_vec(vld1q_u8(buf + i), tbl, mask_0f));
        }
        for (; i < nbytes; ++i) {
            const uint8_t x = buf[i];
            buf[i] = static_cast<uint8_t>(lo[x & 0x0F] ^ hi[x >> 4]);
        }
    }

    static void gf8_r2_fwd(uint8_t* __restrict x,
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
                const uint8x16_t a0 = vld1q_u8(x + i);
                const uint8x16_t b0 = vld1q_u8(y + i);
                const uint8x16_t a1 = vld1q_u8(x + i + 16);
                const uint8x16_t b1 = vld1q_u8(y + i + 16);
                vst1q_u8(x + i, veorq_u8(a0, b0));
                vst1q_u8(y + i, a0);
                vst1q_u8(x + i + 16, veorq_u8(a1, b1));
                vst1q_u8(y + i + 16, a1);
            }
            for (; i + 16u <= nbytes; i += 16u) {
                const uint8x16_t a0 = vld1q_u8(x + i);
                const uint8x16_t b0 = vld1q_u8(y + i);
                vst1q_u8(x + i, veorq_u8(a0, b0));
                vst1q_u8(y + i, a0);
            }
            for (; i < nbytes; ++i) {
                const uint8_t a = x[i];
                x[i] = static_cast<uint8_t>(a ^ y[i]);
                y[i] = a;
            }
            return;
        }
        const NeonTbl tbl = neon_load_tbl(kSplitNibbleTbl.lo[w], kSplitNibbleTbl.hi[w]);
        [[maybe_unused]] const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        size_t i = 0;
        for (; i + 32u <= nbytes; i += 32u) {
            const uint8x16_t a0 = vld1q_u8(x + i);
            const uint8x16_t b0 = vld1q_u8(y + i);
            const uint8x16_t a1 = vld1q_u8(x + i + 16);
            const uint8x16_t b1 = vld1q_u8(y + i + 16);
            const uint8x16_t nx0 = veorq_u8(a0, neon_gf_mul_vec(b0, tbl, mask_0f));
            const uint8x16_t nx1 = veorq_u8(a1, neon_gf_mul_vec(b1, tbl, mask_0f));
            vst1q_u8(x + i, nx0);
            vst1q_u8(y + i, veorq_u8(nx0, b0));
            vst1q_u8(x + i + 16, nx1);
            vst1q_u8(y + i + 16, veorq_u8(nx1, b1));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const uint8x16_t a0 = vld1q_u8(x + i);
            const uint8x16_t b0 = vld1q_u8(y + i);
            const uint8x16_t nx0 = veorq_u8(a0, neon_gf_mul_vec(b0, tbl, mask_0f));
            vst1q_u8(x + i, nx0);
            vst1q_u8(y + i, veorq_u8(nx0, b0));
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

    static void gf8_r2_inv(uint8_t* __restrict x,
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
                const uint8x16_t a0 = vld1q_u8(x + i);
                const uint8x16_t b0 = vld1q_u8(y + i);
                const uint8x16_t a1 = vld1q_u8(x + i + 16);
                const uint8x16_t b1 = vld1q_u8(y + i + 16);
                vst1q_u8(x + i, b0);
                vst1q_u8(y + i, veorq_u8(a0, b0));
                vst1q_u8(x + i + 16, b1);
                vst1q_u8(y + i + 16, veorq_u8(a1, b1));
            }
            for (; i + 16u <= nbytes; i += 16u) {
                const uint8x16_t a0 = vld1q_u8(x + i);
                const uint8x16_t b0 = vld1q_u8(y + i);
                vst1q_u8(x + i, b0);
                vst1q_u8(y + i, veorq_u8(a0, b0));
            }
            for (; i < nbytes; ++i) {
                const uint8_t a = x[i];
                const uint8_t b = y[i];
                x[i] = b;
                y[i] = static_cast<uint8_t>(a ^ b);
            }
            return;
        }
        const NeonTbl tbl = neon_load_tbl(kSplitNibbleTbl.lo[w], kSplitNibbleTbl.hi[w]);
        [[maybe_unused]] const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        size_t i = 0;
        for (; i + 32u <= nbytes; i += 32u) {
            const uint8x16_t a0 = vld1q_u8(x + i);
            const uint8x16_t b0 = vld1q_u8(y + i);
            const uint8x16_t a1 = vld1q_u8(x + i + 16);
            const uint8x16_t b1 = vld1q_u8(y + i + 16);
            const uint8x16_t ny0 = veorq_u8(a0, b0);
            const uint8x16_t ny1 = veorq_u8(a1, b1);
            vst1q_u8(y + i, ny0);
            vst1q_u8(x + i, veorq_u8(a0, neon_gf_mul_vec(ny0, tbl, mask_0f)));
            vst1q_u8(y + i + 16, ny1);
            vst1q_u8(x + i + 16, veorq_u8(a1, neon_gf_mul_vec(ny1, tbl, mask_0f)));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const uint8x16_t a0 = vld1q_u8(x + i);
            const uint8x16_t b0 = vld1q_u8(y + i);
            const uint8x16_t ny0 = veorq_u8(a0, b0);
            vst1q_u8(y + i, ny0);
            vst1q_u8(x + i, veorq_u8(a0, neon_gf_mul_vec(ny0, tbl, mask_0f)));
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
    static void gf8_matmul_4out_t(uint8_t* const* __restrict dsts,
                                  const uint8_t* const* __restrict srcs,
                                  uint32_t num_src,
                                  const uint8_t* __restrict row_major_mat,
                                  bool col0_is_ones,
                                  size_t offset,
                                  size_t len) noexcept {
        [[maybe_unused]] const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        const uint32_t j_start = col0_is_ones ? 1u : 0u;
        size_t pos = 0;
        for (; pos + 16u <= len; pos += 16u) {
            const size_t cur = offset + pos;
            uint8x16_t acc[Rows];
            if (col0_is_ones) {
                const uint8x16_t s0 = vld1q_u8(srcs[0] + cur);
                for (int r = 0; r < Rows; ++r) acc[r] = s0;
            } else {
                const uint8x16_t z = vdupq_n_u8(0);
                for (int r = 0; r < Rows; ++r) acc[r] = z;
            }
            for (uint32_t j = j_start; j < num_src; ++j) {
                const uint8x16_t x = vld1q_u8(srcs[j] + cur);
                if constexpr (Row0Ones) {
                    acc[0] = veorq_u8(acc[0], x);
                }
                if constexpr (!Row0Ones || Rows > 1) {
                    const uint8x16_t lo_nib = vandq_u8(x, mask_0f);
                    const uint8x16_t hi_nib = vshrq_n_u8(x, 4);
                    for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                        const uint8_t c = row_major_mat[static_cast<size_t>(r) * num_src + j];
                        const NeonTbl tbl = neon_load_tbl(kSplitNibbleTbl.lo[c], kSplitNibbleTbl.hi[c]);
                        acc[r] = veorq_u8(acc[r], neon_gf_mul_nibbles(lo_nib, hi_nib, tbl));
                    }
                }
            }
            for (int r = 0; r < Rows; ++r) {
                vst1q_u8(dsts[r] + cur, acc[r]);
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

    static void tower_scale_planar_general(uint8_t* dst, const uint8_t* src,
                                           uint8_t k0, uint8_t k1, uint8_t k2,
                                           size_t bytes) noexcept {
        const NeonTbl t0 = neon_load_tbl(kSplitNibbleTbl.lo[k0], kSplitNibbleTbl.hi[k0]);
        const NeonTbl t1 = neon_load_tbl(kSplitNibbleTbl.lo[k1], kSplitNibbleTbl.hi[k1]);
        const NeonTbl t2 = neon_load_tbl(kSplitNibbleTbl.lo[k2], kSplitNibbleTbl.hi[k2]);
        [[maybe_unused]] const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0; lane < 32u; lane += 16u) {
                const uint8x16_t a0 = vld1q_u8(src + off + lane);
                const uint8x16_t lo_a = vandq_u8(a0, mask_0f);
                const uint8x16_t hi_a = vshrq_n_u8(a0, 4);
                const uint8x16_t p0 = neon_gf_mul_nibbles(lo_a, hi_a, t0);
                const uint8x16_t a1 = vld1q_u8(src + off + 32u + lane);
                const uint8x16_t lo_b = vandq_u8(a1, mask_0f);
                const uint8x16_t hi_b = vshrq_n_u8(a1, 4);
                const uint8x16_t p1 = neon_gf_mul_nibbles(lo_b, hi_b, t1);
                vst1q_u8(dst + off + lane, veorq_u8(p0, p1));
                const uint8x16_t lo_s = veorq_u8(lo_a, lo_b);
                const uint8x16_t hi_s = veorq_u8(hi_a, hi_b);
                const uint8x16_t p2 = neon_gf_mul_nibbles(lo_s, hi_s, t2);
                vst1q_u8(dst + off + 32u + lane, veorq_u8(p0, p2));
            }
        }
    }

    static void tower_scale_xor_planar_general(uint8_t* __restrict dst,
                                               const uint8_t* __restrict src,
                                               uint8_t k0, uint8_t k1, uint8_t k2,
                                               size_t bytes) noexcept {
        const NeonTbl t0 = neon_load_tbl(kSplitNibbleTbl.lo[k0], kSplitNibbleTbl.hi[k0]);
        const NeonTbl t1 = neon_load_tbl(kSplitNibbleTbl.lo[k1], kSplitNibbleTbl.hi[k1]);
        const NeonTbl t2 = neon_load_tbl(kSplitNibbleTbl.lo[k2], kSplitNibbleTbl.hi[k2]);
        [[maybe_unused]] const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0; lane < 32u; lane += 16u) {
                const uint8x16_t a0 = vld1q_u8(src + off + lane);
                const uint8x16_t lo_a = vandq_u8(a0, mask_0f);
                const uint8x16_t hi_a = vshrq_n_u8(a0, 4);
                const uint8x16_t p0 = neon_gf_mul_nibbles(lo_a, hi_a, t0);
                const uint8x16_t a1 = vld1q_u8(src + off + 32u + lane);
                const uint8x16_t lo_b = vandq_u8(a1, mask_0f);
                const uint8x16_t hi_b = vshrq_n_u8(a1, 4);
                const uint8x16_t p1 = neon_gf_mul_nibbles(lo_b, hi_b, t1);
                const uint8x16_t d0 = vld1q_u8(dst + off + lane);
                vst1q_u8(dst + off + lane, veorq_u8(d0, veorq_u8(p0, p1)));
                const uint8x16_t lo_s = veorq_u8(lo_a, lo_b);
                const uint8x16_t hi_s = veorq_u8(hi_a, hi_b);
                const uint8x16_t p2 = neon_gf_mul_nibbles(lo_s, hi_s, t2);
                const uint8x16_t d1 = vld1q_u8(dst + off + 32u + lane);
                vst1q_u8(dst + off + 32u + lane, veorq_u8(d1, veorq_u8(p0, p2)));
            }
        }
    }

    static CHEETAH_FORCE_INLINE uint8_t neon_h_or_u8(uint8x16_t v) noexcept {
        const uint8x8_t p = vorr_u8(vget_low_u8(v), vget_high_u8(v));
        uint8_t tmp[8];
        vst1_u8(tmp, p);
        return static_cast<uint8_t>(tmp[0] | tmp[1] | tmp[2] | tmp[3] |
                                    tmp[4] | tmp[5] | tmp[6] | tmp[7]);
    }

    static uint8_t or_reduce(const uint8_t* __restrict buf, size_t nbytes) noexcept {
        uint8x16_t a0 = vdupq_n_u8(0u);
        uint8x16_t a1 = vdupq_n_u8(0u);
        size_t i = 0u;
        for (; i + 64u <= nbytes; i += 64u) {
            a0 = vorrq_u8(a0, vorrq_u8(vld1q_u8(buf + i), vld1q_u8(buf + i + 32u)));
            a1 = vorrq_u8(a1, vorrq_u8(vld1q_u8(buf + i + 16u), vld1q_u8(buf + i + 48u)));
        }
        for (; i + 16u <= nbytes; i += 16u) a0 = vorrq_u8(a0, vld1q_u8(buf + i));
        uint8_t out = neon_h_or_u8(vorrq_u8(a0, a1));
        for (; i < nbytes; ++i) out = static_cast<uint8_t>(out | buf[i]);
        return out;
    }

    static uint8_t xor_and_or_reduce(uint8_t* __restrict dst,
                                     const uint8_t* __restrict src,
                                     size_t nbytes) noexcept {
        if (src == nullptr) return or_reduce(dst, nbytes);
        uint8x16_t a0 = vdupq_n_u8(0u);
        uint8x16_t a1 = vdupq_n_u8(0u);
        size_t i = 0u;
        for (; i + 32u <= nbytes; i += 32u) {
            const uint8x16_t r0 = veorq_u8(vld1q_u8(dst + i), vld1q_u8(src + i));
            const uint8x16_t r1 = veorq_u8(vld1q_u8(dst + i + 16u), vld1q_u8(src + i + 16u));
            vst1q_u8(dst + i, r0);
            vst1q_u8(dst + i + 16u, r1);
            a0 = vorrq_u8(a0, r0);
            a1 = vorrq_u8(a1, r1);
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const uint8x16_t r0 = veorq_u8(vld1q_u8(dst + i), vld1q_u8(src + i));
            vst1q_u8(dst + i, r0);
            a0 = vorrq_u8(a0, r0);
        }
        uint8_t out = neon_h_or_u8(vorrq_u8(a0, a1));
        for (; i < nbytes; ++i) {
            const uint8_t r = static_cast<uint8_t>(dst[i] ^ src[i]);
            dst[i] = r;
            out = static_cast<uint8_t>(out | r);
        }
        return out;
    }

    static uint8_t xor_cmp_or_reduce(const uint8_t* __restrict a,
                                     const uint8_t* __restrict b,
                                     size_t nbytes) noexcept {
        uint8x16_t a0 = vdupq_n_u8(0u);
        uint8x16_t a1 = vdupq_n_u8(0u);
        size_t i = 0u;
        for (; i + 32u <= nbytes; i += 32u) {
            a0 = vorrq_u8(a0, veorq_u8(vld1q_u8(a + i), vld1q_u8(b + i)));
            a1 = vorrq_u8(a1, veorq_u8(vld1q_u8(a + i + 16u), vld1q_u8(b + i + 16u)));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            a0 = vorrq_u8(a0, veorq_u8(vld1q_u8(a + i), vld1q_u8(b + i)));
        }
        uint8_t out = neon_h_or_u8(vorrq_u8(a0, a1));
        for (; i < nbytes; ++i) out = static_cast<uint8_t>(out | static_cast<uint8_t>(a[i] ^ b[i]));
        return out;
    }

    static void xor3_buf(uint8_t* __restrict dst,
                         const uint8_t* __restrict a,
                         const uint8_t* __restrict b,
                         size_t nbytes) noexcept {
        size_t i = 0u;
        for (; i + 64u <= nbytes; i += 64u) {
            vst1q_u8(dst + i, veorq_u8(vld1q_u8(a + i), vld1q_u8(b + i)));
            vst1q_u8(dst + i + 16u, veorq_u8(vld1q_u8(a + i + 16u), vld1q_u8(b + i + 16u)));
            vst1q_u8(dst + i + 32u, veorq_u8(vld1q_u8(a + i + 32u), vld1q_u8(b + i + 32u)));
            vst1q_u8(dst + i + 48u, veorq_u8(vld1q_u8(a + i + 48u), vld1q_u8(b + i + 48u)));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            vst1q_u8(dst + i, veorq_u8(vld1q_u8(a + i), vld1q_u8(b + i)));
        }
        for (; i < nbytes; ++i) dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }
};

}  // namespace
