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

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_vec(
    uint8x16_t x, NeonTbl tbl, uint8x16_t mask_0f) noexcept {
    const uint8x16_t lo_nib = vandq_u8(x, mask_0f);
    const uint8x16_t hi_nib = vshrq_n_u8(x, 4);
    return veorq_u8(vqtbl1q_u8(tbl.lo, lo_nib), vqtbl1q_u8(tbl.hi, hi_nib));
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

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_vec(
    uint8x16_t x, NeonTbl tbl, uint8x16_t mask_0f) noexcept {
    const uint8x16_t lo_nib = vandq_u8(x, mask_0f);
    const uint8x16_t hi_nib = vshrq_n_u8(x, 4);
    const uint8x8_t r0 = veor_u8(vtbl2_u8(tbl.lo, vget_low_u8(lo_nib)),
                                 vtbl2_u8(tbl.hi, vget_low_u8(hi_nib)));
    const uint8x8_t r1 = veor_u8(vtbl2_u8(tbl.lo, vget_high_u8(lo_nib)),
                                 vtbl2_u8(tbl.hi, vget_high_u8(hi_nib)));
    return vcombine_u8(r0, r1);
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
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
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
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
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
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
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
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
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
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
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

    static void tower_scale_planar_general(uint8_t* dst, const uint8_t* src,
                                           uint8_t k0, uint8_t k1, uint8_t k2,
                                           size_t bytes) noexcept {
        const NeonTbl t0 = neon_load_tbl(kSplitNibbleTbl.lo[k0], kSplitNibbleTbl.hi[k0]);
        const NeonTbl t1 = neon_load_tbl(kSplitNibbleTbl.lo[k1], kSplitNibbleTbl.hi[k1]);
        const NeonTbl t2 = neon_load_tbl(kSplitNibbleTbl.lo[k2], kSplitNibbleTbl.hi[k2]);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0; lane < 32u; lane += 16u) {
                const uint8x16_t a0 = vld1q_u8(src + off + lane);
                const uint8x16_t a1 = vld1q_u8(src + off + 32u + lane);
                const uint8x16_t s = veorq_u8(a0, a1);
                const uint8x16_t p0 = neon_gf_mul_vec(a0, t0, mask_0f);
                const uint8x16_t p1 = neon_gf_mul_vec(a1, t1, mask_0f);
                const uint8x16_t p2 = neon_gf_mul_vec(s, t2, mask_0f);
                vst1q_u8(dst + off + lane, veorq_u8(p0, p1));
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
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0; lane < 32u; lane += 16u) {
                const uint8x16_t a0 = vld1q_u8(src + off + lane);
                const uint8x16_t a1 = vld1q_u8(src + off + 32u + lane);
                const uint8x16_t s = veorq_u8(a0, a1);
                const uint8x16_t p0 = neon_gf_mul_vec(a0, t0, mask_0f);
                const uint8x16_t p1 = neon_gf_mul_vec(a1, t1, mask_0f);
                const uint8x16_t p2 = neon_gf_mul_vec(s, t2, mask_0f);
                const uint8x16_t d0 = vld1q_u8(dst + off + lane);
                const uint8x16_t d1 = vld1q_u8(dst + off + 32u + lane);
                vst1q_u8(dst + off + lane, veorq_u8(d0, veorq_u8(p0, p1)));
                vst1q_u8(dst + off + 32u + lane, veorq_u8(d1, veorq_u8(p0, p2)));
            }
        }
    }
};

}  // namespace
