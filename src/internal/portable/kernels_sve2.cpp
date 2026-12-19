// Isolated ARM64 SVE2 + FEAT_SHA3 VLA leaf kernels (Neoverse-V2 / Graviton 4 / Cortex-X4+).
// Dispatched at runtime ONLY when AT_HWCAP (ASIMD + SHA3 + SVE) and AT_HWCAP2 (SVE2)
// are all reported by the OS. Baseline kernels_neon.cpp remains strict ARMv8.0-A.
// ZERO STL headers -> ZERO COMDAT symbol poisoning!

#if defined(__aarch64__)

#undef CHEETAH_BASELINE_ARMV80_ONLY
#if !defined(__ARM_FEATURE_SVE2) || !defined(__ARM_FEATURE_SHA3)
# error "kernels_sve2.cpp must be compiled with -march=armv8-a+sve2+sha3"
#endif

#include <arm_sve.h>

#if defined(__ARM_FEATURE_SVE_BITS) && (__ARM_FEATURE_SVE_BITS != 0)
# error "kernels_sve2.cpp requires scalable VLA SVE (-msve-vector-bits=scalable); fixed __ARM_FEATURE_SVE_BITS breaks 128-bit SVE2 CPUs"
#endif

#define CHEETAH_PK_IMPL_NEON 1
#define CHEETAH_NEON_OPS_STRUCT_NAME NeonSve2BaseOps
#include "vec_ops_neon.hpp"

namespace {

struct Sve2Ops : NeonSve2BaseOps {
    CHEETAH_NOINLINE static void xor_buf(uint8_t* __restrict dst,
                                         const uint8_t* __restrict src,
                                         size_t nbytes) noexcept {
        const size_t vl = svcntb();
        if (vl <= 16u) {
            NeonSve2BaseOps::xor_buf(dst, src, nbytes);
            return;
        }
        const svbool_t pt = svptrue_b8();
        const size_t vl4 = vl * 4u;
        size_t i = 0u;
        for (; i + vl4 <= nbytes; i += vl4) {
            const svuint8_t s0 = svld1_u8(pt, src + i);
            const svuint8_t s1 = svld1_u8(pt, src + i + vl);
            const svuint8_t s2 = svld1_u8(pt, src + i + 2u * vl);
            const svuint8_t s3 = svld1_u8(pt, src + i + 3u * vl);
            const svuint8_t d0 = svld1_u8(pt, dst + i);
            const svuint8_t d1 = svld1_u8(pt, dst + i + vl);
            const svuint8_t d2 = svld1_u8(pt, dst + i + 2u * vl);
            const svuint8_t d3 = svld1_u8(pt, dst + i + 3u * vl);
            svst1_u8(pt, dst + i, sveor_u8_x(pt, d0, s0));
            svst1_u8(pt, dst + i + vl, sveor_u8_x(pt, d1, s1));
            svst1_u8(pt, dst + i + 2u * vl, sveor_u8_x(pt, d2, s2));
            svst1_u8(pt, dst + i + 3u * vl, sveor_u8_x(pt, d3, s3));
        }
        while (i < nbytes) {
            const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
            svst1_u8(pg, dst + i, sveor_u8_x(pg, svld1_u8(pg, dst + i), svld1_u8(pg, src + i)));
            i += vl;
        }
    }

    CHEETAH_NOINLINE static void xor3_buf(uint8_t* __restrict dst,
                                          const uint8_t* __restrict a,
                                          const uint8_t* __restrict b,
                                          size_t nbytes) noexcept {
        const size_t vl = svcntb();
        if (vl <= 16u) {
            NeonSve2BaseOps::xor3_buf(dst, a, b, nbytes);
            return;
        }
        const svbool_t pt = svptrue_b8();
        const size_t vl4 = vl * 4u;
        size_t i = 0u;
        for (; i + vl4 <= nbytes; i += vl4) {
            svst1_u8(pt, dst + i, sveor_u8_x(pt, svld1_u8(pt, a + i), svld1_u8(pt, b + i)));
            svst1_u8(pt, dst + i + vl, sveor_u8_x(pt, svld1_u8(pt, a + i + vl), svld1_u8(pt, b + i + vl)));
            svst1_u8(pt, dst + i + 2u * vl, sveor_u8_x(pt, svld1_u8(pt, a + i + 2u * vl), svld1_u8(pt, b + i + 2u * vl)));
            svst1_u8(pt, dst + i + 3u * vl, sveor_u8_x(pt, svld1_u8(pt, a + i + 3u * vl), svld1_u8(pt, b + i + 3u * vl)));
        }
        while (i < nbytes) {
            const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
            svst1_u8(pg, dst + i, sveor_u8_x(pg, svld1_u8(pg, a + i), svld1_u8(pg, b + i)));
            i += vl;
        }
    }

    CHEETAH_NOINLINE static uint8_t or_reduce(const uint8_t* __restrict buf, size_t nbytes) noexcept {
        const size_t vl = svcntb();
        if (vl <= 16u) return NeonSve2BaseOps::or_reduce(buf, nbytes);
        const svbool_t pt = svptrue_b8();
        const size_t vl4 = vl * 4u;
        svuint8_t a0 = svdup_n_u8(0u);
        svuint8_t a1 = svdup_n_u8(0u);
        size_t i = 0u;
        for (; i + vl4 <= nbytes; i += vl4) {
            a0 = svorr_u8_x(pt, a0, svorr_u8_x(pt, svld1_u8(pt, buf + i), svld1_u8(pt, buf + i + 2u * vl)));
            a1 = svorr_u8_x(pt, a1, svorr_u8_x(pt, svld1_u8(pt, buf + i + vl), svld1_u8(pt, buf + i + 3u * vl)));
        }
        a0 = svorr_u8_x(pt, a0, a1);
        while (i < nbytes) {
            const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
            a0 = svorr_u8_m(pg, a0, svld1_u8(pg, buf + i));
            i += vl;
        }
        return svorv_u8(pt, a0);
    }

    CHEETAH_NOINLINE static uint8_t xor_and_or_reduce(uint8_t* __restrict dst,
                                                      const uint8_t* __restrict src,
                                                      size_t nbytes) noexcept {
        if (src == nullptr) return or_reduce(dst, nbytes);
        const size_t vl = svcntb();
        if (vl <= 16u) return NeonSve2BaseOps::xor_and_or_reduce(dst, src, nbytes);
        const svbool_t pt = svptrue_b8();
        const size_t vl2 = vl * 2u;
        svuint8_t a0 = svdup_n_u8(0u);
        svuint8_t a1 = svdup_n_u8(0u);
        size_t i = 0u;
        for (; i + vl2 <= nbytes; i += vl2) {
            const svuint8_t r0 = sveor_u8_x(pt, svld1_u8(pt, dst + i), svld1_u8(pt, src + i));
            const svuint8_t r1 = sveor_u8_x(pt, svld1_u8(pt, dst + i + vl), svld1_u8(pt, src + i + vl));
            svst1_u8(pt, dst + i, r0);
            svst1_u8(pt, dst + i + vl, r1);
            a0 = svorr_u8_x(pt, a0, r0);
            a1 = svorr_u8_x(pt, a1, r1);
        }
        a0 = svorr_u8_x(pt, a0, a1);
        while (i < nbytes) {
            const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
            const svuint8_t r0 = sveor_u8_x(pg, svld1_u8(pg, dst + i), svld1_u8(pg, src + i));
            svst1_u8(pg, dst + i, r0);
            a0 = svorr_u8_m(pg, a0, r0);
            i += vl;
        }
        return svorv_u8(pt, a0);
    }

    CHEETAH_NOINLINE static uint8_t xor_cmp_or_reduce(const uint8_t* __restrict a,
                                                      const uint8_t* __restrict b,
                                                      size_t nbytes) noexcept {
        const size_t vl = svcntb();
        if (vl <= 16u) return NeonSve2BaseOps::xor_cmp_or_reduce(a, b, nbytes);
        const svbool_t pt = svptrue_b8();
        const size_t vl2 = vl * 2u;
        svuint8_t a0 = svdup_n_u8(0u);
        svuint8_t a1 = svdup_n_u8(0u);
        size_t i = 0u;
        for (; i + vl2 <= nbytes; i += vl2) {
            a0 = svorr_u8_x(pt, a0, sveor_u8_x(pt, svld1_u8(pt, a + i), svld1_u8(pt, b + i)));
            a1 = svorr_u8_x(pt, a1, sveor_u8_x(pt, svld1_u8(pt, a + i + vl), svld1_u8(pt, b + i + vl)));
        }
        a0 = svorr_u8_x(pt, a0, a1);
        while (i < nbytes) {
            const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
            a0 = svorr_u8_m(pg, a0, sveor_u8_x(pg, svld1_u8(pg, a + i), svld1_u8(pg, b + i)));
            i += vl;
        }
        return svorv_u8(pt, a0);
    }

    CHEETAH_NOINLINE static void scale_buf(uint8_t* dst,
                                           const uint8_t* src,
                                           size_t nbytes,
                                           uint8_t c) noexcept {
        if (nbytes == 0u) return;
        if (c == 0u) { std::memset(dst, 0, nbytes); return; }
        if (c == 1u) { if (dst != src) std::memcpy(dst, src, nbytes); return; }
        const size_t vl = svcntb();
        if (vl <= 16u) {
            NeonSve2BaseOps::scale_buf(dst, src, nbytes, c);
            return;
        }
        const svbool_t pt = svptrue_b8();
        const NibblePair& p = kNibblePairTbl.entry[c];
        const svuint8_t tlo = svld1rq_u8(pt, p.lo);
        const svuint8_t thi = svld1rq_u8(pt, p.hi);
        const size_t vl2 = vl * 2u;
        size_t i = 0u;
        for (; i + vl2 <= nbytes; i += vl2) {
            const svuint8_t v0 = svld1_u8(pt, src + i);
            const svuint8_t v1 = svld1_u8(pt, src + i + vl);
            const svuint8_t r0 = sveor_u8_x(pt, svtbl_u8(tlo, svand_n_u8_x(pt, v0, 0x0Fu)),
                                                svtbl_u8(thi, svlsr_n_u8_x(pt, v0, 4u)));
            const svuint8_t r1 = sveor_u8_x(pt, svtbl_u8(tlo, svand_n_u8_x(pt, v1, 0x0Fu)),
                                                svtbl_u8(thi, svlsr_n_u8_x(pt, v1, 4u)));
            svst1_u8(pt, dst + i, r0);
            svst1_u8(pt, dst + i + vl, r1);
        }
        while (i < nbytes) {
            const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
            const svuint8_t v0 = svld1_u8(pg, src + i);
            const svuint8_t r0 = sveor_u8_x(pt, svtbl_u8(tlo, svand_n_u8_x(pt, v0, 0x0Fu)),
                                                svtbl_u8(thi, svlsr_n_u8_x(pt, v0, 4u)));
            svst1_u8(pg, dst + i, r0);
            i += vl;
        }
    }

    CHEETAH_NOINLINE static void scale_xor_buf(uint8_t* __restrict dst,
                                               const uint8_t* __restrict src,
                                               size_t nbytes,
                                               uint8_t c) noexcept {
        if (c == 0u || nbytes == 0u) return;
        if (c == 1u) { xor_buf(dst, src, nbytes); return; }
        const size_t vl = svcntb();
        if (vl <= 16u) {
            NeonSve2BaseOps::scale_xor_buf(dst, src, nbytes, c);
            return;
        }
        const svbool_t pt = svptrue_b8();
        const NibblePair& p = kNibblePairTbl.entry[c];
        const svuint8_t tlo = svld1rq_u8(pt, p.lo);
        const svuint8_t thi = svld1rq_u8(pt, p.hi);
        const size_t vl2 = vl * 2u;
        size_t i = 0u;
        for (; i + vl2 <= nbytes; i += vl2) {
            const svuint8_t s0 = svld1_u8(pt, src + i);
            const svuint8_t s1 = svld1_u8(pt, src + i + vl);
            const svuint8_t d0 = svld1_u8(pt, dst + i);
            const svuint8_t d1 = svld1_u8(pt, dst + i + vl);
            svst1_u8(pt, dst + i,
                     sveor3_u8(d0, svtbl_u8(tlo, svand_n_u8_x(pt, s0, 0x0Fu)),
                                   svtbl_u8(thi, svlsr_n_u8_x(pt, s0, 4u))));
            svst1_u8(pt, dst + i + vl,
                     sveor3_u8(d1, svtbl_u8(tlo, svand_n_u8_x(pt, s1, 0x0Fu)),
                                   svtbl_u8(thi, svlsr_n_u8_x(pt, s1, 4u))));
        }
        while (i < nbytes) {
            const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
            const svuint8_t s0 = svld1_u8(pg, src + i);
            const svuint8_t d0 = svld1_u8(pg, dst + i);
            svst1_u8(pg, dst + i,
                     sveor3_u8(d0, svtbl_u8(tlo, svand_n_u8_x(pt, s0, 0x0Fu)),
                                   svtbl_u8(thi, svlsr_n_u8_x(pt, s0, 4u))));
            i += vl;
        }
    }

    CHEETAH_NOINLINE static void gf8_r2_fwd(uint8_t* __restrict x,
                                            uint8_t* __restrict y,
                                            size_t nbytes,
                                            uint8_t w) noexcept {
        if (nbytes == 0u) return;
        if (w == 0u) { xor_buf(y, x, nbytes); return; }
        const size_t vl = svcntb();
        if (vl <= 16u) {
            NeonSve2BaseOps::gf8_r2_fwd(x, y, nbytes, w);
            return;
        }
        const svbool_t pt = svptrue_b8();
        const size_t vl2 = vl * 2u;
        size_t i = 0u;
        if (w == 1u) {
            for (; i + vl2 <= nbytes; i += vl2) {
                const svuint8_t a0 = svld1_u8(pt, x + i);
                const svuint8_t b0 = svld1_u8(pt, y + i);
                const svuint8_t a1 = svld1_u8(pt, x + i + vl);
                const svuint8_t b1 = svld1_u8(pt, y + i + vl);
                svst1_u8(pt, x + i, sveor_u8_x(pt, a0, b0));
                svst1_u8(pt, y + i, a0);
                svst1_u8(pt, x + i + vl, sveor_u8_x(pt, a1, b1));
                svst1_u8(pt, y + i + vl, a1);
            }
            while (i < nbytes) {
                const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
                const svuint8_t a0 = svld1_u8(pg, x + i);
                const svuint8_t b0 = svld1_u8(pg, y + i);
                svst1_u8(pg, x + i, sveor_u8_x(pg, a0, b0));
                svst1_u8(pg, y + i, a0);
                i += vl;
            }
            return;
        }
        const NibblePair& p = kNibblePairTbl.entry[w];
        const svuint8_t tlo = svld1rq_u8(pt, p.lo);
        const svuint8_t thi = svld1rq_u8(pt, p.hi);
        for (; i + vl2 <= nbytes; i += vl2) {
            const svuint8_t a0 = svld1_u8(pt, x + i);
            const svuint8_t b0 = svld1_u8(pt, y + i);
            const svuint8_t a1 = svld1_u8(pt, x + i + vl);
            const svuint8_t b1 = svld1_u8(pt, y + i + vl);
            const svuint8_t nx0 = sveor3_u8(a0, svtbl_u8(tlo, svand_n_u8_x(pt, b0, 0x0Fu)),
                                                svtbl_u8(thi, svlsr_n_u8_x(pt, b0, 4u)));
            const svuint8_t nx1 = sveor3_u8(a1, svtbl_u8(tlo, svand_n_u8_x(pt, b1, 0x0Fu)),
                                                svtbl_u8(thi, svlsr_n_u8_x(pt, b1, 4u)));
            svst1_u8(pt, x + i, nx0);
            svst1_u8(pt, y + i, sveor_u8_x(pt, nx0, b0));
            svst1_u8(pt, x + i + vl, nx1);
            svst1_u8(pt, y + i + vl, sveor_u8_x(pt, nx1, b1));
        }
        while (i < nbytes) {
            const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
            const svuint8_t a0 = svld1_u8(pg, x + i);
            const svuint8_t b0 = svld1_u8(pg, y + i);
            const svuint8_t nx0 = sveor3_u8(a0, svtbl_u8(tlo, svand_n_u8_x(pt, b0, 0x0Fu)),
                                                svtbl_u8(thi, svlsr_n_u8_x(pt, b0, 4u)));
            svst1_u8(pg, x + i, nx0);
            svst1_u8(pg, y + i, sveor_u8_x(pg, nx0, b0));
            i += vl;
        }
    }

    CHEETAH_NOINLINE static void gf8_r2_inv(uint8_t* __restrict x,
                                            uint8_t* __restrict y,
                                            size_t nbytes,
                                            uint8_t w) noexcept {
        if (nbytes == 0u) return;
        if (w == 0u) { xor_buf(y, x, nbytes); return; }
        const size_t vl = svcntb();
        if (vl <= 16u) {
            NeonSve2BaseOps::gf8_r2_inv(x, y, nbytes, w);
            return;
        }
        const svbool_t pt = svptrue_b8();
        const size_t vl2 = vl * 2u;
        size_t i = 0u;
        if (w == 1u) {
            for (; i + vl2 <= nbytes; i += vl2) {
                const svuint8_t a0 = svld1_u8(pt, x + i);
                const svuint8_t b0 = svld1_u8(pt, y + i);
                const svuint8_t a1 = svld1_u8(pt, x + i + vl);
                const svuint8_t b1 = svld1_u8(pt, y + i + vl);
                svst1_u8(pt, x + i, b0);
                svst1_u8(pt, y + i, sveor_u8_x(pt, a0, b0));
                svst1_u8(pt, x + i + vl, b1);
                svst1_u8(pt, y + i + vl, sveor_u8_x(pt, a1, b1));
            }
            while (i < nbytes) {
                const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
                const svuint8_t a0 = svld1_u8(pg, x + i);
                const svuint8_t b0 = svld1_u8(pg, y + i);
                svst1_u8(pg, x + i, b0);
                svst1_u8(pg, y + i, sveor_u8_x(pg, a0, b0));
                i += vl;
            }
            return;
        }
        const NibblePair& p = kNibblePairTbl.entry[w];
        const svuint8_t tlo = svld1rq_u8(pt, p.lo);
        const svuint8_t thi = svld1rq_u8(pt, p.hi);
        for (; i + vl2 <= nbytes; i += vl2) {
            const svuint8_t a0 = svld1_u8(pt, x + i);
            const svuint8_t b0 = svld1_u8(pt, y + i);
            const svuint8_t a1 = svld1_u8(pt, x + i + vl);
            const svuint8_t b1 = svld1_u8(pt, y + i + vl);
            const svuint8_t ny0 = sveor_u8_x(pt, a0, b0);
            const svuint8_t ny1 = sveor_u8_x(pt, a1, b1);
            svst1_u8(pt, y + i, ny0);
            svst1_u8(pt, x + i,
                     sveor3_u8(a0, svtbl_u8(tlo, svand_n_u8_x(pt, ny0, 0x0Fu)),
                                   svtbl_u8(thi, svlsr_n_u8_x(pt, ny0, 4u))));
            svst1_u8(pt, y + i + vl, ny1);
            svst1_u8(pt, x + i + vl,
                     sveor3_u8(a1, svtbl_u8(tlo, svand_n_u8_x(pt, ny1, 0x0Fu)),
                                   svtbl_u8(thi, svlsr_n_u8_x(pt, ny1, 4u))));
        }
        while (i < nbytes) {
            const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
            const svuint8_t a0 = svld1_u8(pg, x + i);
            const svuint8_t b0 = svld1_u8(pg, y + i);
            const svuint8_t ny0 = sveor_u8_x(pg, a0, b0);
            svst1_u8(pg, y + i, ny0);
            svst1_u8(pg, x + i,
                     sveor3_u8(a0, svtbl_u8(tlo, svand_n_u8_x(pt, ny0, 0x0Fu)),
                                   svtbl_u8(thi, svlsr_n_u8_x(pt, ny0, 4u))));
            i += vl;
        }
    }

    // Wide-SVE2 (VL >= 256-bit) VLA 4-row matmul & RMW MAC; on 128-bit VL (Neoverse-V2),
    // dispatches directly to register-unrolled 64B/32B NeonSve2BaseOps (+sha3 EOR3) with
    // zero predicate management overhead.
    template <int Rows, bool Row0Ones, bool Rmw>
    CHEETAH_NOINLINE static void sve2_wide_gf8_matmul_4out_t(uint8_t* const* __restrict dsts,
                                                             const uint8_t* const* __restrict srcs,
                                                             uint32_t num_src,
                                                             const uint8_t* __restrict row_major_mat,
                                                             bool col0_is_ones,
                                                             size_t offset,
                                                             size_t len) noexcept {
        const svbool_t pt = svptrue_b8();
        const size_t vl = svcntb();
        const size_t vl2 = vl * 2u;
        const uint32_t j_start = (!Rmw && col0_is_ones) ? 1u : 0u;
        const uint8_t* m0 = row_major_mat;
        [[maybe_unused]] const uint8_t* m1 = (Rows >= 2) ? (row_major_mat + num_src) : nullptr;
        [[maybe_unused]] const uint8_t* m2 = (Rows >= 3) ? (row_major_mat + 2u * num_src) : nullptr;
        [[maybe_unused]] const uint8_t* m3 = (Rows >= 4) ? (row_major_mat + 3u * num_src) : nullptr;
        size_t pos = 0u;
        for (; pos + vl2 <= len; pos += vl2) {
            const size_t cur = offset + pos;
            svuint8_t d0a, d0b;
            [[maybe_unused]] svuint8_t d1a = svdup_n_u8(0u), d1b = svdup_n_u8(0u);
            [[maybe_unused]] svuint8_t d2a = svdup_n_u8(0u), d2b = svdup_n_u8(0u);
            [[maybe_unused]] svuint8_t d3a = svdup_n_u8(0u), d3b = svdup_n_u8(0u);
            if constexpr (Rmw) {
                d0a = svld1_u8(pt, dsts[0] + cur); d0b = svld1_u8(pt, dsts[0] + cur + vl);
                if constexpr (Rows >= 2) { d1a = svld1_u8(pt, dsts[1] + cur); d1b = svld1_u8(pt, dsts[1] + cur + vl); }
                if constexpr (Rows >= 3) { d2a = svld1_u8(pt, dsts[2] + cur); d2b = svld1_u8(pt, dsts[2] + cur + vl); }
                if constexpr (Rows >= 4) { d3a = svld1_u8(pt, dsts[3] + cur); d3b = svld1_u8(pt, dsts[3] + cur + vl); }
            } else if (col0_is_ones) {
                d0a = svld1_u8(pt, srcs[0] + cur); d0b = svld1_u8(pt, srcs[0] + cur + vl);
                if constexpr (Rows >= 2) { d1a = d0a; d1b = d0b; }
                if constexpr (Rows >= 3) { d2a = d0a; d2b = d0b; }
                if constexpr (Rows >= 4) { d3a = d0a; d3b = d0b; }
            } else {
                d0a = svdup_n_u8(0u); d0b = svdup_n_u8(0u);
            }
            for (uint32_t j = j_start; j < num_src; ++j) {
                const svuint8_t va = svld1_u8(pt, srcs[j] + cur);
                const svuint8_t vb = svld1_u8(pt, srcs[j] + cur + vl);
                const svuint8_t loa = svand_n_u8_x(pt, va, 0x0Fu), hia = svlsr_n_u8_x(pt, va, 4u);
                const svuint8_t lob = svand_n_u8_x(pt, vb, 0x0Fu), hib = svlsr_n_u8_x(pt, vb, 4u);
                if constexpr (Row0Ones) {
                    d0a = sveor_u8_x(pt, d0a, va);
                    d0b = sveor_u8_x(pt, d0b, vb);
                } else {
                    const NibblePair& p0 = kNibblePairTbl.entry[m0[j]];
                    const svuint8_t tl0 = svld1rq_u8(pt, p0.lo), th0 = svld1rq_u8(pt, p0.hi);
                    d0a = sveor3_u8(d0a, svtbl_u8(tl0, loa), svtbl_u8(th0, hia));
                    d0b = sveor3_u8(d0b, svtbl_u8(tl0, lob), svtbl_u8(th0, hib));
                }
                if constexpr (Rows >= 2) {
                    const NibblePair& p1 = kNibblePairTbl.entry[m1[j]];
                    const svuint8_t tl1 = svld1rq_u8(pt, p1.lo), th1 = svld1rq_u8(pt, p1.hi);
                    d1a = sveor3_u8(d1a, svtbl_u8(tl1, loa), svtbl_u8(th1, hia));
                    d1b = sveor3_u8(d1b, svtbl_u8(tl1, lob), svtbl_u8(th1, hib));
                }
                if constexpr (Rows >= 3) {
                    const NibblePair& p2 = kNibblePairTbl.entry[m2[j]];
                    const svuint8_t tl2 = svld1rq_u8(pt, p2.lo), th2 = svld1rq_u8(pt, p2.hi);
                    d2a = sveor3_u8(d2a, svtbl_u8(tl2, loa), svtbl_u8(th2, hia));
                    d2b = sveor3_u8(d2b, svtbl_u8(tl2, lob), svtbl_u8(th2, hib));
                }
                if constexpr (Rows >= 4) {
                    const NibblePair& p3 = kNibblePairTbl.entry[m3[j]];
                    const svuint8_t tl3 = svld1rq_u8(pt, p3.lo), th3 = svld1rq_u8(pt, p3.hi);
                    d3a = sveor3_u8(d3a, svtbl_u8(tl3, loa), svtbl_u8(th3, hia));
                    d3b = sveor3_u8(d3b, svtbl_u8(tl3, lob), svtbl_u8(th3, hib));
                }
            }
            svst1_u8(pt, dsts[0] + cur, d0a); svst1_u8(pt, dsts[0] + cur + vl, d0b);
            if constexpr (Rows >= 2) { svst1_u8(pt, dsts[1] + cur, d1a); svst1_u8(pt, dsts[1] + cur + vl, d1b); }
            if constexpr (Rows >= 3) { svst1_u8(pt, dsts[2] + cur, d2a); svst1_u8(pt, dsts[2] + cur + vl, d2b); }
            if constexpr (Rows >= 4) { svst1_u8(pt, dsts[3] + cur, d3a); svst1_u8(pt, dsts[3] + cur + vl, d3b); }
        }
        while (pos < len) {
            const svbool_t pg = svwhilelt_b8_u64(pos, len);
            const size_t cur = offset + pos;
            svuint8_t d0 = svdup_n_u8(0u);
            [[maybe_unused]] svuint8_t d1 = svdup_n_u8(0u);
            [[maybe_unused]] svuint8_t d2 = svdup_n_u8(0u);
            [[maybe_unused]] svuint8_t d3 = svdup_n_u8(0u);
            if constexpr (Rmw) {
                d0 = svld1_u8(pg, dsts[0] + cur);
                if constexpr (Rows >= 2) d1 = svld1_u8(pg, dsts[1] + cur);
                if constexpr (Rows >= 3) d2 = svld1_u8(pg, dsts[2] + cur);
                if constexpr (Rows >= 4) d3 = svld1_u8(pg, dsts[3] + cur);
            } else if (col0_is_ones) {
                d0 = svld1_u8(pg, srcs[0] + cur);
                if constexpr (Rows >= 2) d1 = d0;
                if constexpr (Rows >= 3) d2 = d0;
                if constexpr (Rows >= 4) d3 = d0;
            }
            for (uint32_t j = j_start; j < num_src; ++j) {
                const svuint8_t v = svld1_u8(pg, srcs[j] + cur);
                const svuint8_t lo = svand_n_u8_x(pt, v, 0x0Fu), hi = svlsr_n_u8_x(pt, v, 4u);
                if constexpr (Row0Ones) {
                    d0 = sveor_u8_x(pt, d0, v);
                } else {
                    const NibblePair& p0 = kNibblePairTbl.entry[m0[j]];
                    d0 = sveor3_u8(d0, svtbl_u8(svld1rq_u8(pt, p0.lo), lo), svtbl_u8(svld1rq_u8(pt, p0.hi), hi));
                }
                if constexpr (Rows >= 2) {
                    const NibblePair& p1 = kNibblePairTbl.entry[m1[j]];
                    d1 = sveor3_u8(d1, svtbl_u8(svld1rq_u8(pt, p1.lo), lo), svtbl_u8(svld1rq_u8(pt, p1.hi), hi));
                }
                if constexpr (Rows >= 3) {
                    const NibblePair& p2 = kNibblePairTbl.entry[m2[j]];
                    d2 = sveor3_u8(d2, svtbl_u8(svld1rq_u8(pt, p2.lo), lo), svtbl_u8(svld1rq_u8(pt, p2.hi), hi));
                }
                if constexpr (Rows >= 4) {
                    const NibblePair& p3 = kNibblePairTbl.entry[m3[j]];
                    d3 = sveor3_u8(d3, svtbl_u8(svld1rq_u8(pt, p3.lo), lo), svtbl_u8(svld1rq_u8(pt, p3.hi), hi));
                }
            }
            svst1_u8(pg, dsts[0] + cur, d0);
            if constexpr (Rows >= 2) svst1_u8(pg, dsts[1] + cur, d1);
            if constexpr (Rows >= 3) svst1_u8(pg, dsts[2] + cur, d2);
            if constexpr (Rows >= 4) svst1_u8(pg, dsts[3] + cur, d3);
            pos += vl;
        }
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
        if (svcntb() <= 16u || num_dst == 0u || num_src == 0u || len == 0u) {
            NeonSve2BaseOps::gf8_matmul_4out(
                dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, col0_is_ones, offset, len);
            return;
        }
        uint32_t r0 = 0u;
        while (r0 < num_dst) {
            const uint32_t rem = num_dst - r0;
            const uint32_t rcnt = (rem >= 4u) ? 4u : rem;
            const bool blk_row0 = row0_is_ones && (r0 == 0u);
            uint8_t* const* d = dsts + r0;
            const uint8_t* m = row_major_mat + static_cast<size_t>(r0) * num_src;
            if (blk_row0) {
                switch (rcnt) {
                    case 4: sve2_wide_gf8_matmul_4out_t<4, true, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 3: sve2_wide_gf8_matmul_4out_t<3, true, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 2: sve2_wide_gf8_matmul_4out_t<2, true, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    default: sve2_wide_gf8_matmul_4out_t<1, true, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                }
            } else {
                switch (rcnt) {
                    case 4: sve2_wide_gf8_matmul_4out_t<4, false, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 3: sve2_wide_gf8_matmul_4out_t<3, false, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 2: sve2_wide_gf8_matmul_4out_t<2, false, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    default: sve2_wide_gf8_matmul_4out_t<1, false, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                }
            }
            r0 += rcnt;
        }
    }

    static void gf8_mac_rmw_4out(uint8_t* const dsts[4],
                                 uint32_t num_dst,
                                 const uint8_t* const* srcs,
                                 uint32_t num_src,
                                 const uint8_t* row_major_mat,
                                 bool row0_is_ones,
                                 size_t len) noexcept {
        if (svcntb() <= 16u || num_dst == 0u || num_src == 0u || len == 0u) {
            NeonSve2BaseOps::gf8_mac_rmw_4out(
                dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
            return;
        }
        const uint8_t* sub_srcs[8];
        const uint8_t* const* sp = srcs;
        (void)sub_srcs;
        uint32_t r0 = 0u;
        while (r0 < num_dst) {
            const uint32_t rem = num_dst - r0;
            const uint32_t rcnt = (rem >= 4u) ? 4u : rem;
            const bool blk_row0 = row0_is_ones && (r0 == 0u);
            uint8_t* const* d = dsts + r0;
            const uint8_t* m = row_major_mat + static_cast<size_t>(r0) * num_src;
            if (blk_row0) {
                switch (rcnt) {
                    case 4: sve2_wide_gf8_matmul_4out_t<4, true, true>(d, sp, num_src, m, false, 0u, len); break;
                    case 3: sve2_wide_gf8_matmul_4out_t<3, true, true>(d, sp, num_src, m, false, 0u, len); break;
                    case 2: sve2_wide_gf8_matmul_4out_t<2, true, true>(d, sp, num_src, m, false, 0u, len); break;
                    default: sve2_wide_gf8_matmul_4out_t<1, true, true>(d, sp, num_src, m, false, 0u, len); break;
                }
            } else {
                switch (rcnt) {
                    case 4: sve2_wide_gf8_matmul_4out_t<4, false, true>(d, sp, num_src, m, false, 0u, len); break;
                    case 3: sve2_wide_gf8_matmul_4out_t<3, false, true>(d, sp, num_src, m, false, 0u, len); break;
                    case 2: sve2_wide_gf8_matmul_4out_t<2, false, true>(d, sp, num_src, m, false, 0u, len); break;
                    default: sve2_wide_gf8_matmul_4out_t<1, false, true>(d, sp, num_src, m, false, 0u, len); break;
                }
            }
            r0 += rcnt;
        }
    }
};

}  // namespace

#include "portable_kernels_template.hpp"

namespace cheetah_core::portable {

const PortableKernelTable& get_portable_kernels_sve2() noexcept {
    return PortableKernelImpl<Sve2Ops>::portable_table();
}

void gf8_mac_rmw_4out_sve2(uint8_t* const dsts[4], uint32_t num_dst,
                           const uint8_t* const* srcs, uint32_t num_src,
                           const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept {
    PortableKernelImpl<Sve2Ops>::gf8_mac_rmw_4out(
        dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
}

}  // namespace cheetah_core::portable

namespace cheetah_core::shard_ec {

const ShardECKernelTable& get_shard_ec_kernels_sve2() noexcept {
    return PortableKernelImpl<Sve2Ops>::shard_ec_table();
}

}  // namespace cheetah_core::shard_ec

#endif  // defined(__aarch64__)
