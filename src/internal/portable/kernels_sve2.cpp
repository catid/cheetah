// Isolated ARM64 SVE2 + FEAT_SHA3 VLA leaf kernels (Neoverse-V2 / Graviton 4 / Grace / Cortex-X4+).
// Dispatched at runtime ONLY when AT_HWCAP (ASIMD + SHA3 + SVE) and AT_HWCAP2 (SVE2)
// are all reported by the OS. Baseline kernels_neon.cpp remains strict ARMv8.0-A.
// ZERO STL headers -> ZERO COMDAT symbol poisoning!

#if defined(__aarch64__)

#undef CHEETAH_BASELINE_ARMV80_ONLY
#if !defined(__ARM_FEATURE_SVE2) || !defined(__ARM_FEATURE_SHA3)
# error "kernels_sve2.cpp must be compiled with -march=armv8-a+sve2+sha3"
#endif

#include <arm_sve.h>
#if defined(__ARM_NEON_SVE_BRIDGE)
# include <arm_neon_sve_bridge.h>
#endif

#if defined(__ARM_FEATURE_SVE_BITS) && (__ARM_FEATURE_SVE_BITS != 0)
# error "kernels_sve2.cpp requires scalable VLA SVE (-msve-vector-bits=scalable); fixed __ARM_FEATURE_SVE_BITS breaks 128-bit SVE2 CPUs"
#endif

#define CHEETAH_PK_IMPL_NEON 1
#define CHEETAH_NEON_OPS_STRUCT_NAME NeonSve2BaseOps
#include "vec_ops_neon.hpp"

namespace {

CHEETAH_FORCE_INLINE svuint8x2_t sve2_load_lut(svbool_t pt, uint8_t c) noexcept {
    const NibblePair& p = kNibblePairTbl.entry[c];
    return svcreate2_u8(svld1rq_u8(pt, p.lo), svld1rq_u8(pt, p.hi));
}

CHEETAH_FORCE_INLINE svuint8_t sve2_gf8_mul_nibbles(svbool_t pt,
                                                    svuint8_t lo,
                                                    svuint8_t hi,
                                                    svuint8x2_t t) noexcept {
    return sveor_u8_x(pt, svtbl_u8(svget2_u8(t, 0), lo), svtbl_u8(svget2_u8(t, 1), hi));
}

CHEETAH_FORCE_INLINE svuint8_t sve2_gf8_mac_nibbles(svuint8_t acc,
                                                    svuint8_t lo,
                                                    svuint8_t hi,
                                                    svuint8x2_t t) noexcept {
    return sveor3_u8(acc, svtbl_u8(svget2_u8(t, 0), lo), svtbl_u8(svget2_u8(t, 1), hi));
}

CHEETAH_FORCE_INLINE svuint8_t sve2_gf8_mul_vec(svbool_t pt,
                                                svuint8_t v,
                                                svuint8x2_t t,
                                                svuint8_t m0f) noexcept {
    return sveor_u8_x(pt,
                      svtbl_u8(svget2_u8(t, 0), svand_u8_x(pt, v, m0f)),
                      svtbl_u8(svget2_u8(t, 1), svlsr_n_u8_x(pt, v, 4u)));
}

CHEETAH_FORCE_INLINE svuint8_t sve2_gf8_mac_vec(svbool_t pt,
                                                svuint8_t acc,
                                                svuint8_t v,
                                                svuint8x2_t t,
                                                svuint8_t m0f) noexcept {
    return sveor3_u8(acc,
                     svtbl_u8(svget2_u8(t, 0), svand_u8_x(pt, v, m0f)),
                     svtbl_u8(svget2_u8(t, 1), svlsr_n_u8_x(pt, v, 4u)));
}

#if !defined(__AARCH64EB__)
// 9-op VLA SVE2 GF(2^8) variable*variable multiply via PMULLB/PMULLT + TRN1/TRN2 + EOR3.
CHEETAH_FORCE_INLINE svuint8_t sve2_pmull_gf8_mul_vec(svbool_t pt,
                                                      svuint8_t a,
                                                      svuint8_t b,
                                                      svuint8_t red_lo,
                                                      svuint8_t red_hi,
                                                      svuint8_t m0f) noexcept {
    const svuint8_t ep = svpmullb_pair_u8(a, b);
    const svuint8_t op = svpmullt_pair_u8(a, b);
    const svuint8_t lo = svtrn1_u8(ep, op);
    const svuint8_t hi = svtrn2_u8(ep, op);
    return sveor3_u8(lo,
                     svtbl_u8(red_lo, svand_u8_x(pt, hi, m0f)),
                     svtbl_u8(red_hi, svlsr_n_u8_x(pt, hi, 4u)));
}
#endif

CHEETAH_FORCE_INLINE void sve2_gf16_mul_planes(svbool_t pt,
                                               svuint8_t a0,
                                               svuint8_t a1,
                                               svuint8x2_t t0,
                                               svuint8x2_t t1,
                                               svuint8x2_t t2,
                                               svuint8_t m0f,
                                               svuint8_t mf0,
                                               svuint8_t& out0,
                                               svuint8_t& out1) noexcept {
    const svuint8_t lo_a = svand_u8_x(pt, a0, m0f);
    const svuint8_t hi_a = svlsr_n_u8_x(pt, a0, 4u);
    const svuint8_t p0 = sve2_gf8_mul_nibbles(pt, lo_a, hi_a, t0);
    const svuint8_t lo_b = svand_u8_x(pt, a1, m0f);
    const svuint8_t hi_b = svlsr_n_u8_x(pt, a1, 4u);
    out0 = sve2_gf8_mac_nibbles(p0, lo_b, hi_b, t1);
    // SVE2 BCAX: lo_s = lo_a ^ (a1 & ~0xF0) = lo_a ^ lo_b without waiting on lo_b!
    const svuint8_t lo_s = svbcax_u8(lo_a, a1, mf0);
    const svuint8_t hi_s = sveor_u8_x(pt, hi_a, hi_b);
    out1 = sve2_gf8_mac_nibbles(p0, lo_s, hi_s, t2);
}

struct Sve2Ops : NeonSve2BaseOps {
    static constexpr const char* kName = "SVE2";
    CHEETAH_NOINLINE static void deinterleave_64B(uint8_t* __restrict dst_planar,
                                                  const uint8_t* __restrict src_interleaved,
                                                  size_t bytes) noexcept {
        const size_t vl = svcntb();
        const svbool_t pt = svptrue_b8();
        if (vl == 16u) {
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                const svuint8_t v0 = svld1_u8(pt, src_interleaved + off);
                const svuint8_t v1 = svld1_u8(pt, src_interleaved + off + 16u);
                const svuint8_t v2 = svld1_u8(pt, src_interleaved + off + 32u);
                const svuint8_t v3 = svld1_u8(pt, src_interleaved + off + 48u);
                svst1_u8(pt, dst_planar + off,       svuzp1_u8(v0, v1));
                svst1_u8(pt, dst_planar + off + 16u, svuzp1_u8(v2, v3));
                svst1_u8(pt, dst_planar + off + 32u, svuzp2_u8(v0, v1));
                svst1_u8(pt, dst_planar + off + 48u, svuzp2_u8(v2, v3));
            }
            return;
        }
        if (vl == 32u) {
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                const svuint8_t w0 = svld1_u8(pt, src_interleaved + off);
                const svuint8_t w1 = svld1_u8(pt, src_interleaved + off + 32u);
                svst1_u8(pt, dst_planar + off,       svuzp1_u8(w0, w1));
                svst1_u8(pt, dst_planar + off + 32u, svuzp2_u8(w0, w1));
            }
            return;
        }
        NeonSve2BaseOps::deinterleave_64B(dst_planar, src_interleaved, bytes);
    }

    CHEETAH_NOINLINE static void interleave_64B(uint8_t* __restrict dst_interleaved,
                                                const uint8_t* __restrict src_planar,
                                                size_t bytes) noexcept {
        const size_t vl = svcntb();
        const svbool_t pt = svptrue_b8();
        if (vl == 16u) {
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                const svuint8_t e0 = svld1_u8(pt, src_planar + off);
                const svuint8_t e1 = svld1_u8(pt, src_planar + off + 16u);
                const svuint8_t o0 = svld1_u8(pt, src_planar + off + 32u);
                const svuint8_t o1 = svld1_u8(pt, src_planar + off + 48u);
                svst1_u8(pt, dst_interleaved + off,       svzip1_u8(e0, o0));
                svst1_u8(pt, dst_interleaved + off + 16u, svzip2_u8(e0, o0));
                svst1_u8(pt, dst_interleaved + off + 32u, svzip1_u8(e1, o1));
                svst1_u8(pt, dst_interleaved + off + 48u, svzip2_u8(e1, o1));
            }
            return;
        }
        if (vl == 32u) {
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                const svuint8_t e = svld1_u8(pt, src_planar + off);
                const svuint8_t o = svld1_u8(pt, src_planar + off + 32u);
                svst1_u8(pt, dst_interleaved + off,       svzip1_u8(e, o));
                svst1_u8(pt, dst_interleaved + off + 32u, svzip2_u8(e, o));
            }
            return;
        }
        NeonSve2BaseOps::interleave_64B(dst_interleaved, src_planar, bytes);
    }

    CHEETAH_NOINLINE static void xor_buf(uint8_t* __restrict dst,
                                         const uint8_t* __restrict src,
                                         size_t nbytes) noexcept {
        const size_t vl = svcntb();
        if (vl <= 16u) {
            const size_t bulk = nbytes & ~size_t{15u};
            if (bulk > 0u) NeonSve2BaseOps::xor_buf(dst, src, bulk);
            if (bulk == nbytes) return;
            dst += bulk; src += bulk;
            nbytes -= bulk;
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
            const size_t bulk = nbytes & ~size_t{15u};
            if (bulk > 0u) NeonSve2BaseOps::xor3_buf(dst, a, b, bulk);
            if (bulk == nbytes) return;
            dst += bulk; a += bulk; b += bulk;
            nbytes -= bulk;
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

    CHEETAH_NOINLINE static uint8_t or_reduce(const uint8_t* __restrict buf,
                                              size_t nbytes) noexcept {
        const size_t vl = svcntb();
        const svbool_t pt = svptrue_b8();
        const size_t vl4 = vl * 4u;
        svuint8_t a0 = svdup_n_u8(0u);
        svuint8_t a1 = svdup_n_u8(0u);
        svuint8_t a2 = svdup_n_u8(0u);
        svuint8_t a3 = svdup_n_u8(0u);
        size_t i = 0u;
        for (; i + vl4 <= nbytes; i += vl4) {
            a0 = svorr_u8_x(pt, a0, svld1_u8(pt, buf + i));
            a1 = svorr_u8_x(pt, a1, svld1_u8(pt, buf + i + vl));
            a2 = svorr_u8_x(pt, a2, svld1_u8(pt, buf + i + 2u * vl));
            a3 = svorr_u8_x(pt, a3, svld1_u8(pt, buf + i + 3u * vl));
        }
        a0 = svorr_u8_x(pt, svorr_u8_x(pt, a0, a1), svorr_u8_x(pt, a2, a3));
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
        const svbool_t pt = svptrue_b8();
        const size_t vl2 = vl * 2u;
        svuint8_t a0 = svdup_n_u8(0u);
        svuint8_t a1 = svdup_n_u8(0u);
        size_t i = 0u;
        for (; i + vl2 <= nbytes; i += vl2) {
            const svuint8_t x0 = sveor_u8_x(pt, svld1_u8(pt, dst + i), svld1_u8(pt, src + i));
            const svuint8_t x1 = sveor_u8_x(pt, svld1_u8(pt, dst + i + vl), svld1_u8(pt, src + i + vl));
            svst1_u8(pt, dst + i, x0);
            svst1_u8(pt, dst + i + vl, x1);
            a0 = svorr_u8_x(pt, a0, x0);
            a1 = svorr_u8_x(pt, a1, x1);
        }
        a0 = svorr_u8_x(pt, a0, a1);
        while (i < nbytes) {
            const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
            const svuint8_t x0 = sveor_u8_x(pg, svld1_u8(pg, dst + i), svld1_u8(pg, src + i));
            svst1_u8(pg, dst + i, x0);
            a0 = svorr_u8_m(pg, a0, x0);
            i += vl;
        }
        return svorv_u8(pt, a0);
    }

    CHEETAH_NOINLINE static uint8_t xor_cmp_or_reduce(const uint8_t* __restrict a,
                                                      const uint8_t* __restrict b,
                                                      size_t nbytes) noexcept {
        const size_t vl = svcntb();
        const svbool_t pt = svptrue_b8();
        const size_t vl4 = vl * 4u;
        svuint8_t a0 = svdup_n_u8(0u);
        svuint8_t a1 = svdup_n_u8(0u);
        size_t i = 0u;
        for (; i + vl4 <= nbytes; i += vl4) {
            a0 = svorr_u8_x(pt, a0, sveor_u8_x(pt, svld1_u8(pt, a + i), svld1_u8(pt, b + i)));
            a1 = svorr_u8_x(pt, a1, sveor_u8_x(pt, svld1_u8(pt, a + i + vl), svld1_u8(pt, b + i + vl)));
            a0 = svorr_u8_x(pt, a0, sveor_u8_x(pt, svld1_u8(pt, a + i + 2u * vl), svld1_u8(pt, b + i + 2u * vl)));
            a1 = svorr_u8_x(pt, a1, sveor_u8_x(pt, svld1_u8(pt, a + i + 3u * vl), svld1_u8(pt, b + i + 3u * vl)));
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
            const size_t bulk = nbytes & ~size_t{15u};
            if (bulk > 0u) NeonSve2BaseOps::scale_buf(dst, src, bulk, c);
            if (bulk == nbytes) return;
            dst += bulk; src += bulk;
            nbytes -= bulk;
        }
        const svbool_t pt = svptrue_b8();
        const svuint8x2_t t = sve2_load_lut(pt, c);
        const svuint8_t m0f = svdup_n_u8(0x0Fu);
        const size_t vl4 = vl * 4u;
        size_t i = 0u;
        for (; i + vl4 <= nbytes; i += vl4) {
            const svuint8_t v0 = svld1_u8(pt, src + i);
            const svuint8_t v1 = svld1_u8(pt, src + i + vl);
            const svuint8_t v2 = svld1_u8(pt, src + i + 2u * vl);
            const svuint8_t v3 = svld1_u8(pt, src + i + 3u * vl);
            svst1_u8(pt, dst + i,           sve2_gf8_mul_vec(pt, v0, t, m0f));
            svst1_u8(pt, dst + i + vl,      sve2_gf8_mul_vec(pt, v1, t, m0f));
            svst1_u8(pt, dst + i + 2u * vl, sve2_gf8_mul_vec(pt, v2, t, m0f));
            svst1_u8(pt, dst + i + 3u * vl, sve2_gf8_mul_vec(pt, v3, t, m0f));
        }
        while (i < nbytes) {
            const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
            const svuint8_t v0 = svld1_u8(pg, src + i);
            svst1_u8(pg, dst + i, sve2_gf8_mul_vec(pt, v0, t, m0f));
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
            const size_t bulk = nbytes & ~size_t{15u};
            if (bulk > 0u) NeonSve2BaseOps::scale_xor_buf(dst, src, bulk, c);
            if (bulk == nbytes) return;
            dst += bulk; src += bulk;
            nbytes -= bulk;
        }
        const svbool_t pt = svptrue_b8();
        const svuint8x2_t t = sve2_load_lut(pt, c);
        const svuint8_t m0f = svdup_n_u8(0x0Fu);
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
            svst1_u8(pt, dst + i,           sve2_gf8_mac_vec(pt, d0, s0, t, m0f));
            svst1_u8(pt, dst + i + vl,      sve2_gf8_mac_vec(pt, d1, s1, t, m0f));
            svst1_u8(pt, dst + i + 2u * vl, sve2_gf8_mac_vec(pt, d2, s2, t, m0f));
            svst1_u8(pt, dst + i + 3u * vl, sve2_gf8_mac_vec(pt, d3, s3, t, m0f));
        }
        while (i < nbytes) {
            const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
            const svuint8_t s0 = svld1_u8(pg, src + i);
            const svuint8_t d0 = svld1_u8(pg, dst + i);
            svst1_u8(pg, dst + i, sve2_gf8_mac_vec(pt, d0, s0, t, m0f));
            i += vl;
        }
    }

    CHEETAH_NOINLINE static void affine_inplace(uint8_t* __restrict buf,
                                                uint64_t mat,
                                                size_t nbytes) noexcept {
        if (mat == 0x0102040810204080ULL || nbytes == 0u) return;
        alignas(16) uint8_t lo[16], hi[16];
        build_affine_nibble_tables(mat, lo, hi);
        const size_t vl = svcntb();
        const svbool_t pt = svptrue_b8();
#if defined(__ARM_NEON_SVE_BRIDGE)
        const svuint8x2_t t = svcreate2_u8(svdup_neonq_u8(vld1q_u8(lo)), svdup_neonq_u8(vld1q_u8(hi)));
#else
        const svuint8x2_t t = svcreate2_u8(svld1rq_u8(pt, lo), svld1rq_u8(pt, hi));
#endif
        const svuint8_t m0f = svdup_n_u8(0x0Fu);
        const size_t vl4 = vl * 4u;
        size_t i = 0u;
        for (; i + vl4 <= nbytes; i += vl4) {
            const svuint8_t v0 = svld1_u8(pt, buf + i);
            const svuint8_t v1 = svld1_u8(pt, buf + i + vl);
            const svuint8_t v2 = svld1_u8(pt, buf + i + 2u * vl);
            const svuint8_t v3 = svld1_u8(pt, buf + i + 3u * vl);
            svst1_u8(pt, buf + i,           sve2_gf8_mul_vec(pt, v0, t, m0f));
            svst1_u8(pt, buf + i + vl,      sve2_gf8_mul_vec(pt, v1, t, m0f));
            svst1_u8(pt, buf + i + 2u * vl, sve2_gf8_mul_vec(pt, v2, t, m0f));
            svst1_u8(pt, buf + i + 3u * vl, sve2_gf8_mul_vec(pt, v3, t, m0f));
        }
        while (i < nbytes) {
            const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
            svst1_u8(pg, buf + i, sve2_gf8_mul_vec(pt, svld1_u8(pg, buf + i), t, m0f));
            i += vl;
        }
    }

    CHEETAH_NOINLINE static uint32_t scale_xor_cmp_gf8(const uint8_t* src,
                                                       const uint8_t* cmp,
                                                       size_t nbytes,
                                                       uint8_t c) noexcept {
        if (nbytes == 0u) return 0u;
        if (c == 0u) return or_reduce(cmp, nbytes);
        if (c == 1u) return xor_cmp_or_reduce(src, cmp, nbytes);
        const size_t vl = svcntb();
        const svbool_t pt = svptrue_b8();
        const svuint8x2_t t = sve2_load_lut(pt, c);
        const svuint8_t m0f = svdup_n_u8(0x0Fu);
        const size_t vl2 = vl * 2u;
        svuint8_t a0 = svdup_n_u8(0u);
        svuint8_t a1 = svdup_n_u8(0u);
        size_t i = 0u;
        for (; i + vl2 <= nbytes; i += vl2) {
            const svuint8_t r0 = sve2_gf8_mac_vec(pt, svld1_u8(pt, cmp + i),      svld1_u8(pt, src + i),      t, m0f);
            const svuint8_t r1 = sve2_gf8_mac_vec(pt, svld1_u8(pt, cmp + i + vl), svld1_u8(pt, src + i + vl), t, m0f);
            a0 = svorr_u8_x(pt, a0, r0);
            a1 = svorr_u8_x(pt, a1, r1);
        }
        a0 = svorr_u8_x(pt, a0, a1);
        while (i < nbytes) {
            const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
            const svuint8_t r0 = sve2_gf8_mac_vec(pt, svld1_u8(pg, cmp + i), svld1_u8(pg, src + i), t, m0f);
            a0 = svorr_u8_m(pg, a0, r0);
            i += vl;
        }
        return svorv_u8(pt, a0);
    }

    CHEETAH_NOINLINE static void gf8_r2_fwd(uint8_t* __restrict x,
                                            uint8_t* __restrict y,
                                            size_t nbytes,
                                            uint8_t w) noexcept {
        if (nbytes == 0u) return;
        if (w == 0u) { xor_buf(y, x, nbytes); return; }
        const size_t vl = svcntb();
        if (vl <= 16u) {
            const size_t bulk = nbytes & ~size_t{15u};
            if (bulk > 0u) NeonSve2BaseOps::gf8_r2_fwd(x, y, bulk, w);
            if (bulk == nbytes) return;
            x += bulk; y += bulk;
            nbytes -= bulk;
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
        const svuint8x2_t t = sve2_load_lut(pt, w);
        const svuint8_t m0f = svdup_n_u8(0x0Fu);
        const size_t vl4 = vl * 4u;
        for (; i + vl4 <= nbytes; i += vl4) {
            const svuint8_t a0 = svld1_u8(pt, x + i),           b0 = svld1_u8(pt, y + i);
            const svuint8_t a1 = svld1_u8(pt, x + i + vl),      b1 = svld1_u8(pt, y + i + vl);
            const svuint8_t a2 = svld1_u8(pt, x + i + 2u * vl), b2 = svld1_u8(pt, y + i + 2u * vl);
            const svuint8_t a3 = svld1_u8(pt, x + i + 3u * vl), b3 = svld1_u8(pt, y + i + 3u * vl);
            const svuint8_t nx0 = sve2_gf8_mac_vec(pt, a0, b0, t, m0f);
            const svuint8_t nx1 = sve2_gf8_mac_vec(pt, a1, b1, t, m0f);
            const svuint8_t nx2 = sve2_gf8_mac_vec(pt, a2, b2, t, m0f);
            const svuint8_t nx3 = sve2_gf8_mac_vec(pt, a3, b3, t, m0f);
            svst1_u8(pt, x + i, nx0);           svst1_u8(pt, y + i, sveor_u8_x(pt, nx0, b0));
            svst1_u8(pt, x + i + vl, nx1);      svst1_u8(pt, y + i + vl, sveor_u8_x(pt, nx1, b1));
            svst1_u8(pt, x + i + 2u * vl, nx2); svst1_u8(pt, y + i + 2u * vl, sveor_u8_x(pt, nx2, b2));
            svst1_u8(pt, x + i + 3u * vl, nx3); svst1_u8(pt, y + i + 3u * vl, sveor_u8_x(pt, nx3, b3));
        }
        while (i < nbytes) {
            const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
            const svuint8_t a0 = svld1_u8(pg, x + i);
            const svuint8_t b0 = svld1_u8(pg, y + i);
            const svuint8_t nx0 = sve2_gf8_mac_vec(pt, a0, b0, t, m0f);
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
            const size_t bulk = nbytes & ~size_t{15u};
            if (bulk > 0u) NeonSve2BaseOps::gf8_r2_inv(x, y, bulk, w);
            if (bulk == nbytes) return;
            x += bulk; y += bulk;
            nbytes -= bulk;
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
        const svuint8x2_t t = sve2_load_lut(pt, w);
        const svuint8_t m0f = svdup_n_u8(0x0Fu);
        const size_t vl4 = vl * 4u;
        for (; i + vl4 <= nbytes; i += vl4) {
            const svuint8_t a0 = svld1_u8(pt, x + i),           b0 = svld1_u8(pt, y + i);
            const svuint8_t a1 = svld1_u8(pt, x + i + vl),      b1 = svld1_u8(pt, y + i + vl);
            const svuint8_t a2 = svld1_u8(pt, x + i + 2u * vl), b2 = svld1_u8(pt, y + i + 2u * vl);
            const svuint8_t a3 = svld1_u8(pt, x + i + 3u * vl), b3 = svld1_u8(pt, y + i + 3u * vl);
            const svuint8_t ny0 = sveor_u8_x(pt, a0, b0);
            const svuint8_t ny1 = sveor_u8_x(pt, a1, b1);
            const svuint8_t ny2 = sveor_u8_x(pt, a2, b2);
            const svuint8_t ny3 = sveor_u8_x(pt, a3, b3);
            svst1_u8(pt, y + i, ny0);           svst1_u8(pt, x + i, sve2_gf8_mac_vec(pt, a0, ny0, t, m0f));
            svst1_u8(pt, y + i + vl, ny1);      svst1_u8(pt, x + i + vl, sve2_gf8_mac_vec(pt, a1, ny1, t, m0f));
            svst1_u8(pt, y + i + 2u * vl, ny2); svst1_u8(pt, x + i + 2u * vl, sve2_gf8_mac_vec(pt, a2, ny2, t, m0f));
            svst1_u8(pt, y + i + 3u * vl, ny3); svst1_u8(pt, x + i + 3u * vl, sve2_gf8_mac_vec(pt, a3, ny3, t, m0f));
        }
        while (i < nbytes) {
            const svbool_t pg = svwhilelt_b8_u64(i, nbytes);
            const svuint8_t a0 = svld1_u8(pg, x + i);
            const svuint8_t b0 = svld1_u8(pg, y + i);
            const svuint8_t ny0 = sveor_u8_x(pg, a0, b0);
            svst1_u8(pg, y + i, ny0);
            svst1_u8(pg, x + i, sve2_gf8_mac_vec(pt, a0, ny0, t, m0f));
            i += vl;
        }
    }

    // VLA SVE2 4-row matmul & RMW MAC active across ALL VL >= 128-bit (Neoverse-V2/Graviton 4 + 256/512b):
    // 2*VL register-unrolled for 1..4 outputs (<= 8 acc + 2 live lut + 1 mask + 4 nibble + 2 src = 17/32 Z-regs -> 0 spills!).
    template <int Rows, bool Row0Ones, bool Rmw>
    CHEETAH_NOINLINE static void sve2_gf8_matmul_4out_t(uint8_t* const* __restrict dsts,
                                                        const uint8_t* const* __restrict srcs,
                                                        uint32_t num_src,
                                                        const uint8_t* __restrict row_major_mat,
                                                        bool col0_is_ones,
                                                        size_t offset,
                                                        size_t len) noexcept {
        const svbool_t pt = svptrue_b8();
        const size_t vl = svcntb();
        const svuint8_t m0f = svdup_n_u8(0x0Fu);
        const uint32_t j_start = (!Rmw && col0_is_ones) ? 1u : 0u;
        const uint8_t* m0 = row_major_mat;
        [[maybe_unused]] const uint8_t* m1 = (Rows >= 2) ? (row_major_mat + num_src) : nullptr;
        [[maybe_unused]] const uint8_t* m2 = (Rows >= 3) ? (row_major_mat + 2u * num_src) : nullptr;
        [[maybe_unused]] const uint8_t* m3 = (Rows >= 4) ? (row_major_mat + 3u * num_src) : nullptr;

        const size_t step = vl * 2u;
        size_t pos = 0u;
#if defined(CHEETAH_SVE2_EXTRAS)
        // Keep the four output rows in registers across all columns.
        // Each table pair serves four vectors before loading the next row.
        if constexpr (Rows == 4 && !Row0Ones && !Rmw) {
            const svuint8_t zero = svdup_n_u8(0);
            for (; len - pos >= 4 * vl; pos += 4 * vl) {
                const size_t cur = offset + pos;
                svuint8_t out00 = zero, out01 = zero, out02 = zero, out03 = zero;
                svuint8_t out10 = zero, out11 = zero, out12 = zero, out13 = zero;
                svuint8_t out20 = zero, out21 = zero, out22 = zero, out23 = zero;
                svuint8_t out30 = zero, out31 = zero, out32 = zero, out33 = zero;
                if (col0_is_ones) {
                    const uint8_t* first = srcs[0] + cur;
                    out00 = out10 = out20 = out30 = svld1_u8(pt, first);
                    out01 = out11 = out21 = out31 = svld1_u8(pt, first + vl);
                    out02 = out12 = out22 = out32 = svld1_u8(pt, first + 2 * vl);
                    out03 = out13 = out23 = out33 = svld1_u8(pt, first + 3 * vl);
                }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (uint32_t j = j_start; j < num_src; ++j) {
                    const uint8_t* src = srcs[j] + cur;
                    CHEETAH_ASM_KEEP("+r"(src));
                    const svuint8_t x0 = svld1_u8(pt, src);
                    const svuint8_t x1 = svld1_u8(pt, src + vl);
                    const svuint8_t x2 = svld1_u8(pt, src + 2 * vl);
                    const svuint8_t x3 = svld1_u8(pt, src + 3 * vl);
                    svuint8_t l0 = svand_u8_x(pt, x0, m0f), h0 = svlsr_n_u8_x(pt, x0, 4);
                    svuint8_t l1 = svand_u8_x(pt, x1, m0f), h1 = svlsr_n_u8_x(pt, x1, 4);
                    svuint8_t l2 = svand_u8_x(pt, x2, m0f), h2 = svlsr_n_u8_x(pt, x2, 4);
                    svuint8_t l3 = svand_u8_x(pt, x3, m0f), h3 = svlsr_n_u8_x(pt, x3, 4);
                    auto row = [&](uint8_t coeff, svuint8_t& w, svuint8_t& x, svuint8_t& y, svuint8_t& z) {
                        // Limit live lookup results to two vectors at a time.
                        // Clang otherwise schedules lookups across rows and spills.
                        auto keep = [&]() {
#if defined(__clang__)
                            CHEETAH_ASM_KEEP("+w"(w), "+w"(x), "+w"(y), "+w"(z),
                                             "+w"(l0), "+w"(h0), "+w"(l1), "+w"(h1),
                                             "+w"(l2), "+w"(h2), "+w"(l3), "+w"(h3));
#endif
                        };
                        const svuint8x2_t t = sve2_load_lut(pt, coeff);
                        w = sve2_gf8_mac_nibbles(w, l0, h0, t);
                        x = sve2_gf8_mac_nibbles(x, l1, h1, t);
                        keep();
                        y = sve2_gf8_mac_nibbles(y, l2, h2, t);
                        z = sve2_gf8_mac_nibbles(z, l3, h3, t);
                        keep();
                    };
                    row(m0[j], out00, out01, out02, out03);
                    row(m1[j], out10, out11, out12, out13);
                    row(m2[j], out20, out21, out22, out23);
                    row(m3[j], out30, out31, out32, out33);
                }
                auto store = [&](uint8_t* dst, svuint8_t a, svuint8_t b, svuint8_t c, svuint8_t d) {
                    svst1_u8(pt, dst, a);
                    svst1_u8(pt, dst + vl, b);
                    svst1_u8(pt, dst + 2 * vl, c);
                    svst1_u8(pt, dst + 3 * vl, d);
                };
                store(dsts[0] + cur, out00, out01, out02, out03);
                store(dsts[1] + cur, out10, out11, out12, out13);
                store(dsts[2] + cur, out20, out21, out22, out23);
                store(dsts[3] + cur, out30, out31, out32, out33);
            }
        }
#endif
        for (; pos + step <= len; pos += step) {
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

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (uint32_t j = j_start; j < num_src; ++j) {
                const uint8_t* sj = srcs[j] + cur;
                CHEETAH_ASM_KEEP("+r"(sj));
                const svuint8_t va = svld1_u8(pt, sj);
                const svuint8_t vb = svld1_u8(pt, sj + vl);
                if constexpr (Row0Ones) {
                    d0a = sveor_u8_x(pt, d0a, va);
                    d0b = sveor_u8_x(pt, d0b, vb);
                }
                const svuint8_t loa = svand_u8_x(pt, va, m0f), hia = svlsr_n_u8_x(pt, va, 4u);
                const svuint8_t lob = svand_u8_x(pt, vb, m0f), hib = svlsr_n_u8_x(pt, vb, 4u);
                if constexpr (!Row0Ones) {
                    const svuint8x2_t t0 = sve2_load_lut(pt, m0[j]);
                    d0a = sve2_gf8_mac_nibbles(d0a, loa, hia, t0);
                    d0b = sve2_gf8_mac_nibbles(d0b, lob, hib, t0);
                }
                if constexpr (Rows >= 2) {
                    const svuint8x2_t t1 = sve2_load_lut(pt, m1[j]);
                    d1a = sve2_gf8_mac_nibbles(d1a, loa, hia, t1);
                    d1b = sve2_gf8_mac_nibbles(d1b, lob, hib, t1);
                }
                if constexpr (Rows >= 3) {
                    const svuint8x2_t t2 = sve2_load_lut(pt, m2[j]);
                    d2a = sve2_gf8_mac_nibbles(d2a, loa, hia, t2);
                    d2b = sve2_gf8_mac_nibbles(d2b, lob, hib, t2);
                }
                if constexpr (Rows >= 4) {
                    const svuint8x2_t t3 = sve2_load_lut(pt, m3[j]);
                    d3a = sve2_gf8_mac_nibbles(d3a, loa, hia, t3);
                    d3b = sve2_gf8_mac_nibbles(d3b, lob, hib, t3);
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
                const svuint8_t lo = svand_u8_x(pt, v, m0f), hi = svlsr_n_u8_x(pt, v, 4u);
                if constexpr (Row0Ones) {
                    d0 = sveor_u8_x(pt, d0, v);
                } else {
                    d0 = sve2_gf8_mac_nibbles(d0, lo, hi, sve2_load_lut(pt, m0[j]));
                }
                if constexpr (Rows >= 2) d1 = sve2_gf8_mac_nibbles(d1, lo, hi, sve2_load_lut(pt, m1[j]));
                if constexpr (Rows >= 3) d2 = sve2_gf8_mac_nibbles(d2, lo, hi, sve2_load_lut(pt, m2[j]));
                if constexpr (Rows >= 4) d3 = sve2_gf8_mac_nibbles(d3, lo, hi, sve2_load_lut(pt, m3[j]));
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
        if (num_dst == 0u || len == 0u) return;
        if (num_src == 0u) {
            for (uint32_t r = 0u; r < num_dst; ++r) std::memset(dsts[r] + offset, 0, len);
            return;
        }
        if (svcntb() <= 16u && num_src <= 4u) {
            const size_t bulk = len & ~size_t{15u};
            if (bulk > 0u) {
                NeonSve2BaseOps::gf8_matmul_4out(
                    dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, col0_is_ones, offset, bulk);
            }
            if (bulk == len) return;
            offset += bulk;
            len -= bulk;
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
                    case 4: sve2_gf8_matmul_4out_t<4, true, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 3: sve2_gf8_matmul_4out_t<3, true, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 2: sve2_gf8_matmul_4out_t<2, true, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    default: sve2_gf8_matmul_4out_t<1, true, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                }
            } else {
                switch (rcnt) {
                    case 4: sve2_gf8_matmul_4out_t<4, false, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 3: sve2_gf8_matmul_4out_t<3, false, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 2: sve2_gf8_matmul_4out_t<2, false, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    default: sve2_gf8_matmul_4out_t<1, false, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                }
            }
            r0 += rcnt;
        }
    }

    static void gf8_delta(uint8_t* const* dsts, uint32_t rows, const uint8_t* src,
                          const uint8_t* other, const uint8_t* coeffs, bool ones, size_t len) noexcept {
        const svbool_t all = svptrue_b8();
        const svuint8_t mask = svdup_n_u8(15);
#if defined(CHEETAH_SVE2_EXTRAS)
        // One coefficient pair per output byte. For VL=16 only, the high
        // table starts at index 16. The general path handles wider vectors.
        if (svcntb() == 16 && rows == 1 && !ones) {
            const auto table = sve2_load_lut(all, coeffs[0]);
            for (size_t i = 0; i < len; i += 16) {
                const auto pg = svwhilelt_b8(i, len);
                auto x = svld1_u8(pg, src+i);
                if (other) x = sveor_u8_x(pg, x, svld1_u8(pg, other+i));
                const auto lo = svand_n_u8_x(pg, x, 15);
                const auto hi = svorr_n_u8_x(pg, svlsr_n_u8_x(pg, x, 4), 16);
                const auto y = sveor3_u8(svld1_u8(pg, dsts[0]+i),
                    svtbl_u8(svget2_u8(table, 0), lo), svtbl2_u8(table, hi));
                svst1_u8(pg, dsts[0]+i, y);
            }
            return;
        }
#endif
        for (uint32_t r = 0; r < rows; r += 4u) {
            const uint32_t n = rows - r;
            const bool first = ones && r == 0;
            const svuint8x2_t t0 = sve2_load_lut(all, first ? 1u : coeffs[r]);
            const svuint8x2_t t1 = n > 1 ? sve2_load_lut(all, coeffs[r + 1]) : t0;
            const svuint8x2_t t2 = n > 2 ? sve2_load_lut(all, coeffs[r + 2]) : t0;
            const svuint8x2_t t3 = n > 3 ? sve2_load_lut(all, coeffs[r + 3]) : t0;
            for (size_t i = 0; i < len; i += svcntb()) {
                const svbool_t pg = svwhilelt_b8(i, len);
                svuint8_t v = svld1_u8(pg, src + i);
                if (other) v = sveor_u8_x(pg, v, svld1_u8(pg, other + i));
                const svuint8_t lo = svand_u8_x(pg, v, mask);
                const svuint8_t hi = svlsr_n_u8_x(pg, v, 4);
                uint8_t* d0 = dsts[r] + i;
                const svuint8_t a = svld1_u8(pg, d0);
                svst1_u8(pg, d0, first ? sveor_u8_x(pg, a, v) : sve2_gf8_mac_nibbles(a, lo, hi, t0));
                if (n > 1) {
                    uint8_t* d = dsts[r + 1] + i;
                    svst1_u8(pg, d, sve2_gf8_mac_nibbles(svld1_u8(pg, d), lo, hi, t1));
                }
                if (n > 2) {
                    uint8_t* d = dsts[r + 2] + i;
                    svst1_u8(pg, d, sve2_gf8_mac_nibbles(svld1_u8(pg, d), lo, hi, t2));
                }
                if (n > 3) {
                    uint8_t* d = dsts[r + 3] + i;
                    svst1_u8(pg, d, sve2_gf8_mac_nibbles(svld1_u8(pg, d), lo, hi, t3));
                }
            }
        }
    }

    static void gf8_mac_rmw_4out(uint8_t* const dsts[4],
                                 uint32_t num_dst,
                                 const uint8_t* const* srcs,
                                 uint32_t num_src,
                                 const uint8_t* row_major_mat,
                                 bool row0_is_ones,
                                 size_t len) noexcept {
        if (num_dst == 0u || num_src == 0u || len == 0u) return;
        if (svcntb() <= 16u && num_src <= 4u && (len & size_t{15u}) == 0u) {
            NeonSve2BaseOps::gf8_mac_rmw_4out(
                dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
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
                    case 4: sve2_gf8_matmul_4out_t<4, true, true>(d, srcs, num_src, m, false, 0u, len); break;
                    case 3: sve2_gf8_matmul_4out_t<3, true, true>(d, srcs, num_src, m, false, 0u, len); break;
                    case 2: sve2_gf8_matmul_4out_t<2, true, true>(d, srcs, num_src, m, false, 0u, len); break;
                    default: sve2_gf8_matmul_4out_t<1, true, true>(d, srcs, num_src, m, false, 0u, len); break;
                }
            } else {
                switch (rcnt) {
                    case 4: sve2_gf8_matmul_4out_t<4, false, true>(d, srcs, num_src, m, false, 0u, len); break;
                    case 3: sve2_gf8_matmul_4out_t<3, false, true>(d, srcs, num_src, m, false, 0u, len); break;
                    case 2: sve2_gf8_matmul_4out_t<2, false, true>(d, srcs, num_src, m, false, 0u, len); break;
                    default: sve2_gf8_matmul_4out_t<1, false, true>(d, srcs, num_src, m, false, 0u, len); break;
                }
            }
            r0 += rcnt;
        }
    }

    // ========================================================================
    // VLA SVE2 GF(2^16) Planar Kernels (VL == 16 unrolled 2x16B; VL >= 32 1-pass 32B/plane!)
    // ========================================================================

    CHEETAH_NOINLINE static void tower_scale_planar_general(uint8_t* dst,
                                                            const uint8_t* src,
                                                            uint8_t k0,
                                                            uint8_t k1,
                                                            uint8_t k2,
                                                            size_t bytes) noexcept {
        const size_t vl = svcntb();
        const svbool_t pt = svptrue_b8();
        const svuint8x2_t t0 = sve2_load_lut(pt, k0);
        const svuint8x2_t t1 = sve2_load_lut(pt, k1);
        const svuint8x2_t t2 = sve2_load_lut(pt, k2);
        const svuint8_t m0f = svdup_n_u8(0x0Fu);
        const svuint8_t mf0 = svdup_n_u8(0xF0u);
        if (vl >= 32u) {
            const svbool_t p32 = svwhilelt_b8_u64(0u, 32u);
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                svuint8_t c0, c1;
                sve2_gf16_mul_planes(pt, svld1_u8(p32, src + off), svld1_u8(p32, src + off + 32u),
                                     t0, t1, t2, m0f, mf0, c0, c1);
                svst1_u8(p32, dst + off, c0);
                svst1_u8(p32, dst + off + 32u, c1);
            }
            return;
        }
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            svuint8_t c0a, c1a, c0b, c1b;
            sve2_gf16_mul_planes(pt, svld1_u8(pt, src + off),       svld1_u8(pt, src + off + 32u),
                                 t0, t1, t2, m0f, mf0, c0a, c1a);
            sve2_gf16_mul_planes(pt, svld1_u8(pt, src + off + 16u), svld1_u8(pt, src + off + 48u),
                                 t0, t1, t2, m0f, mf0, c0b, c1b);
            svst1_u8(pt, dst + off, c0a);       svst1_u8(pt, dst + off + 16u, c0b);
            svst1_u8(pt, dst + off + 32u, c1a); svst1_u8(pt, dst + off + 48u, c1b);
        }
    }

    CHEETAH_NOINLINE static void tower_scale_xor_planar_general(uint8_t* __restrict dst,
                                                                const uint8_t* __restrict src,
                                                                uint8_t k0,
                                                                uint8_t k1,
                                                                uint8_t k2,
                                                                size_t bytes) noexcept {
        const size_t vl = svcntb();
        const svbool_t pt = svptrue_b8();
        const svuint8x2_t t0 = sve2_load_lut(pt, k0);
        const svuint8x2_t t1 = sve2_load_lut(pt, k1);
        const svuint8x2_t t2 = sve2_load_lut(pt, k2);
        const svuint8_t m0f = svdup_n_u8(0x0Fu);
        const svuint8_t mf0 = svdup_n_u8(0xF0u);
        if (vl >= 32u) {
            const svbool_t p32 = svwhilelt_b8_u64(0u, 32u);
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                svuint8_t c0, c1;
                sve2_gf16_mul_planes(pt, svld1_u8(p32, src + off), svld1_u8(p32, src + off + 32u),
                                     t0, t1, t2, m0f, mf0, c0, c1);
                svst1_u8(p32, dst + off,       sveor_u8_x(pt, svld1_u8(p32, dst + off),       c0));
                svst1_u8(p32, dst + off + 32u, sveor_u8_x(pt, svld1_u8(p32, dst + off + 32u), c1));
            }
            return;
        }
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            svuint8_t c0a, c1a, c0b, c1b;
            sve2_gf16_mul_planes(pt, svld1_u8(pt, src + off),       svld1_u8(pt, src + off + 32u),
                                 t0, t1, t2, m0f, mf0, c0a, c1a);
            sve2_gf16_mul_planes(pt, svld1_u8(pt, src + off + 16u), svld1_u8(pt, src + off + 48u),
                                 t0, t1, t2, m0f, mf0, c0b, c1b);
            svst1_u8(pt, dst + off,       sveor_u8_x(pt, svld1_u8(pt, dst + off),       c0a));
            svst1_u8(pt, dst + off + 16u, sveor_u8_x(pt, svld1_u8(pt, dst + off + 16u), c0b));
            svst1_u8(pt, dst + off + 32u, sveor_u8_x(pt, svld1_u8(pt, dst + off + 32u), c1a));
            svst1_u8(pt, dst + off + 48u, sveor_u8_x(pt, svld1_u8(pt, dst + off + 48u), c1b));
        }
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_planar_general(uint8_t* __restrict x,
                                                             uint8_t* __restrict y,
                                                             uint8_t k0,
                                                             uint8_t k1,
                                                             uint8_t k2,
                                                             size_t bytes) noexcept {
        const size_t vl = svcntb();
        const svbool_t pt = svptrue_b8();
        const svuint8x2_t t0 = sve2_load_lut(pt, k0);
        const svuint8x2_t t1 = sve2_load_lut(pt, k1);
        const svuint8x2_t t2 = sve2_load_lut(pt, k2);
        const svuint8_t m0f = svdup_n_u8(0x0Fu);
        const svuint8_t mf0 = svdup_n_u8(0xF0u);
        if (vl >= 32u) {
            const svbool_t p32 = svwhilelt_b8_u64(0u, 32u);
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                const svuint8_t y0 = svld1_u8(p32, y + off);
                const svuint8_t y1 = svld1_u8(p32, y + off + 32u);
                svuint8_t c0, c1;
                sve2_gf16_mul_planes(pt, y0, y1, t0, t1, t2, m0f, mf0, c0, c1);
                const svuint8_t nx0 = sveor_u8_x(pt, svld1_u8(p32, x + off), c0);
                const svuint8_t nx1 = sveor_u8_x(pt, svld1_u8(p32, x + off + 32u), c1);
                svst1_u8(p32, x + off, nx0);       svst1_u8(p32, y + off, sveor_u8_x(pt, nx0, y0));
                svst1_u8(p32, x + off + 32u, nx1); svst1_u8(p32, y + off + 32u, sveor_u8_x(pt, nx1, y1));
            }
            return;
        }
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                const svuint8_t y0 = svld1_u8(pt, y + off + lane);
                const svuint8_t y1 = svld1_u8(pt, y + off + 32u + lane);
                svuint8_t c0, c1;
                sve2_gf16_mul_planes(pt, y0, y1, t0, t1, t2, m0f, mf0, c0, c1);
                const svuint8_t nx0 = sveor_u8_x(pt, svld1_u8(pt, x + off + lane), c0);
                const svuint8_t nx1 = sveor_u8_x(pt, svld1_u8(pt, x + off + 32u + lane), c1);
                svst1_u8(pt, x + off + lane, nx0);       svst1_u8(pt, y + off + lane, sveor_u8_x(pt, nx0, y0));
                svst1_u8(pt, x + off + 32u + lane, nx1); svst1_u8(pt, y + off + 32u + lane, sveor_u8_x(pt, nx1, y1));
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_planar_general(uint8_t* __restrict x,
                                                             uint8_t* __restrict y,
                                                             uint8_t k0,
                                                             uint8_t k1,
                                                             uint8_t k2,
                                                             size_t bytes) noexcept {
        const size_t vl = svcntb();
        const svbool_t pt = svptrue_b8();
        const svuint8x2_t t0 = sve2_load_lut(pt, k0);
        const svuint8x2_t t1 = sve2_load_lut(pt, k1);
        const svuint8x2_t t2 = sve2_load_lut(pt, k2);
        const svuint8_t m0f = svdup_n_u8(0x0Fu);
        const svuint8_t mf0 = svdup_n_u8(0xF0u);
        if (vl >= 32u) {
            const svbool_t p32 = svwhilelt_b8_u64(0u, 32u);
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                const svuint8_t x0 = svld1_u8(p32, x + off);
                const svuint8_t x1 = svld1_u8(p32, x + off + 32u);
                const svuint8_t ny0 = sveor_u8_x(pt, x0, svld1_u8(p32, y + off));
                const svuint8_t ny1 = sveor_u8_x(pt, x1, svld1_u8(p32, y + off + 32u));
                svst1_u8(p32, y + off, ny0);
                svst1_u8(p32, y + off + 32u, ny1);
                svuint8_t c0, c1;
                sve2_gf16_mul_planes(pt, ny0, ny1, t0, t1, t2, m0f, mf0, c0, c1);
                svst1_u8(p32, x + off, sveor_u8_x(pt, x0, c0));
                svst1_u8(p32, x + off + 32u, sveor_u8_x(pt, x1, c1));
            }
            return;
        }
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                const svuint8_t x0 = svld1_u8(pt, x + off + lane);
                const svuint8_t x1 = svld1_u8(pt, x + off + 32u + lane);
                const svuint8_t ny0 = sveor_u8_x(pt, x0, svld1_u8(pt, y + off + lane));
                const svuint8_t ny1 = sveor_u8_x(pt, x1, svld1_u8(pt, y + off + 32u + lane));
                svst1_u8(pt, y + off + lane, ny0);
                svst1_u8(pt, y + off + 32u + lane, ny1);
                svuint8_t c0, c1;
                sve2_gf16_mul_planes(pt, ny0, ny1, t0, t1, t2, m0f, mf0, c0, c1);
                svst1_u8(pt, x + off + lane, sveor_u8_x(pt, x0, c0));
                svst1_u8(pt, x + off + 32u + lane, sveor_u8_x(pt, x1, c1));
            }
        }
    }

    // ========================================================================
    // VLA SVE2 GF(2^32) Planar Kernels (<= 20/32 Z-regs live; 0 preheader/loop Z spills!)
    // ========================================================================

    static CHEETAH_FORCE_INLINE void sve2_tw32_mul_planes(
        svbool_t pt,
        svuint8_t a0, svuint8_t a1, svuint8_t a2, svuint8_t a3,
        const cheetah_core::Tower32Twiddle& tw,
        svuint8x2_t m1_0, svuint8x2_t m1_1, svuint8x2_t m1_2,
        svuint8_t m0f, svuint8_t mf0,
        svuint8_t& c0, svuint8_t& c1, svuint8_t& c2, svuint8_t& c3) noexcept {
        if (tw.kind == cheetah_core::Twiddle32Kind::ImaginaryV) {
            sve2_gf16_mul_planes(pt, a2, a3, m1_0, m1_1, m1_2, m0f, mf0, c0, c1);
            const svuint8_t s0 = sveor_u8_x(pt, a0, a2);
            const svuint8_t s1 = sveor_u8_x(pt, a1, a3);
            const svuint8x2_t m2_0 = sve2_load_lut(pt, tw.m2.k0);
            const svuint8x2_t m2_1 = sve2_load_lut(pt, tw.m2.k1);
            const svuint8x2_t m2_2 = sve2_load_lut(pt, tw.m2.k2);
            sve2_gf16_mul_planes(pt, s0, s1, m2_0, m2_1, m2_2, m0f, mf0, c2, c3);
            return;
        }
        svuint8_t p0_lo, p0_hi, p1_lo, p1_hi;
        {
            const svuint8x2_t m0_0 = sve2_load_lut(pt, tw.m0.k0);
            const svuint8x2_t m0_1 = sve2_load_lut(pt, tw.m0.k1);
            const svuint8x2_t m0_2 = sve2_load_lut(pt, tw.m0.k2);
            sve2_gf16_mul_planes(pt, a0, a1, m0_0, m0_1, m0_2, m0f, mf0, p0_lo, p0_hi);
        }
        sve2_gf16_mul_planes(pt, a2, a3, m1_0, m1_1, m1_2, m0f, mf0, p1_lo, p1_hi);
        c0 = sveor_u8_x(pt, p0_lo, p1_lo);
        c1 = sveor_u8_x(pt, p0_hi, p1_hi);
        if (tw.kind == cheetah_core::Twiddle32Kind::DiagonalV) {
            c2 = p0_lo;
            c3 = p0_hi;
            return;
        }
        svuint8_t p2_lo, p2_hi;
        const svuint8_t s0 = sveor_u8_x(pt, a0, a2);
        const svuint8_t s1 = sveor_u8_x(pt, a1, a3);
        {
            const svuint8x2_t m2_0 = sve2_load_lut(pt, tw.m2.k0);
            const svuint8x2_t m2_1 = sve2_load_lut(pt, tw.m2.k1);
            const svuint8x2_t m2_2 = sve2_load_lut(pt, tw.m2.k2);
            sve2_gf16_mul_planes(pt, s0, s1, m2_0, m2_1, m2_2, m0f, mf0, p2_lo, p2_hi);
        }
        c2 = sveor_u8_x(pt, p0_lo, p2_lo);
        c3 = sveor_u8_x(pt, p0_hi, p2_hi);
    }

    CHEETAH_NOINLINE static void tower32_scale(uint8_t* dst,
                                               const uint8_t* src,
                                               const cheetah_core::Tower32Twiddle& tw,
                                               size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) { std::memset(dst, 0, bytes); return; }
        if (tw.kind == Twiddle32Kind::One) { if (dst != src) std::memcpy(dst, src, bytes); return; }
        if (tw.kind == Twiddle32Kind::GF256) { scale_buf(dst, src, bytes, tw.m0.k0); return; }
        if (tw.kind == Twiddle32Kind::GF65536) {
            if (tw.m0.kind == cheetah_core::TwiddleKind::Zero) { std::memset(dst, 0, bytes); return; }
            if (tw.m0.kind == cheetah_core::TwiddleKind::One) { if (dst != src) std::memcpy(dst, src, bytes); return; }
            if (tw.m0.kind == cheetah_core::TwiddleKind::Subfield) { scale_buf(dst, src, bytes, tw.m0.k0); return; }
            tower_scale_planar_general(dst, src, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const size_t vl = svcntb();
        const svbool_t pt = svptrue_b8();
        const svuint8_t m0f = svdup_n_u8(0x0Fu);
        const svuint8_t mf0 = svdup_n_u8(0xF0u);
        const svuint8x2_t m1_0 = sve2_load_lut(pt, tw.m1.k0);
        const svuint8x2_t m1_1 = sve2_load_lut(pt, tw.m1.k1);
        const svuint8x2_t m1_2 = sve2_load_lut(pt, tw.m1.k2);
        if (vl >= 32u) {
            const svbool_t p32 = svwhilelt_b8_u64(0u, 32u);
            for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
                const uint8_t* sp = src + off;
                svuint8_t c0, c1, c2, c3;
                sve2_tw32_mul_planes(pt,
                                     svld1_u8(p32, sp),       svld1_u8(p32, sp + 32u),
                                     svld1_u8(p32, sp + 64u), svld1_u8(p32, sp + 96u),
                                     tw, m1_0, m1_1, m1_2, m0f, mf0, c0, c1, c2, c3);
                uint8_t* dp = dst + off;
                svst1_u8(p32, dp, c0);       svst1_u8(p32, dp + 32u, c1);
                svst1_u8(p32, dp + 64u, c2); svst1_u8(p32, dp + 96u, c3);
            }
            return;
        }
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                const uint8_t* sp = src + off + lane;
                svuint8_t c0, c1, c2, c3;
                sve2_tw32_mul_planes(pt,
                                     svld1_u8(pt, sp),       svld1_u8(pt, sp + 32u),
                                     svld1_u8(pt, sp + 64u), svld1_u8(pt, sp + 96u),
                                     tw, m1_0, m1_1, m1_2, m0f, mf0, c0, c1, c2, c3);
                uint8_t* dp = dst + off + lane;
                svst1_u8(pt, dp, c0);       svst1_u8(pt, dp + 32u, c1);
                svst1_u8(pt, dp + 64u, c2); svst1_u8(pt, dp + 96u, c3);
            }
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
            if (tw.m0.kind == cheetah_core::TwiddleKind::Zero) return;
            if (tw.m0.kind == cheetah_core::TwiddleKind::One) { xor_buf(dst, src, bytes); return; }
            if (tw.m0.kind == cheetah_core::TwiddleKind::Subfield) { scale_xor_buf(dst, src, bytes, tw.m0.k0); return; }
            tower_scale_xor_planar_general(dst, src, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const size_t vl = svcntb();
        const svbool_t pt = svptrue_b8();
        const svuint8_t m0f = svdup_n_u8(0x0Fu);
        const svuint8_t mf0 = svdup_n_u8(0xF0u);
        const svuint8x2_t m1_0 = sve2_load_lut(pt, tw.m1.k0);
        const svuint8x2_t m1_1 = sve2_load_lut(pt, tw.m1.k1);
        const svuint8x2_t m1_2 = sve2_load_lut(pt, tw.m1.k2);
        if (vl >= 32u) {
            const svbool_t p32 = svwhilelt_b8_u64(0u, 32u);
            for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
                const uint8_t* sp = src + off;
                svuint8_t c0, c1, c2, c3;
                sve2_tw32_mul_planes(pt,
                                     svld1_u8(p32, sp),       svld1_u8(p32, sp + 32u),
                                     svld1_u8(p32, sp + 64u), svld1_u8(p32, sp + 96u),
                                     tw, m1_0, m1_1, m1_2, m0f, mf0, c0, c1, c2, c3);
                uint8_t* dp = dst + off;
                svst1_u8(p32, dp,       sveor_u8_x(pt, svld1_u8(p32, dp),       c0));
                svst1_u8(p32, dp + 32u, sveor_u8_x(pt, svld1_u8(p32, dp + 32u), c1));
                svst1_u8(p32, dp + 64u, sveor_u8_x(pt, svld1_u8(p32, dp + 64u), c2));
                svst1_u8(p32, dp + 96u, sveor_u8_x(pt, svld1_u8(p32, dp + 96u), c3));
            }
            return;
        }
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                const uint8_t* sp = src + off + lane;
                svuint8_t c0, c1, c2, c3;
                sve2_tw32_mul_planes(pt,
                                     svld1_u8(pt, sp),       svld1_u8(pt, sp + 32u),
                                     svld1_u8(pt, sp + 64u), svld1_u8(pt, sp + 96u),
                                     tw, m1_0, m1_1, m1_2, m0f, mf0, c0, c1, c2, c3);
                uint8_t* dp = dst + off + lane;
                svst1_u8(pt, dp,       sveor_u8_x(pt, svld1_u8(pt, dp),       c0));
                svst1_u8(pt, dp + 32u, sveor_u8_x(pt, svld1_u8(pt, dp + 32u), c1));
                svst1_u8(pt, dp + 64u, sveor_u8_x(pt, svld1_u8(pt, dp + 64u), c2));
                svst1_u8(pt, dp + 96u, sveor_u8_x(pt, svld1_u8(pt, dp + 96u), c3));
            }
        }
    }

    CHEETAH_NOINLINE static void tower32_r2_fwd(uint8_t* __restrict x,
                                                uint8_t* __restrict y,
                                                const cheetah_core::Tower32Twiddle& tw,
                                                size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) { xor_buf(y, x, bytes); return; }
        if (tw.kind == Twiddle32Kind::One) { gf8_r2_fwd(x, y, bytes, 1u); return; }
        if (tw.kind == Twiddle32Kind::GF256) { gf8_r2_fwd(x, y, bytes, tw.m0.k0); return; }
        if (tw.kind == Twiddle32Kind::GF65536) {
            if (tw.m0.kind == cheetah_core::TwiddleKind::Zero) { xor_buf(y, x, bytes); return; }
            if (tw.m0.kind == cheetah_core::TwiddleKind::One) { gf8_r2_fwd(x, y, bytes, 1u); return; }
            if (tw.m0.kind == cheetah_core::TwiddleKind::Subfield) { gf8_r2_fwd(x, y, bytes, tw.m0.k0); return; }
            tower_r2_fwd_planar_general(x, y, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const size_t vl = svcntb();
        const svbool_t pt = svptrue_b8();
        const svuint8_t m0f = svdup_n_u8(0x0Fu);
        const svuint8_t mf0 = svdup_n_u8(0xF0u);
        const svuint8x2_t m1_0 = sve2_load_lut(pt, tw.m1.k0);
        const svuint8x2_t m1_1 = sve2_load_lut(pt, tw.m1.k1);
        const svuint8x2_t m1_2 = sve2_load_lut(pt, tw.m1.k2);
        if (vl >= 32u) {
            const svbool_t p32 = svwhilelt_b8_u64(0u, 32u);
            for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
                uint8_t* xp = x + off;
                uint8_t* yp = y + off;
                const svuint8_t y0 = svld1_u8(p32, yp),       y1 = svld1_u8(p32, yp + 32u);
                const svuint8_t y2 = svld1_u8(p32, yp + 64u), y3 = svld1_u8(p32, yp + 96u);
                svuint8_t c0, c1, c2, c3;
                sve2_tw32_mul_planes(pt, y0, y1, y2, y3, tw, m1_0, m1_1, m1_2, m0f, mf0, c0, c1, c2, c3);
                const svuint8_t nx0 = sveor_u8_x(pt, svld1_u8(p32, xp), c0);
                svst1_u8(p32, xp, nx0);       svst1_u8(p32, yp, sveor_u8_x(pt, nx0, y0));
                const svuint8_t nx1 = sveor_u8_x(pt, svld1_u8(p32, xp + 32u), c1);
                svst1_u8(p32, xp + 32u, nx1); svst1_u8(p32, yp + 32u, sveor_u8_x(pt, nx1, y1));
                const svuint8_t nx2 = sveor_u8_x(pt, svld1_u8(p32, xp + 64u), c2);
                svst1_u8(p32, xp + 64u, nx2); svst1_u8(p32, yp + 64u, sveor_u8_x(pt, nx2, y2));
                const svuint8_t nx3 = sveor_u8_x(pt, svld1_u8(p32, xp + 96u), c3);
                svst1_u8(p32, xp + 96u, nx3); svst1_u8(p32, yp + 96u, sveor_u8_x(pt, nx3, y3));
            }
            return;
        }
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                uint8_t* xp = x + off + lane;
                uint8_t* yp = y + off + lane;
                const svuint8_t y0 = svld1_u8(pt, yp),       y1 = svld1_u8(pt, yp + 32u);
                const svuint8_t y2 = svld1_u8(pt, yp + 64u), y3 = svld1_u8(pt, yp + 96u);
                svuint8_t c0, c1, c2, c3;
                sve2_tw32_mul_planes(pt, y0, y1, y2, y3, tw, m1_0, m1_1, m1_2, m0f, mf0, c0, c1, c2, c3);
                const svuint8_t nx0 = sveor_u8_x(pt, svld1_u8(pt, xp), c0);
                svst1_u8(pt, xp, nx0);       svst1_u8(pt, yp, sveor_u8_x(pt, nx0, y0));
                const svuint8_t nx1 = sveor_u8_x(pt, svld1_u8(pt, xp + 32u), c1);
                svst1_u8(pt, xp + 32u, nx1); svst1_u8(pt, yp + 32u, sveor_u8_x(pt, nx1, y1));
                const svuint8_t nx2 = sveor_u8_x(pt, svld1_u8(pt, xp + 64u), c2);
                svst1_u8(pt, xp + 64u, nx2); svst1_u8(pt, yp + 64u, sveor_u8_x(pt, nx2, y2));
                const svuint8_t nx3 = sveor_u8_x(pt, svld1_u8(pt, xp + 96u), c3);
                svst1_u8(pt, xp + 96u, nx3); svst1_u8(pt, yp + 96u, sveor_u8_x(pt, nx3, y3));
            }
        }
    }

    CHEETAH_NOINLINE static void tower32_r2_inv(uint8_t* __restrict x,
                                                uint8_t* __restrict y,
                                                const cheetah_core::Tower32Twiddle& tw,
                                                size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) { xor_buf(y, x, bytes); return; }
        if (tw.kind == Twiddle32Kind::One) { gf8_r2_inv(x, y, bytes, 1u); return; }
        if (tw.kind == Twiddle32Kind::GF256) { gf8_r2_inv(x, y, bytes, tw.m0.k0); return; }
        if (tw.kind == Twiddle32Kind::GF65536) {
            if (tw.m0.kind == cheetah_core::TwiddleKind::Zero) { xor_buf(y, x, bytes); return; }
            if (tw.m0.kind == cheetah_core::TwiddleKind::One) { gf8_r2_inv(x, y, bytes, 1u); return; }
            if (tw.m0.kind == cheetah_core::TwiddleKind::Subfield) { gf8_r2_inv(x, y, bytes, tw.m0.k0); return; }
            tower_r2_inv_planar_general(x, y, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const size_t vl = svcntb();
        const svbool_t pt = svptrue_b8();
        const svuint8_t m0f = svdup_n_u8(0x0Fu);
        const svuint8_t mf0 = svdup_n_u8(0xF0u);
        const svuint8x2_t m1_0 = sve2_load_lut(pt, tw.m1.k0);
        const svuint8x2_t m1_1 = sve2_load_lut(pt, tw.m1.k1);
        const svuint8x2_t m1_2 = sve2_load_lut(pt, tw.m1.k2);
        if (vl >= 32u) {
            const svbool_t p32 = svwhilelt_b8_u64(0u, 32u);
            for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
                uint8_t* xp = x + off;
                uint8_t* yp = y + off;
                const svuint8_t ny0 = sveor_u8_x(pt, svld1_u8(p32, xp),       svld1_u8(p32, yp));
                const svuint8_t ny1 = sveor_u8_x(pt, svld1_u8(p32, xp + 32u), svld1_u8(p32, yp + 32u));
                const svuint8_t ny2 = sveor_u8_x(pt, svld1_u8(p32, xp + 64u), svld1_u8(p32, yp + 64u));
                const svuint8_t ny3 = sveor_u8_x(pt, svld1_u8(p32, xp + 96u), svld1_u8(p32, yp + 96u));
                svst1_u8(p32, yp, ny0);       svst1_u8(p32, yp + 32u, ny1);
                svst1_u8(p32, yp + 64u, ny2); svst1_u8(p32, yp + 96u, ny3);
                svuint8_t c0, c1, c2, c3;
                sve2_tw32_mul_planes(pt, ny0, ny1, ny2, ny3, tw, m1_0, m1_1, m1_2, m0f, mf0, c0, c1, c2, c3);
                svst1_u8(p32, xp,       sveor_u8_x(pt, svld1_u8(p32, xp),       c0));
                svst1_u8(p32, xp + 32u, sveor_u8_x(pt, svld1_u8(p32, xp + 32u), c1));
                svst1_u8(p32, xp + 64u, sveor_u8_x(pt, svld1_u8(p32, xp + 64u), c2));
                svst1_u8(p32, xp + 96u, sveor_u8_x(pt, svld1_u8(p32, xp + 96u), c3));
            }
            return;
        }
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                uint8_t* xp = x + off + lane;
                uint8_t* yp = y + off + lane;
                const svuint8_t ny0 = sveor_u8_x(pt, svld1_u8(pt, xp),       svld1_u8(pt, yp));
                const svuint8_t ny1 = sveor_u8_x(pt, svld1_u8(pt, xp + 32u), svld1_u8(pt, yp + 32u));
                const svuint8_t ny2 = sveor_u8_x(pt, svld1_u8(pt, xp + 64u), svld1_u8(pt, yp + 64u));
                const svuint8_t ny3 = sveor_u8_x(pt, svld1_u8(pt, xp + 96u), svld1_u8(pt, yp + 96u));
                svst1_u8(pt, yp, ny0);       svst1_u8(pt, yp + 32u, ny1);
                svst1_u8(pt, yp + 64u, ny2); svst1_u8(pt, yp + 96u, ny3);
                svuint8_t c0, c1, c2, c3;
                sve2_tw32_mul_planes(pt, ny0, ny1, ny2, ny3, tw, m1_0, m1_1, m1_2, m0f, mf0, c0, c1, c2, c3);
                svst1_u8(pt, xp,       sveor_u8_x(pt, svld1_u8(pt, xp),       c0));
                svst1_u8(pt, xp + 32u, sveor_u8_x(pt, svld1_u8(pt, xp + 32u), c1));
                svst1_u8(pt, xp + 64u, sveor_u8_x(pt, svld1_u8(pt, xp + 64u), c2));
                svst1_u8(pt, xp + 96u, sveor_u8_x(pt, svld1_u8(pt, xp + 96u), c3));
            }
        }
    }

#if !defined(__AARCH64EB__)
    // VLA SVE2 PMULLB/PMULLT dynamic pointwise multiply & 256-point Horner root finder.
    CHEETAH_NOINLINE static void pointwise_mul_gf8(uint8_t* dst,
                                                   const uint8_t* a,
                                                   const uint8_t* b,
                                                   size_t count) noexcept {
        if (count == 0u) return;
        const size_t vl = svcntb();
        const svbool_t pt = svptrue_b8();
        const svuint8_t red_lo = svld1rq_u8(pt, kSplitNibbleTbl.lo[0x1Du]);
        const svuint8_t red_hi = svld1rq_u8(pt, kSplitNibbleTbl.hi[0x1Du]);
        const svuint8_t m0f = svdup_n_u8(0x0Fu);
        const size_t vl2 = vl * 2u;
        size_t i = 0u;
        for (; i + vl2 <= count; i += vl2) {
            svst1_u8(pt, dst + i,
                     sve2_pmull_gf8_mul_vec(pt, svld1_u8(pt, a + i), svld1_u8(pt, b + i), red_lo, red_hi, m0f));
            svst1_u8(pt, dst + i + vl,
                     sve2_pmull_gf8_mul_vec(pt, svld1_u8(pt, a + i + vl), svld1_u8(pt, b + i + vl), red_lo, red_hi, m0f));
        }
        while (i < count) {
            const svbool_t pg = svwhilelt_b8_u64(i, count);
            svst1_u8(pg, dst + i,
                     sve2_pmull_gf8_mul_vec(pt, svld1_u8(pg, a + i), svld1_u8(pg, b + i), red_lo, red_hi, m0f));
            i += vl;
        }
    }

    CHEETAH_NOINLINE static void eval_poly_gf8_256(const uint8_t* coeffs,
                                                   size_t len,
                                                   uint64_t root_bits[4]) noexcept {
        if (len == 0u) {
            root_bits[0] = root_bits[1] = root_bits[2] = root_bits[3] = ~uint64_t{0u};
            return;
        }
        alignas(16) static constexpr uint8_t kBitWeights[16] = {
            1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
            1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u
        };
        const size_t vl = svcntb();
        const svbool_t pt = svptrue_b8();
        const svuint8_t red_lo = svld1rq_u8(pt, kNibblePairTbl.entry[0x1Du].lo);
        const svuint8_t red_hi = svld1rq_u8(pt, kNibblePairTbl.entry[0x1Du].hi);
        const svuint8_t m0f = svdup_n_u8(0x0Fu);
        const uint8x16_t weights = vld1q_u8(kBitWeights);
        const uint8x16_t zero16 = vdupq_n_u8(0u);
        const svuint8_t c_top = svdup_n_u8(coeffs[len - 1u]);

        auto pack64 = [&](uint8x16_t v0, uint8x16_t v1, uint8x16_t v2, uint8x16_t v3) noexcept -> uint64_t {
            const uint8x16_t m0 = vandq_u8(vceqq_u8(v0, zero16), weights);
            const uint8x16_t m1 = vandq_u8(vceqq_u8(v1, zero16), weights);
            const uint8x16_t m2 = vandq_u8(vceqq_u8(v2, zero16), weights);
            const uint8x16_t m3 = vandq_u8(vceqq_u8(v3, zero16), weights);
            const uint8x16_t q0 = vpaddq_u8(vpaddq_u8(m0, m1), vpaddq_u8(m2, m3));
            const uint8x8_t r8 = vpadd_u8(vget_low_u8(q0), vget_high_u8(q0));
            uint8_t b[8];
            vst1_u8(b, r8);
            return static_cast<uint64_t>(b[0]) |
                   (static_cast<uint64_t>(b[1]) << 8u) |
                   (static_cast<uint64_t>(b[2]) << 16u) |
                   (static_cast<uint64_t>(b[3]) << 24u) |
                   (static_cast<uint64_t>(b[4]) << 32u) |
                   (static_cast<uint64_t>(b[5]) << 40u) |
                   (static_cast<uint64_t>(b[6]) << 48u) |
                   (static_cast<uint64_t>(b[7]) << 56u);
        };

#if !defined(__ARM_NEON_SVE_BRIDGE)
        alignas(64) uint8_t vals[64];
#endif
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint8_t base = static_cast<uint8_t>(q * 64u);
            if (vl >= 64u) {
                const svuint8_t x0 = svindex_u8(base, 1u);
                svuint8_t a0 = c_top;
                for (size_t j = len - 1u; j-- > 0u;) {
                    const svuint8_t c = svdup_n_u8(coeffs[j]);
                    a0 = sveor_u8_x(pt, sve2_pmull_gf8_mul_vec(pt, a0, x0, red_lo, red_hi, m0f), c);
                }
#if defined(__ARM_NEON_SVE_BRIDGE)
                root_bits[q] = pack64(svget_neonq_u8(a0), svget_neonq_u8(svext_u8(a0, a0, 16)),
                                     svget_neonq_u8(svext_u8(a0, a0, 32)), svget_neonq_u8(svext_u8(a0, a0, 48)));
#else
                svst1_u8(svwhilelt_b8_u64(0u, 64u), vals, a0);
#endif
            } else if (vl >= 32u) {
                const svuint8_t x0 = svindex_u8(base, 1u);
                const svuint8_t x1 = svindex_u8(static_cast<uint8_t>(base + 32u), 1u);
                svuint8_t a0 = c_top, a1 = c_top;
                for (size_t j = len - 1u; j-- > 0u;) {
                    const svuint8_t c = svdup_n_u8(coeffs[j]);
                    a0 = sveor_u8_x(pt, sve2_pmull_gf8_mul_vec(pt, a0, x0, red_lo, red_hi, m0f), c);
                    a1 = sveor_u8_x(pt, sve2_pmull_gf8_mul_vec(pt, a1, x1, red_lo, red_hi, m0f), c);
                }
#if defined(__ARM_NEON_SVE_BRIDGE)
                root_bits[q] = pack64(svget_neonq_u8(a0), svget_neonq_u8(svext_u8(a0, a0, 16)),
                                     svget_neonq_u8(a1), svget_neonq_u8(svext_u8(a1, a1, 16)));
#else
                const svbool_t p32 = svwhilelt_b8_u64(0u, 32u);
                svst1_u8(p32, vals, a0);
                svst1_u8(p32, vals + 32u, a1);
#endif
            } else {
                const svuint8_t x0 = svindex_u8(base, 1u);
                const svuint8_t x1 = svindex_u8(static_cast<uint8_t>(base + 16u), 1u);
                const svuint8_t x2 = svindex_u8(static_cast<uint8_t>(base + 32u), 1u);
                const svuint8_t x3 = svindex_u8(static_cast<uint8_t>(base + 48u), 1u);
                svuint8_t a0 = c_top, a1 = c_top, a2 = c_top, a3 = c_top;
                for (size_t j = len - 1u; j-- > 0u;) {
                    const svuint8_t c = svdup_n_u8(coeffs[j]);
                    a0 = sveor_u8_x(pt, sve2_pmull_gf8_mul_vec(pt, a0, x0, red_lo, red_hi, m0f), c);
                    a1 = sveor_u8_x(pt, sve2_pmull_gf8_mul_vec(pt, a1, x1, red_lo, red_hi, m0f), c);
                    a2 = sveor_u8_x(pt, sve2_pmull_gf8_mul_vec(pt, a2, x2, red_lo, red_hi, m0f), c);
                    a3 = sveor_u8_x(pt, sve2_pmull_gf8_mul_vec(pt, a3, x3, red_lo, red_hi, m0f), c);
                }
#if defined(__ARM_NEON_SVE_BRIDGE)
                root_bits[q] = pack64(svget_neonq_u8(a0), svget_neonq_u8(a1), svget_neonq_u8(a2), svget_neonq_u8(a3));
#else
                svst1_u8(pt, vals, a0);
                svst1_u8(pt, vals + 16u, a1);
                svst1_u8(pt, vals + 32u, a2);
                svst1_u8(pt, vals + 48u, a3);
#endif
            }
#if !defined(__ARM_NEON_SVE_BRIDGE)
            root_bits[q] = pack64(vld1q_u8(vals), vld1q_u8(vals + 16), vld1q_u8(vals + 32), vld1q_u8(vals + 48));
#endif
        }
    }
#endif
};

}  // namespace

#include "portable_kernels_template.hpp"

namespace cheetah_core::portable {

const PortableKernelTable& get_portable_kernels_sve2() noexcept {
    return PortableKernelImpl<Sve2Ops>::portable_table();
}

void gf8_delta_sve2(uint8_t* const* dsts, uint32_t rows, const uint8_t* src,
                       const uint8_t* other, const uint8_t* coeffs, bool ones, size_t len) noexcept {
    Sve2Ops::gf8_delta(dsts, rows, src, other, coeffs, ones, len);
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
