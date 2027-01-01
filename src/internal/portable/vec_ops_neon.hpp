#pragma once

// Pure ARM NEON VecOps (AArch64 vqtbl1q_u8 + baseline ARMv8-A PMULL.P8 deferred
// 0x11D reduction + compile-guarded ARMv8.2-SHA3 EOR3; ARMv7 32-bit vtbl2_u8).
// Targets Raspberry Pi 3/4/5, Apple Silicon (M1-M4), AWS Graviton, Snapdragon ARM64.
// Zero STL, zero COMDAT, zero +crypto/+sha3 flags required.

#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_ARM64)
# include <arm64_neon.h>
#else
# include <arm_neon.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "cheetah_compiler.hpp"
#include "core/gf65536_tower.hpp"
#include "split_nibble_tables.hpp"

namespace {

// 3-operand XOR: single-instruction EOR3 on ARMv8.2-SHA3 (Apple Silicon M1-M4,
// Graviton 3/4 with +sha3), portable 2-op EOR fallback on baseline ARMv8-A / ARMv7.
CHEETAH_FORCE_INLINE uint8x16_t neon_xor3(
    uint8x16_t a, uint8x16_t b, uint8x16_t c) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_SHA3) && !defined(CHEETAH_BASELINE_ARMV80_ONLY) && (!defined(_MSC_VER) || defined(__clang__))
    return veor3q_u8(a, b, c);
#else
    return veorq_u8(a, veorq_u8(b, c));
#endif
}

#if defined(__aarch64__) || defined(_M_ARM64)

struct NeonTbl {
    uint8x16_t lo;
    uint8x16_t hi;
};

CHEETAH_FORCE_INLINE NeonTbl neon_load_tbl(const uint8_t* lo_ptr,
                                           const uint8_t* hi_ptr) noexcept {
    return NeonTbl{vld1q_u8(lo_ptr), vld1q_u8(hi_ptr)};
}

CHEETAH_FORCE_INLINE NeonTbl neon_load_lut(uint8_t c) noexcept {
    const NibblePair& p = kNibblePairTbl.entry[c];
    return NeonTbl{vld1q_u8(p.lo), vld1q_u8(p.hi)};
}

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_nibbles(
    uint8x16_t lo_nib, uint8x16_t hi_nib, NeonTbl tbl) noexcept {
    return veorq_u8(vqtbl1q_u8(tbl.lo, lo_nib), vqtbl1q_u8(tbl.hi, hi_nib));
}

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_xor_nibbles(
    uint8x16_t acc, uint8x16_t lo_nib, uint8x16_t hi_nib, NeonTbl tbl) noexcept {
    return neon_xor3(acc, vqtbl1q_u8(tbl.lo, lo_nib), vqtbl1q_u8(tbl.hi, hi_nib));
}

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_vec(
    uint8x16_t x, NeonTbl tbl, uint8x16_t mask_0f) noexcept {
    const uint8x16_t lo_nib = vandq_u8(x, mask_0f);
    const uint8x16_t hi_nib = vshrq_n_u8(x, 4);
    return neon_gf_mul_nibbles(lo_nib, hi_nib, tbl);
}

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_xor_vec(
    uint8x16_t acc, uint8x16_t x, NeonTbl tbl, uint8x16_t mask_0f) noexcept {
    const uint8x16_t lo_nib = vandq_u8(x, mask_0f);
    const uint8x16_t hi_nib = vshrq_n_u8(x, 4);
    return neon_gf_mul_xor_nibbles(acc, lo_nib, hi_nib, tbl);
}

// ----------------------------------------------------------------------------
// Baseline ARMv8-A PMULL.P8 (mandatory ASIMD, NO +crypto!) + Deferred 0x11D
// Reduction Helpers (AArch64-only: uses vmull_high_p8, vuzp1q_u8, vuzp2q_u8)
// ----------------------------------------------------------------------------

CHEETAH_FORCE_INLINE poly8x16_t neon_dup_p8(uint8_t c) noexcept {
    return vreinterpretq_p8_u8(vdupq_n_u8(c));
}

CHEETAH_FORCE_INLINE poly8x16_t neon_ld1r_p8(const uint8_t* p) noexcept {
    return vreinterpretq_p8_u8(vld1q_dup_u8(p));
}

// Accumulates 16-lane unreduced 8x8 -> 15-bit carryless products into (acc_lo, acc_hi).
CHEETAH_FORCE_INLINE void neon_pmull_p8_acc(
    uint8x16_t& acc_lo, uint8x16_t& acc_hi,
    poly8x16_t pa, poly8x16_t pb) noexcept {
    const poly16x8_t p_lo = vmull_p8(vget_low_p8(pa), vget_low_p8(pb));
    const poly16x8_t p_hi = vmull_high_p8(pa, pb);
    acc_lo = veorq_u8(acc_lo, vreinterpretq_u8_p16(p_lo));
    acc_hi = veorq_u8(acc_hi, vreinterpretq_u8_p16(p_hi));
}

// 2-pair unreduced PMULL.P8 accumulate (fuses 3-way XOR into EOR3 when +sha3).
CHEETAH_FORCE_INLINE void neon_pmull_p8_acc2(
    uint8x16_t& acc_lo, uint8x16_t& acc_hi,
    poly8x16_t pa0, poly8x16_t pb0,
    poly8x16_t pa1, poly8x16_t pb1) noexcept {
    const uint8x16_t p0_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa0), vget_low_p8(pb0)));
    const uint8x16_t p0_hi = vreinterpretq_u8_p16(vmull_high_p8(pa0, pb0));
    const uint8x16_t p1_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa1), vget_low_p8(pb1)));
    const uint8x16_t p1_hi = vreinterpretq_u8_p16(vmull_high_p8(pa1, pb1));
    acc_lo = neon_xor3(acc_lo, p0_lo, p1_lo);
    acc_hi = neon_xor3(acc_hi, p0_hi, p1_hi);
}

// Exact deferred 0x11D reduction of 16 unreduced 15-bit products (acc_lo, acc_hi):
//   P(x) = P_lo(x) ^ (P_hi(x) * x^8 mod 0x11D)
//        = P_lo ^ RED_LO[P_hi & 0x0F] ^ RED_HI[P_hi >> 4]
// where RED_LO = kSplitNibbleTbl.lo[0x1D] and RED_HI = kSplitNibbleTbl.hi[0x1D]
// (pre-reducing bits 8..10 of (hi_nib << 4) * 0x1D inside RED_HI!).
CHEETAH_FORCE_INLINE uint8x16_t neon_reduce_pmull_p8(
    uint8x16_t acc_lo, uint8x16_t acc_hi,
    uint8x16_t red_lo_tbl, uint8x16_t red_hi_tbl,
    uint8x16_t mask_0f) noexcept {
#if defined(__AARCH64EB__)
    const uint16x8_t u_lo = vreinterpretq_u16_u8(acc_lo);
    const uint16x8_t u_hi = vreinterpretq_u16_u8(acc_hi);
    const uint8x16_t lo_bytes = vcombine_u8(vmovn_u16(u_lo), vmovn_u16(u_hi));
    const uint8x16_t hi_bytes = vcombine_u8(vshrn_n_u16(u_lo, 8), vshrn_n_u16(u_hi, 8));
#else
    const uint8x16_t lo_bytes = vuzp1q_u8(acc_lo, acc_hi);
    const uint8x16_t hi_bytes = vuzp2q_u8(acc_lo, acc_hi);
#endif
    const uint8x16_t r_lo = vqtbl1q_u8(red_lo_tbl, vandq_u8(hi_bytes, mask_0f));
    const uint8x16_t r_hi = vqtbl1q_u8(red_hi_tbl, vshrq_n_u8(hi_bytes, 4));
    return neon_xor3(lo_bytes, r_lo, r_hi);
}

// Endian-independent horizontal XOR of 16 unreduced 15-bit products + single 0x11D reduction.
CHEETAH_FORCE_INLINE uint8_t neon_h_xor_reduce_pmull_p8(
    uint8x16_t acc_lo, uint8x16_t acc_hi) noexcept {
    const uint16x8_t sum8 = vreinterpretq_u16_u8(veorq_u8(acc_lo, acc_hi));
    const uint16x4_t sum4 = veor_u16(vget_low_u16(sum8), vget_high_u16(sum8));
    uint16_t tmp[4];
    vst1_u16(tmp, sum4);
    const uint16_t u = static_cast<uint16_t>(tmp[0] ^ tmp[1] ^ tmp[2] ^ tmp[3]);
    const uint8_t lo = static_cast<uint8_t>(u & 0xFFu);
    const uint8_t hi = static_cast<uint8_t>(u >> 8u);
    return static_cast<uint8_t>(
        lo ^ kSplitNibbleTbl.lo[0x1Du][hi & 0x0Fu] ^ kSplitNibbleTbl.hi[0x1Du][hi >> 4u]);
}

CHEETAH_FORCE_INLINE uint8x16_t neon_pmull_gf8_mul_vec(
    uint8x16_t a, uint8x16_t b,
    uint8x16_t red_lo_tbl, uint8x16_t red_hi_tbl,
    uint8x16_t mask_0f) noexcept {
    const poly8x16_t pa = vreinterpretq_p8_u8(a);
    const poly8x16_t pb = vreinterpretq_p8_u8(b);
    const uint8x16_t p_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa), vget_low_p8(pb)));
    const uint8x16_t p_hi = vreinterpretq_u8_p16(vmull_high_p8(pa, pb));
    return neon_reduce_pmull_p8(p_lo, p_hi, red_lo_tbl, red_hi_tbl, mask_0f);
}

CHEETAH_FORCE_INLINE uint8_t neon_s_gf8_mul(uint8_t a, uint8_t b) noexcept {
    return static_cast<uint8_t>(
        kSplitNibbleTbl.lo[a][b & 0x0Fu] ^ kSplitNibbleTbl.hi[a][b >> 4u]);
}

CHEETAH_FORCE_INLINE uint16_t neon_fold_gf16_epilogue(
    uint8_t r0, uint8_t r1, uint8_t r2, uint8_t alpha) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint8_t>(r0 ^ neon_s_gf8_mul(alpha, r1)) |
        (static_cast<uint16_t>(static_cast<uint8_t>(r0 ^ r2)) << 8u));
}

CHEETAH_FORCE_INLINE uint16_t neon_s_gf16_mul(uint16_t a, uint16_t b, uint8_t alpha) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
    const uint8_t p0 = neon_s_gf8_mul(a0, b0);
    const uint8_t p1 = neon_s_gf8_mul(a1, b1);
    const uint8_t p2 = neon_s_gf8_mul(static_cast<uint8_t>(a0 ^ a1),
                                      static_cast<uint8_t>(b0 ^ b1));
    return neon_fold_gf16_epilogue(p0, p1, p2, alpha);
}

// Accumulates (pa0 + pa1*u) * tw into unreduced PMULL.P8 accumulators (c0_lo/hi, c1_lo/hi).
CHEETAH_FORCE_INLINE void neon_pmull_tower16_acc(
    uint8x16_t& c0_lo, uint8x16_t& c0_hi,
    uint8x16_t& c1_lo, uint8x16_t& c1_hi,
    poly8x16_t pa0, poly8x16_t pa1, poly8x16_t pa_s,
    const cheetah_core::TowerTwiddle& tw) noexcept {
    if (tw.kind == cheetah_core::TwiddleKind::Zero) return;
    if (tw.kind == cheetah_core::TwiddleKind::One || tw.kind == cheetah_core::TwiddleKind::Subfield) {
        const poly8x16_t vk = neon_dup_p8(tw.k0);
        neon_pmull_p8_acc(c0_lo, c0_hi, pa0, vk);
        neon_pmull_p8_acc(c1_lo, c1_hi, pa1, vk);
        return;
    }
    const poly8x16_t vk0 = neon_dup_p8(tw.k0);
    const poly8x16_t vk1 = neon_dup_p8(tw.k1);
    const poly8x16_t vk2 = neon_dup_p8(tw.k2);
    const uint8x16_t p0_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa0), vget_low_p8(vk0)));
    const uint8x16_t p0_hi = vreinterpretq_u8_p16(vmull_high_p8(pa0, vk0));
    const uint8x16_t p1_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa1), vget_low_p8(vk1)));
    const uint8x16_t p1_hi = vreinterpretq_u8_p16(vmull_high_p8(pa1, vk1));
    const uint8x16_t p2_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa_s), vget_low_p8(vk2)));
    const uint8x16_t p2_hi = vreinterpretq_u8_p16(vmull_high_p8(pa_s, vk2));
    c0_lo = neon_xor3(c0_lo, p0_lo, p1_lo);
    c0_hi = neon_xor3(c0_hi, p0_hi, p1_hi);
    c1_lo = neon_xor3(c1_lo, p0_lo, p2_lo);
    c1_hi = neon_xor3(c1_hi, p0_hi, p2_hi);
}

// Accumulates (a0, a1, a2, a3) * tw (GF(2^32) Tower32Twiddle) into 4 unreduced PMULL.P8 pairs.
CHEETAH_FORCE_INLINE void neon_pmull_tower32_acc(
    uint8x16_t& c0_lo, uint8x16_t& c0_hi,
    uint8x16_t& c1_lo, uint8x16_t& c1_hi,
    uint8x16_t& c2_lo, uint8x16_t& c2_hi,
    uint8x16_t& c3_lo, uint8x16_t& c3_hi,
    uint8x16_t a0, uint8x16_t a1, uint8x16_t a2, uint8x16_t a3,
    const cheetah_core::Tower32Twiddle& tw) noexcept {
    using cheetah_core::Twiddle32Kind;
    if (tw.kind == Twiddle32Kind::Zero) return;
    const poly8x16_t pa0 = vreinterpretq_p8_u8(a0);
    const poly8x16_t pa1 = vreinterpretq_p8_u8(a1);
    const poly8x16_t pa2 = vreinterpretq_p8_u8(a2);
    const poly8x16_t pa3 = vreinterpretq_p8_u8(a3);
    if (tw.kind == Twiddle32Kind::One || tw.kind == Twiddle32Kind::GF256) {
        const poly8x16_t vk = neon_dup_p8((tw.kind == Twiddle32Kind::One) ? uint8_t{1u} : tw.m0.k0);
        neon_pmull_p8_acc(c0_lo, c0_hi, pa0, vk);
        neon_pmull_p8_acc(c1_lo, c1_hi, pa1, vk);
        neon_pmull_p8_acc(c2_lo, c2_hi, pa2, vk);
        neon_pmull_p8_acc(c3_lo, c3_hi, pa3, vk);
        return;
    }
    const poly8x16_t pa01 = vreinterpretq_p8_u8(veorq_u8(a0, a1));
    const poly8x16_t pa23 = vreinterpretq_p8_u8(veorq_u8(a2, a3));
    if (tw.kind == Twiddle32Kind::GF65536) {
        neon_pmull_tower16_acc(c0_lo, c0_hi, c1_lo, c1_hi, pa0, pa1, pa01, tw.m0);
        neon_pmull_tower16_acc(c2_lo, c2_hi, c3_lo, c3_hi, pa2, pa3, pa23, tw.m0);
        return;
    }
    if (tw.kind == Twiddle32Kind::ImaginaryV) {
        const uint8x16_t s0 = veorq_u8(a0, a2);
        const uint8x16_t s1 = veorq_u8(a1, a3);
        const poly8x16_t ps0 = vreinterpretq_p8_u8(s0);
        const poly8x16_t ps1 = vreinterpretq_p8_u8(s1);
        const poly8x16_t ps01 = vreinterpretq_p8_u8(veorq_u8(s0, s1));
        neon_pmull_tower16_acc(c0_lo, c0_hi, c1_lo, c1_hi, pa2, pa3, pa23, tw.m1);
        neon_pmull_tower16_acc(c2_lo, c2_hi, c3_lo, c3_hi, ps0, ps1, ps01, tw.m2);
        return;
    }
    // DiagonalV or General32: compute P0 = A0 * tw.m0 once and XOR into both C0 and C1.
    const uint8x16_t z = vdupq_n_u8(0u);
    uint8x16_t p0_0_lo = z, p0_0_hi = z, p0_1_lo = z, p0_1_hi = z;
    neon_pmull_tower16_acc(p0_0_lo, p0_0_hi, p0_1_lo, p0_1_hi, pa0, pa1, pa01, tw.m0);
    c0_lo = veorq_u8(c0_lo, p0_0_lo);
    c0_hi = veorq_u8(c0_hi, p0_0_hi);
    c1_lo = veorq_u8(c1_lo, p0_1_lo);
    c1_hi = veorq_u8(c1_hi, p0_1_hi);
    c2_lo = veorq_u8(c2_lo, p0_0_lo);
    c2_hi = veorq_u8(c2_hi, p0_0_hi);
    c3_lo = veorq_u8(c3_lo, p0_1_lo);
    c3_hi = veorq_u8(c3_hi, p0_1_hi);
    neon_pmull_tower16_acc(c0_lo, c0_hi, c1_lo, c1_hi, pa2, pa3, pa23, tw.m1);
    if (tw.kind == Twiddle32Kind::General32) {
        const uint8x16_t s0 = veorq_u8(a0, a2);
        const uint8x16_t s1 = veorq_u8(a1, a3);
        const poly8x16_t ps0 = vreinterpretq_p8_u8(s0);
        const poly8x16_t ps1 = vreinterpretq_p8_u8(s1);
        const poly8x16_t ps01 = vreinterpretq_p8_u8(veorq_u8(s0, s1));
        neon_pmull_tower16_acc(c2_lo, c2_hi, c3_lo, c3_hi, ps0, ps1, ps01, tw.m2);
    }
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

CHEETAH_FORCE_INLINE NeonTbl neon_load_lut(uint8_t c) noexcept {
    const NibblePair& p = kNibblePairTbl.entry[c];
    return neon_load_tbl(p.lo, p.hi);
}

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_nibbles(
    uint8x16_t lo_nib, uint8x16_t hi_nib, NeonTbl tbl) noexcept {
    const uint8x8_t r0 = veor_u8(vtbl2_u8(tbl.lo, vget_low_u8(lo_nib)),
                                 vtbl2_u8(tbl.hi, vget_low_u8(hi_nib)));
    const uint8x8_t r1 = veor_u8(vtbl2_u8(tbl.lo, vget_high_u8(lo_nib)),
                                 vtbl2_u8(tbl.hi, vget_high_u8(hi_nib)));
    return vcombine_u8(r0, r1);
}

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_xor_nibbles(
    uint8x16_t acc, uint8x16_t lo_nib, uint8x16_t hi_nib, NeonTbl tbl) noexcept {
    return veorq_u8(acc, neon_gf_mul_nibbles(lo_nib, hi_nib, tbl));
}

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_vec(
    uint8x16_t x, NeonTbl tbl, uint8x16_t mask_0f) noexcept {
    const uint8x16_t lo_nib = vandq_u8(x, mask_0f);
    const uint8x16_t hi_nib = vshrq_n_u8(x, 4);
    return neon_gf_mul_nibbles(lo_nib, hi_nib, tbl);
}

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_xor_vec(
    uint8x16_t acc, uint8x16_t x, NeonTbl tbl, uint8x16_t mask_0f) noexcept {
    const uint8x16_t lo_nib = vandq_u8(x, mask_0f);
    const uint8x16_t hi_nib = vshrq_n_u8(x, 4);
    return neon_gf_mul_xor_nibbles(acc, lo_nib, hi_nib, tbl);
}
#endif

#ifndef CHEETAH_NEON_OPS_STRUCT_NAME
# define CHEETAH_NEON_OPS_STRUCT_NAME NeonOps
#endif

struct CHEETAH_NEON_OPS_STRUCT_NAME {
#ifndef CHEETAH_NEON_OPS_KNAME
# define CHEETAH_NEON_OPS_KNAME "NEON"
#endif
    static constexpr const char* kName = CHEETAH_NEON_OPS_KNAME;
    static constexpr bool kHasSimdDeinterleave = true;
    static constexpr bool kHasSimdFwht65535 = true;
    static constexpr bool kHasSimdEvalLocatorGf8 = true;
#if defined(__aarch64__) || defined(_M_ARM64)
    static constexpr bool kHasSimdEvalPolyGf8 = true;
    static constexpr bool kHasSimdGf8R8 = true;
    static constexpr bool kHasSimdTower32Fused = true;
    static constexpr bool kHasSimdGf8MacRmw = true;
    static constexpr bool kHasSimdProjectDot = true;
    static constexpr bool kHasSimdBary32 = true;
    static constexpr bool kHasSimdGf16Matmul = true;
#else
    static constexpr bool kHasSimdEvalPolyGf8 = false;
    static constexpr bool kHasSimdGf8R8 = false;
    static constexpr bool kHasSimdTower32Fused = false;
    static constexpr bool kHasSimdGf8MacRmw = false;
    static constexpr bool kHasSimdProjectDot = false;
    static constexpr bool kHasSimdBary32 = false;
    static constexpr bool kHasSimdGf16Matmul = false;
#endif

    static void sfence() noexcept {}

    static void deinterleave_64B(uint8_t* __restrict dst_planar,
                                 const uint8_t* __restrict src_interleaved,
                                 size_t bytes) noexcept {
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            const uint8x16x2_t q0 = vld2q_u8(src_interleaved + off);
            const uint8x16x2_t q1 = vld2q_u8(src_interleaved + off + 32u);
            vst1q_u8(dst_planar + off, q0.val[0]);
            vst1q_u8(dst_planar + off + 16u, q1.val[0]);
            vst1q_u8(dst_planar + off + 32u, q0.val[1]);
            vst1q_u8(dst_planar + off + 48u, q1.val[1]);
        }
    }

    static void interleave_64B(uint8_t* __restrict dst_interleaved,
                               const uint8_t* __restrict src_planar,
                               size_t bytes) noexcept {
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            uint8x16x2_t q0, q1;
            q0.val[0] = vld1q_u8(src_planar + off);
            q0.val[1] = vld1q_u8(src_planar + off + 32u);
            q1.val[0] = vld1q_u8(src_planar + off + 16u);
            q1.val[1] = vld1q_u8(src_planar + off + 48u);
            vst2q_u8(dst_interleaved + off, q0);
            vst2q_u8(dst_interleaved + off + 32u, q1);
        }
    }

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
        if (nbytes == 0u) return;
        if (c == 0u) {
            std::memset(dst, 0, nbytes);
            return;
        }
        if (c == 1u) {
            if (dst != src) std::memcpy(dst, src, nbytes);
            return;
        }
        const NeonTbl tbl = neon_load_lut(c);
        [[maybe_unused]] const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        size_t i = 0;
        for (; i + 64u <= nbytes; i += 64u) {
            const uint8x16_t v0 = vld1q_u8(src + i);
            const uint8x16_t v1 = vld1q_u8(src + i + 16);
            const uint8x16_t v2 = vld1q_u8(src + i + 32);
            const uint8x16_t v3 = vld1q_u8(src + i + 48);
            vst1q_u8(dst + i, neon_gf_mul_vec(v0, tbl, mask_0f));
            vst1q_u8(dst + i + 16, neon_gf_mul_vec(v1, tbl, mask_0f));
            vst1q_u8(dst + i + 32, neon_gf_mul_vec(v2, tbl, mask_0f));
            vst1q_u8(dst + i + 48, neon_gf_mul_vec(v3, tbl, mask_0f));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            vst1q_u8(dst + i, neon_gf_mul_vec(vld1q_u8(src + i), tbl, mask_0f));
        }
#if defined(CHEETAH_NEON_PMULL64_TIER) && (defined(__aarch64__) || defined(_M_ARM64))
        for (; i < nbytes; ++i) {
            const uint64_t p = static_cast<uint64_t>(vmull_p64(static_cast<poly64_t>(src[i]), static_cast<poly64_t>(c)));
            const uint64_t q = static_cast<uint64_t>(vmull_p64(static_cast<poly64_t>(p >> 8u), static_cast<poly64_t>(0x47u))) >> 6u;
            const uint64_t r = static_cast<uint64_t>(vmull_p64(static_cast<poly64_t>(q), static_cast<poly64_t>(0x1Du)));
            dst[i] = static_cast<uint8_t>((p ^ r) & 0xFFu);
        }
#else
        const NibblePair& ep = kNibblePairTbl.entry[c];
        for (; i < nbytes; ++i) {
            const uint8_t x = src[i];
            dst[i] = static_cast<uint8_t>(ep.lo[x & 0x0F] ^ ep.hi[x >> 4]);
        }
#endif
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
        const NeonTbl tbl = neon_load_lut(c);
        [[maybe_unused]] const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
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
            vst1q_u8(dst + i, neon_gf_mul_xor_vec(d0, s0, tbl, mask_0f));
            vst1q_u8(dst + i + 16, neon_gf_mul_xor_vec(d1, s1, tbl, mask_0f));
            vst1q_u8(dst + i + 32, neon_gf_mul_xor_vec(d2, s2, tbl, mask_0f));
            vst1q_u8(dst + i + 48, neon_gf_mul_xor_vec(d3, s3, tbl, mask_0f));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            vst1q_u8(dst + i, neon_gf_mul_xor_vec(vld1q_u8(dst + i), vld1q_u8(src + i), tbl, mask_0f));
        }
        const NibblePair& ep = kNibblePairTbl.entry[c];
        for (; i < nbytes; ++i) {
            const uint8_t x = src[i];
            dst[i] = static_cast<uint8_t>(dst[i] ^ ep.lo[x & 0x0F] ^ ep.hi[x >> 4]);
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
        for (; i + 64u <= nbytes; i += 64u) {
            const uint8x16_t v0 = vld1q_u8(buf + i);
            const uint8x16_t v1 = vld1q_u8(buf + i + 16);
            const uint8x16_t v2 = vld1q_u8(buf + i + 32);
            const uint8x16_t v3 = vld1q_u8(buf + i + 48);
            vst1q_u8(buf + i, neon_gf_mul_vec(v0, tbl, mask_0f));
            vst1q_u8(buf + i + 16, neon_gf_mul_vec(v1, tbl, mask_0f));
            vst1q_u8(buf + i + 32, neon_gf_mul_vec(v2, tbl, mask_0f));
            vst1q_u8(buf + i + 48, neon_gf_mul_vec(v3, tbl, mask_0f));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            vst1q_u8(buf + i, neon_gf_mul_vec(vld1q_u8(buf + i), tbl, mask_0f));
        }
        for (; i < nbytes; ++i) {
            // Keep both tables in registers even for a partial vector.
            buf[i] = vgetq_lane_u8(neon_gf_mul_vec(vdupq_n_u8(buf[i]), tbl, mask_0f), 0);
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
            for (; i + 64u <= nbytes; i += 64u) {
                const uint8x16_t a0 = vld1q_u8(x + i);
                const uint8x16_t a1 = vld1q_u8(x + i + 16);
                const uint8x16_t a2 = vld1q_u8(x + i + 32);
                const uint8x16_t a3 = vld1q_u8(x + i + 48);
                const uint8x16_t b0 = vld1q_u8(y + i);
                const uint8x16_t b1 = vld1q_u8(y + i + 16);
                const uint8x16_t b2 = vld1q_u8(y + i + 32);
                const uint8x16_t b3 = vld1q_u8(y + i + 48);
                vst1q_u8(x + i, veorq_u8(a0, b0));
                vst1q_u8(x + i + 16, veorq_u8(a1, b1));
                vst1q_u8(x + i + 32, veorq_u8(a2, b2));
                vst1q_u8(x + i + 48, veorq_u8(a3, b3));
                vst1q_u8(y + i, a0);
                vst1q_u8(y + i + 16, a1);
                vst1q_u8(y + i + 32, a2);
                vst1q_u8(y + i + 48, a3);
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
        const NeonTbl tbl = neon_load_lut(w);
        [[maybe_unused]] const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        size_t i = 0;
        for (; i + 64u <= nbytes; i += 64u) {
            const uint8x16_t a0 = vld1q_u8(x + i);
            const uint8x16_t a1 = vld1q_u8(x + i + 16);
            const uint8x16_t a2 = vld1q_u8(x + i + 32);
            const uint8x16_t a3 = vld1q_u8(x + i + 48);
            const uint8x16_t b0 = vld1q_u8(y + i);
            const uint8x16_t b1 = vld1q_u8(y + i + 16);
            const uint8x16_t b2 = vld1q_u8(y + i + 32);
            const uint8x16_t b3 = vld1q_u8(y + i + 48);
            const uint8x16_t nx0 = neon_gf_mul_xor_vec(a0, b0, tbl, mask_0f);
            const uint8x16_t nx1 = neon_gf_mul_xor_vec(a1, b1, tbl, mask_0f);
            const uint8x16_t nx2 = neon_gf_mul_xor_vec(a2, b2, tbl, mask_0f);
            const uint8x16_t nx3 = neon_gf_mul_xor_vec(a3, b3, tbl, mask_0f);
            vst1q_u8(x + i, nx0);
            vst1q_u8(x + i + 16, nx1);
            vst1q_u8(x + i + 32, nx2);
            vst1q_u8(x + i + 48, nx3);
            vst1q_u8(y + i, veorq_u8(nx0, b0));
            vst1q_u8(y + i + 16, veorq_u8(nx1, b1));
            vst1q_u8(y + i + 32, veorq_u8(nx2, b2));
            vst1q_u8(y + i + 48, veorq_u8(nx3, b3));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const uint8x16_t a0 = vld1q_u8(x + i);
            const uint8x16_t b0 = vld1q_u8(y + i);
            const uint8x16_t nx0 = neon_gf_mul_xor_vec(a0, b0, tbl, mask_0f);
            vst1q_u8(x + i, nx0);
            vst1q_u8(y + i, veorq_u8(nx0, b0));
        }
        const NibblePair& ep = kNibblePairTbl.entry[w];
        for (; i < nbytes; ++i) {
            const uint8_t a = x[i];
            const uint8_t b = y[i];
            const uint8_t nx = static_cast<uint8_t>(a ^ ep.lo[b & 0x0F] ^ ep.hi[b >> 4]);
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
            for (; i + 64u <= nbytes; i += 64u) {
                const uint8x16_t a0 = vld1q_u8(x + i);
                const uint8x16_t a1 = vld1q_u8(x + i + 16);
                const uint8x16_t a2 = vld1q_u8(x + i + 32);
                const uint8x16_t a3 = vld1q_u8(x + i + 48);
                const uint8x16_t b0 = vld1q_u8(y + i);
                const uint8x16_t b1 = vld1q_u8(y + i + 16);
                const uint8x16_t b2 = vld1q_u8(y + i + 32);
                const uint8x16_t b3 = vld1q_u8(y + i + 48);
                vst1q_u8(x + i, b0);
                vst1q_u8(x + i + 16, b1);
                vst1q_u8(x + i + 32, b2);
                vst1q_u8(x + i + 48, b3);
                vst1q_u8(y + i, veorq_u8(a0, b0));
                vst1q_u8(y + i + 16, veorq_u8(a1, b1));
                vst1q_u8(y + i + 32, veorq_u8(a2, b2));
                vst1q_u8(y + i + 48, veorq_u8(a3, b3));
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
        const NeonTbl tbl = neon_load_lut(w);
        [[maybe_unused]] const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        size_t i = 0;
        for (; i + 64u <= nbytes; i += 64u) {
            const uint8x16_t a0 = vld1q_u8(x + i);
            const uint8x16_t a1 = vld1q_u8(x + i + 16);
            const uint8x16_t a2 = vld1q_u8(x + i + 32);
            const uint8x16_t a3 = vld1q_u8(x + i + 48);
            const uint8x16_t b0 = vld1q_u8(y + i);
            const uint8x16_t b1 = vld1q_u8(y + i + 16);
            const uint8x16_t b2 = vld1q_u8(y + i + 32);
            const uint8x16_t b3 = vld1q_u8(y + i + 48);
            const uint8x16_t ny0 = veorq_u8(a0, b0);
            const uint8x16_t ny1 = veorq_u8(a1, b1);
            const uint8x16_t ny2 = veorq_u8(a2, b2);
            const uint8x16_t ny3 = veorq_u8(a3, b3);
            vst1q_u8(y + i, ny0);
            vst1q_u8(y + i + 16, ny1);
            vst1q_u8(y + i + 32, ny2);
            vst1q_u8(y + i + 48, ny3);
            vst1q_u8(x + i, neon_gf_mul_xor_vec(a0, ny0, tbl, mask_0f));
            vst1q_u8(x + i + 16, neon_gf_mul_xor_vec(a1, ny1, tbl, mask_0f));
            vst1q_u8(x + i + 32, neon_gf_mul_xor_vec(a2, ny2, tbl, mask_0f));
            vst1q_u8(x + i + 48, neon_gf_mul_xor_vec(a3, ny3, tbl, mask_0f));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const uint8x16_t a0 = vld1q_u8(x + i);
            const uint8x16_t b0 = vld1q_u8(y + i);
            const uint8x16_t ny0 = veorq_u8(a0, b0);
            vst1q_u8(y + i, ny0);
            vst1q_u8(x + i, neon_gf_mul_xor_vec(a0, ny0, tbl, mask_0f));
        }
        const NibblePair& ep = kNibblePairTbl.entry[w];
        for (; i < nbytes; ++i) {
            const uint8_t a = x[i];
            const uint8_t ny = static_cast<uint8_t>(a ^ y[i]);
            y[i] = ny;
            x[i] = static_cast<uint8_t>(a ^ ep.lo[ny & 0x0F] ^ ep.hi[ny >> 4]);
        }
    }

#if defined(__aarch64__) || defined(_M_ARM64)
    CHEETAH_NOINLINE_NOVEC static void gf8_r4_fwd_tail(
        uint8_t* __restrict p0, uint8_t* __restrict p1,
        uint8_t* __restrict p2, uint8_t* __restrict p3,
        size_t i, size_t nbytes,
        uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        const NibblePair& e02 = kNibblePairTbl.entry[tw02];
        const NibblePair& e01 = kNibblePairTbl.entry[tw01];
        const NibblePair& e23 = kNibblePairTbl.entry[tw23];
        for (; i < nbytes; ++i) {
            uint8_t a0 = p0[i], a1 = p1[i], a2 = p2[i], a3 = p3[i];
            if (tw02 != 0u) {
                a0 = static_cast<uint8_t>(a0 ^ e02.lo[a2 & 0x0F] ^ e02.hi[a2 >> 4]);
                a1 = static_cast<uint8_t>(a1 ^ e02.lo[a3 & 0x0F] ^ e02.hi[a3 >> 4]);
            }
            a2 = static_cast<uint8_t>(a2 ^ a0);
            a3 = static_cast<uint8_t>(a3 ^ a1);
            if (tw01 != 0u) a0 = static_cast<uint8_t>(a0 ^ e01.lo[a1 & 0x0F] ^ e01.hi[a1 >> 4]);
            a1 = static_cast<uint8_t>(a1 ^ a0);
            if (tw23 != 0u) a2 = static_cast<uint8_t>(a2 ^ e23.lo[a3 & 0x0F] ^ e23.hi[a3 >> 4]);
            a3 = static_cast<uint8_t>(a3 ^ a2);
            p0[i] = a0; p1[i] = a1; p2[i] = a2; p3[i] = a3;
        }
    }

    CHEETAH_NOINLINE_NOVEC static void gf8_r4_inv_tail(
        uint8_t* __restrict p0, uint8_t* __restrict p1,
        uint8_t* __restrict p2, uint8_t* __restrict p3,
        size_t i, size_t nbytes,
        uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        const NibblePair& e02 = kNibblePairTbl.entry[tw02];
        const NibblePair& e01 = kNibblePairTbl.entry[tw01];
        const NibblePair& e23 = kNibblePairTbl.entry[tw23];
        for (; i < nbytes; ++i) {
            uint8_t a0 = p0[i], a1 = p1[i], a2 = p2[i], a3 = p3[i];
            a1 = static_cast<uint8_t>(a1 ^ a0);
            if (tw01 != 0u) a0 = static_cast<uint8_t>(a0 ^ e01.lo[a1 & 0x0F] ^ e01.hi[a1 >> 4]);
            a3 = static_cast<uint8_t>(a3 ^ a2);
            if (tw23 != 0u) a2 = static_cast<uint8_t>(a2 ^ e23.lo[a3 & 0x0F] ^ e23.hi[a3 >> 4]);
            a2 = static_cast<uint8_t>(a2 ^ a0);
            a3 = static_cast<uint8_t>(a3 ^ a1);
            if (tw02 != 0u) {
                a0 = static_cast<uint8_t>(a0 ^ e02.lo[a2 & 0x0F] ^ e02.hi[a2 >> 4]);
                a1 = static_cast<uint8_t>(a1 ^ e02.lo[a3 & 0x0F] ^ e02.hi[a3 >> 4]);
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
        [[maybe_unused]] const NeonTbl t02 = Z02 ? NeonTbl{vdupq_n_u8(0), vdupq_n_u8(0)}
                                                 : neon_load_lut(tw02);
        [[maybe_unused]] const NeonTbl t01 = Z01 ? NeonTbl{vdupq_n_u8(0), vdupq_n_u8(0)}
                                                 : neon_load_lut(tw01);
        const NeonTbl t23 = neon_load_lut(tw23);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        size_t i = 0u;
        for (; i + 32u <= nbytes; i += 32u) {
            uint8x16_t a0 = vld1q_u8(p0 + i), b0 = vld1q_u8(p0 + i + 16u);
            uint8x16_t a1 = vld1q_u8(p1 + i), b1 = vld1q_u8(p1 + i + 16u);
            uint8x16_t a2 = vld1q_u8(p2 + i), b2 = vld1q_u8(p2 + i + 16u);
            uint8x16_t a3 = vld1q_u8(p3 + i), b3 = vld1q_u8(p3 + i + 16u);
            if constexpr (!Z02) {
                a0 = neon_gf_mul_xor_vec(a0, a2, t02, mask_0f);
                b0 = neon_gf_mul_xor_vec(b0, b2, t02, mask_0f);
                a1 = neon_gf_mul_xor_vec(a1, a3, t02, mask_0f);
                b1 = neon_gf_mul_xor_vec(b1, b3, t02, mask_0f);
            }
            a2 = veorq_u8(a2, a0); b2 = veorq_u8(b2, b0);
            a3 = veorq_u8(a3, a1); b3 = veorq_u8(b3, b1);
            if constexpr (!Z01) {
                a0 = neon_gf_mul_xor_vec(a0, a1, t01, mask_0f);
                b0 = neon_gf_mul_xor_vec(b0, b1, t01, mask_0f);
            }
            a1 = veorq_u8(a1, a0); b1 = veorq_u8(b1, b0);
            a2 = neon_gf_mul_xor_vec(a2, a3, t23, mask_0f);
            b2 = neon_gf_mul_xor_vec(b2, b3, t23, mask_0f);
            a3 = veorq_u8(a3, a2); b3 = veorq_u8(b3, b2);
            vst1q_u8(p0 + i, a0); vst1q_u8(p0 + i + 16u, b0);
            vst1q_u8(p1 + i, a1); vst1q_u8(p1 + i + 16u, b1);
            vst1q_u8(p2 + i, a2); vst1q_u8(p2 + i + 16u, b2);
            vst1q_u8(p3 + i, a3); vst1q_u8(p3 + i + 16u, b3);
        }
        for (; i + 16u <= nbytes; i += 16u) {
            uint8x16_t a0 = vld1q_u8(p0 + i);
            uint8x16_t a1 = vld1q_u8(p1 + i);
            uint8x16_t a2 = vld1q_u8(p2 + i);
            uint8x16_t a3 = vld1q_u8(p3 + i);
            if constexpr (!Z02) {
                a0 = neon_gf_mul_xor_vec(a0, a2, t02, mask_0f);
                a1 = neon_gf_mul_xor_vec(a1, a3, t02, mask_0f);
            }
            a2 = veorq_u8(a2, a0);
            a3 = veorq_u8(a3, a1);
            if constexpr (!Z01) {
                a0 = neon_gf_mul_xor_vec(a0, a1, t01, mask_0f);
            }
            a1 = veorq_u8(a1, a0);
            a2 = neon_gf_mul_xor_vec(a2, a3, t23, mask_0f);
            a3 = veorq_u8(a3, a2);
            vst1q_u8(p0 + i, a0);
            vst1q_u8(p1 + i, a1);
            vst1q_u8(p2 + i, a2);
            vst1q_u8(p3 + i, a3);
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
        [[maybe_unused]] const NeonTbl t02 = Z02 ? NeonTbl{vdupq_n_u8(0), vdupq_n_u8(0)}
                                                 : neon_load_lut(tw02);
        [[maybe_unused]] const NeonTbl t01 = Z01 ? NeonTbl{vdupq_n_u8(0), vdupq_n_u8(0)}
                                                 : neon_load_lut(tw01);
        const NeonTbl t23 = neon_load_lut(tw23);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        size_t i = 0u;
        for (; i + 32u <= nbytes; i += 32u) {
            uint8x16_t a0 = vld1q_u8(p0 + i), b0 = vld1q_u8(p0 + i + 16u);
            uint8x16_t a1 = vld1q_u8(p1 + i), b1 = vld1q_u8(p1 + i + 16u);
            uint8x16_t a2 = vld1q_u8(p2 + i), b2 = vld1q_u8(p2 + i + 16u);
            uint8x16_t a3 = vld1q_u8(p3 + i), b3 = vld1q_u8(p3 + i + 16u);
            a1 = veorq_u8(a1, a0); b1 = veorq_u8(b1, b0);
            if constexpr (!Z01) {
                a0 = neon_gf_mul_xor_vec(a0, a1, t01, mask_0f);
                b0 = neon_gf_mul_xor_vec(b0, b1, t01, mask_0f);
            }
            a3 = veorq_u8(a3, a2); b3 = veorq_u8(b3, b2);
            a2 = neon_gf_mul_xor_vec(a2, a3, t23, mask_0f);
            b2 = neon_gf_mul_xor_vec(b2, b3, t23, mask_0f);
            a2 = veorq_u8(a2, a0); b2 = veorq_u8(b2, b0);
            a3 = veorq_u8(a3, a1); b3 = veorq_u8(b3, b1);
            if constexpr (!Z02) {
                a0 = neon_gf_mul_xor_vec(a0, a2, t02, mask_0f);
                b0 = neon_gf_mul_xor_vec(b0, b2, t02, mask_0f);
                a1 = neon_gf_mul_xor_vec(a1, a3, t02, mask_0f);
                b1 = neon_gf_mul_xor_vec(b1, b3, t02, mask_0f);
            }
            vst1q_u8(p0 + i, a0); vst1q_u8(p0 + i + 16u, b0);
            vst1q_u8(p1 + i, a1); vst1q_u8(p1 + i + 16u, b1);
            vst1q_u8(p2 + i, a2); vst1q_u8(p2 + i + 16u, b2);
            vst1q_u8(p3 + i, a3); vst1q_u8(p3 + i + 16u, b3);
        }
        for (; i + 16u <= nbytes; i += 16u) {
            uint8x16_t a0 = vld1q_u8(p0 + i);
            uint8x16_t a1 = vld1q_u8(p1 + i);
            uint8x16_t a2 = vld1q_u8(p2 + i);
            uint8x16_t a3 = vld1q_u8(p3 + i);
            a1 = veorq_u8(a1, a0);
            if constexpr (!Z01) {
                a0 = neon_gf_mul_xor_vec(a0, a1, t01, mask_0f);
            }
            a3 = veorq_u8(a3, a2);
            a2 = neon_gf_mul_xor_vec(a2, a3, t23, mask_0f);
            a2 = veorq_u8(a2, a0);
            a3 = veorq_u8(a3, a1);
            if constexpr (!Z02) {
                a0 = neon_gf_mul_xor_vec(a0, a2, t02, mask_0f);
                a1 = neon_gf_mul_xor_vec(a1, a3, t02, mask_0f);
            }
            vst1q_u8(p0 + i, a0);
            vst1q_u8(p1 + i, a1);
            vst1q_u8(p2 + i, a2);
            vst1q_u8(p3 + i, a3);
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
        [[maybe_unused]] const NeonTbl t02 = Z02 ? NeonTbl{vdupq_n_u8(0), vdupq_n_u8(0)}
                                                 : neon_load_lut(tw02);
        [[maybe_unused]] const NeonTbl t01 = Z01 ? NeonTbl{vdupq_n_u8(0), vdupq_n_u8(0)}
                                                 : neon_load_lut(tw01);
        const NeonTbl t23 = neon_load_lut(tw23);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        const size_t vec_end = nbytes & ~size_t{15u};
        if (vec_end > 0u) {
            for (uint32_t r = 0u; r < quarter; ++r) {
                uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
                uint8_t* p0 = row_base;
                uint8_t* p1 = row_base + q_step;
                uint8_t* p2 = row_base + 2u * q_step;
                uint8_t* p3 = row_base + 3u * q_step;
                size_t i = 0u;
                for (; i + 32u <= vec_end; i += 32u) {
                    uint8x16_t a0 = vld1q_u8(p0 + i), b0 = vld1q_u8(p0 + i + 16u);
                    uint8x16_t a1 = vld1q_u8(p1 + i), b1 = vld1q_u8(p1 + i + 16u);
                    uint8x16_t a2 = vld1q_u8(p2 + i), b2 = vld1q_u8(p2 + i + 16u);
                    uint8x16_t a3 = vld1q_u8(p3 + i), b3 = vld1q_u8(p3 + i + 16u);
                    if constexpr (!Z02) {
                        a0 = neon_gf_mul_xor_vec(a0, a2, t02, mask_0f);
                        b0 = neon_gf_mul_xor_vec(b0, b2, t02, mask_0f);
                        a1 = neon_gf_mul_xor_vec(a1, a3, t02, mask_0f);
                        b1 = neon_gf_mul_xor_vec(b1, b3, t02, mask_0f);
                    }
                    a2 = veorq_u8(a2, a0); b2 = veorq_u8(b2, b0);
                    a3 = veorq_u8(a3, a1); b3 = veorq_u8(b3, b1);
                    if constexpr (!Z01) {
                        a0 = neon_gf_mul_xor_vec(a0, a1, t01, mask_0f);
                        b0 = neon_gf_mul_xor_vec(b0, b1, t01, mask_0f);
                    }
                    a1 = veorq_u8(a1, a0); b1 = veorq_u8(b1, b0);
                    a2 = neon_gf_mul_xor_vec(a2, a3, t23, mask_0f);
                    b2 = neon_gf_mul_xor_vec(b2, b3, t23, mask_0f);
                    a3 = veorq_u8(a3, a2); b3 = veorq_u8(b3, b2);
                    vst1q_u8(p0 + i, a0); vst1q_u8(p0 + i + 16u, b0);
                    vst1q_u8(p1 + i, a1); vst1q_u8(p1 + i + 16u, b1);
                    vst1q_u8(p2 + i, a2); vst1q_u8(p2 + i + 16u, b2);
                    vst1q_u8(p3 + i, a3); vst1q_u8(p3 + i + 16u, b3);
                }
                for (; i < vec_end; i += 16u) {
                    uint8x16_t a0 = vld1q_u8(p0 + i);
                    uint8x16_t a1 = vld1q_u8(p1 + i);
                    uint8x16_t a2 = vld1q_u8(p2 + i);
                    uint8x16_t a3 = vld1q_u8(p3 + i);
                    if constexpr (!Z02) {
                        a0 = neon_gf_mul_xor_vec(a0, a2, t02, mask_0f);
                        a1 = neon_gf_mul_xor_vec(a1, a3, t02, mask_0f);
                    }
                    a2 = veorq_u8(a2, a0);
                    a3 = veorq_u8(a3, a1);
                    if constexpr (!Z01) {
                        a0 = neon_gf_mul_xor_vec(a0, a1, t01, mask_0f);
                    }
                    a1 = veorq_u8(a1, a0);
                    a2 = neon_gf_mul_xor_vec(a2, a3, t23, mask_0f);
                    a3 = veorq_u8(a3, a2);
                    vst1q_u8(p0 + i, a0);
                    vst1q_u8(p1 + i, a1);
                    vst1q_u8(p2 + i, a2);
                    vst1q_u8(p3 + i, a3);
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
        [[maybe_unused]] const NeonTbl t02 = Z02 ? NeonTbl{vdupq_n_u8(0), vdupq_n_u8(0)}
                                                 : neon_load_lut(tw02);
        [[maybe_unused]] const NeonTbl t01 = Z01 ? NeonTbl{vdupq_n_u8(0), vdupq_n_u8(0)}
                                                 : neon_load_lut(tw01);
        const NeonTbl t23 = neon_load_lut(tw23);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        const size_t vec_end = nbytes & ~size_t{15u};
        if (vec_end > 0u) {
            for (uint32_t r = 0u; r < quarter; ++r) {
                uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
                uint8_t* p0 = row_base;
                uint8_t* p1 = row_base + q_step;
                uint8_t* p2 = row_base + 2u * q_step;
                uint8_t* p3 = row_base + 3u * q_step;
                size_t i = 0u;
                for (; i + 32u <= vec_end; i += 32u) {
                    uint8x16_t a0 = vld1q_u8(p0 + i), b0 = vld1q_u8(p0 + i + 16u);
                    uint8x16_t a1 = vld1q_u8(p1 + i), b1 = vld1q_u8(p1 + i + 16u);
                    uint8x16_t a2 = vld1q_u8(p2 + i), b2 = vld1q_u8(p2 + i + 16u);
                    uint8x16_t a3 = vld1q_u8(p3 + i), b3 = vld1q_u8(p3 + i + 16u);
                    a1 = veorq_u8(a1, a0); b1 = veorq_u8(b1, b0);
                    if constexpr (!Z01) {
                        a0 = neon_gf_mul_xor_vec(a0, a1, t01, mask_0f);
                        b0 = neon_gf_mul_xor_vec(b0, b1, t01, mask_0f);
                    }
                    a3 = veorq_u8(a3, a2); b3 = veorq_u8(b3, b2);
                    a2 = neon_gf_mul_xor_vec(a2, a3, t23, mask_0f);
                    b2 = neon_gf_mul_xor_vec(b2, b3, t23, mask_0f);
                    a2 = veorq_u8(a2, a0); b2 = veorq_u8(b2, b0);
                    a3 = veorq_u8(a3, a1); b3 = veorq_u8(b3, b1);
                    if constexpr (!Z02) {
                        a0 = neon_gf_mul_xor_vec(a0, a2, t02, mask_0f);
                        b0 = neon_gf_mul_xor_vec(b0, b2, t02, mask_0f);
                        a1 = neon_gf_mul_xor_vec(a1, a3, t02, mask_0f);
                        b1 = neon_gf_mul_xor_vec(b1, b3, t02, mask_0f);
                    }
                    vst1q_u8(p0 + i, a0); vst1q_u8(p0 + i + 16u, b0);
                    vst1q_u8(p1 + i, a1); vst1q_u8(p1 + i + 16u, b1);
                    vst1q_u8(p2 + i, a2); vst1q_u8(p2 + i + 16u, b2);
                    vst1q_u8(p3 + i, a3); vst1q_u8(p3 + i + 16u, b3);
                }
                for (; i < vec_end; i += 16u) {
                    uint8x16_t a0 = vld1q_u8(p0 + i);
                    uint8x16_t a1 = vld1q_u8(p1 + i);
                    uint8x16_t a2 = vld1q_u8(p2 + i);
                    uint8x16_t a3 = vld1q_u8(p3 + i);
                    a1 = veorq_u8(a1, a0);
                    if constexpr (!Z01) {
                        a0 = neon_gf_mul_xor_vec(a0, a1, t01, mask_0f);
                    }
                    a3 = veorq_u8(a3, a2);
                    a2 = neon_gf_mul_xor_vec(a2, a3, t23, mask_0f);
                    a2 = veorq_u8(a2, a0);
                    a3 = veorq_u8(a3, a1);
                    if constexpr (!Z02) {
                        a0 = neon_gf_mul_xor_vec(a0, a2, t02, mask_0f);
                        a1 = neon_gf_mul_xor_vec(a1, a3, t02, mask_0f);
                    }
                    vst1q_u8(p0 + i, a0);
                    vst1q_u8(p1 + i, a1);
                    vst1q_u8(p2 + i, a2);
                    vst1q_u8(p3 + i, a3);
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
#else
    // ARMv7 32-bit NEON: L1-strip fused 2-stage radix-4 (zero Q-reg spills on 16 Q-regs).
    static void gf8_r4_fwd(uint8_t* __restrict p0,
                           uint8_t* __restrict p1,
                           uint8_t* __restrict p2,
                           uint8_t* __restrict p3,
                           size_t nbytes,
                           uint8_t tw02,
                           uint8_t tw01,
                           uint8_t tw23) noexcept {
        constexpr size_t kStrip = 256u;
        for (size_t off = 0u; off < nbytes; off += kStrip) {
            const size_t chunk = (nbytes - off < kStrip) ? (nbytes - off) : kStrip;
            gf8_r2_fwd(p0 + off, p2 + off, chunk, tw02);
            gf8_r2_fwd(p1 + off, p3 + off, chunk, tw02);
            gf8_r2_fwd(p0 + off, p1 + off, chunk, tw01);
            gf8_r2_fwd(p2 + off, p3 + off, chunk, tw23);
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
        constexpr size_t kStrip = 256u;
        for (size_t off = 0u; off < nbytes; off += kStrip) {
            const size_t chunk = (nbytes - off < kStrip) ? (nbytes - off) : kStrip;
            gf8_r2_inv(p0 + off, p1 + off, chunk, tw01);
            gf8_r2_inv(p2 + off, p3 + off, chunk, tw23);
            gf8_r2_inv(p0 + off, p2 + off, chunk, tw02);
            gf8_r2_inv(p1 + off, p3 + off, chunk, tw02);
        }
    }

    static void gf8_r4_fwd_batch(uint8_t* base, uint32_t quarter,
                                 size_t row_stride, size_t nbytes,
                                 uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        for (uint32_t r = 0u; r < quarter; ++r) {
            uint8_t* p0 = base + static_cast<size_t>(r) * row_stride;
            gf8_r4_fwd(p0, p0 + q_step, p0 + 2u * q_step, p0 + 3u * q_step,
                       nbytes, tw02, tw01, tw23);
        }
    }

    static void gf8_r4_inv_batch(uint8_t* base, uint32_t quarter,
                                 size_t row_stride, size_t nbytes,
                                 uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        for (uint32_t r = 0u; r < quarter; ++r) {
            uint8_t* p0 = base + static_cast<size_t>(r) * row_stride;
            gf8_r4_inv(p0, p0 + q_step, p0 + 2u * q_step, p0 + 3u * q_step,
                       nbytes, tw02, tw01, tw23);
        }
    }
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
    // AArch64 register-resident split-nibble TBL (+ EOR3 on +sha3) GF(2^8) 1..4-row matmul:
    //   - Uses 32B-aligned kNibblePairTbl.entry[c] (single cache-line lo+hi pair in .rodata).
    //   - Explicit scalar Q-register accumulators (zero stack vector arrays, 0 spills on GCC & Clang).
    //   - 64B/iter (4 vectors) for Rows <= 2; 32B/iter (2 vectors) for Rows in {3, 4} (incl. kMulRows == 4!).
    template <int Rows, bool Row0Ones>
    CHEETAH_NOINLINE static void gf8_matmul_4out_t(uint8_t* const* __restrict dsts,
                                                   const uint8_t* const* __restrict srcs,
                                                   uint32_t num_src,
                                                   const uint8_t* __restrict row_major_mat,
                                                   bool col0_is_ones,
                                                   size_t offset,
                                                   size_t len) noexcept {
        static_assert(Rows >= 1 && Rows <= 4, "AArch64 gf8_matmul_4out_t expects Rows in 1..4");
        const uint32_t j_start = col0_is_ones ? 1u : 0u;
        if constexpr (Rows == 1 && Row0Ones) {
            constexpr uint32_t kXorBatch = 32u;
            uint8_t* __restrict dst0 = dsts[0];
            uint32_t jb = 0u;
            bool first_batch = true;
            do {
                const uint32_t j_end = (num_src - jb > kXorBatch) ? (jb + kXorBatch) : num_src;
                const uint32_t j_beg = first_batch ? j_start : jb;
                size_t pos = 0u;
                for (; pos + 64u <= len; pos += 64u) {
                    const size_t cur = offset + pos;
                    uint8x16_t a0, a1, a2, a3;
                    if (!first_batch) {
                        a0 = vld1q_u8(dst0 + cur);
                        a1 = vld1q_u8(dst0 + cur + 16u);
                        a2 = vld1q_u8(dst0 + cur + 32u);
                        a3 = vld1q_u8(dst0 + cur + 48u);
                    } else if (col0_is_ones) {
                        a0 = vld1q_u8(srcs[0] + cur);
                        a1 = vld1q_u8(srcs[0] + cur + 16u);
                        a2 = vld1q_u8(srcs[0] + cur + 32u);
                        a3 = vld1q_u8(srcs[0] + cur + 48u);
                    } else {
                        const uint8x16_t z = vdupq_n_u8(0u);
                        a0 = z; a1 = z; a2 = z; a3 = z;
                    }
                    uint32_t j = j_beg;
                    for (; j + 2u <= j_end; j += 2u) {
                        const uint8_t* s0 = srcs[j] + cur;
                        const uint8_t* s1 = srcs[j + 1u] + cur;
                        a0 = neon_xor3(a0, vld1q_u8(s0), vld1q_u8(s1));
                        a1 = neon_xor3(a1, vld1q_u8(s0 + 16u), vld1q_u8(s1 + 16u));
                        a2 = neon_xor3(a2, vld1q_u8(s0 + 32u), vld1q_u8(s1 + 32u));
                        a3 = neon_xor3(a3, vld1q_u8(s0 + 48u), vld1q_u8(s1 + 48u));
                    }
                    for (; j < j_end; ++j) {
                        const uint8_t* sj = srcs[j] + cur;
                        a0 = veorq_u8(a0, vld1q_u8(sj));
                        a1 = veorq_u8(a1, vld1q_u8(sj + 16u));
                        a2 = veorq_u8(a2, vld1q_u8(sj + 32u));
                        a3 = veorq_u8(a3, vld1q_u8(sj + 48u));
                    }
                    vst1q_u8(dst0 + cur, a0);
                    vst1q_u8(dst0 + cur + 16u, a1);
                    vst1q_u8(dst0 + cur + 32u, a2);
                    vst1q_u8(dst0 + cur + 48u, a3);
                }
                for (; pos + 16u <= len; pos += 16u) {
                    const size_t cur = offset + pos;
                    uint8x16_t a0 = !first_batch
                        ? vld1q_u8(dst0 + cur)
                        : (col0_is_ones ? vld1q_u8(srcs[0] + cur) : vdupq_n_u8(0u));
                    uint32_t j = j_beg;
                    for (; j + 2u <= j_end; j += 2u) {
                        a0 = neon_xor3(a0, vld1q_u8(srcs[j] + cur), vld1q_u8(srcs[j + 1u] + cur));
                    }
                    for (; j < j_end; ++j) {
                        a0 = veorq_u8(a0, vld1q_u8(srcs[j] + cur));
                    }
                    vst1q_u8(dst0 + cur, a0);
                }
                for (; pos < len; ++pos) {
                    const size_t cur = offset + pos;
                    uint8_t a = !first_batch
                        ? dst0[cur]
                        : (col0_is_ones ? srcs[0][cur] : uint8_t{0});
                    for (uint32_t j = j_beg; j < j_end; ++j) {
                        a = static_cast<uint8_t>(a ^ srcs[j][cur]);
                    }
                    dst0[cur] = a;
                }
                first_batch = false;
                jb = j_end;
            } while (jb < num_src);
            (void)row_major_mat;
            return;
        } else {
            const uint8x16_t zero = vdupq_n_u8(0u);
            const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
            const uint8_t* m0 = row_major_mat;
            [[maybe_unused]] const uint8_t* m1 = (Rows >= 2) ? (row_major_mat + num_src) : nullptr;
            [[maybe_unused]] const uint8_t* m2 = (Rows >= 3) ? (row_major_mat + 2u * num_src) : nullptr;
            [[maybe_unused]] const uint8_t* m3 = (Rows >= 4) ? (row_major_mat + 3u * num_src) : nullptr;

            size_t pos = 0u;
            if constexpr (Rows <= 2) {
                for (; pos + 64u <= len; pos += 64u) {
                    const size_t cur = offset + pos;
                    uint8x16_t d0a, d0b, d0c, d0d;
                    [[maybe_unused]] uint8x16_t d1a = zero, d1b = zero, d1c = zero, d1d = zero;
                    if (col0_is_ones) {
                        const uint8_t* s0 = srcs[0] + cur;
                        d0a = vld1q_u8(s0);       d0b = vld1q_u8(s0 + 16u);
                        d0c = vld1q_u8(s0 + 32u); d0d = vld1q_u8(s0 + 48u);
                        if constexpr (Rows >= 2) {
                            d1a = d0a; d1b = d0b; d1c = d0c; d1d = d0d;
                        }
                    } else {
                        d0a = zero; d0b = zero; d0c = zero; d0d = zero;
                    }
                    for (uint32_t j = j_start; j < num_src; ++j) {
                        const uint8_t* sj = srcs[j] + cur;
                        const uint8x16_t va = vld1q_u8(sj),       vb = vld1q_u8(sj + 16u);
                        const uint8x16_t vc = vld1q_u8(sj + 32u), vd = vld1q_u8(sj + 48u);
                        if constexpr (Row0Ones) {
                            d0a = veorq_u8(d0a, va); d0b = veorq_u8(d0b, vb);
                            d0c = veorq_u8(d0c, vc); d0d = veorq_u8(d0d, vd);
                        } else {
                            const NeonTbl t0 = neon_load_lut(m0[j]);
                            d0a = neon_gf_mul_xor_vec(d0a, va, t0, mask_0f);
                            d0b = neon_gf_mul_xor_vec(d0b, vb, t0, mask_0f);
                            d0c = neon_gf_mul_xor_vec(d0c, vc, t0, mask_0f);
                            d0d = neon_gf_mul_xor_vec(d0d, vd, t0, mask_0f);
                        }
                        if constexpr (Rows >= 2) {
                            const NeonTbl t1 = neon_load_lut(m1[j]);
                            d1a = neon_gf_mul_xor_vec(d1a, va, t1, mask_0f);
                            d1b = neon_gf_mul_xor_vec(d1b, vb, t1, mask_0f);
                            d1c = neon_gf_mul_xor_vec(d1c, vc, t1, mask_0f);
                            d1d = neon_gf_mul_xor_vec(d1d, vd, t1, mask_0f);
                        }
                    }
                    vst1q_u8(dsts[0] + cur, d0a);       vst1q_u8(dsts[0] + cur + 16u, d0b);
                    vst1q_u8(dsts[0] + cur + 32u, d0c); vst1q_u8(dsts[0] + cur + 48u, d0d);
                    if constexpr (Rows >= 2) {
                        vst1q_u8(dsts[1] + cur, d1a);       vst1q_u8(dsts[1] + cur + 16u, d1b);
                        vst1q_u8(dsts[1] + cur + 32u, d1c); vst1q_u8(dsts[1] + cur + 48u, d1d);
                    }
                }
            }
            for (; pos + 32u <= len; pos += 32u) {
                const size_t cur = offset + pos;
                uint8x16_t d0a, d0b;
                [[maybe_unused]] uint8x16_t d1a = zero, d1b = zero;
                [[maybe_unused]] uint8x16_t d2a = zero, d2b = zero;
                [[maybe_unused]] uint8x16_t d3a = zero, d3b = zero;
                if (col0_is_ones) {
                    d0a = vld1q_u8(srcs[0] + cur);
                    d0b = vld1q_u8(srcs[0] + cur + 16u);
                    if constexpr (Rows >= 2) { d1a = d0a; d1b = d0b; }
                    if constexpr (Rows >= 3) { d2a = d0a; d2b = d0b; }
                    if constexpr (Rows >= 4) { d3a = d0a; d3b = d0b; }
                } else {
                    d0a = zero; d0b = zero;
                }
                for (uint32_t j = j_start; j < num_src; ++j) {
                    const uint8_t* sj = srcs[j] + cur;
                    const uint8x16_t va = vld1q_u8(sj);
                    const uint8x16_t vb = vld1q_u8(sj + 16u);
                    const uint8x16_t loa = vandq_u8(va, mask_0f), hia = vshrq_n_u8(va, 4);
                    const uint8x16_t lob = vandq_u8(vb, mask_0f), hib = vshrq_n_u8(vb, 4);
                    if constexpr (Row0Ones) {
                        d0a = veorq_u8(d0a, va);
                        d0b = veorq_u8(d0b, vb);
                    } else {
                        const NeonTbl t0 = neon_load_lut(m0[j]);
                        d0a = neon_gf_mul_xor_nibbles(d0a, loa, hia, t0);
                        d0b = neon_gf_mul_xor_nibbles(d0b, lob, hib, t0);
                    }
                    if constexpr (Rows >= 2) {
                        const NeonTbl t1 = neon_load_lut(m1[j]);
                        d1a = neon_gf_mul_xor_nibbles(d1a, loa, hia, t1);
                        d1b = neon_gf_mul_xor_nibbles(d1b, lob, hib, t1);
                    }
                    if constexpr (Rows >= 3) {
                        const NeonTbl t2 = neon_load_lut(m2[j]);
                        d2a = neon_gf_mul_xor_nibbles(d2a, loa, hia, t2);
                        d2b = neon_gf_mul_xor_nibbles(d2b, lob, hib, t2);
                    }
                    if constexpr (Rows >= 4) {
                        const NeonTbl t3 = neon_load_lut(m3[j]);
                        d3a = neon_gf_mul_xor_nibbles(d3a, loa, hia, t3);
                        d3b = neon_gf_mul_xor_nibbles(d3b, lob, hib, t3);
                    }
                }
                vst1q_u8(dsts[0] + cur, d0a); vst1q_u8(dsts[0] + cur + 16u, d0b);
                if constexpr (Rows >= 2) { vst1q_u8(dsts[1] + cur, d1a); vst1q_u8(dsts[1] + cur + 16u, d1b); }
                if constexpr (Rows >= 3) { vst1q_u8(dsts[2] + cur, d2a); vst1q_u8(dsts[2] + cur + 16u, d2b); }
                if constexpr (Rows >= 4) { vst1q_u8(dsts[3] + cur, d3a); vst1q_u8(dsts[3] + cur + 16u, d3b); }
            }
            for (; pos + 16u <= len; pos += 16u) {
                const size_t cur = offset + pos;
                uint8x16_t d0 = col0_is_ones ? vld1q_u8(srcs[0] + cur) : zero;
                [[maybe_unused]] uint8x16_t d1 = d0;
                [[maybe_unused]] uint8x16_t d2 = d0;
                [[maybe_unused]] uint8x16_t d3 = d0;
                for (uint32_t j = j_start; j < num_src; ++j) {
                    const uint8x16_t v = vld1q_u8(srcs[j] + cur);
                    const uint8x16_t lo = vandq_u8(v, mask_0f), hi = vshrq_n_u8(v, 4);
                    if constexpr (Row0Ones) d0 = veorq_u8(d0, v);
                    else d0 = neon_gf_mul_xor_nibbles(d0, lo, hi, neon_load_lut(m0[j]));
                    if constexpr (Rows >= 2) d1 = neon_gf_mul_xor_nibbles(d1, lo, hi, neon_load_lut(m1[j]));
                    if constexpr (Rows >= 3) d2 = neon_gf_mul_xor_nibbles(d2, lo, hi, neon_load_lut(m2[j]));
                    if constexpr (Rows >= 4) d3 = neon_gf_mul_xor_nibbles(d3, lo, hi, neon_load_lut(m3[j]));
                }
                vst1q_u8(dsts[0] + cur, d0);
                if constexpr (Rows >= 2) vst1q_u8(dsts[1] + cur, d1);
                if constexpr (Rows >= 3) vst1q_u8(dsts[2] + cur, d2);
                if constexpr (Rows >= 4) vst1q_u8(dsts[3] + cur, d3);
            }
            constexpr int kMulStart = Row0Ones ? 1 : 0;
            for (; pos < len; ++pos) {
                const size_t cur = offset + pos;
                uint8_t acc[Rows];
                const uint8_t init_v = col0_is_ones ? srcs[0][cur] : uint8_t{0};
                for (int r = 0; r < Rows; ++r) acc[r] = init_v;
                for (uint32_t j = j_start; j < num_src; ++j) {
                    const uint8_t x = srcs[j][cur];
                    if constexpr (Row0Ones) acc[0] = static_cast<uint8_t>(acc[0] ^ x);
                    const uint8_t lo_n = static_cast<uint8_t>(x & 0x0F);
                    const uint8_t hi_n = static_cast<uint8_t>(x >> 4);
                    for (int r = kMulStart; r < Rows; ++r) {
                        const uint8_t c = row_major_mat[static_cast<size_t>(r) * num_src + j];
                        acc[r] = static_cast<uint8_t>(
                            acc[r] ^ kSplitNibbleTbl.lo[c][lo_n] ^ kSplitNibbleTbl.hi[c][hi_n]);
                    }
                }
                for (int r = 0; r < Rows; ++r) dsts[r][cur] = acc[r];
            }
        }
    }

#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__clang__)
    // Single-pass 5..8-row GF(2^8) split-nibble matmul for Clang / AppleClang (M1-M5 Max & Clang AArch64);
    // under GCC on 4-wide Neoverse-V2, barrier-free 4-row + 64B/iter 2-row is +18% faster on 10+6.
    // Uses 2*Rows <= 16 acc + 1 mask + 4 nibble + 4 tbl/tmp = 25/32 Q-regs with zero stack spills.
    template <int Rows, bool Row0Ones>
    CHEETAH_NOINLINE static void gf8_matmul_8out_t(uint8_t* const* __restrict dsts,
                                                   const uint8_t* const* __restrict srcs,
                                                   uint32_t num_src,
                                                   const uint8_t* __restrict row_major_mat,
                                                   bool col0_is_ones,
                                                   size_t offset,
                                                   size_t len) noexcept {
        static_assert(Rows >= 5 && Rows <= 8, "AArch64 gf8_matmul_8out_t expects Rows in 5..8");
        const uint32_t j_start = col0_is_ones ? 1u : 0u;
        const uint8x16_t zero = vdupq_n_u8(0u);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        size_t pos = 0u;
        for (; pos + 32u <= len; pos += 32u) {
            const size_t cur = offset + pos;
            const uint8x16_t s0_0 = col0_is_ones ? vld1q_u8(srcs[0] + cur) : zero;
            const uint8x16_t s0_1 = col0_is_ones ? vld1q_u8(srcs[0] + cur + 16u) : zero;
            uint8x16_t r0_0 = s0_0, r0_1 = s0_1;
            uint8x16_t r1_0 = s0_0, r1_1 = s0_1;
            uint8x16_t r2_0 = s0_0, r2_1 = s0_1;
            uint8x16_t r3_0 = s0_0, r3_1 = s0_1;
            uint8x16_t r4_0 = s0_0, r4_1 = s0_1;
            [[maybe_unused]] uint8x16_t r5_0 = s0_0, r5_1 = s0_1;
            [[maybe_unused]] uint8x16_t r6_0 = s0_0, r6_1 = s0_1;
            [[maybe_unused]] uint8x16_t r7_0 = s0_0, r7_1 = s0_1;

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (uint32_t j = j_start; j < num_src; ++j) {
                const uint8x16_t x0 = vld1q_u8(srcs[j] + cur);
                const uint8x16_t x1 = vld1q_u8(srcs[j] + cur + 16u);
                if constexpr (Row0Ones) {
                    r0_0 = veorq_u8(r0_0, x0);
                    r0_1 = veorq_u8(r0_1, x1);
                }
                const uint8x16_t lo0 = vandq_u8(x0, mask_0f);
                const uint8x16_t hi0 = vshrq_n_u8(x0, 4);
                const uint8x16_t lo1 = vandq_u8(x1, mask_0f);
                const uint8x16_t hi1 = vshrq_n_u8(x1, 4);
                auto mac_pair = [&](uint8x16_t& a0, uint8x16_t& a1, int row_idx) noexcept {
                    const uint8_t c = row_major_mat[static_cast<size_t>(row_idx) * num_src + j];
                    const NeonTbl tbl = neon_load_lut(c);
                    a0 = neon_gf_mul_xor_nibbles(a0, lo0, hi0, tbl);
                    a1 = neon_gf_mul_xor_nibbles(a1, lo1, hi1, tbl);
#if defined(__GNUC__) || defined(__clang__)
                    __asm__ volatile("" : "+w"(a0), "+w"(a1));
#endif
                };
                if constexpr (!Row0Ones) mac_pair(r0_0, r0_1, 0);
                mac_pair(r1_0, r1_1, 1);
                mac_pair(r2_0, r2_1, 2);
                mac_pair(r3_0, r3_1, 3);
                mac_pair(r4_0, r4_1, 4);
                if constexpr (Rows >= 6) mac_pair(r5_0, r5_1, 5);
                if constexpr (Rows >= 7) mac_pair(r6_0, r6_1, 6);
                if constexpr (Rows >= 8) mac_pair(r7_0, r7_1, 7);
            }

            vst1q_u8(dsts[0] + cur, r0_0); vst1q_u8(dsts[0] + cur + 16u, r0_1);
            vst1q_u8(dsts[1] + cur, r1_0); vst1q_u8(dsts[1] + cur + 16u, r1_1);
            vst1q_u8(dsts[2] + cur, r2_0); vst1q_u8(dsts[2] + cur + 16u, r2_1);
            vst1q_u8(dsts[3] + cur, r3_0); vst1q_u8(dsts[3] + cur + 16u, r3_1);
            vst1q_u8(dsts[4] + cur, r4_0); vst1q_u8(dsts[4] + cur + 16u, r4_1);
            if constexpr (Rows >= 6) { vst1q_u8(dsts[5] + cur, r5_0); vst1q_u8(dsts[5] + cur + 16u, r5_1); }
            if constexpr (Rows >= 7) { vst1q_u8(dsts[6] + cur, r6_0); vst1q_u8(dsts[6] + cur + 16u, r6_1); }
            if constexpr (Rows >= 8) { vst1q_u8(dsts[7] + cur, r7_0); vst1q_u8(dsts[7] + cur + 16u, r7_1); }
        }
        for (; pos + 16u <= len; pos += 16u) {
            const size_t cur = offset + pos;
            const uint8x16_t s0_0 = col0_is_ones ? vld1q_u8(srcs[0] + cur) : zero;
            uint8x16_t r0_0 = s0_0, r1_0 = s0_0, r2_0 = s0_0, r3_0 = s0_0, r4_0 = s0_0;
            [[maybe_unused]] uint8x16_t r5_0 = s0_0, r6_0 = s0_0, r7_0 = s0_0;
            for (uint32_t j = j_start; j < num_src; ++j) {
                const uint8x16_t x0 = vld1q_u8(srcs[j] + cur);
                if constexpr (Row0Ones) r0_0 = veorq_u8(r0_0, x0);
                const uint8x16_t lo0 = vandq_u8(x0, mask_0f);
                const uint8x16_t hi0 = vshrq_n_u8(x0, 4);
                auto mac_one = [&](uint8x16_t& a0, int row_idx) noexcept {
                    const uint8_t c = row_major_mat[static_cast<size_t>(row_idx) * num_src + j];
                    a0 = neon_gf_mul_xor_nibbles(a0, lo0, hi0, neon_load_lut(c));
                };
                if constexpr (!Row0Ones) mac_one(r0_0, 0);
                mac_one(r1_0, 1);
                mac_one(r2_0, 2);
                mac_one(r3_0, 3);
                mac_one(r4_0, 4);
                if constexpr (Rows >= 6) mac_one(r5_0, 5);
                if constexpr (Rows >= 7) mac_one(r6_0, 6);
                if constexpr (Rows >= 8) mac_one(r7_0, 7);
            }
            vst1q_u8(dsts[0] + cur, r0_0);
            vst1q_u8(dsts[1] + cur, r1_0);
            vst1q_u8(dsts[2] + cur, r2_0);
            vst1q_u8(dsts[3] + cur, r3_0);
            vst1q_u8(dsts[4] + cur, r4_0);
            if constexpr (Rows >= 6) vst1q_u8(dsts[5] + cur, r5_0);
            if constexpr (Rows >= 7) vst1q_u8(dsts[6] + cur, r6_0);
            if constexpr (Rows >= 8) vst1q_u8(dsts[7] + cur, r7_0);
        }
        constexpr int kMulStart = Row0Ones ? 1 : 0;
        for (; pos < len; ++pos) {
            const size_t cur = offset + pos;
            uint8_t acc[Rows];
            const uint8_t init_v = col0_is_ones ? srcs[0][cur] : uint8_t{0};
            for (int r = 0; r < Rows; ++r) acc[r] = init_v;
            for (uint32_t j = j_start; j < num_src; ++j) {
                const uint8_t x = srcs[j][cur];
                if constexpr (Row0Ones) acc[0] = static_cast<uint8_t>(acc[0] ^ x);
                const uint8_t lo_n = static_cast<uint8_t>(x & 0x0F);
                const uint8_t hi_n = static_cast<uint8_t>(x >> 4);
                for (int r = kMulStart; r < Rows; ++r) {
                    const uint8_t c = row_major_mat[static_cast<size_t>(r) * num_src + j];
                    const NibblePair& ep = kNibblePairTbl.entry[c];
                    acc[r] = static_cast<uint8_t>(acc[r] ^ ep.lo[lo_n] ^ ep.hi[hi_n]);
                }
            }
            for (int r = 0; r < Rows; ++r) dsts[r][cur] = acc[r];
        }
    }
#endif
#else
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
            for (; pos + 64u <= len; pos += 64u) {
                const size_t cur = offset + pos;
                uint8x16_t a0, a1, a2, a3;
                if (col0_is_ones) {
                    a0 = vld1q_u8(srcs[0] + cur);
                    a1 = vld1q_u8(srcs[0] + cur + 16u);
                    a2 = vld1q_u8(srcs[0] + cur + 32u);
                    a3 = vld1q_u8(srcs[0] + cur + 48u);
                } else {
                    const uint8x16_t z = vdupq_n_u8(0u);
                    a0 = z; a1 = z; a2 = z; a3 = z;
                }
                for (uint32_t j = j_start; j < num_src; ++j) {
                    a0 = veorq_u8(a0, vld1q_u8(srcs[j] + cur));
                    a1 = veorq_u8(a1, vld1q_u8(srcs[j] + cur + 16u));
                    a2 = veorq_u8(a2, vld1q_u8(srcs[j] + cur + 32u));
                    a3 = veorq_u8(a3, vld1q_u8(srcs[j] + cur + 48u));
                }
                vst1q_u8(dsts[0] + cur, a0);
                vst1q_u8(dsts[0] + cur + 16u, a1);
                vst1q_u8(dsts[0] + cur + 32u, a2);
                vst1q_u8(dsts[0] + cur + 48u, a3);
            }
            for (; pos + 16u <= len; pos += 16u) {
                const size_t cur = offset + pos;
                uint8x16_t a0 = col0_is_ones ? vld1q_u8(srcs[0] + cur) : vdupq_n_u8(0u);
                for (uint32_t j = j_start; j < num_src; ++j) {
                    a0 = veorq_u8(a0, vld1q_u8(srcs[j] + cur));
                }
                vst1q_u8(dsts[0] + cur, a0);
            }
        } else {
            // 256B L1D strip-mined tile with j-outer: hoists all Rows NeonTbl loads across
            // 16 NEON vectors (16x fewer LUT loads; <= 23/32 NEON regs even at Rows=8 => 0 spills!).
            constexpr size_t kTileBytes = 256u;
            constexpr int kMulStart = Row0Ones ? 1 : 0;
            constexpr int kMulRows = Rows - kMulStart;
            alignas(16) uint8_t acc_tile[Rows][kTileBytes];
            const uint8x16_t mask_0f = vdupq_n_u8(0x0F);

            for (; pos + 16u <= len; ) {
                const size_t rem_vec = (len - pos) & ~size_t{15u};
                const size_t tlen = (rem_vec < kTileBytes) ? rem_vec : kTileBytes;
                const size_t cur = offset + pos;

                if (col0_is_ones) {
                    const uint8_t* s0 = srcs[0] + cur;
                    for (size_t k = 0u; k < tlen; k += 16u) {
                        const uint8x16_t v0 = vld1q_u8(s0 + k);
                        for (int r = 0; r < Rows; ++r) vst1q_u8(acc_tile[r] + k, v0);
                    }
                } else {
                    const uint8x16_t z = vdupq_n_u8(0);
                    for (int r = 0; r < Rows; ++r) {
                        for (size_t k = 0u; k < tlen; k += 16u) vst1q_u8(acc_tile[r] + k, z);
                    }
                }

                for (uint32_t j = j_start; j < num_src; ++j) {
                    const uint8_t* sj = srcs[j] + cur;
                    NeonTbl tbls[kMulRows];
                    for (int m = 0; m < kMulRows; ++m) {
                        const uint8_t c =
                            row_major_mat[static_cast<size_t>(kMulStart + m) * num_src + j];
                        tbls[m] = neon_load_tbl(kSplitNibbleTbl.lo[c], kSplitNibbleTbl.hi[c]);
                    }
                    for (size_t k = 0u; k < tlen; k += 16u) {
                        const uint8x16_t x = vld1q_u8(sj + k);
                        if constexpr (Row0Ones) {
                            vst1q_u8(acc_tile[0] + k, veorq_u8(vld1q_u8(acc_tile[0] + k), x));
                        }
                        const uint8x16_t lo_nib = vandq_u8(x, mask_0f);
                        const uint8x16_t hi_nib = vshrq_n_u8(x, 4);
                        for (int m = 0; m < kMulRows; ++m) {
                            const uint8x16_t a = vld1q_u8(acc_tile[kMulStart + m] + k);
                            vst1q_u8(acc_tile[kMulStart + m] + k,
                                     veorq_u8(a, neon_gf_mul_nibbles(lo_nib, hi_nib, tbls[m])));
                        }
                    }
                }

                for (int r = 0; r < Rows; ++r) {
                    uint8_t* dr = dsts[r] + cur;
                    for (size_t k = 0u; k < tlen; k += 16u) {
                        vst1q_u8(dr + k, vld1q_u8(acc_tile[r] + k));
                    }
                }
                pos += tlen;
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
#endif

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
        uint32_t r0 = 0u;
        while (r0 < num_dst) {
            const uint32_t rem = num_dst - r0;
            const bool blk_row0 = row0_is_ones && (r0 == 0u);
            uint8_t* const* d = dsts + r0;
            const uint8_t* m = row_major_mat + static_cast<size_t>(r0) * num_src;
#if defined(__aarch64__) || defined(_M_ARM64)
# if defined(__clang__)
            if (rem >= 5u) {
                const uint32_t rcnt8 = (rem >= 8u) ? 8u : rem;
                if (blk_row0) {
                    switch (rcnt8) {
                        case 8: gf8_matmul_8out_t<8, true>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                        case 7: gf8_matmul_8out_t<7, true>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                        case 6: gf8_matmul_8out_t<6, true>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                        case 5: gf8_matmul_8out_t<5, true>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                        default: break;
                    }
                } else {
                    switch (rcnt8) {
                        case 8: gf8_matmul_8out_t<8, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                        case 7: gf8_matmul_8out_t<7, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                        case 6: gf8_matmul_8out_t<6, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                        case 5: gf8_matmul_8out_t<5, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                        default: break;
                    }
                }
                r0 += rcnt8;
                continue;
            }
# endif
#else
            if (rem >= 8u) {
                if (blk_row0) gf8_matmul_4out_t<8, true>(d, srcs, num_src, m, col0_is_ones, offset, len);
                else gf8_matmul_4out_t<8, false>(d, srcs, num_src, m, col0_is_ones, offset, len);
                r0 += 8u;
                continue;
            }
#endif
            const uint32_t rcnt = (rem >= 4u) ? 4u : rem;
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
            r0 += rcnt;
        }
    }

#if defined(__aarch64__) || defined(_M_ARM64)
    // One source (or old XOR new) feeds up to eight parity rows. Keep one
    // pair of nibble tables per row and split each source vector just once.
    template <unsigned Rows>
    static CHEETAH_NOINLINE void gf8_delta_rows(uint8_t* const* dsts, const uint8_t* src,
                                                 const uint8_t* other, const uint8_t* coeffs,
                                                 bool ones, size_t len) noexcept {
        const NeonTbl t0 = neon_load_lut(ones ? 1u : coeffs[0]);
        const NeonTbl t1 = Rows > 1 ? neon_load_lut(coeffs[1]) : t0;
        const NeonTbl t2 = Rows > 2 ? neon_load_lut(coeffs[2]) : t0;
        const NeonTbl t3 = Rows > 3 ? neon_load_lut(coeffs[3]) : t0;
        size_t i = 0u;
        for (; len - i >= 16u; i += 16u) {
            uint8x16_t v = vld1q_u8(src + i);
            if (other) v = veorq_u8(v, vld1q_u8(other + i));
            const uint8x16_t lo = vandq_u8(v, vdupq_n_u8(15));
            const uint8x16_t hi = vshrq_n_u8(v, 4);
            auto update = [&](unsigned r, NeonTbl lut) noexcept {
                uint8_t* p = dsts[r] + i;
                vst1q_u8(p, neon_gf_mul_xor_nibbles(vld1q_u8(p), lo, hi, lut));
            };
            if (ones) neon_xor_store(dsts[0] + i, v);
            else update(0, t0);
            if constexpr (Rows > 1) update(1, t1);
            if constexpr (Rows > 2) update(2, t2);
            if constexpr (Rows > 3) update(3, t3);
        }
        for (; i < len; ++i) {
            const uint8_t v = static_cast<uint8_t>(src[i] ^ (other ? other[i] : 0));
            for (unsigned r = 0; r < Rows; ++r) {
                dsts[r][i] ^= (ones && r == 0) ? v : neon_s_gf8_mul(v, coeffs[r]);
            }
        }
    }

    static void gf8_delta(uint8_t* const* dsts, uint32_t rows, const uint8_t* src,
                          const uint8_t* other, const uint8_t* coeffs, bool ones, size_t len) noexcept {
        for (; rows >= 4u; rows -= 4u, dsts += 4, coeffs += 4) {
            gf8_delta_rows<4>(dsts, src, other, coeffs, ones, len);
            ones = false;
        }
        switch (rows) {
            case 3: gf8_delta_rows<3>(dsts, src, other, coeffs, ones, len); break;
            case 2: gf8_delta_rows<2>(dsts, src, other, coeffs, ones, len); break;
            case 1: gf8_delta_rows<1>(dsts, src, other, coeffs, ones, len); break;
        }
    }

    // Single-pass register-resident RMW GF(2^8) 1..4-row MAC (eliminates 1 KiB tmp_out stack bounce
    // and 4 separate xor_buf passes on parity updates and multi-block spillover).
    template <int Rows, bool Row0Ones>
    CHEETAH_NOINLINE static void gf8_mac_rmw_4out_t(uint8_t* const* __restrict dsts,
                                                    const uint8_t* const* __restrict srcs,
                                                    uint32_t num_src,
                                                    const uint8_t* __restrict row_major_mat,
                                                    size_t len) noexcept {
        static_assert(Rows >= 1 && Rows <= 4, "AArch64 gf8_mac_rmw_4out_t expects Rows in 1..4");
        if constexpr (Rows == 1 && Row0Ones) {
            size_t pos = 0u;
            for (; pos + 64u <= len; pos += 64u) {
                uint8x16_t a0 = vld1q_u8(dsts[0] + pos);
                uint8x16_t a1 = vld1q_u8(dsts[0] + pos + 16u);
                uint8x16_t a2 = vld1q_u8(dsts[0] + pos + 32u);
                uint8x16_t a3 = vld1q_u8(dsts[0] + pos + 48u);
                uint32_t j = 0u;
                for (; num_src - j >= 2u; j += 2u) {
                    const uint8_t* s0 = srcs[j] + pos;
                    const uint8_t* s1 = srcs[j + 1u] + pos;
                    a0 = neon_xor3(a0, vld1q_u8(s0), vld1q_u8(s1));
                    a1 = neon_xor3(a1, vld1q_u8(s0 + 16u), vld1q_u8(s1 + 16u));
                    a2 = neon_xor3(a2, vld1q_u8(s0 + 32u), vld1q_u8(s1 + 32u));
                    a3 = neon_xor3(a3, vld1q_u8(s0 + 48u), vld1q_u8(s1 + 48u));
                }
                for (; j < num_src; ++j) {
                    const uint8_t* sj = srcs[j] + pos;
                    a0 = veorq_u8(a0, vld1q_u8(sj));
                    a1 = veorq_u8(a1, vld1q_u8(sj + 16u));
                    a2 = veorq_u8(a2, vld1q_u8(sj + 32u));
                    a3 = veorq_u8(a3, vld1q_u8(sj + 48u));
                }
                vst1q_u8(dsts[0] + pos, a0);
                vst1q_u8(dsts[0] + pos + 16u, a1);
                vst1q_u8(dsts[0] + pos + 32u, a2);
                vst1q_u8(dsts[0] + pos + 48u, a3);
            }
            for (; pos + 16u <= len; pos += 16u) {
                uint8x16_t a0 = vld1q_u8(dsts[0] + pos);
                for (uint32_t j = 0u; j < num_src; ++j) {
                    a0 = veorq_u8(a0, vld1q_u8(srcs[j] + pos));
                }
                vst1q_u8(dsts[0] + pos, a0);
            }
            for (; pos < len; ++pos) {
                uint8_t a = dsts[0][pos];
                for (uint32_t j = 0u; j < num_src; ++j) a = static_cast<uint8_t>(a ^ srcs[j][pos]);
                dsts[0][pos] = a;
            }
            (void)row_major_mat;
            return;
        } else {
            const uint8x16_t zero = vdupq_n_u8(0u);
            const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
            const uint8_t* m0 = row_major_mat;
            [[maybe_unused]] const uint8_t* m1 = (Rows >= 2) ? (row_major_mat + num_src) : nullptr;
            [[maybe_unused]] const uint8_t* m2 = (Rows >= 3) ? (row_major_mat + 2u * num_src) : nullptr;
            [[maybe_unused]] const uint8_t* m3 = (Rows >= 4) ? (row_major_mat + 3u * num_src) : nullptr;

            size_t pos = 0u;
            if constexpr (Rows <= 2) {
                for (; pos + 64u <= len; pos += 64u) {
                    uint8x16_t d0a = vld1q_u8(dsts[0] + pos);
                    uint8x16_t d0b = vld1q_u8(dsts[0] + pos + 16u);
                    uint8x16_t d0c = vld1q_u8(dsts[0] + pos + 32u);
                    uint8x16_t d0d = vld1q_u8(dsts[0] + pos + 48u);
                    [[maybe_unused]] uint8x16_t d1a = zero, d1b = zero, d1c = zero, d1d = zero;
                    if constexpr (Rows >= 2) {
                        d1a = vld1q_u8(dsts[1] + pos);
                        d1b = vld1q_u8(dsts[1] + pos + 16u);
                        d1c = vld1q_u8(dsts[1] + pos + 32u);
                        d1d = vld1q_u8(dsts[1] + pos + 48u);
                    }
                    for (uint32_t j = 0u; j < num_src; ++j) {
                        const uint8_t* sj = srcs[j] + pos;
                        const uint8x16_t va = vld1q_u8(sj),       vb = vld1q_u8(sj + 16u);
                        const uint8x16_t vc = vld1q_u8(sj + 32u), vd = vld1q_u8(sj + 48u);
                        if constexpr (Row0Ones) {
                            d0a = veorq_u8(d0a, va); d0b = veorq_u8(d0b, vb);
                            d0c = veorq_u8(d0c, vc); d0d = veorq_u8(d0d, vd);
                        } else {
                            const NeonTbl t0 = neon_load_lut(m0[j]);
                            d0a = neon_gf_mul_xor_vec(d0a, va, t0, mask_0f);
                            d0b = neon_gf_mul_xor_vec(d0b, vb, t0, mask_0f);
                            d0c = neon_gf_mul_xor_vec(d0c, vc, t0, mask_0f);
                            d0d = neon_gf_mul_xor_vec(d0d, vd, t0, mask_0f);
                        }
                        if constexpr (Rows >= 2) {
                            const NeonTbl t1 = neon_load_lut(m1[j]);
                            d1a = neon_gf_mul_xor_vec(d1a, va, t1, mask_0f);
                            d1b = neon_gf_mul_xor_vec(d1b, vb, t1, mask_0f);
                            d1c = neon_gf_mul_xor_vec(d1c, vc, t1, mask_0f);
                            d1d = neon_gf_mul_xor_vec(d1d, vd, t1, mask_0f);
                        }
                    }
                    vst1q_u8(dsts[0] + pos, d0a);       vst1q_u8(dsts[0] + pos + 16u, d0b);
                    vst1q_u8(dsts[0] + pos + 32u, d0c); vst1q_u8(dsts[0] + pos + 48u, d0d);
                    if constexpr (Rows >= 2) {
                        vst1q_u8(dsts[1] + pos, d1a);       vst1q_u8(dsts[1] + pos + 16u, d1b);
                        vst1q_u8(dsts[1] + pos + 32u, d1c); vst1q_u8(dsts[1] + pos + 48u, d1d);
                    }
                }
            }
            for (; pos + 32u <= len; pos += 32u) {
                uint8x16_t d0a = vld1q_u8(dsts[0] + pos);
                uint8x16_t d0b = vld1q_u8(dsts[0] + pos + 16u);
                [[maybe_unused]] uint8x16_t d1a = zero, d1b = zero;
                [[maybe_unused]] uint8x16_t d2a = zero, d2b = zero;
                [[maybe_unused]] uint8x16_t d3a = zero, d3b = zero;
                if constexpr (Rows >= 2) { d1a = vld1q_u8(dsts[1] + pos); d1b = vld1q_u8(dsts[1] + pos + 16u); }
                if constexpr (Rows >= 3) { d2a = vld1q_u8(dsts[2] + pos); d2b = vld1q_u8(dsts[2] + pos + 16u); }
                if constexpr (Rows >= 4) { d3a = vld1q_u8(dsts[3] + pos); d3b = vld1q_u8(dsts[3] + pos + 16u); }
                for (uint32_t j = 0u; j < num_src; ++j) {
                    const uint8_t* sj = srcs[j] + pos;
                    const uint8x16_t va = vld1q_u8(sj);
                    const uint8x16_t vb = vld1q_u8(sj + 16u);
                    const uint8x16_t loa = vandq_u8(va, mask_0f), hia = vshrq_n_u8(va, 4);
                    const uint8x16_t lob = vandq_u8(vb, mask_0f), hib = vshrq_n_u8(vb, 4);
                    if constexpr (Row0Ones) {
                        d0a = veorq_u8(d0a, va);
                        d0b = veorq_u8(d0b, vb);
                    } else {
                        const NeonTbl t0 = neon_load_lut(m0[j]);
                        d0a = neon_gf_mul_xor_nibbles(d0a, loa, hia, t0);
                        d0b = neon_gf_mul_xor_nibbles(d0b, lob, hib, t0);
                    }
                    if constexpr (Rows >= 2) {
                        const NeonTbl t1 = neon_load_lut(m1[j]);
                        d1a = neon_gf_mul_xor_nibbles(d1a, loa, hia, t1);
                        d1b = neon_gf_mul_xor_nibbles(d1b, lob, hib, t1);
                    }
                    if constexpr (Rows >= 3) {
                        const NeonTbl t2 = neon_load_lut(m2[j]);
                        d2a = neon_gf_mul_xor_nibbles(d2a, loa, hia, t2);
                        d2b = neon_gf_mul_xor_nibbles(d2b, lob, hib, t2);
                    }
                    if constexpr (Rows >= 4) {
                        const NeonTbl t3 = neon_load_lut(m3[j]);
                        d3a = neon_gf_mul_xor_nibbles(d3a, loa, hia, t3);
                        d3b = neon_gf_mul_xor_nibbles(d3b, lob, hib, t3);
                    }
                }
                vst1q_u8(dsts[0] + pos, d0a); vst1q_u8(dsts[0] + pos + 16u, d0b);
                if constexpr (Rows >= 2) { vst1q_u8(dsts[1] + pos, d1a); vst1q_u8(dsts[1] + pos + 16u, d1b); }
                if constexpr (Rows >= 3) { vst1q_u8(dsts[2] + pos, d2a); vst1q_u8(dsts[2] + pos + 16u, d2b); }
                if constexpr (Rows >= 4) { vst1q_u8(dsts[3] + pos, d3a); vst1q_u8(dsts[3] + pos + 16u, d3b); }
            }
            for (; pos + 16u <= len; pos += 16u) {
                uint8x16_t d0 = vld1q_u8(dsts[0] + pos);
                [[maybe_unused]] uint8x16_t d1 = zero;
                [[maybe_unused]] uint8x16_t d2 = zero;
                [[maybe_unused]] uint8x16_t d3 = zero;
                if constexpr (Rows >= 2) d1 = vld1q_u8(dsts[1] + pos);
                if constexpr (Rows >= 3) d2 = vld1q_u8(dsts[2] + pos);
                if constexpr (Rows >= 4) d3 = vld1q_u8(dsts[3] + pos);
                for (uint32_t j = 0u; j < num_src; ++j) {
                    const uint8x16_t v = vld1q_u8(srcs[j] + pos);
                    const uint8x16_t lo = vandq_u8(v, mask_0f), hi = vshrq_n_u8(v, 4);
                    if constexpr (Row0Ones) d0 = veorq_u8(d0, v);
                    else d0 = neon_gf_mul_xor_nibbles(d0, lo, hi, neon_load_lut(m0[j]));
                    if constexpr (Rows >= 2) d1 = neon_gf_mul_xor_nibbles(d1, lo, hi, neon_load_lut(m1[j]));
                    if constexpr (Rows >= 3) d2 = neon_gf_mul_xor_nibbles(d2, lo, hi, neon_load_lut(m2[j]));
                    if constexpr (Rows >= 4) d3 = neon_gf_mul_xor_nibbles(d3, lo, hi, neon_load_lut(m3[j]));
                }
                vst1q_u8(dsts[0] + pos, d0);
                if constexpr (Rows >= 2) vst1q_u8(dsts[1] + pos, d1);
                if constexpr (Rows >= 3) vst1q_u8(dsts[2] + pos, d2);
                if constexpr (Rows >= 4) vst1q_u8(dsts[3] + pos, d3);
            }
            constexpr int kMulStart = Row0Ones ? 1 : 0;
            for (; pos < len; ++pos) {
                uint8_t acc[Rows];
                for (int r = 0; r < Rows; ++r) acc[r] = dsts[r][pos];
                for (uint32_t j = 0u; j < num_src; ++j) {
                    const uint8_t x = srcs[j][pos];
                    if constexpr (Row0Ones) acc[0] = static_cast<uint8_t>(acc[0] ^ x);
                    const uint8_t lo_n = static_cast<uint8_t>(x & 0x0Fu);
                    const uint8_t hi_n = static_cast<uint8_t>(x >> 4u);
                    for (int r = kMulStart; r < Rows; ++r) {
                        const uint8_t c = row_major_mat[static_cast<size_t>(r) * num_src + j];
                        acc[r] = static_cast<uint8_t>(
                            acc[r] ^ kSplitNibbleTbl.lo[c][lo_n] ^ kSplitNibbleTbl.hi[c][hi_n]);
                    }
                }
                for (int r = 0; r < Rows; ++r) dsts[r][pos] = acc[r];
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
        uint32_t r0 = 0u;
        while (r0 < num_dst) {
            const uint32_t rem = num_dst - r0;
            const uint32_t rcnt = (rem >= 4u) ? 4u : rem;
            const bool blk_row0 = row0_is_ones && (r0 == 0u);
            uint8_t* const* d = dsts + r0;
            const uint8_t* m = row_major_mat + static_cast<size_t>(r0) * num_src;
            if (blk_row0) {
                switch (rcnt) {
                    case 4: gf8_mac_rmw_4out_t<4, true>(d, srcs, num_src, m, len); break;
                    case 3: gf8_mac_rmw_4out_t<3, true>(d, srcs, num_src, m, len); break;
                    case 2: gf8_mac_rmw_4out_t<2, true>(d, srcs, num_src, m, len); break;
                    case 1: gf8_mac_rmw_4out_t<1, true>(d, srcs, num_src, m, len); break;
                    default: break;
                }
            } else {
                switch (rcnt) {
                    case 4: gf8_mac_rmw_4out_t<4, false>(d, srcs, num_src, m, len); break;
                    case 3: gf8_mac_rmw_4out_t<3, false>(d, srcs, num_src, m, len); break;
                    case 2: gf8_mac_rmw_4out_t<2, false>(d, srcs, num_src, m, len); break;
                    case 1: gf8_mac_rmw_4out_t<1, false>(d, srcs, num_src, m, len); break;
                    default: break;
                }
            }
            r0 += rcnt;
        }
    }
#endif

    static void tower_scale_planar_general(uint8_t* dst, const uint8_t* src,
                                           uint8_t k0, uint8_t k1, uint8_t k2,
                                           size_t bytes) noexcept {
        const NeonTbl t0 = neon_load_lut(k0);
        const NeonTbl t1 = neon_load_lut(k1);
        const NeonTbl t2 = neon_load_lut(k2);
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
                vst1q_u8(dst + off + lane, neon_gf_mul_xor_nibbles(p0, lo_b, hi_b, t1));
                const uint8x16_t lo_s = veorq_u8(lo_a, lo_b);
                const uint8x16_t hi_s = veorq_u8(hi_a, hi_b);
                vst1q_u8(dst + off + 32u + lane, neon_gf_mul_xor_nibbles(p0, lo_s, hi_s, t2));
            }
        }
    }

    CHEETAH_NOINLINE static void tower_scale_xor_planar_general(uint8_t* __restrict dst,
                                                                const uint8_t* __restrict src,
                                                                uint8_t k0, uint8_t k1, uint8_t k2,
                                                                size_t bytes) noexcept {
        const NeonTbl t0 = neon_load_lut(k0);
        const NeonTbl t1 = neon_load_lut(k1);
        const NeonTbl t2 = neon_load_lut(k2);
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
                vst1q_u8(dst + off + lane, neon_xor3(d0, p0, p1));
                const uint8x16_t lo_s = veorq_u8(lo_a, lo_b);
                const uint8x16_t hi_s = veorq_u8(hi_a, hi_b);
                const uint8x16_t p2 = neon_gf_mul_nibbles(lo_s, hi_s, t2);
                const uint8x16_t d1 = vld1q_u8(dst + off + 32u + lane);
                vst1q_u8(dst + off + 32u + lane, neon_xor3(d1, p0, p2));
            }
        }
    }

    static CHEETAH_FORCE_INLINE void neon_tower_r2_fwd_step16(
        uint8_t* __restrict x, uint8_t* __restrict y, size_t off, size_t lane,
        NeonTbl t0, NeonTbl t1, NeonTbl t2, uint8x16_t mask_0f) noexcept {
        const uint8x16_t y0 = vld1q_u8(y + off + lane);
        const uint8x16_t lo_a = vandq_u8(y0, mask_0f);
        const uint8x16_t hi_a = vshrq_n_u8(y0, 4);
        const uint8x16_t p0 = neon_gf_mul_nibbles(lo_a, hi_a, t0);
        const uint8x16_t y1 = vld1q_u8(y + off + 32u + lane);
        const uint8x16_t lo_b = vandq_u8(y1, mask_0f);
        const uint8x16_t hi_b = vshrq_n_u8(y1, 4);
        const uint8x16_t p1 = neon_gf_mul_nibbles(lo_b, hi_b, t1);
        const uint8x16_t x0 = vld1q_u8(x + off + lane);
        const uint8x16_t nx0 = neon_xor3(x0, p0, p1);
        vst1q_u8(x + off + lane, nx0);
        vst1q_u8(y + off + lane, veorq_u8(nx0, y0));
        const uint8x16_t lo_s = veorq_u8(lo_a, lo_b);
        const uint8x16_t hi_s = veorq_u8(hi_a, hi_b);
        const uint8x16_t p2 = neon_gf_mul_nibbles(lo_s, hi_s, t2);
        const uint8x16_t x1 = vld1q_u8(x + off + 32u + lane);
        const uint8x16_t nx1 = neon_xor3(x1, p0, p2);
        vst1q_u8(x + off + 32u + lane, nx1);
        vst1q_u8(y + off + 32u + lane, veorq_u8(nx1, y1));
    }

    static CHEETAH_FORCE_INLINE void neon_tower_r2_inv_step16(
        uint8_t* __restrict x, uint8_t* __restrict y, size_t off, size_t lane,
        NeonTbl t0, NeonTbl t1, NeonTbl t2, uint8x16_t mask_0f) noexcept {
        const uint8x16_t x0 = vld1q_u8(x + off + lane);
        const uint8x16_t ny0 = veorq_u8(x0, vld1q_u8(y + off + lane));
        vst1q_u8(y + off + lane, ny0);
        const uint8x16_t lo_a = vandq_u8(ny0, mask_0f);
        const uint8x16_t hi_a = vshrq_n_u8(ny0, 4);
        const uint8x16_t p0 = neon_gf_mul_nibbles(lo_a, hi_a, t0);
        const uint8x16_t x1 = vld1q_u8(x + off + 32u + lane);
        const uint8x16_t ny1 = veorq_u8(x1, vld1q_u8(y + off + 32u + lane));
        vst1q_u8(y + off + 32u + lane, ny1);
        const uint8x16_t lo_b = vandq_u8(ny1, mask_0f);
        const uint8x16_t hi_b = vshrq_n_u8(ny1, 4);
        const uint8x16_t p1 = neon_gf_mul_nibbles(lo_b, hi_b, t1);
        vst1q_u8(x + off + lane, neon_xor3(x0, p0, p1));
        const uint8x16_t lo_s = veorq_u8(lo_a, lo_b);
        const uint8x16_t hi_s = veorq_u8(hi_a, hi_b);
        const uint8x16_t p2 = neon_gf_mul_nibbles(lo_s, hi_s, t2);
        vst1q_u8(x + off + 32u + lane, neon_xor3(x1, p0, p2));
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_planar_general(uint8_t* __restrict x,
                                                             uint8_t* __restrict y,
                                                             uint8_t k0, uint8_t k1, uint8_t k2,
                                                             size_t bytes) noexcept {
        const NeonTbl t0 = neon_load_lut(k0);
        const NeonTbl t1 = neon_load_lut(k1);
        const NeonTbl t2 = neon_load_lut(k2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                neon_tower_r2_fwd_step16(x, y, off, lane, t0, t1, t2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_planar_general(uint8_t* __restrict x,
                                                             uint8_t* __restrict y,
                                                             uint8_t k0, uint8_t k1, uint8_t k2,
                                                             size_t bytes) noexcept {
        const NeonTbl t0 = neon_load_lut(k0);
        const NeonTbl t1 = neon_load_lut(k1);
        const NeonTbl t2 = neon_load_lut(k2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                neon_tower_r2_inv_step16(x, y, off, lane, t0, t1, t2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_2pair_planar_general(
        uint8_t* __restrict x0, uint8_t* __restrict y0,
        uint8_t* __restrict x1, uint8_t* __restrict y1,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const NeonTbl t0 = neon_load_lut(k0);
        const NeonTbl t1 = neon_load_lut(k1);
        const NeonTbl t2 = neon_load_lut(k2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                neon_tower_r2_fwd_step16(x0, y0, off, lane, t0, t1, t2, mask_0f);
            }
        }
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                neon_tower_r2_fwd_step16(x1, y1, off, lane, t0, t1, t2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_2pair_planar_general(
        uint8_t* __restrict x0, uint8_t* __restrict y0,
        uint8_t* __restrict x1, uint8_t* __restrict y1,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const NeonTbl t0 = neon_load_lut(k0);
        const NeonTbl t1 = neon_load_lut(k1);
        const NeonTbl t2 = neon_load_lut(k2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                neon_tower_r2_inv_step16(x0, y0, off, lane, t0, t1, t2, mask_0f);
            }
        }
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                neon_tower_r2_inv_step16(x1, y1, off, lane, t0, t1, t2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_planar_general_batch(
        uint8_t* base, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const NeonTbl t0 = neon_load_lut(k0);
        const NeonTbl t1 = neon_load_lut(k1);
        const NeonTbl t2 = neon_load_lut(k2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    neon_tower_r2_fwd_step16(x, y, off, lane, t0, t1, t2, mask_0f);
                }
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_planar_general_batch(
        uint8_t* base, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const NeonTbl t0 = neon_load_lut(k0);
        const NeonTbl t1 = neon_load_lut(k1);
        const NeonTbl t2 = neon_load_lut(k2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    neon_tower_r2_inv_step16(x, y, off, lane, t0, t1, t2, mask_0f);
                }
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_2batch_planar_general(
        uint8_t* base0, uint8_t* base1, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const NeonTbl t0 = neon_load_lut(k0);
        const NeonTbl t1 = neon_load_lut(k1);
        const NeonTbl t2 = neon_load_lut(k2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base0 + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    neon_tower_r2_fwd_step16(x, y, off, lane, t0, t1, t2, mask_0f);
                }
            }
        }
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base1 + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    neon_tower_r2_fwd_step16(x, y, off, lane, t0, t1, t2, mask_0f);
                }
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_2batch_planar_general(
        uint8_t* base0, uint8_t* base1, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const NeonTbl t0 = neon_load_lut(k0);
        const NeonTbl t1 = neon_load_lut(k1);
        const NeonTbl t2 = neon_load_lut(k2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base0 + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    neon_tower_r2_inv_step16(x, y, off, lane, t0, t1, t2, mask_0f);
                }
            }
        }
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base1 + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    neon_tower_r2_inv_step16(x, y, off, lane, t0, t1, t2, mask_0f);
                }
            }
        }
    }

#if defined(__aarch64__) || defined(_M_ARM64)
    static CHEETAH_FORCE_INLINE void neon_tower_r2_fwd_regs(
        uint8x16_t& x0, uint8x16_t& x1, uint8x16_t& y0, uint8x16_t& y1,
        const cheetah_core::TowerTwiddle& tw, uint8x16_t mask_0f) noexcept {
        using cheetah_core::TwiddleKind;
        if (tw.kind == TwiddleKind::Zero) {
            y0 = veorq_u8(y0, x0);
            y1 = veorq_u8(y1, x1);
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            const uint8x16_t ox0 = x0;
            const uint8x16_t ox1 = x1;
            x0 = veorq_u8(x0, y0);
            x1 = veorq_u8(x1, y1);
            y0 = ox0;
            y1 = ox1;
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            const NeonTbl t0 = neon_load_lut(tw.k0);
            const uint8x16_t nx0 = neon_gf_mul_xor_vec(x0, y0, t0, mask_0f);
            const uint8x16_t nx1 = neon_gf_mul_xor_vec(x1, y1, t0, mask_0f);
            y0 = veorq_u8(y0, nx0);
            y1 = veorq_u8(y1, nx1);
            x0 = nx0;
            x1 = nx1;
            return;
        }
        const NeonTbl t0 = neon_load_lut(tw.k0);
        const NeonTbl t1 = neon_load_lut(tw.k1);
        const NeonTbl t2 = neon_load_lut(tw.k2);
        const uint8x16_t lo_a = vandq_u8(y0, mask_0f);
        const uint8x16_t hi_a = vshrq_n_u8(y0, 4);
        const uint8x16_t p0 = neon_gf_mul_nibbles(lo_a, hi_a, t0);
        const uint8x16_t lo_b = vandq_u8(y1, mask_0f);
        const uint8x16_t hi_b = vshrq_n_u8(y1, 4);
        const uint8x16_t p1 = neon_gf_mul_nibbles(lo_b, hi_b, t1);
        const uint8x16_t nx0 = neon_xor3(x0, p0, p1);
        y0 = veorq_u8(y0, nx0);
        x0 = nx0;
        const uint8x16_t p2 = neon_gf_mul_nibbles(veorq_u8(lo_a, lo_b), veorq_u8(hi_a, hi_b), t2);
        const uint8x16_t nx1 = neon_xor3(x1, p0, p2);
        y1 = veorq_u8(y1, nx1);
        x1 = nx1;
    }

    static CHEETAH_FORCE_INLINE void neon_tower_r2_inv_regs(
        uint8x16_t& x0, uint8x16_t& x1, uint8x16_t& y0, uint8x16_t& y1,
        const cheetah_core::TowerTwiddle& tw, uint8x16_t mask_0f) noexcept {
        using cheetah_core::TwiddleKind;
        if (tw.kind == TwiddleKind::Zero) {
            y0 = veorq_u8(y0, x0);
            y1 = veorq_u8(y1, x1);
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            const uint8x16_t oy0 = y0;
            const uint8x16_t oy1 = y1;
            y0 = veorq_u8(x0, y0);
            y1 = veorq_u8(x1, y1);
            x0 = oy0;
            x1 = oy1;
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            const NeonTbl t0 = neon_load_lut(tw.k0);
            y0 = veorq_u8(y0, x0);
            y1 = veorq_u8(y1, x1);
            x0 = neon_gf_mul_xor_vec(x0, y0, t0, mask_0f);
            x1 = neon_gf_mul_xor_vec(x1, y1, t0, mask_0f);
            return;
        }
        const NeonTbl t0 = neon_load_lut(tw.k0);
        const NeonTbl t1 = neon_load_lut(tw.k1);
        const NeonTbl t2 = neon_load_lut(tw.k2);
        y0 = veorq_u8(y0, x0);
        y1 = veorq_u8(y1, x1);
        const uint8x16_t lo_a = vandq_u8(y0, mask_0f);
        const uint8x16_t hi_a = vshrq_n_u8(y0, 4);
        const uint8x16_t p0 = neon_gf_mul_nibbles(lo_a, hi_a, t0);
        const uint8x16_t lo_b = vandq_u8(y1, mask_0f);
        const uint8x16_t hi_b = vshrq_n_u8(y1, 4);
        const uint8x16_t p1 = neon_gf_mul_nibbles(lo_b, hi_b, t1);
        x0 = neon_xor3(x0, p0, p1);
        const uint8x16_t p2 = neon_gf_mul_nibbles(veorq_u8(lo_a, lo_b), veorq_u8(hi_a, hi_b), t2);
        x1 = neon_xor3(x1, p0, p2);
    }

    CHEETAH_NOINLINE static void tower_r4_fwd_planar_general(
        uint8_t* __restrict p0, uint8_t* __restrict p1,
        uint8_t* __restrict p2, uint8_t* __restrict p3,
        const cheetah_core::TowerTwiddle& tw02,
        const cheetah_core::TowerTwiddle& tw01,
        const cheetah_core::TowerTwiddle& tw23,
        size_t bytes) noexcept {
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                uint8x16_t r0_0 = vld1q_u8(p0 + off + lane), r0_1 = vld1q_u8(p0 + off + 32u + lane);
                uint8x16_t r1_0 = vld1q_u8(p1 + off + lane), r1_1 = vld1q_u8(p1 + off + 32u + lane);
                uint8x16_t r2_0 = vld1q_u8(p2 + off + lane), r2_1 = vld1q_u8(p2 + off + 32u + lane);
                uint8x16_t r3_0 = vld1q_u8(p3 + off + lane), r3_1 = vld1q_u8(p3 + off + 32u + lane);
                neon_tower_r2_fwd_regs(r0_0, r0_1, r2_0, r2_1, tw02, mask_0f);
                neon_tower_r2_fwd_regs(r1_0, r1_1, r3_0, r3_1, tw02, mask_0f);
                neon_tower_r2_fwd_regs(r0_0, r0_1, r1_0, r1_1, tw01, mask_0f);
                neon_tower_r2_fwd_regs(r2_0, r2_1, r3_0, r3_1, tw23, mask_0f);
                vst1q_u8(p0 + off + lane, r0_0); vst1q_u8(p0 + off + 32u + lane, r0_1);
                vst1q_u8(p1 + off + lane, r1_0); vst1q_u8(p1 + off + 32u + lane, r1_1);
                vst1q_u8(p2 + off + lane, r2_0); vst1q_u8(p2 + off + 32u + lane, r2_1);
                vst1q_u8(p3 + off + lane, r3_0); vst1q_u8(p3 + off + 32u + lane, r3_1);
            }
        }
    }

    static CHEETAH_FORCE_INLINE void neon_xor_store(uint8_t* dst, uint8x16_t v) noexcept {
        vst1q_u8(dst, veorq_u8(vld1q_u8(dst), v));
    }

    // Fuse the inverse and accumulator update so four 128-byte rows never need
    // to be copied onto the stack. The same butterflies serve in-place transforms.
    template <bool Accumulate = false>
    CHEETAH_NOINLINE static void tower_r4_inv_planar_general(
        uint8_t* __restrict p0, uint8_t* __restrict p1,
        uint8_t* __restrict p2, uint8_t* __restrict p3,
        const cheetah_core::TowerTwiddle& tw02,
        const cheetah_core::TowerTwiddle& tw01,
        const cheetah_core::TowerTwiddle& tw23,
        size_t bytes, const uint8_t* src = nullptr, size_t step = 0u) noexcept {
        const uint8_t* s0 = Accumulate ? src : p0;
        const uint8_t* s1 = Accumulate ? src + step : p1;
        const uint8_t* s2 = Accumulate ? src + 2u * step : p2;
        const uint8_t* s3 = Accumulate ? src + 3u * step : p3;
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                uint8x16_t r0_0 = vld1q_u8(s0 + off + lane), r0_1 = vld1q_u8(s0 + off + 32u + lane);
                uint8x16_t r1_0 = vld1q_u8(s1 + off + lane), r1_1 = vld1q_u8(s1 + off + 32u + lane);
                uint8x16_t r2_0 = vld1q_u8(s2 + off + lane), r2_1 = vld1q_u8(s2 + off + 32u + lane);
                uint8x16_t r3_0 = vld1q_u8(s3 + off + lane), r3_1 = vld1q_u8(s3 + off + 32u + lane);
                neon_tower_r2_inv_regs(r0_0, r0_1, r1_0, r1_1, tw01, mask_0f);
                neon_tower_r2_inv_regs(r2_0, r2_1, r3_0, r3_1, tw23, mask_0f);
                neon_tower_r2_inv_regs(r0_0, r0_1, r2_0, r2_1, tw02, mask_0f);
                neon_tower_r2_inv_regs(r1_0, r1_1, r3_0, r3_1, tw02, mask_0f);
                if constexpr (Accumulate) {
                    neon_xor_store(p0 + off + lane, r0_0); neon_xor_store(p0 + off + 32u + lane, r0_1);
                    neon_xor_store(p1 + off + lane, r1_0); neon_xor_store(p1 + off + 32u + lane, r1_1);
                    neon_xor_store(p2 + off + lane, r2_0); neon_xor_store(p2 + off + 32u + lane, r2_1);
                    neon_xor_store(p3 + off + lane, r3_0); neon_xor_store(p3 + off + 32u + lane, r3_1);
                } else {
                    vst1q_u8(p0 + off + lane, r0_0); vst1q_u8(p0 + off + 32u + lane, r0_1);
                    vst1q_u8(p1 + off + lane, r1_0); vst1q_u8(p1 + off + 32u + lane, r1_1);
                    vst1q_u8(p2 + off + lane, r2_0); vst1q_u8(p2 + off + 32u + lane, r2_1);
                    vst1q_u8(p3 + off + lane, r3_0); vst1q_u8(p3 + off + 32u + lane, r3_1);
                }
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r4_fwd_planar_general_batch(
        uint8_t* base, uint32_t quarter, size_t row_stride, size_t bytes,
        const cheetah_core::TowerTwiddle& tw02,
        const cheetah_core::TowerTwiddle& tw01,
        const cheetah_core::TowerTwiddle& tw23) noexcept {
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        for (uint32_t r = 0u; r < quarter; ++r) {
            uint8_t* p0 = base + static_cast<size_t>(r) * row_stride;
            tower_r4_fwd_planar_general(p0, p0 + q_step, p0 + 2u * q_step, p0 + 3u * q_step,
                                        tw02, tw01, tw23, bytes);
        }
    }

    CHEETAH_NOINLINE static void tower_r4_inv_planar_general_batch(
        uint8_t* base, uint32_t quarter, size_t row_stride, size_t bytes,
        const cheetah_core::TowerTwiddle& tw02,
        const cheetah_core::TowerTwiddle& tw01,
        const cheetah_core::TowerTwiddle& tw23) noexcept {
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        for (uint32_t r = 0u; r < quarter; ++r) {
            uint8_t* p0 = base + static_cast<size_t>(r) * row_stride;
            tower_r4_inv_planar_general(p0, p0 + q_step, p0 + 2u * q_step, p0 + 3u * q_step,
                                        tw02, tw01, tw23, bytes);
        }
    }
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
    // ========================================================================
    // AArch64 Baseline PMULL.P8 + Deferred 0x11D Reduction Shard-EC Dot Products
    // ========================================================================

    CHEETAH_NOINLINE static void project_dot_gf8(
        const uint8_t* __restrict syn_row,
        const uint8_t* const* __restrict weight_cols,
        uint32_t num_cols,
        size_t len,
        uint8_t* __restrict acc_out) noexcept {
        const uint8x16_t zero = vdupq_n_u8(0u);
        if (num_cols == 4u) {
            const uint8_t* __restrict w0 = weight_cols[0];
            const uint8_t* __restrict w1 = weight_cols[1];
            const uint8_t* __restrict w2 = weight_cols[2];
            const uint8_t* __restrict w3 = weight_cols[3];
            uint8x16_t a0_lo = zero, a0_hi = zero;
            uint8x16_t a1_lo = zero, a1_hi = zero;
            uint8x16_t a2_lo = zero, a2_hi = zero;
            uint8x16_t a3_lo = zero, a3_hi = zero;
            size_t i = 0u;
            for (; i + 32u <= len; i += 32u) {
                const poly8x16_t s0 = vreinterpretq_p8_u8(vld1q_u8(syn_row + i));
                const poly8x16_t s1 = vreinterpretq_p8_u8(vld1q_u8(syn_row + i + 16u));
                neon_pmull_p8_acc2(a0_lo, a0_hi,
                                   s0, vreinterpretq_p8_u8(vld1q_u8(w0 + i)),
                                   s1, vreinterpretq_p8_u8(vld1q_u8(w0 + i + 16u)));
                neon_pmull_p8_acc2(a1_lo, a1_hi,
                                   s0, vreinterpretq_p8_u8(vld1q_u8(w1 + i)),
                                   s1, vreinterpretq_p8_u8(vld1q_u8(w1 + i + 16u)));
                neon_pmull_p8_acc2(a2_lo, a2_hi,
                                   s0, vreinterpretq_p8_u8(vld1q_u8(w2 + i)),
                                   s1, vreinterpretq_p8_u8(vld1q_u8(w2 + i + 16u)));
                neon_pmull_p8_acc2(a3_lo, a3_hi,
                                   s0, vreinterpretq_p8_u8(vld1q_u8(w3 + i)),
                                   s1, vreinterpretq_p8_u8(vld1q_u8(w3 + i + 16u)));
            }
            for (; i + 16u <= len; i += 16u) {
                const poly8x16_t s0 = vreinterpretq_p8_u8(vld1q_u8(syn_row + i));
                neon_pmull_p8_acc(a0_lo, a0_hi, s0, vreinterpretq_p8_u8(vld1q_u8(w0 + i)));
                neon_pmull_p8_acc(a1_lo, a1_hi, s0, vreinterpretq_p8_u8(vld1q_u8(w1 + i)));
                neon_pmull_p8_acc(a2_lo, a2_hi, s0, vreinterpretq_p8_u8(vld1q_u8(w2 + i)));
                neon_pmull_p8_acc(a3_lo, a3_hi, s0, vreinterpretq_p8_u8(vld1q_u8(w3 + i)));
            }
            uint8_t r0 = neon_h_xor_reduce_pmull_p8(a0_lo, a0_hi);
            uint8_t r1 = neon_h_xor_reduce_pmull_p8(a1_lo, a1_hi);
            uint8_t r2 = neon_h_xor_reduce_pmull_p8(a2_lo, a2_hi);
            uint8_t r3 = neon_h_xor_reduce_pmull_p8(a3_lo, a3_hi);
            for (; i < len; ++i) {
                const uint8_t s = syn_row[i];
                r0 = static_cast<uint8_t>(r0 ^ neon_s_gf8_mul(s, w0[i]));
                r1 = static_cast<uint8_t>(r1 ^ neon_s_gf8_mul(s, w1[i]));
                r2 = static_cast<uint8_t>(r2 ^ neon_s_gf8_mul(s, w2[i]));
                r3 = static_cast<uint8_t>(r3 ^ neon_s_gf8_mul(s, w3[i]));
            }
            acc_out[0] ^= r0;
            acc_out[1] ^= r1;
            acc_out[2] ^= r2;
            acc_out[3] ^= r3;
            return;
        }
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            uint8x16_t ac_lo = zero, ac_hi = zero;
            size_t i = 0u;
            for (; i + 32u <= len; i += 32u) {
                neon_pmull_p8_acc2(ac_lo, ac_hi,
                                   vreinterpretq_p8_u8(vld1q_u8(syn_row + i)),
                                   vreinterpretq_p8_u8(vld1q_u8(wc + i)),
                                   vreinterpretq_p8_u8(vld1q_u8(syn_row + i + 16u)),
                                   vreinterpretq_p8_u8(vld1q_u8(wc + i + 16u)));
            }
            for (; i + 16u <= len; i += 16u) {
                neon_pmull_p8_acc(ac_lo, ac_hi,
                                  vreinterpretq_p8_u8(vld1q_u8(syn_row + i)),
                                  vreinterpretq_p8_u8(vld1q_u8(wc + i)));
            }
            uint8_t rc = neon_h_xor_reduce_pmull_p8(ac_lo, ac_hi);
            for (; i < len; ++i) rc = static_cast<uint8_t>(rc ^ neon_s_gf8_mul(syn_row[i], wc[i]));
            acc_out[c] ^= rc;
        }
    }

    CHEETAH_NOINLINE static void project_dot_gf16(
        const uint8_t* __restrict syn_row,
        const uint8_t* const* __restrict weight_cols,
        uint32_t num_cols,
        size_t len,
        uint8_t alpha,
        bool planar_altmap,
        uint16_t* __restrict acc_out) noexcept {
        const uint8x16_t zero = vdupq_n_u8(0u);
        if (planar_altmap) {
            if (num_cols == 2u) {
                const uint8_t* __restrict w0 = weight_cols[0];
                const uint8_t* __restrict w1 = weight_cols[1];
                uint8x16_t c0_p0_lo = zero, c0_p0_hi = zero;
                uint8x16_t c0_p1_lo = zero, c0_p1_hi = zero;
                uint8x16_t c0_p2_lo = zero, c0_p2_hi = zero;
                uint8x16_t c1_p0_lo = zero, c1_p0_hi = zero;
                uint8x16_t c1_p1_lo = zero, c1_p1_hi = zero;
                uint8x16_t c1_p2_lo = zero, c1_p2_hi = zero;
                const size_t n_halves = (len >> 6u) << 1u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (size_t h = 0u; h < n_halves; ++h) {
                    const size_t off = ((h >> 1u) << 6u) | ((h & 1u) << 4u);
                    const uint8x16_t a0 = vld1q_u8(syn_row + off);
                    const uint8x16_t a1 = vld1q_u8(syn_row + off + 32u);
                    const poly8x16_t pa0 = vreinterpretq_p8_u8(a0);
                    const poly8x16_t pa1 = vreinterpretq_p8_u8(a1);
                    const poly8x16_t pas = vreinterpretq_p8_u8(veorq_u8(a0, a1));
                    {
                        const uint8x16_t b0 = vld1q_u8(w0 + off);
                        const uint8x16_t b1 = vld1q_u8(w0 + off + 32u);
                        neon_pmull_p8_acc(c0_p0_lo, c0_p0_hi, pa0, vreinterpretq_p8_u8(b0));
                        neon_pmull_p8_acc(c0_p1_lo, c0_p1_hi, pa1, vreinterpretq_p8_u8(b1));
                        neon_pmull_p8_acc(c0_p2_lo, c0_p2_hi, pas, vreinterpretq_p8_u8(veorq_u8(b0, b1)));
                    }
                    {
                        const uint8x16_t b0 = vld1q_u8(w1 + off);
                        const uint8x16_t b1 = vld1q_u8(w1 + off + 32u);
                        neon_pmull_p8_acc(c1_p0_lo, c1_p0_hi, pa0, vreinterpretq_p8_u8(b0));
                        neon_pmull_p8_acc(c1_p1_lo, c1_p1_hi, pa1, vreinterpretq_p8_u8(b1));
                        neon_pmull_p8_acc(c1_p2_lo, c1_p2_hi, pas, vreinterpretq_p8_u8(veorq_u8(b0, b1)));
                    }
                }
                acc_out[0] ^= neon_fold_gf16_epilogue(
                    neon_h_xor_reduce_pmull_p8(c0_p0_lo, c0_p0_hi),
                    neon_h_xor_reduce_pmull_p8(c0_p1_lo, c0_p1_hi),
                    neon_h_xor_reduce_pmull_p8(c0_p2_lo, c0_p2_hi), alpha);
                acc_out[1] ^= neon_fold_gf16_epilogue(
                    neon_h_xor_reduce_pmull_p8(c1_p0_lo, c1_p0_hi),
                    neon_h_xor_reduce_pmull_p8(c1_p1_lo, c1_p1_hi),
                    neon_h_xor_reduce_pmull_p8(c1_p2_lo, c1_p2_hi), alpha);
                return;
            }
            for (uint32_t c = 0u; c < num_cols; ++c) {
                const uint8_t* __restrict wc = weight_cols[c];
                uint8x16_t p0_lo = zero, p0_hi = zero;
                uint8x16_t p1_lo = zero, p1_hi = zero;
                uint8x16_t p2_lo = zero, p2_hi = zero;
                for (size_t i = 0u; i + 64u <= len; i += 64u) {
                    const uint8x16_t a0_0 = vld1q_u8(syn_row + i);
                    const uint8x16_t a0_1 = vld1q_u8(syn_row + i + 16u);
                    const uint8x16_t a1_0 = vld1q_u8(syn_row + i + 32u);
                    const uint8x16_t a1_1 = vld1q_u8(syn_row + i + 48u);
                    const uint8x16_t b0_0 = vld1q_u8(wc + i);
                    const uint8x16_t b0_1 = vld1q_u8(wc + i + 16u);
                    const uint8x16_t b1_0 = vld1q_u8(wc + i + 32u);
                    const uint8x16_t b1_1 = vld1q_u8(wc + i + 48u);
                    neon_pmull_p8_acc2(p0_lo, p0_hi,
                                       vreinterpretq_p8_u8(a0_0), vreinterpretq_p8_u8(b0_0),
                                       vreinterpretq_p8_u8(a0_1), vreinterpretq_p8_u8(b0_1));
                    neon_pmull_p8_acc2(p1_lo, p1_hi,
                                       vreinterpretq_p8_u8(a1_0), vreinterpretq_p8_u8(b1_0),
                                       vreinterpretq_p8_u8(a1_1), vreinterpretq_p8_u8(b1_1));
                    neon_pmull_p8_acc2(p2_lo, p2_hi,
                                       vreinterpretq_p8_u8(veorq_u8(a0_0, a1_0)),
                                       vreinterpretq_p8_u8(veorq_u8(b0_0, b1_0)),
                                       vreinterpretq_p8_u8(veorq_u8(a0_1, a1_1)),
                                       vreinterpretq_p8_u8(veorq_u8(b0_1, b1_1)));
                }
                acc_out[c] ^= neon_fold_gf16_epilogue(
                    neon_h_xor_reduce_pmull_p8(p0_lo, p0_hi),
                    neon_h_xor_reduce_pmull_p8(p1_lo, p1_hi),
                    neon_h_xor_reduce_pmull_p8(p2_lo, p2_hi), alpha);
            }
            return;
        }

        // Interleaved GF(2^16): hardware vld2q_u8 deinterleave (16 symbols / iter).
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            uint8x16_t p0_lo = zero, p0_hi = zero;
            uint8x16_t p1_lo = zero, p1_hi = zero;
            uint8x16_t p2_lo = zero, p2_hi = zero;
            size_t i = 0u;
            for (; i + 32u <= len; i += 32u) {
                const uint8x16x2_t va = vld2q_u8(syn_row + i);
                const uint8x16x2_t vb = vld2q_u8(wc + i);
                neon_pmull_p8_acc(p0_lo, p0_hi,
                                  vreinterpretq_p8_u8(va.val[0]), vreinterpretq_p8_u8(vb.val[0]));
                neon_pmull_p8_acc(p1_lo, p1_hi,
                                  vreinterpretq_p8_u8(va.val[1]), vreinterpretq_p8_u8(vb.val[1]));
                neon_pmull_p8_acc(p2_lo, p2_hi,
                                  vreinterpretq_p8_u8(veorq_u8(va.val[0], va.val[1])),
                                  vreinterpretq_p8_u8(veorq_u8(vb.val[0], vb.val[1])));
            }
            uint8_t r0 = neon_h_xor_reduce_pmull_p8(p0_lo, p0_hi);
            uint8_t r1 = neon_h_xor_reduce_pmull_p8(p1_lo, p1_hi);
            uint8_t r2 = neon_h_xor_reduce_pmull_p8(p2_lo, p2_hi);
            for (; i + 2u <= len; i += 2u) {
                const uint8_t a0 = syn_row[i], a1 = syn_row[i + 1u];
                const uint8_t b0 = wc[i], b1 = wc[i + 1u];
                r0 = static_cast<uint8_t>(r0 ^ neon_s_gf8_mul(a0, b0));
                r1 = static_cast<uint8_t>(r1 ^ neon_s_gf8_mul(a1, b1));
                r2 = static_cast<uint8_t>(r2 ^ neon_s_gf8_mul(static_cast<uint8_t>(a0 ^ a1),
                                                              static_cast<uint8_t>(b0 ^ b1)));
            }
            acc_out[c] ^= neon_fold_gf16_epilogue(r0, r1, r2, alpha);
        }
    }

    CHEETAH_NOINLINE static void project_dot_gf32(
        const uint8_t* __restrict syn_row,
        const uint8_t* const* __restrict weight_cols,
        uint32_t num_cols,
        size_t len,
        uint8_t alpha,
        uint16_t beta,
        uint32_t* __restrict acc_out) noexcept {
        const size_t full_len = len & ~size_t{127u};
        const uint8x16_t zero = vdupq_n_u8(0u);
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            const size_t n_halves = (full_len >> 7u) << 1u;

            // Phase 1: q_lo & q_hi (6 PMULL.P8 pairs = 12 V-regs <= 32 V-regs, 0 spills under GCC/Clang).
            uint16_t q_lo = 0u;
            uint16_t q_hi = 0u;
            {
                uint8x16_t q00_lo = zero, q00_hi = zero;
                uint8x16_t q01_lo = zero, q01_hi = zero;
                uint8x16_t q02_lo = zero, q02_hi = zero;
                uint8x16_t q10_lo = zero, q10_hi = zero;
                uint8x16_t q11_lo = zero, q11_hi = zero;
                uint8x16_t q12_lo = zero, q12_hi = zero;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (size_t h = 0u; h < n_halves; ++h) {
                    const size_t off = ((h >> 1u) << 7u) | ((h & 1u) << 4u);
                    const uint8x16_t a0 = vld1q_u8(syn_row + off);
                    const uint8x16_t a1 = vld1q_u8(syn_row + off + 32u);
                    const uint8x16_t b0 = vld1q_u8(wc + off);
                    const uint8x16_t b1 = vld1q_u8(wc + off + 32u);
                    neon_pmull_p8_acc(q00_lo, q00_hi, vreinterpretq_p8_u8(a0), vreinterpretq_p8_u8(b0));
                    neon_pmull_p8_acc(q01_lo, q01_hi, vreinterpretq_p8_u8(a1), vreinterpretq_p8_u8(b1));
                    neon_pmull_p8_acc(q02_lo, q02_hi,
                                      vreinterpretq_p8_u8(veorq_u8(a0, a1)),
                                      vreinterpretq_p8_u8(veorq_u8(b0, b1)));

                    const uint8x16_t a2 = vld1q_u8(syn_row + off + 64u);
                    const uint8x16_t a3 = vld1q_u8(syn_row + off + 96u);
                    const uint8x16_t b2 = vld1q_u8(wc + off + 64u);
                    const uint8x16_t b3 = vld1q_u8(wc + off + 96u);
                    neon_pmull_p8_acc(q10_lo, q10_hi, vreinterpretq_p8_u8(a2), vreinterpretq_p8_u8(b2));
                    neon_pmull_p8_acc(q11_lo, q11_hi, vreinterpretq_p8_u8(a3), vreinterpretq_p8_u8(b3));
                    neon_pmull_p8_acc(q12_lo, q12_hi,
                                      vreinterpretq_p8_u8(veorq_u8(a2, a3)),
                                      vreinterpretq_p8_u8(veorq_u8(b2, b3)));
                }
                if (full_len + 64u <= len) {
                    const uint8_t* sp = syn_row + full_len;
                    const uint8_t* wp = wc + full_len;
                    const uint8x16_t a0 = vld1q_u8(sp);
                    const uint8x16_t a1 = vld1q_u8(sp + 16u);
                    const uint8x16_t a2 = vld1q_u8(sp + 32u);
                    const uint8x16_t a3 = vld1q_u8(sp + 48u);
                    const uint8x16_t b0 = vld1q_u8(wp);
                    const uint8x16_t b1 = vld1q_u8(wp + 16u);
                    const uint8x16_t b2 = vld1q_u8(wp + 32u);
                    const uint8x16_t b3 = vld1q_u8(wp + 48u);
                    neon_pmull_p8_acc(q00_lo, q00_hi, vreinterpretq_p8_u8(a0), vreinterpretq_p8_u8(b0));
                    neon_pmull_p8_acc(q01_lo, q01_hi, vreinterpretq_p8_u8(a1), vreinterpretq_p8_u8(b1));
                    neon_pmull_p8_acc(q02_lo, q02_hi,
                                      vreinterpretq_p8_u8(veorq_u8(a0, a1)),
                                      vreinterpretq_p8_u8(veorq_u8(b0, b1)));
                    neon_pmull_p8_acc(q10_lo, q10_hi, vreinterpretq_p8_u8(a2), vreinterpretq_p8_u8(b2));
                    neon_pmull_p8_acc(q11_lo, q11_hi, vreinterpretq_p8_u8(a3), vreinterpretq_p8_u8(b3));
                    neon_pmull_p8_acc(q12_lo, q12_hi,
                                      vreinterpretq_p8_u8(veorq_u8(a2, a3)),
                                      vreinterpretq_p8_u8(veorq_u8(b2, b3)));
                }
                q_lo = neon_fold_gf16_epilogue(
                    neon_h_xor_reduce_pmull_p8(q00_lo, q00_hi),
                    neon_h_xor_reduce_pmull_p8(q01_lo, q01_hi),
                    neon_h_xor_reduce_pmull_p8(q02_lo, q02_hi), alpha);
                q_hi = neon_fold_gf16_epilogue(
                    neon_h_xor_reduce_pmull_p8(q10_lo, q10_hi),
                    neon_h_xor_reduce_pmull_p8(q11_lo, q11_hi),
                    neon_h_xor_reduce_pmull_p8(q12_lo, q12_hi), alpha);
            }

            // Phase 2: Karatsuba cross-sum q_sm (3 PMULL.P8 pairs = 6 V-regs <= 32 V-regs, 0 spills).
            uint16_t q_sm = 0u;
            {
                uint8x16_t q20_lo = zero, q20_hi = zero;
                uint8x16_t q21_lo = zero, q21_hi = zero;
                uint8x16_t q22_lo = zero, q22_hi = zero;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (size_t h = 0u; h < n_halves; ++h) {
                    const size_t off = ((h >> 1u) << 7u) | ((h & 1u) << 4u);
                    const uint8x16_t s0 = veorq_u8(vld1q_u8(syn_row + off), vld1q_u8(syn_row + off + 64u));
                    const uint8x16_t s1 = veorq_u8(vld1q_u8(syn_row + off + 32u), vld1q_u8(syn_row + off + 96u));
                    const uint8x16_t t0 = veorq_u8(vld1q_u8(wc + off), vld1q_u8(wc + off + 64u));
                    const uint8x16_t t1 = veorq_u8(vld1q_u8(wc + off + 32u), vld1q_u8(wc + off + 96u));
                    neon_pmull_p8_acc(q20_lo, q20_hi, vreinterpretq_p8_u8(s0), vreinterpretq_p8_u8(t0));
                    neon_pmull_p8_acc(q21_lo, q21_hi, vreinterpretq_p8_u8(s1), vreinterpretq_p8_u8(t1));
                    neon_pmull_p8_acc(q22_lo, q22_hi,
                                      vreinterpretq_p8_u8(veorq_u8(s0, s1)),
                                      vreinterpretq_p8_u8(veorq_u8(t0, t1)));
                }
                if (full_len + 64u <= len) {
                    const uint8_t* sp = syn_row + full_len;
                    const uint8_t* wp = wc + full_len;
                    const uint8x16_t s0 = veorq_u8(vld1q_u8(sp), vld1q_u8(sp + 32u));
                    const uint8x16_t s1 = veorq_u8(vld1q_u8(sp + 16u), vld1q_u8(sp + 48u));
                    const uint8x16_t t0 = veorq_u8(vld1q_u8(wp), vld1q_u8(wp + 32u));
                    const uint8x16_t t1 = veorq_u8(vld1q_u8(wp + 16u), vld1q_u8(wp + 48u));
                    neon_pmull_p8_acc(q20_lo, q20_hi, vreinterpretq_p8_u8(s0), vreinterpretq_p8_u8(t0));
                    neon_pmull_p8_acc(q21_lo, q21_hi, vreinterpretq_p8_u8(s1), vreinterpretq_p8_u8(t1));
                    neon_pmull_p8_acc(q22_lo, q22_hi,
                                      vreinterpretq_p8_u8(veorq_u8(s0, s1)),
                                      vreinterpretq_p8_u8(veorq_u8(t0, t1)));
                }
                q_sm = neon_fold_gf16_epilogue(
                    neon_h_xor_reduce_pmull_p8(q20_lo, q20_hi),
                    neon_h_xor_reduce_pmull_p8(q21_lo, q21_hi),
                    neon_h_xor_reduce_pmull_p8(q22_lo, q22_hi), alpha);
            }
            const uint32_t res = static_cast<uint32_t>(
                                     static_cast<uint16_t>(q_lo ^ neon_s_gf16_mul(beta, q_hi, alpha))) |
                                 (static_cast<uint32_t>(static_cast<uint16_t>(q_lo ^ q_sm)) << 16u);
            acc_out[c] ^= res;
        }
    }

    // ========================================================================
    // AArch64 Deferred-Reduction PMULL.P8 Barycentric Accumulator for PhiLCH32
    // ========================================================================

    // Delayed Karatsuba for KOut == 1 (XFER-07): accumulates P = sum(A0*m0),
    // Q = sum(C0-only), R = sum(C1-only) separately across all sources and folds
    // C0 = P ^ Q, C1 = P ^ R ONCE after the source loop (eliminates 8 veorq_u8 +
    // 4 p0 temp clears per General32/DiagonalV source; 16 acc + temps <= 26/32 V-regs).
    CHEETAH_NOINLINE static void bary_accum_gf32_16_block_dk1(
        uint8_t* __restrict dst,
        const uint8_t* const* __restrict srcs,
        const cheetah_core::Tower32Twiddle* __restrict tw_row,
        uint32_t count,
        size_t pos,
        size_t plane_step,
        bool first_batch) noexcept {
        using cheetah_core::Twiddle32Kind;
        const uint8x16_t zero = vdupq_n_u8(0u);
        uint8x16_t p0_lo = zero, p0_hi = zero, p1_lo = zero, p1_hi = zero;
        uint8x16_t q0_lo = zero, q0_hi = zero, q1_lo = zero, q1_hi = zero;
        uint8x16_t r0_lo = zero, r0_hi = zero, r1_lo = zero, r1_hi = zero;
        uint8x16_t one0 = zero, one1 = zero, one2 = zero, one3 = zero;

        for (uint32_t j = 0u; j < count; ++j) {
            const cheetah_core::Tower32Twiddle& tw = tw_row[j];
            if (tw.kind == Twiddle32Kind::Zero) continue;
            const uint8_t* sp = srcs[j] + pos;
            const uint8x16_t a0 = vld1q_u8(sp);
            const uint8x16_t a1 = vld1q_u8(sp + plane_step);
            const uint8x16_t a2 = vld1q_u8(sp + 2u * plane_step);
            const uint8x16_t a3 = vld1q_u8(sp + 3u * plane_step);
            if (tw.kind == Twiddle32Kind::One) {
                one0 = veorq_u8(one0, a0);
                one1 = veorq_u8(one1, a1);
                one2 = veorq_u8(one2, a2);
                one3 = veorq_u8(one3, a3);
                continue;
            }
            const poly8x16_t pa0 = vreinterpretq_p8_u8(a0);
            const poly8x16_t pa1 = vreinterpretq_p8_u8(a1);
            const poly8x16_t pa2 = vreinterpretq_p8_u8(a2);
            const poly8x16_t pa3 = vreinterpretq_p8_u8(a3);
            if (tw.kind == Twiddle32Kind::GF256) {
                const poly8x16_t vk = neon_dup_p8(tw.m0.k0);
                neon_pmull_p8_acc(q0_lo, q0_hi, pa0, vk);
                neon_pmull_p8_acc(q1_lo, q1_hi, pa1, vk);
                neon_pmull_p8_acc(r0_lo, r0_hi, pa2, vk);
                neon_pmull_p8_acc(r1_lo, r1_hi, pa3, vk);
                continue;
            }
            const poly8x16_t pa01 = vreinterpretq_p8_u8(veorq_u8(a0, a1));
            const poly8x16_t pa23 = vreinterpretq_p8_u8(veorq_u8(a2, a3));
            if (tw.kind == Twiddle32Kind::GF65536) {
                neon_pmull_tower16_acc(q0_lo, q0_hi, q1_lo, q1_hi, pa0, pa1, pa01, tw.m0);
                neon_pmull_tower16_acc(r0_lo, r0_hi, r1_lo, r1_hi, pa2, pa3, pa23, tw.m0);
                continue;
            }
            if (tw.kind == Twiddle32Kind::ImaginaryV) {
                const uint8x16_t s0 = veorq_u8(a0, a2);
                const uint8x16_t s1 = veorq_u8(a1, a3);
                neon_pmull_tower16_acc(q0_lo, q0_hi, q1_lo, q1_hi, pa2, pa3, pa23, tw.m1);
                neon_pmull_tower16_acc(r0_lo, r0_hi, r1_lo, r1_hi,
                                       vreinterpretq_p8_u8(s0), vreinterpretq_p8_u8(s1),
                                       vreinterpretq_p8_u8(veorq_u8(s0, s1)), tw.m2);
                continue;
            }
            // DiagonalV or General32: P += A0*m0, Q += A1*m1, R += (A0^A1)*m2 (General32).
            neon_pmull_tower16_acc(p0_lo, p0_hi, p1_lo, p1_hi, pa0, pa1, pa01, tw.m0);
            neon_pmull_tower16_acc(q0_lo, q0_hi, q1_lo, q1_hi, pa2, pa3, pa23, tw.m1);
            if (tw.kind == Twiddle32Kind::General32) {
                const uint8x16_t s0 = veorq_u8(a0, a2);
                const uint8x16_t s1 = veorq_u8(a1, a3);
                neon_pmull_tower16_acc(r0_lo, r0_hi, r1_lo, r1_hi,
                                       vreinterpretq_p8_u8(s0), vreinterpretq_p8_u8(s1),
                                       vreinterpretq_p8_u8(veorq_u8(s0, s1)), tw.m2);
            }
        }

        const uint8x16_t red_lo_tbl = vld1q_u8(kSplitNibbleTbl.lo[0x1Du]);
        const uint8x16_t red_hi_tbl = vld1q_u8(kSplitNibbleTbl.hi[0x1Du]);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        uint8_t* dp = dst + pos;
        uint8x16_t o0 = veorq_u8(one0, neon_reduce_pmull_p8(
            veorq_u8(p0_lo, q0_lo), veorq_u8(p0_hi, q0_hi), red_lo_tbl, red_hi_tbl, mask_0f));
        uint8x16_t o1 = veorq_u8(one1, neon_reduce_pmull_p8(
            veorq_u8(p1_lo, q1_lo), veorq_u8(p1_hi, q1_hi), red_lo_tbl, red_hi_tbl, mask_0f));
        uint8x16_t o2 = veorq_u8(one2, neon_reduce_pmull_p8(
            veorq_u8(p0_lo, r0_lo), veorq_u8(p0_hi, r0_hi), red_lo_tbl, red_hi_tbl, mask_0f));
        uint8x16_t o3 = veorq_u8(one3, neon_reduce_pmull_p8(
            veorq_u8(p1_lo, r1_lo), veorq_u8(p1_hi, r1_hi), red_lo_tbl, red_hi_tbl, mask_0f));
        if (!first_batch) {
            o0 = veorq_u8(o0, vld1q_u8(dp));
            o1 = veorq_u8(o1, vld1q_u8(dp + plane_step));
            o2 = veorq_u8(o2, vld1q_u8(dp + 2u * plane_step));
            o3 = veorq_u8(o3, vld1q_u8(dp + 3u * plane_step));
        }
        vst1q_u8(dp, o0);
        vst1q_u8(dp + plane_step, o1);
        vst1q_u8(dp + 2u * plane_step, o2);
        vst1q_u8(dp + 3u * plane_step, o3);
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
        if (count == 0u) {
            if (first_batch && len > 0u) {
                for (uint32_t d = 0u; d < k_out; ++d) std::memset(dsts[d] + off, 0, len);
            }
            return;
        }
        const size_t full128 = len & ~size_t{127u};
        // Dispatch every output row via zero-spill Delayed-Karatsuba dk1 (<= 26/32 V-regs, 0 spills at -O2/-O3).
        for (uint32_t d0 = 0u; d0 < k_out; ++d0) {
            uint8_t* d_row = dsts[d0];
            const cheetah_core::Tower32Twiddle* t_row = tws[d0];
            for (size_t pos = 0u; pos < full128; pos += 128u) {
                bary_accum_gf32_16_block_dk1(d_row, srcs, t_row, count, off + pos, 32u, first_batch);
                bary_accum_gf32_16_block_dk1(d_row, srcs, t_row, count, off + pos + 16u, 32u, first_batch);
            }
            if ((len & size_t{64u}) != 0u) {
                bary_accum_gf32_16_block_dk1(d_row, srcs, t_row, count, off + full128, 16u, first_batch);
            }
        }
    }

    // ========================================================================
    // AArch64 Multi-Row PMULL.P8 GF(2^16) Direct Panel (XFER-07 + XFER-02)
    // ========================================================================

    static CHEETAH_FORCE_INLINE void neon_pmull_tower16_acc_branchless(
        uint8x16_t& c0_lo, uint8x16_t& c0_hi,
        uint8x16_t& c1_lo, uint8x16_t& c1_hi,
        poly8x16_t pa0, poly8x16_t pa1, poly8x16_t pas,
        poly8x16_t vk0, poly8x16_t vk1, poly8x16_t vk2) noexcept {
        const uint8x16_t p0_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa0), vget_low_p8(vk0)));
        const uint8x16_t p0_hi = vreinterpretq_u8_p16(vmull_high_p8(pa0, vk0));
        const uint8x16_t p1_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa1), vget_low_p8(vk1)));
        const uint8x16_t p1_hi = vreinterpretq_u8_p16(vmull_high_p8(pa1, vk1));
        const uint8x16_t p2_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pas), vget_low_p8(vk2)));
        const uint8x16_t p2_hi = vreinterpretq_u8_p16(vmull_high_p8(pas, vk2));
        c0_lo = neon_xor3(c0_lo, p0_lo, p1_lo);
        c0_hi = neon_xor3(c0_hi, p0_hi, p1_hi);
        c1_lo = neon_xor3(c1_lo, p0_lo, p2_lo);
        c1_hi = neon_xor3(c1_hi, p0_hi, p2_hi);
    }

    // ========================================================================
    // ARM64 NEON VTBL-3Ac Nibble-Linearity GF(2^16) Matmul (0 PMULL bottleneck!)
    // ========================================================================
    // Exploits F_2-linearity of nibble extraction:
    //   lo_nib(v0 ^ v1) == lo_nib(v0) ^ lo_nib(v1),  hi_nib(v0 ^ v1) == hi_nib(v0) ^ hi_nib(v1)
    // eliminating VAND/VSHR on the 3rd Karatsuba plane and running across all 4 ASIMD VQTBL1Q
    // pipes (fusing EOR3 automatically on ARMv8.2-SHA3 / SVE2, pure ARMv8.0-A on baseline NEON).
    // Staged nibble overwrite caps live Q-registers at <= 25/32 for NR=2 x 64B (0 spills).
    template <uint32_t NR>
    CHEETAH_NOINLINE static void gf16_matmul_tile_vtbl_3acc(
        uint8_t* dp0, uint8_t* dp1,
        const uint8_t* const* sp,
        uint32_t jb,
        const cheetah_core::TowerTwiddle* mt0, const cheetah_core::TowerTwiddle* mt1,
        size_t tlen,
        bool load_dst,
        bool load_interleaved,
        bool store_interleaved) noexcept {
        static_assert(NR == 1u || NR == 2u, "gf16_matmul_tile_vtbl_3acc expects NR in {1, 2}");
        if (jb == 0u || tlen < 64u) return;

        if (load_dst && load_interleaved) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (size_t off = 0u; off + 64u <= tlen; off += 64u) {
                const uint8x16x2_t a0 = vld2q_u8(dp0 + off);
                const uint8x16x2_t b0 = vld2q_u8(dp0 + off + 32u);
                vst1q_u8(dp0 + off,       a0.val[0]);
                vst1q_u8(dp0 + off + 16u, b0.val[0]);
                vst1q_u8(dp0 + off + 32u, a0.val[1]);
                vst1q_u8(dp0 + off + 48u, b0.val[1]);
                if constexpr (NR == 2u) {
                    const uint8x16x2_t a1 = vld2q_u8(dp1 + off);
                    const uint8x16x2_t b1 = vld2q_u8(dp1 + off + 32u);
                    vst1q_u8(dp1 + off,       a1.val[0]);
                    vst1q_u8(dp1 + off + 16u, b1.val[0]);
                    vst1q_u8(dp1 + off + 32u, a1.val[1]);
                    vst1q_u8(dp1 + off + 48u, b1.val[1]);
                }
            }
        }

        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

        // j-outer / off-inner L1D-resident schedule: hoist all 6 (NR=1) or 12 (NR=2) split-nibble
        // LUT vectors into Q-registers ONCE per source j across the entire tlen (<= 1..2 KiB) strip,
        // keeping dst strictly planar across all intermediate (cb, j) steps (0 inner branches, 0 spills).
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t j = 0u; j < jb; ++j) {
            const uint8_t* sj_base = sp[j];
            const bool rd_dst = load_dst || (j != 0u);

            auto commit_lane = [&](uint8_t* out_p, size_t lane, uint8x16_t o0, uint8x16_t o1) noexcept {
                if (rd_dst) {
                    o0 = veorq_u8(o0, vld1q_u8(out_p + lane));
                    o1 = veorq_u8(o1, vld1q_u8(out_p + 32u + lane));
                }
                vst1q_u8(out_p + lane, o0);
                vst1q_u8(out_p + 32u + lane, o1);
            };

            const NeonTbl t0_0 = neon_load_lut(mt0[j].k0);
            const NeonTbl t1_0 = neon_load_lut(mt0[j].k1);
            const NeonTbl t2_0 = neon_load_lut(mt0[j].k2);

            if constexpr (NR == 1u) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (size_t off = 0u; off + 64u <= tlen; off += 64u) {
                    const uint8_t* sj = sj_base + off;
                    uint8_t* out0 = dp0 + off;
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 2
#endif
                    for (size_t lane = 0u; lane < 32u; lane += 16u) {
                        const uint8x16_t v0 = vld1q_u8(sj + lane);
                        const uint8x16_t v1 = vld1q_u8(sj + 32u + lane);
                        const uint8x16_t lo0 = vandq_u8(v0, mask_0f);
                        const uint8x16_t hi0 = vshrq_n_u8(v0, 4);
                        const uint8x16_t lo1 = vandq_u8(v1, mask_0f);
                        const uint8x16_t hi1 = vshrq_n_u8(v1, 4);
                        const uint8x16_t loS = veorq_u8(lo0, lo1);
                        const uint8x16_t hiS = veorq_u8(hi0, hi1);
                        const uint8x16_t p0  = neon_gf_mul_nibbles(lo0, hi0, t0_0);
                        const uint8x16_t o0  = neon_gf_mul_xor_nibbles(p0, lo1, hi1, t1_0);
                        const uint8x16_t o1  = neon_gf_mul_xor_nibbles(p0, loS, hiS, t2_0);
                        commit_lane(out0, lane, o0, o1);
                    }
                }
            } else {
                const NeonTbl t0_1 = neon_load_lut(mt1[j].k0);
                const NeonTbl t1_1 = neon_load_lut(mt1[j].k1);
                const NeonTbl t2_1 = neon_load_lut(mt1[j].k2);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (size_t off = 0u; off + 64u <= tlen; off += 64u) {
                    const uint8_t* sj = sj_base + off;
                    uint8_t* out0 = dp0 + off;
                    uint8_t* out1 = dp1 + off;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                    for (size_t lane = 0u; lane < 32u; lane += 16u) {
                        const uint8x16_t v0 = vld1q_u8(sj + lane);
                        const uint8x16_t v1 = vld1q_u8(sj + 32u + lane);
                        const uint8x16_t lo0 = vandq_u8(v0, mask_0f);
                        const uint8x16_t hi0 = vshrq_n_u8(v0, 4);
                        const uint8x16_t lo1 = vandq_u8(v1, mask_0f);
                        const uint8x16_t hi1 = vshrq_n_u8(v1, 4);
                        const uint8x16_t loS = veorq_u8(lo0, lo1);
                        const uint8x16_t hiS = veorq_u8(hi0, hi1);

                        const uint8x16_t p0_0 = neon_gf_mul_nibbles(lo0, hi0, t0_0);
                        const uint8x16_t o0_0 = neon_gf_mul_xor_nibbles(p0_0, lo1, hi1, t1_0);
                        const uint8x16_t o1_0 = neon_gf_mul_xor_nibbles(p0_0, loS, hiS, t2_0);
                        commit_lane(out0, lane, o0_0, o1_0);

                        const uint8x16_t p0_1 = neon_gf_mul_nibbles(lo0, hi0, t0_1);
                        const uint8x16_t o0_1 = neon_gf_mul_xor_nibbles(p0_1, lo1, hi1, t1_1);
                        const uint8x16_t o1_1 = neon_gf_mul_xor_nibbles(p0_1, loS, hiS, t2_1);
                        commit_lane(out1, lane, o0_1, o1_1);
                    }
                }
            }
        }

        if (store_interleaved) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (size_t off = 0u; off + 64u <= tlen; off += 64u) {
                uint8x16x2_t a0, b0;
                a0.val[0] = vld1q_u8(dp0 + off);
                a0.val[1] = vld1q_u8(dp0 + off + 32u);
                b0.val[0] = vld1q_u8(dp0 + off + 16u);
                b0.val[1] = vld1q_u8(dp0 + off + 48u);
                vst2q_u8(dp0 + off,       a0);
                vst2q_u8(dp0 + off + 32u, b0);
                if constexpr (NR == 2u) {
                    uint8x16x2_t a1, b1;
                    a1.val[0] = vld1q_u8(dp1 + off);
                    a1.val[1] = vld1q_u8(dp1 + off + 32u);
                    b1.val[0] = vld1q_u8(dp1 + off + 16u);
                    b1.val[1] = vld1q_u8(dp1 + off + 48u);
                    vst2q_u8(dp1 + off,       a1);
                    vst2q_u8(dp1 + off + 32u, b1);
                }
            }
        }
    }

    CHEETAH_NOINLINE static void gf16_matmul_tail_lt64_scalar(
        uint8_t* const* __restrict dsts,
        uint32_t num_dst,
        size_t dst_off,
        const uint8_t* const* __restrict srcs,
        uint32_t num_src,
        size_t src_off,
        const cheetah_core::TowerTwiddle* __restrict row_major_tw,
        size_t tail_bytes,
        bool src_planar,
        bool dst_planar,
        bool xor_acc) noexcept {
        const size_t h = tail_bytes >> 1u;
        if (h == 0u) return;
        for (uint32_t r = 0u; r < num_dst; ++r) {
            const auto* mrow = row_major_tw + static_cast<size_t>(r) * num_src;
            uint8_t* dp = dsts[r] + dst_off;
            for (size_t s = 0u; s < h; ++s) {
                uint8_t a0 = 0u, a1 = 0u, a2 = 0u;
                for (uint32_t j = 0u; j < num_src; ++j) {
                    const uint8_t* sp = srcs[j] + src_off;
                    const uint8_t x0 = src_planar ? sp[s] : sp[2u * s];
                    const uint8_t x1 = src_planar ? sp[h + s] : sp[2u * s + 1u];
                    a0 ^= neon_s_gf8_mul(mrow[j].k0, x0);
                    a1 ^= neon_s_gf8_mul(mrow[j].k1, x1);
                    a2 ^= neon_s_gf8_mul(mrow[j].k2, static_cast<uint8_t>(x0 ^ x1));
                }
                const uint8_t y0 = static_cast<uint8_t>(a0 ^ a1);
                const uint8_t y1 = static_cast<uint8_t>(a0 ^ a2);
                if (dst_planar) {
                    if (xor_acc) {
                        dp[s] ^= y0;
                        dp[h + s] ^= y1;
                    } else {
                        dp[s] = y0;
                        dp[h + s] = y1;
                    }
                } else {
                    if (xor_acc) {
                        dp[2u * s] ^= y0;
                        dp[2u * s + 1u] ^= y1;
                    } else {
                        dp[2u * s] = y0;
                        dp[2u * s + 1u] = y1;
                    }
                }
            }
        }
    }

    CHEETAH_NOINLINE static void gf16_matmul_planar_src(
        uint8_t* const* __restrict dsts,
        uint32_t num_dst,
        size_t dst_offset,
        const uint8_t* const* __restrict srcs,
        uint32_t num_src,
        size_t src_offset,
        const cheetah_core::TowerTwiddle* __restrict row_major_tw,
        size_t bulk_len,
        bool dst_planar,
        bool xor_acc) noexcept {
        constexpr uint32_t kPlanarBatch = 32u;
        constexpr size_t kPlanarTile = 2048u;
        const uint8_t* s_ptrs[kPlanarBatch];
        for (size_t pos = 0u; pos < bulk_len; pos += kPlanarTile) {
            const size_t tlen = ((bulk_len - pos) < kPlanarTile) ? (bulk_len - pos) : kPlanarTile;
            for (uint32_t cb = 0u; cb < num_src;) {
                const uint32_t jb = ((num_src - cb) < kPlanarBatch) ? (num_src - cb) : kPlanarBatch;
                const bool load_dst = xor_acc || (cb != 0u);
                const bool load_interleaved = (cb == 0u) && xor_acc && !dst_planar;
                const bool store_interleaved = ((cb + jb) >= num_src) && !dst_planar;
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
                for (uint32_t j = 0u; j < jb; ++j) {
                    s_ptrs[j] = srcs[cb + j] + src_offset + pos;
                }
                uint32_t r0 = 0u;
                for (; num_dst - r0 >= 2u; r0 += 2u) {
                    uint8_t* dp0 = dsts[r0] + dst_offset + pos;
                    uint8_t* dp1 = dsts[r0 + 1u] + dst_offset + pos;
                    const auto* mt = row_major_tw + static_cast<size_t>(r0) * num_src + cb;
                    gf16_matmul_tile_vtbl_3acc<2u>(dp0, dp1, s_ptrs, jb, mt, mt + num_src, tlen,
                                                   load_dst, load_interleaved, store_interleaved);
                }
                if (r0 < num_dst) {
                    uint8_t* dp0 = dsts[r0] + dst_offset + pos;
                    const auto* mt = row_major_tw + static_cast<size_t>(r0) * num_src + cb;
                    gf16_matmul_tile_vtbl_3acc<1u>(dp0, nullptr, s_ptrs, jb, mt, nullptr, tlen,
                                                   load_dst, load_interleaved, store_interleaved);
                }
                cb += jb;
            }
        }
    }

    CHEETAH_NOINLINE static void gf16_matmul_interleaved_src(
        uint8_t* const* __restrict dsts,
        uint32_t num_dst,
        size_t dst_offset,
        const uint8_t* const* __restrict srcs,
        uint32_t num_src,
        size_t src_offset,
        const cheetah_core::TowerTwiddle* __restrict row_major_tw,
        size_t bulk_len,
        bool dst_planar,
        bool xor_acc) noexcept {
        constexpr uint32_t kSrcBatch = 8u;
        constexpr size_t kTileBytes = 512u;
        alignas(16) uint8_t src_pack[kSrcBatch][kTileBytes];
        const uint8_t* s_ptrs[kSrcBatch];
        for (size_t pos = 0u; pos < bulk_len; pos += kTileBytes) {
            const size_t tlen = ((bulk_len - pos) < kTileBytes) ? (bulk_len - pos) : kTileBytes;
            for (uint32_t cb = 0u; cb < num_src;) {
                const uint32_t jb = ((num_src - cb) < kSrcBatch) ? (num_src - cb) : kSrcBatch;
                const bool load_dst = xor_acc || (cb != 0u);
                const bool load_interleaved = (cb == 0u) && xor_acc && !dst_planar;
                const bool store_interleaved = ((cb + jb) >= num_src) && !dst_planar;
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
                for (uint32_t j = 0u; j < jb; ++j) {
                    deinterleave_64B(src_pack[j], srcs[cb + j] + src_offset + pos, tlen);
                    s_ptrs[j] = src_pack[j];
                }
                uint32_t r0 = 0u;
                for (; num_dst - r0 >= 2u; r0 += 2u) {
                    uint8_t* dp0 = dsts[r0] + dst_offset + pos;
                    uint8_t* dp1 = dsts[r0 + 1u] + dst_offset + pos;
                    const auto* mt = row_major_tw + static_cast<size_t>(r0) * num_src + cb;
                    gf16_matmul_tile_vtbl_3acc<2u>(dp0, dp1, s_ptrs, jb, mt, mt + num_src, tlen,
                                                   load_dst, load_interleaved, store_interleaved);
                }
                if (r0 < num_dst) {
                    uint8_t* dp0 = dsts[r0] + dst_offset + pos;
                    const auto* mt = row_major_tw + static_cast<size_t>(r0) * num_src + cb;
                    gf16_matmul_tile_vtbl_3acc<1u>(dp0, nullptr, s_ptrs, jb, mt, nullptr, tlen,
                                                   load_dst, load_interleaved, store_interleaved);
                }
                cb += jb;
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
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
                for (uint32_t r = 0u; r < num_dst; ++r) std::memset(dsts[r] + dst_offset, 0, len);
            }
            return;
        }
        const size_t bulk_len = len & ~size_t{63u};
        const size_t tail_len = len & size_t{63u};
        if (bulk_len > 0u) {
            if (src_planar) {
                gf16_matmul_planar_src(dsts, num_dst, dst_offset, srcs, num_src, src_offset,
                                       row_major_tw, bulk_len, dst_planar, xor_acc);
            } else {
                gf16_matmul_interleaved_src(dsts, num_dst, dst_offset, srcs, num_src, src_offset,
                                            row_major_tw, bulk_len, dst_planar, xor_acc);
            }
        }
        if (tail_len >= 2u) {
            gf16_matmul_tail_lt64_scalar(dsts, num_dst, dst_offset + bulk_len,
                                         srcs, num_src, src_offset + bulk_len,
                                         row_major_tw, tail_len, src_planar, dst_planar, xor_acc);
        }
    }

    CHEETAH_NOINLINE static uint32_t sec_scale_tw_xor_cmp_gf16(
        const uint8_t* __restrict src,
        const uint8_t* __restrict cmp,
        size_t len,
        const cheetah_core::TowerTwiddle& tw,
        bool planar_altmap) noexcept {
        const uint8x16_t zero = vdupq_n_u8(0u);
        const uint8x16_t red_lo_tbl = vld1q_u8(kNibblePairTbl.entry[0x1Du].lo);
        const uint8x16_t red_hi_tbl = vld1q_u8(kNibblePairTbl.entry[0x1Du].hi);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        const poly8x16_t vk0 = neon_ld1r_p8(&tw.k0);
        const poly8x16_t vk1 = neon_ld1r_p8(&tw.k1);
        const poly8x16_t vk2 = neon_ld1r_p8(&tw.k2);

#if defined(__clang__)
#pragma clang loop unroll(disable) vectorize(disable) interleave(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
#if defined(__clang__)
#pragma clang loop unroll(disable) vectorize(disable) interleave(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                uint8x16_t v0, v1, c0, c1;
                if (planar_altmap) {
                    v0 = vld1q_u8(src + i + lane);
                    v1 = vld1q_u8(src + i + 32u + lane);
                    c0 = vld1q_u8(cmp + i + lane);
                    c1 = vld1q_u8(cmp + i + 32u + lane);
                } else {
                    const uint8x16x2_t sv = vld2q_u8(src + i + 2u * lane);
                    const uint8x16x2_t cv = vld2q_u8(cmp + i + 2u * lane);
                    v0 = sv.val[0];
                    v1 = sv.val[1];
                    c0 = cv.val[0];
                    c1 = cv.val[1];
                }
                uint8x16_t r0_lo = zero, r0_hi = zero, r1_lo = zero, r1_hi = zero;
                neon_pmull_tower16_acc_branchless(
                    r0_lo, r0_hi, r1_lo, r1_hi,
                    vreinterpretq_p8_u8(v0), vreinterpretq_p8_u8(v1),
                    vreinterpretq_p8_u8(veorq_u8(v0, v1)), vk0, vk1, vk2);
                const uint8x16_t o0 = neon_reduce_pmull_p8(r0_lo, r0_hi, red_lo_tbl, red_hi_tbl, mask_0f);
                const uint8x16_t o1 = neon_reduce_pmull_p8(r1_lo, r1_hi, red_lo_tbl, red_hi_tbl, mask_0f);
                const uint8x16_t diff = vorrq_u8(veorq_u8(o0, c0), veorq_u8(o1, c1));
                const uint8x8_t p = vorr_u8(vget_low_u8(diff), vget_high_u8(diff));
                if (vget_lane_u64(vreinterpret_u64_u8(p), 0) != 0ULL) return 1u;
            }
        }
        return 0u;
    }

    CHEETAH_NOINLINE static uint32_t sec_scale2_tw_xor_cmp_gf16(
        const uint8_t* __restrict src0,
        const uint8_t* __restrict src1,
        const uint8_t* __restrict cmp,
        size_t len,
        const cheetah_core::TowerTwiddle& tw0,
        const cheetah_core::TowerTwiddle& tw1,
        bool planar_altmap) noexcept {
        const uint8x16_t zero = vdupq_n_u8(0u);
        const uint8x16_t red_lo_tbl = vld1q_u8(kNibblePairTbl.entry[0x1Du].lo);
        const uint8x16_t red_hi_tbl = vld1q_u8(kNibblePairTbl.entry[0x1Du].hi);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        const poly8x16_t vk0_0 = neon_ld1r_p8(&tw0.k0);
        const poly8x16_t vk1_0 = neon_ld1r_p8(&tw0.k1);
        const poly8x16_t vk2_0 = neon_ld1r_p8(&tw0.k2);
        const poly8x16_t vk0_1 = neon_ld1r_p8(&tw1.k0);
        const poly8x16_t vk1_1 = neon_ld1r_p8(&tw1.k1);
        const poly8x16_t vk2_1 = neon_ld1r_p8(&tw1.k2);

#if defined(__clang__)
#pragma clang loop unroll(disable) vectorize(disable) interleave(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
#if defined(__clang__)
#pragma clang loop unroll(disable) vectorize(disable) interleave(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                uint8x16_t a0, a1, b0, b1, c0, c1;
                if (planar_altmap) {
                    a0 = vld1q_u8(src0 + i + lane);
                    a1 = vld1q_u8(src0 + i + 32u + lane);
                    b0 = vld1q_u8(src1 + i + lane);
                    b1 = vld1q_u8(src1 + i + 32u + lane);
                    c0 = vld1q_u8(cmp + i + lane);
                    c1 = vld1q_u8(cmp + i + 32u + lane);
                } else {
                    const uint8x16x2_t sa = vld2q_u8(src0 + i + 2u * lane);
                    const uint8x16x2_t sb = vld2q_u8(src1 + i + 2u * lane);
                    const uint8x16x2_t sc = vld2q_u8(cmp + i + 2u * lane);
                    a0 = sa.val[0];
                    a1 = sa.val[1];
                    b0 = sb.val[0];
                    b1 = sb.val[1];
                    c0 = sc.val[0];
                    c1 = sc.val[1];
                }
                uint8x16_t r0_lo = zero, r0_hi = zero, r1_lo = zero, r1_hi = zero;
                neon_pmull_tower16_acc_branchless(
                    r0_lo, r0_hi, r1_lo, r1_hi,
                    vreinterpretq_p8_u8(a0), vreinterpretq_p8_u8(a1),
                    vreinterpretq_p8_u8(veorq_u8(a0, a1)), vk0_0, vk1_0, vk2_0);
                neon_pmull_tower16_acc_branchless(
                    r0_lo, r0_hi, r1_lo, r1_hi,
                    vreinterpretq_p8_u8(b0), vreinterpretq_p8_u8(b1),
                    vreinterpretq_p8_u8(veorq_u8(b0, b1)), vk0_1, vk1_1, vk2_1);
                const uint8x16_t o0 = neon_reduce_pmull_p8(r0_lo, r0_hi, red_lo_tbl, red_hi_tbl, mask_0f);
                const uint8x16_t o1 = neon_reduce_pmull_p8(r1_lo, r1_hi, red_lo_tbl, red_hi_tbl, mask_0f);
                const uint8x16_t diff = vorrq_u8(veorq_u8(o0, c0), veorq_u8(o1, c1));
                const uint8x8_t p = vorr_u8(vget_low_u8(diff), vget_high_u8(diff));
                if (vget_lane_u64(vreinterpret_u64_u8(p), 0) != 0ULL) return 1u;
            }
        }
        return 0u;
    }

    // ========================================================================
    // Clean AArch64 PMULL.P8 Dynamic Variable x Variable Pointwise Mul Helpers
    // ========================================================================

    static void pointwise_mul_gf8(uint8_t* dst,
                                  const uint8_t* a,
                                  const uint8_t* b,
                                  size_t count) noexcept {
        const uint8x16_t red_lo_tbl = vld1q_u8(kSplitNibbleTbl.lo[0x1Du]);
        const uint8x16_t red_hi_tbl = vld1q_u8(kSplitNibbleTbl.hi[0x1Du]);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        size_t i = 0u;
        for (; i + 16u <= count; i += 16u) {
            vst1q_u8(dst + i, neon_pmull_gf8_mul_vec(vld1q_u8(a + i), vld1q_u8(b + i),
                                                     red_lo_tbl, red_hi_tbl, mask_0f));
        }
        for (; i < count; ++i) dst[i] = neon_s_gf8_mul(a[i], b[i]);
    }

    static void pointwise_mul_gf16(uint16_t* dst,
                                   const uint16_t* a,
                                   const uint16_t* b,
                                   size_t count,
                                   uint8_t alpha) noexcept {
        const uint8x16_t red_lo_tbl = vld1q_u8(kSplitNibbleTbl.lo[0x1Du]);
        const uint8x16_t red_hi_tbl = vld1q_u8(kSplitNibbleTbl.hi[0x1Du]);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        const NeonTbl tbl_alpha = neon_load_tbl(kSplitNibbleTbl.lo[alpha], kSplitNibbleTbl.hi[alpha]);
        size_t i = 0u;
#if !defined(__AARCH64EB__)
        for (; count - i >= 16u; i += 16u) {
            const uint8x16x2_t va = vld2q_u8(reinterpret_cast<const uint8_t*>(a + i));
            const uint8x16x2_t vb = vld2q_u8(reinterpret_cast<const uint8_t*>(b + i));
            const uint8x16_t p0 = neon_pmull_gf8_mul_vec(va.val[0], vb.val[0], red_lo_tbl, red_hi_tbl, mask_0f);
            const uint8x16_t p1 = neon_pmull_gf8_mul_vec(va.val[1], vb.val[1], red_lo_tbl, red_hi_tbl, mask_0f);
            const uint8x16_t p2 = neon_pmull_gf8_mul_vec(veorq_u8(va.val[0], va.val[1]),
                                                         veorq_u8(vb.val[0], vb.val[1]),
                                                         red_lo_tbl, red_hi_tbl, mask_0f);
            uint8x16x2_t out;
            out.val[0] = neon_gf_mul_xor_vec(p0, p1, tbl_alpha, mask_0f);
            out.val[1] = veorq_u8(p0, p2);
            vst2q_u8(reinterpret_cast<uint8_t*>(dst + i), out);
        }
#else
        (void)red_lo_tbl; (void)red_hi_tbl; (void)mask_0f; (void)tbl_alpha;
#endif
        for (; i < count; ++i) dst[i] = neon_s_gf16_mul(a[i], b[i], alpha);
    }

    static CHEETAH_FORCE_INLINE void neon_pmull_gf16_mul_pair(
        uint8x16_t a0, uint8x16_t a1, uint8x16_t b0, uint8x16_t b1,
        uint8x16_t& out0, uint8x16_t& out1,
        NeonTbl tbl_alpha, uint8x16_t red_lo_tbl, uint8x16_t red_hi_tbl,
        uint8x16_t mask_0f) noexcept {
        const uint8x16_t p0 = neon_pmull_gf8_mul_vec(a0, b0, red_lo_tbl, red_hi_tbl, mask_0f);
        const uint8x16_t p1 = neon_pmull_gf8_mul_vec(a1, b1, red_lo_tbl, red_hi_tbl, mask_0f);
        const uint8x16_t p2 = neon_pmull_gf8_mul_vec(veorq_u8(a0, a1), veorq_u8(b0, b1),
                                                     red_lo_tbl, red_hi_tbl, mask_0f);
        out0 = neon_gf_mul_xor_vec(p0, p1, tbl_alpha, mask_0f);
        out1 = veorq_u8(p0, p2);
    }

#if !defined(__AARCH64EB__)
    // GCC's pre-RA scheduler overlaps independent tower products beyond the
    // 32-register budget. Keep post-RA scheduling enabled for both variants.
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((optimize("no-schedule-insns")))
#endif
    static CHEETAH_NOINLINE void pointwise_mul_gf32_general(uint32_t* dst,
                                                            const uint32_t* a,
                                                            const uint32_t* b,
                                                            size_t count,
                                                            uint8_t alpha,
                                                            uint16_t beta) noexcept {
        const uint8x16_t red_lo_tbl = vld1q_u8(kSplitNibbleTbl.lo[0x1Du]);
        const uint8x16_t red_hi_tbl = vld1q_u8(kSplitNibbleTbl.hi[0x1Du]);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        const NeonTbl tbl_alpha = neon_load_tbl(kSplitNibbleTbl.lo[alpha], kSplitNibbleTbl.hi[alpha]);
        size_t i = 0u;
        for (; count - i >= 16u; i += 16u) {
            uint8x16x4_t va = vld4q_u8(reinterpret_cast<const uint8_t*>(a + i));
            uint8x16x4_t vb = vld4q_u8(reinterpret_cast<const uint8_t*>(b + i));
            uint8x16_t p0_0, p0_1, p1_0, p1_1, p2_0, p2_1, bp1_lo, bp1_hi;
            neon_pmull_gf16_mul_pair(va.val[0], va.val[1], vb.val[0], vb.val[1],
                                     p0_0, p0_1, tbl_alpha, red_lo_tbl, red_hi_tbl, mask_0f);
            va.val[0] = veorq_u8(va.val[0], va.val[2]);
            va.val[1] = veorq_u8(va.val[1], va.val[3]);
            vb.val[0] = veorq_u8(vb.val[0], vb.val[2]);
            vb.val[1] = veorq_u8(vb.val[1], vb.val[3]);
            neon_pmull_gf16_mul_pair(va.val[0], va.val[1], vb.val[0], vb.val[1],
                                     p2_0, p2_1, tbl_alpha, red_lo_tbl, red_hi_tbl, mask_0f);
            neon_pmull_gf16_mul_pair(va.val[2], va.val[3], vb.val[2], vb.val[3],
                                     p1_0, p1_1, tbl_alpha, red_lo_tbl, red_hi_tbl, mask_0f);
            // Keep beta scalar until the first three products have retired. GCC
            // otherwise keeps three extra broadcasts live across both LD4s.
            uint32_t bcast = beta;
#if defined(__GNUC__) && !defined(__clang__)
            __asm__ volatile("" : "+r"(bcast) : "w"(p1_0), "w"(p1_1));
#endif
            const uint8x16_t vb0 = vdupq_n_u8(static_cast<uint8_t>(bcast));
            const uint8x16_t vb1 = vdupq_n_u8(static_cast<uint8_t>(bcast >> 8u));
            neon_pmull_gf16_mul_pair(p1_0, p1_1, vb0, vb1,
                                     bp1_lo, bp1_hi, tbl_alpha, red_lo_tbl, red_hi_tbl, mask_0f);
            const uint8x16x4_t out{{veorq_u8(p0_0, bp1_lo), veorq_u8(p0_1, bp1_hi),
                                    veorq_u8(p0_0, p2_0), veorq_u8(p0_1, p2_1)}};
            vst4q_u8(reinterpret_cast<uint8_t*>(dst + i), out);
        }
        for (; i < count; ++i) {
            const uint16_t a0 = static_cast<uint16_t>(a[i] & 0xFFFFu);
            const uint16_t a1 = static_cast<uint16_t>(a[i] >> 16u);
            const uint16_t b0 = static_cast<uint16_t>(b[i] & 0xFFFFu);
            const uint16_t b1 = static_cast<uint16_t>(b[i] >> 16u);
            const uint16_t q0 = neon_s_gf16_mul(a0, b0, alpha);
            const uint16_t q1 = neon_s_gf16_mul(beta, neon_s_gf16_mul(a1, b1, alpha), alpha);
            const uint16_t q2 = neon_s_gf16_mul(static_cast<uint16_t>(a0 ^ a1),
                                                static_cast<uint16_t>(b0 ^ b1), alpha);
            dst[i] = static_cast<uint32_t>(static_cast<uint16_t>(q0 ^ q1)) |
                     (static_cast<uint32_t>(static_cast<uint16_t>(q0 ^ q2)) << 16u);
        }
    }
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((optimize("no-schedule-insns")))
#endif
    static CHEETAH_NOINLINE void pointwise_mul_gf32_alpha_u(uint32_t* dst,
                                                            const uint32_t* a,
                                                            const uint32_t* b,
                                                            size_t count,
                                                            uint8_t alpha) noexcept {
        // Specialized tower case beta = alpha * u (production GF(2^32) tower):
        //   (x + y*u) * (alpha*u) = (alpha^2 * y) + alpha * (x ^ y) * u  mod (u^2 + u + alpha)
        // With +sha3, EOR3 frees enough registers to keep precomputed tbl_alpha2 spill-free
        // (129 insns, 18 pmull/pmull2, 0 Q-spills). On baseline ARMv8-A, reusing tbl_alpha
        // via alpha * (alpha * y) keeps 5 loop-invariant Q-regs (148 insns, 18 pmull, 0 Q-spills).
        const uint8x16_t red_lo_tbl = vld1q_u8(kSplitNibbleTbl.lo[0x1Du]);
        const uint8x16_t red_hi_tbl = vld1q_u8(kSplitNibbleTbl.hi[0x1Du]);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        const NeonTbl tbl_alpha = neon_load_tbl(kSplitNibbleTbl.lo[alpha], kSplitNibbleTbl.hi[alpha]);
#if defined(__ARM_FEATURE_SHA3) && !defined(CHEETAH_BASELINE_ARMV80_ONLY)
        const uint8_t alpha2 = neon_s_gf8_mul(alpha, alpha);
        const NeonTbl tbl_alpha2 = neon_load_tbl(kSplitNibbleTbl.lo[alpha2], kSplitNibbleTbl.hi[alpha2]);
#endif
        size_t i = 0u;
        for (; count - i >= 16u; i += 16u) {
            uint8x16x4_t va = vld4q_u8(reinterpret_cast<const uint8_t*>(a + i));
            uint8x16x4_t vb = vld4q_u8(reinterpret_cast<const uint8_t*>(b + i));
            uint8x16_t p0_0, p0_1, p1_0, p1_1, p2_0, p2_1;
            neon_pmull_gf16_mul_pair(va.val[2], va.val[3], vb.val[2], vb.val[3],
                                     p1_0, p1_1, tbl_alpha, red_lo_tbl, red_hi_tbl, mask_0f);
#if defined(__ARM_FEATURE_SHA3) && !defined(CHEETAH_BASELINE_ARMV80_ONLY)
            uint8x16_t bp1_lo = neon_gf_mul_vec(p1_1, tbl_alpha2, mask_0f);
#else
            uint8x16_t bp1_lo = neon_gf_mul_vec(neon_gf_mul_vec(p1_1, tbl_alpha, mask_0f),
                                                      tbl_alpha, mask_0f);
#endif
            uint8x16_t bp1_hi = neon_gf_mul_vec(veorq_u8(p1_0, p1_1), tbl_alpha, mask_0f);
            va.val[2] = veorq_u8(va.val[0], va.val[2]);
            va.val[3] = veorq_u8(va.val[1], va.val[3]);
            vb.val[2] = veorq_u8(vb.val[0], vb.val[2]);
            vb.val[3] = veorq_u8(vb.val[1], vb.val[3]);
#if defined(__GNUC__) && !defined(__clang__) && defined(__ARM_FEATURE_SHA3)
            neon_sched_barrier2(bp1_lo, bp1_hi);
#endif
            neon_pmull_gf16_mul_pair(va.val[0], va.val[1], vb.val[0], vb.val[1],
                                     p0_0, p0_1, tbl_alpha, red_lo_tbl, red_hi_tbl, mask_0f);
            neon_pmull_gf16_mul_pair(va.val[2], va.val[3], vb.val[2], vb.val[3],
                                     p2_0, p2_1, tbl_alpha, red_lo_tbl, red_hi_tbl, mask_0f);
            const uint8x16x4_t out{{veorq_u8(p0_0, bp1_lo), veorq_u8(p0_1, bp1_hi),
                                    veorq_u8(p0_0, p2_0), veorq_u8(p0_1, p2_1)}};
            vst4q_u8(reinterpret_cast<uint8_t*>(dst + i), out);
        }
        const uint16_t beta = static_cast<uint16_t>(static_cast<uint16_t>(alpha) << 8u);
        for (; i < count; ++i) {
            const uint16_t a0 = static_cast<uint16_t>(a[i] & 0xFFFFu);
            const uint16_t a1 = static_cast<uint16_t>(a[i] >> 16u);
            const uint16_t b0 = static_cast<uint16_t>(b[i] & 0xFFFFu);
            const uint16_t b1 = static_cast<uint16_t>(b[i] >> 16u);
            const uint16_t q0 = neon_s_gf16_mul(a0, b0, alpha);
            const uint16_t q1 = neon_s_gf16_mul(beta, neon_s_gf16_mul(a1, b1, alpha), alpha);
            const uint16_t q2 = neon_s_gf16_mul(static_cast<uint16_t>(a0 ^ a1),
                                                static_cast<uint16_t>(b0 ^ b1), alpha);
            dst[i] = static_cast<uint32_t>(static_cast<uint16_t>(q0 ^ q1)) |
                     (static_cast<uint32_t>(static_cast<uint16_t>(q0 ^ q2)) << 16u);
        }
    }
#endif

    // ========================================================================
    // C-3d W3: AArch64 Baseline PMULL.P8 7-Pt Toom-2.5 & 3-Plane Sub16 MACs
    // (1-plane-at-a-time deferred 0x11D reduction: <= 20/32 Q-regs, 0 spills,
    //  ZERO +crypto / pmull.p64 instructions, auto-EOR3 when +sha3!)
    // ========================================================================

    static constexpr uint32_t kNeonToom7JB = 2u;

    static CHEETAH_NOINLINE void neon_toom7_eval_16(
        uint8x16_t (*__restrict ev)[kNeonToom7JB],
        const uint8_t* const* __restrict srcs,
        uint32_t jb,
        size_t byte_off,
        size_t plane_step) noexcept {
        const uint8x16_t red_lo = vld1q_u8(kSplitNibbleTbl.lo[0x1Du]);
        const uint8x16_t red_hi = vld1q_u8(kSplitNibbleTbl.hi[0x1Du]);
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        const uint8x16_t v_invA  = vdupq_n_u8(0x6Cu);
        const uint8x16_t v_zeta  = vdupq_n_u8(0xD7u);
        const uint8x16_t v_gamma = vdupq_n_u8(0x2Eu);
        for (uint32_t j = 0u; j < jb; ++j) {
            const uint8_t* sp = srcs[j] + byte_off;
            const uint8x16_t a0 = vld1q_u8(sp);
            const uint8x16_t a1 = vld1q_u8(sp + plane_step);
            const uint8x16_t a2 = vld1q_u8(sp + 2u * plane_step);
            const uint8x16_t a3 = vld1q_u8(sp + 3u * plane_step);
            const uint8x16_t m1 = neon_pmull_gf8_mul_vec(a1, v_invA, red_lo, red_hi, mask0f);
            const uint8x16_t m3 = neon_pmull_gf8_mul_vec(a3, v_invA, red_lo, red_hi, mask0f);
            const uint8x16_t bz = veorq_u8(a2, m3);
            const uint8x16_t mz = neon_pmull_gf8_mul_vec(bz, v_zeta, red_lo, red_hi, mask0f);
            const uint8x16_t s23 = veorq_u8(a2, a3);
            const uint8x16_t mg1 = neon_pmull_gf8_mul_vec(veorq_u8(m1, s23), v_gamma, red_lo, red_hi, mask0f);
            const uint8x16_t mg2 = neon_pmull_gf8_mul_vec(m3, v_gamma, red_lo, red_hi, mask0f);
            const uint8x16_t e3 = neon_xor3(a0, m1, mz);
            const uint8x16_t e5 = veorq_u8(neon_xor3(a0, a1, a3), mg1);
            ev[0][j] = a0;
            ev[1][j] = veorq_u8(a0, a2);
            ev[2][j] = a3;
            ev[3][j] = e3;
            ev[4][j] = veorq_u8(e3, bz);
            ev[5][j] = e5;
            ev[6][j] = neon_xor3(e5, s23, mg2);
        }
    }

    template <uint32_t NR>
    static CHEETAH_NOINLINE void neon_pmull_accum_plane(
        uint8x16_t* __restrict dst_lo,
        uint8x16_t* __restrict dst_hi,
        const uint8x16_t* __restrict ev_p,
        const uint8_t* __restrict wp,
        uint32_t jb,
        bool zero_init) noexcept {
        // Explicit scalar Q-regs (NO local arrays): 2*NR <= 16 acc + 4 tmp = 20/32 Q-regs -> 0 spills!
        const uint8x16_t z = vdupq_n_u8(0u);
        uint8x16_t l0 = zero_init ? z : dst_lo[0], h0 = zero_init ? z : dst_hi[0];
        uint8x16_t l1 = z, h1 = z, l2 = z, h2 = z, l3 = z, h3 = z;
        uint8x16_t l4 = z, h4 = z, l5 = z, h5 = z, l6 = z, h6 = z, l7 = z, h7 = z;
        if constexpr (NR >= 2u) { if (!zero_init) { l1 = dst_lo[1]; h1 = dst_hi[1]; } }
        if constexpr (NR >= 3u) { if (!zero_init) { l2 = dst_lo[2]; h2 = dst_hi[2]; } }
        if constexpr (NR >= 4u) { if (!zero_init) { l3 = dst_lo[3]; h3 = dst_hi[3]; } }
        if constexpr (NR >= 5u) { if (!zero_init) { l4 = dst_lo[4]; h4 = dst_hi[4]; } }
        if constexpr (NR >= 6u) { if (!zero_init) { l5 = dst_lo[5]; h5 = dst_hi[5]; } }
        if constexpr (NR >= 7u) { if (!zero_init) { l6 = dst_lo[6]; h6 = dst_hi[6]; } }
        if constexpr (NR >= 8u) { if (!zero_init) { l7 = dst_lo[7]; h7 = dst_hi[7]; } }
        auto acc2_row = [](uint8x16_t& lo, uint8x16_t& hi,
                           poly8x16_t s0, poly8x16_t s1,
                           const uint8_t* w0, const uint8_t* w1, uint32_t idx) noexcept {
#if defined(__GNUC__) || defined(__clang__)
            __asm__ volatile("" : "+r"(w0), "+r"(w1));
#endif
            neon_pmull_p8_acc2(lo, hi, s0, neon_ld1r_p8(w0 + idx), s1, neon_ld1r_p8(w1 + idx));
#if defined(__GNUC__) || defined(__clang__)
            __asm__ volatile("" : "+w"(lo), "+w"(hi));
#endif
        };
        uint32_t j = 0u;
        for (; jb - j >= 2u; j += 2u) {
            const poly8x16_t s0 = vreinterpretq_p8_u8(ev_p[j]);
            const poly8x16_t s1 = vreinterpretq_p8_u8(ev_p[j + 1u]);
            const uint8_t* w0 = wp + static_cast<size_t>(j) * 8u;
            const uint8_t* w1 = wp + static_cast<size_t>(j + 1u) * 8u;
            acc2_row(l0, h0, s0, s1, w0, w1, 0u);
            if constexpr (NR >= 2u) acc2_row(l1, h1, s0, s1, w0, w1, 1u);
            if constexpr (NR >= 3u) acc2_row(l2, h2, s0, s1, w0, w1, 2u);
            if constexpr (NR >= 4u) acc2_row(l3, h3, s0, s1, w0, w1, 3u);
            if constexpr (NR >= 5u) acc2_row(l4, h4, s0, s1, w0, w1, 4u);
            if constexpr (NR >= 6u) acc2_row(l5, h5, s0, s1, w0, w1, 5u);
            if constexpr (NR >= 7u) acc2_row(l6, h6, s0, s1, w0, w1, 6u);
            if constexpr (NR >= 8u) acc2_row(l7, h7, s0, s1, w0, w1, 7u);
        }
        if (j < jb) {
            const poly8x16_t s0 = vreinterpretq_p8_u8(ev_p[j]);
            const uint8_t* w0 = wp + static_cast<size_t>(j) * 8u;
            neon_pmull_p8_acc(l0, h0, s0, neon_ld1r_p8(w0 + 0u));
            if constexpr (NR >= 2u) neon_pmull_p8_acc(l1, h1, s0, neon_ld1r_p8(w0 + 1u));
            if constexpr (NR >= 3u) neon_pmull_p8_acc(l2, h2, s0, neon_ld1r_p8(w0 + 2u));
            if constexpr (NR >= 4u) neon_pmull_p8_acc(l3, h3, s0, neon_ld1r_p8(w0 + 3u));
            if constexpr (NR >= 5u) neon_pmull_p8_acc(l4, h4, s0, neon_ld1r_p8(w0 + 4u));
            if constexpr (NR >= 6u) neon_pmull_p8_acc(l5, h5, s0, neon_ld1r_p8(w0 + 5u));
            if constexpr (NR >= 7u) neon_pmull_p8_acc(l6, h6, s0, neon_ld1r_p8(w0 + 6u));
            if constexpr (NR >= 8u) neon_pmull_p8_acc(l7, h7, s0, neon_ld1r_p8(w0 + 7u));
        }
        dst_lo[0] = l0; dst_hi[0] = h0;
        if constexpr (NR >= 2u) { dst_lo[1] = l1; dst_hi[1] = h1; }
        if constexpr (NR >= 3u) { dst_lo[2] = l2; dst_hi[2] = h2; }
        if constexpr (NR >= 4u) { dst_lo[3] = l3; dst_hi[3] = h3; }
        if constexpr (NR >= 5u) { dst_lo[4] = l4; dst_hi[4] = h4; }
        if constexpr (NR >= 6u) { dst_lo[5] = l5; dst_hi[5] = h5; }
        if constexpr (NR >= 7u) { dst_lo[6] = l6; dst_hi[6] = h6; }
        if constexpr (NR >= 8u) { dst_lo[7] = l7; dst_hi[7] = h7; }
    }

    static CHEETAH_NOINLINE void neon_toom7_reconstruct_16(
        uint8_t* __restrict dp,
        const uint8x16_t (*__restrict acc_lo)[8],
        const uint8x16_t (*__restrict acc_hi)[8],
        uint32_t r,
        size_t plane_step,
        bool first_batch) noexcept {
        const uint8x16_t red_lo = vld1q_u8(kSplitNibbleTbl.lo[0x1Du]);
        const uint8x16_t red_hi = vld1q_u8(kSplitNibbleTbl.hi[0x1Du]);
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        const uint8x16_t p0 = neon_reduce_pmull_p8(acc_lo[0][r], acc_hi[0][r], red_lo, red_hi, mask0f);
        const uint8x16_t p1 = neon_reduce_pmull_p8(acc_lo[1][r], acc_hi[1][r], red_lo, red_hi, mask0f);
        const uint8x16_t p2 = neon_reduce_pmull_p8(acc_lo[2][r], acc_hi[2][r], red_lo, red_hi, mask0f);
        const uint8x16_t p3 = neon_reduce_pmull_p8(acc_lo[3][r], acc_hi[3][r], red_lo, red_hi, mask0f);
        const uint8x16_t p4 = neon_reduce_pmull_p8(acc_lo[4][r], acc_hi[4][r], red_lo, red_hi, mask0f);
        const uint8x16_t p5 = neon_reduce_pmull_p8(acc_lo[5][r], acc_hi[5][r], red_lo, red_hi, mask0f);
        const uint8x16_t p6 = neon_reduce_pmull_p8(acc_lo[6][r], acc_hi[6][r], red_lo, red_hi, mask0f);
        const poly8x16_t pp0 = vreinterpretq_p8_u8(p0);
        const poly8x16_t pp2 = vreinterpretq_p8_u8(p2);
        const poly8x16_t pp3 = vreinterpretq_p8_u8(p3);
        const poly8x16_t pp4 = vreinterpretq_p8_u8(p4);
        const poly8x16_t pp5 = vreinterpretq_p8_u8(p5);
        const poly8x16_t pp6 = vreinterpretq_p8_u8(p6);
        const poly8x16_t pp01 = vreinterpretq_p8_u8(veorq_u8(p0, p1));
        const poly8x16_t pp34 = vreinterpretq_p8_u8(veorq_u8(p3, p4));
        const poly8x16_t pp56 = vreinterpretq_p8_u8(veorq_u8(p5, p6));
        const uint8x16_t z = vdupq_n_u8(0u);
        uint8x16_t c0, c1, c2, c3;
        {
            uint8x16_t lo = z, hi = z;
            neon_pmull_p8_acc2(lo, hi, pp0, neon_dup_p8(0xBDu), pp2, neon_dup_p8(0x89u));
            neon_pmull_p8_acc2(lo, hi, pp3, neon_dup_p8(0x03u), pp4, neon_dup_p8(0x67u));
            neon_pmull_p8_acc2(lo, hi, pp5, neon_dup_p8(0xBEu), pp6, neon_dup_p8(0x66u));
            c0 = neon_reduce_pmull_p8(lo, hi, red_lo, red_hi, mask0f);
        }
        {
            uint8x16_t lo = z, hi = z;
            neon_pmull_p8_acc2(lo, hi, pp0, neon_dup_p8(0x2Eu), pp2, neon_dup_p8(0x69u));
            neon_pmull_p8_acc2(lo, hi, pp3, neon_dup_p8(0x4Du), pp4, neon_dup_p8(0xF4u));
            neon_pmull_p8_acc2(lo, hi, pp5, neon_dup_p8(0x19u), pp6, neon_dup_p8(0x8Eu));
            c1 = neon_reduce_pmull_p8(lo, hi, red_lo, red_hi, mask0f);
        }
        {
            uint8x16_t lo = z, hi = z;
            neon_pmull_p8_acc2(lo, hi, pp01, neon_dup_p8(0xBDu), pp34, neon_dup_p8(0x64u));
            neon_pmull_p8_acc(lo, hi, pp56, neon_dup_p8(0xD8u));
            c2 = neon_reduce_pmull_p8(lo, hi, red_lo, red_hi, mask0f);
        }
        {
            uint8x16_t lo = z, hi = z;
            neon_pmull_p8_acc2(lo, hi, pp01, neon_dup_p8(0x2Eu), pp34, neon_dup_p8(0xB9u));
            neon_pmull_p8_acc(lo, hi, pp56, neon_dup_p8(0x97u));
            c3 = neon_reduce_pmull_p8(lo, hi, red_lo, red_hi, mask0f);
        }
        if (!first_batch) {
            c0 = veorq_u8(c0, vld1q_u8(dp));
            c1 = veorq_u8(c1, vld1q_u8(dp + plane_step));
            c2 = veorq_u8(c2, vld1q_u8(dp + 2u * plane_step));
            c3 = veorq_u8(c3, vld1q_u8(dp + 3u * plane_step));
        }
        vst1q_u8(dp, c0);
        vst1q_u8(dp + plane_step, c1);
        vst1q_u8(dp + 2u * plane_step, c2);
        vst1q_u8(dp + 3u * plane_step, c3);
    }

    template <uint32_t NR>
    static CHEETAH_NOINLINE void neon_toom7_block16(
        uint8_t* const* __restrict dsts,
        const uint8_t* const* __restrict srcs,
        const uint8_t* const w7_planes[7],
        uint32_t count,
        size_t byte_off,
        size_t plane_step,
        bool first_batch) noexcept {
        alignas(16) uint8x16_t ev[7][kNeonToom7JB];
        alignas(16) uint8x16_t acc_lo[7][8];
        alignas(16) uint8x16_t acc_hi[7][8];
        for (uint32_t j0 = 0u; j0 < count; ) {
            const uint32_t rem_j = count - j0;
            const uint32_t jb = (rem_j < kNeonToom7JB) ? rem_j : kNeonToom7JB;
            neon_toom7_eval_16(ev, srcs + j0, jb, byte_off, plane_step);
            const bool zi = (j0 == 0u);
            for (uint32_t p = 0u; p < 7u; ++p) {
                const uint8_t* wp = w7_planes[p] + static_cast<size_t>(j0) * 8u;
                neon_pmull_accum_plane<NR>(acc_lo[p], acc_hi[p], ev[p], wp, jb, zi);
            }
            j0 += jb;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            neon_toom7_reconstruct_16(dsts[r] + byte_off, acc_lo, acc_hi, r, plane_step, first_batch);
        }
    }

    template <uint32_t NR>
    static inline void neon_toom7_precomp_exec(
        uint8_t* const* __restrict dsts,
        const uint8_t* const* __restrict srcs,
        const uint8_t* const w7_planes[7],
        uint32_t count,
        size_t off,
        size_t len,
        bool first_batch) noexcept {
        const size_t full128 = len & ~size_t{127u};
        for (size_t pos = 0u; pos < full128; pos += 128u) {
            neon_toom7_block16<NR>(dsts, srcs, w7_planes, count, off + pos, 32u, first_batch);
            neon_toom7_block16<NR>(dsts, srcs, w7_planes, count, off + pos + 16u, 32u, first_batch);
        }
        if ((len & size_t{64u}) != 0u) {
            neon_toom7_block16<NR>(dsts, srcs, w7_planes, count, off + full128, 16u, first_batch);
        }
    }

    static void bary_accum_gf32_toom7_precomp(
        uint32_t nr,
        uint8_t* const* __restrict dsts,
        const uint8_t* const* __restrict srcs,
        const uint8_t* const w7_planes[7],
        uint32_t count,
        size_t off,
        size_t len,
        bool first_batch) noexcept {
        if (nr == 0u || nr > 8u || len == 0u) return;
        if (count == 0u) {
            if (first_batch) {
                for (uint32_t r = 0u; r < nr; ++r) std::memset(dsts[r] + off, 0, len);
            }
            return;
        }
        switch (nr) {
            case 8u: neon_toom7_precomp_exec<8u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 7u: neon_toom7_precomp_exec<7u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 6u: neon_toom7_precomp_exec<6u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 5u: neon_toom7_precomp_exec<5u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 4u: neon_toom7_precomp_exec<4u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 3u: neon_toom7_precomp_exec<3u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 2u: neon_toom7_precomp_exec<2u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            default: neon_toom7_precomp_exec<1u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
        }
    }

    template <uint32_t NR>
    static CHEETAH_NOINLINE void neon_sub16_block16(
        uint8_t* const* __restrict dsts,
        const uint8_t* const* __restrict srcs,
        const uint8_t* const w3_planes[3],
        uint32_t count,
        size_t byte_off,
        size_t plane_step,
        bool first_batch) noexcept {
#if defined(__ARM_FEATURE_SVE2)
        // Stream a row through six live accumulators. Materializing
        // all three evaluation planes for eight rows exhausts the
        // vector register file before the first reduction.
        const auto red_lo = vld1q_u8(kSplitNibbleTbl.lo[0x1Du]);
        const auto red_hi = vld1q_u8(kSplitNibbleTbl.hi[0x1Du]);
        const auto mask0f = vdupq_n_u8(15);
#pragma GCC unroll 1
        for (uint32_t r = 0; r < NR; ++r) {
            auto l0 = vdupq_n_u8(0), h0 = l0, l1 = l0, h1 = l0, l2 = l0, h2 = l0;
            for (uint32_t j = 0; j < count; ++j) {
                const auto x = vld1q_u8(srcs[j] + byte_off);
                const auto y = vld1q_u8(srcs[j] + byte_off + plane_step);
                const size_t w = size_t(j) * 8u + r;
                neon_pmull_p8_acc(l0, h0, vreinterpretq_p8_u8(x), neon_ld1r_p8(w3_planes[0]+w));
                neon_pmull_p8_acc(l1, h1, vreinterpretq_p8_u8(y), neon_ld1r_p8(w3_planes[1]+w));
                neon_pmull_p8_acc(l2, h2, vreinterpretq_p8_u8(veorq_u8(x,y)), neon_ld1r_p8(w3_planes[2]+w));
            }
            const auto p0 = neon_reduce_pmull_p8(l0,h0,red_lo,red_hi,mask0f);
            const auto p1 = neon_reduce_pmull_p8(l1,h1,red_lo,red_hi,mask0f);
            const auto p2 = neon_reduce_pmull_p8(l2,h2,red_lo,red_hi,mask0f);
            auto* dp = dsts[r] + byte_off;
            const auto lo = first_batch ? veorq_u8(p0,p1) : neon_xor3(p0,p1,vld1q_u8(dp));
            const auto hi = first_batch ? veorq_u8(p0,p2) : neon_xor3(p0,p2,vld1q_u8(dp+plane_step));
            vst1q_u8(dp,lo);
            vst1q_u8(dp+plane_step,hi);
        }
#else
        alignas(16) uint8x16_t ev[3][kNeonToom7JB];
        alignas(16) uint8x16_t acc_lo[3][8];
        alignas(16) uint8x16_t acc_hi[3][8];
        for (uint32_t j0 = 0u; j0 < count; ) {
            const uint32_t rem_j = count - j0;
            const uint32_t jb = (rem_j < kNeonToom7JB) ? rem_j : kNeonToom7JB;
            for (uint32_t j = 0u; j < jb; ++j) {
                const uint8_t* sp = srcs[j0 + j] + byte_off;
                const uint8x16_t e0 = vld1q_u8(sp);
                const uint8x16_t e1 = vld1q_u8(sp + plane_step);
                ev[0][j] = e0;
                ev[1][j] = e1;
                ev[2][j] = veorq_u8(e0, e1);
            }
            const bool zi = (j0 == 0u);
            for (uint32_t p = 0u; p < 3u; ++p) {
                const uint8_t* wp = w3_planes[p] + static_cast<size_t>(j0) * 8u;
                neon_pmull_accum_plane<NR>(acc_lo[p], acc_hi[p], ev[p], wp, jb, zi);
            }
            j0 += jb;
        }
        const uint8x16_t red_lo = vld1q_u8(kSplitNibbleTbl.lo[0x1Du]);
        const uint8x16_t red_hi = vld1q_u8(kSplitNibbleTbl.hi[0x1Du]);
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        for (uint32_t r = 0u; r < NR; ++r) {
            uint8_t* dp = dsts[r] + byte_off;
            const uint8x16_t p0 = neon_reduce_pmull_p8(acc_lo[0][r], acc_hi[0][r], red_lo, red_hi, mask0f);
            const uint8x16_t p1 = neon_reduce_pmull_p8(acc_lo[1][r], acc_hi[1][r], red_lo, red_hi, mask0f);
            const uint8x16_t p2 = neon_reduce_pmull_p8(acc_lo[2][r], acc_hi[2][r], red_lo, red_hi, mask0f);
            uint8x16_t lo = veorq_u8(p0, p1);
            uint8x16_t hi = veorq_u8(p2, p0);
            if (!first_batch) {
                lo = veorq_u8(lo, vld1q_u8(dp));
                hi = veorq_u8(hi, vld1q_u8(dp + plane_step));
            }
            vst1q_u8(dp, lo);
            vst1q_u8(dp + plane_step, hi);
        }
#endif
    }

    template <uint32_t NR>
    static inline void neon_sub16_precomp_exec(
        uint8_t* const* __restrict dsts,
        const uint8_t* const* __restrict srcs,
        const uint8_t* const w3_planes[3],
        uint32_t count,
        size_t off,
        size_t len,
        bool first_batch) noexcept {
        const size_t full128 = len & ~size_t{127u};
        for (size_t pos = 0u; pos < full128; pos += 128u) {
            neon_sub16_block16<NR>(dsts, srcs, w3_planes, count, off + pos, 32u, first_batch);
            neon_sub16_block16<NR>(dsts, srcs, w3_planes, count, off + pos + 16u, 32u, first_batch);
            neon_sub16_block16<NR>(dsts, srcs, w3_planes, count, off + pos + 64u, 32u, first_batch);
            neon_sub16_block16<NR>(dsts, srcs, w3_planes, count, off + pos + 80u, 32u, first_batch);
        }
        if ((len & size_t{64u}) != 0u) {
            neon_sub16_block16<NR>(dsts, srcs, w3_planes, count, off + full128, 16u, first_batch);
            neon_sub16_block16<NR>(dsts, srcs, w3_planes, count, off + full128 + 32u, 16u, first_batch);
        }
    }

    static void bary_accum_gf32_sub16_precomp(
        uint32_t nr,
        uint8_t* const* __restrict dsts,
        const uint8_t* const* __restrict srcs,
        const uint8_t* const w3_planes[3],
        uint32_t count,
        size_t off,
        size_t len,
        bool first_batch) noexcept {
        if (nr == 0u || nr > 8u || len == 0u) return;
        if (count == 0u) {
            if (first_batch) {
                for (uint32_t r = 0u; r < nr; ++r) std::memset(dsts[r] + off, 0, len);
            }
            return;
        }
        switch (nr) {
            case 8u: neon_sub16_precomp_exec<8u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 7u: neon_sub16_precomp_exec<7u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 6u: neon_sub16_precomp_exec<6u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 5u: neon_sub16_precomp_exec<5u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 4u: neon_sub16_precomp_exec<4u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 3u: neon_sub16_precomp_exec<3u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 2u: neon_sub16_precomp_exec<2u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            default: neon_sub16_precomp_exec<1u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
        }
    }

    static void pointwise_mul_gf32(uint32_t* dst,
                                   const uint32_t* a,
                                   const uint32_t* b,
                                   size_t count,
                                   uint8_t alpha,
                                   uint16_t beta) noexcept {
#if !defined(__AARCH64EB__)
        if (beta == static_cast<uint16_t>(static_cast<uint16_t>(alpha) << 8u)) {
            pointwise_mul_gf32_alpha_u(dst, a, b, count, alpha);
            return;
        }
        pointwise_mul_gf32_general(dst, a, b, count, alpha, beta);
#else
        for (size_t i = 0u; i < count; ++i) {
            const uint16_t a0 = static_cast<uint16_t>(a[i] & 0xFFFFu);
            const uint16_t a1 = static_cast<uint16_t>(a[i] >> 16u);
            const uint16_t b0 = static_cast<uint16_t>(b[i] & 0xFFFFu);
            const uint16_t b1 = static_cast<uint16_t>(b[i] >> 16u);
            const uint16_t q0 = neon_s_gf16_mul(a0, b0, alpha);
            const uint16_t q1 = neon_s_gf16_mul(beta, neon_s_gf16_mul(a1, b1, alpha), alpha);
            const uint16_t q2 = neon_s_gf16_mul(static_cast<uint16_t>(a0 ^ a1),
                                                static_cast<uint16_t>(b0 ^ b1), alpha);
            dst[i] = static_cast<uint32_t>(static_cast<uint16_t>(q0 ^ q1)) |
                     (static_cast<uint32_t>(static_cast<uint16_t>(q0 ^ q2)) << 16u);
        }
#endif
    }
#endif  // defined(__aarch64__) || defined(_M_ARM64)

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

    static uint32_t scale_xor_cmp_gf8(const uint8_t* src,
                                      const uint8_t* cmp,
                                      size_t nbytes,
                                      uint8_t c) noexcept {
        if (nbytes == 0u) return 0u;
        if (c == 0u) return or_reduce(cmp, nbytes);
        if (c == 1u) return xor_cmp_or_reduce(src, cmp, nbytes);
        const NeonTbl tbl = neon_load_lut(c);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        uint8x16_t a0 = vdupq_n_u8(0u);
        uint8x16_t a1 = vdupq_n_u8(0u);
        size_t i = 0u;
        for (; i + 32u <= nbytes; i += 32u) {
            const uint8x16_t m0 = neon_gf_mul_vec(vld1q_u8(src + i), tbl, mask_0f);
            const uint8x16_t m1 = neon_gf_mul_vec(vld1q_u8(src + i + 16u), tbl, mask_0f);
            a0 = vorrq_u8(a0, veorq_u8(m0, vld1q_u8(cmp + i)));
            a1 = vorrq_u8(a1, veorq_u8(m1, vld1q_u8(cmp + i + 16u)));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const uint8x16_t m0 = neon_gf_mul_vec(vld1q_u8(src + i), tbl, mask_0f);
            a0 = vorrq_u8(a0, veorq_u8(m0, vld1q_u8(cmp + i)));
        }
        uint8_t out = neon_h_or_u8(vorrq_u8(a0, a1));
        const NibblePair& ep = kNibblePairTbl.entry[c];
        for (; i < nbytes; ++i) {
            const uint8_t prod = static_cast<uint8_t>(ep.lo[src[i] & 0x0Fu] ^ ep.hi[src[i] >> 4u]);
            out = static_cast<uint8_t>(out | static_cast<uint8_t>(prod ^ cmp[i]));
        }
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

    static void xor_accum_multi(uint8_t* __restrict dst,
                                const uint8_t* const* __restrict srcs,
                                uint32_t count,
                                size_t nbytes,
                                bool first_batch) noexcept {
        if (nbytes == 0u) return;
        if (count == 0u) {
            if (first_batch) std::memset(dst, 0, nbytes);
            return;
        }
        const uint8x16_t z = vdupq_n_u8(0u);
        if (nbytes == 64u) {
            uint8x16_t a0 = first_batch ? z : vld1q_u8(dst);
            uint8x16_t a1 = first_batch ? z : vld1q_u8(dst + 16u);
            uint8x16_t a2 = first_batch ? z : vld1q_u8(dst + 32u);
            uint8x16_t a3 = first_batch ? z : vld1q_u8(dst + 48u);
            uint32_t j = 0u;
            for (; count - j >= 2u; j += 2u) {
                const uint8_t* p0 = srcs[j];
                const uint8_t* p1 = srcs[j + 1u];
                a0 = neon_xor3(a0, vld1q_u8(p0), vld1q_u8(p1));
                a1 = neon_xor3(a1, vld1q_u8(p0 + 16u), vld1q_u8(p1 + 16u));
                a2 = neon_xor3(a2, vld1q_u8(p0 + 32u), vld1q_u8(p1 + 32u));
                a3 = neon_xor3(a3, vld1q_u8(p0 + 48u), vld1q_u8(p1 + 48u));
            }
            if (j < count) {
                const uint8_t* p0 = srcs[j];
                a0 = veorq_u8(a0, vld1q_u8(p0));
                a1 = veorq_u8(a1, vld1q_u8(p0 + 16u));
                a2 = veorq_u8(a2, vld1q_u8(p0 + 32u));
                a3 = veorq_u8(a3, vld1q_u8(p0 + 48u));
            }
            vst1q_u8(dst, a0);
            vst1q_u8(dst + 16u, a1);
            vst1q_u8(dst + 32u, a2);
            vst1q_u8(dst + 48u, a3);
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
            for (; nbytes - pos >= 64u; pos += 64u) {
                uint8x16_t a0 = fb ? vld1q_u8(s0 + pos) : veorq_u8(vld1q_u8(dst + pos), vld1q_u8(s0 + pos));
                uint8x16_t a1 = fb ? vld1q_u8(s0 + pos + 16u) : veorq_u8(vld1q_u8(dst + pos + 16u), vld1q_u8(s0 + pos + 16u));
                uint8x16_t a2 = fb ? vld1q_u8(s0 + pos + 32u) : veorq_u8(vld1q_u8(dst + pos + 32u), vld1q_u8(s0 + pos + 32u));
                uint8x16_t a3 = fb ? vld1q_u8(s0 + pos + 48u) : veorq_u8(vld1q_u8(dst + pos + 48u), vld1q_u8(s0 + pos + 48u));
                a0 = neon_xor3(a0, vld1q_u8(s1 + pos), vld1q_u8(s2 + pos));
                a1 = neon_xor3(a1, vld1q_u8(s1 + pos + 16u), vld1q_u8(s2 + pos + 16u));
                a2 = neon_xor3(a2, vld1q_u8(s1 + pos + 32u), vld1q_u8(s2 + pos + 32u));
                a3 = neon_xor3(a3, vld1q_u8(s1 + pos + 48u), vld1q_u8(s2 + pos + 48u));
                vst1q_u8(dst + pos, veorq_u8(a0, vld1q_u8(s3 + pos)));
                vst1q_u8(dst + pos + 16u, veorq_u8(a1, vld1q_u8(s3 + pos + 16u)));
                vst1q_u8(dst + pos + 32u, veorq_u8(a2, vld1q_u8(s3 + pos + 32u)));
                vst1q_u8(dst + pos + 48u, veorq_u8(a3, vld1q_u8(s3 + pos + 48u)));
            }
            for (; nbytes - pos >= 16u; pos += 16u) {
                uint8x16_t a0 = fb ? z : vld1q_u8(dst + pos);
                a0 = neon_xor3(a0, vld1q_u8(s0 + pos), vld1q_u8(s1 + pos));
                a0 = neon_xor3(a0, vld1q_u8(s2 + pos), vld1q_u8(s3 + pos));
                vst1q_u8(dst + pos, a0);
            }
            for (; pos < nbytes; ++pos) {
                const uint8_t b = fb ? uint8_t{0u} : dst[pos];
                dst[pos] = static_cast<uint8_t>(b ^ s0[pos] ^ s1[pos] ^ s2[pos] ^ s3[pos]);
            }
        }
        if (jb < count) {
            const bool fb = first_batch && (jb == 0u);
            size_t pos = 0u;
            for (; nbytes - pos >= 16u; pos += 16u) {
                uint8x16_t a0 = fb ? z : vld1q_u8(dst + pos);
                for (uint32_t j = jb; j < count; ++j) {
                    a0 = veorq_u8(a0, vld1q_u8(srcs[j] + pos));
                }
                vst1q_u8(dst + pos, a0);
            }
            for (; pos < nbytes; ++pos) {
                uint8_t acc = fb ? uint8_t{0u} : dst[pos];
                for (uint32_t j = jb; j < count; ++j) acc ^= srcs[j][pos];
                dst[pos] = acc;
            }
        }
    }

    // ========================================================================
    // Portable NEON (AArch64 + ARMv7) FWHT mod 65535 (XFER-14)
    // ========================================================================

    static CHEETAH_FORCE_INLINE uint16x8_t neon_canon_mod65535(
        uint16x8_t x, uint16x8_t all_ones) noexcept {
        return vbicq_u16(x, vceqq_u16(x, all_ones));
    }

    static CHEETAH_FORCE_INLINE uint16x8_t neon_add_mod65535(
        uint16x8_t a, uint16x8_t b, uint16x8_t all_ones) noexcept {
        const uint16x8_t sum = vaddq_u16(a, b);
        const uint16x8_t sat = vqaddq_u16(a, b);
        const uint16x8_t ge_65535 = vceqq_u16(sat, all_ones);
        return vsubq_u16(sum, ge_65535);
    }

    static CHEETAH_FORCE_INLINE void neon_fwht_bfly(
        uint16x8_t& a, uint16x8_t& b, uint16x8_t all_ones) noexcept {
        const uint16x8_t nb = vmvnq_u16(b);
        const uint16x8_t s = neon_add_mod65535(a, b, all_ones);
        const uint16x8_t d = neon_add_mod65535(a, nb, all_ones);
        a = s;
        b = d;
    }

    CHEETAH_NOINLINE static void fwht_stages_from_16(uint16_t* data, uint32_t n,
                                                     uint32_t start_dist,
                                                     uint16x8_t all_ones) noexcept {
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
                for (uint32_t j = 0u; j < d1; j += 8u) {
                    uint16x8_t a = vld1q_u16(p0 + j);
                    uint16x8_t b = vld1q_u16(p1 + j);
                    uint16x8_t c = vld1q_u16(p2 + j);
                    uint16x8_t d = vld1q_u16(p3 + j);
                    neon_fwht_bfly(a, b, all_ones);
                    neon_fwht_bfly(c, d, all_ones);
                    neon_fwht_bfly(a, c, all_ones);
                    neon_fwht_bfly(b, d, all_ones);
                    vst1q_u16(p0 + j, a);
                    vst1q_u16(p1 + j, b);
                    vst1q_u16(p2 + j, c);
                    vst1q_u16(p3 + j, d);
                }
            }
        }
        for (; dist < n; dist <<= 1u) {
            const uint32_t step = dist << 1u;
            for (uint32_t base = 0u; base < n; base += step) {
                uint16_t* pa = data + base;
                uint16_t* pb = pa + dist;
                for (uint32_t j = 0u; j < dist; j += 16u) {
                    uint16x8_t a0 = vld1q_u16(pa + j);
                    uint16x8_t b0 = vld1q_u16(pb + j);
                    uint16x8_t a1 = vld1q_u16(pa + j + 8u);
                    uint16x8_t b1 = vld1q_u16(pb + j + 8u);
                    neon_fwht_bfly(a0, b0, all_ones);
                    neon_fwht_bfly(a1, b1, all_ones);
                    vst1q_u16(pa + j, a0);
                    vst1q_u16(pb + j, b0);
                    vst1q_u16(pa + j + 8u, a1);
                    vst1q_u16(pb + j + 8u, b1);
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
            for (uint32_t dist = 1u; dist < n; dist <<= 1u) {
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
            }
            return;
        }
        const uint16x8_t all_ones = vdupq_n_u16(0xFFFFu);
#if defined(CHEETAH_BASELINE_ARMV80_ONLY) && !defined(CHEETAH_NEON_PMULL64_TIER)
        // Fit FWHT tile (2048 * 2B = 4 KiB + working regs/tables) comfortably inside Cortex-A53/A72 32 KiB L1d
        constexpr uint32_t kFwhtTileCap = 2048u;
#else
        constexpr uint32_t kFwhtTileCap = 4096u;
#endif
        const uint32_t tile_n = (n < kFwhtTileCap) ? n : kFwhtTileCap;
        for (uint32_t t_base = 0u; t_base < n; t_base += tile_n) {
            uint16_t* tile = data + t_base;
            for (uint32_t base = 0u; base < tile_n; base += 16u) {
                uint16x8_t v0 = neon_canon_mod65535(vld1q_u16(tile + base), all_ones);
                uint16x8_t v1 = neon_canon_mod65535(vld1q_u16(tile + base + 8u), all_ones);
                uint16x8x2_t u = vuzpq_u16(v0, v1);
                neon_fwht_bfly(u.val[0], u.val[1], all_ones);
                u = vuzpq_u16(u.val[0], u.val[1]);
                neon_fwht_bfly(u.val[0], u.val[1], all_ones);
                u = vuzpq_u16(u.val[0], u.val[1]);
                neon_fwht_bfly(u.val[0], u.val[1], all_ones);
                u = vuzpq_u16(u.val[0], u.val[1]);
                neon_fwht_bfly(u.val[0], u.val[1], all_ones);
                vst1q_u16(tile + base, u.val[0]);
                vst1q_u16(tile + base + 8u, u.val[1]);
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
        const uint16x8_t all_ones = vdupq_n_u16(0xFFFFu);
        uint32_t i = 0u;
        for (; n - i >= 8u; i += 8u) {
            const uint16x8_t a = vld1q_u16(dst + i);
            const uint16x8_t b = vld1q_u16(ker + i);
            const uint32x4_t p_lo = vmull_u16(vget_low_u16(a), vget_low_u16(b));
            const uint32x4_t p_hi = vmull_u16(vget_high_u16(a), vget_high_u16(b));
            const uint16x8_t lo = vcombine_u16(vmovn_u32(p_lo), vmovn_u32(p_hi));
            const uint16x8_t hi = vcombine_u16(vshrn_n_u32(p_lo, 16), vshrn_n_u32(p_hi, 16));
            vst1q_u16(dst + i, neon_add_mod65535(lo, hi, all_ones));
        }
        for (; i < n; ++i) {
            const uint32_t p = static_cast<uint32_t>(dst[i]) * static_cast<uint32_t>(ker[i]);
            uint32_t r = (p & 65535u) + (p >> 16u);
            r = (r & 65535u) + (r >> 16u);
            if (r >= 65535u) r -= 65535u;
            dst[i] = static_cast<uint16_t>(r);
        }
    }

    static CHEETAH_FORCE_INLINE int32x4_t neon_fwht4_i32(int32x4_t v,
                                                         uint32x4_t mask_odd,
                                                         uint32x4_t mask_hi2) noexcept {
        int32x4_t sw = vrev64q_s32(v);
        v = vbslq_s32(mask_odd, vsubq_s32(sw, v), vaddq_s32(v, sw));
        sw = vextq_s32(v, v, 2);
        v = vbslq_s32(mask_hi2, vsubq_s32(sw, v), vaddq_s32(v, sw));
        return v;
    }

    CHEETAH_NOINLINE static void eval_locator_logs_gf8(const uint8_t* __restrict erased_parent,
                                                       const int32_t* __restrict fwht_log_g32,
                                                       uint32_t n_par,
                                                       uint32_t n_dim,
                                                       uint8_t* __restrict out_logs) noexcept {
        if (n_par == 0u || n_par > 256u || (n_par & (n_par - 1u)) != 0u) return;
        if (n_par < 4u) {
            int32_t f_buf[4];
            int32_t* f = f_buf;
#if defined(__GNUC__) || defined(__clang__)
            __asm__ volatile("" : "+r"(f));
#endif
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
        alignas(16) int32_t f_buf[256];
        int32_t* f = f_buf;
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" : "+r"(f));
#endif
        static constexpr uint32_t kMaskOdd[4] = {0u, 0xFFFFFFFFu, 0u, 0xFFFFFFFFu};
        static constexpr uint32_t kMaskHi2[4] = {0u, 0u, 0xFFFFFFFFu, 0xFFFFFFFFu};
        const uint32x4_t mask_odd = vld1q_u32(kMaskOdd);
        const uint32x4_t mask_hi2 = vld1q_u32(kMaskHi2);
        for (uint32_t i = 0u; i < n_par; i += 4u) {
            uint8x8_t b8 = vdup_n_u8(0u);
            b8 = vld1_lane_u8(erased_parent + i + 0u, b8, 0);
            b8 = vld1_lane_u8(erased_parent + i + 1u, b8, 1);
            b8 = vld1_lane_u8(erased_parent + i + 2u, b8, 2);
            b8 = vld1_lane_u8(erased_parent + i + 3u, b8, 3);
            const uint8x8_t nz8 = vshr_n_u8(vcgt_u8(b8, vdup_n_u8(0u)), 7);
            const int32x4_t tv = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(nz8))));
            vst1q_s32(f + i, neon_fwht4_i32(tv, mask_odd, mask_hi2));
        }
        for (uint32_t len = 4u; len < n_par; len <<= 1u) {
            const uint32_t step = len << 1u;
            for (uint32_t i = 0u; i < n_par; i += step) {
                for (uint32_t j = 0u; j < len; j += 4u) {
                    const int32x4_t u = vld1q_s32(f + i + j);
                    const int32x4_t w = vld1q_s32(f + i + j + len);
                    vst1q_s32(f + i + j, vaddq_s32(u, w));
                    vst1q_s32(f + i + j + len, vsubq_s32(u, w));
                }
            }
        }
        for (uint32_t i = 0u; i < n_par; i += 4u) {
            const int32x4_t u = vld1q_s32(f + i);
            const int32x4_t g = vld1q_s32(fwht_log_g32 + i);
            vst1q_s32(f + i, neon_fwht4_i32(vmulq_s32(u, g), mask_odd, mask_hi2));
        }
        for (uint32_t len = 4u; len < n_par; len <<= 1u) {
            const uint32_t step = len << 1u;
            for (uint32_t i = 0u; i < n_par; i += step) {
                for (uint32_t j = 0u; j < len; j += 4u) {
                    const int32x4_t u = vld1q_s32(f + i + j);
                    const int32x4_t w = vld1q_s32(f + i + j + len);
                    vst1q_s32(f + i + j, vaddq_s32(u, w));
                    vst1q_s32(f + i + j + len, vsubq_s32(u, w));
                }
            }
        }
        const int32x4_t neg_shift = vdupq_n_s32(-static_cast<int32_t>(n_dim));
        const uint32x4_t v255 = vdupq_n_u32(255u);
        for (uint32_t i = 0u; i < n_par; i += 4u) {
            uint32x4_t v = vreinterpretq_u32_s32(vshlq_s32(vld1q_s32(f + i), neg_shift));
            v = vaddq_u32(vandq_u32(v, v255), vshrq_n_u32(v, 8));
            v = vaddq_u32(vandq_u32(v, v255), vshrq_n_u32(v, 8));
            v = vbicq_u32(v, vceqq_u32(v, v255));
            const uint16x4_t p16 = vmovn_u32(v);
            const uint8x8_t p8 = vmovn_u16(vcombine_u16(p16, p16));
            const uint32_t packed = vget_lane_u32(vreinterpret_u32_u8(p8), 0);
            std::memcpy(out_logs + i, &packed, 4u);
        }
    }

#if defined(__aarch64__) || defined(_M_ARM64)
    // ========================================================================
    // AArch64 1-Pass Register-Resident GF(2^8) Radix-8 & Pointer-Fused Radix-4
    // ========================================================================

    static CHEETAH_FORCE_INLINE void neon_sched_barrier2(uint8x16_t& a, uint8x16_t& b) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" : "+w"(a), "+w"(b));
#else
        (void)a; (void)b;
#endif
    }

    static CHEETAH_FORCE_INLINE void neon_sched_barrier4(uint8x16_t& a, uint8x16_t& b,
                                                         uint8x16_t& c, uint8x16_t& d) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" : "+w"(a), "+w"(b), "+w"(c), "+w"(d));
#else
        (void)a; (void)b; (void)c; (void)d;
#endif
    }

    static CHEETAH_FORCE_INLINE const NibblePair* neon_pin_tbl_ptr(const NibblePair* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" : "+r"(p));
#endif
        return p;
    }

    CHEETAH_NOINLINE_NOVEC static void neon_gf8_r8_inv_tail_scalar(
        uint8_t* dst_base, const uint8_t* src_base, size_t row_step,
        const uint8_t* tw7, size_t pos, size_t bytes, bool xor_acc) noexcept {
        const NibblePair* tbl = kNibblePairTbl.entry;
        auto mul8 = [&](uint8_t x, uint8_t c) noexcept -> uint8_t {
            return static_cast<uint8_t>(tbl[c].lo[x & 0x0Fu] ^ tbl[c].hi[x >> 4u]);
        };
        for (; pos < bytes; ++pos) {
            uint8_t a0 = src_base[0u * row_step + pos];
            uint8_t a1 = src_base[1u * row_step + pos];
            uint8_t a2 = src_base[2u * row_step + pos];
            uint8_t a3 = src_base[3u * row_step + pos];
            uint8_t a4 = src_base[4u * row_step + pos];
            uint8_t a5 = src_base[5u * row_step + pos];
            uint8_t a6 = src_base[6u * row_step + pos];
            uint8_t a7 = src_base[7u * row_step + pos];
            a1 ^= a0; if (tw7[3] != 0u) a0 ^= mul8(a1, tw7[3]);
            a3 ^= a2; if (tw7[4] != 0u) a2 ^= mul8(a3, tw7[4]);
            a5 ^= a4; if (tw7[5] != 0u) a4 ^= mul8(a5, tw7[5]);
            a7 ^= a6; if (tw7[6] != 0u) a6 ^= mul8(a7, tw7[6]);
            a2 ^= a0; a3 ^= a1;
            if (tw7[1] != 0u) { a0 ^= mul8(a2, tw7[1]); a1 ^= mul8(a3, tw7[1]); }
            a6 ^= a4; a7 ^= a5;
            if (tw7[2] != 0u) { a4 ^= mul8(a6, tw7[2]); a5 ^= mul8(a7, tw7[2]); }
            a4 ^= a0; a5 ^= a1; a6 ^= a2; a7 ^= a3;
            if (tw7[0] != 0u) {
                a0 ^= mul8(a4, tw7[0]); a1 ^= mul8(a5, tw7[0]);
                a2 ^= mul8(a6, tw7[0]); a3 ^= mul8(a7, tw7[0]);
            }
            const uint8_t vals[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
            if (xor_acc) {
                for (size_t r = 0u; r < 8u; ++r) dst_base[r * row_step + pos] ^= vals[r];
            } else {
                for (size_t r = 0u; r < 8u; ++r) dst_base[r * row_step + pos] = vals[r];
            }
        }
    }

    CHEETAH_NOINLINE_NOVEC static void neon_gf8_r8_fwd_tail_scalar(
        uint8_t* dst_base, const uint8_t* src_base, size_t row_step,
        const uint8_t* tw7, size_t pos, size_t bytes) noexcept {
        const NibblePair* tbl = kNibblePairTbl.entry;
        auto mul8 = [&](uint8_t x, uint8_t c) noexcept -> uint8_t {
            return static_cast<uint8_t>(tbl[c].lo[x & 0x0Fu] ^ tbl[c].hi[x >> 4u]);
        };
        for (; pos < bytes; ++pos) {
            uint8_t a0 = src_base[0u * row_step + pos];
            uint8_t a1 = src_base[1u * row_step + pos];
            uint8_t a2 = src_base[2u * row_step + pos];
            uint8_t a3 = src_base[3u * row_step + pos];
            uint8_t a4 = src_base[4u * row_step + pos];
            uint8_t a5 = src_base[5u * row_step + pos];
            uint8_t a6 = src_base[6u * row_step + pos];
            uint8_t a7 = src_base[7u * row_step + pos];
            if (tw7[0] != 0u) {
                a0 ^= mul8(a4, tw7[0]); a1 ^= mul8(a5, tw7[0]);
                a2 ^= mul8(a6, tw7[0]); a3 ^= mul8(a7, tw7[0]);
            }
            a4 ^= a0; a5 ^= a1; a6 ^= a2; a7 ^= a3;
            if (tw7[1] != 0u) { a0 ^= mul8(a2, tw7[1]); a1 ^= mul8(a3, tw7[1]); }
            a2 ^= a0; a3 ^= a1;
            if (tw7[2] != 0u) { a4 ^= mul8(a6, tw7[2]); a5 ^= mul8(a7, tw7[2]); }
            a6 ^= a4; a7 ^= a5;
            if (tw7[3] != 0u) a0 ^= mul8(a1, tw7[3]);
            a1 ^= a0;
            if (tw7[4] != 0u) a2 ^= mul8(a3, tw7[4]);
            a3 ^= a2;
            if (tw7[5] != 0u) a4 ^= mul8(a5, tw7[5]);
            a5 ^= a4;
            if (tw7[6] != 0u) a6 ^= mul8(a7, tw7[6]);
            a7 ^= a6;
            dst_base[0u * row_step + pos] = a0; dst_base[1u * row_step + pos] = a1;
            dst_base[2u * row_step + pos] = a2; dst_base[3u * row_step + pos] = a3;
            dst_base[4u * row_step + pos] = a4; dst_base[5u * row_step + pos] = a5;
            dst_base[6u * row_step + pos] = a6; dst_base[7u * row_step + pos] = a7;
        }
    }

    template <bool Z0, bool XorAcc>
    CHEETAH_NOINLINE static void neon_gf8_r8_inv_impl(
        uint8_t* dst_base, const uint8_t* src_base, size_t row_step,
        const uint8_t* tw7, size_t bytes) noexcept {
        [[maybe_unused]] const NeonTbl l0 =
            Z0 ? NeonTbl{vdupq_n_u8(0u), vdupq_n_u8(0u)} : neon_load_lut(tw7[0]);
        const NeonTbl l1 = neon_load_lut(tw7[1]);
        const NeonTbl l2 = neon_load_lut(tw7[2]);
        const NeonTbl l3 = neon_load_lut(tw7[3]);
        const NeonTbl l4 = neon_load_lut(tw7[4]);
        const NeonTbl l5 = neon_load_lut(tw7[5]);
        const NeonTbl l6 = neon_load_lut(tw7[6]);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

        size_t pos = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; pos + 16u <= bytes; pos += 16u) {
            const uint8_t* sp = src_base + pos;
            uint8x16_t a0 = vld1q_u8(sp); sp += row_step;
            uint8x16_t a1 = vld1q_u8(sp); sp += row_step;
            uint8x16_t a2 = vld1q_u8(sp); sp += row_step;
            uint8x16_t a3 = vld1q_u8(sp); sp += row_step;
            uint8x16_t a4 = vld1q_u8(sp); sp += row_step;
            uint8x16_t a5 = vld1q_u8(sp); sp += row_step;
            uint8x16_t a6 = vld1q_u8(sp); sp += row_step;
            uint8x16_t a7 = vld1q_u8(sp);

            a1 = veorq_u8(a1, a0);
            a0 = neon_gf_mul_xor_vec(a0, a1, l3, mask_0f);
            neon_sched_barrier2(a0, a1);
            a3 = veorq_u8(a3, a2);
            a2 = neon_gf_mul_xor_vec(a2, a3, l4, mask_0f);
            neon_sched_barrier2(a2, a3);
            a5 = veorq_u8(a5, a4);
            a4 = neon_gf_mul_xor_vec(a4, a5, l5, mask_0f);
            neon_sched_barrier2(a4, a5);
            a7 = veorq_u8(a7, a6);
            a6 = neon_gf_mul_xor_vec(a6, a7, l6, mask_0f);
            neon_sched_barrier2(a6, a7);

            a2 = veorq_u8(a2, a0);
            a3 = veorq_u8(a3, a1);
            a0 = neon_gf_mul_xor_vec(a0, a2, l1, mask_0f);
            neon_sched_barrier2(a0, a2);
            a1 = neon_gf_mul_xor_vec(a1, a3, l1, mask_0f);
            neon_sched_barrier4(a0, a1, a2, a3);
            a6 = veorq_u8(a6, a4);
            a7 = veorq_u8(a7, a5);
            a4 = neon_gf_mul_xor_vec(a4, a6, l2, mask_0f);
            neon_sched_barrier2(a4, a6);
            a5 = neon_gf_mul_xor_vec(a5, a7, l2, mask_0f);
            neon_sched_barrier4(a4, a5, a6, a7);

            a4 = veorq_u8(a4, a0);
            a5 = veorq_u8(a5, a1);
            a6 = veorq_u8(a6, a2);
            a7 = veorq_u8(a7, a3);
            if constexpr (!Z0) {
                a0 = neon_gf_mul_xor_vec(a0, a4, l0, mask_0f);
                neon_sched_barrier2(a0, a4);
                a1 = neon_gf_mul_xor_vec(a1, a5, l0, mask_0f);
                neon_sched_barrier2(a1, a5);
                a2 = neon_gf_mul_xor_vec(a2, a6, l0, mask_0f);
                neon_sched_barrier2(a2, a6);
                a3 = neon_gf_mul_xor_vec(a3, a7, l0, mask_0f);
            }

            uint8_t* dp = dst_base + pos;
            if constexpr (XorAcc) {
                vst1q_u8(dp, veorq_u8(vld1q_u8(dp), a0)); dp += row_step;
                vst1q_u8(dp, veorq_u8(vld1q_u8(dp), a1)); dp += row_step;
                vst1q_u8(dp, veorq_u8(vld1q_u8(dp), a2)); dp += row_step;
                vst1q_u8(dp, veorq_u8(vld1q_u8(dp), a3)); dp += row_step;
                vst1q_u8(dp, veorq_u8(vld1q_u8(dp), a4)); dp += row_step;
                vst1q_u8(dp, veorq_u8(vld1q_u8(dp), a5)); dp += row_step;
                vst1q_u8(dp, veorq_u8(vld1q_u8(dp), a6)); dp += row_step;
                vst1q_u8(dp, veorq_u8(vld1q_u8(dp), a7));
            } else {
                vst1q_u8(dp, a0); dp += row_step;
                vst1q_u8(dp, a1); dp += row_step;
                vst1q_u8(dp, a2); dp += row_step;
                vst1q_u8(dp, a3); dp += row_step;
                vst1q_u8(dp, a4); dp += row_step;
                vst1q_u8(dp, a5); dp += row_step;
                vst1q_u8(dp, a6); dp += row_step;
                vst1q_u8(dp, a7);
            }
        }
        if (pos < bytes) {
            neon_gf8_r8_inv_tail_scalar(dst_base, src_base, row_step, tw7, pos, bytes, XorAcc);
        }
    }

    template <bool Z0>
    CHEETAH_NOINLINE static void neon_gf8_r8_fwd_impl(
        uint8_t* dst_base, const uint8_t* src_base, size_t row_step,
        const uint8_t* tw7, size_t bytes) noexcept {
        [[maybe_unused]] const NeonTbl l0 =
            Z0 ? NeonTbl{vdupq_n_u8(0u), vdupq_n_u8(0u)} : neon_load_lut(tw7[0]);
        const NeonTbl l1 = neon_load_lut(tw7[1]);
        const NeonTbl l2 = neon_load_lut(tw7[2]);
        const NeonTbl l3 = neon_load_lut(tw7[3]);
        const NeonTbl l4 = neon_load_lut(tw7[4]);
        const NeonTbl l5 = neon_load_lut(tw7[5]);
        const NeonTbl l6 = neon_load_lut(tw7[6]);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

        size_t pos = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; pos + 16u <= bytes; pos += 16u) {
            const uint8_t* sp = src_base + pos;
            uint8x16_t a0 = vld1q_u8(sp); sp += row_step;
            uint8x16_t a1 = vld1q_u8(sp); sp += row_step;
            uint8x16_t a2 = vld1q_u8(sp); sp += row_step;
            uint8x16_t a3 = vld1q_u8(sp); sp += row_step;
            uint8x16_t a4 = vld1q_u8(sp); sp += row_step;
            uint8x16_t a5 = vld1q_u8(sp); sp += row_step;
            uint8x16_t a6 = vld1q_u8(sp); sp += row_step;
            uint8x16_t a7 = vld1q_u8(sp);

            if constexpr (!Z0) {
                a0 = neon_gf_mul_xor_vec(a0, a4, l0, mask_0f);
                neon_sched_barrier2(a0, a4);
                a1 = neon_gf_mul_xor_vec(a1, a5, l0, mask_0f);
                neon_sched_barrier2(a1, a5);
                a2 = neon_gf_mul_xor_vec(a2, a6, l0, mask_0f);
                neon_sched_barrier2(a2, a6);
                a3 = neon_gf_mul_xor_vec(a3, a7, l0, mask_0f);
                neon_sched_barrier2(a3, a7);
            }
            a4 = veorq_u8(a4, a0);
            a5 = veorq_u8(a5, a1);
            a6 = veorq_u8(a6, a2);
            a7 = veorq_u8(a7, a3);

            a0 = neon_gf_mul_xor_vec(a0, a2, l1, mask_0f);
            neon_sched_barrier2(a0, a2);
            a1 = neon_gf_mul_xor_vec(a1, a3, l1, mask_0f);
            a2 = veorq_u8(a2, a0);
            a3 = veorq_u8(a3, a1);
            neon_sched_barrier4(a0, a1, a2, a3);
            a4 = neon_gf_mul_xor_vec(a4, a6, l2, mask_0f);
            neon_sched_barrier2(a4, a6);
            a5 = neon_gf_mul_xor_vec(a5, a7, l2, mask_0f);
            a6 = veorq_u8(a6, a4);
            a7 = veorq_u8(a7, a5);
            neon_sched_barrier4(a4, a5, a6, a7);

            a0 = neon_gf_mul_xor_vec(a0, a1, l3, mask_0f);
            a1 = veorq_u8(a1, a0);
            neon_sched_barrier2(a0, a1);
            a2 = neon_gf_mul_xor_vec(a2, a3, l4, mask_0f);
            a3 = veorq_u8(a3, a2);
            neon_sched_barrier2(a2, a3);
            a4 = neon_gf_mul_xor_vec(a4, a5, l5, mask_0f);
            a5 = veorq_u8(a5, a4);
            neon_sched_barrier2(a4, a5);
            a6 = neon_gf_mul_xor_vec(a6, a7, l6, mask_0f);
            a7 = veorq_u8(a7, a6);

            uint8_t* dp = dst_base + pos;
            vst1q_u8(dp, a0); dp += row_step;
            vst1q_u8(dp, a1); dp += row_step;
            vst1q_u8(dp, a2); dp += row_step;
            vst1q_u8(dp, a3); dp += row_step;
            vst1q_u8(dp, a4); dp += row_step;
            vst1q_u8(dp, a5); dp += row_step;
            vst1q_u8(dp, a6); dp += row_step;
            vst1q_u8(dp, a7);
        }
        if (pos < bytes) {
            neon_gf8_r8_fwd_tail_scalar(dst_base, src_base, row_step, tw7, pos, bytes);
        }
    }

    static void neon_gf8_r2_inv_oop(uint8_t* __restrict dx, uint8_t* __restrict dy,
                                    const uint8_t* __restrict sx, const uint8_t* __restrict sy,
                                    size_t nbytes, uint8_t w) noexcept {
        size_t i = 0u;
        if (w == 0u) {
            std::memcpy(dx, sx, nbytes);
            for (; i + 64u <= nbytes; i += 64u) {
                vst1q_u8(dy + i, veorq_u8(vld1q_u8(sx + i), vld1q_u8(sy + i)));
                vst1q_u8(dy + i + 16u, veorq_u8(vld1q_u8(sx + i + 16u), vld1q_u8(sy + i + 16u)));
                vst1q_u8(dy + i + 32u, veorq_u8(vld1q_u8(sx + i + 32u), vld1q_u8(sy + i + 32u)));
                vst1q_u8(dy + i + 48u, veorq_u8(vld1q_u8(sx + i + 48u), vld1q_u8(sy + i + 48u)));
            }
            for (; i + 16u <= nbytes; i += 16u) {
                vst1q_u8(dy + i, veorq_u8(vld1q_u8(sx + i), vld1q_u8(sy + i)));
            }
            for (; i < nbytes; ++i) dy[i] = static_cast<uint8_t>(sx[i] ^ sy[i]);
            return;
        }
        if (w == 1u) {
            std::memcpy(dx, sy, nbytes);
            for (; i + 64u <= nbytes; i += 64u) {
                vst1q_u8(dy + i, veorq_u8(vld1q_u8(sx + i), vld1q_u8(sy + i)));
                vst1q_u8(dy + i + 16u, veorq_u8(vld1q_u8(sx + i + 16u), vld1q_u8(sy + i + 16u)));
                vst1q_u8(dy + i + 32u, veorq_u8(vld1q_u8(sx + i + 32u), vld1q_u8(sy + i + 32u)));
                vst1q_u8(dy + i + 48u, veorq_u8(vld1q_u8(sx + i + 48u), vld1q_u8(sy + i + 48u)));
            }
            for (; i + 16u <= nbytes; i += 16u) {
                vst1q_u8(dy + i, veorq_u8(vld1q_u8(sx + i), vld1q_u8(sy + i)));
            }
            for (; i < nbytes; ++i) dy[i] = static_cast<uint8_t>(sx[i] ^ sy[i]);
            return;
        }
        const NeonTbl tbl = neon_load_lut(w);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; i + 32u <= nbytes; i += 32u) {
            const uint8x16_t a0 = vld1q_u8(sx + i), a1 = vld1q_u8(sx + i + 16u);
            const uint8x16_t ny0 = veorq_u8(a0, vld1q_u8(sy + i));
            const uint8x16_t ny1 = veorq_u8(a1, vld1q_u8(sy + i + 16u));
            vst1q_u8(dy + i, ny0); vst1q_u8(dy + i + 16u, ny1);
            vst1q_u8(dx + i, neon_gf_mul_xor_vec(a0, ny0, tbl, mask_0f));
            vst1q_u8(dx + i + 16u, neon_gf_mul_xor_vec(a1, ny1, tbl, mask_0f));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const uint8x16_t a0 = vld1q_u8(sx + i);
            const uint8x16_t ny0 = veorq_u8(a0, vld1q_u8(sy + i));
            vst1q_u8(dy + i, ny0);
            vst1q_u8(dx + i, neon_gf_mul_xor_vec(a0, ny0, tbl, mask_0f));
        }
        const NibblePair& ep = kNibblePairTbl.entry[w];
        for (; i < nbytes; ++i) {
            const uint8_t a = sx[i], ny = static_cast<uint8_t>(a ^ sy[i]);
            dy[i] = ny;
            dx[i] = static_cast<uint8_t>(a ^ ep.lo[ny & 0x0Fu] ^ ep.hi[ny >> 4u]);
        }
    }

    static void gf8_r8_fwd(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
        // 8-stream in-place transform fits 8-way 1 MiB L2 up to 64 KiB stride; only when row_step
        // is a multiple of 128 KiB (1 way of 8-way L2) do 8 streams alias onto one L2 set.
        if ((row_step & size_t{131071u}) == 0u && row_step != 0u) {
            uint8_t* p0 = base;
            uint8_t* p1 = base + row_step;
            uint8_t* p2 = base + 2u * row_step;
            uint8_t* p3 = base + 3u * row_step;
            uint8_t* p4 = base + 4u * row_step;
            uint8_t* p5 = base + 5u * row_step;
            uint8_t* p6 = base + 6u * row_step;
            uint8_t* p7 = base + 7u * row_step;
            constexpr size_t kStrip = 512u;
            for (size_t off = 0u; off < bytes; off += kStrip) {
                const size_t chunk = (bytes - off < kStrip) ? (bytes - off) : kStrip;
                gf8_r4_fwd(p0 + off, p2 + off, p4 + off, p6 + off, chunk, tw7[0], tw7[1], tw7[2]);
                gf8_r4_fwd(p1 + off, p3 + off, p5 + off, p7 + off, chunk, tw7[0], tw7[1], tw7[2]);
                gf8_r2_fwd(p0 + off, p1 + off, chunk, tw7[3]);
                gf8_r2_fwd(p2 + off, p3 + off, chunk, tw7[4]);
                gf8_r2_fwd(p4 + off, p5 + off, chunk, tw7[5]);
                gf8_r2_fwd(p6 + off, p7 + off, chunk, tw7[6]);
            }
            return;
        }
        if (tw7[0] == 0u) neon_gf8_r8_fwd_impl<true>(base, base, row_step, tw7, bytes);
        else neon_gf8_r8_fwd_impl<false>(base, base, row_step, tw7, bytes);
    }

    static void gf8_r8_inv(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
        if ((row_step & size_t{131071u}) == 0u && row_step != 0u) {
            uint8_t* p0 = base;
            uint8_t* p1 = base + row_step;
            uint8_t* p2 = base + 2u * row_step;
            uint8_t* p3 = base + 3u * row_step;
            uint8_t* p4 = base + 4u * row_step;
            uint8_t* p5 = base + 5u * row_step;
            uint8_t* p6 = base + 6u * row_step;
            uint8_t* p7 = base + 7u * row_step;
            constexpr size_t kStrip = 512u;
            for (size_t off = 0u; off < bytes; off += kStrip) {
                const size_t chunk = (bytes - off < kStrip) ? (bytes - off) : kStrip;
                gf8_r2_inv(p0 + off, p1 + off, chunk, tw7[3]);
                gf8_r2_inv(p2 + off, p3 + off, chunk, tw7[4]);
                gf8_r2_inv(p4 + off, p5 + off, chunk, tw7[5]);
                gf8_r2_inv(p6 + off, p7 + off, chunk, tw7[6]);
                gf8_r4_inv(p0 + off, p2 + off, p4 + off, p6 + off, chunk, tw7[0], tw7[1], tw7[2]);
                gf8_r4_inv(p1 + off, p3 + off, p5 + off, p7 + off, chunk, tw7[0], tw7[1], tw7[2]);
            }
            return;
        }
        if (tw7[0] == 0u) neon_gf8_r8_inv_impl<true, false>(base, base, row_step, tw7, bytes);
        else neon_gf8_r8_inv_impl<false, false>(base, base, row_step, tw7, bytes);
    }

    static void gf8_r8_fwd_oop(uint8_t* dst_base, const uint8_t* src_base, size_t row_step,
                               const uint8_t* tw7, size_t bytes) noexcept {
        if (tw7[0] == 0u) neon_gf8_r8_fwd_impl<true>(dst_base, src_base, row_step, tw7, bytes);
        else neon_gf8_r8_fwd_impl<false>(dst_base, src_base, row_step, tw7, bytes);
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void neon_gf8_r4_inv_xor_acc_strided_t(
        uint8_t* __restrict acc_base, size_t acc_step,
        const uint8_t* __restrict tmp_base, size_t tmp_step,
        size_t bytes, uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        [[maybe_unused]] const NeonTbl l02 =
            Z02 ? NeonTbl{vdupq_n_u8(0u), vdupq_n_u8(0u)} : neon_load_lut(tw02);
        [[maybe_unused]] const NeonTbl l01 =
            Z01 ? NeonTbl{vdupq_n_u8(0u), vdupq_n_u8(0u)} : neon_load_lut(tw01);
        const NeonTbl l23 = neon_load_lut(tw23);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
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
            uint8x16_t a0 = vld1q_u8(s0 + i), b0 = vld1q_u8(s0 + i + 16u);
            uint8x16_t a1 = vld1q_u8(s1 + i), b1 = vld1q_u8(s1 + i + 16u);
            uint8x16_t a2 = vld1q_u8(s2 + i), b2 = vld1q_u8(s2 + i + 16u);
            uint8x16_t a3 = vld1q_u8(s3 + i), b3 = vld1q_u8(s3 + i + 16u);
            a1 = veorq_u8(a1, a0); b1 = veorq_u8(b1, b0);
            if constexpr (!Z01) {
                a0 = neon_gf_mul_xor_vec(a0, a1, l01, mask_0f);
                b0 = neon_gf_mul_xor_vec(b0, b1, l01, mask_0f);
            }
            a3 = veorq_u8(a3, a2); b3 = veorq_u8(b3, b2);
            a2 = neon_gf_mul_xor_vec(a2, a3, l23, mask_0f);
            b2 = neon_gf_mul_xor_vec(b2, b3, l23, mask_0f);
            a2 = veorq_u8(a2, a0); b2 = veorq_u8(b2, b0);
            a3 = veorq_u8(a3, a1); b3 = veorq_u8(b3, b1);
            if constexpr (!Z02) {
                a0 = neon_gf_mul_xor_vec(a0, a2, l02, mask_0f);
                b0 = neon_gf_mul_xor_vec(b0, b2, l02, mask_0f);
                a1 = neon_gf_mul_xor_vec(a1, a3, l02, mask_0f);
                b1 = neon_gf_mul_xor_vec(b1, b3, l02, mask_0f);
            }
            vst1q_u8(d0 + i, veorq_u8(vld1q_u8(d0 + i), a0));
            vst1q_u8(d0 + i + 16u, veorq_u8(vld1q_u8(d0 + i + 16u), b0));
            vst1q_u8(d1 + i, veorq_u8(vld1q_u8(d1 + i), a1));
            vst1q_u8(d1 + i + 16u, veorq_u8(vld1q_u8(d1 + i + 16u), b1));
            vst1q_u8(d2 + i, veorq_u8(vld1q_u8(d2 + i), a2));
            vst1q_u8(d2 + i + 16u, veorq_u8(vld1q_u8(d2 + i + 16u), b2));
            vst1q_u8(d3 + i, veorq_u8(vld1q_u8(d3 + i), a3));
            vst1q_u8(d3 + i + 16u, veorq_u8(vld1q_u8(d3 + i + 16u), b3));
        }
        for (; i + 16u <= bytes; i += 16u) {
            uint8x16_t a0 = vld1q_u8(s0 + i);
            uint8x16_t a1 = vld1q_u8(s1 + i);
            uint8x16_t a2 = vld1q_u8(s2 + i);
            uint8x16_t a3 = vld1q_u8(s3 + i);
            a1 = veorq_u8(a1, a0);
            if constexpr (!Z01) a0 = neon_gf_mul_xor_vec(a0, a1, l01, mask_0f);
            a3 = veorq_u8(a3, a2);
            a2 = neon_gf_mul_xor_vec(a2, a3, l23, mask_0f);
            a2 = veorq_u8(a2, a0);
            a3 = veorq_u8(a3, a1);
            if constexpr (!Z02) {
                a0 = neon_gf_mul_xor_vec(a0, a2, l02, mask_0f);
                a1 = neon_gf_mul_xor_vec(a1, a3, l02, mask_0f);
            }
            vst1q_u8(d0 + i, veorq_u8(vld1q_u8(d0 + i), a0));
            vst1q_u8(d1 + i, veorq_u8(vld1q_u8(d1 + i), a1));
            vst1q_u8(d2 + i, veorq_u8(vld1q_u8(d2 + i), a2));
            vst1q_u8(d3 + i, veorq_u8(vld1q_u8(d3 + i), a3));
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
            if (tw01 == 0u) neon_gf8_r4_inv_xor_acc_strided_t<true, true>(acc_base, acc_step, tmp_base, tmp_step, bytes, 0u, 0u, tw23);
            else neon_gf8_r4_inv_xor_acc_strided_t<true, false>(acc_base, acc_step, tmp_base, tmp_step, bytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) neon_gf8_r4_inv_xor_acc_strided_t<false, true>(acc_base, acc_step, tmp_base, tmp_step, bytes, tw02, 0u, tw23);
            else neon_gf8_r4_inv_xor_acc_strided_t<false, false>(acc_base, acc_step, tmp_base, tmp_step, bytes, tw02, tw01, tw23);
        }
    }

    static void gf8_r4_inv_xor_acc(uint8_t* __restrict acc_base, const uint8_t* __restrict tmp_base,
                                   size_t row_step, uint8_t tw02, uint8_t tw01, uint8_t tw23,
                                   size_t bytes) noexcept {
        gf8_r4_inv_xor_acc_strided(acc_base, row_step, tmp_base, row_step, tw02, tw01, tw23, bytes);
    }

    CHEETAH_NOINLINE static void neon_gf8_r8_inv_xor_acc_aliased(
        uint8_t* acc_base, const uint8_t* tmp_base, size_t row_step,
        const uint8_t* tw7, size_t bytes) noexcept {
        constexpr size_t kStrip = 256u;
        alignas(64) uint8_t buf[8u * kStrip];
        for (size_t off = 0u; off < bytes; off += kStrip) {
            const size_t chunk = (bytes - off < kStrip) ? (bytes - off) : kStrip;
            neon_gf8_r2_inv_oop(buf + 0u * kStrip, buf + 1u * kStrip,
                                tmp_base + 0u * row_step + off, tmp_base + 1u * row_step + off, chunk, tw7[3]);
            neon_gf8_r2_inv_oop(buf + 2u * kStrip, buf + 3u * kStrip,
                                tmp_base + 2u * row_step + off, tmp_base + 3u * row_step + off, chunk, tw7[4]);
            neon_gf8_r2_inv_oop(buf + 4u * kStrip, buf + 5u * kStrip,
                                tmp_base + 4u * row_step + off, tmp_base + 5u * row_step + off, chunk, tw7[5]);
            neon_gf8_r2_inv_oop(buf + 6u * kStrip, buf + 7u * kStrip,
                                tmp_base + 6u * row_step + off, tmp_base + 7u * row_step + off, chunk, tw7[6]);
            gf8_r4_inv_xor_acc_strided(acc_base + 0u * row_step + off, 2u * row_step,
                                       buf + 0u * kStrip, 2u * kStrip, tw7[0], tw7[1], tw7[2], chunk);
            gf8_r4_inv_xor_acc_strided(acc_base + 1u * row_step + off, 2u * row_step,
                                       buf + 1u * kStrip, 2u * kStrip, tw7[0], tw7[1], tw7[2], chunk);
        }
    }

    static void gf8_r8_inv_xor_acc(uint8_t* acc_base, const uint8_t* tmp_base, size_t row_step,
                                   const uint8_t* tw7, size_t bytes) noexcept {
        // 16-stream RMW (8 tmp rows + 8 acc rows): when row_step is a multiple of 16 KiB,
        // 16 streams alias onto the same 4-way L1d and 8-way L2 cache sets; staging 256B strips
        // through L1d (2 KiB stack) keeps active aliased streams <= 4.
        if ((row_step & size_t{16383u}) == 0u && row_step != 0u) {
            neon_gf8_r8_inv_xor_acc_aliased(acc_base, tmp_base, row_step, tw7, bytes);
            return;
        }
        if (tw7[0] == 0u) neon_gf8_r8_inv_impl<true, true>(acc_base, tmp_base, row_step, tw7, bytes);
        else neon_gf8_r8_inv_impl<false, true>(acc_base, tmp_base, row_step, tw7, bytes);
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void neon_gf8_r4_inv_from_ptrs_t(
        uint8_t* __restrict dst_base, size_t dst_row_step,
        const uint8_t* const s[4], size_t src_off, size_t bytes,
        uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        [[maybe_unused]] const NeonTbl l02 =
            Z02 ? NeonTbl{vdupq_n_u8(0u), vdupq_n_u8(0u)} : neon_load_lut(tw02);
        [[maybe_unused]] const NeonTbl l01 =
            Z01 ? NeonTbl{vdupq_n_u8(0u), vdupq_n_u8(0u)} : neon_load_lut(tw01);
        const NeonTbl l23 = neon_load_lut(tw23);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        alignas(16) static constexpr uint8_t kZero16[16]{};
        const uint8_t* s0 = s[0] ? (s[0] + src_off) : nullptr;
        const uint8_t* s1 = s[1] ? (s[1] + src_off) : nullptr;
        const uint8_t* s2 = s[2] ? (s[2] + src_off) : nullptr;
        const uint8_t* s3 = s[3] ? (s[3] + src_off) : nullptr;
        const size_t m0 = s0 ? ~size_t{0} : size_t{0};
        const size_t m1 = s1 ? ~size_t{0} : size_t{0};
        const size_t m2 = s2 ? ~size_t{0} : size_t{0};
        const size_t m3 = s3 ? ~size_t{0} : size_t{0};
        const uint8_t* b0 = s0 ? s0 : kZero16;
        const uint8_t* b1 = s1 ? s1 : kZero16;
        const uint8_t* b2 = s2 ? s2 : kZero16;
        const uint8_t* b3 = s3 ? s3 : kZero16;
        uint8_t* p0 = dst_base;
        uint8_t* p1 = dst_base + dst_row_step;
        uint8_t* p2 = dst_base + 2u * dst_row_step;
        uint8_t* p3 = dst_base + 3u * dst_row_step;
        size_t i = 0u;
        if (s0 && s1 && s2 && s3) {
            for (; i + 32u <= bytes; i += 32u) {
                uint8x16_t a0 = vld1q_u8(s0 + i), b0_v = vld1q_u8(s0 + i + 16u);
                uint8x16_t a1 = vld1q_u8(s1 + i), b1_v = vld1q_u8(s1 + i + 16u);
                uint8x16_t a2 = vld1q_u8(s2 + i), b2_v = vld1q_u8(s2 + i + 16u);
                uint8x16_t a3 = vld1q_u8(s3 + i), b3_v = vld1q_u8(s3 + i + 16u);
                a1 = veorq_u8(a1, a0); b1_v = veorq_u8(b1_v, b0_v);
                if constexpr (!Z01) {
                    a0 = neon_gf_mul_xor_vec(a0, a1, l01, mask_0f);
                    b0_v = neon_gf_mul_xor_vec(b0_v, b1_v, l01, mask_0f);
                }
                a3 = veorq_u8(a3, a2); b3_v = veorq_u8(b3_v, b2_v);
                a2 = neon_gf_mul_xor_vec(a2, a3, l23, mask_0f);
                b2_v = neon_gf_mul_xor_vec(b2_v, b3_v, l23, mask_0f);
                a2 = veorq_u8(a2, a0); b2_v = veorq_u8(b2_v, b0_v);
                a3 = veorq_u8(a3, a1); b3_v = veorq_u8(b3_v, b1_v);
                if constexpr (!Z02) {
                    a0 = neon_gf_mul_xor_vec(a0, a2, l02, mask_0f);
                    b0_v = neon_gf_mul_xor_vec(b0_v, b2_v, l02, mask_0f);
                    a1 = neon_gf_mul_xor_vec(a1, a3, l02, mask_0f);
                    b1_v = neon_gf_mul_xor_vec(b1_v, b3_v, l02, mask_0f);
                }
                vst1q_u8(p0 + i, a0); vst1q_u8(p0 + i + 16u, b0_v);
                vst1q_u8(p1 + i, a1); vst1q_u8(p1 + i + 16u, b1_v);
                vst1q_u8(p2 + i, a2); vst1q_u8(p2 + i + 16u, b2_v);
                vst1q_u8(p3 + i, a3); vst1q_u8(p3 + i + 16u, b3_v);
            }
        }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; i + 16u <= bytes; i += 16u) {
            uint8x16_t a0 = vld1q_u8(b0 + (i & m0));
            uint8x16_t a1 = vld1q_u8(b1 + (i & m1));
            uint8x16_t a2 = vld1q_u8(b2 + (i & m2));
            uint8x16_t a3 = vld1q_u8(b3 + (i & m3));
            a1 = veorq_u8(a1, a0);
            if constexpr (!Z01) a0 = neon_gf_mul_xor_vec(a0, a1, l01, mask_0f);
            a3 = veorq_u8(a3, a2);
            a2 = neon_gf_mul_xor_vec(a2, a3, l23, mask_0f);
            a2 = veorq_u8(a2, a0);
            a3 = veorq_u8(a3, a1);
            if constexpr (!Z02) {
                a0 = neon_gf_mul_xor_vec(a0, a2, l02, mask_0f);
                a1 = neon_gf_mul_xor_vec(a1, a3, l02, mask_0f);
            }
            vst1q_u8(p0 + i, a0);
            vst1q_u8(p1 + i, a1);
            vst1q_u8(p2 + i, a2);
            vst1q_u8(p3 + i, a3);
        }
        if (i < bytes) {
            const NibblePair& e02 = kNibblePairTbl.entry[tw02];
            const NibblePair& e01 = kNibblePairTbl.entry[tw01];
            const NibblePair& e23 = kNibblePairTbl.entry[tw23];
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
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
            if (tw01 == 0u) neon_gf8_r4_inv_from_ptrs_t<true, true>(dst_base, dst_row_step, s, src_off, bytes, 0u, 0u, tw23);
            else neon_gf8_r4_inv_from_ptrs_t<true, false>(dst_base, dst_row_step, s, src_off, bytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) neon_gf8_r4_inv_from_ptrs_t<false, true>(dst_base, dst_row_step, s, src_off, bytes, tw02, 0u, tw23);
            else neon_gf8_r4_inv_from_ptrs_t<false, false>(dst_base, dst_row_step, s, src_off, bytes, tw02, tw01, tw23);
        }
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void neon_gf8_r4_fwd_to_ptrs_t(
        uint8_t* const d[4], size_t dst_off,
        const uint8_t* __restrict src_base, size_t src_row_step, size_t bytes,
        uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        [[maybe_unused]] const NeonTbl l02 =
            Z02 ? NeonTbl{vdupq_n_u8(0u), vdupq_n_u8(0u)} : neon_load_lut(tw02);
        [[maybe_unused]] const NeonTbl l01 =
            Z01 ? NeonTbl{vdupq_n_u8(0u), vdupq_n_u8(0u)} : neon_load_lut(tw01);
        const NeonTbl l23 = neon_load_lut(tw23);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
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
                uint8x16_t a0 = vld1q_u8(p0 + i), b0 = vld1q_u8(p0 + i + 16u);
                uint8x16_t a1 = vld1q_u8(p1 + i), b1 = vld1q_u8(p1 + i + 16u);
                uint8x16_t a2 = vld1q_u8(p2 + i), b2 = vld1q_u8(p2 + i + 16u);
                uint8x16_t a3 = vld1q_u8(p3 + i), b3 = vld1q_u8(p3 + i + 16u);
                if constexpr (!Z02) {
                    a0 = neon_gf_mul_xor_vec(a0, a2, l02, mask_0f);
                    b0 = neon_gf_mul_xor_vec(b0, b2, l02, mask_0f);
                    a1 = neon_gf_mul_xor_vec(a1, a3, l02, mask_0f);
                    b1 = neon_gf_mul_xor_vec(b1, b3, l02, mask_0f);
                }
                a2 = veorq_u8(a2, a0); b2 = veorq_u8(b2, b0);
                a3 = veorq_u8(a3, a1); b3 = veorq_u8(b3, b1);
                if constexpr (!Z01) {
                    a0 = neon_gf_mul_xor_vec(a0, a1, l01, mask_0f);
                    b0 = neon_gf_mul_xor_vec(b0, b1, l01, mask_0f);
                }
                a1 = veorq_u8(a1, a0); b1 = veorq_u8(b1, b0);
                a2 = neon_gf_mul_xor_vec(a2, a3, l23, mask_0f);
                b2 = neon_gf_mul_xor_vec(b2, b3, l23, mask_0f);
                a3 = veorq_u8(a3, a2); b3 = veorq_u8(b3, b2);
                vst1q_u8(d0 + i, a0); vst1q_u8(d0 + i + 16u, b0);
                vst1q_u8(d1 + i, a1); vst1q_u8(d1 + i + 16u, b1);
                vst1q_u8(d2 + i, a2); vst1q_u8(d2 + i + 16u, b2);
                vst1q_u8(d3 + i, a3); vst1q_u8(d3 + i + 16u, b3);
            }
            for (; i + 16u <= bytes; i += 16u) {
                uint8x16_t a0 = vld1q_u8(p0 + i);
                uint8x16_t a1 = vld1q_u8(p1 + i);
                uint8x16_t a2 = vld1q_u8(p2 + i);
                uint8x16_t a3 = vld1q_u8(p3 + i);
                if constexpr (!Z02) {
                    a0 = neon_gf_mul_xor_vec(a0, a2, l02, mask_0f);
                    a1 = neon_gf_mul_xor_vec(a1, a3, l02, mask_0f);
                }
                a2 = veorq_u8(a2, a0);
                a3 = veorq_u8(a3, a1);
                if constexpr (!Z01) a0 = neon_gf_mul_xor_vec(a0, a1, l01, mask_0f);
                a1 = veorq_u8(a1, a0);
                a2 = neon_gf_mul_xor_vec(a2, a3, l23, mask_0f);
                a3 = veorq_u8(a3, a2);
                vst1q_u8(d0 + i, a0);
                vst1q_u8(d1 + i, a1);
                vst1q_u8(d2 + i, a2);
                vst1q_u8(d3 + i, a3);
            }
        } else {
            for (; i + 16u <= bytes; i += 16u) {
                uint8x16_t a0 = vld1q_u8(p0 + i);
                uint8x16_t a1 = vld1q_u8(p1 + i);
                uint8x16_t a2 = vld1q_u8(p2 + i);
                uint8x16_t a3 = vld1q_u8(p3 + i);
                if constexpr (!Z02) {
                    a0 = neon_gf_mul_xor_vec(a0, a2, l02, mask_0f);
                    a1 = neon_gf_mul_xor_vec(a1, a3, l02, mask_0f);
                }
                a2 = veorq_u8(a2, a0);
                a3 = veorq_u8(a3, a1);
                if constexpr (!Z01) a0 = neon_gf_mul_xor_vec(a0, a1, l01, mask_0f);
                a1 = veorq_u8(a1, a0);
                a2 = neon_gf_mul_xor_vec(a2, a3, l23, mask_0f);
                a3 = veorq_u8(a3, a2);
                if (d0) vst1q_u8(d0 + i, a0);
                if (d1) vst1q_u8(d1 + i, a1);
                if (d2) vst1q_u8(d2 + i, a2);
                if (d3) vst1q_u8(d3 + i, a3);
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
            if (tw01 == 0u) neon_gf8_r4_fwd_to_ptrs_t<true, true>(d, dst_off, src_base, src_row_step, bytes, 0u, 0u, tw23);
            else neon_gf8_r4_fwd_to_ptrs_t<true, false>(d, dst_off, src_base, src_row_step, bytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) neon_gf8_r4_fwd_to_ptrs_t<false, true>(d, dst_off, src_base, src_row_step, bytes, tw02, 0u, tw23);
            else neon_gf8_r4_fwd_to_ptrs_t<false, false>(d, dst_off, src_base, src_row_step, bytes, tw02, tw01, tw23);
        }
    }

    // ========================================================================
    // AArch64 1-Pass In-Register GF(2^32) Butterflies & Scale Kernels (0 spills)
    // ========================================================================

    static CHEETAH_FORCE_INLINE void neon_gf16_mul_16B_onthefly(
        uint8x16_t a0, uint8x16_t a1,
        const NibblePair* tbl,
        const cheetah_core::TowerTwiddle& m,
        uint8x16_t mask_0f,
        uint8x16_t& out0, uint8x16_t& out1) noexcept {
        const uint8x16_t lo_a = vandq_u8(a0, mask_0f);
        const uint8x16_t hi_a = vshrq_n_u8(a0, 4);
        const NeonTbl t0{vld1q_u8(tbl[m.k0].lo), vld1q_u8(tbl[m.k0].hi)};
        const uint8x16_t p0 = neon_gf_mul_nibbles(lo_a, hi_a, t0);
        const uint8x16_t lo_b = vandq_u8(a1, mask_0f);
        const uint8x16_t hi_b = vshrq_n_u8(a1, 4);
        const NeonTbl t1{vld1q_u8(tbl[m.k1].lo), vld1q_u8(tbl[m.k1].hi)};
        out0 = neon_gf_mul_xor_nibbles(p0, lo_b, hi_b, t1);
        const NeonTbl t2{vld1q_u8(tbl[m.k2].lo), vld1q_u8(tbl[m.k2].hi)};
        out1 = neon_gf_mul_xor_nibbles(p0, veorq_u8(lo_a, lo_b), veorq_u8(hi_a, hi_b), t2);
    }

    static CHEETAH_FORCE_INLINE void neon_tw32_mul_64B(
        uint8x16_t a0, uint8x16_t a1, uint8x16_t a2, uint8x16_t a3,
        const NibblePair* tbl,
        const cheetah_core::Tower32Twiddle& tw,
        uint8x16_t mask_0f,
        uint8x16_t& c0, uint8x16_t& c1, uint8x16_t& c2, uint8x16_t& c3) noexcept {
        tbl = neon_pin_tbl_ptr(tbl);
        if (tw.kind == cheetah_core::Twiddle32Kind::ImaginaryV) {
            neon_gf16_mul_16B_onthefly(a2, a3, tbl, tw.m1, mask_0f, c0, c1);
            neon_gf16_mul_16B_onthefly(veorq_u8(a0, a2), veorq_u8(a1, a3),
                                       tbl, tw.m2, mask_0f, c2, c3);
            return;
        }
        uint8x16_t p0_lo, p0_hi;
        neon_gf16_mul_16B_onthefly(a0, a1, tbl, tw.m0, mask_0f, p0_lo, p0_hi);
        uint8x16_t p1_lo, p1_hi;
        neon_gf16_mul_16B_onthefly(a2, a3, tbl, tw.m1, mask_0f, p1_lo, p1_hi);
        c0 = veorq_u8(p0_lo, p1_lo);
        c1 = veorq_u8(p0_hi, p1_hi);
        if (tw.kind == cheetah_core::Twiddle32Kind::DiagonalV) {
            c2 = p0_lo;
            c3 = p0_hi;
            return;
        }
        uint8x16_t p2_lo, p2_hi;
        neon_gf16_mul_16B_onthefly(veorq_u8(a0, a2), veorq_u8(a1, a3),
                                   tbl, tw.m2, mask_0f, p2_lo, p2_hi);
        c2 = veorq_u8(p0_lo, p2_lo);
        c3 = veorq_u8(p0_hi, p2_hi);
    }

    // The Shard-EC interleaved and compare paths construct all three
    // twiddles, including m2 for subfield constants. Work in 16-symbol
    // groups so a short final packet never needs padding or a bounce buffer.
    static void scale_interleaved32(uint8_t* dst, const uint8_t* src, size_t len,
                                     const cheetah_core::Tower32Twiddle& tw, bool xor_acc) noexcept {
        for (size_t i = 0; i + 64u <= len; i += 64u) {
            const uint8x16x4_t a = vld4q_u8(src + i);
            uint8x16_t c0, c1, c2, c3;
            neon_tw32_mul_64B(a.val[0], a.val[1], a.val[2], a.val[3], kNibblePairTbl.entry,
                              tw, vdupq_n_u8(15), c0, c1, c2, c3);
            if (xor_acc) {
                const uint8x16x4_t prev = vld4q_u8(dst + i);
                c0 = veorq_u8(c0, prev.val[0]);
                c1 = veorq_u8(c1, prev.val[1]);
                c2 = veorq_u8(c2, prev.val[2]);
                c3 = veorq_u8(c3, prev.val[3]);
            }
            const uint8x16x4_t out{{c0, c1, c2, c3}};
            vst4q_u8(dst + i, out);
        }
    }

    static uint32_t scale_cmp32(const uint8_t* src, const uint8_t* cmp, size_t len,
                                const cheetah_core::Tower32Twiddle& tw) noexcept {
        for (size_t i = 0; i + 64u <= len; ) {
            const size_t step = len - i >= 128u ? 32u : 16u;
            for (size_t k = i; k < i + step; k += 16u) {
                uint8x16_t c0, c1, c2, c3;
                neon_tw32_mul_64B(vld1q_u8(src + k), vld1q_u8(src + k + step),
                                  vld1q_u8(src + k + 2 * step), vld1q_u8(src + k + 3 * step),
                                  kNibblePairTbl.entry, tw, vdupq_n_u8(15), c0, c1, c2, c3);
                const uint8x16_t lo = vorrq_u8(veorq_u8(c0, vld1q_u8(cmp + k)),
                                               veorq_u8(c1, vld1q_u8(cmp + k + step)));
                const uint8x16_t hi = vorrq_u8(veorq_u8(c2, vld1q_u8(cmp + k + 2 * step)),
                                               veorq_u8(c3, vld1q_u8(cmp + k + 3 * step)));
                if (vmaxvq_u8(vorrq_u8(lo, hi))) return 1u;
            }
            i += 4 * step;
        }
        return 0u;
    }

    static void tower16_inv_acc(uint8_t* ax, uint8_t* ay, const uint8_t* tx, const uint8_t* ty,
                                const cheetah_core::TowerTwiddle& tw, size_t bytes) noexcept {
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            for (size_t k = off; k < off + 32u; k += 16u) {
                uint8x16_t x0 = vld1q_u8(tx + k), x1 = vld1q_u8(tx + k + 32u);
                uint8x16_t y0 = vld1q_u8(ty + k), y1 = vld1q_u8(ty + k + 32u);
                neon_tower_r2_inv_regs(x0, x1, y0, y1, tw, vdupq_n_u8(15));
                neon_xor_store(ax + k, x0);
                neon_xor_store(ax + k + 32u, x1);
                neon_xor_store(ay + k, y0);
                neon_xor_store(ay + k + 32u, y1);
            }
        }
    }

    static void tower32_inv_acc(uint8_t* ax, uint8_t* ay, const uint8_t* tx, const uint8_t* ty,
                                const cheetah_core::Tower32Twiddle& tw, size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero || tw.kind == Twiddle32Kind::One ||
            tw.kind == Twiddle32Kind::GF256 || tw.kind == Twiddle32Kind::GF65536) {
            tower16_inv_acc(ax, ay, tx, ty, tw.m0, bytes);
            return;
        }
        for (size_t off = 0; off + 128u <= bytes; off += 128u) {
            for (size_t k = off; k < off + 32u; k += 16u) {
                const uint8x16_t x0 = vld1q_u8(tx + k), x1 = vld1q_u8(tx + k + 32u);
                const uint8x16_t x2 = vld1q_u8(tx + k + 64u), x3 = vld1q_u8(tx + k + 96u);
                const uint8x16_t y0 = veorq_u8(x0, vld1q_u8(ty + k));
                const uint8x16_t y1 = veorq_u8(x1, vld1q_u8(ty + k + 32u));
                const uint8x16_t y2 = veorq_u8(x2, vld1q_u8(ty + k + 64u));
                const uint8x16_t y3 = veorq_u8(x3, vld1q_u8(ty + k + 96u));
                neon_xor_store(ay + k, y0);
                neon_xor_store(ay + k + 32u, y1);
                neon_xor_store(ay + k + 64u, y2);
                neon_xor_store(ay + k + 96u, y3);
                uint8x16_t c0, c1, c2, c3;
                neon_tw32_mul_64B(y0, y1, y2, y3, kNibblePairTbl.entry, tw, vdupq_n_u8(15),
                                  c0, c1, c2, c3);
                neon_xor_store(ax + k, veorq_u8(x0, c0));
                neon_xor_store(ax + k + 32u, veorq_u8(x1, c1));
                neon_xor_store(ax + k + 64u, veorq_u8(x2, c2));
                neon_xor_store(ax + k + 96u, veorq_u8(x3, c3));
            }
        }
    }

    CHEETAH_NOINLINE static void tower32_scale(uint8_t* dst, const uint8_t* src,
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
        const NibblePair* tbl = kNibblePairTbl.entry;
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                const uint8_t* sp = src + off + lane;
                uint8x16_t c0, c1, c2, c3;
                neon_tw32_mul_64B(vld1q_u8(sp), vld1q_u8(sp + 32u),
                                  vld1q_u8(sp + 64u), vld1q_u8(sp + 96u),
                                  tbl, tw, mask_0f, c0, c1, c2, c3);
                uint8_t* dp = dst + off + lane;
                vst1q_u8(dp, c0);       vst1q_u8(dp + 32u, c1);
                vst1q_u8(dp + 64u, c2); vst1q_u8(dp + 96u, c3);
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
        const NibblePair* tbl = kNibblePairTbl.entry;
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                const uint8_t* sp = src + off + lane;
                uint8x16_t c0, c1, c2, c3;
                neon_tw32_mul_64B(vld1q_u8(sp), vld1q_u8(sp + 32u),
                                  vld1q_u8(sp + 64u), vld1q_u8(sp + 96u),
                                  tbl, tw, mask_0f, c0, c1, c2, c3);
                uint8_t* dp = dst + off + lane;
                vst1q_u8(dp,       veorq_u8(vld1q_u8(dp),       c0));
                vst1q_u8(dp + 32u, veorq_u8(vld1q_u8(dp + 32u), c1));
                vst1q_u8(dp + 64u, veorq_u8(vld1q_u8(dp + 64u), c2));
                vst1q_u8(dp + 96u, veorq_u8(vld1q_u8(dp + 96u), c3));
            }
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
            if (tw.m0.kind == cheetah_core::TwiddleKind::Zero) { xor_buf(y, x, bytes); return; }
            if (tw.m0.kind == cheetah_core::TwiddleKind::One) { gf8_r2_fwd(x, y, bytes, 1u); return; }
            if (tw.m0.kind == cheetah_core::TwiddleKind::Subfield) { gf8_r2_fwd(x, y, bytes, tw.m0.k0); return; }
            tower_r2_fwd_planar_general(x, y, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                uint8_t* xp = x + off + lane;
                uint8_t* yp = y + off + lane;
                const uint8x16_t y0 = vld1q_u8(yp),       y1 = vld1q_u8(yp + 32u);
                const uint8x16_t y2 = vld1q_u8(yp + 64u), y3 = vld1q_u8(yp + 96u);
                uint8x16_t c0, c1, c2, c3;
                neon_tw32_mul_64B(y0, y1, y2, y3, tbl, tw, mask_0f, c0, c1, c2, c3);
                const uint8x16_t nx0 = veorq_u8(vld1q_u8(xp),       c0);
                const uint8x16_t nx1 = veorq_u8(vld1q_u8(xp + 32u), c1);
                const uint8x16_t nx2 = veorq_u8(vld1q_u8(xp + 64u), c2);
                const uint8x16_t nx3 = veorq_u8(vld1q_u8(xp + 96u), c3);
                vst1q_u8(xp, nx0);       vst1q_u8(yp,       veorq_u8(nx0, y0));
                vst1q_u8(xp + 32u, nx1); vst1q_u8(yp + 32u, veorq_u8(nx1, y1));
                vst1q_u8(xp + 64u, nx2); vst1q_u8(yp + 64u, veorq_u8(nx2, y2));
                vst1q_u8(xp + 96u, nx3); vst1q_u8(yp + 96u, veorq_u8(nx3, y3));
            }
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
            if (tw.m0.kind == cheetah_core::TwiddleKind::Zero) { xor_buf(y, x, bytes); return; }
            if (tw.m0.kind == cheetah_core::TwiddleKind::One) { gf8_r2_inv(x, y, bytes, 1u); return; }
            if (tw.m0.kind == cheetah_core::TwiddleKind::Subfield) { gf8_r2_inv(x, y, bytes, tw.m0.k0); return; }
            tower_r2_inv_planar_general(x, y, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                uint8_t* xp = x + off + lane;
                uint8_t* yp = y + off + lane;
                const uint8x16_t x0 = vld1q_u8(xp),       x1 = vld1q_u8(xp + 32u);
                const uint8x16_t x2 = vld1q_u8(xp + 64u), x3 = vld1q_u8(xp + 96u);
                const uint8x16_t ny0 = veorq_u8(x0, vld1q_u8(yp));
                const uint8x16_t ny1 = veorq_u8(x1, vld1q_u8(yp + 32u));
                const uint8x16_t ny2 = veorq_u8(x2, vld1q_u8(yp + 64u));
                const uint8x16_t ny3 = veorq_u8(x3, vld1q_u8(yp + 96u));
                vst1q_u8(yp, ny0);       vst1q_u8(yp + 32u, ny1);
                vst1q_u8(yp + 64u, ny2); vst1q_u8(yp + 96u, ny3);
                uint8x16_t c0, c1, c2, c3;
                neon_tw32_mul_64B(ny0, ny1, ny2, ny3, tbl, tw, mask_0f, c0, c1, c2, c3);
                vst1q_u8(xp,       veorq_u8(x0, c0));
                vst1q_u8(xp + 32u, veorq_u8(x1, c1));
                vst1q_u8(xp + 64u, veorq_u8(x2, c2));
                vst1q_u8(xp + 96u, veorq_u8(x3, c3));
            }
        }
    }

    CHEETAH_NOINLINE static void tower32_st0_inv_pair(uint8_t* __restrict dx, uint8_t* __restrict dy,
                                                      const uint8_t* __restrict sx, const uint8_t* __restrict sy,
                                                      const cheetah_core::Tower32Twiddle& tw,
                                                      size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) {
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                const uint8x16_t a0 = vld1q_u8(sx + off),       a1 = vld1q_u8(sx + off + 16u);
                const uint8x16_t a2 = vld1q_u8(sx + off + 32u), a3 = vld1q_u8(sx + off + 48u);
                vst1q_u8(dy + off,       veorq_u8(a0, vld1q_u8(sy + off)));
                vst1q_u8(dy + off + 16u, veorq_u8(a1, vld1q_u8(sy + off + 16u)));
                vst1q_u8(dy + off + 32u, veorq_u8(a2, vld1q_u8(sy + off + 32u)));
                vst1q_u8(dy + off + 48u, veorq_u8(a3, vld1q_u8(sy + off + 48u)));
                vst1q_u8(dx + off, a0);       vst1q_u8(dx + off + 16u, a1);
                vst1q_u8(dx + off + 32u, a2); vst1q_u8(dx + off + 48u, a3);
            }
            return;
        }
        if (tw.kind == Twiddle32Kind::One) {
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                const uint8x16_t b0 = vld1q_u8(sy + off),       b1 = vld1q_u8(sy + off + 16u);
                const uint8x16_t b2 = vld1q_u8(sy + off + 32u), b3 = vld1q_u8(sy + off + 48u);
                vst1q_u8(dy + off,       veorq_u8(vld1q_u8(sx + off),       b0));
                vst1q_u8(dy + off + 16u, veorq_u8(vld1q_u8(sx + off + 16u), b1));
                vst1q_u8(dy + off + 32u, veorq_u8(vld1q_u8(sx + off + 32u), b2));
                vst1q_u8(dy + off + 48u, veorq_u8(vld1q_u8(sx + off + 48u), b3));
                vst1q_u8(dx + off, b0);       vst1q_u8(dx + off + 16u, b1);
                vst1q_u8(dx + off + 32u, b2); vst1q_u8(dx + off + 48u, b3);
            }
            return;
        }
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        if (tw.kind == Twiddle32Kind::GF256) {
            const NeonTbl lut = neon_load_lut(tw.m0.k0);
            for (size_t off = 0u; off + 32u <= bytes; off += 32u) {
                const uint8x16_t a0 = vld1q_u8(sx + off);
                const uint8x16_t a1 = vld1q_u8(sx + off + 16u);
                const uint8x16_t ny0 = veorq_u8(a0, vld1q_u8(sy + off));
                const uint8x16_t ny1 = veorq_u8(a1, vld1q_u8(sy + off + 16u));
                vst1q_u8(dy + off, ny0);
                vst1q_u8(dx + off, neon_gf_mul_xor_vec(a0, ny0, lut, mask_0f));
                vst1q_u8(dy + off + 16u, ny1);
                vst1q_u8(dx + off + 16u, neon_gf_mul_xor_vec(a1, ny1, lut, mask_0f));
            }
            return;
        }
        if (tw.kind == Twiddle32Kind::GF65536) {
            const NeonTbl l0 = neon_load_lut(tw.m0.k0);
            const NeonTbl l1 = neon_load_lut(tw.m0.k1);
            const NeonTbl l2 = neon_load_lut(tw.m0.k2);
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    const uint8x16_t x0 = vld1q_u8(sx + off + lane);
                    const uint8x16_t x1 = vld1q_u8(sx + off + 32u + lane);
                    const uint8x16_t ny0 = veorq_u8(x0, vld1q_u8(sy + off + lane));
                    const uint8x16_t ny1 = veorq_u8(x1, vld1q_u8(sy + off + 32u + lane));
                    vst1q_u8(dy + off + lane, ny0);
                    vst1q_u8(dy + off + 32u + lane, ny1);
                    const uint8x16_t lo_a = vandq_u8(ny0, mask_0f), hi_a = vshrq_n_u8(ny0, 4);
                    const uint8x16_t p0 = neon_gf_mul_nibbles(lo_a, hi_a, l0);
                    const uint8x16_t lo_b = vandq_u8(ny1, mask_0f), hi_b = vshrq_n_u8(ny1, 4);
                    const uint8x16_t r0 = neon_gf_mul_xor_nibbles(p0, lo_b, hi_b, l1);
                    const uint8x16_t r1 = neon_gf_mul_xor_nibbles(p0, veorq_u8(lo_a, lo_b), veorq_u8(hi_a, hi_b), l2);
                    vst1q_u8(dx + off + lane, veorq_u8(x0, r0));
                    vst1q_u8(dx + off + 32u + lane, veorq_u8(x1, r1));
                }
            }
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                const uint8_t* sxp = sx + off + lane;
                const uint8_t* syp = sy + off + lane;
                uint8_t* dxp = dx + off + lane;
                uint8_t* dyp = dy + off + lane;
                const uint8x16_t x0 = vld1q_u8(sxp),       x1 = vld1q_u8(sxp + 32u);
                const uint8x16_t x2 = vld1q_u8(sxp + 64u), x3 = vld1q_u8(sxp + 96u);
                const uint8x16_t ny0 = veorq_u8(x0, vld1q_u8(syp));
                const uint8x16_t ny1 = veorq_u8(x1, vld1q_u8(syp + 32u));
                const uint8x16_t ny2 = veorq_u8(x2, vld1q_u8(syp + 64u));
                const uint8x16_t ny3 = veorq_u8(x3, vld1q_u8(syp + 96u));
                vst1q_u8(dyp, ny0);       vst1q_u8(dyp + 32u, ny1);
                vst1q_u8(dyp + 64u, ny2); vst1q_u8(dyp + 96u, ny3);
                uint8x16_t c0, c1, c2, c3;
                neon_tw32_mul_64B(ny0, ny1, ny2, ny3, tbl, tw, mask_0f, c0, c1, c2, c3);
                vst1q_u8(dxp,       veorq_u8(x0, c0));
                vst1q_u8(dxp + 32u, veorq_u8(x1, c1));
                vst1q_u8(dxp + 64u, veorq_u8(x2, c2));
                vst1q_u8(dxp + 96u, veorq_u8(x3, c3));
            }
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
                const uint8x16_t a0 = vld1q_u8(sx + off),       a1 = vld1q_u8(sx + off + 16u);
                const uint8x16_t a2 = vld1q_u8(sx + off + 32u), a3 = vld1q_u8(sx + off + 48u);
                vst1q_u8(dx + off, a0);       vst1q_u8(dy + off,       veorq_u8(a0, vld1q_u8(sy + off)));
                vst1q_u8(dx + off + 16u, a1); vst1q_u8(dy + off + 16u, veorq_u8(a1, vld1q_u8(sy + off + 16u)));
                vst1q_u8(dx + off + 32u, a2); vst1q_u8(dy + off + 32u, veorq_u8(a2, vld1q_u8(sy + off + 32u)));
                vst1q_u8(dx + off + 48u, a3); vst1q_u8(dy + off + 48u, veorq_u8(a3, vld1q_u8(sy + off + 48u)));
            }
            return;
        }
        if (tw.kind == Twiddle32Kind::One) {
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                const uint8x16_t a0 = vld1q_u8(sx + off),       a1 = vld1q_u8(sx + off + 16u);
                const uint8x16_t a2 = vld1q_u8(sx + off + 32u), a3 = vld1q_u8(sx + off + 48u);
                vst1q_u8(dx + off,       veorq_u8(a0, vld1q_u8(sy + off)));
                vst1q_u8(dx + off + 16u, veorq_u8(a1, vld1q_u8(sy + off + 16u)));
                vst1q_u8(dx + off + 32u, veorq_u8(a2, vld1q_u8(sy + off + 32u)));
                vst1q_u8(dx + off + 48u, veorq_u8(a3, vld1q_u8(sy + off + 48u)));
                if (dy) {
                    vst1q_u8(dy + off, a0);       vst1q_u8(dy + off + 16u, a1);
                    vst1q_u8(dy + off + 32u, a2); vst1q_u8(dy + off + 48u, a3);
                }
            }
            return;
        }
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        if (tw.kind == Twiddle32Kind::GF256) {
            const NeonTbl lut = neon_load_lut(tw.m0.k0);
            for (size_t off = 0u; off + 32u <= bytes; off += 32u) {
                const uint8x16_t b0 = vld1q_u8(sy + off);
                const uint8x16_t b1 = vld1q_u8(sy + off + 16u);
                const uint8x16_t nx0 = neon_gf_mul_xor_vec(vld1q_u8(sx + off), b0, lut, mask_0f);
                const uint8x16_t nx1 = neon_gf_mul_xor_vec(vld1q_u8(sx + off + 16u), b1, lut, mask_0f);
                vst1q_u8(dx + off, nx0);
                vst1q_u8(dx + off + 16u, nx1);
                if (dy) {
                    vst1q_u8(dy + off, veorq_u8(nx0, b0));
                    vst1q_u8(dy + off + 16u, veorq_u8(nx1, b1));
                }
            }
            return;
        }
        if (tw.kind == Twiddle32Kind::GF65536) {
            const NeonTbl l0 = neon_load_lut(tw.m0.k0);
            const NeonTbl l1 = neon_load_lut(tw.m0.k1);
            const NeonTbl l2 = neon_load_lut(tw.m0.k2);
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    const uint8x16_t y0 = vld1q_u8(sy + off + lane);
                    const uint8x16_t y1 = vld1q_u8(sy + off + 32u + lane);
                    const uint8x16_t lo_a = vandq_u8(y0, mask_0f), hi_a = vshrq_n_u8(y0, 4);
                    const uint8x16_t p0 = neon_gf_mul_nibbles(lo_a, hi_a, l0);
                    const uint8x16_t lo_b = vandq_u8(y1, mask_0f), hi_b = vshrq_n_u8(y1, 4);
                    const uint8x16_t r0 = neon_gf_mul_xor_nibbles(p0, lo_b, hi_b, l1);
                    const uint8x16_t r1 = neon_gf_mul_xor_nibbles(p0, veorq_u8(lo_a, lo_b), veorq_u8(hi_a, hi_b), l2);
                    const uint8x16_t nx0 = veorq_u8(vld1q_u8(sx + off + lane), r0);
                    const uint8x16_t nx1 = veorq_u8(vld1q_u8(sx + off + 32u + lane), r1);
                    vst1q_u8(dx + off + lane, nx0);
                    vst1q_u8(dx + off + 32u + lane, nx1);
                    if (dy) {
                        vst1q_u8(dy + off + lane, veorq_u8(nx0, y0));
                        vst1q_u8(dy + off + 32u + lane, veorq_u8(nx1, y1));
                    }
                }
            }
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                const uint8_t* sxp = sx + off + lane;
                const uint8_t* syp = sy + off + lane;
                uint8_t* dxp = dx + off + lane;
                const uint8x16_t y0 = vld1q_u8(syp),       y1 = vld1q_u8(syp + 32u);
                const uint8x16_t y2 = vld1q_u8(syp + 64u), y3 = vld1q_u8(syp + 96u);
                uint8x16_t c0, c1, c2, c3;
                neon_tw32_mul_64B(y0, y1, y2, y3, tbl, tw, mask_0f, c0, c1, c2, c3);
                const uint8x16_t nx0 = veorq_u8(vld1q_u8(sxp),       c0);
                const uint8x16_t nx1 = veorq_u8(vld1q_u8(sxp + 32u), c1);
                const uint8x16_t nx2 = veorq_u8(vld1q_u8(sxp + 64u), c2);
                const uint8x16_t nx3 = veorq_u8(vld1q_u8(sxp + 96u), c3);
                vst1q_u8(dxp, nx0);       vst1q_u8(dxp + 32u, nx1);
                vst1q_u8(dxp + 64u, nx2); vst1q_u8(dxp + 96u, nx3);
                if (dy) {
                    uint8_t* dyp = dy + off + lane;
                    vst1q_u8(dyp,       veorq_u8(nx0, y0));
                    vst1q_u8(dyp + 32u, veorq_u8(nx1, y1));
                    vst1q_u8(dyp + 64u, veorq_u8(nx2, y2));
                    vst1q_u8(dyp + 96u, veorq_u8(nx3, y3));
                }
            }
        }
    }

    // 64-lane unrolled baseline ARMv8-A PMULL.P8 Horner GF(2^8) polynomial root finder.
    CHEETAH_NOINLINE static void eval_poly_gf8_256(const uint8_t* coeffs,
                                                   size_t len,
                                                   uint64_t root_bits[4]) noexcept {
        if (len == 0u) {
            root_bits[0] = root_bits[1] = root_bits[2] = root_bits[3] = ~uint64_t{0u};
            return;
        }
        alignas(16) static constexpr uint8_t kIota16[16] = {
            0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u
        };
        alignas(16) static constexpr uint8_t kBitWeights[16] = {
            1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
            1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u
        };
        const uint8x16_t iota = vld1q_u8(kIota16);
        const uint8x16_t weights = vld1q_u8(kBitWeights);
        const uint8x16_t red_lo = vld1q_u8(kNibblePairTbl.entry[0x1Du].lo);
        const uint8x16_t red_hi = vld1q_u8(kNibblePairTbl.entry[0x1Du].hi);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        const uint8x16_t zero = vdupq_n_u8(0u);
        const uint8x16_t c_top = vdupq_n_u8(coeffs[len - 1u]);

        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint8_t base = static_cast<uint8_t>(q * 64u);
            const uint8x16_t x0 = veorq_u8(iota, vdupq_n_u8(base));
            const uint8x16_t x1 = veorq_u8(iota, vdupq_n_u8(static_cast<uint8_t>(base + 16u)));
            const uint8x16_t x2 = veorq_u8(iota, vdupq_n_u8(static_cast<uint8_t>(base + 32u)));
            const uint8x16_t x3 = veorq_u8(iota, vdupq_n_u8(static_cast<uint8_t>(base + 48u)));
            uint8x16_t a0 = c_top;
            uint8x16_t a1 = c_top;
            uint8x16_t a2 = c_top;
            uint8x16_t a3 = c_top;
            for (size_t j = len - 1u; j-- > 0u;) {
                const uint8x16_t c = vdupq_n_u8(coeffs[j]);
                a0 = veorq_u8(neon_pmull_gf8_mul_vec(a0, x0, red_lo, red_hi, mask_0f), c);
                a1 = veorq_u8(neon_pmull_gf8_mul_vec(a1, x1, red_lo, red_hi, mask_0f), c);
                a2 = veorq_u8(neon_pmull_gf8_mul_vec(a2, x2, red_lo, red_hi, mask_0f), c);
                a3 = veorq_u8(neon_pmull_gf8_mul_vec(a3, x3, red_lo, red_hi, mask_0f), c);
            }
            const uint8x16_t m0 = vandq_u8(vceqq_u8(a0, zero), weights);
            const uint8x16_t m1 = vandq_u8(vceqq_u8(a1, zero), weights);
            const uint8x16_t m2 = vandq_u8(vceqq_u8(a2, zero), weights);
            const uint8x16_t m3 = vandq_u8(vceqq_u8(a3, zero), weights);
            const uint8x16_t q0 = vpaddq_u8(vpaddq_u8(m0, m1), vpaddq_u8(m2, m3));
            const uint8x8_t r8 = vpadd_u8(vget_low_u8(q0), vget_high_u8(q0));
            uint8_t b[8];
            vst1_u8(b, r8);
            root_bits[q] = static_cast<uint64_t>(b[0]) |
                           (static_cast<uint64_t>(b[1]) << 8u) |
                           (static_cast<uint64_t>(b[2]) << 16u) |
                           (static_cast<uint64_t>(b[3]) << 24u) |
                           (static_cast<uint64_t>(b[4]) << 32u) |
                           (static_cast<uint64_t>(b[5]) << 40u) |
                           (static_cast<uint64_t>(b[6]) << 48u) |
                           (static_cast<uint64_t>(b[7]) << 56u);
        }
    }
#endif
};

}  // namespace
