#pragma once

// Zero-STL, zero-COMDAT template instantiating PortableKernelTable, R2B32KernelTable,
// and ShardECKernelTable over any pure-POD VecOps (ScalarOps, Ssse3Ops, Avx2LutOps, NeonOps).
//
// Everything lives inside an anonymous namespace so every leaf ISA TU gets
// strictly internal linkage and emits ZERO COMDAT groups!

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "portable_kernels.hpp"
#include "shard_ec/shard_ec_kernels.hpp"
#include "split_nibble_tables.hpp"

namespace {

using cheetah_core::TowerTwiddle;
using cheetah_core::Tower32Twiddle;
using cheetah_core::TwiddleKind;
using cheetah_core::Twiddle32Kind;
using cheetah_core::portable::PortableKernelTable;
using cheetah_core::r2b32::LinTw32;
using cheetah_core::r2b32::R2B32DecoupledF4;
using cheetah_core::r2b32::R2B32KernelTable;
using cheetah_core::r2b32::R2B32LocatorOps;

// Strictly private GF(2^8) & GF(2^16) scalar arithmetic (zero external COMDAT calls!).
inline uint8_t pk_gf256_mul(uint8_t a, uint8_t b) noexcept {
    return static_cast<uint8_t>(
        kSplitNibbleTbl.lo[a][b & 0x0F] ^ kSplitNibbleTbl.hi[a][(b >> 4) & 0x0F]);
}

inline uint8_t pk_gf256_sq(uint8_t a) noexcept {
    return pk_gf256_mul(a, a);
}

inline uint8_t pk_gf256_inv(uint8_t a) noexcept {
    if (a == 0u) return 0u;
    // a^254 via exact addition chain (11 muls, zero tables, zero branches)
    const uint8_t a2 = pk_gf256_sq(a);
    const uint8_t a3 = pk_gf256_mul(a2, a);
    const uint8_t a6 = pk_gf256_sq(a3);
    const uint8_t a12 = pk_gf256_sq(a6);
    const uint8_t a15 = pk_gf256_mul(a12, a3);
    const uint8_t a30 = pk_gf256_sq(a15);
    const uint8_t a60 = pk_gf256_sq(a30);
    const uint8_t a120 = pk_gf256_sq(a60);
    const uint8_t a240 = pk_gf256_sq(a120);
    const uint8_t a252 = pk_gf256_mul(a240, a12);
    return pk_gf256_mul(a252, a2);
}

inline uint16_t pk_tower_mul(uint16_t a, uint16_t b, uint8_t alpha) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8);
    const uint8_t p0 = pk_gf256_mul(a0, b0);
    const uint8_t p1 = pk_gf256_mul(alpha, pk_gf256_mul(a1, b1));
    const uint8_t p2 = pk_gf256_mul(static_cast<uint8_t>(a0 ^ a1),
                                    static_cast<uint8_t>(b0 ^ b1));
    return static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ p1) |
                                 (static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ p2)) << 8));
}

inline uint16_t pk_tower_inv(uint16_t a, uint8_t alpha) noexcept {
    if (a == 0u) return 0u;
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8);
    const uint8_t s = static_cast<uint8_t>(a0 ^ a1);
    const uint8_t norm = static_cast<uint8_t>(
        pk_gf256_mul(a0, s) ^ pk_gf256_mul(alpha, pk_gf256_sq(a1)));
    const uint8_t inv_n = pk_gf256_inv(norm);
    return static_cast<uint16_t>(pk_gf256_mul(s, inv_n) |
                                 (static_cast<uint16_t>(pk_gf256_mul(a1, inv_n)) << 8));
}

inline TowerTwiddle pk_make_twiddle(uint16_t w, uint8_t alpha) noexcept {
    const uint8_t w0 = static_cast<uint8_t>(w & 0xFFu);
    const uint8_t w1 = static_cast<uint8_t>(w >> 8);
    const uint8_t k0 = w0;
    const uint8_t k1 = pk_gf256_mul(alpha, w1);
    const uint8_t k2 = static_cast<uint8_t>(w0 ^ w1);
    TwiddleKind kind = TwiddleKind::General;
    if (w1 == 0u) {
        kind = (w0 == 0u) ? TwiddleKind::Zero : ((w0 == 1u) ? TwiddleKind::One : TwiddleKind::Subfield);
    }
    return TowerTwiddle{k0, k1, k2, kind};
}

inline bool pk_twiddle_is_subfield(const TowerTwiddle& tw) noexcept {
    return tw.kind == TwiddleKind::Zero ||
           tw.kind == TwiddleKind::One ||
           tw.kind == TwiddleKind::Subfield;
}

template <typename T, typename = void>
struct pk_has_simd_gf8_mac_rmw {
    static constexpr bool value = false;
};

template <typename T>
struct pk_has_simd_gf8_mac_rmw<T, decltype((void)T::kHasSimdGf8MacRmw, void())> {
    static constexpr bool value = T::kHasSimdGf8MacRmw;
};

#if !defined(CHEETAH_PK_IMPL_SCALAR)
#include "philch16_fed8_tables.hpp"
#endif

#if defined(CHEETAH_PK_IMPL_AVX512) || defined(CHEETAH_PK_IMPL_AVX2)
// ============================================================================
// NW-5 (EXP-3 / S2): Tower-Native sqrt(alpha)=0x2E 5-Const-Mul 7-Pt Toom-2.5
// Pure Non-GFNI Split-Nibble VPSHUFB Engines (AVX-512F+BW+VL & AVX2, 0 spills)
// ============================================================================

inline bool pk_toom7_decode_eval_tw32(const Tower32Twiddle& tw, uint8_t out7[7]) noexcept {
    uint8_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    if (!cheetah_core::r2b32::toom7_decode_default_tw32(tw, w0, w1, w2, w3)) return false;
    cheetah_core::r2b32::toom7_eval_u32_bytes(w0, w1, w2, w3, out7);
    return true;
}

constexpr uint32_t kPkToom7JB = 8u;
#if defined(CHEETAH_PK_IMPL_AVX512)
constexpr uint32_t kPkToom7Avx512JB = 4u;
#endif
constexpr uint32_t kPkToom7Chunk = 8u;    // 448 B stack w7, <= 12 KiB worker chain

CHEETAH_FORCE_INLINE __m128i pk_toom7_mul128(__m128i x, uint8_t c, __m128i mask0f) noexcept {
    const __m128i lo = _mm_and_si128(x, mask0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), mask0f);
    const __m128i tl = _mm_load_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[c]));
    const __m128i th = _mm_load_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[c]));
    return _mm_xor_si128(_mm_shuffle_epi8(tl, lo), _mm_shuffle_epi8(th, hi));
}

// 64B quarter-lane tail [16B b0 | 16B b1 | 16B b2 | 16B b3] using pure 128-bit VPSHUFB
// (valid in both AVX2 and plain AVX-512F+BW+VL, zero spills!).
CHEETAH_NOINLINE void pk_toom7_tail64_eval(
    __m128i (*__restrict ev)[kPkToom7JB],
    const uint8_t* const* __restrict srcs,
    uint32_t jb, size_t off_pos) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    for (uint32_t j = 0u; j < jb; ++j) {
        const auto* sp = reinterpret_cast<const __m128i*>(srcs[j] + off_pos);
        const __m128i a0 = _mm_loadu_si128(sp);
        const __m128i a1 = _mm_loadu_si128(sp + 1);
        const __m128i a2 = _mm_loadu_si128(sp + 2);
        const __m128i a3 = _mm_loadu_si128(sp + 3);
        const __m128i m1  = pk_toom7_mul128(a1, 0x6Cu, mask0f);
        const __m128i m3  = pk_toom7_mul128(a3, 0x6Cu, mask0f);
        const __m128i bz  = _mm_xor_si128(a2, m3);
        const __m128i mz  = pk_toom7_mul128(bz, 0xD7u, mask0f);
        const __m128i e3  = _mm_xor_si128(_mm_xor_si128(a0, m1), mz);
        ev[0][j] = a0;
        ev[1][j] = _mm_xor_si128(a0, a2);
        ev[2][j] = a3;
        ev[3][j] = e3;
        ev[4][j] = _mm_xor_si128(e3, bz);
        const __m128i s23 = _mm_xor_si128(a2, a3);
        const __m128i mg1 = pk_toom7_mul128(_mm_xor_si128(m1, s23), 0x2Eu, mask0f);
        const __m128i mg2 = pk_toom7_mul128(m3, 0x2Eu, mask0f);
        const __m128i e5  = _mm_xor_si128(_mm_xor_si128(_mm_xor_si128(a0, a1), a3), mg1);
        ev[5][j] = e5;
        ev[6][j] = _mm_xor_si128(_mm_xor_si128(e5, s23), mg2);
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void pk_toom7_tail64_accum_plane(
    __m128i* __restrict dst_p,
    const __m128i* __restrict ev_p,
    const uint8_t* __restrict wp,
    uint32_t jb, bool zero_init) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i z = _mm_setzero_si128();
    __m128i a0 = zero_init ? z : dst_p[0];
    __m128i a1 = z, a2 = z, a3 = z, a4 = z, a5 = z, a6 = z, a7 = z;
    if constexpr (NR >= 2u) { if (!zero_init) a1 = dst_p[1]; }
    if constexpr (NR >= 3u) { if (!zero_init) a2 = dst_p[2]; }
    if constexpr (NR >= 4u) { if (!zero_init) a3 = dst_p[3]; }
    if constexpr (NR >= 5u) { if (!zero_init) a4 = dst_p[4]; }
    if constexpr (NR >= 6u) { if (!zero_init) a5 = dst_p[5]; }
    if constexpr (NR >= 7u) { if (!zero_init) a6 = dst_p[6]; }
    if constexpr (NR >= 8u) { if (!zero_init) a7 = dst_p[7]; }
    auto mac128 = [](__m128i& acc, uint8_t c, __m128i lo, __m128i hi) noexcept {
        const NibblePair& e = kNibblePairTbl.entry[c];
        const __m128i tl = _mm_load_si128(reinterpret_cast<const __m128i*>(e.lo));
        const __m128i th = _mm_load_si128(reinterpret_cast<const __m128i*>(e.hi));
        acc = _mm_xor_si128(acc, _mm_xor_si128(_mm_shuffle_epi8(tl, lo), _mm_shuffle_epi8(th, hi)));
    };
    for (uint32_t j = 0u; j < jb; ++j) {
        const __m128i s = ev_p[j];
        const __m128i lo = _mm_and_si128(s, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(s, 4), mask0f);
        const uint8_t* w = wp + static_cast<size_t>(j) * 8u;
        mac128(a0, w[0], lo, hi);
        if constexpr (NR >= 2u) mac128(a1, w[1], lo, hi);
        if constexpr (NR >= 3u) mac128(a2, w[2], lo, hi);
        if constexpr (NR >= 4u) mac128(a3, w[3], lo, hi);
        if constexpr (NR >= 5u) mac128(a4, w[4], lo, hi);
        if constexpr (NR >= 6u) mac128(a5, w[5], lo, hi);
        if constexpr (NR >= 7u) mac128(a6, w[6], lo, hi);
        if constexpr (NR >= 8u) mac128(a7, w[7], lo, hi);
    }
    dst_p[0] = a0;
    if constexpr (NR >= 2u) dst_p[1] = a1;
    if constexpr (NR >= 3u) dst_p[2] = a2;
    if constexpr (NR >= 4u) dst_p[3] = a3;
    if constexpr (NR >= 5u) dst_p[4] = a4;
    if constexpr (NR >= 6u) dst_p[5] = a5;
    if constexpr (NR >= 7u) dst_p[6] = a6;
    if constexpr (NR >= 8u) dst_p[7] = a7;
}

CHEETAH_NOINLINE void pk_toom7_tail64_reconstruct_row(
    uint8_t* __restrict dp,
    const __m128i (*__restrict acc)[8],
    uint32_t r, bool first_batch) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    auto* d128 = reinterpret_cast<__m128i*>(dp);
    auto mul_nib128 = [](__m128i lo, __m128i hi, uint8_t c) noexcept -> __m128i {
        const NibblePair& e = kNibblePairTbl.entry[c];
        const __m128i tl = _mm_load_si128(reinterpret_cast<const __m128i*>(e.lo));
        const __m128i th = _mm_load_si128(reinterpret_cast<const __m128i*>(e.hi));
        return _mm_xor_si128(_mm_shuffle_epi8(tl, lo), _mm_shuffle_epi8(th, hi));
    };
    auto add_pair128 = [&](__m128i& u, __m128i& v, __m128i x, uint8_t cu, uint8_t cv) noexcept {
        const __m128i lo = _mm_and_si128(x, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), mask0f);
        u = _mm_xor_si128(u, mul_nib128(lo, hi, cu));
        v = _mm_xor_si128(v, mul_nib128(lo, hi, cv));
#if defined(__GNUC__) && !defined(__clang__)
#if defined(__AVX512VL__)
        __asm__("" : "+v"(u), "+v"(v));
#else
        __asm__("" : "+x"(u), "+x"(v));
#endif
#endif
    };
    {
        __m128i c0 = first_batch ? _mm_setzero_si128() : _mm_loadu_si128(d128);
        __m128i c1 = first_batch ? _mm_setzero_si128() : _mm_loadu_si128(d128 + 1);
        add_pair128(c0, c1, acc[0][r], 0xBDu, 0x2Eu);
        add_pair128(c0, c1, acc[2][r], 0x89u, 0x69u);
        add_pair128(c0, c1, acc[3][r], 0x03u, 0x4Du);
        add_pair128(c0, c1, acc[4][r], 0x67u, 0xF4u);
        add_pair128(c0, c1, acc[5][r], 0xBEu, 0x19u);
        add_pair128(c0, c1, acc[6][r], 0x66u, 0x8Eu);
        _mm_storeu_si128(d128, c0);
        _mm_storeu_si128(d128 + 1, c1);
    }
#if defined(__GNUC__) && !defined(__clang__) && !defined(__AVX512VL__)
    __asm__("" : "+r"(acc));
#endif
    {
        __m128i c2 = first_batch ? _mm_setzero_si128() : _mm_loadu_si128(d128 + 2);
        __m128i c3 = first_batch ? _mm_setzero_si128() : _mm_loadu_si128(d128 + 3);
        add_pair128(c2, c3, _mm_xor_si128(acc[0][r], acc[1][r]), 0xBDu, 0x2Eu);
        add_pair128(c2, c3, _mm_xor_si128(acc[3][r], acc[4][r]), 0x64u, 0xB9u);
        add_pair128(c2, c3, _mm_xor_si128(acc[5][r], acc[6][r]), 0xD8u, 0x97u);
        _mm_storeu_si128(d128 + 2, c2);
        _mm_storeu_si128(d128 + 3, c3);
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void pk_toom7_tail64_vpshufb(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t (*__restrict w7)[kPkToom7Chunk * 8u],
    uint32_t cur_n, size_t off_pos, bool first_batch) noexcept {
    alignas(64) __m128i ev[7][kPkToom7JB];
    alignas(64) __m128i acc[7][8];
    for (uint32_t j0 = 0u; j0 < cur_n; j0 += kPkToom7JB) {
        const uint32_t jb = (j0 + kPkToom7JB <= cur_n) ? kPkToom7JB : (cur_n - j0);
        pk_toom7_tail64_eval(ev, srcs + j0, jb, off_pos);
        const bool zi = (j0 == 0u);
        for (uint32_t p = 0u; p < 7u; ++p) {
            pk_toom7_tail64_accum_plane<NR>(acc[p], ev[p], w7[p] + static_cast<size_t>(j0) * 8u, jb, zi);
        }
    }
    for (uint32_t r = 0u; r < NR; ++r) {
        pk_toom7_tail64_reconstruct_row(dsts[r] + off_pos, acc, r, first_batch);
    }
}

CHEETAH_FORCE_INLINE __m256i pk_toom7_lut256_lo(uint8_t c) noexcept {
    return _mm256_broadcastsi128_si256(
        _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[c].lo)));
}
CHEETAH_FORCE_INLINE __m256i pk_toom7_lut256_hi(uint8_t c) noexcept {
    return _mm256_broadcastsi128_si256(
        _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[c].hi)));
}
CHEETAH_FORCE_INLINE __m256i pk_toom7_mul256_lut(__m256i x, __m256i tl, __m256i th,
                                                 __m256i mask0f) noexcept {
    const __m256i lo = _mm256_and_si256(x, mask0f);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask0f);
    return _mm256_xor_si256(_mm256_shuffle_epi8(tl, lo), _mm256_shuffle_epi8(th, hi));
}
CHEETAH_FORCE_INLINE __m256i pk_toom7_mul256(__m256i x, uint8_t c, __m256i mask0f) noexcept {
    return pk_toom7_mul256_lut(x, pk_toom7_lut256_lo(c), pk_toom7_lut256_hi(c), mask0f);
}

CHEETAH_NOINLINE void pk_toom7_avx2_eval_strip128(
    __m256i (*__restrict ev)[kPkToom7JB],
    const uint8_t* const* __restrict srcs,
    uint32_t jb, size_t off_pos) noexcept {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    // Keep only invA (0x6C) LUTs hoisted; load zeta (0xD7) & gamma (0x2E) on demand -> 0 YMM spills on 16-YMM AVX2!
    const __m256i invA_lo = pk_toom7_lut256_lo(0x6Cu);
    const __m256i invA_hi = pk_toom7_lut256_hi(0x6Cu);
    for (uint32_t j = 0u; j < jb; ++j) {
        const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + off_pos);
        const __m256i a0 = _mm256_loadu_si256(sp);
        const __m256i a1 = _mm256_loadu_si256(sp + 1);
        const __m256i a2 = _mm256_loadu_si256(sp + 2);
        const __m256i a3 = _mm256_loadu_si256(sp + 3);
        const __m256i m1 = pk_toom7_mul256_lut(a1, invA_lo, invA_hi, mask0f);
        const __m256i m3 = pk_toom7_mul256_lut(a3, invA_lo, invA_hi, mask0f);
        const __m256i bz = _mm256_xor_si256(a2, m3);
        const __m256i mz = pk_toom7_mul256(bz, 0xD7u, mask0f);
        const __m256i e3 = _mm256_xor_si256(_mm256_xor_si256(a0, m1), mz);
        ev[0][j] = a0;
        ev[1][j] = _mm256_xor_si256(a0, a2);
        ev[2][j] = a3;
        ev[3][j] = e3;
        ev[4][j] = _mm256_xor_si256(e3, bz);
        const __m256i s23 = _mm256_xor_si256(a2, a3);
        const __m256i g_lo = pk_toom7_lut256_lo(0x2Eu);
        const __m256i g_hi = pk_toom7_lut256_hi(0x2Eu);
        const __m256i mg1 = pk_toom7_mul256_lut(_mm256_xor_si256(m1, s23), g_lo, g_hi, mask0f);
        const __m256i mg2 = pk_toom7_mul256_lut(m3, g_lo, g_hi, mask0f);
        const __m256i e5 = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(a0, a1), a3), mg1);
        ev[5][j] = e5;
        ev[6][j] = _mm256_xor_si256(_mm256_xor_si256(e5, s23), mg2);
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void pk_toom7_avx2_accum_plane128(
    __m256i* __restrict dst_p,
    const __m256i* __restrict ev_p,
    const uint8_t* __restrict wp,
    uint32_t jb, bool zero_init) noexcept {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i z = _mm256_setzero_si256();
    __m256i a0 = zero_init ? z : dst_p[0];
    __m256i a1 = z, a2 = z, a3 = z, a4 = z, a5 = z, a6 = z, a7 = z;
    if constexpr (NR >= 2u) { if (!zero_init) a1 = dst_p[1]; }
    if constexpr (NR >= 3u) { if (!zero_init) a2 = dst_p[2]; }
    if constexpr (NR >= 4u) { if (!zero_init) a3 = dst_p[3]; }
    if constexpr (NR >= 5u) { if (!zero_init) a4 = dst_p[4]; }
    if constexpr (NR >= 6u) { if (!zero_init) a5 = dst_p[5]; }
    if constexpr (NR >= 7u) { if (!zero_init) a6 = dst_p[6]; }
    if constexpr (NR >= 8u) { if (!zero_init) a7 = dst_p[7]; }
    auto mac256 = [](__m256i& acc, uint8_t c, __m256i lo, __m256i hi) noexcept {
        const __m256i tl = pk_toom7_lut256_lo(c);
        const __m256i th = pk_toom7_lut256_hi(c);
        acc = _mm256_xor_si256(acc, _mm256_xor_si256(_mm256_shuffle_epi8(tl, lo),
                                                     _mm256_shuffle_epi8(th, hi)));
    };
    for (uint32_t j = 0u; j < jb; ++j) {
        const __m256i s = ev_p[j];
        const __m256i lo = _mm256_and_si256(s, mask0f);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(s, 4), mask0f);
        const uint8_t* w = wp + static_cast<size_t>(j) * 8u;
        mac256(a0, w[0], lo, hi);
        if constexpr (NR >= 2u) mac256(a1, w[1], lo, hi);
        if constexpr (NR >= 3u) mac256(a2, w[2], lo, hi);
        if constexpr (NR >= 4u) mac256(a3, w[3], lo, hi);
        if constexpr (NR >= 5u) mac256(a4, w[4], lo, hi);
        if constexpr (NR >= 6u) mac256(a5, w[5], lo, hi);
        if constexpr (NR >= 7u) mac256(a6, w[6], lo, hi);
        if constexpr (NR >= 8u) mac256(a7, w[7], lo, hi);
    }
    dst_p[0] = a0;
    if constexpr (NR >= 2u) dst_p[1] = a1;
    if constexpr (NR >= 3u) dst_p[2] = a2;
    if constexpr (NR >= 4u) dst_p[3] = a3;
    if constexpr (NR >= 5u) dst_p[4] = a4;
    if constexpr (NR >= 6u) dst_p[5] = a5;
    if constexpr (NR >= 7u) dst_p[6] = a6;
    if constexpr (NR >= 8u) dst_p[7] = a7;
}

CHEETAH_NOINLINE void pk_toom7_avx2_reconstruct_row128(
    uint8_t* __restrict dp_bytes,
    const __m256i (*__restrict acc)[8],
    uint32_t r, bool first_batch) noexcept {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    auto* dp = reinterpret_cast<__m256i*>(dp_bytes);
    auto mul_nib256 = [](__m256i lo, __m256i hi, uint8_t c) noexcept -> __m256i {
        const __m256i tl = pk_toom7_lut256_lo(c);
        const __m256i th = pk_toom7_lut256_hi(c);
        return _mm256_xor_si256(_mm256_shuffle_epi8(tl, lo), _mm256_shuffle_epi8(th, hi));
    };
    auto add_pair256 = [&](__m256i& u, __m256i& v, __m256i x, uint8_t cu, uint8_t cv) noexcept {
        const __m256i lo = _mm256_and_si256(x, mask0f);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask0f);
        u = _mm256_xor_si256(u, mul_nib256(lo, hi, cu));
        v = _mm256_xor_si256(v, mul_nib256(lo, hi, cv));
#if defined(__GNUC__) && !defined(__clang__)
#if defined(__AVX512VL__)
        __asm__("" : "+v"(u), "+v"(v));
#else
        __asm__("" : "+x"(u), "+x"(v));
#endif
#endif
    };
    {
        __m256i c0 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp);
        __m256i c1 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp + 1);
        add_pair256(c0, c1, acc[0][r], 0xBDu, 0x2Eu);
        add_pair256(c0, c1, acc[2][r], 0x89u, 0x69u);
        add_pair256(c0, c1, acc[3][r], 0x03u, 0x4Du);
        add_pair256(c0, c1, acc[4][r], 0x67u, 0xF4u);
        add_pair256(c0, c1, acc[5][r], 0xBEu, 0x19u);
        add_pair256(c0, c1, acc[6][r], 0x66u, 0x8Eu);
        _mm256_storeu_si256(dp, c0);
        _mm256_storeu_si256(dp + 1, c1);
    }
#if defined(__GNUC__) && !defined(__clang__) && !defined(__AVX512VL__)
    __asm__("" : "+r"(acc));
#endif
    {
        __m256i c2 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp + 2);
        __m256i c3 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp + 3);
        add_pair256(c2, c3, _mm256_xor_si256(acc[0][r], acc[1][r]), 0xBDu, 0x2Eu);
        add_pair256(c2, c3, _mm256_xor_si256(acc[3][r], acc[4][r]), 0x64u, 0xB9u);
        add_pair256(c2, c3, _mm256_xor_si256(acc[5][r], acc[6][r]), 0xD8u, 0x97u);
        _mm256_storeu_si256(dp + 2, c2);
        _mm256_storeu_si256(dp + 3, c3);
    }
}

#if defined(CHEETAH_PK_IMPL_AVX512)
template <uint32_t NR>
CHEETAH_NOINLINE void pk_toom7_tail128_vpshufb(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t (*__restrict w7)[kPkToom7Chunk * 8u],
    uint32_t cur_n, size_t off_pos, bool first_batch) noexcept {
    alignas(64) __m256i ev128[7][kPkToom7JB];
    alignas(64) __m256i acc128[7][8];
    for (uint32_t j0 = 0u; j0 < cur_n; j0 += kPkToom7JB) {
        const uint32_t jb = (j0 + kPkToom7JB <= cur_n) ? kPkToom7JB : (cur_n - j0);
        pk_toom7_avx2_eval_strip128(ev128, srcs + j0, jb, off_pos);
        const bool zi = (j0 == 0u);
        for (uint32_t p = 0u; p < 7u; ++p) {
            pk_toom7_avx2_accum_plane128<NR>(acc128[p], ev128[p], w7[p] + static_cast<size_t>(j0) * 8u, jb, zi);
        }
    }
    for (uint32_t r = 0u; r < NR; ++r) {
        pk_toom7_avx2_reconstruct_row128(dsts[r] + off_pos, acc128, r, first_batch);
    }
}

// Pure AVX-512F+BW+VL (ZERO GFNI, ZERO DQ, ZERO VBMI, ZERO BMI/POPCNT!)
CHEETAH_FORCE_INLINE __m512i pk_toom7_xor3_512(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi32(a, b, c, 0x96);
}
CHEETAH_FORCE_INLINE __m512i pk_toom7_lut512_lo(uint8_t c) noexcept {
    return _mm512_broadcast_i32x4(
        _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[c].lo)));
}
CHEETAH_FORCE_INLINE __m512i pk_toom7_lut512_hi(uint8_t c) noexcept {
    return _mm512_broadcast_i32x4(
        _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[c].hi)));
}
CHEETAH_FORCE_INLINE __m512i pk_toom7_mul512_lut(__m512i x, __m512i tl, __m512i th,
                                                 __m512i mask0f) noexcept {
    const __m512i lo = _mm512_and_si512(x, mask0f);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask0f);
    return _mm512_xor_si512(_mm512_shuffle_epi8(tl, lo), _mm512_shuffle_epi8(th, hi));
}
CHEETAH_FORCE_INLINE __m512i pk_toom7_mul512(__m512i x, uint8_t c, __m512i mask0f) noexcept {
    return pk_toom7_mul512_lut(x, pk_toom7_lut512_lo(c), pk_toom7_lut512_hi(c), mask0f);
}

CHEETAH_NOINLINE void pk_toom7_avx512_eval_strip256(
    __m512i (*__restrict ev)[kPkToom7Avx512JB],
    const uint8_t* const* __restrict srcs,
    uint32_t jb, size_t off_pos) noexcept {
    const __m512i mask0f   = _mm512_set1_epi8(0x0F);
    const __m512i invA_lo  = pk_toom7_lut512_lo(0x6Cu);
    const __m512i invA_hi  = pk_toom7_lut512_hi(0x6Cu);
    const __m512i zeta_lo  = pk_toom7_lut512_lo(0xD7u);
    const __m512i zeta_hi  = pk_toom7_lut512_hi(0xD7u);
    const __m512i gamma_lo = pk_toom7_lut512_lo(0x2Eu);
    const __m512i gamma_hi = pk_toom7_lut512_hi(0x2Eu);
    for (uint32_t j = 0u; j < jb; ++j) {
        const uint8_t* sp = srcs[j] + off_pos;
        const __m512i w0 = _mm512_loadu_si512(sp);
        const __m512i w1 = _mm512_loadu_si512(sp + 64u);
        const __m512i w2 = _mm512_loadu_si512(sp + 128u);
        const __m512i w3 = _mm512_loadu_si512(sp + 192u);
        const __m512i a0 = _mm512_shuffle_i64x2(w0, w2, 0x44);
        const __m512i a1 = _mm512_shuffle_i64x2(w0, w2, 0xEE);
        const __m512i a2 = _mm512_shuffle_i64x2(w1, w3, 0x44);
        const __m512i a3 = _mm512_shuffle_i64x2(w1, w3, 0xEE);
        const __m512i m1  = pk_toom7_mul512_lut(a1, invA_lo, invA_hi, mask0f);
        const __m512i m3  = pk_toom7_mul512_lut(a3, invA_lo, invA_hi, mask0f);
        const __m512i bz  = _mm512_xor_si512(a2, m3);
        const __m512i mz  = pk_toom7_mul512_lut(bz, zeta_lo, zeta_hi, mask0f);
        const __m512i s23 = _mm512_xor_si512(a2, a3);
        const __m512i mg1 = pk_toom7_mul512_lut(_mm512_xor_si512(m1, s23), gamma_lo, gamma_hi, mask0f);
        const __m512i mg2 = pk_toom7_mul512_lut(m3, gamma_lo, gamma_hi, mask0f);
        const __m512i e3  = pk_toom7_xor3_512(a0, m1, mz);
        const __m512i e5  = _mm512_xor_si512(pk_toom7_xor3_512(a0, a1, a3), mg1);
        ev[0][j] = a0;
        ev[1][j] = _mm512_xor_si512(a0, a2);
        ev[2][j] = a3;
        ev[3][j] = e3;
        ev[4][j] = _mm512_xor_si512(e3, bz);
        ev[5][j] = e5;
        ev[6][j] = pk_toom7_xor3_512(e5, s23, mg2);
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void pk_toom7_avx512_accum_plane256(
    __m512i* __restrict dst_p,
    const __m512i* __restrict ev_p,
    const uint8_t* __restrict wp,
    uint32_t jb, bool zero_init) noexcept {
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    __m512i a0 = zero_init ? z : dst_p[0];
    __m512i a1 = z, a2 = z, a3 = z, a4 = z, a5 = z, a6 = z, a7 = z;
    if constexpr (NR >= 2u) { if (!zero_init) a1 = dst_p[1]; }
    if constexpr (NR >= 3u) { if (!zero_init) a2 = dst_p[2]; }
    if constexpr (NR >= 4u) { if (!zero_init) a3 = dst_p[3]; }
    if constexpr (NR >= 5u) { if (!zero_init) a4 = dst_p[4]; }
    if constexpr (NR >= 6u) { if (!zero_init) a5 = dst_p[5]; }
    if constexpr (NR >= 7u) { if (!zero_init) a6 = dst_p[6]; }
    if constexpr (NR >= 8u) { if (!zero_init) a7 = dst_p[7]; }
    auto mac512 = [](__m512i& acc, uint8_t c, __m512i lo, __m512i hi) noexcept {
        const __m512i tl = pk_toom7_lut512_lo(c);
        const __m512i th = pk_toom7_lut512_hi(c);
        acc = pk_toom7_xor3_512(acc, _mm512_shuffle_epi8(tl, lo), _mm512_shuffle_epi8(th, hi));
    };
    for (uint32_t j = 0u; j < jb; ++j) {
        const __m512i s = ev_p[j];
        const __m512i lo = _mm512_and_si512(s, mask0f);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(s, 4), mask0f);
        const uint8_t* w = wp + static_cast<size_t>(j) * 8u;
        mac512(a0, w[0], lo, hi);
        if constexpr (NR >= 2u) mac512(a1, w[1], lo, hi);
        if constexpr (NR >= 3u) mac512(a2, w[2], lo, hi);
        if constexpr (NR >= 4u) mac512(a3, w[3], lo, hi);
        if constexpr (NR >= 5u) mac512(a4, w[4], lo, hi);
        if constexpr (NR >= 6u) mac512(a5, w[5], lo, hi);
        if constexpr (NR >= 7u) mac512(a6, w[6], lo, hi);
        if constexpr (NR >= 8u) mac512(a7, w[7], lo, hi);
    }
    dst_p[0] = a0;
    if constexpr (NR >= 2u) dst_p[1] = a1;
    if constexpr (NR >= 3u) dst_p[2] = a2;
    if constexpr (NR >= 4u) dst_p[3] = a3;
    if constexpr (NR >= 5u) dst_p[4] = a4;
    if constexpr (NR >= 6u) dst_p[5] = a5;
    if constexpr (NR >= 7u) dst_p[6] = a6;
    if constexpr (NR >= 8u) dst_p[7] = a7;
}

template <uint32_t AccCols = 8u>
CHEETAH_NOINLINE void pk_toom7_avx512_reconstruct_row256(
    uint8_t* __restrict dp,
    const __m512i (*__restrict acc)[AccCols],
    uint32_t r, bool first_batch) noexcept {
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    auto add_pair512 = [&](__m512i& u, __m512i& v, __m512i x, uint8_t cu, uint8_t cv) noexcept {
        const __m512i lo = _mm512_and_si512(x, mask0f);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask0f);
        u = pk_toom7_xor3_512(u, _mm512_shuffle_epi8(pk_toom7_lut512_lo(cu), lo),
                                 _mm512_shuffle_epi8(pk_toom7_lut512_hi(cu), hi));
        v = pk_toom7_xor3_512(v, _mm512_shuffle_epi8(pk_toom7_lut512_lo(cv), lo),
                                 _mm512_shuffle_epi8(pk_toom7_lut512_hi(cv), hi));
    };
    const __m512i p0 = acc[0][r], p1 = acc[1][r], p2 = acc[2][r];
    const __m512i p3 = acc[3][r], p4 = acc[4][r], p5 = acc[5][r], p6 = acc[6][r];
    {
        __m512i c0 = _mm512_setzero_si512();
        __m512i c1 = _mm512_setzero_si512();
        add_pair512(c0, c1, p0, 0xBDu, 0x2Eu);
        add_pair512(c0, c1, p2, 0x89u, 0x69u);
        add_pair512(c0, c1, p3, 0x03u, 0x4Du);
        add_pair512(c0, c1, p4, 0x67u, 0xF4u);
        add_pair512(c0, c1, p5, 0xBEu, 0x19u);
        add_pair512(c0, c1, p6, 0x66u, 0x8Eu);
        __m512i o0 = _mm512_shuffle_i64x2(c0, c1, 0x44);
        __m512i o2 = _mm512_shuffle_i64x2(c0, c1, 0xEE);
        if (!first_batch) {
            o0 = _mm512_xor_si512(o0, _mm512_loadu_si512(dp));
            o2 = _mm512_xor_si512(o2, _mm512_loadu_si512(dp + 128u));
        }
        _mm512_storeu_si512(dp, o0);
        _mm512_storeu_si512(dp + 128u, o2);
    }
    {
        __m512i c2 = _mm512_setzero_si512();
        __m512i c3 = _mm512_setzero_si512();
        add_pair512(c2, c3, _mm512_xor_si512(p0, p1), 0xBDu, 0x2Eu);
        add_pair512(c2, c3, _mm512_xor_si512(p3, p4), 0x64u, 0xB9u);
        add_pair512(c2, c3, _mm512_xor_si512(p5, p6), 0xD8u, 0x97u);
        __m512i o1 = _mm512_shuffle_i64x2(c2, c3, 0x44);
        __m512i o3 = _mm512_shuffle_i64x2(c2, c3, 0xEE);
        if (!first_batch) {
            o1 = _mm512_xor_si512(o1, _mm512_loadu_si512(dp + 64u));
            o3 = _mm512_xor_si512(o3, _mm512_loadu_si512(dp + 192u));
        }
        _mm512_storeu_si512(dp + 64u, o1);
        _mm512_storeu_si512(dp + 192u, o3);
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void pk_toom7_avx512_exec_256s(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t (*__restrict w7)[kPkToom7Chunk * 8u],
    uint32_t cur_n, size_t off, size_t n256_bytes, bool first_batch) noexcept {
    alignas(64) __m512i ev[7][kPkToom7Avx512JB];
    alignas(64) __m512i acc[7][NR];
    for (size_t pos = 0u; n256_bytes - pos >= 256u; pos += 256u) {
        for (uint32_t j0 = 0u; j0 < cur_n; ) {
            const uint32_t rem_j = cur_n - j0;
            const uint32_t jb = (rem_j < kPkToom7Avx512JB) ? rem_j : kPkToom7Avx512JB;
            pk_toom7_avx512_eval_strip256(ev, srcs + j0, jb, off + pos);
            const bool zi = (j0 == 0u);
            for (uint32_t p = 0u; p < 7u; ++p) {
                pk_toom7_avx512_accum_plane256<NR>(acc[p], ev[p], w7[p] + static_cast<size_t>(j0) * 8u, jb, zi);
            }
            j0 += jb;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            pk_toom7_avx512_reconstruct_row256<NR>(dsts[r] + off + pos, acc, r, first_batch);
        }
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void pk_toom7_avx512_exec_chunk(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t (*__restrict w7)[kPkToom7Chunk * 8u],
    uint32_t cur_n, size_t off, size_t len, bool first_batch) noexcept {
    size_t pos = 0u;
    const size_t full256 = len & ~size_t(255u);
    if (full256 > 0u) {
        pk_toom7_avx512_exec_256s<NR>(dsts, srcs, w7, cur_n, off, full256, first_batch);
        pos = full256;
    }
    if (len - pos >= 128u) {
        pk_toom7_tail128_vpshufb<NR>(dsts, srcs, w7, cur_n, off + pos, first_batch);
        pos += 128u;
    }
    if (len - pos >= 64u) {
        pk_toom7_tail64_vpshufb<NR>(dsts, srcs, w7, cur_n, off + pos, first_batch);
    }
}

inline void pk_toom7_avx512_dispatch_nr(
    uint32_t nr, uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t (*__restrict w7)[kPkToom7Chunk * 8u],
    uint32_t cur_n, size_t off, size_t len, bool first_batch) noexcept {
    switch (nr) {
        case 8u: pk_toom7_avx512_exec_chunk<8u>(dsts, srcs, w7, cur_n, off, len, first_batch); break;
        case 7u: pk_toom7_avx512_exec_chunk<7u>(dsts, srcs, w7, cur_n, off, len, first_batch); break;
        case 6u: pk_toom7_avx512_exec_chunk<6u>(dsts, srcs, w7, cur_n, off, len, first_batch); break;
        case 5u: pk_toom7_avx512_exec_chunk<5u>(dsts, srcs, w7, cur_n, off, len, first_batch); break;
        default: pk_toom7_avx512_exec_chunk<4u>(dsts, srcs, w7, cur_n, off, len, first_batch); break;
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void pk_avx512_accum_plane512(
    __m512i (*__restrict dst_p)[2],
    const __m512i (*__restrict ev_p)[2],
    const uint8_t* __restrict wp,
    uint32_t jb, bool zero_init) noexcept {
    // 2-ZMM-wide (128B/plane) split-nibble MAC: each kNibblePairTbl load multiplies BOTH halves
    // (2x fewer vbroadcasti32x4 loads, 16 acc + 1 mask + 4 nib + 2 lut + 2 tmp = 25/32 ZMMs, 0 spills!).
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    __m512i a0_0 = zero_init ? z : dst_p[0][0], a0_1 = zero_init ? z : dst_p[0][1];
    __m512i a1_0 = z, a1_1 = z, a2_0 = z, a2_1 = z, a3_0 = z, a3_1 = z;
    __m512i a4_0 = z, a4_1 = z, a5_0 = z, a5_1 = z, a6_0 = z, a6_1 = z, a7_0 = z, a7_1 = z;
    if constexpr (NR >= 2u) { if (!zero_init) { a1_0 = dst_p[1][0]; a1_1 = dst_p[1][1]; } }
    if constexpr (NR >= 3u) { if (!zero_init) { a2_0 = dst_p[2][0]; a2_1 = dst_p[2][1]; } }
    if constexpr (NR >= 4u) { if (!zero_init) { a3_0 = dst_p[3][0]; a3_1 = dst_p[3][1]; } }
    if constexpr (NR >= 5u) { if (!zero_init) { a4_0 = dst_p[4][0]; a4_1 = dst_p[4][1]; } }
    if constexpr (NR >= 6u) { if (!zero_init) { a5_0 = dst_p[5][0]; a5_1 = dst_p[5][1]; } }
    if constexpr (NR >= 7u) { if (!zero_init) { a6_0 = dst_p[6][0]; a6_1 = dst_p[6][1]; } }
    if constexpr (NR >= 8u) { if (!zero_init) { a7_0 = dst_p[7][0]; a7_1 = dst_p[7][1]; } }
    auto mac2 = [](__m512i& x0, __m512i& x1, const uint8_t* wp_j, uint32_t r,
                   __m512i l0, __m512i h0, __m512i l1, __m512i h1) noexcept {
        const uint8_t c = wp_j[r];
        const __m512i tl = pk_toom7_lut512_lo(c);
        const __m512i th = pk_toom7_lut512_hi(c);
        x0 = pk_toom7_xor3_512(x0, _mm512_shuffle_epi8(tl, l0), _mm512_shuffle_epi8(th, h0));
        x1 = pk_toom7_xor3_512(x1, _mm512_shuffle_epi8(tl, l1), _mm512_shuffle_epi8(th, h1));
#if defined(__GNUC__) && !defined(__clang__)
        if constexpr (NR >= 7u) {
            __asm__("" : "+v"(x0), "+v"(x1));
        }
#endif
    };
    for (uint32_t j = 0u; j < jb; ++j) {
        __m512i s0 = ev_p[j][0];
        __m512i s1 = ev_p[j][1];
#if defined(__GNUC__) && !defined(__clang__)
        __asm__("" : "+v"(s0), "+v"(s1));
#endif
        __m512i l0 = _mm512_and_si512(s0, mask0f);
        __m512i h0 = _mm512_and_si512(_mm512_srli_epi16(s0, 4), mask0f);
        __m512i l1 = _mm512_and_si512(s1, mask0f);
        __m512i h1 = _mm512_and_si512(_mm512_srli_epi16(s1, 4), mask0f);
#if defined(__clang__)
        if constexpr (NR >= 7u) {
            __asm__("" : "+v"(l0), "+v"(h0), "+v"(l1), "+v"(h1));
        }
#endif
        const uint8_t* w = wp + static_cast<size_t>(j) * 8u;
        mac2(a0_0, a0_1, w, 0u, l0, h0, l1, h1);
        if constexpr (NR >= 2u) mac2(a1_0, a1_1, w, 1u, l0, h0, l1, h1);
        if constexpr (NR >= 3u) mac2(a2_0, a2_1, w, 2u, l0, h0, l1, h1);
        if constexpr (NR >= 4u) mac2(a3_0, a3_1, w, 3u, l0, h0, l1, h1);
        if constexpr (NR >= 5u) mac2(a4_0, a4_1, w, 4u, l0, h0, l1, h1);
        if constexpr (NR >= 6u) mac2(a5_0, a5_1, w, 5u, l0, h0, l1, h1);
        if constexpr (NR >= 7u) mac2(a6_0, a6_1, w, 6u, l0, h0, l1, h1);
        if constexpr (NR >= 8u) mac2(a7_0, a7_1, w, 7u, l0, h0, l1, h1);
    }
    dst_p[0][0] = a0_0; dst_p[0][1] = a0_1;
    if constexpr (NR >= 2u) { dst_p[1][0] = a1_0; dst_p[1][1] = a1_1; }
    if constexpr (NR >= 3u) { dst_p[2][0] = a2_0; dst_p[2][1] = a2_1; }
    if constexpr (NR >= 4u) { dst_p[3][0] = a3_0; dst_p[3][1] = a3_1; }
    if constexpr (NR >= 5u) { dst_p[4][0] = a4_0; dst_p[4][1] = a4_1; }
    if constexpr (NR >= 6u) { dst_p[5][0] = a5_0; dst_p[5][1] = a5_1; }
    if constexpr (NR >= 7u) { dst_p[6][0] = a6_0; dst_p[6][1] = a6_1; }
    if constexpr (NR >= 8u) { dst_p[7][0] = a7_0; dst_p[7][1] = a7_1; }
}

template <uint32_t NR>
CHEETAH_NOINLINE void pk_toom7_avx512_accum_all7_256(
    __m512i (*__restrict acc)[NR],
    const __m512i (*__restrict ev)[kPkToom7Avx512JB],
    const uint8_t* const w7_planes[7],
    uint32_t j0, uint32_t jb, bool zero_init) noexcept {
    for (uint32_t p = 0u; p < 7u; ++p) {
        const uint8_t* wp = w7_planes[p] + static_cast<size_t>(j0) * 8u;
        pk_toom7_avx512_accum_plane256<NR>(acc[p], ev[p], wp, jb, zero_init);
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void pk_toom7_avx512_precomp_256s(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w7_planes[7],
    uint32_t count, size_t off, size_t n256_bytes, bool first_batch) noexcept {
    alignas(64) __m512i ev[7][kPkToom7Avx512JB];
    alignas(64) __m512i acc[7][NR];
    for (size_t pos = 0u; n256_bytes - pos >= 256u; pos += 256u) {
        for (uint32_t j0 = 0u; j0 < count; ) {
            const uint32_t rem_j = count - j0;
            const uint32_t jb = (rem_j < kPkToom7Avx512JB) ? rem_j : kPkToom7Avx512JB;
            pk_toom7_avx512_eval_strip256(ev, srcs + j0, jb, off + pos);
            const bool zi = (j0 == 0u);
            pk_toom7_avx512_accum_all7_256<NR>(acc, ev, w7_planes, j0, jb, zi);
            j0 += jb;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            pk_toom7_avx512_reconstruct_row256<NR>(dsts[r] + off + pos, acc, r, first_batch);
        }
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void pk_toom7_avx512_precomp_tail(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w7_planes[7],
    uint32_t count, size_t off, size_t rem, bool first_batch) noexcept {
    size_t pos = 0u;
    if (rem >= 128u) {
        alignas(64) __m256i ev128[7][kPkToom7JB];
        alignas(64) __m256i acc128[7][8];
        for (uint32_t j0 = 0u; j0 < count; ) {
            const uint32_t rem_j = count - j0;
            const uint32_t jb = (rem_j < kPkToom7JB) ? rem_j : kPkToom7JB;
            pk_toom7_avx2_eval_strip128(ev128, srcs + j0, jb, off + pos);
            const bool zi = (j0 == 0u);
            for (uint32_t p = 0u; p < 7u; ++p) {
                const uint8_t* wp = w7_planes[p] + static_cast<size_t>(j0) * 8u;
                pk_toom7_avx2_accum_plane128<NR>(acc128[p], ev128[p], wp, jb, zi);
            }
            j0 += jb;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            pk_toom7_avx2_reconstruct_row128(dsts[r] + off + pos, acc128, r, first_batch);
        }
        pos += 128u;
    }
    if (rem - pos >= 64u) {
        alignas(64) __m128i ev64[7][kPkToom7JB];
        alignas(64) __m128i acc64[7][8];
        for (uint32_t j0 = 0u; j0 < count; ) {
            const uint32_t rem_j = count - j0;
            const uint32_t jb = (rem_j < kPkToom7JB) ? rem_j : kPkToom7JB;
            pk_toom7_tail64_eval(ev64, srcs + j0, jb, off + pos);
            const bool zi = (j0 == 0u);
            for (uint32_t p = 0u; p < 7u; ++p) {
                const uint8_t* wp = w7_planes[p] + static_cast<size_t>(j0) * 8u;
                pk_toom7_tail64_accum_plane<NR>(acc64[p], ev64[p], wp, jb, zi);
            }
            j0 += jb;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            pk_toom7_tail64_reconstruct_row(dsts[r] + off + pos, acc64, r, first_batch);
        }
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void pk_toom7_avx512_precomp_exec(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w7_planes[7],
    uint32_t count, size_t off, size_t len, bool first_batch) noexcept {
    const size_t full256 = len & ~size_t(255u);
    if (full256 > 0u) {
        pk_toom7_avx512_precomp_256s<NR>(dsts, srcs, w7_planes, count, off, full256, first_batch);
    }
    if (const size_t rem = len - full256; rem >= 64u) {
        pk_toom7_avx512_precomp_tail<NR>(dsts, srcs, w7_planes, count, off + full256, rem, first_batch);
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void pk_sub16_avx512_precomp_exec(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w3_planes[3],
    uint32_t count, size_t off, size_t len, bool first_batch) noexcept {
    constexpr uint32_t kSub16JB = 2u;
    size_t pos = 0u;
    const size_t full256 = len & ~size_t(255u);
    if (full256 > 0u) {
        alignas(64) __m512i ev[3][kSub16JB][2];
        alignas(64) __m512i acc[3][NR][2];
        for (; full256 - pos >= 256u; pos += 256u) {
            const size_t p_off = off + pos;
            for (uint32_t j0 = 0u; j0 < count; ) {
                const uint32_t rem_j = count - j0;
                const uint32_t jb = (rem_j < kSub16JB) ? rem_j : kSub16JB;
                for (uint32_t j = 0u; j < jb; ++j) {
                    const uint8_t* sp = srcs[j0 + j] + p_off;
                    const __m512i v0 = _mm512_loadu_si512(sp);
                    const __m512i v1 = _mm512_loadu_si512(sp + 64u);
                    const __m512i v2 = _mm512_loadu_si512(sp + 128u);
                    const __m512i v3 = _mm512_loadu_si512(sp + 192u);
                    const __m512i e00 = _mm512_shuffle_i64x2(v0, v1, 0x44);
                    const __m512i e10 = _mm512_shuffle_i64x2(v0, v1, 0xEE);
                    const __m512i e01 = _mm512_shuffle_i64x2(v2, v3, 0x44);
                    const __m512i e11 = _mm512_shuffle_i64x2(v2, v3, 0xEE);
                    ev[0][j][0] = e00;
                    ev[0][j][1] = e01;
                    ev[1][j][0] = e10;
                    ev[1][j][1] = e11;
                    ev[2][j][0] = _mm512_xor_si512(e00, e10);
                    ev[2][j][1] = _mm512_xor_si512(e01, e11);
                }
                const bool zi = (j0 == 0u);
                for (uint32_t p = 0u; p < 3u; ++p) {
                    const uint8_t* wp = w3_planes[p] + static_cast<size_t>(j0) * 8u;
                    pk_avx512_accum_plane512<NR>(acc[p], ev[p], wp, jb, zi);
                }
                j0 += jb;
            }
            for (uint32_t r = 0u; r < NR; ++r) {
                uint8_t* dp = dsts[r] + p_off;
                for (uint32_t h = 0u; h < 2u; ++h) {
                    uint8_t* dph = dp + static_cast<size_t>(h) * 128u;
                    const __m512i p0 = acc[0][r][h];
                    const __m512i lo = _mm512_xor_si512(p0, acc[1][r][h]);
                    const __m512i hi = _mm512_xor_si512(acc[2][r][h], p0);
                    __m512i o0 = _mm512_shuffle_i64x2(lo, hi, 0x44);
                    __m512i o1 = _mm512_shuffle_i64x2(lo, hi, 0xEE);
                    if (!first_batch) {
                        o0 = _mm512_xor_si512(o0, _mm512_loadu_si512(dph));
                        o1 = _mm512_xor_si512(o1, _mm512_loadu_si512(dph + 64u));
                    }
                    _mm512_storeu_si512(dph, o0);
                    _mm512_storeu_si512(dph + 64u, o1);
                }
            }
        }
    }
    if (len - pos >= 128u) {
        alignas(64) __m512i ev[3][kPkToom7JB];
        alignas(64) __m512i acc[3][8];
        const size_t p_off = off + pos;
        for (uint32_t j0 = 0u; j0 < count; ) {
            const uint32_t rem_j = count - j0;
            const uint32_t jb = (rem_j < kPkToom7JB) ? rem_j : kPkToom7JB;
            for (uint32_t j = 0u; j < jb; ++j) {
                const uint8_t* sp = srcs[j0 + j] + p_off;
                const __m512i v0 = _mm512_loadu_si512(sp);
                const __m512i v1 = _mm512_loadu_si512(sp + 64u);
                const __m512i e0 = _mm512_shuffle_i64x2(v0, v1, 0x44);
                const __m512i e1 = _mm512_shuffle_i64x2(v0, v1, 0xEE);
                ev[0][j] = e0;
                ev[1][j] = e1;
                ev[2][j] = _mm512_xor_si512(e0, e1);
            }
            const bool zi = (j0 == 0u);
            for (uint32_t p = 0u; p < 3u; ++p) {
                const uint8_t* wp = w3_planes[p] + static_cast<size_t>(j0) * 8u;
                pk_toom7_avx512_accum_plane256<NR>(acc[p], ev[p], wp, jb, zi);
            }
            j0 += jb;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            uint8_t* dp = dsts[r] + p_off;
            const __m512i lo = _mm512_xor_si512(acc[0][r], acc[1][r]);
            const __m512i hi = _mm512_xor_si512(acc[2][r], acc[0][r]);
            __m512i o0 = _mm512_shuffle_i64x2(lo, hi, 0x44);
            __m512i o1 = _mm512_shuffle_i64x2(lo, hi, 0xEE);
            if (!first_batch) {
                o0 = _mm512_xor_si512(o0, _mm512_loadu_si512(dp));
                o1 = _mm512_xor_si512(o1, _mm512_loadu_si512(dp + 64u));
            }
            _mm512_storeu_si512(dp, o0);
            _mm512_storeu_si512(dp + 64u, o1);
        }
        pos += 128u;
    }
    if (len - pos >= 64u) {
        alignas(64) __m256i ev256[3][kPkToom7JB];
        alignas(64) __m256i acc256[3][8];
        const size_t p_off = off + pos;
        for (uint32_t j0 = 0u; j0 < count; ) {
            const uint32_t rem_j = count - j0;
            const uint32_t jb = (rem_j < kPkToom7JB) ? rem_j : kPkToom7JB;
            for (uint32_t j = 0u; j < jb; ++j) {
                const uint8_t* sp = srcs[j0 + j] + p_off;
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u));
                const __m256i e0 = _mm256_permute2x128_si256(v0, v1, 0x20);
                const __m256i e1 = _mm256_permute2x128_si256(v0, v1, 0x31);
                ev256[0][j] = e0;
                ev256[1][j] = e1;
                ev256[2][j] = _mm256_xor_si256(e0, e1);
            }
            const bool zi = (j0 == 0u);
            for (uint32_t p = 0u; p < 3u; ++p) {
                const uint8_t* wp = w3_planes[p] + static_cast<size_t>(j0) * 8u;
                pk_toom7_avx2_accum_plane128<NR>(acc256[p], ev256[p], wp, jb, zi);
            }
            j0 += jb;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            uint8_t* dp = dsts[r] + p_off;
            const __m256i lo = _mm256_xor_si256(acc256[0][r], acc256[1][r]);
            const __m256i hi = _mm256_xor_si256(acc256[2][r], acc256[0][r]);
            __m256i o0 = _mm256_permute2x128_si256(lo, hi, 0x20);
            __m256i o1 = _mm256_permute2x128_si256(lo, hi, 0x31);
            if (!first_batch) {
                o0 = _mm256_xor_si256(o0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)));
                o1 = _mm256_xor_si256(o1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 32u)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), o0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + 32u), o1);
        }
    }
}

template <uint32_t NR1>
CHEETAH_NOINLINE void pk_sub16_avx512_precomp_exec_dual_256s(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w3_blk0[3],
    const uint8_t* const w3_blk1[3],
    uint32_t count, size_t off, size_t full256, bool first_batch) noexcept {
    constexpr uint32_t kSub16JB = 2u;
    alignas(64) __m512i ev[3][kSub16JB][2];
    alignas(64) __m512i acc[3][8][2];
    auto recon_block = [&](uint8_t* const* blk_dsts, uint32_t nr, size_t p_off,
                           bool overwrite) noexcept {
        for (uint32_t r = 0u; r < nr; ++r) {
            uint8_t* dp = blk_dsts[r] + p_off;
            for (uint32_t h = 0u; h < 2u; ++h) {
                uint8_t* dph = dp + static_cast<size_t>(h) * 128u;
                const __m512i p0 = acc[0][r][h];
                const __m512i lo = _mm512_xor_si512(p0, acc[1][r][h]);
                const __m512i hi = _mm512_xor_si512(acc[2][r][h], p0);
                __m512i o0 = _mm512_shuffle_i64x2(lo, hi, 0x44);
                __m512i o1 = _mm512_shuffle_i64x2(lo, hi, 0xEE);
                if (!overwrite) {
                    o0 = _mm512_xor_si512(o0, _mm512_loadu_si512(dph));
                    o1 = _mm512_xor_si512(o1, _mm512_loadu_si512(dph + 64u));
                }
                _mm512_storeu_si512(dph, o0);
                _mm512_storeu_si512(dph + 64u, o1);
            }
        }
    };
    for (size_t pos = 0u; full256 - pos >= 256u; pos += 256u) {
        const size_t p_off = off + pos;
        for (uint32_t j0 = 0u; j0 < count; ) {
            const uint32_t rem_j = count - j0;
            const uint32_t jb = (rem_j < kSub16JB) ? rem_j : kSub16JB;
            for (uint32_t j = 0u; j < jb; ++j) {
                const uint8_t* sp = srcs[j0 + j] + p_off;
                const __m512i v0 = _mm512_loadu_si512(sp);
                const __m512i v1 = _mm512_loadu_si512(sp + 64u);
                const __m512i v2 = _mm512_loadu_si512(sp + 128u);
                const __m512i v3 = _mm512_loadu_si512(sp + 192u);
                const __m512i e00 = _mm512_shuffle_i64x2(v0, v1, 0x44);
                const __m512i e10 = _mm512_shuffle_i64x2(v0, v1, 0xEE);
                const __m512i e01 = _mm512_shuffle_i64x2(v2, v3, 0x44);
                const __m512i e11 = _mm512_shuffle_i64x2(v2, v3, 0xEE);
                ev[0][j][0] = e00;
                ev[0][j][1] = e01;
                ev[1][j][0] = e10;
                ev[1][j][1] = e11;
                ev[2][j][0] = _mm512_xor_si512(e00, e10);
                ev[2][j][1] = _mm512_xor_si512(e01, e11);
            }
            const bool overwrite = first_batch && (j0 == 0u);
            for (uint32_t p = 0u; p < 3u; ++p) {
                const uint8_t* wp0 = w3_blk0[p] + static_cast<size_t>(j0) * 8u;
                pk_avx512_accum_plane512<8u>(acc[p], ev[p], wp0, jb, true);
            }
            recon_block(dsts, 8u, p_off, overwrite);
            for (uint32_t p = 0u; p < 3u; ++p) {
                const uint8_t* wp1 = w3_blk1[p] + static_cast<size_t>(j0) * 8u;
                pk_avx512_accum_plane512<NR1>(acc[p], ev[p], wp1, jb, true);
            }
            recon_block(dsts + 8u, NR1, p_off, overwrite);
            j0 += jb;
        }
    }
}

template <uint32_t NR1>
CHEETAH_NOINLINE void pk_sub16_avx512_precomp_exec_dual(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w3_blk0[3],
    const uint8_t* const w3_blk1[3],
    uint32_t count, size_t off, size_t len, bool first_batch) noexcept {
    const size_t full256 = len & ~size_t(255u);
    if (full256 > 0u) {
        pk_sub16_avx512_precomp_exec_dual_256s<NR1>(
            dsts, srcs, w3_blk0, w3_blk1, count, off, full256, first_batch);
    }
    if (full256 < len) {
        pk_sub16_avx512_precomp_exec<8u>(dsts, srcs, w3_blk0, count, off + full256, len - full256, first_batch);
        pk_sub16_avx512_precomp_exec<NR1>(dsts + 8u, srcs, w3_blk1, count, off + full256, len - full256, first_batch);
    }
}
#endif  // CHEETAH_PK_IMPL_AVX512

#if defined(CHEETAH_PK_IMPL_AVX2)
template <uint32_t NR>
CHEETAH_NOINLINE void pk_toom7_avx2_exec_128s(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t (*__restrict w7)[kPkToom7Chunk * 8u],
    uint32_t cur_n, size_t off, size_t n128_bytes, bool first_batch) noexcept {
    alignas(64) __m256i ev[7][kPkToom7JB];
    alignas(64) __m256i acc[7][8];
    for (size_t pos = 0u; n128_bytes - pos >= 128u; pos += 128u) {
        for (uint32_t j0 = 0u; j0 < cur_n; ) {
            const uint32_t rem_j = cur_n - j0;
            const uint32_t jb = (rem_j < kPkToom7JB) ? rem_j : kPkToom7JB;
            pk_toom7_avx2_eval_strip128(ev, srcs + j0, jb, off + pos);
            const bool zi = (j0 == 0u);
            for (uint32_t p = 0u; p < 7u; ++p) {
                pk_toom7_avx2_accum_plane128<NR>(acc[p], ev[p], w7[p] + static_cast<size_t>(j0) * 8u, jb, zi);
            }
            j0 += jb;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            pk_toom7_avx2_reconstruct_row128(dsts[r] + off + pos, acc, r, first_batch);
        }
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void pk_toom7_avx2_exec_chunk(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t (*__restrict w7)[kPkToom7Chunk * 8u],
    uint32_t cur_n, size_t off, size_t len, bool first_batch) noexcept {
    size_t pos = 0u;
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        pk_toom7_avx2_exec_128s<NR>(dsts, srcs, w7, cur_n, off, full128, first_batch);
        pos = full128;
    }
    if (len - pos >= 64u) {
        pk_toom7_tail64_vpshufb<NR>(dsts, srcs, w7, cur_n, off + pos, first_batch);
    }
}

inline void pk_toom7_avx2_dispatch_nr(
    uint32_t nr, uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t (*__restrict w7)[kPkToom7Chunk * 8u],
    uint32_t cur_n, size_t off, size_t len, bool first_batch) noexcept {
    switch (nr) {
        case 8u: pk_toom7_avx2_exec_chunk<8u>(dsts, srcs, w7, cur_n, off, len, first_batch); break;
        case 7u: pk_toom7_avx2_exec_chunk<7u>(dsts, srcs, w7, cur_n, off, len, first_batch); break;
        case 6u: pk_toom7_avx2_exec_chunk<6u>(dsts, srcs, w7, cur_n, off, len, first_batch); break;
        case 5u: pk_toom7_avx2_exec_chunk<5u>(dsts, srcs, w7, cur_n, off, len, first_batch); break;
        case 4u: pk_toom7_avx2_exec_chunk<4u>(dsts, srcs, w7, cur_n, off, len, first_batch); break;
        default: pk_toom7_avx2_exec_chunk<3u>(dsts, srcs, w7, cur_n, off, len, first_batch); break;
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void pk_toom7_avx2_precomp_exec(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w7_planes[7],
    uint32_t count, size_t off, size_t len, bool first_batch) noexcept {
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        alignas(64) __m256i ev[7][kPkToom7JB];
        alignas(64) __m256i acc[7][8];
        for (size_t pos = 0u; full128 - pos >= 128u; pos += 128u) {
            for (uint32_t j0 = 0u; j0 < count; ) {
                const uint32_t rem_j = count - j0;
                const uint32_t jb = (rem_j < kPkToom7JB) ? rem_j : kPkToom7JB;
                pk_toom7_avx2_eval_strip128(ev, srcs + j0, jb, off + pos);
                const bool zi = (j0 == 0u);
                for (uint32_t p = 0u; p < 7u; ++p) {
                    const uint8_t* wp = w7_planes[p] + static_cast<size_t>(j0) * 8u;
                    pk_toom7_avx2_accum_plane128<NR>(acc[p], ev[p], wp, jb, zi);
                }
                j0 += jb;
            }
            for (uint32_t r = 0u; r < NR; ++r) {
                pk_toom7_avx2_reconstruct_row128(dsts[r] + off + pos, acc, r, first_batch);
            }
        }
    }
    if ((len & size_t(64u)) != 0u) {
        alignas(64) __m128i ev64[7][kPkToom7JB];
        alignas(64) __m128i acc64[7][8];
        const size_t p_off = off + full128;
        for (uint32_t j0 = 0u; j0 < count; ) {
            const uint32_t rem_j = count - j0;
            const uint32_t jb = (rem_j < kPkToom7JB) ? rem_j : kPkToom7JB;
            pk_toom7_tail64_eval(ev64, srcs + j0, jb, p_off);
            const bool zi = (j0 == 0u);
            for (uint32_t p = 0u; p < 7u; ++p) {
                const uint8_t* wp = w7_planes[p] + static_cast<size_t>(j0) * 8u;
                pk_toom7_tail64_accum_plane<NR>(acc64[p], ev64[p], wp, jb, zi);
            }
            j0 += jb;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            pk_toom7_tail64_reconstruct_row(dsts[r] + p_off, acc64, r, first_batch);
        }
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void pk_avx2_accum_plane256(
    __m256i (*__restrict dst_p)[2],
    const __m256i (*__restrict ev_p)[2],
    const uint8_t* __restrict wp,
    uint32_t r_off, uint32_t jb, bool zero_init) noexcept {
    // 2-YMM-wide (64B/plane = 128B GF(2^16) strip) split-nibble MAC for NR <= 4:
    //   - NR <= 3: single pass (<=6 acc + 1 mask + 4 nib + 2 lut + 1 tmp = 14/16 YMMs -> 0 spills)
    //   - NR == 4: two separate j-loops (lo nibbles then hi nibbles: 8 acc + 1 mask + 2 nib + 1 lut + 1 tmp = 13/16 YMMs -> 0 spills on both GCC & Clang!)
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i z = _mm256_setzero_si256();
    __m256i a0_0 = zero_init ? z : dst_p[0][0], a0_1 = zero_init ? z : dst_p[0][1];
    __m256i a1_0 = z, a1_1 = z, a2_0 = z, a2_1 = z, a3_0 = z, a3_1 = z;
    if constexpr (NR >= 2u) { if (!zero_init) { a1_0 = dst_p[1][0]; a1_1 = dst_p[1][1]; } }
    if constexpr (NR >= 3u) { if (!zero_init) { a2_0 = dst_p[2][0]; a2_1 = dst_p[2][1]; } }
    if constexpr (NR >= 4u) { if (!zero_init) { a3_0 = dst_p[3][0]; a3_1 = dst_p[3][1]; } }
    if constexpr (NR <= 3u) {
        auto mac2 = [](__m256i& x0, __m256i& x1, uint8_t c,
                       __m256i l0, __m256i h0, __m256i l1, __m256i h1) noexcept {
            const __m256i tl = pk_toom7_lut256_lo(c);
            const __m256i th = pk_toom7_lut256_hi(c);
            x0 = _mm256_xor_si256(x0, _mm256_xor_si256(_mm256_shuffle_epi8(tl, l0),
                                                       _mm256_shuffle_epi8(th, h0)));
            x1 = _mm256_xor_si256(x1, _mm256_xor_si256(_mm256_shuffle_epi8(tl, l1),
                                                       _mm256_shuffle_epi8(th, h1)));
        };
        for (uint32_t j = 0u; j < jb; ++j) {
            const __m256i s0 = ev_p[j][0];
            const __m256i s1 = ev_p[j][1];
            const __m256i l0 = _mm256_and_si256(s0, mask0f);
            const __m256i h0 = _mm256_and_si256(_mm256_srli_epi16(s0, 4), mask0f);
            const __m256i l1 = _mm256_and_si256(s1, mask0f);
            const __m256i h1 = _mm256_and_si256(_mm256_srli_epi16(s1, 4), mask0f);
            const uint8_t* w = wp + static_cast<size_t>(j) * 8u + r_off;
            mac2(a0_0, a0_1, w[0], l0, h0, l1, h1);
            if constexpr (NR >= 2u) mac2(a1_0, a1_1, w[1], l0, h0, l1, h1);
            if constexpr (NR >= 3u) mac2(a2_0, a2_1, w[2], l0, h0, l1, h1);
        }
    } else {
        auto mac_lo = [](__m256i& x0, __m256i& x1, uint8_t c, __m256i l0, __m256i l1) noexcept {
            const __m256i tl = pk_toom7_lut256_lo(c);
            x0 = _mm256_xor_si256(x0, _mm256_shuffle_epi8(tl, l0));
            x1 = _mm256_xor_si256(x1, _mm256_shuffle_epi8(tl, l1));
        };
        auto mac_hi = [](__m256i& x0, __m256i& x1, uint8_t c, __m256i h0, __m256i h1) noexcept {
            const __m256i th = pk_toom7_lut256_hi(c);
            x0 = _mm256_xor_si256(x0, _mm256_shuffle_epi8(th, h0));
            x1 = _mm256_xor_si256(x1, _mm256_shuffle_epi8(th, h1));
        };
        for (uint32_t j = 0u; j < jb; ++j) {
            const uint8_t* w = wp + static_cast<size_t>(j) * 8u + r_off;
            const __m256i l0 = _mm256_and_si256(ev_p[j][0], mask0f);
            const __m256i l1 = _mm256_and_si256(ev_p[j][1], mask0f);
            mac_lo(a0_0, a0_1, w[0], l0, l1);
            mac_lo(a1_0, a1_1, w[1], l0, l1);
            mac_lo(a2_0, a2_1, w[2], l0, l1);
            mac_lo(a3_0, a3_1, w[3], l0, l1);
        }
        for (uint32_t j = 0u; j < jb; ++j) {
            const uint8_t* w = wp + static_cast<size_t>(j) * 8u + r_off;
            const __m256i h0 = _mm256_and_si256(_mm256_srli_epi16(ev_p[j][0], 4), mask0f);
            const __m256i h1 = _mm256_and_si256(_mm256_srli_epi16(ev_p[j][1], 4), mask0f);
            mac_hi(a0_0, a0_1, w[0], h0, h1);
            mac_hi(a1_0, a1_1, w[1], h0, h1);
            mac_hi(a2_0, a2_1, w[2], h0, h1);
            mac_hi(a3_0, a3_1, w[3], h0, h1);
        }
    }
    dst_p[0][0] = a0_0; dst_p[0][1] = a0_1;
    if constexpr (NR >= 2u) { dst_p[1][0] = a1_0; dst_p[1][1] = a1_1; }
    if constexpr (NR >= 3u) { dst_p[2][0] = a2_0; dst_p[2][1] = a2_1; }
    if constexpr (NR >= 4u) { dst_p[3][0] = a3_0; dst_p[3][1] = a3_1; }
}

template <uint32_t NR>
CHEETAH_NOINLINE void pk_sub16_avx2_precomp_exec(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w3_planes[3],
    uint32_t count, size_t off, size_t len, bool first_batch) noexcept {
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        alignas(64) __m256i ev[3][kPkToom7JB][2];
        alignas(64) __m256i acc[3][8][2];
        for (size_t pos = 0u; full128 - pos >= 128u; pos += 128u) {
            const size_t p_off = off + pos;
            for (uint32_t j0 = 0u; j0 < count; ) {
                const uint32_t rem_j = count - j0;
                const uint32_t jb = (rem_j < kPkToom7JB) ? rem_j : kPkToom7JB;
                for (uint32_t j = 0u; j < jb; ++j) {
                    const uint8_t* sp = srcs[j0 + j] + p_off;
                    // 128B GF(2^32) packet = [32B b0 | 32B b1 | 32B b2 | 32B b3]:
                    //   pair 0 = (b0, b1), pair 1 = (b2, b3) — ZERO shuffles needed!
                    const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
                    const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u));
                    const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 64u));
                    const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 96u));
                    ev[0][j][0] = b0;
                    ev[0][j][1] = b2;
                    ev[1][j][0] = b1;
                    ev[1][j][1] = b3;
                    ev[2][j][0] = _mm256_xor_si256(b0, b1);
                    ev[2][j][1] = _mm256_xor_si256(b2, b3);
                }
                const bool zi = (j0 == 0u);
                for (uint32_t p = 0u; p < 3u; ++p) {
                    const uint8_t* wp = w3_planes[p] + static_cast<size_t>(j0) * 8u;
                    if constexpr (NR <= 4u) {
                        pk_avx2_accum_plane256<NR>(acc[p], ev[p], wp, 0u, jb, zi);
                    } else {
                        pk_avx2_accum_plane256<4u>(acc[p], ev[p], wp, 0u, jb, zi);
                        pk_avx2_accum_plane256<NR - 4u>(acc[p] + 4u, ev[p], wp, 4u, jb, zi);
                    }
                }
                j0 += jb;
            }
            for (uint32_t r = 0u; r < NR; ++r) {
                uint8_t* dp = dsts[r] + p_off;
                __m256i lo0 = _mm256_xor_si256(acc[0][r][0], acc[1][r][0]);
                __m256i hi0 = _mm256_xor_si256(acc[2][r][0], acc[0][r][0]);
                __m256i lo1 = _mm256_xor_si256(acc[0][r][1], acc[1][r][1]);
                __m256i hi1 = _mm256_xor_si256(acc[2][r][1], acc[0][r][1]);
                if (!first_batch) {
                    lo0 = _mm256_xor_si256(lo0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)));
                    hi0 = _mm256_xor_si256(hi0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 32u)));
                    lo1 = _mm256_xor_si256(lo1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 64u)));
                    hi1 = _mm256_xor_si256(hi1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 96u)));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), lo0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + 32u), hi0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + 64u), lo1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + 96u), hi1);
            }
        }
    }
    if ((len & size_t(64u)) != 0u) {
        alignas(64) __m256i ev[3][kPkToom7JB];
        alignas(64) __m256i acc[3][8];
        const size_t p_off = off + full128;
        for (uint32_t j0 = 0u; j0 < count; ) {
            const uint32_t rem_j = count - j0;
            const uint32_t jb = (rem_j < kPkToom7JB) ? rem_j : kPkToom7JB;
            for (uint32_t j = 0u; j < jb; ++j) {
                const uint8_t* sp = srcs[j0 + j] + p_off;
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u));
                const __m256i e0 = _mm256_permute2x128_si256(v0, v1, 0x20);
                const __m256i e1 = _mm256_permute2x128_si256(v0, v1, 0x31);
                ev[0][j] = e0;
                ev[1][j] = e1;
                ev[2][j] = _mm256_xor_si256(e0, e1);
            }
            const bool zi = (j0 == 0u);
            for (uint32_t p = 0u; p < 3u; ++p) {
                const uint8_t* wp = w3_planes[p] + static_cast<size_t>(j0) * 8u;
                pk_toom7_avx2_accum_plane128<NR>(acc[p], ev[p], wp, jb, zi);
            }
            j0 += jb;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            uint8_t* dp = dsts[r] + p_off;
            const __m256i lo = _mm256_xor_si256(acc[0][r], acc[1][r]);
            const __m256i hi = _mm256_xor_si256(acc[2][r], acc[0][r]);
            __m256i o0 = _mm256_permute2x128_si256(lo, hi, 0x20);
            __m256i o1 = _mm256_permute2x128_si256(lo, hi, 0x31);
            if (!first_batch) {
                o0 = _mm256_xor_si256(o0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)));
                o1 = _mm256_xor_si256(o1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 32u)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), o0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + 32u), o1);
        }
    }
}
#endif  // CHEETAH_PK_IMPL_AVX2
#endif  // CHEETAH_PK_IMPL_AVX512 || CHEETAH_PK_IMPL_AVX2

inline uint32_t pk_min_u32(uint32_t a, uint32_t b) noexcept { return (a < b) ? a : b; }
inline size_t pk_min_sz(size_t a, size_t b) noexcept { return (a < b) ? a : b; }
inline uint32_t pk_ctz_u32(uint32_t x) noexcept {
    uint32_t k = 0;
    if (x == 0u) return 32u;
    while ((x & 1u) == 0u) { x >>= 1u; ++k; }
    return k;
}

inline void pk_fwht_mod65535_u16(uint16_t* arr, uint32_t n) noexcept {
    if (n == 0u || (n & (n - 1u)) != 0u) return;
    constexpr uint32_t kMod = 65535u;
    for (uint32_t i = 0u; i < n; ++i) {
        if (arr[i] == kMod) arr[i] = 0u;
    }
    for (uint32_t h = 1u; h < n; h <<= 1) {
        const uint32_t step = h << 1;
        for (uint32_t i = 0u; i < n; i += step) {
            for (uint32_t j = i; j < i + h; ++j) {
                const uint32_t a = arr[j];
                const uint32_t b = arr[j + h];
                uint32_t s = a + b;
                if (s >= kMod) s -= kMod;
                const uint32_t d = (a >= b) ? (a - b) : (a + kMod - b);
                arr[j] = static_cast<uint16_t>(s);
                arr[j + h] = static_cast<uint16_t>(d);
            }
        }
    }
}

inline void pk_fwht_mul_mod65535_u16(uint16_t* __restrict dst,
                                     const uint16_t* __restrict ker,
                                     uint32_t n) noexcept {
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t p = static_cast<uint32_t>(dst[i]) * static_cast<uint32_t>(ker[i]);
        uint32_t r = (p & 65535u) + (p >> 16);
        r = (r & 65535u) + (r >> 16);
        if (r >= 65535u) r -= 65535u;
        dst[i] = static_cast<uint16_t>(r);
    }
}

inline void pk_eval_locator_logs_gf8(const uint8_t* __restrict erased_parent,
                                     const int32_t* __restrict fwht_log_g32,
                                     uint32_t n_par,
                                     uint32_t n_dim,
                                     uint8_t* __restrict out_logs) noexcept {
    if (n_par == 0u || n_par > 256u || (n_par & (n_par - 1u)) != 0u) return;
    int32_t f[256];
    for (uint32_t i = 0u; i < n_par; ++i) f[i] = (erased_parent[i] != 0u) ? 1 : 0;
    for (uint32_t len = 1u; len < n_par; len <<= 1u) {
        const uint32_t step = len << 1u;
        for (uint32_t i = 0u; i < n_par; i += step) {
            for (uint32_t j = 0u; j < len; ++j) {
                const int32_t u = f[i + j], v = f[i + j + len];
                f[i + j] = u + v;
                f[i + j + len] = u - v;
            }
        }
    }
    for (uint32_t i = 0u; i < n_par; ++i) f[i] *= fwht_log_g32[i];
    for (uint32_t len = 1u; len < n_par; len <<= 1u) {
        const uint32_t step = len << 1u;
        for (uint32_t i = 0u; i < n_par; i += step) {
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
}

template <typename Ops>
struct PortableKernelImpl {
    // ========================================================================
    // Part 1: PortableKernelTable primitives (Direct, LCH_GF256, Tower_LCH)
    // ========================================================================

    static void gf8_r2_inv_zero_hi(uint8_t* __restrict x, uint8_t* __restrict y,
                                   size_t nbytes, uint8_t w) noexcept {
        // Input (x, 0) -> y = x, x' = (1 ^ w) * x
        std::memcpy(y, x, nbytes);
        Ops::scale_buf(x, x, nbytes, static_cast<uint8_t>(w ^ 1u));
    }

    static void deinterleave_64B(uint8_t* __restrict dst_planar,
                                 const uint8_t* __restrict src_interleaved,
                                 size_t bytes) noexcept {
        if constexpr (Ops::kHasSimdDeinterleave) {
            Ops::deinterleave_64B(dst_planar, src_interleaved, bytes);
            return;
        }
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            const uint8_t* s = src_interleaved + off;
            uint8_t* dlo = dst_planar + off;
            uint8_t* dhi = dst_planar + off + 32u;
            for (size_t j = 0; j < 32u; ++j) {
                dlo[j] = s[2u * j];
                dhi[j] = s[2u * j + 1u];
            }
        }
    }

    static void interleave_64B(uint8_t* __restrict dst_interleaved,
                               const uint8_t* __restrict src_planar,
                               size_t bytes) noexcept {
        if constexpr (Ops::kHasSimdDeinterleave) {
            Ops::interleave_64B(dst_interleaved, src_planar, bytes);
            return;
        }
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            const uint8_t* slo = src_planar + off;
            const uint8_t* shi = src_planar + off + 32u;
            uint8_t* d = dst_interleaved + off;
            for (size_t j = 0; j < 32u; ++j) {
                d[2u * j] = slo[j];
                d[2u * j + 1u] = shi[j];
            }
        }
    }

    static void gf16_matmul(uint8_t* const* __restrict dsts,
                            uint32_t num_dst,
                            size_t dst_offset,
                            const uint8_t* const* __restrict srcs,
                            uint32_t num_src,
                            size_t src_offset,
                            const TowerTwiddle* __restrict row_major_tw,
                            size_t len,
                            bool src_planar,
                            bool dst_planar,
                            bool xor_acc) noexcept {
#ifndef NDEBUG
        if (num_dst > 0u && len > 0u) {
            for (uint32_t r = 0u; r < num_dst; ++r) {
                const uintptr_t d_lo = reinterpret_cast<uintptr_t>(dsts[r] + dst_offset);
                const uintptr_t d_hi = d_lo + len;
                for (uint32_t j = 0u; j < num_src; ++j) {
                    const uintptr_t s_lo = reinterpret_cast<uintptr_t>(srcs[j] + src_offset);
                    const uintptr_t s_hi = s_lo + len;
                    assert((d_hi <= s_lo || s_hi <= d_lo) &&
                           "PortableKernelTable::gf16_matmul requires disjoint dsts and srcs");
                }
            }
        }
#endif
        if constexpr (Ops::kHasSimdGf16Matmul) {
            if ((len & size_t{63u}) != 0u) [[unlikely]] {
                gf16_matmul_simd_tail_cold(dsts, num_dst, dst_offset, srcs, num_src, src_offset,
                                           row_major_tw, len, src_planar, dst_planar, xor_acc);
                return;
            }
            Ops::gf16_matmul(dsts, num_dst, dst_offset, srcs, num_src, src_offset,
                             row_major_tw, len, src_planar, dst_planar, xor_acc);
            return;
        }
        if (num_dst == 0u || len == 0u) return;
        if (num_src == 0u) {
            if (!xor_acc) {
                for (uint32_t r = 0u; r < num_dst; ++r) std::memset(dsts[r] + dst_offset, 0, len);
            }
            return;
        }
        const size_t bulk = len & ~size_t{63u};
        const size_t tail = len & size_t{63u};
        if (bulk > 0u) {
            constexpr uint32_t kSrcBatch = 8u;
            constexpr size_t kTileBytes = 256u;
            alignas(64) uint8_t src_pack[kSrcBatch][kTileBytes];
            alignas(64) uint8_t dst_tmp[kTileBytes];
            const uint8_t* s_ptrs[kSrcBatch];

            for (size_t pos = 0u; pos < bulk; pos += kTileBytes) {
                const size_t tlen = pk_min_sz(kTileBytes, bulk - pos);
                for (uint32_t cb = 0u; cb < num_src;) {
                    const uint32_t jb = pk_min_u32(kSrcBatch, num_src - cb);
                    const bool is_first_cb = (cb == 0u);
                    const bool is_last_cb = (cb + jb == num_src);
                    const bool load_dst = xor_acc || !is_first_cb;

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

                    for (uint32_t r = 0u; r < num_dst; ++r) {
                        uint8_t* dp = dsts[r] + dst_offset + pos;
                        const TowerTwiddle* trow = row_major_tw + static_cast<size_t>(r) * num_src + cb;
                        uint8_t* acc = dp;
                        if (!dst_planar) {
                            if (load_dst) {
                                if (is_first_cb) deinterleave_64B(dst_tmp, dp, tlen);
                                else std::memcpy(dst_tmp, dp, tlen);
                            }
                            acc = dst_tmp;
                        }
                        bool initialized = load_dst;
                        for (uint32_t j = 0u; j < jb; ++j) {
                            if (trow[j].kind == TwiddleKind::Zero) continue;
                            if (!initialized) {
                                tower_scale_planar(acc, s_ptrs[j], trow[j], tlen);
                                initialized = true;
                            } else {
                                tower_scale_xor_planar(acc, s_ptrs[j], trow[j], tlen);
                            }
                        }
                        if (!initialized) std::memset(acc, 0, tlen);
                        if (!dst_planar) {
                            if (is_last_cb) interleave_64B(dp, acc, tlen);
                            else std::memcpy(dp, acc, tlen);
                        }
                    }
                    cb += jb;
                }
            }
        }
        if (tail >= 2u) {
            gf16_matmul_tail_lt64_scalar(dsts, num_dst, dst_offset + bulk,
                                         srcs, num_src, src_offset + bulk,
                                         row_major_tw, tail, src_planar, dst_planar, xor_acc);
        }
    }

    static void fwht_mod65535_u16(uint16_t* arr, uint32_t n) noexcept {
        if constexpr (Ops::kHasSimdFwht65535) {
            Ops::fwht_mod65535_u16(arr, n);
            return;
        }
        pk_fwht_mod65535_u16(arr, n);
    }

    static void fwht_mul_mod65535_u16(uint16_t* __restrict dst,
                                      const uint16_t* __restrict ker,
                                      uint32_t n) noexcept {
        if constexpr (Ops::kHasSimdFwht65535) {
            Ops::fwht_mul_mod65535_u16(dst, ker, n);
            return;
        }
        pk_fwht_mul_mod65535_u16(dst, ker, n);
    }

    static void eval_locator_logs_gf8(const uint8_t* __restrict erased_parent,
                                      const int32_t* __restrict fwht_log_g32,
                                      uint32_t n_par,
                                      uint32_t n_dim,
                                      uint8_t* __restrict out_logs) noexcept {
        if constexpr (Ops::kHasSimdEvalLocatorGf8) {
            Ops::eval_locator_logs_gf8(erased_parent, fwht_log_g32, n_par, n_dim, out_logs);
            return;
        }
        pk_eval_locator_logs_gf8(erased_parent, fwht_log_g32, n_par, n_dim, out_logs);
    }

    // 64B ALTMAP [32B lo | 32B hi] GF(2^16) Tower ops
    static void tower_scale_planar(uint8_t* dst, const uint8_t* src,
                                   const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            std::memset(dst, 0, bytes);
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            if (dst != src) std::memcpy(dst, src, bytes);
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            Ops::scale_buf(dst, src, bytes, tw.k0);
            return;
        }
        Ops::tower_scale_planar_general(dst, src, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_scale_xor_planar(uint8_t* __restrict dst, const uint8_t* __restrict src,
                                       const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) return;
        if (tw.kind == TwiddleKind::One) {
            Ops::xor_buf(dst, src, bytes);
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            Ops::scale_xor_buf(dst, src, bytes, tw.k0);
            return;
        }
        Ops::tower_scale_xor_planar_general(dst, src, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_r2_fwd_planar(uint8_t* __restrict x, uint8_t* __restrict y,
                                    const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            Ops::xor_buf(y, x, bytes);
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            Ops::gf8_r2_fwd(x, y, bytes, 1u);
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            Ops::gf8_r2_fwd(x, y, bytes, tw.k0);
            return;
        }
        Ops::tower_r2_fwd_planar_general(x, y, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_r2_inv_planar(uint8_t* __restrict x, uint8_t* __restrict y,
                                    const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            Ops::xor_buf(y, x, bytes);
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            Ops::gf8_r2_inv(x, y, bytes, 1u);
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            Ops::gf8_r2_inv(x, y, bytes, tw.k0);
            return;
        }
        Ops::tower_r2_inv_planar_general(x, y, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_r2_fwd_2pair_planar(uint8_t* __restrict x0, uint8_t* __restrict y0,
                                          uint8_t* __restrict x1, uint8_t* __restrict y1,
                                          const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            Ops::xor_buf(y0, x0, bytes);
            Ops::xor_buf(y1, x1, bytes);
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            Ops::gf8_r2_fwd(x0, y0, bytes, 1u);
            Ops::gf8_r2_fwd(x1, y1, bytes, 1u);
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            Ops::gf8_r2_fwd(x0, y0, bytes, tw.k0);
            Ops::gf8_r2_fwd(x1, y1, bytes, tw.k0);
            return;
        }
        Ops::tower_r2_fwd_2pair_planar_general(x0, y0, x1, y1, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_r2_inv_2pair_planar(uint8_t* __restrict x0, uint8_t* __restrict y0,
                                          uint8_t* __restrict x1, uint8_t* __restrict y1,
                                          const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            Ops::xor_buf(y0, x0, bytes);
            Ops::xor_buf(y1, x1, bytes);
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            Ops::gf8_r2_inv(x0, y0, bytes, 1u);
            Ops::gf8_r2_inv(x1, y1, bytes, 1u);
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            Ops::gf8_r2_inv(x0, y0, bytes, tw.k0);
            Ops::gf8_r2_inv(x1, y1, bytes, tw.k0);
            return;
        }
        Ops::tower_r2_inv_2pair_planar_general(x0, y0, x1, y1, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_r4_fwd_planar(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                    uint8_t* __restrict p2, uint8_t* __restrict p3,
                                    const TowerTwiddle& tw02,
                                    const TowerTwiddle& tw01,
                                    const TowerTwiddle& tw23,
                                    size_t bytes) noexcept {
        if (pk_twiddle_is_subfield(tw02) &&
            pk_twiddle_is_subfield(tw01) &&
            pk_twiddle_is_subfield(tw23)) {
            Ops::gf8_r4_fwd(p0, p1, p2, p3, bytes, tw02.k0, tw01.k0, tw23.k0);
            return;
        }
#if defined(CHEETAH_PK_IMPL_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        Ops::tower_r4_fwd_planar_general(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
#else
        constexpr size_t kStrip = 512u;
        for (size_t off = 0u; off < bytes; off += kStrip) {
            const size_t chunk = pk_min_sz(kStrip, bytes - off);
            tower_r2_fwd_2pair_planar(p0 + off, p2 + off, p1 + off, p3 + off, tw02, chunk);
            tower_r2_fwd_planar(p0 + off, p1 + off, tw01, chunk);
            tower_r2_fwd_planar(p2 + off, p3 + off, tw23, chunk);
        }
#endif
    }

    static void tower_r4_inv_planar(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                    uint8_t* __restrict p2, uint8_t* __restrict p3,
                                    const TowerTwiddle& tw02,
                                    const TowerTwiddle& tw01,
                                    const TowerTwiddle& tw23,
                                    size_t bytes) noexcept {
        if (pk_twiddle_is_subfield(tw02) &&
            pk_twiddle_is_subfield(tw01) &&
            pk_twiddle_is_subfield(tw23)) {
            Ops::gf8_r4_inv(p0, p1, p2, p3, bytes, tw02.k0, tw01.k0, tw23.k0);
            return;
        }
#if defined(CHEETAH_PK_IMPL_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        Ops::tower_r4_inv_planar_general(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
#else
        constexpr size_t kStrip = 512u;
        for (size_t off = 0u; off < bytes; off += kStrip) {
            const size_t chunk = pk_min_sz(kStrip, bytes - off);
            tower_r2_inv_planar(p0 + off, p1 + off, tw01, chunk);
            tower_r2_inv_planar(p2 + off, p3 + off, tw23, chunk);
            tower_r2_inv_2pair_planar(p0 + off, p2 + off, p1 + off, p3 + off, tw02, chunk);
        }
#endif
    }

    static void tower_r2_fwd_planar_batch(uint8_t* base, uint32_t count,
                                          size_t row_stride, size_t pair_step,
                                          const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x = base + static_cast<size_t>(r) * row_stride;
                Ops::xor_buf(x + pair_step, x, bytes);
            }
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x = base + static_cast<size_t>(r) * row_stride;
                Ops::gf8_r2_fwd(x, x + pair_step, bytes, 1u);
            }
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x = base + static_cast<size_t>(r) * row_stride;
                Ops::gf8_r2_fwd(x, x + pair_step, bytes, tw.k0);
            }
            return;
        }
        Ops::tower_r2_fwd_planar_general_batch(
            base, count, row_stride, pair_step, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_r2_inv_planar_batch(uint8_t* base, uint32_t count,
                                          size_t row_stride, size_t pair_step,
                                          const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x = base + static_cast<size_t>(r) * row_stride;
                Ops::xor_buf(x + pair_step, x, bytes);
            }
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x = base + static_cast<size_t>(r) * row_stride;
                Ops::gf8_r2_inv(x, x + pair_step, bytes, 1u);
            }
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x = base + static_cast<size_t>(r) * row_stride;
                Ops::gf8_r2_inv(x, x + pair_step, bytes, tw.k0);
            }
            return;
        }
        Ops::tower_r2_inv_planar_general_batch(
            base, count, row_stride, pair_step, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_r2_fwd_2batch_planar(uint8_t* base0, uint8_t* base1, uint32_t count,
                                           size_t row_stride, size_t pair_step,
                                           const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x0 = base0 + static_cast<size_t>(r) * row_stride;
                uint8_t* x1 = base1 + static_cast<size_t>(r) * row_stride;
                Ops::xor_buf(x0 + pair_step, x0, bytes);
                Ops::xor_buf(x1 + pair_step, x1, bytes);
            }
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x0 = base0 + static_cast<size_t>(r) * row_stride;
                uint8_t* x1 = base1 + static_cast<size_t>(r) * row_stride;
                Ops::gf8_r2_fwd(x0, x0 + pair_step, bytes, 1u);
                Ops::gf8_r2_fwd(x1, x1 + pair_step, bytes, 1u);
            }
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x0 = base0 + static_cast<size_t>(r) * row_stride;
                uint8_t* x1 = base1 + static_cast<size_t>(r) * row_stride;
                Ops::gf8_r2_fwd(x0, x0 + pair_step, bytes, tw.k0);
                Ops::gf8_r2_fwd(x1, x1 + pair_step, bytes, tw.k0);
            }
            return;
        }
        Ops::tower_r2_fwd_2batch_planar_general(
            base0, base1, count, row_stride, pair_step, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_r2_inv_2batch_planar(uint8_t* base0, uint8_t* base1, uint32_t count,
                                           size_t row_stride, size_t pair_step,
                                           const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x0 = base0 + static_cast<size_t>(r) * row_stride;
                uint8_t* x1 = base1 + static_cast<size_t>(r) * row_stride;
                Ops::xor_buf(x0 + pair_step, x0, bytes);
                Ops::xor_buf(x1 + pair_step, x1, bytes);
            }
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x0 = base0 + static_cast<size_t>(r) * row_stride;
                uint8_t* x1 = base1 + static_cast<size_t>(r) * row_stride;
                Ops::gf8_r2_inv(x0, x0 + pair_step, bytes, 1u);
                Ops::gf8_r2_inv(x1, x1 + pair_step, bytes, 1u);
            }
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x0 = base0 + static_cast<size_t>(r) * row_stride;
                uint8_t* x1 = base1 + static_cast<size_t>(r) * row_stride;
                Ops::gf8_r2_inv(x0, x0 + pair_step, bytes, tw.k0);
                Ops::gf8_r2_inv(x1, x1 + pair_step, bytes, tw.k0);
            }
            return;
        }
        Ops::tower_r2_inv_2batch_planar_general(
            base0, base1, count, row_stride, pair_step, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_r4_fwd_planar_batch(uint8_t* base, uint32_t quarter,
                                          size_t row_stride, size_t bytes,
                                          const TowerTwiddle& tw02,
                                          const TowerTwiddle& tw01,
                                          const TowerTwiddle& tw23) noexcept {
        if (quarter == 0u || bytes == 0u) return;
        if (pk_twiddle_is_subfield(tw02) &&
            pk_twiddle_is_subfield(tw01) &&
            pk_twiddle_is_subfield(tw23)) {
            Ops::gf8_r4_fwd_batch(base, quarter, row_stride, bytes, tw02.k0, tw01.k0, tw23.k0);
            return;
        }
#if defined(CHEETAH_PK_IMPL_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        Ops::tower_r4_fwd_planar_general_batch(base, quarter, row_stride, bytes, tw02, tw01, tw23);
#else
        constexpr size_t kStrip = 512u;
        const size_t strip_cap = pk_min_sz(kStrip, bytes);
        const uint32_t b_rows = (strip_cap <= 4096u)
                                    ? static_cast<uint32_t>(4096u / strip_cap)
                                    : 1u;
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        const size_t h_step = q_step << 1u;
        for (uint32_t i0 = 0u; i0 < quarter; i0 += b_rows) {
            const uint32_t cnt = pk_min_u32(b_rows, quarter - i0);
            uint8_t* row_base = base + static_cast<size_t>(i0) * row_stride;
            for (size_t off = 0u; off < bytes; off += kStrip) {
                const size_t chunk = pk_min_sz(kStrip, bytes - off);
                uint8_t* p0 = row_base + off;
                uint8_t* p1 = p0 + q_step;
                uint8_t* p2 = p0 + h_step;
                tower_r2_fwd_2batch_planar(p0, p1, cnt, row_stride, h_step, tw02, chunk);
                tower_r2_fwd_planar_batch(p0, cnt, row_stride, q_step, tw01, chunk);
                tower_r2_fwd_planar_batch(p2, cnt, row_stride, q_step, tw23, chunk);
            }
        }
#endif
    }

    static void tower_r4_inv_planar_batch(uint8_t* base, uint32_t quarter,
                                          size_t row_stride, size_t bytes,
                                          const TowerTwiddle& tw02,
                                          const TowerTwiddle& tw01,
                                          const TowerTwiddle& tw23) noexcept {
        if (quarter == 0u || bytes == 0u) return;
        if (pk_twiddle_is_subfield(tw02) &&
            pk_twiddle_is_subfield(tw01) &&
            pk_twiddle_is_subfield(tw23)) {
            Ops::gf8_r4_inv_batch(base, quarter, row_stride, bytes, tw02.k0, tw01.k0, tw23.k0);
            return;
        }
#if defined(CHEETAH_PK_IMPL_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        Ops::tower_r4_inv_planar_general_batch(base, quarter, row_stride, bytes, tw02, tw01, tw23);
#else
        constexpr size_t kStrip = 512u;
        const size_t strip_cap = pk_min_sz(kStrip, bytes);
        const uint32_t b_rows = (strip_cap <= 4096u)
                                    ? static_cast<uint32_t>(4096u / strip_cap)
                                    : 1u;
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        const size_t h_step = q_step << 1u;
        for (uint32_t i0 = 0u; i0 < quarter; i0 += b_rows) {
            const uint32_t cnt = pk_min_u32(b_rows, quarter - i0);
            uint8_t* row_base = base + static_cast<size_t>(i0) * row_stride;
            for (size_t off = 0u; off < bytes; off += kStrip) {
                const size_t chunk = pk_min_sz(kStrip, bytes - off);
                uint8_t* p0 = row_base + off;
                uint8_t* p1 = p0 + q_step;
                uint8_t* p2 = p0 + h_step;
                tower_r2_inv_planar_batch(p0, cnt, row_stride, q_step, tw01, chunk);
                tower_r2_inv_planar_batch(p2, cnt, row_stride, q_step, tw23, chunk);
                tower_r2_inv_2batch_planar(p0, p1, cnt, row_stride, h_step, tw02, chunk);
            }
        }
#endif
    }

    static void tower_r2_inv_zero_hi_planar(uint8_t* __restrict x, uint8_t* __restrict y,
                                            const TowerTwiddle& tw, size_t bytes) noexcept {
        std::memcpy(y, x, bytes);
        if (tw.kind == TwiddleKind::Zero) return;
        if (tw.kind == TwiddleKind::One) {
            std::memset(x, 0, bytes);
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            Ops::scale_buf(x, x, bytes, static_cast<uint8_t>(tw.k0 ^ 1u));
            return;
        }
        const TowerTwiddle tw_1m{
            static_cast<uint8_t>(tw.k0 ^ 1u), tw.k1,
            static_cast<uint8_t>(tw.k2 ^ 1u), TwiddleKind::General
        };
        tower_scale_planar(x, x, tw_1m, bytes);
    }

    // ========================================================================
    // Part 2: Complete PhiLCH32 (Regime 2B GF(2^32)) R2B32KernelTable
    // ========================================================================

    static void r2b32_copy_mem(uint8_t* __restrict dst,
                               const uint8_t* __restrict src,
                               size_t bytes) noexcept {
        if (dst != src && bytes > 0u) std::memcpy(dst, src, bytes);
    }

    static void r2b32_sub_r8_fwd(uint8_t* base, size_t row_step,
                                 const uint8_t* tw7, size_t bytes) noexcept {
        if constexpr (Ops::kHasSimdGf8R8) {
            Ops::gf8_r8_fwd(base, row_step, tw7, bytes);
            return;
        }
        uint8_t* p[8];
        for (int i = 0; i < 8; ++i) p[i] = base + static_cast<size_t>(i) * row_step;
        constexpr size_t kStrip = 512u;
        for (size_t off = 0u; off < bytes; off += kStrip) {
            const size_t chunk = pk_min_sz(kStrip, bytes - off);
            Ops::gf8_r4_fwd(p[0] + off, p[2] + off, p[4] + off, p[6] + off,
                            chunk, tw7[0], tw7[1], tw7[2]);
            Ops::gf8_r4_fwd(p[1] + off, p[3] + off, p[5] + off, p[7] + off,
                            chunk, tw7[0], tw7[1], tw7[2]);
            Ops::gf8_r2_fwd(p[0] + off, p[1] + off, chunk, tw7[3]);
            Ops::gf8_r2_fwd(p[2] + off, p[3] + off, chunk, tw7[4]);
            Ops::gf8_r2_fwd(p[4] + off, p[5] + off, chunk, tw7[5]);
            Ops::gf8_r2_fwd(p[6] + off, p[7] + off, chunk, tw7[6]);
        }
    }

    static void r2b32_sub_r8_inv(uint8_t* base, size_t row_step,
                                 const uint8_t* tw7, size_t bytes) noexcept {
        if constexpr (Ops::kHasSimdGf8R8) {
            Ops::gf8_r8_inv(base, row_step, tw7, bytes);
            return;
        }
        uint8_t* p[8];
        for (int i = 0; i < 8; ++i) p[i] = base + static_cast<size_t>(i) * row_step;
        constexpr size_t kStrip = 512u;
        for (size_t off = 0u; off < bytes; off += kStrip) {
            const size_t chunk = pk_min_sz(kStrip, bytes - off);
            Ops::gf8_r2_inv(p[0] + off, p[1] + off, chunk, tw7[3]);
            Ops::gf8_r2_inv(p[2] + off, p[3] + off, chunk, tw7[4]);
            Ops::gf8_r2_inv(p[4] + off, p[5] + off, chunk, tw7[5]);
            Ops::gf8_r2_inv(p[6] + off, p[7] + off, chunk, tw7[6]);
            Ops::gf8_r4_inv(p[0] + off, p[2] + off, p[4] + off, p[6] + off,
                            chunk, tw7[0], tw7[1], tw7[2]);
            Ops::gf8_r4_inv(p[1] + off, p[3] + off, p[5] + off, p[7] + off,
                            chunk, tw7[0], tw7[1], tw7[2]);
        }
    }

    static void r2b32_sub_r8_fwd_oop(uint8_t* dst_base, const uint8_t* src_base,
                                     size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
        if constexpr (Ops::kHasSimdGf8R8) {
            Ops::gf8_r8_fwd_oop(dst_base, src_base, row_step, tw7, bytes);
            return;
        }
        for (size_t i = 0; i < 8u; ++i) {
            std::memcpy(dst_base + i * row_step, src_base + i * row_step, bytes);
        }
        r2b32_sub_r8_fwd(dst_base, row_step, tw7, bytes);
    }

    CHEETAH_NOINLINE static void r2b32_sub_r8_inv_xor_acc_chunk(
        uint8_t* acc_base, const uint8_t* tmp_base,
        size_t row_step, size_t pos, size_t chunk, const uint8_t* tw7) noexcept {
        alignas(64) uint8_t buf[8 * 128];
        for (size_t i = 0; i < 8u; ++i) {
            std::memcpy(buf + i * 128u, tmp_base + i * row_step + pos, chunk);
        }
        r2b32_sub_r8_inv(buf, 128u, tw7, chunk);
        for (size_t i = 0; i < 8u; ++i) {
            Ops::xor_buf(acc_base + i * row_step + pos, buf + i * 128u, chunk);
        }
    }

    static void r2b32_sub_r8_inv_xor_acc(uint8_t* acc_base, const uint8_t* tmp_base,
                                         size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
        if (bytes == 0u) return;
        if constexpr (Ops::kHasSimdGf8R8) {
            Ops::gf8_r8_inv_xor_acc(acc_base, tmp_base, row_step, tw7, bytes);
            return;
        }
        for (size_t pos = 0u; pos < bytes; pos += 128u) {
            const size_t chunk = pk_min_sz(size_t{128u}, bytes - pos);
            r2b32_sub_r8_inv_xor_acc_chunk(acc_base, tmp_base, row_step, pos, chunk, tw7);
        }
    }

    static void r2b32_sub_r4_fwd(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                 uint8_t m02, uint8_t m01, uint8_t m23, size_t bytes) noexcept {
        Ops::gf8_r4_fwd(p0, p1, p2, p3, bytes, m02, m01, m23);
    }

    static void r2b32_sub_r4_inv(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                 uint8_t m02, uint8_t m01, uint8_t m23, size_t bytes) noexcept {
        Ops::gf8_r4_inv(p0, p1, p2, p3, bytes, m02, m01, m23);
    }

    CHEETAH_NOINLINE static void r2b32_sub_r4_inv_xor_acc_chunk(
        uint8_t* acc_base, const uint8_t* tmp_base, size_t row_step, size_t pos, size_t chunk,
        uint8_t m02, uint8_t m01, uint8_t m23) noexcept {
        alignas(64) uint8_t buf[4 * 128];
        for (size_t i = 0; i < 4u; ++i) {
            std::memcpy(buf + i * 128u, tmp_base + i * row_step + pos, chunk);
        }
        r2b32_sub_r4_inv(buf, buf + 128u, buf + 256u, buf + 384u, m02, m01, m23, chunk);
        for (size_t i = 0; i < 4u; ++i) {
            Ops::xor_buf(acc_base + i * row_step + pos, buf + i * 128u, chunk);
        }
    }

    static void r2b32_sub_r4_inv_xor_acc(uint8_t* acc_base, const uint8_t* tmp_base,
                                         size_t row_step, uint8_t m02, uint8_t m01,
                                         uint8_t m23, size_t bytes) noexcept {
        if (bytes == 0u) return;
        if constexpr (Ops::kHasSimdGf8R8) {
            Ops::gf8_r4_inv_xor_acc(acc_base, tmp_base, row_step, m02, m01, m23, bytes);
            return;
        }
        for (size_t pos = 0u; pos < bytes; pos += 128u) {
            const size_t chunk = pk_min_sz(size_t{128u}, bytes - pos);
            r2b32_sub_r4_inv_xor_acc_chunk(acc_base, tmp_base, row_step, pos, chunk, m02, m01, m23);
        }
    }

    static void gf8_r4_inv_from_ptrs_impl(uint8_t* __restrict dst_base, size_t dst_row_step,
                                          const uint8_t* const s[4], size_t src_off, size_t bytes,
                                          uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        if (bytes == 0u) return;
        if constexpr (Ops::kHasSimdGf8R8) {
            Ops::gf8_r4_inv_from_ptrs(dst_base, dst_row_step, s, src_off, bytes, tw02, tw01, tw23);
            return;
        }
        for (uint32_t r = 0u; r < 4u; ++r) {
            uint8_t* dst = dst_base + static_cast<size_t>(r) * dst_row_step;
            if (s[r]) std::memcpy(dst, s[r] + src_off, bytes);
            else std::memset(dst, 0, bytes);
        }
        Ops::gf8_r4_inv(dst_base, dst_base + dst_row_step,
                        dst_base + 2u * dst_row_step, dst_base + 3u * dst_row_step,
                        bytes, tw02, tw01, tw23);
    }

    static void gf8_r4_fwd_to_ptrs_impl(uint8_t* const d[4], size_t dst_off,
                                        const uint8_t* __restrict src_base, size_t src_row_step,
                                        size_t bytes, uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        if constexpr (Ops::kHasSimdGf8R8) {
            Ops::gf8_r4_fwd_to_ptrs(d, dst_off, src_base, src_row_step, bytes, tw02, tw01, tw23);
            return;
        }
        alignas(64) uint8_t buf[4][512];
        for (size_t off = 0u; off < bytes; off += 512u) {
            const size_t chunk = pk_min_sz(512u, bytes - off);
            for (uint32_t r = 0u; r < 4u; ++r) {
                std::memcpy(buf[r], src_base + static_cast<size_t>(r) * src_row_step + off, chunk);
            }
            Ops::gf8_r4_fwd(buf[0], buf[1], buf[2], buf[3], chunk, tw02, tw01, tw23);
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (d[r]) std::memcpy(d[r] + dst_off + off, buf[r], chunk);
            }
        }
    }

    static void r2b32_tower16_r4_fwd(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                     const TowerTwiddle& tw02, const TowerTwiddle& tw01,
                                     const TowerTwiddle& tw23, size_t bytes) noexcept {
        tower_r4_fwd_planar(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    }

    static void r2b32_tower16_r4_inv(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                     const TowerTwiddle& tw02, const TowerTwiddle& tw01,
                                     const TowerTwiddle& tw23, size_t bytes) noexcept {
        tower_r4_inv_planar(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    }

    CHEETAH_NOINLINE static void r2b32_tower16_r4_inv_xor_acc_128(
        uint8_t* acc_base, const uint8_t* tmp_base, size_t row_step, size_t pos,
        const TowerTwiddle& tw02, const TowerTwiddle& tw01, const TowerTwiddle& tw23) noexcept {
        alignas(64) uint8_t buf[4 * 128];
        for (size_t i = 0; i < 4u; ++i) {
            std::memcpy(buf + i * 128u, tmp_base + i * row_step + pos, 128u);
        }
        r2b32_tower16_r4_inv(buf, buf + 128u, buf + 256u, buf + 384u, tw02, tw01, tw23, 128u);
        for (size_t i = 0; i < 4u; ++i) {
            Ops::xor_buf(acc_base + i * row_step + pos, buf + i * 128u, 128u);
        }
    }

    static void r2b32_tower16_r4_inv_xor_acc(uint8_t* acc_base, const uint8_t* tmp_base,
                                             size_t row_step, const TowerTwiddle& tw02,
                                             const TowerTwiddle& tw01, const TowerTwiddle& tw23,
                                             size_t bytes) noexcept {
#if defined(CHEETAH_PK_IMPL_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        Ops::template tower_r4_inv_planar_general<true>(
            acc_base, acc_base + row_step, acc_base + 2u * row_step, acc_base + 3u * row_step,
            tw02, tw01, tw23, bytes & ~size_t{127u}, tmp_base, row_step);
#else
        for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
            r2b32_tower16_r4_inv_xor_acc_128(acc_base, tmp_base, row_step, pos, tw02, tw01, tw23);
        }
#endif
    }

    static void r2b32_tower16_r4_f4_fwd(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                        const R2B32DecoupledF4& prep, size_t bytes) noexcept {
        if (prep.is_zero) {
            r2b32_sub_r4_fwd(p0, p1, p2, p3, 0u, 0u, prep.omega, bytes);
            return;
        }
        if (prep.is_subfield) {
            const uint8_t m01 = static_cast<uint8_t>(prep.mu0);
            const uint8_t m23 = static_cast<uint8_t>(m01 ^ prep.omega);
            const uint8_t m02 = static_cast<uint8_t>(pk_gf256_sq(m01) ^ m01);
            r2b32_sub_r4_fwd(p0, p1, p2, p3, m02, m01, m23, bytes);
            return;
        }
        const TowerTwiddle tw01 = prep.tw3[0];
        const TowerTwiddle tw02 = prep.tw3[1];
        const TowerTwiddle tw23{
            static_cast<uint8_t>(tw01.k0 ^ prep.omega),
            tw01.k1,
            static_cast<uint8_t>(tw01.k2 ^ prep.omega),
            TwiddleKind::General
        };
        r2b32_tower16_r4_fwd(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    }

    static void r2b32_tower16_r4_f4_inv(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                        const R2B32DecoupledF4& prep, size_t bytes) noexcept {
        if (prep.is_zero) {
            r2b32_sub_r4_inv(p0, p1, p2, p3, 0u, 0u, prep.omega, bytes);
            return;
        }
        if (prep.is_subfield) {
            const uint8_t m01 = static_cast<uint8_t>(prep.mu0);
            const uint8_t m23 = static_cast<uint8_t>(m01 ^ prep.omega);
            const uint8_t m02 = static_cast<uint8_t>(pk_gf256_sq(m01) ^ m01);
            r2b32_sub_r4_inv(p0, p1, p2, p3, m02, m01, m23, bytes);
            return;
        }
        const TowerTwiddle tw01 = prep.tw3[0];
        const TowerTwiddle tw02 = prep.tw3[1];
        const TowerTwiddle tw23{
            static_cast<uint8_t>(tw01.k0 ^ prep.omega),
            tw01.k1,
            static_cast<uint8_t>(tw01.k2 ^ prep.omega),
            TwiddleKind::General
        };
        r2b32_tower16_r4_inv(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    }

    static void r2b32_tower16_r2_fwd_lo_only(uint8_t* x, const uint8_t* y,
                                             const TowerTwiddle& tw, size_t bytes) noexcept {
        tower_scale_xor_planar(x, y, tw, bytes);
    }

    static void r2b32_tower16_r2_inv_zero_hi(uint8_t* x, uint8_t* y,
                                             const TowerTwiddle& tw, uint8_t /*alpha*/,
                                             size_t bytes) noexcept {
        tower_r2_inv_zero_hi_planar(x, y, tw, bytes);
    }

    static void r2b32_tower16_r2_fwd_oop(uint8_t* dx, uint8_t* dy,
                                         const uint8_t* sx, const uint8_t* sy,
                                         const TowerTwiddle& tw, size_t bytes) noexcept {
        std::memcpy(dx, sx, bytes);
        std::memcpy(dy, sy, bytes);
        tower_r2_fwd_planar(dx, dy, tw, bytes);
    }

    CHEETAH_NOINLINE static void r2b32_tower16_r2_inv_xor_acc_128(
        uint8_t* ax, uint8_t* ay, const uint8_t* tx, const uint8_t* ty,
        const TowerTwiddle& tw) noexcept {
        alignas(64) uint8_t bx[128];
        alignas(64) uint8_t by[128];
        std::memcpy(bx, tx, 128u);
        std::memcpy(by, ty, 128u);
        tower_r2_inv_planar(bx, by, tw, 128u);
        Ops::xor_buf(ax, bx, 128u);
        Ops::xor_buf(ay, by, 128u);
    }

    static void r2b32_tower16_r2_inv_xor_acc(uint8_t* ax, uint8_t* ay,
                                             const uint8_t* tx, const uint8_t* ty,
                                             const TowerTwiddle& tw, size_t bytes) noexcept {
#if defined(CHEETAH_PK_IMPL_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        Ops::tower16_inv_acc(ax, ay, tx, ty, tw, bytes & ~size_t{127u});
#else
        for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
            r2b32_tower16_r2_inv_xor_acc_128(ax + pos, ay + pos, tx + pos, ty + pos, tw);
        }
#endif
    }

    // Core 128B packet multiply C = A * W over GF(2^32) using Ops' SIMD GF(2^16) engine.
    // Marked NOINLINE (zero internal loops) so AVX2 outer loops emit zero stack YMM spills!
    CHEETAH_NOINLINE static void r2b32_mul_packet_scale(uint8_t* dst128,
                                                        const uint8_t* in128,
                                                        const Tower32Twiddle& tw) noexcept {
        const uint8_t* a0 = in128;
        const uint8_t* a1 = in128 + 64u;
        alignas(64) uint8_t out[128];
        uint8_t* c0 = out;
        uint8_t* c1 = out + 64u;
        if (tw.kind == Twiddle32Kind::ImaginaryV) {
            alignas(64) uint8_t s[64];
            std::memcpy(s, a0, 64u);
            Ops::xor_buf(s, a1, 64u);
            tower_scale_planar(c0, a1, tw.m1, 64u);
            tower_scale_planar(c1, s, tw.m2, 64u);
            std::memcpy(dst128, out, 128u);
            return;
        }
        if (tw.kind == Twiddle32Kind::DiagonalV) {
            alignas(64) uint8_t p0[64];
            tower_scale_planar(p0, a0, tw.m0, 64u);
            std::memcpy(c1, p0, 64u);
            std::memcpy(c0, p0, 64u);
            tower_scale_xor_planar(c0, a1, tw.m1, 64u);
            std::memcpy(dst128, out, 128u);
            return;
        }
        alignas(64) uint8_t p0[64];
        alignas(64) uint8_t s[64];
        std::memcpy(s, a0, 64u);
        Ops::xor_buf(s, a1, 64u);
        tower_scale_planar(p0, a0, tw.m0, 64u);
        std::memcpy(c0, p0, 64u);
        tower_scale_xor_planar(c0, a1, tw.m1, 64u);
        std::memcpy(c1, p0, 64u);
        tower_scale_xor_planar(c1, s, tw.m2, 64u);
        std::memcpy(dst128, out, 128u);
    }

    CHEETAH_NOINLINE static void r2b32_mul_packet_scale_xor(uint8_t* __restrict dst128,
                                                            const uint8_t* __restrict in128,
                                                            const Tower32Twiddle& tw) noexcept {
        alignas(64) uint8_t out[128];
        r2b32_mul_packet_scale(out, in128, tw);
        Ops::xor_buf(dst128, out, 128u);
    }

    CHEETAH_NOINLINE static void r2b32_tower32_scale(uint8_t* dst, const uint8_t* src,
                                                     const Tower32Twiddle& tw, size_t bytes) noexcept {
        if constexpr (Ops::kHasSimdTower32Fused) {
            Ops::tower32_scale(dst, src, tw, bytes);
            return;
        }
        if (tw.kind == Twiddle32Kind::Zero) {
            std::memset(dst, 0, bytes);
            return;
        }
        if (tw.kind == Twiddle32Kind::One) {
            if (dst != src) std::memcpy(dst, src, bytes);
            return;
        }
        if (tw.kind == Twiddle32Kind::GF256 || tw.kind == Twiddle32Kind::GF65536) {
            tower_scale_planar(dst, src, tw.m0, bytes);
            return;
        }
        for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
            r2b32_mul_packet_scale(dst + pos, src + pos, tw);
        }
    }

    CHEETAH_NOINLINE static void r2b32_tower32_scale_xor(uint8_t* __restrict dst,
                                                         const uint8_t* __restrict src,
                                                         const Tower32Twiddle& tw, size_t bytes) noexcept {
        if constexpr (Ops::kHasSimdTower32Fused) {
            Ops::tower32_scale_xor(dst, src, tw, bytes);
            return;
        }
        if (tw.kind == Twiddle32Kind::Zero) return;
        if (tw.kind == Twiddle32Kind::One) {
            Ops::xor_buf(dst, src, bytes);
            return;
        }
        if (tw.kind == Twiddle32Kind::GF256 || tw.kind == Twiddle32Kind::GF65536) {
            tower_scale_xor_planar(dst, src, tw.m0, bytes);
            return;
        }
        for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
            r2b32_mul_packet_scale_xor(dst + pos, src + pos, tw);
        }
    }

    static void r2b32_tower32_xor_scale_inplace(uint8_t* __restrict dst,
                                                const uint8_t* __restrict xor_src,
                                                const Tower32Twiddle& tw, size_t bytes) noexcept {
        if (tw.kind == Twiddle32Kind::Zero) {
            std::memset(dst, 0, bytes);
            return;
        }
        Ops::xor_buf(dst, xor_src, bytes);
        if (tw.kind == Twiddle32Kind::One) return;
        r2b32_tower32_scale(dst, dst, tw, bytes);
    }

    static void r2b32_tower32_r2_fwd(uint8_t* __restrict x, uint8_t* __restrict y,
                                     const Tower32Twiddle& tw, size_t bytes) noexcept {
        if constexpr (Ops::kHasSimdTower32Fused) {
            Ops::tower32_r2_fwd(x, y, tw, bytes);
            return;
        }
        if (tw.kind == Twiddle32Kind::Zero || tw.kind == Twiddle32Kind::One ||
            tw.kind == Twiddle32Kind::GF256 || tw.kind == Twiddle32Kind::GF65536) {
            tower_r2_fwd_planar(x, y, tw.m0, bytes);
            return;
        }
        r2b32_tower32_scale_xor(x, y, tw, bytes);
        Ops::xor_buf(y, x, bytes);
    }

    static void r2b32_tower32_r2_inv(uint8_t* __restrict x, uint8_t* __restrict y,
                                     const Tower32Twiddle& tw, size_t bytes) noexcept {
        if constexpr (Ops::kHasSimdTower32Fused) {
            Ops::tower32_r2_inv(x, y, tw, bytes);
            return;
        }
        if (tw.kind == Twiddle32Kind::Zero || tw.kind == Twiddle32Kind::One ||
            tw.kind == Twiddle32Kind::GF256 || tw.kind == Twiddle32Kind::GF65536) {
            tower_r2_inv_planar(x, y, tw.m0, bytes);
            return;
        }
        Ops::xor_buf(y, x, bytes);
        r2b32_tower32_scale_xor(x, y, tw, bytes);
    }

    static void r2b32_tower32_r2_fwd_lo_only(uint8_t* __restrict x, const uint8_t* __restrict y,
                                             const Tower32Twiddle& tw, size_t bytes) noexcept {
        r2b32_tower32_scale_xor(x, y, tw, bytes);
    }

    static void r2b32_tower32_r2_inv_zero_hi(uint8_t* __restrict x, uint8_t* __restrict y,
                                             const Tower32Twiddle& tw_1xor, size_t bytes) noexcept {
        std::memcpy(y, x, bytes);
        r2b32_tower32_scale(x, x, tw_1xor, bytes);
    }

    static void r2b32_tower32_r2_fwd_oop(uint8_t* __restrict dx, uint8_t* __restrict dy,
                                         const uint8_t* __restrict sx, const uint8_t* __restrict sy,
                                         const Tower32Twiddle& tw, size_t bytes) noexcept {
        std::memcpy(dx, sx, bytes);
        std::memcpy(dy, sy, bytes);
        r2b32_tower32_r2_fwd(dx, dy, tw, bytes);
    }

    CHEETAH_NOINLINE static void r2b32_tower32_r2_inv_xor_acc_128(
        uint8_t* __restrict ax, uint8_t* __restrict ay,
        const uint8_t* __restrict tx, const uint8_t* __restrict ty,
        const Tower32Twiddle& tw) noexcept {
        alignas(64) uint8_t bx[128];
        alignas(64) uint8_t by[128];
        std::memcpy(bx, tx, 128u);
        std::memcpy(by, ty, 128u);
        r2b32_tower32_r2_inv(bx, by, tw, 128u);
        Ops::xor_buf(ax, bx, 128u);
        Ops::xor_buf(ay, by, 128u);
    }

    static void r2b32_tower32_r2_inv_xor_acc(uint8_t* __restrict ax, uint8_t* __restrict ay,
                                             const uint8_t* __restrict tx,
                                             const uint8_t* __restrict ty,
                                             const Tower32Twiddle& tw, size_t bytes) noexcept {
#if defined(CHEETAH_PK_IMPL_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        Ops::tower32_inv_acc(ax, ay, tx, ty, tw, bytes & ~size_t{127u});
#else
        for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
            r2b32_tower32_r2_inv_xor_acc_128(ax + pos, ay + pos, tx + pos, ty + pos, tw);
        }
#endif
    }

    CHEETAH_NOINLINE static void r2b32_pad64(uint8_t* dst128, const uint8_t* src64) noexcept {
        std::memset(dst128, 0, 128u);
        std::memcpy(dst128 + 0u, src64 + 0u, 16u);
        std::memcpy(dst128 + 32u, src64 + 16u, 16u);
        std::memcpy(dst128 + 64u, src64 + 32u, 16u);
        std::memcpy(dst128 + 96u, src64 + 48u, 16u);
    }

    CHEETAH_NOINLINE static void r2b32_unpad64(uint8_t* dst64, const uint8_t* src128) noexcept {
        std::memcpy(dst64 + 0u, src128 + 0u, 16u);
        std::memcpy(dst64 + 16u, src128 + 32u, 16u);
        std::memcpy(dst64 + 32u, src128 + 64u, 16u);
        std::memcpy(dst64 + 48u, src128 + 96u, 16u);
    }

    static void r2b32_bary_accum_k(uint32_t k_out,
                                   uint8_t* const* __restrict dsts,
                                   const uint8_t* const* __restrict srcs,
                                   const Tower32Twiddle* const* __restrict tws,
                                   uint32_t count, size_t off, size_t len,
                                   bool first_batch) noexcept {
#if defined(CHEETAH_PK_IMPL_AVX512) || defined(CHEETAH_PK_IMPL_AVX2)
        // NW-5 (EXP-3 / S2): On plain AVX-512 (k_out >= 4) & AVX2 (k_out >= 3) without GFNI,
        // 5-const-mul 7-pt Toom-2.5 accelerates multi-output barycentric MACs whenever
        // count >= 16 (and falls back cleanly on non-default (alpha, beta) towers).
#if defined(CHEETAH_PK_IMPL_AVX512)
        constexpr uint32_t kMinToom7Nr = 4u;
#else
        constexpr uint32_t kMinToom7Nr = 3u;
#endif
        if (k_out >= kMinToom7Nr && k_out <= 8u && count >= 16u && len >= 64u) {
            r2b32_bary_accum_many_toom7_impl(k_out, dsts, srcs, tws, count, off, len, first_batch);
            return;
        }
#endif
        if constexpr (Ops::kHasSimdBary32) {
            Ops::bary_accum_gf32(k_out, dsts, srcs, tws, count, off, len, first_batch);
            return;
        }
        if (count == 0u) {
            if (first_batch && len > 0u) {
                for (uint32_t d = 0u; d < k_out; ++d) {
                    std::memset(dsts[d] + off, 0, len);
                }
            }
            return;
        }
        const size_t full128 = len & ~size_t(127u);
        if (full128 > 0u) {
            for (uint32_t j = 0u; j < count; ++j) {
                const uint8_t* sp = srcs[j] + off;
                if (first_batch && j == 0u) {
                    for (uint32_t d = 0u; d < k_out; ++d) {
                        r2b32_tower32_scale(dsts[d] + off, sp, tws[d][j], full128);
                    }
                } else {
                    for (uint32_t d = 0u; d < k_out; ++d) {
                        r2b32_tower32_scale_xor(dsts[d] + off, sp, tws[d][j], full128);
                    }
                }
            }
        }
        if ((len & size_t(64u)) != 0u) {
            const size_t tail_off = off + full128;
            alignas(64) uint8_t s128[128];
            alignas(64) uint8_t acc128[4][128];
            if (first_batch) {
                for (uint32_t d = 0u; d < k_out; ++d) std::memset(acc128[d], 0, 128u);
            } else {
                for (uint32_t d = 0u; d < k_out; ++d) r2b32_pad64(acc128[d], dsts[d] + tail_off);
            }
            for (uint32_t j = 0u; j < count; ++j) {
                r2b32_pad64(s128, srcs[j] + tail_off);
                for (uint32_t d = 0u; d < k_out; ++d) {
                    r2b32_tower32_scale_xor(acc128[d], s128, tws[d][j], 128u);
                }
            }
            for (uint32_t d = 0u; d < k_out; ++d) {
                r2b32_unpad64(dsts[d] + tail_off, acc128[d]);
            }
        }
    }

    static void r2b32_bary_accum_1(uint8_t* __restrict dst0,
                                   const uint8_t* const* __restrict srcs,
                                   const Tower32Twiddle* __restrict tw0,
                                   uint32_t count, size_t off, size_t len,
                                   bool first_batch, bool /*nt_store*/) noexcept {
        uint8_t* ds[1] = {dst0};
        const Tower32Twiddle* ts[1] = {tw0};
        r2b32_bary_accum_k(1u, ds, srcs, ts, count, off, len, first_batch);
    }

    static void r2b32_bary_accum_2(uint8_t* __restrict dst0, uint8_t* __restrict dst1,
                                   const uint8_t* const* __restrict srcs,
                                   const Tower32Twiddle* __restrict tw0,
                                   const Tower32Twiddle* __restrict tw1,
                                   uint32_t count, size_t off, size_t len,
                                   bool first_batch, bool /*nt_store*/) noexcept {
        uint8_t* ds[2] = {dst0, dst1};
        const Tower32Twiddle* ts[2] = {tw0, tw1};
        r2b32_bary_accum_k(2u, ds, srcs, ts, count, off, len, first_batch);
    }

    static void r2b32_bary_accum_3(uint8_t* const* __restrict dsts,
                                   const uint8_t* const* __restrict srcs,
                                   const Tower32Twiddle* __restrict tw0,
                                   const Tower32Twiddle* __restrict tw1,
                                   const Tower32Twiddle* __restrict tw2,
                                   uint32_t count, size_t off, size_t len,
                                   bool first_batch, bool /*nt_store*/) noexcept {
        const Tower32Twiddle* ts[3] = {tw0, tw1, tw2};
        r2b32_bary_accum_k(3u, dsts, srcs, ts, count, off, len, first_batch);
    }

    static void r2b32_bary_accum_4(uint8_t* const* __restrict dsts,
                                   const uint8_t* const* __restrict srcs,
                                   const Tower32Twiddle* __restrict tw0,
                                   const Tower32Twiddle* __restrict tw1,
                                   const Tower32Twiddle* __restrict tw2,
                                   const Tower32Twiddle* __restrict tw3,
                                   uint32_t count, size_t off, size_t len,
                                   bool first_batch, bool /*nt_store*/) noexcept {
        const Tower32Twiddle* ts[4] = {tw0, tw1, tw2, tw3};
        r2b32_bary_accum_k(4u, dsts, srcs, ts, count, off, len, first_batch);
    }

#if defined(CHEETAH_PK_IMPL_AVX512) || defined(CHEETAH_PK_IMPL_AVX2)
    static void r2b32_bary_accum_many_toom7_impl(
        uint32_t k_out,
        uint8_t* const* __restrict dsts,
        const uint8_t* const* __restrict srcs,
        const Tower32Twiddle* const* __restrict tws,
        uint32_t count, size_t off, size_t len,
        bool first_batch) noexcept {
        auto fallback_ops = [&](uint32_t rb, uint32_t nsub, uint32_t cb, uint32_t cn, bool fb) noexcept {
            for (uint32_t s = 0u; s < nsub; ) {
                const uint32_t ks = (nsub - s >= 4u) ? 4u : (nsub - s);
                const Tower32Twiddle* sub_tw[4]{};
                for (uint32_t q = 0u; q < ks; ++q) sub_tw[q] = tws[rb + s + q] + cb;
                Ops::bary_accum_gf32(ks, dsts + rb + s, srcs + cb, sub_tw, cn, off, len, fb);
                s += ks;
            }
        };
#if defined(CHEETAH_PK_IMPL_AVX512)
        constexpr uint32_t kMinToom7Nr = 4u;
#else
        constexpr uint32_t kMinToom7Nr = 3u;
#endif
        alignas(64) uint8_t w7[7][kPkToom7Chunk * 8u];
        for (uint32_t r0 = 0u; r0 < k_out; ) {
            const uint32_t rem = k_out - r0;
            if (rem < kMinToom7Nr) {
                fallback_ops(r0, rem, 0u, count, first_batch);
                r0 += rem;
                continue;
            }
            const uint32_t nr = (rem >= 8u) ? 8u : rem;
            for (uint32_t c0 = 0u; c0 < count; ) {
                const uint32_t rem_src = count - c0;
                const uint32_t cur_n = (rem_src < kPkToom7Chunk) ? rem_src : kPkToom7Chunk;
                const bool fb = first_batch && (c0 == 0u);
                bool all_def = true;
                for (uint32_t j = 0u; j < cur_n && all_def; ++j) {
                    for (uint32_t r = 0u; r < nr; ++r) {
                        uint8_t e[7];
                        if (!pk_toom7_decode_eval_tw32(tws[r0 + r][c0 + j], e)) {
                            all_def = false;
                            break;
                        }
                        for (uint32_t p = 0u; p < 7u; ++p) {
                            w7[p][static_cast<size_t>(j) * 8u + r] = e[p];
                        }
                    }
                }
                if (!all_def) {
                    fallback_ops(r0, nr, c0, cur_n, fb);
                } else {
#if defined(CHEETAH_PK_IMPL_AVX512)
                    pk_toom7_avx512_dispatch_nr(nr, dsts + r0, srcs + c0, w7, cur_n, off, len, fb);
#else
                    pk_toom7_avx2_dispatch_nr(nr, dsts + r0, srcs + c0, w7, cur_n, off, len, fb);
#endif
                }
                c0 += cur_n;
            }
            r0 += nr;
        }
    }
#endif

    static void r2b32_bary_accum_many(uint32_t k_out,
                                      uint8_t* const* __restrict dsts,
                                      const uint8_t* const* __restrict srcs,
                                      const Tower32Twiddle* const* __restrict tws,
                                      uint32_t count, size_t off, size_t len,
                                      bool first_batch, bool /*nt_store*/) noexcept {
        if (k_out == 0u || len == 0u) return;
        if (count == 0u) {
            if (first_batch) {
                for (uint32_t d = 0u; d < k_out; ++d) std::memset(dsts[d] + off, 0, len);
            }
            return;
        }
#if defined(CHEETAH_PK_IMPL_AVX512) || defined(CHEETAH_PK_IMPL_AVX2)
        r2b32_bary_accum_many_toom7_impl(k_out, dsts, srcs, tws, count, off, len, first_batch);
#elif defined(CHEETAH_PK_IMPL_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        auto fallback_neon = [&](uint32_t rb, uint32_t nsub, uint32_t cb, uint32_t cn, bool fb) noexcept {
            for (uint32_t s = 0u; s < nsub; ) {
                const uint32_t ks = (nsub - s >= 2u) ? 2u : 1u;
                const Tower32Twiddle* sub_tw[2]{};
                for (uint32_t q = 0u; q < ks; ++q) sub_tw[q] = tws[rb + s + q] + cb;
                Ops::bary_accum_gf32(ks, dsts + rb + s, srcs + cb, sub_tw, cn, off, len, fb);
                s += ks;
            }
        };
        constexpr uint32_t kNeonToom7Chunk = 8u;
        alignas(16) uint8_t w7[7][kNeonToom7Chunk * 8u];
        const uint8_t* w7_ptrs[7] = {
            w7[0], w7[1], w7[2], w7[3], w7[4], w7[5], w7[6],
        };
        for (uint32_t r0 = 0u; r0 < k_out; ) {
            const uint32_t rem = k_out - r0;
            if (rem < 3u) {
                fallback_neon(r0, rem, 0u, count, first_batch);
                r0 += rem;
                continue;
            }
            const uint32_t nr = (rem >= 8u) ? 8u : rem;
            for (uint32_t c0 = 0u; c0 < count; ) {
                const uint32_t rem_src = count - c0;
                const uint32_t cur_n = (rem_src < kNeonToom7Chunk) ? rem_src : kNeonToom7Chunk;
                const bool fb = first_batch && (c0 == 0u);
                bool all_def = true;
                for (uint32_t j = 0u; j < cur_n && all_def; ++j) {
                    for (uint32_t r = 0u; r < nr; ++r) {
                        uint8_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                        if (!cheetah_core::r2b32::toom7_decode_default_tw32(
                                tws[r0 + r][c0 + j], w0, w1, w2, w3)) {
                            all_def = false;
                            break;
                        }
                        uint8_t e7[7];
                        cheetah_core::r2b32::toom7_eval_u32_bytes(w0, w1, w2, w3, e7);
                        for (uint32_t p = 0u; p < 7u; ++p) {
                            w7[p][static_cast<size_t>(j) * 8u + r] = e7[p];
                        }
                    }
                }
                if (!all_def) {
                    fallback_neon(r0, nr, c0, cur_n, fb);
                } else {
                    Ops::bary_accum_gf32_toom7_precomp(
                        nr, dsts + r0, srcs + c0, w7_ptrs, cur_n, off, len, fb);
                }
                c0 += cur_n;
            }
            r0 += nr;
        }
#else
        for (uint32_t r0 = 0u; r0 < k_out; ) {
            const uint32_t nr = (k_out - r0 >= 4u) ? 4u : (k_out - r0);
            r2b32_bary_accum_k(nr, dsts + r0, srcs, tws + r0, count, off, len, first_batch);
            r0 += nr;
        }
#endif
    }

#if defined(CHEETAH_PK_IMPL_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    static void r2b32_bary_accum_toom7_precomp(uint32_t nr,
                                               uint8_t* const* __restrict dsts,
                                               const uint8_t* const* __restrict srcs,
                                               const uint8_t* const w7_planes[7],
                                               uint32_t count, size_t off, size_t len,
                                               bool first_batch, bool /*nt_store*/) noexcept {
        Ops::bary_accum_gf32_toom7_precomp(nr, dsts, srcs, w7_planes, count, off, len, first_batch);
    }

    static void r2b32_bary_accum_sub16_precomp(uint32_t nr,
                                               uint8_t* const* __restrict dsts,
                                               const uint8_t* const* __restrict srcs,
                                               const uint8_t* const w3_planes[3],
                                               uint32_t count, size_t off, size_t len,
                                               bool first_batch, bool /*nt_store*/) noexcept {
        Ops::bary_accum_gf32_sub16_precomp(nr, dsts, srcs, w3_planes, count, off, len, first_batch);
    }
#endif

#if defined(CHEETAH_PK_IMPL_AVX512) || defined(CHEETAH_PK_IMPL_AVX2)
    static void r2b32_bary_accum_toom7_precomp(uint32_t nr,
                                               uint8_t* const* __restrict dsts,
                                               const uint8_t* const* __restrict srcs,
                                               const uint8_t* const w7_planes[7],
                                               uint32_t count, size_t off, size_t len,
                                               bool first_batch, bool /*nt_store*/) noexcept {
        if (nr == 0u || nr > 8u || len == 0u) return;
        if (count == 0u) {
            if (first_batch) {
                for (uint32_t d = 0u; d < nr; ++d) std::memset(dsts[d] + off, 0, len);
            }
            return;
        }
#if defined(CHEETAH_PK_IMPL_AVX512)
        switch (nr) {
            case 8u: pk_toom7_avx512_precomp_exec<8u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 7u: pk_toom7_avx512_precomp_exec<7u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 6u: pk_toom7_avx512_precomp_exec<6u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 5u: pk_toom7_avx512_precomp_exec<5u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 4u: pk_toom7_avx512_precomp_exec<4u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 3u: pk_toom7_avx512_precomp_exec<3u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 2u: pk_toom7_avx512_precomp_exec<2u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            default: pk_toom7_avx512_precomp_exec<1u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
        }
#else
        switch (nr) {
            case 8u: pk_toom7_avx2_precomp_exec<8u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 7u: pk_toom7_avx2_precomp_exec<7u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 6u: pk_toom7_avx2_precomp_exec<6u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 5u: pk_toom7_avx2_precomp_exec<5u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 4u: pk_toom7_avx2_precomp_exec<4u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 3u: pk_toom7_avx2_precomp_exec<3u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            case 2u: pk_toom7_avx2_precomp_exec<2u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
            default: pk_toom7_avx2_precomp_exec<1u>(dsts, srcs, w7_planes, count, off, len, first_batch); break;
        }
#endif
    }

    static void r2b32_bary_accum_sub16_precomp(uint32_t nr,
                                               uint8_t* const* __restrict dsts,
                                               const uint8_t* const* __restrict srcs,
                                               const uint8_t* const w3_planes[3],
                                               uint32_t count, size_t off, size_t len,
                                               bool first_batch, bool /*nt_store*/) noexcept {
        if (nr == 0u || nr > 8u || len == 0u) return;
        if (count == 0u) {
            if (first_batch) {
                for (uint32_t d = 0u; d < nr; ++d) std::memset(dsts[d] + off, 0, len);
            }
            return;
        }
#if defined(CHEETAH_PK_IMPL_AVX512)
        switch (nr) {
            case 8u: pk_sub16_avx512_precomp_exec<8u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 7u: pk_sub16_avx512_precomp_exec<7u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 6u: pk_sub16_avx512_precomp_exec<6u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 5u: pk_sub16_avx512_precomp_exec<5u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 4u: pk_sub16_avx512_precomp_exec<4u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 3u: pk_sub16_avx512_precomp_exec<3u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 2u: pk_sub16_avx512_precomp_exec<2u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            default: pk_sub16_avx512_precomp_exec<1u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
        }
#else
        switch (nr) {
            case 8u: pk_sub16_avx2_precomp_exec<8u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 7u: pk_sub16_avx2_precomp_exec<7u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 6u: pk_sub16_avx2_precomp_exec<6u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 5u: pk_sub16_avx2_precomp_exec<5u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 4u: pk_sub16_avx2_precomp_exec<4u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 3u: pk_sub16_avx2_precomp_exec<3u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            case 2u: pk_sub16_avx2_precomp_exec<2u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
            default: pk_sub16_avx2_precomp_exec<1u>(dsts, srcs, w3_planes, count, off, len, first_batch); break;
        }
#endif
    }

#if defined(CHEETAH_PK_IMPL_AVX512)
    static void r2b32_bary_accum_sub16_precomp_dual(uint32_t nr1,
                                                    uint8_t* const* __restrict dsts,
                                                    const uint8_t* const* __restrict srcs,
                                                    const uint8_t* const w3_blk0[3],
                                                    const uint8_t* const w3_blk1[3],
                                                    uint32_t count, size_t off, size_t len,
                                                    bool first_batch, bool /*nt_store*/) noexcept {
        if (nr1 == 0u || nr1 > 8u || len == 0u) return;
        if (count == 0u) {
            if (first_batch) {
                for (uint32_t d = 0u; d < 8u + nr1; ++d) std::memset(dsts[d] + off, 0, len);
            }
            return;
        }
        switch (nr1) {
            case 8u: pk_sub16_avx512_precomp_exec_dual<8u>(dsts, srcs, w3_blk0, w3_blk1, count, off, len, first_batch); break;
            case 7u: pk_sub16_avx512_precomp_exec_dual<7u>(dsts, srcs, w3_blk0, w3_blk1, count, off, len, first_batch); break;
            case 6u: pk_sub16_avx512_precomp_exec_dual<6u>(dsts, srcs, w3_blk0, w3_blk1, count, off, len, first_batch); break;
            case 5u: pk_sub16_avx512_precomp_exec_dual<5u>(dsts, srcs, w3_blk0, w3_blk1, count, off, len, first_batch); break;
            case 4u: pk_sub16_avx512_precomp_exec_dual<4u>(dsts, srcs, w3_blk0, w3_blk1, count, off, len, first_batch); break;
            case 3u: pk_sub16_avx512_precomp_exec_dual<3u>(dsts, srcs, w3_blk0, w3_blk1, count, off, len, first_batch); break;
            case 2u: pk_sub16_avx512_precomp_exec_dual<2u>(dsts, srcs, w3_blk0, w3_blk1, count, off, len, first_batch); break;
            default: pk_sub16_avx512_precomp_exec_dual<1u>(dsts, srcs, w3_blk0, w3_blk1, count, off, len, first_batch); break;
        }
    }
#endif
#endif

    static Tower32Twiddle pk_promote_tw16_to_tw32(const TowerTwiddle& tw16) noexcept {
        Twiddle32Kind kind = Twiddle32Kind::GF65536;
        switch (tw16.kind) {
            case TwiddleKind::Zero:     kind = Twiddle32Kind::Zero; break;
            case TwiddleKind::One:      kind = Twiddle32Kind::One; break;
            case TwiddleKind::Subfield: kind = Twiddle32Kind::GF256; break;
            case TwiddleKind::General:
            default:                    kind = Twiddle32Kind::GF65536; break;
        }
        return Tower32Twiddle{
            tw16,
            TowerTwiddle{0u, 0u, 0u, TwiddleKind::Zero},
            tw16,
            kind,
            {0u, 0u, 0u},
        };
    }

    static void r2b32_bary_accum_gf16sub_k(uint32_t k_out,
                                           uint8_t* const* __restrict dsts,
                                           const uint8_t* const* __restrict srcs,
                                           const TowerTwiddle* const* __restrict tws,
                                           uint32_t count,
                                           size_t len,
                                           bool first_batch) noexcept {
        if (k_out == 0u || len == 0u) return;
        if (count == 0u) {
            if (first_batch) {
                for (uint32_t d = 0u; d < k_out; ++d) std::memset(dsts[d], 0, len);
            }
            return;
        }
        const size_t full128 = len & ~size_t{127u};
        const bool has_tail64 = ((len & size_t{64u}) != 0u);

#if defined(CHEETAH_PK_IMPL_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        // Coefficients are already contiguous within each output row.
        for (uint32_t cb = 0; cb < count && full128; ) {
            const uint32_t jb = pk_min_u32(16u, count - cb);
            const bool load = !first_batch || cb != 0;
            uint32_t r = 0;
            for (; r + 1 < k_out; r += 2) {
                Ops::template gf16_matmul_tile_vtbl_3acc<2>(dsts[r], dsts[r + 1], srcs + cb, jb,
                    tws[r] + cb, tws[r + 1] + cb, full128, load, false, false);
            }
            if (r < k_out) {
                Ops::template gf16_matmul_tile_vtbl_3acc<1>(dsts[r], nullptr, srcs + cb, jb,
                    tws[r] + cb, nullptr, full128, load, false, false);
            }
            cb += jb;
        }
        if (has_tail64) {
            // Four 16-byte planes hold two independent GF16 vectors.
            for (uint32_t r = 0; r < k_out; ++r) {
                for (size_t off = full128; off < full128 + 64u; off += 32u) {
                    uint8_t* dp = dsts[r] + off;
                    uint8x16_t lo = first_batch ? vdupq_n_u8(0) : vld1q_u8(dp);
                    uint8x16_t hi = first_batch ? vdupq_n_u8(0) : vld1q_u8(dp + 16);
                    for (uint32_t j = 0; j < count; ++j) {
                        const uint8_t* sp = srcs[j] + off;
                        uint8x16_t a, b;
                        Ops::neon_gf16_mul_16B_onthefly(vld1q_u8(sp), vld1q_u8(sp + 16),
                            kNibblePairTbl.entry, tws[r][j], vdupq_n_u8(15), a, b);
                        lo = veorq_u8(lo, a);
                        hi = veorq_u8(hi, b);
                    }
                    vst1q_u8(dp, lo);
                    vst1q_u8(dp + 16, hi);
                }
            }
        }
#else
        if (full128 > 0u) {
            // Explicitly aggregate-initialize every element so Clang -O0 never emits
            // a weak COMDAT TowerTwiddle::TowerTwiddle() inside a SIMD leaf TU.
            constexpr uint32_t kBatch = 16u;
#define CHEETAH_PK_TW16_Z1  TowerTwiddle{0u, 0u, 0u, TwiddleKind::Zero}
#define CHEETAH_PK_TW16_Z4  CHEETAH_PK_TW16_Z1, CHEETAH_PK_TW16_Z1, CHEETAH_PK_TW16_Z1, CHEETAH_PK_TW16_Z1
#define CHEETAH_PK_TW16_Z16 CHEETAH_PK_TW16_Z4, CHEETAH_PK_TW16_Z4, CHEETAH_PK_TW16_Z4, CHEETAH_PK_TW16_Z4
            TowerTwiddle tw_mat[4u * kBatch] = {
                CHEETAH_PK_TW16_Z16, CHEETAH_PK_TW16_Z16,
                CHEETAH_PK_TW16_Z16, CHEETAH_PK_TW16_Z16,
            };
#undef CHEETAH_PK_TW16_Z16
#undef CHEETAH_PK_TW16_Z4
#undef CHEETAH_PK_TW16_Z1
            for (uint32_t cb = 0u; cb < count;) {
                const uint32_t jb = pk_min_u32(kBatch, count - cb);
                const bool fb = first_batch && (cb == 0u);
                for (uint32_t d = 0u; d < k_out; ++d) {
                    for (uint32_t j = 0u; j < jb; ++j) {
                        tw_mat[static_cast<size_t>(d) * jb + j] = tws[d][cb + j];
                    }
                }
                gf16_matmul(dsts, k_out, 0u, srcs + cb, jb, 0u, tw_mat, full128,
                            /*src_planar=*/true, /*dst_planar=*/true, /*xor_acc=*/!fb);
                cb += jb;
            }
        }
        if (has_tail64) {
            for (uint32_t j = 0u; j < count; ++j) {
                const Tower32Twiddle t0 = pk_promote_tw16_to_tw32(tws[0][j]);
                const Tower32Twiddle t1 = (k_out > 1u) ? pk_promote_tw16_to_tw32(tws[1][j]) : t0;
                const Tower32Twiddle t2 = (k_out > 2u) ? pk_promote_tw16_to_tw32(tws[2][j]) : t0;
                const Tower32Twiddle t3 = (k_out > 3u) ? pk_promote_tw16_to_tw32(tws[3][j]) : t0;
                const Tower32Twiddle* ts_one[4] = {&t0, &t1, &t2, &t3};
                const uint8_t* s_one[1] = {srcs[j]};
                r2b32_bary_accum_k(k_out, dsts, s_one, ts_one, 1u, full128, 64u,
                                   first_batch && (j == 0u));
            }
        }
#endif
    }

    static void r2b32_bary_accum_1_gf16sub(uint8_t* __restrict dst0,
                                           const uint8_t* const* __restrict srcs,
                                           const TowerTwiddle* __restrict tw0,
                                           uint32_t count, size_t len,
                                           bool first_batch, bool /*nt_store*/) noexcept {
        uint8_t* ds[1] = {dst0};
        const TowerTwiddle* ts[1] = {tw0};
        r2b32_bary_accum_gf16sub_k(1u, ds, srcs, ts, count, len, first_batch);
    }

    static void r2b32_bary_accum_2_gf16sub(uint8_t* __restrict dst0,
                                           uint8_t* __restrict dst1,
                                           const uint8_t* const* __restrict srcs,
                                           const TowerTwiddle* __restrict tw0,
                                           const TowerTwiddle* __restrict tw1,
                                           uint32_t count, size_t len,
                                           bool first_batch, bool /*nt_store*/) noexcept {
        uint8_t* ds[2] = {dst0, dst1};
        const TowerTwiddle* ts[2] = {tw0, tw1};
        r2b32_bary_accum_gf16sub_k(2u, ds, srcs, ts, count, len, first_batch);
    }

    static void r2b32_bary_accum_3_gf16sub(uint8_t* const* __restrict dsts,
                                           const uint8_t* const* __restrict srcs,
                                           const TowerTwiddle* __restrict tw0,
                                           const TowerTwiddle* __restrict tw1,
                                           const TowerTwiddle* __restrict tw2,
                                           uint32_t count, size_t len,
                                           bool first_batch, bool /*nt_store*/) noexcept {
        const TowerTwiddle* ts[3] = {tw0, tw1, tw2};
        r2b32_bary_accum_gf16sub_k(3u, dsts, srcs, ts, count, len, first_batch);
    }

    static void r2b32_bary_accum_4_gf16sub(uint8_t* const* __restrict dsts,
                                           const uint8_t* const* __restrict srcs,
                                           const TowerTwiddle* __restrict tw0,
                                           const TowerTwiddle* __restrict tw1,
                                           const TowerTwiddle* __restrict tw2,
                                           const TowerTwiddle* __restrict tw3,
                                           uint32_t count, size_t len,
                                           bool first_batch, bool /*nt_store*/) noexcept {
        const TowerTwiddle* ts[4] = {tw0, tw1, tw2, tw3};
        r2b32_bary_accum_gf16sub_k(4u, dsts, srcs, ts, count, len, first_batch);
    }

    static void r2b32_formal_deriv_cantor_range(uint8_t* slab, uint32_t n, size_t stride,
                                                size_t col_begin, size_t col_end) noexcept {
        if (n == 0u || col_begin >= col_end) return;
        const size_t len = col_end - col_begin;
        for (uint32_t r = 0u; r < n; ++r) {
            uint8_t* dst = slab + static_cast<size_t>(r) * stride + col_begin;
            std::memset(dst, 0, len);
            for (uint32_t bit = 1u; bit < n; bit <<= 1u) {
                if ((r & bit) == 0u) {
                    const uint8_t* src = slab + static_cast<size_t>(r | bit) * stride + col_begin;
                    Ops::xor_buf(dst, src, len);
                }
            }
        }
    }

#if !defined(CHEETAH_PK_IMPL_SCALAR)
    // Pure portable ctz32 (zero __builtin_ctz / tzcnt / rep bsf across all x86 & ARM tiers).
    static CHEETAH_FORCE_INLINE uint32_t pk_ctz32(uint32_t v) noexcept {
        uint32_t n = 0u;
        if ((v & 0x0000FFFFu) == 0u) { n += 16u; v >>= 16u; }
        if ((v & 0x000000FFu) == 0u) { n += 8u;  v >>= 8u;  }
        if ((v & 0x0000000Fu) == 0u) { n += 4u;  v >>= 4u;  }
        if ((v & 0x00000003u) == 0u) { n += 2u;  v >>= 2u;  }
        if ((v & 0x00000001u) == 0u) { n += 1u; }
        return n;
    }

    static CHEETAH_FORCE_INLINE void pk_xor_lin_tw32(LinTw32& dst, const LinTw32& src) noexcept {
#if defined(CHEETAH_PK_IMPL_NEON) && defined(__aarch64__)
        // Only nine bytes are live. A scalar XOR lets Clang carry the state
        // through the butterfly call in callee-saved general registers.
        uint64_t x, y;
        std::memcpy(&x, dst.k, sizeof(x));
        std::memcpy(&y, src.k, sizeof(y));
        x ^= y;
        std::memcpy(dst.k, &x, sizeof(x));
        dst.k[8] ^= src.k[8];
#else
        for (uint32_t i = 0u; i < 9u; ++i) {
            dst.k[i] = static_cast<uint8_t>(dst.k[i] ^ src.k[i]);
        }
#endif
    }

    static CHEETAH_FORCE_INLINE TowerTwiddle pk_classify_tw16(
        uint8_t k0, uint8_t k1, uint8_t k2) noexcept {
        if ((k0 | k1 | k2) == 0u) {
            return TowerTwiddle{0u, 0u, 0u, TwiddleKind::Zero};
        }
        if (k1 == 0u && k0 == k2) {
            if (k0 == 1u) return TowerTwiddle{1u, 0u, 1u, TwiddleKind::One};
            return TowerTwiddle{k0, 0u, k0, TwiddleKind::Subfield};
        }
        return TowerTwiddle{k0, k1, k2, TwiddleKind::General};
    }

    static CHEETAH_FORCE_INLINE Tower32Twiddle pk_lin_to_tw32(const LinTw32& lt) noexcept {
        const TowerTwiddle m0 = pk_classify_tw16(lt.k[0], lt.k[1], lt.k[2]);
        const TowerTwiddle m1 = pk_classify_tw16(lt.k[3], lt.k[4], lt.k[5]);
        const TowerTwiddle m2 = pk_classify_tw16(lt.k[6], lt.k[7], lt.k[8]);
        Twiddle32Kind kind = Twiddle32Kind::General32;
        if (m1.kind == TwiddleKind::Zero &&
            m0.k0 == m2.k0 && m0.k1 == m2.k1 && m0.k2 == m2.k2) {
            switch (m0.kind) {
                case TwiddleKind::Zero:     kind = Twiddle32Kind::Zero; break;
                case TwiddleKind::One:      kind = Twiddle32Kind::One; break;
                case TwiddleKind::Subfield: kind = Twiddle32Kind::GF256; break;
                case TwiddleKind::General:
                default:                    kind = Twiddle32Kind::GF65536; break;
            }
        } else if (m0.kind == TwiddleKind::Zero) {
            kind = Twiddle32Kind::ImaginaryV;
        } else if (m2.kind == TwiddleKind::Zero) {
            kind = Twiddle32Kind::DiagonalV;
        }
        return Tower32Twiddle{m0, m1, m2, kind, {0u, 0u, 0u}};
    }

    static void r2b32_ds_tower32_r2_rows_lin(uint8_t* x_base,
                                             uint8_t* y_base,
                                             uint32_t nrows,
                                             size_t stride,
                                             const LinTw32& lt,
                                             bool forward) noexcept {
        if (nrows == 0u || stride == 0u) return;
        const Tower32Twiddle tw = pk_lin_to_tw32(lt);
        const size_t total = static_cast<size_t>(nrows) * stride;
        if (forward) r2b32_tower32_r2_fwd(x_base, y_base, tw, total);
        else r2b32_tower32_r2_inv(x_base, y_base, tw, total);
    }

    static void r2b32_ds_tower32_leaf_lin(uint8_t* slab,
                                          uint32_t size,
                                          size_t stride,
                                          uint32_t st_lo,
                                          uint32_t st_hi,
                                          const LinTw32* base_tw,
                                          const LinTw32 (*tw_diff_lin)[26],
                                          bool forward) noexcept {
        if (size < 2u || stride == 0u || st_lo > st_hi) return;
        if (forward) {
            for (int s = static_cast<int>(st_hi); s >= static_cast<int>(st_lo); --s) {
                const uint32_t st = static_cast<uint32_t>(s);
                const uint32_t half = uint32_t{1} << st;
                const uint32_t step = half << 1u;
                const uint32_t num_g = size >> (st + 1u);
                const size_t half_bytes = static_cast<size_t>(half) * stride;
                LinTw32 lt = base_tw[st];
                const LinTw32* diff_st = tw_diff_lin[st];
                for (uint32_t g = 0u; g < num_g; ++g) {
                    if (g > 0u) pk_xor_lin_tw32(lt, diff_st[pk_ctz32(g)]);
                    const Tower32Twiddle tw = pk_lin_to_tw32(lt);
                    uint8_t* gx = slab + static_cast<size_t>(g * step) * stride;
                    r2b32_tower32_r2_fwd(gx, gx + half_bytes, tw, half_bytes);
                }
            }
        } else {
            for (uint32_t st = st_lo; st <= st_hi; ++st) {
                const uint32_t half = uint32_t{1} << st;
                const uint32_t step = half << 1u;
                const uint32_t num_g = size >> (st + 1u);
                const size_t half_bytes = static_cast<size_t>(half) * stride;
                LinTw32 lt = base_tw[st];
                const LinTw32* diff_st = tw_diff_lin[st];
                for (uint32_t g = 0u; g < num_g; ++g) {
                    if (g > 0u) pk_xor_lin_tw32(lt, diff_st[pk_ctz32(g)]);
                    const Tower32Twiddle tw = pk_lin_to_tw32(lt);
                    uint8_t* gx = slab + static_cast<size_t>(g * step) * stride;
                    r2b32_tower32_r2_inv(gx, gx + half_bytes, tw, half_bytes);
                }
            }
        }
    }

    static void r2b32_ds_tower32_st0_inv_from_ptrs(uint8_t* slab,
                                                   uint32_t size,
                                                   size_t stride,
                                                   const uint8_t* const* src_shards,
                                                   size_t src_off,
                                                   const LinTw32& base_tw0,
                                                   const LinTw32* tw_diff_lin0) noexcept {
        if (size < 2u || stride == 0u) return;
        LinTw32 lt = base_tw0;
        const uint32_t num_g = size >> 1u;
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) pk_xor_lin_tw32(lt, tw_diff_lin0[pk_ctz32(g)]);
            const uint8_t* sx = src_shards[2u * g] + src_off;
            const uint8_t* sy = src_shards[2u * g + 1u] + src_off;
            uint8_t* dx = slab + static_cast<size_t>(2u * g) * stride;
            uint8_t* dy = dx + stride;
            const Tower32Twiddle tw = pk_lin_to_tw32(lt);
            if constexpr (Ops::kHasSimdTower32Fused) {
                Ops::tower32_st0_inv_pair(dx, dy, sx, sy, tw, stride);
            } else {
                Ops::xor3_buf(dy, sx, sy, stride);
                if (tw.kind == Twiddle32Kind::Zero) {
                    std::memcpy(dx, sx, stride);
                } else if (tw.kind == Twiddle32Kind::One) {
                    std::memcpy(dx, sy, stride);
                } else {
                    std::memcpy(dx, sx, stride);
                    r2b32_tower32_scale_xor(dx, dy, tw, stride);
                }
            }
        }
    }

    static void r2b32_ds_tower32_st0_fwd_to_ptrs(const uint8_t* slab,
                                                 uint32_t size,
                                                 size_t stride,
                                                 uint8_t* const* dst_shards,
                                                 size_t dst_off,
                                                 uint32_t out_lim,
                                                 const LinTw32& base_tw0,
                                                 const LinTw32* tw_diff_lin0,
                                                 bool /*nt_store*/) noexcept {
        if (size < 2u || stride == 0u || out_lim == 0u) return;
        LinTw32 lt = base_tw0;
        const uint32_t num_g = size >> 1u;
        for (uint32_t g = 0u; g < num_g; ++g) {
            if (g > 0u) pk_xor_lin_tw32(lt, tw_diff_lin0[pk_ctz32(g)]);
            const uint32_t r0 = 2u * g;
            if (r0 >= out_lim) break;
            const bool write_r1 = (r0 + 1u < out_lim);
            const uint8_t* sx = slab + static_cast<size_t>(r0) * stride;
            const uint8_t* sy = sx + stride;
            uint8_t* dx = dst_shards[r0] + dst_off;
            uint8_t* dy = write_r1 ? (dst_shards[r0 + 1u] + dst_off) : nullptr;
            const Tower32Twiddle tw = pk_lin_to_tw32(lt);
            if constexpr (Ops::kHasSimdTower32Fused) {
                Ops::tower32_st0_fwd_pair(dx, dy, sx, sy, tw, stride);
            } else if (tw.kind == Twiddle32Kind::Zero) {
                std::memcpy(dx, sx, stride);
                if (dy) Ops::xor3_buf(dy, sx, sy, stride);
            } else if (tw.kind == Twiddle32Kind::One) {
                Ops::xor3_buf(dx, sx, sy, stride);
                if (dy) std::memcpy(dy, sx, stride);
            } else {
                std::memcpy(dx, sx, stride);
                r2b32_tower32_scale_xor(dx, sy, tw, stride);
                if (dy) Ops::xor3_buf(dy, dx, sy, stride);
            }
        }
    }

    static void r2b32_ds_sub_r8_rows(uint8_t* base,
                                     size_t row_step,
                                     uint32_t nrows,
                                     size_t stride,
                                     const uint8_t* tw7,
                                     bool forward) noexcept {
        if (nrows == 0u || stride == 0u) return;
        if (row_step / static_cast<size_t>(nrows) >= stride) {
            const size_t total = static_cast<size_t>(nrows) * stride;
            if (forward) r2b32_sub_r8_fwd(base, row_step, tw7, total);
            else r2b32_sub_r8_inv(base, row_step, tw7, total);
            return;
        }
        for (uint32_t i = 0u; i < nrows; ++i) {
            uint8_t* r0p = base + static_cast<size_t>(i) * stride;
            if (forward) r2b32_sub_r8_fwd(r0p, row_step, tw7, stride);
            else r2b32_sub_r8_inv(r0p, row_step, tw7, stride);
        }
    }

    static void r2b32_ds_bary_xor_accum(uint8_t* __restrict dst0,
                                        const uint8_t* const* __restrict srcs,
                                        uint32_t count, size_t len,
                                        bool first_batch, bool /*nt_store*/) noexcept {
        Ops::xor_accum_multi(dst0, srcs, count, len, first_batch);
    }

    static constexpr R2B32LocatorOps kR2B32DeferredShearOps = {
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        &r2b32_ds_bary_xor_accum,
        nullptr,
        nullptr,
        nullptr,
        &r2b32_ds_tower32_leaf_lin,
        &r2b32_ds_tower32_st0_inv_from_ptrs,
        &r2b32_ds_tower32_st0_fwd_to_ptrs,
        &r2b32_ds_tower32_r2_rows_lin,
        nullptr,
        &r2b32_ds_sub_r8_rows,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
    };
#endif

    static constexpr R2B32KernelTable kR2B32 = {
        Ops::kName,
        &r2b32_copy_mem,
        &r2b32_copy_mem,
        &Ops::xor_buf,
        &Ops::sfence,
        &r2b32_sub_r8_fwd,
        &r2b32_sub_r8_inv,
        &r2b32_sub_r8_fwd_oop,
        &r2b32_sub_r8_inv_xor_acc,
        &r2b32_sub_r4_fwd,
        &r2b32_sub_r4_inv,
        &r2b32_sub_r4_inv_xor_acc,
        &r2b32_tower16_r4_fwd,
        &r2b32_tower16_r4_inv,
        &r2b32_tower16_r4_inv_xor_acc,
        &r2b32_tower16_r4_f4_fwd,
        &r2b32_tower16_r4_f4_inv,
        &tower_r2_fwd_planar,
        &tower_r2_inv_planar,
        &r2b32_tower16_r2_fwd_lo_only,
        &r2b32_tower16_r2_inv_zero_hi,
        &r2b32_tower16_r2_fwd_oop,
        &r2b32_tower16_r2_inv_xor_acc,
        &r2b32_tower32_scale,
        &r2b32_tower32_scale_xor,
        &r2b32_tower32_xor_scale_inplace,
        &r2b32_tower32_r2_fwd,
        &r2b32_tower32_r2_inv,
        &r2b32_tower32_r2_fwd_lo_only,
        &r2b32_tower32_r2_inv_zero_hi,
        &r2b32_tower32_r2_fwd_oop,
        &r2b32_tower32_r2_inv_xor_acc,
        &r2b32_bary_accum_1,
        &r2b32_bary_accum_2,
        &r2b32_bary_accum_3,
        &r2b32_bary_accum_4,
        &r2b32_formal_deriv_cantor_range,
        nullptr,
        false,
        &r2b32_bary_accum_1_gf16sub,
        &r2b32_bary_accum_2_gf16sub,
        &r2b32_bary_accum_3_gf16sub,
        &r2b32_bary_accum_4_gf16sub,
        &r2b32_bary_accum_many,
#if !defined(CHEETAH_PK_IMPL_SCALAR)
        &kR2B32DeferredShearOps,
#else
        nullptr,
#endif
#if defined(CHEETAH_PK_IMPL_AVX512) || defined(CHEETAH_PK_IMPL_AVX2) || \
    (defined(CHEETAH_PK_IMPL_NEON) && (defined(__aarch64__) || defined(_M_ARM64)))
        &r2b32_bary_accum_toom7_precomp,
        &r2b32_bary_accum_sub16_precomp,
#else
        nullptr,
        nullptr,
#endif
        &gf8_r4_inv_from_ptrs_impl,
#if defined(CHEETAH_PK_IMPL_AVX512)
        &r2b32_bary_accum_sub16_precomp_dual,
#else
        nullptr,
#endif
    };

    static void pk_fold_dirty_siblings(uint8_t* const dsts[4],
                                       uint32_t num_dst,
                                       const uint8_t* const* shards,
                                       const uint32_t* dirty_slots,
                                       const uint16_t dirty_off[4],
                                       const uint16_t dirty_cnt[4],
                                       size_t sub,
                                       size_t slen) noexcept;

    static CHEETAH_NOINLINE void quotient_strip_gf8(uint8_t* const dsts[4],
                                                    uint32_t num_dst,
                                                    const uint8_t* const* shards,
                                                    const uint32_t* dirty_slots,
                                                    const uint16_t dirty_off[4],
                                                    const uint16_t dirty_cnt[4],
                                                    const uint32_t* clean_slots,
                                                    const uint32_t* batch_off,
                                                    const uint8_t* batch_cnt,
                                                    const uint8_t* q_byte_col4,
                                                    uint32_t num_batches,
                                                    size_t sub,
                                                    size_t slen) noexcept;

    static CHEETAH_NOINLINE void quotient_strip_tower_planar(uint8_t* const dsts[4],
                                                             uint32_t num_dst,
                                                             const uint8_t* const* shards,
                                                             const uint32_t* dirty_slots,
                                                             const uint16_t dirty_off[4],
                                                             const uint16_t dirty_cnt[4],
                                                             const uint32_t* clean_slots,
                                                             const uint32_t* batch_off,
                                                             const uint8_t* batch_cnt,
                                                             const TowerTwiddle* q_tw_col4,
                                                             uint32_t num_batches,
                                                             size_t sub,
                                                             size_t slen) noexcept;

    static constexpr PortableKernelTable kTable = {
        Ops::kName,
        &Ops::xor_buf,
        &Ops::scale_buf,
        &Ops::scale_xor_buf,
        &Ops::affine_inplace,
        &Ops::gf8_matmul_4out,
        &Ops::gf8_r2_fwd,
        &Ops::gf8_r2_inv,
        &gf8_r2_inv_zero_hi,
        &Ops::gf8_r4_fwd,
        &Ops::gf8_r4_inv,
        &Ops::gf8_r4_fwd_batch,
        &Ops::gf8_r4_inv_batch,
        &deinterleave_64B,
        &interleave_64B,
        &tower_scale_planar,
        &tower_scale_xor_planar,
        &tower_r2_fwd_planar,
        &tower_r2_inv_planar,
        &tower_r2_inv_zero_hi_planar,
        &tower_r4_fwd_planar_batch,
        &tower_r4_inv_planar_batch,
        &kR2B32,
        &gf16_matmul,
        &fwht_mod65535_u16,
        &fwht_mul_mod65535_u16,
        &gf8_r4_inv_from_ptrs_impl,
        &gf8_r4_fwd_to_ptrs_impl,
        &eval_locator_logs_gf8,
        &quotient_strip_gf8,
        &quotient_strip_tower_planar,
    };

    static const PortableKernelTable& portable_table() noexcept {
        return kTable;
    }

    static CHEETAH_NOINLINE void gf8_mac_rmw_4out(uint8_t* const dsts[4],
                                                  uint32_t num_dst,
                                                  const uint8_t* const* srcs,
                                                  uint32_t num_src,
                                                  const uint8_t* row_major_mat,
                                                  bool row0_is_ones,
                                                  size_t len) noexcept {
        if (num_dst == 0u || num_dst > 4u || num_src == 0u || len == 0u) return;
        if constexpr (pk_has_simd_gf8_mac_rmw<Ops>::value ||
                      requires {
                          Ops::gf8_mac_rmw_4out(dsts, num_dst, srcs, num_src, row_major_mat,
                                                row0_is_ones, len);
                      }) {
            Ops::gf8_mac_rmw_4out(dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
            return;
        }
        alignas(64) uint8_t tmp_out[4][256];
        uint8_t* tmp_ptrs[4] = {tmp_out[0], tmp_out[1], tmp_out[2], tmp_out[3]};
        const uint8_t* sub_srcs[8];
        for (uint32_t ub = 0u; ub < num_src; ub += 8u) {
            const uint32_t u_cnt = (num_src - ub >= 8u) ? 8u : (num_src - ub);
            uint8_t sub_mat[4 * 8];
            for (uint32_t r = 0u; r < num_dst; ++r) {
                std::memcpy(sub_mat + r * u_cnt, row_major_mat + r * num_src + ub, u_cnt);
            }
            for (size_t pos = 0u; pos < len; pos += size_t{256u}) {
                const size_t rem = len - pos;
                const size_t slen = (rem < size_t{256u}) ? rem : size_t{256u};
                for (uint32_t u = 0u; u < u_cnt; ++u) sub_srcs[u] = srcs[ub + u] + pos;
                Ops::gf8_matmul_4out(tmp_ptrs, num_dst, sub_srcs, u_cnt, sub_mat,
                                     row0_is_ones, false, 0u, slen);
                for (uint32_t r = 0u; r < num_dst; ++r) {
                    Ops::xor_buf(dsts[r] + pos, tmp_out[r], slen);
                }
            }
        }
    }

    // ========================================================================
    // Part 3: Shard-EC Kernel Table (Exact 5-ISA Bit-For-Bit Parity)
    // ========================================================================

    static uint32_t pk_tower32_mul(uint32_t a, uint32_t b, uint8_t alpha, uint16_t beta) noexcept {
        const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
        const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
        const uint16_t b0 = static_cast<uint16_t>(b & 0xFFFFu);
        const uint16_t b1 = static_cast<uint16_t>(b >> 16u);
        const uint16_t p0 = pk_tower_mul(a0, b0, alpha);
        const uint16_t p1 = pk_tower_mul(beta, pk_tower_mul(a1, b1, alpha), alpha);
        const uint16_t p2 = pk_tower_mul(static_cast<uint16_t>(a0 ^ a1),
                                         static_cast<uint16_t>(b0 ^ b1), alpha);
        return static_cast<uint32_t>(static_cast<uint16_t>(p0 ^ p1)) |
               (static_cast<uint32_t>(static_cast<uint16_t>(p0 ^ p2)) << 16u);
    }

    static Tower32Twiddle pk_make_twiddle32(uint32_t w, uint8_t alpha, uint16_t beta) noexcept {
        Tower32Twiddle tw{};
        const uint16_t w0 = static_cast<uint16_t>(w & 0xFFFFu);
        const uint16_t w1 = static_cast<uint16_t>(w >> 16u);
        tw.m0 = pk_make_twiddle(w0, alpha);
        tw.m1 = pk_make_twiddle(pk_tower_mul(beta, w1, alpha), alpha);
        tw.m2 = pk_make_twiddle(static_cast<uint16_t>(w0 ^ w1), alpha);
        if (w1 == 0u) {
            if (w0 == 0u) tw.kind = Twiddle32Kind::Zero;
            else if (w0 == 1u) tw.kind = Twiddle32Kind::One;
            else if ((w0 >> 8u) == 0u) tw.kind = Twiddle32Kind::GF256;
            else tw.kind = Twiddle32Kind::GF65536;
        } else if (w0 == 0u) {
            tw.kind = Twiddle32Kind::ImaginaryV;
        } else if (w0 == w1) {
            tw.kind = Twiddle32Kind::DiagonalV;
        } else {
            tw.kind = Twiddle32Kind::General32;
        }
        return tw;
    }

    static size_t sec_first_nonzero_lane_gf8(const uint8_t* buf, size_t len) noexcept {
        size_t i = 0u;
        for (; i + 8u <= len; i += 8u) {
            uint64_t w;
            std::memcpy(&w, buf + i, 8u);
            if (w != 0u) {
                for (size_t k = 0u; k < 8u; ++k) {
                    if (buf[i + k] != 0u) return i + k;
                }
            }
        }
        for (; i < len; ++i) {
            if (buf[i] != 0u) return i;
        }
        return ~size_t{0u};
    }

    static size_t sec_first_diff_lane_gf8(
        const uint8_t* a, const uint8_t* b, size_t len) noexcept {
        size_t i = 0u;
        for (; i + 8u <= len; i += 8u) {
            uint64_t va, vb;
            std::memcpy(&va, a + i, 8u);
            std::memcpy(&vb, b + i, 8u);
            if (va != vb) {
                for (size_t k = 0u; k < 8u; ++k) {
                    if (a[i + k] != b[i + k]) return i + k;
                }
            }
        }
        for (; i < len; ++i) {
            if (a[i] != b[i]) return i;
        }
        return ~size_t{0u};
    }

    static size_t sec_first_nonzero_lane_gf16(
        const uint8_t* buf, size_t len, bool planar_altmap) noexcept {
        if (planar_altmap) {
            for (size_t i = 0u; i + 64u <= len; i += 64u) {
                for (size_t j = 0u; j < 32u; j += 8u) {
                    uint64_t w0, w1;
                    std::memcpy(&w0, buf + i + j, 8u);
                    std::memcpy(&w1, buf + i + 32u + j, 8u);
                    if ((w0 | w1) != 0u) {
                        for (size_t k = 0u; k < 8u; ++k) {
                            if ((buf[i + j + k] | buf[i + 32u + j + k]) != 0u) {
                                return (i >> 1u) + j + k;
                            }
                        }
                    }
                }
            }
            return ~size_t{0u};
        }
        const size_t pos = sec_first_nonzero_lane_gf8(buf, len);
        return (pos == ~size_t{0u}) ? pos : (pos >> 1u);
    }

    static size_t sec_first_diff_lane_gf16(
        const uint8_t* a, const uint8_t* b, size_t len, bool planar_altmap) noexcept {
        if (planar_altmap) {
            for (size_t i = 0u; i + 64u <= len; i += 64u) {
                for (size_t j = 0u; j < 32u; j += 8u) {
                    uint64_t a0, b0, a1, b1;
                    std::memcpy(&a0, a + i + j, 8u);
                    std::memcpy(&b0, b + i + j, 8u);
                    std::memcpy(&a1, a + i + 32u + j, 8u);
                    std::memcpy(&b1, b + i + 32u + j, 8u);
                    if (((a0 ^ b0) | (a1 ^ b1)) != 0u) {
                        for (size_t k = 0u; k < 8u; ++k) {
                            if (((a[i + j + k] ^ b[i + j + k]) |
                                 (a[i + 32u + j + k] ^ b[i + 32u + j + k])) != 0u) {
                                return (i >> 1u) + j + k;
                            }
                        }
                    }
                }
            }
            return ~size_t{0u};
        }
        const size_t pos = sec_first_diff_lane_gf8(a, b, len);
        return (pos == ~size_t{0u}) ? pos : (pos >> 1u);
    }

    static size_t sec_first_nonzero_lane_gf32(const uint8_t* buf, size_t len) noexcept {
        size_t i = 0u;
        for (; i + 128u <= len; i += 128u) {
            for (size_t j = 0u; j < 32u; j += 8u) {
                uint64_t w0, w1, w2, w3;
                std::memcpy(&w0, buf + i + j, 8u);
                std::memcpy(&w1, buf + i + 32u + j, 8u);
                std::memcpy(&w2, buf + i + 64u + j, 8u);
                std::memcpy(&w3, buf + i + 96u + j, 8u);
                if ((w0 | w1 | w2 | w3) != 0u) {
                    for (size_t k = 0u; k < 8u; ++k) {
                        if ((buf[i + j + k] | buf[i + 32u + j + k] |
                             buf[i + 64u + j + k] | buf[i + 96u + j + k]) != 0u) {
                            return (i >> 2u) + j + k;
                        }
                    }
                }
            }
        }
        if (i + 64u <= len) {
            for (size_t k = 0u; k < 16u; ++k) {
                if ((buf[i + k] | buf[i + 16u + k] |
                     buf[i + 32u + k] | buf[i + 48u + k]) != 0u) {
                    return (i >> 2u) + k;
                }
            }
        }
        return ~size_t{0u};
    }

    static size_t sec_first_diff_lane_gf32(
        const uint8_t* a, const uint8_t* b, size_t len) noexcept {
        size_t i = 0u;
        for (; i + 128u <= len; i += 128u) {
            for (size_t j = 0u; j < 32u; j += 8u) {
                uint64_t a0, b0, a1, b1, a2, b2, a3, b3;
                std::memcpy(&a0, a + i + j, 8u);
                std::memcpy(&b0, b + i + j, 8u);
                std::memcpy(&a1, a + i + 32u + j, 8u);
                std::memcpy(&b1, b + i + 32u + j, 8u);
                std::memcpy(&a2, a + i + 64u + j, 8u);
                std::memcpy(&b2, b + i + 64u + j, 8u);
                std::memcpy(&a3, a + i + 96u + j, 8u);
                std::memcpy(&b3, b + i + 96u + j, 8u);
                if (((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3)) != 0u) {
                    for (size_t k = 0u; k < 8u; ++k) {
                        if (((a[i + j + k] ^ b[i + j + k]) |
                             (a[i + 32u + j + k] ^ b[i + 32u + j + k]) |
                             (a[i + 64u + j + k] ^ b[i + 64u + j + k]) |
                             (a[i + 96u + j + k] ^ b[i + 96u + j + k])) != 0u) {
                            return (i >> 2u) + j + k;
                        }
                    }
                }
            }
        }
        if (i + 64u <= len) {
            for (size_t k = 0u; k < 16u; ++k) {
                if (((a[i + k] ^ b[i + k]) |
                     (a[i + 16u + k] ^ b[i + 16u + k]) |
                     (a[i + 32u + k] ^ b[i + 32u + k]) |
                     (a[i + 48u + k] ^ b[i + 48u + k])) != 0u) {
                    return (i >> 2u) + k;
                }
            }
        }
        return ~size_t{0u};
    }

    static void sec_project_dot_gf8(const uint8_t* __restrict syn_row,
                                    const uint8_t* const* __restrict weight_cols,
                                    uint32_t num_cols,
                                    size_t len,
                                    uint8_t* __restrict acc_out) noexcept {
        if constexpr (Ops::kHasSimdProjectDot) {
            Ops::project_dot_gf8(syn_row, weight_cols, num_cols, len, acc_out);
            return;
        }
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            uint8_t r = 0u;
            for (size_t i = 0u; i < len; ++i) {
                r ^= pk_gf256_mul(syn_row[i], wc[i]);
            }
            acc_out[c] ^= r;
        }
    }

    static void sec_project_dot_gf16(const uint8_t* __restrict syn_row,
                                     const uint8_t* const* __restrict weight_cols,
                                     uint32_t num_cols,
                                     size_t len,
                                     uint8_t alpha,
                                     bool planar_altmap,
                                     uint16_t* __restrict acc_out) noexcept {
        if constexpr (Ops::kHasSimdProjectDot) {
            Ops::project_dot_gf16(syn_row, weight_cols, num_cols, len, alpha, planar_altmap, acc_out);
            return;
        }
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            uint8_t p0 = 0u, p1 = 0u, p2 = 0u;
            if (planar_altmap) {
                for (size_t i = 0u; i + 64u <= len; i += 64u) {
                    for (size_t k = 0u; k < 32u; ++k) {
                        const uint8_t a0 = syn_row[i + k];
                        const uint8_t a1 = syn_row[i + 32u + k];
                        const uint8_t b0 = wc[i + k];
                        const uint8_t b1 = wc[i + 32u + k];
                        p0 ^= pk_gf256_mul(a0, b0);
                        p1 ^= pk_gf256_mul(a1, b1);
                        p2 ^= pk_gf256_mul(static_cast<uint8_t>(a0 ^ a1),
                                           static_cast<uint8_t>(b0 ^ b1));
                    }
                }
            } else {
                for (size_t i = 0u; i + 2u <= len; i += 2u) {
                    const uint8_t a0 = syn_row[i];
                    const uint8_t a1 = syn_row[i + 1u];
                    const uint8_t b0 = wc[i];
                    const uint8_t b1 = wc[i + 1u];
                    p0 ^= pk_gf256_mul(a0, b0);
                    p1 ^= pk_gf256_mul(a1, b1);
                    p2 ^= pk_gf256_mul(static_cast<uint8_t>(a0 ^ a1),
                                       static_cast<uint8_t>(b0 ^ b1));
                }
            }
            acc_out[c] ^= static_cast<uint16_t>(
                static_cast<uint8_t>(p0 ^ pk_gf256_mul(alpha, p1)) |
                (static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ p2)) << 8u));
        }
    }

    static void sec_project_dot_gf32(const uint8_t* __restrict syn_row,
                                     const uint8_t* const* __restrict weight_cols,
                                     uint32_t num_cols,
                                     size_t len,
                                     uint8_t alpha,
                                     uint16_t beta,
                                     uint32_t* __restrict acc_out) noexcept {
        if constexpr (Ops::kHasSimdProjectDot) {
            Ops::project_dot_gf32(syn_row, weight_cols, num_cols, len, alpha, beta, acc_out);
            return;
        }
        const size_t full_len = len & ~size_t{127u};
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            uint32_t acc = 0u;
            for (size_t i = 0u; i < full_len; i += 128u) {
                for (size_t k = 0u; k < 32u; ++k) {
                    const uint32_t a = static_cast<uint32_t>(syn_row[i + k]) |
                                       (static_cast<uint32_t>(syn_row[i + 32u + k]) << 8u) |
                                       (static_cast<uint32_t>(syn_row[i + 64u + k]) << 16u) |
                                       (static_cast<uint32_t>(syn_row[i + 96u + k]) << 24u);
                    const uint32_t b = static_cast<uint32_t>(wc[i + k]) |
                                       (static_cast<uint32_t>(wc[i + 32u + k]) << 8u) |
                                       (static_cast<uint32_t>(wc[i + 64u + k]) << 16u) |
                                       (static_cast<uint32_t>(wc[i + 96u + k]) << 24u);
                    acc ^= pk_tower32_mul(a, b, alpha, beta);
                }
            }
            if (full_len + 64u <= len) {
                const uint8_t* sp = syn_row + full_len;
                const uint8_t* wp = wc + full_len;
                for (size_t k = 0u; k < 16u; ++k) {
                    const uint32_t a = static_cast<uint32_t>(sp[k]) |
                                       (static_cast<uint32_t>(sp[16u + k]) << 8u) |
                                       (static_cast<uint32_t>(sp[32u + k]) << 16u) |
                                       (static_cast<uint32_t>(sp[48u + k]) << 24u);
                    const uint32_t b = static_cast<uint32_t>(wp[k]) |
                                       (static_cast<uint32_t>(wp[16u + k]) << 8u) |
                                       (static_cast<uint32_t>(wp[32u + k]) << 16u) |
                                       (static_cast<uint32_t>(wp[48u + k]) << 24u);
                    acc ^= pk_tower32_mul(a, b, alpha, beta);
                }
            }
            acc_out[c] ^= acc;
        }
    }

    static void sec_scale_gf8(uint8_t* dst, const uint8_t* src,
                              size_t len, uint8_t c, bool xor_acc) noexcept {
        if (xor_acc) Ops::scale_xor_buf(dst, src, len, c);
        else Ops::scale_buf(dst, src, len, c);
    }

#if defined(__ARM_FEATURE_SVE2)
    // Keep the single-row fallback independent of the four-row loop.
    // Otherwise GCC carries an interleaved vector pair across its calls.
    CHEETAH_NOINLINE
#endif
    static void sec_scale_gf16(uint8_t* dst, const uint8_t* src, size_t len,
                               uint16_t c, uint8_t alpha,
                               bool planar_altmap, bool xor_acc) noexcept {
        if (c == 0u) {
            if (!xor_acc) std::memset(dst, 0, len);
            return;
        }
        if (c == 1u) {
            if (xor_acc) Ops::xor_buf(dst, src, len);
            else if (dst != src) std::memcpy(dst, src, len);
            return;
        }
        const TowerTwiddle tw = pk_make_twiddle(c, alpha);
        if (tw.kind == TwiddleKind::Subfield) {
            sec_scale_gf8(dst, src, len, tw.k0, xor_acc);
            return;
        }
        if (planar_altmap) {
            if (xor_acc) tower_scale_xor_planar(dst, src, tw, len);
            else tower_scale_planar(dst, src, tw, len);
            return;
        }
#if defined(CHEETAH_PK_IMPL_NEON)
        const NeonTbl t0 = neon_load_lut(tw.k0);
        const NeonTbl t1 = neon_load_lut(tw.k1);
        const NeonTbl t2 = neon_load_lut(tw.k2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
            for (size_t h = 0u; h < 64u; h += 32u) {
                const uint8x16x2_t q = vld2q_u8(src + i + h);
                const uint8x16_t lo_a = vandq_u8(q.val[0], mask_0f);
                const uint8x16_t hi_a = vshrq_n_u8(q.val[0], 4);
                const uint8x16_t p0 = neon_gf_mul_nibbles(lo_a, hi_a, t0);
                const uint8x16_t lo_b = vandq_u8(q.val[1], mask_0f);
                const uint8x16_t hi_b = vshrq_n_u8(q.val[1], 4);
                uint8x16x2_t out;
                out.val[0] = neon_gf_mul_xor_nibbles(p0, lo_b, hi_b, t1);
                out.val[1] = neon_gf_mul_xor_nibbles(p0, veorq_u8(lo_a, lo_b), veorq_u8(hi_a, hi_b), t2);
                if (xor_acc) {
                    const uint8x16x2_t prev = vld2q_u8(dst + i + h);
                    out.val[0] = veorq_u8(out.val[0], prev.val[0]);
                    out.val[1] = veorq_u8(out.val[1], prev.val[1]);
                }
                vst2q_u8(dst + i + h, out);
            }
        }
#else
        alignas(64) uint8_t tmp_pl[64];
        alignas(64) uint8_t tmp_il[64];
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
            deinterleave_64B(tmp_pl, src + i, 64u);
            tower_scale_planar(tmp_pl, tmp_pl, tw, 64u);
            if (xor_acc) {
                interleave_64B(tmp_il, tmp_pl, 64u);
                Ops::xor_buf(dst + i, tmp_il, 64u);
            } else {
                interleave_64B(dst + i, tmp_pl, 64u);
            }
        }
#endif
    }

    static void sec_scale_gf32(uint8_t* dst, const uint8_t* src, size_t len,
                               uint32_t c, uint8_t alpha, uint16_t beta,
                               bool xor_acc) noexcept {
        if (c == 0u) {
            if (!xor_acc) std::memset(dst, 0, len);
            return;
        }
        if (c == 1u) {
            if (xor_acc) Ops::xor_buf(dst, src, len);
            else if (dst != src) std::memcpy(dst, src, len);
            return;
        }
        const Tower32Twiddle tw = pk_make_twiddle32(c, alpha, beta);
        if (tw.kind == Twiddle32Kind::GF256) {
            sec_scale_gf8(dst, src, len, tw.m0.k0, xor_acc);
            return;
        }
        const size_t full_len = len & ~size_t{127u};
        if (full_len > 0u) {
            if (xor_acc) r2b32_tower32_scale_xor(dst, src, tw, full_len);
            else r2b32_tower32_scale(dst, src, tw, full_len);
        }
        if (full_len + 64u <= len) {
            const uint8_t* sp = src + full_len;
            uint8_t* dp = dst + full_len;
            for (size_t k = 0u; k < 16u; ++k) {
                const uint32_t a = static_cast<uint32_t>(sp[k]) |
                                   (static_cast<uint32_t>(sp[16u + k]) << 8u) |
                                   (static_cast<uint32_t>(sp[32u + k]) << 16u) |
                                   (static_cast<uint32_t>(sp[48u + k]) << 24u);
                const uint32_t r = pk_tower32_mul(a, c, alpha, beta);
                if (xor_acc) {
                    dp[k] ^= static_cast<uint8_t>(r & 0xFFu);
                    dp[16u + k] ^= static_cast<uint8_t>((r >> 8u) & 0xFFu);
                    dp[32u + k] ^= static_cast<uint8_t>((r >> 16u) & 0xFFu);
                    dp[48u + k] ^= static_cast<uint8_t>((r >> 24u) & 0xFFu);
                } else {
                    dp[k] = static_cast<uint8_t>(r & 0xFFu);
                    dp[16u + k] = static_cast<uint8_t>((r >> 8u) & 0xFFu);
                    dp[32u + k] = static_cast<uint8_t>((r >> 16u) & 0xFFu);
                    dp[48u + k] = static_cast<uint8_t>((r >> 24u) & 0xFFu);
                }
            }
        }
    }

    static void sec_scale_gf32_interleaved(uint8_t* dst, const uint8_t* src, size_t len,
                                           uint32_t c, uint8_t alpha, uint16_t beta,
                                           bool xor_acc) noexcept {
        if (c == 0u) {
            if (!xor_acc) std::memset(dst, 0, len);
            return;
        }
        if (c == 1u) {
            if (xor_acc) Ops::xor_buf(dst, src, len);
            else if (dst != src) std::memcpy(dst, src, len);
            return;
        }
        const Tower32Twiddle tw = pk_make_twiddle32(c, alpha, beta);
        if (tw.kind == Twiddle32Kind::GF256) {
            sec_scale_gf8(dst, src, len, tw.m0.k0, xor_acc);
            return;
        }
#if defined(CHEETAH_PK_IMPL_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        Ops::scale_interleaved32(dst, src, len, tw, xor_acc);
#else
        const size_t full_len = len & ~size_t{127u};
        alignas(64) uint8_t tmp_pl[128];
        for (size_t i = 0u; i < full_len; i += 128u) {
            const uint8_t* sp = src + i;
            for (size_t k = 0u; k < 32u; ++k) {
                tmp_pl[k] = sp[4u * k + 0u];
                tmp_pl[32u + k] = sp[4u * k + 1u];
                tmp_pl[64u + k] = sp[4u * k + 2u];
                tmp_pl[96u + k] = sp[4u * k + 3u];
            }
            r2b32_tower32_scale(tmp_pl, tmp_pl, tw, 128u);
            uint8_t* dp = dst + i;
            if (xor_acc) {
                for (size_t k = 0u; k < 32u; ++k) {
                    dp[4u * k + 0u] ^= tmp_pl[k];
                    dp[4u * k + 1u] ^= tmp_pl[32u + k];
                    dp[4u * k + 2u] ^= tmp_pl[64u + k];
                    dp[4u * k + 3u] ^= tmp_pl[96u + k];
                }
            } else {
                for (size_t k = 0u; k < 32u; ++k) {
                    dp[4u * k + 0u] = tmp_pl[k];
                    dp[4u * k + 1u] = tmp_pl[32u + k];
                    dp[4u * k + 2u] = tmp_pl[64u + k];
                    dp[4u * k + 3u] = tmp_pl[96u + k];
                }
            }
        }
        if (full_len + 64u <= len) {
            const uint8_t* sp = src + full_len;
            uint8_t* dp = dst + full_len;
            for (size_t k = 0u; k < 16u; ++k) {
                const uint32_t a = static_cast<uint32_t>(sp[4u * k + 0u]) |
                                   (static_cast<uint32_t>(sp[4u * k + 1u]) << 8u) |
                                   (static_cast<uint32_t>(sp[4u * k + 2u]) << 16u) |
                                   (static_cast<uint32_t>(sp[4u * k + 3u]) << 24u);
                const uint32_t r = pk_tower32_mul(a, c, alpha, beta);
                if (xor_acc) {
                    dp[4u * k + 0u] ^= static_cast<uint8_t>(r & 0xFFu);
                    dp[4u * k + 1u] ^= static_cast<uint8_t>((r >> 8u) & 0xFFu);
                    dp[4u * k + 2u] ^= static_cast<uint8_t>((r >> 16u) & 0xFFu);
                    dp[4u * k + 3u] ^= static_cast<uint8_t>((r >> 24u) & 0xFFu);
                } else {
                    dp[4u * k + 0u] = static_cast<uint8_t>(r & 0xFFu);
                    dp[4u * k + 1u] = static_cast<uint8_t>((r >> 8u) & 0xFFu);
                    dp[4u * k + 2u] = static_cast<uint8_t>((r >> 16u) & 0xFFu);
                    dp[4u * k + 3u] = static_cast<uint8_t>((r >> 24u) & 0xFFu);
                }
            }
        }
#endif
    }

#if defined(CHEETAH_PK_IMPL_AVX512)
    static CHEETAH_NOINLINE_NOVEC void pk_pw_gf8_tail_512(
        uint8_t* __restrict dst, const uint8_t* __restrict src, size_t i, size_t count) noexcept {
        for (; i < count; ++i) dst[i] = pk_gf256_mul(dst[i], src[i]);
    }

    static CHEETAH_NOINLINE_NOVEC void pk_pw_gf16_tail_512(
        uint16_t* __restrict dst, const uint16_t* __restrict src,
        size_t i, size_t count, uint8_t alpha) noexcept {
        for (; i < count; ++i) dst[i] = pk_tower_mul(dst[i], src[i], alpha);
    }

    static CHEETAH_NOINLINE_NOVEC void pk_pw_gf32_tail_512(
        uint32_t* __restrict dst, const uint32_t* __restrict src,
        size_t i, size_t count, uint8_t alpha, uint16_t beta) noexcept {
        for (; i < count; ++i) dst[i] = pk_tower32_mul(dst[i], src[i], alpha, beta);
    }

    static CHEETAH_FORCE_INLINE void pk_avx512_mul16_dyn(
        __m512i a0, __m512i a1, __m512i b0, __m512i b1,
        const Avx512LutPair& alpha_lut, __m512i mask_0f,
        __m512i& o0, __m512i& o1) noexcept {
        const __m512i p0 = avx512_gf8_mul_dyn(a0, b0);
        const __m512i ab1 = avx512_gf8_mul_dyn(a1, b1);
        const __m512i p1 = avx512_gf_mul_vec(ab1, alpha_lut.lo, alpha_lut.hi, mask_0f);
        const __m512i p2 = avx512_gf8_mul_dyn(_mm512_xor_si512(a0, a1), _mm512_xor_si512(b0, b1));
        o0 = _mm512_xor_si512(p0, p1);
        o1 = _mm512_xor_si512(p0, p2);
    }

    static CHEETAH_FORCE_INLINE void pk_avx512_mul16_const(
        __m512i lo, __m512i hi,
        const Avx512LutPair& l0, const Avx512LutPair& l1, const Avx512LutPair& l2,
        __m512i mask_0f, __m512i& o0, __m512i& o1) noexcept {
        const __m512i s = _mm512_xor_si512(lo, hi);
        const __m512i p0 = avx512_gf_mul_vec(lo, l0.lo, l0.hi, mask_0f);
        const __m512i p1 = avx512_gf_mul_vec(hi, l1.lo, l1.hi, mask_0f);
        const __m512i p2 = avx512_gf_mul_vec(s, l2.lo, l2.hi, mask_0f);
        o0 = _mm512_xor_si512(p0, p1);
        o1 = _mm512_xor_si512(p0, p2);
    }

    static CHEETAH_FORCE_INLINE void pk_avx512_transpose4x4(
        __m512i& v0, __m512i& v1, __m512i& v2, __m512i& v3, __m512i shuf) noexcept {
        const __m512i s0 = _mm512_shuffle_epi8(v0, shuf);
        const __m512i s1 = _mm512_shuffle_epi8(v1, shuf);
        const __m512i s2 = _mm512_shuffle_epi8(v2, shuf);
        const __m512i s3 = _mm512_shuffle_epi8(v3, shuf);
        const __m512i t0 = _mm512_unpacklo_epi32(s0, s1);
        const __m512i t1 = _mm512_unpackhi_epi32(s0, s1);
        const __m512i t2 = _mm512_unpacklo_epi32(s2, s3);
        const __m512i t3 = _mm512_unpackhi_epi32(s2, s3);
        v0 = _mm512_unpacklo_epi64(t0, t2);
        v1 = _mm512_unpackhi_epi64(t0, t2);
        v2 = _mm512_unpacklo_epi64(t1, t3);
        v3 = _mm512_unpackhi_epi64(t1, t3);
    }

    static CHEETAH_FORCE_INLINE void pk_avx512_untranspose4x4(
        __m512i r0, __m512i r1, __m512i r2, __m512i r3, __m512i shuf,
        __m512i& o0, __m512i& o1, __m512i& o2, __m512i& o3) noexcept {
        const __m512i q0 = _mm512_unpacklo_epi32(r0, r1);
        const __m512i q1 = _mm512_unpackhi_epi32(r0, r1);
        const __m512i q2 = _mm512_unpacklo_epi32(r2, r3);
        const __m512i q3 = _mm512_unpackhi_epi32(r2, r3);
        o0 = _mm512_shuffle_epi8(_mm512_unpacklo_epi64(q0, q2), shuf);
        o1 = _mm512_shuffle_epi8(_mm512_unpackhi_epi64(q0, q2), shuf);
        o2 = _mm512_shuffle_epi8(_mm512_unpacklo_epi64(q1, q3), shuf);
        o3 = _mm512_shuffle_epi8(_mm512_unpackhi_epi64(q1, q3), shuf);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf8(uint8_t* __restrict dst,
                                                       const uint8_t* __restrict src,
                                                       size_t count) noexcept {
        size_t i = 0u;
        for (; count - i >= 64u; i += 64u) {
            const __m512i a = _mm512_loadu_si512(dst + i);
            const __m512i b = _mm512_loadu_si512(src + i);
            _mm512_storeu_si512(dst + i, avx512_gf8_mul_dyn(a, b));
        }
        if (i < count) pk_pw_gf8_tail_512(dst, src, i, count);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf16(uint16_t* __restrict dst,
                                                        const uint16_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha) noexcept {
        const __m512i shuf_de = _mm512_load_si512(kAvx512DeinterleaveShuf);
        const __m512i perm_de = _mm512_load_si512(kAvx512DeinterleavePermQ);
        const __m512i perm_re = _mm512_load_si512(kAvx512InterleavePermQ);
        const __m512i shuf_re = _mm512_load_si512(kAvx512InterleaveShuf);
        const Avx512LutPair alpha_lut = avx512_load_lut(kNibblePairTbl.entry, alpha);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t i = 0u;
        for (; count - i >= 64u; i += 64u) {
            const __m512i da0 = avx512_deinterleave_pkt(_mm512_loadu_si512(dst + i), shuf_de, perm_de);
            const __m512i da1 = avx512_deinterleave_pkt(_mm512_loadu_si512(dst + i + 32u), shuf_de, perm_de);
            const __m512i a0 = _mm512_shuffle_i64x2(da0, da1, 0x44);
            const __m512i a1 = _mm512_shuffle_i64x2(da0, da1, 0xEE);
            const __m512i db0 = avx512_deinterleave_pkt(_mm512_loadu_si512(src + i), shuf_de, perm_de);
            const __m512i db1 = avx512_deinterleave_pkt(_mm512_loadu_si512(src + i + 32u), shuf_de, perm_de);
            const __m512i b0 = _mm512_shuffle_i64x2(db0, db1, 0x44);
            const __m512i b1 = _mm512_shuffle_i64x2(db0, db1, 0xEE);
            __m512i r0, r1;
            pk_avx512_mul16_dyn(a0, a1, b0, b1, alpha_lut, mask_0f, r0, r1);
            const __m512i o0 = _mm512_shuffle_i64x2(r0, r1, 0x44);
            const __m512i o1 = _mm512_shuffle_i64x2(r0, r1, 0xEE);
            _mm512_storeu_si512(dst + i, avx512_interleave_pkt(o0, perm_re, shuf_re));
            _mm512_storeu_si512(dst + i + 32u, avx512_interleave_pkt(o1, perm_re, shuf_re));
        }
        if (i < count) pk_pw_gf16_tail_512(dst, src, i, count, alpha);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf32(uint32_t* __restrict dst,
                                                        const uint32_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha,
                                                        uint16_t beta) noexcept {
        alignas(64) static constexpr int8_t kShuf4x4_512[64] = {
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
        const uint8_t bk0 = static_cast<uint8_t>(beta & 0xFFu);
        const uint8_t b1_byte = static_cast<uint8_t>(beta >> 8u);
        const uint8_t bk1 = pk_gf256_mul(alpha, b1_byte);
        const uint8_t bk2 = static_cast<uint8_t>(bk0 ^ b1_byte);
        const Avx512LutPair alpha_lut = avx512_load_lut(kNibblePairTbl.entry, alpha);
        const Avx512LutPair bl0 = avx512_load_lut(kNibblePairTbl.entry, bk0);
        const Avx512LutPair bl1 = avx512_load_lut(kNibblePairTbl.entry, bk1);
        const Avx512LutPair bl2 = avx512_load_lut(kNibblePairTbl.entry, bk2);
        const __m512i shuf = _mm512_load_si512(kShuf4x4_512);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);

        size_t i = 0u;
        for (; count - i >= 64u; i += 64u) {
            __m512i a0 = _mm512_loadu_si512(dst + i);
            __m512i a1 = _mm512_loadu_si512(dst + i + 16u);
            __m512i a2 = _mm512_loadu_si512(dst + i + 32u);
            __m512i a3 = _mm512_loadu_si512(dst + i + 48u);
            pk_avx512_transpose4x4(a0, a1, a2, a3, shuf);

            __m512i b0 = _mm512_loadu_si512(src + i);
            __m512i b1 = _mm512_loadu_si512(src + i + 16u);
            __m512i b2 = _mm512_loadu_si512(src + i + 32u);
            __m512i b3 = _mm512_loadu_si512(src + i + 48u);
            pk_avx512_transpose4x4(b0, b1, b2, b3, shuf);

            __m512i p0_lo, p0_hi, t_lo, t_hi, p1_lo, p1_hi, p2_lo, p2_hi;
            pk_avx512_mul16_dyn(a0, a1, b0, b1, alpha_lut, mask_0f, p0_lo, p0_hi);
            pk_avx512_mul16_dyn(a2, a3, b2, b3, alpha_lut, mask_0f, t_lo, t_hi);
            pk_avx512_mul16_const(t_lo, t_hi, bl0, bl1, bl2, mask_0f, p1_lo, p1_hi);
            pk_avx512_mul16_dyn(_mm512_xor_si512(a0, a2), _mm512_xor_si512(a1, a3),
                                _mm512_xor_si512(b0, b2), _mm512_xor_si512(b1, b3),
                                alpha_lut, mask_0f, p2_lo, p2_hi);
            const __m512i r0 = _mm512_xor_si512(p0_lo, p1_lo);
            const __m512i r1 = _mm512_xor_si512(p0_hi, p1_hi);
            const __m512i r2 = _mm512_xor_si512(p0_lo, p2_lo);
            const __m512i r3 = _mm512_xor_si512(p0_hi, p2_hi);
            __m512i o0, o1, o2, o3;
            pk_avx512_untranspose4x4(r0, r1, r2, r3, shuf, o0, o1, o2, o3);
            _mm512_storeu_si512(dst + i, o0);
            _mm512_storeu_si512(dst + i + 16u, o1);
            _mm512_storeu_si512(dst + i + 32u, o2);
            _mm512_storeu_si512(dst + i + 48u, o3);
        }
        if (i < count) pk_pw_gf32_tail_512(dst, src, i, count, alpha, beta);
    }
#elif defined(CHEETAH_PK_IMPL_AVX2)
    template <typename T>
    static CHEETAH_FORCE_INLINE const T* pk_pin_ptr(const T* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+r"(p));
#endif
        return p;
    }

    static CHEETAH_FORCE_INLINE __m256i pk_avx2_gf8_mul_dyn(__m256i a, __m256i b) noexcept {
        static constexpr uint8_t kPoly1D = 0x1Du;
        const __m256i zero = _mm256_setzero_si256();
        const __m256i poly = _mm256_set1_epi8(static_cast<char>(*pk_pin_ptr(&kPoly1D)));
        __m256i p = _mm256_and_si256(_mm256_cmpgt_epi8(zero, b), a);
        for (int bit = 6; bit >= 0; --bit) {
            b = _mm256_add_epi8(b, b);
            const __m256i hi_p = _mm256_cmpgt_epi8(zero, p);
            p = _mm256_xor_si256(_mm256_add_epi8(p, p), _mm256_and_si256(hi_p, poly));
            p = _mm256_xor_si256(p, _mm256_and_si256(_mm256_cmpgt_epi8(zero, b), a));
        }
        return p;
    }

    static CHEETAH_FORCE_INLINE void pk_avx2_mul16_dyn(
        __m256i a0, __m256i a1, __m256i b0, __m256i b1,
        const uint8_t* alpha_lo, const uint8_t* alpha_hi,
        __m256i& o0, __m256i& o1) noexcept {
        static constexpr uint8_t kMask0F = 0x0Fu;
        const __m256i p0 = pk_avx2_gf8_mul_dyn(a0, b0);
        const __m256i sa = _mm256_xor_si256(a0, a1);
        const __m256i sb = _mm256_xor_si256(b0, b1);
        const __m256i ab1 = pk_avx2_gf8_mul_dyn(a1, b1);
        const __m256i p1 = avx2_gf_mul_vec(
            ab1, avx2_broadcast_16B(pk_pin_ptr(alpha_lo)),
            avx2_broadcast_16B(pk_pin_ptr(alpha_hi)),
            _mm256_set1_epi8(static_cast<char>(*pk_pin_ptr(&kMask0F))));
        o0 = _mm256_xor_si256(p0, p1);
        o1 = _mm256_xor_si256(p0, pk_avx2_gf8_mul_dyn(sa, sb));
    }

    static CHEETAH_FORCE_INLINE void pk_avx2_mul16_const(
        __m256i lo, __m256i hi,
        const uint8_t* lo0, const uint8_t* hi0,
        const uint8_t* lo1, const uint8_t* hi1,
        const uint8_t* lo2, const uint8_t* hi2,
        __m256i& o0, __m256i& o1) noexcept {
        static constexpr uint8_t kMask0F = 0x0Fu;
        const __m256i m0f = _mm256_set1_epi8(static_cast<char>(*pk_pin_ptr(&kMask0F)));
        const __m256i s = _mm256_xor_si256(lo, hi);
        const __m256i p0 = avx2_gf_mul_vec(
            lo, avx2_broadcast_16B(pk_pin_ptr(lo0)), avx2_broadcast_16B(pk_pin_ptr(hi0)), m0f);
        const __m256i p1 = avx2_gf_mul_vec(
            hi, avx2_broadcast_16B(pk_pin_ptr(lo1)), avx2_broadcast_16B(pk_pin_ptr(hi1)), m0f);
        const __m256i p2 = avx2_gf_mul_vec(
            s, avx2_broadcast_16B(pk_pin_ptr(lo2)), avx2_broadcast_16B(pk_pin_ptr(hi2)), m0f);
        o0 = _mm256_xor_si256(p0, p1);
        o1 = _mm256_xor_si256(p0, p2);
    }

    static CHEETAH_FORCE_INLINE void pk_avx2_transpose4x4(
        __m256i& v0, __m256i& v1, __m256i& v2, __m256i& v3) noexcept {
        alignas(32) static constexpr int8_t kShuf4x4[32] = {
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
        const __m256i shuf = _mm256_load_si256(
            reinterpret_cast<const __m256i*>(pk_pin_ptr(kShuf4x4)));
        const __m256i s0 = _mm256_shuffle_epi8(v0, shuf);
        const __m256i s1 = _mm256_shuffle_epi8(v1, shuf);
        const __m256i s2 = _mm256_shuffle_epi8(v2, shuf);
        const __m256i s3 = _mm256_shuffle_epi8(v3, shuf);
        const __m256i t0 = _mm256_unpacklo_epi32(s0, s1);
        const __m256i t1 = _mm256_unpackhi_epi32(s0, s1);
        const __m256i t2 = _mm256_unpacklo_epi32(s2, s3);
        const __m256i t3 = _mm256_unpackhi_epi32(s2, s3);
        v0 = _mm256_unpacklo_epi64(t0, t2);
        v1 = _mm256_unpackhi_epi64(t0, t2);
        v2 = _mm256_unpacklo_epi64(t1, t3);
        v3 = _mm256_unpackhi_epi64(t1, t3);
    }

    static CHEETAH_FORCE_INLINE void pk_avx2_untranspose4x4(
        __m256i r0, __m256i r1, __m256i r2, __m256i r3,
        __m256i& o0, __m256i& o1, __m256i& o2, __m256i& o3) noexcept {
        alignas(32) static constexpr int8_t kShuf4x4[32] = {
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
        const __m256i shuf = _mm256_load_si256(
            reinterpret_cast<const __m256i*>(pk_pin_ptr(kShuf4x4)));
        const __m256i q0 = _mm256_unpacklo_epi32(r0, r1);
        const __m256i q1 = _mm256_unpackhi_epi32(r0, r1);
        const __m256i q2 = _mm256_unpacklo_epi32(r2, r3);
        const __m256i q3 = _mm256_unpackhi_epi32(r2, r3);
        o0 = _mm256_shuffle_epi8(_mm256_unpacklo_epi64(q0, q2), shuf);
        o1 = _mm256_shuffle_epi8(_mm256_unpackhi_epi64(q0, q2), shuf);
        o2 = _mm256_shuffle_epi8(_mm256_unpacklo_epi64(q1, q3), shuf);
        o3 = _mm256_shuffle_epi8(_mm256_unpackhi_epi64(q1, q3), shuf);
    }

    static CHEETAH_NOINLINE_NOVEC void pk_pw_gf8_tail(
        uint8_t* __restrict dst, const uint8_t* __restrict src, size_t i, size_t count) noexcept {
        for (; i < count; ++i) dst[i] = pk_gf256_mul(dst[i], src[i]);
    }

    static CHEETAH_NOINLINE_NOVEC void pk_pw_gf16_tail(
        uint16_t* __restrict dst, const uint16_t* __restrict src,
        size_t i, size_t count, uint8_t alpha) noexcept {
        for (; i < count; ++i) dst[i] = pk_tower_mul(dst[i], src[i], alpha);
    }

    static CHEETAH_NOINLINE_NOVEC void pk_pw_gf32_tail(
        uint32_t* __restrict dst, const uint32_t* __restrict src,
        size_t i, size_t count, uint8_t alpha, uint16_t beta) noexcept {
        for (; i < count; ++i) dst[i] = pk_tower32_mul(dst[i], src[i], alpha, beta);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf8(uint8_t* __restrict dst,
                                                       const uint8_t* __restrict src,
                                                       size_t count) noexcept {
        size_t i = 0u;
        for (; i + 32u <= count; i += 32u) {
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), pk_avx2_gf8_mul_dyn(a, b));
        }
        if (i < count) pk_pw_gf8_tail(dst, src, i, count);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf16(uint16_t* __restrict dst,
                                                        const uint16_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha) noexcept {
        alignas(32) static constexpr int8_t kShufDe[32] = {
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15};
        alignas(32) static constexpr int8_t kShufRe[32] = {
            0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
            0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15};
        const uint8_t* alo = kSplitNibbleTbl.lo[alpha];
        const uint8_t* ahi = kSplitNibbleTbl.hi[alpha];
        size_t i = 0u;
        for (; count - i >= 32u; i += 32u) {
            const __m256i shuf_de = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(pk_pin_ptr(kShufDe)));
            const __m256i ta0 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), shuf_de);
            const __m256i ta1 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 16u)), shuf_de);
            const __m256i a0 = _mm256_unpacklo_epi64(ta0, ta1);
            const __m256i a1 = _mm256_unpackhi_epi64(ta0, ta1);
            const __m256i tb0 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), shuf_de);
            const __m256i tb1 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 16u)), shuf_de);
            const __m256i b0 = _mm256_unpacklo_epi64(tb0, tb1);
            const __m256i b1 = _mm256_unpackhi_epi64(tb0, tb1);
            __m256i r0, r1;
            pk_avx2_mul16_dyn(a0, a1, b0, b1, alo, ahi, r0, r1);
            const __m256i shuf_re = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(pk_pin_ptr(kShufRe)));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i),
                _mm256_shuffle_epi8(_mm256_unpacklo_epi64(r0, r1), shuf_re));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i + 16u),
                _mm256_shuffle_epi8(_mm256_unpackhi_epi64(r0, r1), shuf_re));
        }
        if (i < count) pk_pw_gf16_tail(dst, src, i, count, alpha);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf32(uint32_t* __restrict dst,
                                                        const uint32_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha,
                                                        uint16_t beta) noexcept {
        const uint8_t bk0 = static_cast<uint8_t>(beta & 0xFFu);
        const uint8_t b1_byte = static_cast<uint8_t>(beta >> 8u);
        const uint8_t bk1 = pk_gf256_mul(alpha, b1_byte);
        const uint8_t bk2 = static_cast<uint8_t>(bk0 ^ b1_byte);
        const uint8_t* alo = kSplitNibbleTbl.lo[alpha];
        const uint8_t* ahi = kSplitNibbleTbl.hi[alpha];
        const uint8_t* b0lo = kSplitNibbleTbl.lo[bk0];
        const uint8_t* b0hi = kSplitNibbleTbl.hi[bk0];
        const uint8_t* b1lo = kSplitNibbleTbl.lo[bk1];
        const uint8_t* b1hi = kSplitNibbleTbl.hi[bk1];
        const uint8_t* b2lo = kSplitNibbleTbl.lo[bk2];
        const uint8_t* b2hi = kSplitNibbleTbl.hi[bk2];

        // 64-element (256 B) L1d-resident staged passes: <= 9 YMMs per inner loop -> 0 spills!
        alignas(32) uint8_t a_pl[4][64];
        alignas(32) uint8_t b_pl[4][64];
        alignas(32) uint8_t p0_buf[2][64];

        size_t i = 0u;
        while (count - i >= 32u) {
            const size_t nvec = ((count - i) >= 64u) ? size_t{2u} : ((count - i) >> 5u);

            // Pass 1: In-lane 4x4 byte-plane transpose into L1d staging arrays
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (size_t k = 0u; k < nvec; ++k) {
                const size_t off = k * 32u;
                const size_t idx = i + off;
                __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + idx));
                __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + idx + 8u));
                __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + idx + 16u));
                __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + idx + 24u));
                pk_avx2_transpose4x4(a0, a1, a2, a3);
                _mm256_store_si256(reinterpret_cast<__m256i*>(a_pl[0] + off), a0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(a_pl[1] + off), a1);
                _mm256_store_si256(reinterpret_cast<__m256i*>(a_pl[2] + off), a2);
                _mm256_store_si256(reinterpret_cast<__m256i*>(a_pl[3] + off), a3);

                __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + idx));
                __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + idx + 8u));
                __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + idx + 16u));
                __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + idx + 24u));
                pk_avx2_transpose4x4(b0, b1, b2, b3);
                _mm256_store_si256(reinterpret_cast<__m256i*>(b_pl[0] + off), b0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(b_pl[1] + off), b1);
                _mm256_store_si256(reinterpret_cast<__m256i*>(b_pl[2] + off), b2);
                _mm256_store_si256(reinterpret_cast<__m256i*>(b_pl[3] + off), b3);
            }

            // Pass 2: p0 = (a0, a1) * (b0, b1)
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (size_t k = 0u; k < nvec; ++k) {
                const size_t off = k * 32u;
                __m256i p0_lo, p0_hi;
                pk_avx2_mul16_dyn(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[0] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[1] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(b_pl[0] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(b_pl[1] + off)),
                    alo, ahi, p0_lo, p0_hi);
                _mm256_store_si256(reinterpret_cast<__m256i*>(p0_buf[0] + off), p0_lo);
                _mm256_store_si256(reinterpret_cast<__m256i*>(p0_buf[1] + off), p0_hi);
            }

            // Pass 3: p2 = (a0^a2, a1^a3) * (b0^b2, b1^b3), store r2 = p0_lo^p2_lo, r3 = p0_hi^p2_hi into a_pl[0..1]
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (size_t k = 0u; k < nvec; ++k) {
                const size_t off = k * 32u;
                const __m256i sa0 = _mm256_xor_si256(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[0] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[2] + off)));
                const __m256i sa1 = _mm256_xor_si256(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[1] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[3] + off)));
                const __m256i sb0 = _mm256_xor_si256(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(b_pl[0] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(b_pl[2] + off)));
                const __m256i sb1 = _mm256_xor_si256(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(b_pl[1] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(b_pl[3] + off)));
                __m256i p2_lo, p2_hi;
                pk_avx2_mul16_dyn(sa0, sa1, sb0, sb1, alo, ahi, p2_lo, p2_hi);
                _mm256_store_si256(
                    reinterpret_cast<__m256i*>(a_pl[0] + off),
                    _mm256_xor_si256(
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(p0_buf[0] + off)),
                        p2_lo));
                _mm256_store_si256(
                    reinterpret_cast<__m256i*>(a_pl[1] + off),
                    _mm256_xor_si256(
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(p0_buf[1] + off)),
                        p2_hi));
            }

            // Pass 4: p1 = beta * ((a2, a3) * (b2, b3)), combine r0..r3, untranspose -> dst!
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (size_t k = 0u; k < nvec; ++k) {
                const size_t off = k * 32u;
                __m256i t_lo, t_hi, p1_lo, p1_hi;
                pk_avx2_mul16_dyn(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[2] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[3] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(b_pl[2] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(b_pl[3] + off)),
                    alo, ahi, t_lo, t_hi);
                pk_avx2_mul16_const(t_lo, t_hi, b0lo, b0hi, b1lo, b1hi, b2lo, b2hi, p1_lo, p1_hi);
                const __m256i r0 = _mm256_xor_si256(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(p0_buf[0] + off)), p1_lo);
                const __m256i r1 = _mm256_xor_si256(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(p0_buf[1] + off)), p1_hi);
                const __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[0] + off));
                const __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[1] + off));
                __m256i o0, o1, o2, o3;
                pk_avx2_untranspose4x4(r0, r1, r2, r3, o0, o1, o2, o3);
                const size_t idx = i + off;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + idx), o0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + idx + 8u), o1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + idx + 16u), o2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + idx + 24u), o3);
            }
            i += nvec * 32u;
        }
        if (i < count) pk_pw_gf32_tail(dst, src, i, count, alpha, beta);
    }
#elif defined(CHEETAH_PK_IMPL_SSSE3)
    static CHEETAH_FORCE_INLINE __m128i pk_ssse3_gf8_mul_dyn(__m128i a, __m128i b) noexcept {
        const __m128i zero = _mm_setzero_si128();
        const __m128i poly = _mm_set1_epi8(0x1D);
        __m128i p = _mm_and_si128(_mm_cmpgt_epi8(zero, b), a);
        for (int bit = 6; bit >= 0; --bit) {
            b = _mm_add_epi8(b, b);
            const __m128i hi_p = _mm_cmpgt_epi8(zero, p);
            p = _mm_xor_si128(_mm_add_epi8(p, p), _mm_and_si128(hi_p, poly));
            p = _mm_xor_si128(p, _mm_and_si128(_mm_cmpgt_epi8(zero, b), a));
        }
        return p;
    }

    static CHEETAH_FORCE_INLINE void pk_ssse3_mul16_dyn(
        __m128i a0, __m128i a1, __m128i b0, __m128i b1, uint8_t alpha,
        __m128i& o0, __m128i& o1) noexcept {
        const __m128i p0 = pk_ssse3_gf8_mul_dyn(a0, b0);
        const __m128i ab1 = pk_ssse3_gf8_mul_dyn(a1, b1);
        const __m128i p1 = ssse3_gf_mul_vec(
            ab1,
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[alpha])),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[alpha])),
            _mm_set1_epi8(0x0F));
        const __m128i p2 = pk_ssse3_gf8_mul_dyn(_mm_xor_si128(a0, a1), _mm_xor_si128(b0, b1));
        o0 = _mm_xor_si128(p0, p1);
        o1 = _mm_xor_si128(p0, p2);
    }

    static CHEETAH_FORCE_INLINE void pk_ssse3_mul16_const(
        __m128i lo, __m128i hi, uint8_t k0, uint8_t k1, uint8_t k2,
        __m128i& o0, __m128i& o1) noexcept {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i s = _mm_xor_si128(lo, hi);
        const __m128i p0 = ssse3_gf_mul_vec(
            lo,
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k0])),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k0])), m0f);
        const __m128i p1 = ssse3_gf_mul_vec(
            hi,
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k1])),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k1])), m0f);
        const __m128i p2 = ssse3_gf_mul_vec(
            s,
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k2])),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k2])), m0f);
        o0 = _mm_xor_si128(p0, p1);
        o1 = _mm_xor_si128(p0, p2);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf8(uint8_t* __restrict dst,
                                                       const uint8_t* __restrict src,
                                                       size_t count) noexcept {
        size_t i = 0u;
        for (; i + 16u <= count; i += 16u) {
            const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
            const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), pk_ssse3_gf8_mul_dyn(a, b));
        }
        for (; i < count; ++i) dst[i] = pk_gf256_mul(dst[i], src[i]);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf16(uint16_t* __restrict dst,
                                                        const uint16_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha) noexcept {
        const __m128i shuf_de = _mm_setr_epi8(
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
        const __m128i shuf_re = _mm_setr_epi8(
            0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
        size_t i = 0u;
        for (; count - i >= 16u; i += 16u) {
            const __m128i ta0 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)), shuf_de);
            const __m128i ta1 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 8u)), shuf_de);
            const __m128i a0 = _mm_unpacklo_epi64(ta0, ta1);
            const __m128i a1 = _mm_unpackhi_epi64(ta0, ta1);
            const __m128i tb0 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), shuf_de);
            const __m128i tb1 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 8u)), shuf_de);
            const __m128i b0 = _mm_unpacklo_epi64(tb0, tb1);
            const __m128i b1 = _mm_unpackhi_epi64(tb0, tb1);
            __m128i r0, r1;
            pk_ssse3_mul16_dyn(a0, a1, b0, b1, alpha, r0, r1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                             _mm_shuffle_epi8(_mm_unpacklo_epi64(r0, r1), shuf_re));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 8u),
                             _mm_shuffle_epi8(_mm_unpackhi_epi64(r0, r1), shuf_re));
        }
        for (; i < count; ++i) dst[i] = pk_tower_mul(dst[i], src[i], alpha);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf32(uint32_t* __restrict dst,
                                                        const uint32_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha,
                                                        uint16_t beta) noexcept {
        const uint8_t bk0 = static_cast<uint8_t>(beta & 0xFFu);
        const uint8_t b1_byte = static_cast<uint8_t>(beta >> 8u);
        const uint8_t bk1 = pk_gf256_mul(alpha, b1_byte);
        const uint8_t bk2 = static_cast<uint8_t>(bk0 ^ b1_byte);
        const __m128i shuf = _mm_setr_epi8(
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        size_t i = 0u;
        for (; count - i >= 16u; i += 16u) {
            const __m128i as0 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)), shuf);
            const __m128i as1 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 4u)), shuf);
            const __m128i as2 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 8u)), shuf);
            const __m128i as3 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 12u)), shuf);
            const __m128i at0 = _mm_unpacklo_epi32(as0, as1);
            const __m128i at1 = _mm_unpackhi_epi32(as0, as1);
            const __m128i at2 = _mm_unpacklo_epi32(as2, as3);
            const __m128i at3 = _mm_unpackhi_epi32(as2, as3);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_unpacklo_epi64(at0, at2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 4u), _mm_unpackhi_epi64(at0, at2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 8u), _mm_unpacklo_epi64(at1, at3));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 12u), _mm_unpackhi_epi64(at1, at3));

            const __m128i bs0 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), shuf);
            const __m128i bs1 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 4u)), shuf);
            const __m128i bs2 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 8u)), shuf);
            const __m128i bs3 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 12u)), shuf);
            const __m128i bt0 = _mm_unpacklo_epi32(bs0, bs1);
            const __m128i bt1 = _mm_unpackhi_epi32(bs0, bs1);
            const __m128i bt2 = _mm_unpacklo_epi32(bs2, bs3);
            const __m128i bt3 = _mm_unpackhi_epi32(bs2, bs3);
            const __m128i b0 = _mm_unpacklo_epi64(bt0, bt2);
            const __m128i b1 = _mm_unpackhi_epi64(bt0, bt2);
            const __m128i b2 = _mm_unpacklo_epi64(bt1, bt3);
            const __m128i b3 = _mm_unpackhi_epi64(bt1, bt3);

            __m128i p0_lo, p0_hi;
            pk_ssse3_mul16_dyn(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)),
                               _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 4u)),
                               b0, b1, alpha, p0_lo, p0_hi);
            const __m128i hi_a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 8u));
            const __m128i hi_a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 12u));
            __m128i t_lo, t_hi, p1_lo, p1_hi;
            pk_ssse3_mul16_dyn(hi_a0, hi_a1, b2, b3, alpha, t_lo, t_hi);
            pk_ssse3_mul16_const(t_lo, t_hi, bk0, bk1, bk2, p1_lo, p1_hi);
            const __m128i sa0 = _mm_xor_si128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)), hi_a0);
            const __m128i sa1 = _mm_xor_si128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 4u)), hi_a1);
            const __m128i sb0 = _mm_xor_si128(b0, b2);
            const __m128i sb1 = _mm_xor_si128(b1, b3);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(p0_lo, p1_lo));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 4u), _mm_xor_si128(p0_hi, p1_hi));

            __m128i p2_lo, p2_hi;
            pk_ssse3_mul16_dyn(sa0, sa1, sb0, sb1, alpha, p2_lo, p2_hi);
            const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
            const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 4u));
            const __m128i r2 = _mm_xor_si128(p0_lo, p2_lo);
            const __m128i r3 = _mm_xor_si128(p0_hi, p2_hi);
            const __m128i q0 = _mm_unpacklo_epi32(r0, r1);
            const __m128i q1 = _mm_unpackhi_epi32(r0, r1);
            const __m128i q2 = _mm_unpacklo_epi32(r2, r3);
            const __m128i q3 = _mm_unpackhi_epi32(r2, r3);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                             _mm_shuffle_epi8(_mm_unpacklo_epi64(q0, q2), shuf));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 4u),
                             _mm_shuffle_epi8(_mm_unpackhi_epi64(q0, q2), shuf));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 8u),
                             _mm_shuffle_epi8(_mm_unpacklo_epi64(q1, q3), shuf));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 12u),
                             _mm_shuffle_epi8(_mm_unpackhi_epi64(q1, q3), shuf));
        }
        for (; i < count; ++i) dst[i] = pk_tower32_mul(dst[i], src[i], alpha, beta);
    }
#elif defined(CHEETAH_PK_IMPL_WASM_SIMD128)
    static CHEETAH_FORCE_INLINE v128_t pk_wasm_simd128_gf8_mul_dyn(v128_t a, v128_t b) noexcept {
        const v128_t zero = wasm_i8x16_splat(0);
        const v128_t poly = wasm_i8x16_splat(0x1D);
        v128_t p = wasm_v128_and(wasm_i8x16_gt(zero, b), a);
        for (int bit = 6; bit >= 0; --bit) {
            b = wasm_i8x16_add(b, b);
            const v128_t hi_p = wasm_i8x16_gt(zero, p);
            p = wasm_v128_xor(wasm_i8x16_add(p, p), wasm_v128_and(hi_p, poly));
            p = wasm_v128_xor(p, wasm_v128_and(wasm_i8x16_gt(zero, b), a));
        }
        return p;
    }

    static CHEETAH_FORCE_INLINE void pk_wasm_simd128_mul16_dyn(
        v128_t a0, v128_t a1, v128_t b0, v128_t b1, uint8_t alpha,
        v128_t& o0, v128_t& o1) noexcept {
        const v128_t p0 = pk_wasm_simd128_gf8_mul_dyn(a0, b0);
        const v128_t ab1 = pk_wasm_simd128_gf8_mul_dyn(a1, b1);
        const v128_t p1 = wasm_simd128_gf_mul_vec(
            ab1,
            wasm_v128_load(static_cast<const void*>(kSplitNibbleTbl.lo[alpha])),
            wasm_v128_load(static_cast<const void*>(kSplitNibbleTbl.hi[alpha])),
            wasm_i8x16_splat(0x0F));
        const v128_t p2 = pk_wasm_simd128_gf8_mul_dyn(wasm_v128_xor(a0, a1), wasm_v128_xor(b0, b1));
        o0 = wasm_v128_xor(p0, p1);
        o1 = wasm_v128_xor(p0, p2);
    }

    static CHEETAH_FORCE_INLINE void pk_wasm_simd128_mul16_const(
        v128_t lo, v128_t hi, uint8_t k0, uint8_t k1, uint8_t k2,
        v128_t& o0, v128_t& o1) noexcept {
        const v128_t m0f = wasm_i8x16_splat(0x0F);
        const v128_t s = wasm_v128_xor(lo, hi);
        const v128_t p0 = wasm_simd128_gf_mul_vec(
            lo,
            wasm_v128_load(static_cast<const void*>(kSplitNibbleTbl.lo[k0])),
            wasm_v128_load(static_cast<const void*>(kSplitNibbleTbl.hi[k0])), m0f);
        const v128_t p1 = wasm_simd128_gf_mul_vec(
            hi,
            wasm_v128_load(static_cast<const void*>(kSplitNibbleTbl.lo[k1])),
            wasm_v128_load(static_cast<const void*>(kSplitNibbleTbl.hi[k1])), m0f);
        const v128_t p2 = wasm_simd128_gf_mul_vec(
            s,
            wasm_v128_load(static_cast<const void*>(kSplitNibbleTbl.lo[k2])),
            wasm_v128_load(static_cast<const void*>(kSplitNibbleTbl.hi[k2])), m0f);
        o0 = wasm_v128_xor(p0, p1);
        o1 = wasm_v128_xor(p0, p2);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf8(uint8_t* __restrict dst,
                                                       const uint8_t* __restrict src,
                                                       size_t count) noexcept {
        size_t i = 0u;
        for (; i + 16u <= count; i += 16u) {
            const v128_t a = wasm_v128_load(static_cast<const void*>(dst + i));
            const v128_t b = wasm_v128_load(static_cast<const void*>(src + i));
            wasm_v128_store(static_cast<void*>(dst + i), pk_wasm_simd128_gf8_mul_dyn(a, b));
        }
        for (; i < count; ++i) dst[i] = pk_gf256_mul(dst[i], src[i]);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf16(uint16_t* __restrict dst,
                                                        const uint16_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha) noexcept {
        const v128_t shuf_de = wasm_i8x16_make(
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
        const v128_t shuf_re = wasm_i8x16_make(
            0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
        size_t i = 0u;
        for (; count - i >= 16u; i += 16u) {
            const v128_t ta0 = wasm_i8x16_swizzle(
                wasm_v128_load(static_cast<const void*>(dst + i)), shuf_de);
            const v128_t ta1 = wasm_i8x16_swizzle(
                wasm_v128_load(static_cast<const void*>(dst + i + 8u)), shuf_de);
            const v128_t a0 = wasm_i64x2_shuffle(ta0, ta1, 0, 2);
            const v128_t a1 = wasm_i64x2_shuffle(ta0, ta1, 1, 3);
            const v128_t tb0 = wasm_i8x16_swizzle(
                wasm_v128_load(static_cast<const void*>(src + i)), shuf_de);
            const v128_t tb1 = wasm_i8x16_swizzle(
                wasm_v128_load(static_cast<const void*>(src + i + 8u)), shuf_de);
            const v128_t b0 = wasm_i64x2_shuffle(tb0, tb1, 0, 2);
            const v128_t b1 = wasm_i64x2_shuffle(tb0, tb1, 1, 3);
            v128_t r0, r1;
            pk_wasm_simd128_mul16_dyn(a0, a1, b0, b1, alpha, r0, r1);
            wasm_v128_store(static_cast<void*>(dst + i),
                             wasm_i8x16_swizzle(wasm_i64x2_shuffle(r0, r1, 0, 2), shuf_re));
            wasm_v128_store(static_cast<void*>(dst + i + 8u),
                             wasm_i8x16_swizzle(wasm_i64x2_shuffle(r0, r1, 1, 3), shuf_re));
        }
        for (; i < count; ++i) dst[i] = pk_tower_mul(dst[i], src[i], alpha);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf32(uint32_t* __restrict dst,
                                                        const uint32_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha,
                                                        uint16_t beta) noexcept {
        const uint8_t bk0 = static_cast<uint8_t>(beta & 0xFFu);
        const uint8_t b1_byte = static_cast<uint8_t>(beta >> 8u);
        const uint8_t bk1 = pk_gf256_mul(alpha, b1_byte);
        const uint8_t bk2 = static_cast<uint8_t>(bk0 ^ b1_byte);
        const v128_t shuf = wasm_i8x16_make(
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        size_t i = 0u;
        for (; count - i >= 16u; i += 16u) {
            const v128_t as0 = wasm_i8x16_swizzle(
                wasm_v128_load(static_cast<const void*>(dst + i)), shuf);
            const v128_t as1 = wasm_i8x16_swizzle(
                wasm_v128_load(static_cast<const void*>(dst + i + 4u)), shuf);
            const v128_t as2 = wasm_i8x16_swizzle(
                wasm_v128_load(static_cast<const void*>(dst + i + 8u)), shuf);
            const v128_t as3 = wasm_i8x16_swizzle(
                wasm_v128_load(static_cast<const void*>(dst + i + 12u)), shuf);
            const v128_t at0 = wasm_i32x4_shuffle(as0, as1, 0, 4, 1, 5);
            const v128_t at1 = wasm_i32x4_shuffle(as0, as1, 2, 6, 3, 7);
            const v128_t at2 = wasm_i32x4_shuffle(as2, as3, 0, 4, 1, 5);
            const v128_t at3 = wasm_i32x4_shuffle(as2, as3, 2, 6, 3, 7);
            wasm_v128_store(static_cast<void*>(dst + i), wasm_i64x2_shuffle(at0, at2, 0, 2));
            wasm_v128_store(static_cast<void*>(dst + i + 4u), wasm_i64x2_shuffle(at0, at2, 1, 3));
            wasm_v128_store(static_cast<void*>(dst + i + 8u), wasm_i64x2_shuffle(at1, at3, 0, 2));
            wasm_v128_store(static_cast<void*>(dst + i + 12u), wasm_i64x2_shuffle(at1, at3, 1, 3));

            const v128_t bs0 = wasm_i8x16_swizzle(
                wasm_v128_load(static_cast<const void*>(src + i)), shuf);
            const v128_t bs1 = wasm_i8x16_swizzle(
                wasm_v128_load(static_cast<const void*>(src + i + 4u)), shuf);
            const v128_t bs2 = wasm_i8x16_swizzle(
                wasm_v128_load(static_cast<const void*>(src + i + 8u)), shuf);
            const v128_t bs3 = wasm_i8x16_swizzle(
                wasm_v128_load(static_cast<const void*>(src + i + 12u)), shuf);
            const v128_t bt0 = wasm_i32x4_shuffle(bs0, bs1, 0, 4, 1, 5);
            const v128_t bt1 = wasm_i32x4_shuffle(bs0, bs1, 2, 6, 3, 7);
            const v128_t bt2 = wasm_i32x4_shuffle(bs2, bs3, 0, 4, 1, 5);
            const v128_t bt3 = wasm_i32x4_shuffle(bs2, bs3, 2, 6, 3, 7);
            const v128_t b0 = wasm_i64x2_shuffle(bt0, bt2, 0, 2);
            const v128_t b1 = wasm_i64x2_shuffle(bt0, bt2, 1, 3);
            const v128_t b2 = wasm_i64x2_shuffle(bt1, bt3, 0, 2);
            const v128_t b3 = wasm_i64x2_shuffle(bt1, bt3, 1, 3);

            v128_t p0_lo, p0_hi;
            pk_wasm_simd128_mul16_dyn(wasm_v128_load(static_cast<const void*>(dst + i)),
                               wasm_v128_load(static_cast<const void*>(dst + i + 4u)),
                               b0, b1, alpha, p0_lo, p0_hi);
            const v128_t hi_a0 = wasm_v128_load(static_cast<const void*>(dst + i + 8u));
            const v128_t hi_a1 = wasm_v128_load(static_cast<const void*>(dst + i + 12u));
            v128_t t_lo, t_hi, p1_lo, p1_hi;
            pk_wasm_simd128_mul16_dyn(hi_a0, hi_a1, b2, b3, alpha, t_lo, t_hi);
            pk_wasm_simd128_mul16_const(t_lo, t_hi, bk0, bk1, bk2, p1_lo, p1_hi);
            const v128_t sa0 = wasm_v128_xor(
                wasm_v128_load(static_cast<const void*>(dst + i)), hi_a0);
            const v128_t sa1 = wasm_v128_xor(
                wasm_v128_load(static_cast<const void*>(dst + i + 4u)), hi_a1);
            const v128_t sb0 = wasm_v128_xor(b0, b2);
            const v128_t sb1 = wasm_v128_xor(b1, b3);
            wasm_v128_store(static_cast<void*>(dst + i), wasm_v128_xor(p0_lo, p1_lo));
            wasm_v128_store(static_cast<void*>(dst + i + 4u), wasm_v128_xor(p0_hi, p1_hi));

            v128_t p2_lo, p2_hi;
            pk_wasm_simd128_mul16_dyn(sa0, sa1, sb0, sb1, alpha, p2_lo, p2_hi);
            const v128_t r0 = wasm_v128_load(static_cast<const void*>(dst + i));
            const v128_t r1 = wasm_v128_load(static_cast<const void*>(dst + i + 4u));
            const v128_t r2 = wasm_v128_xor(p0_lo, p2_lo);
            const v128_t r3 = wasm_v128_xor(p0_hi, p2_hi);
            const v128_t q0 = wasm_i32x4_shuffle(r0, r1, 0, 4, 1, 5);
            const v128_t q1 = wasm_i32x4_shuffle(r0, r1, 2, 6, 3, 7);
            const v128_t q2 = wasm_i32x4_shuffle(r2, r3, 0, 4, 1, 5);
            const v128_t q3 = wasm_i32x4_shuffle(r2, r3, 2, 6, 3, 7);
            wasm_v128_store(static_cast<void*>(dst + i),
                             wasm_i8x16_swizzle(wasm_i64x2_shuffle(q0, q2, 0, 2), shuf));
            wasm_v128_store(static_cast<void*>(dst + i + 4u),
                             wasm_i8x16_swizzle(wasm_i64x2_shuffle(q0, q2, 1, 3), shuf));
            wasm_v128_store(static_cast<void*>(dst + i + 8u),
                             wasm_i8x16_swizzle(wasm_i64x2_shuffle(q1, q3, 0, 2), shuf));
            wasm_v128_store(static_cast<void*>(dst + i + 12u),
                             wasm_i8x16_swizzle(wasm_i64x2_shuffle(q1, q3, 1, 3), shuf));
        }
        for (; i < count; ++i) dst[i] = pk_tower32_mul(dst[i], src[i], alpha, beta);
    }
#elif defined(CHEETAH_PK_IMPL_NEON)
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__AARCH64EB__)
    static CHEETAH_NOINLINE void sec_pointwise_mul_gf8(uint8_t* __restrict dst,
                                                       const uint8_t* __restrict src,
                                                       size_t count) noexcept {
        Ops::pointwise_mul_gf8(dst, dst, src, count);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf16(uint16_t* __restrict dst,
                                                        const uint16_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha) noexcept {
        Ops::pointwise_mul_gf16(dst, dst, src, count, alpha);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf32(uint32_t* __restrict dst,
                                                        const uint32_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha,
                                                        uint16_t beta) noexcept {
        Ops::pointwise_mul_gf32(dst, dst, src, count, alpha, beta);
    }
#else
    static CHEETAH_FORCE_INLINE uint8x16_t pk_neon_gf8_mul_dyn(uint8x16_t a, uint8x16_t b) noexcept {
        const uint8x16_t poly = vdupq_n_u8(0x1Du);
        uint8x16_t p = vandq_u8(
            vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(b), 7)), a);
        for (int bit = 6; bit >= 0; --bit) {
            b = vaddq_u8(b, b);
            const uint8x16_t hi_p = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(p), 7));
            p = veorq_u8(vaddq_u8(p, p), vandq_u8(hi_p, poly));
            const uint8x16_t b_m = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(b), 7));
            p = veorq_u8(p, vandq_u8(b_m, a));
        }
        return p;
    }

    static CHEETAH_FORCE_INLINE void pk_neon_mul16_dyn(
        uint8x16_t a0, uint8x16_t a1, uint8x16_t b0, uint8x16_t b1,
        const NeonTbl& alpha_tbl, uint8x16_t mask_0f,
        uint8x16_t& o0, uint8x16_t& o1) noexcept {
        const uint8x16_t p0 = pk_neon_gf8_mul_dyn(a0, b0);
        const uint8x16_t p1 = neon_gf_mul_vec(pk_neon_gf8_mul_dyn(a1, b1), alpha_tbl, mask_0f);
        const uint8x16_t p2 = pk_neon_gf8_mul_dyn(veorq_u8(a0, a1), veorq_u8(b0, b1));
        o0 = veorq_u8(p0, p1);
        o1 = veorq_u8(p0, p2);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf8(uint8_t* __restrict dst,
                                                       const uint8_t* __restrict src,
                                                       size_t count) noexcept {
        size_t i = 0u;
        for (; i + 16u <= count; i += 16u) {
            const uint8x16_t a = vld1q_u8(dst + i);
            const uint8x16_t b = vld1q_u8(src + i);
            vst1q_u8(dst + i, pk_neon_gf8_mul_dyn(a, b));
        }
        for (; i < count; ++i) dst[i] = pk_gf256_mul(dst[i], src[i]);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf16(uint16_t* __restrict dst,
                                                        const uint16_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha) noexcept {
        size_t i = 0u;
#if !(defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)) && \
    !defined(__ARMEB__) && !defined(__AARCH64EB__)
        const NeonTbl alpha_tbl = neon_load_tbl(kSplitNibbleTbl.lo[alpha], kSplitNibbleTbl.hi[alpha]);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; i + 16u <= count; i += 16u) {
            auto* dp = reinterpret_cast<uint8_t*>(dst + i);
            const auto* sp = reinterpret_cast<const uint8_t*>(src + i);
            const uint8x16x2_t av = vld2q_u8(dp);
            const uint8x16x2_t bv = vld2q_u8(sp);
            uint8x16x2_t rv;
            pk_neon_mul16_dyn(av.val[0], av.val[1], bv.val[0], bv.val[1],
                              alpha_tbl, mask_0f, rv.val[0], rv.val[1]);
            vst2q_u8(dp, rv);
        }
#endif
        for (; i < count; ++i) dst[i] = pk_tower_mul(dst[i], src[i], alpha);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf32(uint32_t* __restrict dst,
                                                        const uint32_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha,
                                                        uint16_t beta) noexcept {
        size_t i = 0u;
#if !(defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)) && \
    !defined(__ARMEB__) && !defined(__AARCH64EB__)
        const NeonTbl alpha_tbl = neon_load_tbl(kSplitNibbleTbl.lo[alpha], kSplitNibbleTbl.hi[alpha]);
        const uint8_t bk0 = static_cast<uint8_t>(beta & 0xFFu);
        const uint8_t b1_byte = static_cast<uint8_t>(beta >> 8u);
        const uint8_t bk1 = pk_gf256_mul(alpha, b1_byte);
        const uint8_t bk2 = static_cast<uint8_t>(bk0 ^ b1_byte);
        const NeonTbl tk0 = neon_load_tbl(kSplitNibbleTbl.lo[bk0], kSplitNibbleTbl.hi[bk0]);
        const NeonTbl tk1 = neon_load_tbl(kSplitNibbleTbl.lo[bk1], kSplitNibbleTbl.hi[bk1]);
        const NeonTbl tk2 = neon_load_tbl(kSplitNibbleTbl.lo[bk2], kSplitNibbleTbl.hi[bk2]);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; i + 16u <= count; i += 16u) {
            auto* dp = reinterpret_cast<uint8_t*>(dst + i);
            const auto* sp = reinterpret_cast<const uint8_t*>(src + i);
            const uint8x16x4_t av = vld4q_u8(dp);
            const uint8x16x4_t bv = vld4q_u8(sp);
            uint8x16_t p0_lo, p0_hi, t_lo, t_hi, p2_lo, p2_hi;
            pk_neon_mul16_dyn(av.val[0], av.val[1], bv.val[0], bv.val[1],
                              alpha_tbl, mask_0f, p0_lo, p0_hi);
            pk_neon_mul16_dyn(av.val[2], av.val[3], bv.val[2], bv.val[3],
                              alpha_tbl, mask_0f, t_lo, t_hi);
            const uint8x16_t bp0 = neon_gf_mul_vec(t_lo, tk0, mask_0f);
            const uint8x16_t bp1 = neon_gf_mul_vec(t_hi, tk1, mask_0f);
            const uint8x16_t bp2 = neon_gf_mul_vec(veorq_u8(t_lo, t_hi), tk2, mask_0f);
            const uint8x16_t p1_lo = veorq_u8(bp0, bp1);
            const uint8x16_t p1_hi = veorq_u8(bp0, bp2);
            pk_neon_mul16_dyn(veorq_u8(av.val[0], av.val[2]), veorq_u8(av.val[1], av.val[3]),
                              veorq_u8(bv.val[0], bv.val[2]), veorq_u8(bv.val[1], bv.val[3]),
                              alpha_tbl, mask_0f, p2_lo, p2_hi);
            uint8x16x4_t rv;
            rv.val[0] = veorq_u8(p0_lo, p1_lo);
            rv.val[1] = veorq_u8(p0_hi, p1_hi);
            rv.val[2] = veorq_u8(p0_lo, p2_lo);
            rv.val[3] = veorq_u8(p0_hi, p2_hi);
            vst4q_u8(dp, rv);
        }
#endif
        for (; i < count; ++i) dst[i] = pk_tower32_mul(dst[i], src[i], alpha, beta);
    }
#endif
#else
    static void sec_pointwise_mul_gf8(uint8_t* __restrict dst,
                                      const uint8_t* __restrict src,
                                      size_t count) noexcept {
        for (size_t i = 0u; i < count; ++i) {
            dst[i] = pk_gf256_mul(dst[i], src[i]);
        }
    }

    static void sec_pointwise_mul_gf16(uint16_t* __restrict dst,
                                       const uint16_t* __restrict src,
                                       size_t count,
                                       uint8_t alpha) noexcept {
        for (size_t i = 0u; i < count; ++i) {
            dst[i] = pk_tower_mul(dst[i], src[i], alpha);
        }
    }

    static void sec_pointwise_mul_gf32(uint32_t* __restrict dst,
                                       const uint32_t* __restrict src,
                                       size_t count,
                                       uint8_t alpha,
                                       uint16_t beta) noexcept {
        for (size_t i = 0u; i < count; ++i) {
            dst[i] = pk_tower32_mul(dst[i], src[i], alpha, beta);
        }
    }
#endif

    static uint32_t sec_scale_xor_cmp_gf8(const uint8_t* src,
                                          const uint8_t* cmp,
                                          size_t len,
                                          uint8_t c) noexcept {
        return Ops::scale_xor_cmp_gf8(src, cmp, len, c);
    }

    static uint32_t sec_scale_xor_cmp_gf16(const uint8_t* src,
                                           const uint8_t* cmp,
                                           size_t len,
                                           uint16_t c,
                                           uint8_t alpha,
                                           bool planar_altmap) noexcept {
        if (len == 0u) return 0u;
        if (c == 0u) return Ops::or_reduce(cmp, len);
        if (c == 1u) return Ops::xor_cmp_or_reduce(src, cmp, len);
        const TowerTwiddle tw = pk_make_twiddle(c, alpha);
        if (tw.kind == TwiddleKind::Subfield) {
            return Ops::scale_xor_cmp_gf8(src, cmp, len, tw.k0);
        }
        if constexpr (requires {
            Ops::sec_scale_tw_xor_cmp_gf16(src, cmp, len, tw, planar_altmap);
        }) {
            return Ops::sec_scale_tw_xor_cmp_gf16(src, cmp, len, tw, planar_altmap);
        }
        if (planar_altmap) {
            alignas(64) uint8_t tmp[256];
            for (size_t i = 0u; i + 64u <= len; ) {
                const size_t chunk = pk_min_sz(size_t{256u}, len - i) & ~size_t{63u};
                tower_scale_planar(tmp, src + i, tw, chunk);
                if (Ops::xor_cmp_or_reduce(tmp, cmp + i, chunk) != 0u) return 1u;
                i += chunk;
            }
            return 0u;
        }
        alignas(64) uint8_t tmp_pl[256];
        alignas(64) uint8_t tmp_il[256];
        for (size_t i = 0u; i + 64u <= len; ) {
            const size_t chunk = pk_min_sz(size_t{256u}, len - i) & ~size_t{63u};
            deinterleave_64B(tmp_pl, src + i, chunk);
            tower_scale_planar(tmp_pl, tmp_pl, tw, chunk);
            interleave_64B(tmp_il, tmp_pl, chunk);
            if (Ops::xor_cmp_or_reduce(tmp_il, cmp + i, chunk) != 0u) return 1u;
            i += chunk;
        }
        return 0u;
    }

    static uint32_t sec_scale_xor_cmp_gf32(const uint8_t* src,
                                           const uint8_t* cmp,
                                           size_t len,
                                           uint32_t c,
                                           uint8_t alpha,
                                           uint16_t beta) noexcept {
        if (len == 0u) return 0u;
        if (c == 0u) return Ops::or_reduce(cmp, len);
        if (c == 1u) return Ops::xor_cmp_or_reduce(src, cmp, len);
        const Tower32Twiddle tw = pk_make_twiddle32(c, alpha, beta);
        if (tw.kind == Twiddle32Kind::GF256) {
            return Ops::scale_xor_cmp_gf8(src, cmp, len, tw.m0.k0);
        }
#if defined(CHEETAH_PK_IMPL_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        return Ops::scale_cmp32(src, cmp, len, tw);
#else
        const size_t full_len = len & ~size_t{127u};
        if (full_len > 0u) {
            alignas(64) uint8_t tmp[256];
            for (size_t i = 0u; i < full_len; ) {
                const size_t chunk = pk_min_sz(size_t{256u}, full_len - i);
                r2b32_tower32_scale(tmp, src + i, tw, chunk);
                if (Ops::xor_cmp_or_reduce(tmp, cmp + i, chunk) != 0u) return 1u;
                i += chunk;
            }
        }
        if (full_len + 64u <= len) {
            const uint8_t* sp = src + full_len;
            const uint8_t* cp = cmp + full_len;
            for (size_t k = 0u; k < 16u; ++k) {
                const uint32_t a = static_cast<uint32_t>(sp[k]) |
                                   (static_cast<uint32_t>(sp[16u + k]) << 8u) |
                                   (static_cast<uint32_t>(sp[32u + k]) << 16u) |
                                   (static_cast<uint32_t>(sp[48u + k]) << 24u);
                const uint32_t b = static_cast<uint32_t>(cp[k]) |
                                   (static_cast<uint32_t>(cp[16u + k]) << 8u) |
                                   (static_cast<uint32_t>(cp[32u + k]) << 16u) |
                                   (static_cast<uint32_t>(cp[48u + k]) << 24u);
                if ((pk_tower32_mul(a, c, alpha, beta) ^ b) != 0u) return 1u;
            }
        }
        return 0u;
#endif
    }

    // M-CH-5A: Populate all 9 portable ShardECKernelTable optional slots across all 5 ISAs!
    static void sec_eval_poly_gf8_256(const uint8_t* coeffs,
                                      size_t len,
                                      uint64_t root_bits[4]) noexcept {
        root_bits[0] = root_bits[1] = root_bits[2] = root_bits[3] = 0u;
        size_t eff_len = len;
        while (eff_len > 0u && coeffs[eff_len - 1u] == 0u) --eff_len;
        if (eff_len == 0u) {
            root_bits[0] = root_bits[1] = root_bits[2] = root_bits[3] = ~uint64_t{0u};
            return;
        }
        if (eff_len == 1u) {
            return;
        }
        if (eff_len == 2u) {
            const uint8_t r = pk_gf256_mul(coeffs[0], pk_gf256_inv(coeffs[1]));
            root_bits[r >> 6u] = (uint64_t{1u} << (r & 63u));
            return;
        }
#if !defined(CHEETAH_PK_IMPL_SCALAR)
        if (eff_len <= 33u) {
            uint8_t roots[256];
            const uint32_t cnt = philch16_eval_all256_fed8(
                coeffs, static_cast<uint32_t>(eff_len - 1u), roots);
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint8_t r = roots[i];
                root_bits[r >> 6u] |= (uint64_t{1u} << (r & 63u));
            }
            return;
        }
#endif
        if constexpr (Ops::kHasSimdEvalPolyGf8) {
            Ops::eval_poly_gf8_256(coeffs, eff_len, root_bits);
            return;
        }
        for (uint32_t x = 0u; x < 256u; ++x) {
            uint8_t acc = coeffs[eff_len - 1u];
            const uint8_t xb = static_cast<uint8_t>(x);
            for (size_t j = eff_len - 1u; j-- > 0u;) {
                acc = static_cast<uint8_t>(pk_gf256_mul(acc, xb) ^ coeffs[j]);
            }
            if (acc == 0u) root_bits[x >> 6u] |= (uint64_t{1u} << (x & 63u));
        }
    }

    static void sec_fill_proj_weights_gf8(uint8_t* __restrict dst,
                                          const uint8_t* __restrict lam_pkt64,
                                          const uint8_t* __restrict mus,
                                          size_t n_pkts) noexcept {
        for (size_t k = 0u; k < n_pkts; ++k) {
            Ops::scale_buf(dst + k * 64u, lam_pkt64, 64u, mus[k]);
        }
    }

    static void sec_fill_proj_weights_gf16(uint8_t* __restrict dst,
                                           const uint8_t* __restrict lam_pkt64,
                                           const uint16_t* __restrict mus,
                                           size_t n_pkts,
                                           uint8_t alpha,
                                           bool planar_altmap) noexcept {
        if (planar_altmap) {
            for (size_t k = 0u; k < n_pkts; ++k) {
                const TowerTwiddle tw = pk_make_twiddle(mus[k], alpha);
                tower_scale_planar(dst + k * 64u, lam_pkt64, tw, 64u);
            }
            return;
        }
#if defined(CHEETAH_PK_IMPL_NEON)
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        const uint8x16x2_t q0 = vld2q_u8(lam_pkt64);
        const uint8x16x2_t q1 = vld2q_u8(lam_pkt64 + 32u);
        for (size_t k = 0u; k < n_pkts; ++k) {
            uint8_t* dp = dst + k * 64u;
            const TowerTwiddle tw = pk_make_twiddle(mus[k], alpha);
            if (tw.kind == TwiddleKind::Zero) {
                std::memset(dp, 0, 64u);
                continue;
            }
            if (tw.kind == TwiddleKind::One) {
                std::memcpy(dp, lam_pkt64, 64u);
                continue;
            }
            if (tw.kind == TwiddleKind::Subfield) {
                // Use the deinterleaved input already in registers. Calling the
                // scalable buffer kernel here forces a save of both NEON pairs.
                const NeonTbl t = neon_load_lut(tw.k0);
                auto scale_pair = [&](uint8x16x2_t q, uint8_t* out) noexcept {
                    q.val[0] = neon_gf_mul_vec(q.val[0], t, mask_0f);
                    q.val[1] = neon_gf_mul_vec(q.val[1], t, mask_0f);
                    vst2q_u8(out, q);
                };
                scale_pair(q0, dp);
                scale_pair(q1, dp + 32u);
                continue;
            }
            const NeonTbl t0 = neon_load_lut(tw.k0);
            const NeonTbl t1 = neon_load_lut(tw.k1);
            const NeonTbl t2 = neon_load_lut(tw.k2);
            auto scale_half = [&](uint8x16x2_t q, uint8_t* out_p) noexcept {
                const uint8x16_t lo_a = vandq_u8(q.val[0], mask_0f);
                const uint8x16_t hi_a = vshrq_n_u8(q.val[0], 4);
                const uint8x16_t p0 = neon_gf_mul_nibbles(lo_a, hi_a, t0);
                const uint8x16_t lo_b = vandq_u8(q.val[1], mask_0f);
                const uint8x16_t hi_b = vshrq_n_u8(q.val[1], 4);
                uint8x16x2_t out;
                out.val[0] = neon_gf_mul_xor_nibbles(p0, lo_b, hi_b, t1);
                out.val[1] = neon_gf_mul_xor_nibbles(
                    p0, veorq_u8(lo_a, lo_b), veorq_u8(hi_a, hi_b), t2);
                vst2q_u8(out_p, out);
            };
            scale_half(q0, dp);
            scale_half(q1, dp + 32u);
        }
#else
        alignas(64) uint8_t lam_pl[64];
        alignas(64) uint8_t tmp_pl[64];
        deinterleave_64B(lam_pl, lam_pkt64, 64u);
        for (size_t k = 0u; k < n_pkts; ++k) {
            const TowerTwiddle tw = pk_make_twiddle(mus[k], alpha);
            tower_scale_planar(tmp_pl, lam_pl, tw, 64u);
            interleave_64B(dst + k * 64u, tmp_pl, 64u);
        }
#endif
    }

    static uint8_t sec_bm_dot_gf8(const uint8_t* a,
                                  const uint8_t* b,
                                  size_t n) noexcept {
        uint8_t acc = 0u;
        const uint8_t* wc[1] = {b};
        sec_project_dot_gf8(a, wc, 1u, n, &acc);
        return acc;
    }

    static void sec_bm_axpy_gf8(uint8_t* __restrict dst,
                                const uint8_t* __restrict src,
                                size_t n,
                                uint8_t coef) noexcept {
        if (coef == 0u || n == 0u) return;
        Ops::scale_xor_buf(dst, src, n, coef);
    }

    static uint16_t sec_bm_dot_gf16(const uint16_t* a,
                                    const uint16_t* b,
                                    size_t n,
                                    uint8_t alpha) noexcept {
        uint16_t acc = 0u;
        const size_t nbytes = n * size_t{2u};
        const uint8_t* wc[1] = {reinterpret_cast<const uint8_t*>(b)};
        sec_project_dot_gf16(reinterpret_cast<const uint8_t*>(a), wc, 1u, nbytes,
                             alpha, /*planar_altmap=*/false, &acc);
        return acc;
    }

    static void sec_bm_axpy_gf16(uint16_t* __restrict dst,
                                 const uint16_t* __restrict src,
                                 size_t n,
                                 uint16_t coef,
                                 uint8_t alpha) noexcept {
        if (coef == 0u || n == 0u) return;
        const size_t vec_n = n & ~size_t{31u};
        if (vec_n > 0u) {
            sec_scale_gf16(reinterpret_cast<uint8_t*>(dst),
                           reinterpret_cast<const uint8_t*>(src),
                           vec_n * size_t{2u}, coef, alpha, /*planar_altmap=*/false, /*xor_acc=*/true);
        }
        for (size_t i = vec_n; i < n; ++i) {
            dst[i] = static_cast<uint16_t>(dst[i] ^ pk_tower_mul(src[i], coef, alpha));
        }
    }

    static uint32_t sec_scale2_xor_cmp_gf8(const uint8_t* src0,
                                           const uint8_t* src1,
                                           const uint8_t* cmp,
                                           size_t len,
                                           uint8_t c0,
                                           uint8_t c1) noexcept {
        if (len == 0u) return 0u;
#if defined(CHEETAH_PK_IMPL_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        const NeonTbl t0 = neon_load_lut(c0), t1 = neon_load_lut(c1);
        const uint8x16_t mask = vdupq_n_u8(15);
        size_t i = 0;
        for (; len - i >= 16u; i += 16u) {
            const uint8x16_t a = neon_gf_mul_xor_vec(vld1q_u8(cmp + i), vld1q_u8(src0 + i), t0, mask);
            if (vmaxvq_u8(neon_gf_mul_xor_vec(a, vld1q_u8(src1 + i), t1, mask))) return 1u;
        }
        for (; i < len; ++i) {
            if ((pk_gf256_mul(src0[i], c0) ^ pk_gf256_mul(src1[i], c1)) != cmp[i]) return 1u;
        }
#else
        alignas(64) uint8_t tmp[256];
        for (size_t i = 0u; i < len; ) {
            const size_t chunk = pk_min_sz(size_t{256u}, len - i);
            Ops::scale_buf(tmp, src0 + i, chunk, c0);
            Ops::scale_xor_buf(tmp, src1 + i, chunk, c1);
            if (Ops::xor_cmp_or_reduce(tmp, cmp + i, chunk) != 0u) return 1u;
            i += chunk;
        }
#endif
        return 0u;
    }

    static uint32_t sec_scale2_xor_cmp_gf16(const uint8_t* src0,
                                            const uint8_t* src1,
                                            const uint8_t* cmp,
                                            size_t len,
                                            uint16_t c0,
                                            uint16_t c1,
                                            uint8_t alpha,
                                            bool planar_altmap) noexcept {
        if (len == 0u) return 0u;
        const TowerTwiddle tw0 = pk_make_twiddle(c0, alpha);
        const TowerTwiddle tw1 = pk_make_twiddle(c1, alpha);
        if constexpr (requires {
            Ops::sec_scale2_tw_xor_cmp_gf16(src0, src1, cmp, len, tw0, tw1, planar_altmap);
        }) {
            return Ops::sec_scale2_tw_xor_cmp_gf16(src0, src1, cmp, len, tw0, tw1, planar_altmap);
        }
        if (planar_altmap) {
            alignas(64) uint8_t tmp[256];
            for (size_t i = 0u; i + 64u <= len; ) {
                const size_t chunk = pk_min_sz(size_t{256u}, len - i) & ~size_t{63u};
                tower_scale_planar(tmp, src0 + i, tw0, chunk);
                tower_scale_xor_planar(tmp, src1 + i, tw1, chunk);
                if (Ops::xor_cmp_or_reduce(tmp, cmp + i, chunk) != 0u) return 1u;
                i += chunk;
            }
            return 0u;
        }
        alignas(64) uint8_t pl0[256];
        alignas(64) uint8_t pl1[256];
        alignas(64) uint8_t il[256];
        for (size_t i = 0u; i + 64u <= len; ) {
            const size_t chunk = pk_min_sz(size_t{256u}, len - i) & ~size_t{63u};
            deinterleave_64B(pl0, src0 + i, chunk);
            deinterleave_64B(pl1, src1 + i, chunk);
            tower_scale_planar(pl0, pl0, tw0, chunk);
            tower_scale_xor_planar(pl0, pl1, tw1, chunk);
            interleave_64B(il, pl0, chunk);
            if (Ops::xor_cmp_or_reduce(il, cmp + i, chunk) != 0u) return 1u;
            i += chunk;
        }
        return 0u;
    }

    static CHEETAH_NOINLINE void sec_mem_xor_acc2(uint8_t* __restrict dst,
                                                  const uint8_t* __restrict a,
                                                  const uint8_t* __restrict b,
                                                  size_t len) noexcept {
        size_t i = 0u;
#if defined(CHEETAH_PK_IMPL_AVX512)
        for (; i + 128u <= len; i += 128u) {
            _mm512_storeu_si512(dst + i, avx512_xor3(
                _mm512_loadu_si512(dst + i), _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)));
            _mm512_storeu_si512(dst + i + 64u, avx512_xor3(
                _mm512_loadu_si512(dst + i + 64u), _mm512_loadu_si512(a + i + 64u), _mm512_loadu_si512(b + i + 64u)));
        }
        for (; i + 64u <= len; i += 64u) {
            _mm512_storeu_si512(dst + i, avx512_xor3(
                _mm512_loadu_si512(dst + i), _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)));
        }
#elif defined(CHEETAH_PK_IMPL_AVX2)
        for (; i + 64u <= len; i += 64u) {
            const __m256i x0 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
            const __m256i x1 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32u)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32u)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), x0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)), x1));
        }
        for (; i + 32u <= len; i += 32u) {
            const __m256i x0 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), x0));
        }
#elif defined(CHEETAH_PK_IMPL_SSSE3)
        for (; i + 32u <= len; i += 32u) {
            const __m128i x0 = _mm_xor_si128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
            const __m128i x1 = _mm_xor_si128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 16u)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 16u)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)), x0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u),
                _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 16u)), x1));
        }
        for (; i + 16u <= len; i += 16u) {
            const __m128i x0 = _mm_xor_si128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)), x0));
        }
#elif defined(CHEETAH_PK_IMPL_WASM_SIMD128)
        for (; i + 32u <= len; i += 32u) {
            const v128_t x0 = wasm_v128_xor(
                wasm_v128_load(static_cast<const void*>(a + i)),
                wasm_v128_load(static_cast<const void*>(b + i)));
            const v128_t x1 = wasm_v128_xor(
                wasm_v128_load(static_cast<const void*>(a + i + 16u)),
                wasm_v128_load(static_cast<const void*>(b + i + 16u)));
            wasm_v128_store(static_cast<void*>(dst + i),
                wasm_v128_xor(wasm_v128_load(static_cast<const void*>(dst + i)), x0));
            wasm_v128_store(static_cast<void*>(dst + i + 16u),
                wasm_v128_xor(wasm_v128_load(static_cast<const void*>(dst + i + 16u)), x1));
        }
        for (; i + 16u <= len; i += 16u) {
            const v128_t x0 = wasm_v128_xor(
                wasm_v128_load(static_cast<const void*>(a + i)),
                wasm_v128_load(static_cast<const void*>(b + i)));
            wasm_v128_store(static_cast<void*>(dst + i),
                wasm_v128_xor(wasm_v128_load(static_cast<const void*>(dst + i)), x0));
        }
#elif defined(CHEETAH_PK_IMPL_NEON)
        for (; i + 64u <= len; i += 64u) {
            vst1q_u8(dst + i, neon_xor3(vld1q_u8(dst + i), vld1q_u8(a + i), vld1q_u8(b + i)));
            vst1q_u8(dst + i + 16u, neon_xor3(vld1q_u8(dst + i + 16u), vld1q_u8(a + i + 16u), vld1q_u8(b + i + 16u)));
            vst1q_u8(dst + i + 32u, neon_xor3(vld1q_u8(dst + i + 32u), vld1q_u8(a + i + 32u), vld1q_u8(b + i + 32u)));
            vst1q_u8(dst + i + 48u, neon_xor3(vld1q_u8(dst + i + 48u), vld1q_u8(a + i + 48u), vld1q_u8(b + i + 48u)));
        }
        for (; i + 16u <= len; i += 16u) {
            vst1q_u8(dst + i, neon_xor3(vld1q_u8(dst + i), vld1q_u8(a + i), vld1q_u8(b + i)));
        }
#else
        for (; i + 8u <= len; i += 8u) {
            uint64_t vd, va, vb;
            std::memcpy(&vd, dst + i, 8u);
            std::memcpy(&va, a + i, 8u);
            std::memcpy(&vb, b + i, 8u);
            vd ^= (va ^ vb);
            std::memcpy(dst + i, &vd, 8u);
        }
#endif
        for (; i < len; ++i) dst[i] = static_cast<uint8_t>(dst[i] ^ a[i] ^ b[i]);
    }

    static CHEETAH_NOINLINE void sec_scale4_gf8(uint8_t* const dsts[4],
                                                const uint8_t cs[4],
                                                uint32_t n_dst,
                                                const uint8_t* __restrict src,
                                                size_t len,
                                                bool xor_acc) noexcept {
        if (n_dst == 0u || len == 0u) return;
        if (n_dst != 4u) {
            for (uint32_t k = 0u; k < n_dst; ++k) {
                sec_scale_gf8(dsts[k], src, len, cs[k], xor_acc);
            }
            return;
        }
        uint8_t* d0 = dsts[0];
        uint8_t* d1 = dsts[1];
        uint8_t* d2 = dsts[2];
        uint8_t* d3 = dsts[3];
        size_t i = 0u;
#if defined(CHEETAH_PK_IMPL_AVX512)
        const Avx512LutPair l0 = avx512_load_lut(kNibblePairTbl.entry, cs[0]);
        const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, cs[1]);
        const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, cs[2]);
        const Avx512LutPair l3 = avx512_load_lut(kNibblePairTbl.entry, cs[3]);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        if (xor_acc) {
            for (; i + 64u <= len; i += 64u) {
                const __m512i s = _mm512_loadu_si512(src + i);
                const __m512i lo_nib = _mm512_and_si512(s, mask_0f);
                const __m512i hi_nib = _mm512_and_si512(_mm512_srli_epi16(s, 4), mask_0f);
                _mm512_storeu_si512(d0 + i, avx512_xor3(_mm512_loadu_si512(d0 + i),
                    _mm512_shuffle_epi8(l0.lo, lo_nib), _mm512_shuffle_epi8(l0.hi, hi_nib)));
                _mm512_storeu_si512(d1 + i, avx512_xor3(_mm512_loadu_si512(d1 + i),
                    _mm512_shuffle_epi8(l1.lo, lo_nib), _mm512_shuffle_epi8(l1.hi, hi_nib)));
                _mm512_storeu_si512(d2 + i, avx512_xor3(_mm512_loadu_si512(d2 + i),
                    _mm512_shuffle_epi8(l2.lo, lo_nib), _mm512_shuffle_epi8(l2.hi, hi_nib)));
                _mm512_storeu_si512(d3 + i, avx512_xor3(_mm512_loadu_si512(d3 + i),
                    _mm512_shuffle_epi8(l3.lo, lo_nib), _mm512_shuffle_epi8(l3.hi, hi_nib)));
            }
        } else {
            for (; i + 64u <= len; i += 64u) {
                const __m512i s = _mm512_loadu_si512(src + i);
                const __m512i lo_nib = _mm512_and_si512(s, mask_0f);
                const __m512i hi_nib = _mm512_and_si512(_mm512_srli_epi16(s, 4), mask_0f);
                _mm512_storeu_si512(d0 + i, _mm512_xor_si512(
                    _mm512_shuffle_epi8(l0.lo, lo_nib), _mm512_shuffle_epi8(l0.hi, hi_nib)));
                _mm512_storeu_si512(d1 + i, _mm512_xor_si512(
                    _mm512_shuffle_epi8(l1.lo, lo_nib), _mm512_shuffle_epi8(l1.hi, hi_nib)));
                _mm512_storeu_si512(d2 + i, _mm512_xor_si512(
                    _mm512_shuffle_epi8(l2.lo, lo_nib), _mm512_shuffle_epi8(l2.hi, hi_nib)));
                _mm512_storeu_si512(d3 + i, _mm512_xor_si512(
                    _mm512_shuffle_epi8(l3.lo, lo_nib), _mm512_shuffle_epi8(l3.hi, hi_nib)));
            }
        }
#elif defined(CHEETAH_PK_IMPL_AVX2)
        const __m256i l0_lo = avx2_broadcast_16B(kNibblePairTbl.entry[cs[0]].lo);
        const __m256i l0_hi = avx2_broadcast_16B(kNibblePairTbl.entry[cs[0]].hi);
        const __m256i l1_lo = avx2_broadcast_16B(kNibblePairTbl.entry[cs[1]].lo);
        const __m256i l1_hi = avx2_broadcast_16B(kNibblePairTbl.entry[cs[1]].hi);
        const __m256i l2_lo = avx2_broadcast_16B(kNibblePairTbl.entry[cs[2]].lo);
        const __m256i l2_hi = avx2_broadcast_16B(kNibblePairTbl.entry[cs[2]].hi);
        const __m256i l3_lo = avx2_broadcast_16B(kNibblePairTbl.entry[cs[3]].lo);
        const __m256i l3_hi = avx2_broadcast_16B(kNibblePairTbl.entry[cs[3]].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        if (xor_acc) {
            for (; i + 32u <= len; i += 32u) {
                const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                const __m256i lo_nib = _mm256_and_si256(s, mask_0f);
                const __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(s, 4), mask_0f);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i)),
                        _mm256_xor_si256(_mm256_shuffle_epi8(l0_lo, lo_nib), _mm256_shuffle_epi8(l0_hi, hi_nib))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i)),
                        _mm256_xor_si256(_mm256_shuffle_epi8(l1_lo, lo_nib), _mm256_shuffle_epi8(l1_hi, hi_nib))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i)),
                        _mm256_xor_si256(_mm256_shuffle_epi8(l2_lo, lo_nib), _mm256_shuffle_epi8(l2_hi, hi_nib))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + i)),
                        _mm256_xor_si256(_mm256_shuffle_epi8(l3_lo, lo_nib), _mm256_shuffle_epi8(l3_hi, hi_nib))));
            }
        } else {
            for (; i + 32u <= len; i += 32u) {
                const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                const __m256i lo_nib = _mm256_and_si256(s, mask_0f);
                const __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(s, 4), mask_0f);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i),
                    _mm256_xor_si256(_mm256_shuffle_epi8(l0_lo, lo_nib), _mm256_shuffle_epi8(l0_hi, hi_nib)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i),
                    _mm256_xor_si256(_mm256_shuffle_epi8(l1_lo, lo_nib), _mm256_shuffle_epi8(l1_hi, hi_nib)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i),
                    _mm256_xor_si256(_mm256_shuffle_epi8(l2_lo, lo_nib), _mm256_shuffle_epi8(l2_hi, hi_nib)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i),
                    _mm256_xor_si256(_mm256_shuffle_epi8(l3_lo, lo_nib), _mm256_shuffle_epi8(l3_hi, hi_nib)));
            }
        }
#elif defined(CHEETAH_PK_IMPL_SSSE3)
        const __m128i l0_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[cs[0]].lo));
        const __m128i l0_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[cs[0]].hi));
        const __m128i l1_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[cs[1]].lo));
        const __m128i l1_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[cs[1]].hi));
        const __m128i l2_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[cs[2]].lo));
        const __m128i l2_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[cs[2]].hi));
        const __m128i l3_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[cs[3]].lo));
        const __m128i l3_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[cs[3]].hi));
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        if (xor_acc) {
            for (; i + 16u <= len; i += 16u) {
                const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
                const __m128i lo_nib = _mm_and_si128(s, mask_0f);
                const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(s, 4), mask_0f);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + i),
                    _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d0 + i)),
                        _mm_xor_si128(_mm_shuffle_epi8(l0_lo, lo_nib), _mm_shuffle_epi8(l0_hi, hi_nib))));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + i),
                    _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d1 + i)),
                        _mm_xor_si128(_mm_shuffle_epi8(l1_lo, lo_nib), _mm_shuffle_epi8(l1_hi, hi_nib))));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d2 + i),
                    _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d2 + i)),
                        _mm_xor_si128(_mm_shuffle_epi8(l2_lo, lo_nib), _mm_shuffle_epi8(l2_hi, hi_nib))));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d3 + i),
                    _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d3 + i)),
                        _mm_xor_si128(_mm_shuffle_epi8(l3_lo, lo_nib), _mm_shuffle_epi8(l3_hi, hi_nib))));
            }
        } else {
            for (; i + 16u <= len; i += 16u) {
                const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
                const __m128i lo_nib = _mm_and_si128(s, mask_0f);
                const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(s, 4), mask_0f);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + i),
                    _mm_xor_si128(_mm_shuffle_epi8(l0_lo, lo_nib), _mm_shuffle_epi8(l0_hi, hi_nib)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + i),
                    _mm_xor_si128(_mm_shuffle_epi8(l1_lo, lo_nib), _mm_shuffle_epi8(l1_hi, hi_nib)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d2 + i),
                    _mm_xor_si128(_mm_shuffle_epi8(l2_lo, lo_nib), _mm_shuffle_epi8(l2_hi, hi_nib)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d3 + i),
                    _mm_xor_si128(_mm_shuffle_epi8(l3_lo, lo_nib), _mm_shuffle_epi8(l3_hi, hi_nib)));
            }
        }
#elif defined(CHEETAH_PK_IMPL_WASM_SIMD128)
        const v128_t l0_lo = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[cs[0]].lo));
        const v128_t l0_hi = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[cs[0]].hi));
        const v128_t l1_lo = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[cs[1]].lo));
        const v128_t l1_hi = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[cs[1]].hi));
        const v128_t l2_lo = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[cs[2]].lo));
        const v128_t l2_hi = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[cs[2]].hi));
        const v128_t l3_lo = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[cs[3]].lo));
        const v128_t l3_hi = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[cs[3]].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        if (xor_acc) {
            for (; i + 16u <= len; i += 16u) {
                const v128_t s = wasm_v128_load(static_cast<const void*>(src + i));
                const v128_t lo_nib = wasm_v128_and(s, mask_0f);
                const v128_t hi_nib = wasm_u8x16_shr(s, 4);
                wasm_v128_store(static_cast<void*>(d0 + i),
                    wasm_v128_xor(wasm_v128_load(static_cast<const void*>(d0 + i)),
                        wasm_v128_xor(wasm_i8x16_swizzle(l0_lo, lo_nib), wasm_i8x16_swizzle(l0_hi, hi_nib))));
                wasm_v128_store(static_cast<void*>(d1 + i),
                    wasm_v128_xor(wasm_v128_load(static_cast<const void*>(d1 + i)),
                        wasm_v128_xor(wasm_i8x16_swizzle(l1_lo, lo_nib), wasm_i8x16_swizzle(l1_hi, hi_nib))));
                wasm_v128_store(static_cast<void*>(d2 + i),
                    wasm_v128_xor(wasm_v128_load(static_cast<const void*>(d2 + i)),
                        wasm_v128_xor(wasm_i8x16_swizzle(l2_lo, lo_nib), wasm_i8x16_swizzle(l2_hi, hi_nib))));
                wasm_v128_store(static_cast<void*>(d3 + i),
                    wasm_v128_xor(wasm_v128_load(static_cast<const void*>(d3 + i)),
                        wasm_v128_xor(wasm_i8x16_swizzle(l3_lo, lo_nib), wasm_i8x16_swizzle(l3_hi, hi_nib))));
            }
        } else {
            for (; i + 16u <= len; i += 16u) {
                const v128_t s = wasm_v128_load(static_cast<const void*>(src + i));
                const v128_t lo_nib = wasm_v128_and(s, mask_0f);
                const v128_t hi_nib = wasm_u8x16_shr(s, 4);
                wasm_v128_store(static_cast<void*>(d0 + i),
                    wasm_v128_xor(wasm_i8x16_swizzle(l0_lo, lo_nib), wasm_i8x16_swizzle(l0_hi, hi_nib)));
                wasm_v128_store(static_cast<void*>(d1 + i),
                    wasm_v128_xor(wasm_i8x16_swizzle(l1_lo, lo_nib), wasm_i8x16_swizzle(l1_hi, hi_nib)));
                wasm_v128_store(static_cast<void*>(d2 + i),
                    wasm_v128_xor(wasm_i8x16_swizzle(l2_lo, lo_nib), wasm_i8x16_swizzle(l2_hi, hi_nib)));
                wasm_v128_store(static_cast<void*>(d3 + i),
                    wasm_v128_xor(wasm_i8x16_swizzle(l3_lo, lo_nib), wasm_i8x16_swizzle(l3_hi, hi_nib)));
            }
        }
#elif defined(CHEETAH_PK_IMPL_NEON)
        const NeonTbl t0 = neon_load_lut(cs[0]);
        const NeonTbl t1 = neon_load_lut(cs[1]);
        const NeonTbl t2 = neon_load_lut(cs[2]);
        const NeonTbl t3 = neon_load_lut(cs[3]);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        if (xor_acc) {
            for (; i + 32u <= len; i += 32u) {
                const uint8x16_t s0 = vld1q_u8(src + i);
                const uint8x16_t s1 = vld1q_u8(src + i + 16u);
                const uint8x16_t lo0 = vandq_u8(s0, mask_0f), hi0 = vshrq_n_u8(s0, 4);
                const uint8x16_t lo1 = vandq_u8(s1, mask_0f), hi1 = vshrq_n_u8(s1, 4);
                vst1q_u8(d0 + i, neon_gf_mul_xor_nibbles(vld1q_u8(d0 + i), lo0, hi0, t0));
                vst1q_u8(d0 + i + 16u, neon_gf_mul_xor_nibbles(vld1q_u8(d0 + i + 16u), lo1, hi1, t0));
                vst1q_u8(d1 + i, neon_gf_mul_xor_nibbles(vld1q_u8(d1 + i), lo0, hi0, t1));
                vst1q_u8(d1 + i + 16u, neon_gf_mul_xor_nibbles(vld1q_u8(d1 + i + 16u), lo1, hi1, t1));
                vst1q_u8(d2 + i, neon_gf_mul_xor_nibbles(vld1q_u8(d2 + i), lo0, hi0, t2));
                vst1q_u8(d2 + i + 16u, neon_gf_mul_xor_nibbles(vld1q_u8(d2 + i + 16u), lo1, hi1, t2));
                vst1q_u8(d3 + i, neon_gf_mul_xor_nibbles(vld1q_u8(d3 + i), lo0, hi0, t3));
                vst1q_u8(d3 + i + 16u, neon_gf_mul_xor_nibbles(vld1q_u8(d3 + i + 16u), lo1, hi1, t3));
            }
            for (; i + 16u <= len; i += 16u) {
                const uint8x16_t s = vld1q_u8(src + i);
                const uint8x16_t lo_nib = vandq_u8(s, mask_0f);
                const uint8x16_t hi_nib = vshrq_n_u8(s, 4);
                vst1q_u8(d0 + i, neon_gf_mul_xor_nibbles(vld1q_u8(d0 + i), lo_nib, hi_nib, t0));
                vst1q_u8(d1 + i, neon_gf_mul_xor_nibbles(vld1q_u8(d1 + i), lo_nib, hi_nib, t1));
                vst1q_u8(d2 + i, neon_gf_mul_xor_nibbles(vld1q_u8(d2 + i), lo_nib, hi_nib, t2));
                vst1q_u8(d3 + i, neon_gf_mul_xor_nibbles(vld1q_u8(d3 + i), lo_nib, hi_nib, t3));
            }
        } else {
            for (; i + 32u <= len; i += 32u) {
                const uint8x16_t s0 = vld1q_u8(src + i);
                const uint8x16_t s1 = vld1q_u8(src + i + 16u);
                const uint8x16_t lo0 = vandq_u8(s0, mask_0f), hi0 = vshrq_n_u8(s0, 4);
                const uint8x16_t lo1 = vandq_u8(s1, mask_0f), hi1 = vshrq_n_u8(s1, 4);
                vst1q_u8(d0 + i, neon_gf_mul_nibbles(lo0, hi0, t0));
                vst1q_u8(d0 + i + 16u, neon_gf_mul_nibbles(lo1, hi1, t0));
                vst1q_u8(d1 + i, neon_gf_mul_nibbles(lo0, hi0, t1));
                vst1q_u8(d1 + i + 16u, neon_gf_mul_nibbles(lo1, hi1, t1));
                vst1q_u8(d2 + i, neon_gf_mul_nibbles(lo0, hi0, t2));
                vst1q_u8(d2 + i + 16u, neon_gf_mul_nibbles(lo1, hi1, t2));
                vst1q_u8(d3 + i, neon_gf_mul_nibbles(lo0, hi0, t3));
                vst1q_u8(d3 + i + 16u, neon_gf_mul_nibbles(lo1, hi1, t3));
            }
            for (; i + 16u <= len; i += 16u) {
                const uint8x16_t s = vld1q_u8(src + i);
                const uint8x16_t lo_nib = vandq_u8(s, mask_0f);
                const uint8x16_t hi_nib = vshrq_n_u8(s, 4);
                vst1q_u8(d0 + i, neon_gf_mul_nibbles(lo_nib, hi_nib, t0));
                vst1q_u8(d1 + i, neon_gf_mul_nibbles(lo_nib, hi_nib, t1));
                vst1q_u8(d2 + i, neon_gf_mul_nibbles(lo_nib, hi_nib, t2));
                vst1q_u8(d3 + i, neon_gf_mul_nibbles(lo_nib, hi_nib, t3));
            }
        }
#endif
        for (; i < len; ++i) {
            const uint8_t x = src[i];
            const uint8_t p0 = pk_gf256_mul(cs[0], x);
            const uint8_t p1 = pk_gf256_mul(cs[1], x);
            const uint8_t p2 = pk_gf256_mul(cs[2], x);
            const uint8_t p3 = pk_gf256_mul(cs[3], x);
            if (xor_acc) {
                d0[i] = static_cast<uint8_t>(d0[i] ^ p0);
                d1[i] = static_cast<uint8_t>(d1[i] ^ p1);
                d2[i] = static_cast<uint8_t>(d2[i] ^ p2);
                d3[i] = static_cast<uint8_t>(d3[i] ^ p3);
            } else {
                d0[i] = p0;
                d1[i] = p1;
                d2[i] = p2;
                d3[i] = p3;
            }
        }
    }

    static CHEETAH_NOINLINE void sec_scale4_gf16(uint8_t* const dsts[4],
                                                 const uint16_t cs[4],
                                                 uint32_t n_dst,
                                                 const uint8_t* __restrict src,
                                                 size_t len,
                                                 uint8_t alpha,
                                                 bool planar_altmap,
                                                 bool xor_acc) noexcept {
        if (n_dst == 0u || len == 0u) return;
        if (n_dst != 4u || !planar_altmap) {
            for (uint32_t k = 0u; k < n_dst; ++k) {
                sec_scale_gf16(dsts[k], src, len, cs[k], alpha, planar_altmap, xor_acc);
            }
            return;
        }
        struct K4 { uint8_t k0[4], k1[4], k2[4]; };
        K4 ck{};
        for (uint32_t k = 0u; k < 4u; ++k) {
            const TowerTwiddle tw = pk_make_twiddle(cs[k], alpha);
            ck.k0[k] = tw.k0;
            ck.k1[k] = tw.k1;
            ck.k2[k] = tw.k2;
        }
#if defined(__GNUC__) || defined(__clang__)
#define CHEETAH_PK_OPAQUE_PTR(x) __asm__ volatile("" : "+r"(x))
#else
#define CHEETAH_PK_OPAQUE_PTR(x) ((void)(x))
#endif
#if defined(CHEETAH_PK_IMPL_AVX512)
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t i = 0u;
        for (; i + 128u <= len; i += 128u) {
            const K4* kp = &ck;
            CHEETAH_PK_OPAQUE_PTR(kp);
            const __m512i x0 = _mm512_loadu_si512(src + i);
            const __m512i x1 = _mm512_loadu_si512(src + i + 64u);
            const __m512i xl = _mm512_shuffle_i64x2(x0, x1, 0x44);
            const __m512i xh = _mm512_shuffle_i64x2(x0, x1, 0xEE);
            const __m512i xs = _mm512_xor_si512(xl, xh);
            const __m512i xl_lo = _mm512_and_si512(xl, mask_0f);
            const __m512i xl_hi = _mm512_and_si512(_mm512_srli_epi16(xl, 4), mask_0f);
            const __m512i xh_lo = _mm512_and_si512(xh, mask_0f);
            const __m512i xh_hi = _mm512_and_si512(_mm512_srli_epi16(xh, 4), mask_0f);
            const __m512i xs_lo = _mm512_and_si512(xs, mask_0f);
            const __m512i xs_hi = _mm512_and_si512(_mm512_srli_epi16(xs, 4), mask_0f);
            for (uint32_t k = 0u; k < 4u; ++k) {
                const Avx512LutPair l0 = avx512_load_lut(kNibblePairTbl.entry, kp->k0[k]);
                const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, kp->k1[k]);
                const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, kp->k2[k]);
                const __m512i p0 = _mm512_xor_si512(
                    _mm512_shuffle_epi8(l0.lo, xl_lo), _mm512_shuffle_epi8(l0.hi, xl_hi));
                const __m512i rlo = avx512_xor3(p0,
                    _mm512_shuffle_epi8(l1.lo, xh_lo), _mm512_shuffle_epi8(l1.hi, xh_hi));
                const __m512i rhi = avx512_xor3(p0,
                    _mm512_shuffle_epi8(l2.lo, xs_lo), _mm512_shuffle_epi8(l2.hi, xs_hi));
                const __m512i o0 = _mm512_shuffle_i64x2(rlo, rhi, 0x44);
                const __m512i o1 = _mm512_shuffle_i64x2(rlo, rhi, 0xEE);
                uint8_t* dp = dsts[k];
                if (xor_acc) {
                    _mm512_storeu_si512(dp + i, _mm512_xor_si512(_mm512_loadu_si512(dp + i), o0));
                    _mm512_storeu_si512(dp + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(dp + i + 64u), o1));
                } else {
                    _mm512_storeu_si512(dp + i, o0);
                    _mm512_storeu_si512(dp + i + 64u, o1);
                }
            }
        }
        if (i + 64u <= len) {
            for (uint32_t k = 0u; k < 4u; ++k) {
                sec_scale_gf16(dsts[k] + i, src + i, len - i, cs[k], alpha, true, xor_acc);
            }
        }
#elif defined(CHEETAH_PK_IMPL_AVX2)
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
            const K4* kp = &ck;
            CHEETAH_PK_OPAQUE_PTR(kp);
            const __m256i xl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i xh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i xs = _mm256_xor_si256(xl, xh);
            const __m256i xl_lo = _mm256_and_si256(xl, mask_0f);
            const __m256i xl_hi = _mm256_and_si256(_mm256_srli_epi16(xl, 4), mask_0f);
            const __m256i xh_lo = _mm256_and_si256(xh, mask_0f);
            const __m256i xh_hi = _mm256_and_si256(_mm256_srli_epi16(xh, 4), mask_0f);
            const __m256i xs_lo = _mm256_and_si256(xs, mask_0f);
            const __m256i xs_hi = _mm256_and_si256(_mm256_srli_epi16(xs, 4), mask_0f);
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint8_t* dp = dsts[k];
                const __m256i p0 = avx2_gf_mul_nibbles(xl_lo, xl_hi, kp->k0[k]);
                const __m256i rlo = _mm256_xor_si256(p0, avx2_gf_mul_nibbles(xh_lo, xh_hi, kp->k1[k]));
                if (xor_acc) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + i)), rlo));
                } else {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i), rlo);
                }
                const __m256i rhi = _mm256_xor_si256(p0, avx2_gf_mul_nibbles(xs_lo, xs_hi, kp->k2[k]));
                if (xor_acc) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i + 32u),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + i + 32u)), rhi));
                } else {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i + 32u), rhi);
                }
            }
        }
#elif defined(CHEETAH_PK_IMPL_SSSE3)
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
            for (size_t h = 0u; h < 32u; h += 16u) {
                const K4* kp = &ck;
                CHEETAH_PK_OPAQUE_PTR(kp);
                const __m128i xl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + h));
                const __m128i xh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 32u + h));
                const __m128i xs = _mm_xor_si128(xl, xh);
                const __m128i xl_lo = _mm_and_si128(xl, mask_0f);
                const __m128i xl_hi = _mm_and_si128(_mm_srli_epi16(xl, 4), mask_0f);
                const __m128i xh_lo = _mm_and_si128(xh, mask_0f);
                const __m128i xh_hi = _mm_and_si128(_mm_srli_epi16(xh, 4), mask_0f);
                const __m128i xs_lo = _mm_and_si128(xs, mask_0f);
                const __m128i xs_hi = _mm_and_si128(_mm_srli_epi16(xs, 4), mask_0f);
                for (uint32_t k = 0u; k < 4u; ++k) {
                    uint8_t* dp = dsts[k];
                    const __m128i p0 = ssse3_gf_mul_nibbles(xl_lo, xl_hi, kp->k0[k]);
                    const __m128i rlo = _mm_xor_si128(p0, ssse3_gf_mul_nibbles(xh_lo, xh_hi, kp->k1[k]));
                    if (xor_acc) {
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + i + h),
                            _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + i + h)), rlo));
                    } else {
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + i + h), rlo);
                    }
                    const __m128i rhi = _mm_xor_si128(p0, ssse3_gf_mul_nibbles(xs_lo, xs_hi, kp->k2[k]));
                    if (xor_acc) {
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + i + 32u + h),
                            _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + i + 32u + h)), rhi));
                    } else {
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + i + 32u + h), rhi);
                    }
                }
            }
        }
#elif defined(CHEETAH_PK_IMPL_WASM_SIMD128)
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
            for (size_t h = 0u; h < 32u; h += 16u) {
                const K4* kp = &ck;
                ((void)kp);
                const v128_t xl = wasm_v128_load(static_cast<const void*>(src + i + h));
                const v128_t xh = wasm_v128_load(static_cast<const void*>(src + i + 32u + h));
                const v128_t xs = wasm_v128_xor(xl, xh);
                const v128_t xl_lo = wasm_v128_and(xl, mask_0f);
                const v128_t xl_hi = wasm_u8x16_shr(xl, 4);
                const v128_t xh_lo = wasm_v128_and(xh, mask_0f);
                const v128_t xh_hi = wasm_u8x16_shr(xh, 4);
                const v128_t xs_lo = wasm_v128_and(xs, mask_0f);
                const v128_t xs_hi = wasm_u8x16_shr(xs, 4);
                for (uint32_t k = 0u; k < 4u; ++k) {
                    uint8_t* dp = dsts[k];
                    const v128_t p0 = wasm_simd128_gf_mul_nibbles(xl_lo, xl_hi, kp->k0[k]);
                    const v128_t rlo = wasm_v128_xor(p0, wasm_simd128_gf_mul_nibbles(xh_lo, xh_hi, kp->k1[k]));
                    if (xor_acc) {
                        wasm_v128_store(static_cast<void*>(dp + i + h),
                            wasm_v128_xor(wasm_v128_load(static_cast<const void*>(dp + i + h)), rlo));
                    } else {
                        wasm_v128_store(static_cast<void*>(dp + i + h), rlo);
                    }
                    const v128_t rhi = wasm_v128_xor(p0, wasm_simd128_gf_mul_nibbles(xs_lo, xs_hi, kp->k2[k]));
                    if (xor_acc) {
                        wasm_v128_store(static_cast<void*>(dp + i + 32u + h),
                            wasm_v128_xor(wasm_v128_load(static_cast<const void*>(dp + i + 32u + h)), rhi));
                    } else {
                        wasm_v128_store(static_cast<void*>(dp + i + 32u + h), rhi);
                    }
                }
            }
        }
#elif defined(CHEETAH_PK_IMPL_NEON)
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
            for (size_t h = 0u; h < 32u; h += 16u) {
                const K4* kp = &ck;
                CHEETAH_PK_OPAQUE_PTR(kp);
                const uint8x16_t xl = vld1q_u8(src + i + h);
                const uint8x16_t xh = vld1q_u8(src + i + 32u + h);
                const uint8x16_t xs = veorq_u8(xl, xh);
                const uint8x16_t xl_lo = vandq_u8(xl, mask_0f);
                const uint8x16_t xl_hi = vshrq_n_u8(xl, 4);
                const uint8x16_t xh_lo = vandq_u8(xh, mask_0f);
                const uint8x16_t xh_hi = vshrq_n_u8(xh, 4);
                const uint8x16_t xs_lo = vandq_u8(xs, mask_0f);
                const uint8x16_t xs_hi = vshrq_n_u8(xs, 4);
                for (uint32_t k = 0u; k < 4u; ++k) {
                    uint8_t* dp = dsts[k];
                    const NeonTbl t0 = neon_load_tbl(kSplitNibbleTbl.lo[kp->k0[k]], kSplitNibbleTbl.hi[kp->k0[k]]);
                    const NeonTbl t1 = neon_load_tbl(kSplitNibbleTbl.lo[kp->k1[k]], kSplitNibbleTbl.hi[kp->k1[k]]);
                    const NeonTbl t2 = neon_load_tbl(kSplitNibbleTbl.lo[kp->k2[k]], kSplitNibbleTbl.hi[kp->k2[k]]);
                    const uint8x16_t p0 = neon_gf_mul_nibbles(xl_lo, xl_hi, t0);
                    const uint8x16_t rlo = neon_gf_mul_xor_nibbles(p0, xh_lo, xh_hi, t1);
                    const uint8x16_t rhi = neon_gf_mul_xor_nibbles(p0, xs_lo, xs_hi, t2);
                    if (xor_acc) {
                        vst1q_u8(dp + i + h, veorq_u8(vld1q_u8(dp + i + h), rlo));
                        vst1q_u8(dp + i + 32u + h, veorq_u8(vld1q_u8(dp + i + 32u + h), rhi));
                    } else {
                        vst1q_u8(dp + i + h, rlo);
                        vst1q_u8(dp + i + 32u + h, rhi);
                    }
                }
            }
        }
#else
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
            for (size_t j = 0u; j < 32u; ++j) {
                const uint8_t x0 = src[i + j];
                const uint8_t x1 = src[i + 32u + j];
                const uint8_t xs = static_cast<uint8_t>(x0 ^ x1);
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint8_t p0 = pk_gf256_mul(ck.k0[k], x0);
                    const uint8_t rlo = static_cast<uint8_t>(p0 ^ pk_gf256_mul(ck.k1[k], x1));
                    const uint8_t rhi = static_cast<uint8_t>(p0 ^ pk_gf256_mul(ck.k2[k], xs));
                    uint8_t* dp = dsts[k];
                    if (xor_acc) {
                        dp[i + j] = static_cast<uint8_t>(dp[i + j] ^ rlo);
                        dp[i + 32u + j] = static_cast<uint8_t>(dp[i + 32u + j] ^ rhi);
                    } else {
                        dp[i + j] = rlo;
                        dp[i + 32u + j] = rhi;
                    }
                }
            }
        }
#endif
#undef CHEETAH_PK_OPAQUE_PTR
    }

    static CHEETAH_NOINLINE void sec_scale4_gf32(uint8_t* const dsts[4],
                                                 const uint32_t cs[4],
                                                 uint32_t n_dst,
                                                 const uint8_t* __restrict src,
                                                 size_t len,
                                                 uint8_t alpha,
                                                 uint16_t beta,
                                                 bool xor_acc) noexcept {
        if (n_dst == 0u || len == 0u) return;
        if (n_dst != 4u) {
            for (uint32_t k = 0u; k < n_dst; ++k) {
                sec_scale_gf32(dsts[k], src, len, cs[k], alpha, beta, xor_acc);
            }
            return;
        }
        const Tower32Twiddle tws[4] = {
            pk_make_twiddle32(cs[0], alpha, beta),
            pk_make_twiddle32(cs[1], alpha, beta),
            pk_make_twiddle32(cs[2], alpha, beta),
            pk_make_twiddle32(cs[3], alpha, beta),
        };
        const size_t full_len = len & ~size_t{127u};
        for (size_t i = 0u; i < full_len; ) {
            const size_t chunk = pk_min_sz(size_t{512u}, full_len - i);
            for (uint32_t k = 0u; k < 4u; ++k) {
                if (xor_acc) {
                    r2b32_tower32_scale_xor(dsts[k] + i, src + i, tws[k], chunk);
                } else {
                    r2b32_tower32_scale(dsts[k] + i, src + i, tws[k], chunk);
                }
            }
            i += chunk;
        }
        if (full_len + 64u <= len) {
            const uint8_t* sp = src + full_len;
            for (size_t j = 0u; j < 16u; ++j) {
                const uint32_t a = static_cast<uint32_t>(sp[j]) |
                                   (static_cast<uint32_t>(sp[16u + j]) << 8u) |
                                   (static_cast<uint32_t>(sp[32u + j]) << 16u) |
                                   (static_cast<uint32_t>(sp[48u + j]) << 24u);
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t r = pk_tower32_mul(a, cs[k], alpha, beta);
                    uint8_t* dp = dsts[k] + full_len;
                    if (xor_acc) {
                        dp[j] = static_cast<uint8_t>(dp[j] ^ (r & 0xFFu));
                        dp[16u + j] = static_cast<uint8_t>(dp[16u + j] ^ ((r >> 8u) & 0xFFu));
                        dp[32u + j] = static_cast<uint8_t>(dp[32u + j] ^ ((r >> 16u) & 0xFFu));
                        dp[48u + j] = static_cast<uint8_t>(dp[48u + j] ^ ((r >> 24u) & 0xFFu));
                    } else {
                        dp[j] = static_cast<uint8_t>(r & 0xFFu);
                        dp[16u + j] = static_cast<uint8_t>((r >> 8u) & 0xFFu);
                        dp[32u + j] = static_cast<uint8_t>((r >> 16u) & 0xFFu);
                        dp[48u + j] = static_cast<uint8_t>((r >> 24u) & 0xFFu);
                    }
                }
            }
        }
    }

    static CHEETAH_NOINLINE void sec_r2_bfly_gf8(uint8_t* __restrict lo,
                                                 uint8_t* __restrict hi,
                                                 size_t len,
                                                 uint8_t tw,
                                                 bool inverse) noexcept;

    static CHEETAH_NOINLINE void sec_r2_bfly_gf16(uint8_t* __restrict lo,
                                                  uint8_t* __restrict hi,
                                                  size_t len,
                                                  uint16_t tw,
                                                  uint8_t alpha,
                                                  bool planar_altmap,
                                                  bool inverse) noexcept;

    static constexpr cheetah_core::shard_ec::ShardECKernelTable kShardECTable = {
        Ops::kName,
        &Ops::xor_and_or_reduce,
        &Ops::xor_cmp_or_reduce,
        &Ops::or_reduce,
        &Ops::xor_buf,
        &Ops::xor3_buf,
        &sec_mem_xor_acc2,
        &sec_first_nonzero_lane_gf8,
        &sec_first_nonzero_lane_gf16,
        &sec_first_nonzero_lane_gf32,
        &sec_first_diff_lane_gf8,
        &sec_first_diff_lane_gf16,
        &sec_first_diff_lane_gf32,
        &sec_project_dot_gf8,
        &sec_project_dot_gf16,
        &sec_project_dot_gf32,
        &sec_scale_gf8,
        &sec_scale_gf16,
        &sec_scale_gf32,
        &sec_scale_gf32_interleaved,
        &sec_pointwise_mul_gf8,
        &sec_pointwise_mul_gf16,
        &sec_pointwise_mul_gf32,
        &sec_scale_xor_cmp_gf8,
        &sec_scale_xor_cmp_gf16,
        &sec_scale_xor_cmp_gf32,
        &sec_eval_poly_gf8_256,
        &sec_fill_proj_weights_gf8,
        &sec_fill_proj_weights_gf16,
        &sec_bm_dot_gf8,
        &sec_bm_axpy_gf8,
        &sec_bm_dot_gf16,
        &sec_bm_axpy_gf16,
        &sec_scale2_xor_cmp_gf8,
        &sec_scale2_xor_cmp_gf16,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        &sec_scale4_gf8,
        &sec_scale4_gf16,
        &sec_scale4_gf32,
        &sec_r2_bfly_gf8,
        &sec_r2_bfly_gf16,
        nullptr,
        nullptr,
#if !defined(CHEETAH_PK_IMPL_SCALAR)
        &philch16_locate_roots_fed8,
#else
        nullptr,
#endif
    };

    static const cheetah_core::shard_ec::ShardECKernelTable& shard_ec_table() noexcept {
        return kShardECTable;
    }


    static CHEETAH_NOINLINE_COLD void gf16_matmul_tail_lt64_scalar(
        uint8_t* const* __restrict dsts,
        uint32_t num_dst,
        size_t dst_off,
        const uint8_t* const* __restrict srcs,
        uint32_t num_src,
        size_t src_off,
        const TowerTwiddle* __restrict row_major_tw,
        size_t tail_bytes,
        bool src_planar,
        bool dst_planar,
        bool xor_acc) noexcept;

    static CHEETAH_NOINLINE_COLD void gf16_matmul_simd_tail_cold(
        uint8_t* const* __restrict dsts,
        uint32_t num_dst,
        size_t dst_offset,
        const uint8_t* const* __restrict srcs,
        uint32_t num_src,
        size_t src_offset,
        const TowerTwiddle* __restrict row_major_tw,
        size_t len,
        bool src_planar,
        bool dst_planar,
        bool xor_acc) noexcept;
};

template <typename Ops>
void PortableKernelImpl<Ops>::pk_fold_dirty_siblings(uint8_t* const dsts[4],
                                       uint32_t num_dst,
                                       const uint8_t* const* shards,
                                       const uint32_t* dirty_slots,
                                       const uint16_t dirty_off[4],
                                       const uint16_t dirty_cnt[4],
                                       size_t sub,
                                       size_t slen) noexcept {
        for (uint32_t ei = 0u; ei < num_dst; ++ei) {
            uint8_t* dp = dsts[ei] + sub;
            const uint32_t dcnt = dirty_cnt[ei];
            if (dcnt == 0u) {
                std::memset(dp, 0, slen);
                continue;
            }
            const uint32_t base_d = dirty_off[ei];
            for (uint32_t p = 0u; p < dcnt; p += 16u) {
                const uint32_t c = ((dcnt - p) < 16u) ? (dcnt - p) : 16u;
                const uint8_t* sb[16];
                for (uint32_t k = 0u; k < c; ++k) sb[k] = shards[dirty_slots[base_d + p + k]] + sub;
                uint32_t k = 0u;
                if (p == 0u) {
                    if (c == 1u) {
                        std::memcpy(dp, sb[0], slen);
                        k = 1u;
                    } else {
                        Ops::xor3_buf(dp, sb[0], sb[1], slen);
                        k = 2u;
                    }
                }
                for (; k < c; ++k) {
                    Ops::xor_buf(dp, sb[k], slen);
                }
            }
        }
    }

template <typename Ops>
CHEETAH_NOINLINE void PortableKernelImpl<Ops>::quotient_strip_gf8(uint8_t* const dsts[4],
                                                    uint32_t num_dst,
                                                    const uint8_t* const* shards,
                                                    const uint32_t* dirty_slots,
                                                    const uint16_t dirty_off[4],
                                                    const uint16_t dirty_cnt[4],
                                                    const uint32_t* clean_slots,
                                                    const uint32_t* batch_off,
                                                    const uint8_t* batch_cnt,
                                                    const uint8_t* q_byte_col4,
                                                    uint32_t num_batches,
                                                    size_t sub,
                                                    size_t slen) noexcept {
        if (num_dst == 0u || num_dst > 4u || slen == 0u) return;
        pk_fold_dirty_siblings(dsts, num_dst, shards, dirty_slots, dirty_off, dirty_cnt, sub, slen);

        uint8_t* const d0 = dsts[0] + sub;
        uint8_t* const d1 = (num_dst > 1u) ? (dsts[1] + sub) : nullptr;
        uint8_t* const d2 = (num_dst > 2u) ? (dsts[2] + sub) : nullptr;
        uint8_t* const d3 = (num_dst > 3u) ? (dsts[3] + sub) : nullptr;

        for (uint32_t b = 0u; b < num_batches; ++b) {
            const uint32_t cnt = batch_cnt[b];
            if (cnt == 0u) continue;
            const uint32_t boff = batch_off[b];
            const uint8_t* fb[32];
            for (uint32_t k = 0u; k < cnt; ++k) fb[k] = shards[clean_slots[boff + k]] + sub;
            const uint8_t* qb = q_byte_col4 + static_cast<size_t>(b) * 4u;
            size_t off = 0u;
#if defined(CHEETAH_PK_IMPL_AVX512)
            const Avx512LutPair l0 = avx512_load_lut(kNibblePairTbl.entry, qb[0]);
            const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, qb[1]);
            const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, qb[2]);
            const Avx512LutPair l3 = avx512_load_lut(kNibblePairTbl.entry, qb[3]);
            const __m512i mask_0f = _mm512_set1_epi8(0x0F);
            for (; off + 64u <= slen; off += 64u) {
                const uint8_t* const* fbp = fb;
                CHEETAH_ASM_KEEP("+r"(fbp));
                __m512i s = _mm512_loadu_si512(fbp[0] + off);
                uint32_t k = 1u;
                for (; k + 1u < cnt; k += 2u) {
                    s = avx512_xor3(s, _mm512_loadu_si512(fbp[k] + off), _mm512_loadu_si512(fbp[k + 1u] + off));
                }
                if (k < cnt) s = _mm512_xor_si512(s, _mm512_loadu_si512(fbp[k] + off));
                const __m512i lo_nib = _mm512_and_si512(s, mask_0f);
                const __m512i hi_nib = _mm512_and_si512(_mm512_srli_epi16(s, 4), mask_0f);
                _mm512_storeu_si512(d0 + off, avx512_xor3(_mm512_loadu_si512(d0 + off),
                    _mm512_shuffle_epi8(l0.lo, lo_nib), _mm512_shuffle_epi8(l0.hi, hi_nib)));
                if (num_dst > 1u) {
                    _mm512_storeu_si512(d1 + off, avx512_xor3(_mm512_loadu_si512(d1 + off),
                        _mm512_shuffle_epi8(l1.lo, lo_nib), _mm512_shuffle_epi8(l1.hi, hi_nib)));
                    if (num_dst > 2u) {
                        _mm512_storeu_si512(d2 + off, avx512_xor3(_mm512_loadu_si512(d2 + off),
                            _mm512_shuffle_epi8(l2.lo, lo_nib), _mm512_shuffle_epi8(l2.hi, hi_nib)));
                        if (num_dst > 3u) {
                            _mm512_storeu_si512(d3 + off, avx512_xor3(_mm512_loadu_si512(d3 + off),
                                _mm512_shuffle_epi8(l3.lo, lo_nib), _mm512_shuffle_epi8(l3.hi, hi_nib)));
                        }
                    }
                }
            }
#elif defined(CHEETAH_PK_IMPL_AVX2)
            const __m256i l0_lo = avx2_broadcast_16B(kNibblePairTbl.entry[qb[0]].lo);
            const __m256i l0_hi = avx2_broadcast_16B(kNibblePairTbl.entry[qb[0]].hi);
            const __m256i l1_lo = avx2_broadcast_16B(kNibblePairTbl.entry[qb[1]].lo);
            const __m256i l1_hi = avx2_broadcast_16B(kNibblePairTbl.entry[qb[1]].hi);
            const __m256i l2_lo = avx2_broadcast_16B(kNibblePairTbl.entry[qb[2]].lo);
            const __m256i l2_hi = avx2_broadcast_16B(kNibblePairTbl.entry[qb[2]].hi);
            const __m256i l3_lo = avx2_broadcast_16B(kNibblePairTbl.entry[qb[3]].lo);
            const __m256i l3_hi = avx2_broadcast_16B(kNibblePairTbl.entry[qb[3]].hi);
            const __m256i mask_0f = _mm256_set1_epi8(0x0F);
            for (; off + 64u <= slen; off += 64u) {
                const uint8_t* const* fbp = fb;
                CHEETAH_ASM_KEEP("+r"(fbp));
                __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fbp[0] + off));
                __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fbp[0] + off + 32u));
                for (uint32_t k = 1u; k < cnt; ++k) {
                    const uint8_t* pk = fbp[k] + off;
                    s0 = _mm256_xor_si256(s0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pk)));
                    s1 = _mm256_xor_si256(s1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pk + 32u)));
                }
                {
                    const __m256i lo_nib = _mm256_and_si256(s0, mask_0f);
                    const __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(s0, 4), mask_0f);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + off),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + off)),
                            _mm256_xor_si256(_mm256_shuffle_epi8(l0_lo, lo_nib), _mm256_shuffle_epi8(l0_hi, hi_nib))));
                    if (num_dst > 1u) {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + off),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + off)),
                                _mm256_xor_si256(_mm256_shuffle_epi8(l1_lo, lo_nib), _mm256_shuffle_epi8(l1_hi, hi_nib))));
                        if (num_dst > 2u) {
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + off),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + off)),
                                    _mm256_xor_si256(_mm256_shuffle_epi8(l2_lo, lo_nib), _mm256_shuffle_epi8(l2_hi, hi_nib))));
                            if (num_dst > 3u) {
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + off),
                                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + off)),
                                        _mm256_xor_si256(_mm256_shuffle_epi8(l3_lo, lo_nib), _mm256_shuffle_epi8(l3_hi, hi_nib))));
                            }
                        }
                    }
                }
                {
                    const __m256i lo_nib = _mm256_and_si256(s1, mask_0f);
                    const __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(s1, 4), mask_0f);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + off + 32u),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + off + 32u)),
                            _mm256_xor_si256(_mm256_shuffle_epi8(l0_lo, lo_nib), _mm256_shuffle_epi8(l0_hi, hi_nib))));
                    if (num_dst > 1u) {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + off + 32u),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + off + 32u)),
                                _mm256_xor_si256(_mm256_shuffle_epi8(l1_lo, lo_nib), _mm256_shuffle_epi8(l1_hi, hi_nib))));
                        if (num_dst > 2u) {
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + off + 32u),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + off + 32u)),
                                    _mm256_xor_si256(_mm256_shuffle_epi8(l2_lo, lo_nib), _mm256_shuffle_epi8(l2_hi, hi_nib))));
                            if (num_dst > 3u) {
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + off + 32u),
                                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + off + 32u)),
                                        _mm256_xor_si256(_mm256_shuffle_epi8(l3_lo, lo_nib), _mm256_shuffle_epi8(l3_hi, hi_nib))));
                            }
                        }
                    }
                }
            }
            for (; off + 32u <= slen; off += 32u) {
                __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fb[0] + off));
                for (uint32_t k = 1u; k < cnt; ++k) {
                    s = _mm256_xor_si256(s, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fb[k] + off)));
                }
                const __m256i lo_nib = _mm256_and_si256(s, mask_0f);
                const __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(s, 4), mask_0f);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + off)),
                        _mm256_xor_si256(_mm256_shuffle_epi8(l0_lo, lo_nib), _mm256_shuffle_epi8(l0_hi, hi_nib))));
                if (num_dst > 1u) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + off),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + off)),
                            _mm256_xor_si256(_mm256_shuffle_epi8(l1_lo, lo_nib), _mm256_shuffle_epi8(l1_hi, hi_nib))));
                    if (num_dst > 2u) {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + off),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + off)),
                                _mm256_xor_si256(_mm256_shuffle_epi8(l2_lo, lo_nib), _mm256_shuffle_epi8(l2_hi, hi_nib))));
                        if (num_dst > 3u) {
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + off),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + off)),
                                    _mm256_xor_si256(_mm256_shuffle_epi8(l3_lo, lo_nib), _mm256_shuffle_epi8(l3_hi, hi_nib))));
                        }
                    }
                }
            }
#elif defined(CHEETAH_PK_IMPL_SSSE3)
            const __m128i l0_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[qb[0]].lo));
            const __m128i l0_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[qb[0]].hi));
            const __m128i l1_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[qb[1]].lo));
            const __m128i l1_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[qb[1]].hi));
            const __m128i l2_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[qb[2]].lo));
            const __m128i l2_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[qb[2]].hi));
            const __m128i l3_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[qb[3]].lo));
            const __m128i l3_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[qb[3]].hi));
            const __m128i mask_0f = _mm_set1_epi8(0x0F);
            for (; off + 16u <= slen; off += 16u) {
                __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(fb[0] + off));
                for (uint32_t k = 1u; k < cnt; ++k) {
                    s = _mm_xor_si128(s, _mm_loadu_si128(reinterpret_cast<const __m128i*>(fb[k] + off)));
                }
                const __m128i lo_nib = _mm_and_si128(s, mask_0f);
                const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(s, 4), mask_0f);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + off),
                    _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d0 + off)),
                        _mm_xor_si128(_mm_shuffle_epi8(l0_lo, lo_nib), _mm_shuffle_epi8(l0_hi, hi_nib))));
                if (num_dst > 1u) {
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + off),
                        _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d1 + off)),
                            _mm_xor_si128(_mm_shuffle_epi8(l1_lo, lo_nib), _mm_shuffle_epi8(l1_hi, hi_nib))));
                    if (num_dst > 2u) {
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(d2 + off),
                            _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d2 + off)),
                                _mm_xor_si128(_mm_shuffle_epi8(l2_lo, lo_nib), _mm_shuffle_epi8(l2_hi, hi_nib))));
                        if (num_dst > 3u) {
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(d3 + off),
                                _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d3 + off)),
                                    _mm_xor_si128(_mm_shuffle_epi8(l3_lo, lo_nib), _mm_shuffle_epi8(l3_hi, hi_nib))));
                        }
                    }
                }
            }
#elif defined(CHEETAH_PK_IMPL_WASM_SIMD128)
            const v128_t l0_lo = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[qb[0]].lo));
            const v128_t l0_hi = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[qb[0]].hi));
            const v128_t l1_lo = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[qb[1]].lo));
            const v128_t l1_hi = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[qb[1]].hi));
            const v128_t l2_lo = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[qb[2]].lo));
            const v128_t l2_hi = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[qb[2]].hi));
            const v128_t l3_lo = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[qb[3]].lo));
            const v128_t l3_hi = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[qb[3]].hi));
            const v128_t mask_0f = wasm_i8x16_splat(0x0F);
            for (; off + 16u <= slen; off += 16u) {
                v128_t s = wasm_v128_load(static_cast<const void*>(fb[0] + off));
                for (uint32_t k = 1u; k < cnt; ++k) {
                    s = wasm_v128_xor(s, wasm_v128_load(static_cast<const void*>(fb[k] + off)));
                }
                const v128_t lo_nib = wasm_v128_and(s, mask_0f);
                const v128_t hi_nib = wasm_u8x16_shr(s, 4);
                wasm_v128_store(static_cast<void*>(d0 + off),
                    wasm_v128_xor(wasm_v128_load(static_cast<const void*>(d0 + off)),
                        wasm_v128_xor(wasm_i8x16_swizzle(l0_lo, lo_nib), wasm_i8x16_swizzle(l0_hi, hi_nib))));
                if (num_dst > 1u) {
                    wasm_v128_store(static_cast<void*>(d1 + off),
                        wasm_v128_xor(wasm_v128_load(static_cast<const void*>(d1 + off)),
                            wasm_v128_xor(wasm_i8x16_swizzle(l1_lo, lo_nib), wasm_i8x16_swizzle(l1_hi, hi_nib))));
                    if (num_dst > 2u) {
                        wasm_v128_store(static_cast<void*>(d2 + off),
                            wasm_v128_xor(wasm_v128_load(static_cast<const void*>(d2 + off)),
                                wasm_v128_xor(wasm_i8x16_swizzle(l2_lo, lo_nib), wasm_i8x16_swizzle(l2_hi, hi_nib))));
                        if (num_dst > 3u) {
                            wasm_v128_store(static_cast<void*>(d3 + off),
                                wasm_v128_xor(wasm_v128_load(static_cast<const void*>(d3 + off)),
                                    wasm_v128_xor(wasm_i8x16_swizzle(l3_lo, lo_nib), wasm_i8x16_swizzle(l3_hi, hi_nib))));
                        }
                    }
                }
            }
#elif defined(CHEETAH_PK_IMPL_NEON)
            const NeonTbl t0 = neon_load_lut(qb[0]);
            const NeonTbl t1 = neon_load_lut(qb[1]);
            const NeonTbl t2 = neon_load_lut(qb[2]);
            const NeonTbl t3 = neon_load_lut(qb[3]);
            const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
            for (; off + 16u <= slen; off += 16u) {
                uint8x16_t s = vld1q_u8(fb[0] + off);
                for (uint32_t k = 1u; k < cnt; ++k) s = veorq_u8(s, vld1q_u8(fb[k] + off));
                const uint8x16_t lo_nib = vandq_u8(s, mask_0f);
                const uint8x16_t hi_nib = vshrq_n_u8(s, 4);
                vst1q_u8(d0 + off, neon_gf_mul_xor_nibbles(vld1q_u8(d0 + off), lo_nib, hi_nib, t0));
                if (num_dst > 1u) {
                    vst1q_u8(d1 + off, neon_gf_mul_xor_nibbles(vld1q_u8(d1 + off), lo_nib, hi_nib, t1));
                    if (num_dst > 2u) {
                        vst1q_u8(d2 + off, neon_gf_mul_xor_nibbles(vld1q_u8(d2 + off), lo_nib, hi_nib, t2));
                        if (num_dst > 3u) {
                            vst1q_u8(d3 + off, neon_gf_mul_xor_nibbles(vld1q_u8(d3 + off), lo_nib, hi_nib, t3));
                        }
                    }
                }
            }
#endif
            for (; off < slen; ++off) {
                uint8_t s = fb[0][off];
                for (uint32_t k = 1u; k < cnt; ++k) s ^= fb[k][off];
                d0[off] ^= pk_gf256_mul(qb[0], s);
                if (num_dst > 1u) d1[off] ^= pk_gf256_mul(qb[1], s);
                if (num_dst > 2u) d2[off] ^= pk_gf256_mul(qb[2], s);
                if (num_dst > 3u) d3[off] ^= pk_gf256_mul(qb[3], s);
            }
        }
    }

template <typename Ops>
CHEETAH_NOINLINE void PortableKernelImpl<Ops>::quotient_strip_tower_planar(uint8_t* const dsts[4],
                                                             uint32_t num_dst,
                                                             const uint8_t* const* shards,
                                                             const uint32_t* dirty_slots,
                                                             const uint16_t dirty_off[4],
                                                             const uint16_t dirty_cnt[4],
                                                             const uint32_t* clean_slots,
                                                             const uint32_t* batch_off,
                                                             const uint8_t* batch_cnt,
                                                             const TowerTwiddle* q_tw_col4,
                                                             uint32_t num_batches,
                                                             size_t sub,
                                                             size_t slen) noexcept {
        if (num_dst == 0u || num_dst > 4u || slen == 0u) return;
        pk_fold_dirty_siblings(dsts, num_dst, shards, dirty_slots, dirty_off, dirty_cnt, sub, slen);

        uint8_t* dst_sub[4] = {
            dsts[0] + sub,
            (num_dst > 1u) ? (dsts[1] + sub) : nullptr,
            (num_dst > 2u) ? (dsts[2] + sub) : nullptr,
            (num_dst > 3u) ? (dsts[3] + sub) : nullptr,
        };

#if defined(__GNUC__) || defined(__clang__)
#define CHEETAH_PK_Q_OPAQUE(x) __asm__ volatile("" : "+r"(x))
#else
#define CHEETAH_PK_Q_OPAQUE(x) ((void)(x))
#endif

        for (uint32_t b = 0u; b < num_batches; ++b) {
            const uint32_t cnt = batch_cnt[b];
            if (cnt == 0u) continue;
            const uint32_t boff = batch_off[b];
            const uint8_t* fb[32];
            for (uint32_t k = 0u; k < cnt; ++k) fb[k] = shards[clean_slots[boff + k]] + sub;
            const TowerTwiddle* tw = q_tw_col4 + static_cast<size_t>(b) * 4u;

#if defined(CHEETAH_PK_IMPL_AVX512)
            const __m512i mask_0f = _mm512_set1_epi8(0x0F);
            size_t off = 0u;
            for (; off + 128u <= slen; off += 128u) {
                __m512i f0 = _mm512_loadu_si512(fb[0] + off);
                __m512i f1 = _mm512_loadu_si512(fb[0] + off + 64u);
                uint32_t k = 1u;
                for (; k + 1u < cnt; k += 2u) {
                    f0 = avx512_xor3(f0, _mm512_loadu_si512(fb[k] + off), _mm512_loadu_si512(fb[k + 1u] + off));
                    f1 = avx512_xor3(f1, _mm512_loadu_si512(fb[k] + off + 64u), _mm512_loadu_si512(fb[k + 1u] + off + 64u));
                }
                if (k < cnt) {
                    f0 = _mm512_xor_si512(f0, _mm512_loadu_si512(fb[k] + off));
                    f1 = _mm512_xor_si512(f1, _mm512_loadu_si512(fb[k] + off + 64u));
                }
                const __m512i xl = _mm512_shuffle_i64x2(f0, f1, 0x44);
                const __m512i xh = _mm512_shuffle_i64x2(f0, f1, 0xEE);
                const __m512i xs = _mm512_xor_si512(xl, xh);
                const __m512i xl_lo = _mm512_and_si512(xl, mask_0f);
                const __m512i xl_hi = _mm512_and_si512(_mm512_srli_epi16(xl, 4), mask_0f);
                const __m512i xh_lo = _mm512_and_si512(xh, mask_0f);
                const __m512i xh_hi = _mm512_and_si512(_mm512_srli_epi16(xh, 4), mask_0f);
                const __m512i xs_lo = _mm512_and_si512(xs, mask_0f);
                const __m512i xs_hi = _mm512_and_si512(_mm512_srli_epi16(xs, 4), mask_0f);
                const TowerTwiddle* twp = tw;
                CHEETAH_PK_Q_OPAQUE(twp);
                for (uint32_t ei = 0u; ei < num_dst; ++ei) {
                    const Avx512LutPair l0 = avx512_load_lut(kNibblePairTbl.entry, twp[ei].k0);
                    const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, twp[ei].k1);
                    const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, twp[ei].k2);
                    const __m512i p0 = _mm512_xor_si512(
                        _mm512_shuffle_epi8(l0.lo, xl_lo), _mm512_shuffle_epi8(l0.hi, xl_hi));
                    const __m512i rlo = avx512_xor3(p0,
                        _mm512_shuffle_epi8(l1.lo, xh_lo), _mm512_shuffle_epi8(l1.hi, xh_hi));
                    const __m512i rhi = avx512_xor3(p0,
                        _mm512_shuffle_epi8(l2.lo, xs_lo), _mm512_shuffle_epi8(l2.hi, xs_hi));
                    const __m512i o0 = _mm512_shuffle_i64x2(rlo, rhi, 0x44);
                    const __m512i o1 = _mm512_shuffle_i64x2(rlo, rhi, 0xEE);
                    uint8_t* dp = dst_sub[ei] + off;
                    _mm512_storeu_si512(dp, _mm512_xor_si512(_mm512_loadu_si512(dp), o0));
                    _mm512_storeu_si512(dp + 64u, _mm512_xor_si512(_mm512_loadu_si512(dp + 64u), o1));
                }
            }
            if (off + 64u <= slen) {
                alignas(64) uint8_t f_pkt[64];
                __m512i f = _mm512_loadu_si512(fb[0] + off);
                uint32_t k = 1u;
                for (; k + 1u < cnt; k += 2u) {
                    f = avx512_xor3(f, _mm512_loadu_si512(fb[k] + off), _mm512_loadu_si512(fb[k + 1u] + off));
                }
                if (k < cnt) f = _mm512_xor_si512(f, _mm512_loadu_si512(fb[k] + off));
                _mm512_store_si512(f_pkt, f);
                for (uint32_t ei = 0u; ei < num_dst; ++ei) {
                    tower_scale_xor_planar(dst_sub[ei] + off, f_pkt, tw[ei], 64u);
                }
            }
#elif defined(CHEETAH_PK_IMPL_AVX2)
            const __m256i mask_0f = _mm256_set1_epi8(0x0F);
            for (size_t off = 0u; off + 64u <= slen; off += 64u) {
                __m256i xl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fb[0] + off));
                __m256i xh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fb[0] + off + 32u));
                for (uint32_t k = 1u; k < cnt; ++k) {
                    xl = _mm256_xor_si256(xl, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fb[k] + off)));
                    xh = _mm256_xor_si256(xh, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fb[k] + off + 32u)));
                }
                const __m256i xs = _mm256_xor_si256(xl, xh);
                const __m256i xl_lo = _mm256_and_si256(xl, mask_0f);
                const __m256i xl_hi = _mm256_and_si256(_mm256_srli_epi16(xl, 4), mask_0f);
                const __m256i xh_lo = _mm256_and_si256(xh, mask_0f);
                const __m256i xh_hi = _mm256_and_si256(_mm256_srli_epi16(xh, 4), mask_0f);
                const __m256i xs_lo = _mm256_and_si256(xs, mask_0f);
                const __m256i xs_hi = _mm256_and_si256(_mm256_srli_epi16(xs, 4), mask_0f);
                const TowerTwiddle* twp = tw;
                CHEETAH_PK_Q_OPAQUE(twp);
                for (uint32_t ei = 0u; ei < num_dst; ++ei) {
                    uint8_t* dp = dst_sub[ei] + off;
                    const __m256i p0 = avx2_gf_mul_nibbles(xl_lo, xl_hi, twp[ei].k0);
                    const __m256i rlo = _mm256_xor_si256(p0, avx2_gf_mul_nibbles(xh_lo, xh_hi, twp[ei].k1));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), rlo));
                    const __m256i rhi = _mm256_xor_si256(p0, avx2_gf_mul_nibbles(xs_lo, xs_hi, twp[ei].k2));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + 32u),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 32u)), rhi));
                }
            }
#elif defined(CHEETAH_PK_IMPL_SSSE3)
            const __m128i mask_0f = _mm_set1_epi8(0x0F);
            for (size_t off = 0u; off + 64u <= slen; off += 64u) {
                for (size_t h = 0u; h < 32u; h += 16u) {
                    __m128i xl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(fb[0] + off + h));
                    __m128i xh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(fb[0] + off + 32u + h));
                    for (uint32_t k = 1u; k < cnt; ++k) {
                        xl = _mm_xor_si128(xl, _mm_loadu_si128(reinterpret_cast<const __m128i*>(fb[k] + off + h)));
                        xh = _mm_xor_si128(xh, _mm_loadu_si128(reinterpret_cast<const __m128i*>(fb[k] + off + 32u + h)));
                    }
                    const __m128i xs = _mm_xor_si128(xl, xh);
                    const __m128i xl_lo = _mm_and_si128(xl, mask_0f);
                    const __m128i xl_hi = _mm_and_si128(_mm_srli_epi16(xl, 4), mask_0f);
                    const __m128i xh_lo = _mm_and_si128(xh, mask_0f);
                    const __m128i xh_hi = _mm_and_si128(_mm_srli_epi16(xh, 4), mask_0f);
                    const __m128i xs_lo = _mm_and_si128(xs, mask_0f);
                    const __m128i xs_hi = _mm_and_si128(_mm_srli_epi16(xs, 4), mask_0f);
                    const TowerTwiddle* twp = tw;
                    CHEETAH_PK_Q_OPAQUE(twp);
                    for (uint32_t ei = 0u; ei < num_dst; ++ei) {
                        uint8_t* dp = dst_sub[ei] + off + h;
                        const __m128i p0 = ssse3_gf_mul_nibbles(xl_lo, xl_hi, twp[ei].k0);
                        const __m128i rlo = _mm_xor_si128(p0, ssse3_gf_mul_nibbles(xh_lo, xh_hi, twp[ei].k1));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp),
                            _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dp)), rlo));
                        const __m128i rhi = _mm_xor_si128(p0, ssse3_gf_mul_nibbles(xs_lo, xs_hi, twp[ei].k2));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 32u),
                            _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + 32u)), rhi));
                    }
                }
            }
#elif defined(CHEETAH_PK_IMPL_WASM_SIMD128)
            const v128_t mask_0f = wasm_i8x16_splat(0x0F);
            for (size_t off = 0u; off + 64u <= slen; off += 64u) {
                for (size_t h = 0u; h < 32u; h += 16u) {
                    v128_t xl = wasm_v128_load(static_cast<const void*>(fb[0] + off + h));
                    v128_t xh = wasm_v128_load(static_cast<const void*>(fb[0] + off + 32u + h));
                    for (uint32_t k = 1u; k < cnt; ++k) {
                        xl = wasm_v128_xor(xl, wasm_v128_load(static_cast<const void*>(fb[k] + off + h)));
                        xh = wasm_v128_xor(xh, wasm_v128_load(static_cast<const void*>(fb[k] + off + 32u + h)));
                    }
                    const v128_t xs = wasm_v128_xor(xl, xh);
                    const v128_t xl_lo = wasm_v128_and(xl, mask_0f);
                    const v128_t xl_hi = wasm_u8x16_shr(xl, 4);
                    const v128_t xh_lo = wasm_v128_and(xh, mask_0f);
                    const v128_t xh_hi = wasm_u8x16_shr(xh, 4);
                    const v128_t xs_lo = wasm_v128_and(xs, mask_0f);
                    const v128_t xs_hi = wasm_u8x16_shr(xs, 4);
                    for (uint32_t ei = 0u; ei < num_dst; ++ei) {
                        uint8_t* dp = dst_sub[ei] + off + h;
                        const v128_t p0 = wasm_simd128_gf_mul_nibbles(xl_lo, xl_hi, tw[ei].k0);
                        const v128_t rlo = wasm_v128_xor(p0, wasm_simd128_gf_mul_nibbles(xh_lo, xh_hi, tw[ei].k1));
                        wasm_v128_store(static_cast<void*>(dp),
                            wasm_v128_xor(wasm_v128_load(static_cast<const void*>(dp)), rlo));
                        const v128_t rhi = wasm_v128_xor(p0, wasm_simd128_gf_mul_nibbles(xs_lo, xs_hi, tw[ei].k2));
                        wasm_v128_store(static_cast<void*>(dp + 32u),
                            wasm_v128_xor(wasm_v128_load(static_cast<const void*>(dp + 32u)), rhi));
                    }
                }
            }
#elif defined(CHEETAH_PK_IMPL_NEON)
            const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
            for (size_t off = 0u; off + 64u <= slen; off += 64u) {
                for (size_t h = 0u; h < 32u; h += 16u) {
                    uint8x16_t xl = vld1q_u8(fb[0] + off + h);
                    uint8x16_t xh = vld1q_u8(fb[0] + off + 32u + h);
                    for (uint32_t k = 1u; k < cnt; ++k) {
                        xl = veorq_u8(xl, vld1q_u8(fb[k] + off + h));
                        xh = veorq_u8(xh, vld1q_u8(fb[k] + off + 32u + h));
                    }
                    const uint8x16_t xs = veorq_u8(xl, xh);
                    const uint8x16_t xl_lo = vandq_u8(xl, mask_0f);
                    const uint8x16_t xl_hi = vshrq_n_u8(xl, 4);
                    const uint8x16_t xh_lo = vandq_u8(xh, mask_0f);
                    const uint8x16_t xh_hi = vshrq_n_u8(xh, 4);
                    const uint8x16_t xs_lo = vandq_u8(xs, mask_0f);
                    const uint8x16_t xs_hi = vshrq_n_u8(xs, 4);
                    const TowerTwiddle* twp = tw;
                    CHEETAH_PK_Q_OPAQUE(twp);
                    for (uint32_t ei = 0u; ei < num_dst; ++ei) {
                        const NeonTbl t0 = neon_load_tbl(kSplitNibbleTbl.lo[twp[ei].k0], kSplitNibbleTbl.hi[twp[ei].k0]);
                        const NeonTbl t1 = neon_load_tbl(kSplitNibbleTbl.lo[twp[ei].k1], kSplitNibbleTbl.hi[twp[ei].k1]);
                        const NeonTbl t2 = neon_load_tbl(kSplitNibbleTbl.lo[twp[ei].k2], kSplitNibbleTbl.hi[twp[ei].k2]);
                        const uint8x16_t p0 = neon_gf_mul_nibbles(xl_lo, xl_hi, t0);
                        const uint8x16_t rlo = neon_gf_mul_xor_nibbles(p0, xh_lo, xh_hi, t1);
                        const uint8x16_t rhi = neon_gf_mul_xor_nibbles(p0, xs_lo, xs_hi, t2);
                        uint8_t* dp = dst_sub[ei] + off + h;
                        vst1q_u8(dp, veorq_u8(vld1q_u8(dp), rlo));
                        vst1q_u8(dp + 32u, veorq_u8(vld1q_u8(dp + 32u), rhi));
                    }
                }
            }
#else
            for (size_t off = 0u; off + 64u <= slen; off += 64u) {
                for (size_t j = 0u; j < 32u; ++j) {
                    uint8_t x0 = fb[0][off + j];
                    uint8_t x1 = fb[0][off + 32u + j];
                    for (uint32_t k = 1u; k < cnt; ++k) {
                        x0 ^= fb[k][off + j];
                        x1 ^= fb[k][off + 32u + j];
                    }
                    const uint8_t xs = static_cast<uint8_t>(x0 ^ x1);
                    for (uint32_t ei = 0u; ei < num_dst; ++ei) {
                        const uint8_t p0 = pk_gf256_mul(tw[ei].k0, x0);
                        dst_sub[ei][off + j] ^= static_cast<uint8_t>(p0 ^ pk_gf256_mul(tw[ei].k1, x1));
                        dst_sub[ei][off + 32u + j] ^= static_cast<uint8_t>(p0 ^ pk_gf256_mul(tw[ei].k2, xs));
                    }
                }
            }
#endif
        }
#undef CHEETAH_PK_Q_OPAQUE
    }

template <typename Ops>
CHEETAH_NOINLINE void PortableKernelImpl<Ops>::sec_r2_bfly_gf8(uint8_t* __restrict lo,
                                                 uint8_t* __restrict hi,
                                                 size_t len,
                                                 uint8_t tw,
                                                 bool inverse) noexcept {
        if (len == 0u) return;
        if (tw == 0u) {
            Ops::xor_buf(hi, lo, len);
            return;
        }
        if (!inverse) Ops::gf8_r2_fwd(lo, hi, len, tw);
        else          Ops::gf8_r2_inv(lo, hi, len, tw);
    }

template <typename Ops>
CHEETAH_NOINLINE void PortableKernelImpl<Ops>::sec_r2_bfly_gf16(uint8_t* __restrict lo,
                                                  uint8_t* __restrict hi,
                                                  size_t len,
                                                  uint16_t tw,
                                                  uint8_t alpha,
                                                  bool planar_altmap,
                                                  bool inverse) noexcept {
        if (len == 0u) return;
        if ((tw >> 8u) == 0u) {
            sec_r2_bfly_gf8(lo, hi, len, static_cast<uint8_t>(tw & 0xFFu), inverse);
            return;
        }
        if (!planar_altmap) {
            if (!inverse) {
                sec_scale_gf16(lo, hi, len, tw, alpha, false, true);
                Ops::xor_buf(hi, lo, len);
            } else {
                Ops::xor_buf(hi, lo, len);
                sec_scale_gf16(lo, hi, len, tw, alpha, false, true);
            }
            return;
        }
        const TowerTwiddle ttw = pk_make_twiddle(tw, alpha);
        if (!inverse) tower_r2_fwd_planar(lo, hi, ttw, len);
        else          tower_r2_inv_planar(lo, hi, ttw, len);
    }

template <typename Ops>
CHEETAH_NOINLINE_COLD void PortableKernelImpl<Ops>::gf16_matmul_tail_lt64_scalar(
        uint8_t* const* __restrict dsts,
        uint32_t num_dst,
        size_t dst_off,
        const uint8_t* const* __restrict srcs,
        uint32_t num_src,
        size_t src_off,
        const TowerTwiddle* __restrict row_major_tw,
        size_t tail_bytes,
        bool src_planar,
        bool dst_planar,
        bool xor_acc) noexcept {
        const size_t h = tail_bytes >> 1u;
        if (h == 0u) return;
        for (uint32_t r = 0u; r < num_dst; ++r) {
            const TowerTwiddle* mrow = row_major_tw + static_cast<size_t>(r) * num_src;
            uint8_t* dp = dsts[r] + dst_off;
            for (size_t s = 0u; s < h; ++s) {
                uint8_t a0 = 0u, a1 = 0u, a2 = 0u;
                for (uint32_t j = 0u; j < num_src; ++j) {
                    const uint8_t* sp = srcs[j] + src_off;
                    const uint8_t x0 = src_planar ? sp[s] : sp[2u * s];
                    const uint8_t x1 = src_planar ? sp[h + s] : sp[2u * s + 1u];
                    a0 ^= pk_gf256_mul(mrow[j].k0, x0);
                    a1 ^= pk_gf256_mul(mrow[j].k1, x1);
                    a2 ^= pk_gf256_mul(mrow[j].k2, static_cast<uint8_t>(x0 ^ x1));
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

template <typename Ops>
CHEETAH_NOINLINE_COLD void PortableKernelImpl<Ops>::gf16_matmul_simd_tail_cold(
        uint8_t* const* __restrict dsts,
        uint32_t num_dst,
        size_t dst_offset,
        const uint8_t* const* __restrict srcs,
        uint32_t num_src,
        size_t src_offset,
        const TowerTwiddle* __restrict row_major_tw,
        size_t len,
        bool src_planar,
        bool dst_planar,
        bool xor_acc) noexcept {
        if constexpr (Ops::kHasSimdGf16Matmul) {
            if (num_dst == 0u || len == 0u) return;
            if (num_src == 0u) {
                if (!xor_acc) {
                    for (uint32_t r = 0u; r < num_dst; ++r) {
                        std::memset(dsts[r] + dst_offset, 0, len);
                    }
                }
                return;
            }
            const size_t bulk = len & ~size_t{63u};
            const size_t tail = len & size_t{63u};
            if (bulk > 0u) {
                Ops::gf16_matmul(dsts, num_dst, dst_offset, srcs, num_src, src_offset,
                                 row_major_tw, bulk, src_planar, dst_planar, xor_acc);
            }
            if (tail >= 2u) {
                gf16_matmul_tail_lt64_scalar(dsts, num_dst, dst_offset + bulk,
                                             srcs, num_src, src_offset + bulk,
                                             row_major_tw, tail, src_planar, dst_planar, xor_acc);
            }
        }
    }

}  // namespace
