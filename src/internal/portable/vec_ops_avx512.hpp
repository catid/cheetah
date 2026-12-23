#pragma once

// Pure x86 Plain AVX-512F/BW/VL VecOps (64B vpshufb split-nibble LUT + vpternlogq 0x96).
// Compiled with -mavx2 -mavx512f -mavx512bw -mavx512vl -mno-gfni -mno-bmi -mno-bmi2
// -mno-popcnt -mno-avx512dq -mno-avx512cd -mno-avx512vbmi -mno-avx512vbmi2.
// Targets Skylake-X, Cascade Lake, Cooper Lake, and all AVX-512F/BW/VL CPUs WITHOUT GFNI.
// Zero GFNI, zero VBMI/DQ/CD, zero BMI/BMI2/POPCNT, zero STL, zero COMDAT.

#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512VL__)
# error "vec_ops_avx512.hpp requires AVX-512F + AVX-512BW + AVX-512VL"
#endif
#if defined(__GFNI__) || defined(__AVX512VBMI__) || defined(__AVX512VBMI2__)
# error "vec_ops_avx512.hpp forbids GFNI and AVX512VBMI/VBMI2"
#endif

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "cheetah_compiler.hpp"
#include "core/gf65536_tower.hpp"
#include "split_nibble_tables.hpp"

#if defined(__GNUC__) || defined(__clang__)
# define CHEETAH_AVX512_LAMBDA_INLINE __attribute__((always_inline))
#else
# define CHEETAH_AVX512_LAMBDA_INLINE
#endif

namespace {

template <uint32_t V>
struct Avx512Idx {
    static constexpr uint32_t value = V;
};

template <uint32_t I, uint32_t N, typename Fn>
CHEETAH_FORCE_INLINE void avx512_unroll(Fn&& fn) noexcept {
    if constexpr (I < N) {
        fn(Avx512Idx<I>{});
        avx512_unroll<I + 1u, N>(fn);
    }
}

template <typename T>
CHEETAH_FORCE_INLINE const T* avx512_pin_ptr(const T* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(p));
#endif
    return p;
}

struct Avx512LutPair {
    __m512i lo;
    __m512i hi;
};

struct Avx512LutPair256 {
    __m256i lo;
    __m256i hi;
};

struct Avx512LutPair128 {
    __m128i lo;
    __m128i hi;
};

struct Avx512Tw16Bytes {
    uint8_t k0;
    uint8_t k1;
    uint8_t k2;
};

struct Avx512Tw32Bytes {
    uint8_t k[9];
};

CHEETAH_FORCE_INLINE Avx512Tw32Bytes avx512_tw32_to_bytes(
    const cheetah_core::Tower32Twiddle& tw) noexcept {
    using cheetah_core::Twiddle32Kind;
    switch (tw.kind) {
        case Twiddle32Kind::Zero:
            return Avx512Tw32Bytes{{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};
        case Twiddle32Kind::One:
            return Avx512Tw32Bytes{{1u, 0u, 1u, 0u, 0u, 0u, 1u, 0u, 1u}};
        case Twiddle32Kind::GF256: {
            const uint8_t c = tw.m0.k0;
            return Avx512Tw32Bytes{{c, 0u, c, 0u, 0u, 0u, c, 0u, c}};
        }
        case Twiddle32Kind::GF65536:
            return Avx512Tw32Bytes{{tw.m0.k0, tw.m0.k1, tw.m0.k2,
                                    0u, 0u, 0u,
                                    tw.m0.k0, tw.m0.k1, tw.m0.k2}};
        case Twiddle32Kind::ImaginaryV:
            return Avx512Tw32Bytes{{0u, 0u, 0u,
                                    tw.m1.k0, tw.m1.k1, tw.m1.k2,
                                    tw.m2.k0, tw.m2.k1, tw.m2.k2}};
        case Twiddle32Kind::DiagonalV:
            return Avx512Tw32Bytes{{tw.m0.k0, tw.m0.k1, tw.m0.k2,
                                    tw.m1.k0, tw.m1.k1, tw.m1.k2,
                                    0u, 0u, 0u}};
        case Twiddle32Kind::General32:
        default:
            return Avx512Tw32Bytes{{tw.m0.k0, tw.m0.k1, tw.m0.k2,
                                    tw.m1.k0, tw.m1.k1, tw.m1.k2,
                                    tw.m2.k0, tw.m2.k1, tw.m2.k2}};
    }
}

CHEETAH_FORCE_INLINE __m512i avx512_xor3(__m512i a, __m512i b, __m512i c) noexcept {
    // Use epi64 (V8DI -> vpternlogq, strictly AVX512F) to match __m512i V8DI mode on GCC
    // and avoid cross-mode V8DI<->V16SI register copies/spills in multi-row loops.
    return _mm512_ternarylogic_epi64(a, b, c, 0x96);
}

CHEETAH_FORCE_INLINE __m256i avx512_xor3_256(__m256i a, __m256i b, __m256i c) noexcept {
    return _mm256_ternarylogic_epi64(a, b, c, 0x96);
}

CHEETAH_FORCE_INLINE __m128i avx512_xor3_128(__m128i a, __m128i b, __m128i c) noexcept {
    return _mm_ternarylogic_epi64(a, b, c, 0x96);
}

CHEETAH_FORCE_INLINE __m512i avx512_broadcast_16B(const uint8_t* ptr) noexcept {
    return _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)));
}

CHEETAH_FORCE_INLINE __m256i avx512_broadcast_16B_256(const uint8_t* ptr) noexcept {
    return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)));
}

CHEETAH_FORCE_INLINE Avx512LutPair avx512_load_lut(const NibblePair* tbl, uint8_t c) noexcept {
    const NibblePair* e = &tbl[c];
    return Avx512LutPair{
        _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(e->lo))),
        _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(e->hi))),
    };
}

CHEETAH_FORCE_INLINE Avx512LutPair256 avx512_load_lut_256(const NibblePair* tbl, uint8_t c) noexcept {
    const NibblePair* e = &tbl[c];
    return Avx512LutPair256{
        _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(e->lo))),
        _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(e->hi))),
    };
}

CHEETAH_FORCE_INLINE Avx512LutPair128 avx512_load_lut_128(const NibblePair* tbl, uint8_t c) noexcept {
    const NibblePair* e = &tbl[c];
    return Avx512LutPair128{
        _mm_load_si128(reinterpret_cast<const __m128i*>(e->lo)),
        _mm_load_si128(reinterpret_cast<const __m128i*>(e->hi)),
    };
}

CHEETAH_FORCE_INLINE __m512i avx512_gf_mul_nib(__m512i lo_nib, __m512i hi_nib,
                                               Avx512LutPair lut) noexcept {
    return _mm512_xor_si512(_mm512_shuffle_epi8(lut.lo, lo_nib),
                            _mm512_shuffle_epi8(lut.hi, hi_nib));
}

CHEETAH_FORCE_INLINE __m512i avx512_gf_mac_nib(__m512i acc, __m512i lo_nib, __m512i hi_nib,
                                               Avx512LutPair lut) noexcept {
    return avx512_xor3(acc, _mm512_shuffle_epi8(lut.lo, lo_nib),
                       _mm512_shuffle_epi8(lut.hi, hi_nib));
}

CHEETAH_FORCE_INLINE __m256i avx512_gf_mul_nib_256(__m256i lo_nib, __m256i hi_nib,
                                                   Avx512LutPair256 lut) noexcept {
    return _mm256_xor_si256(_mm256_shuffle_epi8(lut.lo, lo_nib),
                            _mm256_shuffle_epi8(lut.hi, hi_nib));
}

CHEETAH_FORCE_INLINE __m256i avx512_gf_mac_nib_256(__m256i acc, __m256i lo_nib, __m256i hi_nib,
                                                   Avx512LutPair256 lut) noexcept {
    return avx512_xor3_256(acc, _mm256_shuffle_epi8(lut.lo, lo_nib),
                           _mm256_shuffle_epi8(lut.hi, hi_nib));
}

CHEETAH_FORCE_INLINE __m128i avx512_gf_mul_nib_128(__m128i lo_nib, __m128i hi_nib,
                                                   Avx512LutPair128 lut) noexcept {
    return _mm_xor_si128(_mm_shuffle_epi8(lut.lo, lo_nib),
                         _mm_shuffle_epi8(lut.hi, hi_nib));
}

CHEETAH_FORCE_INLINE __m128i avx512_gf_mac_nib_128(__m128i acc, __m128i lo_nib, __m128i hi_nib,
                                                   Avx512LutPair128 lut) noexcept {
    return avx512_xor3_128(acc, _mm_shuffle_epi8(lut.lo, lo_nib),
                           _mm_shuffle_epi8(lut.hi, hi_nib));
}

CHEETAH_FORCE_INLINE __m512i avx512_gf_mul_vec(
    __m512i x, __m512i lo_tbl, __m512i hi_tbl, __m512i mask_0f) noexcept {
    const __m512i lo_nib = _mm512_and_si512(x, mask_0f);
    const __m512i hi_nib = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
    return _mm512_xor_si512(_mm512_shuffle_epi8(lo_tbl, lo_nib),
                            _mm512_shuffle_epi8(hi_tbl, hi_nib));
}

CHEETAH_FORCE_INLINE __m512i avx512_gf_mac_vec(
    __m512i acc, __m512i x, __m512i lo_tbl, __m512i hi_tbl, __m512i mask_0f) noexcept {
    const __m512i lo_nib = _mm512_and_si512(x, mask_0f);
    const __m512i hi_nib = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
    return avx512_xor3(acc, _mm512_shuffle_epi8(lo_tbl, lo_nib),
                       _mm512_shuffle_epi8(hi_tbl, hi_nib));
}

CHEETAH_FORCE_INLINE __m256i avx512_gf_mul_vec_256(
    __m256i x, __m256i lo_tbl, __m256i hi_tbl, __m256i mask_0f) noexcept {
    const __m256i lo_nib = _mm256_and_si256(x, mask_0f);
    const __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
    return _mm256_xor_si256(_mm256_shuffle_epi8(lo_tbl, lo_nib),
                            _mm256_shuffle_epi8(hi_tbl, hi_nib));
}

CHEETAH_FORCE_INLINE __m256i avx512_gf_mac_vec_256(
    __m256i acc, __m256i x, __m256i lo_tbl, __m256i hi_tbl, __m256i mask_0f) noexcept {
    const __m256i lo_nib = _mm256_and_si256(x, mask_0f);
    const __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
    return avx512_xor3_256(acc, _mm256_shuffle_epi8(lo_tbl, lo_nib),
                           _mm256_shuffle_epi8(hi_tbl, hi_nib));
}

// 2-instruction 64B GF(2^16) deinterleave / interleave constants (strictly AVX512F + AVX512BW).
alignas(64) static constexpr uint8_t kAvx512DeinterleaveShuf[64] = {
    0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
    0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
    0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
    0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
};

alignas(64) static constexpr uint8_t kAvx512InterleaveShuf[64] = {
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
};

alignas(64) static constexpr int64_t kAvx512DeinterleavePermQ[8] = {0, 2, 4, 6, 1, 3, 5, 7};
alignas(64) static constexpr int64_t kAvx512InterleavePermQ[8] = {0, 4, 1, 5, 2, 6, 3, 7};

alignas(64) static constexpr uint8_t kAvx512FwhtShuf64[64] = {
    0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
    0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
    0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
    0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
};

CHEETAH_FORCE_INLINE __m512i avx512_deinterleave_pkt(__m512i v, __m512i shuf, __m512i perm) noexcept {
    return _mm512_permutexvar_epi64(perm, _mm512_shuffle_epi8(v, shuf));
}

CHEETAH_FORCE_INLINE __m512i avx512_interleave_pkt(__m512i v, __m512i perm, __m512i shuf) noexcept {
    return _mm512_shuffle_epi8(_mm512_permutexvar_epi64(perm, v), shuf);
}

// Dynamic variable x variable GF(2^8) multiply over 0x11D (64B ZMM, strictly AVX512F+BW, 0 GFNI).
CHEETAH_FORCE_INLINE __m512i avx512_gf8_mul_dyn(__m512i a, __m512i b) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i poly = _mm512_set1_epi8(0x1D);
    __m512i p = _mm512_maskz_mov_epi8(_mm512_cmpgt_epi8_mask(zero, b), a);
    for (int bit = 6; bit >= 0; --bit) {
        b = _mm512_add_epi8(b, b);
        const __mmask64 hi_p = _mm512_cmpgt_epi8_mask(zero, p);
        const __mmask64 hi_b = _mm512_cmpgt_epi8_mask(zero, b);
        p = avx512_xor3(_mm512_add_epi8(p, p),
                        _mm512_maskz_mov_epi8(hi_p, poly),
                        _mm512_maskz_mov_epi8(hi_b, a));
    }
    return p;
}

CHEETAH_FORCE_INLINE __m256i avx512_gf8_mul_dyn_256(__m256i a, __m256i b) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i poly = _mm256_set1_epi8(0x1D);
    __m256i p = _mm256_maskz_mov_epi8(_mm256_cmpgt_epi8_mask(zero, b), a);
    for (int bit = 6; bit >= 0; --bit) {
        b = _mm256_add_epi8(b, b);
        const __mmask32 hi_p = _mm256_cmpgt_epi8_mask(zero, p);
        const __mmask32 hi_b = _mm256_cmpgt_epi8_mask(zero, b);
        p = avx512_xor3_256(_mm256_add_epi8(p, p),
                            _mm256_maskz_mov_epi8(hi_p, poly),
                            _mm256_maskz_mov_epi8(hi_b, a));
    }
    return p;
}

CHEETAH_FORCE_INLINE __m128i avx512_gf8_mul_dyn_128(__m128i a, __m128i b) noexcept {
    const __m128i zero = _mm_setzero_si128();
    const __m128i poly = _mm_set1_epi8(0x1D);
    __m128i p = _mm_maskz_mov_epi8(_mm_cmpgt_epi8_mask(zero, b), a);
    for (int bit = 6; bit >= 0; --bit) {
        b = _mm_add_epi8(b, b);
        const __mmask16 hi_p = _mm_cmpgt_epi8_mask(zero, p);
        const __mmask16 hi_b = _mm_cmpgt_epi8_mask(zero, b);
        p = avx512_xor3_128(_mm_add_epi8(p, p),
                            _mm_maskz_mov_epi8(hi_p, poly),
                            _mm_maskz_mov_epi8(hi_b, a));
    }
    return p;
}

// ============================================================================
// Serval 3-Pass GF(2^16) accum_col (25/32 ZMMs for NR=8, 0 spills on GCC & Clang)
// ============================================================================

template <uint32_t NR>
CHEETAH_FORCE_INLINE void avx512_matmul_gf16_accum_col(__m512i v0,
                                                       __m512i v1,
                                                       const NibblePair* tbl,
                                                       const Avx512Tw16Bytes* cj,
                                                       __m512i mask_0f,
                                                       __m512i (&a0)[NR],
                                                       __m512i (&a1)[NR]) noexcept {
    {
        const __m512i lo0 = _mm512_and_si512(v0, mask_0f);
        const __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(v0, 4), mask_0f);
        avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            const Avx512LutPair l0 = avx512_load_lut(tbl, cj[r].k0);
            const __m512i p0_lo = _mm512_shuffle_epi8(l0.lo, lo0);
            const __m512i p0_hi = _mm512_shuffle_epi8(l0.hi, hi0);
            a0[r] = avx512_xor3(a0[r], p0_lo, p0_hi);
            a1[r] = avx512_xor3(a1[r], p0_lo, p0_hi);
        });
    }
    {
        const __m512i lo1 = _mm512_and_si512(v1, mask_0f);
        const __m512i hi1 = _mm512_and_si512(_mm512_srli_epi16(v1, 4), mask_0f);
        avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            a0[r] = avx512_gf_mac_nib(a0[r], lo1, hi1, avx512_load_lut(tbl, cj[r].k1));
        });
    }
    {
        const __m512i vs = _mm512_xor_si512(v0, v1);
        const __m512i los = _mm512_and_si512(vs, mask_0f);
        const __m512i his = _mm512_and_si512(_mm512_srli_epi16(vs, 4), mask_0f);
        avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            a1[r] = avx512_gf_mac_nib(a1[r], los, his, avx512_load_lut(tbl, cj[r].k2));
        });
    }
}

template <uint32_t NR>
CHEETAH_FORCE_INLINE void avx512_matmul_gf16_accum_col_256(__m256i v0,
                                                           __m256i v1,
                                                           const NibblePair* tbl,
                                                           const Avx512Tw16Bytes* cj,
                                                           __m256i mask_0f,
                                                           __m256i (&a0)[NR],
                                                           __m256i (&a1)[NR]) noexcept {
    {
        const __m256i lo0 = _mm256_and_si256(v0, mask_0f);
        const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask_0f);
        avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            const Avx512LutPair256 l0 = avx512_load_lut_256(tbl, cj[r].k0);
            const __m256i p0_lo = _mm256_shuffle_epi8(l0.lo, lo0);
            const __m256i p0_hi = _mm256_shuffle_epi8(l0.hi, hi0);
            a0[r] = avx512_xor3_256(a0[r], p0_lo, p0_hi);
            a1[r] = avx512_xor3_256(a1[r], p0_lo, p0_hi);
        });
    }
    {
        const __m256i lo1 = _mm256_and_si256(v1, mask_0f);
        const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(v1, 4), mask_0f);
        avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            a0[r] = avx512_gf_mac_nib_256(a0[r], lo1, hi1, avx512_load_lut_256(tbl, cj[r].k1));
        });
    }
    {
        const __m256i vs = _mm256_xor_si256(v0, v1);
        const __m256i los = _mm256_and_si256(vs, mask_0f);
        const __m256i his = _mm256_and_si256(_mm256_srli_epi16(vs, 4), mask_0f);
        avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            a1[r] = avx512_gf_mac_nib_256(a1[r], los, his, avx512_load_lut_256(tbl, cj[r].k2));
        });
    }
}

// ============================================================================
// Serval 3-Phase Karatsuba GF(2^32) accum_col (27/32 ZMMs for NR=3, 0 spills)
// ============================================================================

template <uint32_t NR>
CHEETAH_FORCE_INLINE void avx512_matmul_gf32_accum_col(__m512i v0,
                                                       __m512i v1,
                                                       __m512i v2,
                                                       __m512i v3,
                                                       const NibblePair* tbl,
                                                       const Avx512Tw32Bytes* cj,
                                                       __m512i mask_0f,
                                                       __m512i (&a0)[NR],
                                                       __m512i (&a1)[NR],
                                                       __m512i (&a2)[NR],
                                                       __m512i (&a3)[NR]) noexcept {
    __m512i lo0 = _mm512_and_si512(v0, mask_0f);
    __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(v0, 4), mask_0f);
    __m512i lo1 = _mm512_and_si512(v1, mask_0f);
    __m512i hi1 = _mm512_and_si512(_mm512_srli_epi16(v1, 4), mask_0f);
    // Phase 1: (v0, v1) * m0 -> all 4 planes
    {
        const __m512i lo01 = _mm512_xor_si512(lo0, lo1);
        const __m512i hi01 = _mm512_xor_si512(hi0, hi1);
        avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            const uint8_t* tk = cj[r].k;
            const __m512i q0 = avx512_gf_mul_nib(lo0, hi0, avx512_load_lut(tbl, tk[0]));
            const __m512i t0 = avx512_gf_mac_nib(q0, lo1, hi1, avx512_load_lut(tbl, tk[1]));
            a0[r] = _mm512_xor_si512(a0[r], t0);
            a2[r] = _mm512_xor_si512(a2[r], t0);
            const __m512i t1 = avx512_gf_mac_nib(q0, lo01, hi01, avx512_load_lut(tbl, tk[2]));
            a1[r] = _mm512_xor_si512(a1[r], t1);
            a3[r] = _mm512_xor_si512(a3[r], t1);
        });
    }
    // Phase 2: (v2, v3) * m1 -> (a0, a1)
    {
        const __m512i lo2 = _mm512_and_si512(v2, mask_0f);
        const __m512i hi2 = _mm512_and_si512(_mm512_srli_epi16(v2, 4), mask_0f);
        const __m512i lo3 = _mm512_and_si512(v3, mask_0f);
        const __m512i hi3 = _mm512_and_si512(_mm512_srli_epi16(v3, 4), mask_0f);
        const __m512i lo23 = _mm512_xor_si512(lo2, lo3);
        const __m512i hi23 = _mm512_xor_si512(hi2, hi3);
        avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            const uint8_t* tk = cj[r].k;
            const Avx512LutPair l3 = avx512_load_lut(tbl, tk[3]);
            const __m512i p_lo = _mm512_shuffle_epi8(l3.lo, lo2);
            const __m512i p_hi = _mm512_shuffle_epi8(l3.hi, hi2);
            a0[r] = avx512_xor3(a0[r], p_lo, p_hi);
            a1[r] = avx512_xor3(a1[r], p_lo, p_hi);
            a0[r] = avx512_gf_mac_nib(a0[r], lo3, hi3, avx512_load_lut(tbl, tk[4]));
            a1[r] = avx512_gf_mac_nib(a1[r], lo23, hi23, avx512_load_lut(tbl, tk[5]));
        });
    }
    // Phase 3: (v0^v2, v1^v3) * m2 -> (a2, a3)
    {
        const __m512i u0 = _mm512_xor_si512(v0, v2);
        const __m512i u1 = _mm512_xor_si512(v1, v3);
        lo0 = _mm512_and_si512(u0, mask_0f);
        hi0 = _mm512_and_si512(_mm512_srli_epi16(u0, 4), mask_0f);
        lo1 = _mm512_and_si512(u1, mask_0f);
        hi1 = _mm512_and_si512(_mm512_srli_epi16(u1, 4), mask_0f);
        const __m512i lou01 = _mm512_xor_si512(lo0, lo1);
        const __m512i hiu01 = _mm512_xor_si512(hi0, hi1);
        avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            const uint8_t* tk = cj[r].k;
            const Avx512LutPair l6 = avx512_load_lut(tbl, tk[6]);
            const __m512i p_lo = _mm512_shuffle_epi8(l6.lo, lo0);
            const __m512i p_hi = _mm512_shuffle_epi8(l6.hi, hi0);
            a2[r] = avx512_xor3(a2[r], p_lo, p_hi);
            a3[r] = avx512_xor3(a3[r], p_lo, p_hi);
            a2[r] = avx512_gf_mac_nib(a2[r], lo1, hi1, avx512_load_lut(tbl, tk[7]));
            a3[r] = avx512_gf_mac_nib(a3[r], lou01, hiu01, avx512_load_lut(tbl, tk[8]));
        });
    }
}

template <uint32_t NR>
CHEETAH_FORCE_INLINE void avx512_matmul_gf32_accum_col_256(__m256i v0,
                                                           __m256i v1,
                                                           __m256i v2,
                                                           __m256i v3,
                                                           const NibblePair* tbl,
                                                           const Avx512Tw32Bytes* cj,
                                                           __m256i mask_0f,
                                                           __m256i (&a0)[NR],
                                                           __m256i (&a1)[NR],
                                                           __m256i (&a2)[NR],
                                                           __m256i (&a3)[NR]) noexcept {
    __m256i lo0 = _mm256_and_si256(v0, mask_0f);
    __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask_0f);
    __m256i lo1 = _mm256_and_si256(v1, mask_0f);
    __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(v1, 4), mask_0f);
    {
        const __m256i lo01 = _mm256_xor_si256(lo0, lo1);
        const __m256i hi01 = _mm256_xor_si256(hi0, hi1);
        avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            const uint8_t* tk = cj[r].k;
            const __m256i q0 = avx512_gf_mul_nib_256(lo0, hi0, avx512_load_lut_256(tbl, tk[0]));
            const __m256i t0 = avx512_gf_mac_nib_256(q0, lo1, hi1, avx512_load_lut_256(tbl, tk[1]));
            a0[r] = _mm256_xor_si256(a0[r], t0);
            a2[r] = _mm256_xor_si256(a2[r], t0);
            const __m256i t1 = avx512_gf_mac_nib_256(q0, lo01, hi01, avx512_load_lut_256(tbl, tk[2]));
            a1[r] = _mm256_xor_si256(a1[r], t1);
            a3[r] = _mm256_xor_si256(a3[r], t1);
        });
    }
    {
        const __m256i lo2 = _mm256_and_si256(v2, mask_0f);
        const __m256i hi2 = _mm256_and_si256(_mm256_srli_epi16(v2, 4), mask_0f);
        const __m256i lo3 = _mm256_and_si256(v3, mask_0f);
        const __m256i hi3 = _mm256_and_si256(_mm256_srli_epi16(v3, 4), mask_0f);
        const __m256i lo23 = _mm256_xor_si256(lo2, lo3);
        const __m256i hi23 = _mm256_xor_si256(hi2, hi3);
        avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            const uint8_t* tk = cj[r].k;
            const Avx512LutPair256 l3 = avx512_load_lut_256(tbl, tk[3]);
            const __m256i p_lo = _mm256_shuffle_epi8(l3.lo, lo2);
            const __m256i p_hi = _mm256_shuffle_epi8(l3.hi, hi2);
            a0[r] = avx512_xor3_256(a0[r], p_lo, p_hi);
            a1[r] = avx512_xor3_256(a1[r], p_lo, p_hi);
            a0[r] = avx512_gf_mac_nib_256(a0[r], lo3, hi3, avx512_load_lut_256(tbl, tk[4]));
            a1[r] = avx512_gf_mac_nib_256(a1[r], lo23, hi23, avx512_load_lut_256(tbl, tk[5]));
        });
    }
    {
        const __m256i u0 = _mm256_xor_si256(v0, v2);
        const __m256i u1 = _mm256_xor_si256(v1, v3);
        lo0 = _mm256_and_si256(u0, mask_0f);
        hi0 = _mm256_and_si256(_mm256_srli_epi16(u0, 4), mask_0f);
        lo1 = _mm256_and_si256(u1, mask_0f);
        hi1 = _mm256_and_si256(_mm256_srli_epi16(u1, 4), mask_0f);
        const __m256i lou01 = _mm256_xor_si256(lo0, lo1);
        const __m256i hiu01 = _mm256_xor_si256(hi0, hi1);
        avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            const uint8_t* tk = cj[r].k;
            const Avx512LutPair256 l6 = avx512_load_lut_256(tbl, tk[6]);
            const __m256i p_lo = _mm256_shuffle_epi8(l6.lo, lo0);
            const __m256i p_hi = _mm256_shuffle_epi8(l6.hi, hi0);
            a2[r] = avx512_xor3_256(a2[r], p_lo, p_hi);
            a3[r] = avx512_xor3_256(a3[r], p_lo, p_hi);
            a2[r] = avx512_gf_mac_nib_256(a2[r], lo1, hi1, avx512_load_lut_256(tbl, tk[7]));
            a3[r] = avx512_gf_mac_nib_256(a3[r], lou01, hiu01, avx512_load_lut_256(tbl, tk[8]));
        });
    }
}

template <uint32_t NR>
CHEETAH_FORCE_INLINE void avx512_matmul_gf32_accum_col_128(__m128i v0,
                                                           __m128i v1,
                                                           __m128i v2,
                                                           __m128i v3,
                                                           const NibblePair* tbl,
                                                           const Avx512Tw32Bytes* cj,
                                                           __m128i mask_0f,
                                                           __m128i (&a0)[NR],
                                                           __m128i (&a1)[NR],
                                                           __m128i (&a2)[NR],
                                                           __m128i (&a3)[NR]) noexcept {
    __m128i lo0 = _mm_and_si128(v0, mask_0f);
    __m128i hi0 = _mm_and_si128(_mm_srli_epi16(v0, 4), mask_0f);
    __m128i lo1 = _mm_and_si128(v1, mask_0f);
    __m128i hi1 = _mm_and_si128(_mm_srli_epi16(v1, 4), mask_0f);
    {
        const __m128i lo01 = _mm_xor_si128(lo0, lo1);
        const __m128i hi01 = _mm_xor_si128(hi0, hi1);
        avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            const uint8_t* tk = cj[r].k;
            const __m128i q0 = avx512_gf_mul_nib_128(lo0, hi0, avx512_load_lut_128(tbl, tk[0]));
            const __m128i t0 = avx512_gf_mac_nib_128(q0, lo1, hi1, avx512_load_lut_128(tbl, tk[1]));
            a0[r] = _mm_xor_si128(a0[r], t0);
            a2[r] = _mm_xor_si128(a2[r], t0);
            const __m128i t1 = avx512_gf_mac_nib_128(q0, lo01, hi01, avx512_load_lut_128(tbl, tk[2]));
            a1[r] = _mm_xor_si128(a1[r], t1);
            a3[r] = _mm_xor_si128(a3[r], t1);
        });
    }
    {
        const __m128i lo2 = _mm_and_si128(v2, mask_0f);
        const __m128i hi2 = _mm_and_si128(_mm_srli_epi16(v2, 4), mask_0f);
        const __m128i lo3 = _mm_and_si128(v3, mask_0f);
        const __m128i hi3 = _mm_and_si128(_mm_srli_epi16(v3, 4), mask_0f);
        const __m128i lo23 = _mm_xor_si128(lo2, lo3);
        const __m128i hi23 = _mm_xor_si128(hi2, hi3);
        avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            const uint8_t* tk = cj[r].k;
            const Avx512LutPair128 l3 = avx512_load_lut_128(tbl, tk[3]);
            const __m128i p_lo = _mm_shuffle_epi8(l3.lo, lo2);
            const __m128i p_hi = _mm_shuffle_epi8(l3.hi, hi2);
            a0[r] = avx512_xor3_128(a0[r], p_lo, p_hi);
            a1[r] = avx512_xor3_128(a1[r], p_lo, p_hi);
            a0[r] = avx512_gf_mac_nib_128(a0[r], lo3, hi3, avx512_load_lut_128(tbl, tk[4]));
            a1[r] = avx512_gf_mac_nib_128(a1[r], lo23, hi23, avx512_load_lut_128(tbl, tk[5]));
        });
    }
    {
        const __m128i u0 = _mm_xor_si128(v0, v2);
        const __m128i u1 = _mm_xor_si128(v1, v3);
        lo0 = _mm_and_si128(u0, mask_0f);
        hi0 = _mm_and_si128(_mm_srli_epi16(u0, 4), mask_0f);
        lo1 = _mm_and_si128(u1, mask_0f);
        hi1 = _mm_and_si128(_mm_srli_epi16(u1, 4), mask_0f);
        const __m128i lou01 = _mm_xor_si128(lo0, lo1);
        const __m128i hiu01 = _mm_xor_si128(hi0, hi1);
        avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            const uint8_t* tk = cj[r].k;
            const Avx512LutPair128 l6 = avx512_load_lut_128(tbl, tk[6]);
            const __m128i p_lo = _mm_shuffle_epi8(l6.lo, lo0);
            const __m128i p_hi = _mm_shuffle_epi8(l6.hi, hi0);
            a2[r] = avx512_xor3_128(a2[r], p_lo, p_hi);
            a3[r] = avx512_xor3_128(a3[r], p_lo, p_hi);
            a2[r] = avx512_gf_mac_nib_128(a2[r], lo1, hi1, avx512_load_lut_128(tbl, tk[7]));
            a3[r] = avx512_gf_mac_nib_128(a3[r], lou01, hiu01, avx512_load_lut_128(tbl, tk[8]));
        });
    }
}

// ============================================================================
// Exact Mod-65535 FWHT Helpers (Strictly AVX-512F + BW + VL, Zero GFNI/DQ)
// ============================================================================

CHEETAH_FORCE_INLINE __m128i avx512_canon_mod65535_128(__m128i v, __m128i all_ones) noexcept {
    return _mm_maskz_mov_epi16(_mm_cmpneq_epi16_mask(v, all_ones), v);
}

CHEETAH_FORCE_INLINE void avx512_fwht_bfly_128(__m128i& a, __m128i& b,
                                               __m128i all_ones, __m128i one) noexcept {
    const __m128i s = _mm_add_epi16(a, b);
    const __mmask8 ge = _mm_cmpeq_epi16_mask(_mm_adds_epu16(a, b), all_ones);
    const __m128i add_out = _mm_mask_add_epi16(s, ge, s, one);
    const __m128i d = _mm_sub_epi16(a, b);
    const __mmask8 lt = _mm_cmplt_epu16_mask(a, b);
    const __m128i sub_out = _mm_mask_sub_epi16(d, lt, d, one);
    a = add_out;
    b = sub_out;
}

CHEETAH_FORCE_INLINE __m256i avx512_canon_mod65535_256(__m256i v, __m256i all_ones) noexcept {
    return _mm256_maskz_mov_epi16(_mm256_cmpneq_epi16_mask(v, all_ones), v);
}

CHEETAH_FORCE_INLINE void avx512_fwht_bfly_256(__m256i& a, __m256i& b,
                                               __m256i all_ones, __m256i one) noexcept {
    const __m256i s = _mm256_add_epi16(a, b);
    const __mmask16 ge = _mm256_cmpeq_epi16_mask(_mm256_adds_epu16(a, b), all_ones);
    const __m256i add_out = _mm256_mask_add_epi16(s, ge, s, one);
    const __m256i d = _mm256_sub_epi16(a, b);
    const __mmask16 lt = _mm256_cmplt_epu16_mask(a, b);
    const __m256i sub_out = _mm256_mask_sub_epi16(d, lt, d, one);
    a = add_out;
    b = sub_out;
}

CHEETAH_FORCE_INLINE __m512i avx512_canon_mod65535_512(__m512i v, __m512i all_ones) noexcept {
    return _mm512_maskz_mov_epi16(_mm512_cmpneq_epi16_mask(v, all_ones), v);
}

CHEETAH_FORCE_INLINE __m512i avx512_add_mod65535_512(__m512i a, __m512i b,
                                                     __m512i all_ones, __m512i one) noexcept {
    const __m512i s = _mm512_add_epi16(a, b);
    const __mmask32 ge = _mm512_cmpeq_epi16_mask(_mm512_adds_epu16(a, b), all_ones);
    return _mm512_mask_add_epi16(s, ge, s, one);
}

CHEETAH_FORCE_INLINE __m512i avx512_sub_mod65535_512(__m512i a, __m512i b,
                                                     __m512i one) noexcept {
    const __m512i d = _mm512_sub_epi16(a, b);
    const __mmask32 lt = _mm512_cmplt_epu16_mask(a, b);
    return _mm512_mask_sub_epi16(d, lt, d, one);
}

CHEETAH_FORCE_INLINE void avx512_fwht_bfly_512(__m512i& a, __m512i& b,
                                               __m512i all_ones, __m512i one) noexcept {
    const __m512i add_out = avx512_add_mod65535_512(a, b, all_ones, one);
    const __m512i sub_out = avx512_sub_mod65535_512(a, b, one);
    a = add_out;
    b = sub_out;
}

CHEETAH_FORCE_INLINE void avx512_fwht_r32_fused(__m256i& v0, __m256i& v1,
                                                __m256i shuf, __m256i all_ones,
                                                __m256i one) noexcept {
    __m256i p0 = _mm256_shuffle_epi8(v0, shuf);
    __m256i p1 = _mm256_shuffle_epi8(v1, shuf);
    __m256i a = _mm256_unpacklo_epi64(p0, p1);
    __m256i b = _mm256_unpackhi_epi64(p0, p1);
    avx512_fwht_bfly_256(a, b, all_ones, one);

    p0 = _mm256_shuffle_epi8(a, shuf);
    p1 = _mm256_shuffle_epi8(b, shuf);
    a = _mm256_unpacklo_epi64(p0, p1);
    b = _mm256_unpackhi_epi64(p0, p1);
    avx512_fwht_bfly_256(a, b, all_ones, one);

    p0 = _mm256_shuffle_epi8(a, shuf);
    p1 = _mm256_shuffle_epi8(b, shuf);
    a = _mm256_unpacklo_epi64(p0, p1);
    b = _mm256_unpackhi_epi64(p0, p1);
    avx512_fwht_bfly_256(a, b, all_ones, one);

    p0 = _mm256_shuffle_epi8(a, shuf);
    p1 = _mm256_shuffle_epi8(b, shuf);
    v0 = _mm256_unpacklo_epi64(p0, p1);
    v1 = _mm256_unpackhi_epi64(p0, p1);

    __m256i t0 = _mm256_permute2x128_si256(v0, v1, 0x20);
    __m256i t1 = _mm256_permute2x128_si256(v0, v1, 0x31);
    avx512_fwht_bfly_256(t0, t1, all_ones, one);
    v0 = _mm256_permute2x128_si256(t0, t1, 0x20);
    v1 = _mm256_permute2x128_si256(t0, t1, 0x31);

    avx512_fwht_bfly_256(v0, v1, all_ones, one);
}

CHEETAH_FORCE_INLINE void avx512_fwht_r64_fused(__m512i& v0, __m512i& v1,
                                                __m512i shuf, __m512i all_ones,
                                                __m512i one) noexcept {
    __m512i p0 = _mm512_shuffle_epi8(v0, shuf);
    __m512i p1 = _mm512_shuffle_epi8(v1, shuf);
    __m512i a = _mm512_unpacklo_epi64(p0, p1);
    __m512i b = _mm512_unpackhi_epi64(p0, p1);
    avx512_fwht_bfly_512(a, b, all_ones, one);

    p0 = _mm512_shuffle_epi8(a, shuf);
    p1 = _mm512_shuffle_epi8(b, shuf);
    a = _mm512_unpacklo_epi64(p0, p1);
    b = _mm512_unpackhi_epi64(p0, p1);
    avx512_fwht_bfly_512(a, b, all_ones, one);

    p0 = _mm512_shuffle_epi8(a, shuf);
    p1 = _mm512_shuffle_epi8(b, shuf);
    a = _mm512_unpacklo_epi64(p0, p1);
    b = _mm512_unpackhi_epi64(p0, p1);
    avx512_fwht_bfly_512(a, b, all_ones, one);

    p0 = _mm512_shuffle_epi8(a, shuf);
    p1 = _mm512_shuffle_epi8(b, shuf);
    v0 = _mm512_unpacklo_epi64(p0, p1);
    v1 = _mm512_unpackhi_epi64(p0, p1);

    __m512i t0 = _mm512_shuffle_i32x4(v0, v1, 0x88);
    __m512i t1 = _mm512_shuffle_i32x4(v0, v1, 0xDD);
    avx512_fwht_bfly_512(t0, t1, all_ones, one);

    __m512i u0 = _mm512_shuffle_i32x4(t0, t1, 0x88);
    __m512i u1 = _mm512_shuffle_i32x4(t0, t1, 0xDD);
    avx512_fwht_bfly_512(u0, u1, all_ones, one);

    v0 = _mm512_shuffle_i32x4(u0, u1, 0x88);
    v1 = _mm512_shuffle_i32x4(u0, u1, 0xDD);
    avx512_fwht_bfly_512(v0, v1, all_ones, one);
}

struct Avx512LutOps {
    static constexpr const char* kName = "AVX512";
    static constexpr bool kHasSimdProjectDot = true;
    static constexpr bool kHasSimdEvalPolyGf8 = true;
    static constexpr bool kHasSimdBary32 = true;
    static constexpr bool kHasSimdDeinterleave = true;
    static constexpr bool kHasSimdGf16Matmul = true;
    static constexpr bool kHasSimdFwht65535 = true;
    static constexpr bool kHasSimdEvalLocatorGf8 = true;
    static constexpr bool kHasSimdGf8R8 = true;
    static constexpr bool kHasSimdTower32Fused = true;

    static void sfence() noexcept {
        _mm_sfence();
    }

    static CHEETAH_FORCE_INLINE uint8_t avx512_h_or_u8(__m512i v) noexcept {
        const __m256i x256 = _mm256_or_si256(
            _mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
        __m128i x = _mm_or_si128(_mm256_castsi256_si128(x256), _mm256_extracti128_si256(x256, 1));
        x = _mm_or_si128(x, _mm_srli_si128(x, 8));
        uint64_t w = static_cast<uint64_t>(_mm_cvtsi128_si64(x));
        w |= (w >> 32u);
        w |= (w >> 16u);
        w |= (w >> 8u);
        return static_cast<uint8_t>(w & 0xFFu);
    }

    static CHEETAH_FORCE_INLINE uint8_t avx512_h_xor_u8(__m512i v) noexcept {
        const __m256i x256 = _mm256_xor_si256(
            _mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
        __m128i x = _mm_xor_si128(_mm256_castsi256_si128(x256), _mm256_extracti128_si256(x256, 1));
        x = _mm_xor_si128(x, _mm_srli_si128(x, 8));
        uint64_t w = static_cast<uint64_t>(_mm_cvtsi128_si64(x));
        w ^= (w >> 32u);
        w ^= (w >> 16u);
        w ^= (w >> 8u);
        return static_cast<uint8_t>(w & 0xFFu);
    }

    static CHEETAH_FORCE_INLINE uint8_t avx512_h_xor_u8_256(__m256i v) noexcept {
        __m128i x = _mm_xor_si128(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        x = _mm_xor_si128(x, _mm_srli_si128(x, 8));
        uint64_t w = static_cast<uint64_t>(_mm_cvtsi128_si64(x));
        w ^= (w >> 32u);
        w ^= (w >> 16u);
        w ^= (w >> 8u);
        return static_cast<uint8_t>(w & 0xFFu);
    }

    static CHEETAH_FORCE_INLINE uint8_t avx512_h_xor_u8_128(__m128i x) noexcept {
        x = _mm_xor_si128(x, _mm_srli_si128(x, 8));
        uint64_t w = static_cast<uint64_t>(_mm_cvtsi128_si64(x));
        w ^= (w >> 32u);
        w ^= (w >> 16u);
        w ^= (w >> 8u);
        return static_cast<uint8_t>(w & 0xFFu);
    }

    static CHEETAH_FORCE_INLINE uint8_t avx512_s_gf8_mul(uint8_t a, uint8_t b) noexcept {
        return static_cast<uint8_t>(
            kNibblePairTbl.entry[a].lo[b & 0x0Fu] ^ kNibblePairTbl.entry[a].hi[b >> 4u]);
    }

    static CHEETAH_FORCE_INLINE uint16_t avx512_s_gf16_mul(uint16_t a, uint16_t b, uint8_t alpha) noexcept {
        const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
        const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
        const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
        const uint8_t p0 = avx512_s_gf8_mul(a0, b0);
        const uint8_t p1 = avx512_s_gf8_mul(alpha, avx512_s_gf8_mul(a1, b1));
        const uint8_t p2 = avx512_s_gf8_mul(static_cast<uint8_t>(a0 ^ a1),
                                            static_cast<uint8_t>(b0 ^ b1));
        return static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ p1) |
                                     (static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ p2)) << 8u));
    }

    CHEETAH_NOINLINE static void deinterleave_64B(uint8_t* __restrict dst_planar,
                                                  const uint8_t* __restrict src_interleaved,
                                                  size_t bytes) noexcept {
        const __m512i shuf = _mm512_load_si512(kAvx512DeinterleaveShuf);
        const __m512i perm = _mm512_load_si512(kAvx512DeinterleavePermQ);
        size_t off = 0u;
        for (; off + 128u <= bytes; off += 128u) {
            const __m512i v0 = _mm512_loadu_si512(src_interleaved + off);
            const __m512i v1 = _mm512_loadu_si512(src_interleaved + off + 64u);
            _mm512_storeu_si512(dst_planar + off, avx512_deinterleave_pkt(v0, shuf, perm));
            _mm512_storeu_si512(dst_planar + off + 64u, avx512_deinterleave_pkt(v1, shuf, perm));
        }
        if (off + 64u <= bytes) {
            const __m512i v0 = _mm512_loadu_si512(src_interleaved + off);
            _mm512_storeu_si512(dst_planar + off, avx512_deinterleave_pkt(v0, shuf, perm));
        }
    }

    CHEETAH_NOINLINE static void interleave_64B(uint8_t* __restrict dst_interleaved,
                                                const uint8_t* __restrict src_planar,
                                                size_t bytes) noexcept {
        const __m512i perm = _mm512_load_si512(kAvx512InterleavePermQ);
        const __m512i shuf = _mm512_load_si512(kAvx512InterleaveShuf);
        size_t off = 0u;
        for (; off + 128u <= bytes; off += 128u) {
            const __m512i v0 = _mm512_loadu_si512(src_planar + off);
            const __m512i v1 = _mm512_loadu_si512(src_planar + off + 64u);
            _mm512_storeu_si512(dst_interleaved + off, avx512_interleave_pkt(v0, perm, shuf));
            _mm512_storeu_si512(dst_interleaved + off + 64u, avx512_interleave_pkt(v1, perm, shuf));
        }
        if (off + 64u <= bytes) {
            const __m512i v0 = _mm512_loadu_si512(src_planar + off);
            _mm512_storeu_si512(dst_interleaved + off, avx512_interleave_pkt(v0, perm, shuf));
        }
    }

    CHEETAH_NOINLINE static void xor_buf(uint8_t* __restrict dst,
                                         const uint8_t* __restrict src,
                                         size_t nbytes) noexcept {
        size_t i = 0u;
        for (; i + 256u <= nbytes; i += 256u) {
            const __m512i s0 = _mm512_loadu_si512(src + i);
            const __m512i s1 = _mm512_loadu_si512(src + i + 64u);
            const __m512i s2 = _mm512_loadu_si512(src + i + 128u);
            const __m512i s3 = _mm512_loadu_si512(src + i + 192u);
            const __m512i d0 = _mm512_loadu_si512(dst + i);
            const __m512i d1 = _mm512_loadu_si512(dst + i + 64u);
            const __m512i d2 = _mm512_loadu_si512(dst + i + 128u);
            const __m512i d3 = _mm512_loadu_si512(dst + i + 192u);
            _mm512_storeu_si512(dst + i, _mm512_xor_si512(d0, s0));
            _mm512_storeu_si512(dst + i + 64u, _mm512_xor_si512(d1, s1));
            _mm512_storeu_si512(dst + i + 128u, _mm512_xor_si512(d2, s2));
            _mm512_storeu_si512(dst + i + 192u, _mm512_xor_si512(d3, s3));
        }
        for (; i + 64u <= nbytes; i += 64u) {
            _mm512_storeu_si512(
                dst + i, _mm512_xor_si512(_mm512_loadu_si512(dst + i), _mm512_loadu_si512(src + i)));
        }
        if (i + 32u <= nbytes) {
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)),
                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))));
            i += 32u;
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
        const Avx512LutPair lut = avx512_load_lut(kNibblePairTbl.entry, c);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t i = 0u;
        for (; i + 128u <= nbytes; i += 128u) {
            const __m512i v0 = _mm512_loadu_si512(src + i);
            const __m512i v1 = _mm512_loadu_si512(src + i + 64u);
            _mm512_storeu_si512(dst + i, avx512_gf_mul_vec(v0, lut.lo, lut.hi, mask_0f));
            _mm512_storeu_si512(dst + i + 64u, avx512_gf_mul_vec(v1, lut.lo, lut.hi, mask_0f));
        }
        for (; i + 64u <= nbytes; i += 64u) {
            _mm512_storeu_si512(
                dst + i, avx512_gf_mul_vec(_mm512_loadu_si512(src + i), lut.lo, lut.hi, mask_0f));
        }
        if (i + 32u <= nbytes) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i),
                avx512_gf_mul_vec_256(v0, _mm512_castsi512_si256(lut.lo),
                                      _mm512_castsi512_si256(lut.hi),
                                      _mm512_castsi512_si256(mask_0f)));
            i += 32u;
        }
        for (; i < nbytes; ++i) {
            const uint8_t x = src[i];
            dst[i] = static_cast<uint8_t>(
                kNibblePairTbl.entry[c].lo[x & 0x0Fu] ^ kNibblePairTbl.entry[c].hi[x >> 4u]);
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
        const Avx512LutPair lut = avx512_load_lut(kNibblePairTbl.entry, c);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t i = 0u;
        for (; i + 128u <= nbytes; i += 128u) {
            const __m512i s0 = _mm512_loadu_si512(src + i);
            const __m512i s1 = _mm512_loadu_si512(src + i + 64u);
            const __m512i d0 = _mm512_loadu_si512(dst + i);
            const __m512i d1 = _mm512_loadu_si512(dst + i + 64u);
            _mm512_storeu_si512(dst + i, avx512_gf_mac_vec(d0, s0, lut.lo, lut.hi, mask_0f));
            _mm512_storeu_si512(dst + i + 64u, avx512_gf_mac_vec(d1, s1, lut.lo, lut.hi, mask_0f));
        }
        for (; i + 64u <= nbytes; i += 64u) {
            const __m512i s0 = _mm512_loadu_si512(src + i);
            const __m512i d0 = _mm512_loadu_si512(dst + i);
            _mm512_storeu_si512(dst + i, avx512_gf_mac_vec(d0, s0, lut.lo, lut.hi, mask_0f));
        }
        if (i + 32u <= nbytes) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i),
                avx512_gf_mac_vec_256(d0, s0, _mm512_castsi512_si256(lut.lo),
                                      _mm512_castsi512_si256(lut.hi),
                                      _mm512_castsi512_si256(mask_0f)));
            i += 32u;
        }
        for (; i < nbytes; ++i) {
            const uint8_t x = src[i];
            dst[i] = static_cast<uint8_t>(
                dst[i] ^ kNibblePairTbl.entry[c].lo[x & 0x0Fu] ^ kNibblePairTbl.entry[c].hi[x >> 4u]);
        }
    }

    CHEETAH_NOINLINE static void affine_inplace(uint8_t* __restrict buf,
                                                uint64_t mat,
                                                size_t nbytes) noexcept {
        if (mat == 0x0102040810204080ULL) return;
        alignas(16) uint8_t lo[16], hi[16];
        build_affine_nibble_tables(mat, lo, hi);
        const __m512i lo_tbl = avx512_broadcast_16B(lo);
        const __m512i hi_tbl = avx512_broadcast_16B(hi);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t i = 0u;
        for (; i + 128u <= nbytes; i += 128u) {
            const __m512i v0 = _mm512_loadu_si512(buf + i);
            const __m512i v1 = _mm512_loadu_si512(buf + i + 64u);
            _mm512_storeu_si512(buf + i, avx512_gf_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
            _mm512_storeu_si512(buf + i + 64u, avx512_gf_mul_vec(v1, lo_tbl, hi_tbl, mask_0f));
        }
        for (; i + 64u <= nbytes; i += 64u) {
            _mm512_storeu_si512(
                buf + i, avx512_gf_mul_vec(_mm512_loadu_si512(buf + i), lo_tbl, hi_tbl, mask_0f));
        }
        if (i + 32u <= nbytes) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(buf + i),
                avx512_gf_mul_vec_256(v0, _mm512_castsi512_si256(lo_tbl),
                                      _mm512_castsi512_si256(hi_tbl),
                                      _mm512_castsi512_si256(mask_0f)));
            i += 32u;
        }
        for (; i < nbytes; ++i) {
            const uint8_t x = buf[i];
            buf[i] = static_cast<uint8_t>(lo[x & 0x0Fu] ^ hi[x >> 4u]);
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
            size_t i = 0u;
            for (; i + 128u <= nbytes; i += 128u) {
                const __m512i a0 = _mm512_loadu_si512(x + i);
                const __m512i b0 = _mm512_loadu_si512(y + i);
                const __m512i a1 = _mm512_loadu_si512(x + i + 64u);
                const __m512i b1 = _mm512_loadu_si512(y + i + 64u);
                _mm512_storeu_si512(x + i, _mm512_xor_si512(a0, b0));
                _mm512_storeu_si512(y + i, a0);
                _mm512_storeu_si512(x + i + 64u, _mm512_xor_si512(a1, b1));
                _mm512_storeu_si512(y + i + 64u, a1);
            }
            for (; i + 64u <= nbytes; i += 64u) {
                const __m512i a0 = _mm512_loadu_si512(x + i);
                const __m512i b0 = _mm512_loadu_si512(y + i);
                _mm512_storeu_si512(x + i, _mm512_xor_si512(a0, b0));
                _mm512_storeu_si512(y + i, a0);
            }
            for (; i < nbytes; ++i) {
                const uint8_t a = x[i];
                x[i] = static_cast<uint8_t>(a ^ y[i]);
                y[i] = a;
            }
            return;
        }
        const Avx512LutPair lut = avx512_load_lut(kNibblePairTbl.entry, w);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t i = 0u;
        for (; i + 128u <= nbytes; i += 128u) {
            const __m512i a0 = _mm512_loadu_si512(x + i);
            const __m512i b0 = _mm512_loadu_si512(y + i);
            const __m512i a1 = _mm512_loadu_si512(x + i + 64u);
            const __m512i b1 = _mm512_loadu_si512(y + i + 64u);
            const __m512i nx0 = avx512_gf_mac_vec(a0, b0, lut.lo, lut.hi, mask_0f);
            const __m512i nx1 = avx512_gf_mac_vec(a1, b1, lut.lo, lut.hi, mask_0f);
            _mm512_storeu_si512(x + i, nx0);
            _mm512_storeu_si512(y + i, _mm512_xor_si512(nx0, b0));
            _mm512_storeu_si512(x + i + 64u, nx1);
            _mm512_storeu_si512(y + i + 64u, _mm512_xor_si512(nx1, b1));
        }
        for (; i + 64u <= nbytes; i += 64u) {
            const __m512i a0 = _mm512_loadu_si512(x + i);
            const __m512i b0 = _mm512_loadu_si512(y + i);
            const __m512i nx0 = avx512_gf_mac_vec(a0, b0, lut.lo, lut.hi, mask_0f);
            _mm512_storeu_si512(x + i, nx0);
            _mm512_storeu_si512(y + i, _mm512_xor_si512(nx0, b0));
        }
        for (; i < nbytes; ++i) {
            const uint8_t a = x[i];
            const uint8_t b = y[i];
            const uint8_t nx = static_cast<uint8_t>(
                a ^ kNibblePairTbl.entry[w].lo[b & 0x0Fu] ^ kNibblePairTbl.entry[w].hi[b >> 4u]);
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
            size_t i = 0u;
            for (; i + 128u <= nbytes; i += 128u) {
                const __m512i a0 = _mm512_loadu_si512(x + i);
                const __m512i b0 = _mm512_loadu_si512(y + i);
                const __m512i a1 = _mm512_loadu_si512(x + i + 64u);
                const __m512i b1 = _mm512_loadu_si512(y + i + 64u);
                _mm512_storeu_si512(x + i, b0);
                _mm512_storeu_si512(y + i, _mm512_xor_si512(a0, b0));
                _mm512_storeu_si512(x + i + 64u, b1);
                _mm512_storeu_si512(y + i + 64u, _mm512_xor_si512(a1, b1));
            }
            for (; i + 64u <= nbytes; i += 64u) {
                const __m512i a0 = _mm512_loadu_si512(x + i);
                const __m512i b0 = _mm512_loadu_si512(y + i);
                _mm512_storeu_si512(x + i, b0);
                _mm512_storeu_si512(y + i, _mm512_xor_si512(a0, b0));
            }
            for (; i < nbytes; ++i) {
                const uint8_t a = x[i];
                const uint8_t b = y[i];
                x[i] = b;
                y[i] = static_cast<uint8_t>(a ^ b);
            }
            return;
        }
        const Avx512LutPair lut = avx512_load_lut(kNibblePairTbl.entry, w);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t i = 0u;
        for (; i + 128u <= nbytes; i += 128u) {
            const __m512i a0 = _mm512_loadu_si512(x + i);
            const __m512i b0 = _mm512_loadu_si512(y + i);
            const __m512i a1 = _mm512_loadu_si512(x + i + 64u);
            const __m512i b1 = _mm512_loadu_si512(y + i + 64u);
            const __m512i ny0 = _mm512_xor_si512(a0, b0);
            const __m512i ny1 = _mm512_xor_si512(a1, b1);
            _mm512_storeu_si512(y + i, ny0);
            _mm512_storeu_si512(x + i, avx512_gf_mac_vec(a0, ny0, lut.lo, lut.hi, mask_0f));
            _mm512_storeu_si512(y + i + 64u, ny1);
            _mm512_storeu_si512(x + i + 64u, avx512_gf_mac_vec(a1, ny1, lut.lo, lut.hi, mask_0f));
        }
        for (; i + 64u <= nbytes; i += 64u) {
            const __m512i a0 = _mm512_loadu_si512(x + i);
            const __m512i b0 = _mm512_loadu_si512(y + i);
            const __m512i ny0 = _mm512_xor_si512(a0, b0);
            _mm512_storeu_si512(y + i, ny0);
            _mm512_storeu_si512(x + i, avx512_gf_mac_vec(a0, ny0, lut.lo, lut.hi, mask_0f));
        }
        for (; i < nbytes; ++i) {
            const uint8_t a = x[i];
            const uint8_t ny = static_cast<uint8_t>(a ^ y[i]);
            y[i] = ny;
            x[i] = static_cast<uint8_t>(
                a ^ kNibblePairTbl.entry[w].lo[ny & 0x0Fu] ^ kNibblePairTbl.entry[w].hi[ny >> 4u]);
        }
    }

    CHEETAH_NOINLINE_NOVEC static void gf8_r4_fwd_tail(
        uint8_t* __restrict p0, uint8_t* __restrict p1,
        uint8_t* __restrict p2, uint8_t* __restrict p3,
        size_t i, size_t nbytes,
        uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        const NibblePair& e02 = kNibblePairTbl.entry[tw02];
        const NibblePair& e01 = kNibblePairTbl.entry[tw01];
        const NibblePair& e23 = kNibblePairTbl.entry[tw23];
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (; i < nbytes; ++i) {
            uint8_t a0 = p0[i], a1 = p1[i], a2 = p2[i], a3 = p3[i];
            if (tw02 != 0u) {
                a0 = static_cast<uint8_t>(a0 ^ e02.lo[a2 & 0x0Fu] ^ e02.hi[a2 >> 4u]);
                a1 = static_cast<uint8_t>(a1 ^ e02.lo[a3 & 0x0Fu] ^ e02.hi[a3 >> 4u]);
            }
            a2 = static_cast<uint8_t>(a2 ^ a0);
            a3 = static_cast<uint8_t>(a3 ^ a1);
            if (tw01 != 0u) a0 = static_cast<uint8_t>(a0 ^ e01.lo[a1 & 0x0Fu] ^ e01.hi[a1 >> 4u]);
            a1 = static_cast<uint8_t>(a1 ^ a0);
            if (tw23 != 0u) a2 = static_cast<uint8_t>(a2 ^ e23.lo[a3 & 0x0Fu] ^ e23.hi[a3 >> 4u]);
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
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (; i < nbytes; ++i) {
            uint8_t a0 = p0[i], a1 = p1[i], a2 = p2[i], a3 = p3[i];
            a1 = static_cast<uint8_t>(a1 ^ a0);
            if (tw01 != 0u) a0 = static_cast<uint8_t>(a0 ^ e01.lo[a1 & 0x0Fu] ^ e01.hi[a1 >> 4u]);
            a3 = static_cast<uint8_t>(a3 ^ a2);
            if (tw23 != 0u) a2 = static_cast<uint8_t>(a2 ^ e23.lo[a3 & 0x0Fu] ^ e23.hi[a3 >> 4u]);
            a2 = static_cast<uint8_t>(a2 ^ a0);
            a3 = static_cast<uint8_t>(a3 ^ a1);
            if (tw02 != 0u) {
                a0 = static_cast<uint8_t>(a0 ^ e02.lo[a2 & 0x0Fu] ^ e02.hi[a2 >> 4u]);
                a1 = static_cast<uint8_t>(a1 ^ e02.lo[a3 & 0x0Fu] ^ e02.hi[a3 >> 4u]);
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
        [[maybe_unused]] const Avx512LutPair l02 =
            Z02 ? Avx512LutPair{_mm512_setzero_si512(), _mm512_setzero_si512()}
                : avx512_load_lut(kNibblePairTbl.entry, tw02);
        [[maybe_unused]] const Avx512LutPair l01 =
            Z01 ? Avx512LutPair{_mm512_setzero_si512(), _mm512_setzero_si512()}
                : avx512_load_lut(kNibblePairTbl.entry, tw01);
        const Avx512LutPair l23 = avx512_load_lut(kNibblePairTbl.entry, tw23);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t i = 0u;
        for (; i + 64u <= nbytes; i += 64u) {
            __m512i a0 = _mm512_loadu_si512(p0 + i);
            __m512i a1 = _mm512_loadu_si512(p1 + i);
            __m512i a2 = _mm512_loadu_si512(p2 + i);
            __m512i a3 = _mm512_loadu_si512(p3 + i);
            if constexpr (!Z02) {
                a0 = avx512_gf_mac_vec(a0, a2, l02.lo, l02.hi, mask_0f);
                a1 = avx512_gf_mac_vec(a1, a3, l02.lo, l02.hi, mask_0f);
            }
            a2 = _mm512_xor_si512(a2, a0);
            a3 = _mm512_xor_si512(a3, a1);
            if constexpr (!Z01) {
                a0 = avx512_gf_mac_vec(a0, a1, l01.lo, l01.hi, mask_0f);
            }
            a1 = _mm512_xor_si512(a1, a0);
            a2 = avx512_gf_mac_vec(a2, a3, l23.lo, l23.hi, mask_0f);
            a3 = _mm512_xor_si512(a3, a2);
            _mm512_storeu_si512(p0 + i, a0);
            _mm512_storeu_si512(p1 + i, a1);
            _mm512_storeu_si512(p2 + i, a2);
            _mm512_storeu_si512(p3 + i, a3);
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
        [[maybe_unused]] const Avx512LutPair l02 =
            Z02 ? Avx512LutPair{_mm512_setzero_si512(), _mm512_setzero_si512()}
                : avx512_load_lut(kNibblePairTbl.entry, tw02);
        [[maybe_unused]] const Avx512LutPair l01 =
            Z01 ? Avx512LutPair{_mm512_setzero_si512(), _mm512_setzero_si512()}
                : avx512_load_lut(kNibblePairTbl.entry, tw01);
        const Avx512LutPair l23 = avx512_load_lut(kNibblePairTbl.entry, tw23);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t i = 0u;
        for (; i + 64u <= nbytes; i += 64u) {
            __m512i a0 = _mm512_loadu_si512(p0 + i);
            __m512i a1 = _mm512_loadu_si512(p1 + i);
            __m512i a2 = _mm512_loadu_si512(p2 + i);
            __m512i a3 = _mm512_loadu_si512(p3 + i);
            a1 = _mm512_xor_si512(a1, a0);
            if constexpr (!Z01) {
                a0 = avx512_gf_mac_vec(a0, a1, l01.lo, l01.hi, mask_0f);
            }
            a3 = _mm512_xor_si512(a3, a2);
            a2 = avx512_gf_mac_vec(a2, a3, l23.lo, l23.hi, mask_0f);
            a2 = _mm512_xor_si512(a2, a0);
            a3 = _mm512_xor_si512(a3, a1);
            if constexpr (!Z02) {
                a0 = avx512_gf_mac_vec(a0, a2, l02.lo, l02.hi, mask_0f);
                a1 = avx512_gf_mac_vec(a1, a3, l02.lo, l02.hi, mask_0f);
            }
            _mm512_storeu_si512(p0 + i, a0);
            _mm512_storeu_si512(p1 + i, a1);
            _mm512_storeu_si512(p2 + i, a2);
            _mm512_storeu_si512(p3 + i, a3);
        }
        if (i < nbytes) gf8_r4_inv_tail(p0, p1, p2, p3, i, nbytes, tw02, tw01, tw23);
    }

    static void gf8_r4_fwd(uint8_t* __restrict p0, uint8_t* __restrict p1,
                           uint8_t* __restrict p2, uint8_t* __restrict p3,
                           size_t nbytes, uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        if (tw02 == 0u) {
            if (tw01 == 0u) gf8_r4_fwd_t<true, true>(p0, p1, p2, p3, nbytes, 0u, 0u, tw23);
            else gf8_r4_fwd_t<true, false>(p0, p1, p2, p3, nbytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) gf8_r4_fwd_t<false, true>(p0, p1, p2, p3, nbytes, tw02, 0u, tw23);
            else gf8_r4_fwd_t<false, false>(p0, p1, p2, p3, nbytes, tw02, tw01, tw23);
        }
    }

    static void gf8_r4_inv(uint8_t* __restrict p0, uint8_t* __restrict p1,
                           uint8_t* __restrict p2, uint8_t* __restrict p3,
                           size_t nbytes, uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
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
        [[maybe_unused]] const Avx512LutPair l02 =
            Z02 ? Avx512LutPair{_mm512_setzero_si512(), _mm512_setzero_si512()}
                : avx512_load_lut(kNibblePairTbl.entry, tw02);
        [[maybe_unused]] const Avx512LutPair l01 =
            Z01 ? Avx512LutPair{_mm512_setzero_si512(), _mm512_setzero_si512()}
                : avx512_load_lut(kNibblePairTbl.entry, tw01);
        const Avx512LutPair l23 = avx512_load_lut(kNibblePairTbl.entry, tw23);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        const size_t vec_end = nbytes & ~size_t{63u};
        if (vec_end > 0u) {
            for (uint32_t r = 0u; r < quarter; ++r) {
                uint8_t* p0 = base + static_cast<size_t>(r) * row_stride;
                uint8_t* p1 = p0 + q_step;
                uint8_t* p2 = p0 + 2u * q_step;
                uint8_t* p3 = p0 + 3u * q_step;
                for (size_t i = 0u; i < vec_end; i += 64u) {
                    __m512i a0 = _mm512_loadu_si512(p0 + i);
                    __m512i a1 = _mm512_loadu_si512(p1 + i);
                    __m512i a2 = _mm512_loadu_si512(p2 + i);
                    __m512i a3 = _mm512_loadu_si512(p3 + i);
                    if constexpr (!Z02) {
                        a0 = avx512_gf_mac_vec(a0, a2, l02.lo, l02.hi, mask_0f);
                        a1 = avx512_gf_mac_vec(a1, a3, l02.lo, l02.hi, mask_0f);
                    }
                    a2 = _mm512_xor_si512(a2, a0);
                    a3 = _mm512_xor_si512(a3, a1);
                    if constexpr (!Z01) {
                        a0 = avx512_gf_mac_vec(a0, a1, l01.lo, l01.hi, mask_0f);
                    }
                    a1 = _mm512_xor_si512(a1, a0);
                    a2 = avx512_gf_mac_vec(a2, a3, l23.lo, l23.hi, mask_0f);
                    a3 = _mm512_xor_si512(a3, a2);
                    _mm512_storeu_si512(p0 + i, a0);
                    _mm512_storeu_si512(p1 + i, a1);
                    _mm512_storeu_si512(p2 + i, a2);
                    _mm512_storeu_si512(p3 + i, a3);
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
        [[maybe_unused]] const Avx512LutPair l02 =
            Z02 ? Avx512LutPair{_mm512_setzero_si512(), _mm512_setzero_si512()}
                : avx512_load_lut(kNibblePairTbl.entry, tw02);
        [[maybe_unused]] const Avx512LutPair l01 =
            Z01 ? Avx512LutPair{_mm512_setzero_si512(), _mm512_setzero_si512()}
                : avx512_load_lut(kNibblePairTbl.entry, tw01);
        const Avx512LutPair l23 = avx512_load_lut(kNibblePairTbl.entry, tw23);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        const size_t vec_end = nbytes & ~size_t{63u};
        if (vec_end > 0u) {
            for (uint32_t r = 0u; r < quarter; ++r) {
                uint8_t* p0 = base + static_cast<size_t>(r) * row_stride;
                uint8_t* p1 = p0 + q_step;
                uint8_t* p2 = p0 + 2u * q_step;
                uint8_t* p3 = p0 + 3u * q_step;
                for (size_t i = 0u; i < vec_end; i += 64u) {
                    __m512i a0 = _mm512_loadu_si512(p0 + i);
                    __m512i a1 = _mm512_loadu_si512(p1 + i);
                    __m512i a2 = _mm512_loadu_si512(p2 + i);
                    __m512i a3 = _mm512_loadu_si512(p3 + i);
                    a1 = _mm512_xor_si512(a1, a0);
                    if constexpr (!Z01) {
                        a0 = avx512_gf_mac_vec(a0, a1, l01.lo, l01.hi, mask_0f);
                    }
                    a3 = _mm512_xor_si512(a3, a2);
                    a2 = avx512_gf_mac_vec(a2, a3, l23.lo, l23.hi, mask_0f);
                    a2 = _mm512_xor_si512(a2, a0);
                    a3 = _mm512_xor_si512(a3, a1);
                    if constexpr (!Z02) {
                        a0 = avx512_gf_mac_vec(a0, a2, l02.lo, l02.hi, mask_0f);
                        a1 = avx512_gf_mac_vec(a1, a3, l02.lo, l02.hi, mask_0f);
                    }
                    _mm512_storeu_si512(p0 + i, a0);
                    _mm512_storeu_si512(p1 + i, a1);
                    _mm512_storeu_si512(p2 + i, a2);
                    _mm512_storeu_si512(p3 + i, a3);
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

    // Register-tiled GF(2^8) ZMM matmul: hoists LUT broadcasts across Vecs vectors
    // (Vecs=4 => 256B for Rows<=4, Vecs=2 => 128B for Rows==8; <= 28/32 ZMMs => 0 spills!).
    template <uint32_t Rows, uint32_t Vecs, bool Row0Ones>
    CHEETAH_NOINLINE static void gf8_matmul_tile_zmm(uint8_t* const* __restrict dsts,
                                                     const uint8_t* const* __restrict srcs,
                                                     uint32_t num_src,
                                                     const uint8_t* __restrict row_major_mat,
                                                     bool col0_is_ones,
                                                     size_t offset,
                                                     size_t len) noexcept {
        static_assert(Rows * Vecs <= 16u, "Keep <= 16 ZMM accumulators for zero spills");
        const NibblePair* tbl = kNibblePairTbl.entry;
        [[maybe_unused]] const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        const uint32_t j_start = col0_is_ones ? 1u : 0u;
        constexpr size_t kStep = static_cast<size_t>(Vecs) * 64u;
        size_t pos = 0u;

        for (; pos + kStep <= len; pos += kStep) {
            const size_t cur = offset + pos;
            __m512i acc[Rows][Vecs];
            if (col0_is_ones) {
                const uint8_t* s0p = srcs[0] + cur;
                avx512_unroll<0u, Vecs>([&](auto vidx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t v = decltype(vidx)::value;
                    const __m512i s0 = _mm512_loadu_si512(s0p + static_cast<size_t>(v) * 64u);
                    avx512_unroll<0u, Rows>([&](auto ridx) CHEETAH_AVX512_LAMBDA_INLINE {
                        acc[decltype(ridx)::value][v] = s0;
                    });
                });
            } else {
                const __m512i z = _mm512_setzero_si512();
                avx512_unroll<0u, Rows>([&](auto ridx) CHEETAH_AVX512_LAMBDA_INLINE {
                    avx512_unroll<0u, Vecs>([&](auto vidx) CHEETAH_AVX512_LAMBDA_INLINE {
                        acc[decltype(ridx)::value][decltype(vidx)::value] = z;
                    });
                });
            }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (uint32_t j = j_start; j < num_src; ++j) {
                const uint8_t* sj = srcs[j] + cur;
                if constexpr (Row0Ones && Rows == 1u) {
                    avx512_unroll<0u, Vecs>([&](auto vidx) CHEETAH_AVX512_LAMBDA_INLINE {
                        constexpr uint32_t v = decltype(vidx)::value;
                        const __m512i x = _mm512_loadu_si512(sj + static_cast<size_t>(v) * 64u);
                        acc[0][v] = _mm512_xor_si512(acc[0][v], x);
                    });
                } else {
                    __m512i lo_nib[Vecs];
                    __m512i hi_nib[Vecs];
                    avx512_unroll<0u, Vecs>([&](auto vidx) CHEETAH_AVX512_LAMBDA_INLINE {
                        constexpr uint32_t v = decltype(vidx)::value;
                        const __m512i x = _mm512_loadu_si512(sj + static_cast<size_t>(v) * 64u);
                        if constexpr (Row0Ones) {
                            acc[0][v] = _mm512_xor_si512(acc[0][v], x);
                        }
                        lo_nib[v] = _mm512_and_si512(x, mask_0f);
                        hi_nib[v] = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
                    });
                    constexpr uint32_t kStart = Row0Ones ? 1u : 0u;
                    avx512_unroll<kStart, Rows>([&](auto ridx) CHEETAH_AVX512_LAMBDA_INLINE {
                        constexpr uint32_t r = decltype(ridx)::value;
                        const uint8_t c = row_major_mat[static_cast<size_t>(r) * num_src + j];
                        const auto lut = avx512_load_lut(tbl, c);
                        avx512_unroll<0u, Vecs>([&](auto vidx) CHEETAH_AVX512_LAMBDA_INLINE {
                            constexpr uint32_t v = decltype(vidx)::value;
                            acc[r][v] = avx512_gf_mac_nib(acc[r][v], lo_nib[v], hi_nib[v], lut);
                        });
                    });
                }
            }
            avx512_unroll<0u, Rows>([&](auto ridx) CHEETAH_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = decltype(ridx)::value;
                uint8_t* dr = dsts[r] + cur;
                avx512_unroll<0u, Vecs>([&](auto vidx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t v = decltype(vidx)::value;
                    _mm512_storeu_si512(dr + static_cast<size_t>(v) * 64u, acc[r][v]);
                });
            });
        }
        for (; pos + 64u <= len; pos += 64u) {
            const size_t cur = offset + pos;
            __m512i acc[Rows];
            if (col0_is_ones) {
                const __m512i s0 = _mm512_loadu_si512(srcs[0] + cur);
                avx512_unroll<0u, Rows>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    acc[decltype(idx)::value] = s0;
                });
            } else {
                const __m512i z = _mm512_setzero_si512();
                avx512_unroll<0u, Rows>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    acc[decltype(idx)::value] = z;
                });
            }
            for (uint32_t j = j_start; j < num_src; ++j) {
                const __m512i x = _mm512_loadu_si512(srcs[j] + cur);
                if constexpr (Row0Ones) {
                    acc[0] = _mm512_xor_si512(acc[0], x);
                }
                if constexpr (!Row0Ones || Rows > 1u) {
                    const __m512i lo_nib = _mm512_and_si512(x, mask_0f);
                    const __m512i hi_nib = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
                    constexpr uint32_t kStart = Row0Ones ? 1u : 0u;
                    avx512_unroll<kStart, Rows>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                        constexpr uint32_t r = decltype(idx)::value;
                        const uint8_t c = row_major_mat[static_cast<size_t>(r) * num_src + j];
                        acc[r] = avx512_gf_mac_nib(acc[r], lo_nib, hi_nib, avx512_load_lut(tbl, c));
                    });
                }
            }
            avx512_unroll<0u, Rows>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = decltype(idx)::value;
                _mm512_storeu_si512(dsts[r] + cur, acc[r]);
            });
        }
        if (pos < len) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
            for (; pos < len; ++pos) {
                const size_t cur = offset + pos;
                uint8_t acc[Rows];
                const uint8_t init_v = col0_is_ones ? srcs[0][cur] : uint8_t{0};
                for (uint32_t r = 0u; r < Rows; ++r) acc[r] = init_v;
                for (uint32_t j = j_start; j < num_src; ++j) {
                    const uint8_t x = srcs[j][cur];
                    if constexpr (Row0Ones) acc[0] = static_cast<uint8_t>(acc[0] ^ x);
                    if constexpr (!Row0Ones || Rows > 1u) {
                        const uint8_t lo_n = static_cast<uint8_t>(x & 0x0Fu);
                        const uint8_t hi_n = static_cast<uint8_t>(x >> 4u);
                        for (uint32_t r = (Row0Ones ? 1u : 0u); r < Rows; ++r) {
                            const uint8_t c = row_major_mat[static_cast<size_t>(r) * num_src + j];
                            acc[r] = static_cast<uint8_t>(acc[r] ^ tbl[c].lo[lo_n] ^ tbl[c].hi[hi_n]);
                        }
                    }
                }
                for (uint32_t r = 0u; r < Rows; ++r) dsts[r][cur] = acc[r];
            }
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
            for (uint32_t r = 0u; r < num_dst; ++r) std::memset(dsts[r] + offset, 0, len);
            return;
        }
        uint32_t r0 = 0u;
        while (r0 < num_dst) {
            const uint32_t rem = num_dst - r0;
            const bool blk_row0 = row0_is_ones && (r0 == 0u);
            uint8_t* const* d = dsts + r0;
            const uint8_t* m = row_major_mat + static_cast<size_t>(r0) * num_src;
            if (rem >= 8u) {
                if (blk_row0) gf8_matmul_tile_zmm<8u, 2u, true>(d, srcs, num_src, m, col0_is_ones, offset, len);
                else gf8_matmul_tile_zmm<8u, 2u, false>(d, srcs, num_src, m, col0_is_ones, offset, len);
                r0 += 8u;
            } else if (rem == 7u && len >= 8192u) {
                if (blk_row0) gf8_matmul_tile_zmm<7u, 2u, true>(d, srcs, num_src, m, col0_is_ones, offset, len);
                else gf8_matmul_tile_zmm<7u, 2u, false>(d, srcs, num_src, m, col0_is_ones, offset, len);
                r0 += 7u;
            } else if (rem == 6u && len >= 8192u) {
                if (blk_row0) gf8_matmul_tile_zmm<6u, 2u, true>(d, srcs, num_src, m, col0_is_ones, offset, len);
                else gf8_matmul_tile_zmm<6u, 2u, false>(d, srcs, num_src, m, col0_is_ones, offset, len);
                r0 += 6u;
            } else if (rem == 5u && len >= 8192u) {
                if (blk_row0) gf8_matmul_tile_zmm<5u, 2u, true>(d, srcs, num_src, m, col0_is_ones, offset, len);
                else gf8_matmul_tile_zmm<5u, 2u, false>(d, srcs, num_src, m, col0_is_ones, offset, len);
                r0 += 5u;
            } else if (rem >= 4u) {
                if (blk_row0) gf8_matmul_tile_zmm<4u, 4u, true>(d, srcs, num_src, m, col0_is_ones, offset, len);
                else gf8_matmul_tile_zmm<4u, 4u, false>(d, srcs, num_src, m, col0_is_ones, offset, len);
                r0 += 4u;
            } else if (rem == 3u) {
                if (blk_row0) gf8_matmul_tile_zmm<3u, 4u, true>(d, srcs, num_src, m, col0_is_ones, offset, len);
                else gf8_matmul_tile_zmm<3u, 4u, false>(d, srcs, num_src, m, col0_is_ones, offset, len);
                r0 += 3u;
            } else if (rem == 2u) {
                if (blk_row0) gf8_matmul_tile_zmm<2u, 4u, true>(d, srcs, num_src, m, col0_is_ones, offset, len);
                else gf8_matmul_tile_zmm<2u, 4u, false>(d, srcs, num_src, m, col0_is_ones, offset, len);
                r0 += 2u;
            } else {
                if (blk_row0) gf8_xor_1out_zmm(d[0], srcs, num_src, col0_is_ones, offset, len);
                else gf8_matmul_tile_zmm<1u, 4u, false>(d, srcs, num_src, m, col0_is_ones, offset, len);
                r0 += 1u;
            }
        }
    }

    static CHEETAH_FORCE_INLINE bool avx512_ptrs_l2_aliased(const uint8_t* p0,
                                                            const uint8_t* p1,
                                                            const uint8_t* p2,
                                                            const uint8_t* p3) noexcept {
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(p0);
        const uintptr_t a1 = reinterpret_cast<uintptr_t>(p1);
        const uintptr_t a2 = reinterpret_cast<uintptr_t>(p2);
        const uintptr_t a3 = reinterpret_cast<uintptr_t>(p3);
        const uint32_t c01 = (((a0 ^ a1) & uintptr_t{0x3FFFu}) == 0u) ? 1u : 0u;
        const uint32_t c12 = (((a1 ^ a2) & uintptr_t{0x3FFFu}) == 0u) ? 1u : 0u;
        const uint32_t c23 = (((a2 ^ a3) & uintptr_t{0x3FFFu}) == 0u) ? 1u : 0u;
        return (c01 + c12 + c23) >= 2u;
    }

    CHEETAH_NOINLINE static void gf8_xor_1out_zmm_core(uint8_t* __restrict dst,
                                                       const uint8_t* const* __restrict srcs,
                                                       uint32_t num_src,
                                                       size_t offset,
                                                       size_t len,
                                                       bool first_batch) noexcept {
        if (!first_batch && num_src == 1u) {
            xor_buf(dst + offset, srcs[0] + offset, len);
            return;
        }
        size_t pos = 0u;
        for (; pos + 256u <= len; pos += 256u) {
            const size_t cur = offset + pos;
            __m512i v0, v1, v2, v3;
            uint32_t j = 0u;
            if (first_batch) {
                const uint8_t* s0 = srcs[0] + cur;
                if (num_src >= 3u) [[likely]] {
                    const uint8_t* s1 = srcs[1] + cur;
                    const uint8_t* s2 = srcs[2] + cur;
                    v0 = _mm512_ternarylogic_epi32(_mm512_loadu_si512(s0),        _mm512_loadu_si512(s1),        _mm512_loadu_si512(s2),        0x96);
                    v1 = _mm512_ternarylogic_epi32(_mm512_loadu_si512(s0 + 64u),  _mm512_loadu_si512(s1 + 64u),  _mm512_loadu_si512(s2 + 64u),  0x96);
                    v2 = _mm512_ternarylogic_epi32(_mm512_loadu_si512(s0 + 128u), _mm512_loadu_si512(s1 + 128u), _mm512_loadu_si512(s2 + 128u), 0x96);
                    v3 = _mm512_ternarylogic_epi32(_mm512_loadu_si512(s0 + 192u), _mm512_loadu_si512(s1 + 192u), _mm512_loadu_si512(s2 + 192u), 0x96);
                    j = 3u;
                } else if (num_src == 2u) {
                    const uint8_t* s1 = srcs[1] + cur;
                    v0 = _mm512_xor_si512(_mm512_loadu_si512(s0),        _mm512_loadu_si512(s1));
                    v1 = _mm512_xor_si512(_mm512_loadu_si512(s0 + 64u),  _mm512_loadu_si512(s1 + 64u));
                    v2 = _mm512_xor_si512(_mm512_loadu_si512(s0 + 128u), _mm512_loadu_si512(s1 + 128u));
                    v3 = _mm512_xor_si512(_mm512_loadu_si512(s0 + 192u), _mm512_loadu_si512(s1 + 192u));
                    j = 2u;
                } else {
                    v0 = _mm512_loadu_si512(s0);
                    v1 = _mm512_loadu_si512(s0 + 64u);
                    v2 = _mm512_loadu_si512(s0 + 128u);
                    v3 = _mm512_loadu_si512(s0 + 192u);
                    j = 1u;
                }
            } else {
                const uint8_t* d = dst + cur;
                v0 = _mm512_loadu_si512(d);
                v1 = _mm512_loadu_si512(d + 64u);
                v2 = _mm512_loadu_si512(d + 128u);
                v3 = _mm512_loadu_si512(d + 192u);
            }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (; j + 2u <= num_src; j += 2u) {
                const uint8_t* sa = srcs[j] + cur;
                const uint8_t* sb = srcs[j + 1u] + cur;
                v0 = _mm512_ternarylogic_epi32(v0, _mm512_loadu_si512(sa),        _mm512_loadu_si512(sb),        0x96);
                v1 = _mm512_ternarylogic_epi32(v1, _mm512_loadu_si512(sa + 64u),  _mm512_loadu_si512(sb + 64u),  0x96);
                v2 = _mm512_ternarylogic_epi32(v2, _mm512_loadu_si512(sa + 128u), _mm512_loadu_si512(sb + 128u), 0x96);
                v3 = _mm512_ternarylogic_epi32(v3, _mm512_loadu_si512(sa + 192u), _mm512_loadu_si512(sb + 192u), 0x96);
            }
            if (j < num_src) {
                const uint8_t* sa = srcs[j] + cur;
                v0 = _mm512_xor_si512(v0, _mm512_loadu_si512(sa));
                v1 = _mm512_xor_si512(v1, _mm512_loadu_si512(sa + 64u));
                v2 = _mm512_xor_si512(v2, _mm512_loadu_si512(sa + 128u));
                v3 = _mm512_xor_si512(v3, _mm512_loadu_si512(sa + 192u));
            }
            uint8_t* d = dst + cur;
            _mm512_storeu_si512(d,        v0);
            _mm512_storeu_si512(d + 64u,  v1);
            _mm512_storeu_si512(d + 128u, v2);
            _mm512_storeu_si512(d + 192u, v3);
        }
        for (; pos + 64u <= len; pos += 64u) {
            const size_t cur = offset + pos;
            __m512i v = first_batch ? _mm512_loadu_si512(srcs[0] + cur)
                                    : _mm512_loadu_si512(dst + cur);
            uint32_t j = first_batch ? 1u : 0u;
            for (; j + 2u <= num_src; j += 2u) {
                v = _mm512_ternarylogic_epi32(
                    v, _mm512_loadu_si512(srcs[j] + cur), _mm512_loadu_si512(srcs[j + 1u] + cur), 0x96);
            }
            if (j < num_src) {
                v = _mm512_xor_si512(v, _mm512_loadu_si512(srcs[j] + cur));
            }
            _mm512_storeu_si512(dst + cur, v);
        }
        if (pos < len) {
            const size_t cur = offset + pos;
            const __mmask64 km = (uint64_t{1} << static_cast<uint32_t>(len - pos)) - uint64_t{1};
            __m512i v = first_batch ? _mm512_maskz_loadu_epi8(km, srcs[0] + cur)
                                    : _mm512_maskz_loadu_epi8(km, dst + cur);
            for (uint32_t j = first_batch ? 1u : 0u; j < num_src; ++j) {
                v = _mm512_xor_si512(v, _mm512_maskz_loadu_epi8(km, srcs[j] + cur));
            }
            _mm512_mask_storeu_epi8(dst + cur, km, v);
        }
    }

    static void gf8_xor_1out_zmm(uint8_t* __restrict dst,
                                 const uint8_t* const* __restrict srcs,
                                 uint32_t num_src,
                                 bool col0_is_ones,
                                 size_t offset,
                                 size_t len) noexcept {
        (void)col0_is_ones; // Row0Ones => all entries in row 0 are 1!
        if (num_src == 0u || len == 0u) return;
        if (num_src > 8u && len >= 1024u &&
            avx512_ptrs_l2_aliased(srcs[0], srcs[1], srcs[2], srcs[3])) [[unlikely]] {
            for (uint32_t jb = 0u; jb < num_src; ) {
                const uint32_t jcnt = (num_src - jb > 8u) ? 8u : (num_src - jb);
                gf8_xor_1out_zmm_core(dst, srcs + jb, jcnt, offset, len, jb == 0u);
                jb += jcnt;
            }
            return;
        }
        gf8_xor_1out_zmm_core(dst, srcs, num_src, offset, len, true);
    }

    template <uint32_t Rows, bool Row0Ones, bool HasXorSrc = false>
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((aligned(64)))
#endif
    CHEETAH_NOINLINE static void gf8_mac_rmw_1src_8out_zmm(uint8_t* const* __restrict dsts,
                                                           const uint8_t* __restrict s0,
                                                           const uint8_t* __restrict s1,
                                                           const uint8_t* __restrict coeffs,
                                                           size_t len) noexcept {
        static_assert(Rows >= 1u && Rows <= 8u, "1..8 RMW rows");
        constexpr uint32_t kMulStart = Row0Ones ? 1u : 0u;
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        const auto* tbl = kNibblePairTbl.entry;
        __m512i t_lo[Rows];
        __m512i t_hi[Rows];
        avx512_unroll<kMulStart, Rows>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            const uint8_t c = coeffs[r];
            t_lo[r] = avx512_broadcast_16B(tbl[c].lo);
            t_hi[r] = avx512_broadcast_16B(tbl[c].hi);
        });
        size_t pos = 0u;
        if constexpr ((Rows - kMulStart) <= 5u) {
#if defined(__clang__)
#pragma clang loop unroll(disable) vectorize(disable)
#endif
        for (; pos + 256u <= len; pos += 256u) {
            __m512i lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
            {
                __m512i x0 = _mm512_loadu_si512(s0 + pos);
                __m512i x1 = _mm512_loadu_si512(s0 + pos + 64u);
                __m512i x2 = _mm512_loadu_si512(s0 + pos + 128u);
                __m512i x3 = _mm512_loadu_si512(s0 + pos + 192u);
                if constexpr (HasXorSrc) {
                    x0 = _mm512_xor_si512(x0, _mm512_loadu_si512(s1 + pos));
                    x1 = _mm512_xor_si512(x1, _mm512_loadu_si512(s1 + pos + 64u));
                    x2 = _mm512_xor_si512(x2, _mm512_loadu_si512(s1 + pos + 128u));
                    x3 = _mm512_xor_si512(x3, _mm512_loadu_si512(s1 + pos + 192u));
                }
                if constexpr (Row0Ones) {
                    uint8_t* __restrict d0 = dsts[0] + pos;
                    _mm512_storeu_si512(d0,        _mm512_xor_si512(_mm512_loadu_si512(d0),        x0));
                    _mm512_storeu_si512(d0 + 64u,  _mm512_xor_si512(_mm512_loadu_si512(d0 + 64u),  x1));
                    _mm512_storeu_si512(d0 + 128u, _mm512_xor_si512(_mm512_loadu_si512(d0 + 128u), x2));
                    _mm512_storeu_si512(d0 + 192u, _mm512_xor_si512(_mm512_loadu_si512(d0 + 192u), x3));
                }
                lo0 = _mm512_and_si512(x0, mask_0f);
                hi0 = _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f);
                lo1 = _mm512_and_si512(x1, mask_0f);
                hi1 = _mm512_and_si512(_mm512_srli_epi16(x1, 4), mask_0f);
                lo2 = _mm512_and_si512(x2, mask_0f);
                hi2 = _mm512_and_si512(_mm512_srli_epi16(x2, 4), mask_0f);
                lo3 = _mm512_and_si512(x3, mask_0f);
                hi3 = _mm512_and_si512(_mm512_srli_epi16(x3, 4), mask_0f);
            }
            if constexpr (kMulStart < Rows) {
                avx512_unroll<kMulStart, Rows>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = decltype(idx)::value;
                    uint8_t* __restrict dr = dsts[r] + pos;
                    _mm512_storeu_si512(dr, _mm512_ternarylogic_epi64(
                        _mm512_loadu_si512(dr), _mm512_shuffle_epi8(t_lo[r], lo0), _mm512_shuffle_epi8(t_hi[r], hi0), 0x96));
                    _mm512_storeu_si512(dr + 64u, _mm512_ternarylogic_epi64(
                        _mm512_loadu_si512(dr + 64u), _mm512_shuffle_epi8(t_lo[r], lo1), _mm512_shuffle_epi8(t_hi[r], hi1), 0x96));
                    _mm512_storeu_si512(dr + 128u, _mm512_ternarylogic_epi64(
                        _mm512_loadu_si512(dr + 128u), _mm512_shuffle_epi8(t_lo[r], lo2), _mm512_shuffle_epi8(t_hi[r], hi2), 0x96));
                    _mm512_storeu_si512(dr + 192u, _mm512_ternarylogic_epi64(
                        _mm512_loadu_si512(dr + 192u), _mm512_shuffle_epi8(t_lo[r], lo3), _mm512_shuffle_epi8(t_hi[r], hi3), 0x96));
                });
            }
        }
        }
#if defined(__clang__)
#pragma clang loop unroll(disable) vectorize(disable)
#endif
        for (; pos + 64u <= len; pos += 64u) {
            __m512i x0 = _mm512_loadu_si512(s0 + pos);
            if constexpr (HasXorSrc) x0 = _mm512_xor_si512(x0, _mm512_loadu_si512(s1 + pos));
            if constexpr (Row0Ones) {
                uint8_t* __restrict d0 = dsts[0] + pos;
                _mm512_storeu_si512(d0, _mm512_xor_si512(_mm512_loadu_si512(d0), x0));
            }
            if constexpr (kMulStart < Rows) {
                const __m512i lo0 = _mm512_and_si512(x0, mask_0f);
                const __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f);
                avx512_unroll<kMulStart, Rows>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = decltype(idx)::value;
                    uint8_t* __restrict dr = dsts[r] + pos;
                    const __m512i a0 = _mm512_ternarylogic_epi64(
                        _mm512_loadu_si512(dr),
                        _mm512_shuffle_epi8(t_lo[r], lo0),
                        _mm512_shuffle_epi8(t_hi[r], hi0),
                        0x96);
                    _mm512_storeu_si512(dr, a0);
                });
            }
        }
        if (pos < len) {
            const __mmask64 km = (uint64_t{1} << static_cast<uint32_t>(len - pos)) - uint64_t{1};
            __m512i x0 = _mm512_maskz_loadu_epi8(km, s0 + pos);
            if constexpr (HasXorSrc) x0 = _mm512_xor_si512(x0, _mm512_maskz_loadu_epi8(km, s1 + pos));
            if constexpr (Row0Ones) {
                uint8_t* __restrict d0 = dsts[0] + pos;
                _mm512_mask_storeu_epi8(d0, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d0), x0));
            }
            if constexpr (kMulStart < Rows) {
                const __m512i lo0 = _mm512_and_si512(x0, mask_0f);
                const __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f);
                avx512_unroll<kMulStart, Rows>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = decltype(idx)::value;
                    uint8_t* __restrict dr = dsts[r] + pos;
                    const __m512i a0 = _mm512_ternarylogic_epi64(
                        _mm512_maskz_loadu_epi8(km, dr),
                        _mm512_shuffle_epi8(t_lo[r], lo0),
                        _mm512_shuffle_epi8(t_hi[r], hi0),
                        0x96);
                    _mm512_mask_storeu_epi8(dr, km, a0);
                });
            }
        }
        (void)s1;
        (void)coeffs;
    }

    static void gf8_mac_rmw_1src_8out(uint8_t* const dsts[8],
                                      uint32_t num_dst,
                                      const uint8_t* __restrict src,
                                      const uint8_t* __restrict src_xor,
                                      const uint8_t* __restrict coeffs,
                                      bool row0_is_ones,
                                      size_t len) noexcept {
        if (num_dst == 0u || num_dst > 8u || !src || len == 0u) return;
        if (src_xor != nullptr) {
            if (row0_is_ones) {
                switch (num_dst) {
                    case 8u: gf8_mac_rmw_1src_8out_zmm<8u, true, true>(dsts, src, src_xor, coeffs, len); break;
                    case 7u: gf8_mac_rmw_1src_8out_zmm<7u, true, true>(dsts, src, src_xor, coeffs, len); break;
                    case 6u: gf8_mac_rmw_1src_8out_zmm<6u, true, true>(dsts, src, src_xor, coeffs, len); break;
                    case 5u: gf8_mac_rmw_1src_8out_zmm<5u, true, true>(dsts, src, src_xor, coeffs, len); break;
                    case 4u: gf8_mac_rmw_1src_8out_zmm<4u, true, true>(dsts, src, src_xor, coeffs, len); break;
                    case 3u: gf8_mac_rmw_1src_8out_zmm<3u, true, true>(dsts, src, src_xor, coeffs, len); break;
                    case 2u: gf8_mac_rmw_1src_8out_zmm<2u, true, true>(dsts, src, src_xor, coeffs, len); break;
                    case 1u: gf8_mac_rmw_1src_8out_zmm<1u, true, true>(dsts, src, src_xor, coeffs, len); break;
                    default: break;
                }
            } else {
                switch (num_dst) {
                    case 8u: gf8_mac_rmw_1src_8out_zmm<8u, false, true>(dsts, src, src_xor, coeffs, len); break;
                    case 7u: gf8_mac_rmw_1src_8out_zmm<7u, false, true>(dsts, src, src_xor, coeffs, len); break;
                    case 6u: gf8_mac_rmw_1src_8out_zmm<6u, false, true>(dsts, src, src_xor, coeffs, len); break;
                    case 5u: gf8_mac_rmw_1src_8out_zmm<5u, false, true>(dsts, src, src_xor, coeffs, len); break;
                    case 4u: gf8_mac_rmw_1src_8out_zmm<4u, false, true>(dsts, src, src_xor, coeffs, len); break;
                    case 3u: gf8_mac_rmw_1src_8out_zmm<3u, false, true>(dsts, src, src_xor, coeffs, len); break;
                    case 2u: gf8_mac_rmw_1src_8out_zmm<2u, false, true>(dsts, src, src_xor, coeffs, len); break;
                    case 1u: gf8_mac_rmw_1src_8out_zmm<1u, false, true>(dsts, src, src_xor, coeffs, len); break;
                    default: break;
                }
            }
            return;
        }
        if (row0_is_ones) {
            switch (num_dst) {
                case 8u: gf8_mac_rmw_1src_8out_zmm<8u, true, false>(dsts, src, nullptr, coeffs, len); break;
                case 7u: gf8_mac_rmw_1src_8out_zmm<7u, true, false>(dsts, src, nullptr, coeffs, len); break;
                case 6u: gf8_mac_rmw_1src_8out_zmm<6u, true, false>(dsts, src, nullptr, coeffs, len); break;
                case 5u: gf8_mac_rmw_1src_8out_zmm<5u, true, false>(dsts, src, nullptr, coeffs, len); break;
                case 4u: gf8_mac_rmw_1src_8out_zmm<4u, true, false>(dsts, src, nullptr, coeffs, len); break;
                case 3u: gf8_mac_rmw_1src_8out_zmm<3u, true, false>(dsts, src, nullptr, coeffs, len); break;
                case 2u: gf8_mac_rmw_1src_8out_zmm<2u, true, false>(dsts, src, nullptr, coeffs, len); break;
                case 1u: xor_buf(dsts[0], src, len); break;
                default: break;
            }
        } else {
            switch (num_dst) {
                case 8u: gf8_mac_rmw_1src_8out_zmm<8u, false, false>(dsts, src, nullptr, coeffs, len); break;
                case 7u: gf8_mac_rmw_1src_8out_zmm<7u, false, false>(dsts, src, nullptr, coeffs, len); break;
                case 6u: gf8_mac_rmw_1src_8out_zmm<6u, false, false>(dsts, src, nullptr, coeffs, len); break;
                case 5u: gf8_mac_rmw_1src_8out_zmm<5u, false, false>(dsts, src, nullptr, coeffs, len); break;
                case 4u: gf8_mac_rmw_1src_8out_zmm<4u, false, false>(dsts, src, nullptr, coeffs, len); break;
                case 3u: gf8_mac_rmw_1src_8out_zmm<3u, false, false>(dsts, src, nullptr, coeffs, len); break;
                case 2u: gf8_mac_rmw_1src_8out_zmm<2u, false, false>(dsts, src, nullptr, coeffs, len); break;
                case 1u: gf8_mac_rmw_1src_8out_zmm<1u, false, false>(dsts, src, nullptr, coeffs, len); break;
                default: break;
            }
        }
    }

    template <uint32_t Rows, bool Row0Ones>
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((aligned(64)))
#endif
    CHEETAH_NOINLINE static void gf8_mac_rmw_4out_zmm(uint8_t* const dsts[4],
                                                      const uint8_t* const* __restrict srcs,
                                                      uint32_t num_src,
                                                      const uint8_t* __restrict row_major_mat,
                                                      size_t len) noexcept {
        if (num_src == 1u) {
            gf8_mac_rmw_1src_8out_zmm<Rows, Row0Ones, false>(dsts, srcs[0], nullptr, row_major_mat, len);
            return;
        }
        constexpr uint32_t kMulStart = Row0Ones ? 1u : 0u;
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        const auto* tbl = kNibblePairTbl.entry;
        size_t pos = 0u;
        for (; pos + 128u <= len; pos += 128u) {
            __m512i a0[Rows], a1[Rows];
            avx512_unroll<0u, Rows>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = decltype(idx)::value;
                a0[r] = _mm512_loadu_si512(dsts[r] + pos);
                a1[r] = _mm512_loadu_si512(dsts[r] + pos + 64u);
            });
            for (uint32_t u = 0u; u < num_src; ++u) {
                const __m512i x0 = _mm512_loadu_si512(srcs[u] + pos);
                const __m512i x1 = _mm512_loadu_si512(srcs[u] + pos + 64u);
                if constexpr (Row0Ones) {
                    a0[0] = _mm512_xor_si512(a0[0], x0);
                    a1[0] = _mm512_xor_si512(a1[0], x1);
                }
                if constexpr (kMulStart < Rows) {
                    const __m512i lo0 = _mm512_and_si512(x0, mask_0f);
                    const __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f);
                    const __m512i lo1 = _mm512_and_si512(x1, mask_0f);
                    const __m512i hi1 = _mm512_and_si512(_mm512_srli_epi16(x1, 4), mask_0f);
                    avx512_unroll<kMulStart, Rows>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                        constexpr uint32_t r = decltype(idx)::value;
                        const uint8_t c = row_major_mat[static_cast<size_t>(r) * num_src + u];
                        const __m512i t_lo = avx512_broadcast_16B(tbl[c].lo);
                        const __m512i t_hi = avx512_broadcast_16B(tbl[c].hi);
                        a0[r] = _mm512_ternarylogic_epi64(
                            a0[r], _mm512_shuffle_epi8(t_lo, lo0), _mm512_shuffle_epi8(t_hi, hi0), 0x96);
                        a1[r] = _mm512_ternarylogic_epi64(
                            a1[r], _mm512_shuffle_epi8(t_lo, lo1), _mm512_shuffle_epi8(t_hi, hi1), 0x96);
                    });
                }
            }
            avx512_unroll<0u, Rows>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = decltype(idx)::value;
                _mm512_storeu_si512(dsts[r] + pos, a0[r]);
                _mm512_storeu_si512(dsts[r] + pos + 64u, a1[r]);
            });
        }
        for (; pos + 64u <= len; pos += 64u) {
            __m512i a0[Rows];
            avx512_unroll<0u, Rows>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = decltype(idx)::value;
                a0[r] = _mm512_loadu_si512(dsts[r] + pos);
            });
            for (uint32_t u = 0u; u < num_src; ++u) {
                const __m512i x0 = _mm512_loadu_si512(srcs[u] + pos);
                if constexpr (Row0Ones) a0[0] = _mm512_xor_si512(a0[0], x0);
                if constexpr (kMulStart < Rows) {
                    const __m512i lo0 = _mm512_and_si512(x0, mask_0f);
                    const __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f);
                    avx512_unroll<kMulStart, Rows>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                        constexpr uint32_t r = decltype(idx)::value;
                        const uint8_t c = row_major_mat[static_cast<size_t>(r) * num_src + u];
                        const __m512i t_lo = avx512_broadcast_16B(tbl[c].lo);
                        const __m512i t_hi = avx512_broadcast_16B(tbl[c].hi);
                        a0[r] = _mm512_ternarylogic_epi64(
                            a0[r], _mm512_shuffle_epi8(t_lo, lo0), _mm512_shuffle_epi8(t_hi, hi0), 0x96);
                    });
                }
            }
            avx512_unroll<0u, Rows>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = decltype(idx)::value;
                _mm512_storeu_si512(dsts[r] + pos, a0[r]);
            });
        }
        if (pos < len) {
            const __mmask64 km = (uint64_t{1} << static_cast<uint32_t>(len - pos)) - uint64_t{1};
            __m512i a0[Rows];
            avx512_unroll<0u, Rows>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = decltype(idx)::value;
                a0[r] = _mm512_maskz_loadu_epi8(km, dsts[r] + pos);
            });
            for (uint32_t u = 0u; u < num_src; ++u) {
                const __m512i x0 = _mm512_maskz_loadu_epi8(km, srcs[u] + pos);
                if constexpr (Row0Ones) a0[0] = _mm512_xor_si512(a0[0], x0);
                if constexpr (kMulStart < Rows) {
                    const __m512i lo0 = _mm512_and_si512(x0, mask_0f);
                    const __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(x0, 4), mask_0f);
                    avx512_unroll<kMulStart, Rows>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                        constexpr uint32_t r = decltype(idx)::value;
                        const uint8_t c = row_major_mat[static_cast<size_t>(r) * num_src + u];
                        const __m512i t_lo = avx512_broadcast_16B(tbl[c].lo);
                        const __m512i t_hi = avx512_broadcast_16B(tbl[c].hi);
                        a0[r] = _mm512_ternarylogic_epi64(
                            a0[r], _mm512_shuffle_epi8(t_lo, lo0), _mm512_shuffle_epi8(t_hi, hi0), 0x96);
                    });
                }
            }
            avx512_unroll<0u, Rows>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = decltype(idx)::value;
                _mm512_mask_storeu_epi8(dsts[r] + pos, km, a0[r]);
            });
        }
        (void)row_major_mat;
    }

    static void gf8_mac_rmw_4out(uint8_t* const dsts[4],
                                 uint32_t num_dst,
                                 const uint8_t* const* __restrict srcs,
                                 uint32_t num_src,
                                 const uint8_t* __restrict row_major_mat,
                                 bool row0_is_ones,
                                 size_t len) noexcept {
        if (num_dst == 0u || num_src == 0u || len == 0u) return;
        if (row0_is_ones) {
            switch (num_dst) {
                case 4u: gf8_mac_rmw_4out_zmm<4u, true>(dsts, srcs, num_src, row_major_mat, len); break;
                case 3u: gf8_mac_rmw_4out_zmm<3u, true>(dsts, srcs, num_src, row_major_mat, len); break;
                case 2u: gf8_mac_rmw_4out_zmm<2u, true>(dsts, srcs, num_src, row_major_mat, len); break;
                case 1u: gf8_mac_rmw_4out_zmm<1u, true>(dsts, srcs, num_src, row_major_mat, len); break;
                default: break;
            }
        } else {
            switch (num_dst) {
                case 4u: gf8_mac_rmw_4out_zmm<4u, false>(dsts, srcs, num_src, row_major_mat, len); break;
                case 3u: gf8_mac_rmw_4out_zmm<3u, false>(dsts, srcs, num_src, row_major_mat, len); break;
                case 2u: gf8_mac_rmw_4out_zmm<2u, false>(dsts, srcs, num_src, row_major_mat, len); break;
                case 1u: gf8_mac_rmw_4out_zmm<1u, false>(dsts, srcs, num_src, row_major_mat, len); break;
                default: break;
            }
        }
    }

    // ========================================================================
    // 64B ALTMAP [32B lo | 32B hi] GF(2^16) Tower Primitives (128B ZMM + 64B YMM)
    // ========================================================================

    static CHEETAH_FORCE_INLINE void avx512_load_planar_128B(
        const uint8_t* ptr, __m512i& lo, __m512i& hi) noexcept {
        const __m512i p0 = _mm512_loadu_si512(ptr);
        const __m512i p1 = _mm512_loadu_si512(ptr + 64u);
        lo = _mm512_shuffle_i64x2(p0, p1, 0x44);
        hi = _mm512_shuffle_i64x2(p0, p1, 0xEE);
    }

    static CHEETAH_FORCE_INLINE void avx512_store_planar_128B(
        uint8_t* ptr, __m512i lo, __m512i hi) noexcept {
        _mm512_storeu_si512(ptr, _mm512_shuffle_i64x2(lo, hi, 0x44));
        _mm512_storeu_si512(ptr + 64u, _mm512_shuffle_i64x2(lo, hi, 0xEE));
    }

    CHEETAH_NOINLINE static void tower_scale_planar_general(uint8_t* dst, const uint8_t* src,
                                                            uint8_t k0, uint8_t k1, uint8_t k2,
                                                            size_t bytes) noexcept {
        const Avx512LutPair l0 = avx512_load_lut(kNibblePairTbl.entry, k0);
        const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, k1);
        const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, k2);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t off = 0u;
        for (; off + 128u <= bytes; off += 128u) {
            __m512i a0, a1;
            avx512_load_planar_128B(src + off, a0, a1);
            const __m512i lo_a = _mm512_and_si512(a0, mask_0f);
            const __m512i hi_a = _mm512_and_si512(_mm512_srli_epi16(a0, 4), mask_0f);
            const __m512i p0 = avx512_gf_mul_nib(lo_a, hi_a, l0);
            const __m512i lo_b = _mm512_and_si512(a1, mask_0f);
            const __m512i hi_b = _mm512_and_si512(_mm512_srli_epi16(a1, 4), mask_0f);
            const __m512i r0 = avx512_gf_mac_nib(p0, lo_b, hi_b, l1);
            const __m512i r1 = avx512_gf_mac_nib(p0, _mm512_xor_si512(lo_a, lo_b),
                                                 _mm512_xor_si512(hi_a, hi_b), l2);
            avx512_store_planar_128B(dst + off, r0, r1);
        }
        if (off + 64u <= bytes) {
            const __m256i m0f = _mm512_castsi512_si256(mask_0f);
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32u));
            const __m256i lo_a = _mm256_and_si256(a0, m0f);
            const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(a0, 4), m0f);
            const __m256i p0 = avx512_gf_mul_nib_256(
                lo_a, hi_a, Avx512LutPair256{_mm512_castsi512_si256(l0.lo), _mm512_castsi512_si256(l0.hi)});
            const __m256i lo_b = _mm256_and_si256(a1, m0f);
            const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(a1, 4), m0f);
            const __m256i r0 = avx512_gf_mac_nib_256(
                p0, lo_b, hi_b, Avx512LutPair256{_mm512_castsi512_si256(l1.lo), _mm512_castsi512_si256(l1.hi)});
            const __m256i r1 = avx512_gf_mac_nib_256(
                p0, _mm256_xor_si256(lo_a, lo_b), _mm256_xor_si256(hi_a, hi_b),
                Avx512LutPair256{_mm512_castsi512_si256(l2.lo), _mm512_castsi512_si256(l2.hi)});
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), r1);
        }
    }

    CHEETAH_NOINLINE static void tower_scale_xor_planar_general(uint8_t* __restrict dst,
                                                                const uint8_t* __restrict src,
                                                                uint8_t k0, uint8_t k1, uint8_t k2,
                                                                size_t bytes) noexcept {
        const Avx512LutPair l0 = avx512_load_lut(kNibblePairTbl.entry, k0);
        const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, k1);
        const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, k2);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t off = 0u;
        for (; off + 128u <= bytes; off += 128u) {
            __m512i a0, a1, d0, d1;
            avx512_load_planar_128B(src + off, a0, a1);
            avx512_load_planar_128B(dst + off, d0, d1);
            const __m512i lo_a = _mm512_and_si512(a0, mask_0f);
            const __m512i hi_a = _mm512_and_si512(_mm512_srli_epi16(a0, 4), mask_0f);
            const __m512i p0 = avx512_gf_mul_nib(lo_a, hi_a, l0);
            const __m512i lo_b = _mm512_and_si512(a1, mask_0f);
            const __m512i hi_b = _mm512_and_si512(_mm512_srli_epi16(a1, 4), mask_0f);
            d0 = avx512_gf_mac_nib(_mm512_xor_si512(d0, p0), lo_b, hi_b, l1);
            d1 = avx512_gf_mac_nib(_mm512_xor_si512(d1, p0),
                                   _mm512_xor_si512(lo_a, lo_b),
                                   _mm512_xor_si512(hi_a, hi_b), l2);
            avx512_store_planar_128B(dst + off, d0, d1);
        }
        if (off + 64u <= bytes) {
            const __m256i m0f = _mm512_castsi512_si256(mask_0f);
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32u));
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off));
            const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 32u));
            const __m256i lo_a = _mm256_and_si256(a0, m0f);
            const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(a0, 4), m0f);
            const __m256i p0 = avx512_gf_mul_nib_256(
                lo_a, hi_a, Avx512LutPair256{_mm512_castsi512_si256(l0.lo), _mm512_castsi512_si256(l0.hi)});
            const __m256i lo_b = _mm256_and_si256(a1, m0f);
            const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(a1, 4), m0f);
            const __m256i r0 = avx512_gf_mac_nib_256(
                _mm256_xor_si256(d0, p0), lo_b, hi_b,
                Avx512LutPair256{_mm512_castsi512_si256(l1.lo), _mm512_castsi512_si256(l1.hi)});
            const __m256i r1 = avx512_gf_mac_nib_256(
                _mm256_xor_si256(d1, p0), _mm256_xor_si256(lo_a, lo_b), _mm256_xor_si256(hi_a, hi_b),
                Avx512LutPair256{_mm512_castsi512_si256(l2.lo), _mm512_castsi512_si256(l2.hi)});
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), r1);
        }
    }

    static CHEETAH_FORCE_INLINE void avx512_tower_r2_fwd_step128(
        uint8_t* __restrict x, uint8_t* __restrict y, size_t off,
        Avx512LutPair l0, Avx512LutPair l1, Avx512LutPair l2, __m512i mask_0f) noexcept {
        __m512i x0, x1, y0, y1;
        avx512_load_planar_128B(x + off, x0, x1);
        avx512_load_planar_128B(y + off, y0, y1);
        const __m512i lo_a = _mm512_and_si512(y0, mask_0f);
        const __m512i hi_a = _mm512_and_si512(_mm512_srli_epi16(y0, 4), mask_0f);
        const __m512i p0 = avx512_gf_mul_nib(lo_a, hi_a, l0);
        const __m512i lo_b = _mm512_and_si512(y1, mask_0f);
        const __m512i hi_b = _mm512_and_si512(_mm512_srli_epi16(y1, 4), mask_0f);
        const __m512i nx0 = avx512_gf_mac_nib(_mm512_xor_si512(x0, p0), lo_b, hi_b, l1);
        const __m512i nx1 = avx512_gf_mac_nib(_mm512_xor_si512(x1, p0),
                                              _mm512_xor_si512(lo_a, lo_b),
                                              _mm512_xor_si512(hi_a, hi_b), l2);
        avx512_store_planar_128B(x + off, nx0, nx1);
        avx512_store_planar_128B(y + off, _mm512_xor_si512(nx0, y0), _mm512_xor_si512(nx1, y1));
    }

    static CHEETAH_FORCE_INLINE void avx512_tower_r2_fwd_step64(
        uint8_t* __restrict x, uint8_t* __restrict y, size_t off,
        Avx512LutPair l0, Avx512LutPair l1, Avx512LutPair l2, __m512i mask_0f) noexcept {
        const __m256i m0f = _mm512_castsi512_si256(mask_0f);
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + off));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + off + 32u));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + off));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + off + 32u));
        const __m256i lo_a = _mm256_and_si256(y0, m0f);
        const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(y0, 4), m0f);
        const __m256i p0 = avx512_gf_mul_nib_256(
            lo_a, hi_a, Avx512LutPair256{_mm512_castsi512_si256(l0.lo), _mm512_castsi512_si256(l0.hi)});
        const __m256i lo_b = _mm256_and_si256(y1, m0f);
        const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(y1, 4), m0f);
        const __m256i nx0 = avx512_gf_mac_nib_256(
            _mm256_xor_si256(x0, p0), lo_b, hi_b,
            Avx512LutPair256{_mm512_castsi512_si256(l1.lo), _mm512_castsi512_si256(l1.hi)});
        const __m256i nx1 = avx512_gf_mac_nib_256(
            _mm256_xor_si256(x1, p0), _mm256_xor_si256(lo_a, lo_b), _mm256_xor_si256(hi_a, hi_b),
            Avx512LutPair256{_mm512_castsi512_si256(l2.lo), _mm512_castsi512_si256(l2.hi)});
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + off), nx0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + off + 32u), nx1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + off), _mm256_xor_si256(nx0, y0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + off + 32u), _mm256_xor_si256(nx1, y1));
    }

    static CHEETAH_FORCE_INLINE void avx512_tower_r2_inv_step128(
        uint8_t* __restrict x, uint8_t* __restrict y, size_t off,
        Avx512LutPair l0, Avx512LutPair l1, Avx512LutPair l2, __m512i mask_0f) noexcept {
        __m512i x0, x1, y0, y1;
        avx512_load_planar_128B(x + off, x0, x1);
        avx512_load_planar_128B(y + off, y0, y1);
        const __m512i ny0 = _mm512_xor_si512(x0, y0);
        const __m512i ny1 = _mm512_xor_si512(x1, y1);
        avx512_store_planar_128B(y + off, ny0, ny1);
        const __m512i lo_a = _mm512_and_si512(ny0, mask_0f);
        const __m512i hi_a = _mm512_and_si512(_mm512_srli_epi16(ny0, 4), mask_0f);
        const __m512i p0 = avx512_gf_mul_nib(lo_a, hi_a, l0);
        const __m512i lo_b = _mm512_and_si512(ny1, mask_0f);
        const __m512i hi_b = _mm512_and_si512(_mm512_srli_epi16(ny1, 4), mask_0f);
        const __m512i nx0 = avx512_gf_mac_nib(_mm512_xor_si512(x0, p0), lo_b, hi_b, l1);
        const __m512i nx1 = avx512_gf_mac_nib(_mm512_xor_si512(x1, p0),
                                              _mm512_xor_si512(lo_a, lo_b),
                                              _mm512_xor_si512(hi_a, hi_b), l2);
        avx512_store_planar_128B(x + off, nx0, nx1);
    }

    static CHEETAH_FORCE_INLINE void avx512_tower_r2_inv_step64(
        uint8_t* __restrict x, uint8_t* __restrict y, size_t off,
        Avx512LutPair l0, Avx512LutPair l1, Avx512LutPair l2, __m512i mask_0f) noexcept {
        const __m256i m0f = _mm512_castsi512_si256(mask_0f);
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + off));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + off + 32u));
        const __m256i ny0 = _mm256_xor_si256(
            x0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + off)));
        const __m256i ny1 = _mm256_xor_si256(
            x1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + off + 32u)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + off), ny0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + off + 32u), ny1);
        const __m256i lo_a = _mm256_and_si256(ny0, m0f);
        const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(ny0, 4), m0f);
        const __m256i p0 = avx512_gf_mul_nib_256(
            lo_a, hi_a, Avx512LutPair256{_mm512_castsi512_si256(l0.lo), _mm512_castsi512_si256(l0.hi)});
        const __m256i lo_b = _mm256_and_si256(ny1, m0f);
        const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(ny1, 4), m0f);
        const __m256i nx0 = avx512_gf_mac_nib_256(
            _mm256_xor_si256(x0, p0), lo_b, hi_b,
            Avx512LutPair256{_mm512_castsi512_si256(l1.lo), _mm512_castsi512_si256(l1.hi)});
        const __m256i nx1 = avx512_gf_mac_nib_256(
            _mm256_xor_si256(x1, p0), _mm256_xor_si256(lo_a, lo_b), _mm256_xor_si256(hi_a, hi_b),
            Avx512LutPair256{_mm512_castsi512_si256(l2.lo), _mm512_castsi512_si256(l2.hi)});
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + off), nx0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + off + 32u), nx1);
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_planar_general(uint8_t* __restrict x,
                                                             uint8_t* __restrict y,
                                                             uint8_t k0, uint8_t k1, uint8_t k2,
                                                             size_t bytes) noexcept {
        const Avx512LutPair l0 = avx512_load_lut(kNibblePairTbl.entry, k0);
        const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, k1);
        const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, k2);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t off = 0u;
        for (; off + 128u <= bytes; off += 128u) {
            avx512_tower_r2_fwd_step128(x, y, off, l0, l1, l2, mask_0f);
        }
        if (off + 64u <= bytes) {
            avx512_tower_r2_fwd_step64(x, y, off, l0, l1, l2, mask_0f);
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_planar_general(uint8_t* __restrict x,
                                                             uint8_t* __restrict y,
                                                             uint8_t k0, uint8_t k1, uint8_t k2,
                                                             size_t bytes) noexcept {
        const Avx512LutPair l0 = avx512_load_lut(kNibblePairTbl.entry, k0);
        const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, k1);
        const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, k2);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t off = 0u;
        for (; off + 128u <= bytes; off += 128u) {
            avx512_tower_r2_inv_step128(x, y, off, l0, l1, l2, mask_0f);
        }
        if (off + 64u <= bytes) {
            avx512_tower_r2_inv_step64(x, y, off, l0, l1, l2, mask_0f);
        }
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_2pair_planar_general(
        uint8_t* __restrict x0, uint8_t* __restrict y0,
        uint8_t* __restrict x1, uint8_t* __restrict y1,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const Avx512LutPair l0 = avx512_load_lut(kNibblePairTbl.entry, k0);
        const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, k1);
        const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, k2);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t off = 0u;
        for (; off + 128u <= bytes; off += 128u) {
            avx512_tower_r2_fwd_step128(x0, y0, off, l0, l1, l2, mask_0f);
            avx512_tower_r2_fwd_step128(x1, y1, off, l0, l1, l2, mask_0f);
        }
        if (off + 64u <= bytes) {
            avx512_tower_r2_fwd_step64(x0, y0, off, l0, l1, l2, mask_0f);
            avx512_tower_r2_fwd_step64(x1, y1, off, l0, l1, l2, mask_0f);
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_2pair_planar_general(
        uint8_t* __restrict x0, uint8_t* __restrict y0,
        uint8_t* __restrict x1, uint8_t* __restrict y1,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const Avx512LutPair l0 = avx512_load_lut(kNibblePairTbl.entry, k0);
        const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, k1);
        const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, k2);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t off = 0u;
        for (; off + 128u <= bytes; off += 128u) {
            avx512_tower_r2_inv_step128(x0, y0, off, l0, l1, l2, mask_0f);
            avx512_tower_r2_inv_step128(x1, y1, off, l0, l1, l2, mask_0f);
        }
        if (off + 64u <= bytes) {
            avx512_tower_r2_inv_step64(x0, y0, off, l0, l1, l2, mask_0f);
            avx512_tower_r2_inv_step64(x1, y1, off, l0, l1, l2, mask_0f);
        }
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_planar_general_batch(
        uint8_t* base, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const Avx512LutPair l0 = avx512_load_lut(kNibblePairTbl.entry, k0);
        const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, k1);
        const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, k2);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* x = base + static_cast<size_t>(r) * row_stride;
            uint8_t* y = x + pair_step;
            size_t off = 0u;
            for (; off + 128u <= bytes; off += 128u) {
                avx512_tower_r2_fwd_step128(x, y, off, l0, l1, l2, mask_0f);
            }
            if (off + 64u <= bytes) {
                avx512_tower_r2_fwd_step64(x, y, off, l0, l1, l2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_planar_general_batch(
        uint8_t* base, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const Avx512LutPair l0 = avx512_load_lut(kNibblePairTbl.entry, k0);
        const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, k1);
        const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, k2);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* x = base + static_cast<size_t>(r) * row_stride;
            uint8_t* y = x + pair_step;
            size_t off = 0u;
            for (; off + 128u <= bytes; off += 128u) {
                avx512_tower_r2_inv_step128(x, y, off, l0, l1, l2, mask_0f);
            }
            if (off + 64u <= bytes) {
                avx512_tower_r2_inv_step64(x, y, off, l0, l1, l2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_2batch_planar_general(
        uint8_t* base0, uint8_t* base1, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const Avx512LutPair l0 = avx512_load_lut(kNibblePairTbl.entry, k0);
        const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, k1);
        const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, k2);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* x = base0 + static_cast<size_t>(r) * row_stride;
            uint8_t* y = x + pair_step;
            size_t off = 0u;
            for (; off + 128u <= bytes; off += 128u) {
                avx512_tower_r2_fwd_step128(x, y, off, l0, l1, l2, mask_0f);
            }
            if (off + 64u <= bytes) {
                avx512_tower_r2_fwd_step64(x, y, off, l0, l1, l2, mask_0f);
            }
        }
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* x = base1 + static_cast<size_t>(r) * row_stride;
            uint8_t* y = x + pair_step;
            size_t off = 0u;
            for (; off + 128u <= bytes; off += 128u) {
                avx512_tower_r2_fwd_step128(x, y, off, l0, l1, l2, mask_0f);
            }
            if (off + 64u <= bytes) {
                avx512_tower_r2_fwd_step64(x, y, off, l0, l1, l2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_2batch_planar_general(
        uint8_t* base0, uint8_t* base1, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const Avx512LutPair l0 = avx512_load_lut(kNibblePairTbl.entry, k0);
        const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, k1);
        const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, k2);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* x = base0 + static_cast<size_t>(r) * row_stride;
            uint8_t* y = x + pair_step;
            size_t off = 0u;
            for (; off + 128u <= bytes; off += 128u) {
                avx512_tower_r2_inv_step128(x, y, off, l0, l1, l2, mask_0f);
            }
            if (off + 64u <= bytes) {
                avx512_tower_r2_inv_step64(x, y, off, l0, l1, l2, mask_0f);
            }
        }
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* x = base1 + static_cast<size_t>(r) * row_stride;
            uint8_t* y = x + pair_step;
            size_t off = 0u;
            for (; off + 128u <= bytes; off += 128u) {
                avx512_tower_r2_inv_step128(x, y, off, l0, l1, l2, mask_0f);
            }
            if (off + 64u <= bytes) {
                avx512_tower_r2_inv_step64(x, y, off, l0, l1, l2, mask_0f);
            }
        }
    }

    // ========================================================================
    // Multi-Row GF(2^16) Direct MatMul (XFER-02 + XFER-05: 3-pass 25/32 ZMMs)
    // ========================================================================

    template <uint32_t NR>
    CHEETAH_NOINLINE static void gf16_matmul_tail64_ymm(uint8_t* const (&dp)[NR],
                                                        const uint8_t* const* sp,
                                                        uint32_t jb,
                                                        const Avx512Tw16Bytes (*mt)[NR],
                                                        size_t off,
                                                        bool load_dst,
                                                        bool load_interleaved,
                                                        bool store_interleaved) noexcept {
        const NibblePair* tbl = kNibblePairTbl.entry;
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        __m256i a0[NR];
        __m256i a1[NR];
        if (load_dst) {
            if (load_interleaved) {
                const __m512i shuf = _mm512_load_si512(avx512_pin_ptr(kAvx512DeinterleaveShuf));
                const __m512i perm = _mm512_load_si512(avx512_pin_ptr(kAvx512DeinterleavePermQ));
                avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = decltype(idx)::value;
                    const __m512i p = avx512_deinterleave_pkt(_mm512_loadu_si512(dp[r] + off), shuf, perm);
                    a0[r] = _mm512_castsi512_si256(p);
                    a1[r] = _mm512_extracti64x4_epi64(p, 1);
                });
            } else {
                avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = decltype(idx)::value;
                    a0[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp[r] + off));
                    a1[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp[r] + off + 32u));
                });
            }
        } else {
            const __m256i z = _mm256_setzero_si256();
            avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = decltype(idx)::value;
                a0[r] = z;
                a1[r] = z;
            });
        }
        for (uint32_t j = 0u; j < jb; ++j) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[j] + off));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp[j] + off + 32u));
            avx512_matmul_gf16_accum_col_256<NR>(v0, v1, tbl, mt[j], m0f, a0, a1);
        }
        if (store_interleaved) {
            const __m512i perm = _mm512_load_si512(avx512_pin_ptr(kAvx512InterleavePermQ));
            const __m512i shuf = _mm512_load_si512(avx512_pin_ptr(kAvx512InterleaveShuf));
            avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = decltype(idx)::value;
                const __m512i p = _mm512_inserti64x4(_mm512_castsi256_si512(a0[r]), a1[r], 1);
                _mm512_storeu_si512(dp[r] + off, avx512_interleave_pkt(p, perm, shuf));
            });
        } else {
            avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = decltype(idx)::value;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp[r] + off), a0[r]);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp[r] + off + 32u), a1[r]);
            });
        }
    }

    template <uint32_t NR>
    CHEETAH_NOINLINE static void gf16_matmul_tile_zmm(uint8_t* const (&dp)[NR],
                                                      const uint8_t* const* sp,
                                                      uint32_t jb,
                                                      const Avx512Tw16Bytes (*mt)[NR],
                                                      size_t tlen,
                                                      bool load_dst,
                                                      bool load_interleaved,
                                                      bool store_interleaved) noexcept {
        const NibblePair* tbl = kNibblePairTbl.entry;
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t off = 0u;
        for (; off + 128u <= tlen; off += 128u) {
            __m512i a0[NR];
            __m512i a1[NR];
            if (load_dst) {
                if (load_interleaved) {
                    const __m512i shuf = _mm512_load_si512(avx512_pin_ptr(kAvx512DeinterleaveShuf));
                    const __m512i perm = _mm512_load_si512(avx512_pin_ptr(kAvx512DeinterleavePermQ));
                    avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                        constexpr uint32_t r = decltype(idx)::value;
                        const __m512i p0 = avx512_deinterleave_pkt(_mm512_loadu_si512(dp[r] + off), shuf, perm);
                        const __m512i p1 = avx512_deinterleave_pkt(_mm512_loadu_si512(dp[r] + off + 64u), shuf, perm);
                        a0[r] = _mm512_shuffle_i64x2(p0, p1, 0x44);
                        a1[r] = _mm512_shuffle_i64x2(p0, p1, 0xEE);
                    });
                } else {
                    avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                        constexpr uint32_t r = decltype(idx)::value;
                        avx512_load_planar_128B(dp[r] + off, a0[r], a1[r]);
                    });
                }
            } else {
                const __m512i z = _mm512_setzero_si512();
                avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = decltype(idx)::value;
                    a0[r] = z;
                    a1[r] = z;
                });
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                __m512i v0, v1;
                avx512_load_planar_128B(sp[j] + off, v0, v1);
                avx512_matmul_gf16_accum_col<NR>(v0, v1, tbl, mt[j], mask_0f, a0, a1);
            }
            if (store_interleaved) {
                const __m512i perm = _mm512_load_si512(avx512_pin_ptr(kAvx512InterleavePermQ));
                const __m512i shuf = _mm512_load_si512(avx512_pin_ptr(kAvx512InterleaveShuf));
                avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = decltype(idx)::value;
                    const __m512i p0 = _mm512_shuffle_i64x2(a0[r], a1[r], 0x44);
                    const __m512i p1 = _mm512_shuffle_i64x2(a0[r], a1[r], 0xEE);
                    _mm512_storeu_si512(dp[r] + off, avx512_interleave_pkt(p0, perm, shuf));
                    _mm512_storeu_si512(dp[r] + off + 64u, avx512_interleave_pkt(p1, perm, shuf));
                });
            } else {
                avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = decltype(idx)::value;
                    avx512_store_planar_128B(dp[r] + off, a0[r], a1[r]);
                });
            }
        }
        if (off + 64u <= tlen) {
            gf16_matmul_tail64_ymm<NR>(dp, sp, jb, mt, off,
                                       load_dst, load_interleaved, store_interleaved);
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
                for (uint32_t r = 0u; r < num_dst; ++r) {
                    std::memset(dsts[r] + dst_offset, 0, len);
                }
            }
            return;
        }
        constexpr uint32_t kSrcBatch = 8u;
        constexpr size_t kTileBytes = 256u;
        alignas(64) uint8_t src_pack[kSrcBatch][kTileBytes];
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

                // Deinterleave each source ONCE per (pos, cb) tile across all num_dst rows (M*K -> K)!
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
                for (; num_dst - r0 >= 8u; r0 += 8u) {
                    uint8_t* dp[8];
                    Avx512Tw16Bytes mt[kSrcBatch][8];
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        dp[r] = dsts[r0 + r] + dst_offset + pos;
                        const cheetah_core::TowerTwiddle* trow =
                            row_major_tw + static_cast<size_t>(r0 + r) * num_src + cb;
                        for (uint32_t j = 0u; j < jb; ++j) {
                            mt[j][r] = Avx512Tw16Bytes{trow[j].k0, trow[j].k1, trow[j].k2};
                        }
                    }
                    gf16_matmul_tile_zmm<8u>(dp, s_ptrs, jb, mt, tlen,
                                             load_dst, load_interleaved, store_interleaved);
                }
                if (num_dst - r0 >= 4u) {
                    uint8_t* dp[4];
                    Avx512Tw16Bytes mt[kSrcBatch][4];
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        dp[r] = dsts[r0 + r] + dst_offset + pos;
                        const cheetah_core::TowerTwiddle* trow =
                            row_major_tw + static_cast<size_t>(r0 + r) * num_src + cb;
                        for (uint32_t j = 0u; j < jb; ++j) {
                            mt[j][r] = Avx512Tw16Bytes{trow[j].k0, trow[j].k1, trow[j].k2};
                        }
                    }
                    gf16_matmul_tile_zmm<4u>(dp, s_ptrs, jb, mt, tlen,
                                             load_dst, load_interleaved, store_interleaved);
                    r0 += 4u;
                }
                if (num_dst - r0 >= 2u) {
                    uint8_t* dp[2];
                    Avx512Tw16Bytes mt[kSrcBatch][2];
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        dp[r] = dsts[r0 + r] + dst_offset + pos;
                        const cheetah_core::TowerTwiddle* trow =
                            row_major_tw + static_cast<size_t>(r0 + r) * num_src + cb;
                        for (uint32_t j = 0u; j < jb; ++j) {
                            mt[j][r] = Avx512Tw16Bytes{trow[j].k0, trow[j].k1, trow[j].k2};
                        }
                    }
                    gf16_matmul_tile_zmm<2u>(dp, s_ptrs, jb, mt, tlen,
                                             load_dst, load_interleaved, store_interleaved);
                    r0 += 2u;
                }
                if (r0 < num_dst) {
                    uint8_t* dp[1] = {dsts[r0] + dst_offset + pos};
                    Avx512Tw16Bytes mt[kSrcBatch][1];
                    const cheetah_core::TowerTwiddle* trow =
                        row_major_tw + static_cast<size_t>(r0) * num_src + cb;
                    for (uint32_t j = 0u; j < jb; ++j) {
                        mt[j][0] = Avx512Tw16Bytes{trow[j].k0, trow[j].k1, trow[j].k2};
                    }
                    gf16_matmul_tile_zmm<1u>(dp, s_ptrs, jb, mt, tlen,
                                             load_dst, load_interleaved, store_interleaved);
                }
                cb += jb;
            }
        }
    }

    // ========================================================================
    // Register-Resident GF(2^32) Barycentric Accumulator (256B ZMM + 128B YMM + 64B XMM)
    // ========================================================================

    template <uint32_t NR>
    CHEETAH_NOINLINE static void bary_accum_gf32_tile(uint8_t* const (&dp)[NR],
                                                      const uint8_t* const* srcs,
                                                      uint32_t jb,
                                                      const Avx512Tw32Bytes (*mt)[NR],
                                                      size_t off,
                                                      size_t len,
                                                      bool first_batch) noexcept {
        const NibblePair* tbl = kNibblePairTbl.entry;
        const size_t full128 = len & ~size_t{127u};
        size_t pos = 0u;

        // 256B = two 128B packets [32B x 4] processed in 512-bit ZMM (27/32 ZMMs for NR=3, 0 spills).
        if (pos + 256u <= full128) {
            const __m512i mask_0f = _mm512_set1_epi8(0x0F);
            for (; pos + 256u <= full128; pos += 256u) {
                const size_t cur = off + pos;
                __m512i a0[NR], a1[NR], a2[NR], a3[NR];
                if (first_batch) {
                    const __m512i z = _mm512_setzero_si512();
                    avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                        constexpr uint32_t r = decltype(idx)::value;
                        a0[r] = z; a1[r] = z; a2[r] = z; a3[r] = z;
                    });
                } else {
                    avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                        constexpr uint32_t r = decltype(idx)::value;
                        const uint8_t* p = dp[r] + cur;
                        const __m512i p0 = _mm512_loadu_si512(p);
                        const __m512i p1 = _mm512_loadu_si512(p + 64u);
                        const __m512i q0 = _mm512_loadu_si512(p + 128u);
                        const __m512i q1 = _mm512_loadu_si512(p + 192u);
                        a0[r] = _mm512_shuffle_i64x2(p0, q0, 0x44);
                        a1[r] = _mm512_shuffle_i64x2(p0, q0, 0xEE);
                        a2[r] = _mm512_shuffle_i64x2(p1, q1, 0x44);
                        a3[r] = _mm512_shuffle_i64x2(p1, q1, 0xEE);
                    });
                }
                for (uint32_t j = 0u; j < jb; ++j) {
                    const uint8_t* s = srcs[j] + cur;
                    const __m512i p0 = _mm512_loadu_si512(s);
                    const __m512i p1 = _mm512_loadu_si512(s + 64u);
                    const __m512i q0 = _mm512_loadu_si512(s + 128u);
                    const __m512i q1 = _mm512_loadu_si512(s + 192u);
                    const __m512i v0 = _mm512_shuffle_i64x2(p0, q0, 0x44);
                    const __m512i v1 = _mm512_shuffle_i64x2(p0, q0, 0xEE);
                    const __m512i v2 = _mm512_shuffle_i64x2(p1, q1, 0x44);
                    const __m512i v3 = _mm512_shuffle_i64x2(p1, q1, 0xEE);
                    avx512_matmul_gf32_accum_col<NR>(v0, v1, v2, v3, tbl, mt[j], mask_0f, a0, a1, a2, a3);
                }
                avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = decltype(idx)::value;
                    uint8_t* p = dp[r] + cur;
                    _mm512_storeu_si512(p, _mm512_shuffle_i64x2(a0[r], a1[r], 0x44));
                    _mm512_storeu_si512(p + 64u, _mm512_shuffle_i64x2(a2[r], a3[r], 0x44));
                    _mm512_storeu_si512(p + 128u, _mm512_shuffle_i64x2(a0[r], a1[r], 0xEE));
                    _mm512_storeu_si512(p + 192u, _mm512_shuffle_i64x2(a2[r], a3[r], 0xEE));
                });
            }
        }

        // Odd 128B packet [32B b0 | 32B b1 | 32B b2 | 32B b3] via 256-bit EVEX YMM (0 shuffles).
        if (pos + 128u <= full128) {
            const size_t cur = off + pos;
            const __m256i mask_0f = _mm256_set1_epi8(0x0F);
            __m256i a0[NR], a1[NR], a2[NR], a3[NR];
            if (first_batch) {
                const __m256i z = _mm256_setzero_si256();
                avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = decltype(idx)::value;
                    a0[r] = z; a1[r] = z; a2[r] = z; a3[r] = z;
                });
            } else {
                avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = decltype(idx)::value;
                    const uint8_t* p = dp[r] + cur;
                    a0[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
                    a1[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32u));
                    a2[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64u));
                    a3[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 96u));
                });
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                const uint8_t* s = srcs[j] + cur;
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32u));
                const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64u));
                const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96u));
                avx512_matmul_gf32_accum_col_256<NR>(v0, v1, v2, v3, tbl, mt[j], mask_0f, a0, a1, a2, a3);
            }
            avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = decltype(idx)::value;
                uint8_t* p = dp[r] + cur;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a0[r]);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 32u), a1[r]);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 64u), a2[r]);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 96u), a3[r]);
            });
            pos += 128u;
        }

        // Terminal 64B quarter-lane tail [16B b0 | 16B b1 | 16B b2 | 16B b3] via native EVEX XMM.
        if ((len & size_t{64u}) != 0u) {
            const size_t cur = off + full128;
            const __m128i mask_0f = _mm_set1_epi8(0x0F);
            __m128i a0[NR], a1[NR], a2[NR], a3[NR];
            if (first_batch) {
                const __m128i z = _mm_setzero_si128();
                avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = decltype(idx)::value;
                    a0[r] = z; a1[r] = z; a2[r] = z; a3[r] = z;
                });
            } else {
                avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = decltype(idx)::value;
                    const uint8_t* p = dp[r] + cur;
                    a0[r] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
                    a1[r] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16u));
                    a2[r] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32u));
                    a3[r] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48u));
                });
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                const uint8_t* s = srcs[j] + cur;
                const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
                const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16u));
                const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32u));
                const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48u));
                avx512_matmul_gf32_accum_col_128<NR>(v0, v1, v2, v3, tbl, mt[j], mask_0f, a0, a1, a2, a3);
            }
            avx512_unroll<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = decltype(idx)::value;
                uint8_t* p = dp[r] + cur;
                _mm_storeu_si128(reinterpret_cast<__m128i*>(p), a0[r]);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(p + 16u), a1[r]);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(p + 32u), a2[r]);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(p + 48u), a3[r]);
            });
        }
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
        constexpr uint32_t kSrcBatch = 32u;
        constexpr size_t kTileBytes = 1024u;
        for (size_t sb = 0u; sb < len; sb += kTileBytes) {
            const size_t tlen = ((len - sb) < kTileBytes) ? (len - sb) : kTileBytes;
            for (uint32_t cb = 0u; cb < count; cb += kSrcBatch) {
                const uint32_t jb = ((count - cb) < kSrcBatch) ? (count - cb) : kSrcBatch;
                const bool fb = first_batch && (cb == 0u);
                uint32_t d0 = 0u;
                while (d0 < k_out) {
                    const uint32_t rem = k_out - d0;
                    if (rem == 3u) {
                        uint8_t* dp[3] = {dsts[d0], dsts[d0 + 1u], dsts[d0 + 2u]};
                        Avx512Tw32Bytes mt[kSrcBatch][3];
                        uint32_t active = 0u;
                        const uint8_t* s_act[kSrcBatch];
                        for (uint32_t j = 0u; j < jb; ++j) {
                            const auto& t0 = tws[d0][cb + j];
                            const auto& t1 = tws[d0 + 1u][cb + j];
                            const auto& t2 = tws[d0 + 2u][cb + j];
                            if (t0.kind == cheetah_core::Twiddle32Kind::Zero &&
                                t1.kind == cheetah_core::Twiddle32Kind::Zero &&
                                t2.kind == cheetah_core::Twiddle32Kind::Zero) {
                                continue;
                            }
                            s_act[active] = srcs[cb + j];
                            mt[active][0] = avx512_tw32_to_bytes(t0);
                            mt[active][1] = avx512_tw32_to_bytes(t1);
                            mt[active][2] = avx512_tw32_to_bytes(t2);
                            ++active;
                        }
                        if (active == 0u) {
                            if (fb) {
                                for (uint32_t r = 0u; r < 3u; ++r) std::memset(dp[r] + off + sb, 0, tlen);
                            }
                        } else {
                            bary_accum_gf32_tile<3u>(dp, s_act, active, mt, off + sb, tlen, fb);
                        }
                        d0 += 3u;
                    } else if (rem >= 2u) {
                        uint8_t* dp[2] = {dsts[d0], dsts[d0 + 1u]};
                        Avx512Tw32Bytes mt[kSrcBatch][2];
                        uint32_t active = 0u;
                        const uint8_t* s_act[kSrcBatch];
                        for (uint32_t j = 0u; j < jb; ++j) {
                            const auto& t0 = tws[d0][cb + j];
                            const auto& t1 = tws[d0 + 1u][cb + j];
                            if (t0.kind == cheetah_core::Twiddle32Kind::Zero &&
                                t1.kind == cheetah_core::Twiddle32Kind::Zero) {
                                continue;
                            }
                            s_act[active] = srcs[cb + j];
                            mt[active][0] = avx512_tw32_to_bytes(t0);
                            mt[active][1] = avx512_tw32_to_bytes(t1);
                            ++active;
                        }
                        if (active == 0u) {
                            if (fb) {
                                std::memset(dp[0] + off + sb, 0, tlen);
                                std::memset(dp[1] + off + sb, 0, tlen);
                            }
                        } else {
                            bary_accum_gf32_tile<2u>(dp, s_act, active, mt, off + sb, tlen, fb);
                        }
                        d0 += 2u;
                    } else {
                        uint8_t* dp[1] = {dsts[d0]};
                        Avx512Tw32Bytes mt[kSrcBatch][1];
                        uint32_t active = 0u;
                        const uint8_t* s_act[kSrcBatch];
                        for (uint32_t j = 0u; j < jb; ++j) {
                            const auto& t0 = tws[d0][cb + j];
                            if (t0.kind == cheetah_core::Twiddle32Kind::Zero) continue;
                            s_act[active] = srcs[cb + j];
                            mt[active][0] = avx512_tw32_to_bytes(t0);
                            ++active;
                        }
                        if (active == 0u) {
                            if (fb) std::memset(dp[0] + off + sb, 0, tlen);
                        } else {
                            bary_accum_gf32_tile<1u>(dp, s_act, active, mt, off + sb, tlen, fb);
                        }
                        d0 += 1u;
                    }
                }
            }
        }
    }

    // ========================================================================
    // SIMD FWHT Mod 65535 (XFER-14: Fused 6-Stage ZMM r64 + 32-Lane Multiply)
    // ========================================================================

    static inline void fwht_stages_from_64(uint16_t* data, uint32_t n, uint32_t start_dist,
                                           __m512i all_ones, __m512i one) noexcept {
        for (uint32_t dist = start_dist; dist < n; dist <<= 1u) {
            const uint32_t step = dist << 1u;
            for (uint32_t base = 0u; base < n; base += step) {
                uint16_t* pa = data + base;
                uint16_t* pb = pa + dist;
                for (uint32_t j = 0u; j < dist; j += 64u) {
                    __m512i a0 = _mm512_loadu_si512(pa + j);
                    __m512i b0 = _mm512_loadu_si512(pb + j);
                    __m512i a1 = _mm512_loadu_si512(pa + j + 32u);
                    __m512i b1 = _mm512_loadu_si512(pb + j + 32u);
                    avx512_fwht_bfly_512(a0, b0, all_ones, one);
                    avx512_fwht_bfly_512(a1, b1, all_ones, one);
                    _mm512_storeu_si512(pa + j, a0);
                    _mm512_storeu_si512(pb + j, b0);
                    _mm512_storeu_si512(pa + j + 32u, a1);
                    _mm512_storeu_si512(pb + j + 32u, b1);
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
        if (n == 16u) {
            const __m128i shuf128 = _mm_load_si128(reinterpret_cast<const __m128i*>(kAvx512FwhtShuf64));
            const __m128i all_ones128 = _mm_set1_epi16(-1);
            const __m128i one128 = _mm_set1_epi16(1);
            __m128i v0 = avx512_canon_mod65535_128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(data)), all_ones128);
            __m128i v1 = avx512_canon_mod65535_128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 8u)), all_ones128);
            __m128i p0 = _mm_shuffle_epi8(v0, shuf128);
            __m128i p1 = _mm_shuffle_epi8(v1, shuf128);
            __m128i a = _mm_unpacklo_epi64(p0, p1);
            __m128i b = _mm_unpackhi_epi64(p0, p1);
            avx512_fwht_bfly_128(a, b, all_ones128, one128);
            p0 = _mm_shuffle_epi8(a, shuf128);
            p1 = _mm_shuffle_epi8(b, shuf128);
            a = _mm_unpacklo_epi64(p0, p1);
            b = _mm_unpackhi_epi64(p0, p1);
            avx512_fwht_bfly_128(a, b, all_ones128, one128);
            p0 = _mm_shuffle_epi8(a, shuf128);
            p1 = _mm_shuffle_epi8(b, shuf128);
            a = _mm_unpacklo_epi64(p0, p1);
            b = _mm_unpackhi_epi64(p0, p1);
            avx512_fwht_bfly_128(a, b, all_ones128, one128);
            p0 = _mm_shuffle_epi8(a, shuf128);
            p1 = _mm_shuffle_epi8(b, shuf128);
            v0 = _mm_unpacklo_epi64(p0, p1);
            v1 = _mm_unpackhi_epi64(p0, p1);
            avx512_fwht_bfly_128(v0, v1, all_ones128, one128);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(data), v0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(data + 8u), v1);
            return;
        }
        if (n == 32u) {
            const __m256i all_ones = _mm256_set1_epi16(-1);
            const __m256i one = _mm256_set1_epi16(1);
            const __m256i shuf = _mm256_load_si256(reinterpret_cast<const __m256i*>(kAvx512FwhtShuf64));
            __m256i v0 = avx512_canon_mod65535_256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data)), all_ones);
            __m256i v1 = avx512_canon_mod65535_256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + 16u)), all_ones);
            avx512_fwht_r32_fused(v0, v1, shuf, all_ones, one);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(data), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + 16u), v1);
            return;
        }
        const __m512i all_ones = _mm512_set1_epi16(-1);
        const __m512i one = _mm512_set1_epi16(1);
        const __m512i shuf = _mm512_load_si512(kAvx512FwhtShuf64);
        const uint32_t tile_n = (n < 4096u) ? n : 4096u;
        for (uint32_t t_base = 0u; t_base < n; t_base += tile_n) {
            uint16_t* tile = data + t_base;
            for (uint32_t base = 0u; base < tile_n; base += 64u) {
                __m512i v0 = avx512_canon_mod65535_512(_mm512_loadu_si512(tile + base), all_ones);
                __m512i v1 = avx512_canon_mod65535_512(_mm512_loadu_si512(tile + base + 32u), all_ones);
                avx512_fwht_r64_fused(v0, v1, shuf, all_ones, one);
                _mm512_storeu_si512(tile + base, v0);
                _mm512_storeu_si512(tile + base + 32u, v1);
            }
            if (tile_n > 64u) {
                fwht_stages_from_64(tile, tile_n, 64u, all_ones, one);
            }
        }
        if (n > tile_n) {
            fwht_stages_from_64(data, n, tile_n, all_ones, one);
        }
    }

    CHEETAH_NOINLINE static void fwht_mul_mod65535_u16(uint16_t* __restrict dst,
                                                       const uint16_t* __restrict ker,
                                                       uint32_t n) noexcept {
        const __m512i all_ones = _mm512_set1_epi16(-1);
        const __m512i one = _mm512_set1_epi16(1);
        uint32_t i = 0u;
        for (; n - i >= 64u; i += 64u) {
            const __m512i a0 = _mm512_loadu_si512(dst + i);
            const __m512i b0 = _mm512_loadu_si512(ker + i);
            const __m512i a1 = _mm512_loadu_si512(dst + i + 32u);
            const __m512i b1 = _mm512_loadu_si512(ker + i + 32u);
            const __m512i lo0 = _mm512_mullo_epi16(a0, b0);
            const __m512i hi0 = _mm512_mulhi_epu16(a0, b0);
            const __m512i lo1 = _mm512_mullo_epi16(a1, b1);
            const __m512i hi1 = _mm512_mulhi_epu16(a1, b1);
            _mm512_storeu_si512(dst + i, avx512_add_mod65535_512(lo0, hi0, all_ones, one));
            _mm512_storeu_si512(dst + i + 32u, avx512_add_mod65535_512(lo1, hi1, all_ones, one));
        }
        for (; n - i >= 32u; i += 32u) {
            const __m512i a0 = _mm512_loadu_si512(dst + i);
            const __m512i b0 = _mm512_loadu_si512(ker + i);
            _mm512_storeu_si512(
                dst + i,
                avx512_add_mod65535_512(_mm512_mullo_epi16(a0, b0), _mm512_mulhi_epu16(a0, b0),
                                        all_ones, one));
        }
        for (; i < n; ++i) {
            const uint32_t p = static_cast<uint32_t>(dst[i]) * static_cast<uint32_t>(ker[i]);
            uint32_t r = (p & 65535u) + (p >> 16u);
            r = (r & 65535u) + (r >> 16u);
            if (r >= 65535u) r -= 65535u;
            dst[i] = static_cast<uint16_t>(r);
        }
    }

    static CHEETAH_FORCE_INLINE __m512i avx512_fwht16_i32(__m512i v) noexcept {
        __m512i sw = _mm512_shuffle_epi32(v, _MM_PERM_CDAB);
        v = _mm512_mask_sub_epi32(_mm512_add_epi32(v, sw), 0xAAAAu, sw, v);
        sw = _mm512_shuffle_epi32(v, _MM_PERM_BADC);
        v = _mm512_mask_sub_epi32(_mm512_add_epi32(v, sw), 0xCCCCu, sw, v);
        sw = _mm512_shuffle_i32x4(v, v, 0xB1);
        v = _mm512_mask_sub_epi32(_mm512_add_epi32(v, sw), 0xF0F0u, sw, v);
        sw = _mm512_shuffle_i32x4(v, v, 0x4E);
        v = _mm512_mask_sub_epi32(_mm512_add_epi32(v, sw), 0xFF00u, sw, v);
        return v;
    }

    CHEETAH_NOINLINE static void eval_locator_logs_gf8(const uint8_t* __restrict erased_parent,
                                                       const int32_t* __restrict fwht_log_g32,
                                                       uint32_t n_par,
                                                       uint32_t n_dim,
                                                       uint8_t* __restrict out_logs) noexcept {
        if (n_par == 0u || n_par > 256u || (n_par & (n_par - 1u)) != 0u) return;
        if (n_par < 16u) {
            int32_t f[16];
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
        alignas(64) int32_t f[256];
        const __m512i zero = _mm512_setzero_si512();
        for (uint32_t i = 0u; i < n_par; i += 16u) {
            const __m128i e8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(erased_parent + i));
            const __m512i e32 = _mm512_cvtepu8_epi32(e8);
            const __m512i v = _mm512_maskz_set1_epi32(_mm512_cmpneq_epi32_mask(e32, zero), 1);
            _mm512_store_si512(f + i, avx512_fwht16_i32(v));
        }
        for (uint32_t len = 16u; len < n_par; len <<= 1u) {
            const uint32_t step = len << 1u;
            for (uint32_t i = 0u; i < n_par; i += step) {
                for (uint32_t j = 0u; j < len; j += 16u) {
                    const __m512i u = _mm512_load_si512(f + i + j);
                    const __m512i w = _mm512_load_si512(f + i + j + len);
                    _mm512_store_si512(f + i + j, _mm512_add_epi32(u, w));
                    _mm512_store_si512(f + i + j + len, _mm512_sub_epi32(u, w));
                }
            }
        }
        for (uint32_t i = 0u; i < n_par; i += 16u) {
            const __m512i u = _mm512_load_si512(f + i);
            const __m512i g = _mm512_loadu_si512(fwht_log_g32 + i);
            _mm512_store_si512(f + i, avx512_fwht16_i32(_mm512_mullo_epi32(u, g)));
        }
        for (uint32_t len = 16u; len < n_par; len <<= 1u) {
            const uint32_t step = len << 1u;
            for (uint32_t i = 0u; i < n_par; i += step) {
                for (uint32_t j = 0u; j < len; j += 16u) {
                    const __m512i u = _mm512_load_si512(f + i + j);
                    const __m512i w = _mm512_load_si512(f + i + j + len);
                    _mm512_store_si512(f + i + j, _mm512_add_epi32(u, w));
                    _mm512_store_si512(f + i + j + len, _mm512_sub_epi32(u, w));
                }
            }
        }
        const __m128i vshift = _mm_cvtsi32_si128(static_cast<int>(n_dim));
        const __m512i v255 = _mm512_set1_epi32(255);
        for (uint32_t i = 0u; i < n_par; i += 16u) {
            __m512i v = _mm512_srl_epi32(_mm512_load_si512(f + i), vshift);
            v = _mm512_add_epi32(_mm512_and_si512(v, v255), _mm512_srli_epi32(v, 8));
            v = _mm512_add_epi32(_mm512_and_si512(v, v255), _mm512_srli_epi32(v, 8));
            v = _mm512_maskz_mov_epi32(_mm512_cmpneq_epi32_mask(v, v255), v);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_logs + i), _mm512_cvtepi32_epi8(v));
        }
    }

    // ========================================================================
    // Shard-EC 512-bit ZMM Primitives (Zero GFNI, Zero DQ)
    // ========================================================================

    static CHEETAH_FORCE_INLINE void avx512_bs_accum(__m512i s, __m512i w,
                                                     __m512i& a7, __m512i& a6, __m512i& a5, __m512i& a4,
                                                     __m512i& a3, __m512i& a2, __m512i& a1, __m512i& a0) noexcept {
        a7 = _mm512_xor_si512(a7, _mm512_maskz_mov_epi8(_mm512_movepi8_mask(w), s)); w = _mm512_add_epi8(w, w);
        a6 = _mm512_xor_si512(a6, _mm512_maskz_mov_epi8(_mm512_movepi8_mask(w), s)); w = _mm512_add_epi8(w, w);
        a5 = _mm512_xor_si512(a5, _mm512_maskz_mov_epi8(_mm512_movepi8_mask(w), s)); w = _mm512_add_epi8(w, w);
        a4 = _mm512_xor_si512(a4, _mm512_maskz_mov_epi8(_mm512_movepi8_mask(w), s)); w = _mm512_add_epi8(w, w);
        a3 = _mm512_xor_si512(a3, _mm512_maskz_mov_epi8(_mm512_movepi8_mask(w), s)); w = _mm512_add_epi8(w, w);
        a2 = _mm512_xor_si512(a2, _mm512_maskz_mov_epi8(_mm512_movepi8_mask(w), s)); w = _mm512_add_epi8(w, w);
        a1 = _mm512_xor_si512(a1, _mm512_maskz_mov_epi8(_mm512_movepi8_mask(w), s)); w = _mm512_add_epi8(w, w);
        a0 = _mm512_xor_si512(a0, _mm512_maskz_mov_epi8(_mm512_movepi8_mask(w), s));
    }

    static CHEETAH_FORCE_INLINE uint8_t avx512_bs_reduce8(__m512i a7, __m512i a6, __m512i a5, __m512i a4,
                                                          __m512i a3, __m512i a2, __m512i a1, __m512i a0) noexcept {
        auto xt = [](uint8_t x) noexcept -> uint8_t {
            return static_cast<uint8_t>((x << 1u) ^ ((x & 0x80u) ? 0x1Du : 0u));
        };
        uint8_t r = avx512_h_xor_u8(a7);
        r = static_cast<uint8_t>(xt(r) ^ avx512_h_xor_u8(a6));
        r = static_cast<uint8_t>(xt(r) ^ avx512_h_xor_u8(a5));
        r = static_cast<uint8_t>(xt(r) ^ avx512_h_xor_u8(a4));
        r = static_cast<uint8_t>(xt(r) ^ avx512_h_xor_u8(a3));
        r = static_cast<uint8_t>(xt(r) ^ avx512_h_xor_u8(a2));
        r = static_cast<uint8_t>(xt(r) ^ avx512_h_xor_u8(a1));
        r = static_cast<uint8_t>(xt(r) ^ avx512_h_xor_u8(a0));
        return r;
    }

    CHEETAH_NOINLINE static void eval_poly_gf8_256(const uint8_t* coeffs,
                                                   size_t len,
                                                   uint64_t root_bits[4]) noexcept {
        if (len == 0u) {
            root_bits[0] = root_bits[1] = root_bits[2] = root_bits[3] = ~uint64_t{0u};
            return;
        }
        alignas(64) static constexpr uint8_t kElems[256] = {
              0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
             16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
             32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
             48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
             64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
             80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
             96, 97, 98, 99,100,101,102,103,104,105,106,107,108,109,110,111,
            112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,
            128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,
            144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,
            160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,
            176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,
            192,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,
            208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,
            224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,
            240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255
        };
        const __m512i x0 = _mm512_load_si512(kElems);
        const __m512i x1 = _mm512_load_si512(kElems + 64u);
        const __m512i x2 = _mm512_load_si512(kElems + 128u);
        const __m512i x3 = _mm512_load_si512(kElems + 192u);
        __m512i a0 = _mm512_set1_epi8(static_cast<char>(coeffs[len - 1u]));
        __m512i a1 = a0, a2 = a0, a3 = a0;
        for (size_t j = len - 1u; j-- > 0u;) {
            const __m512i c = _mm512_set1_epi8(static_cast<char>(coeffs[j]));
            a0 = _mm512_xor_si512(avx512_gf8_mul_dyn(a0, x0), c);
            a1 = _mm512_xor_si512(avx512_gf8_mul_dyn(a1, x1), c);
            a2 = _mm512_xor_si512(avx512_gf8_mul_dyn(a2, x2), c);
            a3 = _mm512_xor_si512(avx512_gf8_mul_dyn(a3, x3), c);
        }
        const __m512i z = _mm512_setzero_si512();
        root_bits[0] = static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(a0, z));
        root_bits[1] = static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(a1, z));
        root_bits[2] = static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(a2, z));
        root_bits[3] = static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(a3, z));
    }

    CHEETAH_NOINLINE static void project_dot_gf8(const uint8_t* __restrict syn_row,
                                                 const uint8_t* const* __restrict weight_cols,
                                                 uint32_t num_cols,
                                                 size_t len,
                                                 uint8_t* __restrict acc_out) noexcept {
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            const __m512i zero = _mm512_setzero_si512();
            __m512i a7 = zero, a6 = zero, a5 = zero, a4 = zero;
            __m512i a3 = zero, a2 = zero, a1 = zero, a0 = zero;
            size_t i = 0u;
            for (; i + 64u <= len; i += 64u) {
                avx512_bs_accum(_mm512_loadu_si512(syn_row + i), _mm512_loadu_si512(wc + i),
                                a7, a6, a5, a4, a3, a2, a1, a0);
            }
            uint8_t r = avx512_bs_reduce8(a7, a6, a5, a4, a3, a2, a1, a0);
            for (; i < len; ++i) {
#if defined(__GNUC__) || defined(__clang__)
                __asm__ volatile("" : "+r"(i));
#endif
                r = static_cast<uint8_t>(r ^ avx512_s_gf8_mul(syn_row[i], wc[i]));
            }
            acc_out[c] ^= r;
        }
    }

    CHEETAH_NOINLINE static void project_dot_gf16(const uint8_t* __restrict syn_row,
                                                  const uint8_t* const* __restrict weight_cols,
                                                  uint32_t num_cols,
                                                  size_t len,
                                                  uint8_t alpha,
                                                  bool planar_altmap,
                                                  uint16_t* __restrict acc_out) noexcept {
        const __m512i shuf_de = _mm512_load_si512(kAvx512DeinterleaveShuf);
        const __m512i perm_de = _mm512_load_si512(kAvx512DeinterleavePermQ);
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            __m512i p0 = _mm512_setzero_si512();
            __m512i p1 = _mm512_setzero_si512();
            __m512i p2 = _mm512_setzero_si512();
            size_t i = 0u;
            for (; i + 128u <= len; i += 128u) {
                __m512i a0, a1, b0, b1;
                if (planar_altmap) {
                    avx512_load_planar_128B(syn_row + i, a0, a1);
                    avx512_load_planar_128B(wc + i, b0, b1);
                } else {
                    const __m512i sa0 = avx512_deinterleave_pkt(_mm512_loadu_si512(syn_row + i), shuf_de, perm_de);
                    const __m512i sa1 = avx512_deinterleave_pkt(_mm512_loadu_si512(syn_row + i + 64u), shuf_de, perm_de);
                    a0 = _mm512_shuffle_i64x2(sa0, sa1, 0x44);
                    a1 = _mm512_shuffle_i64x2(sa0, sa1, 0xEE);
                    const __m512i sb0 = avx512_deinterleave_pkt(_mm512_loadu_si512(wc + i), shuf_de, perm_de);
                    const __m512i sb1 = avx512_deinterleave_pkt(_mm512_loadu_si512(wc + i + 64u), shuf_de, perm_de);
                    b0 = _mm512_shuffle_i64x2(sb0, sb1, 0x44);
                    b1 = _mm512_shuffle_i64x2(sb0, sb1, 0xEE);
                }
                p0 = _mm512_xor_si512(p0, avx512_gf8_mul_dyn(a0, b0));
                p1 = _mm512_xor_si512(p1, avx512_gf8_mul_dyn(a1, b1));
                p2 = _mm512_xor_si512(p2, avx512_gf8_mul_dyn(_mm512_xor_si512(a0, a1),
                                                             _mm512_xor_si512(b0, b1)));
            }
            uint8_t r0 = avx512_h_xor_u8(p0);
            uint8_t r1 = avx512_h_xor_u8(p1);
            uint8_t r2 = avx512_h_xor_u8(p2);
            if (i + 64u <= len) {
                __m256i a0, a1, b0, b1;
                if (planar_altmap) {
                    a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i));
                    a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 32u));
                    b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i));
                    b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + 32u));
                } else {
                    const __m512i sa = avx512_deinterleave_pkt(_mm512_loadu_si512(syn_row + i), shuf_de, perm_de);
                    a0 = _mm512_castsi512_si256(sa);
                    a1 = _mm512_extracti64x4_epi64(sa, 1);
                    const __m512i sb = avx512_deinterleave_pkt(_mm512_loadu_si512(wc + i), shuf_de, perm_de);
                    b0 = _mm512_castsi512_si256(sb);
                    b1 = _mm512_extracti64x4_epi64(sb, 1);
                }
                r0 = static_cast<uint8_t>(r0 ^ avx512_h_xor_u8_256(avx512_gf8_mul_dyn_256(a0, b0)));
                r1 = static_cast<uint8_t>(r1 ^ avx512_h_xor_u8_256(avx512_gf8_mul_dyn_256(a1, b1)));
                r2 = static_cast<uint8_t>(r2 ^ avx512_h_xor_u8_256(
                    avx512_gf8_mul_dyn_256(_mm256_xor_si256(a0, a1), _mm256_xor_si256(b0, b1))));
                i += 64u;
            }
            if (!planar_altmap) {
                for (; i + 2u <= len; i += 2u) {
                    const uint8_t a0 = syn_row[i];
                    const uint8_t a1 = syn_row[i + 1u];
                    const uint8_t b0 = wc[i];
                    const uint8_t b1 = wc[i + 1u];
                    r0 = static_cast<uint8_t>(r0 ^ avx512_s_gf8_mul(a0, b0));
                    r1 = static_cast<uint8_t>(r1 ^ avx512_s_gf8_mul(a1, b1));
                    r2 = static_cast<uint8_t>(r2 ^ avx512_s_gf8_mul(
                        static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1)));
                }
            }
            acc_out[c] ^= static_cast<uint16_t>(
                static_cast<uint8_t>(r0 ^ avx512_s_gf8_mul(alpha, r1)) |
                (static_cast<uint16_t>(static_cast<uint8_t>(r0 ^ r2)) << 8u));
        }
    }

    CHEETAH_NOINLINE static uint32_t project_dot_gf32_one_col(const uint8_t* __restrict syn_row,
                                                              const uint8_t* __restrict wc,
                                                              size_t len,
                                                              uint8_t alpha,
                                                              uint16_t beta) noexcept {
        const size_t full_len = len & ~size_t{127u};
        __m256i q00 = _mm256_setzero_si256(), q01 = _mm256_setzero_si256(), q02 = _mm256_setzero_si256();
        __m256i q10 = _mm256_setzero_si256(), q11 = _mm256_setzero_si256(), q12 = _mm256_setzero_si256();
        __m256i q20 = _mm256_setzero_si256(), q21 = _mm256_setzero_si256(), q22 = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (size_t i = 0u; i + 128u <= full_len; i += 128u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 32u));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + 32u));
            q00 = _mm256_xor_si256(q00, avx512_gf8_mul_dyn_256(a0, b0));
            q01 = _mm256_xor_si256(q01, avx512_gf8_mul_dyn_256(a1, b1));
            q02 = _mm256_xor_si256(q02, avx512_gf8_mul_dyn_256(_mm256_xor_si256(a0, a1),
                                                               _mm256_xor_si256(b0, b1)));
            const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 64u));
            const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 96u));
            const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + 64u));
            const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + 96u));
            q10 = _mm256_xor_si256(q10, avx512_gf8_mul_dyn_256(a2, b2));
            q11 = _mm256_xor_si256(q11, avx512_gf8_mul_dyn_256(a3, b3));
            q12 = _mm256_xor_si256(q12, avx512_gf8_mul_dyn_256(_mm256_xor_si256(a2, a3),
                                                               _mm256_xor_si256(b2, b3)));
            const __m256i u0 = _mm256_xor_si256(a0, a2);
            const __m256i u1 = _mm256_xor_si256(a1, a3);
            const __m256i v0 = _mm256_xor_si256(b0, b2);
            const __m256i v1 = _mm256_xor_si256(b1, b3);
            q20 = _mm256_xor_si256(q20, avx512_gf8_mul_dyn_256(u0, v0));
            q21 = _mm256_xor_si256(q21, avx512_gf8_mul_dyn_256(u1, v1));
            q22 = _mm256_xor_si256(q22, avx512_gf8_mul_dyn_256(_mm256_xor_si256(u0, u1),
                                                               _mm256_xor_si256(v0, v1)));
        }
        uint8_t s00 = avx512_h_xor_u8_256(q00), s01 = avx512_h_xor_u8_256(q01), s02 = avx512_h_xor_u8_256(q02);
        uint8_t s10 = avx512_h_xor_u8_256(q10), s11 = avx512_h_xor_u8_256(q11), s12 = avx512_h_xor_u8_256(q12);
        uint8_t s20 = avx512_h_xor_u8_256(q20), s21 = avx512_h_xor_u8_256(q21), s22 = avx512_h_xor_u8_256(q22);
        if (full_len + 64u <= len) {
            const uint8_t* sp = syn_row + full_len;
            const uint8_t* wp = wc + full_len;
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp));
            const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16u));
            const __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32u));
            const __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48u));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 16u));
            const __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 32u));
            const __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 48u));
            s00 ^= avx512_h_xor_u8_128(avx512_gf8_mul_dyn_128(a0, b0));
            s01 ^= avx512_h_xor_u8_128(avx512_gf8_mul_dyn_128(a1, b1));
            s02 ^= avx512_h_xor_u8_128(avx512_gf8_mul_dyn_128(_mm_xor_si128(a0, a1),
                                                              _mm_xor_si128(b0, b1)));
            s10 ^= avx512_h_xor_u8_128(avx512_gf8_mul_dyn_128(a2, b2));
            s11 ^= avx512_h_xor_u8_128(avx512_gf8_mul_dyn_128(a3, b3));
            s12 ^= avx512_h_xor_u8_128(avx512_gf8_mul_dyn_128(_mm_xor_si128(a2, a3),
                                                              _mm_xor_si128(b2, b3)));
            const __m128i u0 = _mm_xor_si128(a0, a2);
            const __m128i u1 = _mm_xor_si128(a1, a3);
            const __m128i v0 = _mm_xor_si128(b0, b2);
            const __m128i v1 = _mm_xor_si128(b1, b3);
            s20 ^= avx512_h_xor_u8_128(avx512_gf8_mul_dyn_128(u0, v0));
            s21 ^= avx512_h_xor_u8_128(avx512_gf8_mul_dyn_128(u1, v1));
            s22 ^= avx512_h_xor_u8_128(avx512_gf8_mul_dyn_128(_mm_xor_si128(u0, u1),
                                                              _mm_xor_si128(v0, v1)));
        }
        const auto fold16 = [alpha](uint8_t r0, uint8_t r1, uint8_t r2) noexcept -> uint16_t {
            return static_cast<uint16_t>(
                static_cast<uint8_t>(r0 ^ avx512_s_gf8_mul(alpha, r1)) |
                (static_cast<uint16_t>(static_cast<uint8_t>(r0 ^ r2)) << 8u));
        };
        const uint16_t q_lo = fold16(s00, s01, s02);
        const uint16_t q_hi = fold16(s10, s11, s12);
        const uint16_t q_sm = fold16(s20, s21, s22);
        return static_cast<uint32_t>(
                   static_cast<uint16_t>(q_lo ^ avx512_s_gf16_mul(beta, q_hi, alpha))) |
               (static_cast<uint32_t>(static_cast<uint16_t>(q_lo ^ q_sm)) << 16u);
    }

    CHEETAH_NOINLINE static void project_dot_gf32(const uint8_t* __restrict syn_row,
                                                  const uint8_t* const* __restrict weight_cols,
                                                  uint32_t num_cols,
                                                  size_t len,
                                                  uint8_t alpha,
                                                  uint16_t beta,
                                                  uint32_t* __restrict acc_out) noexcept {
        for (uint32_t c = 0u; c < num_cols; ++c) {
            acc_out[c] ^= project_dot_gf32_one_col(syn_row, weight_cols[c], len, alpha, beta);
        }
    }
    CHEETAH_NOINLINE static uint8_t or_reduce(const uint8_t* __restrict buf, size_t nbytes) noexcept {
        __m512i a0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512();
        size_t i = 0u;
        for (; i + 256u <= nbytes; i += 256u) {
            const __m512i v0 = _mm512_loadu_si512(buf + i);
            const __m512i v1 = _mm512_loadu_si512(buf + i + 64u);
            const __m512i v2 = _mm512_loadu_si512(buf + i + 128u);
            const __m512i v3 = _mm512_loadu_si512(buf + i + 192u);
            a0 = _mm512_or_si512(a0, _mm512_or_si512(v0, v2));
            a1 = _mm512_or_si512(a1, _mm512_or_si512(v1, v3));
        }
        for (; i + 64u <= nbytes; i += 64u) {
            a0 = _mm512_or_si512(a0, _mm512_loadu_si512(buf + i));
        }
        uint8_t out = avx512_h_or_u8(_mm512_or_si512(a0, a1));
        for (; i < nbytes; ++i) out = static_cast<uint8_t>(out | buf[i]);
        return out;
    }

    CHEETAH_NOINLINE static uint8_t xor_and_or_reduce(uint8_t* __restrict dst,
                                                      const uint8_t* __restrict src,
                                                      size_t nbytes) noexcept {
        if (src == nullptr) return or_reduce(dst, nbytes);
        __m512i a0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512();
        size_t i = 0u;
        for (; i + 128u <= nbytes; i += 128u) {
            const __m512i r0 = _mm512_xor_si512(_mm512_loadu_si512(dst + i), _mm512_loadu_si512(src + i));
            const __m512i r1 = _mm512_xor_si512(_mm512_loadu_si512(dst + i + 64u),
                                                _mm512_loadu_si512(src + i + 64u));
            _mm512_storeu_si512(dst + i, r0);
            _mm512_storeu_si512(dst + i + 64u, r1);
            a0 = _mm512_or_si512(a0, r0);
            a1 = _mm512_or_si512(a1, r1);
        }
        for (; i + 64u <= nbytes; i += 64u) {
            const __m512i r0 = _mm512_xor_si512(_mm512_loadu_si512(dst + i), _mm512_loadu_si512(src + i));
            _mm512_storeu_si512(dst + i, r0);
            a0 = _mm512_or_si512(a0, r0);
        }
        uint8_t out = avx512_h_or_u8(_mm512_or_si512(a0, a1));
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
        __m512i a0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512();
        size_t i = 0u;
        for (; i + 128u <= nbytes; i += 128u) {
            const __m512i x0 = _mm512_xor_si512(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i));
            const __m512i x1 = _mm512_xor_si512(_mm512_loadu_si512(a + i + 64u),
                                                _mm512_loadu_si512(b + i + 64u));
            a0 = _mm512_or_si512(a0, x0);
            a1 = _mm512_or_si512(a1, x1);
        }
        for (; i + 64u <= nbytes; i += 64u) {
            a0 = _mm512_or_si512(
                a0, _mm512_xor_si512(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)));
        }
        uint8_t out = avx512_h_or_u8(_mm512_or_si512(a0, a1));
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
        const Avx512LutPair lut = avx512_load_lut(kNibblePairTbl.entry, c);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        __m512i a0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512();
        size_t i = 0u;
        for (; i + 128u <= nbytes; i += 128u) {
            const __m512i x0 = avx512_gf_mac_vec(
                _mm512_loadu_si512(cmp + i), _mm512_loadu_si512(src + i), lut.lo, lut.hi, mask_0f);
            const __m512i x1 = avx512_gf_mac_vec(
                _mm512_loadu_si512(cmp + i + 64u), _mm512_loadu_si512(src + i + 64u),
                lut.lo, lut.hi, mask_0f);
            a0 = _mm512_or_si512(a0, x0);
            a1 = _mm512_or_si512(a1, x1);
        }
        for (; i + 64u <= nbytes; i += 64u) {
            a0 = _mm512_or_si512(a0, avx512_gf_mac_vec(
                _mm512_loadu_si512(cmp + i), _mm512_loadu_si512(src + i), lut.lo, lut.hi, mask_0f));
        }
        const size_t rem = nbytes - i;
        if (rem > 0u) {
            const __mmask64 m = (uint64_t{1u} << rem) - uint64_t{1u};
            const __m512i vs = _mm512_maskz_loadu_epi8(m, src + i);
            const __m512i vc = _mm512_maskz_loadu_epi8(m, cmp + i);
            a0 = _mm512_or_si512(a0, avx512_gf_mac_vec(vc, vs, lut.lo, lut.hi, mask_0f));
        }
        return avx512_h_or_u8(_mm512_or_si512(a0, a1));
    }

    CHEETAH_NOINLINE static void xor3_buf(uint8_t* __restrict dst,
                                          const uint8_t* __restrict a,
                                          const uint8_t* __restrict b,
                                          size_t nbytes) noexcept {
        size_t i = 0u;
        for (; i + 256u <= nbytes; i += 256u) {
            const __m512i a0 = _mm512_loadu_si512(a + i);
            const __m512i a1 = _mm512_loadu_si512(a + i + 64u);
            const __m512i a2 = _mm512_loadu_si512(a + i + 128u);
            const __m512i a3 = _mm512_loadu_si512(a + i + 192u);
            const __m512i b0 = _mm512_loadu_si512(b + i);
            const __m512i b1 = _mm512_loadu_si512(b + i + 64u);
            const __m512i b2 = _mm512_loadu_si512(b + i + 128u);
            const __m512i b3 = _mm512_loadu_si512(b + i + 192u);
            _mm512_storeu_si512(dst + i, _mm512_xor_si512(a0, b0));
            _mm512_storeu_si512(dst + i + 64u, _mm512_xor_si512(a1, b1));
            _mm512_storeu_si512(dst + i + 128u, _mm512_xor_si512(a2, b2));
            _mm512_storeu_si512(dst + i + 192u, _mm512_xor_si512(a3, b3));
        }
        for (; i + 64u <= nbytes; i += 64u) {
            _mm512_storeu_si512(
                dst + i, _mm512_xor_si512(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)));
        }
        for (; i < nbytes; ++i) dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }

    CHEETAH_NOINLINE static void xor_accum_multi(uint8_t* __restrict dst,
                                                 const uint8_t* const* __restrict srcs,
                                                 uint32_t count,
                                                 size_t nbytes,
                                                 bool first_batch) noexcept {
        if (nbytes == 0u) return;
        if (count == 0u) {
            if (first_batch) std::memset(dst, 0, nbytes);
            return;
        }
        auto xor3 = [](__m512i a, __m512i b, __m512i c) noexcept -> __m512i {
            return _mm512_ternarylogic_epi32(a, b, c, 0x96);
        };
        if (nbytes == 64u) {
            __m512i acc = first_batch ? _mm512_setzero_si512() : _mm512_loadu_si512(dst);
            uint32_t j = 0u;
            for (; count - j >= 2u; j += 2u) {
                acc = xor3(acc, _mm512_loadu_si512(srcs[j]), _mm512_loadu_si512(srcs[j + 1u]));
            }
            if (j < count) acc = _mm512_xor_si512(acc, _mm512_loadu_si512(srcs[j]));
            _mm512_storeu_si512(dst, acc);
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
            for (; nbytes - pos >= 256u; pos += 256u) {
                __m512i a0 = fb ? _mm512_loadu_si512(s0 + pos)
                                : _mm512_xor_si512(_mm512_loadu_si512(dst + pos), _mm512_loadu_si512(s0 + pos));
                __m512i a1 = fb ? _mm512_loadu_si512(s0 + pos + 64u)
                                : _mm512_xor_si512(_mm512_loadu_si512(dst + pos + 64u), _mm512_loadu_si512(s0 + pos + 64u));
                __m512i a2 = fb ? _mm512_loadu_si512(s0 + pos + 128u)
                                : _mm512_xor_si512(_mm512_loadu_si512(dst + pos + 128u), _mm512_loadu_si512(s0 + pos + 128u));
                __m512i a3 = fb ? _mm512_loadu_si512(s0 + pos + 192u)
                                : _mm512_xor_si512(_mm512_loadu_si512(dst + pos + 192u), _mm512_loadu_si512(s0 + pos + 192u));
                a0 = xor3(a0, _mm512_loadu_si512(s1 + pos), _mm512_loadu_si512(s2 + pos));
                a1 = xor3(a1, _mm512_loadu_si512(s1 + pos + 64u), _mm512_loadu_si512(s2 + pos + 64u));
                a2 = xor3(a2, _mm512_loadu_si512(s1 + pos + 128u), _mm512_loadu_si512(s2 + pos + 128u));
                a3 = xor3(a3, _mm512_loadu_si512(s1 + pos + 192u), _mm512_loadu_si512(s2 + pos + 192u));
                _mm512_storeu_si512(dst + pos, _mm512_xor_si512(a0, _mm512_loadu_si512(s3 + pos)));
                _mm512_storeu_si512(dst + pos + 64u, _mm512_xor_si512(a1, _mm512_loadu_si512(s3 + pos + 64u)));
                _mm512_storeu_si512(dst + pos + 128u, _mm512_xor_si512(a2, _mm512_loadu_si512(s3 + pos + 128u)));
                _mm512_storeu_si512(dst + pos + 192u, _mm512_xor_si512(a3, _mm512_loadu_si512(s3 + pos + 192u)));
            }
            for (; nbytes - pos >= 64u; pos += 64u) {
                __m512i a0 = fb ? _mm512_setzero_si512() : _mm512_loadu_si512(dst + pos);
                a0 = xor3(a0, _mm512_loadu_si512(s0 + pos), _mm512_loadu_si512(s1 + pos));
                a0 = xor3(a0, _mm512_loadu_si512(s2 + pos), _mm512_loadu_si512(s3 + pos));
                _mm512_storeu_si512(dst + pos, a0);
            }
            for (; pos < nbytes; ++pos) {
                const uint8_t b = fb ? uint8_t{0u} : dst[pos];
                dst[pos] = static_cast<uint8_t>(b ^ s0[pos] ^ s1[pos] ^ s2[pos] ^ s3[pos]);
            }
        }
        if (jb < count) {
            const bool fb = first_batch && (jb == 0u);
            size_t pos = 0u;
            for (; nbytes - pos >= 64u; pos += 64u) {
                __m512i a0 = fb ? _mm512_setzero_si512() : _mm512_loadu_si512(dst + pos);
                for (uint32_t j = jb; j < count; ++j) {
                    a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(srcs[j] + pos));
                }
                _mm512_storeu_si512(dst + pos, a0);
            }
            for (; pos < nbytes; ++pos) {
                uint8_t acc = fb ? uint8_t{0u} : dst[pos];
                for (uint32_t j = jb; j < count; ++j) acc ^= srcs[j][pos];
                dst[pos] = acc;
            }
        }
    }

    // ========================================================================
    // 1-Pass Register-Resident GF(2^8) Radix-8 & Pointer-Fused Radix-4 Kernels
    // ========================================================================

    CHEETAH_NOINLINE static void avx512_gf8_r8_inv_tail_scalar(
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
            uint8_t vals[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
            if (xor_acc) {
                for (size_t r = 0u; r < 8u; ++r) dst_base[r * row_step + pos] ^= vals[r];
            } else {
                for (size_t r = 0u; r < 8u; ++r) dst_base[r * row_step + pos] = vals[r];
            }
        }
    }

    CHEETAH_NOINLINE static void avx512_gf8_r8_fwd_tail_scalar(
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

    static CHEETAH_FORCE_INLINE void avx512_sched_barrier2(__m512i& a, __m512i& b) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" : "+v"(a), "+v"(b));
#else
        (void)a; (void)b;
#endif
    }

    static CHEETAH_FORCE_INLINE void avx512_sched_barrier4(__m512i& a, __m512i& b,
                                                           __m512i& c, __m512i& d) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" : "+v"(a), "+v"(b), "+v"(c), "+v"(d));
#else
        (void)a; (void)b; (void)c; (void)d;
#endif
    }

    template <bool Z0, bool XorAcc>
    CHEETAH_NOINLINE static void avx512_gf8_r8_inv_impl(
        uint8_t* dst_base, const uint8_t* src_base, size_t row_step,
        const uint8_t* tw7, size_t bytes) noexcept {
        [[maybe_unused]] const Avx512LutPair l0 =
            Z0 ? Avx512LutPair{_mm512_setzero_si512(), _mm512_setzero_si512()}
               : avx512_load_lut(kNibblePairTbl.entry, tw7[0]);
        const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, tw7[1]);
        const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, tw7[2]);
        const Avx512LutPair l3 = avx512_load_lut(kNibblePairTbl.entry, tw7[3]);
        const Avx512LutPair l4 = avx512_load_lut(kNibblePairTbl.entry, tw7[4]);
        const Avx512LutPair l5 = avx512_load_lut(kNibblePairTbl.entry, tw7[5]);
        const Avx512LutPair l6 = avx512_load_lut(kNibblePairTbl.entry, tw7[6]);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);

        size_t pos = 0u;
        for (; pos + 64u <= bytes; pos += 64u) {
            const uint8_t* sp = src_base + pos;
            __m512i a0 = _mm512_loadu_si512(sp); sp += row_step;
            __m512i a1 = _mm512_loadu_si512(sp); sp += row_step;
            __m512i a2 = _mm512_loadu_si512(sp); sp += row_step;
            __m512i a3 = _mm512_loadu_si512(sp); sp += row_step;
            __m512i a4 = _mm512_loadu_si512(sp); sp += row_step;
            __m512i a5 = _mm512_loadu_si512(sp); sp += row_step;
            __m512i a6 = _mm512_loadu_si512(sp); sp += row_step;
            __m512i a7 = _mm512_loadu_si512(sp);

            a1 = _mm512_xor_si512(a1, a0);
            a0 = avx512_gf_mac_vec(a0, a1, l3.lo, l3.hi, mask_0f);
            avx512_sched_barrier2(a0, a1);
            a3 = _mm512_xor_si512(a3, a2);
            a2 = avx512_gf_mac_vec(a2, a3, l4.lo, l4.hi, mask_0f);
            avx512_sched_barrier2(a2, a3);
            a5 = _mm512_xor_si512(a5, a4);
            a4 = avx512_gf_mac_vec(a4, a5, l5.lo, l5.hi, mask_0f);
            avx512_sched_barrier2(a4, a5);
            a7 = _mm512_xor_si512(a7, a6);
            a6 = avx512_gf_mac_vec(a6, a7, l6.lo, l6.hi, mask_0f);
            avx512_sched_barrier2(a6, a7);

            a2 = _mm512_xor_si512(a2, a0);
            a3 = _mm512_xor_si512(a3, a1);
            a0 = avx512_gf_mac_vec(a0, a2, l1.lo, l1.hi, mask_0f);
            a1 = avx512_gf_mac_vec(a1, a3, l1.lo, l1.hi, mask_0f);
            avx512_sched_barrier4(a0, a1, a2, a3);
            a6 = _mm512_xor_si512(a6, a4);
            a7 = _mm512_xor_si512(a7, a5);
            a4 = avx512_gf_mac_vec(a4, a6, l2.lo, l2.hi, mask_0f);
            a5 = avx512_gf_mac_vec(a5, a7, l2.lo, l2.hi, mask_0f);
            avx512_sched_barrier4(a4, a5, a6, a7);

            a4 = _mm512_xor_si512(a4, a0);
            a5 = _mm512_xor_si512(a5, a1);
            a6 = _mm512_xor_si512(a6, a2);
            a7 = _mm512_xor_si512(a7, a3);
            if constexpr (!Z0) {
                a0 = avx512_gf_mac_vec(a0, a4, l0.lo, l0.hi, mask_0f);
                a1 = avx512_gf_mac_vec(a1, a5, l0.lo, l0.hi, mask_0f);
                avx512_sched_barrier2(a0, a1);
                a2 = avx512_gf_mac_vec(a2, a6, l0.lo, l0.hi, mask_0f);
                a3 = avx512_gf_mac_vec(a3, a7, l0.lo, l0.hi, mask_0f);
            }

            uint8_t* dp = dst_base + pos;
            if constexpr (XorAcc) {
                _mm512_storeu_si512(dp, _mm512_xor_si512(_mm512_loadu_si512(dp), a0)); dp += row_step;
                _mm512_storeu_si512(dp, _mm512_xor_si512(_mm512_loadu_si512(dp), a1)); dp += row_step;
                _mm512_storeu_si512(dp, _mm512_xor_si512(_mm512_loadu_si512(dp), a2)); dp += row_step;
                _mm512_storeu_si512(dp, _mm512_xor_si512(_mm512_loadu_si512(dp), a3)); dp += row_step;
                _mm512_storeu_si512(dp, _mm512_xor_si512(_mm512_loadu_si512(dp), a4)); dp += row_step;
                _mm512_storeu_si512(dp, _mm512_xor_si512(_mm512_loadu_si512(dp), a5)); dp += row_step;
                _mm512_storeu_si512(dp, _mm512_xor_si512(_mm512_loadu_si512(dp), a6)); dp += row_step;
                _mm512_storeu_si512(dp, _mm512_xor_si512(_mm512_loadu_si512(dp), a7));
            } else {
                _mm512_storeu_si512(dp, a0); dp += row_step;
                _mm512_storeu_si512(dp, a1); dp += row_step;
                _mm512_storeu_si512(dp, a2); dp += row_step;
                _mm512_storeu_si512(dp, a3); dp += row_step;
                _mm512_storeu_si512(dp, a4); dp += row_step;
                _mm512_storeu_si512(dp, a5); dp += row_step;
                _mm512_storeu_si512(dp, a6); dp += row_step;
                _mm512_storeu_si512(dp, a7);
            }
        }
        if (pos < bytes) avx512_gf8_r8_inv_tail_scalar(dst_base, src_base, row_step, tw7, pos, bytes, XorAcc);
    }

    template <bool Z0>
    CHEETAH_NOINLINE static void avx512_gf8_r8_fwd_impl(
        uint8_t* dst_base, const uint8_t* src_base, size_t row_step,
        const uint8_t* tw7, size_t bytes) noexcept {
        [[maybe_unused]] const Avx512LutPair l0 =
            Z0 ? Avx512LutPair{_mm512_setzero_si512(), _mm512_setzero_si512()}
               : avx512_load_lut(kNibblePairTbl.entry, tw7[0]);
        const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, tw7[1]);
        const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, tw7[2]);
        const Avx512LutPair l3 = avx512_load_lut(kNibblePairTbl.entry, tw7[3]);
        const Avx512LutPair l4 = avx512_load_lut(kNibblePairTbl.entry, tw7[4]);
        const Avx512LutPair l5 = avx512_load_lut(kNibblePairTbl.entry, tw7[5]);
        const Avx512LutPair l6 = avx512_load_lut(kNibblePairTbl.entry, tw7[6]);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);

        size_t pos = 0u;
        for (; pos + 64u <= bytes; pos += 64u) {
            const uint8_t* sp = src_base + pos;
            __m512i a0 = _mm512_loadu_si512(sp); sp += row_step;
            __m512i a1 = _mm512_loadu_si512(sp); sp += row_step;
            __m512i a2 = _mm512_loadu_si512(sp); sp += row_step;
            __m512i a3 = _mm512_loadu_si512(sp); sp += row_step;
            __m512i a4 = _mm512_loadu_si512(sp); sp += row_step;
            __m512i a5 = _mm512_loadu_si512(sp); sp += row_step;
            __m512i a6 = _mm512_loadu_si512(sp); sp += row_step;
            __m512i a7 = _mm512_loadu_si512(sp);

            if constexpr (!Z0) {
                a0 = avx512_gf_mac_vec(a0, a4, l0.lo, l0.hi, mask_0f);
                a1 = avx512_gf_mac_vec(a1, a5, l0.lo, l0.hi, mask_0f);
                avx512_sched_barrier2(a0, a1);
                a2 = avx512_gf_mac_vec(a2, a6, l0.lo, l0.hi, mask_0f);
                a3 = avx512_gf_mac_vec(a3, a7, l0.lo, l0.hi, mask_0f);
                avx512_sched_barrier2(a2, a3);
            }
            a4 = _mm512_xor_si512(a4, a0);
            a5 = _mm512_xor_si512(a5, a1);
            a6 = _mm512_xor_si512(a6, a2);
            a7 = _mm512_xor_si512(a7, a3);

            a0 = avx512_gf_mac_vec(a0, a2, l1.lo, l1.hi, mask_0f);
            a1 = avx512_gf_mac_vec(a1, a3, l1.lo, l1.hi, mask_0f);
            a2 = _mm512_xor_si512(a2, a0);
            a3 = _mm512_xor_si512(a3, a1);
            avx512_sched_barrier4(a0, a1, a2, a3);
            a4 = avx512_gf_mac_vec(a4, a6, l2.lo, l2.hi, mask_0f);
            a5 = avx512_gf_mac_vec(a5, a7, l2.lo, l2.hi, mask_0f);
            a6 = _mm512_xor_si512(a6, a4);
            a7 = _mm512_xor_si512(a7, a5);
            avx512_sched_barrier4(a4, a5, a6, a7);

            a0 = avx512_gf_mac_vec(a0, a1, l3.lo, l3.hi, mask_0f);
            a1 = _mm512_xor_si512(a1, a0);
            avx512_sched_barrier2(a0, a1);
            a2 = avx512_gf_mac_vec(a2, a3, l4.lo, l4.hi, mask_0f);
            a3 = _mm512_xor_si512(a3, a2);
            avx512_sched_barrier2(a2, a3);
            a4 = avx512_gf_mac_vec(a4, a5, l5.lo, l5.hi, mask_0f);
            a5 = _mm512_xor_si512(a5, a4);
            avx512_sched_barrier2(a4, a5);
            a6 = avx512_gf_mac_vec(a6, a7, l6.lo, l6.hi, mask_0f);
            a7 = _mm512_xor_si512(a7, a6);

            uint8_t* dp = dst_base + pos;
            _mm512_storeu_si512(dp, a0); dp += row_step;
            _mm512_storeu_si512(dp, a1); dp += row_step;
            _mm512_storeu_si512(dp, a2); dp += row_step;
            _mm512_storeu_si512(dp, a3); dp += row_step;
            _mm512_storeu_si512(dp, a4); dp += row_step;
            _mm512_storeu_si512(dp, a5); dp += row_step;
            _mm512_storeu_si512(dp, a6); dp += row_step;
            _mm512_storeu_si512(dp, a7);
        }
        if (pos < bytes) avx512_gf8_r8_fwd_tail_scalar(dst_base, src_base, row_step, tw7, pos, bytes);
    }

    static void gf8_r8_fwd(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
        if (tw7[0] == 0u) avx512_gf8_r8_fwd_impl<true>(base, base, row_step, tw7, bytes);
        else avx512_gf8_r8_fwd_impl<false>(base, base, row_step, tw7, bytes);
    }

    static void gf8_r8_inv(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
        if (tw7[0] == 0u) avx512_gf8_r8_inv_impl<true, false>(base, base, row_step, tw7, bytes);
        else avx512_gf8_r8_inv_impl<false, false>(base, base, row_step, tw7, bytes);
    }

    static void gf8_r8_fwd_oop(uint8_t* dst_base, const uint8_t* src_base, size_t row_step,
                               const uint8_t* tw7, size_t bytes) noexcept {
        if (tw7[0] == 0u) avx512_gf8_r8_fwd_impl<true>(dst_base, src_base, row_step, tw7, bytes);
        else avx512_gf8_r8_fwd_impl<false>(dst_base, src_base, row_step, tw7, bytes);
    }

    static void gf8_r8_inv_xor_acc(uint8_t* acc_base, const uint8_t* tmp_base, size_t row_step,
                                   const uint8_t* tw7, size_t bytes) noexcept {
        if (tw7[0] == 0u) avx512_gf8_r8_inv_impl<true, true>(acc_base, tmp_base, row_step, tw7, bytes);
        else avx512_gf8_r8_inv_impl<false, true>(acc_base, tmp_base, row_step, tw7, bytes);
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void avx512_gf8_r4_inv_xor_acc_t(
        uint8_t* __restrict acc_base, const uint8_t* __restrict tmp_base, size_t row_step,
        size_t bytes, uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        [[maybe_unused]] const Avx512LutPair l02 =
            Z02 ? Avx512LutPair{_mm512_setzero_si512(), _mm512_setzero_si512()}
                : avx512_load_lut(kNibblePairTbl.entry, tw02);
        [[maybe_unused]] const Avx512LutPair l01 =
            Z01 ? Avx512LutPair{_mm512_setzero_si512(), _mm512_setzero_si512()}
                : avx512_load_lut(kNibblePairTbl.entry, tw01);
        const Avx512LutPair l23 = avx512_load_lut(kNibblePairTbl.entry, tw23);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        const uint8_t* s0 = tmp_base;
        const uint8_t* s1 = tmp_base + row_step;
        const uint8_t* s2 = tmp_base + 2u * row_step;
        const uint8_t* s3 = tmp_base + 3u * row_step;
        uint8_t* d0 = acc_base;
        uint8_t* d1 = acc_base + row_step;
        uint8_t* d2 = acc_base + 2u * row_step;
        uint8_t* d3 = acc_base + 3u * row_step;
        size_t i = 0u;
        for (; i + 64u <= bytes; i += 64u) {
            __m512i a0 = _mm512_loadu_si512(s0 + i);
            __m512i a1 = _mm512_loadu_si512(s1 + i);
            __m512i a2 = _mm512_loadu_si512(s2 + i);
            __m512i a3 = _mm512_loadu_si512(s3 + i);
            a1 = _mm512_xor_si512(a1, a0);
            if constexpr (!Z01) a0 = avx512_gf_mac_vec(a0, a1, l01.lo, l01.hi, mask_0f);
            a3 = _mm512_xor_si512(a3, a2);
            a2 = avx512_gf_mac_vec(a2, a3, l23.lo, l23.hi, mask_0f);
            a2 = _mm512_xor_si512(a2, a0);
            a3 = _mm512_xor_si512(a3, a1);
            if constexpr (!Z02) {
                a0 = avx512_gf_mac_vec(a0, a2, l02.lo, l02.hi, mask_0f);
                a1 = avx512_gf_mac_vec(a1, a3, l02.lo, l02.hi, mask_0f);
            }
            _mm512_storeu_si512(d0 + i, _mm512_xor_si512(_mm512_loadu_si512(d0 + i), a0));
            _mm512_storeu_si512(d1 + i, _mm512_xor_si512(_mm512_loadu_si512(d1 + i), a1));
            _mm512_storeu_si512(d2 + i, _mm512_xor_si512(_mm512_loadu_si512(d2 + i), a2));
            _mm512_storeu_si512(d3 + i, _mm512_xor_si512(_mm512_loadu_si512(d3 + i), a3));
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

    static void gf8_r4_inv_xor_acc(uint8_t* __restrict acc_base, const uint8_t* __restrict tmp_base,
                                   size_t row_step, uint8_t tw02, uint8_t tw01, uint8_t tw23,
                                   size_t bytes) noexcept {
        if (tw02 == 0u) {
            if (tw01 == 0u) avx512_gf8_r4_inv_xor_acc_t<true, true>(acc_base, tmp_base, row_step, bytes, 0u, 0u, tw23);
            else avx512_gf8_r4_inv_xor_acc_t<true, false>(acc_base, tmp_base, row_step, bytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) avx512_gf8_r4_inv_xor_acc_t<false, true>(acc_base, tmp_base, row_step, bytes, tw02, 0u, tw23);
            else avx512_gf8_r4_inv_xor_acc_t<false, false>(acc_base, tmp_base, row_step, bytes, tw02, tw01, tw23);
        }
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void avx512_gf8_r4_inv_from_ptrs_t(
        uint8_t* __restrict dst_base, size_t dst_row_step,
        const uint8_t* const s[4], size_t src_off, size_t bytes,
        uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        [[maybe_unused]] const Avx512LutPair l02 =
            Z02 ? Avx512LutPair{_mm512_setzero_si512(), _mm512_setzero_si512()}
                : avx512_load_lut(kNibblePairTbl.entry, tw02);
        [[maybe_unused]] const Avx512LutPair l01 =
            Z01 ? Avx512LutPair{_mm512_setzero_si512(), _mm512_setzero_si512()}
                : avx512_load_lut(kNibblePairTbl.entry, tw01);
        const Avx512LutPair l23 = avx512_load_lut(kNibblePairTbl.entry, tw23);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        alignas(64) static constexpr uint8_t kZero64[64]{};
        const uint8_t* s0 = s[0] ? (s[0] + src_off) : nullptr;
        const uint8_t* s1 = s[1] ? (s[1] + src_off) : nullptr;
        const uint8_t* s2 = s[2] ? (s[2] + src_off) : nullptr;
        const uint8_t* s3 = s[3] ? (s[3] + src_off) : nullptr;
        const size_t m0 = s0 ? ~size_t{0} : size_t{0};
        const size_t m1 = s1 ? ~size_t{0} : size_t{0};
        const size_t m2 = s2 ? ~size_t{0} : size_t{0};
        const size_t m3 = s3 ? ~size_t{0} : size_t{0};
        const uint8_t* b0 = s0 ? s0 : kZero64;
        const uint8_t* b1 = s1 ? s1 : kZero64;
        const uint8_t* b2 = s2 ? s2 : kZero64;
        const uint8_t* b3 = s3 ? s3 : kZero64;
        uint8_t* p0 = dst_base;
        uint8_t* p1 = dst_base + dst_row_step;
        uint8_t* p2 = dst_base + 2u * dst_row_step;
        uint8_t* p3 = dst_base + 3u * dst_row_step;
        size_t i = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; i + 64u <= bytes; i += 64u) {
            __m512i a0 = _mm512_loadu_si512(b0 + (i & m0));
            __m512i a1 = _mm512_loadu_si512(b1 + (i & m1));
            __m512i a2 = _mm512_loadu_si512(b2 + (i & m2));
            __m512i a3 = _mm512_loadu_si512(b3 + (i & m3));
            a1 = _mm512_xor_si512(a1, a0);
            if constexpr (!Z01) a0 = avx512_gf_mac_vec(a0, a1, l01.lo, l01.hi, mask_0f);
            a3 = _mm512_xor_si512(a3, a2);
            a2 = avx512_gf_mac_vec(a2, a3, l23.lo, l23.hi, mask_0f);
            a2 = _mm512_xor_si512(a2, a0);
            a3 = _mm512_xor_si512(a3, a1);
            if constexpr (!Z02) {
                a0 = avx512_gf_mac_vec(a0, a2, l02.lo, l02.hi, mask_0f);
                a1 = avx512_gf_mac_vec(a1, a3, l02.lo, l02.hi, mask_0f);
            }
            _mm512_storeu_si512(p0 + i, a0);
            _mm512_storeu_si512(p1 + i, a1);
            _mm512_storeu_si512(p2 + i, a2);
            _mm512_storeu_si512(p3 + i, a3);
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
            if (tw01 == 0u) avx512_gf8_r4_inv_from_ptrs_t<true, true>(dst_base, dst_row_step, s, src_off, bytes, 0u, 0u, tw23);
            else avx512_gf8_r4_inv_from_ptrs_t<true, false>(dst_base, dst_row_step, s, src_off, bytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) avx512_gf8_r4_inv_from_ptrs_t<false, true>(dst_base, dst_row_step, s, src_off, bytes, tw02, 0u, tw23);
            else avx512_gf8_r4_inv_from_ptrs_t<false, false>(dst_base, dst_row_step, s, src_off, bytes, tw02, tw01, tw23);
        }
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void avx512_gf8_r4_fwd_to_ptrs_t(
        uint8_t* const d[4], size_t dst_off,
        const uint8_t* __restrict src_base, size_t src_row_step, size_t bytes,
        uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        [[maybe_unused]] const Avx512LutPair l02 =
            Z02 ? Avx512LutPair{_mm512_setzero_si512(), _mm512_setzero_si512()}
                : avx512_load_lut(kNibblePairTbl.entry, tw02);
        [[maybe_unused]] const Avx512LutPair l01 =
            Z01 ? Avx512LutPair{_mm512_setzero_si512(), _mm512_setzero_si512()}
                : avx512_load_lut(kNibblePairTbl.entry, tw01);
        const Avx512LutPair l23 = avx512_load_lut(kNibblePairTbl.entry, tw23);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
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
            for (; i + 64u <= bytes; i += 64u) {
                __m512i a0 = _mm512_loadu_si512(p0 + i);
                __m512i a1 = _mm512_loadu_si512(p1 + i);
                __m512i a2 = _mm512_loadu_si512(p2 + i);
                __m512i a3 = _mm512_loadu_si512(p3 + i);
                if constexpr (!Z02) {
                    a0 = avx512_gf_mac_vec(a0, a2, l02.lo, l02.hi, mask_0f);
                    a1 = avx512_gf_mac_vec(a1, a3, l02.lo, l02.hi, mask_0f);
                }
                a2 = _mm512_xor_si512(a2, a0);
                a3 = _mm512_xor_si512(a3, a1);
                if constexpr (!Z01) a0 = avx512_gf_mac_vec(a0, a1, l01.lo, l01.hi, mask_0f);
                a1 = _mm512_xor_si512(a1, a0);
                a2 = avx512_gf_mac_vec(a2, a3, l23.lo, l23.hi, mask_0f);
                a3 = _mm512_xor_si512(a3, a2);
                _mm512_storeu_si512(d0 + i, a0);
                _mm512_storeu_si512(d1 + i, a1);
                _mm512_storeu_si512(d2 + i, a2);
                _mm512_storeu_si512(d3 + i, a3);
            }
        } else {
            for (; i + 64u <= bytes; i += 64u) {
                __m512i a0 = _mm512_loadu_si512(p0 + i);
                __m512i a1 = _mm512_loadu_si512(p1 + i);
                __m512i a2 = _mm512_loadu_si512(p2 + i);
                __m512i a3 = _mm512_loadu_si512(p3 + i);
                if constexpr (!Z02) {
                    a0 = avx512_gf_mac_vec(a0, a2, l02.lo, l02.hi, mask_0f);
                    a1 = avx512_gf_mac_vec(a1, a3, l02.lo, l02.hi, mask_0f);
                }
                a2 = _mm512_xor_si512(a2, a0);
                a3 = _mm512_xor_si512(a3, a1);
                if constexpr (!Z01) a0 = avx512_gf_mac_vec(a0, a1, l01.lo, l01.hi, mask_0f);
                a1 = _mm512_xor_si512(a1, a0);
                a2 = avx512_gf_mac_vec(a2, a3, l23.lo, l23.hi, mask_0f);
                a3 = _mm512_xor_si512(a3, a2);
                if (d0) _mm512_storeu_si512(d0 + i, a0);
                if (d1) _mm512_storeu_si512(d1 + i, a1);
                if (d2) _mm512_storeu_si512(d2 + i, a2);
                if (d3) _mm512_storeu_si512(d3 + i, a3);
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
            if (tw01 == 0u) avx512_gf8_r4_fwd_to_ptrs_t<true, true>(d, dst_off, src_base, src_row_step, bytes, 0u, 0u, tw23);
            else avx512_gf8_r4_fwd_to_ptrs_t<true, false>(d, dst_off, src_base, src_row_step, bytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) avx512_gf8_r4_fwd_to_ptrs_t<false, true>(d, dst_off, src_base, src_row_step, bytes, tw02, 0u, tw23);
            else avx512_gf8_r4_fwd_to_ptrs_t<false, false>(d, dst_off, src_base, src_row_step, bytes, tw02, tw01, tw23);
        }
    }

    // ========================================================================
    // 1-Pass Hoisted-LUT GF(2^32) / GF(2^16) Tower Butterflies & Scale Kernels
    // ========================================================================

    static CHEETAH_FORCE_INLINE void avx512_gf16_mul_512_onthefly(
        __m512i a0, __m512i a1, const NibblePair* tbl,
        const cheetah_core::TowerTwiddle& m, __m512i mask_0f,
        __m512i& out0, __m512i& out1) noexcept {
        const __m512i lo_a = _mm512_and_si512(a0, mask_0f);
        const __m512i hi_a = _mm512_and_si512(_mm512_srli_epi16(a0, 4), mask_0f);
        const __m512i p0 = avx512_gf_mul_nib(lo_a, hi_a, avx512_load_lut(tbl, m.k0));
        const __m512i lo_b = _mm512_and_si512(a1, mask_0f);
        const __m512i hi_b = _mm512_and_si512(_mm512_srli_epi16(a1, 4), mask_0f);
        out0 = avx512_gf_mac_nib(p0, lo_b, hi_b, avx512_load_lut(tbl, m.k1));
        out1 = avx512_gf_mac_nib(p0, _mm512_xor_si512(lo_a, lo_b),
                                 _mm512_xor_si512(hi_a, hi_b),
                                 avx512_load_lut(tbl, m.k2));
    }

    static CHEETAH_FORCE_INLINE void avx512_gf16_mul_256_onthefly(
        __m256i a0, __m256i a1, const NibblePair* tbl,
        const cheetah_core::TowerTwiddle& m, __m256i mask_0f,
        __m256i& out0, __m256i& out1) noexcept {
        const __m256i lo_a = _mm256_and_si256(a0, mask_0f);
        const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(a0, 4), mask_0f);
        const __m256i p0 = avx512_gf_mul_nib_256(lo_a, hi_a, avx512_load_lut_256(tbl, m.k0));
        const __m256i lo_b = _mm256_and_si256(a1, mask_0f);
        const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(a1, 4), mask_0f);
        out0 = avx512_gf_mac_nib_256(p0, lo_b, hi_b, avx512_load_lut_256(tbl, m.k1));
        out1 = avx512_gf_mac_nib_256(p0, _mm256_xor_si256(lo_a, lo_b),
                                     _mm256_xor_si256(hi_a, hi_b),
                                     avx512_load_lut_256(tbl, m.k2));
    }

    static CHEETAH_FORCE_INLINE void avx512_tw32_mul_512(
        __m512i a0, __m512i a1, __m512i a2, __m512i a3,
        const NibblePair* tbl, const cheetah_core::Tower32Twiddle& tw, __m512i mask_0f,
        __m512i& c0, __m512i& c1, __m512i& c2, __m512i& c3) noexcept {
        tbl = avx512_pin_ptr(tbl);
        if (tw.kind == cheetah_core::Twiddle32Kind::ImaginaryV) {
            avx512_gf16_mul_512_onthefly(a2, a3, tbl, tw.m1, mask_0f, c0, c1);
            avx512_gf16_mul_512_onthefly(_mm512_xor_si512(a0, a2), _mm512_xor_si512(a1, a3),
                                         tbl, tw.m2, mask_0f, c2, c3);
            return;
        }
        __m512i p0_lo, p0_hi;
        avx512_gf16_mul_512_onthefly(a0, a1, tbl, tw.m0, mask_0f, p0_lo, p0_hi);
        __m512i p1_lo, p1_hi;
        avx512_gf16_mul_512_onthefly(a2, a3, tbl, tw.m1, mask_0f, p1_lo, p1_hi);
        c0 = _mm512_xor_si512(p0_lo, p1_lo);
        c1 = _mm512_xor_si512(p0_hi, p1_hi);
        if (tw.kind == cheetah_core::Twiddle32Kind::DiagonalV) {
            c2 = p0_lo;
            c3 = p0_hi;
            return;
        }
        __m512i p2_lo, p2_hi;
        avx512_gf16_mul_512_onthefly(_mm512_xor_si512(a0, a2), _mm512_xor_si512(a1, a3),
                                     tbl, tw.m2, mask_0f, p2_lo, p2_hi);
        c2 = _mm512_xor_si512(p0_lo, p2_lo);
        c3 = _mm512_xor_si512(p0_hi, p2_hi);
    }

    static CHEETAH_FORCE_INLINE void avx512_tw32_mul_256(
        __m256i a0, __m256i a1, __m256i a2, __m256i a3,
        const NibblePair* tbl, const cheetah_core::Tower32Twiddle& tw, __m256i mask_0f,
        __m256i& c0, __m256i& c1, __m256i& c2, __m256i& c3) noexcept {
        tbl = avx512_pin_ptr(tbl);
        if (tw.kind == cheetah_core::Twiddle32Kind::ImaginaryV) {
            avx512_gf16_mul_256_onthefly(a2, a3, tbl, tw.m1, mask_0f, c0, c1);
            avx512_gf16_mul_256_onthefly(_mm256_xor_si256(a0, a2), _mm256_xor_si256(a1, a3),
                                         tbl, tw.m2, mask_0f, c2, c3);
            return;
        }
        __m256i p0_lo, p0_hi;
        avx512_gf16_mul_256_onthefly(a0, a1, tbl, tw.m0, mask_0f, p0_lo, p0_hi);
        __m256i p1_lo, p1_hi;
        avx512_gf16_mul_256_onthefly(a2, a3, tbl, tw.m1, mask_0f, p1_lo, p1_hi);
        c0 = _mm256_xor_si256(p0_lo, p1_lo);
        c1 = _mm256_xor_si256(p0_hi, p1_hi);
        if (tw.kind == cheetah_core::Twiddle32Kind::DiagonalV) {
            c2 = p0_lo;
            c3 = p0_hi;
            return;
        }
        __m256i p2_lo, p2_hi;
        avx512_gf16_mul_256_onthefly(_mm256_xor_si256(a0, a2), _mm256_xor_si256(a1, a3),
                                     tbl, tw.m2, mask_0f, p2_lo, p2_hi);
        c2 = _mm256_xor_si256(p0_lo, p2_lo);
        c3 = _mm256_xor_si256(p0_hi, p2_hi);
    }

    CHEETAH_NOINLINE static void tower32_scale(uint8_t* dst, const uint8_t* src,
                                               const cheetah_core::Tower32Twiddle& tw,
                                               size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) { std::memset(dst, 0, bytes); return; }
        if (tw.kind == Twiddle32Kind::One) { if (dst != src) std::memcpy(dst, src, bytes); return; }
        if (tw.kind == Twiddle32Kind::GF256) { scale_buf(dst, src, bytes, tw.m0.k0); return; }
        if (tw.kind == Twiddle32Kind::GF65536) {
            tower_scale_planar_general(dst, src, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t off = 0u;
        for (; off + 256u <= bytes; off += 256u) {
            const __m512i v0 = _mm512_loadu_si512(src + off);
            const __m512i v1 = _mm512_loadu_si512(src + off + 64u);
            const __m512i v2 = _mm512_loadu_si512(src + off + 128u);
            const __m512i v3 = _mm512_loadu_si512(src + off + 192u);
            const __m512i a0 = _mm512_shuffle_i64x2(v0, v2, 0x44);
            const __m512i a1 = _mm512_shuffle_i64x2(v0, v2, 0xEE);
            const __m512i a2 = _mm512_shuffle_i64x2(v1, v3, 0x44);
            const __m512i a3 = _mm512_shuffle_i64x2(v1, v3, 0xEE);
            __m512i c0, c1, c2, c3;
            avx512_tw32_mul_512(a0, a1, a2, a3, tbl, tw, mask_0f, c0, c1, c2, c3);
            _mm512_storeu_si512(dst + off, _mm512_shuffle_i64x2(c0, c1, 0x44));
            _mm512_storeu_si512(dst + off + 64u, _mm512_shuffle_i64x2(c2, c3, 0x44));
            _mm512_storeu_si512(dst + off + 128u, _mm512_shuffle_i64x2(c0, c1, 0xEE));
            _mm512_storeu_si512(dst + off + 192u, _mm512_shuffle_i64x2(c2, c3, 0xEE));
        }
        if (off + 128u <= bytes) {
            const __m256i m256 = _mm512_castsi512_si256(mask_0f);
            const auto* sp = reinterpret_cast<const __m256i*>(src + off);
            auto* dp = reinterpret_cast<__m256i*>(dst + off);
            __m256i c0, c1, c2, c3;
            avx512_tw32_mul_256(_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1),
                                _mm256_loadu_si256(sp + 2), _mm256_loadu_si256(sp + 3),
                                tbl, tw, m256, c0, c1, c2, c3);
            _mm256_storeu_si256(dp, c0);
            _mm256_storeu_si256(dp + 1, c1);
            _mm256_storeu_si256(dp + 2, c2);
            _mm256_storeu_si256(dp + 3, c3);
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
            tower_scale_xor_planar_general(dst, src, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t off = 0u;
        for (; off + 256u <= bytes; off += 256u) {
            const __m512i v0 = _mm512_loadu_si512(src + off);
            const __m512i v1 = _mm512_loadu_si512(src + off + 64u);
            const __m512i v2 = _mm512_loadu_si512(src + off + 128u);
            const __m512i v3 = _mm512_loadu_si512(src + off + 192u);
            const __m512i a0 = _mm512_shuffle_i64x2(v0, v2, 0x44);
            const __m512i a1 = _mm512_shuffle_i64x2(v0, v2, 0xEE);
            const __m512i a2 = _mm512_shuffle_i64x2(v1, v3, 0x44);
            const __m512i a3 = _mm512_shuffle_i64x2(v1, v3, 0xEE);
            __m512i c0, c1, c2, c3;
            avx512_tw32_mul_512(a0, a1, a2, a3, tbl, tw, mask_0f, c0, c1, c2, c3);
            _mm512_storeu_si512(dst + off, _mm512_xor_si512(_mm512_loadu_si512(dst + off), _mm512_shuffle_i64x2(c0, c1, 0x44)));
            _mm512_storeu_si512(dst + off + 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + off + 64u), _mm512_shuffle_i64x2(c2, c3, 0x44)));
            _mm512_storeu_si512(dst + off + 128u, _mm512_xor_si512(_mm512_loadu_si512(dst + off + 128u), _mm512_shuffle_i64x2(c0, c1, 0xEE)));
            _mm512_storeu_si512(dst + off + 192u, _mm512_xor_si512(_mm512_loadu_si512(dst + off + 192u), _mm512_shuffle_i64x2(c2, c3, 0xEE)));
        }
        if (off + 128u <= bytes) {
            const __m256i m256 = _mm512_castsi512_si256(mask_0f);
            const auto* sp = reinterpret_cast<const __m256i*>(src + off);
            auto* dp = reinterpret_cast<__m256i*>(dst + off);
            __m256i c0, c1, c2, c3;
            avx512_tw32_mul_256(_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1),
                                _mm256_loadu_si256(sp + 2), _mm256_loadu_si256(sp + 3),
                                tbl, tw, m256, c0, c1, c2, c3);
            _mm256_storeu_si256(dp, _mm256_xor_si256(_mm256_loadu_si256(dp), c0));
            _mm256_storeu_si256(dp + 1, _mm256_xor_si256(_mm256_loadu_si256(dp + 1), c1));
            _mm256_storeu_si256(dp + 2, _mm256_xor_si256(_mm256_loadu_si256(dp + 2), c2));
            _mm256_storeu_si256(dp + 3, _mm256_xor_si256(_mm256_loadu_si256(dp + 3), c3));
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
            tower_r2_fwd_planar_general(x, y, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t off = 0u;
        for (; off + 256u <= bytes; off += 256u) {
            const __m512i y0 = _mm512_loadu_si512(y + off);
            const __m512i y1 = _mm512_loadu_si512(y + off + 64u);
            const __m512i y2 = _mm512_loadu_si512(y + off + 128u);
            const __m512i y3 = _mm512_loadu_si512(y + off + 192u);
            __m512i c0, c1, c2, c3;
            avx512_tw32_mul_512(_mm512_shuffle_i64x2(y0, y2, 0x44),
                                _mm512_shuffle_i64x2(y0, y2, 0xEE),
                                _mm512_shuffle_i64x2(y1, y3, 0x44),
                                _mm512_shuffle_i64x2(y1, y3, 0xEE),
                                tbl, tw, mask_0f, c0, c1, c2, c3);
            const __m512i nx0 = _mm512_xor_si512(_mm512_loadu_si512(x + off), _mm512_shuffle_i64x2(c0, c1, 0x44));
            const __m512i nx1 = _mm512_xor_si512(_mm512_loadu_si512(x + off + 64u), _mm512_shuffle_i64x2(c2, c3, 0x44));
            const __m512i nx2 = _mm512_xor_si512(_mm512_loadu_si512(x + off + 128u), _mm512_shuffle_i64x2(c0, c1, 0xEE));
            const __m512i nx3 = _mm512_xor_si512(_mm512_loadu_si512(x + off + 192u), _mm512_shuffle_i64x2(c2, c3, 0xEE));
            _mm512_storeu_si512(x + off, nx0);
            _mm512_storeu_si512(x + off + 64u, nx1);
            _mm512_storeu_si512(x + off + 128u, nx2);
            _mm512_storeu_si512(x + off + 192u, nx3);
            _mm512_storeu_si512(y + off, _mm512_xor_si512(nx0, y0));
            _mm512_storeu_si512(y + off + 64u, _mm512_xor_si512(nx1, y1));
            _mm512_storeu_si512(y + off + 128u, _mm512_xor_si512(nx2, y2));
            _mm512_storeu_si512(y + off + 192u, _mm512_xor_si512(nx3, y3));
        }
        if (off + 128u <= bytes) {
            const __m256i m256 = _mm512_castsi512_si256(mask_0f);
            auto* xp = reinterpret_cast<__m256i*>(x + off);
            auto* yp = reinterpret_cast<__m256i*>(y + off);
            const __m256i y0 = _mm256_loadu_si256(yp);
            const __m256i y1 = _mm256_loadu_si256(yp + 1);
            const __m256i y2 = _mm256_loadu_si256(yp + 2);
            const __m256i y3 = _mm256_loadu_si256(yp + 3);
            __m256i c0, c1, c2, c3;
            avx512_tw32_mul_256(y0, y1, y2, y3, tbl, tw, m256, c0, c1, c2, c3);
            const __m256i nx0 = _mm256_xor_si256(_mm256_loadu_si256(xp), c0);
            const __m256i nx1 = _mm256_xor_si256(_mm256_loadu_si256(xp + 1), c1);
            const __m256i nx2 = _mm256_xor_si256(_mm256_loadu_si256(xp + 2), c2);
            const __m256i nx3 = _mm256_xor_si256(_mm256_loadu_si256(xp + 3), c3);
            _mm256_storeu_si256(xp, nx0); _mm256_storeu_si256(yp, _mm256_xor_si256(nx0, y0));
            _mm256_storeu_si256(xp + 1, nx1); _mm256_storeu_si256(yp + 1, _mm256_xor_si256(nx1, y1));
            _mm256_storeu_si256(xp + 2, nx2); _mm256_storeu_si256(yp + 2, _mm256_xor_si256(nx2, y2));
            _mm256_storeu_si256(xp + 3, nx3); _mm256_storeu_si256(yp + 3, _mm256_xor_si256(nx3, y3));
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
            tower_r2_inv_planar_general(x, y, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        size_t off = 0u;
        for (; off + 256u <= bytes; off += 256u) {
            const __m512i x0 = _mm512_loadu_si512(x + off);
            const __m512i x1 = _mm512_loadu_si512(x + off + 64u);
            const __m512i x2 = _mm512_loadu_si512(x + off + 128u);
            const __m512i x3 = _mm512_loadu_si512(x + off + 192u);
            const __m512i ny0 = _mm512_xor_si512(x0, _mm512_loadu_si512(y + off));
            const __m512i ny1 = _mm512_xor_si512(x1, _mm512_loadu_si512(y + off + 64u));
            const __m512i ny2 = _mm512_xor_si512(x2, _mm512_loadu_si512(y + off + 128u));
            const __m512i ny3 = _mm512_xor_si512(x3, _mm512_loadu_si512(y + off + 192u));
            _mm512_storeu_si512(y + off, ny0);
            _mm512_storeu_si512(y + off + 64u, ny1);
            _mm512_storeu_si512(y + off + 128u, ny2);
            _mm512_storeu_si512(y + off + 192u, ny3);
            __m512i c0, c1, c2, c3;
            avx512_tw32_mul_512(_mm512_shuffle_i64x2(ny0, ny2, 0x44),
                                _mm512_shuffle_i64x2(ny0, ny2, 0xEE),
                                _mm512_shuffle_i64x2(ny1, ny3, 0x44),
                                _mm512_shuffle_i64x2(ny1, ny3, 0xEE),
                                tbl, tw, mask_0f, c0, c1, c2, c3);
            _mm512_storeu_si512(x + off, _mm512_xor_si512(x0, _mm512_shuffle_i64x2(c0, c1, 0x44)));
            _mm512_storeu_si512(x + off + 64u, _mm512_xor_si512(x1, _mm512_shuffle_i64x2(c2, c3, 0x44)));
            _mm512_storeu_si512(x + off + 128u, _mm512_xor_si512(x2, _mm512_shuffle_i64x2(c0, c1, 0xEE)));
            _mm512_storeu_si512(x + off + 192u, _mm512_xor_si512(x3, _mm512_shuffle_i64x2(c2, c3, 0xEE)));
        }
        if (off + 128u <= bytes) {
            const __m256i m256 = _mm512_castsi512_si256(mask_0f);
            auto* xp = reinterpret_cast<__m256i*>(x + off);
            auto* yp = reinterpret_cast<__m256i*>(y + off);
            const __m256i x0 = _mm256_loadu_si256(xp);
            const __m256i x1 = _mm256_loadu_si256(xp + 1);
            const __m256i x2 = _mm256_loadu_si256(xp + 2);
            const __m256i x3 = _mm256_loadu_si256(xp + 3);
            const __m256i ny0 = _mm256_xor_si256(x0, _mm256_loadu_si256(yp));
            const __m256i ny1 = _mm256_xor_si256(x1, _mm256_loadu_si256(yp + 1));
            const __m256i ny2 = _mm256_xor_si256(x2, _mm256_loadu_si256(yp + 2));
            const __m256i ny3 = _mm256_xor_si256(x3, _mm256_loadu_si256(yp + 3));
            _mm256_storeu_si256(yp, ny0);
            _mm256_storeu_si256(yp + 1, ny1);
            _mm256_storeu_si256(yp + 2, ny2);
            _mm256_storeu_si256(yp + 3, ny3);
            __m256i c0, c1, c2, c3;
            avx512_tw32_mul_256(ny0, ny1, ny2, ny3, tbl, tw, m256, c0, c1, c2, c3);
            _mm256_storeu_si256(xp, _mm256_xor_si256(x0, c0));
            _mm256_storeu_si256(xp + 1, _mm256_xor_si256(x1, c1));
            _mm256_storeu_si256(xp + 2, _mm256_xor_si256(x2, c2));
            _mm256_storeu_si256(xp + 3, _mm256_xor_si256(x3, c3));
        }
    }

    CHEETAH_NOINLINE static void tower32_st0_inv_pair(uint8_t* __restrict dx, uint8_t* __restrict dy,
                                                      const uint8_t* __restrict sx, const uint8_t* __restrict sy,
                                                      const cheetah_core::Tower32Twiddle& tw,
                                                      size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) {
            size_t off = 0u;
            for (; off + 128u <= bytes; off += 128u) {
                const __m512i a0 = _mm512_loadu_si512(sx + off);
                const __m512i a1 = _mm512_loadu_si512(sx + off + 64u);
                const __m512i b0 = _mm512_loadu_si512(sy + off);
                const __m512i b1 = _mm512_loadu_si512(sy + off + 64u);
                _mm512_storeu_si512(dx + off, a0);
                _mm512_storeu_si512(dy + off, _mm512_xor_si512(a0, b0));
                _mm512_storeu_si512(dx + off + 64u, a1);
                _mm512_storeu_si512(dy + off + 64u, _mm512_xor_si512(a1, b1));
            }
            for (; off + 64u <= bytes; off += 64u) {
                const __m512i a0 = _mm512_loadu_si512(sx + off);
                const __m512i b0 = _mm512_loadu_si512(sy + off);
                _mm512_storeu_si512(dx + off, a0);
                _mm512_storeu_si512(dy + off, _mm512_xor_si512(a0, b0));
            }
            return;
        }
        if (tw.kind == Twiddle32Kind::One) {
            size_t off = 0u;
            for (; off + 128u <= bytes; off += 128u) {
                const __m512i a0 = _mm512_loadu_si512(sx + off);
                const __m512i a1 = _mm512_loadu_si512(sx + off + 64u);
                const __m512i b0 = _mm512_loadu_si512(sy + off);
                const __m512i b1 = _mm512_loadu_si512(sy + off + 64u);
                _mm512_storeu_si512(dx + off, b0);
                _mm512_storeu_si512(dy + off, _mm512_xor_si512(a0, b0));
                _mm512_storeu_si512(dx + off + 64u, b1);
                _mm512_storeu_si512(dy + off + 64u, _mm512_xor_si512(a1, b1));
            }
            for (; off + 64u <= bytes; off += 64u) {
                const __m512i a0 = _mm512_loadu_si512(sx + off);
                const __m512i b0 = _mm512_loadu_si512(sy + off);
                _mm512_storeu_si512(dx + off, b0);
                _mm512_storeu_si512(dy + off, _mm512_xor_si512(a0, b0));
            }
            return;
        }
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        if (tw.kind == Twiddle32Kind::GF256) {
            const Avx512LutPair lut = avx512_load_lut(kNibblePairTbl.entry, tw.m0.k0);
            size_t off = 0u;
            for (; off + 128u <= bytes; off += 128u) {
                const __m512i a0 = _mm512_loadu_si512(sx + off);
                const __m512i a1 = _mm512_loadu_si512(sx + off + 64u);
                const __m512i ny0 = _mm512_xor_si512(a0, _mm512_loadu_si512(sy + off));
                const __m512i ny1 = _mm512_xor_si512(a1, _mm512_loadu_si512(sy + off + 64u));
                _mm512_storeu_si512(dy + off, ny0);
                _mm512_storeu_si512(dx + off, avx512_gf_mac_vec(a0, ny0, lut.lo, lut.hi, mask_0f));
                _mm512_storeu_si512(dy + off + 64u, ny1);
                _mm512_storeu_si512(dx + off + 64u, avx512_gf_mac_vec(a1, ny1, lut.lo, lut.hi, mask_0f));
            }
            for (; off + 64u <= bytes; off += 64u) {
                const __m512i a0 = _mm512_loadu_si512(sx + off);
                const __m512i ny0 = _mm512_xor_si512(a0, _mm512_loadu_si512(sy + off));
                _mm512_storeu_si512(dy + off, ny0);
                _mm512_storeu_si512(dx + off, avx512_gf_mac_vec(a0, ny0, lut.lo, lut.hi, mask_0f));
            }
            return;
        }
        if (tw.kind == Twiddle32Kind::GF65536) {
            const Avx512LutPair l0 = avx512_load_lut(kNibblePairTbl.entry, tw.m0.k0);
            const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, tw.m0.k1);
            const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, tw.m0.k2);
            size_t off = 0u;
            for (; off + 128u <= bytes; off += 128u) {
                const __m512i sx0 = _mm512_loadu_si512(sx + off);
                const __m512i sx1 = _mm512_loadu_si512(sx + off + 64u);
                const __m512i ny0 = _mm512_xor_si512(sx0, _mm512_loadu_si512(sy + off));
                const __m512i ny1 = _mm512_xor_si512(sx1, _mm512_loadu_si512(sy + off + 64u));
                _mm512_storeu_si512(dy + off, ny0);
                _mm512_storeu_si512(dy + off + 64u, ny1);
                const __m512i a0 = _mm512_shuffle_i64x2(ny0, ny1, 0x44);
                const __m512i a1 = _mm512_shuffle_i64x2(ny0, ny1, 0xEE);
                const __m512i lo_a = _mm512_and_si512(a0, mask_0f);
                const __m512i hi_a = _mm512_and_si512(_mm512_srli_epi16(a0, 4), mask_0f);
                const __m512i p0 = avx512_gf_mul_nib(lo_a, hi_a, l0);
                const __m512i lo_b = _mm512_and_si512(a1, mask_0f);
                const __m512i hi_b = _mm512_and_si512(_mm512_srli_epi16(a1, 4), mask_0f);
                const __m512i r0 = avx512_gf_mac_nib(p0, lo_b, hi_b, l1);
                const __m512i r1 = avx512_gf_mac_nib(p0, _mm512_xor_si512(lo_a, lo_b),
                                                     _mm512_xor_si512(hi_a, hi_b), l2);
                _mm512_storeu_si512(dx + off, _mm512_xor_si512(sx0, _mm512_shuffle_i64x2(r0, r1, 0x44)));
                _mm512_storeu_si512(dx + off + 64u, _mm512_xor_si512(sx1, _mm512_shuffle_i64x2(r0, r1, 0xEE)));
            }
            if (off + 64u <= bytes) {
                const __m256i m256 = _mm512_castsi512_si256(mask_0f);
                const __m256i sx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off));
                const __m256i sx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off + 32u));
                const __m256i a0 = _mm256_xor_si256(sx0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off)));
                const __m256i a1 = _mm256_xor_si256(sx1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off + 32u)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off), a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off + 32u), a1);
                const __m256i lo_a = _mm256_and_si256(a0, m256);
                const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(a0, 4), m256);
                const __m256i p0 = avx512_gf_mul_nib_256(lo_a, hi_a, Avx512LutPair256{_mm512_castsi512_si256(l0.lo), _mm512_castsi512_si256(l0.hi)});
                const __m256i lo_b = _mm256_and_si256(a1, m256);
                const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(a1, 4), m256);
                const __m256i r0 = avx512_gf_mac_nib_256(p0, lo_b, hi_b, Avx512LutPair256{_mm512_castsi512_si256(l1.lo), _mm512_castsi512_si256(l1.hi)});
                const __m256i r1 = avx512_gf_mac_nib_256(p0, _mm256_xor_si256(lo_a, lo_b), _mm256_xor_si256(hi_a, hi_b), Avx512LutPair256{_mm512_castsi512_si256(l2.lo), _mm512_castsi512_si256(l2.hi)});
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off), _mm256_xor_si256(sx0, r0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off + 32u), _mm256_xor_si256(sx1, r1));
            }
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        size_t off = 0u;
        for (; off + 256u <= bytes; off += 256u) {
            const __m512i x0 = _mm512_loadu_si512(sx + off);
            const __m512i x1 = _mm512_loadu_si512(sx + off + 64u);
            const __m512i x2 = _mm512_loadu_si512(sx + off + 128u);
            const __m512i x3 = _mm512_loadu_si512(sx + off + 192u);
            const __m512i ny0 = _mm512_xor_si512(x0, _mm512_loadu_si512(sy + off));
            const __m512i ny1 = _mm512_xor_si512(x1, _mm512_loadu_si512(sy + off + 64u));
            const __m512i ny2 = _mm512_xor_si512(x2, _mm512_loadu_si512(sy + off + 128u));
            const __m512i ny3 = _mm512_xor_si512(x3, _mm512_loadu_si512(sy + off + 192u));
            _mm512_storeu_si512(dy + off, ny0);
            _mm512_storeu_si512(dy + off + 64u, ny1);
            _mm512_storeu_si512(dy + off + 128u, ny2);
            _mm512_storeu_si512(dy + off + 192u, ny3);
            __m512i c0, c1, c2, c3;
            avx512_tw32_mul_512(_mm512_shuffle_i64x2(ny0, ny2, 0x44),
                                _mm512_shuffle_i64x2(ny0, ny2, 0xEE),
                                _mm512_shuffle_i64x2(ny1, ny3, 0x44),
                                _mm512_shuffle_i64x2(ny1, ny3, 0xEE),
                                tbl, tw, mask_0f, c0, c1, c2, c3);
            _mm512_storeu_si512(dx + off, _mm512_xor_si512(x0, _mm512_shuffle_i64x2(c0, c1, 0x44)));
            _mm512_storeu_si512(dx + off + 64u, _mm512_xor_si512(x1, _mm512_shuffle_i64x2(c2, c3, 0x44)));
            _mm512_storeu_si512(dx + off + 128u, _mm512_xor_si512(x2, _mm512_shuffle_i64x2(c0, c1, 0xEE)));
            _mm512_storeu_si512(dx + off + 192u, _mm512_xor_si512(x3, _mm512_shuffle_i64x2(c2, c3, 0xEE)));
        }
        if (off + 128u <= bytes) {
            const __m256i m256 = _mm512_castsi512_si256(mask_0f);
            const auto* sxp = reinterpret_cast<const __m256i*>(sx + off);
            const auto* syp = reinterpret_cast<const __m256i*>(sy + off);
            auto* dxp = reinterpret_cast<__m256i*>(dx + off);
            auto* dyp = reinterpret_cast<__m256i*>(dy + off);
            const __m256i x0 = _mm256_loadu_si256(sxp);
            const __m256i x1 = _mm256_loadu_si256(sxp + 1);
            const __m256i x2 = _mm256_loadu_si256(sxp + 2);
            const __m256i x3 = _mm256_loadu_si256(sxp + 3);
            const __m256i ny0 = _mm256_xor_si256(x0, _mm256_loadu_si256(syp));
            const __m256i ny1 = _mm256_xor_si256(x1, _mm256_loadu_si256(syp + 1));
            const __m256i ny2 = _mm256_xor_si256(x2, _mm256_loadu_si256(syp + 2));
            const __m256i ny3 = _mm256_xor_si256(x3, _mm256_loadu_si256(syp + 3));
            _mm256_storeu_si256(dyp, ny0);
            _mm256_storeu_si256(dyp + 1, ny1);
            _mm256_storeu_si256(dyp + 2, ny2);
            _mm256_storeu_si256(dyp + 3, ny3);
            __m256i c0, c1, c2, c3;
            avx512_tw32_mul_256(ny0, ny1, ny2, ny3, tbl, tw, m256, c0, c1, c2, c3);
            _mm256_storeu_si256(dxp, _mm256_xor_si256(x0, c0));
            _mm256_storeu_si256(dxp + 1, _mm256_xor_si256(x1, c1));
            _mm256_storeu_si256(dxp + 2, _mm256_xor_si256(x2, c2));
            _mm256_storeu_si256(dxp + 3, _mm256_xor_si256(x3, c3));
        }
    }

    CHEETAH_NOINLINE static void tower32_st0_fwd_pair(uint8_t* __restrict dx, uint8_t* __restrict dy,
                                                      const uint8_t* __restrict sx, const uint8_t* __restrict sy,
                                                      const cheetah_core::Tower32Twiddle& tw,
                                                      size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) {
            if (!dy) { std::memcpy(dx, sx, bytes); return; }
            size_t off = 0u;
            for (; off + 128u <= bytes; off += 128u) {
                const __m512i a0 = _mm512_loadu_si512(sx + off);
                const __m512i a1 = _mm512_loadu_si512(sx + off + 64u);
                const __m512i b0 = _mm512_loadu_si512(sy + off);
                const __m512i b1 = _mm512_loadu_si512(sy + off + 64u);
                _mm512_storeu_si512(dx + off, a0);
                _mm512_storeu_si512(dy + off, _mm512_xor_si512(a0, b0));
                _mm512_storeu_si512(dx + off + 64u, a1);
                _mm512_storeu_si512(dy + off + 64u, _mm512_xor_si512(a1, b1));
            }
            for (; off + 64u <= bytes; off += 64u) {
                const __m512i a0 = _mm512_loadu_si512(sx + off);
                const __m512i b0 = _mm512_loadu_si512(sy + off);
                _mm512_storeu_si512(dx + off, a0);
                _mm512_storeu_si512(dy + off, _mm512_xor_si512(a0, b0));
            }
            return;
        }
        if (tw.kind == Twiddle32Kind::One) {
            size_t off = 0u;
            for (; off + 128u <= bytes; off += 128u) {
                const __m512i a0 = _mm512_loadu_si512(sx + off);
                const __m512i a1 = _mm512_loadu_si512(sx + off + 64u);
                const __m512i b0 = _mm512_loadu_si512(sy + off);
                const __m512i b1 = _mm512_loadu_si512(sy + off + 64u);
                _mm512_storeu_si512(dx + off, _mm512_xor_si512(a0, b0));
                _mm512_storeu_si512(dx + off + 64u, _mm512_xor_si512(a1, b1));
                if (dy) {
                    _mm512_storeu_si512(dy + off, a0);
                    _mm512_storeu_si512(dy + off + 64u, a1);
                }
            }
            for (; off + 64u <= bytes; off += 64u) {
                const __m512i a0 = _mm512_loadu_si512(sx + off);
                const __m512i b0 = _mm512_loadu_si512(sy + off);
                _mm512_storeu_si512(dx + off, _mm512_xor_si512(a0, b0));
                if (dy) _mm512_storeu_si512(dy + off, a0);
            }
            return;
        }
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        if (tw.kind == Twiddle32Kind::GF256) {
            const Avx512LutPair lut = avx512_load_lut(kNibblePairTbl.entry, tw.m0.k0);
            size_t off = 0u;
            for (; off + 128u <= bytes; off += 128u) {
                const __m512i a0 = _mm512_loadu_si512(sx + off);
                const __m512i a1 = _mm512_loadu_si512(sx + off + 64u);
                const __m512i b0 = _mm512_loadu_si512(sy + off);
                const __m512i b1 = _mm512_loadu_si512(sy + off + 64u);
                const __m512i nx0 = avx512_gf_mac_vec(a0, b0, lut.lo, lut.hi, mask_0f);
                const __m512i nx1 = avx512_gf_mac_vec(a1, b1, lut.lo, lut.hi, mask_0f);
                _mm512_storeu_si512(dx + off, nx0);
                _mm512_storeu_si512(dx + off + 64u, nx1);
                if (dy) {
                    _mm512_storeu_si512(dy + off, _mm512_xor_si512(nx0, b0));
                    _mm512_storeu_si512(dy + off + 64u, _mm512_xor_si512(nx1, b1));
                }
            }
            for (; off + 64u <= bytes; off += 64u) {
                const __m512i a0 = _mm512_loadu_si512(sx + off);
                const __m512i b0 = _mm512_loadu_si512(sy + off);
                const __m512i nx0 = avx512_gf_mac_vec(a0, b0, lut.lo, lut.hi, mask_0f);
                _mm512_storeu_si512(dx + off, nx0);
                if (dy) _mm512_storeu_si512(dy + off, _mm512_xor_si512(nx0, b0));
            }
            return;
        }
        if (tw.kind == Twiddle32Kind::GF65536) {
            const Avx512LutPair l0 = avx512_load_lut(kNibblePairTbl.entry, tw.m0.k0);
            const Avx512LutPair l1 = avx512_load_lut(kNibblePairTbl.entry, tw.m0.k1);
            const Avx512LutPair l2 = avx512_load_lut(kNibblePairTbl.entry, tw.m0.k2);
            size_t off = 0u;
            for (; off + 128u <= bytes; off += 128u) {
                const __m512i sy0 = _mm512_loadu_si512(sy + off);
                const __m512i sy1 = _mm512_loadu_si512(sy + off + 64u);
                const __m512i a0 = _mm512_shuffle_i64x2(sy0, sy1, 0x44);
                const __m512i a1 = _mm512_shuffle_i64x2(sy0, sy1, 0xEE);
                const __m512i lo_a = _mm512_and_si512(a0, mask_0f);
                const __m512i hi_a = _mm512_and_si512(_mm512_srli_epi16(a0, 4), mask_0f);
                const __m512i p0 = avx512_gf_mul_nib(lo_a, hi_a, l0);
                const __m512i lo_b = _mm512_and_si512(a1, mask_0f);
                const __m512i hi_b = _mm512_and_si512(_mm512_srli_epi16(a1, 4), mask_0f);
                const __m512i r0 = avx512_gf_mac_nib(p0, lo_b, hi_b, l1);
                const __m512i r1 = avx512_gf_mac_nib(p0, _mm512_xor_si512(lo_a, lo_b),
                                                     _mm512_xor_si512(hi_a, hi_b), l2);
                const __m512i nx0 = _mm512_xor_si512(_mm512_loadu_si512(sx + off), _mm512_shuffle_i64x2(r0, r1, 0x44));
                const __m512i nx1 = _mm512_xor_si512(_mm512_loadu_si512(sx + off + 64u), _mm512_shuffle_i64x2(r0, r1, 0xEE));
                _mm512_storeu_si512(dx + off, nx0);
                _mm512_storeu_si512(dx + off + 64u, nx1);
                if (dy) {
                    _mm512_storeu_si512(dy + off, _mm512_xor_si512(nx0, sy0));
                    _mm512_storeu_si512(dy + off + 64u, _mm512_xor_si512(nx1, sy1));
                }
            }
            if (off + 64u <= bytes) {
                const __m256i m256 = _mm512_castsi512_si256(mask_0f);
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + off + 32u));
                const __m256i lo_a = _mm256_and_si256(a0, m256);
                const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(a0, 4), m256);
                const __m256i p0 = avx512_gf_mul_nib_256(lo_a, hi_a, Avx512LutPair256{_mm512_castsi512_si256(l0.lo), _mm512_castsi512_si256(l0.hi)});
                const __m256i lo_b = _mm256_and_si256(a1, m256);
                const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(a1, 4), m256);
                const __m256i r0 = avx512_gf_mac_nib_256(p0, lo_b, hi_b, Avx512LutPair256{_mm512_castsi512_si256(l1.lo), _mm512_castsi512_si256(l1.hi)});
                const __m256i r1 = avx512_gf_mac_nib_256(p0, _mm256_xor_si256(lo_a, lo_b), _mm256_xor_si256(hi_a, hi_b), Avx512LutPair256{_mm512_castsi512_si256(l2.lo), _mm512_castsi512_si256(l2.hi)});
                const __m256i nx0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off)), r0);
                const __m256i nx1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + off + 32u)), r1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off), nx0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + off + 32u), nx1);
                if (dy) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off), _mm256_xor_si256(nx0, a0));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + off + 32u), _mm256_xor_si256(nx1, a1));
                }
            }
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        size_t off = 0u;
        for (; off + 256u <= bytes; off += 256u) {
            const __m512i y0 = _mm512_loadu_si512(sy + off);
            const __m512i y1 = _mm512_loadu_si512(sy + off + 64u);
            const __m512i y2 = _mm512_loadu_si512(sy + off + 128u);
            const __m512i y3 = _mm512_loadu_si512(sy + off + 192u);
            __m512i c0, c1, c2, c3;
            avx512_tw32_mul_512(_mm512_shuffle_i64x2(y0, y2, 0x44),
                                _mm512_shuffle_i64x2(y0, y2, 0xEE),
                                _mm512_shuffle_i64x2(y1, y3, 0x44),
                                _mm512_shuffle_i64x2(y1, y3, 0xEE),
                                tbl, tw, mask_0f, c0, c1, c2, c3);
            const __m512i nx0 = _mm512_xor_si512(_mm512_loadu_si512(sx + off), _mm512_shuffle_i64x2(c0, c1, 0x44));
            const __m512i nx1 = _mm512_xor_si512(_mm512_loadu_si512(sx + off + 64u), _mm512_shuffle_i64x2(c2, c3, 0x44));
            const __m512i nx2 = _mm512_xor_si512(_mm512_loadu_si512(sx + off + 128u), _mm512_shuffle_i64x2(c0, c1, 0xEE));
            const __m512i nx3 = _mm512_xor_si512(_mm512_loadu_si512(sx + off + 192u), _mm512_shuffle_i64x2(c2, c3, 0xEE));
            _mm512_storeu_si512(dx + off, nx0);
            _mm512_storeu_si512(dx + off + 64u, nx1);
            _mm512_storeu_si512(dx + off + 128u, nx2);
            _mm512_storeu_si512(dx + off + 192u, nx3);
            if (dy) {
                _mm512_storeu_si512(dy + off, _mm512_xor_si512(nx0, y0));
                _mm512_storeu_si512(dy + off + 64u, _mm512_xor_si512(nx1, y1));
                _mm512_storeu_si512(dy + off + 128u, _mm512_xor_si512(nx2, y2));
                _mm512_storeu_si512(dy + off + 192u, _mm512_xor_si512(nx3, y3));
            }
        }
        if (off + 128u <= bytes) {
            const __m256i m256 = _mm512_castsi512_si256(mask_0f);
            const auto* sxp = reinterpret_cast<const __m256i*>(sx + off);
            const auto* syp = reinterpret_cast<const __m256i*>(sy + off);
            auto* dxp = reinterpret_cast<__m256i*>(dx + off);
            const __m256i y0 = _mm256_loadu_si256(syp);
            const __m256i y1 = _mm256_loadu_si256(syp + 1);
            const __m256i y2 = _mm256_loadu_si256(syp + 2);
            const __m256i y3 = _mm256_loadu_si256(syp + 3);
            __m256i c0, c1, c2, c3;
            avx512_tw32_mul_256(y0, y1, y2, y3, tbl, tw, m256, c0, c1, c2, c3);
            const __m256i nx0 = _mm256_xor_si256(_mm256_loadu_si256(sxp), c0);
            const __m256i nx1 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 1), c1);
            const __m256i nx2 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 2), c2);
            const __m256i nx3 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 3), c3);
            _mm256_storeu_si256(dxp, nx0);
            _mm256_storeu_si256(dxp + 1, nx1);
            _mm256_storeu_si256(dxp + 2, nx2);
            _mm256_storeu_si256(dxp + 3, nx3);
            if (dy) {
                auto* dyp = reinterpret_cast<__m256i*>(dy + off);
                _mm256_storeu_si256(dyp, _mm256_xor_si256(nx0, y0));
                _mm256_storeu_si256(dyp + 1, _mm256_xor_si256(nx1, y1));
                _mm256_storeu_si256(dyp + 2, _mm256_xor_si256(nx2, y2));
                _mm256_storeu_si256(dyp + 3, _mm256_xor_si256(nx3, y3));
            }
        }
    }
};

}  // namespace
