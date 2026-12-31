#include <new>
// Strictly pure-POD 512-bit AVX-512F/BW/VL + GFNI leaf kernels for Cheetah Shard-EC.
// ZERO STL headers, ZERO COMDATs (-fno-exceptions), ZERO static constructors (.init_array),
// ZERO inner-loop ZMM/YMM stack spills.

#if defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))

#include "shard_ec_kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#if defined(_MSC_VER)
# include <intrin.h>
#endif

#include "cheetah_compiler.hpp"
#include "core/gf256.hpp"

#if defined(__GNUC__) || defined(__clang__)
#define CHEETAH_SEC_OPAQUE_REG(x) __asm__ volatile("" : "+r"(x))
#else
#define CHEETAH_SEC_OPAQUE_REG(x) ((void)(x))
#endif

namespace cheetah_core::shard_ec {

namespace {

using cheetah_core::gf256_mul_m128;
using cheetah_core::gf256_mul_m256;
using cheetah_core::gf256_mul_m512;
using cheetah_core::gf256_mulmat_128;
using cheetah_core::gf256_mulmat_256;
using cheetah_core::gf256_mulmat_512;
using cheetah_core::kGF256MulMat11D;
using cheetah_core::kPascalIso11B11D;

static CHEETAH_FORCE_INLINE uint8_t t_iso(uint8_t x) noexcept {
    return cheetah_core::gf256_affine_eval_scalar(x, kPascalIso11B11D, 0u);
}

static CHEETAH_FORCE_INLINE __m128i iso128(__m128i x) noexcept {
    return _mm_gf2p8affine_epi64_epi8(
        x, _mm_set1_epi64x(static_cast<long long>(kPascalIso11B11D)), 0);
}

static CHEETAH_FORCE_INLINE __m256i iso256(__m256i x) noexcept {
    return _mm256_gf2p8affine_epi64_epi8(
        x, _mm256_set1_epi64x(static_cast<long long>(kPascalIso11B11D)), 0);
}

static CHEETAH_FORCE_INLINE __m512i iso512(__m512i x) noexcept {
    return _mm512_gf2p8affine_epi64_epi8(
        x, _mm512_set1_epi64(static_cast<long long>(kPascalIso11B11D)), 0);
}

// Private scalar GF(2^8) (0x11D), GF(2^16) (u^2 + u + alpha), and GF(2^32) (v^2 + v + beta)
// helpers used ONLY outside hot SIMD loops (constant pre-folding, epilogue reduction, small tails).
static CHEETAH_FORCE_INLINE uint8_t s_gf8_mul(uint8_t a, uint8_t b) noexcept {
    uint8_t p = 0u;
    for (int k = 0; k < 8; ++k) {
        if ((b & 1u) != 0u) p ^= a;
        const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
        a = static_cast<uint8_t>(a << 1u);
        if (hi != 0u) a ^= 0x1Du;
        b >>= 1u;
    }
    return p;
}

static CHEETAH_FORCE_INLINE uint16_t s_gf16_mul(uint16_t a, uint16_t b, uint8_t alpha) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
    const uint8_t p0 = s_gf8_mul(a0, b0);
    const uint8_t p1 = s_gf8_mul(alpha, s_gf8_mul(a1, b1));
    const uint8_t p2 = s_gf8_mul(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    return static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ p1) |
                                 (static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ p2)) << 8u));
}

static CHEETAH_FORCE_INLINE uint32_t s_gf32_mul(
    uint32_t a, uint32_t b, uint8_t alpha, uint16_t beta) noexcept {
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
    const uint16_t b0 = static_cast<uint16_t>(b & 0xFFFFu);
    const uint16_t b1 = static_cast<uint16_t>(b >> 16u);
    const uint16_t p0 = s_gf16_mul(a0, b0, alpha);
    const uint16_t p1 = s_gf16_mul(beta, s_gf16_mul(a1, b1, alpha), alpha);
    const uint16_t p2 = s_gf16_mul(static_cast<uint16_t>(a0 ^ a1),
                                   static_cast<uint16_t>(b0 ^ b1), alpha);
    return static_cast<uint32_t>(static_cast<uint16_t>(p0 ^ p1)) |
           (static_cast<uint32_t>(static_cast<uint16_t>(p0 ^ p2)) << 16u);
}

CHEETAH_NOINLINE_NOVEC void s_gf8_pw_tail(
    uint8_t* __restrict dst, const uint8_t* __restrict src, size_t i, size_t count) noexcept {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (; i < count; ++i) dst[i] = s_gf8_mul(dst[i], src[i]);
}

CHEETAH_NOINLINE_NOVEC void s_gf16_pw_tail(
    uint16_t* __restrict dst, const uint16_t* __restrict src,
    size_t i, size_t count, uint8_t alpha) noexcept {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (; i < count; ++i) dst[i] = s_gf16_mul(dst[i], src[i], alpha);
}

CHEETAH_NOINLINE_NOVEC void s_gf32_pw_tail(
    uint32_t* __restrict dst, const uint32_t* __restrict src,
    size_t i, size_t count, uint8_t alpha, uint16_t beta) noexcept {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (; i < count; ++i) dst[i] = s_gf32_mul(dst[i], src[i], alpha, beta);
}

CHEETAH_NOINLINE_NOVEC uint8_t s_gf8_dot_tail(
    const uint8_t* syn_row, const uint8_t* w, size_t i, size_t len) noexcept {
    uint8_t r = 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (; i < len; ++i) r ^= s_gf8_mul(syn_row[i], w[i]);
    return r;
}

CHEETAH_NOINLINE_NOVEC void s_gf8_scale_tail(
    uint8_t* dst, const uint8_t* src, size_t i, size_t len, uint8_t c, bool xor_acc) noexcept {
    if (xor_acc) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (; i < len; ++i) dst[i] ^= s_gf8_mul(src[i], c);
    } else {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (; i < len; ++i) dst[i] = s_gf8_mul(src[i], c);
    }
}

static CHEETAH_FORCE_INLINE uint32_t ctz32(uint32_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(_tzcnt_u32(x));
#endif
}

static CHEETAH_FORCE_INLINE uint32_t ctz64(uint64_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(_tzcnt_u64(x));
#endif
}

static CHEETAH_FORCE_INLINE uint8_t h_xor_u8_128(__m128i x) noexcept {
    x = _mm_xor_si128(x, _mm_srli_si128(x, 8));
    uint64_t w = static_cast<uint64_t>(_mm_cvtsi128_si64(x));
    w ^= (w >> 32u);
    w ^= (w >> 16u);
    w ^= (w >> 8u);
    return static_cast<uint8_t>(w & 0xFFu);
}

static CHEETAH_FORCE_INLINE uint8_t h_or_u8_128(__m128i x) noexcept {
    x = _mm_or_si128(x, _mm_srli_si128(x, 8));
    uint64_t w = static_cast<uint64_t>(_mm_cvtsi128_si64(x));
    w |= (w >> 32u);
    w |= (w >> 16u);
    w |= (w >> 8u);
    return static_cast<uint8_t>(w & 0xFFu);
}

static CHEETAH_FORCE_INLINE uint8_t h_or_u8_256(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    return h_or_u8_128(_mm_or_si128(lo, hi));
}

static CHEETAH_FORCE_INLINE uint8_t h_xor_u8_256(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    return h_xor_u8_128(_mm_xor_si128(lo, hi));
}

static CHEETAH_FORCE_INLINE uint8_t h_xor_u8_512(__m512i v) noexcept {
    const __m256i lo = _mm512_castsi512_si256(v);
    const __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    return h_xor_u8_256(_mm256_xor_si256(lo, hi));
}

static CHEETAH_FORCE_INLINE uint16_t fold_gf16_epilogue(
    uint8_t r0, uint8_t r1, uint8_t r2, uint8_t alpha) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint8_t>(r0 ^ s_gf8_mul(alpha, r1)) |
        (static_cast<uint16_t>(static_cast<uint8_t>(r0 ^ r2)) << 8u));
}

static CHEETAH_FORCE_INLINE __m512i gf16_deinterleave_mask_512() noexcept {
    const __m128i m128 = _mm_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    return _mm512_broadcast_i32x4(m128);
}

static CHEETAH_FORCE_INLINE __m512i gf16_reinterleave_mask_512() noexcept {
    const __m128i m128 = _mm_setr_epi8(
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
    return _mm512_broadcast_i32x4(m128);
}

static CHEETAH_FORCE_INLINE __m512i u32_transpose_mask_512() noexcept {
    const __m128i m128 = _mm_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    return _mm512_broadcast_i32x4(m128);
}

// ============================================================================
// 1. Field-independent bytewise primitives (512-bit ZMM + vpternlogd)
// ============================================================================

CHEETAH_NOINLINE uint8_t or_reduce_avx512(const uint8_t* __restrict buf, size_t len) noexcept {
    __m512i a0 = _mm512_setzero_si512();
    __m512i a1 = _mm512_setzero_si512();
    size_t i = 0u;
    for (; i + 256u <= len; i += 256u) {
        const __m512i v0 = _mm512_loadu_si512(buf + i);
        const __m512i v1 = _mm512_loadu_si512(buf + i + 64u);
        const __m512i v2 = _mm512_loadu_si512(buf + i + 128u);
        const __m512i v3 = _mm512_loadu_si512(buf + i + 192u);
        a0 = _mm512_ternarylogic_epi32(a0, v0, v2, 0xFE);
        a1 = _mm512_ternarylogic_epi32(a1, v1, v3, 0xFE);
    }
    for (; i + 64u <= len; i += 64u) {
        a0 = _mm512_or_si512(a0, _mm512_loadu_si512(buf + i));
    }
    const __m512i az = _mm512_or_si512(a0, a1);
    __m256i acc256 = _mm256_or_si256(_mm512_castsi512_si256(az), _mm512_extracti64x4_epi64(az, 1));
    for (; i + 32u <= len; i += 32u) {
        acc256 = _mm256_or_si256(acc256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i)));
    }
    uint8_t acc = h_or_u8_256(acc256);
    for (; i < len; ++i) acc = static_cast<uint8_t>(acc | buf[i]);
    return acc;
}

CHEETAH_NOINLINE uint8_t xor_and_or_reduce_avx512(uint8_t* __restrict dst,
                                                  const uint8_t* __restrict src,
                                                  size_t len) noexcept {
    if (src == nullptr) return or_reduce_avx512(dst, len);
    __m512i a0 = _mm512_setzero_si512();
    __m512i a1 = _mm512_setzero_si512();
    size_t i = 0u;
    for (; i + 256u <= len; i += 256u) {
        const __m512i r0 = _mm512_xor_si512(_mm512_loadu_si512(dst + i), _mm512_loadu_si512(src + i));
        const __m512i r1 = _mm512_xor_si512(_mm512_loadu_si512(dst + i + 64u), _mm512_loadu_si512(src + i + 64u));
        const __m512i r2 = _mm512_xor_si512(_mm512_loadu_si512(dst + i + 128u), _mm512_loadu_si512(src + i + 128u));
        const __m512i r3 = _mm512_xor_si512(_mm512_loadu_si512(dst + i + 192u), _mm512_loadu_si512(src + i + 192u));
        _mm512_storeu_si512(dst + i, r0);
        _mm512_storeu_si512(dst + i + 64u, r1);
        _mm512_storeu_si512(dst + i + 128u, r2);
        _mm512_storeu_si512(dst + i + 192u, r3);
        a0 = _mm512_ternarylogic_epi32(a0, r0, r2, 0xFE);
        a1 = _mm512_ternarylogic_epi32(a1, r1, r3, 0xFE);
    }
    for (; i + 64u <= len; i += 64u) {
        const __m512i r0 = _mm512_xor_si512(_mm512_loadu_si512(dst + i), _mm512_loadu_si512(src + i));
        _mm512_storeu_si512(dst + i, r0);
        a0 = _mm512_or_si512(a0, r0);
    }
    const __m512i az = _mm512_or_si512(a0, a1);
    __m256i acc256 = _mm256_or_si256(_mm512_castsi512_si256(az), _mm512_extracti64x4_epi64(az, 1));
    for (; i + 32u <= len; i += 32u) {
        const __m256i r0 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), r0);
        acc256 = _mm256_or_si256(acc256, r0);
    }
    uint8_t acc = h_or_u8_256(acc256);
    for (; i < len; ++i) {
        const uint8_t r = static_cast<uint8_t>(dst[i] ^ src[i]);
        dst[i] = r;
        acc = static_cast<uint8_t>(acc | r);
    }
    return acc;
}

CHEETAH_NOINLINE uint8_t xor_cmp_or_reduce_avx512(const uint8_t* __restrict a,
                                                  const uint8_t* __restrict b,
                                                  size_t len) noexcept {
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    __m512i acc2 = _mm512_setzero_si512();
    __m512i acc3 = _mm512_setzero_si512();
    size_t i = 0u;
    for (; i + 256u <= len; i += 256u) {
        // 0xF6 = A | (B ^ C): fused XOR + OR accumulate in 1 instruction per 64B!
        acc0 = _mm512_ternarylogic_epi32(acc0, _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i), 0xF6);
        acc1 = _mm512_ternarylogic_epi32(acc1, _mm512_loadu_si512(a + i + 64u), _mm512_loadu_si512(b + i + 64u), 0xF6);
        acc2 = _mm512_ternarylogic_epi32(acc2, _mm512_loadu_si512(a + i + 128u), _mm512_loadu_si512(b + i + 128u), 0xF6);
        acc3 = _mm512_ternarylogic_epi32(acc3, _mm512_loadu_si512(a + i + 192u), _mm512_loadu_si512(b + i + 192u), 0xF6);
    }
    for (; i + 64u <= len; i += 64u) {
        acc0 = _mm512_ternarylogic_epi32(acc0, _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i), 0xF6);
    }
    const __m512i az = _mm512_or_si512(_mm512_ternarylogic_epi32(acc0, acc1, acc2, 0xFE), acc3);
    __m256i acc256 = _mm256_or_si256(_mm512_castsi512_si256(az), _mm512_extracti64x4_epi64(az, 1));
    for (; i + 32u <= len; i += 32u) {
        acc256 = _mm256_ternarylogic_epi32(
            acc256,
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)),
            0xF6);
    }
    uint8_t acc = h_or_u8_256(acc256);
    for (; i < len; ++i) acc = static_cast<uint8_t>(acc | static_cast<uint8_t>(a[i] ^ b[i]));
    return acc;
}

CHEETAH_NOINLINE void mem_xor_avx512(uint8_t* __restrict dst,
                                     const uint8_t* __restrict src,
                                     size_t len) noexcept {
    size_t i = 0u;
    for (; i + 256u <= len; i += 256u) {
        const __m512i d0 = _mm512_loadu_si512(dst + i);
        const __m512i d1 = _mm512_loadu_si512(dst + i + 64u);
        const __m512i d2 = _mm512_loadu_si512(dst + i + 128u);
        const __m512i d3 = _mm512_loadu_si512(dst + i + 192u);
        const __m512i s0 = _mm512_loadu_si512(src + i);
        const __m512i s1 = _mm512_loadu_si512(src + i + 64u);
        const __m512i s2 = _mm512_loadu_si512(src + i + 128u);
        const __m512i s3 = _mm512_loadu_si512(src + i + 192u);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(d0, s0));
        _mm512_storeu_si512(dst + i + 64u, _mm512_xor_si512(d1, s1));
        _mm512_storeu_si512(dst + i + 128u, _mm512_xor_si512(d2, s2));
        _mm512_storeu_si512(dst + i + 192u, _mm512_xor_si512(d3, s3));
    }
    for (; i + 64u <= len; i += 64u) {
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(_mm512_loadu_si512(dst + i), _mm512_loadu_si512(src + i)));
    }
    for (; i + 32u <= len; i += 32u) {
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(dst + i),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)),
                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))));
    }
    for (; i < len; ++i) dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
}

CHEETAH_NOINLINE void mem_xor_acc2_avx512(uint8_t* __restrict dst,
                                          const uint8_t* __restrict a,
                                          const uint8_t* __restrict b,
                                          size_t len) noexcept {
    size_t i = 0u;
    for (; i + 256u <= len; i += 256u) {
        _mm512_storeu_si512(dst + i, _mm512_ternarylogic_epi64(
            _mm512_loadu_si512(dst + i), _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i), 0x96));
        _mm512_storeu_si512(dst + i + 64u, _mm512_ternarylogic_epi64(
            _mm512_loadu_si512(dst + i + 64u), _mm512_loadu_si512(a + i + 64u), _mm512_loadu_si512(b + i + 64u), 0x96));
        _mm512_storeu_si512(dst + i + 128u, _mm512_ternarylogic_epi64(
            _mm512_loadu_si512(dst + i + 128u), _mm512_loadu_si512(a + i + 128u), _mm512_loadu_si512(b + i + 128u), 0x96));
        _mm512_storeu_si512(dst + i + 192u, _mm512_ternarylogic_epi64(
            _mm512_loadu_si512(dst + i + 192u), _mm512_loadu_si512(a + i + 192u), _mm512_loadu_si512(b + i + 192u), 0x96));
    }
    for (; i + 64u <= len; i += 64u) {
        _mm512_storeu_si512(dst + i, _mm512_ternarylogic_epi64(
            _mm512_loadu_si512(dst + i), _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i), 0x96));
    }
    for (; i + 32u <= len; i += 32u) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
            _mm256_ternarylogic_epi64(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)), 0x96));
    }
    for (; i < len; ++i) dst[i] = static_cast<uint8_t>(dst[i] ^ a[i] ^ b[i]);
}

CHEETAH_NOINLINE void mem_xor3_avx512(uint8_t* __restrict dst,
                                      const uint8_t* __restrict a,
                                      const uint8_t* __restrict b,
                                      size_t len) noexcept {
    size_t i = 0u;
    for (; i + 256u <= len; i += 256u) {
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
    for (; i + 64u <= len; i += 64u) {
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)));
    }
    for (; i + 32u <= len; i += 32u) {
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(dst + i),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i))));
    }
    for (; i < len; ++i) dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
}

// ============================================================================
// 2. Deterministic first-nonzero / first-diff lane scanners (64B/128B/256B ZMM)
// ============================================================================

CHEETAH_NOINLINE size_t first_nonzero_lane_gf8_avx512(const uint8_t* buf, size_t len) noexcept {
    size_t i = 0u;
    for (; i + 128u <= len; i += 128u) {
        const __m512i v0 = _mm512_loadu_si512(buf + i);
        const __m512i v1 = _mm512_loadu_si512(buf + i + 64u);
        const uint64_t m0 = static_cast<uint64_t>(_mm512_test_epi8_mask(v0, v0));
        const uint64_t m1 = static_cast<uint64_t>(_mm512_test_epi8_mask(v1, v1));
        if ((m0 | m1) != 0u) {
            if (m0 != 0u) return i + static_cast<size_t>(ctz64(m0));
            return i + 64u + static_cast<size_t>(ctz64(m1));
        }
    }
    for (; i + 64u <= len; i += 64u) {
        const __m512i v = _mm512_loadu_si512(buf + i);
        const uint64_t m = static_cast<uint64_t>(_mm512_test_epi8_mask(v, v));
        if (m != 0u) return i + static_cast<size_t>(ctz64(m));
    }
    for (; i + 32u <= len; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
        const uint32_t m = static_cast<uint32_t>(_mm256_test_epi8_mask(v, v));
        if (m != 0u) return i + static_cast<size_t>(ctz32(m));
    }
    for (; i < len; ++i) {
        if (buf[i] != 0u) return i;
    }
    return ~size_t{0u};
}

CHEETAH_NOINLINE size_t first_diff_lane_gf8_avx512(
    const uint8_t* a, const uint8_t* b, size_t len) noexcept {
    size_t i = 0u;
    for (; i + 128u <= len; i += 128u) {
        const uint64_t m0 = static_cast<uint64_t>(_mm512_cmpneq_epi8_mask(
            _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)));
        const uint64_t m1 = static_cast<uint64_t>(_mm512_cmpneq_epi8_mask(
            _mm512_loadu_si512(a + i + 64u), _mm512_loadu_si512(b + i + 64u)));
        if ((m0 | m1) != 0u) {
            if (m0 != 0u) return i + static_cast<size_t>(ctz64(m0));
            return i + 64u + static_cast<size_t>(ctz64(m1));
        }
    }
    for (; i + 64u <= len; i += 64u) {
        const uint64_t m = static_cast<uint64_t>(_mm512_cmpneq_epi8_mask(
            _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)));
        if (m != 0u) return i + static_cast<size_t>(ctz64(m));
    }
    for (; i + 32u <= len; i += 32u) {
        const uint32_t m = static_cast<uint32_t>(_mm256_cmpneq_epi8_mask(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i))));
        if (m != 0u) return i + static_cast<size_t>(ctz32(m));
    }
    for (; i < len; ++i) {
        if (a[i] != b[i]) return i;
    }
    return ~size_t{0u};
}

CHEETAH_NOINLINE size_t first_nonzero_lane_gf16_avx512(
    const uint8_t* buf, size_t len, bool planar_altmap) noexcept {
    if (planar_altmap) {
        size_t i = 0u;
        for (; i + 128u <= len; i += 128u) {
            const __m512i z0 = _mm512_loadu_si512(buf + i);
            const __m512i z1 = _mm512_loadu_si512(buf + i + 64u);
            const __m512i lo = _mm512_shuffle_i64x2(z0, z1, 0x44);
            const __m512i hi = _mm512_shuffle_i64x2(z0, z1, 0xEE);
            const __m512i comb = _mm512_or_si512(lo, hi);
            const uint64_t m = static_cast<uint64_t>(_mm512_test_epi8_mask(comb, comb));
            if (m != 0u) return (i >> 1u) + static_cast<size_t>(ctz64(m));
        }
        if (i + 64u <= len) {
            const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
            const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 32u));
            const __m256i comb = _mm256_or_si256(lo, hi);
            const uint32_t m = static_cast<uint32_t>(_mm256_test_epi8_mask(comb, comb));
            if (m != 0u) return (i >> 1u) + static_cast<size_t>(ctz32(m));
        }
        return ~size_t{0u};
    }
    size_t i = 0u;
    for (; i + 128u <= len; i += 128u) {
        const __m512i v0 = _mm512_loadu_si512(buf + i);
        const __m512i v1 = _mm512_loadu_si512(buf + i + 64u);
        const uint64_t m0 = static_cast<uint64_t>(_mm512_test_epi8_mask(v0, v0));
        const uint64_t m1 = static_cast<uint64_t>(_mm512_test_epi8_mask(v1, v1));
        if ((m0 | m1) != 0u) {
            if (m0 != 0u) return (i + static_cast<size_t>(ctz64(m0))) >> 1u;
            return (i + 64u + static_cast<size_t>(ctz64(m1))) >> 1u;
        }
    }
    for (; i + 64u <= len; i += 64u) {
        const __m512i v = _mm512_loadu_si512(buf + i);
        const uint64_t m = static_cast<uint64_t>(_mm512_test_epi8_mask(v, v));
        if (m != 0u) return (i + static_cast<size_t>(ctz64(m))) >> 1u;
    }
    for (; i + 32u <= len; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
        const uint32_t m = static_cast<uint32_t>(_mm256_test_epi8_mask(v, v));
        if (m != 0u) return (i + static_cast<size_t>(ctz32(m))) >> 1u;
    }
    for (; i + 2u <= len; i += 2u) {
        if ((buf[i] | buf[i + 1u]) != 0u) return i >> 1u;
    }
    return ~size_t{0u};
}

CHEETAH_NOINLINE size_t first_diff_lane_gf16_avx512(
    const uint8_t* a, const uint8_t* b, size_t len, bool planar_altmap) noexcept {
    if (planar_altmap) {
        size_t i = 0u;
        for (; i + 128u <= len; i += 128u) {
            const __m512i d0 = _mm512_xor_si512(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i));
            const __m512i d1 = _mm512_xor_si512(_mm512_loadu_si512(a + i + 64u), _mm512_loadu_si512(b + i + 64u));
            const __m512i lo = _mm512_shuffle_i64x2(d0, d1, 0x44);
            const __m512i hi = _mm512_shuffle_i64x2(d0, d1, 0xEE);
            const __m512i comb = _mm512_or_si512(lo, hi);
            const uint64_t m = static_cast<uint64_t>(_mm512_test_epi8_mask(comb, comb));
            if (m != 0u) return (i >> 1u) + static_cast<size_t>(ctz64(m));
        }
        if (i + 64u <= len) {
            const __m256i d0 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
            const __m256i comb = _mm256_ternarylogic_epi32(
                d0,
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32u)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32u)),
                0xF6);
            const uint32_t m = static_cast<uint32_t>(_mm256_test_epi8_mask(comb, comb));
            if (m != 0u) return (i >> 1u) + static_cast<size_t>(ctz32(m));
        }
        return ~size_t{0u};
    }
    size_t i = 0u;
    for (; i + 128u <= len; i += 128u) {
        const uint64_t m0 = static_cast<uint64_t>(_mm512_cmpneq_epi8_mask(
            _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)));
        const uint64_t m1 = static_cast<uint64_t>(_mm512_cmpneq_epi8_mask(
            _mm512_loadu_si512(a + i + 64u), _mm512_loadu_si512(b + i + 64u)));
        if ((m0 | m1) != 0u) {
            if (m0 != 0u) return (i + static_cast<size_t>(ctz64(m0))) >> 1u;
            return (i + 64u + static_cast<size_t>(ctz64(m1))) >> 1u;
        }
    }
    for (; i + 64u <= len; i += 64u) {
        const uint64_t m = static_cast<uint64_t>(_mm512_cmpneq_epi8_mask(
            _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)));
        if (m != 0u) return (i + static_cast<size_t>(ctz64(m))) >> 1u;
    }
    for (; i + 32u <= len; i += 32u) {
        const uint32_t m = static_cast<uint32_t>(_mm256_cmpneq_epi8_mask(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i))));
        if (m != 0u) return (i + static_cast<size_t>(ctz32(m))) >> 1u;
    }
    for (; i + 2u <= len; i += 2u) {
        if (((a[i] ^ b[i]) | (a[i + 1u] ^ b[i + 1u])) != 0u) return i >> 1u;
    }
    return ~size_t{0u};
}

CHEETAH_NOINLINE size_t first_nonzero_lane_gf32_avx512(const uint8_t* buf, size_t len) noexcept {
    size_t i = 0u;
    for (; i + 256u <= len; i += 256u) {
        const __m512i p0 = _mm512_or_si512(_mm512_loadu_si512(buf + i), _mm512_loadu_si512(buf + i + 64u));
        const __m512i p1 = _mm512_or_si512(_mm512_loadu_si512(buf + i + 128u), _mm512_loadu_si512(buf + i + 192u));
        const __m512i ev = _mm512_shuffle_i64x2(p0, p1, 0x44);
        const __m512i od = _mm512_shuffle_i64x2(p0, p1, 0xEE);
        const __m512i comb = _mm512_or_si512(ev, od);
        const uint64_t m = static_cast<uint64_t>(_mm512_test_epi8_mask(comb, comb));
        if (m != 0u) return (i >> 2u) + static_cast<size_t>(ctz64(m));
    }
    if (i + 128u <= len) {
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 32u));
        const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 64u));
        const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 96u));
        const __m256i comb = _mm256_or_si256(_mm256_ternarylogic_epi32(b0, b1, b2, 0xFE), b3);
        const uint32_t m = static_cast<uint32_t>(_mm256_test_epi8_mask(comb, comb));
        if (m != 0u) return (i >> 2u) + static_cast<size_t>(ctz32(m));
        i += 128u;
    }
    if (i + 64u <= len) {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i + 16u));
        const __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i + 32u));
        const __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i + 48u));
        const __m128i comb = _mm_or_si128(_mm_ternarylogic_epi32(b0, b1, b2, 0xFE), b3);
        const uint32_t m = static_cast<uint32_t>(_mm_test_epi8_mask(comb, comb));
        if (m != 0u) return (i >> 2u) + static_cast<size_t>(ctz32(m));
    }
    return ~size_t{0u};
}

CHEETAH_NOINLINE size_t first_diff_lane_gf32_avx512(
    const uint8_t* a, const uint8_t* b, size_t len) noexcept {
    size_t i = 0u;
    for (; i + 256u <= len; i += 256u) {
        const __m512i d0_01 = _mm512_xor_si512(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i));
        const __m512i p0 = _mm512_ternarylogic_epi32(
            d0_01, _mm512_loadu_si512(a + i + 64u), _mm512_loadu_si512(b + i + 64u), 0xF6);
        const __m512i d1_01 = _mm512_xor_si512(_mm512_loadu_si512(a + i + 128u), _mm512_loadu_si512(b + i + 128u));
        const __m512i p1 = _mm512_ternarylogic_epi32(
            d1_01, _mm512_loadu_si512(a + i + 192u), _mm512_loadu_si512(b + i + 192u), 0xF6);
        const __m512i ev = _mm512_shuffle_i64x2(p0, p1, 0x44);
        const __m512i od = _mm512_shuffle_i64x2(p0, p1, 0xEE);
        const __m512i comb = _mm512_or_si512(ev, od);
        const uint64_t m = static_cast<uint64_t>(_mm512_test_epi8_mask(comb, comb));
        if (m != 0u) return (i >> 2u) + static_cast<size_t>(ctz64(m));
    }
    if (i + 128u <= len) {
        const __m256i d0 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
        const __m256i c01 = _mm256_ternarylogic_epi32(
            d0,
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32u)),
            0xF6);
        const __m256i c012 = _mm256_ternarylogic_epi32(
            c01,
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 64u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 64u)),
            0xF6);
        const __m256i comb = _mm256_ternarylogic_epi32(
            c012,
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 96u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 96u)),
            0xF6);
        const uint32_t m = static_cast<uint32_t>(_mm256_test_epi8_mask(comb, comb));
        if (m != 0u) return (i >> 2u) + static_cast<size_t>(ctz32(m));
        i += 128u;
    }
    if (i + 64u <= len) {
        const __m128i d0 = _mm_xor_si128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        const __m128i c01 = _mm_ternarylogic_epi32(
            d0,
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 16u)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 16u)),
            0xF6);
        const __m128i c012 = _mm_ternarylogic_epi32(
            c01,
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 32u)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 32u)),
            0xF6);
        const __m128i comb = _mm_ternarylogic_epi32(
            c012,
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 48u)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 48u)),
            0xF6);
        const uint32_t m = static_cast<uint32_t>(_mm_test_epi8_mask(comb, comb));
        if (m != 0u) return (i >> 2u) + static_cast<size_t>(ctz32(m));
    }
    return ~size_t{0u};
}

// ============================================================================
// 3. Native-packet multi-column syndrome projection dot products (512-bit ZMM)
// ============================================================================

CHEETAH_NOINLINE void project_dot_gf8_avx512(const uint8_t* __restrict syn_row,
                                             const uint8_t* const* __restrict weight_cols,
                                             uint32_t num_cols,
                                             size_t len,
                                             uint8_t* __restrict acc_out) noexcept {
    if (num_cols == 4u) {
        const uint8_t* __restrict w0 = weight_cols[0];
        const uint8_t* __restrict w1 = weight_cols[1];
        const uint8_t* __restrict w2 = weight_cols[2];
        const uint8_t* __restrict w3 = weight_cols[3];
        __m512i a0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512();
        __m512i a3 = _mm512_setzero_si512();
        size_t i = 0u;
        for (; i + 128u <= len; i += 128u) {
            const __m512i sv0 = iso512(_mm512_loadu_si512(syn_row + i));
            const __m512i sv1 = iso512(_mm512_loadu_si512(syn_row + i + 64u));
            a0 = _mm512_ternarylogic_epi32(
                a0,
                _mm512_gf2p8mul_epi8(sv0, iso512(_mm512_loadu_si512(w0 + i))),
                _mm512_gf2p8mul_epi8(sv1, iso512(_mm512_loadu_si512(w0 + i + 64u))),
                0x96);
            a1 = _mm512_ternarylogic_epi32(
                a1,
                _mm512_gf2p8mul_epi8(sv0, iso512(_mm512_loadu_si512(w1 + i))),
                _mm512_gf2p8mul_epi8(sv1, iso512(_mm512_loadu_si512(w1 + i + 64u))),
                0x96);
            a2 = _mm512_ternarylogic_epi32(
                a2,
                _mm512_gf2p8mul_epi8(sv0, iso512(_mm512_loadu_si512(w2 + i))),
                _mm512_gf2p8mul_epi8(sv1, iso512(_mm512_loadu_si512(w2 + i + 64u))),
                0x96);
            a3 = _mm512_ternarylogic_epi32(
                a3,
                _mm512_gf2p8mul_epi8(sv0, iso512(_mm512_loadu_si512(w3 + i))),
                _mm512_gf2p8mul_epi8(sv1, iso512(_mm512_loadu_si512(w3 + i + 64u))),
                0x96);
        }
        for (; i + 64u <= len; i += 64u) {
            const __m512i sv = iso512(_mm512_loadu_si512(syn_row + i));
            a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(sv, iso512(_mm512_loadu_si512(w0 + i))));
            a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(sv, iso512(_mm512_loadu_si512(w1 + i))));
            a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(sv, iso512(_mm512_loadu_si512(w2 + i))));
            a3 = _mm512_xor_si512(a3, _mm512_gf2p8mul_epi8(sv, iso512(_mm512_loadu_si512(w3 + i))));
        }
        uint8_t r0 = h_xor_u8_512(a0);
        uint8_t r1 = h_xor_u8_512(a1);
        uint8_t r2 = h_xor_u8_512(a2);
        uint8_t r3 = h_xor_u8_512(a3);
        if (i + 32u <= len) {
            const __m256i sv = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i)));
            r0 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(sv, iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i)))));
            r1 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(sv, iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i)))));
            r2 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(sv, iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + i)))));
            r3 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(sv, iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + i)))));
            i += 32u;
        }
        r0 = t_iso(r0);
        r1 = t_iso(r1);
        r2 = t_iso(r2);
        r3 = t_iso(r3);
        if (i < len) {
            r0 ^= s_gf8_dot_tail(syn_row, w0, i, len);
            r1 ^= s_gf8_dot_tail(syn_row, w1, i, len);
            r2 ^= s_gf8_dot_tail(syn_row, w2, i, len);
            r3 ^= s_gf8_dot_tail(syn_row, w3, i, len);
        }
        acc_out[0] ^= r0;
        acc_out[1] ^= r1;
        acc_out[2] ^= r2;
        acc_out[3] ^= r3;
        return;
    }

    for (uint32_t c = 0u; c < num_cols; ++c) {
        const uint8_t* __restrict wc = weight_cols[c];
        __m512i ac = _mm512_setzero_si512();
        size_t i = 0u;
        for (; i + 128u <= len; i += 128u) {
            const __m512i p0 = _mm512_gf2p8mul_epi8(iso512(_mm512_loadu_si512(syn_row + i)), iso512(_mm512_loadu_si512(wc + i)));
            const __m512i p1 = _mm512_gf2p8mul_epi8(iso512(_mm512_loadu_si512(syn_row + i + 64u)), iso512(_mm512_loadu_si512(wc + i + 64u)));
            ac = _mm512_ternarylogic_epi32(ac, p0, p1, 0x96);
        }
        for (; i + 64u <= len; i += 64u) {
            ac = _mm512_xor_si512(ac, _mm512_gf2p8mul_epi8(iso512(_mm512_loadu_si512(syn_row + i)), iso512(_mm512_loadu_si512(wc + i))));
        }
        uint8_t rc = h_xor_u8_512(ac);
        if (i + 32u <= len) {
            rc ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(
                iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i))),
                iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i)))));
            i += 32u;
        }
        rc = t_iso(rc);
        if (i < len) rc ^= s_gf8_dot_tail(syn_row, wc, i, len);
        acc_out[c] ^= rc;
    }
}

CHEETAH_NOINLINE void project_dot_gf16_avx512(const uint8_t* __restrict syn_row,
                                              const uint8_t* const* __restrict weight_cols,
                                              uint32_t num_cols,
                                              size_t len,
                                              uint8_t alpha,
                                              bool planar_altmap,
                                              uint16_t* __restrict acc_out) noexcept {
    if (planar_altmap) {
        if (num_cols == 2u) {
            const uint8_t* __restrict w0 = weight_cols[0];
            const uint8_t* __restrict w1 = weight_cols[1];
            __m512i c0_p0 = _mm512_setzero_si512();
            __m512i c0_p1 = _mm512_setzero_si512();
            __m512i c0_p2 = _mm512_setzero_si512();
            __m512i c1_p0 = _mm512_setzero_si512();
            __m512i c1_p1 = _mm512_setzero_si512();
            __m512i c1_p2 = _mm512_setzero_si512();
            size_t i = 0u;
            for (; i + 128u <= len; i += 128u) {
                const __m512i sz0 = _mm512_loadu_si512(syn_row + i);
                const __m512i sz1 = _mm512_loadu_si512(syn_row + i + 64u);
                const __m512i a0 = iso512(_mm512_shuffle_i64x2(sz0, sz1, 0x44));
                const __m512i a1 = iso512(_mm512_shuffle_i64x2(sz0, sz1, 0xEE));
                const __m512i as = _mm512_xor_si512(a0, a1);
                {
                    const __m512i wz0 = _mm512_loadu_si512(w0 + i);
                    const __m512i wz1 = _mm512_loadu_si512(w0 + i + 64u);
                    const __m512i b0 = iso512(_mm512_shuffle_i64x2(wz0, wz1, 0x44));
                    const __m512i b1 = iso512(_mm512_shuffle_i64x2(wz0, wz1, 0xEE));
                    c0_p0 = _mm512_xor_si512(c0_p0, _mm512_gf2p8mul_epi8(a0, b0));
                    c0_p1 = _mm512_xor_si512(c0_p1, _mm512_gf2p8mul_epi8(a1, b1));
                    c0_p2 = _mm512_xor_si512(c0_p2, _mm512_gf2p8mul_epi8(as, _mm512_xor_si512(b0, b1)));
                }
                {
                    const __m512i wz0 = _mm512_loadu_si512(w1 + i);
                    const __m512i wz1 = _mm512_loadu_si512(w1 + i + 64u);
                    const __m512i b0 = iso512(_mm512_shuffle_i64x2(wz0, wz1, 0x44));
                    const __m512i b1 = iso512(_mm512_shuffle_i64x2(wz0, wz1, 0xEE));
                    c1_p0 = _mm512_xor_si512(c1_p0, _mm512_gf2p8mul_epi8(a0, b0));
                    c1_p1 = _mm512_xor_si512(c1_p1, _mm512_gf2p8mul_epi8(a1, b1));
                    c1_p2 = _mm512_xor_si512(c1_p2, _mm512_gf2p8mul_epi8(as, _mm512_xor_si512(b0, b1)));
                }
            }
            uint8_t q0_0 = h_xor_u8_512(c0_p0), q0_1 = h_xor_u8_512(c0_p1), q0_2 = h_xor_u8_512(c0_p2);
            uint8_t q1_0 = h_xor_u8_512(c1_p0), q1_1 = h_xor_u8_512(c1_p1), q1_2 = h_xor_u8_512(c1_p2);
            if (i + 64u <= len) {
                const __m256i a0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i)));
                const __m256i a1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 32u)));
                const __m256i as = _mm256_xor_si256(a0, a1);
                {
                    const __m256i b0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i)));
                    const __m256i b1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i + 32u)));
                    q0_0 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a0, b0));
                    q0_1 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a1, b1));
                    q0_2 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(as, _mm256_xor_si256(b0, b1)));
                }
                {
                    const __m256i b0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i)));
                    const __m256i b1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i + 32u)));
                    q1_0 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a0, b0));
                    q1_1 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a1, b1));
                    q1_2 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(as, _mm256_xor_si256(b0, b1)));
                }
            }
            acc_out[0] ^= fold_gf16_epilogue(t_iso(q0_0), t_iso(q0_1), t_iso(q0_2), alpha);
            acc_out[1] ^= fold_gf16_epilogue(t_iso(q1_0), t_iso(q1_1), t_iso(q1_2), alpha);
            return;
        }
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            __m512i p0 = _mm512_setzero_si512();
            __m512i p1 = _mm512_setzero_si512();
            __m512i p2 = _mm512_setzero_si512();
            size_t i = 0u;
            for (; i + 128u <= len; i += 128u) {
                const __m512i sz0 = _mm512_loadu_si512(syn_row + i);
                const __m512i sz1 = _mm512_loadu_si512(syn_row + i + 64u);
                const __m512i a0 = iso512(_mm512_shuffle_i64x2(sz0, sz1, 0x44));
                const __m512i a1 = iso512(_mm512_shuffle_i64x2(sz0, sz1, 0xEE));
                const __m512i wz0 = _mm512_loadu_si512(wc + i);
                const __m512i wz1 = _mm512_loadu_si512(wc + i + 64u);
                const __m512i b0 = iso512(_mm512_shuffle_i64x2(wz0, wz1, 0x44));
                const __m512i b1 = iso512(_mm512_shuffle_i64x2(wz0, wz1, 0xEE));
                p0 = _mm512_xor_si512(p0, _mm512_gf2p8mul_epi8(a0, b0));
                p1 = _mm512_xor_si512(p1, _mm512_gf2p8mul_epi8(a1, b1));
                p2 = _mm512_xor_si512(p2, _mm512_gf2p8mul_epi8(
                    _mm512_xor_si512(a0, a1), _mm512_xor_si512(b0, b1)));
            }
            uint8_t r0 = h_xor_u8_512(p0), r1 = h_xor_u8_512(p1), r2 = h_xor_u8_512(p2);
            if (i + 64u <= len) {
                const __m256i a0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i)));
                const __m256i a1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 32u)));
                const __m256i b0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i)));
                const __m256i b1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + 32u)));
                r0 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a0, b0));
                r1 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a1, b1));
                r2 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(
                    _mm256_xor_si256(a0, a1), _mm256_xor_si256(b0, b1)));
            }
            acc_out[c] ^= fold_gf16_epilogue(t_iso(r0), t_iso(r1), t_iso(r2), alpha);
        }
        return;
    }

    // Interleaved GF(2^16): in-lane 512-bit deinterleave via vpshufb + vpunpcklqdq/hqdq.
    const __m512i shuf512 = gf16_deinterleave_mask_512();
    const __m256i shuf256 = _mm512_castsi512_si256(shuf512);
    if (num_cols == 2u) {
        const uint8_t* __restrict w0 = weight_cols[0];
        const uint8_t* __restrict w1 = weight_cols[1];
        __m512i c0_p0 = _mm512_setzero_si512();
        __m512i c0_p1 = _mm512_setzero_si512();
        __m512i c0_p2 = _mm512_setzero_si512();
        __m512i c1_p0 = _mm512_setzero_si512();
        __m512i c1_p1 = _mm512_setzero_si512();
        __m512i c1_p2 = _mm512_setzero_si512();
        size_t i = 0u;
        for (; i + 128u <= len; i += 128u) {
            const __m512i ta0 = _mm512_shuffle_epi8(_mm512_loadu_si512(syn_row + i), shuf512);
            const __m512i ta1 = _mm512_shuffle_epi8(_mm512_loadu_si512(syn_row + i + 64u), shuf512);
            const __m512i a0 = iso512(_mm512_unpacklo_epi64(ta0, ta1));
            const __m512i a1 = iso512(_mm512_unpackhi_epi64(ta0, ta1));
            const __m512i as = _mm512_xor_si512(a0, a1);
            {
                const __m512i tb0 = _mm512_shuffle_epi8(_mm512_loadu_si512(w0 + i), shuf512);
                const __m512i tb1 = _mm512_shuffle_epi8(_mm512_loadu_si512(w0 + i + 64u), shuf512);
                const __m512i b0 = iso512(_mm512_unpacklo_epi64(tb0, tb1));
                const __m512i b1 = iso512(_mm512_unpackhi_epi64(tb0, tb1));
                c0_p0 = _mm512_xor_si512(c0_p0, _mm512_gf2p8mul_epi8(a0, b0));
                c0_p1 = _mm512_xor_si512(c0_p1, _mm512_gf2p8mul_epi8(a1, b1));
                c0_p2 = _mm512_xor_si512(c0_p2, _mm512_gf2p8mul_epi8(as, _mm512_xor_si512(b0, b1)));
            }
            {
                const __m512i tb0 = _mm512_shuffle_epi8(_mm512_loadu_si512(w1 + i), shuf512);
                const __m512i tb1 = _mm512_shuffle_epi8(_mm512_loadu_si512(w1 + i + 64u), shuf512);
                const __m512i b0 = iso512(_mm512_unpacklo_epi64(tb0, tb1));
                const __m512i b1 = iso512(_mm512_unpackhi_epi64(tb0, tb1));
                c1_p0 = _mm512_xor_si512(c1_p0, _mm512_gf2p8mul_epi8(a0, b0));
                c1_p1 = _mm512_xor_si512(c1_p1, _mm512_gf2p8mul_epi8(a1, b1));
                c1_p2 = _mm512_xor_si512(c1_p2, _mm512_gf2p8mul_epi8(as, _mm512_xor_si512(b0, b1)));
            }
        }
        uint8_t q0_0 = h_xor_u8_512(c0_p0), q0_1 = h_xor_u8_512(c0_p1), q0_2 = h_xor_u8_512(c0_p2);
        uint8_t q1_0 = h_xor_u8_512(c1_p0), q1_1 = h_xor_u8_512(c1_p1), q1_2 = h_xor_u8_512(c1_p2);
        if (i + 64u <= len) {
            const __m256i ta0 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i)), shuf256);
            const __m256i ta1 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 32u)), shuf256);
            const __m256i a0 = iso256(_mm256_unpacklo_epi64(ta0, ta1));
            const __m256i a1 = iso256(_mm256_unpackhi_epi64(ta0, ta1));
            const __m256i as = _mm256_xor_si256(a0, a1);
            {
                const __m256i tb0 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i)), shuf256);
                const __m256i tb1 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i + 32u)), shuf256);
                const __m256i b0 = iso256(_mm256_unpacklo_epi64(tb0, tb1));
                const __m256i b1 = iso256(_mm256_unpackhi_epi64(tb0, tb1));
                q0_0 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a0, b0));
                q0_1 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a1, b1));
                q0_2 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(as, _mm256_xor_si256(b0, b1)));
            }
            {
                const __m256i tb0 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i)), shuf256);
                const __m256i tb1 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i + 32u)), shuf256);
                const __m256i b0 = iso256(_mm256_unpacklo_epi64(tb0, tb1));
                const __m256i b1 = iso256(_mm256_unpackhi_epi64(tb0, tb1));
                q1_0 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a0, b0));
                q1_1 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a1, b1));
                q1_2 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(as, _mm256_xor_si256(b0, b1)));
            }
        }
        acc_out[0] ^= fold_gf16_epilogue(t_iso(q0_0), t_iso(q0_1), t_iso(q0_2), alpha);
        acc_out[1] ^= fold_gf16_epilogue(t_iso(q1_0), t_iso(q1_1), t_iso(q1_2), alpha);
        return;
    }
    for (uint32_t c = 0u; c < num_cols; ++c) {
        const uint8_t* __restrict wc = weight_cols[c];
        __m512i p0 = _mm512_setzero_si512();
        __m512i p1 = _mm512_setzero_si512();
        __m512i p2 = _mm512_setzero_si512();
        size_t i = 0u;
        for (; i + 128u <= len; i += 128u) {
            const __m512i ta0 = _mm512_shuffle_epi8(_mm512_loadu_si512(syn_row + i), shuf512);
            const __m512i ta1 = _mm512_shuffle_epi8(_mm512_loadu_si512(syn_row + i + 64u), shuf512);
            const __m512i a0 = iso512(_mm512_unpacklo_epi64(ta0, ta1));
            const __m512i a1 = iso512(_mm512_unpackhi_epi64(ta0, ta1));
            const __m512i tb0 = _mm512_shuffle_epi8(_mm512_loadu_si512(wc + i), shuf512);
            const __m512i tb1 = _mm512_shuffle_epi8(_mm512_loadu_si512(wc + i + 64u), shuf512);
            const __m512i b0 = iso512(_mm512_unpacklo_epi64(tb0, tb1));
            const __m512i b1 = iso512(_mm512_unpackhi_epi64(tb0, tb1));
            p0 = _mm512_xor_si512(p0, _mm512_gf2p8mul_epi8(a0, b0));
            p1 = _mm512_xor_si512(p1, _mm512_gf2p8mul_epi8(a1, b1));
            p2 = _mm512_xor_si512(p2, _mm512_gf2p8mul_epi8(
                _mm512_xor_si512(a0, a1), _mm512_xor_si512(b0, b1)));
        }
        uint8_t r0 = h_xor_u8_512(p0), r1 = h_xor_u8_512(p1), r2 = h_xor_u8_512(p2);
        if (i + 64u <= len) {
            const __m256i ta0 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i)), shuf256);
            const __m256i ta1 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 32u)), shuf256);
            const __m256i a0 = iso256(_mm256_unpacklo_epi64(ta0, ta1));
            const __m256i a1 = iso256(_mm256_unpackhi_epi64(ta0, ta1));
            const __m256i tb0 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i)), shuf256);
            const __m256i tb1 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + 32u)), shuf256);
            const __m256i b0 = iso256(_mm256_unpacklo_epi64(tb0, tb1));
            const __m256i b1 = iso256(_mm256_unpackhi_epi64(tb0, tb1));
            r0 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a0, b0));
            r1 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a1, b1));
            r2 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(
                _mm256_xor_si256(a0, a1), _mm256_xor_si256(b0, b1)));
        }
        acc_out[c] ^= fold_gf16_epilogue(t_iso(r0), t_iso(r1), t_iso(r2), alpha);
    }
}

CHEETAH_NOINLINE uint32_t gf32_dot_tail64_avx512(
    const uint8_t* __restrict sp,
    const uint8_t* __restrict wp,
    uint8_t alpha,
    uint16_t beta) noexcept {
    const __m128i a0 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp)));
    const __m128i a1 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16u)));
    const __m128i a2 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32u)));
    const __m128i a3 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48u)));
    const __m128i b0 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp)));
    const __m128i b1 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 16u)));
    const __m128i b2 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 32u)));
    const __m128i b3 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 48u)));

    const uint16_t q_lo = fold_gf16_epilogue(
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(a0, b0))),
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(a1, b1))),
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(_mm_xor_si128(a0, a1), _mm_xor_si128(b0, b1)))),
        alpha);
    const uint16_t q_hi = fold_gf16_epilogue(
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(a2, b2))),
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(a3, b3))),
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(_mm_xor_si128(a2, a3), _mm_xor_si128(b2, b3)))),
        alpha);
    const __m128i s0 = _mm_xor_si128(a0, a2);
    const __m128i s1 = _mm_xor_si128(a1, a3);
    const __m128i t0 = _mm_xor_si128(b0, b2);
    const __m128i t1 = _mm_xor_si128(b1, b3);
    const uint16_t q_sm = fold_gf16_epilogue(
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(s0, t0))),
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(s1, t1))),
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(_mm_xor_si128(s0, s1), _mm_xor_si128(t0, t1)))),
        alpha);
    return static_cast<uint32_t>(
               static_cast<uint16_t>(q_lo ^ s_gf16_mul(beta, q_hi, alpha))) |
           (static_cast<uint32_t>(static_cast<uint16_t>(q_lo ^ q_sm)) << 16u);
}

// 256B/iter (2 packets = 64 GF(2^32) symbols) 512-bit ZMM 9-accumulator dot product +
// 128B 32-reg EVEX YMM tail (peak 23/32 ZMMs, 0 reloads, 0 spills!).
CHEETAH_NOINLINE uint32_t project_dot_gf32_col_avx512(const uint8_t* __restrict syn_row,
                                                      const uint8_t* __restrict wc,
                                                      size_t full_len,
                                                      uint8_t alpha,
                                                      uint16_t beta) noexcept {
    __m512i q00 = _mm512_setzero_si512();
    __m512i q01 = _mm512_setzero_si512();
    __m512i q02 = _mm512_setzero_si512();
    __m512i q10 = _mm512_setzero_si512();
    __m512i q11 = _mm512_setzero_si512();
    __m512i q12 = _mm512_setzero_si512();
    __m512i q20 = _mm512_setzero_si512();
    __m512i q21 = _mm512_setzero_si512();
    __m512i q22 = _mm512_setzero_si512();

    size_t i = 0u;
    for (; i + 256u <= full_len; i += 256u) {
        const __m512i sa01 = _mm512_loadu_si512(syn_row + i);
        const __m512i sa23 = _mm512_loadu_si512(syn_row + i + 64u);
        const __m512i sb01 = _mm512_loadu_si512(syn_row + i + 128u);
        const __m512i sb23 = _mm512_loadu_si512(syn_row + i + 192u);
        const __m512i a0 = iso512(_mm512_shuffle_i64x2(sa01, sb01, 0x44));
        const __m512i a1 = iso512(_mm512_shuffle_i64x2(sa01, sb01, 0xEE));
        const __m512i a2 = iso512(_mm512_shuffle_i64x2(sa23, sb23, 0x44));
        const __m512i a3 = iso512(_mm512_shuffle_i64x2(sa23, sb23, 0xEE));

        const __m512i wa01 = _mm512_loadu_si512(wc + i);
        const __m512i wa23 = _mm512_loadu_si512(wc + i + 64u);
        const __m512i wb01 = _mm512_loadu_si512(wc + i + 128u);
        const __m512i wb23 = _mm512_loadu_si512(wc + i + 192u);
        const __m512i b0 = iso512(_mm512_shuffle_i64x2(wa01, wb01, 0x44));
        const __m512i b1 = iso512(_mm512_shuffle_i64x2(wa01, wb01, 0xEE));
        const __m512i b2 = iso512(_mm512_shuffle_i64x2(wa23, wb23, 0x44));
        const __m512i b3 = iso512(_mm512_shuffle_i64x2(wa23, wb23, 0xEE));

        q00 = _mm512_xor_si512(q00, _mm512_gf2p8mul_epi8(a0, b0));
        q01 = _mm512_xor_si512(q01, _mm512_gf2p8mul_epi8(a1, b1));
        q02 = _mm512_xor_si512(q02, _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, a1), _mm512_xor_si512(b0, b1)));

        q10 = _mm512_xor_si512(q10, _mm512_gf2p8mul_epi8(a2, b2));
        q11 = _mm512_xor_si512(q11, _mm512_gf2p8mul_epi8(a3, b3));
        q12 = _mm512_xor_si512(q12, _mm512_gf2p8mul_epi8(_mm512_xor_si512(a2, a3), _mm512_xor_si512(b2, b3)));

        const __m512i s0 = _mm512_xor_si512(a0, a2);
        const __m512i s1 = _mm512_xor_si512(a1, a3);
        const __m512i t0 = _mm512_xor_si512(b0, b2);
        const __m512i t1 = _mm512_xor_si512(b1, b3);
        q20 = _mm512_xor_si512(q20, _mm512_gf2p8mul_epi8(s0, t0));
        q21 = _mm512_xor_si512(q21, _mm512_gf2p8mul_epi8(s1, t1));
        q22 = _mm512_xor_si512(q22, _mm512_gf2p8mul_epi8(_mm512_xor_si512(s0, s1), _mm512_xor_si512(t0, t1)));
    }

    uint8_t r00 = h_xor_u8_512(q00), r01 = h_xor_u8_512(q01), r02 = h_xor_u8_512(q02);
    uint8_t r10 = h_xor_u8_512(q10), r11 = h_xor_u8_512(q11), r12 = h_xor_u8_512(q12);
    uint8_t r20 = h_xor_u8_512(q20), r21 = h_xor_u8_512(q21), r22 = h_xor_u8_512(q22);

    if (i + 128u <= full_len) {
        const __m256i a0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i)));
        const __m256i a1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 32u)));
        const __m256i a2 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 64u)));
        const __m256i a3 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 96u)));
        const __m256i b0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i)));
        const __m256i b1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + 32u)));
        const __m256i b2 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + 64u)));
        const __m256i b3 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + 96u)));
        r00 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a0, b0));
        r01 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a1, b1));
        r02 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(_mm256_xor_si256(a0, a1), _mm256_xor_si256(b0, b1)));
        r10 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a2, b2));
        r11 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a3, b3));
        r12 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(_mm256_xor_si256(a2, a3), _mm256_xor_si256(b2, b3)));
        const __m256i s0 = _mm256_xor_si256(a0, a2);
        const __m256i s1 = _mm256_xor_si256(a1, a3);
        const __m256i t0 = _mm256_xor_si256(b0, b2);
        const __m256i t1 = _mm256_xor_si256(b1, b3);
        r20 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(s0, t0));
        r21 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(s1, t1));
        r22 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(_mm256_xor_si256(s0, s1), _mm256_xor_si256(t0, t1)));
    }

    const uint16_t q_lo = fold_gf16_epilogue(t_iso(r00), t_iso(r01), t_iso(r02), alpha);
    const uint16_t q_hi = fold_gf16_epilogue(t_iso(r10), t_iso(r11), t_iso(r12), alpha);
    const uint16_t q_sm = fold_gf16_epilogue(t_iso(r20), t_iso(r21), t_iso(r22), alpha);
    return static_cast<uint32_t>(
               static_cast<uint16_t>(q_lo ^ s_gf16_mul(beta, q_hi, alpha))) |
           (static_cast<uint32_t>(static_cast<uint16_t>(q_lo ^ q_sm)) << 16u);
}

// XFER-06: Single-pass fused 2-column 512-bit ZMM GF(2^32) dot-product core (256B/iter).
// Isolated pure-ZMM function (zero YMM/VEX/epilogue interference so BOTH GCC 13.3 and
// Clang 20.1.8 keep all 18 ZMM accumulators + 4 syn + 6 weight/tmp = 28 <= 32 ZMMs
// strictly in registers with ZERO inner-loop spills!). Reads & shuffles `syn_row` ONCE!
CHEETAH_NOINLINE void project_dot_gf32_2col_core_avx512(
    const uint8_t* __restrict syn_row,
    const uint8_t* __restrict w0,
    const uint8_t* __restrict w1,
    size_t len256,
    __m512i* __restrict out18) noexcept {
    __m512i c0_00 = _mm512_setzero_si512();
    __m512i c0_01 = _mm512_setzero_si512();
    __m512i c0_02 = _mm512_setzero_si512();
    __m512i c0_10 = _mm512_setzero_si512();
    __m512i c0_11 = _mm512_setzero_si512();
    __m512i c0_12 = _mm512_setzero_si512();
    __m512i c0_20 = _mm512_setzero_si512();
    __m512i c0_21 = _mm512_setzero_si512();
    __m512i c0_22 = _mm512_setzero_si512();

    __m512i c1_00 = _mm512_setzero_si512();
    __m512i c1_01 = _mm512_setzero_si512();
    __m512i c1_02 = _mm512_setzero_si512();
    __m512i c1_10 = _mm512_setzero_si512();
    __m512i c1_11 = _mm512_setzero_si512();
    __m512i c1_12 = _mm512_setzero_si512();
    __m512i c1_20 = _mm512_setzero_si512();
    __m512i c1_21 = _mm512_setzero_si512();
    __m512i c1_22 = _mm512_setzero_si512();

    for (size_t i = 0u; i < len256; i += 256u) {
        const __m512i sa01 = _mm512_loadu_si512(syn_row + i);
        const __m512i sb01 = _mm512_loadu_si512(syn_row + i + 128u);
        const __m512i a0 = iso512(_mm512_shuffle_i64x2(sa01, sb01, 0x44));
        const __m512i a1 = iso512(_mm512_shuffle_i64x2(sa01, sb01, 0xEE));
        const __m512i sa23 = _mm512_loadu_si512(syn_row + i + 64u);
        const __m512i sb23 = _mm512_loadu_si512(syn_row + i + 192u);
        const __m512i a2 = iso512(_mm512_shuffle_i64x2(sa23, sb23, 0x44));
        const __m512i a3 = iso512(_mm512_shuffle_i64x2(sa23, sb23, 0xEE));

        {
            const __m512i wa01 = _mm512_loadu_si512(w0 + i);
            const __m512i wb01 = _mm512_loadu_si512(w0 + i + 128u);
            __m512i b0 = iso512(_mm512_shuffle_i64x2(wa01, wb01, 0x44));
            __m512i b1 = iso512(_mm512_shuffle_i64x2(wa01, wb01, 0xEE));

            c0_00 = _mm512_xor_si512(c0_00, _mm512_gf2p8mul_epi8(a0, b0));
            c0_01 = _mm512_xor_si512(c0_01, _mm512_gf2p8mul_epi8(a1, b1));
            c0_02 = _mm512_xor_si512(c0_02, _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, a1), _mm512_xor_si512(b0, b1)));

            const __m512i wa23 = _mm512_loadu_si512(w0 + i + 64u);
            const __m512i wb23 = _mm512_loadu_si512(w0 + i + 192u);
            const __m512i b2 = iso512(_mm512_shuffle_i64x2(wa23, wb23, 0x44));
            const __m512i b3 = iso512(_mm512_shuffle_i64x2(wa23, wb23, 0xEE));

            c0_10 = _mm512_xor_si512(c0_10, _mm512_gf2p8mul_epi8(a2, b2));
            c0_11 = _mm512_xor_si512(c0_11, _mm512_gf2p8mul_epi8(a3, b3));
            c0_12 = _mm512_xor_si512(c0_12, _mm512_gf2p8mul_epi8(_mm512_xor_si512(a2, a3), _mm512_xor_si512(b2, b3)));

            b0 = _mm512_xor_si512(b0, b2);
            b1 = _mm512_xor_si512(b1, b3);
            const __m512i s0 = _mm512_xor_si512(a0, a2);
            const __m512i s1 = _mm512_xor_si512(a1, a3);
            c0_20 = _mm512_xor_si512(c0_20, _mm512_gf2p8mul_epi8(s0, b0));
            c0_21 = _mm512_xor_si512(c0_21, _mm512_gf2p8mul_epi8(s1, b1));
            c0_22 = _mm512_xor_si512(c0_22, _mm512_gf2p8mul_epi8(_mm512_xor_si512(s0, s1), _mm512_xor_si512(b0, b1)));
        }
        {
            const __m512i wa01 = _mm512_loadu_si512(w1 + i);
            const __m512i wb01 = _mm512_loadu_si512(w1 + i + 128u);
            __m512i b0 = iso512(_mm512_shuffle_i64x2(wa01, wb01, 0x44));
            __m512i b1 = iso512(_mm512_shuffle_i64x2(wa01, wb01, 0xEE));

            c1_00 = _mm512_xor_si512(c1_00, _mm512_gf2p8mul_epi8(a0, b0));
            c1_01 = _mm512_xor_si512(c1_01, _mm512_gf2p8mul_epi8(a1, b1));
            c1_02 = _mm512_xor_si512(c1_02, _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, a1), _mm512_xor_si512(b0, b1)));

            const __m512i wa23 = _mm512_loadu_si512(w1 + i + 64u);
            const __m512i wb23 = _mm512_loadu_si512(w1 + i + 192u);
            const __m512i b2 = iso512(_mm512_shuffle_i64x2(wa23, wb23, 0x44));
            const __m512i b3 = iso512(_mm512_shuffle_i64x2(wa23, wb23, 0xEE));

            c1_10 = _mm512_xor_si512(c1_10, _mm512_gf2p8mul_epi8(a2, b2));
            c1_11 = _mm512_xor_si512(c1_11, _mm512_gf2p8mul_epi8(a3, b3));
            c1_12 = _mm512_xor_si512(c1_12, _mm512_gf2p8mul_epi8(_mm512_xor_si512(a2, a3), _mm512_xor_si512(b2, b3)));

            b0 = _mm512_xor_si512(b0, b2);
            b1 = _mm512_xor_si512(b1, b3);
            const __m512i s0 = _mm512_xor_si512(a0, a2);
            const __m512i s1 = _mm512_xor_si512(a1, a3);
            c1_20 = _mm512_xor_si512(c1_20, _mm512_gf2p8mul_epi8(s0, b0));
            c1_21 = _mm512_xor_si512(c1_21, _mm512_gf2p8mul_epi8(s1, b1));
            c1_22 = _mm512_xor_si512(c1_22, _mm512_gf2p8mul_epi8(_mm512_xor_si512(s0, s1), _mm512_xor_si512(b0, b1)));
        }
    }

    _mm512_store_si512(out18 + 0, c0_00);
    _mm512_store_si512(out18 + 1, c0_01);
    _mm512_store_si512(out18 + 2, c0_02);
    _mm512_store_si512(out18 + 3, c0_10);
    _mm512_store_si512(out18 + 4, c0_11);
    _mm512_store_si512(out18 + 5, c0_12);
    _mm512_store_si512(out18 + 6, c0_20);
    _mm512_store_si512(out18 + 7, c0_21);
    _mm512_store_si512(out18 + 8, c0_22);
    _mm512_store_si512(out18 + 9, c1_00);
    _mm512_store_si512(out18 + 10, c1_01);
    _mm512_store_si512(out18 + 11, c1_02);
    _mm512_store_si512(out18 + 12, c1_10);
    _mm512_store_si512(out18 + 13, c1_11);
    _mm512_store_si512(out18 + 14, c1_12);
    _mm512_store_si512(out18 + 15, c1_20);
    _mm512_store_si512(out18 + 16, c1_21);
    _mm512_store_si512(out18 + 17, c1_22);
}

CHEETAH_NOINLINE void project_dot_gf32_2col_avx512(const uint8_t* __restrict syn_row,
                                                   const uint8_t* __restrict w0,
                                                   const uint8_t* __restrict w1,
                                                   size_t full_len,
                                                   uint8_t alpha,
                                                   uint16_t beta,
                                                   uint32_t& out0,
                                                   uint32_t& out1) noexcept {
    uint8_t r0_00 = 0u, r0_01 = 0u, r0_02 = 0u;
    uint8_t r0_10 = 0u, r0_11 = 0u, r0_12 = 0u;
    uint8_t r0_20 = 0u, r0_21 = 0u, r0_22 = 0u;
    uint8_t r1_00 = 0u, r1_01 = 0u, r1_02 = 0u;
    uint8_t r1_10 = 0u, r1_11 = 0u, r1_12 = 0u;
    uint8_t r1_20 = 0u, r1_21 = 0u, r1_22 = 0u;

    const size_t len256 = full_len & ~size_t{255u};
    if (len256 > 0u) {
        alignas(64) __m512i acc18[18];
        project_dot_gf32_2col_core_avx512(syn_row, w0, w1, len256, acc18);
        r0_00 = h_xor_u8_512(acc18[0]);
        r0_01 = h_xor_u8_512(acc18[1]);
        r0_02 = h_xor_u8_512(acc18[2]);
        r0_10 = h_xor_u8_512(acc18[3]);
        r0_11 = h_xor_u8_512(acc18[4]);
        r0_12 = h_xor_u8_512(acc18[5]);
        r0_20 = h_xor_u8_512(acc18[6]);
        r0_21 = h_xor_u8_512(acc18[7]);
        r0_22 = h_xor_u8_512(acc18[8]);
        r1_00 = h_xor_u8_512(acc18[9]);
        r1_01 = h_xor_u8_512(acc18[10]);
        r1_02 = h_xor_u8_512(acc18[11]);
        r1_10 = h_xor_u8_512(acc18[12]);
        r1_11 = h_xor_u8_512(acc18[13]);
        r1_12 = h_xor_u8_512(acc18[14]);
        r1_20 = h_xor_u8_512(acc18[15]);
        r1_21 = h_xor_u8_512(acc18[16]);
        r1_22 = h_xor_u8_512(acc18[17]);
    }

    if (len256 + 128u <= full_len) {
        const size_t i = len256;
        const __m256i a0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i)));
        const __m256i a1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 32u)));
        const __m256i a2 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 64u)));
        const __m256i a3 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 96u)));
        const __m256i a01 = _mm256_xor_si256(a0, a1);
        const __m256i a23 = _mm256_xor_si256(a2, a3);
        const __m256i s0 = _mm256_xor_si256(a0, a2);
        const __m256i s1 = _mm256_xor_si256(a1, a3);
        const __m256i s01 = _mm256_xor_si256(s0, s1);
        {
            const __m256i b0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i)));
            const __m256i b1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i + 32u)));
            const __m256i b2 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i + 64u)));
            const __m256i b3 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i + 96u)));
            r0_00 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a0, b0));
            r0_01 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a1, b1));
            r0_02 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a01, _mm256_xor_si256(b0, b1)));
            r0_10 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a2, b2));
            r0_11 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a3, b3));
            r0_12 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a23, _mm256_xor_si256(b2, b3)));
            const __m256i t0 = _mm256_xor_si256(b0, b2);
            const __m256i t1 = _mm256_xor_si256(b1, b3);
            r0_20 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(s0, t0));
            r0_21 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(s1, t1));
            r0_22 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(s01, _mm256_xor_si256(t0, t1)));
        }
        {
            const __m256i b0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i)));
            const __m256i b1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i + 32u)));
            const __m256i b2 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i + 64u)));
            const __m256i b3 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i + 96u)));
            r1_00 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a0, b0));
            r1_01 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a1, b1));
            r1_02 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a01, _mm256_xor_si256(b0, b1)));
            r1_10 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a2, b2));
            r1_11 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a3, b3));
            r1_12 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(a23, _mm256_xor_si256(b2, b3)));
            const __m256i t0 = _mm256_xor_si256(b0, b2);
            const __m256i t1 = _mm256_xor_si256(b1, b3);
            r1_20 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(s0, t0));
            r1_21 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(s1, t1));
            r1_22 ^= h_xor_u8_256(_mm256_gf2p8mul_epi8(s01, _mm256_xor_si256(t0, t1)));
        }
    }

    const uint16_t q0_lo = fold_gf16_epilogue(t_iso(r0_00), t_iso(r0_01), t_iso(r0_02), alpha);
    const uint16_t q0_hi = fold_gf16_epilogue(t_iso(r0_10), t_iso(r0_11), t_iso(r0_12), alpha);
    const uint16_t q0_sm = fold_gf16_epilogue(t_iso(r0_20), t_iso(r0_21), t_iso(r0_22), alpha);
    out0 ^= static_cast<uint32_t>(
                static_cast<uint16_t>(q0_lo ^ s_gf16_mul(beta, q0_hi, alpha))) |
            (static_cast<uint32_t>(static_cast<uint16_t>(q0_lo ^ q0_sm)) << 16u);

    const uint16_t q1_lo = fold_gf16_epilogue(t_iso(r1_00), t_iso(r1_01), t_iso(r1_02), alpha);
    const uint16_t q1_hi = fold_gf16_epilogue(t_iso(r1_10), t_iso(r1_11), t_iso(r1_12), alpha);
    const uint16_t q1_sm = fold_gf16_epilogue(t_iso(r1_20), t_iso(r1_21), t_iso(r1_22), alpha);
    out1 ^= static_cast<uint32_t>(
                static_cast<uint16_t>(q1_lo ^ s_gf16_mul(beta, q1_hi, alpha))) |
            (static_cast<uint32_t>(static_cast<uint16_t>(q1_lo ^ q1_sm)) << 16u);
}

static CHEETAH_FORCE_INLINE uint32_t gf32_dot_tail64_eval_avx512(
    __m128i a0,
    __m128i a1,
    __m128i a2,
    __m128i a3,
    __m128i s0,
    __m128i s1,
    const uint8_t* __restrict wp,
    uint8_t alpha,
    uint16_t beta) noexcept {
    const __m128i b0 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp)));
    const __m128i b1 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 16u)));
    const __m128i b2 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 32u)));
    const __m128i b3 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 48u)));
    const uint16_t q_lo = fold_gf16_epilogue(
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(a0, b0))),
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(a1, b1))),
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(_mm_xor_si128(a0, a1), _mm_xor_si128(b0, b1)))),
        alpha);
    const uint16_t q_hi = fold_gf16_epilogue(
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(a2, b2))),
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(a3, b3))),
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(_mm_xor_si128(a2, a3), _mm_xor_si128(b2, b3)))),
        alpha);
    const __m128i t0 = _mm_xor_si128(b0, b2);
    const __m128i t1 = _mm_xor_si128(b1, b3);
    const uint16_t q_sm = fold_gf16_epilogue(
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(s0, t0))),
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(s1, t1))),
        t_iso(h_xor_u8_128(_mm_gf2p8mul_epi8(_mm_xor_si128(s0, s1), _mm_xor_si128(t0, t1)))),
        alpha);
    return static_cast<uint32_t>(
               static_cast<uint16_t>(q_lo ^ s_gf16_mul(beta, q_hi, alpha))) |
           (static_cast<uint32_t>(static_cast<uint16_t>(q_lo ^ q_sm)) << 16u);
}

CHEETAH_NOINLINE void gf32_dot_tail64_2col_avx512(
    const uint8_t* __restrict sp,
    const uint8_t* __restrict w0,
    const uint8_t* __restrict w1,
    uint8_t alpha,
    uint16_t beta,
    uint32_t& out0,
    uint32_t& out1) noexcept {
    const __m128i a0 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp)));
    const __m128i a1 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16u)));
    const __m128i a2 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32u)));
    const __m128i a3 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48u)));
    const __m128i s0 = _mm_xor_si128(a0, a2);
    const __m128i s1 = _mm_xor_si128(a1, a3);
    out0 ^= gf32_dot_tail64_eval_avx512(a0, a1, a2, a3, s0, s1, w0, alpha, beta);
    out1 ^= gf32_dot_tail64_eval_avx512(a0, a1, a2, a3, s0, s1, w1, alpha, beta);
}

CHEETAH_NOINLINE void project_dot_gf32_avx512(const uint8_t* __restrict syn_row,
                                              const uint8_t* const* __restrict weight_cols,
                                              uint32_t num_cols,
                                              size_t len,
                                              uint8_t alpha,
                                              uint16_t beta,
                                              uint32_t* __restrict acc_out) noexcept {
    const size_t full_len = len & ~size_t{127u};
    if (num_cols == 2u) {
        const uint8_t* __restrict w0 = weight_cols[0];
        const uint8_t* __restrict w1 = weight_cols[1];
        uint32_t r0 = 0u;
        uint32_t r1 = 0u;
        if (full_len > 0u) {
            project_dot_gf32_2col_avx512(syn_row, w0, w1, full_len, alpha, beta, r0, r1);
        }
        if (full_len + 64u <= len) {
            gf32_dot_tail64_2col_avx512(syn_row + full_len, w0 + full_len, w1 + full_len,
                                        alpha, beta, r0, r1);
        }
        acc_out[0] ^= r0;
        acc_out[1] ^= r1;
        return;
    }
    for (uint32_t c = 0u; c < num_cols; ++c) {
        const uint8_t* __restrict wc = weight_cols[c];
        uint32_t res = 0u;
        if (full_len > 0u) {
            res = project_dot_gf32_col_avx512(syn_row, wc, full_len, alpha, beta);
        }
        if (full_len + 64u <= len) {
            res ^= gf32_dot_tail64_avx512(syn_row + full_len, wc + full_len, alpha, beta);
        }
        acc_out[c] ^= res;
    }
}

// ============================================================================
// 4. Constant-scalar row multiply / multiply-accumulate (512-bit ZMM)
// ============================================================================

CHEETAH_NOINLINE void scale_gf8_avx512(
    uint8_t* dst, const uint8_t* src, size_t len, uint8_t c, bool xor_acc) noexcept {
    if (c == 0u) {
        if (!xor_acc) std::memset(dst, 0, len);
        return;
    }
    if (c == 1u) {
        if (xor_acc) mem_xor_avx512(dst, src, len);
        else if (dst != src) std::memcpy(dst, src, len);
        return;
    }
    const __m512i vc = gf256_mulmat_512(c);
    const __m256i vc256 = _mm512_castsi512_si256(vc);
    size_t i = 0u;
    if (xor_acc) {
        for (; i + 256u <= len; i += 256u) {
            const __m512i s0 = _mm512_loadu_si512(src + i);
            const __m512i s1 = _mm512_loadu_si512(src + i + 64u);
            const __m512i s2 = _mm512_loadu_si512(src + i + 128u);
            const __m512i s3 = _mm512_loadu_si512(src + i + 192u);
            _mm512_storeu_si512(dst + i, _mm512_xor_si512(_mm512_loadu_si512(dst + i), gf256_mul_m512(s0, vc)));
            _mm512_storeu_si512(dst + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + i + 64u), gf256_mul_m512(s1, vc)));
            _mm512_storeu_si512(dst + i + 128u, _mm512_xor_si512(_mm512_loadu_si512(dst + i + 128u), gf256_mul_m512(s2, vc)));
            _mm512_storeu_si512(dst + i + 192u, _mm512_xor_si512(_mm512_loadu_si512(dst + i + 192u), gf256_mul_m512(s3, vc)));
        }
        for (; i + 64u <= len; i += 64u) {
            _mm512_storeu_si512(dst + i, _mm512_xor_si512(
                _mm512_loadu_si512(dst + i), gf256_mul_m512(_mm512_loadu_si512(src + i), vc)));
        }
        for (; i + 32u <= len; i += 32u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                _mm256_xor_si256(d0, gf256_mul_m256(s0, vc256)));
        }
        if (i < len) s_gf8_scale_tail(dst, src, i, len, c, true);
    } else {
        for (; i + 256u <= len; i += 256u) {
            const __m512i s0 = _mm512_loadu_si512(src + i);
            const __m512i s1 = _mm512_loadu_si512(src + i + 64u);
            const __m512i s2 = _mm512_loadu_si512(src + i + 128u);
            const __m512i s3 = _mm512_loadu_si512(src + i + 192u);
            _mm512_storeu_si512(dst + i, gf256_mul_m512(s0, vc));
            _mm512_storeu_si512(dst + i + 64u, gf256_mul_m512(s1, vc));
            _mm512_storeu_si512(dst + i + 128u, gf256_mul_m512(s2, vc));
            _mm512_storeu_si512(dst + i + 192u, gf256_mul_m512(s3, vc));
        }
        for (; i + 64u <= len; i += 64u) {
            _mm512_storeu_si512(dst + i, gf256_mul_m512(_mm512_loadu_si512(src + i), vc));
        }
        for (; i + 32u <= len; i += 32u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), gf256_mul_m256(s0, vc256));
        }
        if (i < len) s_gf8_scale_tail(dst, src, i, len, c, false);
    }
}

CHEETAH_NOINLINE void scale_gf16_avx512(uint8_t* dst,
                                        const uint8_t* src,
                                        size_t len,
                                        uint16_t c,
                                        uint8_t alpha,
                                        bool planar_altmap,
                                        bool xor_acc) noexcept {
    if (c == 0u) {
        if (!xor_acc) std::memset(dst, 0, len);
        return;
    }
    if (c == 1u) {
        if (xor_acc) mem_xor_avx512(dst, src, len);
        else if (dst != src) std::memcpy(dst, src, len);
        return;
    }
    const uint8_t w0 = static_cast<uint8_t>(c & 0xFFu);
    const uint8_t w1 = static_cast<uint8_t>(c >> 8u);
    if (w1 == 0u) {
        scale_gf8_avx512(dst, src, len, w0, xor_acc);
        return;
    }
    const __m512i vk0 = gf256_mulmat_512(w0);
    const __m512i vk1 = gf256_mulmat_512(s_gf8_mul(alpha, w1));
    const __m512i vk2 = gf256_mulmat_512(static_cast<uint8_t>(w0 ^ w1));
    const __m256i vk0_256 = _mm512_castsi512_si256(vk0);
    const __m256i vk1_256 = _mm512_castsi512_si256(vk1);
    const __m256i vk2_256 = _mm512_castsi512_si256(vk2);

    if (planar_altmap) {
        size_t i = 0u;
        if (xor_acc) {
            for (; i + 128u <= len; i += 128u) {
                const __m512i z0 = _mm512_loadu_si512(src + i);
                const __m512i z1 = _mm512_loadu_si512(src + i + 64u);
                const __m512i a0 = _mm512_shuffle_i64x2(z0, z1, 0x44);
                const __m512i a1 = _mm512_shuffle_i64x2(z0, z1, 0xEE);
                const __m512i p0 = gf256_mul_m512(a0, vk0);
                const __m512i rlo = _mm512_xor_si512(p0, gf256_mul_m512(a1, vk1));
                const __m512i rhi = _mm512_xor_si512(p0, gf256_mul_m512(_mm512_xor_si512(a0, a1), vk2));
                const __m512i o0 = _mm512_shuffle_i64x2(rlo, rhi, 0x44);
                const __m512i o1 = _mm512_shuffle_i64x2(rlo, rhi, 0xEE);
                _mm512_storeu_si512(dst + i, _mm512_xor_si512(_mm512_loadu_si512(dst + i), o0));
                _mm512_storeu_si512(dst + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + i + 64u), o1));
            }
            if (i + 64u <= len) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
                const __m256i p0 = gf256_mul_m256(a0, vk0_256);
                const __m256i p1 = gf256_mul_m256(a1, vk1_256);
                const __m256i p2 = gf256_mul_m256(_mm256_xor_si256(a0, a1), vk2_256);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                    _mm256_ternarylogic_epi32(
                                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), p0, p1, 0x96));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u),
                                    _mm256_ternarylogic_epi32(
                                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)), p0, p2, 0x96));
            }
        } else {
            for (; i + 128u <= len; i += 128u) {
                const __m512i z0 = _mm512_loadu_si512(src + i);
                const __m512i z1 = _mm512_loadu_si512(src + i + 64u);
                const __m512i a0 = _mm512_shuffle_i64x2(z0, z1, 0x44);
                const __m512i a1 = _mm512_shuffle_i64x2(z0, z1, 0xEE);
                const __m512i p0 = gf256_mul_m512(a0, vk0);
                const __m512i rlo = _mm512_xor_si512(p0, gf256_mul_m512(a1, vk1));
                const __m512i rhi = _mm512_xor_si512(p0, gf256_mul_m512(_mm512_xor_si512(a0, a1), vk2));
                _mm512_storeu_si512(dst + i, _mm512_shuffle_i64x2(rlo, rhi, 0x44));
                _mm512_storeu_si512(dst + i + 64u, _mm512_shuffle_i64x2(rlo, rhi, 0xEE));
            }
            if (i + 64u <= len) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
                const __m256i p0 = gf256_mul_m256(a0, vk0_256);
                const __m256i p1 = gf256_mul_m256(a1, vk1_256);
                const __m256i p2 = gf256_mul_m256(_mm256_xor_si256(a0, a1), vk2_256);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(p0, p1));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_xor_si256(p0, p2));
            }
        }
        return;
    }

    // Interleaved GF(2^16): in-lane 512-bit deinterleave -> 3-mul Karatsuba -> reinterleave.
    const __m512i shuf_de = gf16_deinterleave_mask_512();
    const __m512i shuf_re = gf16_reinterleave_mask_512();
    const __m256i shuf_de256 = _mm512_castsi512_si256(shuf_de);
    const __m256i shuf_re256 = _mm512_castsi512_si256(shuf_re);
    size_t i = 0u;
    if (xor_acc) {
        for (; i + 128u <= len; i += 128u) {
            const __m512i t0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i), shuf_de);
            const __m512i t1 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i + 64u), shuf_de);
            const __m512i a0 = _mm512_unpacklo_epi64(t0, t1);
            const __m512i a1 = _mm512_unpackhi_epi64(t0, t1);
            const __m512i p0 = gf256_mul_m512(a0, vk0);
            const __m512i rlo = _mm512_xor_si512(p0, gf256_mul_m512(a1, vk1));
            const __m512i rhi = _mm512_xor_si512(p0, gf256_mul_m512(_mm512_xor_si512(a0, a1), vk2));
            const __m512i o0 = _mm512_shuffle_epi8(_mm512_unpacklo_epi64(rlo, rhi), shuf_re);
            const __m512i o1 = _mm512_shuffle_epi8(_mm512_unpackhi_epi64(rlo, rhi), shuf_re);
            _mm512_storeu_si512(dst + i, _mm512_xor_si512(_mm512_loadu_si512(dst + i), o0));
            _mm512_storeu_si512(dst + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + i + 64u), o1));
        }
        if (i + 64u <= len) {
            const __m256i t0 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), shuf_de256);
            const __m256i t1 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), shuf_de256);
            const __m256i a0 = _mm256_unpacklo_epi64(t0, t1);
            const __m256i a1 = _mm256_unpackhi_epi64(t0, t1);
            const __m256i p0 = gf256_mul_m256(a0, vk0_256);
            const __m256i rlo = _mm256_xor_si256(p0, gf256_mul_m256(a1, vk1_256));
            const __m256i rhi = _mm256_xor_si256(p0, gf256_mul_m256(_mm256_xor_si256(a0, a1), vk2_256));
            const __m256i o0 = _mm256_shuffle_epi8(_mm256_unpacklo_epi64(rlo, rhi), shuf_re256);
            const __m256i o1 = _mm256_shuffle_epi8(_mm256_unpackhi_epi64(rlo, rhi), shuf_re256);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), o0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)), o1));
        }
    } else {
        for (; i + 128u <= len; i += 128u) {
            const __m512i t0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i), shuf_de);
            const __m512i t1 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i + 64u), shuf_de);
            const __m512i a0 = _mm512_unpacklo_epi64(t0, t1);
            const __m512i a1 = _mm512_unpackhi_epi64(t0, t1);
            const __m512i p0 = gf256_mul_m512(a0, vk0);
            const __m512i rlo = _mm512_xor_si512(p0, gf256_mul_m512(a1, vk1));
            const __m512i rhi = _mm512_xor_si512(p0, gf256_mul_m512(_mm512_xor_si512(a0, a1), vk2));
            _mm512_storeu_si512(dst + i, _mm512_shuffle_epi8(_mm512_unpacklo_epi64(rlo, rhi), shuf_re));
            _mm512_storeu_si512(dst + i + 64u, _mm512_shuffle_epi8(_mm512_unpackhi_epi64(rlo, rhi), shuf_re));
        }
        if (i + 64u <= len) {
            const __m256i t0 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), shuf_de256);
            const __m256i t1 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), shuf_de256);
            const __m256i a0 = _mm256_unpacklo_epi64(t0, t1);
            const __m256i a1 = _mm256_unpackhi_epi64(t0, t1);
            const __m256i p0 = gf256_mul_m256(a0, vk0_256);
            const __m256i rlo = _mm256_xor_si256(p0, gf256_mul_m256(a1, vk1_256));
            const __m256i rhi = _mm256_xor_si256(p0, gf256_mul_m256(_mm256_xor_si256(a0, a1), vk2_256));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                _mm256_shuffle_epi8(_mm256_unpacklo_epi64(rlo, rhi), shuf_re256));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u),
                                _mm256_shuffle_epi8(_mm256_unpackhi_epi64(rlo, rhi), shuf_re256));
        }
    }
}

struct Scale32Consts {
    uint8_t m0_k0, m0_k1, m0_k2;
    uint8_t m1_k0, m1_k1, m1_k2;
    uint8_t m2_k0, m2_k1, m2_k2;
};

static CHEETAH_FORCE_INLINE void fill_m16(
    uint16_t w, uint8_t alpha, uint8_t& k0, uint8_t& k1, uint8_t& k2) noexcept {
    const uint8_t w0 = static_cast<uint8_t>(w & 0xFFu);
    const uint8_t w1 = static_cast<uint8_t>(w >> 8u);
    k0 = w0;
    k1 = s_gf8_mul(alpha, w1);
    k2 = static_cast<uint8_t>(w0 ^ w1);
}

static CHEETAH_FORCE_INLINE void mul32_const_512(
    __m512i a0, __m512i a1, __m512i a2, __m512i a3,
    __m512i m0_0, __m512i m0_1, __m512i m0_2,
    __m512i m1_0, __m512i m1_1, __m512i m1_2,
    __m512i m2_0, __m512i m2_1, __m512i m2_2,
    __m512i& r0, __m512i& r1, __m512i& r2, __m512i& r3) noexcept {
    const __m512i p0_0 = gf256_mul_m512(a0, m0_0);
    const __m512i p0_1 = gf256_mul_m512(a1, m0_1);
    const __m512i p0_2 = gf256_mul_m512(_mm512_xor_si512(a0, a1), m0_2);
    const __m512i p0_lo = _mm512_xor_si512(p0_0, p0_1);
    const __m512i p0_hi = _mm512_xor_si512(p0_0, p0_2);

    const __m512i p1_0 = gf256_mul_m512(a2, m1_0);
    const __m512i p1_1 = gf256_mul_m512(a3, m1_1);
    const __m512i p1_2 = gf256_mul_m512(_mm512_xor_si512(a2, a3), m1_2);
    r0 = _mm512_ternarylogic_epi32(p0_lo, p1_0, p1_1, 0x96);
    r1 = _mm512_ternarylogic_epi32(p0_hi, p1_0, p1_2, 0x96);

    const __m512i s0 = _mm512_xor_si512(a0, a2);
    const __m512i s1 = _mm512_xor_si512(a1, a3);
    const __m512i p2_0 = gf256_mul_m512(s0, m2_0);
    const __m512i p2_1 = gf256_mul_m512(s1, m2_1);
    const __m512i p2_2 = gf256_mul_m512(_mm512_xor_si512(s0, s1), m2_2);
    r2 = _mm512_ternarylogic_epi32(p0_lo, p2_0, p2_1, 0x96);
    r3 = _mm512_ternarylogic_epi32(p0_hi, p2_0, p2_2, 0x96);
}

static CHEETAH_FORCE_INLINE void mul32_const_256(
    __m256i a0, __m256i a1, __m256i a2, __m256i a3,
    __m256i m0_0, __m256i m0_1, __m256i m0_2,
    __m256i m1_0, __m256i m1_1, __m256i m1_2,
    __m256i m2_0, __m256i m2_1, __m256i m2_2,
    __m256i& r0, __m256i& r1, __m256i& r2, __m256i& r3) noexcept {
    const __m256i p0_0 = gf256_mul_m256(a0, m0_0);
    const __m256i p0_1 = gf256_mul_m256(a1, m0_1);
    const __m256i p0_2 = gf256_mul_m256(_mm256_xor_si256(a0, a1), m0_2);
    const __m256i p0_lo = _mm256_xor_si256(p0_0, p0_1);
    const __m256i p0_hi = _mm256_xor_si256(p0_0, p0_2);

    const __m256i p1_0 = gf256_mul_m256(a2, m1_0);
    const __m256i p1_1 = gf256_mul_m256(a3, m1_1);
    const __m256i p1_2 = gf256_mul_m256(_mm256_xor_si256(a2, a3), m1_2);
    r0 = _mm256_ternarylogic_epi32(p0_lo, p1_0, p1_1, 0x96);
    r1 = _mm256_ternarylogic_epi32(p0_hi, p1_0, p1_2, 0x96);

    const __m256i s0 = _mm256_xor_si256(a0, a2);
    const __m256i s1 = _mm256_xor_si256(a1, a3);
    const __m256i p2_0 = gf256_mul_m256(s0, m2_0);
    const __m256i p2_1 = gf256_mul_m256(s1, m2_1);
    const __m256i p2_2 = gf256_mul_m256(_mm256_xor_si256(s0, s1), m2_2);
    r2 = _mm256_ternarylogic_epi32(p0_lo, p2_0, p2_1, 0x96);
    r3 = _mm256_ternarylogic_epi32(p0_hi, p2_0, p2_2, 0x96);
}

static CHEETAH_FORCE_INLINE void mul32_const_128(
    __m128i a0, __m128i a1, __m128i a2, __m128i a3,
    __m128i m0_0, __m128i m0_1, __m128i m0_2,
    __m128i m1_0, __m128i m1_1, __m128i m1_2,
    __m128i m2_0, __m128i m2_1, __m128i m2_2,
    __m128i& r0, __m128i& r1, __m128i& r2, __m128i& r3) noexcept {
    const __m128i p0_0 = gf256_mul_m128(a0, m0_0);
    const __m128i p0_1 = gf256_mul_m128(a1, m0_1);
    const __m128i p0_2 = gf256_mul_m128(_mm_xor_si128(a0, a1), m0_2);
    const __m128i p0_lo = _mm_xor_si128(p0_0, p0_1);
    const __m128i p0_hi = _mm_xor_si128(p0_0, p0_2);

    const __m128i p1_0 = gf256_mul_m128(a2, m1_0);
    const __m128i p1_1 = gf256_mul_m128(a3, m1_1);
    const __m128i p1_2 = gf256_mul_m128(_mm_xor_si128(a2, a3), m1_2);
    r0 = _mm_ternarylogic_epi32(p0_lo, p1_0, p1_1, 0x96);
    r1 = _mm_ternarylogic_epi32(p0_hi, p1_0, p1_2, 0x96);

    const __m128i s0 = _mm_xor_si128(a0, a2);
    const __m128i s1 = _mm_xor_si128(a1, a3);
    const __m128i p2_0 = gf256_mul_m128(s0, m2_0);
    const __m128i p2_1 = gf256_mul_m128(s1, m2_1);
    const __m128i p2_2 = gf256_mul_m128(_mm_xor_si128(s0, s1), m2_2);
    r2 = _mm_ternarylogic_epi32(p0_lo, p2_0, p2_1, 0x96);
    r3 = _mm_ternarylogic_epi32(p0_hi, p2_0, p2_2, 0x96);
}

CHEETAH_NOINLINE void gf32_scale_tail64_avx512(
    uint8_t* dp, const uint8_t* sp, const Scale32Consts& sc, bool xor_acc) noexcept {
    const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp));
    const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16u));
    const __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32u));
    const __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48u));
    __m128i r0, r1, r2, r3;
    mul32_const_128(
        a0, a1, a2, a3,
        gf256_mulmat_128(sc.m0_k0),
        gf256_mulmat_128(sc.m0_k1),
        gf256_mulmat_128(sc.m0_k2),
        gf256_mulmat_128(sc.m1_k0),
        gf256_mulmat_128(sc.m1_k1),
        gf256_mulmat_128(sc.m1_k2),
        gf256_mulmat_128(sc.m2_k0),
        gf256_mulmat_128(sc.m2_k1),
        gf256_mulmat_128(sc.m2_k2),
        r0, r1, r2, r3);
    if (xor_acc) {
        r0 = _mm_xor_si128(r0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp)));
        r1 = _mm_xor_si128(r1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + 16u)));
        r2 = _mm_xor_si128(r2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + 32u)));
        r3 = _mm_xor_si128(r3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + 48u)));
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp), r0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 16u), r1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 32u), r2);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 48u), r3);
}

CHEETAH_NOINLINE void scale_gf32_avx512(uint8_t* dst,
                                        const uint8_t* src,
                                        size_t len,
                                        uint32_t c,
                                        uint8_t alpha,
                                        uint16_t beta,
                                        bool xor_acc) noexcept {
    if (c == 0u) {
        if (!xor_acc) std::memset(dst, 0, len);
        return;
    }
    if (c == 1u) {
        if (xor_acc) mem_xor_avx512(dst, src, len);
        else if (dst != src) std::memcpy(dst, src, len);
        return;
    }
    const uint16_t w_lo = static_cast<uint16_t>(c & 0xFFFFu);
    const uint16_t w_hi = static_cast<uint16_t>(c >> 16u);
    if (w_hi == 0u && (w_lo >> 8u) == 0u) {
        scale_gf8_avx512(dst, src, len, static_cast<uint8_t>(w_lo), xor_acc);
        return;
    }

    Scale32Consts sc{};
    fill_m16(w_lo, alpha, sc.m0_k0, sc.m0_k1, sc.m0_k2);
    fill_m16(s_gf16_mul(beta, w_hi, alpha), alpha, sc.m1_k0, sc.m1_k1, sc.m1_k2);
    fill_m16(static_cast<uint16_t>(w_lo ^ w_hi), alpha, sc.m2_k0, sc.m2_k1, sc.m2_k2);

    const size_t full_len = len & ~size_t{127u};
    if (w_hi == 0u) {
        if (full_len > 0u) {
            scale_gf16_avx512(dst, src, full_len, w_lo, alpha, true, xor_acc);
        }
        if (full_len + 64u <= len) {
            gf32_scale_tail64_avx512(dst + full_len, src + full_len, sc, xor_acc);
        }
        return;
    }

    const __m512i m0_0 = gf256_mulmat_512(sc.m0_k0);
    const __m512i m0_1 = gf256_mulmat_512(sc.m0_k1);
    const __m512i m0_2 = gf256_mulmat_512(sc.m0_k2);
    const __m512i m1_0 = gf256_mulmat_512(sc.m1_k0);
    const __m512i m1_1 = gf256_mulmat_512(sc.m1_k1);
    const __m512i m1_2 = gf256_mulmat_512(sc.m1_k2);
    const __m512i m2_0 = gf256_mulmat_512(sc.m2_k0);
    const __m512i m2_1 = gf256_mulmat_512(sc.m2_k1);
    const __m512i m2_2 = gf256_mulmat_512(sc.m2_k2);

    size_t i = 0u;
    if (xor_acc) {
        for (; i + 256u <= full_len; i += 256u) {
            const __m512i p0_01 = _mm512_loadu_si512(src + i);
            const __m512i p0_23 = _mm512_loadu_si512(src + i + 64u);
            const __m512i p1_01 = _mm512_loadu_si512(src + i + 128u);
            const __m512i p1_23 = _mm512_loadu_si512(src + i + 192u);
            const __m512i a0 = _mm512_shuffle_i64x2(p0_01, p1_01, 0x44);
            const __m512i a1 = _mm512_shuffle_i64x2(p0_01, p1_01, 0xEE);
            const __m512i a2 = _mm512_shuffle_i64x2(p0_23, p1_23, 0x44);
            const __m512i a3 = _mm512_shuffle_i64x2(p0_23, p1_23, 0xEE);
            __m512i r0, r1, r2, r3;
            mul32_const_512(a0, a1, a2, a3, m0_0, m0_1, m0_2, m1_0, m1_1, m1_2, m2_0, m2_1, m2_2, r0, r1, r2, r3);
            _mm512_storeu_si512(dst + i, _mm512_xor_si512(_mm512_loadu_si512(dst + i), _mm512_shuffle_i64x2(r0, r1, 0x44)));
            _mm512_storeu_si512(dst + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + i + 64u), _mm512_shuffle_i64x2(r2, r3, 0x44)));
            _mm512_storeu_si512(dst + i + 128u, _mm512_xor_si512(_mm512_loadu_si512(dst + i + 128u), _mm512_shuffle_i64x2(r0, r1, 0xEE)));
            _mm512_storeu_si512(dst + i + 192u, _mm512_xor_si512(_mm512_loadu_si512(dst + i + 192u), _mm512_shuffle_i64x2(r2, r3, 0xEE)));
        }
        if (i + 128u <= full_len) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
            const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
            __m256i r0, r1, r2, r3;
            mul32_const_256(a0, a1, a2, a3,
                            _mm512_castsi512_si256(m0_0), _mm512_castsi512_si256(m0_1), _mm512_castsi512_si256(m0_2),
                            _mm512_castsi512_si256(m1_0), _mm512_castsi512_si256(m1_1), _mm512_castsi512_si256(m1_2),
                            _mm512_castsi512_si256(m2_0), _mm512_castsi512_si256(m2_1), _mm512_castsi512_si256(m2_2),
                            r0, r1, r2, r3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), r0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)), r1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 64u)), r2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 96u)), r3));
        }
    } else {
        for (; i + 256u <= full_len; i += 256u) {
            const __m512i p0_01 = _mm512_loadu_si512(src + i);
            const __m512i p0_23 = _mm512_loadu_si512(src + i + 64u);
            const __m512i p1_01 = _mm512_loadu_si512(src + i + 128u);
            const __m512i p1_23 = _mm512_loadu_si512(src + i + 192u);
            const __m512i a0 = _mm512_shuffle_i64x2(p0_01, p1_01, 0x44);
            const __m512i a1 = _mm512_shuffle_i64x2(p0_01, p1_01, 0xEE);
            const __m512i a2 = _mm512_shuffle_i64x2(p0_23, p1_23, 0x44);
            const __m512i a3 = _mm512_shuffle_i64x2(p0_23, p1_23, 0xEE);
            __m512i r0, r1, r2, r3;
            mul32_const_512(a0, a1, a2, a3, m0_0, m0_1, m0_2, m1_0, m1_1, m1_2, m2_0, m2_1, m2_2, r0, r1, r2, r3);
            _mm512_storeu_si512(dst + i, _mm512_shuffle_i64x2(r0, r1, 0x44));
            _mm512_storeu_si512(dst + i + 64u, _mm512_shuffle_i64x2(r2, r3, 0x44));
            _mm512_storeu_si512(dst + i + 128u, _mm512_shuffle_i64x2(r0, r1, 0xEE));
            _mm512_storeu_si512(dst + i + 192u, _mm512_shuffle_i64x2(r2, r3, 0xEE));
        }
        if (i + 128u <= full_len) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
            const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
            __m256i r0, r1, r2, r3;
            mul32_const_256(a0, a1, a2, a3,
                            _mm512_castsi512_si256(m0_0), _mm512_castsi512_si256(m0_1), _mm512_castsi512_si256(m0_2),
                            _mm512_castsi512_si256(m1_0), _mm512_castsi512_si256(m1_1), _mm512_castsi512_si256(m1_2),
                            _mm512_castsi512_si256(m2_0), _mm512_castsi512_si256(m2_1), _mm512_castsi512_si256(m2_2),
                            r0, r1, r2, r3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), r1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), r2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), r3);
        }
    }

    if (full_len + 64u <= len) {
        gf32_scale_tail64_avx512(dst + full_len, src + full_len, sc, xor_acc);
    }
}

// In-lane 4x4 byte-plane transpose for 64 interleaved uint32_t (256B) in 4 ZMMs (0 cross-lane shuffles).
static CHEETAH_FORCE_INLINE void transpose4x4_u32_512(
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

static CHEETAH_FORCE_INLINE void untranspose4x4_u32_512(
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

static CHEETAH_FORCE_INLINE void transpose4x4_u32_256(
    __m256i& v0, __m256i& v1, __m256i& v2, __m256i& v3, __m256i shuf) noexcept {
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

static CHEETAH_FORCE_INLINE void untranspose4x4_u32_256(
    __m256i r0, __m256i r1, __m256i r2, __m256i r3, __m256i shuf,
    __m256i& o0, __m256i& o1, __m256i& o2, __m256i& o3) noexcept {
    const __m256i q0 = _mm256_unpacklo_epi32(r0, r1);
    const __m256i q1 = _mm256_unpackhi_epi32(r0, r1);
    const __m256i q2 = _mm256_unpacklo_epi32(r2, r3);
    const __m256i q3 = _mm256_unpackhi_epi32(r2, r3);
    o0 = _mm256_shuffle_epi8(_mm256_unpacklo_epi64(q0, q2), shuf);
    o1 = _mm256_shuffle_epi8(_mm256_unpackhi_epi64(q0, q2), shuf);
    o2 = _mm256_shuffle_epi8(_mm256_unpacklo_epi64(q1, q3), shuf);
    o3 = _mm256_shuffle_epi8(_mm256_unpackhi_epi64(q1, q3), shuf);
}

CHEETAH_NOINLINE void gf32_scale_interleaved_tail64_avx512(
    uint8_t* dp, const uint8_t* sp, const Scale32Consts& sc, bool xor_acc) noexcept {
    const __m128i shuf = _mm_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m128i s0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp)), shuf);
    const __m128i s1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16u)), shuf);
    const __m128i s2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32u)), shuf);
    const __m128i s3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48u)), shuf);
    const __m128i t0 = _mm_unpacklo_epi32(s0, s1);
    const __m128i t1 = _mm_unpackhi_epi32(s0, s1);
    const __m128i t2 = _mm_unpacklo_epi32(s2, s3);
    const __m128i t3 = _mm_unpackhi_epi32(s2, s3);
    const __m128i a0 = _mm_unpacklo_epi64(t0, t2);
    const __m128i a1 = _mm_unpackhi_epi64(t0, t2);
    const __m128i a2 = _mm_unpacklo_epi64(t1, t3);
    const __m128i a3 = _mm_unpackhi_epi64(t1, t3);

    __m128i r0, r1, r2, r3;
    mul32_const_128(
        a0, a1, a2, a3,
        gf256_mulmat_128(sc.m0_k0),
        gf256_mulmat_128(sc.m0_k1),
        gf256_mulmat_128(sc.m0_k2),
        gf256_mulmat_128(sc.m1_k0),
        gf256_mulmat_128(sc.m1_k1),
        gf256_mulmat_128(sc.m1_k2),
        gf256_mulmat_128(sc.m2_k0),
        gf256_mulmat_128(sc.m2_k1),
        gf256_mulmat_128(sc.m2_k2),
        r0, r1, r2, r3);

    const __m128i q0 = _mm_unpacklo_epi32(r0, r1);
    const __m128i q1 = _mm_unpackhi_epi32(r0, r1);
    const __m128i q2 = _mm_unpacklo_epi32(r2, r3);
    const __m128i q3 = _mm_unpackhi_epi32(r2, r3);
    __m128i o0 = _mm_shuffle_epi8(_mm_unpacklo_epi64(q0, q2), shuf);
    __m128i o1 = _mm_shuffle_epi8(_mm_unpackhi_epi64(q0, q2), shuf);
    __m128i o2 = _mm_shuffle_epi8(_mm_unpacklo_epi64(q1, q3), shuf);
    __m128i o3 = _mm_shuffle_epi8(_mm_unpackhi_epi64(q1, q3), shuf);
    if (xor_acc) {
        o0 = _mm_xor_si128(o0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp)));
        o1 = _mm_xor_si128(o1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + 16u)));
        o2 = _mm_xor_si128(o2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + 32u)));
        o3 = _mm_xor_si128(o3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + 48u)));
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp), o0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 16u), o1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 32u), o2);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 48u), o3);
}

CHEETAH_NOINLINE void scale_gf32_interleaved_avx512(uint8_t* dst,
                                                    const uint8_t* src,
                                                    size_t len,
                                                    uint32_t c,
                                                    uint8_t alpha,
                                                    uint16_t beta,
                                                    bool xor_acc) noexcept {
    if (c == 0u) {
        if (!xor_acc) std::memset(dst, 0, len);
        return;
    }
    if (c == 1u) {
        if (xor_acc) mem_xor_avx512(dst, src, len);
        else if (dst != src) std::memcpy(dst, src, len);
        return;
    }
    const uint16_t w_lo = static_cast<uint16_t>(c & 0xFFFFu);
    const uint16_t w_hi = static_cast<uint16_t>(c >> 16u);
    if (w_hi == 0u && (w_lo >> 8u) == 0u) {
        scale_gf8_avx512(dst, src, len, static_cast<uint8_t>(w_lo), xor_acc);
        return;
    }
    if (w_hi == 0u) {
        scale_gf16_avx512(dst, src, len, w_lo, alpha, false, xor_acc);
        return;
    }

    Scale32Consts sc{};
    fill_m16(w_lo, alpha, sc.m0_k0, sc.m0_k1, sc.m0_k2);
    fill_m16(s_gf16_mul(beta, w_hi, alpha), alpha, sc.m1_k0, sc.m1_k1, sc.m1_k2);
    fill_m16(static_cast<uint16_t>(w_lo ^ w_hi), alpha, sc.m2_k0, sc.m2_k1, sc.m2_k2);

    const __m512i shuf = u32_transpose_mask_512();
    const __m256i shuf256 = _mm512_castsi512_si256(shuf);
    const __m512i m0_0 = gf256_mulmat_512(sc.m0_k0);
    const __m512i m0_1 = gf256_mulmat_512(sc.m0_k1);
    const __m512i m0_2 = gf256_mulmat_512(sc.m0_k2);
    const __m512i m1_0 = gf256_mulmat_512(sc.m1_k0);
    const __m512i m1_1 = gf256_mulmat_512(sc.m1_k1);
    const __m512i m1_2 = gf256_mulmat_512(sc.m1_k2);
    const __m512i m2_0 = gf256_mulmat_512(sc.m2_k0);
    const __m512i m2_1 = gf256_mulmat_512(sc.m2_k1);
    const __m512i m2_2 = gf256_mulmat_512(sc.m2_k2);

    const size_t full_len = len & ~size_t{127u};
    size_t i = 0u;
    if (xor_acc) {
        for (; i + 256u <= full_len; i += 256u) {
            __m512i a0 = _mm512_loadu_si512(src + i);
            __m512i a1 = _mm512_loadu_si512(src + i + 64u);
            __m512i a2 = _mm512_loadu_si512(src + i + 128u);
            __m512i a3 = _mm512_loadu_si512(src + i + 192u);
            transpose4x4_u32_512(a0, a1, a2, a3, shuf);
            __m512i r0, r1, r2, r3, o0, o1, o2, o3;
            mul32_const_512(a0, a1, a2, a3, m0_0, m0_1, m0_2, m1_0, m1_1, m1_2, m2_0, m2_1, m2_2, r0, r1, r2, r3);
            untranspose4x4_u32_512(r0, r1, r2, r3, shuf, o0, o1, o2, o3);
            _mm512_storeu_si512(dst + i, _mm512_xor_si512(_mm512_loadu_si512(dst + i), o0));
            _mm512_storeu_si512(dst + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + i + 64u), o1));
            _mm512_storeu_si512(dst + i + 128u, _mm512_xor_si512(_mm512_loadu_si512(dst + i + 128u), o2));
            _mm512_storeu_si512(dst + i + 192u, _mm512_xor_si512(_mm512_loadu_si512(dst + i + 192u), o3));
        }
        if (i + 128u <= full_len) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
            __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
            transpose4x4_u32_256(a0, a1, a2, a3, shuf256);
            __m256i r0, r1, r2, r3, o0, o1, o2, o3;
            mul32_const_256(a0, a1, a2, a3,
                            _mm512_castsi512_si256(m0_0), _mm512_castsi512_si256(m0_1), _mm512_castsi512_si256(m0_2),
                            _mm512_castsi512_si256(m1_0), _mm512_castsi512_si256(m1_1), _mm512_castsi512_si256(m1_2),
                            _mm512_castsi512_si256(m2_0), _mm512_castsi512_si256(m2_1), _mm512_castsi512_si256(m2_2),
                            r0, r1, r2, r3);
            untranspose4x4_u32_256(r0, r1, r2, r3, shuf256, o0, o1, o2, o3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), o0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)), o1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 64u)), o2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 96u)), o3));
        }
    } else {
        for (; i + 256u <= full_len; i += 256u) {
            __m512i a0 = _mm512_loadu_si512(src + i);
            __m512i a1 = _mm512_loadu_si512(src + i + 64u);
            __m512i a2 = _mm512_loadu_si512(src + i + 128u);
            __m512i a3 = _mm512_loadu_si512(src + i + 192u);
            transpose4x4_u32_512(a0, a1, a2, a3, shuf);
            __m512i r0, r1, r2, r3, o0, o1, o2, o3;
            mul32_const_512(a0, a1, a2, a3, m0_0, m0_1, m0_2, m1_0, m1_1, m1_2, m2_0, m2_1, m2_2, r0, r1, r2, r3);
            untranspose4x4_u32_512(r0, r1, r2, r3, shuf, o0, o1, o2, o3);
            _mm512_storeu_si512(dst + i, o0);
            _mm512_storeu_si512(dst + i + 64u, o1);
            _mm512_storeu_si512(dst + i + 128u, o2);
            _mm512_storeu_si512(dst + i + 192u, o3);
        }
        if (i + 128u <= full_len) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
            __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
            transpose4x4_u32_256(a0, a1, a2, a3, shuf256);
            __m256i r0, r1, r2, r3, o0, o1, o2, o3;
            mul32_const_256(a0, a1, a2, a3,
                            _mm512_castsi512_si256(m0_0), _mm512_castsi512_si256(m0_1), _mm512_castsi512_si256(m0_2),
                            _mm512_castsi512_si256(m1_0), _mm512_castsi512_si256(m1_1), _mm512_castsi512_si256(m1_2),
                            _mm512_castsi512_si256(m2_0), _mm512_castsi512_si256(m2_1), _mm512_castsi512_si256(m2_2),
                            r0, r1, r2, r3);
            untranspose4x4_u32_256(r0, r1, r2, r3, shuf256, o0, o1, o2, o3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), o0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), o1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), o2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), o3);
        }
    }
    if (full_len + 64u <= len) {
        gf32_scale_interleaved_tail64_avx512(dst + full_len, src + full_len, sc, xor_acc);
    }
}

// ============================================================================
// 5. Elementwise Galois field polynomial evaluation products (512-bit ZMM)
// ============================================================================

CHEETAH_NOINLINE void pointwise_mul_gf8_avx512(uint8_t* __restrict dst,
                                               const uint8_t* __restrict src,
                                               size_t count) noexcept {
    size_t i = 0u;
    for (; i + 256u <= count; i += 256u) {
        const __m512i a0 = iso512(_mm512_loadu_si512(dst + i));
        const __m512i a1 = iso512(_mm512_loadu_si512(dst + i + 64u));
        const __m512i a2 = iso512(_mm512_loadu_si512(dst + i + 128u));
        const __m512i a3 = iso512(_mm512_loadu_si512(dst + i + 192u));
        const __m512i b0 = iso512(_mm512_loadu_si512(src + i));
        const __m512i b1 = iso512(_mm512_loadu_si512(src + i + 64u));
        const __m512i b2 = iso512(_mm512_loadu_si512(src + i + 128u));
        const __m512i b3 = iso512(_mm512_loadu_si512(src + i + 192u));
        _mm512_storeu_si512(dst + i, iso512(_mm512_gf2p8mul_epi8(a0, b0)));
        _mm512_storeu_si512(dst + i + 64u, iso512(_mm512_gf2p8mul_epi8(a1, b1)));
        _mm512_storeu_si512(dst + i + 128u, iso512(_mm512_gf2p8mul_epi8(a2, b2)));
        _mm512_storeu_si512(dst + i + 192u, iso512(_mm512_gf2p8mul_epi8(a3, b3)));
    }
    for (; i + 64u <= count; i += 64u) {
        _mm512_storeu_si512(dst + i, iso512(_mm512_gf2p8mul_epi8(
            iso512(_mm512_loadu_si512(dst + i)), iso512(_mm512_loadu_si512(src + i)))));
    }
    for (; i + 32u <= count; i += 32u) {
        const __m256i a = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)));
        const __m256i b = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), iso256(_mm256_gf2p8mul_epi8(a, b)));
    }
    if (i < count) {
        s_gf8_pw_tail(dst, src, i, count);
    }
}

CHEETAH_NOINLINE void pointwise_mul_gf16_avx512(uint16_t* __restrict dst,
                                                const uint16_t* __restrict src,
                                                size_t count,
                                                uint8_t alpha) noexcept {
    const __m512i shuf_de = gf16_deinterleave_mask_512();
    const __m512i shuf_re = gf16_reinterleave_mask_512();
    const __m512i valpha = _mm512_set1_epi8(static_cast<char>(t_iso(alpha)));

    size_t i = 0u;
    for (; i + 64u <= count; i += 64u) {
        auto* dp = reinterpret_cast<uint8_t*>(dst + i);
        const auto* sp = reinterpret_cast<const uint8_t*>(src + i);
        const __m512i ta0 = _mm512_shuffle_epi8(_mm512_loadu_si512(dp), shuf_de);
        const __m512i ta1 = _mm512_shuffle_epi8(_mm512_loadu_si512(dp + 64u), shuf_de);
        const __m512i a0 = iso512(_mm512_unpacklo_epi64(ta0, ta1));
        const __m512i a1 = iso512(_mm512_unpackhi_epi64(ta0, ta1));

        const __m512i tb0 = _mm512_shuffle_epi8(_mm512_loadu_si512(sp), shuf_de);
        const __m512i tb1 = _mm512_shuffle_epi8(_mm512_loadu_si512(sp + 64u), shuf_de);
        const __m512i b0 = iso512(_mm512_unpacklo_epi64(tb0, tb1));
        const __m512i b1 = iso512(_mm512_unpackhi_epi64(tb0, tb1));

        const __m512i p0 = _mm512_gf2p8mul_epi8(a0, b0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(_mm512_gf2p8mul_epi8(a1, b1), valpha);
        const __m512i p2 = _mm512_gf2p8mul_epi8(
            _mm512_xor_si512(a0, a1), _mm512_xor_si512(b0, b1));
        const __m512i r0 = iso512(_mm512_xor_si512(p0, p1));
        const __m512i r1 = iso512(_mm512_xor_si512(p0, p2));

        _mm512_storeu_si512(dp, _mm512_shuffle_epi8(_mm512_unpacklo_epi64(r0, r1), shuf_re));
        _mm512_storeu_si512(dp + 64u, _mm512_shuffle_epi8(_mm512_unpackhi_epi64(r0, r1), shuf_re));
    }
    if (i + 32u <= count) {
        const __m256i shuf_de256 = _mm512_castsi512_si256(shuf_de);
        const __m256i shuf_re256 = _mm512_castsi512_si256(shuf_re);
        const __m256i valpha256 = _mm512_castsi512_si256(valpha);
        auto* dp = reinterpret_cast<__m256i*>(dst + i);
        const auto* sp = reinterpret_cast<const __m256i*>(src + i);
        const __m256i ta0 = _mm256_shuffle_epi8(_mm256_loadu_si256(dp), shuf_de256);
        const __m256i ta1 = _mm256_shuffle_epi8(_mm256_loadu_si256(dp + 1), shuf_de256);
        const __m256i a0 = iso256(_mm256_unpacklo_epi64(ta0, ta1));
        const __m256i a1 = iso256(_mm256_unpackhi_epi64(ta0, ta1));

        const __m256i tb0 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp), shuf_de256);
        const __m256i tb1 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp + 1), shuf_de256);
        const __m256i b0 = iso256(_mm256_unpacklo_epi64(tb0, tb1));
        const __m256i b1 = iso256(_mm256_unpackhi_epi64(tb0, tb1));

        const __m256i p0 = _mm256_gf2p8mul_epi8(a0, b0);
        const __m256i p1 = _mm256_gf2p8mul_epi8(_mm256_gf2p8mul_epi8(a1, b1), valpha256);
        const __m256i p2 = _mm256_gf2p8mul_epi8(
            _mm256_xor_si256(a0, a1), _mm256_xor_si256(b0, b1));
        const __m256i r0 = iso256(_mm256_xor_si256(p0, p1));
        const __m256i r1 = iso256(_mm256_xor_si256(p0, p2));

        _mm256_storeu_si256(dp, _mm256_shuffle_epi8(_mm256_unpacklo_epi64(r0, r1), shuf_re256));
        _mm256_storeu_si256(dp + 1, _mm256_shuffle_epi8(_mm256_unpackhi_epi64(r0, r1), shuf_re256));
        i += 32u;
    }
    if (i < count) {
        s_gf16_pw_tail(dst, src, i, count, alpha);
    }
}

static CHEETAH_FORCE_INLINE void mul16_dyn_512(
    __m512i a0, __m512i a1, __m512i b0, __m512i b1, __m512i valpha,
    __m512i& o0, __m512i& o1) noexcept {
    const __m512i p0 = _mm512_gf2p8mul_epi8(a0, b0);
    const __m512i p1 = _mm512_gf2p8mul_epi8(_mm512_gf2p8mul_epi8(a1, b1), valpha);
    const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, a1), _mm512_xor_si512(b0, b1));
    o0 = _mm512_xor_si512(p0, p1);
    o1 = _mm512_xor_si512(p0, p2);
}

static CHEETAH_FORCE_INLINE void mul16_dyn_256(
    __m256i a0, __m256i a1, __m256i b0, __m256i b1, __m256i valpha,
    __m256i& o0, __m256i& o1) noexcept {
    const __m256i p0 = _mm256_gf2p8mul_epi8(a0, b0);
    const __m256i p1 = _mm256_gf2p8mul_epi8(_mm256_gf2p8mul_epi8(a1, b1), valpha);
    const __m256i p2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(a0, a1), _mm256_xor_si256(b0, b1));
    o0 = _mm256_xor_si256(p0, p1);
    o1 = _mm256_xor_si256(p0, p2);
}

CHEETAH_NOINLINE void pointwise_mul_gf32_avx512(uint32_t* __restrict dst,
                                                const uint32_t* __restrict src,
                                                size_t count,
                                                uint8_t alpha,
                                                uint16_t beta) noexcept {
    uint8_t bk0 = 0u, bk1 = 0u, bk2 = 0u;
    fill_m16(beta, alpha, bk0, bk1, bk2);
    const __m512i valpha = _mm512_set1_epi8(static_cast<char>(t_iso(alpha)));
    const __m512i vbk0 = _mm512_set1_epi8(static_cast<char>(t_iso(bk0)));
    const __m512i vbk1 = _mm512_set1_epi8(static_cast<char>(t_iso(bk1)));
    const __m512i vbk2 = _mm512_set1_epi8(static_cast<char>(t_iso(bk2)));
    const __m512i shuf = u32_transpose_mask_512();

    size_t i = 0u;
    for (; i + 64u <= count; i += 64u) {
        auto* pa = reinterpret_cast<uint8_t*>(dst + i);
        const auto* pb = reinterpret_cast<const uint8_t*>(src + i);

        __m512i a0 = _mm512_loadu_si512(pa);
        __m512i a1 = _mm512_loadu_si512(pa + 64u);
        __m512i a2 = _mm512_loadu_si512(pa + 128u);
        __m512i a3 = _mm512_loadu_si512(pa + 192u);
        transpose4x4_u32_512(a0, a1, a2, a3, shuf);
        a0 = iso512(a0);
        a1 = iso512(a1);
        a2 = iso512(a2);
        a3 = iso512(a3);

        __m512i b0 = _mm512_loadu_si512(pb);
        __m512i b1 = _mm512_loadu_si512(pb + 64u);
        __m512i b2 = _mm512_loadu_si512(pb + 128u);
        __m512i b3 = _mm512_loadu_si512(pb + 192u);
        transpose4x4_u32_512(b0, b1, b2, b3, shuf);
        b0 = iso512(b0);
        b1 = iso512(b1);
        b2 = iso512(b2);
        b3 = iso512(b3);

        __m512i p0_lo, p0_hi, t_lo, t_hi, p2_lo, p2_hi;
        mul16_dyn_512(a0, a1, b0, b1, valpha, p0_lo, p0_hi);
        mul16_dyn_512(a2, a3, b2, b3, valpha, t_lo, t_hi);
        mul16_dyn_512(_mm512_xor_si512(a0, a2), _mm512_xor_si512(a1, a3),
                      _mm512_xor_si512(b0, b2), _mm512_xor_si512(b1, b3),
                      valpha, p2_lo, p2_hi);

        const __m512i bp0 = _mm512_gf2p8mul_epi8(t_lo, vbk0);
        const __m512i bp1 = _mm512_gf2p8mul_epi8(t_hi, vbk1);
        const __m512i bp2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(t_lo, t_hi), vbk2);

        const __m512i r0 = iso512(_mm512_ternarylogic_epi32(p0_lo, bp0, bp1, 0x96));
        const __m512i r1 = iso512(_mm512_ternarylogic_epi32(p0_hi, bp0, bp2, 0x96));
        const __m512i r2 = iso512(_mm512_xor_si512(p0_lo, p2_lo));
        const __m512i r3 = iso512(_mm512_xor_si512(p0_hi, p2_hi));

        __m512i o0, o1, o2, o3;
        untranspose4x4_u32_512(r0, r1, r2, r3, shuf, o0, o1, o2, o3);
        _mm512_storeu_si512(pa, o0);
        _mm512_storeu_si512(pa + 64u, o1);
        _mm512_storeu_si512(pa + 128u, o2);
        _mm512_storeu_si512(pa + 192u, o3);
    }
    if (i + 32u <= count) {
        const __m256i shuf256 = _mm512_castsi512_si256(shuf);
        const __m256i valpha256 = _mm512_castsi512_si256(valpha);
        const __m256i vbk0_256 = _mm512_castsi512_si256(vbk0);
        const __m256i vbk1_256 = _mm512_castsi512_si256(vbk1);
        const __m256i vbk2_256 = _mm512_castsi512_si256(vbk2);
        auto* pa = reinterpret_cast<__m256i*>(dst + i);
        const auto* pb = reinterpret_cast<const __m256i*>(src + i);

        __m256i a0 = _mm256_loadu_si256(pa);
        __m256i a1 = _mm256_loadu_si256(pa + 1);
        __m256i a2 = _mm256_loadu_si256(pa + 2);
        __m256i a3 = _mm256_loadu_si256(pa + 3);
        transpose4x4_u32_256(a0, a1, a2, a3, shuf256);
        a0 = iso256(a0);
        a1 = iso256(a1);
        a2 = iso256(a2);
        a3 = iso256(a3);

        __m256i b0 = _mm256_loadu_si256(pb);
        __m256i b1 = _mm256_loadu_si256(pb + 1);
        __m256i b2 = _mm256_loadu_si256(pb + 2);
        __m256i b3 = _mm256_loadu_si256(pb + 3);
        transpose4x4_u32_256(b0, b1, b2, b3, shuf256);
        b0 = iso256(b0);
        b1 = iso256(b1);
        b2 = iso256(b2);
        b3 = iso256(b3);

        __m256i p0_lo, p0_hi, t_lo, t_hi, p2_lo, p2_hi;
        mul16_dyn_256(a0, a1, b0, b1, valpha256, p0_lo, p0_hi);
        mul16_dyn_256(a2, a3, b2, b3, valpha256, t_lo, t_hi);
        mul16_dyn_256(_mm256_xor_si256(a0, a2), _mm256_xor_si256(a1, a3),
                      _mm256_xor_si256(b0, b2), _mm256_xor_si256(b1, b3),
                      valpha256, p2_lo, p2_hi);

        const __m256i bp0 = _mm256_gf2p8mul_epi8(t_lo, vbk0_256);
        const __m256i bp1 = _mm256_gf2p8mul_epi8(t_hi, vbk1_256);
        const __m256i bp2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(t_lo, t_hi), vbk2_256);

        const __m256i r0 = iso256(_mm256_ternarylogic_epi32(p0_lo, bp0, bp1, 0x96));
        const __m256i r1 = iso256(_mm256_ternarylogic_epi32(p0_hi, bp0, bp2, 0x96));
        const __m256i r2 = iso256(_mm256_xor_si256(p0_lo, p2_lo));
        const __m256i r3 = iso256(_mm256_xor_si256(p0_hi, p2_hi));

        __m256i o0, o1, o2, o3;
        untranspose4x4_u32_256(r0, r1, r2, r3, shuf256, o0, o1, o2, o3);
        _mm256_storeu_si256(pa, o0);
        _mm256_storeu_si256(pa + 1, o1);
        _mm256_storeu_si256(pa + 2, o2);
        _mm256_storeu_si256(pa + 3, o3);
        i += 32u;
    }
    if (i < count) {
        s_gf32_pw_tail(dst, src, i, count, alpha, beta);
    }
}

// ============================================================================
// 6. Fused read-only scale-XOR-compare-OR reductions (C-4a, 512-bit ZMM + GFNI)
// ============================================================================

CHEETAH_NOINLINE uint32_t scale_xor_cmp_gf8_avx512(const uint8_t* src,
                                                   const uint8_t* cmp,
                                                   size_t len,
                                                   uint8_t c) noexcept {
    if (c == 0u) return static_cast<uint32_t>(or_reduce_avx512(cmp, len));
    if (c == 1u) return static_cast<uint32_t>(xor_cmp_or_reduce_avx512(src, cmp, len));

    const __m512i vc = gf256_mulmat_512(c);
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    __m512i acc2 = _mm512_setzero_si512();
    __m512i acc3 = _mm512_setzero_si512();
    size_t i = 0u;
    for (; i + 256u <= len; i += 256u) {
        const __m512i p0 = gf256_mul_m512(_mm512_loadu_si512(src + i), vc);
        const __m512i p1 = gf256_mul_m512(_mm512_loadu_si512(src + i + 64u), vc);
        const __m512i p2 = gf256_mul_m512(_mm512_loadu_si512(src + i + 128u), vc);
        const __m512i p3 = gf256_mul_m512(_mm512_loadu_si512(src + i + 192u), vc);
        acc0 = _mm512_ternarylogic_epi32(acc0, p0, _mm512_loadu_si512(cmp + i), 0xF6);
        acc1 = _mm512_ternarylogic_epi32(acc1, p1, _mm512_loadu_si512(cmp + i + 64u), 0xF6);
        acc2 = _mm512_ternarylogic_epi32(acc2, p2, _mm512_loadu_si512(cmp + i + 128u), 0xF6);
        acc3 = _mm512_ternarylogic_epi32(acc3, p3, _mm512_loadu_si512(cmp + i + 192u), 0xF6);
    }
    for (; i + 64u <= len; i += 64u) {
        const __m512i p0 = gf256_mul_m512(_mm512_loadu_si512(src + i), vc);
        acc0 = _mm512_ternarylogic_epi32(acc0, p0, _mm512_loadu_si512(cmp + i), 0xF6);
    }
    const __m512i az = _mm512_or_si512(_mm512_ternarylogic_epi32(acc0, acc1, acc2, 0xFE), acc3);
    __m256i acc256 = _mm256_or_si256(_mm512_castsi512_si256(az), _mm512_extracti64x4_epi64(az, 1));
    const __m256i vc256 = _mm512_castsi512_si256(vc);
    for (; i + 32u <= len; i += 32u) {
        const __m256i p0 = gf256_mul_m256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), vc256);
        acc256 = _mm256_ternarylogic_epi32(
            acc256, p0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i)), 0xF6);
    }
    uint32_t acc = static_cast<uint32_t>(h_or_u8_256(acc256));
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
    for (; i < len; ++i) {
        acc |= static_cast<uint32_t>(static_cast<uint8_t>(s_gf8_mul(src[i], c) ^ cmp[i]));
    }
    return acc;
}

CHEETAH_NOINLINE uint32_t scale_xor_cmp_gf16_avx512(const uint8_t* src,
                                                    const uint8_t* cmp,
                                                    size_t len,
                                                    uint16_t c,
                                                    uint8_t alpha,
                                                    bool planar_altmap) noexcept {
    if (c == 0u) return static_cast<uint32_t>(or_reduce_avx512(cmp, len));
    if (c == 1u) return static_cast<uint32_t>(xor_cmp_or_reduce_avx512(src, cmp, len));
    const uint8_t w0 = static_cast<uint8_t>(c & 0xFFu);
    const uint8_t w1 = static_cast<uint8_t>(c >> 8u);
    if (w1 == 0u) return scale_xor_cmp_gf8_avx512(src, cmp, len, w0);

    const __m512i vk0 = gf256_mulmat_512(w0);
    const __m512i vk1 = gf256_mulmat_512(s_gf8_mul(alpha, w1));
    const __m512i vk2 = gf256_mulmat_512(static_cast<uint8_t>(w0 ^ w1));
    const __m256i vk0_256 = _mm512_castsi512_si256(vk0);
    const __m256i vk1_256 = _mm512_castsi512_si256(vk1);
    const __m256i vk2_256 = _mm512_castsi512_si256(vk2);

    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    size_t i = 0u;

    if (planar_altmap) {
        for (; i + 128u <= len; i += 128u) {
            const __m512i z0 = _mm512_loadu_si512(src + i);
            const __m512i z1 = _mm512_loadu_si512(src + i + 64u);
            const __m512i a0 = _mm512_shuffle_i64x2(z0, z1, 0x44);
            const __m512i a1 = _mm512_shuffle_i64x2(z0, z1, 0xEE);
            const __m512i p0 = gf256_mul_m512(a0, vk0);
            const __m512i rlo = _mm512_xor_si512(p0, gf256_mul_m512(a1, vk1));
            const __m512i rhi = _mm512_xor_si512(p0, gf256_mul_m512(_mm512_xor_si512(a0, a1), vk2));
            const __m512i o0 = _mm512_shuffle_i64x2(rlo, rhi, 0x44);
            const __m512i o1 = _mm512_shuffle_i64x2(rlo, rhi, 0xEE);
            acc0 = _mm512_ternarylogic_epi32(acc0, o0, _mm512_loadu_si512(cmp + i), 0xF6);
            acc1 = _mm512_ternarylogic_epi32(acc1, o1, _mm512_loadu_si512(cmp + i + 64u), 0xF6);
        }
        const __m512i az = _mm512_or_si512(acc0, acc1);
        __m256i acc256 = _mm256_or_si256(_mm512_castsi512_si256(az), _mm512_extracti64x4_epi64(az, 1));
        if (i + 64u <= len) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i p0 = gf256_mul_m256(a0, vk0_256);
            const __m256i rlo = _mm256_xor_si256(p0, gf256_mul_m256(a1, vk1_256));
            const __m256i rhi = _mm256_xor_si256(
                p0, gf256_mul_m256(_mm256_xor_si256(a0, a1), vk2_256));
            acc256 = _mm256_ternarylogic_epi32(
                acc256, rlo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i)), 0xF6);
            acc256 = _mm256_ternarylogic_epi32(
                acc256, rhi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 32u)),
                0xF6);
        }
        return static_cast<uint32_t>(h_or_u8_256(acc256));
    }

    const __m512i shuf_de = gf16_deinterleave_mask_512();
    const __m512i shuf_re = gf16_reinterleave_mask_512();
    const __m256i shuf_de256 = _mm512_castsi512_si256(shuf_de);
    const __m256i shuf_re256 = _mm512_castsi512_si256(shuf_re);
    for (; i + 128u <= len; i += 128u) {
        const __m512i t0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i), shuf_de);
        const __m512i t1 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i + 64u), shuf_de);
        const __m512i a0 = _mm512_unpacklo_epi64(t0, t1);
        const __m512i a1 = _mm512_unpackhi_epi64(t0, t1);
        const __m512i p0 = gf256_mul_m512(a0, vk0);
        const __m512i rlo = _mm512_xor_si512(p0, gf256_mul_m512(a1, vk1));
        const __m512i rhi = _mm512_xor_si512(p0, gf256_mul_m512(_mm512_xor_si512(a0, a1), vk2));
        const __m512i o0 = _mm512_shuffle_epi8(_mm512_unpacklo_epi64(rlo, rhi), shuf_re);
        const __m512i o1 = _mm512_shuffle_epi8(_mm512_unpackhi_epi64(rlo, rhi), shuf_re);
        acc0 = _mm512_ternarylogic_epi32(acc0, o0, _mm512_loadu_si512(cmp + i), 0xF6);
        acc1 = _mm512_ternarylogic_epi32(acc1, o1, _mm512_loadu_si512(cmp + i + 64u), 0xF6);
    }
    const __m512i az = _mm512_or_si512(acc0, acc1);
    __m256i acc256 = _mm256_or_si256(_mm512_castsi512_si256(az), _mm512_extracti64x4_epi64(az, 1));
    if (i + 64u <= len) {
        const __m256i t0 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), shuf_de256);
        const __m256i t1 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), shuf_de256);
        const __m256i a0 = _mm256_unpacklo_epi64(t0, t1);
        const __m256i a1 = _mm256_unpackhi_epi64(t0, t1);
        const __m256i p0 = gf256_mul_m256(a0, vk0_256);
        const __m256i rlo = _mm256_xor_si256(p0, gf256_mul_m256(a1, vk1_256));
        const __m256i rhi = _mm256_xor_si256(
            p0, gf256_mul_m256(_mm256_xor_si256(a0, a1), vk2_256));
        const __m256i o0 = _mm256_shuffle_epi8(_mm256_unpacklo_epi64(rlo, rhi), shuf_re256);
        const __m256i o1 = _mm256_shuffle_epi8(_mm256_unpackhi_epi64(rlo, rhi), shuf_re256);
        acc256 = _mm256_ternarylogic_epi32(
            acc256, o0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i)), 0xF6);
        acc256 = _mm256_ternarylogic_epi32(
            acc256, o1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 32u)), 0xF6);
    }
    return static_cast<uint32_t>(h_or_u8_256(acc256));
}

CHEETAH_NOINLINE uint32_t gf32_scale_xor_cmp_tail64_avx512(
    const uint8_t* sp, const uint8_t* cp_buf, const Scale32Consts& sc) noexcept {
    const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp));
    const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16u));
    const __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32u));
    const __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48u));
    __m128i r0, r1, r2, r3;
    mul32_const_128(
        a0, a1, a2, a3,
        gf256_mulmat_128(sc.m0_k0),
        gf256_mulmat_128(sc.m0_k1),
        gf256_mulmat_128(sc.m0_k2),
        gf256_mulmat_128(sc.m1_k0),
        gf256_mulmat_128(sc.m1_k1),
        gf256_mulmat_128(sc.m1_k2),
        gf256_mulmat_128(sc.m2_k0),
        gf256_mulmat_128(sc.m2_k1),
        gf256_mulmat_128(sc.m2_k2),
        r0, r1, r2, r3);
    const __m128i d0 = _mm_xor_si128(r0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp_buf)));
    const __m128i d1 = _mm_xor_si128(r1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp_buf + 16u)));
    const __m128i d2 = _mm_xor_si128(r2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp_buf + 32u)));
    const __m128i d3 = _mm_xor_si128(r3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp_buf + 48u)));
    return static_cast<uint32_t>(h_or_u8_128(_mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3))));
}

CHEETAH_NOINLINE uint32_t scale_xor_cmp_gf32_avx512(const uint8_t* src,
                                                    const uint8_t* cmp,
                                                    size_t len,
                                                    uint32_t c,
                                                    uint8_t alpha,
                                                    uint16_t beta) noexcept {
    if (c == 0u) return static_cast<uint32_t>(or_reduce_avx512(cmp, len));
    if (c == 1u) return static_cast<uint32_t>(xor_cmp_or_reduce_avx512(src, cmp, len));
    const uint16_t w_lo = static_cast<uint16_t>(c & 0xFFFFu);
    const uint16_t w_hi = static_cast<uint16_t>(c >> 16u);
    if (w_hi == 0u && (w_lo >> 8u) == 0u) {
        return scale_xor_cmp_gf8_avx512(src, cmp, len, static_cast<uint8_t>(w_lo));
    }

    Scale32Consts sc{};
    fill_m16(w_lo, alpha, sc.m0_k0, sc.m0_k1, sc.m0_k2);
    fill_m16(s_gf16_mul(beta, w_hi, alpha), alpha, sc.m1_k0, sc.m1_k1, sc.m1_k2);
    fill_m16(static_cast<uint16_t>(w_lo ^ w_hi), alpha, sc.m2_k0, sc.m2_k1, sc.m2_k2);

    const size_t full_len = len & ~size_t{127u};
    uint32_t acc_u32 = 0u;
    if (w_hi == 0u) {
        if (full_len > 0u) {
            acc_u32 = scale_xor_cmp_gf16_avx512(src, cmp, full_len, w_lo, alpha, true);
        }
    } else {
        const __m512i m0_0 = gf256_mulmat_512(sc.m0_k0);
        const __m512i m0_1 = gf256_mulmat_512(sc.m0_k1);
        const __m512i m0_2 = gf256_mulmat_512(sc.m0_k2);
        const __m512i m1_0 = gf256_mulmat_512(sc.m1_k0);
        const __m512i m1_1 = gf256_mulmat_512(sc.m1_k1);
        const __m512i m1_2 = gf256_mulmat_512(sc.m1_k2);
        const __m512i m2_0 = gf256_mulmat_512(sc.m2_k0);
        const __m512i m2_1 = gf256_mulmat_512(sc.m2_k1);
        const __m512i m2_2 = gf256_mulmat_512(sc.m2_k2);

        __m512i acc0 = _mm512_setzero_si512();
        __m512i acc1 = _mm512_setzero_si512();
        size_t i = 0u;
        for (; i + 256u <= full_len; i += 256u) {
            const __m512i p0_01 = _mm512_loadu_si512(src + i);
            const __m512i p0_23 = _mm512_loadu_si512(src + i + 64u);
            const __m512i p1_01 = _mm512_loadu_si512(src + i + 128u);
            const __m512i p1_23 = _mm512_loadu_si512(src + i + 192u);
            const __m512i a0 = _mm512_shuffle_i64x2(p0_01, p1_01, 0x44);
            const __m512i a1 = _mm512_shuffle_i64x2(p0_01, p1_01, 0xEE);
            const __m512i a2 = _mm512_shuffle_i64x2(p0_23, p1_23, 0x44);
            const __m512i a3 = _mm512_shuffle_i64x2(p0_23, p1_23, 0xEE);
            __m512i r0, r1, r2, r3;
            mul32_const_512(a0, a1, a2, a3, m0_0, m0_1, m0_2, m1_0, m1_1, m1_2, m2_0, m2_1, m2_2,
                            r0, r1, r2, r3);
            acc0 = _mm512_ternarylogic_epi32(
                acc0, _mm512_shuffle_i64x2(r0, r1, 0x44), _mm512_loadu_si512(cmp + i), 0xF6);
            acc1 = _mm512_ternarylogic_epi32(
                acc1, _mm512_shuffle_i64x2(r2, r3, 0x44), _mm512_loadu_si512(cmp + i + 64u), 0xF6);
            acc0 = _mm512_ternarylogic_epi32(
                acc0, _mm512_shuffle_i64x2(r0, r1, 0xEE), _mm512_loadu_si512(cmp + i + 128u), 0xF6);
            acc1 = _mm512_ternarylogic_epi32(
                acc1, _mm512_shuffle_i64x2(r2, r3, 0xEE), _mm512_loadu_si512(cmp + i + 192u), 0xF6);
        }
        const __m512i az = _mm512_or_si512(acc0, acc1);
        __m256i acc256 = _mm256_or_si256(_mm512_castsi512_si256(az), _mm512_extracti64x4_epi64(az, 1));
        if (i + 128u <= full_len) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
            const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
            __m256i r0, r1, r2, r3;
            mul32_const_256(
                a0, a1, a2, a3,
                _mm512_castsi512_si256(m0_0), _mm512_castsi512_si256(m0_1), _mm512_castsi512_si256(m0_2),
                _mm512_castsi512_si256(m1_0), _mm512_castsi512_si256(m1_1), _mm512_castsi512_si256(m1_2),
                _mm512_castsi512_si256(m2_0), _mm512_castsi512_si256(m2_1), _mm512_castsi512_si256(m2_2),
                r0, r1, r2, r3);
            acc256 = _mm256_ternarylogic_epi32(
                acc256, r0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i)), 0xF6);
            acc256 = _mm256_ternarylogic_epi32(
                acc256, r1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 32u)), 0xF6);
            acc256 = _mm256_ternarylogic_epi32(
                acc256, r2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 64u)), 0xF6);
            acc256 = _mm256_ternarylogic_epi32(
                acc256, r3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 96u)), 0xF6);
        }
        acc_u32 = static_cast<uint32_t>(h_or_u8_256(acc256));
    }

    if (full_len + 64u <= len) {
        acc_u32 |= gf32_scale_xor_cmp_tail64_avx512(src + full_len, cmp + full_len, sc);
    }
    return acc_u32;
}

// ============================================================================
// 7. Wave-3 CH-5 SIMD accelerators (Chien GF8, batched proj weights, BM, NW-3)
// ============================================================================

static CHEETAH_FORCE_INLINE uint8_t xor_bytes_u64(uint64_t w) noexcept {
    w ^= (w >> 32u);
    w ^= (w >> 16u);
    w ^= (w >> 8u);
    return static_cast<uint8_t>(w & 0xFFu);
}

CHEETAH_NOINLINE_NOVEC uint16_t s_gf16_bm_dot_tail(
    const uint16_t* a, const uint16_t* b, size_t i, size_t n, uint8_t alpha) noexcept {
    uint16_t r = 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (; i < n; ++i) r = static_cast<uint16_t>(r ^ s_gf16_mul(a[i], b[i], alpha));
    return r;
}

CHEETAH_NOINLINE_NOVEC void s_gf16_bm_axpy_tail(
    uint16_t* dst, const uint16_t* src, size_t i, size_t n, uint16_t coef, uint8_t alpha) noexcept {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (; i < n; ++i) dst[i] = static_cast<uint16_t>(dst[i] ^ s_gf16_mul(src[i], coef, alpha));
}

alignas(64) static constexpr uint8_t kAllGF8Elems[256] = {
      0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,  14,  15,
     16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,  31,
     32,  33,  34,  35,  36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  46,  47,
     48,  49,  50,  51,  52,  53,  54,  55,  56,  57,  58,  59,  60,  61,  62,  63,
     64,  65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,  77,  78,  79,
     80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,
     96,  97,  98,  99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
    112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
    128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143,
    144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159,
    160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175,
    176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191,
    192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207,
    208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223,
    224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239,
    240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255,
};

CHEETAH_NOINLINE void eval_poly_gf8_256_avx512(const uint8_t* coeffs,
                                               size_t len,
                                               uint64_t root_bits[4]) noexcept {
    if (len == 0u) {
        root_bits[0] = ~uint64_t{0u};
        root_bits[1] = ~uint64_t{0u};
        root_bits[2] = ~uint64_t{0u};
        root_bits[3] = ~uint64_t{0u};
        return;
    }
    const __m512i x0 = iso512(_mm512_load_si512(kAllGF8Elems));
    const __m512i x1 = iso512(_mm512_load_si512(kAllGF8Elems + 64u));
    const __m512i x2 = iso512(_mm512_load_si512(kAllGF8Elems + 128u));
    const __m512i x3 = iso512(_mm512_load_si512(kAllGF8Elems + 192u));
    __m512i a0 = _mm512_set1_epi8(static_cast<char>(t_iso(coeffs[len - 1u])));
    __m512i a1 = a0;
    __m512i a2 = a0;
    __m512i a3 = a0;
    for (size_t j = len - 1u; j-- > 0u;) {
        const __m512i c = _mm512_set1_epi8(static_cast<char>(t_iso(coeffs[j])));
        a0 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(a0, x0), c);
        a1 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(a1, x1), c);
        a2 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(a2, x2), c);
        a3 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(a3, x3), c);
    }
    const __m512i z = _mm512_setzero_si512();
    root_bits[0] = static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(a0, z));
    root_bits[1] = static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(a1, z));
    root_bits[2] = static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(a2, z));
    root_bits[3] = static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(a3, z));
}

CHEETAH_NOINLINE void fill_proj_weights_gf8_avx512(uint8_t* __restrict dst,
                                                   const uint8_t* __restrict lam_pkt64,
                                                   const uint8_t* __restrict mus,
                                                   size_t n_pkts) noexcept {
    const __m512i lam = _mm512_loadu_si512(lam_pkt64);
    size_t k = 0u;
    for (; k + 4u <= n_pkts; k += 4u) {
        const __m512i m0 = gf256_mulmat_512(mus[k]);
        const __m512i m1 = gf256_mulmat_512(mus[k + 1u]);
        const __m512i m2 = gf256_mulmat_512(mus[k + 2u]);
        const __m512i m3 = gf256_mulmat_512(mus[k + 3u]);
        _mm512_storeu_si512(dst + k * 64u, gf256_mul_m512(lam, m0));
        _mm512_storeu_si512(dst + (k + 1u) * 64u, gf256_mul_m512(lam, m1));
        _mm512_storeu_si512(dst + (k + 2u) * 64u, gf256_mul_m512(lam, m2));
        _mm512_storeu_si512(dst + (k + 3u) * 64u, gf256_mul_m512(lam, m3));
    }
    for (; k < n_pkts; ++k) {
        const __m512i m0 = gf256_mulmat_512(mus[k]);
        _mm512_storeu_si512(dst + k * 64u, gf256_mul_m512(lam, m0));
    }
}

CHEETAH_NOINLINE void fill_proj_weights_gf16_avx512(uint8_t* __restrict dst,
                                                    const uint8_t* __restrict lam_pkt64,
                                                    const uint16_t* __restrict mus,
                                                    size_t n_pkts,
                                                    uint8_t alpha,
                                                    bool planar_altmap) noexcept {
    if (planar_altmap) {
        const __m256i a0_256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lam_pkt64));
        const __m256i a1_256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lam_pkt64 + 32u));
        const __m256i asum_256 = _mm256_xor_si256(a0_256, a1_256);
        const __m512i a0_512 = _mm512_broadcast_i64x4(a0_256);
        const __m512i a1_512 = _mm512_broadcast_i64x4(a1_256);
        const __m512i asum_512 = _mm512_broadcast_i64x4(asum_256);
        size_t k = 0u;
        for (; k + 2u <= n_pkts; k += 2u) {
            const uint16_t mu0 = mus[k];
            const uint16_t mu1 = mus[k + 1u];
            const uint8_t w0a = static_cast<uint8_t>(mu0 & 0xFFu), w1a = static_cast<uint8_t>(mu0 >> 8u);
            const uint8_t w0b = static_cast<uint8_t>(mu1 & 0xFFu), w1b = static_cast<uint8_t>(mu1 >> 8u);
            const __m512i vk0 = _mm512_inserti64x4(
                _mm512_castsi256_si512(gf256_mulmat_256(w0a)),
                gf256_mulmat_256(w0b), 1);
            const __m512i vk1 = _mm512_inserti64x4(
                _mm512_castsi256_si512(gf256_mulmat_256(s_gf8_mul(alpha, w1a))),
                gf256_mulmat_256(s_gf8_mul(alpha, w1b)), 1);
            const __m512i vk2 = _mm512_inserti64x4(
                _mm512_castsi256_si512(gf256_mulmat_256(static_cast<uint8_t>(w0a ^ w1a))),
                gf256_mulmat_256(static_cast<uint8_t>(w0b ^ w1b)), 1);
            const __m512i p0 = gf256_mul_m512(a0_512, vk0);
            const __m512i rlo = _mm512_xor_si512(p0, gf256_mul_m512(a1_512, vk1));
            const __m512i rhi = _mm512_xor_si512(p0, gf256_mul_m512(asum_512, vk2));
            _mm512_storeu_si512(dst + k * 64u, _mm512_shuffle_i64x2(rlo, rhi, 0x44));
            _mm512_storeu_si512(dst + (k + 1u) * 64u, _mm512_shuffle_i64x2(rlo, rhi, 0xEE));
        }
        if (k < n_pkts) {
            const uint16_t mu = mus[k];
            const uint8_t w0 = static_cast<uint8_t>(mu & 0xFFu);
            const uint8_t w1 = static_cast<uint8_t>(mu >> 8u);
            const __m256i p0 = gf256_mul_m256(a0_256, gf256_mulmat_256(w0));
            const __m256i rlo = _mm256_xor_si256(
                p0, gf256_mul_m256(a1_256, gf256_mulmat_256(s_gf8_mul(alpha, w1))));
            const __m256i rhi = _mm256_xor_si256(
                p0, gf256_mul_m256(asum_256, gf256_mulmat_256(static_cast<uint8_t>(w0 ^ w1))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k * 64u), rlo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k * 64u + 32u), rhi);
        }
        return;
    }
    const __m512i shuf_de512 = gf16_deinterleave_mask_512();
    const __m512i shuf_re512 = gf16_reinterleave_mask_512();
    const __m256i shuf_de = _mm512_castsi512_si256(shuf_de512);
    const __m256i shuf_re = _mm512_castsi512_si256(shuf_re512);
    const __m256i t0 = _mm256_shuffle_epi8(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lam_pkt64)), shuf_de);
    const __m256i t1 = _mm256_shuffle_epi8(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lam_pkt64 + 32u)), shuf_de);
    const __m256i a0_256 = _mm256_unpacklo_epi64(t0, t1);
    const __m256i a1_256 = _mm256_unpackhi_epi64(t0, t1);
    const __m256i asum_256 = _mm256_xor_si256(a0_256, a1_256);
    const __m512i a0_512 = _mm512_broadcast_i64x4(a0_256);
    const __m512i a1_512 = _mm512_broadcast_i64x4(a1_256);
    const __m512i asum_512 = _mm512_broadcast_i64x4(asum_256);
    size_t k = 0u;
    for (; k + 2u <= n_pkts; k += 2u) {
        const uint16_t mu0 = mus[k];
        const uint16_t mu1 = mus[k + 1u];
        const uint8_t w0a = static_cast<uint8_t>(mu0 & 0xFFu), w1a = static_cast<uint8_t>(mu0 >> 8u);
        const uint8_t w0b = static_cast<uint8_t>(mu1 & 0xFFu), w1b = static_cast<uint8_t>(mu1 >> 8u);
        const __m512i vk0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(gf256_mulmat_256(w0a)),
            gf256_mulmat_256(w0b), 1);
        const __m512i vk1 = _mm512_inserti64x4(
            _mm512_castsi256_si512(gf256_mulmat_256(s_gf8_mul(alpha, w1a))),
            gf256_mulmat_256(s_gf8_mul(alpha, w1b)), 1);
        const __m512i vk2 = _mm512_inserti64x4(
            _mm512_castsi256_si512(gf256_mulmat_256(static_cast<uint8_t>(w0a ^ w1a))),
            gf256_mulmat_256(static_cast<uint8_t>(w0b ^ w1b)), 1);
        const __m512i p0 = gf256_mul_m512(a0_512, vk0);
        const __m512i rlo = _mm512_xor_si512(p0, gf256_mul_m512(a1_512, vk1));
        const __m512i rhi = _mm512_xor_si512(p0, gf256_mul_m512(asum_512, vk2));
        const __m512i u0 = _mm512_shuffle_epi8(_mm512_unpacklo_epi64(rlo, rhi), shuf_re512);
        const __m512i u1 = _mm512_shuffle_epi8(_mm512_unpackhi_epi64(rlo, rhi), shuf_re512);
        _mm512_storeu_si512(dst + k * 64u, _mm512_shuffle_i64x2(u0, u1, 0x44));
        _mm512_storeu_si512(dst + (k + 1u) * 64u, _mm512_shuffle_i64x2(u0, u1, 0xEE));
    }
    if (k < n_pkts) {
        const uint16_t mu = mus[k];
        const uint8_t w0 = static_cast<uint8_t>(mu & 0xFFu);
        const uint8_t w1 = static_cast<uint8_t>(mu >> 8u);
        const __m256i p0 = gf256_mul_m256(a0_256, gf256_mulmat_256(w0));
        const __m256i rlo = _mm256_xor_si256(
            p0, gf256_mul_m256(a1_256, gf256_mulmat_256(s_gf8_mul(alpha, w1))));
        const __m256i rhi = _mm256_xor_si256(
            p0, gf256_mul_m256(asum_256, gf256_mulmat_256(static_cast<uint8_t>(w0 ^ w1))));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k * 64u),
                            _mm256_shuffle_epi8(_mm256_unpacklo_epi64(rlo, rhi), shuf_re));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k * 64u + 32u),
                            _mm256_shuffle_epi8(_mm256_unpackhi_epi64(rlo, rhi), shuf_re));
    }
}

CHEETAH_NOINLINE uint8_t bm_dot_gf8_avx512(const uint8_t* a,
                                           const uint8_t* b,
                                           size_t n) noexcept {
    __m512i acc = _mm512_setzero_si512();
    size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        acc = _mm512_xor_si512(
            acc, _mm512_gf2p8mul_epi8(iso512(_mm512_loadu_si512(a + i)), iso512(_mm512_loadu_si512(b + i))));
    }
    __m256i acc256 = _mm256_xor_si256(_mm512_castsi512_si256(acc), _mm512_extracti64x4_epi64(acc, 1));
    if (i + 32u <= n) {
        acc256 = _mm256_xor_si256(
            acc256,
            _mm256_gf2p8mul_epi8(iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i))),
                                 iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)))));
        i += 32u;
    }
    __m128i acc128 = _mm_xor_si128(_mm256_castsi256_si128(acc256), _mm256_extracti128_si256(acc256, 1));
    if (i + 16u <= n) {
        acc128 = _mm_xor_si128(
            acc128,
            _mm_gf2p8mul_epi8(iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i))),
                              iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)))));
        i += 16u;
    }
    uint8_t r = t_iso(h_xor_u8_128(acc128));
    if (i < n) r = static_cast<uint8_t>(r ^ s_gf8_dot_tail(a, b, i, n));
    return r;
}

CHEETAH_NOINLINE void bm_axpy_gf8_avx512(uint8_t* __restrict dst,
                                         const uint8_t* __restrict src,
                                         size_t n,
                                         uint8_t coef) noexcept {
    if (coef == 0u || n == 0u) return;
    const __m512i vc = gf256_mulmat_512(coef);
    size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        const __m512i p = gf256_mul_m512(_mm512_loadu_si512(src + i), vc);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(_mm512_loadu_si512(dst + i), p));
    }
    if (i + 32u <= n) {
        const __m256i p = gf256_mul_m256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), _mm512_castsi512_si256(vc));
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(dst + i),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), p));
        i += 32u;
    }
    if (i + 16u <= n) {
        const __m128i p = gf256_mul_m128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), _mm512_castsi512_si128(vc));
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(dst + i),
            _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)), p));
        i += 16u;
    }
    if (i < n) s_gf8_scale_tail(dst, src, i, n, coef, true);
}

CHEETAH_NOINLINE uint16_t bm_dot_gf16_avx512(const uint16_t* a,
                                             const uint16_t* b,
                                             size_t n,
                                             uint8_t alpha) noexcept {
    const __m512i deint = gf16_deinterleave_mask_512();
    __m512i acc01 = _mm512_setzero_si512();
    __m512i acc2 = _mm512_setzero_si512();
    size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        const __m512i da = iso512(_mm512_shuffle_epi8(_mm512_loadu_si512(a + i), deint));
        const __m512i db = iso512(_mm512_shuffle_epi8(_mm512_loadu_si512(b + i), deint));
        acc01 = _mm512_xor_si512(acc01, _mm512_gf2p8mul_epi8(da, db));
        const __m512i da_s = _mm512_xor_si512(da, _mm512_shuffle_epi32(da, _MM_PERM_BADC));
        const __m512i db_s = _mm512_xor_si512(db, _mm512_shuffle_epi32(db, _MM_PERM_BADC));
        acc2 = _mm512_xor_si512(acc2, _mm512_gf2p8mul_epi8(da_s, db_s));
    }
    __m256i a01_256 = _mm256_xor_si256(_mm512_castsi512_si256(acc01), _mm512_extracti64x4_epi64(acc01, 1));
    __m256i a2_256 = _mm256_xor_si256(_mm512_castsi512_si256(acc2), _mm512_extracti64x4_epi64(acc2, 1));
    if (i + 16u <= n) {
        const __m256i d256 = _mm512_castsi512_si256(deint);
        const __m256i da = iso256(_mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)), d256));
        const __m256i db = iso256(_mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)), d256));
        a01_256 = _mm256_xor_si256(a01_256, _mm256_gf2p8mul_epi8(da, db));
        const __m256i da_s = _mm256_xor_si256(da, _mm256_shuffle_epi32(da, 0x4E));
        const __m256i db_s = _mm256_xor_si256(db, _mm256_shuffle_epi32(db, 0x4E));
        a2_256 = _mm256_xor_si256(a2_256, _mm256_gf2p8mul_epi8(da_s, db_s));
        i += 16u;
    }
    __m128i a01_128 = _mm_xor_si128(_mm256_castsi256_si128(a01_256), _mm256_extracti128_si256(a01_256, 1));
    __m128i a2_128 = _mm_xor_si128(_mm256_castsi256_si128(a2_256), _mm256_extracti128_si256(a2_256, 1));
    if (i + 8u <= n) {
        const __m128i d128 = _mm512_castsi512_si128(deint);
        const __m128i da = iso128(_mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)), d128));
        const __m128i db = iso128(_mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)), d128));
        a01_128 = _mm_xor_si128(a01_128, _mm_gf2p8mul_epi8(da, db));
        const __m128i da_s = _mm_xor_si128(da, _mm_shuffle_epi32(da, 0x4E));
        const __m128i db_s = _mm_xor_si128(db, _mm_shuffle_epi32(db, 0x4E));
        a2_128 = _mm_xor_si128(a2_128, _mm_gf2p8mul_epi8(da_s, db_s));
        i += 8u;
    }
    const uint8_t r0 = t_iso(xor_bytes_u64(static_cast<uint64_t>(_mm_cvtsi128_si64(a01_128))));
    const uint8_t r1 = t_iso(xor_bytes_u64(static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_srli_si128(a01_128, 8)))));
    const uint8_t r2 = t_iso(xor_bytes_u64(static_cast<uint64_t>(_mm_cvtsi128_si64(a2_128))));
    uint16_t res = fold_gf16_epilogue(r0, r1, r2, alpha);
    if (i < n) res = static_cast<uint16_t>(res ^ s_gf16_bm_dot_tail(a, b, i, n, alpha));
    return res;
}

CHEETAH_NOINLINE void bm_axpy_gf16_avx512(uint16_t* __restrict dst,
                                          const uint16_t* __restrict src,
                                          size_t n,
                                          uint16_t coef,
                                          uint8_t alpha) noexcept {
    if (coef == 0u || n == 0u) return;
    const uint8_t w0 = static_cast<uint8_t>(coef & 0xFFu);
    const uint8_t w1 = static_cast<uint8_t>(coef >> 8u);
    const uint8_t k1 = s_gf8_mul(alpha, w1);
    const uint8_t k2 = static_cast<uint8_t>(w0 ^ w1);
    const __m128i vk01_128 = _mm_set_epi64x(
        static_cast<long long>(kGF256MulMat11D[k1]),
        static_cast<long long>(kGF256MulMat11D[w0]));
    const __m512i vk01 = _mm512_broadcast_i32x4(vk01_128);
    const __m512i vk2 = gf256_mulmat_512(k2);
    const __m512i deint = gf16_deinterleave_mask_512();
    const __m512i reint = gf16_reinterleave_mask_512();

    size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        const __m512i da = _mm512_shuffle_epi8(_mm512_loadu_si512(src + i), deint);
        const __m512i p01 = gf256_mul_m512(da, vk01);
        const __m512i p2 = gf256_mul_m512(
            _mm512_xor_si512(da, _mm512_shuffle_epi32(da, _MM_PERM_BADC)), vk2);
        const __m512i out_d = _mm512_xor_si512(_mm512_unpacklo_epi64(p01, p01),
                                               _mm512_unpackhi_epi64(p01, p2));
        const __m512i out = _mm512_shuffle_epi8(out_d, reint);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(_mm512_loadu_si512(dst + i), out));
    }
    if (i + 16u <= n) {
        const __m256i d256 = _mm512_castsi512_si256(deint);
        const __m256i r256 = _mm512_castsi512_si256(reint);
        const __m256i da = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), d256);
        const __m256i p01 = gf256_mul_m256(da, _mm512_castsi512_si256(vk01));
        const __m256i p2 = gf256_mul_m256(
            _mm256_xor_si256(da, _mm256_shuffle_epi32(da, 0x4E)), _mm512_castsi512_si256(vk2));
        const __m256i out_d = _mm256_xor_si256(_mm256_unpacklo_epi64(p01, p01),
                                               _mm256_unpackhi_epi64(p01, p2));
        const __m256i out = _mm256_shuffle_epi8(out_d, r256);
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(dst + i),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), out));
        i += 16u;
    }
    if (i + 8u <= n) {
        const __m128i d128 = _mm512_castsi512_si128(deint);
        const __m128i r128 = _mm512_castsi512_si128(reint);
        const __m128i da = _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), d128);
        const __m128i p01 = gf256_mul_m128(da, vk01_128);
        const __m128i p2 = gf256_mul_m128(
            _mm_xor_si128(da, _mm_shuffle_epi32(da, 0x4E)), _mm512_castsi512_si128(vk2));
        const __m128i out_d = _mm_xor_si128(_mm_unpacklo_epi64(p01, p01),
                                            _mm_unpackhi_epi64(p01, p2));
        const __m128i out = _mm_shuffle_epi8(out_d, r128);
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(dst + i),
            _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)), out));
        i += 8u;
    }
    if (i < n) s_gf16_bm_axpy_tail(dst, src, i, n, coef, alpha);
}

CHEETAH_NOINLINE uint32_t scale2_xor_cmp_gf8_avx512(const uint8_t* src0,
                                                    const uint8_t* src1,
                                                    const uint8_t* cmp,
                                                    size_t len,
                                                    uint8_t c0,
                                                    uint8_t c1) noexcept {
    if (c0 == 0u) return scale_xor_cmp_gf8_avx512(src1, cmp, len, c1);
    if (c1 == 0u) return scale_xor_cmp_gf8_avx512(src0, cmp, len, c0);
    const __m512i vc0 = gf256_mulmat_512(c0);
    const __m512i vc1 = gf256_mulmat_512(c1);
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    size_t i = 0u;
    for (; i + 128u <= len; i += 128u) {
        const __m512i p0a = gf256_mul_m512(_mm512_loadu_si512(src0 + i), vc0);
        const __m512i p1a = gf256_mul_m512(_mm512_loadu_si512(src1 + i), vc1);
        const __m512i d0 = _mm512_ternarylogic_epi32(p0a, p1a, _mm512_loadu_si512(cmp + i), 0x96);
        const __m512i p0b = gf256_mul_m512(_mm512_loadu_si512(src0 + i + 64u), vc0);
        const __m512i p1b = gf256_mul_m512(_mm512_loadu_si512(src1 + i + 64u), vc1);
        const __m512i d1 = _mm512_ternarylogic_epi32(p0b, p1b, _mm512_loadu_si512(cmp + i + 64u), 0x96);
        acc0 = _mm512_or_si512(acc0, d0);
        acc1 = _mm512_or_si512(acc1, d1);
    }
    for (; i + 64u <= len; i += 64u) {
        const __m512i p0 = gf256_mul_m512(_mm512_loadu_si512(src0 + i), vc0);
        const __m512i p1 = gf256_mul_m512(_mm512_loadu_si512(src1 + i), vc1);
        acc0 = _mm512_or_si512(acc0, _mm512_ternarylogic_epi32(p0, p1, _mm512_loadu_si512(cmp + i), 0x96));
    }
    const __m512i az = _mm512_or_si512(acc0, acc1);
    __m256i acc256 = _mm256_or_si256(_mm512_castsi512_si256(az), _mm512_extracti64x4_epi64(az, 1));
    uint32_t acc = static_cast<uint32_t>(h_or_u8_256(acc256));
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
    for (; i < len; ++i) {
        acc |= static_cast<uint32_t>(static_cast<uint8_t>(s_gf8_mul(src0[i], c0) ^ s_gf8_mul(src1[i], c1) ^ cmp[i]));
    }
    return acc;
}

CHEETAH_NOINLINE uint32_t scale2_xor_cmp_gf16_avx512(const uint8_t* src0,
                                                     const uint8_t* src1,
                                                     const uint8_t* cmp,
                                                     size_t len,
                                                     uint16_t c0,
                                                     uint16_t c1,
                                                     uint8_t alpha,
                                                     bool planar_altmap) noexcept {
    if (c0 == 0u) return scale_xor_cmp_gf16_avx512(src1, cmp, len, c1, alpha, planar_altmap);
    if (c1 == 0u) return scale_xor_cmp_gf16_avx512(src0, cmp, len, c0, alpha, planar_altmap);
    const uint8_t a0_w = static_cast<uint8_t>(c0 & 0xFFu);
    const uint8_t a1_w = static_cast<uint8_t>(c0 >> 8u);
    const uint8_t b0_w = static_cast<uint8_t>(c1 & 0xFFu);
    const uint8_t b1_w = static_cast<uint8_t>(c1 >> 8u);
    if (a1_w == 0u && b1_w == 0u) {
        return scale2_xor_cmp_gf8_avx512(src0, src1, cmp, len, a0_w, b0_w);
    }

    const __m512i ak0 = gf256_mulmat_512(a0_w);
    const __m512i ak1 = gf256_mulmat_512(s_gf8_mul(alpha, a1_w));
    const __m512i ak2 = gf256_mulmat_512(static_cast<uint8_t>(a0_w ^ a1_w));
    const __m512i bk0 = gf256_mulmat_512(b0_w);
    const __m512i bk1 = gf256_mulmat_512(s_gf8_mul(alpha, b1_w));
    const __m512i bk2 = gf256_mulmat_512(static_cast<uint8_t>(b0_w ^ b1_w));

    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    size_t i = 0u;

    if (planar_altmap) {
        for (; i + 128u <= len; i += 128u) {
            const __m512i x0 = _mm512_loadu_si512(src0 + i);
            const __m512i x1 = _mm512_loadu_si512(src0 + i + 64u);
            const __m512i xl = _mm512_shuffle_i64x2(x0, x1, 0x44);
            const __m512i xh = _mm512_shuffle_i64x2(x0, x1, 0xEE);
            const __m512i xp0 = gf256_mul_m512(xl, ak0);
            const __m512i rlo = _mm512_xor_si512(xp0, gf256_mul_m512(xh, ak1));
            const __m512i rhi = _mm512_xor_si512(xp0, gf256_mul_m512(_mm512_xor_si512(xl, xh), ak2));

            const __m512i y0 = _mm512_loadu_si512(src1 + i);
            const __m512i y1 = _mm512_loadu_si512(src1 + i + 64u);
            const __m512i yl = _mm512_shuffle_i64x2(y0, y1, 0x44);
            const __m512i yh = _mm512_shuffle_i64x2(y0, y1, 0xEE);
            const __m512i yp0 = gf256_mul_m512(yl, bk0);
            const __m512i slo = _mm512_ternarylogic_epi32(rlo, yp0, gf256_mul_m512(yh, bk1), 0x96);
            const __m512i shi = _mm512_ternarylogic_epi32(
                rhi, yp0, gf256_mul_m512(_mm512_xor_si512(yl, yh), bk2), 0x96);

            const __m512i o0 = _mm512_shuffle_i64x2(slo, shi, 0x44);
            const __m512i o1 = _mm512_shuffle_i64x2(slo, shi, 0xEE);
            acc0 = _mm512_ternarylogic_epi32(acc0, o0, _mm512_loadu_si512(cmp + i), 0xF6);
            acc1 = _mm512_ternarylogic_epi32(acc1, o1, _mm512_loadu_si512(cmp + i + 64u), 0xF6);
        }
        const __m512i az = _mm512_or_si512(acc0, acc1);
        __m256i acc256 = _mm256_or_si256(_mm512_castsi512_si256(az), _mm512_extracti64x4_epi64(az, 1));
        if (i + 64u <= len) {
            const __m256i xl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i));
            const __m256i xh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i + 32u));
            const __m256i xp0 = gf256_mul_m256(xl, _mm512_castsi512_si256(ak0));
            const __m256i rlo = _mm256_xor_si256(xp0, gf256_mul_m256(xh, _mm512_castsi512_si256(ak1)));
            const __m256i rhi = _mm256_xor_si256(
                xp0, gf256_mul_m256(_mm256_xor_si256(xl, xh), _mm512_castsi512_si256(ak2)));
            const __m256i yl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i));
            const __m256i yh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i + 32u));
            const __m256i yp0 = gf256_mul_m256(yl, _mm512_castsi512_si256(bk0));
            const __m256i slo = _mm256_ternarylogic_epi32(
                rlo, yp0, gf256_mul_m256(yh, _mm512_castsi512_si256(bk1)), 0x96);
            const __m256i shi = _mm256_ternarylogic_epi32(
                rhi, yp0, gf256_mul_m256(_mm256_xor_si256(yl, yh), _mm512_castsi512_si256(bk2)), 0x96);
            acc256 = _mm256_ternarylogic_epi32(
                acc256, slo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i)), 0xF6);
            acc256 = _mm256_ternarylogic_epi32(
                acc256, shi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 32u)), 0xF6);
        }
        return static_cast<uint32_t>(h_or_u8_256(acc256));
    }

    const __m512i shuf_de = gf16_deinterleave_mask_512();
    const __m512i shuf_re = gf16_reinterleave_mask_512();
    for (; i + 128u <= len; i += 128u) {
        const __m512i tx0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src0 + i), shuf_de);
        const __m512i tx1 = _mm512_shuffle_epi8(_mm512_loadu_si512(src0 + i + 64u), shuf_de);
        const __m512i xl = _mm512_unpacklo_epi64(tx0, tx1);
        const __m512i xh = _mm512_unpackhi_epi64(tx0, tx1);
        const __m512i xp0 = gf256_mul_m512(xl, ak0);
        const __m512i rlo = _mm512_xor_si512(xp0, gf256_mul_m512(xh, ak1));
        const __m512i rhi = _mm512_xor_si512(xp0, gf256_mul_m512(_mm512_xor_si512(xl, xh), ak2));

        const __m512i ty0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src1 + i), shuf_de);
        const __m512i ty1 = _mm512_shuffle_epi8(_mm512_loadu_si512(src1 + i + 64u), shuf_de);
        const __m512i yl = _mm512_unpacklo_epi64(ty0, ty1);
        const __m512i yh = _mm512_unpackhi_epi64(ty0, ty1);
        const __m512i yp0 = gf256_mul_m512(yl, bk0);
        const __m512i slo = _mm512_ternarylogic_epi32(rlo, yp0, gf256_mul_m512(yh, bk1), 0x96);
        const __m512i shi = _mm512_ternarylogic_epi32(
            rhi, yp0, gf256_mul_m512(_mm512_xor_si512(yl, yh), bk2), 0x96);

        const __m512i o0 = _mm512_shuffle_epi8(_mm512_unpacklo_epi64(slo, shi), shuf_re);
        const __m512i o1 = _mm512_shuffle_epi8(_mm512_unpackhi_epi64(slo, shi), shuf_re);
        acc0 = _mm512_ternarylogic_epi32(acc0, o0, _mm512_loadu_si512(cmp + i), 0xF6);
        acc1 = _mm512_ternarylogic_epi32(acc1, o1, _mm512_loadu_si512(cmp + i + 64u), 0xF6);
    }
    const __m512i az = _mm512_or_si512(acc0, acc1);
    __m256i acc256 = _mm256_or_si256(_mm512_castsi512_si256(az), _mm512_extracti64x4_epi64(az, 1));
    if (i + 64u <= len) {
        const __m256i d256 = _mm512_castsi512_si256(shuf_de);
        const __m256i r256 = _mm512_castsi512_si256(shuf_re);
        const __m256i tx0 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i)), d256);
        const __m256i tx1 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i + 32u)), d256);
        const __m256i xl = _mm256_unpacklo_epi64(tx0, tx1);
        const __m256i xh = _mm256_unpackhi_epi64(tx0, tx1);
        const __m256i xp0 = gf256_mul_m256(xl, _mm512_castsi512_si256(ak0));
        const __m256i rlo = _mm256_xor_si256(xp0, gf256_mul_m256(xh, _mm512_castsi512_si256(ak1)));
        const __m256i rhi = _mm256_xor_si256(
            xp0, gf256_mul_m256(_mm256_xor_si256(xl, xh), _mm512_castsi512_si256(ak2)));
        const __m256i ty0 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i)), d256);
        const __m256i ty1 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i + 32u)), d256);
        const __m256i yl = _mm256_unpacklo_epi64(ty0, ty1);
        const __m256i yh = _mm256_unpackhi_epi64(ty0, ty1);
        const __m256i yp0 = gf256_mul_m256(yl, _mm512_castsi512_si256(bk0));
        const __m256i slo = _mm256_ternarylogic_epi32(
            rlo, yp0, gf256_mul_m256(yh, _mm512_castsi512_si256(bk1)), 0x96);
        const __m256i shi = _mm256_ternarylogic_epi32(
            rhi, yp0, gf256_mul_m256(_mm256_xor_si256(yl, yh), _mm512_castsi512_si256(bk2)), 0x96);
        const __m256i o0 = _mm256_shuffle_epi8(_mm256_unpacklo_epi64(slo, shi), r256);
        const __m256i o1 = _mm256_shuffle_epi8(_mm256_unpackhi_epi64(slo, shi), r256);
        acc256 = _mm256_ternarylogic_epi32(
            acc256, o0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i)), 0xF6);
        acc256 = _mm256_ternarylogic_epi32(
            acc256, o1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 32u)), 0xF6);
    }
    return static_cast<uint32_t>(h_or_u8_256(acc256));
}

// ============================================================================
// 8. Wave-3 Round-2 M-CH-5C / M-CH-5D AVX-512+GFNI Accelerators
// ============================================================================

struct Gf8InvTable {
    uint8_t inv[256];
};

static constexpr Gf8InvTable make_gf8_inv_table() noexcept {
    Gf8InvTable t{};
    t.inv[0] = 0u;
    auto mul8 = [](uint8_t a, uint8_t b) constexpr noexcept -> uint8_t {
        uint8_t r = 0u;
        for (int i = 0; i < 8; ++i) {
            if (b & 1u) r ^= a;
            const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
            a = static_cast<uint8_t>(a << 1u);
            if (hi) a ^= 0x1Du;
            b >>= 1u;
        }
        return r;
    };
    for (uint32_t x = 1u; x < 256u; ++x) {
        // x^254 in GF(2^8)
        uint8_t base = static_cast<uint8_t>(x);
        uint8_t res = 1u;
        uint32_t exp = 254u;
        while (exp > 0u) {
            if (exp & 1u) res = mul8(res, base);
            base = mul8(base, base);
            exp >>= 1u;
        }
        t.inv[x] = res;
    }
    return t;
}

static constexpr Gf8InvTable kGf8Inv = make_gf8_inv_table();

static CHEETAH_FORCE_INLINE uint16_t s_gf16_div(uint16_t num, uint16_t den, uint8_t alpha) noexcept {
    const uint8_t b0 = static_cast<uint8_t>(den & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(den >> 8u);
    const uint8_t b01 = static_cast<uint8_t>(b0 ^ b1);
    const uint8_t norm = static_cast<uint8_t>(s_gf8_mul(b0, b01) ^ s_gf8_mul(alpha, s_gf8_mul(b1, b1)));
    const uint8_t inv_n = kGf8Inv.inv[norm];
    const uint16_t inv_b = static_cast<uint16_t>(
        s_gf8_mul(b01, inv_n) | (static_cast<uint16_t>(s_gf8_mul(b1, inv_n)) << 8u));
    return s_gf16_mul(num, inv_b, alpha);
}

// Single-call planar Berlekamp-Massey over GF(2^16) (`n_target <= 512`, 0 per-step shuffles, 0 spills!).
CHEETAH_NOINLINE void berlekamp_massey_gf16_avx512(uint16_t* C,
                                                   uint16_t* B,
                                                   uint32_t& c_len,
                                                   uint32_t& b_len,
                                                   uint32_t& L,
                                                   uint32_t& m,
                                                   uint32_t& b_val,
                                                   uint32_t& i_cur,
                                                   const uint16_t* S,
                                                   uint32_t n_target,
                                                   uint8_t alpha,
                                                   uint8_t* planar_scratch) noexcept {
    if (n_target > 512u || c_len > 513u || b_len > 513u || planar_scratch == nullptr) return;
    constexpr size_t kCap = 640u;
    uint8_t* pC_lo = planar_scratch + 0u * kCap;
    uint8_t* pC_hi = planar_scratch + 1u * kCap;
    uint8_t* pB_lo = planar_scratch + 2u * kCap;
    uint8_t* pB_hi = planar_scratch + 3u * kCap;
    uint8_t* sr_lo = planar_scratch + 4u * kCap;
    uint8_t* sr_hi = planar_scratch + 5u * kCap;
    CHEETAH_SEC_OPAQUE_REG(pC_lo); CHEETAH_SEC_OPAQUE_REG(pC_hi); CHEETAH_SEC_OPAQUE_REG(pB_lo); CHEETAH_SEC_OPAQUE_REG(pB_hi); CHEETAH_SEC_OPAQUE_REG(sr_lo); CHEETAH_SEC_OPAQUE_REG(sr_hi);

    std::memset(pC_lo, 0, kCap);
    std::memset(pC_hi, 0, kCap);
    std::memset(pB_lo, 0, kCap);
    std::memset(pB_hi, 0, kCap);
    std::memset(sr_lo, 0, kCap);
    std::memset(sr_hi, 0, kCap);

    for (uint32_t k = 0u; k < c_len; ++k) {
        CHEETAH_SEC_OPAQUE_REG(k);
        pC_lo[k] = static_cast<uint8_t>(C[k] & 0xFFu);
        pC_hi[k] = static_cast<uint8_t>(C[k] >> 8u);
    }
    for (uint32_t k = 0u; k < b_len; ++k) {
        CHEETAH_SEC_OPAQUE_REG(k);
        pB_lo[k] = static_cast<uint8_t>(B[k] & 0xFFu);
        pB_hi[k] = static_cast<uint8_t>(B[k] >> 8u);
    }
    for (uint32_t k = 0u; k < n_target; ++k) {
        CHEETAH_SEC_OPAQUE_REG(k);
        const uint16_t sk = S[n_target - 1u - k];
        sr_lo[k] = t_iso(static_cast<uint8_t>(sk & 0xFFu));
        sr_hi[k] = t_iso(static_cast<uint8_t>(sk >> 8u));
    }

    uint32_t cur_c = c_len;
    uint32_t cur_b = b_len;
    uint32_t cur_L = L;
    uint32_t cur_m = m;
    uint32_t cur_bval = b_val;

    for (uint32_t i = i_cur; i < n_target; ++i) {
        uint16_t d = S[i];
        if (cur_c > 1u) {
            const uint32_t cnt = cur_c - 1u;
            const uint8_t* sl = sr_lo + (n_target - i);
            const uint8_t* sh = sr_hi + (n_target - i);
            __m512i acc0 = _mm512_setzero_si512();
            __m512i acc1 = _mm512_setzero_si512();
            __m512i acc2 = _mm512_setzero_si512();
            for (uint32_t k = 0u; k < cnt; k += 64u) {
                const __m512i cl = iso512(_mm512_loadu_si512(pC_lo + 1u + k));
                const __m512i ch = iso512(_mm512_loadu_si512(pC_hi + 1u + k));
                const __m512i vl = _mm512_loadu_si512(sl + k);
                const __m512i vh = _mm512_loadu_si512(sh + k);
                acc0 = _mm512_xor_si512(acc0, _mm512_gf2p8mul_epi8(cl, vl));
                acc1 = _mm512_xor_si512(acc1, _mm512_gf2p8mul_epi8(ch, vh));
                acc2 = _mm512_xor_si512(
                    acc2, _mm512_gf2p8mul_epi8(_mm512_xor_si512(cl, ch), _mm512_xor_si512(vl, vh)));
            }
            const uint8_t r0 = t_iso(h_xor_u8_512(acc0));
            const uint8_t r1 = t_iso(h_xor_u8_512(acc1));
            const uint8_t r2 = t_iso(h_xor_u8_512(acc2));
            const uint16_t dot = static_cast<uint16_t>(
                static_cast<uint8_t>(r0 ^ s_gf8_mul(alpha, r1)) |
                (static_cast<uint16_t>(static_cast<uint8_t>(r0 ^ r2)) << 8u));
            d = static_cast<uint16_t>(d ^ dot);
        }
        if (d == 0u) {
            ++cur_m;
        } else {
            const uint32_t old_c = cur_c;
            const bool grow_L = (2u * cur_L <= i);
            const uint16_t coef = s_gf16_div(d, static_cast<uint16_t>(cur_bval), alpha);
            const uint8_t w0 = static_cast<uint8_t>(coef & 0xFFu);
            const uint8_t w1 = static_cast<uint8_t>(coef >> 8u);
            const __m512i vk0 = gf256_mulmat_512(w0);
            const __m512i vk1 = gf256_mulmat_512(s_gf8_mul(alpha, w1));
            const __m512i vk2 = gf256_mulmat_512(static_cast<uint8_t>(w0 ^ w1));
            if (grow_L) {
                const uint32_t covered = (cur_b + 63u) & ~uint32_t{63u};
                for (uint32_t k = covered; k < old_c; k += 64u) {
                    _mm512_store_si512(pB_lo + k, _mm512_load_si512(pC_lo + k));
                    _mm512_store_si512(pB_hi + k, _mm512_load_si512(pC_hi + k));
                }
                for (uint32_t k = covered; k > 0u; ) {
                    k -= 64u;
                    const __m512i bl = _mm512_load_si512(pB_lo + k);
                    const __m512i bh = _mm512_load_si512(pB_hi + k);
                    const __m512i cl_old = _mm512_load_si512(pC_lo + k);
                    const __m512i ch_old = _mm512_load_si512(pC_hi + k);
                    _mm512_store_si512(pB_lo + k, cl_old);
                    _mm512_store_si512(pB_hi + k, ch_old);
                    const __m512i p0 = gf256_mul_m512(bl, vk0);
                    const __m512i dl = _mm512_xor_si512(p0, gf256_mul_m512(bh, vk1));
                    const __m512i dh = _mm512_xor_si512(p0, gf256_mul_m512(_mm512_xor_si512(bl, bh), vk2));
                    _mm512_storeu_si512(pC_lo + cur_m + k, _mm512_xor_si512(_mm512_loadu_si512(pC_lo + cur_m + k), dl));
                    _mm512_storeu_si512(pC_hi + cur_m + k, _mm512_xor_si512(_mm512_loadu_si512(pC_hi + cur_m + k), dh));
                }
            } else {
                for (uint32_t k = 0u; k < cur_b; k += 64u) {
                    const __m512i bl = _mm512_load_si512(pB_lo + k);
                    const __m512i bh = _mm512_load_si512(pB_hi + k);
                    const __m512i p0 = gf256_mul_m512(bl, vk0);
                    const __m512i dl = _mm512_xor_si512(p0, gf256_mul_m512(bh, vk1));
                    const __m512i dh = _mm512_xor_si512(p0, gf256_mul_m512(_mm512_xor_si512(bl, bh), vk2));
                    _mm512_storeu_si512(pC_lo + cur_m + k, _mm512_xor_si512(_mm512_loadu_si512(pC_lo + cur_m + k), dl));
                    _mm512_storeu_si512(pC_hi + cur_m + k, _mm512_xor_si512(_mm512_loadu_si512(pC_hi + cur_m + k), dh));
                }
            }
            const uint32_t need = cur_b + cur_m;
            if (cur_c < need) cur_c = need;
            while (cur_c > 0u && (pC_lo[cur_c - 1u] | pC_hi[cur_c - 1u]) == 0u) --cur_c;
            if (grow_L) {
                cur_L = i + 1u - cur_L;
                cur_b = old_c;
                cur_bval = d;
                cur_m = 1u;
            } else {
                ++cur_m;
            }
        }
    }

    for (uint32_t k = 0u; k < cur_c; ++k) {
        C[k] = static_cast<uint16_t>(pC_lo[k] | (static_cast<uint16_t>(pC_hi[k]) << 8u));
    }
    for (uint32_t k = 0u; k < cur_b; ++k) {
        B[k] = static_cast<uint16_t>(pB_lo[k] | (static_cast<uint16_t>(pB_hi[k]) << 8u));
    }
    c_len = cur_c;
    b_len = cur_b;
    L = cur_L;
    m = cur_m;
    b_val = cur_bval;
    i_cur = n_target;
}

CHEETAH_NOINLINE uint32_t bm_dot_gf32_avx512(const uint32_t* a,
                                             const uint32_t* b,
                                             size_t n,
                                             uint8_t alpha,
                                             uint16_t beta) noexcept {
    const __m512i shuf = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
    __m512i q00 = _mm512_setzero_si512(), q01 = _mm512_setzero_si512(), q02 = _mm512_setzero_si512();
    __m512i q10 = _mm512_setzero_si512(), q11 = _mm512_setzero_si512(), q12 = _mm512_setzero_si512();
    __m512i q20 = _mm512_setzero_si512(), q21 = _mm512_setzero_si512(), q22 = _mm512_setzero_si512();
    size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        __m512i a0 = _mm512_loadu_si512(a + i);
        __m512i a1 = _mm512_loadu_si512(a + i + 16u);
        __m512i a2 = _mm512_loadu_si512(a + i + 32u);
        __m512i a3 = _mm512_loadu_si512(a + i + 48u);
        transpose4x4_u32_512(a0, a1, a2, a3, shuf);
        a0 = iso512(a0);
        a1 = iso512(a1);
        a2 = iso512(a2);
        a3 = iso512(a3);
        __m512i b0 = _mm512_loadu_si512(b + i);
        __m512i b1 = _mm512_loadu_si512(b + i + 16u);
        __m512i b2 = _mm512_loadu_si512(b + i + 32u);
        __m512i b3 = _mm512_loadu_si512(b + i + 48u);
        transpose4x4_u32_512(b0, b1, b2, b3, shuf);
        b0 = iso512(b0);
        b1 = iso512(b1);
        b2 = iso512(b2);
        b3 = iso512(b3);
        q00 = _mm512_xor_si512(q00, _mm512_gf2p8mul_epi8(a0, b0));
        q01 = _mm512_xor_si512(q01, _mm512_gf2p8mul_epi8(a1, b1));
        q02 = _mm512_xor_si512(q02, _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, a1), _mm512_xor_si512(b0, b1)));
        q10 = _mm512_xor_si512(q10, _mm512_gf2p8mul_epi8(a2, b2));
        q11 = _mm512_xor_si512(q11, _mm512_gf2p8mul_epi8(a3, b3));
        q12 = _mm512_xor_si512(q12, _mm512_gf2p8mul_epi8(_mm512_xor_si512(a2, a3), _mm512_xor_si512(b2, b3)));
        const __m512i u0 = _mm512_xor_si512(a0, a2), u1 = _mm512_xor_si512(a1, a3);
        const __m512i v0 = _mm512_xor_si512(b0, b2), v1 = _mm512_xor_si512(b1, b3);
        q20 = _mm512_xor_si512(q20, _mm512_gf2p8mul_epi8(u0, v0));
        q21 = _mm512_xor_si512(q21, _mm512_gf2p8mul_epi8(u1, v1));
        q22 = _mm512_xor_si512(q22, _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), _mm512_xor_si512(v0, v1)));
    }
    if (i < n) {
        const uint64_t rmask = (uint64_t{1} << (n - i)) - uint64_t{1};
        const __mmask16 m0 = static_cast<__mmask16>(rmask);
        const __mmask16 m1 = static_cast<__mmask16>(rmask >> 16u);
        const __mmask16 m2 = static_cast<__mmask16>(rmask >> 32u);
        const __mmask16 m3 = static_cast<__mmask16>(rmask >> 48u);
        __m512i a0 = _mm512_maskz_loadu_epi32(m0, a + i);
        __m512i a1 = m1 ? _mm512_maskz_loadu_epi32(m1, a + i + 16u) : _mm512_setzero_si512();
        __m512i a2 = m2 ? _mm512_maskz_loadu_epi32(m2, a + i + 32u) : _mm512_setzero_si512();
        __m512i a3 = m3 ? _mm512_maskz_loadu_epi32(m3, a + i + 48u) : _mm512_setzero_si512();
        transpose4x4_u32_512(a0, a1, a2, a3, shuf);
        a0 = iso512(a0);
        a1 = iso512(a1);
        a2 = iso512(a2);
        a3 = iso512(a3);
        __m512i b0 = _mm512_maskz_loadu_epi32(m0, b + i);
        __m512i b1 = m1 ? _mm512_maskz_loadu_epi32(m1, b + i + 16u) : _mm512_setzero_si512();
        __m512i b2 = m2 ? _mm512_maskz_loadu_epi32(m2, b + i + 32u) : _mm512_setzero_si512();
        __m512i b3 = m3 ? _mm512_maskz_loadu_epi32(m3, b + i + 48u) : _mm512_setzero_si512();
        transpose4x4_u32_512(b0, b1, b2, b3, shuf);
        b0 = iso512(b0);
        b1 = iso512(b1);
        b2 = iso512(b2);
        b3 = iso512(b3);
        q00 = _mm512_xor_si512(q00, _mm512_gf2p8mul_epi8(a0, b0));
        q01 = _mm512_xor_si512(q01, _mm512_gf2p8mul_epi8(a1, b1));
        q02 = _mm512_xor_si512(q02, _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, a1), _mm512_xor_si512(b0, b1)));
        q10 = _mm512_xor_si512(q10, _mm512_gf2p8mul_epi8(a2, b2));
        q11 = _mm512_xor_si512(q11, _mm512_gf2p8mul_epi8(a3, b3));
        q12 = _mm512_xor_si512(q12, _mm512_gf2p8mul_epi8(_mm512_xor_si512(a2, a3), _mm512_xor_si512(b2, b3)));
        const __m512i u0 = _mm512_xor_si512(a0, a2), u1 = _mm512_xor_si512(a1, a3);
        const __m512i v0 = _mm512_xor_si512(b0, b2), v1 = _mm512_xor_si512(b1, b3);
        q20 = _mm512_xor_si512(q20, _mm512_gf2p8mul_epi8(u0, v0));
        q21 = _mm512_xor_si512(q21, _mm512_gf2p8mul_epi8(u1, v1));
        q22 = _mm512_xor_si512(q22, _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), _mm512_xor_si512(v0, v1)));
    }
    const auto fold16 = [alpha](uint8_t r0, uint8_t r1, uint8_t r2) noexcept -> uint16_t {
        return static_cast<uint16_t>(
            static_cast<uint8_t>(r0 ^ s_gf8_mul(alpha, r1)) |
            (static_cast<uint16_t>(static_cast<uint8_t>(r0 ^ r2)) << 8u));
    };
    const uint16_t q_lo = fold16(t_iso(h_xor_u8_512(q00)), t_iso(h_xor_u8_512(q01)), t_iso(h_xor_u8_512(q02)));
    const uint16_t q_hi = fold16(t_iso(h_xor_u8_512(q10)), t_iso(h_xor_u8_512(q11)), t_iso(h_xor_u8_512(q12)));
    const uint16_t q_sm = fold16(t_iso(h_xor_u8_512(q20)), t_iso(h_xor_u8_512(q21)), t_iso(h_xor_u8_512(q22)));
    return static_cast<uint32_t>(static_cast<uint16_t>(q_lo ^ s_gf16_mul(beta, q_hi, alpha))) |
           (static_cast<uint32_t>(static_cast<uint16_t>(q_lo ^ q_sm)) << 16u);
}

CHEETAH_NOINLINE void bm_axpy_gf32_avx512(uint32_t* __restrict dst,
                                          const uint32_t* __restrict src,
                                          size_t n,
                                          uint32_t coef,
                                          uint8_t alpha,
                                          uint16_t beta) noexcept {
    if (coef == 0u || n == 0u) return;
    const size_t vec_n = n & ~size_t{15u};
    if (vec_n > 0u) {
        scale_gf32_interleaved_avx512(reinterpret_cast<uint8_t*>(dst),
                                      reinterpret_cast<const uint8_t*>(src),
                                      vec_n * size_t{4u}, coef, alpha, beta, true);
    }
    for (size_t i = vec_n; i < n; ++i) {
        CHEETAH_ASM_KEEP("+r"(i));
        dst[i] ^= s_gf32_mul(src[i], coef, alpha, beta);
    }
}

CHEETAH_NOINLINE uint32_t scale2_xor_cmp_gf32_avx512(const uint8_t* src0,
                                                     const uint8_t* src1,
                                                     const uint8_t* cmp,
                                                     size_t len,
                                                     uint32_t c0,
                                                     uint32_t c1,
                                                     uint8_t alpha,
                                                     uint16_t beta) noexcept {
    if (c0 == 0u) return scale_xor_cmp_gf32_avx512(src1, cmp, len, c1, alpha, beta);
    if (c1 == 0u) return scale_xor_cmp_gf32_avx512(src0, cmp, len, c0, alpha, beta);
    Scale32Consts sc0{}, sc1{};
    auto fill_s32 = [alpha, beta](uint32_t c, Scale32Consts& sc) noexcept {
        const uint16_t w_lo = static_cast<uint16_t>(c & 0xFFFFu);
        const uint16_t w_hi = static_cast<uint16_t>(c >> 16u);
        fill_m16(w_lo, alpha, sc.m0_k0, sc.m0_k1, sc.m0_k2);
        fill_m16(s_gf16_mul(beta, w_hi, alpha), alpha, sc.m1_k0, sc.m1_k1, sc.m1_k2);
        fill_m16(static_cast<uint16_t>(w_lo ^ w_hi), alpha, sc.m2_k0, sc.m2_k1, sc.m2_k2);
    };
    fill_s32(c0, sc0);
    fill_s32(c1, sc1);

    const size_t full_len = len & ~size_t{127u};
    __m256i acc256 = _mm256_setzero_si256();
    for (size_t i = 0u; i + 128u <= full_len; i += 128u) {
        const Scale32Consts* p0 = &sc0;
        const Scale32Consts* p1 = &sc1;
        CHEETAH_ASM_KEEP("+r"(p0), "+r"(p1));
        __m256i r0, r1, r2, r3, t0, t1, t2, t3;
        mul32_const_256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i + 32u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i + 64u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i + 96u)),
            gf256_mulmat_256(p0->m0_k0), gf256_mulmat_256(p0->m0_k1), gf256_mulmat_256(p0->m0_k2),
            gf256_mulmat_256(p0->m1_k0), gf256_mulmat_256(p0->m1_k1), gf256_mulmat_256(p0->m1_k2),
            gf256_mulmat_256(p0->m2_k0), gf256_mulmat_256(p0->m2_k1), gf256_mulmat_256(p0->m2_k2),
            r0, r1, r2, r3);
        mul32_const_256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i + 32u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i + 64u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i + 96u)),
            gf256_mulmat_256(p1->m0_k0), gf256_mulmat_256(p1->m0_k1), gf256_mulmat_256(p1->m0_k2),
            gf256_mulmat_256(p1->m1_k0), gf256_mulmat_256(p1->m1_k1), gf256_mulmat_256(p1->m1_k2),
            gf256_mulmat_256(p1->m2_k0), gf256_mulmat_256(p1->m2_k1), gf256_mulmat_256(p1->m2_k2),
            t0, t1, t2, t3);
        acc256 = _mm256_or_si256(acc256, _mm256_ternarylogic_epi32(r0, t0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i)), 0x96));
        acc256 = _mm256_or_si256(acc256, _mm256_ternarylogic_epi32(r1, t1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 32u)), 0x96));
        acc256 = _mm256_or_si256(acc256, _mm256_ternarylogic_epi32(r2, t2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 64u)), 0x96));
        acc256 = _mm256_or_si256(acc256, _mm256_ternarylogic_epi32(r3, t3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 96u)), 0x96));
    }
    uint32_t acc_u32 = static_cast<uint32_t>(h_or_u8_256(acc256));
    if (full_len + 64u <= len) {
        const uint8_t* sp0 = src0 + full_len;
        const uint8_t* sp1 = src1 + full_len;
        const uint8_t* cp = cmp + full_len;
        for (size_t k = 0u; k < 16u; ++k) {
            const uint32_t a = static_cast<uint32_t>(sp0[k]) | (static_cast<uint32_t>(sp0[16u + k]) << 8u) |
                               (static_cast<uint32_t>(sp0[32u + k]) << 16u) | (static_cast<uint32_t>(sp0[48u + k]) << 24u);
            const uint32_t b = static_cast<uint32_t>(sp1[k]) | (static_cast<uint32_t>(sp1[16u + k]) << 8u) |
                               (static_cast<uint32_t>(sp1[32u + k]) << 16u) | (static_cast<uint32_t>(sp1[48u + k]) << 24u);
            const uint32_t d = static_cast<uint32_t>(cp[k]) | (static_cast<uint32_t>(cp[16u + k]) << 8u) |
                               (static_cast<uint32_t>(cp[32u + k]) << 16u) | (static_cast<uint32_t>(cp[48u + k]) << 24u);
            if ((s_gf32_mul(a, c0, alpha, beta) ^ s_gf32_mul(b, c1, alpha, beta) ^ d) != 0u) return 1u;
        }
    }
    return acc_u32;
}

// Fused up-to-4-row GF(2^8) scale / scale-XOR from ONE shared `src` (0 spills!).
CHEETAH_NOINLINE void scale4_gf8_avx512(uint8_t* const dsts[4],
                                        const uint8_t cs[4],
                                        uint32_t n_dst,
                                        const uint8_t* __restrict src,
                                        size_t len,
                                        bool xor_acc) noexcept {
    if (n_dst == 0u || len == 0u) return;
    if (n_dst == 1u) {
        scale_gf8_avx512(dsts[0], src, len, cs[0], xor_acc);
        return;
    }
    uint8_t* d0 = dsts[0];
    uint8_t* d1 = dsts[1];
    uint8_t* d2 = (n_dst >= 3u) ? dsts[2] : nullptr;
    uint8_t* d3 = (n_dst >= 4u) ? dsts[3] : nullptr;
    const __m512i v0 = gf256_mulmat_512(cs[0]);
    const __m512i v1 = gf256_mulmat_512(cs[1]);
    const __m512i v2 = (n_dst >= 3u) ? gf256_mulmat_512(cs[2]) : _mm512_setzero_si512();
    const __m512i v3 = (n_dst >= 4u) ? gf256_mulmat_512(cs[3]) : _mm512_setzero_si512();

    if (n_dst == 4u) {
        if (xor_acc) {
            size_t i = 0u;
            for (; i + 128u <= len; i += 128u) {
                const __m512i s0 = _mm512_loadu_si512(src + i);
                const __m512i s1 = _mm512_loadu_si512(src + i + 64u);
                _mm512_storeu_si512(d0 + i, _mm512_xor_si512(_mm512_loadu_si512(d0 + i), gf256_mul_m512(s0, v0)));
                _mm512_storeu_si512(d0 + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(d0 + i + 64u), gf256_mul_m512(s1, v0)));
                _mm512_storeu_si512(d1 + i, _mm512_xor_si512(_mm512_loadu_si512(d1 + i), gf256_mul_m512(s0, v1)));
                _mm512_storeu_si512(d1 + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(d1 + i + 64u), gf256_mul_m512(s1, v1)));
                _mm512_storeu_si512(d2 + i, _mm512_xor_si512(_mm512_loadu_si512(d2 + i), gf256_mul_m512(s0, v2)));
                _mm512_storeu_si512(d2 + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(d2 + i + 64u), gf256_mul_m512(s1, v2)));
                _mm512_storeu_si512(d3 + i, _mm512_xor_si512(_mm512_loadu_si512(d3 + i), gf256_mul_m512(s0, v3)));
                _mm512_storeu_si512(d3 + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(d3 + i + 64u), gf256_mul_m512(s1, v3)));
            }
            for (; i + 64u <= len; i += 64u) {
                const __m512i s0 = _mm512_loadu_si512(src + i);
                _mm512_storeu_si512(d0 + i, _mm512_xor_si512(_mm512_loadu_si512(d0 + i), gf256_mul_m512(s0, v0)));
                _mm512_storeu_si512(d1 + i, _mm512_xor_si512(_mm512_loadu_si512(d1 + i), gf256_mul_m512(s0, v1)));
                _mm512_storeu_si512(d2 + i, _mm512_xor_si512(_mm512_loadu_si512(d2 + i), gf256_mul_m512(s0, v2)));
                _mm512_storeu_si512(d3 + i, _mm512_xor_si512(_mm512_loadu_si512(d3 + i), gf256_mul_m512(s0, v3)));
            }
        } else {
            size_t i = 0u;
            for (; i + 128u <= len; i += 128u) {
                const __m512i s0 = _mm512_loadu_si512(src + i);
                const __m512i s1 = _mm512_loadu_si512(src + i + 64u);
                _mm512_storeu_si512(d0 + i, gf256_mul_m512(s0, v0));
                _mm512_storeu_si512(d0 + i + 64u, gf256_mul_m512(s1, v0));
                _mm512_storeu_si512(d1 + i, gf256_mul_m512(s0, v1));
                _mm512_storeu_si512(d1 + i + 64u, gf256_mul_m512(s1, v1));
                _mm512_storeu_si512(d2 + i, gf256_mul_m512(s0, v2));
                _mm512_storeu_si512(d2 + i + 64u, gf256_mul_m512(s1, v2));
                _mm512_storeu_si512(d3 + i, gf256_mul_m512(s0, v3));
                _mm512_storeu_si512(d3 + i + 64u, gf256_mul_m512(s1, v3));
            }
            for (; i + 64u <= len; i += 64u) {
                const __m512i s0 = _mm512_loadu_si512(src + i);
                _mm512_storeu_si512(d0 + i, gf256_mul_m512(s0, v0));
                _mm512_storeu_si512(d1 + i, gf256_mul_m512(s0, v1));
                _mm512_storeu_si512(d2 + i, gf256_mul_m512(s0, v2));
                _mm512_storeu_si512(d3 + i, gf256_mul_m512(s0, v3));
            }
        }
        return;
    }
    for (uint32_t k = 0u; k < n_dst; ++k) {
        scale_gf8_avx512(dsts[k], src, len, cs[k], xor_acc);
    }
}

// Fused up-to-4-row GF(2^16) scale / scale-XOR from ONE shared `src` (0 spills!).
CHEETAH_NOINLINE void scale4_gf16_avx512(uint8_t* const dsts[4],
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
            scale_gf16_avx512(dsts[k], src, len, cs[k], alpha, planar_altmap, xor_acc);
        }
        return;
    }
    struct K4 { uint8_t k0[4], k1[4], k2[4]; };
    K4 ck{};
    for (uint32_t k = 0u; k < 4u; ++k) {
        fill_m16(cs[k], alpha, ck.k0[k], ck.k1[k], ck.k2[k]);
    }
    uint8_t* d0 = dsts[0];
    uint8_t* d1 = dsts[1];
    uint8_t* d2 = dsts[2];
    uint8_t* d3 = dsts[3];
    const __m512i v0_k0 = gf256_mulmat_512(ck.k0[0]);
    const __m512i v0_k1 = gf256_mulmat_512(ck.k1[0]);
    const __m512i v0_k2 = gf256_mulmat_512(ck.k2[0]);
    const __m512i v1_k0 = gf256_mulmat_512(ck.k0[1]);
    const __m512i v1_k1 = gf256_mulmat_512(ck.k1[1]);
    const __m512i v1_k2 = gf256_mulmat_512(ck.k2[1]);
    const __m512i v2_k0 = gf256_mulmat_512(ck.k0[2]);
    const __m512i v2_k1 = gf256_mulmat_512(ck.k1[2]);
    const __m512i v2_k2 = gf256_mulmat_512(ck.k2[2]);
    const __m512i v3_k0 = gf256_mulmat_512(ck.k0[3]);
    const __m512i v3_k1 = gf256_mulmat_512(ck.k1[3]);
    const __m512i v3_k2 = gf256_mulmat_512(ck.k2[3]);
    size_t i = 0u;
    if (xor_acc) {
        for (; i + 128u <= len; i += 128u) {
            const __m512i x0 = _mm512_loadu_si512(src + i);
            const __m512i x1 = _mm512_loadu_si512(src + i + 64u);
            const __m512i xl = _mm512_shuffle_i64x2(x0, x1, 0x44);
            const __m512i xh = _mm512_shuffle_i64x2(x0, x1, 0xEE);
            const __m512i xs = _mm512_xor_si512(xl, xh);
            auto emit_xor = [&](uint8_t* dp, __m512i mk0, __m512i mk1, __m512i mk2) noexcept {
                const __m512i p0 = gf256_mul_m512(xl, mk0);
                const __m512i rlo = _mm512_xor_si512(p0, gf256_mul_m512(xh, mk1));
                const __m512i rhi = _mm512_xor_si512(p0, gf256_mul_m512(xs, mk2));
                _mm512_storeu_si512(dp + i, _mm512_xor_si512(_mm512_loadu_si512(dp + i), _mm512_shuffle_i64x2(rlo, rhi, 0x44)));
                _mm512_storeu_si512(dp + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(dp + i + 64u), _mm512_shuffle_i64x2(rlo, rhi, 0xEE)));
            };
            emit_xor(d0, v0_k0, v0_k1, v0_k2);
            emit_xor(d1, v1_k0, v1_k1, v1_k2);
            emit_xor(d2, v2_k0, v2_k1, v2_k2);
            emit_xor(d3, v3_k0, v3_k1, v3_k2);
        }
    } else {
        for (; i + 128u <= len; i += 128u) {
            const __m512i x0 = _mm512_loadu_si512(src + i);
            const __m512i x1 = _mm512_loadu_si512(src + i + 64u);
            const __m512i xl = _mm512_shuffle_i64x2(x0, x1, 0x44);
            const __m512i xh = _mm512_shuffle_i64x2(x0, x1, 0xEE);
            const __m512i xs = _mm512_xor_si512(xl, xh);
            auto emit_st = [&](uint8_t* dp, __m512i mk0, __m512i mk1, __m512i mk2) noexcept {
                const __m512i p0 = gf256_mul_m512(xl, mk0);
                const __m512i rlo = _mm512_xor_si512(p0, gf256_mul_m512(xh, mk1));
                const __m512i rhi = _mm512_xor_si512(p0, gf256_mul_m512(xs, mk2));
                _mm512_storeu_si512(dp + i, _mm512_shuffle_i64x2(rlo, rhi, 0x44));
                _mm512_storeu_si512(dp + i + 64u, _mm512_shuffle_i64x2(rlo, rhi, 0xEE));
            };
            emit_st(d0, v0_k0, v0_k1, v0_k2);
            emit_st(d1, v1_k0, v1_k1, v1_k2);
            emit_st(d2, v2_k0, v2_k1, v2_k2);
            emit_st(d3, v3_k0, v3_k1, v3_k2);
        }
    }
    if (i + 64u <= len) {
        const __m256i xl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i xh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
        const __m256i xs = _mm256_xor_si256(xl, xh);
        for (uint32_t k = 0u; k < 4u; ++k) {
            const __m256i p0 = gf256_mul_m256(xl, gf256_mulmat_256(ck.k0[k]));
            const __m256i rlo = _mm256_xor_si256(p0, gf256_mul_m256(xh, gf256_mulmat_256(ck.k1[k])));
            const __m256i rhi = _mm256_xor_si256(p0, gf256_mul_m256(xs, gf256_mulmat_256(ck.k2[k])));
            uint8_t* dp = dsts[k];
            if (xor_acc) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i),
                                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + i)), rlo));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i + 32u),
                                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + i + 32u)), rhi));
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i), rlo);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i + 32u), rhi);
            }
        }
    }
}

CHEETAH_NOINLINE void scale4_gf32_avx512(uint8_t* const dsts[4],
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
            scale_gf32_avx512(dsts[k], src, len, cs[k], alpha, beta, xor_acc);
        }
        return;
    }
    Scale32Consts scs[4]{};
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint16_t w_lo = static_cast<uint16_t>(cs[k] & 0xFFFFu);
        const uint16_t w_hi = static_cast<uint16_t>(cs[k] >> 16u);
        fill_m16(w_lo, alpha, scs[k].m0_k0, scs[k].m0_k1, scs[k].m0_k2);
        fill_m16(s_gf16_mul(beta, w_hi, alpha), alpha, scs[k].m1_k0, scs[k].m1_k1, scs[k].m1_k2);
        fill_m16(static_cast<uint16_t>(w_lo ^ w_hi), alpha, scs[k].m2_k0, scs[k].m2_k1, scs[k].m2_k2);
    }
    const size_t full_len = len & ~size_t{127u};
    size_t i = 0u;
    for (; i + 256u <= full_len; i += 256u) {
        const __m512i p0_01 = _mm512_loadu_si512(src + i);
        const __m512i p0_23 = _mm512_loadu_si512(src + i + 64u);
        const __m512i p1_01 = _mm512_loadu_si512(src + i + 128u);
        const __m512i p1_23 = _mm512_loadu_si512(src + i + 192u);
        const __m512i a0 = _mm512_shuffle_i64x2(p0_01, p1_01, 0x44);
        const __m512i a1 = _mm512_shuffle_i64x2(p0_01, p1_01, 0xEE);
        const __m512i a2 = _mm512_shuffle_i64x2(p0_23, p1_23, 0x44);
        const __m512i a3 = _mm512_shuffle_i64x2(p0_23, p1_23, 0xEE);
        for (uint32_t k = 0u; k < 4u; ++k) {
            const Scale32Consts* sp = &scs[k];
            CHEETAH_ASM_KEEP("+r"(sp));
            __m512i r0, r1, r2, r3;
            mul32_const_512(
                a0, a1, a2, a3,
                gf256_mulmat_512(sp->m0_k0), gf256_mulmat_512(sp->m0_k1), gf256_mulmat_512(sp->m0_k2),
                gf256_mulmat_512(sp->m1_k0), gf256_mulmat_512(sp->m1_k1), gf256_mulmat_512(sp->m1_k2),
                gf256_mulmat_512(sp->m2_k0), gf256_mulmat_512(sp->m2_k1), gf256_mulmat_512(sp->m2_k2),
                r0, r1, r2, r3);
            uint8_t* dp = dsts[k];
            const __m512i o0 = _mm512_shuffle_i64x2(r0, r1, 0x44);
            const __m512i o1 = _mm512_shuffle_i64x2(r2, r3, 0x44);
            const __m512i o2 = _mm512_shuffle_i64x2(r0, r1, 0xEE);
            const __m512i o3 = _mm512_shuffle_i64x2(r2, r3, 0xEE);
            if (xor_acc) {
                _mm512_storeu_si512(dp + i, _mm512_xor_si512(_mm512_loadu_si512(dp + i), o0));
                _mm512_storeu_si512(dp + i + 64u, _mm512_xor_si512(_mm512_loadu_si512(dp + i + 64u), o1));
                _mm512_storeu_si512(dp + i + 128u, _mm512_xor_si512(_mm512_loadu_si512(dp + i + 128u), o2));
                _mm512_storeu_si512(dp + i + 192u, _mm512_xor_si512(_mm512_loadu_si512(dp + i + 192u), o3));
            } else {
                _mm512_storeu_si512(dp + i, o0);
                _mm512_storeu_si512(dp + i + 64u, o1);
                _mm512_storeu_si512(dp + i + 128u, o2);
                _mm512_storeu_si512(dp + i + 192u, o3);
            }
        }
    }
    if (i < len) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            scale_gf32_avx512(dsts[k] + i, src + i, len - i, cs[k], alpha, beta, xor_acc);
        }
    }
}

// Fused 1-pass Radix-2 butterfly in-place on `(lo, hi)` (cuts NW-6 `slab_lch_sub_fft` memory traffic 2x!).
CHEETAH_NOINLINE void r2_bfly_gf8_avx512(uint8_t* __restrict lo,
                                         uint8_t* __restrict hi,
                                         size_t len,
                                         uint8_t tw,
                                         bool inverse) noexcept {
    const __m512i vw = gf256_mulmat_512(tw);
    size_t i = 0u;
    if (!inverse) {
        for (; i + 128u <= len; i += 128u) {
            __m512i a0 = _mm512_loadu_si512(lo + i);
            __m512i a1 = _mm512_loadu_si512(lo + i + 64u);
            __m512i b0 = _mm512_loadu_si512(hi + i);
            __m512i b1 = _mm512_loadu_si512(hi + i + 64u);
            a0 = _mm512_xor_si512(a0, gf256_mul_m512(b0, vw));
            a1 = _mm512_xor_si512(a1, gf256_mul_m512(b1, vw));
            _mm512_storeu_si512(lo + i, a0);
            _mm512_storeu_si512(lo + i + 64u, a1);
            _mm512_storeu_si512(hi + i, _mm512_xor_si512(b0, a0));
            _mm512_storeu_si512(hi + i + 64u, _mm512_xor_si512(b1, a1));
        }
        for (; i + 64u <= len; i += 64u) {
            __m512i a0 = _mm512_loadu_si512(lo + i);
            __m512i b0 = _mm512_loadu_si512(hi + i);
            a0 = _mm512_xor_si512(a0, gf256_mul_m512(b0, vw));
            _mm512_storeu_si512(lo + i, a0);
            _mm512_storeu_si512(hi + i, _mm512_xor_si512(b0, a0));
        }
    } else {
        for (; i + 128u <= len; i += 128u) {
            __m512i a0 = _mm512_loadu_si512(lo + i);
            __m512i a1 = _mm512_loadu_si512(lo + i + 64u);
            __m512i b0 = _mm512_xor_si512(_mm512_loadu_si512(hi + i), a0);
            __m512i b1 = _mm512_xor_si512(_mm512_loadu_si512(hi + i + 64u), a1);
            _mm512_storeu_si512(hi + i, b0);
            _mm512_storeu_si512(hi + i + 64u, b1);
            _mm512_storeu_si512(lo + i, _mm512_xor_si512(a0, gf256_mul_m512(b0, vw)));
            _mm512_storeu_si512(lo + i + 64u, _mm512_xor_si512(a1, gf256_mul_m512(b1, vw)));
        }
        for (; i + 64u <= len; i += 64u) {
            __m512i a0 = _mm512_loadu_si512(lo + i);
            __m512i b0 = _mm512_xor_si512(_mm512_loadu_si512(hi + i), a0);
            _mm512_storeu_si512(hi + i, b0);
            _mm512_storeu_si512(lo + i, _mm512_xor_si512(a0, gf256_mul_m512(b0, vw)));
        }
    }
}

CHEETAH_NOINLINE void r2_bfly_gf16_avx512(uint8_t* __restrict lo,
                                          uint8_t* __restrict hi,
                                          size_t len,
                                          uint16_t tw,
                                          uint8_t alpha,
                                          bool planar_altmap,
                                          bool inverse) noexcept {
    const uint8_t w0 = static_cast<uint8_t>(tw & 0xFFu);
    const uint8_t w1 = static_cast<uint8_t>(tw >> 8u);
    if (w1 == 0u) {
        r2_bfly_gf8_avx512(lo, hi, len, w0, inverse);
        return;
    }
    if (!planar_altmap) {
        if (!inverse) {
            scale_gf16_avx512(lo, hi, len, tw, alpha, false, true);
            mem_xor_avx512(hi, lo, len);
        } else {
            mem_xor_avx512(hi, lo, len);
            scale_gf16_avx512(lo, hi, len, tw, alpha, false, true);
        }
        return;
    }
    const __m512i vk0 = gf256_mulmat_512(w0);
    const __m512i vk1 = gf256_mulmat_512(s_gf8_mul(alpha, w1));
    const __m512i vk2 = gf256_mulmat_512(static_cast<uint8_t>(w0 ^ w1));
    size_t i = 0u;
    if (!inverse) {
        for (; i + 128u <= len; i += 128u) {
            const __m512i y0 = _mm512_loadu_si512(hi + i);
            const __m512i y1 = _mm512_loadu_si512(hi + i + 64u);
            const __m512i yl = _mm512_shuffle_i64x2(y0, y1, 0x44);
            const __m512i yh = _mm512_shuffle_i64x2(y0, y1, 0xEE);
            const __m512i p0 = gf256_mul_m512(yl, vk0);
            const __m512i rlo = _mm512_xor_si512(p0, gf256_mul_m512(yh, vk1));
            const __m512i rhi = _mm512_xor_si512(p0, gf256_mul_m512(_mm512_xor_si512(yl, yh), vk2));
            const __m512i nx0 = _mm512_xor_si512(_mm512_loadu_si512(lo + i), _mm512_shuffle_i64x2(rlo, rhi, 0x44));
            const __m512i nx1 = _mm512_xor_si512(_mm512_loadu_si512(lo + i + 64u), _mm512_shuffle_i64x2(rlo, rhi, 0xEE));
            _mm512_storeu_si512(lo + i, nx0);
            _mm512_storeu_si512(lo + i + 64u, nx1);
            _mm512_storeu_si512(hi + i, _mm512_xor_si512(y0, nx0));
            _mm512_storeu_si512(hi + i + 64u, _mm512_xor_si512(y1, nx1));
        }
        if (i + 64u <= len) {
            const __m256i yl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i));
            const __m256i yh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i + 32u));
            const __m256i p0 = gf256_mul_m256(yl, _mm512_castsi512_si256(vk0));
            const __m256i rlo = _mm256_xor_si256(p0, gf256_mul_m256(yh, _mm512_castsi512_si256(vk1)));
            const __m256i rhi = _mm256_xor_si256(p0, gf256_mul_m256(_mm256_xor_si256(yl, yh), _mm512_castsi512_si256(vk2)));
            const __m256i nxl = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i)), rlo);
            const __m256i nxh = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i + 32u)), rhi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + i), nxl);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + i + 32u), nxh);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + i), _mm256_xor_si256(yl, nxl));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + i + 32u), _mm256_xor_si256(yh, nxh));
        }
    } else {
        for (; i + 128u <= len; i += 128u) {
            const __m512i x0 = _mm512_loadu_si512(lo + i);
            const __m512i x1 = _mm512_loadu_si512(lo + i + 64u);
            const __m512i y0 = _mm512_xor_si512(_mm512_loadu_si512(hi + i), x0);
            const __m512i y1 = _mm512_xor_si512(_mm512_loadu_si512(hi + i + 64u), x1);
            _mm512_storeu_si512(hi + i, y0);
            _mm512_storeu_si512(hi + i + 64u, y1);
            const __m512i yl = _mm512_shuffle_i64x2(y0, y1, 0x44);
            const __m512i yh = _mm512_shuffle_i64x2(y0, y1, 0xEE);
            const __m512i p0 = gf256_mul_m512(yl, vk0);
            const __m512i rlo = _mm512_xor_si512(p0, gf256_mul_m512(yh, vk1));
            const __m512i rhi = _mm512_xor_si512(p0, gf256_mul_m512(_mm512_xor_si512(yl, yh), vk2));
            _mm512_storeu_si512(lo + i, _mm512_xor_si512(x0, _mm512_shuffle_i64x2(rlo, rhi, 0x44)));
            _mm512_storeu_si512(lo + i + 64u, _mm512_xor_si512(x1, _mm512_shuffle_i64x2(rlo, rhi, 0xEE)));
        }
        if (i + 64u <= len) {
            const __m256i xl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i));
            const __m256i xh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i + 32u));
            const __m256i yl = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i)), xl);
            const __m256i yh = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i + 32u)), xh);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + i), yl);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + i + 32u), yh);
            const __m256i p0 = gf256_mul_m256(yl, _mm512_castsi512_si256(vk0));
            const __m256i rlo = _mm256_xor_si256(p0, gf256_mul_m256(yh, _mm512_castsi512_si256(vk1)));
            const __m256i rhi = _mm256_xor_si256(p0, gf256_mul_m256(_mm256_xor_si256(yl, yh), _mm512_castsi512_si256(vk2)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + i), _mm256_xor_si256(xl, rlo));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + i + 32u), _mm256_xor_si256(xh, rhi));
        }
    }
}


// ============================================================================
// Guarded High-Rate Cantor GF(2^16) (alpha = 0x20, planar 64B ALTMAP) Fast Paths
// All large temporaries live strictly in caller-validated workspace (`0` stack ZMM arrays,
// `0` hot-loop ZMM spills at both -O3 and -O2, leaf frames <= 608 B << 12,288 B).
// ============================================================================

struct alignas(64) PuPackedGf16_512 {
    __m512i diag;
    __m512i off;
};

static CHEETAH_FORCE_INLINE void pu_store_packed_gf16_0x20(
    PuPackedGf16_512& dst, uint16_t x) noexcept {
    const uint8_t k0 = static_cast<uint8_t>(x & 0xFFu);
    const uint8_t k1 = static_cast<uint8_t>(x >> 8u);
    const uint8_t k2 = static_cast<uint8_t>(k0 ^ k1);
    const uint8_t k_off_lo = s_gf8_mul(0x20u, k1);
    const __m256i d_lo = _mm256_set1_epi64x(static_cast<long long>(kGF256MulMat11D[k0]));
    const __m256i d_hi = _mm256_set1_epi64x(static_cast<long long>(kGF256MulMat11D[k2]));
    const __m256i o_lo = _mm256_set1_epi64x(static_cast<long long>(kGF256MulMat11D[k_off_lo]));
    const __m256i o_hi = _mm256_set1_epi64x(static_cast<long long>(kGF256MulMat11D[k1]));
    dst.diag = _mm512_inserti64x4(_mm512_castsi256_si512(d_lo), d_hi, 1);
    dst.off  = _mm512_inserti64x4(_mm512_castsi256_si512(o_lo), o_hi, 1);
}

static CHEETAH_FORCE_INLINE __m512i pu_mul_gf16_512(__m512i x, const PuPackedGf16_512& p) noexcept {
    const __m512i y = _mm512_shuffle_i64x2(x, x, 0x4E);
    return _mm512_xor_si512(gf256_mul_m512(x, p.diag), gf256_mul_m512(y, p.off));
}

static CHEETAH_FORCE_INLINE void pu_pair8_512(__m512i& a, __m512i& b, uint64_t mat) noexcept {
    __m512i vmat = _mm512_set1_epi64(static_cast<long long>(mat));
#if defined(__clang__) && ((defined(__apple_build_version__) && (__clang_major__ <= 17)) || (!defined(__apple_build_version__) && (__clang_major__ < 20)))
    // Work around LLVM < 20 X86 EVEX CD8_Scale bug on VGF2P8AFFINEQBZrmbi ({1to8} disp8,
    // fixed in LLVM 20 via llvm/llvm-project@efc36715006b): Clang < 20 (and AppleClang <= 17,
    // based on LLVM <= 19) fails to scale non-zero disp8 byte offsets by 1/8 when folding a
    // 64-bit memory broadcast into vgf2p8affineqb, reading offset*8 instead of offset.
    CHEETAH_ASM_KEEP("+v"(vmat));
#endif
    a = _mm512_xor_si512(a, gf256_mul_m512(b, vmat));
    b = _mm512_xor_si512(b, a);
}

static CHEETAH_FORCE_INLINE void pu_four8_512(
    __m512i& a, __m512i& b, __m512i& c, __m512i& d,
    uint64_t m2, uint64_t m1, uint64_t m3) noexcept {
    pu_pair8_512(a, c, m2);
    pu_pair8_512(b, d, m2);
    pu_pair8_512(a, b, m1);
    pu_pair8_512(c, d, m3);
}

static CHEETAH_FORCE_INLINE void pu_eight8_512(__m512i& v0, __m512i& v1, __m512i& v2, __m512i& v3,
                                               __m512i& v4, __m512i& v5, __m512i& v6, __m512i& v7,
                                               const uint64_t* __restrict t) noexcept {
    const uint64_t m4 = t[4];
    pu_pair8_512(v0, v4, m4);
    pu_pair8_512(v1, v5, m4);
    pu_pair8_512(v2, v6, m4);
    pu_pair8_512(v3, v7, m4);
    pu_four8_512(v0, v1, v2, v3, t[2], t[1], t[3]);
    pu_four8_512(v4, v5, v6, v7, t[6], t[5], t[7]);
}

struct alignas(64) PuRational32SharedAvx512 {
    PuPackedGf16_512 w[32 * 32];      // 128 KiB: [(i/4)*32*4 + j*4 + (i%4)]
    PuPackedGf16_512 sc[1024];        // 128 KiB
    PuPackedGf16_512 hi[4][5];        // 2,560 B
    uint64_t         tw[1024];        // 8 KiB
    uint16_t         num_rows;        // 64..1024 (multiple of 32)
    uint8_t          num_active;      // 1..32
    uint8_t          levels[4];       // 4 B
};
static_assert(sizeof(PuRational32SharedAvx512) == 272960u, "272,960 B shared read-only Rational-32 tables");

struct alignas(64) PuRational32WorkerAvx512 {
    __m512i          stage[512];      // 32 KiB: del[j*16 + a] then tmp[a*32 + j] (disjoint lifetimes, 0 union UB)
    __m512i          coeff[32][16];   // 32 KiB
    __m512i          v[4][16][8];     // 32 KiB
};
static_assert(sizeof(PuRational32WorkerAvx512) == 98304u, "96 KiB per-worker Rational-32 scratch");

CHEETAH_NOINLINE static void pu_rat32_w_delta_4x4(
    const PuRational32SharedAvx512* __restrict sh,
    PuRational32WorkerAvx512* __restrict wkr,
    uint32_t P) noexcept {
    const uint32_t n_act = sh->num_active;
    for (uint32_t i = 0u; i < 32u; i += 4u) {
        const PuPackedGf16_512* c = sh->w + i * 32u;
        uint32_t a = 0u;
        for (; a + 4u <= P; a += 4u) {
            __m512i acc00 = _mm512_setzero_si512(), acc01 = _mm512_setzero_si512();
            __m512i acc02 = _mm512_setzero_si512(), acc03 = _mm512_setzero_si512();
            __m512i acc10 = _mm512_setzero_si512(), acc11 = _mm512_setzero_si512();
            __m512i acc12 = _mm512_setzero_si512(), acc13 = _mm512_setzero_si512();
            __m512i acc20 = _mm512_setzero_si512(), acc21 = _mm512_setzero_si512();
            __m512i acc22 = _mm512_setzero_si512(), acc23 = _mm512_setzero_si512();
            __m512i acc30 = _mm512_setzero_si512(), acc31 = _mm512_setzero_si512();
            __m512i acc32 = _mm512_setzero_si512(), acc33 = _mm512_setzero_si512();

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (uint32_t j = 0u; j < n_act; ++j) {
                const __m512i* dj = wkr->stage + j * 16u;
                const PuPackedGf16_512* cj = c + j * 4u;
                {
                    CHEETAH_ASM_KEEP("+r"(dj), "+r"(cj));
                    const __m512i x0 = dj[a + 0u];
                    const __m512i x1 = dj[a + 1u];
                    const __m512i sw0 = _mm512_shuffle_i64x2(x0, x0, 0x4E);
                    const __m512i sw1 = _mm512_shuffle_i64x2(x1, x1, 0x4E);
                    { const __m512i td = cj[0u].diag, to = cj[0u].off; acc00 = _mm512_xor_si512(acc00, _mm512_xor_si512(gf256_mul_m512(x0, td), gf256_mul_m512(sw0, to))); acc01 = _mm512_xor_si512(acc01, _mm512_xor_si512(gf256_mul_m512(x1, td), gf256_mul_m512(sw1, to))); CHEETAH_ASM_KEEP("+v"(acc00), "+v"(acc01), "+r"(cj)); }
                    { const __m512i td = cj[1u].diag, to = cj[1u].off; acc10 = _mm512_xor_si512(acc10, _mm512_xor_si512(gf256_mul_m512(x0, td), gf256_mul_m512(sw0, to))); acc11 = _mm512_xor_si512(acc11, _mm512_xor_si512(gf256_mul_m512(x1, td), gf256_mul_m512(sw1, to))); CHEETAH_ASM_KEEP("+v"(acc10), "+v"(acc11), "+r"(cj)); }
                    { const __m512i td = cj[2u].diag, to = cj[2u].off; acc20 = _mm512_xor_si512(acc20, _mm512_xor_si512(gf256_mul_m512(x0, td), gf256_mul_m512(sw0, to))); acc21 = _mm512_xor_si512(acc21, _mm512_xor_si512(gf256_mul_m512(x1, td), gf256_mul_m512(sw1, to))); CHEETAH_ASM_KEEP("+v"(acc20), "+v"(acc21), "+r"(cj)); }
                    { const __m512i td = cj[3u].diag, to = cj[3u].off; acc30 = _mm512_xor_si512(acc30, _mm512_xor_si512(gf256_mul_m512(x0, td), gf256_mul_m512(sw0, to))); acc31 = _mm512_xor_si512(acc31, _mm512_xor_si512(gf256_mul_m512(x1, td), gf256_mul_m512(sw1, to))); CHEETAH_ASM_KEEP("+v"(acc30), "+v"(acc31), "+r"(dj), "+r"(cj)); }
                }
                {
                    const __m512i x2 = dj[a + 2u];
                    const __m512i x3 = dj[a + 3u];
                    const __m512i sw2 = _mm512_shuffle_i64x2(x2, x2, 0x4E);
                    const __m512i sw3 = _mm512_shuffle_i64x2(x3, x3, 0x4E);
                    { const __m512i td = cj[0u].diag, to = cj[0u].off; acc02 = _mm512_xor_si512(acc02, _mm512_xor_si512(gf256_mul_m512(x2, td), gf256_mul_m512(sw2, to))); acc03 = _mm512_xor_si512(acc03, _mm512_xor_si512(gf256_mul_m512(x3, td), gf256_mul_m512(sw3, to))); CHEETAH_ASM_KEEP("+v"(acc02), "+v"(acc03), "+r"(cj)); }
                    { const __m512i td = cj[1u].diag, to = cj[1u].off; acc12 = _mm512_xor_si512(acc12, _mm512_xor_si512(gf256_mul_m512(x2, td), gf256_mul_m512(sw2, to))); acc13 = _mm512_xor_si512(acc13, _mm512_xor_si512(gf256_mul_m512(x3, td), gf256_mul_m512(sw3, to))); CHEETAH_ASM_KEEP("+v"(acc12), "+v"(acc13), "+r"(cj)); }
                    { const __m512i td = cj[2u].diag, to = cj[2u].off; acc22 = _mm512_xor_si512(acc22, _mm512_xor_si512(gf256_mul_m512(x2, td), gf256_mul_m512(sw2, to))); acc23 = _mm512_xor_si512(acc23, _mm512_xor_si512(gf256_mul_m512(x3, td), gf256_mul_m512(sw3, to))); CHEETAH_ASM_KEEP("+v"(acc22), "+v"(acc23), "+r"(cj)); }
                    { const __m512i td = cj[3u].diag, to = cj[3u].off; acc32 = _mm512_xor_si512(acc32, _mm512_xor_si512(gf256_mul_m512(x2, td), gf256_mul_m512(sw2, to))); acc33 = _mm512_xor_si512(acc33, _mm512_xor_si512(gf256_mul_m512(x3, td), gf256_mul_m512(sw3, to))); CHEETAH_ASM_KEEP("+v"(acc32), "+v"(acc33)); }
                }
            }

            wkr->coeff[i + 0u][a + 0u] = acc00; wkr->coeff[i + 0u][a + 1u] = acc01;
            wkr->coeff[i + 0u][a + 2u] = acc02; wkr->coeff[i + 0u][a + 3u] = acc03;
            wkr->coeff[i + 1u][a + 0u] = acc10; wkr->coeff[i + 1u][a + 1u] = acc11;
            wkr->coeff[i + 1u][a + 2u] = acc12; wkr->coeff[i + 1u][a + 3u] = acc13;
            wkr->coeff[i + 2u][a + 0u] = acc20; wkr->coeff[i + 2u][a + 1u] = acc21;
            wkr->coeff[i + 2u][a + 2u] = acc22; wkr->coeff[i + 2u][a + 3u] = acc23;
            wkr->coeff[i + 3u][a + 0u] = acc30; wkr->coeff[i + 3u][a + 1u] = acc31;
            wkr->coeff[i + 3u][a + 2u] = acc32; wkr->coeff[i + 3u][a + 3u] = acc33;
        }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; a < P; ++a) {
            __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
            __m512i acc2 = _mm512_setzero_si512(), acc3 = _mm512_setzero_si512();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (uint32_t j = 0u; j < n_act; ++j) {
                const __m512i x0 = wkr->stage[j * 16u + a];
                const __m512i sw0 = _mm512_shuffle_i64x2(x0, x0, 0x4E);
                acc0 = _mm512_xor_si512(acc0, _mm512_xor_si512(gf256_mul_m512(x0, c[j * 4u + 0u].diag), gf256_mul_m512(sw0, c[j * 4u + 0u].off)));
                acc1 = _mm512_xor_si512(acc1, _mm512_xor_si512(gf256_mul_m512(x0, c[j * 4u + 1u].diag), gf256_mul_m512(sw0, c[j * 4u + 1u].off)));
                acc2 = _mm512_xor_si512(acc2, _mm512_xor_si512(gf256_mul_m512(x0, c[j * 4u + 2u].diag), gf256_mul_m512(sw0, c[j * 4u + 2u].off)));
                acc3 = _mm512_xor_si512(acc3, _mm512_xor_si512(gf256_mul_m512(x0, c[j * 4u + 3u].diag), gf256_mul_m512(sw0, c[j * 4u + 3u].off)));
            }
            wkr->coeff[i + 0u][a] = acc0;
            wkr->coeff[i + 1u][a] = acc1;
            wkr->coeff[i + 2u][a] = acc2;
            wkr->coeff[i + 3u][a] = acc3;
        }
    }
}

CHEETAH_NOINLINE static void pu_rat32_emit_group(
    const PuRational32SharedAvx512* __restrict sh,
    PuRational32WorkerAvx512* __restrict wkr,
    uint32_t g,
    void* const* __restrict y,
    size_t off,
    uint32_t P) noexcept {
    const uint32_t b_start = g * 256u;
    if (b_start >= sh->num_rows) return;
    const uint32_t b_end = (b_start + 256u < sh->num_rows) ? (b_start + 256u) : sh->num_rows;

    const uint32_t nlev = sh->levels[g];
    for (uint32_t a = 0u; a < P; ++a) {
        __m512i* c = wkr->stage + a * 32u;
        for (uint32_t j = 0u; j < 32u; ++j) c[j] = wkr->coeff[j][a];
        for (uint32_t h = 1u, lev = 0u; lev < nlev; h <<= 1u, ++lev) {
            const PuPackedGf16_512& h_tw = sh->hi[g][lev];
            for (uint32_t i = 0u; i < 32u; i += 2u * h) {
                for (uint32_t k = 0u; k < h; ++k) {
                    c[i + k] = _mm512_xor_si512(c[i + k], pu_mul_gf16_512(c[i + k + h], h_tw));
                }
            }
        }
    }

    for (uint32_t b = b_start; b < b_end; b += 32u) {
        const uint64_t tw16 = sh->tw[b + 16u];
        const uint64_t tw8  = sh->tw[b + 8u];
        const uint64_t tw24 = sh->tw[b + 24u];
        for (uint32_t a = 0u; a < P; ++a) {
            const __m512i* ta = wkr->stage + a * 32u;
            for (uint32_t j = 0u; j < 8u; ++j) {
                __m512i x0 = ta[j + 0u];
                __m512i x1 = ta[j + 8u];
                __m512i x2 = ta[j + 16u];
                __m512i x3 = ta[j + 24u];
                pu_four8_512(x0, x1, x2, x3, tw16, tw8, tw24);
                wkr->v[0][a][j] = x0;
                wkr->v[1][a][j] = x1;
                wkr->v[2][a][j] = x2;
                wkr->v[3][a][j] = x3;
            }
        }

        const uint32_t total_steps = 4u * P;
        for (uint32_t k = 0u; k < 32u; k += 8u) {
            const uint32_t k_blk = k >> 3u;
            const uint64_t* tw_blk = sh->tw + b + k;
            for (uint32_t a = 0u; a < P; ++a) {
                const uint32_t ahead = k_blk * P + a + 10u;
                if (ahead < total_steps) {
                    const uint32_t pf_row_base = b + (ahead / P) * 8u;
                    const size_t pf_off = off + static_cast<size_t>(ahead % P) * 64u;
                    for (uint32_t j = 0u; j < 8u; ++j) {
#if defined(__GNUC__) || defined(__clang__)
                        __builtin_prefetch(static_cast<uint8_t*>(y[pf_row_base + j]) + pf_off, 1, 3);
#else
                        _mm_prefetch(reinterpret_cast<const char*>(static_cast<uint8_t*>(y[pf_row_base + j]) + pf_off), _MM_HINT_T0);
#endif
                    }
                }
                __m512i* row = wkr->v[k_blk][a];
                __m512i r0 = row[0], r1 = row[1], r2 = row[2], r3 = row[3];
                __m512i r4 = row[4], r5 = row[5], r6 = row[6], r7 = row[7];
                pu_eight8_512(r0, r1, r2, r3, r4, r5, r6, r7, tw_blk);

                const size_t out_off = off + static_cast<size_t>(a) * 64u;
                const uint32_t rb = b + k;
                { uint8_t* d = static_cast<uint8_t*>(y[rb + 0u]) + out_off; _mm512_storeu_si512(d, _mm512_xor_si512(pu_mul_gf16_512(r0, sh->sc[rb + 0u]), _mm512_loadu_si512(d))); }
                { uint8_t* d = static_cast<uint8_t*>(y[rb + 1u]) + out_off; _mm512_storeu_si512(d, _mm512_xor_si512(pu_mul_gf16_512(r1, sh->sc[rb + 1u]), _mm512_loadu_si512(d))); }
                { uint8_t* d = static_cast<uint8_t*>(y[rb + 2u]) + out_off; _mm512_storeu_si512(d, _mm512_xor_si512(pu_mul_gf16_512(r2, sh->sc[rb + 2u]), _mm512_loadu_si512(d))); }
                { uint8_t* d = static_cast<uint8_t*>(y[rb + 3u]) + out_off; _mm512_storeu_si512(d, _mm512_xor_si512(pu_mul_gf16_512(r3, sh->sc[rb + 3u]), _mm512_loadu_si512(d))); }
                { uint8_t* d = static_cast<uint8_t*>(y[rb + 4u]) + out_off; _mm512_storeu_si512(d, _mm512_xor_si512(pu_mul_gf16_512(r4, sh->sc[rb + 4u]), _mm512_loadu_si512(d))); }
                { uint8_t* d = static_cast<uint8_t*>(y[rb + 5u]) + out_off; _mm512_storeu_si512(d, _mm512_xor_si512(pu_mul_gf16_512(r5, sh->sc[rb + 5u]), _mm512_loadu_si512(d))); }
                { uint8_t* d = static_cast<uint8_t*>(y[rb + 6u]) + out_off; _mm512_storeu_si512(d, _mm512_xor_si512(pu_mul_gf16_512(r6, sh->sc[rb + 6u]), _mm512_loadu_si512(d))); }
                { uint8_t* d = static_cast<uint8_t*>(y[rb + 7u]) + out_off; _mm512_storeu_si512(d, _mm512_xor_si512(pu_mul_gf16_512(r7, sh->sc[rb + 7u]), _mm512_loadu_si512(d))); }
            }
        }
    }
}

CHEETAH_NOINLINE static void pu_rational32_gf16_avx512(
    const PuRational32Plan* __restrict plan,
    const PuUpdatePairPtrs* __restrict pairs,
    void* const* __restrict recovery_data,
    size_t slice_off,
    size_t slice_bytes,
    void* __restrict ws_shared,
    void* __restrict ws_worker) noexcept {
    if (slice_bytes == 0u) {
        auto* sh = ::new (ws_shared) PuRational32SharedAvx512;
        sh->num_rows   = plan->num_rows;
        sh->num_active = plan->num_active;
        const uint32_t n_act = plan->num_active;
        for (uint32_t j = 0u; j < n_act; ++j) {
            const uint16_t* col = plan->w_col_major + j * 32u;
            for (uint32_t i = 0u; i < 32u; ++i) {
                pu_store_packed_gf16_0x20(sh->w[(i >> 2u) * 32u * 4u + j * 4u + (i & 3u)], col[i]);
            }
        }
        const uint32_t n_rows = plan->num_rows;
        for (uint32_t r = 0u; r < n_rows; ++r) {
            pu_store_packed_gf16_0x20(sh->sc[r], plan->sc[r]);
            sh->tw[r] = kGF256MulMat11D[plan->tw_idx[r]];
        }
        const uint32_t n_grp = (n_rows + 255u) >> 8u;
        for (uint32_t g = 0u; g < n_grp; ++g) {
            sh->levels[g] = plan->levels[g];
            for (uint32_t lev = 0u; lev < 5u; ++lev) {
                pu_store_packed_gf16_0x20(sh->hi[g][lev], plan->hi[g][lev]);
            }
        }
        return;
    }

    const auto* sh = static_cast<const PuRational32SharedAvx512*>(ws_shared);
    auto* wkr = ::new (ws_worker) PuRational32WorkerAvx512;
    const uint32_t n_act = sh->num_active;
    const uint32_t n_grp = (static_cast<uint32_t>(sh->num_rows) + 255u) >> 8u;

    const size_t slice_end = slice_off + slice_bytes;
    for (size_t off = slice_off; off < slice_end; off += 1024u) {
        const size_t rem_pkts_sz = (slice_end - off) >> 6u;
        const uint32_t P = (rem_pkts_sz < size_t{16u}) ? static_cast<uint32_t>(rem_pkts_sz) : 16u;
        for (uint32_t j = 0u; j < n_act; ++j) {
            const uint8_t* p_old = pairs[j].old_ptr;
            const uint8_t* b = pairs[j].new_ptr + off;
            __m512i* dj = wkr->stage + j * 16u;
            if (p_old != nullptr) {
                const uint8_t* a = p_old + off;
#if defined(__clang__)
#pragma clang loop unroll_count(4)
#elif defined(__GNUC__)
#pragma GCC unroll 4
#endif
                for (uint32_t k = 0u; k < P; ++k) {
                    dj[k] = _mm512_xor_si512(
                        _mm512_loadu_si512(a + static_cast<size_t>(k) * 64u),
                        _mm512_loadu_si512(b + static_cast<size_t>(k) * 64u));
                }
            } else {
#if defined(__clang__)
#pragma clang loop unroll_count(4)
#elif defined(__GNUC__)
#pragma GCC unroll 4
#endif
                for (uint32_t k = 0u; k < P; ++k) {
                    dj[k] = _mm512_loadu_si512(b + static_cast<size_t>(k) * 64u);
                }
            }
        }
        pu_rat32_w_delta_4x4(sh, wkr, P);
        for (uint32_t g = 0u; g < n_grp; ++g) {
            pu_rat32_emit_group(sh, wkr, g, recovery_data, off, P);
        }
    }
}

struct alignas(64) PuCompact64SharedAvx512 {
    PuPackedGf16_512 inv[64];         // 8 KiB
    PuPackedGf16_512 scale0;          // 128 B
    uint64_t         tw[64];          // 512 B
    uint64_t         tw_col[8];       // 64 B
};
static_assert(sizeof(PuCompact64SharedAvx512) == 8896u, "8,896 B shared read-only Compact-64 tables");

struct alignas(64) PuCompact64WorkerAvx512 {
    __m512i          v[64];           // 4 KiB L1D-resident
    __m512i          scratch[64];     // 4 KiB L1D-resident
};
static_assert(sizeof(PuCompact64WorkerAvx512) == 8192u, "8 KiB per-worker Compact-64 scratch");

CHEETAH_NOINLINE static void pu_compact64_gf16_avx512(
    const PuCompact64Plan* __restrict plan,
    const PuUpdatePairPtrs* __restrict pairs,
    uint32_t num_updates,
    void* const* __restrict recovery_data,
    size_t slice_off,
    size_t slice_bytes,
    void* __restrict ws_shared,
    void* __restrict ws_worker) noexcept {
    if (slice_bytes == 0u) {
        auto* sh = ::new (ws_shared) PuCompact64SharedAvx512;
        for (uint32_t i = 0u; i < 64u; ++i) {
            pu_store_packed_gf16_0x20(sh->inv[i], plan->inv[i]);
            sh->tw[i] = kGF256MulMat11D[plan->tw_idx[i]];
        }
        pu_store_packed_gf16_0x20(sh->scale0, plan->scale0);
        sh->tw_col[0] = 0ULL;
        sh->tw_col[1] = sh->tw[8];
        sh->tw_col[2] = sh->tw[16];
        sh->tw_col[3] = sh->tw[24];
        sh->tw_col[4] = sh->tw[32];
        sh->tw_col[5] = sh->tw[40];
        sh->tw_col[6] = sh->tw[48];
        sh->tw_col[7] = sh->tw[56];
        return;
    }

    const auto* sh = static_cast<const PuCompact64SharedAvx512*>(ws_shared);
    auto* wkr = ::new (ws_worker) PuCompact64WorkerAvx512;
    __m512i* va = wkr->v;
    const PuPackedGf16_512 sc0 = sh->scale0;

    const size_t slice_end = slice_off + slice_bytes;
    for (size_t pkt_off = slice_off; pkt_off < slice_end; pkt_off += 64u) {
        const __m512i z0 = _mm512_setzero_si512();
        for (uint32_t j = 0u; j < 64u; j += 4u) {
            _mm512_store_si512(va + j + 0u, z0);
            _mm512_store_si512(va + j + 1u, z0);
            _mm512_store_si512(va + j + 2u, z0);
            _mm512_store_si512(va + j + 3u, z0);
#if defined(__GNUC__) || defined(__clang__)
#if !defined(_MSC_VER)
            asm volatile("" : : "r"(va + j) : "memory");
#endif
#endif
        }

        for (uint32_t j = 0u; j < num_updates; ++j) {
            const uint8_t* p_old = pairs[j].old_ptr;
            const uint8_t* p_new = pairs[j].new_ptr;
            va[pairs[j].rel_idx] = (p_old != nullptr)
                ? _mm512_xor_si512(_mm512_loadu_si512(p_old + pkt_off),
                                   _mm512_loadu_si512(p_new + pkt_off))
                : _mm512_loadu_si512(p_new + pkt_off);
        }

        // 64-point in-place inverse LCH-FFT over GF(2^16)
        for (uint32_t h = 1u; h < 64u; h <<= 1u) {
            for (uint32_t i = 0u; i < 64u; i += 2u * h) {
                const PuPackedGf16_512& tw_inv = sh->inv[i + h];
                for (uint32_t j = i; j < i + h; ++j) {
                    va[j + h] = _mm512_xor_si512(va[j + h], va[j]);
                    va[j] = _mm512_xor_si512(va[j], pu_mul_gf16_512(va[j + h], tw_inv));
                }
            }
        }

        // 64-point forward LCH-FFT at parity group n=0 (pure GF(256) butterflies!)
        for (uint32_t j = 0u; j < 8u; ++j) {
            __m512i x0 = va[j + 0u],  x1 = va[j + 8u],  x2 = va[j + 16u], x3 = va[j + 24u];
            __m512i x4 = va[j + 32u], x5 = va[j + 40u], x6 = va[j + 48u], x7 = va[j + 56u];
            pu_eight8_512(x0, x1, x2, x3, x4, x5, x6, x7, sh->tw_col);
            wkr->scratch[j + 0u]  = x0; wkr->scratch[j + 8u]  = x1;
            wkr->scratch[j + 16u] = x2; wkr->scratch[j + 24u] = x3;
            wkr->scratch[j + 32u] = x4; wkr->scratch[j + 40u] = x5;
            wkr->scratch[j + 48u] = x6; wkr->scratch[j + 56u] = x7;
        }

        for (uint32_t k = 0u; k < 64u; k += 8u) {
            __m512i r0 = wkr->scratch[k + 0u], r1 = wkr->scratch[k + 1u];
            __m512i r2 = wkr->scratch[k + 2u], r3 = wkr->scratch[k + 3u];
            __m512i r4 = wkr->scratch[k + 4u], r5 = wkr->scratch[k + 5u];
            __m512i r6 = wkr->scratch[k + 6u], r7 = wkr->scratch[k + 7u];
            pu_eight8_512(r0, r1, r2, r3, r4, r5, r6, r7, sh->tw + k);

            { uint8_t* d = static_cast<uint8_t*>(recovery_data[k + 0u]) + pkt_off; _mm512_storeu_si512(d, _mm512_xor_si512(pu_mul_gf16_512(r0, sc0), _mm512_loadu_si512(d))); }
            { uint8_t* d = static_cast<uint8_t*>(recovery_data[k + 1u]) + pkt_off; _mm512_storeu_si512(d, _mm512_xor_si512(pu_mul_gf16_512(r1, sc0), _mm512_loadu_si512(d))); }
            { uint8_t* d = static_cast<uint8_t*>(recovery_data[k + 2u]) + pkt_off; _mm512_storeu_si512(d, _mm512_xor_si512(pu_mul_gf16_512(r2, sc0), _mm512_loadu_si512(d))); }
            { uint8_t* d = static_cast<uint8_t*>(recovery_data[k + 3u]) + pkt_off; _mm512_storeu_si512(d, _mm512_xor_si512(pu_mul_gf16_512(r3, sc0), _mm512_loadu_si512(d))); }
            { uint8_t* d = static_cast<uint8_t*>(recovery_data[k + 4u]) + pkt_off; _mm512_storeu_si512(d, _mm512_xor_si512(pu_mul_gf16_512(r4, sc0), _mm512_loadu_si512(d))); }
            { uint8_t* d = static_cast<uint8_t*>(recovery_data[k + 5u]) + pkt_off; _mm512_storeu_si512(d, _mm512_xor_si512(pu_mul_gf16_512(r5, sc0), _mm512_loadu_si512(d))); }
            { uint8_t* d = static_cast<uint8_t*>(recovery_data[k + 6u]) + pkt_off; _mm512_storeu_si512(d, _mm512_xor_si512(pu_mul_gf16_512(r6, sc0), _mm512_loadu_si512(d))); }
            { uint8_t* d = static_cast<uint8_t*>(recovery_data[k + 7u]) + pkt_off; _mm512_storeu_si512(d, _mm512_xor_si512(pu_mul_gf16_512(r7, sc0), _mm512_loadu_si512(d))); }
        }
    }
}

// ============================================================================
// Monic Subfield-Projection PhiLCH16 Root Locator (704 B consteval .rodata,
// 0 ns setup, 0 B heap, 0 ZMM spills)
// ============================================================================

struct Philch16GfniMaps {
    alignas(64) uint8_t iso[256]{};
    uint8_t r_cantor[256]{};
    uint16_t coset_pw[16][6]{};

    static constexpr uint8_t ce_mul8(uint8_t a, uint8_t b) noexcept {
        uint8_t p = 0u;
        for (int i = 0; i < 8; ++i) {
            if (((b >> i) & 1u) != 0u) p = static_cast<uint8_t>(p ^ a);
            a = static_cast<uint8_t>((a << 1u) ^ ((a & 0x80u) != 0u ? 0x1Du : 0u));
        }
        return p;
    }

    static constexpr uint8_t ce_cb8(int c) noexcept {
        constexpr uint8_t beta[8] = {1u, 215u, 78u, 10u, 197u, 72u, 9u, 250u};
        uint8_t x = 0u;
        for (int i = 0; i < 8; ++i) {
            if (((c >> i) & 1) != 0) x = static_cast<uint8_t>(x ^ beta[i]);
        }
        return x;
    }

    static constexpr uint16_t ce_mul16(uint16_t a, uint16_t b) noexcept {
        const uint8_t al = static_cast<uint8_t>(a & 0xFFu);
        const uint8_t ah = static_cast<uint8_t>(a >> 8u);
        const uint8_t bl = static_cast<uint8_t>(b & 0xFFu);
        const uint8_t bh = static_cast<uint8_t>(b >> 8u);
        const uint8_t t = ce_mul8(al, bl);
        const uint8_t h = ce_mul8(ah, bh);
        return static_cast<uint16_t>(
            static_cast<uint8_t>(t ^ ce_mul8(h, 0x20u)) |
            (static_cast<uint16_t>(static_cast<uint8_t>(ce_mul8(al ^ ah, bl ^ bh) ^ t)) << 8u));
    }

    consteval Philch16GfniMaps() {
        for (int c = 0; c < 256; ++c) {
            uint8_t prod = 1u;
            uint8_t v = 0u;
            for (int i = 0; i < 8; ++i) {
                if (((c >> i) & 1) != 0) v = static_cast<uint8_t>(v ^ prod);
                prod = static_cast<uint8_t>(prod ^ static_cast<uint8_t>(prod << 1u));
            }
            iso[c] = v;
            r_cantor[ce_cb8(c)] = static_cast<uint8_t>(c);
        }
        for (int k = 0; k < 16; ++k) {
            coset_pw[k][0] = static_cast<uint16_t>(ce_cb8(k)) << 8u;
            for (int i = 1; i < 6; ++i) {
                coset_pw[k][i] = ce_mul16(coset_pw[k][i - 1], coset_pw[k][i - 1]);
            }
        }
    }
};

static_assert(sizeof(Philch16GfniMaps) == 704u, "Philch16GfniMaps must be 704 bytes");
alignas(64) static constexpr Philch16GfniMaps kPhilch16Maps{};

static CHEETAH_FORCE_INLINE __m256i philch16_shift_step_256(__m256i v, uint32_t i) noexcept {
    switch (i) {
        case 0u: return _mm256_srli_epi16(v, 8);
        case 1u: return _mm256_srli_epi32(v, 16);
        case 2u: return _mm256_srli_epi64(v, 32);
        case 3u: return _mm256_srli_si256(v, 8);
        default: return _mm256_permute2x128_si256(v, v, 0x81);
    }
}

CHEETAH_NOINLINE uint32_t locate_roots_philch16_avx512(
    const uint16_t* p_monic,
    uint32_t deg,
    uint32_t n_par,
    uint32_t* out_coords) noexcept {
    if (deg < 5u || deg > 32u || n_par < 256u || n_par > 4096u || (n_par & 255u) != 0u) {
        return ~uint32_t{0u};
    }

    alignas(32) uint8_t base_lo[32]{};
    alignas(32) uint8_t base_hi[32]{};
    for (uint32_t j = 0u; j < deg; ++j) {
        base_lo[j] = static_cast<uint8_t>(p_monic[j] & 0xFFu);
        base_hi[j] = static_cast<uint8_t>(p_monic[j] >> 8u);
    }
    if (deg < 32u) {
        base_lo[deg] = 1u;
    }

    const __m128i mat_alpha20 = gf256_mulmat_128(0x20u);
    const uint32_t n_cosets = n_par >> 8u;
    uint32_t total = 0u;

    for (uint32_t k = 0u; k < n_cosets; ++k) {
        alignas(32) uint8_t a_lo[32];
        alignas(32) uint8_t a_hi[32];
        if (k == 0u) {
            std::memcpy(a_lo, base_lo, 32u);
            std::memcpy(a_hi, base_hi, 32u);
        } else {
            __m256i vlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_lo));
            __m256i vhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_hi));
            for (uint32_t i = 0u; i < 5u && (uint32_t{1u} << i) <= deg; ++i) {
                const uint16_t c = kPhilch16Maps.coset_pw[k][i];
                const uint8_t c0 = static_cast<uint8_t>(c & 0xFFu);
                const uint8_t c1 = static_cast<uint8_t>(c >> 8u);
                const uint8_t k1 = static_cast<uint8_t>(
                    _mm_cvtsi128_si32(gf256_mul_m128(_mm_cvtsi32_si128(c1), mat_alpha20)));
                const uint8_t k2 = static_cast<uint8_t>(c0 ^ c1);
                const __m256i slo = philch16_shift_step_256(vlo, i);
                const __m256i shi = philch16_shift_step_256(vhi, i);
                const __m256i p1 = gf256_mul_m256(shi, gf256_mulmat_256(k1));
                const __m256i p2 = gf256_mul_m256(_mm256_xor_si256(slo, shi), gf256_mulmat_256(k2));
                if (c0 == 0u) {
                    vlo = _mm256_xor_si256(vlo, p1);
                    vhi = _mm256_xor_si256(vhi, p2);
                } else {
                    const __m256i p0 = gf256_mul_m256(slo, gf256_mulmat_256(c0));
                    vlo = _mm256_ternarylogic_epi32(vlo, p0, p1, 0x96);
                    vhi = _mm256_ternarylogic_epi32(vhi, p0, p2, 0x96);
                }
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(a_lo), vlo);
            _mm256_store_si256(reinterpret_cast<__m256i*>(a_hi), vhi);
            if (deg == 32u) {
                const uint16_t c5 = kPhilch16Maps.coset_pw[k][5];
                a_lo[0] ^= static_cast<uint8_t>(c5 & 0xFFu);
                a_hi[0] ^= static_cast<uint8_t>(c5 >> 8u);
            }
        }

        const __m512i yv0 = _mm512_load_si512(kPhilch16Maps.iso + 0u);
        const __m512i yv1 = _mm512_load_si512(kPhilch16Maps.iso + 64u);
        const __m512i yv2 = _mm512_load_si512(kPhilch16Maps.iso + 128u);
        const __m512i yv3 = _mm512_load_si512(kPhilch16Maps.iso + 192u);
        const __m512i cd1 = _mm512_set1_epi8(static_cast<char>(kPhilch16Maps.iso[a_lo[deg - 1u]]));
        __m512i lv0 = _mm512_xor_si512(yv0, cd1);
        __m512i lv1 = _mm512_xor_si512(yv1, cd1);
        __m512i lv2 = _mm512_xor_si512(yv2, cd1);
        __m512i lv3 = _mm512_xor_si512(yv3, cd1);
        for (int j = static_cast<int>(deg) - 2; j >= 0; --j) {
            const __m512i cj = _mm512_set1_epi8(static_cast<char>(kPhilch16Maps.iso[a_lo[j]]));
            lv0 = _mm512_xor_si512(cj, _mm512_gf2p8mul_epi8(lv0, yv0));
            lv1 = _mm512_xor_si512(cj, _mm512_gf2p8mul_epi8(lv1, yv1));
            lv2 = _mm512_xor_si512(cj, _mm512_gf2p8mul_epi8(lv2, yv2));
            lv3 = _mm512_xor_si512(cj, _mm512_gf2p8mul_epi8(lv3, yv3));
        }

        uint8_t hits_y[33];
        uint32_t n_hits = 0u;
        const __m512i z = _mm512_setzero_si512();
        auto extract_hits = [&](__m512i v, uint32_t base) noexcept {
            uint64_t mask = _mm512_cmpeq_epi8_mask(v, z);
            while (mask != 0u) {
                if (n_hits <= deg) {
                    hits_y[n_hits] = static_cast<uint8_t>(base + ctz64(mask));
                }
                ++n_hits;
                mask &= (mask - 1ULL);
            }
        };
        extract_hits(lv0, 0u);
        extract_hits(lv1, 64u);
        extract_hits(lv2, 128u);
        extract_hits(lv3, 192u);
        if (n_hits > deg) return deg + 1u;

        for (uint32_t idx = 0u; idx < n_hits; ++idx) {
            const uint8_t y = hits_y[idx];
            const __m128i y_iso = _mm_set1_epi8(static_cast<char>(kPhilch16Maps.iso[y]));
            __m128i v = _mm_cvtsi32_si128(static_cast<int>(kPhilch16Maps.iso[a_hi[deg - 1u]]));
            for (int j = static_cast<int>(deg) - 2; j >= 0; --j) {
                v = _mm_xor_si128(
                    _mm_gf2p8mul_epi8(v, y_iso),
                    _mm_cvtsi32_si128(static_cast<int>(kPhilch16Maps.iso[a_hi[j]])));
            }
            if ((_mm_cvtsi128_si32(v) & 0xFF) == 0) {
                if (total >= deg) return deg + 1u;
                out_coords[total++] = (k << 8u) | kPhilch16Maps.r_cantor[y];
            }
        }
    }
    return total;
}

static constexpr ShardECKernelTable kShardECAvx512GfniTable = {
    "AVX512_GFNI",
    &xor_and_or_reduce_avx512,
    &xor_cmp_or_reduce_avx512,
    &or_reduce_avx512,
    &mem_xor_avx512,
    &mem_xor3_avx512,
    &mem_xor_acc2_avx512,
    &first_nonzero_lane_gf8_avx512,
    &first_nonzero_lane_gf16_avx512,
    &first_nonzero_lane_gf32_avx512,
    &first_diff_lane_gf8_avx512,
    &first_diff_lane_gf16_avx512,
    &first_diff_lane_gf32_avx512,
    &project_dot_gf8_avx512,
    &project_dot_gf16_avx512,
    &project_dot_gf32_avx512,
    &scale_gf8_avx512,
    &scale_gf16_avx512,
    &scale_gf32_avx512,
    &scale_gf32_interleaved_avx512,
    &pointwise_mul_gf8_avx512,
    &pointwise_mul_gf16_avx512,
    &pointwise_mul_gf32_avx512,
    &scale_xor_cmp_gf8_avx512,
    &scale_xor_cmp_gf16_avx512,
    &scale_xor_cmp_gf32_avx512,
    &eval_poly_gf8_256_avx512,
    &fill_proj_weights_gf8_avx512,
    &fill_proj_weights_gf16_avx512,
    &bm_dot_gf8_avx512,
    &bm_axpy_gf8_avx512,
    &bm_dot_gf16_avx512,
    &bm_axpy_gf16_avx512,
    &scale2_xor_cmp_gf8_avx512,
    &scale2_xor_cmp_gf16_avx512,
    &scale2_xor_cmp_gf32_avx512,
    &berlekamp_massey_gf16_avx512,
    &bm_dot_gf32_avx512,
    &bm_axpy_gf32_avx512,
    &scale4_gf8_avx512,
    &scale4_gf16_avx512,
    &scale4_gf32_avx512,
    &r2_bfly_gf8_avx512,
    &r2_bfly_gf16_avx512,
    &pu_rational32_gf16_avx512,
    &pu_compact64_gf16_avx512,
    &locate_roots_philch16_avx512,
};

}  // namespace

const ShardECKernelTable& get_shard_ec_kernels_avx512_gfni() noexcept {
    return kShardECAvx512GfniTable;
}

}  // namespace cheetah_core::shard_ec

#endif  // defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))
