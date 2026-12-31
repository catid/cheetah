// Strictly pure-POD VEX AVX2 + VEX GFNI leaf kernels for Cheetah Shard-EC.
// ZERO STL headers, ZERO COMDATs (-fno-exceptions), ZERO EVEX, ZERO YMM spills,
// ZERO static constructors (.init_array).

#if defined(__x86_64__) || defined(_M_X64)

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
using cheetah_core::gf256_mulmat_128;
using cheetah_core::gf256_mulmat_256;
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

// Private scalar GF(2^8) (0x11D) and GF(2^16) (u^2 + u + alpha) helpers used ONLY
// outside hot SIMD loops (constant pre-folding, end-of-row reduction). Zero external COMDAT calls.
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

// Out-of-line scalar tail helpers (prevent compiler from auto-vectorizing tiny/dead tails
// with excessive YMM pressure inside hot SIMD functions).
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
    return static_cast<uint32_t>(__builtin_ctz(x));
#endif
}

template <typename T>
static CHEETAH_FORCE_INLINE const T* pin_ptr(const T* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(p));
#endif
    return p;
}

static CHEETAH_FORCE_INLINE __m256i bc_u8_mem(const uint8_t* p) noexcept {
    return gf256_mulmat_256(*p);
}

static CHEETAH_FORCE_INLINE __m128i bc_u8_mem128(const uint8_t* p) noexcept {
    return gf256_mulmat_128(*p);
}

static CHEETAH_FORCE_INLINE __m256i bc_u8_raw_mem(const uint8_t* p) noexcept {
    return _mm256_set1_epi8(static_cast<char>(*p));
}

static CHEETAH_FORCE_INLINE uint8_t h_xor_u8_128(__m128i x) noexcept {
    x = _mm_xor_si128(x, _mm_srli_si128(x, 8));
    uint64_t w = static_cast<uint64_t>(_mm_cvtsi128_si64(x));
    w ^= (w >> 32u);
    w ^= (w >> 16u);
    w ^= (w >> 8u);
    return static_cast<uint8_t>(w & 0xFFu);
}

static CHEETAH_FORCE_INLINE uint16_t fold_gf16_epilogue(
    uint8_t r0, uint8_t r1, uint8_t r2, uint8_t alpha) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint8_t>(r0 ^ s_gf8_mul(alpha, r1)) |
        (static_cast<uint16_t>(static_cast<uint8_t>(r0 ^ r2)) << 8u));
}

CHEETAH_NOINLINE uint32_t gf32_dot_tail64_gfni(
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

static CHEETAH_FORCE_INLINE uint8_t h_or_u8_128(__m128i x) noexcept {
    x = _mm_or_si128(x, _mm_srli_si128(x, 8));
    uint64_t w = static_cast<uint64_t>(_mm_cvtsi128_si64(x));
    w |= (w >> 32u);
    w |= (w >> 16u);
    w |= (w >> 8u);
    return static_cast<uint8_t>(w & 0xFFu);
}

static CHEETAH_FORCE_INLINE uint8_t h_or_u8(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    return h_or_u8_128(_mm_or_si128(lo, hi));
}

static CHEETAH_FORCE_INLINE uint8_t h_xor_u8(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i x = _mm_xor_si128(lo, hi);
    x = _mm_xor_si128(x, _mm_srli_si128(x, 8));
    uint64_t w = static_cast<uint64_t>(_mm_cvtsi128_si64(x));
    w ^= (w >> 32u);
    w ^= (w >> 16u);
    w ^= (w >> 8u);
    return static_cast<uint8_t>(w & 0xFFu);
}

// ============================================================================
// 1. Field-independent 64B-aligned bytewise primitives
// ============================================================================

CHEETAH_NOINLINE uint8_t or_reduce_gfni(const uint8_t* __restrict buf, size_t len) noexcept {
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    size_t i = 0u;
    for (; i + 128u <= len; i += 128u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 32u));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 64u));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 96u));
        a0 = _mm256_or_si256(a0, _mm256_or_si256(v0, v2));
        a1 = _mm256_or_si256(a1, _mm256_or_si256(v1, v3));
    }
    for (; i + 32u <= len; i += 32u) {
        a0 = _mm256_or_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i)));
    }
    uint8_t acc = h_or_u8(_mm256_or_si256(a0, a1));
    for (; i < len; ++i) acc = static_cast<uint8_t>(acc | buf[i]);
    return acc;
}

CHEETAH_NOINLINE uint8_t xor_and_or_reduce_gfni(uint8_t* __restrict dst,
                                                const uint8_t* __restrict src,
                                                size_t len) noexcept {
    if (src == nullptr) return or_reduce_gfni(dst, len);
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    size_t i = 0u;
    for (; i + 64u <= len; i += 64u) {
        const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u));
        const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
        const __m256i r0 = _mm256_xor_si256(d0, s0);
        const __m256i r1 = _mm256_xor_si256(d1, s1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), r1);
        a0 = _mm256_or_si256(a0, r0);
        a1 = _mm256_or_si256(a1, r1);
    }
    for (; i + 32u <= len; i += 32u) {
        const __m256i r0 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), r0);
        a0 = _mm256_or_si256(a0, r0);
    }
    uint8_t acc = h_or_u8(_mm256_or_si256(a0, a1));
    for (; i < len; ++i) {
        const uint8_t r = static_cast<uint8_t>(dst[i] ^ src[i]);
        dst[i] = r;
        acc = static_cast<uint8_t>(acc | r);
    }
    return acc;
}

CHEETAH_NOINLINE uint8_t xor_cmp_or_reduce_gfni(const uint8_t* __restrict a,
                                                const uint8_t* __restrict b,
                                                size_t len) noexcept {
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    size_t i = 0u;
    for (; i + 64u <= len; i += 64u) {
        const __m256i x0 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
        const __m256i x1 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32u)));
        acc0 = _mm256_or_si256(acc0, x0);
        acc1 = _mm256_or_si256(acc1, x1);
    }
    for (; i + 32u <= len; i += 32u) {
        const __m256i x0 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
        acc0 = _mm256_or_si256(acc0, x0);
    }
    uint8_t acc = h_or_u8(_mm256_or_si256(acc0, acc1));
    for (; i < len; ++i) acc = static_cast<uint8_t>(acc | static_cast<uint8_t>(a[i] ^ b[i]));
    return acc;
}

CHEETAH_NOINLINE void mem_xor_gfni(uint8_t* __restrict dst,
                                   const uint8_t* __restrict src,
                                   size_t len) noexcept {
    size_t i = 0u;
    for (; i + 128u <= len; i += 128u) {
        const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u));
        const __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 64u));
        const __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 96u));
        const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
        const __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
        const __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d0, s0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_xor_si256(d1, s1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), _mm256_xor_si256(d2, s2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), _mm256_xor_si256(d3, s3));
    }
    for (; i + 32u <= len; i += 32u) {
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(dst + i),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)),
                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))));
    }
    for (; i < len; ++i) dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
}

CHEETAH_NOINLINE void mem_xor_acc2_gfni(uint8_t* __restrict dst,
                                        const uint8_t* __restrict a,
                                        const uint8_t* __restrict b,
                                        size_t len) noexcept {
    size_t i = 0u;
    for (; i + 128u <= len; i += 128u) {
        const __m256i x0 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
        const __m256i x1 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32u)));
        const __m256i x2 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 64u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 64u)));
        const __m256i x3 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 96u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 96u)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), x0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)), x1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 64u)), x2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 96u)), x3));
    }
    for (; i + 32u <= len; i += 32u) {
        const __m256i x0 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), x0));
    }
    for (; i < len; ++i) dst[i] = static_cast<uint8_t>(dst[i] ^ a[i] ^ b[i]);
}

CHEETAH_NOINLINE void mem_xor3_gfni(uint8_t* __restrict dst,
                                    const uint8_t* __restrict a,
                                    const uint8_t* __restrict b,
                                    size_t len) noexcept {
    size_t i = 0u;
    for (; i + 128u <= len; i += 128u) {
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
    for (; i + 32u <= len; i += 32u) {
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(dst + i),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i))));
    }
    for (; i < len; ++i) dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
}

// ============================================================================
// 2. Deterministic first-nonzero / first-diff lane scanners
// ============================================================================

CHEETAH_NOINLINE size_t first_nonzero_lane_gf8_gfni(const uint8_t* buf, size_t len) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    size_t i = 0u;
    for (; i + 32u <= len; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
        const uint32_t nz = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, zero)));
        if (nz != 0u) return i + static_cast<size_t>(ctz32(nz));
    }
    for (; i < len; ++i) {
        if (buf[i] != 0u) return i;
    }
    return ~size_t{0u};
}

CHEETAH_NOINLINE size_t first_diff_lane_gf8_gfni(
    const uint8_t* a, const uint8_t* b, size_t len) noexcept {
    size_t i = 0u;
    for (; i + 32u <= len; i += 32u) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const uint32_t nz = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)));
        if (nz != 0u) return i + static_cast<size_t>(ctz32(nz));
    }
    for (; i < len; ++i) {
        if (a[i] != b[i]) return i;
    }
    return ~size_t{0u};
}

CHEETAH_NOINLINE size_t first_nonzero_lane_gf16_gfni(
    const uint8_t* buf, size_t len, bool planar_altmap) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    if (planar_altmap) {
        size_t i = 0u;
        for (; i + 64u <= len; i += 64u) {
            const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
            const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 32u));
            const __m256i comb = _mm256_or_si256(lo, hi);
            const uint32_t nz = ~static_cast<uint32_t>(
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(comb, zero)));
            if (nz != 0u) return (i >> 1u) + static_cast<size_t>(ctz32(nz));
        }
        return ~size_t{0u};
    }
    size_t i = 0u;
    for (; i + 32u <= len; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
        const uint32_t nz = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, zero)));
        if (nz != 0u) return (i + static_cast<size_t>(ctz32(nz))) >> 1u;
    }
    for (; i + 2u <= len; i += 2u) {
        if ((buf[i] | buf[i + 1u]) != 0u) return i >> 1u;
    }
    return ~size_t{0u};
}

CHEETAH_NOINLINE size_t first_diff_lane_gf16_gfni(
    const uint8_t* a, const uint8_t* b, size_t len, bool planar_altmap) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    if (planar_altmap) {
        size_t i = 0u;
        for (; i + 64u <= len; i += 64u) {
            const __m256i d0 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
            const __m256i d1 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32u)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32u)));
            const uint32_t nz = ~static_cast<uint32_t>(
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_or_si256(d0, d1), zero)));
            if (nz != 0u) return (i >> 1u) + static_cast<size_t>(ctz32(nz));
        }
        return ~size_t{0u};
    }
    size_t i = 0u;
    for (; i + 32u <= len; i += 32u) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const uint32_t nz = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)));
        if (nz != 0u) return (i + static_cast<size_t>(ctz32(nz))) >> 1u;
    }
    for (; i + 2u <= len; i += 2u) {
        if (((a[i] ^ b[i]) | (a[i + 1u] ^ b[i + 1u])) != 0u) return i >> 1u;
    }
    return ~size_t{0u};
}

CHEETAH_NOINLINE size_t first_nonzero_lane_gf32_gfni(const uint8_t* buf, size_t len) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    size_t i = 0u;
    for (; i + 128u <= len; i += 128u) {
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 32u));
        const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 64u));
        const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 96u));
        const __m256i comb = _mm256_or_si256(_mm256_or_si256(b0, b1), _mm256_or_si256(b2, b3));
        const uint32_t nz = ~static_cast<uint32_t>(
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(comb, zero)));
        if (nz != 0u) return (i >> 2u) + static_cast<size_t>(ctz32(nz));
    }
    if (i + 64u <= len) {
        const __m128i z128 = _mm_setzero_si128();
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i + 16u));
        const __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i + 32u));
        const __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i + 48u));
        const __m128i comb = _mm_or_si128(_mm_or_si128(b0, b1), _mm_or_si128(b2, b3));
        const uint32_t nz = (~static_cast<uint32_t>(
            _mm_movemask_epi8(_mm_cmpeq_epi8(comb, z128)))) & 0xFFFFu;
        if (nz != 0u) return (i >> 2u) + static_cast<size_t>(ctz32(nz));
    }
    return ~size_t{0u};
}

CHEETAH_NOINLINE size_t first_diff_lane_gf32_gfni(
    const uint8_t* a, const uint8_t* b, size_t len) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    size_t i = 0u;
    for (; i + 128u <= len; i += 128u) {
        const __m256i d0 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
        const __m256i d1 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32u)));
        const __m256i d2 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 64u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 64u)));
        const __m256i d3 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 96u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 96u)));
        const __m256i comb = _mm256_or_si256(_mm256_or_si256(d0, d1), _mm256_or_si256(d2, d3));
        const uint32_t nz = ~static_cast<uint32_t>(
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(comb, zero)));
        if (nz != 0u) return (i >> 2u) + static_cast<size_t>(ctz32(nz));
    }
    if (i + 64u <= len) {
        const __m128i z128 = _mm_setzero_si128();
        const __m128i d0 = _mm_xor_si128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        const __m128i d1 = _mm_xor_si128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 16u)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 16u)));
        const __m128i d2 = _mm_xor_si128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 32u)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 32u)));
        const __m128i d3 = _mm_xor_si128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 48u)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 48u)));
        const __m128i comb = _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3));
        const uint32_t nz = (~static_cast<uint32_t>(
            _mm_movemask_epi8(_mm_cmpeq_epi8(comb, z128)))) & 0xFFFFu;
        if (nz != 0u) return (i >> 2u) + static_cast<size_t>(ctz32(nz));
    }
    return ~size_t{0u};
}

// ============================================================================
// 3. Native-packet multi-column syndrome projection dot products
// ============================================================================

CHEETAH_NOINLINE void project_dot_gf8_gfni(const uint8_t* __restrict syn_row,
                                           const uint8_t* const* __restrict weight_cols,
                                           uint32_t num_cols,
                                           size_t len,
                                           uint8_t* __restrict acc_out) noexcept {
    if (num_cols == 4u) {
        const uint8_t* __restrict w0 = weight_cols[0];
        const uint8_t* __restrict w1 = weight_cols[1];
        const uint8_t* __restrict w2 = weight_cols[2];
        const uint8_t* __restrict w3 = weight_cols[3];
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        size_t i = 0u;
        for (; i + 32u <= len; i += 32u) {
            const __m256i sv = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i)));
            a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(
                sv, iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i)))));
            a1 = _mm256_xor_si256(a1, _mm256_gf2p8mul_epi8(
                sv, iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i)))));
            a2 = _mm256_xor_si256(a2, _mm256_gf2p8mul_epi8(
                sv, iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + i)))));
            a3 = _mm256_xor_si256(a3, _mm256_gf2p8mul_epi8(
                sv, iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + i)))));
        }
        uint8_t r0 = t_iso(h_xor_u8(a0)), r1 = t_iso(h_xor_u8(a1)),
                r2 = t_iso(h_xor_u8(a2)), r3 = t_iso(h_xor_u8(a3));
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
        __m256i ac = _mm256_setzero_si256();
        size_t i = 0u;
        for (; i + 32u <= len; i += 32u) {
            const __m256i sv = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i)));
            const __m256i wv = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i)));
            ac = _mm256_xor_si256(ac, _mm256_gf2p8mul_epi8(sv, wv));
        }
        uint8_t rc = t_iso(h_xor_u8(ac));
        if (i < len) rc ^= s_gf8_dot_tail(syn_row, wc, i, len);
        acc_out[c] ^= rc;
    }
}

CHEETAH_NOINLINE void project_dot_gf16_gfni(const uint8_t* __restrict syn_row,
                                            const uint8_t* const* __restrict weight_cols,
                                            uint32_t num_cols,
                                            size_t len,
                                            uint8_t alpha,
                                            bool planar_altmap,
                                            uint16_t* __restrict acc_out) noexcept {
    const size_t full64 = len & ~size_t{63u};
    if (planar_altmap) {
        if (num_cols == 2u) {
            const uint8_t* __restrict w0 = weight_cols[0];
            const uint8_t* __restrict w1 = weight_cols[1];
            __m256i c0_p0 = _mm256_setzero_si256();
            __m256i c0_p1 = _mm256_setzero_si256();
            __m256i c0_p2 = _mm256_setzero_si256();
            __m256i c1_p0 = _mm256_setzero_si256();
            __m256i c1_p1 = _mm256_setzero_si256();
            __m256i c1_p2 = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (size_t i = 0u; i < full64; i += 64u) {
                const __m256i a0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i)));
                const __m256i a1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 32u)));
                const __m256i as = _mm256_xor_si256(a0, a1);
                {
                    const __m256i b0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i)));
                    const __m256i b1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i + 32u)));
                    c0_p0 = _mm256_xor_si256(c0_p0, _mm256_gf2p8mul_epi8(a0, b0));
                    c0_p1 = _mm256_xor_si256(c0_p1, _mm256_gf2p8mul_epi8(a1, b1));
                    c0_p2 = _mm256_xor_si256(c0_p2, _mm256_gf2p8mul_epi8(as, _mm256_xor_si256(b0, b1)));
                }
                {
                    const __m256i b0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i)));
                    const __m256i b1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i + 32u)));
                    c1_p0 = _mm256_xor_si256(c1_p0, _mm256_gf2p8mul_epi8(a0, b0));
                    c1_p1 = _mm256_xor_si256(c1_p1, _mm256_gf2p8mul_epi8(a1, b1));
                    c1_p2 = _mm256_xor_si256(c1_p2, _mm256_gf2p8mul_epi8(as, _mm256_xor_si256(b0, b1)));
                }
            }
            const uint8_t q0_0 = t_iso(h_xor_u8(c0_p0)), q0_1 = t_iso(h_xor_u8(c0_p1)), q0_2 = t_iso(h_xor_u8(c0_p2));
            const uint8_t q1_0 = t_iso(h_xor_u8(c1_p0)), q1_1 = t_iso(h_xor_u8(c1_p1)), q1_2 = t_iso(h_xor_u8(c1_p2));
            acc_out[0] ^= static_cast<uint16_t>(
                static_cast<uint8_t>(q0_0 ^ s_gf8_mul(alpha, q0_1)) |
                (static_cast<uint16_t>(static_cast<uint8_t>(q0_0 ^ q0_2)) << 8u));
            acc_out[1] ^= static_cast<uint16_t>(
                static_cast<uint8_t>(q1_0 ^ s_gf8_mul(alpha, q1_1)) |
                (static_cast<uint16_t>(static_cast<uint8_t>(q1_0 ^ q1_2)) << 8u));
            return;
        }
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            __m256i p0 = _mm256_setzero_si256();
            __m256i p1 = _mm256_setzero_si256();
            __m256i p2 = _mm256_setzero_si256();
            for (size_t i = 0u; i < full64; i += 64u) {
                const __m256i a0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i)));
                const __m256i a1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 32u)));
                const __m256i b0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i)));
                const __m256i b1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + 32u)));
                p0 = _mm256_xor_si256(p0, _mm256_gf2p8mul_epi8(a0, b0));
                p1 = _mm256_xor_si256(p1, _mm256_gf2p8mul_epi8(a1, b1));
                p2 = _mm256_xor_si256(p2, _mm256_gf2p8mul_epi8(
                    _mm256_xor_si256(a0, a1), _mm256_xor_si256(b0, b1)));
            }
            const uint8_t r0 = t_iso(h_xor_u8(p0)), r1 = t_iso(h_xor_u8(p1)), r2 = t_iso(h_xor_u8(p2));
            acc_out[c] ^= static_cast<uint16_t>(
                static_cast<uint8_t>(r0 ^ s_gf8_mul(alpha, r1)) |
                (static_cast<uint16_t>(static_cast<uint8_t>(r0 ^ r2)) << 8u));
        }
        return;
    }

    // Interleaved GF(2^16): in-lane deinterleave via vpshufb + unpacklo/hi_epi64 (0 vpermq).
    const __m256i shuf = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    if (num_cols == 2u) {
        // XFER-06: Single-pass 2-column fused interleaved GF(2^16) projection.
        // Pin `shuf` so Clang keeps 1-reg vpshufb + vpunpcklqdq/hqdq (4 uops) instead of
        // expanding to 4 broadcast masks + vpblendd. Peak: 6 acc + 1 shuf + 3 syn + 3 tmp = 13 <= 16 YMMs.
        __m256i shuf_reg = shuf;
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+x"(shuf_reg));
#endif
        const uint8_t* __restrict w0 = weight_cols[0];
        const uint8_t* __restrict w1 = weight_cols[1];
        __m256i c0_p0 = _mm256_setzero_si256();
        __m256i c0_p1 = _mm256_setzero_si256();
        __m256i c0_p2 = _mm256_setzero_si256();
        __m256i c1_p0 = _mm256_setzero_si256();
        __m256i c1_p1 = _mm256_setzero_si256();
        __m256i c1_p2 = _mm256_setzero_si256();
        for (size_t i = 0u; i < full64; i += 64u) {
            const uint8_t* sp = pin_ptr(syn_row + i);
            const __m256i ta0 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)), shuf_reg);
            const __m256i ta1 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u)), shuf_reg);
            const __m256i a0 = iso256(_mm256_unpacklo_epi64(ta0, ta1));
            const __m256i a1 = iso256(_mm256_unpackhi_epi64(ta0, ta1));
            const __m256i as = _mm256_xor_si256(a0, a1);
            {
                const uint8_t* wp = pin_ptr(w0 + i);
                const __m256i tb0 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)), shuf_reg);
                const __m256i tb1 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 32u)), shuf_reg);
                __m256i b0 = iso256(_mm256_unpacklo_epi64(tb0, tb1));
                const __m256i b1 = iso256(_mm256_unpackhi_epi64(tb0, tb1));
                c0_p0 = _mm256_xor_si256(c0_p0, _mm256_gf2p8mul_epi8(a0, b0));
                c0_p1 = _mm256_xor_si256(c0_p1, _mm256_gf2p8mul_epi8(a1, b1));
                b0 = _mm256_xor_si256(b0, b1);
                c0_p2 = _mm256_xor_si256(c0_p2, _mm256_gf2p8mul_epi8(as, b0));
            }
            {
                const uint8_t* wp = pin_ptr(w1 + i);
                const __m256i tb0 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)), shuf_reg);
                const __m256i tb1 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 32u)), shuf_reg);
                __m256i b0 = iso256(_mm256_unpacklo_epi64(tb0, tb1));
                const __m256i b1 = iso256(_mm256_unpackhi_epi64(tb0, tb1));
                c1_p0 = _mm256_xor_si256(c1_p0, _mm256_gf2p8mul_epi8(a0, b0));
                c1_p1 = _mm256_xor_si256(c1_p1, _mm256_gf2p8mul_epi8(a1, b1));
                b0 = _mm256_xor_si256(b0, b1);
                c1_p2 = _mm256_xor_si256(c1_p2, _mm256_gf2p8mul_epi8(as, b0));
            }
        }
        acc_out[0] ^= fold_gf16_epilogue(t_iso(h_xor_u8(c0_p0)), t_iso(h_xor_u8(c0_p1)), t_iso(h_xor_u8(c0_p2)), alpha);
        acc_out[1] ^= fold_gf16_epilogue(t_iso(h_xor_u8(c1_p0)), t_iso(h_xor_u8(c1_p1)), t_iso(h_xor_u8(c1_p2)), alpha);
        return;
    }
    for (uint32_t c = 0u; c < num_cols; ++c) {
        const uint8_t* __restrict wc = weight_cols[c];
        __m256i p0 = _mm256_setzero_si256();
        __m256i p1 = _mm256_setzero_si256();
        __m256i p2 = _mm256_setzero_si256();
        for (size_t i = 0u; i < full64; i += 64u) {
            const __m256i ta0 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i)), shuf);
            const __m256i ta1 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 32u)), shuf);
            const __m256i a0 = iso256(_mm256_unpacklo_epi64(ta0, ta1));
            const __m256i a1 = iso256(_mm256_unpackhi_epi64(ta0, ta1));
            const __m256i tb0 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i)), shuf);
            const __m256i tb1 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + 32u)), shuf);
            const __m256i b0 = iso256(_mm256_unpacklo_epi64(tb0, tb1));
            const __m256i b1 = iso256(_mm256_unpackhi_epi64(tb0, tb1));
            p0 = _mm256_xor_si256(p0, _mm256_gf2p8mul_epi8(a0, b0));
            p1 = _mm256_xor_si256(p1, _mm256_gf2p8mul_epi8(a1, b1));
            p2 = _mm256_xor_si256(p2, _mm256_gf2p8mul_epi8(
                _mm256_xor_si256(a0, a1), _mm256_xor_si256(b0, b1)));
        }
        const uint8_t r0 = t_iso(h_xor_u8(p0)), r1 = t_iso(h_xor_u8(p1)), r2 = t_iso(h_xor_u8(p2));
        acc_out[c] ^= static_cast<uint16_t>(
            static_cast<uint8_t>(r0 ^ s_gf8_mul(alpha, r1)) |
            (static_cast<uint16_t>(static_cast<uint8_t>(r0 ^ r2)) << 8u));
    }
}

CHEETAH_NOINLINE uint32_t project_dot_gf32_col_128_gfni(const uint8_t* __restrict syn_row,
                                                        const uint8_t* __restrict wc,
                                                        size_t full_len,
                                                        uint8_t alpha,
                                                        uint16_t beta) noexcept {
    // 9 GF(2^8) byte-plane accumulators + 4 temps = 13 <= 16 YMMs (0 spills on GCC/Clang).
    // Folds `alpha` & `beta` ONCE in the scalar epilogue (9 vs 12 vgf2p8mulb, 0 in-loop v_alpha!).
    __m256i q00 = _mm256_setzero_si256();
    __m256i q01 = _mm256_setzero_si256();
    __m256i q02 = _mm256_setzero_si256();
    __m256i q10 = _mm256_setzero_si256();
    __m256i q11 = _mm256_setzero_si256();
    __m256i q12 = _mm256_setzero_si256();
    __m256i q20 = _mm256_setzero_si256();
    __m256i q21 = _mm256_setzero_si256();
    __m256i q22 = _mm256_setzero_si256();

    for (size_t i = 0u; i < full_len; i += 128u) {
        // 3 disjoint L1d-hot sub-blocks with separate pin_ptr barriers so neither GCC nor
        // Clang extends live ranges of a0..a3 / b0..b3 across blocks (peak 14 <= 16 YMMs!).
        {
            const uint8_t* sp = pin_ptr(syn_row + i);
            const uint8_t* wp = pin_ptr(wc + i);
            __m256i a0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
            const __m256i a1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u)));
            __m256i b0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)));
            const __m256i b1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 32u)));
            q00 = _mm256_xor_si256(q00, _mm256_gf2p8mul_epi8(a0, b0));
            q01 = _mm256_xor_si256(q01, _mm256_gf2p8mul_epi8(a1, b1));
            a0 = _mm256_xor_si256(a0, a1);
            b0 = _mm256_xor_si256(b0, b1);
            q02 = _mm256_xor_si256(q02, _mm256_gf2p8mul_epi8(a0, b0));
        }
        {
            const uint8_t* sp = pin_ptr(syn_row + i);
            const uint8_t* wp = pin_ptr(wc + i);
            __m256i a2 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 64u)));
            const __m256i a3 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 96u)));
            __m256i b2 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 64u)));
            const __m256i b3 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 96u)));
            q10 = _mm256_xor_si256(q10, _mm256_gf2p8mul_epi8(a2, b2));
            q11 = _mm256_xor_si256(q11, _mm256_gf2p8mul_epi8(a3, b3));
            a2 = _mm256_xor_si256(a2, a3);
            b2 = _mm256_xor_si256(b2, b3);
            q12 = _mm256_xor_si256(q12, _mm256_gf2p8mul_epi8(a2, b2));
        }
        {
            const uint8_t* sp = pin_ptr(syn_row + i);
            const uint8_t* wp = pin_ptr(wc + i);
            __m256i s0 = iso256(_mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 64u))));
            const __m256i s1 = iso256(_mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 96u))));
            __m256i t0 = iso256(_mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 64u))));
            const __m256i t1 = iso256(_mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 32u)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 96u))));
            q20 = _mm256_xor_si256(q20, _mm256_gf2p8mul_epi8(s0, t0));
            q21 = _mm256_xor_si256(q21, _mm256_gf2p8mul_epi8(s1, t1));
            s0 = _mm256_xor_si256(s0, s1);
            t0 = _mm256_xor_si256(t0, t1);
            q22 = _mm256_xor_si256(q22, _mm256_gf2p8mul_epi8(s0, t0));
        }
    }

    const uint16_t q_lo = fold_gf16_epilogue(t_iso(h_xor_u8(q00)), t_iso(h_xor_u8(q01)), t_iso(h_xor_u8(q02)), alpha);
    const uint16_t q_hi = fold_gf16_epilogue(t_iso(h_xor_u8(q10)), t_iso(h_xor_u8(q11)), t_iso(h_xor_u8(q12)), alpha);
    const uint16_t q_sm = fold_gf16_epilogue(t_iso(h_xor_u8(q20)), t_iso(h_xor_u8(q21)), t_iso(h_xor_u8(q22)), alpha);
    return static_cast<uint32_t>(
               static_cast<uint16_t>(q_lo ^ s_gf16_mul(beta, q_hi, alpha))) |
           (static_cast<uint32_t>(static_cast<uint16_t>(q_lo ^ q_sm)) << 16u);
}

// XFER-06: Fused 2-column 64B quarter-lane tail for GF(2^32) (reuses syn_row XMMs across
// both columns; for the 128B full-packet loop, 18 Karatsuba accumulators exceed 16 YMMs so
// #987 A/B retains the 0-spill 9-acc single-column loop on AVX2+GFNI while AVX-512+GFNI
// fuses all 18 accumulators in 32 ZMMs for +15.2% gain!).
static CHEETAH_FORCE_INLINE uint32_t gf32_dot_tail64_eval_gfni(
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

CHEETAH_NOINLINE void gf32_dot_tail64_2col_gfni(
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
    out0 ^= gf32_dot_tail64_eval_gfni(a0, a1, a2, a3, s0, s1, w0, alpha, beta);
    out1 ^= gf32_dot_tail64_eval_gfni(a0, a1, a2, a3, s0, s1, w1, alpha, beta);
}

CHEETAH_NOINLINE void project_dot_gf32_gfni(const uint8_t* __restrict syn_row,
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
            r0 ^= project_dot_gf32_col_128_gfni(syn_row, w0, full_len, alpha, beta);
            r1 ^= project_dot_gf32_col_128_gfni(syn_row, w1, full_len, alpha, beta);
        }
        if (full_len + 64u <= len) {
            gf32_dot_tail64_2col_gfni(syn_row + full_len, w0 + full_len, w1 + full_len,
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
            res = project_dot_gf32_col_128_gfni(syn_row, wc, full_len, alpha, beta);
        }
        if (full_len + 64u <= len) {
            res ^= gf32_dot_tail64_gfni(syn_row + full_len, wc + full_len, alpha, beta);
        }
        acc_out[c] ^= res;
    }
}

// ============================================================================
// 4. Constant-scalar row multiply / multiply-accumulate
// ============================================================================

CHEETAH_NOINLINE void scale_gf8_gfni(
    uint8_t* dst, const uint8_t* src, size_t len, uint8_t c, bool xor_acc) noexcept {
    if (c == 0u) {
        if (!xor_acc) std::memset(dst, 0, len);
        return;
    }
    if (c == 1u) {
        if (xor_acc) mem_xor_gfni(dst, src, len);
        else if (dst != src) std::memcpy(dst, src, len);
        return;
    }
    const __m256i vc = gf256_mulmat_256(c);
    size_t i = 0u;
    if (xor_acc) {
        for (; i + 64u <= len; i += 64u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                _mm256_xor_si256(d0, gf256_mul_m256(s0, vc)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u),
                                _mm256_xor_si256(d1, gf256_mul_m256(s1, vc)));
        }
        for (; i + 32u <= len; i += 32u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                _mm256_xor_si256(d0, gf256_mul_m256(s0, vc)));
        }
        if (i < len) s_gf8_scale_tail(dst, src, i, len, c, true);
    } else {
        for (; i + 64u <= len; i += 64u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), gf256_mul_m256(s0, vc));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u),
                                gf256_mul_m256(s1, vc));
        }
        for (; i + 32u <= len; i += 32u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), gf256_mul_m256(s0, vc));
        }
        if (i < len) s_gf8_scale_tail(dst, src, i, len, c, false);
    }
}

CHEETAH_NOINLINE void scale_gf16_gfni(uint8_t* dst,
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
        if (xor_acc) mem_xor_gfni(dst, src, len);
        else if (dst != src) std::memcpy(dst, src, len);
        return;
    }
    const uint8_t w0 = static_cast<uint8_t>(c & 0xFFu);
    const uint8_t w1 = static_cast<uint8_t>(c >> 8u);
    if (w1 == 0u) {
        // Subfield GF(2^8) scalar: multiplies both lo & hi byte planes identically!
        scale_gf8_gfni(dst, src, len, w0, xor_acc);
        return;
    }
    const __m256i vk0 = gf256_mulmat_256(w0);
    const __m256i vk1 = gf256_mulmat_256(s_gf8_mul(alpha, w1));
    const __m256i vk2 = gf256_mulmat_256(static_cast<uint8_t>(w0 ^ w1));

    if (planar_altmap) {
        if (xor_acc) {
            for (size_t i = 0u; i + 64u <= len; i += 64u) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
                const __m256i p0 = gf256_mul_m256(a0, vk0);
                const __m256i p1 = gf256_mul_m256(a1, vk1);
                const __m256i p2 = gf256_mul_m256(_mm256_xor_si256(a0, a1), vk2);
                const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
                const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                    _mm256_xor_si256(d0, _mm256_xor_si256(p0, p1)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u),
                                    _mm256_xor_si256(d1, _mm256_xor_si256(p0, p2)));
            }
        } else {
            for (size_t i = 0u; i + 64u <= len; i += 64u) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
                const __m256i p0 = gf256_mul_m256(a0, vk0);
                const __m256i p1 = gf256_mul_m256(a1, vk1);
                const __m256i p2 = gf256_mul_m256(_mm256_xor_si256(a0, a1), vk2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(p0, p1));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u),
                                    _mm256_xor_si256(p0, p2));
            }
        }
        return;
    }

    // Interleaved GF(2^16): in-lane deinterleave -> 3-mul Karatsuba -> in-lane reinterleave.
    const __m256i shuf_de = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    const __m256i shuf_re = _mm256_setr_epi8(
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
    if (xor_acc) {
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
            const __m256i t0 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), shuf_de);
            const __m256i t1 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), shuf_de);
            const __m256i a0 = _mm256_unpacklo_epi64(t0, t1);
            const __m256i a1 = _mm256_unpackhi_epi64(t0, t1);
            const __m256i p0 = gf256_mul_m256(a0, vk0);
            const __m256i rlo = _mm256_xor_si256(p0, gf256_mul_m256(a1, vk1));
            const __m256i rhi = _mm256_xor_si256(
                p0, gf256_mul_m256(_mm256_xor_si256(a0, a1), vk2));
            const __m256i o0 = _mm256_shuffle_epi8(_mm256_unpacklo_epi64(rlo, rhi), shuf_re);
            const __m256i o1 = _mm256_shuffle_epi8(_mm256_unpackhi_epi64(rlo, rhi), shuf_re);
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), o0));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i + 32u),
                _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)), o1));
        }
    } else {
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
            const __m256i t0 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), shuf_de);
            const __m256i t1 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), shuf_de);
            const __m256i a0 = _mm256_unpacklo_epi64(t0, t1);
            const __m256i a1 = _mm256_unpackhi_epi64(t0, t1);
            const __m256i p0 = gf256_mul_m256(a0, vk0);
            const __m256i rlo = _mm256_xor_si256(p0, gf256_mul_m256(a1, vk1));
            const __m256i rhi = _mm256_xor_si256(
                p0, gf256_mul_m256(_mm256_xor_si256(a0, a1), vk2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                _mm256_shuffle_epi8(_mm256_unpacklo_epi64(rlo, rhi), shuf_re));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u),
                                _mm256_shuffle_epi8(_mm256_unpackhi_epi64(rlo, rhi), shuf_re));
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

static CHEETAH_FORCE_INLINE void mul16_mem(
    __m256i lo, __m256i hi, const uint8_t* k0, const uint8_t* k1, const uint8_t* k2,
    __m256i& out_lo, __m256i& out_hi) noexcept {
    const __m256i s = _mm256_xor_si256(lo, hi);
    const __m256i p0 = gf256_mul_m256(lo, bc_u8_mem(k0));
    const __m256i p1 = gf256_mul_m256(hi, bc_u8_mem(k1));
    const __m256i p2 = gf256_mul_m256(s, bc_u8_mem(k2));
    out_lo = _mm256_xor_si256(p0, p1);
    out_hi = _mm256_xor_si256(p0, p2);
}

static CHEETAH_FORCE_INLINE void mul16_mem128(
    __m128i lo, __m128i hi, const uint8_t* k0, const uint8_t* k1, const uint8_t* k2,
    __m128i& out_lo, __m128i& out_hi) noexcept {
    const __m128i s = _mm_xor_si128(lo, hi);
    const __m128i p0 = gf256_mul_m128(lo, bc_u8_mem128(k0));
    const __m128i p1 = gf256_mul_m128(hi, bc_u8_mem128(k1));
    const __m128i p2 = gf256_mul_m128(s, bc_u8_mem128(k2));
    out_lo = _mm_xor_si128(p0, p1);
    out_hi = _mm_xor_si128(p0, p2);
}

CHEETAH_NOINLINE void gf32_scale_tail64_gfni(
    uint8_t* dp, const uint8_t* sp, const Scale32Consts& sc, bool xor_acc) noexcept {
    const Scale32Consts* cp = pin_ptr(&sc);
    const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp));
    const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16u));
    const __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32u));
    const __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48u));
    __m128i p00, p01, p10, p11, p20, p21;
    mul16_mem128(a0, a1, &cp->m0_k0, &cp->m0_k1, &cp->m0_k2, p00, p01);
    mul16_mem128(a2, a3, &cp->m1_k0, &cp->m1_k1, &cp->m1_k2, p10, p11);
    mul16_mem128(_mm_xor_si128(a0, a2), _mm_xor_si128(a1, a3),
                 &cp->m2_k0, &cp->m2_k1, &cp->m2_k2, p20, p21);
    __m128i r0 = _mm_xor_si128(p00, p10);
    __m128i r1 = _mm_xor_si128(p01, p11);
    __m128i r2 = _mm_xor_si128(p00, p20);
    __m128i r3 = _mm_xor_si128(p01, p21);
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

CHEETAH_NOINLINE_COLD void scale_gf32_whi0_cold(uint8_t* dst, const uint8_t* src, size_t len, uint16_t w_lo, uint8_t alpha, bool xor_acc) noexcept;
CHEETAH_NOINLINE_COLD void scale_gf32_interleaved_whi0_cold(uint8_t* dst, const uint8_t* src, size_t len, uint16_t w_lo, uint8_t alpha, bool xor_acc) noexcept;

CHEETAH_NOINLINE void scale_gf32_gfni(uint8_t* dst,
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
        if (xor_acc) mem_xor_gfni(dst, src, len);
        else if (dst != src) std::memcpy(dst, src, len);
        return;
    }
    const uint16_t w_lo = static_cast<uint16_t>(c & 0xFFFFu);
    const uint16_t w_hi = static_cast<uint16_t>(c >> 16u);
    if (w_hi == 0u && (w_lo >> 8u) == 0u) {
        // Pure GF(2^8) subfield scalar: scales all 4 byte planes identically (incl. 64B tail)!
        scale_gf8_gfni(dst, src, len, static_cast<uint8_t>(w_lo), xor_acc);
        return;
    }
    if (w_hi == 0u) [[unlikely]] {
        scale_gf32_whi0_cold(dst, src, len, w_lo, alpha, xor_acc);
        return;
    }

    Scale32Consts sc{};
    fill_m16(w_lo, alpha, sc.m0_k0, sc.m0_k1, sc.m0_k2);
    fill_m16(s_gf16_mul(beta, w_hi, alpha), alpha, sc.m1_k0, sc.m1_k1, sc.m1_k2);
    fill_m16(static_cast<uint16_t>(w_lo ^ w_hi), alpha, sc.m2_k0, sc.m2_k1, sc.m2_k2);

    const size_t full_len = len & ~size_t{127u};
    if (xor_acc) {
        for (size_t i = 0u; i < full_len; i += 128u) {
            const Scale32Consts* cp = pin_ptr(&sc);
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
            const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
            __m256i p00, p01, p10, p11, p20, p21;
            mul16_mem(a0, a1, &cp->m0_k0, &cp->m0_k1, &cp->m0_k2, p00, p01);
            mul16_mem(a2, a3, &cp->m1_k0, &cp->m1_k1, &cp->m1_k2, p10, p11);
            mul16_mem(_mm256_xor_si256(a0, a2), _mm256_xor_si256(a1, a3),
                      &cp->m2_k0, &cp->m2_k1, &cp->m2_k2, p20, p21);
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)),
                                 _mm256_xor_si256(p00, p10)));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i + 32u),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)),
                                 _mm256_xor_si256(p01, p11)));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i + 64u),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 64u)),
                                 _mm256_xor_si256(p00, p20)));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i + 96u),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 96u)),
                                 _mm256_xor_si256(p01, p21)));
        }
    } else {
        for (size_t i = 0u; i < full_len; i += 128u) {
            const Scale32Consts* cp = pin_ptr(&sc);
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
            const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
            __m256i p00, p01, p10, p11, p20, p21;
            mul16_mem(a0, a1, &cp->m0_k0, &cp->m0_k1, &cp->m0_k2, p00, p01);
            mul16_mem(a2, a3, &cp->m1_k0, &cp->m1_k1, &cp->m1_k2, p10, p11);
            mul16_mem(_mm256_xor_si256(a0, a2), _mm256_xor_si256(a1, a3),
                      &cp->m2_k0, &cp->m2_k1, &cp->m2_k2, p20, p21);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(p00, p10));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u),
                                _mm256_xor_si256(p01, p11));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u),
                                _mm256_xor_si256(p00, p20));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u),
                                _mm256_xor_si256(p01, p21));
        }
    }

    if (full_len + 64u <= len) {
        gf32_scale_tail64_gfni(dst + full_len, src + full_len, sc, xor_acc);
    }
}

// 4x4 in-lane byte-plane transpose for 32 interleaved uint32_t (128B) in 4 YMMs (0 cross-lane vpermq).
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

CHEETAH_NOINLINE void gf32_scale_interleaved_tail64_gfni(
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

    const Scale32Consts* cp = pin_ptr(&sc);
    __m128i p00, p01, p10, p11, p20, p21;
    mul16_mem128(a0, a1, &cp->m0_k0, &cp->m0_k1, &cp->m0_k2, p00, p01);
    mul16_mem128(a2, a3, &cp->m1_k0, &cp->m1_k1, &cp->m1_k2, p10, p11);
    mul16_mem128(_mm_xor_si128(a0, a2), _mm_xor_si128(a1, a3),
                 &cp->m2_k0, &cp->m2_k1, &cp->m2_k2, p20, p21);
    const __m128i r0 = _mm_xor_si128(p00, p10);
    const __m128i r1 = _mm_xor_si128(p01, p11);
    const __m128i r2 = _mm_xor_si128(p00, p20);
    const __m128i r3 = _mm_xor_si128(p01, p21);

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

CHEETAH_NOINLINE void scale_gf32_interleaved_gfni(uint8_t* dst,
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
        if (xor_acc) mem_xor_gfni(dst, src, len);
        else if (dst != src) std::memcpy(dst, src, len);
        return;
    }
    const uint16_t w_lo = static_cast<uint16_t>(c & 0xFFFFu);
    const uint16_t w_hi = static_cast<uint16_t>(c >> 16u);
    if (w_hi == 0u && (w_lo >> 8u) == 0u) {
        scale_gf8_gfni(dst, src, len, static_cast<uint8_t>(w_lo), xor_acc);
        return;
    }
    if (w_hi == 0u) [[unlikely]] {
        scale_gf32_interleaved_whi0_cold(dst, src, len, w_lo, alpha, xor_acc);
        return;
    }

    Scale32Consts sc{};
    fill_m16(w_lo, alpha, sc.m0_k0, sc.m0_k1, sc.m0_k2);
    fill_m16(s_gf16_mul(beta, w_hi, alpha), alpha, sc.m1_k0, sc.m1_k1, sc.m1_k2);
    fill_m16(static_cast<uint16_t>(w_lo ^ w_hi), alpha, sc.m2_k0, sc.m2_k1, sc.m2_k2);

    const __m256i shuf = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const size_t full_len = len & ~size_t{127u};
    if (xor_acc) {
        for (size_t i = 0u; i < full_len; i += 128u) {
            const Scale32Consts* cp = pin_ptr(&sc);
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
            __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
            transpose4x4_u32_256(a0, a1, a2, a3, shuf);
            __m256i p00, p01, p10, p11, p20, p21;
            mul16_mem(a0, a1, &cp->m0_k0, &cp->m0_k1, &cp->m0_k2, p00, p01);
            mul16_mem(a2, a3, &cp->m1_k0, &cp->m1_k1, &cp->m1_k2, p10, p11);
            mul16_mem(_mm256_xor_si256(a0, a2), _mm256_xor_si256(a1, a3),
                      &cp->m2_k0, &cp->m2_k1, &cp->m2_k2, p20, p21);
            __m256i o0, o1, o2, o3;
            untranspose4x4_u32_256(_mm256_xor_si256(p00, p10), _mm256_xor_si256(p01, p11),
                                   _mm256_xor_si256(p00, p20), _mm256_xor_si256(p01, p21),
                                   shuf, o0, o1, o2, o3);
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), o0));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i + 32u),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)), o1));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i + 64u),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 64u)), o2));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i + 96u),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 96u)), o3));
        }
    } else {
        for (size_t i = 0u; i < full_len; i += 128u) {
            const Scale32Consts* cp = pin_ptr(&sc);
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
            __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
            transpose4x4_u32_256(a0, a1, a2, a3, shuf);
            __m256i p00, p01, p10, p11, p20, p21;
            mul16_mem(a0, a1, &cp->m0_k0, &cp->m0_k1, &cp->m0_k2, p00, p01);
            mul16_mem(a2, a3, &cp->m1_k0, &cp->m1_k1, &cp->m1_k2, p10, p11);
            mul16_mem(_mm256_xor_si256(a0, a2), _mm256_xor_si256(a1, a3),
                      &cp->m2_k0, &cp->m2_k1, &cp->m2_k2, p20, p21);
            __m256i o0, o1, o2, o3;
            untranspose4x4_u32_256(_mm256_xor_si256(p00, p10), _mm256_xor_si256(p01, p11),
                                   _mm256_xor_si256(p00, p20), _mm256_xor_si256(p01, p21),
                                   shuf, o0, o1, o2, o3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), o0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), o1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), o2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), o3);
        }
    }
    if (full_len + 64u <= len) {
        gf32_scale_interleaved_tail64_gfni(dst + full_len, src + full_len, sc, xor_acc);
    }
}

// ============================================================================
// 5. Elementwise Galois field polynomial evaluation products (strict VEX GFNI)
// ============================================================================

CHEETAH_NOINLINE void pointwise_mul_gf8_gfni(uint8_t* __restrict dst,
                                             const uint8_t* __restrict src,
                                             size_t count) noexcept {
    size_t i = 0u;
    for (; i + 128u <= count; i += 128u) {
        const __m256i a0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)));
        const __m256i a1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)));
        const __m256i a2 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 64u)));
        const __m256i a3 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 96u)));
        const __m256i b0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
        const __m256i b1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)));
        const __m256i b2 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u)));
        const __m256i b3 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), iso256(_mm256_gf2p8mul_epi8(a0, b0)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), iso256(_mm256_gf2p8mul_epi8(a1, b1)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), iso256(_mm256_gf2p8mul_epi8(a2, b2)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), iso256(_mm256_gf2p8mul_epi8(a3, b3)));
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

CHEETAH_NOINLINE void pointwise_mul_gf16_gfni(uint16_t* __restrict dst,
                                              const uint16_t* __restrict src,
                                              size_t count,
                                              uint8_t alpha) noexcept {
    const __m256i shuf_de = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    const __m256i shuf_re = _mm256_setr_epi8(
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
    const __m256i valpha = _mm256_set1_epi8(static_cast<char>(t_iso(alpha)));

    size_t i = 0u;
    for (; i + 32u <= count; i += 32u) {
        auto* dp = reinterpret_cast<__m256i*>(dst + i);
        const auto* sp = reinterpret_cast<const __m256i*>(src + i);
        const __m256i ta0 = _mm256_shuffle_epi8(_mm256_loadu_si256(dp), shuf_de);
        const __m256i ta1 = _mm256_shuffle_epi8(_mm256_loadu_si256(dp + 1), shuf_de);
        const __m256i a0 = iso256(_mm256_unpacklo_epi64(ta0, ta1));
        const __m256i a1 = iso256(_mm256_unpackhi_epi64(ta0, ta1));

        const __m256i tb0 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp), shuf_de);
        const __m256i tb1 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp + 1), shuf_de);
        const __m256i b0 = iso256(_mm256_unpacklo_epi64(tb0, tb1));
        const __m256i b1 = iso256(_mm256_unpackhi_epi64(tb0, tb1));

        const __m256i p0 = _mm256_gf2p8mul_epi8(a0, b0);
        const __m256i p1 = _mm256_gf2p8mul_epi8(_mm256_gf2p8mul_epi8(a1, b1), valpha);
        const __m256i p2 = _mm256_gf2p8mul_epi8(
            _mm256_xor_si256(a0, a1), _mm256_xor_si256(b0, b1));
        const __m256i r0 = iso256(_mm256_xor_si256(p0, p1));
        const __m256i r1 = iso256(_mm256_xor_si256(p0, p2));

        _mm256_storeu_si256(dp, _mm256_shuffle_epi8(_mm256_unpacklo_epi64(r0, r1), shuf_re));
        _mm256_storeu_si256(dp + 1, _mm256_shuffle_epi8(_mm256_unpackhi_epi64(r0, r1), shuf_re));
    }
    if (i < count) {
        s_gf16_pw_tail(dst, src, i, count, alpha);
    }
}

struct Pw32Consts {
    uint8_t alpha;
    uint8_t bk0, bk1, bk2;
};

static CHEETAH_FORCE_INLINE void mul16_dyn_mem_11b(
    __m256i a0, __m256i a1, __m256i b0, __m256i b1, const uint8_t* alphap_11b,
    __m256i& o0, __m256i& o1) noexcept {
    const __m256i p0 = _mm256_gf2p8mul_epi8(a0, b0);
    const __m256i p1 = _mm256_gf2p8mul_epi8(_mm256_gf2p8mul_epi8(a1, b1), bc_u8_raw_mem(alphap_11b));
    const __m256i p2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(a0, a1), _mm256_xor_si256(b0, b1));
    o0 = _mm256_xor_si256(p0, p1);
    o1 = _mm256_xor_si256(p0, p2);
}

static CHEETAH_FORCE_INLINE void mul16_const_mem_11b(
    __m256i lo, __m256i hi, const uint8_t* k0, const uint8_t* k1, const uint8_t* k2,
    __m256i& out_lo, __m256i& out_hi) noexcept {
    const __m256i s = _mm256_xor_si256(lo, hi);
    const __m256i p0 = _mm256_gf2p8mul_epi8(lo, bc_u8_raw_mem(k0));
    const __m256i p1 = _mm256_gf2p8mul_epi8(hi, bc_u8_raw_mem(k1));
    const __m256i p2 = _mm256_gf2p8mul_epi8(s, bc_u8_raw_mem(k2));
    out_lo = _mm256_xor_si256(p0, p1);
    out_hi = _mm256_xor_si256(p0, p2);
}

CHEETAH_NOINLINE void pointwise_mul_gf32_gfni(uint32_t* __restrict dst,
                                              const uint32_t* __restrict src,
                                              size_t count,
                                              uint8_t alpha,
                                              uint16_t beta) noexcept {
    Pw32Consts pc{};
    pc.alpha = t_iso(alpha);
    uint8_t bk0_d = 0u, bk1_d = 0u, bk2_d = 0u;
    fill_m16(beta, alpha, bk0_d, bk1_d, bk2_d);
    pc.bk0 = t_iso(bk0_d);
    pc.bk1 = t_iso(bk1_d);
    pc.bk2 = t_iso(bk2_d);

    const __m256i shuf = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);

    size_t i = 0u;
    for (; i + 32u <= count; i += 32u) {
        const Pw32Consts* cp = pin_ptr(&pc);
        auto* pa = reinterpret_cast<__m256i*>(dst + i);
        const auto* pb = reinterpret_cast<const __m256i*>(src + i);

        // In-place in-lane 4x4 transpose of `dst[i..i+31]` keeps planar `a0..a3` in L1d (0 YMM spills!).
        __m256i a0 = _mm256_loadu_si256(pa);
        __m256i a1 = _mm256_loadu_si256(pa + 1);
        __m256i a2 = _mm256_loadu_si256(pa + 2);
        __m256i a3 = _mm256_loadu_si256(pa + 3);
        transpose4x4_u32_256(a0, a1, a2, a3, shuf);
        _mm256_storeu_si256(pa, iso256(a0));
        _mm256_storeu_si256(pa + 1, iso256(a1));
        _mm256_storeu_si256(pa + 2, iso256(a2));
        _mm256_storeu_si256(pa + 3, iso256(a3));

        // In-lane 4x4 transpose of `src[i..i+31]` directly into 4 YMMs (`b0..b3`).
        __m256i b0 = _mm256_loadu_si256(pb);
        __m256i b1 = _mm256_loadu_si256(pb + 1);
        __m256i b2 = _mm256_loadu_si256(pb + 2);
        __m256i b3 = _mm256_loadu_si256(pb + 3);
        transpose4x4_u32_256(b0, b1, b2, b3, shuf);
        b0 = iso256(b0);
        b1 = iso256(b1);
        b2 = iso256(b2);
        b3 = iso256(b3);

        __m256i p0_lo, p0_hi;
        mul16_dyn_mem_11b(_mm256_loadu_si256(pa), _mm256_loadu_si256(pa + 1),
                          b0, b1, &cp->alpha, p0_lo, p0_hi);

        // Immediately fold (a0^a2, a1^a3) into pa[0..1] and (b0^b2, b1^b3) into b0..b1!
        const __m256i hi_a0 = _mm256_loadu_si256(pa + 2);
        const __m256i hi_a1 = _mm256_loadu_si256(pa + 3);
        const __m256i sa0 = _mm256_xor_si256(_mm256_loadu_si256(pa), hi_a0);
        const __m256i sa1 = _mm256_xor_si256(_mm256_loadu_si256(pa + 1), hi_a1);
        b0 = _mm256_xor_si256(b0, b2);
        b1 = _mm256_xor_si256(b1, b3);

        __m256i p2_lo, p2_hi;
        mul16_dyn_mem_11b(sa0, sa1, b0, b1, &cp->alpha, p2_lo, p2_hi);
        _mm256_storeu_si256(pa, _mm256_xor_si256(p0_lo, p2_lo));
        _mm256_storeu_si256(pa + 1, _mm256_xor_si256(p0_hi, p2_hi));

        __m256i t_lo, t_hi, p1_lo, p1_hi;
        mul16_dyn_mem_11b(hi_a0, hi_a1, b2, b3, &cp->alpha, t_lo, t_hi);
        mul16_const_mem_11b(t_lo, t_hi, &cp->bk0, &cp->bk1, &cp->bk2, p1_lo, p1_hi);

        const __m256i r0 = iso256(_mm256_xor_si256(p0_lo, p1_lo));
        const __m256i r1 = iso256(_mm256_xor_si256(p0_hi, p1_hi));
        const __m256i r2 = iso256(_mm256_loadu_si256(pa));
        const __m256i r3 = iso256(_mm256_loadu_si256(pa + 1));

        __m256i o0, o1, o2, o3;
        untranspose4x4_u32_256(r0, r1, r2, r3, shuf, o0, o1, o2, o3);
        _mm256_storeu_si256(pa, o0);
        _mm256_storeu_si256(pa + 1, o1);
        _mm256_storeu_si256(pa + 2, o2);
        _mm256_storeu_si256(pa + 3, o3);
    }
    if (i < count) {
        s_gf32_pw_tail(dst, src, i, count, alpha, beta);
    }
}

// ============================================================================
// 6. Fused read-only scale-XOR-compare-OR reductions (C-4a, strict VEX GFNI)
// ============================================================================

CHEETAH_NOINLINE uint32_t scale_xor_cmp_gf8_gfni(const uint8_t* src,
                                                 const uint8_t* cmp,
                                                 size_t len,
                                                 uint8_t c) noexcept {
    if (c == 0u) return static_cast<uint32_t>(or_reduce_gfni(cmp, len));
    if (c == 1u) return static_cast<uint32_t>(xor_cmp_or_reduce_gfni(src, cmp, len));

    const __m256i vc = gf256_mulmat_256(c);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    size_t i = 0u;
    for (; i + 128u <= len; i += 128u) {
        const __m256i p0 = gf256_mul_m256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), vc);
        const __m256i p1 = gf256_mul_m256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), vc);
        const __m256i p2 = gf256_mul_m256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u)), vc);
        const __m256i p3 = gf256_mul_m256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u)), vc);
        const __m256i d0 = _mm256_xor_si256(
            p0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i)));
        const __m256i d1 = _mm256_xor_si256(
            p1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 32u)));
        const __m256i d2 = _mm256_xor_si256(
            p2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 64u)));
        const __m256i d3 = _mm256_xor_si256(
            p3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 96u)));
        acc0 = _mm256_or_si256(acc0, _mm256_or_si256(d0, d2));
        acc1 = _mm256_or_si256(acc1, _mm256_or_si256(d1, d3));
    }
    for (; i + 32u <= len; i += 32u) {
        const __m256i p0 = gf256_mul_m256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), vc);
        const __m256i d0 = _mm256_xor_si256(
            p0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i)));
        acc0 = _mm256_or_si256(acc0, d0);
    }
    uint32_t acc = static_cast<uint32_t>(h_or_u8(_mm256_or_si256(acc0, acc1)));
    for (; i < len; ++i) {
        acc |= static_cast<uint32_t>(static_cast<uint8_t>(s_gf8_mul(src[i], c) ^ cmp[i]));
    }
    return acc;
}

CHEETAH_NOINLINE uint32_t scale_xor_cmp_gf16_gfni(const uint8_t* src,
                                                  const uint8_t* cmp,
                                                  size_t len,
                                                  uint16_t c,
                                                  uint8_t alpha,
                                                  bool planar_altmap) noexcept {
    if (c == 0u) return static_cast<uint32_t>(or_reduce_gfni(cmp, len));
    if (c == 1u) return static_cast<uint32_t>(xor_cmp_or_reduce_gfni(src, cmp, len));
    const uint8_t w0 = static_cast<uint8_t>(c & 0xFFu);
    const uint8_t w1 = static_cast<uint8_t>(c >> 8u);
    if (w1 == 0u) return scale_xor_cmp_gf8_gfni(src, cmp, len, w0);

    const __m256i vk0 = gf256_mulmat_256(w0);
    const __m256i vk1 = gf256_mulmat_256(s_gf8_mul(alpha, w1));
    const __m256i vk2 = gf256_mulmat_256(static_cast<uint8_t>(w0 ^ w1));
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();

    if (planar_altmap) {
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i p0 = gf256_mul_m256(a0, vk0);
            const __m256i p1 = gf256_mul_m256(a1, vk1);
            const __m256i p2 = gf256_mul_m256(_mm256_xor_si256(a0, a1), vk2);
            const __m256i d0 = _mm256_xor_si256(
                _mm256_xor_si256(p0, p1),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i)));
            const __m256i d1 = _mm256_xor_si256(
                _mm256_xor_si256(p0, p2),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 32u)));
            acc0 = _mm256_or_si256(acc0, d0);
            acc1 = _mm256_or_si256(acc1, d1);
        }
        return static_cast<uint32_t>(h_or_u8(_mm256_or_si256(acc0, acc1)));
    }

    const __m256i shuf_de = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    const __m256i shuf_re = _mm256_setr_epi8(
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
    for (size_t i = 0u; i + 64u <= len; i += 64u) {
        const __m256i t0 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), shuf_de);
        const __m256i t1 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), shuf_de);
        const __m256i a0 = _mm256_unpacklo_epi64(t0, t1);
        const __m256i a1 = _mm256_unpackhi_epi64(t0, t1);
        const __m256i p0 = gf256_mul_m256(a0, vk0);
        const __m256i rlo = _mm256_xor_si256(p0, gf256_mul_m256(a1, vk1));
        const __m256i rhi = _mm256_xor_si256(
            p0, gf256_mul_m256(_mm256_xor_si256(a0, a1), vk2));
        const __m256i o0 = _mm256_shuffle_epi8(_mm256_unpacklo_epi64(rlo, rhi), shuf_re);
        const __m256i o1 = _mm256_shuffle_epi8(_mm256_unpackhi_epi64(rlo, rhi), shuf_re);
        acc0 = _mm256_or_si256(
            acc0, _mm256_xor_si256(o0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i))));
        acc1 = _mm256_or_si256(
            acc1, _mm256_xor_si256(
                      o1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 32u))));
    }
    return static_cast<uint32_t>(h_or_u8(_mm256_or_si256(acc0, acc1)));
}

CHEETAH_NOINLINE uint32_t gf32_scale_xor_cmp_tail64_gfni(
    const uint8_t* sp, const uint8_t* cp_buf, const Scale32Consts& sc) noexcept {
    const Scale32Consts* cp = pin_ptr(&sc);
    const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp));
    const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16u));
    const __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32u));
    const __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48u));
    __m128i p00, p01, p10, p11, p20, p21;
    mul16_mem128(a0, a1, &cp->m0_k0, &cp->m0_k1, &cp->m0_k2, p00, p01);
    mul16_mem128(a2, a3, &cp->m1_k0, &cp->m1_k1, &cp->m1_k2, p10, p11);
    const __m128i d0 = _mm_xor_si128(
        _mm_xor_si128(p00, p10), _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp_buf)));
    const __m128i d1 = _mm_xor_si128(
        _mm_xor_si128(p01, p11), _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp_buf + 16u)));
    mul16_mem128(_mm_xor_si128(a0, a2), _mm_xor_si128(a1, a3),
                 &cp->m2_k0, &cp->m2_k1, &cp->m2_k2, p20, p21);
    const __m128i d2 = _mm_xor_si128(
        _mm_xor_si128(p00, p20), _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp_buf + 32u)));
    const __m128i d3 = _mm_xor_si128(
        _mm_xor_si128(p01, p21), _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp_buf + 48u)));
    return static_cast<uint32_t>(h_or_u8_128(_mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3))));
}

CHEETAH_NOINLINE uint32_t scale_xor_cmp_gf32_gfni(const uint8_t* src,
                                                  const uint8_t* cmp,
                                                  size_t len,
                                                  uint32_t c,
                                                  uint8_t alpha,
                                                  uint16_t beta) noexcept {
    if (c == 0u) return static_cast<uint32_t>(or_reduce_gfni(cmp, len));
    if (c == 1u) return static_cast<uint32_t>(xor_cmp_or_reduce_gfni(src, cmp, len));
    const uint16_t w_lo = static_cast<uint16_t>(c & 0xFFFFu);
    const uint16_t w_hi = static_cast<uint16_t>(c >> 16u);
    if (w_hi == 0u && (w_lo >> 8u) == 0u) {
        return scale_xor_cmp_gf8_gfni(src, cmp, len, static_cast<uint8_t>(w_lo));
    }

    Scale32Consts sc{};
    fill_m16(w_lo, alpha, sc.m0_k0, sc.m0_k1, sc.m0_k2);
    fill_m16(s_gf16_mul(beta, w_hi, alpha), alpha, sc.m1_k0, sc.m1_k1, sc.m1_k2);
    fill_m16(static_cast<uint16_t>(w_lo ^ w_hi), alpha, sc.m2_k0, sc.m2_k1, sc.m2_k2);

    const size_t full_len = len & ~size_t{127u};
    uint32_t acc_u32 = 0u;
    if (w_hi == 0u) {
        if (full_len > 0u) {
            acc_u32 = scale_xor_cmp_gf16_gfni(src, cmp, full_len, w_lo, alpha, true);
        }
    } else {
        __m256i acc = _mm256_setzero_si256();
        for (size_t i = 0u; i < full_len; i += 128u) {
            const Scale32Consts* cp = pin_ptr(&sc);
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
            const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
            __m256i p00, p01, p10, p11, p20, p21;
            mul16_mem(a0, a1, &cp->m0_k0, &cp->m0_k1, &cp->m0_k2, p00, p01);
            mul16_mem(a2, a3, &cp->m1_k0, &cp->m1_k1, &cp->m1_k2, p10, p11);
            const __m256i d0 = _mm256_xor_si256(
                _mm256_xor_si256(p00, p10),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i)));
            const __m256i d1 = _mm256_xor_si256(
                _mm256_xor_si256(p01, p11),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 32u)));
            acc = _mm256_or_si256(acc, _mm256_or_si256(d0, d1));
            mul16_mem(_mm256_xor_si256(a0, a2), _mm256_xor_si256(a1, a3),
                      &cp->m2_k0, &cp->m2_k1, &cp->m2_k2, p20, p21);
            const __m256i d2 = _mm256_xor_si256(
                _mm256_xor_si256(p00, p20),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 64u)));
            const __m256i d3 = _mm256_xor_si256(
                _mm256_xor_si256(p01, p21),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 96u)));
            acc = _mm256_or_si256(acc, _mm256_or_si256(d2, d3));
        }
        acc_u32 = static_cast<uint32_t>(h_or_u8(acc));
    }

    if (full_len + 64u <= len) {
        acc_u32 |= gf32_scale_xor_cmp_tail64_gfni(src + full_len, cmp + full_len, sc);
    }
    return acc_u32;
}

// ============================================================================
// 7. Wave-3 CH-5 SIMD accelerators (strict VEX AVX2 + GFNI, 0 EVEX, 0 spills)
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

alignas(32) static constexpr uint8_t kAllGF8ElemsGfni[256] = {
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

CHEETAH_NOINLINE void eval_poly_gf8_256_gfni(const uint8_t* coeffs,
                                             size_t len,
                                             uint64_t root_bits[4]) noexcept {
    if (len == 0u) {
        root_bits[0] = ~uint64_t{0u};
        root_bits[1] = ~uint64_t{0u};
        root_bits[2] = ~uint64_t{0u};
        root_bits[3] = ~uint64_t{0u};
        return;
    }
    const __m256i z = _mm256_setzero_si256();
    for (int half = 0; half < 2; ++half) {
        const uint8_t* xp = kAllGF8ElemsGfni + static_cast<size_t>(half) * 128u;
        const __m256i x0 = iso256(_mm256_load_si256(reinterpret_cast<const __m256i*>(xp)));
        const __m256i x1 = iso256(_mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32u)));
        const __m256i x2 = iso256(_mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 64u)));
        const __m256i x3 = iso256(_mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 96u)));
        __m256i a0 = _mm256_set1_epi8(static_cast<char>(t_iso(coeffs[len - 1u])));
        __m256i a1 = a0;
        __m256i a2 = a0;
        __m256i a3 = a0;
        for (size_t j = len - 1u; j-- > 0u;) {
            const __m256i c = _mm256_set1_epi8(static_cast<char>(t_iso(coeffs[j])));
            a0 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(a0, x0), c);
            a1 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(a1, x1), c);
            a2 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(a2, x2), c);
            a3 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(a3, x3), c);
        }
        const uint64_t m0 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a0, z)));
        const uint64_t m1 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a1, z)));
        const uint64_t m2 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a2, z)));
        const uint64_t m3 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a3, z)));
        root_bits[half * 2 + 0] = m0 | (m1 << 32u);
        root_bits[half * 2 + 1] = m2 | (m3 << 32u);
    }
}

CHEETAH_NOINLINE void fill_proj_weights_gf8_gfni(uint8_t* __restrict dst,
                                                 const uint8_t* __restrict lam_pkt64,
                                                 const uint8_t* __restrict mus,
                                                 size_t n_pkts) noexcept {
    const __m256i lam0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lam_pkt64));
    const __m256i lam1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lam_pkt64 + 32u));
    for (size_t k = 0u; k < n_pkts; ++k) {
        const __m256i m = gf256_mulmat_256(mus[k]);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k * 64u), gf256_mul_m256(lam0, m));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k * 64u + 32u), gf256_mul_m256(lam1, m));
    }
}

CHEETAH_NOINLINE void fill_proj_weights_gf16_gfni(uint8_t* __restrict dst,
                                                  const uint8_t* __restrict lam_pkt64,
                                                  const uint16_t* __restrict mus,
                                                  size_t n_pkts,
                                                  uint8_t alpha,
                                                  bool planar_altmap) noexcept {
    if (planar_altmap) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lam_pkt64));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lam_pkt64 + 32u));
        const __m256i asum = _mm256_xor_si256(a0, a1);
        for (size_t k = 0u; k < n_pkts; ++k) {
            const uint16_t mu = mus[k];
            const uint8_t w0 = static_cast<uint8_t>(mu & 0xFFu);
            const uint8_t w1 = static_cast<uint8_t>(mu >> 8u);
            const __m256i p0 = gf256_mul_m256(a0, gf256_mulmat_256(w0));
            const __m256i rlo = _mm256_xor_si256(
                p0, gf256_mul_m256(a1, gf256_mulmat_256(s_gf8_mul(alpha, w1))));
            const __m256i rhi = _mm256_xor_si256(
                p0, gf256_mul_m256(asum, gf256_mulmat_256(static_cast<uint8_t>(w0 ^ w1))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k * 64u), rlo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k * 64u + 32u), rhi);
        }
        return;
    }
    const __m256i shuf_de = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    const __m256i shuf_re = _mm256_setr_epi8(
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
    const __m256i t0 = _mm256_shuffle_epi8(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lam_pkt64)), shuf_de);
    const __m256i t1 = _mm256_shuffle_epi8(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lam_pkt64 + 32u)), shuf_de);
    const __m256i a0 = _mm256_unpacklo_epi64(t0, t1);
    const __m256i a1 = _mm256_unpackhi_epi64(t0, t1);
    const __m256i asum = _mm256_xor_si256(a0, a1);
    for (size_t k = 0u; k < n_pkts; ++k) {
        const uint16_t mu = mus[k];
        const uint8_t w0 = static_cast<uint8_t>(mu & 0xFFu);
        const uint8_t w1 = static_cast<uint8_t>(mu >> 8u);
        const __m256i p0 = gf256_mul_m256(a0, gf256_mulmat_256(w0));
        const __m256i rlo = _mm256_xor_si256(
            p0, gf256_mul_m256(a1, gf256_mulmat_256(s_gf8_mul(alpha, w1))));
        const __m256i rhi = _mm256_xor_si256(
            p0, gf256_mul_m256(asum, gf256_mulmat_256(static_cast<uint8_t>(w0 ^ w1))));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k * 64u),
                            _mm256_shuffle_epi8(_mm256_unpacklo_epi64(rlo, rhi), shuf_re));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k * 64u + 32u),
                            _mm256_shuffle_epi8(_mm256_unpackhi_epi64(rlo, rhi), shuf_re));
    }
}

CHEETAH_NOINLINE uint8_t bm_dot_gf8_gfni(const uint8_t* a,
                                         const uint8_t* b,
                                         size_t n) noexcept {
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        acc = _mm256_xor_si256(
            acc,
            _mm256_gf2p8mul_epi8(iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i))),
                                 iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)))));
    }
    __m128i acc128 = _mm_xor_si128(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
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

CHEETAH_NOINLINE void bm_axpy_gf8_gfni(uint8_t* __restrict dst,
                                       const uint8_t* __restrict src,
                                       size_t n,
                                       uint8_t coef) noexcept {
    if (coef == 0u || n == 0u) return;
    const __m256i vc = gf256_mulmat_256(coef);
    size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        const __m256i p = gf256_mul_m256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), vc);
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(dst + i),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), p));
    }
    if (i + 16u <= n) {
        const __m128i p = gf256_mul_m128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), _mm256_castsi256_si128(vc));
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(dst + i),
            _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)), p));
        i += 16u;
    }
    if (i < n) s_gf8_scale_tail(dst, src, i, n, coef, true);
}

CHEETAH_NOINLINE uint16_t bm_dot_gf16_gfni(const uint16_t* a,
                                           const uint16_t* b,
                                           size_t n,
                                           uint8_t alpha) noexcept {
    const __m256i deint = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    __m256i acc01 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const __m256i da = iso256(_mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)), deint));
        const __m256i db = iso256(_mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)), deint));
        acc01 = _mm256_xor_si256(acc01, _mm256_gf2p8mul_epi8(da, db));
        const __m256i da_s = _mm256_xor_si256(da, _mm256_shuffle_epi32(da, 0x4E));
        const __m256i db_s = _mm256_xor_si256(db, _mm256_shuffle_epi32(db, 0x4E));
        acc2 = _mm256_xor_si256(acc2, _mm256_gf2p8mul_epi8(da_s, db_s));
    }
    __m128i a01_128 = _mm_xor_si128(_mm256_castsi256_si128(acc01), _mm256_extracti128_si256(acc01, 1));
    __m128i a2_128 = _mm_xor_si128(_mm256_castsi256_si128(acc2), _mm256_extracti128_si256(acc2, 1));
    if (i + 8u <= n) {
        const __m128i d128 = _mm256_castsi256_si128(deint);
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

CHEETAH_NOINLINE void bm_axpy_gf16_gfni(uint16_t* __restrict dst,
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
    const __m256i vk01 = _mm256_broadcastsi128_si256(vk01_128);
    const __m256i vk2 = gf256_mulmat_256(k2);
    const __m256i deint = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    const __m256i reint = _mm256_setr_epi8(
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const __m256i da = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), deint);
        const __m256i p01 = gf256_mul_m256(da, vk01);
        const __m256i p2 = gf256_mul_m256(
            _mm256_xor_si256(da, _mm256_shuffle_epi32(da, 0x4E)), vk2);
        const __m256i out_d = _mm256_xor_si256(_mm256_unpacklo_epi64(p01, p01),
                                               _mm256_unpackhi_epi64(p01, p2));
        const __m256i out = _mm256_shuffle_epi8(out_d, reint);
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(dst + i),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), out));
    }
    if (i + 8u <= n) {
        const __m128i d128 = _mm256_castsi256_si128(deint);
        const __m128i r128 = _mm256_castsi256_si128(reint);
        const __m128i da = _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), d128);
        const __m128i p01 = gf256_mul_m128(da, vk01_128);
        const __m128i p2 = gf256_mul_m128(
            _mm_xor_si128(da, _mm_shuffle_epi32(da, 0x4E)), _mm256_castsi256_si128(vk2));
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

CHEETAH_NOINLINE_NOVEC uint32_t s_gf8_scale2_xor_cmp_tail(
    const uint8_t* src0, const uint8_t* src1, const uint8_t* cmp,
    size_t i, size_t len, uint8_t c0, uint8_t c1) noexcept {
    uint32_t acc = 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (; i < len; ++i) {
        acc |= static_cast<uint32_t>(static_cast<uint8_t>(s_gf8_mul(src0[i], c0) ^ s_gf8_mul(src1[i], c1) ^ cmp[i]));
    }
    return acc;
}

CHEETAH_NOINLINE uint32_t scale2_xor_cmp_gf8_gfni(const uint8_t* src0,
                                                  const uint8_t* src1,
                                                  const uint8_t* cmp,
                                                  size_t len,
                                                  uint8_t c0,
                                                  uint8_t c1) noexcept {
    if (c0 == 0u) return scale_xor_cmp_gf8_gfni(src1, cmp, len, c1);
    if (c1 == 0u) return scale_xor_cmp_gf8_gfni(src0, cmp, len, c0);
    const __m256i vc0 = gf256_mulmat_256(c0);
    const __m256i vc1 = gf256_mulmat_256(c1);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    size_t i = 0u;
    for (; i + 64u <= len; i += 64u) {
        const __m256i p0a = gf256_mul_m256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i)), vc0);
        const __m256i p1a = gf256_mul_m256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i)), vc1);
        const __m256i d0 = _mm256_xor_si256(
            _mm256_xor_si256(p0a, p1a),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i)));
        const __m256i p0b = gf256_mul_m256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i + 32u)), vc0);
        const __m256i p1b = gf256_mul_m256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i + 32u)), vc1);
        const __m256i d1 = _mm256_xor_si256(
            _mm256_xor_si256(p0b, p1b),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 32u)));
        acc0 = _mm256_or_si256(acc0, d0);
        acc1 = _mm256_or_si256(acc1, d1);
    }
    uint32_t acc = static_cast<uint32_t>(h_or_u8(_mm256_or_si256(acc0, acc1)));
    if (i < len) acc |= s_gf8_scale2_xor_cmp_tail(src0, src1, cmp, i, len, c0, c1);
    return acc;
}

struct Scale2Gf16Consts {
    uint8_t ak0, ak1, ak2;
    uint8_t bk0, bk1, bk2;
};

CHEETAH_NOINLINE uint32_t scale2_xor_cmp_gf16_gfni(const uint8_t* src0,
                                                   const uint8_t* src1,
                                                   const uint8_t* cmp,
                                                   size_t len,
                                                   uint16_t c0,
                                                   uint16_t c1,
                                                   uint8_t alpha,
                                                   bool planar_altmap) noexcept {
    if (c0 == 0u) return scale_xor_cmp_gf16_gfni(src1, cmp, len, c1, alpha, planar_altmap);
    if (c1 == 0u) return scale_xor_cmp_gf16_gfni(src0, cmp, len, c0, alpha, planar_altmap);
    const uint8_t a0_w = static_cast<uint8_t>(c0 & 0xFFu);
    const uint8_t a1_w = static_cast<uint8_t>(c0 >> 8u);
    const uint8_t b0_w = static_cast<uint8_t>(c1 & 0xFFu);
    const uint8_t b1_w = static_cast<uint8_t>(c1 >> 8u);
    if (a1_w == 0u && b1_w == 0u) {
        return scale2_xor_cmp_gf8_gfni(src0, src1, cmp, len, a0_w, b0_w);
    }

    Scale2Gf16Consts sc{};
    fill_m16(c0, alpha, sc.ak0, sc.ak1, sc.ak2);
    fill_m16(c1, alpha, sc.bk0, sc.bk1, sc.bk2);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();

    if (planar_altmap) {
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
            const Scale2Gf16Consts* cp = pin_ptr(&sc);
            __m256i r0l, r0h, r1l, r1h;
            mul16_mem(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i)),
                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i + 32u)),
                      &cp->ak0, &cp->ak1, &cp->ak2, r0l, r0h);
            mul16_mem(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i)),
                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i + 32u)),
                      &cp->bk0, &cp->bk1, &cp->bk2, r1l, r1h);
            const __m256i d0 = _mm256_xor_si256(
                _mm256_xor_si256(r0l, r1l),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i)));
            const __m256i d1 = _mm256_xor_si256(
                _mm256_xor_si256(r0h, r1h),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 32u)));
            acc0 = _mm256_or_si256(acc0, d0);
            acc1 = _mm256_or_si256(acc1, d1);
        }
        return static_cast<uint32_t>(h_or_u8(_mm256_or_si256(acc0, acc1)));
    }

    const __m256i shuf_de = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    const __m256i shuf_re = _mm256_setr_epi8(
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
    for (size_t i = 0u; i + 64u <= len; i += 64u) {
        const Scale2Gf16Consts* cp = pin_ptr(&sc);
        const __m256i tx0 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i)), shuf_de);
        const __m256i tx1 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i + 32u)), shuf_de);
        __m256i r0l, r0h, r1l, r1h;
        mul16_mem(_mm256_unpacklo_epi64(tx0, tx1), _mm256_unpackhi_epi64(tx0, tx1),
                  &cp->ak0, &cp->ak1, &cp->ak2, r0l, r0h);
        const __m256i ty0 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i)), shuf_de);
        const __m256i ty1 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i + 32u)), shuf_de);
        mul16_mem(_mm256_unpacklo_epi64(ty0, ty1), _mm256_unpackhi_epi64(ty0, ty1),
                  &cp->bk0, &cp->bk1, &cp->bk2, r1l, r1h);
        const __m256i slo = _mm256_xor_si256(r0l, r1l);
        const __m256i shi = _mm256_xor_si256(r0h, r1h);
        const __m256i o0 = _mm256_shuffle_epi8(_mm256_unpacklo_epi64(slo, shi), shuf_re);
        const __m256i o1 = _mm256_shuffle_epi8(_mm256_unpackhi_epi64(slo, shi), shuf_re);
        acc0 = _mm256_or_si256(
            acc0, _mm256_xor_si256(o0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i))));
        acc1 = _mm256_or_si256(
            acc1, _mm256_xor_si256(o1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cmp + i + 32u))));
    }
    return static_cast<uint32_t>(h_or_u8(_mm256_or_si256(acc0, acc1)));
}

// ============================================================================
// Wave-3 Round-2 M-CH-5C / M-CH-5D AVX2+GFNI Accelerators (Strictly VEX 256-bit)
// ============================================================================

struct Gf8InvTableGfni {
    uint8_t inv[256];
};

static constexpr Gf8InvTableGfni make_gf8_inv_table_gfni() noexcept {
    Gf8InvTableGfni t{};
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

static constexpr Gf8InvTableGfni kGf8InvGfni = make_gf8_inv_table_gfni();

static CHEETAH_FORCE_INLINE uint16_t s_gf16_div_gfni(uint16_t num, uint16_t den, uint8_t alpha) noexcept {
    const uint8_t b0 = static_cast<uint8_t>(den & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(den >> 8u);
    const uint8_t b01 = static_cast<uint8_t>(b0 ^ b1);
    const uint8_t norm = static_cast<uint8_t>(s_gf8_mul(b0, b01) ^ s_gf8_mul(alpha, s_gf8_mul(b1, b1)));
    const uint8_t inv_n = kGf8InvGfni.inv[norm];
    const uint16_t inv_b = static_cast<uint16_t>(
        s_gf8_mul(b01, inv_n) | (static_cast<uint16_t>(s_gf8_mul(b1, inv_n)) << 8u));
    return s_gf16_mul(num, inv_b, alpha);
}

CHEETAH_NOINLINE void berlekamp_massey_gf16_gfni(uint16_t* C,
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
    uint32_t cur_c = c_len, cur_b = b_len, cur_L = L, cur_m = m, cur_bval = b_val;

    for (uint32_t i = i_cur; i < n_target; ++i) {
        uint16_t d = S[i];
        if (cur_c > 1u) {
            const uint32_t cnt = cur_c - 1u;
            const uint8_t* sl = sr_lo + (n_target - i);
            const uint8_t* sh = sr_hi + (n_target - i);
            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            __m256i acc2 = _mm256_setzero_si256();
            for (uint32_t k = 0u; k < cnt; k += 32u) {
                const __m256i cl = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pC_lo + 1u + k)));
                const __m256i ch = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pC_hi + 1u + k)));
                const __m256i vl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sl + k));
                const __m256i vh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sh + k));
                acc0 = _mm256_xor_si256(acc0, _mm256_gf2p8mul_epi8(cl, vl));
                acc1 = _mm256_xor_si256(acc1, _mm256_gf2p8mul_epi8(ch, vh));
                acc2 = _mm256_xor_si256(
                    acc2, _mm256_gf2p8mul_epi8(_mm256_xor_si256(cl, ch), _mm256_xor_si256(vl, vh)));
            }
            const uint8_t r0 = t_iso(h_xor_u8(acc0));
            const uint8_t r1 = t_iso(h_xor_u8(acc1));
            const uint8_t r2 = t_iso(h_xor_u8(acc2));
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
            const uint16_t coef = s_gf16_div_gfni(d, static_cast<uint16_t>(cur_bval), alpha);
            const uint8_t w0 = static_cast<uint8_t>(coef & 0xFFu);
            const uint8_t w1 = static_cast<uint8_t>(coef >> 8u);
            const __m256i vk0 = gf256_mulmat_256(w0);
            const __m256i vk1 = gf256_mulmat_256(s_gf8_mul(alpha, w1));
            const __m256i vk2 = gf256_mulmat_256(static_cast<uint8_t>(w0 ^ w1));
            if (grow_L) {
                const uint32_t covered = (cur_b + 31u) & ~uint32_t{31u};
                for (uint32_t k = covered; k < old_c; k += 32u) {
                    _mm256_store_si256(reinterpret_cast<__m256i*>(pB_lo + k),
                                       _mm256_load_si256(reinterpret_cast<const __m256i*>(pC_lo + k)));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(pB_hi + k),
                                       _mm256_load_si256(reinterpret_cast<const __m256i*>(pC_hi + k)));
                }
                for (uint32_t k = covered; k > 0u; ) {
                    k -= 32u;
                    const __m256i bl = _mm256_load_si256(reinterpret_cast<const __m256i*>(pB_lo + k));
                    const __m256i bh = _mm256_load_si256(reinterpret_cast<const __m256i*>(pB_hi + k));
                    const __m256i cl_old = _mm256_load_si256(reinterpret_cast<const __m256i*>(pC_lo + k));
                    const __m256i ch_old = _mm256_load_si256(reinterpret_cast<const __m256i*>(pC_hi + k));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(pB_lo + k), cl_old);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(pB_hi + k), ch_old);
                    const __m256i p0 = gf256_mul_m256(bl, vk0);
                    const __m256i dl = _mm256_xor_si256(p0, gf256_mul_m256(bh, vk1));
                    const __m256i dh = _mm256_xor_si256(p0, gf256_mul_m256(_mm256_xor_si256(bl, bh), vk2));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(pC_lo + cur_m + k),
                                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pC_lo + cur_m + k)), dl));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(pC_hi + cur_m + k),
                                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pC_hi + cur_m + k)), dh));
                }
            } else {
                for (uint32_t k = 0u; k < cur_b; k += 32u) {
                    const __m256i bl = _mm256_load_si256(reinterpret_cast<const __m256i*>(pB_lo + k));
                    const __m256i bh = _mm256_load_si256(reinterpret_cast<const __m256i*>(pB_hi + k));
                    const __m256i p0 = gf256_mul_m256(bl, vk0);
                    const __m256i dl = _mm256_xor_si256(p0, gf256_mul_m256(bh, vk1));
                    const __m256i dh = _mm256_xor_si256(p0, gf256_mul_m256(_mm256_xor_si256(bl, bh), vk2));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(pC_lo + cur_m + k),
                                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pC_lo + cur_m + k)), dl));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(pC_hi + cur_m + k),
                                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pC_hi + cur_m + k)), dh));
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
    for (uint32_t k = 0u; k < cur_c; ++k) C[k] = static_cast<uint16_t>(pC_lo[k] | (static_cast<uint16_t>(pC_hi[k]) << 8u));
    for (uint32_t k = 0u; k < cur_b; ++k) B[k] = static_cast<uint16_t>(pB_lo[k] | (static_cast<uint16_t>(pB_hi[k]) << 8u));
    c_len = cur_c; b_len = cur_b; L = cur_L; m = cur_m; b_val = cur_bval; i_cur = n_target;
}

CHEETAH_NOINLINE void bm_axpy_gf32_gfni(uint32_t* __restrict dst,
                                        const uint32_t* __restrict src,
                                        size_t n,
                                        uint32_t coef,
                                        uint8_t alpha,
                                        uint16_t beta) noexcept {
    if (coef == 0u || n == 0u) return;
    const size_t vec_n = n & ~size_t{15u};
    if (vec_n > 0u) {
        scale_gf32_interleaved_gfni(reinterpret_cast<uint8_t*>(dst),
                                    reinterpret_cast<const uint8_t*>(src),
                                    vec_n * size_t{4u}, coef, alpha, beta, true);
    }
    for (size_t i = vec_n; i < n; ++i) {
        CHEETAH_SEC_OPAQUE_REG(i);
        dst[i] ^= s_gf32_mul(src[i], coef, alpha, beta);
    }
}

CHEETAH_NOINLINE void scale4_gf8_gfni(uint8_t* const dsts[4],
                                      const uint8_t cs[4],
                                      uint32_t n_dst,
                                      const uint8_t* __restrict src,
                                      size_t len,
                                      bool xor_acc) noexcept {
    if (n_dst == 0u || len == 0u) return;
    if (n_dst != 4u) {
        for (uint32_t k = 0u; k < n_dst; ++k) scale_gf8_gfni(dsts[k], src, len, cs[k], xor_acc);
        return;
    }
    uint8_t* d0 = dsts[0]; uint8_t* d1 = dsts[1]; uint8_t* d2 = dsts[2]; uint8_t* d3 = dsts[3];
    const __m256i v0 = gf256_mulmat_256(cs[0]);
    const __m256i v1 = gf256_mulmat_256(cs[1]);
    const __m256i v2 = gf256_mulmat_256(cs[2]);
    const __m256i v3 = gf256_mulmat_256(cs[3]);
    if (xor_acc) {
        for (size_t i = 0u; i + 32u <= len; i += 32u) {
            const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i)), gf256_mul_m256(s, v0)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i)), gf256_mul_m256(s, v1)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i)), gf256_mul_m256(s, v2)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + i)), gf256_mul_m256(s, v3)));
        }
    } else {
        for (size_t i = 0u; i + 32u <= len; i += 32u) {
            const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), gf256_mul_m256(s, v0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), gf256_mul_m256(s, v1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i), gf256_mul_m256(s, v2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i), gf256_mul_m256(s, v3));
        }
    }
}

CHEETAH_NOINLINE void scale4_gf16_gfni(uint8_t* const dsts[4],
                                       const uint16_t cs[4],
                                       uint32_t n_dst,
                                       const uint8_t* __restrict src,
                                       size_t len,
                                       uint8_t alpha,
                                       bool planar_altmap,
                                       bool xor_acc) noexcept {
    if (n_dst == 0u || len == 0u) return;
    if (n_dst != 4u || !planar_altmap) {
        for (uint32_t k = 0u; k < n_dst; ++k) scale_gf16_gfni(dsts[k], src, len, cs[k], alpha, planar_altmap, xor_acc);
        return;
    }
    struct K4 { uint8_t k0[4], k1[4], k2[4]; };
    K4 ck{};
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint8_t w0 = static_cast<uint8_t>(cs[k] & 0xFFu);
        const uint8_t w1 = static_cast<uint8_t>(cs[k] >> 8u);
        ck.k0[k] = w0;
        ck.k1[k] = s_gf8_mul(alpha, w1);
        ck.k2[k] = static_cast<uint8_t>(w0 ^ w1);
    }
    for (size_t i = 0u; i + 64u <= len; i += 64u) {
        const K4* kp = &ck;
        CHEETAH_SEC_OPAQUE_REG(kp);
        const __m256i xl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i xh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
        const __m256i xs = _mm256_xor_si256(xl, xh);
        for (uint32_t k = 0u; k < 4u; ++k) {
            const __m256i p0 = gf256_mul_m256(xl, gf256_mulmat_256(kp->k0[k]));
            const __m256i rlo = _mm256_xor_si256(p0, gf256_mul_m256(xh, gf256_mulmat_256(kp->k1[k])));
            const __m256i rhi = _mm256_xor_si256(p0, gf256_mul_m256(xs, gf256_mulmat_256(kp->k2[k])));
            uint8_t* dp = dsts[k];
            if (xor_acc) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + i)), rlo));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i + 32u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + i + 32u)), rhi));
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i), rlo);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i + 32u), rhi);
            }
        }
    }
}

CHEETAH_NOINLINE void scale4_gf32_gfni(uint8_t* const dsts[4],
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
            scale_gf32_gfni(dsts[k], src, len, cs[k], alpha, beta, xor_acc);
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
    for (size_t i = 0u; i < full_len; i += 128u) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
        const __m256i s02 = _mm256_xor_si256(a0, a2);
        const __m256i s13 = _mm256_xor_si256(a1, a3);
        for (uint32_t k = 0u; k < 4u; ++k) {
            const Scale32Consts* cp = pin_ptr(&scs[k]);
            uint8_t* dp = dsts[k];
            __m256i p00, p01, p10, p11;
            mul16_mem(a0, a1, &cp->m0_k0, &cp->m0_k1, &cp->m0_k2, p00, p01);
            mul16_mem(a2, a3, &cp->m1_k0, &cp->m1_k1, &cp->m1_k2, p10, p11);
            const __m256i r0 = _mm256_xor_si256(p00, p10);
            const __m256i r1 = _mm256_xor_si256(p01, p11);
            if (xor_acc) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i),
                                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + i)), r0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i + 32u),
                                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + i + 32u)), r1));
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i), r0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i + 32u), r1);
            }
            __m256i p20, p21;
            mul16_mem(s02, s13, &cp->m2_k0, &cp->m2_k1, &cp->m2_k2, p20, p21);
            const __m256i r2 = _mm256_xor_si256(p00, p20);
            const __m256i r3 = _mm256_xor_si256(p01, p21);
            if (xor_acc) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i + 64u),
                                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + i + 64u)), r2));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i + 96u),
                                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + i + 96u)), r3));
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i + 64u), r2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i + 96u), r3);
            }
        }
    }
    if (full_len + 64u <= len) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            gf32_scale_tail64_gfni(dsts[k] + full_len, src + full_len, scs[k], xor_acc);
        }
    }
}

CHEETAH_NOINLINE void r2_bfly_gf8_gfni(uint8_t* __restrict lo,
                                       uint8_t* __restrict hi,
                                       size_t len,
                                       uint8_t tw,
                                       bool inverse) noexcept {
    const __m256i vw = gf256_mulmat_256(tw);
    if (!inverse) {
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i + 32u));
            __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i));
            __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i + 32u));
            a0 = _mm256_xor_si256(a0, gf256_mul_m256(b0, vw));
            a1 = _mm256_xor_si256(a1, gf256_mul_m256(b1, vw));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + i), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + i + 32u), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + i), _mm256_xor_si256(b0, a0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + i + 32u), _mm256_xor_si256(b1, a1));
        }
    } else {
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i + 32u));
            __m256i b0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i)), a0);
            __m256i b1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i + 32u)), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + i), b0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + i + 32u), b1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + i), _mm256_xor_si256(a0, gf256_mul_m256(b0, vw)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + i + 32u), _mm256_xor_si256(a1, gf256_mul_m256(b1, vw)));
        }
    }
}

CHEETAH_NOINLINE void r2_bfly_gf16_gfni(uint8_t* __restrict lo,
                                        uint8_t* __restrict hi,
                                        size_t len,
                                        uint16_t tw,
                                        uint8_t alpha,
                                        bool planar_altmap,
                                        bool inverse) noexcept {
    const uint8_t w0 = static_cast<uint8_t>(tw & 0xFFu);
    const uint8_t w1 = static_cast<uint8_t>(tw >> 8u);
    if (w1 == 0u) { r2_bfly_gf8_gfni(lo, hi, len, w0, inverse); return; }
    if (!planar_altmap) {
        if (!inverse) { scale_gf16_gfni(lo, hi, len, tw, alpha, false, true); mem_xor_gfni(hi, lo, len); }
        else { mem_xor_gfni(hi, lo, len); scale_gf16_gfni(lo, hi, len, tw, alpha, false, true); }
        return;
    }
    const __m256i vk0 = gf256_mulmat_256(w0);
    const __m256i vk1 = gf256_mulmat_256(s_gf8_mul(alpha, w1));
    const __m256i vk2 = gf256_mulmat_256(static_cast<uint8_t>(w0 ^ w1));
    if (!inverse) {
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
            const __m256i yl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i));
            const __m256i yh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i + 32u));
            const __m256i p0 = gf256_mul_m256(yl, vk0);
            const __m256i rlo = _mm256_xor_si256(p0, gf256_mul_m256(yh, vk1));
            const __m256i rhi = _mm256_xor_si256(p0, gf256_mul_m256(_mm256_xor_si256(yl, yh), vk2));
            const __m256i nxl = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i)), rlo);
            const __m256i nxh = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i + 32u)), rhi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + i), nxl);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + i + 32u), nxh);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + i), _mm256_xor_si256(yl, nxl));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + i + 32u), _mm256_xor_si256(yh, nxh));
        }
    } else {
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
            const __m256i xl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i));
            const __m256i xh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i + 32u));
            const __m256i yl = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i)), xl);
            const __m256i yh = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i + 32u)), xh);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + i), yl);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + i + 32u), yh);
            const __m256i p0 = gf256_mul_m256(yl, vk0);
            const __m256i rlo = _mm256_xor_si256(p0, gf256_mul_m256(yh, vk1));
            const __m256i rhi = _mm256_xor_si256(p0, gf256_mul_m256(_mm256_xor_si256(yl, yh), vk2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + i), _mm256_xor_si256(xl, rlo));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + i + 32u), _mm256_xor_si256(xh, rhi));
        }
    }
}

// ============================================================================
// Monic Subfield-Projection PhiLCH16 Root Locator (strict VEX AVX2 + GFNI,
// 704 B consteval .rodata, 0 ns setup, 0 B heap, 0 EVEX, 0 YMM spills)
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

static CHEETAH_FORCE_INLINE __m256i philch16_shift_step_gfni(__m256i v, uint32_t i) noexcept {
    switch (i) {
        case 0u: return _mm256_srli_epi16(v, 8);
        case 1u: return _mm256_srli_epi32(v, 16);
        case 2u: return _mm256_srli_epi64(v, 32);
        case 3u: return _mm256_srli_si256(v, 8);
        default: return _mm256_permute2x128_si256(v, v, 0x81);
    }
}

CHEETAH_NOINLINE uint32_t locate_roots_philch16_gfni(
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
                const __m256i slo = philch16_shift_step_gfni(vlo, i);
                const __m256i shi = philch16_shift_step_gfni(vhi, i);
                const __m256i p1 = gf256_mul_m256(shi, gf256_mulmat_256(k1));
                const __m256i p2 = gf256_mul_m256(_mm256_xor_si256(slo, shi), gf256_mulmat_256(k2));
                if (c0 == 0u) {
                    vlo = _mm256_xor_si256(vlo, p1);
                    vhi = _mm256_xor_si256(vhi, p2);
                } else {
                    const __m256i p0 = gf256_mul_m256(slo, gf256_mulmat_256(c0));
                    vlo = _mm256_xor_si256(vlo, _mm256_xor_si256(p0, p1));
                    vhi = _mm256_xor_si256(vhi, _mm256_xor_si256(p0, p2));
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

        alignas(32) char iso_lo[32];
        for (uint32_t j = 0u; j < deg; ++j) {
            iso_lo[j] = static_cast<char>(kPhilch16Maps.iso[a_lo[j]]);
        }

        uint8_t hits_y[33];
        uint32_t n_hits = 0u;
        const __m256i z = _mm256_setzero_si256();

        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint8_t* yp = kPhilch16Maps.iso + static_cast<size_t>(half) * 128u;
            const __m256i yv0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(yp + 0u));
            const __m256i yv1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(yp + 32u));
            const __m256i yv2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(yp + 64u));
            const __m256i yv3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(yp + 96u));
            const __m256i cd1 = _mm256_set1_epi8(iso_lo[deg - 1u]);
            __m256i lv0 = _mm256_xor_si256(yv0, cd1);
            __m256i lv1 = _mm256_xor_si256(yv1, cd1);
            __m256i lv2 = _mm256_xor_si256(yv2, cd1);
            __m256i lv3 = _mm256_xor_si256(yv3, cd1);
            for (int j = static_cast<int>(deg) - 2; j >= 0; --j) {
                const __m256i cj = _mm256_set1_epi8(iso_lo[j]);
                lv0 = _mm256_xor_si256(cj, _mm256_gf2p8mul_epi8(lv0, yv0));
                lv1 = _mm256_xor_si256(cj, _mm256_gf2p8mul_epi8(lv1, yv1));
                lv2 = _mm256_xor_si256(cj, _mm256_gf2p8mul_epi8(lv2, yv2));
                lv3 = _mm256_xor_si256(cj, _mm256_gf2p8mul_epi8(lv3, yv3));
            }
            auto extract_hits = [&](__m256i v, uint32_t base) noexcept {
                uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, z)));
                while (mask != 0u) {
                    if (n_hits <= deg) {
                        hits_y[n_hits] = static_cast<uint8_t>(base + ctz32(mask));
                    }
                    ++n_hits;
                    mask &= (mask - 1u);
                }
            };
            const uint32_t b32 = half * 128u;
            extract_hits(lv0, b32 + 0u);
            extract_hits(lv1, b32 + 32u);
            extract_hits(lv2, b32 + 64u);
            extract_hits(lv3, b32 + 96u);
        }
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

static constexpr ShardECKernelTable kShardECGfniTable = {
    "AVX2+GFNI",
    &xor_and_or_reduce_gfni,
    &xor_cmp_or_reduce_gfni,
    &or_reduce_gfni,
    &mem_xor_gfni,
    &mem_xor3_gfni,
    &mem_xor_acc2_gfni,
    &first_nonzero_lane_gf8_gfni,
    &first_nonzero_lane_gf16_gfni,
    &first_nonzero_lane_gf32_gfni,
    &first_diff_lane_gf8_gfni,
    &first_diff_lane_gf16_gfni,
    &first_diff_lane_gf32_gfni,
    &project_dot_gf8_gfni,
    &project_dot_gf16_gfni,
    &project_dot_gf32_gfni,
    &scale_gf8_gfni,
    &scale_gf16_gfni,
    &scale_gf32_gfni,
    &scale_gf32_interleaved_gfni,
    &pointwise_mul_gf8_gfni,
    &pointwise_mul_gf16_gfni,
    &pointwise_mul_gf32_gfni,
    &scale_xor_cmp_gf8_gfni,
    &scale_xor_cmp_gf16_gfni,
    &scale_xor_cmp_gf32_gfni,
    &eval_poly_gf8_256_gfni,
    &fill_proj_weights_gf8_gfni,
    &fill_proj_weights_gf16_gfni,
    &bm_dot_gf8_gfni,
    &bm_axpy_gf8_gfni,
    &bm_dot_gf16_gfni,
    &bm_axpy_gf16_gfni,
    &scale2_xor_cmp_gf8_gfni,
    &scale2_xor_cmp_gf16_gfni,
    nullptr,
    &berlekamp_massey_gf16_gfni,
    nullptr,
    &bm_axpy_gf32_gfni,
    &scale4_gf8_gfni,
    &scale4_gf16_gfni,
    &scale4_gf32_gfni,
    &r2_bfly_gf8_gfni,
    &r2_bfly_gf16_gfni,
    nullptr,
    nullptr,
    &locate_roots_philch16_gfni,
};

CHEETAH_NOINLINE_COLD void scale_gf32_whi0_cold(
    uint8_t* dst, const uint8_t* src, size_t len, uint16_t w_lo, uint8_t alpha, bool xor_acc) noexcept {
    const size_t full_len = len & ~size_t{127u};
    if (full_len > 0u) {
        scale_gf16_gfni(dst, src, full_len, w_lo, alpha, true, xor_acc);
    }
    if (full_len + 64u <= len) {
        Scale32Consts sc{};
        fill_m16(w_lo, alpha, sc.m0_k0, sc.m0_k1, sc.m0_k2);
        fill_m16(0u, alpha, sc.m1_k0, sc.m1_k1, sc.m1_k2);
        fill_m16(w_lo, alpha, sc.m2_k0, sc.m2_k1, sc.m2_k2);
        gf32_scale_tail64_gfni(dst + full_len, src + full_len, sc, xor_acc);
    }
}

CHEETAH_NOINLINE_COLD void scale_gf32_interleaved_whi0_cold(
    uint8_t* dst, const uint8_t* src, size_t len, uint16_t w_lo, uint8_t alpha, bool xor_acc) noexcept {
    scale_gf16_gfni(dst, src, len, w_lo, alpha, false, xor_acc);
}

}  // namespace

const ShardECKernelTable& get_shard_ec_kernels_gfni() noexcept {
    return kShardECGfniTable;
}

}  // namespace cheetah_core::shard_ec

#endif  // defined(__x86_64__) || defined(_M_X64)
