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

namespace cheetah_core::shard_ec {

namespace {

// Private scalar GF(2^8) (0x11B) and GF(2^16) (u^2 + u + alpha) helpers used ONLY
// outside hot SIMD loops (constant pre-folding, end-of-row reduction). Zero external COMDAT calls.
static CHEETAH_FORCE_INLINE uint8_t s_gf8_mul(uint8_t a, uint8_t b) noexcept {
    uint8_t p = 0u;
    for (int k = 0; k < 8; ++k) {
        if ((b & 1u) != 0u) p ^= a;
        const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
        a = static_cast<uint8_t>(a << 1u);
        if (hi != 0u) a ^= 0x1Bu;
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
    return _mm256_set1_epi8(static_cast<char>(*p));
}

static CHEETAH_FORCE_INLINE __m128i bc_u8_mem128(const uint8_t* p) noexcept {
    return _mm_set1_epi8(static_cast<char>(*p));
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
    const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp));
    const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16u));
    const __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32u));
    const __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48u));
    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp));
    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 16u));
    const __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 32u));
    const __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 48u));

    const uint16_t q_lo = fold_gf16_epilogue(
        h_xor_u8_128(_mm_gf2p8mul_epi8(a0, b0)),
        h_xor_u8_128(_mm_gf2p8mul_epi8(a1, b1)),
        h_xor_u8_128(_mm_gf2p8mul_epi8(_mm_xor_si128(a0, a1), _mm_xor_si128(b0, b1))),
        alpha);
    const uint16_t q_hi = fold_gf16_epilogue(
        h_xor_u8_128(_mm_gf2p8mul_epi8(a2, b2)),
        h_xor_u8_128(_mm_gf2p8mul_epi8(a3, b3)),
        h_xor_u8_128(_mm_gf2p8mul_epi8(_mm_xor_si128(a2, a3), _mm_xor_si128(b2, b3))),
        alpha);
    const __m128i s0 = _mm_xor_si128(a0, a2);
    const __m128i s1 = _mm_xor_si128(a1, a3);
    const __m128i t0 = _mm_xor_si128(b0, b2);
    const __m128i t1 = _mm_xor_si128(b1, b3);
    const uint16_t q_sm = fold_gf16_epilogue(
        h_xor_u8_128(_mm_gf2p8mul_epi8(s0, t0)),
        h_xor_u8_128(_mm_gf2p8mul_epi8(s1, t1)),
        h_xor_u8_128(_mm_gf2p8mul_epi8(_mm_xor_si128(s0, s1), _mm_xor_si128(t0, t1))),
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
            const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i));
            a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(
                sv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i))));
            a1 = _mm256_xor_si256(a1, _mm256_gf2p8mul_epi8(
                sv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i))));
            a2 = _mm256_xor_si256(a2, _mm256_gf2p8mul_epi8(
                sv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + i))));
            a3 = _mm256_xor_si256(a3, _mm256_gf2p8mul_epi8(
                sv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + i))));
        }
        uint8_t r0 = h_xor_u8(a0), r1 = h_xor_u8(a1), r2 = h_xor_u8(a2), r3 = h_xor_u8(a3);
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
            const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i));
            const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i));
            ac = _mm256_xor_si256(ac, _mm256_gf2p8mul_epi8(sv, wv));
        }
        uint8_t rc = h_xor_u8(ac);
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
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 32u));
                const __m256i as = _mm256_xor_si256(a0, a1);
                {
                    const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i));
                    const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i + 32u));
                    c0_p0 = _mm256_xor_si256(c0_p0, _mm256_gf2p8mul_epi8(a0, b0));
                    c0_p1 = _mm256_xor_si256(c0_p1, _mm256_gf2p8mul_epi8(a1, b1));
                    c0_p2 = _mm256_xor_si256(c0_p2, _mm256_gf2p8mul_epi8(as, _mm256_xor_si256(b0, b1)));
                }
                {
                    const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i));
                    const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i + 32u));
                    c1_p0 = _mm256_xor_si256(c1_p0, _mm256_gf2p8mul_epi8(a0, b0));
                    c1_p1 = _mm256_xor_si256(c1_p1, _mm256_gf2p8mul_epi8(a1, b1));
                    c1_p2 = _mm256_xor_si256(c1_p2, _mm256_gf2p8mul_epi8(as, _mm256_xor_si256(b0, b1)));
                }
            }
            const uint8_t q0_0 = h_xor_u8(c0_p0), q0_1 = h_xor_u8(c0_p1), q0_2 = h_xor_u8(c0_p2);
            const uint8_t q1_0 = h_xor_u8(c1_p0), q1_1 = h_xor_u8(c1_p1), q1_2 = h_xor_u8(c1_p2);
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
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(syn_row + i + 32u));
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i));
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + 32u));
                p0 = _mm256_xor_si256(p0, _mm256_gf2p8mul_epi8(a0, b0));
                p1 = _mm256_xor_si256(p1, _mm256_gf2p8mul_epi8(a1, b1));
                p2 = _mm256_xor_si256(p2, _mm256_gf2p8mul_epi8(
                    _mm256_xor_si256(a0, a1), _mm256_xor_si256(b0, b1)));
            }
            const uint8_t r0 = h_xor_u8(p0), r1 = h_xor_u8(p1), r2 = h_xor_u8(p2);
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
            const __m256i a0 = _mm256_unpacklo_epi64(ta0, ta1);
            const __m256i a1 = _mm256_unpackhi_epi64(ta0, ta1);
            const __m256i as = _mm256_xor_si256(a0, a1);
            {
                const uint8_t* wp = pin_ptr(w0 + i);
                const __m256i tb0 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)), shuf_reg);
                const __m256i tb1 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 32u)), shuf_reg);
                __m256i b0 = _mm256_unpacklo_epi64(tb0, tb1);
                const __m256i b1 = _mm256_unpackhi_epi64(tb0, tb1);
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
                __m256i b0 = _mm256_unpacklo_epi64(tb0, tb1);
                const __m256i b1 = _mm256_unpackhi_epi64(tb0, tb1);
                c1_p0 = _mm256_xor_si256(c1_p0, _mm256_gf2p8mul_epi8(a0, b0));
                c1_p1 = _mm256_xor_si256(c1_p1, _mm256_gf2p8mul_epi8(a1, b1));
                b0 = _mm256_xor_si256(b0, b1);
                c1_p2 = _mm256_xor_si256(c1_p2, _mm256_gf2p8mul_epi8(as, b0));
            }
        }
        acc_out[0] ^= fold_gf16_epilogue(h_xor_u8(c0_p0), h_xor_u8(c0_p1), h_xor_u8(c0_p2), alpha);
        acc_out[1] ^= fold_gf16_epilogue(h_xor_u8(c1_p0), h_xor_u8(c1_p1), h_xor_u8(c1_p2), alpha);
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
            const __m256i a0 = _mm256_unpacklo_epi64(ta0, ta1);
            const __m256i a1 = _mm256_unpackhi_epi64(ta0, ta1);
            const __m256i tb0 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i)), shuf);
            const __m256i tb1 = _mm256_shuffle_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wc + i + 32u)), shuf);
            const __m256i b0 = _mm256_unpacklo_epi64(tb0, tb1);
            const __m256i b1 = _mm256_unpackhi_epi64(tb0, tb1);
            p0 = _mm256_xor_si256(p0, _mm256_gf2p8mul_epi8(a0, b0));
            p1 = _mm256_xor_si256(p1, _mm256_gf2p8mul_epi8(a1, b1));
            p2 = _mm256_xor_si256(p2, _mm256_gf2p8mul_epi8(
                _mm256_xor_si256(a0, a1), _mm256_xor_si256(b0, b1)));
        }
        const uint8_t r0 = h_xor_u8(p0), r1 = h_xor_u8(p1), r2 = h_xor_u8(p2);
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
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u));
            __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 32u));
            q00 = _mm256_xor_si256(q00, _mm256_gf2p8mul_epi8(a0, b0));
            q01 = _mm256_xor_si256(q01, _mm256_gf2p8mul_epi8(a1, b1));
            a0 = _mm256_xor_si256(a0, a1);
            b0 = _mm256_xor_si256(b0, b1);
            q02 = _mm256_xor_si256(q02, _mm256_gf2p8mul_epi8(a0, b0));
        }
        {
            const uint8_t* sp = pin_ptr(syn_row + i);
            const uint8_t* wp = pin_ptr(wc + i);
            __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 64u));
            const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 96u));
            __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 64u));
            const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 96u));
            q10 = _mm256_xor_si256(q10, _mm256_gf2p8mul_epi8(a2, b2));
            q11 = _mm256_xor_si256(q11, _mm256_gf2p8mul_epi8(a3, b3));
            a2 = _mm256_xor_si256(a2, a3);
            b2 = _mm256_xor_si256(b2, b3);
            q12 = _mm256_xor_si256(q12, _mm256_gf2p8mul_epi8(a2, b2));
        }
        {
            const uint8_t* sp = pin_ptr(syn_row + i);
            const uint8_t* wp = pin_ptr(wc + i);
            __m256i s0 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 64u)));
            const __m256i s1 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 96u)));
            __m256i t0 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 64u)));
            const __m256i t1 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 32u)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 96u)));
            q20 = _mm256_xor_si256(q20, _mm256_gf2p8mul_epi8(s0, t0));
            q21 = _mm256_xor_si256(q21, _mm256_gf2p8mul_epi8(s1, t1));
            s0 = _mm256_xor_si256(s0, s1);
            t0 = _mm256_xor_si256(t0, t1);
            q22 = _mm256_xor_si256(q22, _mm256_gf2p8mul_epi8(s0, t0));
        }
    }

    const uint16_t q_lo = fold_gf16_epilogue(h_xor_u8(q00), h_xor_u8(q01), h_xor_u8(q02), alpha);
    const uint16_t q_hi = fold_gf16_epilogue(h_xor_u8(q10), h_xor_u8(q11), h_xor_u8(q12), alpha);
    const uint16_t q_sm = fold_gf16_epilogue(h_xor_u8(q20), h_xor_u8(q21), h_xor_u8(q22), alpha);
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
    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp));
    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 16u));
    const __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 32u));
    const __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 48u));
    const uint16_t q_lo = fold_gf16_epilogue(
        h_xor_u8_128(_mm_gf2p8mul_epi8(a0, b0)),
        h_xor_u8_128(_mm_gf2p8mul_epi8(a1, b1)),
        h_xor_u8_128(_mm_gf2p8mul_epi8(_mm_xor_si128(a0, a1), _mm_xor_si128(b0, b1))),
        alpha);
    const uint16_t q_hi = fold_gf16_epilogue(
        h_xor_u8_128(_mm_gf2p8mul_epi8(a2, b2)),
        h_xor_u8_128(_mm_gf2p8mul_epi8(a3, b3)),
        h_xor_u8_128(_mm_gf2p8mul_epi8(_mm_xor_si128(a2, a3), _mm_xor_si128(b2, b3))),
        alpha);
    const __m128i t0 = _mm_xor_si128(b0, b2);
    const __m128i t1 = _mm_xor_si128(b1, b3);
    const uint16_t q_sm = fold_gf16_epilogue(
        h_xor_u8_128(_mm_gf2p8mul_epi8(s0, t0)),
        h_xor_u8_128(_mm_gf2p8mul_epi8(s1, t1)),
        h_xor_u8_128(_mm_gf2p8mul_epi8(_mm_xor_si128(s0, s1), _mm_xor_si128(t0, t1))),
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
    const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp));
    const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16u));
    const __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32u));
    const __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48u));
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
    const __m256i vc = _mm256_set1_epi8(static_cast<char>(c));
    size_t i = 0u;
    if (xor_acc) {
        for (; i + 64u <= len; i += 64u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(s0, vc)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u),
                                _mm256_xor_si256(d1, _mm256_gf2p8mul_epi8(s1, vc)));
        }
        for (; i + 32u <= len; i += 32u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(s0, vc)));
        }
        if (i < len) s_gf8_scale_tail(dst, src, i, len, c, true);
    } else {
        for (; i + 64u <= len; i += 64u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_gf2p8mul_epi8(s0, vc));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u),
                                _mm256_gf2p8mul_epi8(s1, vc));
        }
        for (; i + 32u <= len; i += 32u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_gf2p8mul_epi8(s0, vc));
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
    const __m256i vk0 = _mm256_set1_epi8(static_cast<char>(w0));
    const __m256i vk1 = _mm256_set1_epi8(static_cast<char>(s_gf8_mul(alpha, w1)));
    const __m256i vk2 = _mm256_set1_epi8(static_cast<char>(static_cast<uint8_t>(w0 ^ w1)));

    if (planar_altmap) {
        if (xor_acc) {
            for (size_t i = 0u; i + 64u <= len; i += 64u) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
                const __m256i p0 = _mm256_gf2p8mul_epi8(a0, vk0);
                const __m256i p1 = _mm256_gf2p8mul_epi8(a1, vk1);
                const __m256i p2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(a0, a1), vk2);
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
                const __m256i p0 = _mm256_gf2p8mul_epi8(a0, vk0);
                const __m256i p1 = _mm256_gf2p8mul_epi8(a1, vk1);
                const __m256i p2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(a0, a1), vk2);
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
            const __m256i p0 = _mm256_gf2p8mul_epi8(a0, vk0);
            const __m256i rlo = _mm256_xor_si256(p0, _mm256_gf2p8mul_epi8(a1, vk1));
            const __m256i rhi = _mm256_xor_si256(
                p0, _mm256_gf2p8mul_epi8(_mm256_xor_si256(a0, a1), vk2));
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
            const __m256i p0 = _mm256_gf2p8mul_epi8(a0, vk0);
            const __m256i rlo = _mm256_xor_si256(p0, _mm256_gf2p8mul_epi8(a1, vk1));
            const __m256i rhi = _mm256_xor_si256(
                p0, _mm256_gf2p8mul_epi8(_mm256_xor_si256(a0, a1), vk2));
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
    const __m256i p0 = _mm256_gf2p8mul_epi8(lo, bc_u8_mem(k0));
    const __m256i p1 = _mm256_gf2p8mul_epi8(hi, bc_u8_mem(k1));
    const __m256i p2 = _mm256_gf2p8mul_epi8(s, bc_u8_mem(k2));
    out_lo = _mm256_xor_si256(p0, p1);
    out_hi = _mm256_xor_si256(p0, p2);
}

static CHEETAH_FORCE_INLINE void mul16_mem128(
    __m128i lo, __m128i hi, const uint8_t* k0, const uint8_t* k1, const uint8_t* k2,
    __m128i& out_lo, __m128i& out_hi) noexcept {
    const __m128i s = _mm_xor_si128(lo, hi);
    const __m128i p0 = _mm_gf2p8mul_epi8(lo, bc_u8_mem128(k0));
    const __m128i p1 = _mm_gf2p8mul_epi8(hi, bc_u8_mem128(k1));
    const __m128i p2 = _mm_gf2p8mul_epi8(s, bc_u8_mem128(k2));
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
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 64u));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 96u));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
        const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
        const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_gf2p8mul_epi8(a0, b0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_gf2p8mul_epi8(a1, b1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), _mm256_gf2p8mul_epi8(a2, b2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), _mm256_gf2p8mul_epi8(a3, b3));
    }
    for (; i + 32u <= count; i += 32u) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_gf2p8mul_epi8(a, b));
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
    const __m256i valpha = _mm256_set1_epi8(static_cast<char>(alpha));

    size_t i = 0u;
    for (; i + 32u <= count; i += 32u) {
        auto* dp = reinterpret_cast<__m256i*>(dst + i);
        const auto* sp = reinterpret_cast<const __m256i*>(src + i);
        const __m256i ta0 = _mm256_shuffle_epi8(_mm256_loadu_si256(dp), shuf_de);
        const __m256i ta1 = _mm256_shuffle_epi8(_mm256_loadu_si256(dp + 1), shuf_de);
        const __m256i a0 = _mm256_unpacklo_epi64(ta0, ta1);
        const __m256i a1 = _mm256_unpackhi_epi64(ta0, ta1);

        const __m256i tb0 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp), shuf_de);
        const __m256i tb1 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp + 1), shuf_de);
        const __m256i b0 = _mm256_unpacklo_epi64(tb0, tb1);
        const __m256i b1 = _mm256_unpackhi_epi64(tb0, tb1);

        const __m256i p0 = _mm256_gf2p8mul_epi8(a0, b0);
        const __m256i p1 = _mm256_gf2p8mul_epi8(_mm256_gf2p8mul_epi8(a1, b1), valpha);
        const __m256i p2 = _mm256_gf2p8mul_epi8(
            _mm256_xor_si256(a0, a1), _mm256_xor_si256(b0, b1));
        const __m256i r0 = _mm256_xor_si256(p0, p1);
        const __m256i r1 = _mm256_xor_si256(p0, p2);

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

static CHEETAH_FORCE_INLINE void mul16_dyn_mem(
    __m256i a0, __m256i a1, __m256i b0, __m256i b1, const uint8_t* alphap,
    __m256i& o0, __m256i& o1) noexcept {
    const __m256i p0 = _mm256_gf2p8mul_epi8(a0, b0);
    const __m256i p1 = _mm256_gf2p8mul_epi8(_mm256_gf2p8mul_epi8(a1, b1), bc_u8_mem(alphap));
    const __m256i p2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(a0, a1), _mm256_xor_si256(b0, b1));
    o0 = _mm256_xor_si256(p0, p1);
    o1 = _mm256_xor_si256(p0, p2);
}

CHEETAH_NOINLINE void pointwise_mul_gf32_gfni(uint32_t* __restrict dst,
                                              const uint32_t* __restrict src,
                                              size_t count,
                                              uint8_t alpha,
                                              uint16_t beta) noexcept {
    Pw32Consts pc{};
    pc.alpha = alpha;
    fill_m16(beta, alpha, pc.bk0, pc.bk1, pc.bk2);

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
        _mm256_storeu_si256(pa, a0);
        _mm256_storeu_si256(pa + 1, a1);
        _mm256_storeu_si256(pa + 2, a2);
        _mm256_storeu_si256(pa + 3, a3);

        // In-lane 4x4 transpose of `src[i..i+31]` directly into 4 YMMs (`b0..b3`).
        __m256i b0 = _mm256_loadu_si256(pb);
        __m256i b1 = _mm256_loadu_si256(pb + 1);
        __m256i b2 = _mm256_loadu_si256(pb + 2);
        __m256i b3 = _mm256_loadu_si256(pb + 3);
        transpose4x4_u32_256(b0, b1, b2, b3, shuf);

        __m256i p0_lo, p0_hi;
        mul16_dyn_mem(_mm256_loadu_si256(pa), _mm256_loadu_si256(pa + 1),
                      b0, b1, &cp->alpha, p0_lo, p0_hi);

        // Immediately fold (a0^a2, a1^a3) into pa[0..1] and (b0^b2, b1^b3) into b0..b1!
        const __m256i hi_a0 = _mm256_loadu_si256(pa + 2);
        const __m256i hi_a1 = _mm256_loadu_si256(pa + 3);
        const __m256i sa0 = _mm256_xor_si256(_mm256_loadu_si256(pa), hi_a0);
        const __m256i sa1 = _mm256_xor_si256(_mm256_loadu_si256(pa + 1), hi_a1);
        b0 = _mm256_xor_si256(b0, b2);
        b1 = _mm256_xor_si256(b1, b3);

        __m256i p2_lo, p2_hi;
        mul16_dyn_mem(sa0, sa1, b0, b1, &cp->alpha, p2_lo, p2_hi);
        _mm256_storeu_si256(pa, _mm256_xor_si256(p0_lo, p2_lo));
        _mm256_storeu_si256(pa + 1, _mm256_xor_si256(p0_hi, p2_hi));

        __m256i t_lo, t_hi, p1_lo, p1_hi;
        mul16_dyn_mem(hi_a0, hi_a1, b2, b3, &cp->alpha, t_lo, t_hi);
        mul16_mem(t_lo, t_hi, &cp->bk0, &cp->bk1, &cp->bk2, p1_lo, p1_hi);

        const __m256i r0 = _mm256_xor_si256(p0_lo, p1_lo);
        const __m256i r1 = _mm256_xor_si256(p0_hi, p1_hi);
        const __m256i r2 = _mm256_loadu_si256(pa);
        const __m256i r3 = _mm256_loadu_si256(pa + 1);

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

    const __m256i vc = _mm256_set1_epi8(static_cast<char>(c));
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    size_t i = 0u;
    for (; i + 128u <= len; i += 128u) {
        const __m256i p0 = _mm256_gf2p8mul_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), vc);
        const __m256i p1 = _mm256_gf2p8mul_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), vc);
        const __m256i p2 = _mm256_gf2p8mul_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u)), vc);
        const __m256i p3 = _mm256_gf2p8mul_epi8(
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
        const __m256i p0 = _mm256_gf2p8mul_epi8(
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

    const __m256i vk0 = _mm256_set1_epi8(static_cast<char>(w0));
    const __m256i vk1 = _mm256_set1_epi8(static_cast<char>(s_gf8_mul(alpha, w1)));
    const __m256i vk2 = _mm256_set1_epi8(static_cast<char>(static_cast<uint8_t>(w0 ^ w1)));
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();

    if (planar_altmap) {
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i p0 = _mm256_gf2p8mul_epi8(a0, vk0);
            const __m256i p1 = _mm256_gf2p8mul_epi8(a1, vk1);
            const __m256i p2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(a0, a1), vk2);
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
        const __m256i p0 = _mm256_gf2p8mul_epi8(a0, vk0);
        const __m256i rlo = _mm256_xor_si256(p0, _mm256_gf2p8mul_epi8(a1, vk1));
        const __m256i rhi = _mm256_xor_si256(
            p0, _mm256_gf2p8mul_epi8(_mm256_xor_si256(a0, a1), vk2));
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

static constexpr ShardECKernelTable kShardECGfniTable = {
    "AVX2+GFNI",
    &xor_and_or_reduce_gfni,
    &xor_cmp_or_reduce_gfni,
    &or_reduce_gfni,
    &mem_xor_gfni,
    &mem_xor3_gfni,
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
};

}  // namespace

const ShardECKernelTable& get_shard_ec_kernels_gfni() noexcept {
    return kShardECGfniTable;
}

}  // namespace cheetah_core::shard_ec

#endif  // defined(__x86_64__) || defined(_M_X64)
