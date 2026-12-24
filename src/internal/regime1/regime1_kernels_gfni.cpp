// Strictly pure-POD AVX2 + VEX GFNI leaf kernels for Regime 1 (Native GF(2^8) LCH-AFFT).
// ZERO STL containers/templates -> ZERO COMDAT symbol poisoning across baseline TUs!

#if defined(__x86_64__) || defined(_M_X64)

#include "regime1_kernels_gfni.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "core/gf256.hpp"

namespace cheetah_core::r1_gfni {

namespace {

inline uint32_t log2_pow2_local(uint32_t p) noexcept {
    uint32_t k = 0;
    while (p > 1u) { p >>= 1u; ++k; }
    return k;
}

CHEETAH_NOINLINE void gf256_r2_fwd_unit_avx2(uint8_t* __restrict px,
                                                      uint8_t* __restrict py,
                                                      size_t bytes) noexcept {
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos), _mm256_xor_si256(x0, y0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32), _mm256_xor_si256(x1, y1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), x0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 32), x1);
    }
}

CHEETAH_NOINLINE void gf256_r2_inv_unit_avx2(uint8_t* __restrict px,
                                                      uint8_t* __restrict py,
                                                      size_t bytes) noexcept {
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), _mm256_xor_si256(x0, y0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 32), _mm256_xor_si256(x1, y1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos), y0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32), y1);
    }
}

template <uint8_t Unroll, bool UsePrefetch>
CHEETAH_NOINLINE void gf256_r2_fwd_gen_t(uint8_t* __restrict px,
                                                  uint8_t* __restrict py,
                                                  uint8_t tw,
                                                  size_t bytes,
                                                  size_t pf_bytes) noexcept {
    const __m256i vw = gf256_mulmat_256(tw);
    size_t pos = 0;
    if constexpr (Unroll == 4) {
        for (; pos + 128 <= bytes; pos += 128) {
            if constexpr (UsePrefetch) {
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + 64 + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + 64 + pf_bytes), _MM_HINT_T0);
            }
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 64));
            const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 64));
            const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 96));
            const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 96));
            const __m256i nx0 = _mm256_xor_si256(x0, gf256_mul_m256(y0, vw));
            const __m256i nx1 = _mm256_xor_si256(x1, gf256_mul_m256(y1, vw));
            const __m256i nx2 = _mm256_xor_si256(x2, gf256_mul_m256(y2, vw));
            const __m256i nx3 = _mm256_xor_si256(x3, gf256_mul_m256(y3, vw));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos), nx0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), _mm256_xor_si256(y0, nx0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32), nx1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 32), _mm256_xor_si256(y1, nx1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 64), nx2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 64), _mm256_xor_si256(y2, nx2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 96), nx3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 96), _mm256_xor_si256(y3, nx3));
        }
    } else if constexpr (Unroll == 2) {
        for (; pos + 64 <= bytes; pos += 64) {
            if constexpr (UsePrefetch) {
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
            }
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
            const __m256i nx0 = _mm256_xor_si256(x0, gf256_mul_m256(y0, vw));
            const __m256i nx1 = _mm256_xor_si256(x1, gf256_mul_m256(y1, vw));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos), nx0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), _mm256_xor_si256(y0, nx0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32), nx1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 32), _mm256_xor_si256(y1, nx1));
        }
    }
    for (; pos + 32 <= bytes; pos += 32) {
        if constexpr (UsePrefetch) {
            if ((pos & 63u) == 0) {
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
            }
        }
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i nx0 = _mm256_xor_si256(x0, gf256_mul_m256(y0, vw));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos), nx0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), _mm256_xor_si256(y0, nx0));
    }
}

template <uint8_t Unroll, bool UsePrefetch>
CHEETAH_NOINLINE void gf256_r2_inv_gen_t(uint8_t* __restrict px,
                                                  uint8_t* __restrict py,
                                                  uint8_t tw,
                                                  size_t bytes,
                                                  size_t pf_bytes) noexcept {
    const __m256i vw = gf256_mulmat_256(tw);
    size_t pos = 0;
    if constexpr (Unroll == 4) {
        for (; pos + 128 <= bytes; pos += 128) {
            if constexpr (UsePrefetch) {
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + 64 + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + 64 + pf_bytes), _MM_HINT_T0);
            }
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 64));
            const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 64));
            const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 96));
            const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 96));
            const __m256i ny0 = _mm256_xor_si256(y0, x0);
            const __m256i ny1 = _mm256_xor_si256(y1, x1);
            const __m256i ny2 = _mm256_xor_si256(y2, x2);
            const __m256i ny3 = _mm256_xor_si256(y3, x3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), ny0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos),
                                _mm256_xor_si256(x0, gf256_mul_m256(ny0, vw)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 32), ny1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32),
                                _mm256_xor_si256(x1, gf256_mul_m256(ny1, vw)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 64), ny2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 64),
                                _mm256_xor_si256(x2, gf256_mul_m256(ny2, vw)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 96), ny3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 96),
                                _mm256_xor_si256(x3, gf256_mul_m256(ny3, vw)));
        }
    } else if constexpr (Unroll == 2) {
        for (; pos + 64 <= bytes; pos += 64) {
            if constexpr (UsePrefetch) {
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
            }
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
            const __m256i ny0 = _mm256_xor_si256(y0, x0);
            const __m256i ny1 = _mm256_xor_si256(y1, x1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), ny0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos),
                                _mm256_xor_si256(x0, gf256_mul_m256(ny0, vw)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 32), ny1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32),
                                _mm256_xor_si256(x1, gf256_mul_m256(ny1, vw)));
        }
    }
    for (; pos + 32 <= bytes; pos += 32) {
        if constexpr (UsePrefetch) {
            if ((pos & 63u) == 0) {
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
            }
        }
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i ny0 = _mm256_xor_si256(y0, x0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), ny0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos),
                            _mm256_xor_si256(x0, gf256_mul_m256(ny0, vw)));
    }
}

template <bool ZHi>
CHEETAH_NOINLINE void gf256_r4_cantor_fwd_t(uint8_t* __restrict p0,
                                                     uint8_t* __restrict p1,
                                                     uint8_t* __restrict p2,
                                                     uint8_t* __restrict p3,
                                                     uint8_t tw02,
                                                     uint8_t tw01,
                                                     uint8_t tw23,
                                                     size_t bytes) noexcept {
    const __m256i v02 = gf256_mulmat_256(tw02);
    const __m256i v01 = gf256_mulmat_256(tw01);
    const __m256i v23 = gf256_mulmat_256(tw23);
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        if constexpr (!ZHi) {
            a0 = _mm256_xor_si256(a0, gf256_mul_m256(a2, v02));
            a1 = _mm256_xor_si256(a1, gf256_mul_m256(a3, v02));
        }
        a2 = _mm256_xor_si256(a2, a0);
        a3 = _mm256_xor_si256(a3, a1);
        a0 = _mm256_xor_si256(a0, gf256_mul_m256(a1, v01));
        a1 = _mm256_xor_si256(a1, a0);
        a2 = _mm256_xor_si256(a2, gf256_mul_m256(a3, v23));
        a3 = _mm256_xor_si256(a3, a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), a3);
    }
}

template <bool ZHi>
CHEETAH_NOINLINE void gf256_r4_cantor_inv_t(uint8_t* __restrict p0,
                                                     uint8_t* __restrict p1,
                                                     uint8_t* __restrict p2,
                                                     uint8_t* __restrict p3,
                                                     uint8_t tw02,
                                                     uint8_t tw01,
                                                     uint8_t tw23,
                                                     size_t bytes) noexcept {
    const __m256i v02 = gf256_mulmat_256(tw02);
    const __m256i v01 = gf256_mulmat_256(tw01);
    const __m256i v23 = gf256_mulmat_256(tw23);
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        a1 = _mm256_xor_si256(a1, a0);
        a0 = _mm256_xor_si256(a0, gf256_mul_m256(a1, v01));
        a3 = _mm256_xor_si256(a3, a2);
        a2 = _mm256_xor_si256(a2, gf256_mul_m256(a3, v23));
        a2 = _mm256_xor_si256(a2, a0);
        a3 = _mm256_xor_si256(a3, a1);
        if constexpr (!ZHi) {
            a0 = _mm256_xor_si256(a0, gf256_mul_m256(a2, v02));
            a1 = _mm256_xor_si256(a1, gf256_mul_m256(a3, v02));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), a3);
    }
}

CHEETAH_NOINLINE void gf256_r4_f4_zero_fwd_gfni(uint8_t* __restrict p0,
                                                         uint8_t* __restrict p1,
                                                         uint8_t* __restrict p2,
                                                         uint8_t* __restrict p3,
                                                         uint8_t omega,
                                                         size_t bytes) noexcept {
    const __m256i vom = gf256_mulmat_256(omega);
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);
        const __m256i a0 = _mm256_loadu_si256(q0);
        const __m256i a1 = _mm256_loadu_si256(q1);
        const __m256i a2 = _mm256_loadu_si256(q2);
        const __m256i a3 = _mm256_loadu_si256(q3);
        const __m256i s = _mm256_xor_si256(a1, a3);
        const __m256i ws = gf256_mul_m256(s, vom);
        const __m256i y2 = _mm256_xor_si256(_mm256_xor_si256(a0, a2), ws);
        _mm256_storeu_si256(q0, a0);
        _mm256_storeu_si256(q1, _mm256_xor_si256(a0, a1));
        _mm256_storeu_si256(q2, y2);
        _mm256_storeu_si256(q3, _mm256_xor_si256(y2, s));
    }
}

CHEETAH_NOINLINE void gf256_r4_f4_zero_inv_gfni(uint8_t* __restrict p0,
                                                         uint8_t* __restrict p1,
                                                         uint8_t* __restrict p2,
                                                         uint8_t* __restrict p3,
                                                         uint8_t omega,
                                                         size_t bytes) noexcept {
    const __m256i vom = gf256_mulmat_256(omega);
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);
        const __m256i y0 = _mm256_loadu_si256(q0);
        const __m256i y1 = _mm256_loadu_si256(q1);
        const __m256i y2 = _mm256_loadu_si256(q2);
        const __m256i y3 = _mm256_loadu_si256(q3);
        const __m256i u1 = _mm256_xor_si256(y0, y1);
        const __m256i s = _mm256_xor_si256(y2, y3);
        const __m256i ws = gf256_mul_m256(s, vom);
        const __m256i u2 = _mm256_xor_si256(_mm256_xor_si256(y0, y2), ws);
        _mm256_storeu_si256(q0, y0);
        _mm256_storeu_si256(q1, u1);
        _mm256_storeu_si256(q2, u2);
        _mm256_storeu_si256(q3, _mm256_xor_si256(u1, s));
    }
}

CHEETAH_NOINLINE void gf256_r4_f4_gen_fwd_gfni(uint8_t* __restrict p0,
                                                        uint8_t* __restrict p1,
                                                        uint8_t* __restrict p2,
                                                        uint8_t* __restrict p3,
                                                        GF256DecoupledF4Prepared prep,
                                                        size_t bytes) noexcept {
    const __m256i vmu = gf256_mulmat_256(prep.mu0);
    const __m256i vk2 = gf256_mulmat_256(prep.k2);
    const __m256i vk3 = gf256_mulmat_256(prep.k3);
    const __m256i vom = gf256_mulmat_256(prep.omega);
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);
        const __m256i a0 = _mm256_loadu_si256(q0);
        const __m256i a1 = _mm256_loadu_si256(q1);
        const __m256i a2 = _mm256_loadu_si256(q2);
        const __m256i a3 = _mm256_loadu_si256(q3);

        const __m256i m1 = gf256_mul_m256(a1, vmu);
        const __m256i m2 = gf256_mul_m256(a2, vk2);
        const __m256i m3 = gf256_mul_m256(a3, vk2);
        const __m256i m4 = gf256_mul_m256(a3, vk3);
        const __m256i m5 = gf256_mul_m256(a3, vmu);

        const __m256i u0 = _mm256_xor_si256(_mm256_xor_si256(a0, m1), _mm256_xor_si256(m2, m4));
        const __m256i u1 = _mm256_xor_si256(a1, m3);
        const __m256i u2 = _mm256_xor_si256(a2, m5);

        const __m256i s = _mm256_xor_si256(u1, a3);
        const __m256i ws = gf256_mul_m256(s, vom);
        const __m256i y2 = _mm256_xor_si256(_mm256_xor_si256(u0, u2), ws);

        _mm256_storeu_si256(q0, u0);
        _mm256_storeu_si256(q1, _mm256_xor_si256(u0, u1));
        _mm256_storeu_si256(q2, y2);
        _mm256_storeu_si256(q3, _mm256_xor_si256(y2, s));
    }
}

CHEETAH_NOINLINE void gf256_r4_f4_gen_inv_gfni(uint8_t* __restrict p0,
                                                        uint8_t* __restrict p1,
                                                        uint8_t* __restrict p2,
                                                        uint8_t* __restrict p3,
                                                        GF256DecoupledF4Prepared prep,
                                                        size_t bytes) noexcept {
    const __m256i vmu = gf256_mulmat_256(prep.mu0);
    const __m256i vk2 = gf256_mulmat_256(prep.k2);
    const __m256i vk3 = gf256_mulmat_256(prep.k3);
    const __m256i vom = gf256_mulmat_256(prep.omega);
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);
        const __m256i y0 = _mm256_loadu_si256(q0);
        const __m256i y1 = _mm256_loadu_si256(q1);
        const __m256i y2 = _mm256_loadu_si256(q2);
        const __m256i y3 = _mm256_loadu_si256(q3);

        const __m256i u1 = _mm256_xor_si256(y0, y1);
        const __m256i s = _mm256_xor_si256(y2, y3);
        const __m256i ws = gf256_mul_m256(s, vom);
        const __m256i u2 = _mm256_xor_si256(_mm256_xor_si256(y0, y2), ws);
        const __m256i u3 = _mm256_xor_si256(u1, s);

        const __m256i m1 = gf256_mul_m256(u1, vmu);
        const __m256i m2 = gf256_mul_m256(u2, vk2);
        const __m256i m3 = gf256_mul_m256(u3, vk2);
        const __m256i m4 = gf256_mul_m256(u3, vk3);
        const __m256i m5 = gf256_mul_m256(u3, vmu);

        _mm256_storeu_si256(q0, _mm256_xor_si256(_mm256_xor_si256(y0, m1), _mm256_xor_si256(m2, m4)));
        _mm256_storeu_si256(q1, _mm256_xor_si256(u1, m3));
        _mm256_storeu_si256(q2, _mm256_xor_si256(u2, m5));
        _mm256_storeu_si256(q3, u3);
    }
}

template <bool ZHi>
CHEETAH_NOINLINE void gf256_r8_fwd_t(uint8_t* __restrict base,
                                              size_t row_step,
                                              const uint8_t* __restrict tw7,
                                              size_t bytes) noexcept {
    uint8_t* p0 = base;
    uint8_t* p1 = p0 + row_step;
    uint8_t* p2 = p1 + row_step;
    uint8_t* p3 = p2 + row_step;
    uint8_t* p4 = p3 + row_step;
    uint8_t* p5 = p4 + row_step;
    uint8_t* p6 = p5 + row_step;
    uint8_t* p7 = p6 + row_step;
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        CHEETAH_ASM_KEEP("+r"(tw));

        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p4 + pos));
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p5 + pos));
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p6 + pos));
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p7 + pos));

        if constexpr (!ZHi) {
            const __m256i vhi = gf256_mulmat_256(tw[0]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
            d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
        }
        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);

        {
            const __m256i vm0 = gf256_mulmat_256(tw[1]);
            const __m256i vm1 = gf256_mulmat_256(tw[2]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
            d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
        }

        {
            const __m256i vl0 = gf256_mulmat_256(tw[3]);
            const __m256i vl1 = gf256_mulmat_256(tw[4]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
        }
        {
            const __m256i vl2 = gf256_mulmat_256(tw[5]);
            const __m256i vl3 = gf256_mulmat_256(tw[6]);
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
            d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos), d0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), d1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), d2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), d3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p4 + pos), d4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p5 + pos), d5);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p6 + pos), d6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p7 + pos), d7);
    }
}

template <bool ZHi>
CHEETAH_NOINLINE void gf256_r8_inv_t(uint8_t* __restrict base,
                                              size_t row_step,
                                              const uint8_t* __restrict tw7,
                                              size_t bytes) noexcept {
    uint8_t* p0 = base;
    uint8_t* p1 = p0 + row_step;
    uint8_t* p2 = p1 + row_step;
    uint8_t* p3 = p2 + row_step;
    uint8_t* p4 = p3 + row_step;
    uint8_t* p5 = p4 + row_step;
    uint8_t* p6 = p5 + row_step;
    uint8_t* p7 = p6 + row_step;
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        CHEETAH_ASM_KEEP("+r"(tw));

        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p4 + pos));
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p5 + pos));
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p6 + pos));
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p7 + pos));

        {
            const __m256i vl0 = gf256_mulmat_256(tw[3]);
            const __m256i vl1 = gf256_mulmat_256(tw[4]);
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
        }
        {
            const __m256i vl2 = gf256_mulmat_256(tw[5]);
            const __m256i vl3 = gf256_mulmat_256(tw[6]);
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
            d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
        }

        {
            const __m256i vm0 = gf256_mulmat_256(tw[1]);
            const __m256i vm1 = gf256_mulmat_256(tw[2]);
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
            d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
        }

        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);
        if constexpr (!ZHi) {
            const __m256i vhi = gf256_mulmat_256(tw[0]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
            d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos), d0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), d1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), d2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), d3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p4 + pos), d4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p5 + pos), d5);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p6 + pos), d6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p7 + pos), d7);
    }
}

inline void zero_fill_gf8(uint8_t* __restrict dst, size_t len, bool do_nt) noexcept {
    if (do_nt) {
        const __m256i z = _mm256_setzero_si256();
        size_t pos = 0;
        for (; pos + 64 <= len; pos += 64) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), z);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32), z);
        }
        for (; pos + 32 <= len; pos += 32) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), z);
        }
    } else {
        std::memset(dst, 0, len);
    }
}

template <uint32_t NOut, bool FirstBatch, bool DoNt>
CHEETAH_NOINLINE void bary_accum_gf8_t(uint8_t* const* __restrict dsts,
                                       const uint8_t* const* __restrict srcs,
                                       const uint8_t* __restrict coeffs,
                                       uint32_t count,
                                       size_t off,
                                       size_t len) noexcept {
    size_t idx = off;
    const size_t end = off + len;
    for (; idx + 64 <= end; idx += 64) {
        __m256i a0_0 = FirstBatch ? _mm256_setzero_si256()
                                  : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[0] + idx));
        __m256i a0_1 = FirstBatch ? _mm256_setzero_si256()
                                  : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[0] + idx + 32));
        __m256i a1_0 = _mm256_setzero_si256();
        __m256i a1_1 = _mm256_setzero_si256();
        __m256i a2_0 = _mm256_setzero_si256();
        __m256i a2_1 = _mm256_setzero_si256();
        __m256i a3_0 = _mm256_setzero_si256();
        __m256i a3_1 = _mm256_setzero_si256();
        if constexpr (!FirstBatch && NOut >= 2u) {
            a1_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[1] + idx));
            a1_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[1] + idx + 32));
        }
        if constexpr (!FirstBatch && NOut >= 3u) {
            a2_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[2] + idx));
            a2_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[2] + idx + 32));
        }
        if constexpr (!FirstBatch && NOut >= 4u) {
            a3_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[3] + idx));
            a3_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[3] + idx + 32));
        }
        for (uint32_t j = 0; j < count; ++j) {
            const uint8_t* sp = srcs[j] + idx;
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32));
            const size_t coff = static_cast<size_t>(j) * 4u;
            {
                const __m256i vc = gf256_mulmat_256(coeffs[coff + 0u]);
                a0_0 = _mm256_xor_si256(a0_0, gf256_mul_m256(s0, vc));
                a0_1 = _mm256_xor_si256(a0_1, gf256_mul_m256(s1, vc));
            }
            if constexpr (NOut >= 2u) {
                const __m256i vc = gf256_mulmat_256(coeffs[coff + 1u]);
                a1_0 = _mm256_xor_si256(a1_0, gf256_mul_m256(s0, vc));
                a1_1 = _mm256_xor_si256(a1_1, gf256_mul_m256(s1, vc));
            }
            if constexpr (NOut >= 3u) {
                const __m256i vc = gf256_mulmat_256(coeffs[coff + 2u]);
                a2_0 = _mm256_xor_si256(a2_0, gf256_mul_m256(s0, vc));
                a2_1 = _mm256_xor_si256(a2_1, gf256_mul_m256(s1, vc));
            }
            if constexpr (NOut >= 4u) {
                const __m256i vc = gf256_mulmat_256(coeffs[coff + 3u]);
                a3_0 = _mm256_xor_si256(a3_0, gf256_mul_m256(s0, vc));
                a3_1 = _mm256_xor_si256(a3_1, gf256_mul_m256(s1, vc));
            }
        }
        if constexpr (DoNt) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dsts[0] + idx), a0_0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dsts[0] + idx + 32), a0_1);
            if constexpr (NOut >= 2u) {
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dsts[1] + idx), a1_0);
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dsts[1] + idx + 32), a1_1);
            }
            if constexpr (NOut >= 3u) {
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dsts[2] + idx), a2_0);
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dsts[2] + idx + 32), a2_1);
            }
            if constexpr (NOut >= 4u) {
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dsts[3] + idx), a3_0);
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dsts[3] + idx + 32), a3_1);
            }
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[0] + idx), a0_0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[0] + idx + 32), a0_1);
            if constexpr (NOut >= 2u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[1] + idx), a1_0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[1] + idx + 32), a1_1);
            }
            if constexpr (NOut >= 3u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[2] + idx), a2_0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[2] + idx + 32), a2_1);
            }
            if constexpr (NOut >= 4u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[3] + idx), a3_0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[3] + idx + 32), a3_1);
            }
        }
    }
}

// Read-only static zero vector for branchless masked ingress (lives in .rodata, never on stack!).
alignas(32) constexpr uint8_t kZeroVec32[32] = {};

struct FusedSrcLane {
    const uint8_t* base;
    size_t idx_mask;
};

template <bool DoNt>
inline void store_vec256(uint8_t* dst, __m256i v) noexcept {
    if constexpr (DoNt) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst), v);
    } else {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), v);
    }
}

// Spill-free 8-output x 1-source 32B GF(2^8) accumulator (11/16 live YMMs, 8-byte coeff stride).
template <bool FirstBatch, bool DoNt>
CHEETAH_NOINLINE void bary_accum_8_gf8_t(uint8_t* const* __restrict dsts,
                                         const uint8_t* const* __restrict srcs,
                                         const uint8_t* __restrict coeffs,
                                         uint32_t count,
                                         size_t off,
                                         size_t len) noexcept {
    size_t idx = off;
    const size_t end = off + len;
    for (; idx + 32 <= end; idx += 32) {
        __m256i a0 = FirstBatch ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[0] + idx));
        __m256i a1 = FirstBatch ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[1] + idx));
        __m256i a2 = FirstBatch ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[2] + idx));
        __m256i a3 = FirstBatch ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[3] + idx));
        __m256i a4 = FirstBatch ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[4] + idx));
        __m256i a5 = FirstBatch ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[5] + idx));
        __m256i a6 = FirstBatch ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[6] + idx));
        __m256i a7 = FirstBatch ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[7] + idx));
        for (uint32_t j = 0; j < count; ++j) {
            const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + idx));
            const uint8_t* c = coeffs + static_cast<size_t>(j) * 8u;
            a0 = _mm256_xor_si256(a0, gf256_mul_m256(s, gf256_mulmat_256(c[0])));
            a1 = _mm256_xor_si256(a1, gf256_mul_m256(s, gf256_mulmat_256(c[1])));
            a2 = _mm256_xor_si256(a2, gf256_mul_m256(s, gf256_mulmat_256(c[2])));
            a3 = _mm256_xor_si256(a3, gf256_mul_m256(s, gf256_mulmat_256(c[3])));
            a4 = _mm256_xor_si256(a4, gf256_mul_m256(s, gf256_mulmat_256(c[4])));
            a5 = _mm256_xor_si256(a5, gf256_mul_m256(s, gf256_mulmat_256(c[5])));
            a6 = _mm256_xor_si256(a6, gf256_mul_m256(s, gf256_mulmat_256(c[6])));
            a7 = _mm256_xor_si256(a7, gf256_mul_m256(s, gf256_mulmat_256(c[7])));
        }
        store_vec256<DoNt>(dsts[0] + idx, a0);
        store_vec256<DoNt>(dsts[1] + idx, a1);
        store_vec256<DoNt>(dsts[2] + idx, a2);
        store_vec256<DoNt>(dsts[3] + idx, a3);
        store_vec256<DoNt>(dsts[4] + idx, a4);
        store_vec256<DoNt>(dsts[5] + idx, a5);
        store_vec256<DoNt>(dsts[6] + idx, a6);
        store_vec256<DoNt>(dsts[7] + idx, a7);
    }
}

CHEETAH_NOINLINE void gf256_r2_inv_one_valid_gfni(uint8_t* __restrict dst_x,
                                                  uint8_t* __restrict dst_y,
                                                  const uint8_t* __restrict src,
                                                  uint8_t scale,
                                                  size_t bytes) noexcept {
    if (scale == 0u) {
        std::memset(dst_x, 0, bytes);
        copy_mem_avx2(dst_y, src, bytes);
        return;
    }
    if (scale == 1u) {
        size_t pos = 0;
        for (; pos + 64 <= bytes; pos += 64) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos + 32), v1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos + 32), v1);
        }
        for (; pos + 32 <= bytes; pos += 32) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos), v0);
        }
        return;
    }
    const __m256i vscale = gf256_mulmat_256(scale);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos + 32), v1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos), gf256_mul_m256(v0, vscale));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos + 32), gf256_mul_m256(v1, vscale));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos), gf256_mul_m256(v0, vscale));
    }
}

template <bool DoNt>
CHEETAH_NOINLINE void gf256_r2_fwd_one_out_t(uint8_t* __restrict dst,
                                             const uint8_t* __restrict src_x,
                                             const uint8_t* __restrict src_y,
                                             uint8_t tw,
                                             size_t bytes) noexcept {
    if (tw == 0u) {
        if constexpr (DoNt) store_mem_nt_avx2(dst, src_x, bytes);
        else copy_mem_avx2(dst, src_x, bytes);
        return;
    }
    if (tw == 1u) {
        size_t pos = 0;
        for (; pos + 64 <= bytes; pos += 64) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos + 32));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos + 32));
            store_vec256<DoNt>(dst + pos, _mm256_xor_si256(x0, y0));
            store_vec256<DoNt>(dst + pos + 32, _mm256_xor_si256(x1, y1));
        }
        for (; pos + 32 <= bytes; pos += 32) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
            store_vec256<DoNt>(dst + pos, _mm256_xor_si256(x0, y0));
        }
        return;
    }
    const __m256i vw = gf256_mulmat_256(tw);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos + 32));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos + 32));
        store_vec256<DoNt>(dst + pos, _mm256_xor_si256(x0, gf256_mul_m256(y0, vw)));
        store_vec256<DoNt>(dst + pos + 32, _mm256_xor_si256(x1, gf256_mul_m256(y1, vw)));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
        store_vec256<DoNt>(dst + pos, _mm256_xor_si256(x0, gf256_mul_m256(y0, vw)));
    }
}

template <bool DoNt>
CHEETAH_NOINLINE void gf256_r2_fwd_two_out_t(uint8_t* __restrict dst_x,
                                             uint8_t* __restrict dst_y,
                                             const uint8_t* __restrict src_x,
                                             const uint8_t* __restrict src_y,
                                             uint8_t tw,
                                             size_t bytes) noexcept {
    if (tw == 0u) {
        size_t pos = 0;
        for (; pos + 64 <= bytes; pos += 64) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos + 32));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos + 32));
            store_vec256<DoNt>(dst_x + pos, x0);
            store_vec256<DoNt>(dst_x + pos + 32, x1);
            store_vec256<DoNt>(dst_y + pos, _mm256_xor_si256(x0, y0));
            store_vec256<DoNt>(dst_y + pos + 32, _mm256_xor_si256(x1, y1));
        }
        for (; pos + 32 <= bytes; pos += 32) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
            store_vec256<DoNt>(dst_x + pos, x0);
            store_vec256<DoNt>(dst_y + pos, _mm256_xor_si256(x0, y0));
        }
        return;
    }
    if (tw == 1u) {
        size_t pos = 0;
        for (; pos + 64 <= bytes; pos += 64) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos + 32));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos + 32));
            store_vec256<DoNt>(dst_x + pos, _mm256_xor_si256(x0, y0));
            store_vec256<DoNt>(dst_x + pos + 32, _mm256_xor_si256(x1, y1));
            store_vec256<DoNt>(dst_y + pos, x0);
            store_vec256<DoNt>(dst_y + pos + 32, x1);
        }
        for (; pos + 32 <= bytes; pos += 32) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
            store_vec256<DoNt>(dst_x + pos, _mm256_xor_si256(x0, y0));
            store_vec256<DoNt>(dst_y + pos, x0);
        }
        return;
    }
    const __m256i vw = gf256_mulmat_256(tw);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos + 32));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos + 32));
        const __m256i nx0 = _mm256_xor_si256(x0, gf256_mul_m256(y0, vw));
        const __m256i nx1 = _mm256_xor_si256(x1, gf256_mul_m256(y1, vw));
        store_vec256<DoNt>(dst_x + pos, nx0);
        store_vec256<DoNt>(dst_x + pos + 32, nx1);
        store_vec256<DoNt>(dst_y + pos, _mm256_xor_si256(y0, nx0));
        store_vec256<DoNt>(dst_y + pos + 32, _mm256_xor_si256(y1, nx1));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
        const __m256i nx0 = _mm256_xor_si256(x0, gf256_mul_m256(y0, vw));
        store_vec256<DoNt>(dst_x + pos, nx0);
        store_vec256<DoNt>(dst_y + pos, _mm256_xor_si256(y0, nx0));
    }
}

template <bool ZHi, bool AllValid, bool XorAcc>
CHEETAH_NOINLINE void gf256_r4_cantor_inv_from_ptrs_t(uint8_t* __restrict dst_base,
                                                      size_t dst_row_step,
                                                      const uint8_t* const* __restrict src_ptrs,
                                                      size_t src_off,
                                                      uint8_t tw02,
                                                      uint8_t tw01,
                                                      uint8_t tw23,
                                                      size_t bytes) noexcept {
    uint8_t* p0 = dst_base;
    uint8_t* p1 = p0 + dst_row_step;
    uint8_t* p2 = p1 + dst_row_step;
    uint8_t* p3 = p2 + dst_row_step;
    const __m256i v02 = gf256_mulmat_256(tw02);
    const __m256i v01 = gf256_mulmat_256(tw01);
    const __m256i v23 = gf256_mulmat_256(tw23);
    const uint8_t* s0 = nullptr;
    const uint8_t* s1 = nullptr;
    const uint8_t* s2 = nullptr;
    const uint8_t* s3 = nullptr;
    FusedSrcLane lanes[4] = {};
    if constexpr (AllValid) {
        s0 = src_ptrs[0] + src_off;
        s1 = src_ptrs[1] + src_off;
        s2 = src_ptrs[2] + src_off;
        s3 = src_ptrs[3] + src_off;
    } else {
        for (uint32_t k = 0u; k < 4u; ++k) {
            if (src_ptrs[k] != nullptr) {
                lanes[k] = FusedSrcLane{src_ptrs[k] + src_off, ~size_t(0)};
            } else {
                lanes[k] = FusedSrcLane{kZeroVec32, size_t(0)};
            }
        }
    }
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        __m256i a0;
        __m256i a1;
        __m256i a2;
        __m256i a3;
        if constexpr (AllValid) {
            a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos));
            a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos));
            a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + pos));
            a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + pos));
        } else {
            a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[0].base + (pos & lanes[0].idx_mask)));
            a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[1].base + (pos & lanes[1].idx_mask)));
            a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[2].base + (pos & lanes[2].idx_mask)));
            a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[3].base + (pos & lanes[3].idx_mask)));
        }
        a1 = _mm256_xor_si256(a1, a0);
        a0 = _mm256_xor_si256(a0, gf256_mul_m256(a1, v01));
        a3 = _mm256_xor_si256(a3, a2);
        a2 = _mm256_xor_si256(a2, gf256_mul_m256(a3, v23));
        a2 = _mm256_xor_si256(a2, a0);
        a3 = _mm256_xor_si256(a3, a1);
        if constexpr (!ZHi) {
            a0 = _mm256_xor_si256(a0, gf256_mul_m256(a2, v02));
            a1 = _mm256_xor_si256(a1, gf256_mul_m256(a3, v02));
        }
        if constexpr (XorAcc) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos)), a0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos)), a1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos)), a2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos)), a3));
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), a2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), a3);
        }
    }
}

template <bool ZHi>
CHEETAH_NOINLINE void gf256_r4_cantor_inv_xor_acc_t(uint8_t* __restrict acc_base,
                                                    const uint8_t* __restrict src_base,
                                                    size_t row_step,
                                                    uint8_t tw02,
                                                    uint8_t tw01,
                                                    uint8_t tw23,
                                                    size_t bytes) noexcept {
    uint8_t* d0 = acc_base;
    uint8_t* d1 = d0 + row_step;
    uint8_t* d2 = d1 + row_step;
    uint8_t* d3 = d2 + row_step;
    const uint8_t* s0 = src_base;
    const uint8_t* s1 = s0 + row_step;
    const uint8_t* s2 = s1 + row_step;
    const uint8_t* s3 = s2 + row_step;
    const __m256i v02 = gf256_mulmat_256(tw02);
    const __m256i v01 = gf256_mulmat_256(tw01);
    const __m256i v23 = gf256_mulmat_256(tw23);
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + pos));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + pos));
        a1 = _mm256_xor_si256(a1, a0);
        a0 = _mm256_xor_si256(a0, gf256_mul_m256(a1, v01));
        a3 = _mm256_xor_si256(a3, a2);
        a2 = _mm256_xor_si256(a2, gf256_mul_m256(a3, v23));
        a2 = _mm256_xor_si256(a2, a0);
        a3 = _mm256_xor_si256(a3, a1);
        if constexpr (!ZHi) {
            a0 = _mm256_xor_si256(a0, gf256_mul_m256(a2, v02));
            a1 = _mm256_xor_si256(a1, gf256_mul_m256(a3, v02));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + pos),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + pos)), a0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + pos),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + pos)), a1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + pos),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + pos)), a2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + pos),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + pos)), a3));
    }
}

template <bool ZHi>
CHEETAH_NOINLINE void gf256_r4_cantor_fwd_oop_t(uint8_t* __restrict dst_base,
                                                const uint8_t* __restrict src_base,
                                                size_t row_step,
                                                uint8_t tw02,
                                                uint8_t tw01,
                                                uint8_t tw23,
                                                size_t bytes) noexcept {
    uint8_t* d0 = dst_base;
    uint8_t* d1 = d0 + row_step;
    uint8_t* d2 = d1 + row_step;
    uint8_t* d3 = d2 + row_step;
    const uint8_t* s0 = src_base;
    const uint8_t* s1 = s0 + row_step;
    const uint8_t* s2 = s1 + row_step;
    const uint8_t* s3 = s2 + row_step;
    const __m256i v02 = gf256_mulmat_256(tw02);
    const __m256i v01 = gf256_mulmat_256(tw01);
    const __m256i v23 = gf256_mulmat_256(tw23);
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + pos));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + pos));
        if constexpr (!ZHi) {
            a0 = _mm256_xor_si256(a0, gf256_mul_m256(a2, v02));
            a1 = _mm256_xor_si256(a1, gf256_mul_m256(a3, v02));
        }
        a2 = _mm256_xor_si256(a2, a0);
        a3 = _mm256_xor_si256(a3, a1);
        a0 = _mm256_xor_si256(a0, gf256_mul_m256(a1, v01));
        a1 = _mm256_xor_si256(a1, a0);
        a2 = _mm256_xor_si256(a2, gf256_mul_m256(a3, v23));
        a3 = _mm256_xor_si256(a3, a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + pos), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + pos), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + pos), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + pos), a3);
    }
}

static inline void flush_nt_64b_burst(uint8_t* __restrict dst,
                                      const uint8_t* __restrict src,
                                      size_t cur) noexcept {
    size_t j = 0;
    for (; j + 64 <= cur; j += 64) {
        const __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + j));
        const __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + j + 32));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + j), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + j + 32), v1);
    }
    if (j + 32 <= cur) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + j),
                            _mm256_load_si256(reinterpret_cast<const __m256i*>(src + j)));
    }
}

template <bool ZHi, bool AllOut, bool DoNt>
CHEETAH_NOINLINE void gf256_r4_cantor_fwd_to_ptrs_t(uint8_t* const* __restrict dst_ptrs,
                                                    size_t dst_off,
                                                    const uint8_t* __restrict src_base,
                                                    size_t src_row_step,
                                                    uint8_t tw02,
                                                    uint8_t tw01,
                                                    uint8_t tw23,
                                                    uint8_t dst_mask,
                                                    size_t bytes) noexcept {
    const uint8_t* s0 = src_base;
    const uint8_t* s1 = s0 + src_row_step;
    const uint8_t* s2 = s1 + src_row_step;
    const uint8_t* s3 = s2 + src_row_step;
    uint8_t* d0 = (AllOut || (dst_mask & 0x01u)) ? (dst_ptrs[0] + dst_off) : nullptr;
    uint8_t* d1 = (AllOut || (dst_mask & 0x02u)) ? (dst_ptrs[1] + dst_off) : nullptr;
    uint8_t* d2 = (AllOut || (dst_mask & 0x04u)) ? (dst_ptrs[2] + dst_off) : nullptr;
    uint8_t* d3 = (AllOut || (dst_mask & 0x08u)) ? (dst_ptrs[3] + dst_off) : nullptr;
    const __m256i v02 = gf256_mulmat_256(tw02);
    const __m256i v01 = gf256_mulmat_256(tw01);
    const __m256i v23 = gf256_mulmat_256(tw23);
    if constexpr (DoNt) {
        constexpr size_t kStageB = 256u;
        alignas(64) uint8_t stage[4u * kStageB];
        uint8_t* stg = stage;
        CHEETAH_ASM_KEEP("+r"(stg));
        for (size_t base = 0; base + 32 <= bytes; ) {
            const size_t rem = (bytes - base) & ~size_t(31u);
            const size_t cur = (rem < kStageB) ? rem : kStageB;
            const __m256i lv02 = gf256_mulmat_256(tw02);
            const __m256i lv01 = gf256_mulmat_256(tw01);
            const __m256i lv23 = gf256_mulmat_256(tw23);
            for (size_t i = 0; i < cur; i += 32) {
                const size_t pos = base + i;
                __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos));
                __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos));
                __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + pos));
                __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + pos));
                if constexpr (!ZHi) {
                    a0 = _mm256_xor_si256(a0, gf256_mul_m256(a2, lv02));
                    a1 = _mm256_xor_si256(a1, gf256_mul_m256(a3, lv02));
                }
                a2 = _mm256_xor_si256(a2, a0);
                a3 = _mm256_xor_si256(a3, a1);
                if constexpr (AllOut) {
                    a0 = _mm256_xor_si256(a0, gf256_mul_m256(a1, lv01));
                    a1 = _mm256_xor_si256(a1, a0);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 0u * kStageB + i), a0);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 1u * kStageB + i), a1);
                    a2 = _mm256_xor_si256(a2, gf256_mul_m256(a3, lv23));
                    a3 = _mm256_xor_si256(a3, a2);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 2u * kStageB + i), a2);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 3u * kStageB + i), a3);
                } else {
                    if (dst_mask & 0x03u) {
                        a0 = _mm256_xor_si256(a0, gf256_mul_m256(a1, lv01));
                        a1 = _mm256_xor_si256(a1, a0);
                        if (dst_mask & 0x01u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 0u * kStageB + i), a0);
                        if (dst_mask & 0x02u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 1u * kStageB + i), a1);
                    }
                    if (dst_mask & 0x0Cu) {
                        a2 = _mm256_xor_si256(a2, gf256_mul_m256(a3, lv23));
                        a3 = _mm256_xor_si256(a3, a2);
                        if (dst_mask & 0x04u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 2u * kStageB + i), a2);
                        if (dst_mask & 0x08u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 3u * kStageB + i), a3);
                    }
                }
            }
            const size_t dbase = dst_off + base;
            if constexpr (AllOut) {
                for (uint32_t k = 0; k < 4u; ++k) {
                    flush_nt_64b_burst(dst_ptrs[k] + dbase, stg + static_cast<size_t>(k) * kStageB, cur);
                }
            } else {
                for (uint32_t k = 0; k < 4u; ++k) {
                    if ((dst_mask >> k) & 1u) {
                        flush_nt_64b_burst(dst_ptrs[k] + dbase, stg + static_cast<size_t>(k) * kStageB, cur);
                    }
                }
            }
            base += cur;
        }
        return;
    }
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + pos));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + pos));
        if constexpr (!ZHi) {
            a0 = _mm256_xor_si256(a0, gf256_mul_m256(a2, v02));
            a1 = _mm256_xor_si256(a1, gf256_mul_m256(a3, v02));
        }
        a2 = _mm256_xor_si256(a2, a0);
        a3 = _mm256_xor_si256(a3, a1);
        if constexpr (AllOut) {
            a0 = _mm256_xor_si256(a0, gf256_mul_m256(a1, v01));
            a1 = _mm256_xor_si256(a1, a0);
            store_vec256<false>(d0 + pos, a0);
            store_vec256<false>(d1 + pos, a1);
            a2 = _mm256_xor_si256(a2, gf256_mul_m256(a3, v23));
            a3 = _mm256_xor_si256(a3, a2);
            store_vec256<false>(d2 + pos, a2);
            store_vec256<false>(d3 + pos, a3);
        } else {
            if (dst_mask & 0x03u) {
                a0 = _mm256_xor_si256(a0, gf256_mul_m256(a1, v01));
                a1 = _mm256_xor_si256(a1, a0);
                if (dst_mask & 0x01u) store_vec256<false>(d0 + pos, a0);
                if (dst_mask & 0x02u) store_vec256<false>(d1 + pos, a1);
            }
            if (dst_mask & 0x0Cu) {
                a2 = _mm256_xor_si256(a2, gf256_mul_m256(a3, v23));
                a3 = _mm256_xor_si256(a3, a2);
                if (dst_mask & 0x04u) store_vec256<false>(d2 + pos, a2);
                if (dst_mask & 0x08u) store_vec256<false>(d3 + pos, a3);
            }
        }
    }
}

template <bool ZHi, bool AllValid, bool XorAcc, bool ColdPf = false>
CHEETAH_NOINLINE void gf256_r8_inv_from_ptrs_t(uint8_t* __restrict dst_base,
                                               size_t dst_row_step,
                                               const uint8_t* const* __restrict src_ptrs,
                                               size_t src_off,
                                               const uint8_t* __restrict tw7,
                                               size_t bytes) noexcept {
    FusedSrcLane lanes[8] = {};
    if constexpr (!AllValid) {
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (src_ptrs[k] != nullptr) {
                lanes[k] = FusedSrcLane{src_ptrs[k] + src_off, ~size_t(0)};
            } else {
                lanes[k] = FusedSrcLane{kZeroVec32, size_t(0)};
            }
        }
    }
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        CHEETAH_ASM_KEEP("+r"(tw), "+r"(pos));

        __m256i d0;
        __m256i d1;
        __m256i d2;
        __m256i d3;
        __m256i d4;
        __m256i d5;
        __m256i d6;
        __m256i d7;
        if constexpr (AllValid) {
            const size_t spos = src_off + pos;
            if constexpr (ColdPf) {
                if ((pos & 63u) == 0u && pos + 576u <= bytes) {
                    _mm_prefetch(reinterpret_cast<const char*>(src_ptrs[0] + spos + 512u), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(src_ptrs[1] + spos + 512u), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(src_ptrs[2] + spos + 512u), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(src_ptrs[3] + spos + 512u), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(src_ptrs[4] + spos + 512u), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(src_ptrs[5] + spos + 512u), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(src_ptrs[6] + spos + 512u), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(src_ptrs[7] + spos + 512u), _MM_HINT_NTA);
                }
            }
            d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_ptrs[0] + spos));
            d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_ptrs[1] + spos));
            d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_ptrs[2] + spos));
            d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_ptrs[3] + spos));
            d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_ptrs[4] + spos));
            d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_ptrs[5] + spos));
            d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_ptrs[6] + spos));
            d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_ptrs[7] + spos));
        } else {
            d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[0].base + (pos & lanes[0].idx_mask)));
            d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[1].base + (pos & lanes[1].idx_mask)));
            d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[2].base + (pos & lanes[2].idx_mask)));
            d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[3].base + (pos & lanes[3].idx_mask)));
            d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[4].base + (pos & lanes[4].idx_mask)));
            d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[5].base + (pos & lanes[5].idx_mask)));
            d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[6].base + (pos & lanes[6].idx_mask)));
            d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[7].base + (pos & lanes[7].idx_mask)));
        }

        {
            const __m256i vl0 = gf256_mulmat_256(tw[3]);
            const __m256i vl1 = gf256_mulmat_256(tw[4]);
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
        }
        {
            const __m256i vl2 = gf256_mulmat_256(tw[5]);
            const __m256i vl3 = gf256_mulmat_256(tw[6]);
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
            d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
        }

        {
            const __m256i vm0 = gf256_mulmat_256(tw[1]);
            const __m256i vm1 = gf256_mulmat_256(tw[2]);
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
            d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
        }

        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);
        if constexpr (!ZHi) {
            const __m256i vhi = gf256_mulmat_256(tw[0]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
            d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
        }

        uint8_t* dp = dst_base + pos;
        if constexpr (XorAcc) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), d0));
            dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), d1));
            dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), d2));
            dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), d3));
            dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), d4));
            dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), d5));
            dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), d6));
            dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), d7));
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d0); dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d1); dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d2); dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d3); dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d4); dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d5); dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d6); dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d7);
        }
    }
}

template <bool ZHi, bool AllValid, bool InitDst, bool ColdPf = false>
CHEETAH_NOINLINE void gf256_r8_inv_from_ptrs_dual_acc_t(uint8_t* __restrict dst_lo,
                                                        uint8_t* __restrict dst_hi,
                                                        size_t dst_row_step,
                                                        const uint8_t* const* __restrict src_ptrs,
                                                        size_t src_off,
                                                        const uint8_t* __restrict tw7,
                                                        uint8_t w_lo,
                                                        size_t bytes) noexcept {
    FusedSrcLane lanes[8] = {};
    if constexpr (!AllValid) {
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (src_ptrs[k] != nullptr) {
                lanes[k] = FusedSrcLane{src_ptrs[k] + src_off, ~size_t(0)};
            } else {
                lanes[k] = FusedSrcLane{kZeroVec32, size_t(0)};
            }
        }
    }

    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        CHEETAH_ASM_KEEP("+r"(tw), "+r"(pos));

        __m256i d0, d1, d2, d3, d4, d5, d6, d7;
        if constexpr (AllValid) {
            const size_t spos = src_off + pos;
            if constexpr (ColdPf) {
                if ((pos & 63u) == 0u && pos + 576u <= bytes) {
                    _mm_prefetch(reinterpret_cast<const char*>(src_ptrs[0] + spos + 512u), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(src_ptrs[1] + spos + 512u), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(src_ptrs[2] + spos + 512u), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(src_ptrs[3] + spos + 512u), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(src_ptrs[4] + spos + 512u), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(src_ptrs[5] + spos + 512u), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(src_ptrs[6] + spos + 512u), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(src_ptrs[7] + spos + 512u), _MM_HINT_NTA);
                }
            }
            d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_ptrs[0] + spos));
            d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_ptrs[1] + spos));
            d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_ptrs[2] + spos));
            d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_ptrs[3] + spos));
            d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_ptrs[4] + spos));
            d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_ptrs[5] + spos));
            d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_ptrs[6] + spos));
            d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_ptrs[7] + spos));
        } else {
            d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[0].base + (pos & lanes[0].idx_mask)));
            d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[1].base + (pos & lanes[1].idx_mask)));
            d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[2].base + (pos & lanes[2].idx_mask)));
            d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[3].base + (pos & lanes[3].idx_mask)));
            d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[4].base + (pos & lanes[4].idx_mask)));
            d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[5].base + (pos & lanes[5].idx_mask)));
            d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[6].base + (pos & lanes[6].idx_mask)));
            d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes[7].base + (pos & lanes[7].idx_mask)));
        }

        {
            const __m256i vl0 = gf256_mulmat_256(tw[3]);
            const __m256i vl1 = gf256_mulmat_256(tw[4]);
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
        }
        {
            const __m256i vl2 = gf256_mulmat_256(tw[5]);
            const __m256i vl3 = gf256_mulmat_256(tw[6]);
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
            d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
        }
        {
            const __m256i vm0 = gf256_mulmat_256(tw[1]);
            const __m256i vm1 = gf256_mulmat_256(tw[2]);
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
            d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
        }

        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);
        if constexpr (!ZHi) {
            const __m256i vhi = gf256_mulmat_256(tw[0]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
            d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
        }

        const __m256i vw = gf256_mulmat_256(w_lo);
        auto emit_32 = [&](uint8_t* dl, uint8_t* dh, __m256i a) noexcept {
            const __m256i t = gf256_mul_m256(a, vw);
            const __m256i h = _mm256_xor_si256(a, t);
            if constexpr (InitDst) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dl), t);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dh), h);
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dl),
                                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dl)), t));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dh),
                                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dh)), h));
            }
        };
        uint8_t* dl = dst_lo + pos;
        uint8_t* dh = dst_hi + pos;
        emit_32(dl, dh, d0); dl += dst_row_step; dh += dst_row_step;
        emit_32(dl, dh, d1); dl += dst_row_step; dh += dst_row_step;
        emit_32(dl, dh, d2); dl += dst_row_step; dh += dst_row_step;
        emit_32(dl, dh, d3); dl += dst_row_step; dh += dst_row_step;
        emit_32(dl, dh, d4); dl += dst_row_step; dh += dst_row_step;
        emit_32(dl, dh, d5); dl += dst_row_step; dh += dst_row_step;
        emit_32(dl, dh, d6); dl += dst_row_step; dh += dst_row_step;
        emit_32(dl, dh, d7);
    }
}

template <bool ZHi>
CHEETAH_NOINLINE void gf256_r8_inv_xor_acc_t(uint8_t* __restrict acc_base,
                                             const uint8_t* __restrict src_base,
                                             size_t row_step,
                                             const uint8_t* __restrict tw7,
                                             size_t bytes) noexcept {
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        CHEETAH_ASM_KEEP("+r"(tw), "+r"(pos));

        const uint8_t* sp = src_base + pos;
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));

        {
            const __m256i vl0 = gf256_mulmat_256(tw[3]);
            const __m256i vl1 = gf256_mulmat_256(tw[4]);
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
        }
        {
            const __m256i vl2 = gf256_mulmat_256(tw[5]);
            const __m256i vl3 = gf256_mulmat_256(tw[6]);
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
            d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
        }

        {
            const __m256i vm0 = gf256_mulmat_256(tw[1]);
            const __m256i vm1 = gf256_mulmat_256(tw[2]);
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
            d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
        }

        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);
        if constexpr (!ZHi) {
            const __m256i vhi = gf256_mulmat_256(tw[0]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
            d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
        }

        uint8_t* ap = acc_base + pos;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d0));
        ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d1));
        ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d2));
        ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d3));
        ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d4));
        ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d5));
        ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d6));
        ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d7));
    }
}

template <bool ZHi>
CHEETAH_NOINLINE void gf256_r8_fwd_oop_t(uint8_t* __restrict dst_base,
                                         const uint8_t* __restrict src_base,
                                         size_t row_step,
                                         const uint8_t* __restrict tw7,
                                         size_t bytes) noexcept {
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        CHEETAH_ASM_KEEP("+r"(tw), "+r"(pos));

        const uint8_t* sp = src_base + pos;
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));

        if constexpr (!ZHi) {
            const __m256i vhi = gf256_mulmat_256(tw[0]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
            d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
        }
        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);

        {
            const __m256i vm0 = gf256_mulmat_256(tw[1]);
            const __m256i vm1 = gf256_mulmat_256(tw[2]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
            d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
        }

        uint8_t* dp = dst_base + pos;
        {
            const __m256i vl0 = gf256_mulmat_256(tw[3]);
            const __m256i vl1 = gf256_mulmat_256(tw[4]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d0); dp += row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d1); dp += row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d2); dp += row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d3); dp += row_step;
        }
        {
            const __m256i vl2 = gf256_mulmat_256(tw[5]);
            const __m256i vl3 = gf256_mulmat_256(tw[6]);
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
            d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d4); dp += row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d5); dp += row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d6); dp += row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d7);
        }
    }
}

template <bool ZHi, bool AllOut, bool DoNt>
CHEETAH_NOINLINE void gf256_r8_fwd_to_ptrs_t(uint8_t* const* __restrict dst_ptrs,
                                             size_t dst_off,
                                             const uint8_t* __restrict src_base,
                                             size_t src_row_step,
                                             const uint8_t* __restrict tw7,
                                             uint8_t dst_mask,
                                             size_t bytes) noexcept {
    if constexpr (DoNt) {
        // L1-staged sequential 64B NT-burst egress: compute 8 x kStageB in L1d,
        // then flush ONE destination shard at a time as contiguous 64B NT bursts
        // (eliminates 8-way interleaved 32B half-line WC buffer evictions!).
        constexpr size_t kStageB = 256u;
        alignas(64) uint8_t stage[8u * kStageB];
        uint8_t* stg = stage;
        CHEETAH_ASM_KEEP("+r"(stg));
        for (size_t base = 0; base + 32 <= bytes; ) {
            const size_t rem = (bytes - base) & ~size_t(31u);
            const size_t cur = (rem < kStageB) ? rem : kStageB;
            const uint8_t* sbase = src_base + base;
            for (size_t i = 0; i < cur; i += 32) {
                const uint8_t* tw = tw7;
                CHEETAH_ASM_KEEP("+r"(tw), "+r"(i));

                const uint8_t* sp = sbase + i;
                __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
                __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
                __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
                __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
                __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
                __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
                __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
                __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));

                if constexpr (!ZHi) {
                    const __m256i vhi = gf256_mulmat_256(tw[0]);
                    d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
                    d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
                    d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
                    d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
                }
                d4 = _mm256_xor_si256(d4, d0);
                d5 = _mm256_xor_si256(d5, d1);
                d6 = _mm256_xor_si256(d6, d2);
                d7 = _mm256_xor_si256(d7, d3);

                {
                    const __m256i vm0 = gf256_mulmat_256(tw[1]);
                    const __m256i vm1 = gf256_mulmat_256(tw[2]);
                    d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
                    d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
                    d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
                    d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
                    d2 = _mm256_xor_si256(d2, d0);
                    d3 = _mm256_xor_si256(d3, d1);
                    d6 = _mm256_xor_si256(d6, d4);
                    d7 = _mm256_xor_si256(d7, d5);
                }

                if constexpr (AllOut) {
                    {
                        const __m256i vl0 = gf256_mulmat_256(tw[3]);
                        const __m256i vl1 = gf256_mulmat_256(tw[4]);
                        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
                        d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
                        d1 = _mm256_xor_si256(d1, d0);
                        d3 = _mm256_xor_si256(d3, d2);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 0u * kStageB + i), d0);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 1u * kStageB + i), d1);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 2u * kStageB + i), d2);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 3u * kStageB + i), d3);
                    }
                    {
                        const __m256i vl2 = gf256_mulmat_256(tw[5]);
                        const __m256i vl3 = gf256_mulmat_256(tw[6]);
                        d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
                        d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
                        d5 = _mm256_xor_si256(d5, d4);
                        d7 = _mm256_xor_si256(d7, d6);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 4u * kStageB + i), d4);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 5u * kStageB + i), d5);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 6u * kStageB + i), d6);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 7u * kStageB + i), d7);
                    }
                } else {
                    if (dst_mask & 0x0Fu) {
                        const __m256i vl0 = gf256_mulmat_256(tw[3]);
                        const __m256i vl1 = gf256_mulmat_256(tw[4]);
                        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
                        d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
                        d1 = _mm256_xor_si256(d1, d0);
                        d3 = _mm256_xor_si256(d3, d2);
                        if (dst_mask & 0x01u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 0u * kStageB + i), d0);
                        if (dst_mask & 0x02u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 1u * kStageB + i), d1);
                        if (dst_mask & 0x04u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 2u * kStageB + i), d2);
                        if (dst_mask & 0x08u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 3u * kStageB + i), d3);
                    }
                    if (dst_mask & 0xF0u) {
                        const __m256i vl2 = gf256_mulmat_256(tw[5]);
                        const __m256i vl3 = gf256_mulmat_256(tw[6]);
                        d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
                        d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
                        d5 = _mm256_xor_si256(d5, d4);
                        d7 = _mm256_xor_si256(d7, d6);
                        if (dst_mask & 0x10u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 4u * kStageB + i), d4);
                        if (dst_mask & 0x20u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 5u * kStageB + i), d5);
                        if (dst_mask & 0x40u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 6u * kStageB + i), d6);
                        if (dst_mask & 0x80u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 7u * kStageB + i), d7);
                    }
                }
            }
            const size_t dbase = dst_off + base;
            if constexpr (AllOut) {
                for (uint32_t k = 0; k < 8u; ++k) {
                    flush_nt_64b_burst(dst_ptrs[k] + dbase, stg + static_cast<size_t>(k) * kStageB, cur);
                }
            } else {
                for (uint32_t k = 0; k < 8u; ++k) {
                    if ((dst_mask >> k) & 1u) {
                        flush_nt_64b_burst(dst_ptrs[k] + dbase, stg + static_cast<size_t>(k) * kStageB, cur);
                    }
                }
            }
            base += cur;
        }
        return;
    }
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        CHEETAH_ASM_KEEP("+r"(tw), "+r"(pos));

        const uint8_t* sp = src_base + pos;
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));

        if constexpr (!ZHi) {
            const __m256i vhi = gf256_mulmat_256(tw[0]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
            d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
        }
        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);

        {
            const __m256i vm0 = gf256_mulmat_256(tw[1]);
            const __m256i vm1 = gf256_mulmat_256(tw[2]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
            d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
        }

        const size_t dpos = dst_off + pos;
        if constexpr (AllOut) {
            {
                const __m256i vl0 = gf256_mulmat_256(tw[3]);
                const __m256i vl1 = gf256_mulmat_256(tw[4]);
                d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
                d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
                d1 = _mm256_xor_si256(d1, d0);
                d3 = _mm256_xor_si256(d3, d2);
                store_vec256<false>(dst_ptrs[0] + dpos, d0);
                store_vec256<false>(dst_ptrs[1] + dpos, d1);
                store_vec256<false>(dst_ptrs[2] + dpos, d2);
                store_vec256<false>(dst_ptrs[3] + dpos, d3);
            }
            {
                const __m256i vl2 = gf256_mulmat_256(tw[5]);
                const __m256i vl3 = gf256_mulmat_256(tw[6]);
                d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
                d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
                d5 = _mm256_xor_si256(d5, d4);
                d7 = _mm256_xor_si256(d7, d6);
                store_vec256<false>(dst_ptrs[4] + dpos, d4);
                store_vec256<false>(dst_ptrs[5] + dpos, d5);
                store_vec256<false>(dst_ptrs[6] + dpos, d6);
                store_vec256<false>(dst_ptrs[7] + dpos, d7);
            }
        } else {
            if (dst_mask & 0x0Fu) {
                const __m256i vl0 = gf256_mulmat_256(tw[3]);
                const __m256i vl1 = gf256_mulmat_256(tw[4]);
                d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
                d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
                d1 = _mm256_xor_si256(d1, d0);
                d3 = _mm256_xor_si256(d3, d2);
                if (dst_mask & 0x01u) store_vec256<false>(dst_ptrs[0] + dpos, d0);
                if (dst_mask & 0x02u) store_vec256<false>(dst_ptrs[1] + dpos, d1);
                if (dst_mask & 0x04u) store_vec256<false>(dst_ptrs[2] + dpos, d2);
                if (dst_mask & 0x08u) store_vec256<false>(dst_ptrs[3] + dpos, d3);
            }
            if (dst_mask & 0xF0u) {
                const __m256i vl2 = gf256_mulmat_256(tw[5]);
                const __m256i vl3 = gf256_mulmat_256(tw[6]);
                d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
                d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
                d5 = _mm256_xor_si256(d5, d4);
                d7 = _mm256_xor_si256(d7, d6);
                if (dst_mask & 0x10u) store_vec256<false>(dst_ptrs[4] + dpos, d4);
                if (dst_mask & 0x20u) store_vec256<false>(dst_ptrs[5] + dpos, d5);
                if (dst_mask & 0x40u) store_vec256<false>(dst_ptrs[6] + dpos, d6);
                if (dst_mask & 0x80u) store_vec256<false>(dst_ptrs[7] + dpos, d7);
            }
        }
    }
}

}  // namespace

CHEETAH_NOINLINE void copy_mem_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept {
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), v1);
    }
    for (; pos + 32 <= bytes; pos += 32) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos)));
    }
}

CHEETAH_NOINLINE void store_mem_nt_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept {
    if ((reinterpret_cast<uintptr_t>(dst) & 31u) != 0) {
        copy_mem_avx2(dst, src, bytes);
        return;
    }
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32), v1);
    }
    for (; pos + 32 <= bytes; pos += 32) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos)));
    }
}

CHEETAH_NOINLINE void xor_mem_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept {
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos + 32));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_xor_si256(a0, b0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_xor_si256(a1, b1));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_xor_si256(a0, b0));
    }
}

void sfence_x86() noexcept { _mm_sfence(); }

CHEETAH_NOINLINE void gf256_scale_mem_gfni(uint8_t* dst, const uint8_t* src, uint8_t c, size_t bytes) noexcept {
    if (c == 0) { std::memset(dst, 0, bytes); return; }
    if (c == 1) { if (dst != src) copy_mem_avx2(dst, src, bytes); return; }
    const __m256i vc = gf256_mulmat_256(c);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), gf256_mul_m256(v0, vc));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), gf256_mul_m256(v1, vc));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), gf256_mul_m256(v0, vc));
    }
}

CHEETAH_NOINLINE void gf256_scale_store_nt_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, size_t bytes) noexcept {
    if ((reinterpret_cast<uintptr_t>(dst) & 31u) != 0) { gf256_scale_mem_gfni(dst, src, c, bytes); return; }
    if (c == 0) {
        const __m256i z = _mm256_setzero_si256();
        for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), z);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32), z);
        }
        return;
    }
    if (c == 1) { store_mem_nt_avx2(dst, src, bytes); return; }
    const __m256i vc = gf256_mulmat_256(c);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), gf256_mul_m256(v0, vc));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32), gf256_mul_m256(v1, vc));
    }
}

CHEETAH_NOINLINE void gf256_scale_xor_mem_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, size_t bytes) noexcept {
    if (c == 0) return;
    if (c == 1) { xor_mem_avx2(dst, src, bytes); return; }
    const __m256i vc = gf256_mulmat_256(c);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos + 32));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_xor_si256(a0, gf256_mul_m256(b0, vc)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_xor_si256(a1, gf256_mul_m256(b1, vc)));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_xor_si256(a0, gf256_mul_m256(b0, vc)));
    }
}

CHEETAH_NOINLINE void gf256_xor_scale_inplace_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, size_t bytes) noexcept {
    if (c == 0) { std::memset(dst, 0, bytes); return; }
    if (c == 1) { xor_mem_avx2(dst, src, bytes); return; }
    const __m256i vc = gf256_mulmat_256(c);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos + 32));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), gf256_mul_m256(_mm256_xor_si256(a0, b0), vc));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), gf256_mul_m256(_mm256_xor_si256(a1, b1), vc));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), gf256_mul_m256(_mm256_xor_si256(a0, b0), vc));
    }
}

CHEETAH_NOINLINE void gf256_gl8_load_scale_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint64_t mat, uint8_t c, size_t bytes) noexcept {
    if (c == 0) { std::memset(dst, 0, bytes); return; }
    const __m256i vmat = _mm256_set1_epi64x(static_cast<long long>(mat));
    if (c == 1) {
        for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_gf2p8affine_epi64_epi8(v0, vmat, 0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_gf2p8affine_epi64_epi8(v1, vmat, 0));
        }
        return;
    }
    const __m256i vc = gf256_mulmat_256(c);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        const __m256i t0 = _mm256_gf2p8affine_epi64_epi8(v0, vmat, 0);
        const __m256i t1 = _mm256_gf2p8affine_epi64_epi8(v1, vmat, 0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), gf256_mul_m256(t0, vc));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), gf256_mul_m256(t1, vc));
    }
}

CHEETAH_NOINLINE void gf256_scale_gl8_store_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, uint64_t mat_inv, size_t bytes, bool nt_store) noexcept {
    const bool do_nt = nt_store && ((reinterpret_cast<uintptr_t>(dst) & 31u) == 0);
    if (c == 0) {
        if (do_nt) {
            const __m256i z = _mm256_setzero_si256();
            for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), z);
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32), z);
            }
        } else {
            std::memset(dst, 0, bytes);
        }
        return;
    }
    const __m256i vmat = _mm256_set1_epi64x(static_cast<long long>(mat_inv));
    if (c == 1) {
        if (do_nt) {
            for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_gf2p8affine_epi64_epi8(v0, vmat, 0));
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_gf2p8affine_epi64_epi8(v1, vmat, 0));
            }
        } else {
            for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_gf2p8affine_epi64_epi8(v0, vmat, 0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_gf2p8affine_epi64_epi8(v1, vmat, 0));
            }
        }
        return;
    }
    const __m256i vc = gf256_mulmat_256(c);
    if (do_nt) {
        for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
            const __m256i v0 = gf256_mul_m256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos)), vc);
            const __m256i v1 = gf256_mul_m256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32)), vc);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_gf2p8affine_epi64_epi8(v0, vmat, 0));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_gf2p8affine_epi64_epi8(v1, vmat, 0));
        }
    } else {
        for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
            const __m256i v0 = gf256_mul_m256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos)), vc);
            const __m256i v1 = gf256_mul_m256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32)), vc);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_gf2p8affine_epi64_epi8(v0, vmat, 0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_gf2p8affine_epi64_epi8(v1, vmat, 0));
        }
    }
}

CHEETAH_NOINLINE void raid5_xor_batch_avx2(uint8_t* __restrict dst, const uint8_t* const* srcs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept {
    if (count == 0 || len == 0) return;
    const bool do_nt = nt_store && ((reinterpret_cast<uintptr_t>(dst + off) & 31u) == 0);
    for (size_t pos = 0; pos + 64 <= len; pos += 64) {
        const size_t idx = off + pos;
        __m256i a0 = first_batch ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + idx))
                                 : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + idx));
        __m256i a1 = first_batch ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + idx + 32))
                                 : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + idx + 32));
        for (uint32_t j = first_batch ? 1u : 0u; j < count; ++j) {
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + idx)));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + idx + 32)));
        }
        if (do_nt) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + idx), a0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + idx + 32), a1);
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + idx), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + idx + 32), a1);
        }
    }
}

void bary_accum_1_gf8_gfni(uint8_t* __restrict dst0, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept {
    if (len == 0) return;
    const bool do_nt = nt_store && ((reinterpret_cast<uintptr_t>(dst0 + off) & 31u) == 0);
    if (count == 0) { if (first_batch) zero_fill_gf8(dst0 + off, len, do_nt); return; }
    uint8_t* dsts[1] = {dst0};
    if (first_batch) {
        if (do_nt) bary_accum_gf8_t<1u, true, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_gf8_t<1u, true, false>(dsts, srcs, coeffs, count, off, len);
    } else {
        if (do_nt) bary_accum_gf8_t<1u, false, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_gf8_t<1u, false, false>(dsts, srcs, coeffs, count, off, len);
    }
}

void bary_accum_2_gf8_gfni(uint8_t* __restrict dst0, uint8_t* __restrict dst1, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept {
    if (len == 0) return;
    const bool do_nt = nt_store && (((reinterpret_cast<uintptr_t>(dst0 + off) | reinterpret_cast<uintptr_t>(dst1 + off)) & 31u) == 0);
    if (count == 0) {
        if (first_batch) { zero_fill_gf8(dst0 + off, len, do_nt); zero_fill_gf8(dst1 + off, len, do_nt); }
        return;
    }
    uint8_t* dsts[2] = {dst0, dst1};
    if (first_batch) {
        if (do_nt) bary_accum_gf8_t<2u, true, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_gf8_t<2u, true, false>(dsts, srcs, coeffs, count, off, len);
    } else {
        if (do_nt) bary_accum_gf8_t<2u, false, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_gf8_t<2u, false, false>(dsts, srcs, coeffs, count, off, len);
    }
}

void bary_accum_3_gf8_gfni(uint8_t* __restrict dst0, uint8_t* __restrict dst1, uint8_t* __restrict dst2, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept {
    if (len == 0) return;
    const bool do_nt = nt_store && (((reinterpret_cast<uintptr_t>(dst0 + off) | reinterpret_cast<uintptr_t>(dst1 + off) | reinterpret_cast<uintptr_t>(dst2 + off)) & 31u) == 0);
    if (count == 0) {
        if (first_batch) {
            zero_fill_gf8(dst0 + off, len, do_nt); zero_fill_gf8(dst1 + off, len, do_nt);
            zero_fill_gf8(dst2 + off, len, do_nt);
        }
        return;
    }
    uint8_t* dsts[3] = {dst0, dst1, dst2};
    if (first_batch) {
        if (do_nt) bary_accum_gf8_t<3u, true, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_gf8_t<3u, true, false>(dsts, srcs, coeffs, count, off, len);
    } else {
        if (do_nt) bary_accum_gf8_t<3u, false, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_gf8_t<3u, false, false>(dsts, srcs, coeffs, count, off, len);
    }
}

void bary_accum_4_gf8_gfni(uint8_t* __restrict dst0, uint8_t* __restrict dst1, uint8_t* __restrict dst2, uint8_t* __restrict dst3, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept {
    if (len == 0) return;
    const bool do_nt = nt_store && (((reinterpret_cast<uintptr_t>(dst0 + off) | reinterpret_cast<uintptr_t>(dst1 + off) | reinterpret_cast<uintptr_t>(dst2 + off) | reinterpret_cast<uintptr_t>(dst3 + off)) & 31u) == 0);
    if (count == 0) {
        if (first_batch) {
            zero_fill_gf8(dst0 + off, len, do_nt); zero_fill_gf8(dst1 + off, len, do_nt);
            zero_fill_gf8(dst2 + off, len, do_nt); zero_fill_gf8(dst3 + off, len, do_nt);
        }
        return;
    }
    uint8_t* dsts[4] = {dst0, dst1, dst2, dst3};
    if (first_batch) {
        if (do_nt) bary_accum_gf8_t<4u, true, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_gf8_t<4u, true, false>(dsts, srcs, coeffs, count, off, len);
    } else {
        if (do_nt) bary_accum_gf8_t<4u, false, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_gf8_t<4u, false, false>(dsts, srcs, coeffs, count, off, len);
    }
}

void bary_accum_8_gf8_gfni(uint8_t* const* __restrict dsts,
                           const uint8_t* const* __restrict srcs,
                           const uint8_t* __restrict coeffs,
                           uint32_t count,
                           size_t off,
                           size_t len,
                           bool first_batch,
                           bool nt_store) noexcept {
    if (len == 0) return;
    uintptr_t mask = 0u;
    for (uint32_t m = 0u; m < 8u; ++m) mask |= reinterpret_cast<uintptr_t>(dsts[m] + off);
    const bool do_nt = nt_store && ((mask & 31u) == 0u);
    if (count == 0) {
        if (first_batch) {
            for (uint32_t m = 0u; m < 8u; ++m) zero_fill_gf8(dsts[m] + off, len, do_nt);
        }
        return;
    }
    if (first_batch) {
        if (do_nt) bary_accum_8_gf8_t<true, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_8_gf8_t<true, false>(dsts, srcs, coeffs, count, off, len);
    } else {
        if (do_nt) bary_accum_8_gf8_t<false, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_8_gf8_t<false, false>(dsts, srcs, coeffs, count, off, len);
    }
}

void gf256_r2_fwd_gfni(uint8_t* px, uint8_t* py, uint8_t tw, size_t bytes, size_t pf_bytes, uint8_t unroll) noexcept {
    if (tw == 0) { xor_mem_avx2(py, px, bytes); return; }
    if (tw == 1) { gf256_r2_fwd_unit_avx2(px, py, bytes); return; }
    if (pf_bytes > 0) {
        if (unroll >= 4) gf256_r2_fwd_gen_t<4, true>(px, py, tw, bytes, pf_bytes);
        else if (unroll >= 2) gf256_r2_fwd_gen_t<2, true>(px, py, tw, bytes, pf_bytes);
        else gf256_r2_fwd_gen_t<1, true>(px, py, tw, bytes, pf_bytes);
    } else {
        if (unroll >= 4) gf256_r2_fwd_gen_t<4, false>(px, py, tw, bytes, 0);
        else if (unroll >= 2) gf256_r2_fwd_gen_t<2, false>(px, py, tw, bytes, 0);
        else gf256_r2_fwd_gen_t<1, false>(px, py, tw, bytes, 0);
    }
}

void gf256_r2_inv_gfni(uint8_t* px, uint8_t* py, uint8_t tw, size_t bytes, size_t pf_bytes, uint8_t unroll) noexcept {
    if (tw == 0) { xor_mem_avx2(py, px, bytes); return; }
    if (tw == 1) { gf256_r2_inv_unit_avx2(px, py, bytes); return; }
    if (pf_bytes > 0) {
        if (unroll >= 4) gf256_r2_inv_gen_t<4, true>(px, py, tw, bytes, pf_bytes);
        else if (unroll >= 2) gf256_r2_inv_gen_t<2, true>(px, py, tw, bytes, pf_bytes);
        else gf256_r2_inv_gen_t<1, true>(px, py, tw, bytes, pf_bytes);
    } else {
        if (unroll >= 4) gf256_r2_inv_gen_t<4, false>(px, py, tw, bytes, 0);
        else if (unroll >= 2) gf256_r2_inv_gen_t<2, false>(px, py, tw, bytes, 0);
        else gf256_r2_inv_gen_t<1, false>(px, py, tw, bytes, 0);
    }
}

void gf256_r2_fwd_lo_only_gfni(uint8_t* px, const uint8_t* py, uint8_t tw, size_t bytes) noexcept {
    gf256_scale_xor_mem_gfni(px, py, tw, bytes);
}

CHEETAH_NOINLINE void gf256_r2_inv_lo_only_gfni(uint8_t* __restrict px,
                                                const uint8_t* __restrict py,
                                                uint8_t tw,
                                                size_t bytes) noexcept {
    if (tw == 0u || bytes == 0u) return;
    if (tw == 1u) {
        copy_mem_avx2(px, py, bytes);
        return;
    }
    const __m256i vw = gf256_mulmat_256(tw);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
        const __m256i d0 = _mm256_xor_si256(x0, y0);
        const __m256i d1 = _mm256_xor_si256(x1, y1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos),
                            _mm256_xor_si256(x0, gf256_mul_m256(d0, vw)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32),
                            _mm256_xor_si256(x1, gf256_mul_m256(d1, vw)));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i d0 = _mm256_xor_si256(x0, y0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos),
                            _mm256_xor_si256(x0, gf256_mul_m256(d0, vw)));
    }
}

CHEETAH_NOINLINE void gf256_r2_fwd_lo_only_oop_gfni(uint8_t* __restrict dst, const uint8_t* __restrict px, const uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept {
    if (tw == 0) { copy_mem_avx2(dst, px, bytes); return; }
    if (tw == 1) {
        size_t pos = 0;
        for (; pos + 64 <= bytes; pos += 64) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_xor_si256(x0, y0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_xor_si256(x1, y1));
        }
        for (; pos + 32 <= bytes; pos += 32) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_xor_si256(x0, y0));
        }
        return;
    }
    const __m256i vw = gf256_mulmat_256(tw);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_xor_si256(x0, gf256_mul_m256(y0, vw)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_xor_si256(x1, gf256_mul_m256(y1, vw)));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_xor_si256(x0, gf256_mul_m256(y0, vw)));
    }
}

CHEETAH_NOINLINE void gf256_r2_fwd_oop_gfni(uint8_t* __restrict dx, uint8_t* __restrict dy, const uint8_t* __restrict px, const uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept {
    if (tw == 0) {
        size_t pos = 0;
        for (; pos + 64 <= bytes; pos += 64) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + pos), x0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + pos + 32), x1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + pos), _mm256_xor_si256(x0, y0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + pos + 32), _mm256_xor_si256(x1, y1));
        }
        for (; pos + 32 <= bytes; pos += 32) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + pos), x0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + pos), _mm256_xor_si256(x0, y0));
        }
        return;
    }
    if (tw == 1) {
        size_t pos = 0;
        for (; pos + 64 <= bytes; pos += 64) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + pos), _mm256_xor_si256(x0, y0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + pos + 32), _mm256_xor_si256(x1, y1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + pos), x0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + pos + 32), x1);
        }
        for (; pos + 32 <= bytes; pos += 32) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + pos), _mm256_xor_si256(x0, y0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + pos), x0);
        }
        return;
    }
    const __m256i vw = gf256_mulmat_256(tw);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
        const __m256i nx0 = _mm256_xor_si256(x0, gf256_mul_m256(y0, vw));
        const __m256i nx1 = _mm256_xor_si256(x1, gf256_mul_m256(y1, vw));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + pos), nx0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + pos + 32), nx1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + pos), _mm256_xor_si256(y0, nx0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + pos + 32), _mm256_xor_si256(y1, nx1));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i nx0 = _mm256_xor_si256(x0, gf256_mul_m256(y0, vw));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + pos), nx0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + pos), _mm256_xor_si256(y0, nx0));
    }
}

CHEETAH_NOINLINE void gf256_r2_inv_zero_hi_gfni(uint8_t* __restrict px, uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept {
    if (tw == 0) { copy_mem_avx2(py, px, bytes); return; }
    if (tw == 1) { copy_mem_avx2(py, px, bytes); std::memset(px, 0, bytes); return; }
    const __m256i vscale = gf256_mulmat_256(static_cast<uint8_t>(1u ^ tw));
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), x0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 32), x1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos), gf256_mul_m256(x0, vscale));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32), gf256_mul_m256(x1, vscale));
    }
}

void gf256_r4_cantor_fwd_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, uint8_t tw02, uint8_t tw01, uint8_t tw23, size_t bytes) noexcept {
    if (tw02 == 0) gf256_r4_cantor_fwd_t<true>(p0, p1, p2, p3, 0, tw01, tw23, bytes);
    else gf256_r4_cantor_fwd_t<false>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
}

void gf256_r4_cantor_inv_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, uint8_t tw02, uint8_t tw01, uint8_t tw23, size_t bytes) noexcept {
    if (tw02 == 0) gf256_r4_cantor_inv_t<true>(p0, p1, p2, p3, 0, tw01, tw23, bytes);
    else gf256_r4_cantor_inv_t<false>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
}

void gf256_r4_decoupled_f4_fwd_prepared(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, const GF256DecoupledF4Prepared& prep, size_t bytes) noexcept {
    if (prep.mu0 == 0) gf256_r4_f4_zero_fwd_gfni(p0, p1, p2, p3, prep.omega, bytes);
    else gf256_r4_f4_gen_fwd_gfni(p0, p1, p2, p3, prep, bytes);
}

void gf256_r4_decoupled_f4_inv_prepared(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, const GF256DecoupledF4Prepared& prep, size_t bytes) noexcept {
    if (prep.mu0 == 0) gf256_r4_f4_zero_inv_gfni(p0, p1, p2, p3, prep.omega, bytes);
    else gf256_r4_f4_gen_inv_gfni(p0, p1, p2, p3, prep, bytes);
}

void gf256_r8_fwd_gfni(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
    if (tw7[0] == 0) gf256_r8_fwd_t<true>(base, row_step, tw7, bytes);
    else gf256_r8_fwd_t<false>(base, row_step, tw7, bytes);
}

void gf256_r8_inv_gfni(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
    if (tw7[0] == 0) gf256_r8_inv_t<true>(base, row_step, tw7, bytes);
    else gf256_r8_inv_t<false>(base, row_step, tw7, bytes);
}

CHEETAH_NOINLINE void gf256_r2_inv_from_ptrs_gfni(uint8_t* __restrict dst_x,
                                                  uint8_t* __restrict dst_y,
                                                  const uint8_t* __restrict src_x,
                                                  const uint8_t* __restrict src_y,
                                                  size_t src_off,
                                                  uint8_t tw,
                                                  size_t bytes) noexcept {
    if (bytes == 0u) return;
    if (!src_x && !src_y) {
        std::memset(dst_x, 0, bytes);
        std::memset(dst_y, 0, bytes);
        return;
    }
    if (!src_y) {
        gf256_r2_inv_one_valid_gfni(dst_x, dst_y, src_x + src_off, static_cast<uint8_t>(1u ^ tw), bytes);
        return;
    }
    if (!src_x) {
        gf256_r2_inv_one_valid_gfni(dst_x, dst_y, src_y + src_off, tw, bytes);
        return;
    }
    const uint8_t* px = src_x + src_off;
    const uint8_t* py = src_y + src_off;
    if (tw == 0u) {
        size_t pos = 0;
        for (; pos + 64 <= bytes; pos += 64) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos), x0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos + 32), x1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos), _mm256_xor_si256(x0, y0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos + 32), _mm256_xor_si256(x1, y1));
        }
        for (; pos + 32 <= bytes; pos += 32) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos), x0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos), _mm256_xor_si256(x0, y0));
        }
        return;
    }
    if (tw == 1u) {
        size_t pos = 0;
        for (; pos + 64 <= bytes; pos += 64) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos), y0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos + 32), y1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos), _mm256_xor_si256(x0, y0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos + 32), _mm256_xor_si256(x1, y1));
        }
        for (; pos + 32 <= bytes; pos += 32) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos), y0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos), _mm256_xor_si256(x0, y0));
        }
        return;
    }
    const __m256i vw = gf256_mulmat_256(tw);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
        const __m256i ny0 = _mm256_xor_si256(y0, x0);
        const __m256i ny1 = _mm256_xor_si256(y1, x1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos), ny0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos + 32), ny1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos),
                            _mm256_xor_si256(x0, gf256_mul_m256(ny0, vw)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos + 32),
                            _mm256_xor_si256(x1, gf256_mul_m256(ny1, vw)));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i ny0 = _mm256_xor_si256(y0, x0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos), ny0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos),
                            _mm256_xor_si256(x0, gf256_mul_m256(ny0, vw)));
    }
}

CHEETAH_NOINLINE void gf256_r2_inv_xor_acc_gfni(uint8_t* __restrict acc_x,
                                                uint8_t* __restrict acc_y,
                                                const uint8_t* __restrict src_x,
                                                const uint8_t* __restrict src_y,
                                                uint8_t tw,
                                                size_t bytes) noexcept {
    if (bytes == 0u) return;
    if (tw == 0u) {
        size_t pos = 0;
        for (; pos + 64 <= bytes; pos += 64) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos + 32));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos + 32));
            const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos));
            const __m256i ax1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos + 32));
            const __m256i ay0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos));
            const __m256i ay1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos), _mm256_xor_si256(ax0, x0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos + 32), _mm256_xor_si256(ax1, x1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos),
                                _mm256_xor_si256(ay0, _mm256_xor_si256(x0, y0)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos + 32),
                                _mm256_xor_si256(ay1, _mm256_xor_si256(x1, y1)));
        }
        for (; pos + 32 <= bytes; pos += 32) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
            const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos));
            const __m256i ay0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos), _mm256_xor_si256(ax0, x0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos),
                                _mm256_xor_si256(ay0, _mm256_xor_si256(x0, y0)));
        }
        return;
    }
    if (tw == 1u) {
        size_t pos = 0;
        for (; pos + 64 <= bytes; pos += 64) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos + 32));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos + 32));
            const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos));
            const __m256i ax1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos + 32));
            const __m256i ay0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos));
            const __m256i ay1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos), _mm256_xor_si256(ax0, y0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos + 32), _mm256_xor_si256(ax1, y1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos),
                                _mm256_xor_si256(ay0, _mm256_xor_si256(x0, y0)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos + 32),
                                _mm256_xor_si256(ay1, _mm256_xor_si256(x1, y1)));
        }
        for (; pos + 32 <= bytes; pos += 32) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
            const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos));
            const __m256i ay0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos), _mm256_xor_si256(ax0, y0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos),
                                _mm256_xor_si256(ay0, _mm256_xor_si256(x0, y0)));
        }
        return;
    }
    const __m256i vw = gf256_mulmat_256(tw);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos + 32));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos + 32));
        const __m256i ny0 = _mm256_xor_si256(y0, x0);
        const __m256i ny1 = _mm256_xor_si256(y1, x1);
        const __m256i nx0 = _mm256_xor_si256(x0, gf256_mul_m256(ny0, vw));
        const __m256i nx1 = _mm256_xor_si256(x1, gf256_mul_m256(ny1, vw));
        const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos));
        const __m256i ax1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos + 32));
        const __m256i ay0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos));
        const __m256i ay1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos), _mm256_xor_si256(ax0, nx0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos + 32), _mm256_xor_si256(ax1, nx1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos), _mm256_xor_si256(ay0, ny0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos + 32), _mm256_xor_si256(ay1, ny1));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
        const __m256i ny0 = _mm256_xor_si256(y0, x0);
        const __m256i nx0 = _mm256_xor_si256(x0, gf256_mul_m256(ny0, vw));
        const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos));
        const __m256i ay0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos), _mm256_xor_si256(ax0, nx0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos), _mm256_xor_si256(ay0, ny0));
    }
}

CHEETAH_NOINLINE void gf256_r2_inv_zero_hi_xor_acc_gfni(uint8_t* __restrict acc_x,
                                                        uint8_t* __restrict acc_y,
                                                        const uint8_t* __restrict src_x,
                                                        uint8_t tw,
                                                        size_t bytes) noexcept {
    if (bytes == 0u) return;
    if (tw == 1u) {
        xor_mem_avx2(acc_y, src_x, bytes);
        return;
    }
    if (tw == 0u) {
        size_t pos = 0;
        for (; pos + 64 <= bytes; pos += 64) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos + 32));
            const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos));
            const __m256i ax1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos + 32));
            const __m256i ay0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos));
            const __m256i ay1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos), _mm256_xor_si256(ax0, x0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos + 32), _mm256_xor_si256(ax1, x1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos), _mm256_xor_si256(ay0, x0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos + 32), _mm256_xor_si256(ay1, x1));
        }
        for (; pos + 32 <= bytes; pos += 32) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos));
            const __m256i ay0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos), _mm256_xor_si256(ax0, x0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos), _mm256_xor_si256(ay0, x0));
        }
        return;
    }
    const __m256i vscale = gf256_mulmat_256(static_cast<uint8_t>(1u ^ tw));
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos + 32));
        const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos));
        const __m256i ax1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos + 32));
        const __m256i ay0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos));
        const __m256i ay1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos), _mm256_xor_si256(ay0, x0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos + 32), _mm256_xor_si256(ay1, x1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos),
                            _mm256_xor_si256(ax0, gf256_mul_m256(x0, vscale)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos + 32),
                            _mm256_xor_si256(ax1, gf256_mul_m256(x1, vscale)));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
        const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos));
        const __m256i ay0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos), _mm256_xor_si256(ay0, x0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos),
                            _mm256_xor_si256(ax0, gf256_mul_m256(x0, vscale)));
    }
}

void gf256_r2_inv_from_ptrs_xor_acc_gfni(uint8_t* __restrict acc_x,
                                         uint8_t* __restrict acc_y,
                                         const uint8_t* __restrict src_x,
                                         const uint8_t* __restrict src_y,
                                         size_t src_off,
                                         uint8_t tw,
                                         size_t bytes) noexcept {
    if (bytes == 0u || (!src_x && !src_y)) return;
    if (!src_y) {
        gf256_r2_inv_zero_hi_xor_acc_gfni(acc_x, acc_y, src_x + src_off, tw, bytes);
        return;
    }
    if (!src_x) {
        // src_x == 0 => ny = y, nx = tw * y = (1 ^ (1 ^ tw)) * y.
        gf256_r2_inv_zero_hi_xor_acc_gfni(acc_x, acc_y, src_y + src_off, static_cast<uint8_t>(1u ^ tw), bytes);
        return;
    }
    gf256_r2_inv_xor_acc_gfni(acc_x, acc_y, src_x + src_off, src_y + src_off, tw, bytes);
}

void gf256_r2_fwd_to_ptrs_gfni(uint8_t* __restrict dst_x,
                               uint8_t* __restrict dst_y,
                               size_t dst_off,
                               const uint8_t* __restrict src_x,
                               const uint8_t* __restrict src_y,
                               uint8_t tw,
                               size_t bytes,
                               bool nt_store) noexcept {
    if (bytes == 0u || (!dst_x && !dst_y)) return;
    if (dst_x && !dst_y) {
        uint8_t* dx = dst_x + dst_off;
        const bool do_nt = nt_store && ((reinterpret_cast<uintptr_t>(dx) & 31u) == 0u);
        if (do_nt) gf256_r2_fwd_one_out_t<true>(dx, src_x, src_y, tw, bytes);
        else gf256_r2_fwd_one_out_t<false>(dx, src_x, src_y, tw, bytes);
        return;
    }
    if (!dst_x && dst_y) {
        uint8_t* dy = dst_y + dst_off;
        const bool do_nt = nt_store && ((reinterpret_cast<uintptr_t>(dy) & 31u) == 0u);
        const uint8_t tw1 = static_cast<uint8_t>(tw ^ 1u);
        if (do_nt) gf256_r2_fwd_one_out_t<true>(dy, src_x, src_y, tw1, bytes);
        else gf256_r2_fwd_one_out_t<false>(dy, src_x, src_y, tw1, bytes);
        return;
    }
    uint8_t* dx = dst_x + dst_off;
    uint8_t* dy = dst_y + dst_off;
    const bool do_nt = nt_store &&
                       (((reinterpret_cast<uintptr_t>(dx) | reinterpret_cast<uintptr_t>(dy)) & 31u) == 0u);
    if (do_nt) gf256_r2_fwd_two_out_t<true>(dx, dy, src_x, src_y, tw, bytes);
    else gf256_r2_fwd_two_out_t<false>(dx, dy, src_x, src_y, tw, bytes);
}

void gf256_r4_cantor_inv_from_ptrs_gfni(uint8_t* __restrict dst_base,
                                        size_t dst_row_step,
                                        const uint8_t* const* __restrict src_ptrs,
                                        size_t src_off,
                                        uint8_t tw02,
                                        uint8_t tw01,
                                        uint8_t tw23,
                                        size_t bytes) noexcept {
    if (bytes == 0u) return;
    uint8_t valid_mask = 0u;
    for (uint32_t k = 0u; k < 4u; ++k) {
        if (src_ptrs[k] != nullptr) valid_mask |= static_cast<uint8_t>(1u << k);
    }
    if (valid_mask == 0u) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            std::memset(dst_base + static_cast<size_t>(k) * dst_row_step, 0, bytes);
        }
        return;
    }
    if (valid_mask == 0x0Fu) {
        if (tw02 == 0u) gf256_r4_cantor_inv_from_ptrs_t<true, true, false>(dst_base, dst_row_step, src_ptrs, src_off, 0u, tw01, tw23, bytes);
        else gf256_r4_cantor_inv_from_ptrs_t<false, true, false>(dst_base, dst_row_step, src_ptrs, src_off, tw02, tw01, tw23, bytes);
    } else {
        if (tw02 == 0u) gf256_r4_cantor_inv_from_ptrs_t<true, false, false>(dst_base, dst_row_step, src_ptrs, src_off, 0u, tw01, tw23, bytes);
        else gf256_r4_cantor_inv_from_ptrs_t<false, false, false>(dst_base, dst_row_step, src_ptrs, src_off, tw02, tw01, tw23, bytes);
    }
}

void gf256_r4_cantor_inv_xor_acc_gfni(uint8_t* __restrict acc_base,
                                      const uint8_t* __restrict src_base,
                                      size_t row_step,
                                      uint8_t tw02,
                                      uint8_t tw01,
                                      uint8_t tw23,
                                      size_t bytes) noexcept {
    if (bytes == 0u) return;
    if (tw02 == 0u) gf256_r4_cantor_inv_xor_acc_t<true>(acc_base, src_base, row_step, 0u, tw01, tw23, bytes);
    else gf256_r4_cantor_inv_xor_acc_t<false>(acc_base, src_base, row_step, tw02, tw01, tw23, bytes);
}

void gf256_r4_cantor_inv_from_ptrs_xor_acc_gfni(uint8_t* __restrict acc_base,
                                                size_t acc_row_step,
                                                const uint8_t* const* __restrict src_ptrs,
                                                size_t src_off,
                                                uint8_t tw02,
                                                uint8_t tw01,
                                                uint8_t tw23,
                                                size_t bytes) noexcept {
    if (bytes == 0u) return;
    uint8_t valid_mask = 0u;
    for (uint32_t k = 0u; k < 4u; ++k) {
        if (src_ptrs[k] != nullptr) valid_mask |= static_cast<uint8_t>(1u << k);
    }
    if (valid_mask == 0u) return;
    if (valid_mask == 0x0Fu) {
        if (tw02 == 0u) gf256_r4_cantor_inv_from_ptrs_t<true, true, true>(acc_base, acc_row_step, src_ptrs, src_off, 0u, tw01, tw23, bytes);
        else gf256_r4_cantor_inv_from_ptrs_t<false, true, true>(acc_base, acc_row_step, src_ptrs, src_off, tw02, tw01, tw23, bytes);
    } else {
        if (tw02 == 0u) gf256_r4_cantor_inv_from_ptrs_t<true, false, true>(acc_base, acc_row_step, src_ptrs, src_off, 0u, tw01, tw23, bytes);
        else gf256_r4_cantor_inv_from_ptrs_t<false, false, true>(acc_base, acc_row_step, src_ptrs, src_off, tw02, tw01, tw23, bytes);
    }
}

void gf256_r4_cantor_fwd_oop_gfni(uint8_t* __restrict dst_base,
                                  const uint8_t* __restrict src_base,
                                  size_t row_step,
                                  uint8_t tw02,
                                  uint8_t tw01,
                                  uint8_t tw23,
                                  size_t bytes) noexcept {
    if (bytes == 0u) return;
    if (tw02 == 0u) gf256_r4_cantor_fwd_oop_t<true>(dst_base, src_base, row_step, 0u, tw01, tw23, bytes);
    else gf256_r4_cantor_fwd_oop_t<false>(dst_base, src_base, row_step, tw02, tw01, tw23, bytes);
}

void gf256_r4_cantor_fwd_to_ptrs_gfni(uint8_t* const* __restrict dst_ptrs,
                                      size_t dst_off,
                                      const uint8_t* __restrict src_base,
                                      size_t src_row_step,
                                      uint8_t tw02,
                                      uint8_t tw01,
                                      uint8_t tw23,
                                      size_t bytes,
                                      bool nt_store) noexcept {
    if (bytes == 0u) return;
    uint8_t dst_mask = 0u;
    uintptr_t align_or = 0u;
    for (uint32_t k = 0u; k < 4u; ++k) {
        if (dst_ptrs[k] != nullptr) {
            dst_mask |= static_cast<uint8_t>(1u << k);
            align_or |= reinterpret_cast<uintptr_t>(dst_ptrs[k] + dst_off);
        }
    }
    if (dst_mask == 0u) return;
    const bool do_nt = nt_store && ((align_or & 31u) == 0u);
    if (dst_mask == 0x0Fu) {
        if (tw02 == 0u) {
            if (do_nt) gf256_r4_cantor_fwd_to_ptrs_t<true, true, true>(dst_ptrs, dst_off, src_base, src_row_step, 0u, tw01, tw23, dst_mask, bytes);
            else gf256_r4_cantor_fwd_to_ptrs_t<true, true, false>(dst_ptrs, dst_off, src_base, src_row_step, 0u, tw01, tw23, dst_mask, bytes);
        } else {
            if (do_nt) gf256_r4_cantor_fwd_to_ptrs_t<false, true, true>(dst_ptrs, dst_off, src_base, src_row_step, tw02, tw01, tw23, dst_mask, bytes);
            else gf256_r4_cantor_fwd_to_ptrs_t<false, true, false>(dst_ptrs, dst_off, src_base, src_row_step, tw02, tw01, tw23, dst_mask, bytes);
        }
    } else {
        if (tw02 == 0u) {
            if (do_nt) gf256_r4_cantor_fwd_to_ptrs_t<true, false, true>(dst_ptrs, dst_off, src_base, src_row_step, 0u, tw01, tw23, dst_mask, bytes);
            else gf256_r4_cantor_fwd_to_ptrs_t<true, false, false>(dst_ptrs, dst_off, src_base, src_row_step, 0u, tw01, tw23, dst_mask, bytes);
        } else {
            if (do_nt) gf256_r4_cantor_fwd_to_ptrs_t<false, false, true>(dst_ptrs, dst_off, src_base, src_row_step, tw02, tw01, tw23, dst_mask, bytes);
            else gf256_r4_cantor_fwd_to_ptrs_t<false, false, false>(dst_ptrs, dst_off, src_base, src_row_step, tw02, tw01, tw23, dst_mask, bytes);
        }
    }
}

void gf256_r8_inv_from_ptrs_gfni(uint8_t* __restrict dst_base,
                                 size_t dst_row_step,
                                 const uint8_t* const* __restrict src_ptrs,
                                 size_t src_off,
                                 const uint8_t* __restrict tw7,
                                 size_t bytes,
                                 bool cold_pf) noexcept {
    if (bytes == 0u) return;
    uint8_t valid_mask = 0u;
    for (uint32_t k = 0u; k < 8u; ++k) {
        if (src_ptrs[k] != nullptr) valid_mask |= static_cast<uint8_t>(1u << k);
    }
    if (valid_mask == 0u) {
        for (uint32_t k = 0u; k < 8u; ++k) {
            std::memset(dst_base + static_cast<size_t>(k) * dst_row_step, 0, bytes);
        }
        return;
    }
    if (valid_mask == 0xFFu) {
        if (cold_pf && bytes >= 2048u) {
            if (tw7[0] == 0u) gf256_r8_inv_from_ptrs_t<true, true, false, true>(dst_base, dst_row_step, src_ptrs, src_off, tw7, bytes);
            else gf256_r8_inv_from_ptrs_t<false, true, false, true>(dst_base, dst_row_step, src_ptrs, src_off, tw7, bytes);
        } else {
            if (tw7[0] == 0u) gf256_r8_inv_from_ptrs_t<true, true, false, false>(dst_base, dst_row_step, src_ptrs, src_off, tw7, bytes);
            else gf256_r8_inv_from_ptrs_t<false, true, false, false>(dst_base, dst_row_step, src_ptrs, src_off, tw7, bytes);
        }
    } else {
        if (tw7[0] == 0u) gf256_r8_inv_from_ptrs_t<true, false, false, false>(dst_base, dst_row_step, src_ptrs, src_off, tw7, bytes);
        else gf256_r8_inv_from_ptrs_t<false, false, false, false>(dst_base, dst_row_step, src_ptrs, src_off, tw7, bytes);
    }
}

void gf256_r8_inv_xor_acc_gfni(uint8_t* __restrict acc_base,
                               const uint8_t* __restrict src_base,
                               size_t row_step,
                               const uint8_t* __restrict tw7,
                               size_t bytes) noexcept {
    if (bytes == 0u) return;
    if (tw7[0] == 0u) gf256_r8_inv_xor_acc_t<true>(acc_base, src_base, row_step, tw7, bytes);
    else gf256_r8_inv_xor_acc_t<false>(acc_base, src_base, row_step, tw7, bytes);
}

void gf256_r8_inv_from_ptrs_xor_acc_gfni(uint8_t* __restrict acc_base,
                                         size_t acc_row_step,
                                         const uint8_t* const* __restrict src_ptrs,
                                         size_t src_off,
                                         const uint8_t* __restrict tw7,
                                         size_t bytes,
                                         bool cold_pf) noexcept {
    if (bytes == 0u) return;
    uint8_t valid_mask = 0u;
    for (uint32_t k = 0u; k < 8u; ++k) {
        if (src_ptrs[k] != nullptr) valid_mask |= static_cast<uint8_t>(1u << k);
    }
    if (valid_mask == 0u) return;
    if (valid_mask == 0xFFu) {
        if (cold_pf && bytes >= 2048u) {
            if (tw7[0] == 0u) gf256_r8_inv_from_ptrs_t<true, true, true, true>(acc_base, acc_row_step, src_ptrs, src_off, tw7, bytes);
            else gf256_r8_inv_from_ptrs_t<false, true, true, true>(acc_base, acc_row_step, src_ptrs, src_off, tw7, bytes);
        } else {
            if (tw7[0] == 0u) gf256_r8_inv_from_ptrs_t<true, true, true, false>(acc_base, acc_row_step, src_ptrs, src_off, tw7, bytes);
            else gf256_r8_inv_from_ptrs_t<false, true, true, false>(acc_base, acc_row_step, src_ptrs, src_off, tw7, bytes);
        }
    } else {
        if (tw7[0] == 0u) gf256_r8_inv_from_ptrs_t<true, false, true, false>(acc_base, acc_row_step, src_ptrs, src_off, tw7, bytes);
        else gf256_r8_inv_from_ptrs_t<false, false, true, false>(acc_base, acc_row_step, src_ptrs, src_off, tw7, bytes);
    }
}

void gf256_r8_inv_from_ptrs_dual_acc_gfni(uint8_t* __restrict dst_lo,
                                          uint8_t* __restrict dst_hi,
                                          size_t dst_row_step,
                                          const uint8_t* const* __restrict src_ptrs,
                                          size_t src_off,
                                          const uint8_t* __restrict tw7,
                                          uint8_t w_lo,
                                          size_t bytes,
                                          bool init_dst,
                                          bool cold_pf) noexcept {
    if (bytes == 0u) return;
    if (w_lo == 0u) {
        if (init_dst) {
            for (uint32_t k = 0u; k < 8u; ++k) {
                std::memset(dst_lo + static_cast<size_t>(k) * dst_row_step, 0, bytes);
            }
            gf256_r8_inv_from_ptrs_gfni(dst_hi, dst_row_step, src_ptrs, src_off, tw7, bytes, cold_pf);
        } else {
            gf256_r8_inv_from_ptrs_xor_acc_gfni(dst_hi, dst_row_step, src_ptrs, src_off, tw7, bytes, cold_pf);
        }
        return;
    }
    if (w_lo == 1u) {
        if (init_dst) {
            gf256_r8_inv_from_ptrs_gfni(dst_lo, dst_row_step, src_ptrs, src_off, tw7, bytes, cold_pf);
            for (uint32_t k = 0u; k < 8u; ++k) {
                std::memset(dst_hi + static_cast<size_t>(k) * dst_row_step, 0, bytes);
            }
        } else {
            gf256_r8_inv_from_ptrs_xor_acc_gfni(dst_lo, dst_row_step, src_ptrs, src_off, tw7, bytes, cold_pf);
        }
        return;
    }
    uint8_t valid_mask = 0u;
    for (uint32_t k = 0u; k < 8u; ++k) {
        if (src_ptrs[k] != nullptr) valid_mask |= static_cast<uint8_t>(1u << k);
    }
    if (valid_mask == 0u) {
        if (init_dst) {
            for (uint32_t k = 0u; k < 8u; ++k) {
                std::memset(dst_lo + static_cast<size_t>(k) * dst_row_step, 0, bytes);
                std::memset(dst_hi + static_cast<size_t>(k) * dst_row_step, 0, bytes);
            }
        }
        return;
    }
    const bool zhi = (tw7[0] == 0u);
    if (valid_mask == 0xFFu) {
        if (cold_pf && bytes >= 2048u) {
            if (init_dst) {
                if (zhi) gf256_r8_inv_from_ptrs_dual_acc_t<true, true, true, true>(dst_lo, dst_hi, dst_row_step, src_ptrs, src_off, tw7, w_lo, bytes);
                else gf256_r8_inv_from_ptrs_dual_acc_t<false, true, true, true>(dst_lo, dst_hi, dst_row_step, src_ptrs, src_off, tw7, w_lo, bytes);
            } else {
                if (zhi) gf256_r8_inv_from_ptrs_dual_acc_t<true, true, false, true>(dst_lo, dst_hi, dst_row_step, src_ptrs, src_off, tw7, w_lo, bytes);
                else gf256_r8_inv_from_ptrs_dual_acc_t<false, true, false, true>(dst_lo, dst_hi, dst_row_step, src_ptrs, src_off, tw7, w_lo, bytes);
            }
        } else {
            if (init_dst) {
                if (zhi) gf256_r8_inv_from_ptrs_dual_acc_t<true, true, true, false>(dst_lo, dst_hi, dst_row_step, src_ptrs, src_off, tw7, w_lo, bytes);
                else gf256_r8_inv_from_ptrs_dual_acc_t<false, true, true, false>(dst_lo, dst_hi, dst_row_step, src_ptrs, src_off, tw7, w_lo, bytes);
            } else {
                if (zhi) gf256_r8_inv_from_ptrs_dual_acc_t<true, true, false, false>(dst_lo, dst_hi, dst_row_step, src_ptrs, src_off, tw7, w_lo, bytes);
                else gf256_r8_inv_from_ptrs_dual_acc_t<false, true, false, false>(dst_lo, dst_hi, dst_row_step, src_ptrs, src_off, tw7, w_lo, bytes);
            }
        }
    } else {
        if (init_dst) {
            if (zhi) gf256_r8_inv_from_ptrs_dual_acc_t<true, false, true, false>(dst_lo, dst_hi, dst_row_step, src_ptrs, src_off, tw7, w_lo, bytes);
            else gf256_r8_inv_from_ptrs_dual_acc_t<false, false, true, false>(dst_lo, dst_hi, dst_row_step, src_ptrs, src_off, tw7, w_lo, bytes);
        } else {
            if (zhi) gf256_r8_inv_from_ptrs_dual_acc_t<true, false, false, false>(dst_lo, dst_hi, dst_row_step, src_ptrs, src_off, tw7, w_lo, bytes);
            else gf256_r8_inv_from_ptrs_dual_acc_t<false, false, false, false>(dst_lo, dst_hi, dst_row_step, src_ptrs, src_off, tw7, w_lo, bytes);
        }
    }
}

void gf256_r8_fwd_oop_gfni(uint8_t* __restrict dst_base,
                           const uint8_t* __restrict src_base,
                           size_t row_step,
                           const uint8_t* __restrict tw7,
                           size_t bytes) noexcept {
    if (bytes == 0u) return;
    if (tw7[0] == 0u) gf256_r8_fwd_oop_t<true>(dst_base, src_base, row_step, tw7, bytes);
    else gf256_r8_fwd_oop_t<false>(dst_base, src_base, row_step, tw7, bytes);
}

void gf256_r8_fwd_to_ptrs_gfni(uint8_t* const* __restrict dst_ptrs,
                               size_t dst_off,
                               const uint8_t* __restrict src_base,
                               size_t src_row_step,
                               const uint8_t* __restrict tw7,
                               size_t bytes,
                               bool nt_store) noexcept {
    if (bytes == 0u) return;
    uint8_t dst_mask = 0u;
    uintptr_t align_or = 0u;
    for (uint32_t k = 0u; k < 8u; ++k) {
        if (dst_ptrs[k] != nullptr) {
            dst_mask |= static_cast<uint8_t>(1u << k);
            align_or |= reinterpret_cast<uintptr_t>(dst_ptrs[k] + dst_off);
        }
    }
    if (dst_mask == 0u) return;
    const bool do_nt = nt_store && ((align_or & 31u) == 0u);
    if (dst_mask == 0xFFu) {
        if (tw7[0] == 0u) {
            if (do_nt) gf256_r8_fwd_to_ptrs_t<true, true, true>(dst_ptrs, dst_off, src_base, src_row_step, tw7, dst_mask, bytes);
            else gf256_r8_fwd_to_ptrs_t<true, true, false>(dst_ptrs, dst_off, src_base, src_row_step, tw7, dst_mask, bytes);
        } else {
            if (do_nt) gf256_r8_fwd_to_ptrs_t<false, true, true>(dst_ptrs, dst_off, src_base, src_row_step, tw7, dst_mask, bytes);
            else gf256_r8_fwd_to_ptrs_t<false, true, false>(dst_ptrs, dst_off, src_base, src_row_step, tw7, dst_mask, bytes);
        }
    } else {
        if (tw7[0] == 0u) {
            if (do_nt) gf256_r8_fwd_to_ptrs_t<true, false, true>(dst_ptrs, dst_off, src_base, src_row_step, tw7, dst_mask, bytes);
            else gf256_r8_fwd_to_ptrs_t<true, false, false>(dst_ptrs, dst_off, src_base, src_row_step, tw7, dst_mask, bytes);
        } else {
            if (do_nt) gf256_r8_fwd_to_ptrs_t<false, false, true>(dst_ptrs, dst_off, src_base, src_row_step, tw7, dst_mask, bytes);
            else gf256_r8_fwd_to_ptrs_t<false, false, false>(dst_ptrs, dst_off, src_base, src_row_step, tw7, dst_mask, bytes);
        }
    }
}

namespace {

template <bool ZHi, bool AllValid>
CHEETAH_NOINLINE void gf256_r8_fwd_xor_scale_inv_t(uint8_t* __restrict base,
                                                   size_t row_step,
                                                   const uint8_t* const* __restrict parity_ptrs,
                                                   size_t src_off,
                                                   const uint8_t* __restrict lam8,
                                                   const uint8_t* __restrict tw7,
                                                   size_t bytes) noexcept {
    uint8_t* p0 = base;
    uint8_t* p1 = p0 + row_step;
    uint8_t* p2 = p1 + row_step;
    uint8_t* p3 = p2 + row_step;
    uint8_t* p4 = p3 + row_step;
    uint8_t* p5 = p4 + row_step;
    uint8_t* p6 = p5 + row_step;
    uint8_t* p7 = p6 + row_step;

    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        const uint8_t* lm = lam8;
        CHEETAH_ASM_KEEP("+r"(tw), "+r"(lm));

        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p4 + pos));
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p5 + pos));
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p6 + pos));
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p7 + pos));

        // Forward R8
        if constexpr (!ZHi) {
            const __m256i vhi = gf256_mulmat_256(tw[0]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
            d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
        }
        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);
        {
            const __m256i vm0 = gf256_mulmat_256(tw[1]);
            const __m256i vm1 = gf256_mulmat_256(tw[2]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
            d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
        }
        {
            const __m256i vl0 = gf256_mulmat_256(tw[3]);
            const __m256i vl1 = gf256_mulmat_256(tw[4]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
        }
        {
            const __m256i vl2 = gf256_mulmat_256(tw[5]);
            const __m256i vl3 = gf256_mulmat_256(tw[6]);
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
            d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
        }

        // Fused XOR parity + multiply by locator Lambda[k] (or zero if erased/punctured)
        const size_t spos = src_off + pos;
        auto apply_lane = [&](__m256i& v, uint32_t k) {
            if constexpr (AllValid) {
                const __m256i pv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(parity_ptrs[k] + spos));
                v = gf256_mul_m256(_mm256_xor_si256(v, pv), gf256_mulmat_256(lm[k]));
            } else if (parity_ptrs[k] != nullptr) {
                const __m256i pv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(parity_ptrs[k] + spos));
                v = gf256_mul_m256(_mm256_xor_si256(v, pv), gf256_mulmat_256(lm[k]));
            } else {
                v = _mm256_setzero_si256();
            }
        };
        apply_lane(d0, 0u);
        apply_lane(d1, 1u);
        apply_lane(d2, 2u);
        apply_lane(d3, 3u);
        apply_lane(d4, 4u);
        apply_lane(d5, 5u);
        apply_lane(d6, 6u);
        apply_lane(d7, 7u);

        // Inverse R8
        {
            const __m256i vl0 = gf256_mulmat_256(tw[3]);
            const __m256i vl1 = gf256_mulmat_256(tw[4]);
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
        }
        {
            const __m256i vl2 = gf256_mulmat_256(tw[5]);
            const __m256i vl3 = gf256_mulmat_256(tw[6]);
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
            d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
        }
        {
            const __m256i vm0 = gf256_mulmat_256(tw[1]);
            const __m256i vm1 = gf256_mulmat_256(tw[2]);
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
            d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
        }
        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);
        if constexpr (!ZHi) {
            const __m256i vhi = gf256_mulmat_256(tw[0]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
            d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos), d0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), d1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), d2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), d3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p4 + pos), d4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p5 + pos), d5);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p6 + pos), d6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p7 + pos), d7);
    }
}

template <bool ZHi, bool DoNt>
CHEETAH_NOINLINE void gf256_r8_fwd_scale_to_ptrs_t(uint8_t* const* __restrict dst_ptrs,
                                                   size_t dst_off,
                                                   const uint8_t* __restrict scales,
                                                   const uint8_t* __restrict src_base,
                                                   size_t src_row_step,
                                                   const uint8_t* __restrict tw7,
                                                   uint8_t dst_mask,
                                                   size_t bytes) noexcept {
    if constexpr (DoNt) {
        constexpr size_t kStageB = 256u;
        alignas(64) uint8_t stage[8u * kStageB];
        uint8_t* stg = stage;
        CHEETAH_ASM_KEEP("+r"(stg));
        for (size_t base = 0; base + 32 <= bytes; ) {
            const size_t rem = (bytes - base) & ~size_t(31u);
            const size_t cur = (rem < kStageB) ? rem : kStageB;
            const uint8_t* sbase = src_base + base;
            for (size_t i = 0; i < cur; i += 32) {
                const uint8_t* tw = tw7;
                const uint8_t* sc = scales;
                CHEETAH_ASM_KEEP("+r"(tw), "+r"(sc), "+r"(i));
                const uint8_t* sp = sbase + i;
                __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
                __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
                __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
                __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
                __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
                __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
                __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
                __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
                if constexpr (!ZHi) {
                    const __m256i vhi = gf256_mulmat_256(tw[0]);
                    d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
                    d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
                    d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
                    d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
                }
                d4 = _mm256_xor_si256(d4, d0);
                d5 = _mm256_xor_si256(d5, d1);
                d6 = _mm256_xor_si256(d6, d2);
                d7 = _mm256_xor_si256(d7, d3);
                {
                    const __m256i vm0 = gf256_mulmat_256(tw[1]);
                    const __m256i vm1 = gf256_mulmat_256(tw[2]);
                    d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
                    d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
                    d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
                    d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
                    d2 = _mm256_xor_si256(d2, d0);
                    d3 = _mm256_xor_si256(d3, d1);
                    d6 = _mm256_xor_si256(d6, d4);
                    d7 = _mm256_xor_si256(d7, d5);
                }
                if (dst_mask & 0x0Fu) {
                    const __m256i vl0 = gf256_mulmat_256(tw[3]);
                    const __m256i vl1 = gf256_mulmat_256(tw[4]);
                    d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
                    d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
                    d1 = _mm256_xor_si256(d1, d0);
                    d3 = _mm256_xor_si256(d3, d2);
                    if (dst_mask & 0x01u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 0u * kStageB + i), gf256_mul_m256(d0, gf256_mulmat_256(sc[0])));
                    if (dst_mask & 0x02u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 1u * kStageB + i), gf256_mul_m256(d1, gf256_mulmat_256(sc[1])));
                    if (dst_mask & 0x04u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 2u * kStageB + i), gf256_mul_m256(d2, gf256_mulmat_256(sc[2])));
                    if (dst_mask & 0x08u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 3u * kStageB + i), gf256_mul_m256(d3, gf256_mulmat_256(sc[3])));
                }
                if (dst_mask & 0xF0u) {
                    const __m256i vl2 = gf256_mulmat_256(tw[5]);
                    const __m256i vl3 = gf256_mulmat_256(tw[6]);
                    d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
                    d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
                    d5 = _mm256_xor_si256(d5, d4);
                    d7 = _mm256_xor_si256(d7, d6);
                    if (dst_mask & 0x10u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 4u * kStageB + i), gf256_mul_m256(d4, gf256_mulmat_256(sc[4])));
                    if (dst_mask & 0x20u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 5u * kStageB + i), gf256_mul_m256(d5, gf256_mulmat_256(sc[5])));
                    if (dst_mask & 0x40u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 6u * kStageB + i), gf256_mul_m256(d6, gf256_mulmat_256(sc[6])));
                    if (dst_mask & 0x80u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 7u * kStageB + i), gf256_mul_m256(d7, gf256_mulmat_256(sc[7])));
                }
            }
            const size_t dbase = dst_off + base;
            for (uint32_t k = 0; k < 8u; ++k) {
                if ((dst_mask >> k) & 1u) {
                    flush_nt_64b_burst(dst_ptrs[k] + dbase, stg + static_cast<size_t>(k) * kStageB, cur);
                }
            }
            base += cur;
        }
        return;
    }
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        const uint8_t* sc = scales;
        CHEETAH_ASM_KEEP("+r"(tw), "+r"(sc), "+r"(pos));
        const uint8_t* sp = src_base + pos;
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
        if constexpr (!ZHi) {
            const __m256i vhi = gf256_mulmat_256(tw[0]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
            d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
        }
        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);
        {
            const __m256i vm0 = gf256_mulmat_256(tw[1]);
            const __m256i vm1 = gf256_mulmat_256(tw[2]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
            d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
        }
        const size_t dpos = dst_off + pos;
        if (dst_mask & 0x0Fu) {
            const __m256i vl0 = gf256_mulmat_256(tw[3]);
            const __m256i vl1 = gf256_mulmat_256(tw[4]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, vl0));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, vl1));
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
            if (dst_mask & 0x01u) store_vec256<false>(dst_ptrs[0] + dpos, gf256_mul_m256(d0, gf256_mulmat_256(sc[0])));
            if (dst_mask & 0x02u) store_vec256<false>(dst_ptrs[1] + dpos, gf256_mul_m256(d1, gf256_mulmat_256(sc[1])));
            if (dst_mask & 0x04u) store_vec256<false>(dst_ptrs[2] + dpos, gf256_mul_m256(d2, gf256_mulmat_256(sc[2])));
            if (dst_mask & 0x08u) store_vec256<false>(dst_ptrs[3] + dpos, gf256_mul_m256(d3, gf256_mulmat_256(sc[3])));
        }
        if (dst_mask & 0xF0u) {
            const __m256i vl2 = gf256_mulmat_256(tw[5]);
            const __m256i vl3 = gf256_mulmat_256(tw[6]);
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, vl2));
            d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, vl3));
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
            if (dst_mask & 0x10u) store_vec256<false>(dst_ptrs[4] + dpos, gf256_mul_m256(d4, gf256_mulmat_256(sc[4])));
            if (dst_mask & 0x20u) store_vec256<false>(dst_ptrs[5] + dpos, gf256_mul_m256(d5, gf256_mulmat_256(sc[5])));
            if (dst_mask & 0x40u) store_vec256<false>(dst_ptrs[6] + dpos, gf256_mul_m256(d6, gf256_mulmat_256(sc[6])));
            if (dst_mask & 0x80u) store_vec256<false>(dst_ptrs[7] + dpos, gf256_mul_m256(d7, gf256_mulmat_256(sc[7])));
        }
    }
}

template <bool ZHi, bool TwOne, bool Unmerged, bool DoNt>
CHEETAH_NOINLINE void gf256_r8_fwd_scale_to_ptrs_from_t16_t(uint8_t* const* __restrict dst_ptrs,
                                                            size_t dst_off,
                                                            const uint8_t* __restrict scales,
                                                            const uint8_t* __restrict src_lo,
                                                            const uint8_t* __restrict src_hi,
                                                            size_t src_row_step,
                                                            uint8_t tw_top,
                                                            const uint8_t* __restrict tw7,
                                                            uint8_t dst_mask,
                                                            size_t bytes) noexcept {
    auto load_combine = [&](const uint8_t* plo, const uint8_t* phi, uint8_t tw_b) noexcept -> __m256i {
        const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(plo));
        const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(phi));
        if constexpr (TwOne) return _mm256_xor_si256(lo, hi);
        else if constexpr (Unmerged) return _mm256_xor_si256(lo, gf256_mul_m256(_mm256_xor_si256(lo, hi), gf256_mulmat_256(tw_b)));
        else return _mm256_xor_si256(lo, gf256_mul_m256(hi, gf256_mulmat_256(tw_b)));
    };

    if constexpr (DoNt) {
        constexpr size_t kStageB = 256u;
        alignas(64) uint8_t stage[8u * kStageB];
        uint8_t* stg = stage;
        CHEETAH_ASM_KEEP("+r"(stg));
        for (size_t base = 0; base + 32 <= bytes; ) {
            const size_t rem = (bytes - base) & ~size_t(31u);
            const size_t cur = (rem < kStageB) ? rem : kStageB;
            const uint8_t* sb_lo = src_lo + base;
            const uint8_t* sb_hi = src_hi + base;
            for (size_t i = 0; i < cur; i += 32) {
                const uint8_t* tw = tw7;
                const uint8_t* sc = scales;
                uint32_t tw_t = tw_top;
                CHEETAH_ASM_KEEP("+r"(tw), "+r"(sc), "+r"(i), "+r"(tw_t));
                const uint8_t tw_b = static_cast<uint8_t>(tw_t);
                const uint8_t* slo = sb_lo + i;
                const uint8_t* shi = sb_hi + i;
                __m256i d0 = load_combine(slo, shi, tw_b); slo += src_row_step; shi += src_row_step;
                __m256i d1 = load_combine(slo, shi, tw_b); slo += src_row_step; shi += src_row_step;
                __m256i d2 = load_combine(slo, shi, tw_b); slo += src_row_step; shi += src_row_step;
                __m256i d3 = load_combine(slo, shi, tw_b); slo += src_row_step; shi += src_row_step;
                __m256i d4 = load_combine(slo, shi, tw_b); slo += src_row_step; shi += src_row_step;
                __m256i d5 = load_combine(slo, shi, tw_b); slo += src_row_step; shi += src_row_step;
                __m256i d6 = load_combine(slo, shi, tw_b); slo += src_row_step; shi += src_row_step;
                __m256i d7 = load_combine(slo, shi, tw_b);
                if constexpr (!ZHi) {
                    const __m256i vhi = gf256_mulmat_256(tw[0]);
                    d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
                    d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
                    d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
                    d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
                }
                if (dst_mask & 0xF0u) {
                    d4 = _mm256_xor_si256(d4, d0);
                    d5 = _mm256_xor_si256(d5, d1);
                    d6 = _mm256_xor_si256(d6, d2);
                    d7 = _mm256_xor_si256(d7, d3);
                    const __m256i vm1 = gf256_mulmat_256(tw[2]);
                    d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
                    d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
                    d6 = _mm256_xor_si256(d6, d4);
                    d7 = _mm256_xor_si256(d7, d5);
                }
                if (dst_mask & 0x0Fu) {
                    const __m256i vm0 = gf256_mulmat_256(tw[1]);
                    d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
                    d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
                    d2 = _mm256_xor_si256(d2, d0);
                    d3 = _mm256_xor_si256(d3, d1);
                }
                if (dst_mask & 0x03u) {
                    d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, gf256_mulmat_256(tw[3])));
                    if (dst_mask & 0x01u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 0u * kStageB + i), gf256_mul_m256(d0, gf256_mulmat_256(sc[0])));
                    if (dst_mask & 0x02u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 1u * kStageB + i), gf256_mul_m256(_mm256_xor_si256(d1, d0), gf256_mulmat_256(sc[1])));
                }
                if (dst_mask & 0x0Cu) {
                    d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, gf256_mulmat_256(tw[4])));
                    if (dst_mask & 0x04u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 2u * kStageB + i), gf256_mul_m256(d2, gf256_mulmat_256(sc[2])));
                    if (dst_mask & 0x08u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 3u * kStageB + i), gf256_mul_m256(_mm256_xor_si256(d3, d2), gf256_mulmat_256(sc[3])));
                }
                if (dst_mask & 0x30u) {
                    d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, gf256_mulmat_256(tw[5])));
                    if (dst_mask & 0x10u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 4u * kStageB + i), gf256_mul_m256(d4, gf256_mulmat_256(sc[4])));
                    if (dst_mask & 0x20u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 5u * kStageB + i), gf256_mul_m256(_mm256_xor_si256(d5, d4), gf256_mulmat_256(sc[5])));
                }
                if (dst_mask & 0xC0u) {
                    d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, gf256_mulmat_256(tw[6])));
                    if (dst_mask & 0x40u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 6u * kStageB + i), gf256_mul_m256(d6, gf256_mulmat_256(sc[6])));
                    if (dst_mask & 0x80u) _mm256_store_si256(reinterpret_cast<__m256i*>(stg + 7u * kStageB + i), gf256_mul_m256(_mm256_xor_si256(d7, d6), gf256_mulmat_256(sc[7])));
                }
            }
            const size_t dbase = dst_off + base;
            for (uint32_t k = 0; k < 8u; ++k) {
                if ((dst_mask >> k) & 1u) {
                    flush_nt_64b_burst(dst_ptrs[k] + dbase, stg + static_cast<size_t>(k) * kStageB, cur);
                }
            }
            base += cur;
        }
        return;
    }

    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        const uint8_t* sc = scales;
        uint32_t tw_t = tw_top;
        CHEETAH_ASM_KEEP("+r"(tw), "+r"(sc), "+r"(pos), "+r"(tw_t));
        const uint8_t tw_b = static_cast<uint8_t>(tw_t);
        const uint8_t* slo = src_lo + pos;
        const uint8_t* shi = src_hi + pos;
        __m256i d0 = load_combine(slo, shi, tw_b); slo += src_row_step; shi += src_row_step;
        __m256i d1 = load_combine(slo, shi, tw_b); slo += src_row_step; shi += src_row_step;
        __m256i d2 = load_combine(slo, shi, tw_b); slo += src_row_step; shi += src_row_step;
        __m256i d3 = load_combine(slo, shi, tw_b); slo += src_row_step; shi += src_row_step;
        CHEETAH_ASM_KEEP("+r"(slo), "+r"(shi), "+v"(d0), "+v"(d1), "+v"(d2), "+v"(d3));
        __m256i d4 = load_combine(slo, shi, tw_b); slo += src_row_step; shi += src_row_step;
        __m256i d5 = load_combine(slo, shi, tw_b); slo += src_row_step; shi += src_row_step;
        __m256i d6 = load_combine(slo, shi, tw_b); slo += src_row_step; shi += src_row_step;
        __m256i d7 = load_combine(slo, shi, tw_b);
        if constexpr (!ZHi) {
            const __m256i vhi = gf256_mulmat_256(tw[0]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, vhi));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, vhi));
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, vhi));
            d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, vhi));
        }
        if (dst_mask & 0xF0u) {
            d4 = _mm256_xor_si256(d4, d0);
            d5 = _mm256_xor_si256(d5, d1);
            d6 = _mm256_xor_si256(d6, d2);
            d7 = _mm256_xor_si256(d7, d3);
            const __m256i vm1 = gf256_mulmat_256(tw[2]);
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d6, vm1));
            d5 = _mm256_xor_si256(d5, gf256_mul_m256(d7, vm1));
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
        }
        if (dst_mask & 0x0Fu) {
            const __m256i vm0 = gf256_mulmat_256(tw[1]);
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d2, vm0));
            d1 = _mm256_xor_si256(d1, gf256_mul_m256(d3, vm0));
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
        }
        const size_t dpos = dst_off + pos;
        if (dst_mask & 0x03u) {
            d0 = _mm256_xor_si256(d0, gf256_mul_m256(d1, gf256_mulmat_256(tw[3])));
            if (dst_mask & 0x01u) store_vec256<false>(dst_ptrs[0] + dpos, gf256_mul_m256(d0, gf256_mulmat_256(sc[0])));
            if (dst_mask & 0x02u) store_vec256<false>(dst_ptrs[1] + dpos, gf256_mul_m256(_mm256_xor_si256(d1, d0), gf256_mulmat_256(sc[1])));
        }
        if (dst_mask & 0x0Cu) {
            d2 = _mm256_xor_si256(d2, gf256_mul_m256(d3, gf256_mulmat_256(tw[4])));
            if (dst_mask & 0x04u) store_vec256<false>(dst_ptrs[2] + dpos, gf256_mul_m256(d2, gf256_mulmat_256(sc[2])));
            if (dst_mask & 0x08u) store_vec256<false>(dst_ptrs[3] + dpos, gf256_mul_m256(_mm256_xor_si256(d3, d2), gf256_mulmat_256(sc[3])));
        }
        if (dst_mask & 0x30u) {
            d4 = _mm256_xor_si256(d4, gf256_mul_m256(d5, gf256_mulmat_256(tw[5])));
            if (dst_mask & 0x10u) store_vec256<false>(dst_ptrs[4] + dpos, gf256_mul_m256(d4, gf256_mulmat_256(sc[4])));
            if (dst_mask & 0x20u) store_vec256<false>(dst_ptrs[5] + dpos, gf256_mul_m256(_mm256_xor_si256(d5, d4), gf256_mulmat_256(sc[5])));
        }
        if (dst_mask & 0xC0u) {
            d6 = _mm256_xor_si256(d6, gf256_mul_m256(d7, gf256_mulmat_256(tw[6])));
            if (dst_mask & 0x40u) store_vec256<false>(dst_ptrs[6] + dpos, gf256_mul_m256(d6, gf256_mulmat_256(sc[6])));
            if (dst_mask & 0x80u) store_vec256<false>(dst_ptrs[7] + dpos, gf256_mul_m256(_mm256_xor_si256(d7, d6), gf256_mulmat_256(sc[7])));
        }
    }
}

}  // namespace

void gf256_r8_fwd_xor_scale_inv_gfni(uint8_t* __restrict base,
                                     size_t row_step,
                                     const uint8_t* const* __restrict parity_ptrs,
                                     size_t src_off,
                                     const uint8_t* __restrict lam8,
                                     const uint8_t* __restrict tw7,
                                     size_t bytes) noexcept {
    if (bytes == 0u) return;
    uint8_t valid_mask = 0u;
    for (uint32_t k = 0u; k < 8u; ++k) {
        if (parity_ptrs[k] != nullptr) valid_mask |= static_cast<uint8_t>(1u << k);
    }
    const bool zhi = (tw7[0] == 0u);
    if (valid_mask == 0xFFu) {
        if (zhi) gf256_r8_fwd_xor_scale_inv_t<true, true>(base, row_step, parity_ptrs, src_off, lam8, tw7, bytes);
        else gf256_r8_fwd_xor_scale_inv_t<false, true>(base, row_step, parity_ptrs, src_off, lam8, tw7, bytes);
    } else {
        if (zhi) gf256_r8_fwd_xor_scale_inv_t<true, false>(base, row_step, parity_ptrs, src_off, lam8, tw7, bytes);
        else gf256_r8_fwd_xor_scale_inv_t<false, false>(base, row_step, parity_ptrs, src_off, lam8, tw7, bytes);
    }
}

void gf256_r8_fwd_scale_to_ptrs_gfni(uint8_t* const* __restrict dst_ptrs,
                                     size_t dst_off,
                                     const uint8_t* __restrict scales,
                                     const uint8_t* __restrict src_base,
                                     size_t src_row_step,
                                     const uint8_t* __restrict tw7,
                                     size_t bytes,
                                     bool nt_store) noexcept {
    if (bytes == 0u) return;
    uint8_t dst_mask = 0u;
    uintptr_t align_or = 0u;
    for (uint32_t k = 0u; k < 8u; ++k) {
        if (dst_ptrs[k] != nullptr) {
            dst_mask |= static_cast<uint8_t>(1u << k);
            align_or |= reinterpret_cast<uintptr_t>(dst_ptrs[k] + dst_off);
        }
    }
    if (dst_mask == 0u) return;
    const bool do_nt = nt_store && ((align_or & 31u) == 0u);
    if (tw7[0] == 0u) {
        if (do_nt) gf256_r8_fwd_scale_to_ptrs_t<true, true>(dst_ptrs, dst_off, scales, src_base, src_row_step, tw7, dst_mask, bytes);
        else gf256_r8_fwd_scale_to_ptrs_t<true, false>(dst_ptrs, dst_off, scales, src_base, src_row_step, tw7, dst_mask, bytes);
    } else {
        if (do_nt) gf256_r8_fwd_scale_to_ptrs_t<false, true>(dst_ptrs, dst_off, scales, src_base, src_row_step, tw7, dst_mask, bytes);
        else gf256_r8_fwd_scale_to_ptrs_t<false, false>(dst_ptrs, dst_off, scales, src_base, src_row_step, tw7, dst_mask, bytes);
    }
}

void gf256_r8_fwd_scale_to_ptrs_from_t16_gfni(uint8_t* const* __restrict dst_ptrs,
                                              size_t dst_off,
                                              const uint8_t* __restrict scales,
                                              const uint8_t* __restrict src_lo,
                                              const uint8_t* __restrict src_hi,
                                              size_t src_row_step,
                                              uint8_t tw_top,
                                              const uint8_t* __restrict tw7,
                                              size_t bytes,
                                              bool nt_store,
                                              bool unmerged_t16) noexcept {
    if (bytes == 0u) return;
    if (tw_top == 0u) {
        gf256_r8_fwd_scale_to_ptrs_gfni(dst_ptrs, dst_off, scales, src_lo, src_row_step, tw7, bytes, nt_store);
        return;
    }
    if (unmerged_t16 && tw_top == 1u) {
        gf256_r8_fwd_scale_to_ptrs_gfni(dst_ptrs, dst_off, scales, src_hi, src_row_step, tw7, bytes, nt_store);
        return;
    }
    uint8_t dst_mask = 0u;
    uintptr_t align_or = 0u;
    for (uint32_t k = 0u; k < 8u; ++k) {
        if (dst_ptrs[k] != nullptr) {
            dst_mask |= static_cast<uint8_t>(1u << k);
            align_or |= reinterpret_cast<uintptr_t>(dst_ptrs[k] + dst_off);
        }
    }
    if (dst_mask == 0u) return;
    const bool do_nt = nt_store && ((align_or & 31u) == 0u);
    const bool zhi = (tw7[0] == 0u);
    if (unmerged_t16) {
        if (zhi) {
            if (do_nt) gf256_r8_fwd_scale_to_ptrs_from_t16_t<true, false, true, true>(dst_ptrs, dst_off, scales, src_lo, src_hi, src_row_step, tw_top, tw7, dst_mask, bytes);
            else gf256_r8_fwd_scale_to_ptrs_from_t16_t<true, false, true, false>(dst_ptrs, dst_off, scales, src_lo, src_hi, src_row_step, tw_top, tw7, dst_mask, bytes);
        } else {
            if (do_nt) gf256_r8_fwd_scale_to_ptrs_from_t16_t<false, false, true, true>(dst_ptrs, dst_off, scales, src_lo, src_hi, src_row_step, tw_top, tw7, dst_mask, bytes);
            else gf256_r8_fwd_scale_to_ptrs_from_t16_t<false, false, true, false>(dst_ptrs, dst_off, scales, src_lo, src_hi, src_row_step, tw_top, tw7, dst_mask, bytes);
        }
    } else if (tw_top == 1u) {
        if (zhi) {
            if (do_nt) gf256_r8_fwd_scale_to_ptrs_from_t16_t<true, true, false, true>(dst_ptrs, dst_off, scales, src_lo, src_hi, src_row_step, tw_top, tw7, dst_mask, bytes);
            else gf256_r8_fwd_scale_to_ptrs_from_t16_t<true, true, false, false>(dst_ptrs, dst_off, scales, src_lo, src_hi, src_row_step, tw_top, tw7, dst_mask, bytes);
        } else {
            if (do_nt) gf256_r8_fwd_scale_to_ptrs_from_t16_t<false, true, false, true>(dst_ptrs, dst_off, scales, src_lo, src_hi, src_row_step, tw_top, tw7, dst_mask, bytes);
            else gf256_r8_fwd_scale_to_ptrs_from_t16_t<false, true, false, false>(dst_ptrs, dst_off, scales, src_lo, src_hi, src_row_step, tw_top, tw7, dst_mask, bytes);
        }
    } else {
        if (zhi) {
            if (do_nt) gf256_r8_fwd_scale_to_ptrs_from_t16_t<true, false, false, true>(dst_ptrs, dst_off, scales, src_lo, src_hi, src_row_step, tw_top, tw7, dst_mask, bytes);
            else gf256_r8_fwd_scale_to_ptrs_from_t16_t<true, false, false, false>(dst_ptrs, dst_off, scales, src_lo, src_hi, src_row_step, tw_top, tw7, dst_mask, bytes);
        } else {
            if (do_nt) gf256_r8_fwd_scale_to_ptrs_from_t16_t<false, false, false, true>(dst_ptrs, dst_off, scales, src_lo, src_hi, src_row_step, tw_top, tw7, dst_mask, bytes);
            else gf256_r8_fwd_scale_to_ptrs_from_t16_t<false, false, false, false>(dst_ptrs, dst_off, scales, src_lo, src_hi, src_row_step, tw_top, tw7, dst_mask, bytes);
        }
    }
}

CHEETAH_NOINLINE void gf256_eval_locator_logs_gfni(const uint8_t* __restrict erased_parent,
                                                   const uint8_t* __restrict subspace_pt,
                                                   const uint8_t* __restrict log_table,
                                                   uint32_t n_par,
                                                   uint8_t* __restrict out_logs) noexcept {
    if (n_par <= 1u) {
        if (n_par == 1u) out_logs[0] = 0u;
        return;
    }
    uint8_t epts[256];
    uint32_t E = 0u;
    for (uint32_t j = 0u; j < n_par; ++j) {
        if (erased_parent[j] != 0u) {
            epts[E++] = gf256_affine_eval_scalar(subspace_pt[j], kPascalIso11B11D, 0u);
        }
    }
    if (E == 0u) {
        std::memset(out_logs, 0, n_par);
        return;
    }
    alignas(32) uint8_t prod[256];
    const __m256i zero = _mm256_setzero_si256();
    const __m256i viso = _mm256_set1_epi64x(static_cast<long long>(kPascalIso11B11D));
    const uint32_t chunks = (n_par + 63u) >> 6u;
    for (uint32_t ch = 0u; ch < chunks; ++ch) {
        const uint32_t base = ch << 6u;
        const __m256i pts0 = _mm256_gf2p8affine_epi64_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(subspace_pt + base)), viso, 0);
        const __m256i pts1 = _mm256_gf2p8affine_epi64_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(subspace_pt + base + 32u)), viso, 0);
        __m256i acc0 = _mm256_set1_epi8(1);
        __m256i acc1 = _mm256_set1_epi8(1);
        for (uint32_t e = 0u; e < E; ++e) {
            const __m256i ve = _mm256_set1_epi8(static_cast<char>(epts[e]));
            __m256i d0 = _mm256_xor_si256(pts0, ve);
            __m256i d1 = _mm256_xor_si256(pts1, ve);
            d0 = _mm256_sub_epi8(d0, _mm256_cmpeq_epi8(d0, zero));
            d1 = _mm256_sub_epi8(d1, _mm256_cmpeq_epi8(d1, zero));
            acc0 = _mm256_gf2p8mul_epi8(acc0, d0);
            acc1 = _mm256_gf2p8mul_epi8(acc1, d1);
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(prod + base),
                           _mm256_gf2p8affine_epi64_epi8(acc0, viso, 0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(prod + base + 32u),
                           _mm256_gf2p8affine_epi64_epi8(acc1, viso, 0));
    }
    for (uint32_t i = 0u; i < n_par; ++i) {
        out_logs[i] = log_table[prod[i]];
    }
}

CHEETAH_NOINLINE void formal_deriv_cantor_range_avx2(uint8_t* slab, uint32_t n, size_t stride, size_t col_begin, size_t col_end) noexcept {
    if (!slab || n <= 1u || (n & (n - 1u)) != 0u || col_begin >= col_end) return;
    const size_t vec_bytes = (col_end - col_begin) & ~size_t(31u);
    if (vec_bytes == 0u) return;
    const size_t vec_end = col_begin + vec_bytes;
    const uint8_t* srcs[32];
    for (uint32_t r = 0u; r < n; ++r) {
        uint32_t cnt = 0u;
        for (uint32_t j = 0u; j < 31u; ++j) {
            const uint32_t bit = uint32_t{1} << j;
            if (bit >= n) break;
            if ((r & bit) == 0u) {
                srcs[cnt++] = slab + static_cast<size_t>(r | bit) * stride;
            }
        }
        uint8_t* dst = slab + static_cast<size_t>(r) * stride;
        if (cnt == 0u) {
            std::memset(dst + col_begin, 0, vec_bytes);
            continue;
        }
        size_t off = col_begin;
        for (; off + 64u <= vec_end; off += 64u) {
            const uint8_t* s0 = srcs[0] + off;
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32u));
            for (uint32_t k = 1u; k < cnt; ++k) {
                const uint8_t* sk = srcs[k] + off;
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sk)));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sk + 32u)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), a1);
        }
        if (off + 32u <= vec_end) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + off));
            for (uint32_t k = 1u; k < cnt; ++k) {
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[k] + off)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
        }
    }
}

CHEETAH_NOINLINE void formal_deriv_cantor_row_avx2(uint8_t* slab, uint32_t r, uint32_t n, size_t stride) noexcept {
    if (!slab || n == 0u || (n & (n - 1u)) != 0u || r >= n) return;
    const size_t vec_bytes = stride & ~size_t(31u);
    if (vec_bytes == 0u) return;
    const uint8_t* srcs[32];
    uint32_t cnt = 0u;
    for (uint32_t j = 0u; j < 31u; ++j) {
        const uint32_t bit = uint32_t{1} << j;
        if (bit >= n) break;
        if ((r & bit) == 0u) {
            srcs[cnt++] = slab + static_cast<size_t>(r | bit) * stride;
        }
    }
    uint8_t* dst = slab + static_cast<size_t>(r) * stride;
    if (cnt == 0u) {
        std::memset(dst, 0, vec_bytes);
        return;
    }
    size_t off = 0u;
    for (; off + 64u <= vec_bytes; off += 64u) {
        const uint8_t* s0 = srcs[0] + off;
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32u));
        for (uint32_t k = 1u; k < cnt; ++k) {
            const uint8_t* sk = srcs[k] + off;
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sk)));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sk + 32u)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), a1);
    }
    if (off + 32u <= vec_bytes) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + off));
        for (uint32_t k = 1u; k < cnt; ++k) {
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[k] + off)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
    }
}

CHEETAH_NOINLINE void formal_deriv_general_row_gfni(uint8_t* slab, uint32_t r, uint32_t n, size_t stride, size_t col_begin, size_t col_end, const uint8_t* deriv_scale) noexcept {
    uint8_t* dst = slab + static_cast<size_t>(r) * stride + col_begin;
    const size_t len = col_end - col_begin;
    std::memset(dst, 0, len);
    const uint32_t log_n = log2_pow2_local(n);
    for (uint32_t j = 0; j < log_n; ++j) {
        const uint32_t bit = uint32_t{1} << j;
        if ((r & bit) == 0) {
            const uint8_t* src = slab + static_cast<size_t>(r | bit) * stride + col_begin;
            gf256_scale_xor_mem_gfni(dst, src, deriv_scale[j], len);
        }
    }
}


CHEETAH_NOINLINE void quotient_strip_gf8_gfni(uint8_t* const dsts[4],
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

    for (uint32_t ei = 0u; ei < num_dst; ++ei) {
        uint8_t* dp = dsts[ei] + sub;
        const uint32_t dcnt = dirty_cnt[ei];
        if (dcnt == 0u) {
            std::memset(dp, 0, slen);
            continue;
        }
        const uint32_t base_d = dirty_off[ei];
        const uint8_t* sb[8];
        for (uint32_t k = 0u; k < dcnt; ++k) sb[k] = shards[dirty_slots[base_d + k]] + sub;
        size_t off = 0u;
        for (; off + 32u <= slen; off += 32u) {
            __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb[0] + off));
            for (uint32_t k = 1u; k < dcnt; ++k) {
                u = _mm256_xor_si256(u, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb[k] + off)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + off), u);
        }
        for (; off < slen; ++off) {
            uint8_t u = sb[0][off];
            for (uint32_t k = 1u; k < dcnt; ++k) u ^= sb[k][off];
            dp[off] = u;
        }
    }

    uint8_t* const d0 = dsts[0] + sub;
    uint8_t* const d1 = (num_dst > 1u) ? (dsts[1] + sub) : nullptr;
    uint8_t* const d2 = (num_dst > 2u) ? (dsts[2] + sub) : nullptr;
    uint8_t* const d3 = (num_dst > 3u) ? (dsts[3] + sub) : nullptr;

    for (uint32_t b = 0u; b < num_batches; ++b) {
        const uint32_t cnt = batch_cnt[b];
        if (cnt == 0u) continue;
        const uint32_t boff = batch_off[b];
        const uint8_t* fb[8];
        for (uint32_t k = 0u; k < cnt; ++k) fb[k] = shards[clean_slots[boff + k]] + sub;
        const uint8_t* qb = q_byte_col4 + static_cast<size_t>(b) * 4u;
        const __m256i m0 = gf256_mulmat_256(qb[0]);
        const __m256i m1 = gf256_mulmat_256(qb[1]);
        const __m256i m2 = gf256_mulmat_256(qb[2]);
        const __m256i m3 = gf256_mulmat_256(qb[3]);

        size_t off = 0u;
        for (; off + 32u <= slen; off += 32u) {
            __m256i f = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fb[0] + off));
            for (uint32_t k = 1u; k < cnt; ++k) {
                f = _mm256_xor_si256(f, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fb[k] + off)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + off),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + off)), gf256_mul_m256(f, m0)));
            if (num_dst > 1u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + off)), gf256_mul_m256(f, m1)));
                if (num_dst > 2u) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + off),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + off)), gf256_mul_m256(f, m2)));
                    if (num_dst > 3u) {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + off),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + off)), gf256_mul_m256(f, m3)));
                    }
                }
            }
        }
        for (; off < slen; ++off) {
            uint8_t f = fb[0][off];
            for (uint32_t k = 1u; k < cnt; ++k) f ^= fb[k][off];
            d0[off] ^= cheetah_core::gf256_mul(qb[0], f);
            if (num_dst > 1u) d1[off] ^= cheetah_core::gf256_mul(qb[1], f);
            if (num_dst > 2u) d2[off] ^= cheetah_core::gf256_mul(qb[2], f);
            if (num_dst > 3u) d3[off] ^= cheetah_core::gf256_mul(qb[3], f);
        }
    }
}

}  // namespace cheetah_core::r1_gfni

#endif  // defined(__x86_64__) || defined(_M_X64)
