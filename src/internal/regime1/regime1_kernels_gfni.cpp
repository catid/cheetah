// Strictly pure-POD AVX2 + VEX GFNI leaf kernels for Regime 1 (Native GF(2^8) LCH-AFFT).
// ZERO STL containers/templates -> ZERO COMDAT symbol poisoning across baseline TUs!

#if defined(__x86_64__) || defined(_M_X64)

#include "regime1_kernels_gfni.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "fafft/gf256.hpp"

namespace fafft::r1_gfni {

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
    const __m256i vw = gf256_broadcast_u8(tw);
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
            const __m256i nx0 = _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(y0, vw));
            const __m256i nx1 = _mm256_xor_si256(x1, _mm256_gf2p8mul_epi8(y1, vw));
            const __m256i nx2 = _mm256_xor_si256(x2, _mm256_gf2p8mul_epi8(y2, vw));
            const __m256i nx3 = _mm256_xor_si256(x3, _mm256_gf2p8mul_epi8(y3, vw));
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
            const __m256i nx0 = _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(y0, vw));
            const __m256i nx1 = _mm256_xor_si256(x1, _mm256_gf2p8mul_epi8(y1, vw));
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
        const __m256i nx0 = _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(y0, vw));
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
    const __m256i vw = gf256_broadcast_u8(tw);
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
                                _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(ny0, vw)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 32), ny1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32),
                                _mm256_xor_si256(x1, _mm256_gf2p8mul_epi8(ny1, vw)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 64), ny2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 64),
                                _mm256_xor_si256(x2, _mm256_gf2p8mul_epi8(ny2, vw)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 96), ny3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 96),
                                _mm256_xor_si256(x3, _mm256_gf2p8mul_epi8(ny3, vw)));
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
                                _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(ny0, vw)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 32), ny1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32),
                                _mm256_xor_si256(x1, _mm256_gf2p8mul_epi8(ny1, vw)));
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
                            _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(ny0, vw)));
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
    const __m256i v02 = gf256_broadcast_u8(tw02);
    const __m256i v01 = gf256_broadcast_u8(tw01);
    const __m256i v23 = gf256_broadcast_u8(tw23);
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        if constexpr (!ZHi) {
            a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(a2, v02));
            a1 = _mm256_xor_si256(a1, _mm256_gf2p8mul_epi8(a3, v02));
        }
        a2 = _mm256_xor_si256(a2, a0);
        a3 = _mm256_xor_si256(a3, a1);
        a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(a1, v01));
        a1 = _mm256_xor_si256(a1, a0);
        a2 = _mm256_xor_si256(a2, _mm256_gf2p8mul_epi8(a3, v23));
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
    const __m256i v02 = gf256_broadcast_u8(tw02);
    const __m256i v01 = gf256_broadcast_u8(tw01);
    const __m256i v23 = gf256_broadcast_u8(tw23);
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        a1 = _mm256_xor_si256(a1, a0);
        a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(a1, v01));
        a3 = _mm256_xor_si256(a3, a2);
        a2 = _mm256_xor_si256(a2, _mm256_gf2p8mul_epi8(a3, v23));
        a2 = _mm256_xor_si256(a2, a0);
        a3 = _mm256_xor_si256(a3, a1);
        if constexpr (!ZHi) {
            a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(a2, v02));
            a1 = _mm256_xor_si256(a1, _mm256_gf2p8mul_epi8(a3, v02));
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
    const __m256i vom = gf256_broadcast_u8(omega);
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
        const __m256i ws = _mm256_gf2p8mul_epi8(s, vom);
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
    const __m256i vom = gf256_broadcast_u8(omega);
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
        const __m256i ws = _mm256_gf2p8mul_epi8(s, vom);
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
    const __m256i vmu = gf256_broadcast_u8(prep.mu0);
    const __m256i vk2 = gf256_broadcast_u8(prep.k2);
    const __m256i vk3 = gf256_broadcast_u8(prep.k3);
    const __m256i vom = gf256_broadcast_u8(prep.omega);
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);
        const __m256i a0 = _mm256_loadu_si256(q0);
        const __m256i a1 = _mm256_loadu_si256(q1);
        const __m256i a2 = _mm256_loadu_si256(q2);
        const __m256i a3 = _mm256_loadu_si256(q3);

        const __m256i m1 = _mm256_gf2p8mul_epi8(a1, vmu);
        const __m256i m2 = _mm256_gf2p8mul_epi8(a2, vk2);
        const __m256i m3 = _mm256_gf2p8mul_epi8(a3, vk2);
        const __m256i m4 = _mm256_gf2p8mul_epi8(a3, vk3);
        const __m256i m5 = _mm256_gf2p8mul_epi8(a3, vmu);

        const __m256i u0 = _mm256_xor_si256(_mm256_xor_si256(a0, m1), _mm256_xor_si256(m2, m4));
        const __m256i u1 = _mm256_xor_si256(a1, m3);
        const __m256i u2 = _mm256_xor_si256(a2, m5);

        const __m256i s = _mm256_xor_si256(u1, a3);
        const __m256i ws = _mm256_gf2p8mul_epi8(s, vom);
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
    const __m256i vmu = gf256_broadcast_u8(prep.mu0);
    const __m256i vk2 = gf256_broadcast_u8(prep.k2);
    const __m256i vk3 = gf256_broadcast_u8(prep.k3);
    const __m256i vom = gf256_broadcast_u8(prep.omega);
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
        const __m256i ws = _mm256_gf2p8mul_epi8(s, vom);
        const __m256i u2 = _mm256_xor_si256(_mm256_xor_si256(y0, y2), ws);
        const __m256i u3 = _mm256_xor_si256(u1, s);

        const __m256i m1 = _mm256_gf2p8mul_epi8(u1, vmu);
        const __m256i m2 = _mm256_gf2p8mul_epi8(u2, vk2);
        const __m256i m3 = _mm256_gf2p8mul_epi8(u3, vk2);
        const __m256i m4 = _mm256_gf2p8mul_epi8(u3, vk3);
        const __m256i m5 = _mm256_gf2p8mul_epi8(u3, vmu);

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
            const __m256i vhi = gf256_broadcast_u8(tw[0]);
            d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d4, vhi));
            d1 = _mm256_xor_si256(d1, _mm256_gf2p8mul_epi8(d5, vhi));
            d2 = _mm256_xor_si256(d2, _mm256_gf2p8mul_epi8(d6, vhi));
            d3 = _mm256_xor_si256(d3, _mm256_gf2p8mul_epi8(d7, vhi));
        }
        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);

        {
            const __m256i vm0 = gf256_broadcast_u8(tw[1]);
            const __m256i vm1 = gf256_broadcast_u8(tw[2]);
            d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d2, vm0));
            d1 = _mm256_xor_si256(d1, _mm256_gf2p8mul_epi8(d3, vm0));
            d4 = _mm256_xor_si256(d4, _mm256_gf2p8mul_epi8(d6, vm1));
            d5 = _mm256_xor_si256(d5, _mm256_gf2p8mul_epi8(d7, vm1));
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
        }

        {
            const __m256i vl0 = gf256_broadcast_u8(tw[3]);
            const __m256i vl1 = gf256_broadcast_u8(tw[4]);
            d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d1, vl0));
            d2 = _mm256_xor_si256(d2, _mm256_gf2p8mul_epi8(d3, vl1));
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
        }
        {
            const __m256i vl2 = gf256_broadcast_u8(tw[5]);
            const __m256i vl3 = gf256_broadcast_u8(tw[6]);
            d4 = _mm256_xor_si256(d4, _mm256_gf2p8mul_epi8(d5, vl2));
            d6 = _mm256_xor_si256(d6, _mm256_gf2p8mul_epi8(d7, vl3));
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
            const __m256i vl0 = gf256_broadcast_u8(tw[3]);
            const __m256i vl1 = gf256_broadcast_u8(tw[4]);
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
            d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d1, vl0));
            d2 = _mm256_xor_si256(d2, _mm256_gf2p8mul_epi8(d3, vl1));
        }
        {
            const __m256i vl2 = gf256_broadcast_u8(tw[5]);
            const __m256i vl3 = gf256_broadcast_u8(tw[6]);
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
            d4 = _mm256_xor_si256(d4, _mm256_gf2p8mul_epi8(d5, vl2));
            d6 = _mm256_xor_si256(d6, _mm256_gf2p8mul_epi8(d7, vl3));
        }

        {
            const __m256i vm0 = gf256_broadcast_u8(tw[1]);
            const __m256i vm1 = gf256_broadcast_u8(tw[2]);
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
            d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d2, vm0));
            d1 = _mm256_xor_si256(d1, _mm256_gf2p8mul_epi8(d3, vm0));
            d4 = _mm256_xor_si256(d4, _mm256_gf2p8mul_epi8(d6, vm1));
            d5 = _mm256_xor_si256(d5, _mm256_gf2p8mul_epi8(d7, vm1));
        }

        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);
        if constexpr (!ZHi) {
            const __m256i vhi = gf256_broadcast_u8(tw[0]);
            d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d4, vhi));
            d1 = _mm256_xor_si256(d1, _mm256_gf2p8mul_epi8(d5, vhi));
            d2 = _mm256_xor_si256(d2, _mm256_gf2p8mul_epi8(d6, vhi));
            d3 = _mm256_xor_si256(d3, _mm256_gf2p8mul_epi8(d7, vhi));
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
                const __m256i vc = gf256_broadcast_u8(coeffs[coff + 0u]);
                a0_0 = _mm256_xor_si256(a0_0, _mm256_gf2p8mul_epi8(s0, vc));
                a0_1 = _mm256_xor_si256(a0_1, _mm256_gf2p8mul_epi8(s1, vc));
            }
            if constexpr (NOut >= 2u) {
                const __m256i vc = gf256_broadcast_u8(coeffs[coff + 1u]);
                a1_0 = _mm256_xor_si256(a1_0, _mm256_gf2p8mul_epi8(s0, vc));
                a1_1 = _mm256_xor_si256(a1_1, _mm256_gf2p8mul_epi8(s1, vc));
            }
            if constexpr (NOut >= 3u) {
                const __m256i vc = gf256_broadcast_u8(coeffs[coff + 2u]);
                a2_0 = _mm256_xor_si256(a2_0, _mm256_gf2p8mul_epi8(s0, vc));
                a2_1 = _mm256_xor_si256(a2_1, _mm256_gf2p8mul_epi8(s1, vc));
            }
            if constexpr (NOut >= 4u) {
                const __m256i vc = gf256_broadcast_u8(coeffs[coff + 3u]);
                a3_0 = _mm256_xor_si256(a3_0, _mm256_gf2p8mul_epi8(s0, vc));
                a3_1 = _mm256_xor_si256(a3_1, _mm256_gf2p8mul_epi8(s1, vc));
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
    const __m256i vc = gf256_broadcast_u8(c);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_gf2p8mul_epi8(v0, vc));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_gf2p8mul_epi8(v1, vc));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_gf2p8mul_epi8(v0, vc));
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
    const __m256i vc = gf256_broadcast_u8(c);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_gf2p8mul_epi8(v0, vc));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_gf2p8mul_epi8(v1, vc));
    }
}

CHEETAH_NOINLINE void gf256_scale_xor_mem_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, size_t bytes) noexcept {
    if (c == 0) return;
    if (c == 1) { xor_mem_avx2(dst, src, bytes); return; }
    const __m256i vc = gf256_broadcast_u8(c);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos + 32));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(b0, vc)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_xor_si256(a1, _mm256_gf2p8mul_epi8(b1, vc)));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(b0, vc)));
    }
}

CHEETAH_NOINLINE void gf256_xor_scale_inplace_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, size_t bytes) noexcept {
    if (c == 0) { std::memset(dst, 0, bytes); return; }
    if (c == 1) { xor_mem_avx2(dst, src, bytes); return; }
    const __m256i vc = gf256_broadcast_u8(c);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos + 32));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_gf2p8mul_epi8(_mm256_xor_si256(a0, b0), vc));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_gf2p8mul_epi8(_mm256_xor_si256(a1, b1), vc));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_gf2p8mul_epi8(_mm256_xor_si256(a0, b0), vc));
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
    const __m256i vc = gf256_broadcast_u8(c);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        const __m256i t0 = _mm256_gf2p8affine_epi64_epi8(v0, vmat, 0);
        const __m256i t1 = _mm256_gf2p8affine_epi64_epi8(v1, vmat, 0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_gf2p8mul_epi8(t0, vc));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_gf2p8mul_epi8(t1, vc));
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
    const __m256i vc = gf256_broadcast_u8(c);
    if (do_nt) {
        for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
            const __m256i v0 = _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos)), vc);
            const __m256i v1 = _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32)), vc);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_gf2p8affine_epi64_epi8(v0, vmat, 0));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_gf2p8affine_epi64_epi8(v1, vmat, 0));
        }
    } else {
        for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
            const __m256i v0 = _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos)), vc);
            const __m256i v1 = _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32)), vc);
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
    const __m256i vw = gf256_broadcast_u8(tw);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(y0, vw)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_xor_si256(x1, _mm256_gf2p8mul_epi8(y1, vw)));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(y0, vw)));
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
    const __m256i vw = gf256_broadcast_u8(tw);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
        const __m256i nx0 = _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(y0, vw));
        const __m256i nx1 = _mm256_xor_si256(x1, _mm256_gf2p8mul_epi8(y1, vw));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + pos), nx0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + pos + 32), nx1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + pos), _mm256_xor_si256(y0, nx0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + pos + 32), _mm256_xor_si256(y1, nx1));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i nx0 = _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(y0, vw));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + pos), nx0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + pos), _mm256_xor_si256(y0, nx0));
    }
}

CHEETAH_NOINLINE void gf256_r2_inv_zero_hi_gfni(uint8_t* __restrict px, uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept {
    if (tw == 0) { copy_mem_avx2(py, px, bytes); return; }
    if (tw == 1) { copy_mem_avx2(py, px, bytes); std::memset(px, 0, bytes); return; }
    const __m256i vscale = gf256_broadcast_u8(static_cast<uint8_t>(1u ^ tw));
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), x0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 32), x1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos), _mm256_gf2p8mul_epi8(x0, vscale));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32), _mm256_gf2p8mul_epi8(x1, vscale));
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

CHEETAH_NOINLINE void formal_deriv_cantor_range_avx2(uint8_t* slab, uint32_t n, size_t stride, size_t col_begin, size_t col_end) noexcept {
    if (n <= 1u || col_begin >= col_end) return;
    for (uint32_t r = 0; r < n; ++r) {
        uint8_t* dst = slab + static_cast<size_t>(r) * stride;
        for (size_t off = col_begin; off + 32 <= col_end; off += 32) {
            __m256i acc = _mm256_setzero_si256();
            for (uint32_t bit = 1u; bit < n; bit <<= 1) {
                if ((r & bit) == 0) {
                    const uint8_t* src = slab + static_cast<size_t>(r | bit) * stride + off;
                    acc = _mm256_xor_si256(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
                }
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), acc);
        }
    }
}

CHEETAH_NOINLINE void formal_deriv_cantor_row_avx2(uint8_t* slab, uint32_t r, uint32_t n, size_t stride) noexcept {
    uint8_t* dst = slab + static_cast<size_t>(r) * stride;
    for (size_t off = 0; off + 32 <= stride; off += 32) {
        __m256i acc = _mm256_setzero_si256();
        for (uint32_t bit = 1u; bit < n; bit <<= 1) {
            if ((r & bit) == 0) {
                const uint8_t* src = slab + static_cast<size_t>(r | bit) * stride + off;
                acc = _mm256_xor_si256(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
            }
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), acc);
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

}  // namespace fafft::r1_gfni

#endif  // defined(__x86_64__) || defined(_M_X64)
