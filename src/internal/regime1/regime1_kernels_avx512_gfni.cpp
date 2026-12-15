// Strictly pure-POD 512-bit AVX-512F/BW/VL + GFNI leaf kernels for Regime 1
// (Native GF(2^8) LCH-AFFT).
// ZERO STL containers/templates -> ZERO COMDAT symbol poisoning across baseline TUs.

#if defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))

#include "regime1_kernels_gfni.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "cheetah_compiler.hpp"

namespace cheetah_core::r1_avx512_gfni {

namespace {

inline uint32_t log2_pow2_local(uint32_t p) noexcept {
    uint32_t k = 0;
    while (p > 1u) { p >>= 1u; ++k; }
    return k;
}

static CHEETAH_FORCE_INLINE __m512i zmm_broadcast_u8(uint8_t c) noexcept {
    return _mm512_set1_epi8(static_cast<char>(c));
}

static CHEETAH_FORCE_INLINE __m256i ymm_broadcast_u8(uint8_t c) noexcept {
    return _mm256_set1_epi8(static_cast<char>(c));
}

static CHEETAH_FORCE_INLINE __m512i zmm_xor3(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi32(a, b, c, 0x96);
}

static CHEETAH_FORCE_INLINE __m256i ymm_xor3(__m256i a, __m256i b, __m256i c) noexcept {
    return _mm256_ternarylogic_epi32(a, b, c, 0x96);
}

template <bool DoNt>
static CHEETAH_FORCE_INLINE void store_vec512(uint8_t* dst, __m512i v) noexcept {
    if constexpr (DoNt) {
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst), v);
    } else {
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst), v);
    }
}

template <bool DoNt>
static CHEETAH_FORCE_INLINE void store_vec256(uint8_t* dst, __m256i v) noexcept {
    if constexpr (DoNt) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst), v);
    } else {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), v);
    }
}

// Read-only static 128B zero block for branchless masked 2x64B ZMM ingress (.rodata).
alignas(64) constexpr uint8_t kZeroVec128[128] = {};

struct FusedSrcLane {
    const uint8_t* base;
    size_t idx_mask;
};

// ============================================================================
// Radix-2 internal helpers
// ============================================================================

CHEETAH_NOINLINE void gf256_r2_fwd_unit_512(uint8_t* __restrict px,
                                            uint8_t* __restrict py,
                                            size_t bytes) noexcept {
    size_t pos = 0;
    for (; pos + 256 <= bytes; pos += 256) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
        const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 64));
        const __m512i x2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 128));
        const __m512i x3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 192));
        const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
        const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 64));
        const __m512i y2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 128));
        const __m512i y3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 192));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos), _mm512_xor_si512(x0, y0));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 64), _mm512_xor_si512(x1, y1));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 128), _mm512_xor_si512(x2, y2));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 192), _mm512_xor_si512(x3, y3));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos), x0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos + 64), x1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos + 128), x2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos + 192), x3);
    }
    for (; pos + 64 <= bytes; pos += 64) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
        const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos), _mm512_xor_si512(x0, y0));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos), x0);
    }
}

CHEETAH_NOINLINE void gf256_r2_inv_unit_512(uint8_t* __restrict px,
                                            uint8_t* __restrict py,
                                            size_t bytes) noexcept {
    size_t pos = 0;
    for (; pos + 256 <= bytes; pos += 256) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
        const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 64));
        const __m512i x2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 128));
        const __m512i x3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 192));
        const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
        const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 64));
        const __m512i y2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 128));
        const __m512i y3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 192));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos), _mm512_xor_si512(x0, y0));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos + 64), _mm512_xor_si512(x1, y1));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos + 128), _mm512_xor_si512(x2, y2));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos + 192), _mm512_xor_si512(x3, y3));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos), y0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 64), y1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 128), y2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 192), y3);
    }
    for (; pos + 64 <= bytes; pos += 64) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
        const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos), _mm512_xor_si512(x0, y0));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos), y0);
    }
}

template <uint8_t Unroll, bool UsePrefetch>
CHEETAH_NOINLINE void gf256_r2_fwd_gen_t(uint8_t* __restrict px,
                                         uint8_t* __restrict py,
                                         uint8_t tw,
                                         size_t bytes,
                                         size_t pf_bytes) noexcept {
    const __m512i vw = zmm_broadcast_u8(tw);
    const size_t pf_limit = (UsePrefetch && pf_bytes < bytes) ? (bytes - pf_bytes) : 0u;
    size_t pos = 0;
    if constexpr (Unroll == 4) {
        for (; pos + 256 <= bytes; pos += 256) {
            if constexpr (UsePrefetch) {
                if (pos + 192 < pf_limit) {
                    _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(px + pos + 64 + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(py + pos + 64 + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(px + pos + 128 + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(py + pos + 128 + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(px + pos + 192 + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(py + pos + 192 + pf_bytes), _MM_HINT_T0);
                }
            }
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
            const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 64));
            const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 64));
            const __m512i x2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 128));
            const __m512i y2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 128));
            const __m512i x3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 192));
            const __m512i y3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 192));
            const __m512i p0 = _mm512_gf2p8mul_epi8(y0, vw);
            const __m512i p1 = _mm512_gf2p8mul_epi8(y1, vw);
            const __m512i p2 = _mm512_gf2p8mul_epi8(y2, vw);
            const __m512i p3 = _mm512_gf2p8mul_epi8(y3, vw);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos), _mm512_xor_si512(x0, p0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos), zmm_xor3(y0, x0, p0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 64), _mm512_xor_si512(x1, p1));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos + 64), zmm_xor3(y1, x1, p1));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 128), _mm512_xor_si512(x2, p2));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos + 128), zmm_xor3(y2, x2, p2));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 192), _mm512_xor_si512(x3, p3));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos + 192), zmm_xor3(y3, x3, p3));
        }
    } else if constexpr (Unroll == 2) {
        for (; pos + 128 <= bytes; pos += 128) {
            if constexpr (UsePrefetch) {
                if (pos + 64 < pf_limit) {
                    _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(px + pos + 64 + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(py + pos + 64 + pf_bytes), _MM_HINT_T0);
                }
            }
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
            const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 64));
            const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 64));
            const __m512i p0 = _mm512_gf2p8mul_epi8(y0, vw);
            const __m512i p1 = _mm512_gf2p8mul_epi8(y1, vw);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos), _mm512_xor_si512(x0, p0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos), zmm_xor3(y0, x0, p0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 64), _mm512_xor_si512(x1, p1));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos + 64), zmm_xor3(y1, x1, p1));
        }
    }
    for (; pos + 64 <= bytes; pos += 64) {
        if constexpr (UsePrefetch) {
            if (pos < pf_limit) {
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
            }
        }
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
        const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
        const __m512i p0 = _mm512_gf2p8mul_epi8(y0, vw);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos), _mm512_xor_si512(x0, p0));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos), zmm_xor3(y0, x0, p0));
    }
    if (pos + 32 <= bytes) {
        const __m256i vw256 = _mm512_castsi512_si256(vw);
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i p0 = _mm256_gf2p8mul_epi8(y0, vw256);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos), _mm256_xor_si256(x0, p0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), ymm_xor3(y0, x0, p0));
    }
}

template <uint8_t Unroll, bool UsePrefetch>
CHEETAH_NOINLINE void gf256_r2_inv_gen_t(uint8_t* __restrict px,
                                         uint8_t* __restrict py,
                                         uint8_t tw,
                                         size_t bytes,
                                         size_t pf_bytes) noexcept {
    const __m512i vw = zmm_broadcast_u8(tw);
    const size_t pf_limit = (UsePrefetch && pf_bytes < bytes) ? (bytes - pf_bytes) : 0u;
    size_t pos = 0;
    if constexpr (Unroll == 4) {
        for (; pos + 256 <= bytes; pos += 256) {
            if constexpr (UsePrefetch) {
                if (pos + 192 < pf_limit) {
                    _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(px + pos + 64 + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(py + pos + 64 + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(px + pos + 128 + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(py + pos + 128 + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(px + pos + 192 + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(py + pos + 192 + pf_bytes), _MM_HINT_T0);
                }
            }
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
            const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 64));
            const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 64));
            const __m512i x2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 128));
            const __m512i y2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 128));
            const __m512i x3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 192));
            const __m512i y3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 192));
            const __m512i ny0 = _mm512_xor_si512(y0, x0);
            const __m512i ny1 = _mm512_xor_si512(y1, x1);
            const __m512i ny2 = _mm512_xor_si512(y2, x2);
            const __m512i ny3 = _mm512_xor_si512(y3, x3);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos), ny0);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos),
                                _mm512_xor_si512(x0, _mm512_gf2p8mul_epi8(ny0, vw)));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos + 64), ny1);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 64),
                                _mm512_xor_si512(x1, _mm512_gf2p8mul_epi8(ny1, vw)));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos + 128), ny2);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 128),
                                _mm512_xor_si512(x2, _mm512_gf2p8mul_epi8(ny2, vw)));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos + 192), ny3);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 192),
                                _mm512_xor_si512(x3, _mm512_gf2p8mul_epi8(ny3, vw)));
        }
    } else if constexpr (Unroll == 2) {
        for (; pos + 128 <= bytes; pos += 128) {
            if constexpr (UsePrefetch) {
                if (pos + 64 < pf_limit) {
                    _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(px + pos + 64 + pf_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(py + pos + 64 + pf_bytes), _MM_HINT_T0);
                }
            }
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
            const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 64));
            const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 64));
            const __m512i ny0 = _mm512_xor_si512(y0, x0);
            const __m512i ny1 = _mm512_xor_si512(y1, x1);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos), ny0);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos),
                                _mm512_xor_si512(x0, _mm512_gf2p8mul_epi8(ny0, vw)));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos + 64), ny1);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 64),
                                _mm512_xor_si512(x1, _mm512_gf2p8mul_epi8(ny1, vw)));
        }
    }
    for (; pos + 64 <= bytes; pos += 64) {
        if constexpr (UsePrefetch) {
            if (pos < pf_limit) {
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
            }
        }
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
        const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
        const __m512i ny0 = _mm512_xor_si512(y0, x0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos), ny0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos),
                            _mm512_xor_si512(x0, _mm512_gf2p8mul_epi8(ny0, vw)));
    }
    if (pos + 32 <= bytes) {
        const __m256i vw256 = _mm512_castsi512_si256(vw);
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i ny0 = _mm256_xor_si256(y0, x0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), ny0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos),
                            _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(ny0, vw256)));
    }
}

CHEETAH_NOINLINE void gf256_r2_inv_one_valid_512(uint8_t* __restrict dst_x,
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
        for (; pos + 256 <= bytes; pos += 256) {
            const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
            const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 64));
            const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 128));
            const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 192));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos), v0);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos + 64), v1);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos + 128), v2);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos + 192), v3);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos), v0);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos + 64), v1);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos + 128), v2);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos + 192), v3);
        }
        for (; pos + 64 <= bytes; pos += 64) {
            const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos), v0);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos), v0);
        }
        if (pos + 32 <= bytes) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos), v0);
        }
        return;
    }
    const __m512i vscale = zmm_broadcast_u8(scale);
    size_t pos = 0;
    for (; pos + 256 <= bytes; pos += 256) {
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
        const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 64));
        const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 128));
        const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 192));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos), v0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos + 64), v1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos + 128), v2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos + 192), v3);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos), _mm512_gf2p8mul_epi8(v0, vscale));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos + 64), _mm512_gf2p8mul_epi8(v1, vscale));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos + 128), _mm512_gf2p8mul_epi8(v2, vscale));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos + 192), _mm512_gf2p8mul_epi8(v3, vscale));
    }
    for (; pos + 64 <= bytes; pos += 64) {
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos), v0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos), _mm512_gf2p8mul_epi8(v0, vscale));
    }
    if (pos + 32 <= bytes) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos),
                            _mm256_gf2p8mul_epi8(v0, _mm512_castsi512_si256(vscale)));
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
        for (; pos + 256 <= bytes; pos += 256) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
            const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos + 64));
            const __m512i x2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos + 128));
            const __m512i x3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos + 192));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos));
            const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos + 64));
            const __m512i y2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos + 128));
            const __m512i y3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos + 192));
            store_vec512<DoNt>(dst + pos, _mm512_xor_si512(x0, y0));
            store_vec512<DoNt>(dst + pos + 64, _mm512_xor_si512(x1, y1));
            store_vec512<DoNt>(dst + pos + 128, _mm512_xor_si512(x2, y2));
            store_vec512<DoNt>(dst + pos + 192, _mm512_xor_si512(x3, y3));
        }
        for (; pos + 64 <= bytes; pos += 64) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos));
            store_vec512<DoNt>(dst + pos, _mm512_xor_si512(x0, y0));
        }
        if (pos + 32 <= bytes) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
            store_vec256<DoNt>(dst + pos, _mm256_xor_si256(x0, y0));
        }
        return;
    }
    const __m512i vw = zmm_broadcast_u8(tw);
    size_t pos = 0;
    for (; pos + 256 <= bytes; pos += 256) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
        const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos + 64));
        const __m512i x2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos + 128));
        const __m512i x3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos + 192));
        const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos));
        const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos + 64));
        const __m512i y2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos + 128));
        const __m512i y3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos + 192));
        store_vec512<DoNt>(dst + pos, _mm512_xor_si512(x0, _mm512_gf2p8mul_epi8(y0, vw)));
        store_vec512<DoNt>(dst + pos + 64, _mm512_xor_si512(x1, _mm512_gf2p8mul_epi8(y1, vw)));
        store_vec512<DoNt>(dst + pos + 128, _mm512_xor_si512(x2, _mm512_gf2p8mul_epi8(y2, vw)));
        store_vec512<DoNt>(dst + pos + 192, _mm512_xor_si512(x3, _mm512_gf2p8mul_epi8(y3, vw)));
    }
    for (; pos + 64 <= bytes; pos += 64) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
        const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos));
        store_vec512<DoNt>(dst + pos, _mm512_xor_si512(x0, _mm512_gf2p8mul_epi8(y0, vw)));
    }
    if (pos + 32 <= bytes) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
        store_vec256<DoNt>(dst + pos,
                           _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(y0, _mm512_castsi512_si256(vw))));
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
        for (; pos + 128 <= bytes; pos += 128) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
            const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos + 64));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos));
            const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos + 64));
            store_vec512<DoNt>(dst_x + pos, x0);
            store_vec512<DoNt>(dst_x + pos + 64, x1);
            store_vec512<DoNt>(dst_y + pos, _mm512_xor_si512(x0, y0));
            store_vec512<DoNt>(dst_y + pos + 64, _mm512_xor_si512(x1, y1));
        }
        for (; pos + 64 <= bytes; pos += 64) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos));
            store_vec512<DoNt>(dst_x + pos, x0);
            store_vec512<DoNt>(dst_y + pos, _mm512_xor_si512(x0, y0));
        }
        if (pos + 32 <= bytes) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
            store_vec256<DoNt>(dst_x + pos, x0);
            store_vec256<DoNt>(dst_y + pos, _mm256_xor_si256(x0, y0));
        }
        return;
    }
    if (tw == 1u) {
        size_t pos = 0;
        for (; pos + 128 <= bytes; pos += 128) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
            const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos + 64));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos));
            const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos + 64));
            store_vec512<DoNt>(dst_x + pos, _mm512_xor_si512(x0, y0));
            store_vec512<DoNt>(dst_x + pos + 64, _mm512_xor_si512(x1, y1));
            store_vec512<DoNt>(dst_y + pos, x0);
            store_vec512<DoNt>(dst_y + pos + 64, x1);
        }
        for (; pos + 64 <= bytes; pos += 64) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos));
            store_vec512<DoNt>(dst_x + pos, _mm512_xor_si512(x0, y0));
            store_vec512<DoNt>(dst_y + pos, x0);
        }
        if (pos + 32 <= bytes) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
            store_vec256<DoNt>(dst_x + pos, _mm256_xor_si256(x0, y0));
            store_vec256<DoNt>(dst_y + pos, x0);
        }
        return;
    }
    const __m512i vw = zmm_broadcast_u8(tw);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
        const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos + 64));
        const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos));
        const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos + 64));
        const __m512i p0 = _mm512_gf2p8mul_epi8(y0, vw);
        const __m512i p1 = _mm512_gf2p8mul_epi8(y1, vw);
        store_vec512<DoNt>(dst_x + pos, _mm512_xor_si512(x0, p0));
        store_vec512<DoNt>(dst_x + pos + 64, _mm512_xor_si512(x1, p1));
        store_vec512<DoNt>(dst_y + pos, zmm_xor3(y0, x0, p0));
        store_vec512<DoNt>(dst_y + pos + 64, zmm_xor3(y1, x1, p1));
    }
    for (; pos + 64 <= bytes; pos += 64) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
        const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos));
        const __m512i p0 = _mm512_gf2p8mul_epi8(y0, vw);
        store_vec512<DoNt>(dst_x + pos, _mm512_xor_si512(x0, p0));
        store_vec512<DoNt>(dst_y + pos, zmm_xor3(y0, x0, p0));
    }
    if (pos + 32 <= bytes) {
        const __m256i vw256 = _mm512_castsi512_si256(vw);
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
        const __m256i p0 = _mm256_gf2p8mul_epi8(y0, vw256);
        store_vec256<DoNt>(dst_x + pos, _mm256_xor_si256(x0, p0));
        store_vec256<DoNt>(dst_y + pos, ymm_xor3(y0, x0, p0));
    }
}

// ============================================================================
// Radix-4 Cantor & Decoupled F4 internal helpers (2x-unrolled 128B/iter ZMM)
// ============================================================================

template <bool ZHi>
static CHEETAH_FORCE_INLINE void r4_cantor_fwd_step_512(__m512i& a0,
                                                        __m512i& a1,
                                                        __m512i& a2,
                                                        __m512i& a3,
                                                        __m512i v02,
                                                        __m512i v01,
                                                        __m512i v23) noexcept {
    if constexpr (!ZHi) {
        const __m512i p0 = _mm512_gf2p8mul_epi8(a2, v02);
        const __m512i p1 = _mm512_gf2p8mul_epi8(a3, v02);
        const __m512i n0 = _mm512_xor_si512(a0, p0);
        const __m512i n1 = _mm512_xor_si512(a1, p1);
        a2 = zmm_xor3(a2, a0, p0);
        a3 = zmm_xor3(a3, a1, p1);
        a0 = n0;
        a1 = n1;
    } else {
        a2 = _mm512_xor_si512(a2, a0);
        a3 = _mm512_xor_si512(a3, a1);
    }
    const __m512i q0 = _mm512_gf2p8mul_epi8(a1, v01);
    const __m512i q2 = _mm512_gf2p8mul_epi8(a3, v23);
    const __m512i n0 = _mm512_xor_si512(a0, q0);
    const __m512i n2 = _mm512_xor_si512(a2, q2);
    a1 = zmm_xor3(a1, a0, q0);
    a3 = zmm_xor3(a3, a2, q2);
    a0 = n0;
    a2 = n2;
}

template <bool ZHi>
static CHEETAH_FORCE_INLINE void r4_cantor_fwd_step_256(__m256i& a0,
                                                        __m256i& a1,
                                                        __m256i& a2,
                                                        __m256i& a3,
                                                        __m256i v02,
                                                        __m256i v01,
                                                        __m256i v23) noexcept {
    if constexpr (!ZHi) {
        const __m256i p0 = _mm256_gf2p8mul_epi8(a2, v02);
        const __m256i p1 = _mm256_gf2p8mul_epi8(a3, v02);
        const __m256i n0 = _mm256_xor_si256(a0, p0);
        const __m256i n1 = _mm256_xor_si256(a1, p1);
        a2 = ymm_xor3(a2, a0, p0);
        a3 = ymm_xor3(a3, a1, p1);
        a0 = n0;
        a1 = n1;
    } else {
        a2 = _mm256_xor_si256(a2, a0);
        a3 = _mm256_xor_si256(a3, a1);
    }
    const __m256i q0 = _mm256_gf2p8mul_epi8(a1, v01);
    const __m256i q2 = _mm256_gf2p8mul_epi8(a3, v23);
    const __m256i n0 = _mm256_xor_si256(a0, q0);
    const __m256i n2 = _mm256_xor_si256(a2, q2);
    a1 = ymm_xor3(a1, a0, q0);
    a3 = ymm_xor3(a3, a2, q2);
    a0 = n0;
    a2 = n2;
}

template <bool ZHi>
static CHEETAH_FORCE_INLINE void r4_cantor_inv_step_512(__m512i& a0,
                                                        __m512i& a1,
                                                        __m512i& a2,
                                                        __m512i& a3,
                                                        __m512i v02,
                                                        __m512i v01,
                                                        __m512i v23) noexcept {
    a1 = _mm512_xor_si512(a1, a0);
    a3 = _mm512_xor_si512(a3, a2);
    a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(a1, v01));
    a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(a3, v23));
    a2 = _mm512_xor_si512(a2, a0);
    a3 = _mm512_xor_si512(a3, a1);
    if constexpr (!ZHi) {
        a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(a2, v02));
        a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(a3, v02));
    }
}

template <bool ZHi>
static CHEETAH_FORCE_INLINE void r4_cantor_inv_step_256(__m256i& a0,
                                                        __m256i& a1,
                                                        __m256i& a2,
                                                        __m256i& a3,
                                                        __m256i v02,
                                                        __m256i v01,
                                                        __m256i v23) noexcept {
    a1 = _mm256_xor_si256(a1, a0);
    a3 = _mm256_xor_si256(a3, a2);
    a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(a1, v01));
    a2 = _mm256_xor_si256(a2, _mm256_gf2p8mul_epi8(a3, v23));
    a2 = _mm256_xor_si256(a2, a0);
    a3 = _mm256_xor_si256(a3, a1);
    if constexpr (!ZHi) {
        a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(a2, v02));
        a1 = _mm256_xor_si256(a1, _mm256_gf2p8mul_epi8(a3, v02));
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
    const __m512i v02 = zmm_broadcast_u8(tw02);
    const __m512i v01 = zmm_broadcast_u8(tw01);
    const __m512i v23 = zmm_broadcast_u8(tw23);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos));
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos));
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos));
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos));
        __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos + 64));
        __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos + 64));
        __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos + 64));
        __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos + 64));
        r4_cantor_fwd_step_512<ZHi>(a0, a1, a2, a3, v02, v01, v23);
        r4_cantor_fwd_step_512<ZHi>(b0, b1, b2, b3, v02, v01, v23);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos), a0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos + 64), b0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), a1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos + 64), b1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), a2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos + 64), b2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), a3);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos + 64), b3);
    }
    if (pos + 64 <= bytes) {
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos));
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos));
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos));
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos));
        r4_cantor_fwd_step_512<ZHi>(a0, a1, a2, a3, v02, v01, v23);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos), a0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), a1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), a2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), a3);
        pos += 64;
    }
    if (pos + 32 <= bytes) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        r4_cantor_fwd_step_256<ZHi>(a0, a1, a2, a3,
                                    _mm512_castsi512_si256(v02),
                                    _mm512_castsi512_si256(v01),
                                    _mm512_castsi512_si256(v23));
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
    const __m512i v02 = zmm_broadcast_u8(tw02);
    const __m512i v01 = zmm_broadcast_u8(tw01);
    const __m512i v23 = zmm_broadcast_u8(tw23);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos));
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos));
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos));
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos));
        __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos + 64));
        __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos + 64));
        __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos + 64));
        __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos + 64));
        r4_cantor_inv_step_512<ZHi>(a0, a1, a2, a3, v02, v01, v23);
        r4_cantor_inv_step_512<ZHi>(b0, b1, b2, b3, v02, v01, v23);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos), a0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos + 64), b0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), a1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos + 64), b1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), a2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos + 64), b2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), a3);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos + 64), b3);
    }
    if (pos + 64 <= bytes) {
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos));
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos));
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos));
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos));
        r4_cantor_inv_step_512<ZHi>(a0, a1, a2, a3, v02, v01, v23);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos), a0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), a1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), a2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), a3);
        pos += 64;
    }
    if (pos + 32 <= bytes) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        r4_cantor_inv_step_256<ZHi>(a0, a1, a2, a3,
                                    _mm512_castsi512_si256(v02),
                                    _mm512_castsi512_si256(v01),
                                    _mm512_castsi512_si256(v23));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), a3);
    }
}

CHEETAH_NOINLINE void gf256_r4_f4_zero_fwd_512(uint8_t* __restrict p0,
                                               uint8_t* __restrict p1,
                                               uint8_t* __restrict p2,
                                               uint8_t* __restrict p3,
                                               uint8_t omega,
                                               size_t bytes) noexcept {
    const __m512i vom = zmm_broadcast_u8(omega);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        const __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos));
        const __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos));
        const __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos));
        const __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos));
        const __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos + 64));
        const __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos + 64));
        const __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos + 64));
        const __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos + 64));

        const __m512i sa = _mm512_xor_si512(a1, a3);
        const __m512i sb = _mm512_xor_si512(b1, b3);
        const __m512i wsa = _mm512_gf2p8mul_epi8(sa, vom);
        const __m512i wsb = _mm512_gf2p8mul_epi8(sb, vom);
        const __m512i ya2 = zmm_xor3(a0, a2, wsa);
        const __m512i yb2 = zmm_xor3(b0, b2, wsb);

        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), _mm512_xor_si512(a0, a1));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos + 64), _mm512_xor_si512(b0, b1));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), ya2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos + 64), yb2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), _mm512_xor_si512(ya2, sa));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos + 64), _mm512_xor_si512(yb2, sb));
    }
    if (pos + 64 <= bytes) {
        const __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos));
        const __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos));
        const __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos));
        const __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos));
        const __m512i s = _mm512_xor_si512(a1, a3);
        const __m512i ws = _mm512_gf2p8mul_epi8(s, vom);
        const __m512i y2 = zmm_xor3(a0, a2, ws);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), _mm512_xor_si512(a0, a1));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), y2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), _mm512_xor_si512(y2, s));
        pos += 64;
    }
    if (pos + 32 <= bytes) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        const __m256i s = _mm256_xor_si256(a1, a3);
        const __m256i ws = _mm256_gf2p8mul_epi8(s, _mm512_castsi512_si256(vom));
        const __m256i y2 = ymm_xor3(a0, a2, ws);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), _mm256_xor_si256(a0, a1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), y2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), _mm256_xor_si256(y2, s));
    }
}

CHEETAH_NOINLINE void gf256_r4_f4_zero_inv_512(uint8_t* __restrict p0,
                                               uint8_t* __restrict p1,
                                               uint8_t* __restrict p2,
                                               uint8_t* __restrict p3,
                                               uint8_t omega,
                                               size_t bytes) noexcept {
    const __m512i vom = zmm_broadcast_u8(omega);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        const __m512i y0a = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos));
        const __m512i y1a = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos));
        const __m512i y2a = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos));
        const __m512i y3a = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos));
        const __m512i y0b = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos + 64));
        const __m512i y1b = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos + 64));
        const __m512i y2b = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos + 64));
        const __m512i y3b = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos + 64));

        const __m512i u1a = _mm512_xor_si512(y0a, y1a);
        const __m512i sa = _mm512_xor_si512(y2a, y3a);
        const __m512i wsa = _mm512_gf2p8mul_epi8(sa, vom);
        const __m512i u2a = zmm_xor3(y0a, y2a, wsa);

        const __m512i u1b = _mm512_xor_si512(y0b, y1b);
        const __m512i sb = _mm512_xor_si512(y2b, y3b);
        const __m512i wsb = _mm512_gf2p8mul_epi8(sb, vom);
        const __m512i u2b = zmm_xor3(y0b, y2b, wsb);

        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), u1a);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos + 64), u1b);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), u2a);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos + 64), u2b);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), _mm512_xor_si512(u1a, sa));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos + 64), _mm512_xor_si512(u1b, sb));
    }
    if (pos + 64 <= bytes) {
        const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos));
        const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos));
        const __m512i y2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos));
        const __m512i y3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos));
        const __m512i u1 = _mm512_xor_si512(y0, y1);
        const __m512i s = _mm512_xor_si512(y2, y3);
        const __m512i ws = _mm512_gf2p8mul_epi8(s, vom);
        const __m512i u2 = zmm_xor3(y0, y2, ws);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), u1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), u2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), _mm512_xor_si512(u1, s));
        pos += 64;
    }
    if (pos + 32 <= bytes) {
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        const __m256i u1 = _mm256_xor_si256(y0, y1);
        const __m256i s = _mm256_xor_si256(y2, y3);
        const __m256i ws = _mm256_gf2p8mul_epi8(s, _mm512_castsi512_si256(vom));
        const __m256i u2 = ymm_xor3(y0, y2, ws);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), u1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), u2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), _mm256_xor_si256(u1, s));
    }
}

static CHEETAH_FORCE_INLINE void r4_f4_gen_fwd_step_512(__m512i& a0,
                                                        __m512i& a1,
                                                        __m512i& a2,
                                                        __m512i& a3,
                                                        __m512i vmu,
                                                        __m512i vk2,
                                                        __m512i vk3,
                                                        __m512i vom) noexcept {
    const __m512i m1 = _mm512_gf2p8mul_epi8(a1, vmu);
    const __m512i m2 = _mm512_gf2p8mul_epi8(a2, vk2);
    const __m512i m3 = _mm512_gf2p8mul_epi8(a3, vk2);
    const __m512i m4 = _mm512_gf2p8mul_epi8(a3, vk3);
    const __m512i m5 = _mm512_gf2p8mul_epi8(a3, vmu);

    const __m512i u0 = zmm_xor3(a0, m1, _mm512_xor_si512(m2, m4));
    const __m512i u1 = _mm512_xor_si512(a1, m3);
    const __m512i u2 = _mm512_xor_si512(a2, m5);

    const __m512i s = _mm512_xor_si512(u1, a3);
    const __m512i ws = _mm512_gf2p8mul_epi8(s, vom);
    const __m512i y2 = zmm_xor3(u0, u2, ws);

    a0 = u0;
    a1 = _mm512_xor_si512(u0, u1);
    a2 = y2;
    a3 = _mm512_xor_si512(y2, s);
}

static CHEETAH_FORCE_INLINE void r4_f4_gen_inv_step_512(__m512i& y0,
                                                        __m512i& y1,
                                                        __m512i& y2,
                                                        __m512i& y3,
                                                        __m512i vmu,
                                                        __m512i vk2,
                                                        __m512i vk3,
                                                        __m512i vom) noexcept {
    const __m512i u1 = _mm512_xor_si512(y0, y1);
    const __m512i s = _mm512_xor_si512(y2, y3);
    const __m512i ws = _mm512_gf2p8mul_epi8(s, vom);
    const __m512i u2 = zmm_xor3(y0, y2, ws);
    const __m512i u3 = _mm512_xor_si512(u1, s);

    const __m512i m1 = _mm512_gf2p8mul_epi8(u1, vmu);
    const __m512i m2 = _mm512_gf2p8mul_epi8(u2, vk2);
    const __m512i m3 = _mm512_gf2p8mul_epi8(u3, vk2);
    const __m512i m4 = _mm512_gf2p8mul_epi8(u3, vk3);
    const __m512i m5 = _mm512_gf2p8mul_epi8(u3, vmu);

    y0 = zmm_xor3(y0, m1, _mm512_xor_si512(m2, m4));
    y1 = _mm512_xor_si512(u1, m3);
    y2 = _mm512_xor_si512(u2, m5);
    y3 = u3;
}

CHEETAH_NOINLINE void gf256_r4_f4_gen_fwd_512(uint8_t* __restrict p0,
                                              uint8_t* __restrict p1,
                                              uint8_t* __restrict p2,
                                              uint8_t* __restrict p3,
                                              GF256DecoupledF4Prepared prep,
                                              size_t bytes) noexcept {
    const __m512i vmu = zmm_broadcast_u8(prep.mu0);
    const __m512i vk2 = zmm_broadcast_u8(prep.k2);
    const __m512i vk3 = zmm_broadcast_u8(prep.k3);
    const __m512i vom = zmm_broadcast_u8(prep.omega);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos));
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos));
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos));
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos));
        __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos + 64));
        __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos + 64));
        __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos + 64));
        __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos + 64));
        r4_f4_gen_fwd_step_512(a0, a1, a2, a3, vmu, vk2, vk3, vom);
        r4_f4_gen_fwd_step_512(b0, b1, b2, b3, vmu, vk2, vk3, vom);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos), a0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos + 64), b0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), a1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos + 64), b1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), a2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos + 64), b2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), a3);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos + 64), b3);
    }
    if (pos + 64 <= bytes) {
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos));
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos));
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos));
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos));
        r4_f4_gen_fwd_step_512(a0, a1, a2, a3, vmu, vk2, vk3, vom);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos), a0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), a1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), a2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), a3);
        pos += 64;
    }
    if (pos + 32 <= bytes) {
        const __m256i vmu256 = _mm512_castsi512_si256(vmu);
        const __m256i vk2_256 = _mm512_castsi512_si256(vk2);
        const __m256i vk3_256 = _mm512_castsi512_si256(vk3);
        const __m256i vom256 = _mm512_castsi512_si256(vom);
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        const __m256i m1 = _mm256_gf2p8mul_epi8(a1, vmu256);
        const __m256i m2 = _mm256_gf2p8mul_epi8(a2, vk2_256);
        const __m256i m3 = _mm256_gf2p8mul_epi8(a3, vk2_256);
        const __m256i m4 = _mm256_gf2p8mul_epi8(a3, vk3_256);
        const __m256i m5 = _mm256_gf2p8mul_epi8(a3, vmu256);
        const __m256i u0 = ymm_xor3(a0, m1, _mm256_xor_si256(m2, m4));
        const __m256i u1 = _mm256_xor_si256(a1, m3);
        const __m256i u2 = _mm256_xor_si256(a2, m5);
        const __m256i s = _mm256_xor_si256(u1, a3);
        const __m256i ws = _mm256_gf2p8mul_epi8(s, vom256);
        const __m256i y2 = ymm_xor3(u0, u2, ws);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos), u0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), _mm256_xor_si256(u0, u1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), y2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), _mm256_xor_si256(y2, s));
    }
}

CHEETAH_NOINLINE void gf256_r4_f4_gen_inv_512(uint8_t* __restrict p0,
                                              uint8_t* __restrict p1,
                                              uint8_t* __restrict p2,
                                              uint8_t* __restrict p3,
                                              GF256DecoupledF4Prepared prep,
                                              size_t bytes) noexcept {
    const __m512i vmu = zmm_broadcast_u8(prep.mu0);
    const __m512i vk2 = zmm_broadcast_u8(prep.k2);
    const __m512i vk3 = zmm_broadcast_u8(prep.k3);
    const __m512i vom = zmm_broadcast_u8(prep.omega);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        __m512i y0a = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos));
        __m512i y1a = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos));
        __m512i y2a = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos));
        __m512i y3a = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos));
        __m512i y0b = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos + 64));
        __m512i y1b = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos + 64));
        __m512i y2b = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos + 64));
        __m512i y3b = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos + 64));
        r4_f4_gen_inv_step_512(y0a, y1a, y2a, y3a, vmu, vk2, vk3, vom);
        r4_f4_gen_inv_step_512(y0b, y1b, y2b, y3b, vmu, vk2, vk3, vom);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos), y0a);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos + 64), y0b);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), y1a);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos + 64), y1b);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), y2a);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos + 64), y2b);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), y3a);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos + 64), y3b);
    }
    if (pos + 64 <= bytes) {
        __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos));
        __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos));
        __m512i y2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos));
        __m512i y3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos));
        r4_f4_gen_inv_step_512(y0, y1, y2, y3, vmu, vk2, vk3, vom);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos), y0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), y1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), y2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), y3);
        pos += 64;
    }
    if (pos + 32 <= bytes) {
        const __m256i vmu256 = _mm512_castsi512_si256(vmu);
        const __m256i vk2_256 = _mm512_castsi512_si256(vk2);
        const __m256i vk3_256 = _mm512_castsi512_si256(vk3);
        const __m256i vom256 = _mm512_castsi512_si256(vom);
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        const __m256i u1 = _mm256_xor_si256(y0, y1);
        const __m256i s = _mm256_xor_si256(y2, y3);
        const __m256i ws = _mm256_gf2p8mul_epi8(s, vom256);
        const __m256i u2 = ymm_xor3(y0, y2, ws);
        const __m256i u3 = _mm256_xor_si256(u1, s);
        const __m256i m1 = _mm256_gf2p8mul_epi8(u1, vmu256);
        const __m256i m2 = _mm256_gf2p8mul_epi8(u2, vk2_256);
        const __m256i m3 = _mm256_gf2p8mul_epi8(u3, vk2_256);
        const __m256i m4 = _mm256_gf2p8mul_epi8(u3, vk3_256);
        const __m256i m5 = _mm256_gf2p8mul_epi8(u3, vmu256);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos), ymm_xor3(y0, m1, _mm256_xor_si256(m2, m4)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), _mm256_xor_si256(u1, m3));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), _mm256_xor_si256(u2, m5));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), u3);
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
    const __m512i v02 = zmm_broadcast_u8(tw02);
    const __m512i v01 = zmm_broadcast_u8(tw01);
    const __m512i v23 = zmm_broadcast_u8(tw23);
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
                lanes[k] = FusedSrcLane{kZeroVec128, size_t(0)};
            }
        }
    }

    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        __m512i a0, a1, a2, a3, b0, b1, b2, b3;
        if constexpr (AllValid) {
            a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + pos));
            b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + pos + 64));
            a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1 + pos));
            b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1 + pos + 64));
            a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s2 + pos));
            b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s2 + pos + 64));
            a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s3 + pos));
            b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s3 + pos + 64));
        } else {
            const uint8_t* q0 = lanes[0].base + (pos & lanes[0].idx_mask);
            const uint8_t* q1 = lanes[1].base + (pos & lanes[1].idx_mask);
            const uint8_t* q2 = lanes[2].base + (pos & lanes[2].idx_mask);
            const uint8_t* q3 = lanes[3].base + (pos & lanes[3].idx_mask);
            a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q0));
            b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q0 + 64));
            a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q1));
            b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q1 + 64));
            a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q2));
            b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q2 + 64));
            a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q3));
            b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q3 + 64));
        }
        r4_cantor_inv_step_512<ZHi>(a0, a1, a2, a3, v02, v01, v23);
        r4_cantor_inv_step_512<ZHi>(b0, b1, b2, b3, v02, v01, v23);
        if constexpr (XorAcc) {
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos),
                                _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos)), a0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos + 64),
                                _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos + 64)), b0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos),
                                _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos)), a1));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos + 64),
                                _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos + 64)), b1));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos),
                                _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos)), a2));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos + 64),
                                _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos + 64)), b2));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos),
                                _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos)), a3));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos + 64),
                                _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos + 64)), b3));
        } else {
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos), a0);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos + 64), b0);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), a1);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos + 64), b1);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), a2);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos + 64), b2);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), a3);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos + 64), b3);
        }
    }
    if (pos + 64 <= bytes) {
        __m512i a0, a1, a2, a3;
        if constexpr (AllValid) {
            a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + pos));
            a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1 + pos));
            a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s2 + pos));
            a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s3 + pos));
        } else {
            a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[0].base + (pos & lanes[0].idx_mask)));
            a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[1].base + (pos & lanes[1].idx_mask)));
            a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[2].base + (pos & lanes[2].idx_mask)));
            a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[3].base + (pos & lanes[3].idx_mask)));
        }
        r4_cantor_inv_step_512<ZHi>(a0, a1, a2, a3, v02, v01, v23);
        if constexpr (XorAcc) {
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos),
                                _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos)), a0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos),
                                _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos)), a1));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos),
                                _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos)), a2));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos),
                                _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos)), a3));
        } else {
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos), a0);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), a1);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), a2);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), a3);
        }
        pos += 64;
    }
    if (pos + 32 <= bytes) {
        __m256i a0, a1, a2, a3;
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
        r4_cantor_inv_step_256<ZHi>(a0, a1, a2, a3,
                                    _mm512_castsi512_si256(v02),
                                    _mm512_castsi512_si256(v01),
                                    _mm512_castsi512_si256(v23));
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
    const __m512i v02 = zmm_broadcast_u8(tw02);
    const __m512i v01 = zmm_broadcast_u8(tw01);
    const __m512i v23 = zmm_broadcast_u8(tw23);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + pos));
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1 + pos));
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s2 + pos));
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s3 + pos));
        __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + pos + 64));
        __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1 + pos + 64));
        __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s2 + pos + 64));
        __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s3 + pos + 64));
        r4_cantor_inv_step_512<ZHi>(a0, a1, a2, a3, v02, v01, v23);
        r4_cantor_inv_step_512<ZHi>(b0, b1, b2, b3, v02, v01, v23);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d0 + pos),
                            _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(d0 + pos)), a0));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d0 + pos + 64),
                            _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(d0 + pos + 64)), b0));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d1 + pos),
                            _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(d1 + pos)), a1));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d1 + pos + 64),
                            _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(d1 + pos + 64)), b1));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d2 + pos),
                            _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(d2 + pos)), a2));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d2 + pos + 64),
                            _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(d2 + pos + 64)), b2));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d3 + pos),
                            _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(d3 + pos)), a3));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d3 + pos + 64),
                            _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(d3 + pos + 64)), b3));
    }
    if (pos + 64 <= bytes) {
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + pos));
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1 + pos));
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s2 + pos));
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s3 + pos));
        r4_cantor_inv_step_512<ZHi>(a0, a1, a2, a3, v02, v01, v23);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d0 + pos),
                            _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(d0 + pos)), a0));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d1 + pos),
                            _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(d1 + pos)), a1));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d2 + pos),
                            _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(d2 + pos)), a2));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d3 + pos),
                            _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(d3 + pos)), a3));
        pos += 64;
    }
    if (pos + 32 <= bytes) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + pos));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + pos));
        r4_cantor_inv_step_256<ZHi>(a0, a1, a2, a3,
                                    _mm512_castsi512_si256(v02),
                                    _mm512_castsi512_si256(v01),
                                    _mm512_castsi512_si256(v23));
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
    const __m512i v02 = zmm_broadcast_u8(tw02);
    const __m512i v01 = zmm_broadcast_u8(tw01);
    const __m512i v23 = zmm_broadcast_u8(tw23);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + pos));
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1 + pos));
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s2 + pos));
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s3 + pos));
        __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + pos + 64));
        __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1 + pos + 64));
        __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s2 + pos + 64));
        __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s3 + pos + 64));
        r4_cantor_fwd_step_512<ZHi>(a0, a1, a2, a3, v02, v01, v23);
        r4_cantor_fwd_step_512<ZHi>(b0, b1, b2, b3, v02, v01, v23);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d0 + pos), a0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d0 + pos + 64), b0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d1 + pos), a1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d1 + pos + 64), b1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d2 + pos), a2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d2 + pos + 64), b2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d3 + pos), a3);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d3 + pos + 64), b3);
    }
    if (pos + 64 <= bytes) {
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + pos));
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1 + pos));
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s2 + pos));
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s3 + pos));
        r4_cantor_fwd_step_512<ZHi>(a0, a1, a2, a3, v02, v01, v23);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d0 + pos), a0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d1 + pos), a1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d2 + pos), a2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d3 + pos), a3);
        pos += 64;
    }
    if (pos + 32 <= bytes) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + pos));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + pos));
        r4_cantor_fwd_step_256<ZHi>(a0, a1, a2, a3,
                                    _mm512_castsi512_si256(v02),
                                    _mm512_castsi512_si256(v01),
                                    _mm512_castsi512_si256(v23));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + pos), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + pos), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + pos), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + pos), a3);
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
    const __m512i v02 = zmm_broadcast_u8(tw02);
    const __m512i v01 = zmm_broadcast_u8(tw01);
    const __m512i v23 = zmm_broadcast_u8(tw23);
    size_t pos = 0;

    for (; pos + 128 <= bytes; pos += 128) {
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + pos));
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1 + pos));
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s2 + pos));
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s3 + pos));
        __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + pos + 64));
        __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1 + pos + 64));
        __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s2 + pos + 64));
        __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s3 + pos + 64));

        if constexpr (!ZHi) {
            const __m512i p0a = _mm512_gf2p8mul_epi8(a2, v02);
            const __m512i p1a = _mm512_gf2p8mul_epi8(a3, v02);
            const __m512i n0a = _mm512_xor_si512(a0, p0a);
            const __m512i n1a = _mm512_xor_si512(a1, p1a);
            a2 = zmm_xor3(a2, a0, p0a);
            a3 = zmm_xor3(a3, a1, p1a);
            a0 = n0a;
            a1 = n1a;

            const __m512i p0b = _mm512_gf2p8mul_epi8(b2, v02);
            const __m512i p1b = _mm512_gf2p8mul_epi8(b3, v02);
            const __m512i n0b = _mm512_xor_si512(b0, p0b);
            const __m512i n1b = _mm512_xor_si512(b1, p1b);
            b2 = zmm_xor3(b2, b0, p0b);
            b3 = zmm_xor3(b3, b1, p1b);
            b0 = n0b;
            b1 = n1b;
        } else {
            a2 = _mm512_xor_si512(a2, a0);
            a3 = _mm512_xor_si512(a3, a1);
            b2 = _mm512_xor_si512(b2, b0);
            b3 = _mm512_xor_si512(b3, b1);
        }

        if constexpr (AllOut) {
            const __m512i q0a = _mm512_gf2p8mul_epi8(a1, v01);
            const __m512i q0b = _mm512_gf2p8mul_epi8(b1, v01);
            store_vec512<DoNt>(d0 + pos, _mm512_xor_si512(a0, q0a));
            store_vec512<DoNt>(d0 + pos + 64, _mm512_xor_si512(b0, q0b));
            store_vec512<DoNt>(d1 + pos, zmm_xor3(a1, a0, q0a));
            store_vec512<DoNt>(d1 + pos + 64, zmm_xor3(b1, b0, q0b));

            const __m512i q2a = _mm512_gf2p8mul_epi8(a3, v23);
            const __m512i q2b = _mm512_gf2p8mul_epi8(b3, v23);
            store_vec512<DoNt>(d2 + pos, _mm512_xor_si512(a2, q2a));
            store_vec512<DoNt>(d2 + pos + 64, _mm512_xor_si512(b2, q2b));
            store_vec512<DoNt>(d3 + pos, zmm_xor3(a3, a2, q2a));
            store_vec512<DoNt>(d3 + pos + 64, zmm_xor3(b3, b2, q2b));
        } else {
            if (dst_mask & 0x03u) {
                const __m512i q0a = _mm512_gf2p8mul_epi8(a1, v01);
                const __m512i q0b = _mm512_gf2p8mul_epi8(b1, v01);
                if (dst_mask & 0x01u) {
                    store_vec512<DoNt>(d0 + pos, _mm512_xor_si512(a0, q0a));
                    store_vec512<DoNt>(d0 + pos + 64, _mm512_xor_si512(b0, q0b));
                }
                if (dst_mask & 0x02u) {
                    store_vec512<DoNt>(d1 + pos, zmm_xor3(a1, a0, q0a));
                    store_vec512<DoNt>(d1 + pos + 64, zmm_xor3(b1, b0, q0b));
                }
            }
            if (dst_mask & 0x0Cu) {
                const __m512i q2a = _mm512_gf2p8mul_epi8(a3, v23);
                const __m512i q2b = _mm512_gf2p8mul_epi8(b3, v23);
                if (dst_mask & 0x04u) {
                    store_vec512<DoNt>(d2 + pos, _mm512_xor_si512(a2, q2a));
                    store_vec512<DoNt>(d2 + pos + 64, _mm512_xor_si512(b2, q2b));
                }
                if (dst_mask & 0x08u) {
                    store_vec512<DoNt>(d3 + pos, zmm_xor3(a3, a2, q2a));
                    store_vec512<DoNt>(d3 + pos + 64, zmm_xor3(b3, b2, q2b));
                }
            }
        }
    }

    if (pos + 64 <= bytes) {
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + pos));
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1 + pos));
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s2 + pos));
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s3 + pos));
        if constexpr (!ZHi) {
            const __m512i p0 = _mm512_gf2p8mul_epi8(a2, v02);
            const __m512i p1 = _mm512_gf2p8mul_epi8(a3, v02);
            const __m512i n0 = _mm512_xor_si512(a0, p0);
            const __m512i n1 = _mm512_xor_si512(a1, p1);
            a2 = zmm_xor3(a2, a0, p0);
            a3 = zmm_xor3(a3, a1, p1);
            a0 = n0;
            a1 = n1;
        } else {
            a2 = _mm512_xor_si512(a2, a0);
            a3 = _mm512_xor_si512(a3, a1);
        }
        if constexpr (AllOut) {
            const __m512i q0 = _mm512_gf2p8mul_epi8(a1, v01);
            const __m512i q2 = _mm512_gf2p8mul_epi8(a3, v23);
            store_vec512<DoNt>(d0 + pos, _mm512_xor_si512(a0, q0));
            store_vec512<DoNt>(d1 + pos, zmm_xor3(a1, a0, q0));
            store_vec512<DoNt>(d2 + pos, _mm512_xor_si512(a2, q2));
            store_vec512<DoNt>(d3 + pos, zmm_xor3(a3, a2, q2));
        } else {
            if (dst_mask & 0x03u) {
                const __m512i q0 = _mm512_gf2p8mul_epi8(a1, v01);
                if (dst_mask & 0x01u) store_vec512<DoNt>(d0 + pos, _mm512_xor_si512(a0, q0));
                if (dst_mask & 0x02u) store_vec512<DoNt>(d1 + pos, zmm_xor3(a1, a0, q0));
            }
            if (dst_mask & 0x0Cu) {
                const __m512i q2 = _mm512_gf2p8mul_epi8(a3, v23);
                if (dst_mask & 0x04u) store_vec512<DoNt>(d2 + pos, _mm512_xor_si512(a2, q2));
                if (dst_mask & 0x08u) store_vec512<DoNt>(d3 + pos, zmm_xor3(a3, a2, q2));
            }
        }
        pos += 64;
    }

    if (pos + 32 <= bytes) {
        const __m256i v02_256 = _mm512_castsi512_si256(v02);
        const __m256i v01_256 = _mm512_castsi512_si256(v01);
        const __m256i v23_256 = _mm512_castsi512_si256(v23);
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + pos));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + pos));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + pos));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + pos));
        if constexpr (!ZHi) {
            a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(a2, v02_256));
            a1 = _mm256_xor_si256(a1, _mm256_gf2p8mul_epi8(a3, v02_256));
        }
        a2 = _mm256_xor_si256(a2, a0);
        a3 = _mm256_xor_si256(a3, a1);
        if constexpr (AllOut) {
            const __m256i q0 = _mm256_gf2p8mul_epi8(a1, v01_256);
            const __m256i q2 = _mm256_gf2p8mul_epi8(a3, v23_256);
            store_vec256<DoNt>(d0 + pos, _mm256_xor_si256(a0, q0));
            store_vec256<DoNt>(d1 + pos, ymm_xor3(a1, a0, q0));
            store_vec256<DoNt>(d2 + pos, _mm256_xor_si256(a2, q2));
            store_vec256<DoNt>(d3 + pos, ymm_xor3(a3, a2, q2));
        } else {
            if (dst_mask & 0x03u) {
                const __m256i q0 = _mm256_gf2p8mul_epi8(a1, v01_256);
                if (dst_mask & 0x01u) store_vec256<DoNt>(d0 + pos, _mm256_xor_si256(a0, q0));
                if (dst_mask & 0x02u) store_vec256<DoNt>(d1 + pos, ymm_xor3(a1, a0, q0));
            }
            if (dst_mask & 0x0Cu) {
                const __m256i q2 = _mm256_gf2p8mul_epi8(a3, v23_256);
                if (dst_mask & 0x04u) store_vec256<DoNt>(d2 + pos, _mm256_xor_si256(a2, q2));
                if (dst_mask & 0x08u) store_vec256<DoNt>(d3 + pos, ymm_xor3(a3, a2, q2));
            }
        }
    }
}

// ============================================================================
// Radix-8 internal helpers (2x-unrolled 128B/iter: 16 row + 7 twiddle = 23/32 ZMMs)
// ============================================================================

template <bool ZHi>
static CHEETAH_FORCE_INLINE void r8_fwd_stage12_512(__m512i& d0,
                                                    __m512i& d1,
                                                    __m512i& d2,
                                                    __m512i& d3,
                                                    __m512i& d4,
                                                    __m512i& d5,
                                                    __m512i& d6,
                                                    __m512i& d7,
                                                    __m512i vhi,
                                                    __m512i vm0,
                                                    __m512i vm1) noexcept {
    if constexpr (!ZHi) {
        d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d4, vhi));
        d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d5, vhi));
        d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d6, vhi));
        d3 = _mm512_xor_si512(d3, _mm512_gf2p8mul_epi8(d7, vhi));
    }
    d4 = _mm512_xor_si512(d4, d0);
    d5 = _mm512_xor_si512(d5, d1);
    d6 = _mm512_xor_si512(d6, d2);
    d7 = _mm512_xor_si512(d7, d3);

    d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d2, vm0));
    d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d3, vm0));
    d4 = _mm512_xor_si512(d4, _mm512_gf2p8mul_epi8(d6, vm1));
    d5 = _mm512_xor_si512(d5, _mm512_gf2p8mul_epi8(d7, vm1));
    d2 = _mm512_xor_si512(d2, d0);
    d3 = _mm512_xor_si512(d3, d1);
    d6 = _mm512_xor_si512(d6, d4);
    d7 = _mm512_xor_si512(d7, d5);
}

static CHEETAH_FORCE_INLINE void r8_fwd_stage3_half_512(__m512i& d0,
                                                        __m512i& d1,
                                                        __m512i& d2,
                                                        __m512i& d3,
                                                        __m512i vl0,
                                                        __m512i vl1) noexcept {
    d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d1, vl0));
    d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d3, vl1));
    d1 = _mm512_xor_si512(d1, d0);
    d3 = _mm512_xor_si512(d3, d2);
}

template <bool ZHi>
static CHEETAH_FORCE_INLINE void r8_fwd_stage12_256(__m256i& d0,
                                                    __m256i& d1,
                                                    __m256i& d2,
                                                    __m256i& d3,
                                                    __m256i& d4,
                                                    __m256i& d5,
                                                    __m256i& d6,
                                                    __m256i& d7,
                                                    __m256i vhi,
                                                    __m256i vm0,
                                                    __m256i vm1) noexcept {
    if constexpr (!ZHi) {
        d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d4, vhi));
        d1 = _mm256_xor_si256(d1, _mm256_gf2p8mul_epi8(d5, vhi));
        d2 = _mm256_xor_si256(d2, _mm256_gf2p8mul_epi8(d6, vhi));
        d3 = _mm256_xor_si256(d3, _mm256_gf2p8mul_epi8(d7, vhi));
    }
    d4 = _mm256_xor_si256(d4, d0);
    d5 = _mm256_xor_si256(d5, d1);
    d6 = _mm256_xor_si256(d6, d2);
    d7 = _mm256_xor_si256(d7, d3);

    d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d2, vm0));
    d1 = _mm256_xor_si256(d1, _mm256_gf2p8mul_epi8(d3, vm0));
    d4 = _mm256_xor_si256(d4, _mm256_gf2p8mul_epi8(d6, vm1));
    d5 = _mm256_xor_si256(d5, _mm256_gf2p8mul_epi8(d7, vm1));
    d2 = _mm256_xor_si256(d2, d0);
    d3 = _mm256_xor_si256(d3, d1);
    d6 = _mm256_xor_si256(d6, d4);
    d7 = _mm256_xor_si256(d7, d5);
}

static CHEETAH_FORCE_INLINE void r8_fwd_stage3_half_256(__m256i& d0,
                                                        __m256i& d1,
                                                        __m256i& d2,
                                                        __m256i& d3,
                                                        __m256i vl0,
                                                        __m256i vl1) noexcept {
    d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d1, vl0));
    d2 = _mm256_xor_si256(d2, _mm256_gf2p8mul_epi8(d3, vl1));
    d1 = _mm256_xor_si256(d1, d0);
    d3 = _mm256_xor_si256(d3, d2);
}

template <bool ZHi>
static CHEETAH_FORCE_INLINE void r8_inv_body_512(__m512i& d0,
                                                 __m512i& d1,
                                                 __m512i& d2,
                                                 __m512i& d3,
                                                 __m512i& d4,
                                                 __m512i& d5,
                                                 __m512i& d6,
                                                 __m512i& d7,
                                                 __m512i vhi,
                                                 __m512i vm0,
                                                 __m512i vm1,
                                                 __m512i vl0,
                                                 __m512i vl1,
                                                 __m512i vl2,
                                                 __m512i vl3) noexcept {
    d1 = _mm512_xor_si512(d1, d0);
    d3 = _mm512_xor_si512(d3, d2);
    d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d1, vl0));
    d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d3, vl1));

    d5 = _mm512_xor_si512(d5, d4);
    d7 = _mm512_xor_si512(d7, d6);
    d4 = _mm512_xor_si512(d4, _mm512_gf2p8mul_epi8(d5, vl2));
    d6 = _mm512_xor_si512(d6, _mm512_gf2p8mul_epi8(d7, vl3));

    d2 = _mm512_xor_si512(d2, d0);
    d3 = _mm512_xor_si512(d3, d1);
    d6 = _mm512_xor_si512(d6, d4);
    d7 = _mm512_xor_si512(d7, d5);
    d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d2, vm0));
    d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d3, vm0));
    d4 = _mm512_xor_si512(d4, _mm512_gf2p8mul_epi8(d6, vm1));
    d5 = _mm512_xor_si512(d5, _mm512_gf2p8mul_epi8(d7, vm1));

    d4 = _mm512_xor_si512(d4, d0);
    d5 = _mm512_xor_si512(d5, d1);
    d6 = _mm512_xor_si512(d6, d2);
    d7 = _mm512_xor_si512(d7, d3);
    if constexpr (!ZHi) {
        d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d4, vhi));
        d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d5, vhi));
        d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d6, vhi));
        d3 = _mm512_xor_si512(d3, _mm512_gf2p8mul_epi8(d7, vhi));
    }
}

template <bool ZHi>
static CHEETAH_FORCE_INLINE void r8_inv_body_256(__m256i& d0,
                                                 __m256i& d1,
                                                 __m256i& d2,
                                                 __m256i& d3,
                                                 __m256i& d4,
                                                 __m256i& d5,
                                                 __m256i& d6,
                                                 __m256i& d7,
                                                 __m256i vhi,
                                                 __m256i vm0,
                                                 __m256i vm1,
                                                 __m256i vl0,
                                                 __m256i vl1,
                                                 __m256i vl2,
                                                 __m256i vl3) noexcept {
    d1 = _mm256_xor_si256(d1, d0);
    d3 = _mm256_xor_si256(d3, d2);
    d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d1, vl0));
    d2 = _mm256_xor_si256(d2, _mm256_gf2p8mul_epi8(d3, vl1));

    d5 = _mm256_xor_si256(d5, d4);
    d7 = _mm256_xor_si256(d7, d6);
    d4 = _mm256_xor_si256(d4, _mm256_gf2p8mul_epi8(d5, vl2));
    d6 = _mm256_xor_si256(d6, _mm256_gf2p8mul_epi8(d7, vl3));

    d2 = _mm256_xor_si256(d2, d0);
    d3 = _mm256_xor_si256(d3, d1);
    d6 = _mm256_xor_si256(d6, d4);
    d7 = _mm256_xor_si256(d7, d5);
    d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d2, vm0));
    d1 = _mm256_xor_si256(d1, _mm256_gf2p8mul_epi8(d3, vm0));
    d4 = _mm256_xor_si256(d4, _mm256_gf2p8mul_epi8(d6, vm1));
    d5 = _mm256_xor_si256(d5, _mm256_gf2p8mul_epi8(d7, vm1));

    d4 = _mm256_xor_si256(d4, d0);
    d5 = _mm256_xor_si256(d5, d1);
    d6 = _mm256_xor_si256(d6, d2);
    d7 = _mm256_xor_si256(d7, d3);
    if constexpr (!ZHi) {
        d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d4, vhi));
        d1 = _mm256_xor_si256(d1, _mm256_gf2p8mul_epi8(d5, vhi));
        d2 = _mm256_xor_si256(d2, _mm256_gf2p8mul_epi8(d6, vhi));
        d3 = _mm256_xor_si256(d3, _mm256_gf2p8mul_epi8(d7, vhi));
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

    const __m512i vhi = ZHi ? _mm512_setzero_si512() : zmm_broadcast_u8(tw7[0]);
    const __m512i vm0 = zmm_broadcast_u8(tw7[1]);
    const __m512i vm1 = zmm_broadcast_u8(tw7[2]);
    const __m512i vl0 = zmm_broadcast_u8(tw7[3]);
    const __m512i vl1 = zmm_broadcast_u8(tw7[4]);
    const __m512i vl2 = zmm_broadcast_u8(tw7[5]);
    const __m512i vl3 = zmm_broadcast_u8(tw7[6]);

    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos));
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos));
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos));
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos));
        __m512i a4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p4 + pos));
        __m512i a5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p5 + pos));
        __m512i a6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p6 + pos));
        __m512i a7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p7 + pos));

        __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos + 64));
        __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos + 64));
        __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos + 64));
        __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos + 64));
        __m512i b4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p4 + pos + 64));
        __m512i b5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p5 + pos + 64));
        __m512i b6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p6 + pos + 64));
        __m512i b7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p7 + pos + 64));

        r8_fwd_stage12_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1);
        r8_fwd_stage12_512<ZHi>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1);

        r8_fwd_stage3_half_512(a0, a1, a2, a3, vl0, vl1);
        r8_fwd_stage3_half_512(b0, b1, b2, b3, vl0, vl1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos), a0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos + 64), b0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), a1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos + 64), b1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), a2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos + 64), b2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), a3);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos + 64), b3);

        r8_fwd_stage3_half_512(a4, a5, a6, a7, vl2, vl3);
        r8_fwd_stage3_half_512(b4, b5, b6, b7, vl2, vl3);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p4 + pos), a4);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p4 + pos + 64), b4);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p5 + pos), a5);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p5 + pos + 64), b5);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p6 + pos), a6);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p6 + pos + 64), b6);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p7 + pos), a7);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p7 + pos + 64), b7);
    }

    if (pos + 64 <= bytes) {
        __m512i d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos));
        __m512i d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos));
        __m512i d2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos));
        __m512i d3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos));
        __m512i d4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p4 + pos));
        __m512i d5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p5 + pos));
        __m512i d6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p6 + pos));
        __m512i d7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p7 + pos));
        r8_fwd_stage12_512<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7, vhi, vm0, vm1);
        r8_fwd_stage3_half_512(d0, d1, d2, d3, vl0, vl1);
        r8_fwd_stage3_half_512(d4, d5, d6, d7, vl2, vl3);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos), d0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), d1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), d2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), d3);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p4 + pos), d4);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p5 + pos), d5);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p6 + pos), d6);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p7 + pos), d7);
        pos += 64;
    }

    if (pos + 32 <= bytes) {
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p4 + pos));
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p5 + pos));
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p6 + pos));
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p7 + pos));
        r8_fwd_stage12_256<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7,
                                _mm512_castsi512_si256(vhi),
                                _mm512_castsi512_si256(vm0),
                                _mm512_castsi512_si256(vm1));
        r8_fwd_stage3_half_256(d0, d1, d2, d3, _mm512_castsi512_si256(vl0), _mm512_castsi512_si256(vl1));
        r8_fwd_stage3_half_256(d4, d5, d6, d7, _mm512_castsi512_si256(vl2), _mm512_castsi512_si256(vl3));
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

    const __m512i vhi = ZHi ? _mm512_setzero_si512() : zmm_broadcast_u8(tw7[0]);
    const __m512i vm0 = zmm_broadcast_u8(tw7[1]);
    const __m512i vm1 = zmm_broadcast_u8(tw7[2]);
    const __m512i vl0 = zmm_broadcast_u8(tw7[3]);
    const __m512i vl1 = zmm_broadcast_u8(tw7[4]);
    const __m512i vl2 = zmm_broadcast_u8(tw7[5]);
    const __m512i vl3 = zmm_broadcast_u8(tw7[6]);

    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos));
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos));
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos));
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos));
        __m512i a4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p4 + pos));
        __m512i a5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p5 + pos));
        __m512i a6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p6 + pos));
        __m512i a7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p7 + pos));

        __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos + 64));
        __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos + 64));
        __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos + 64));
        __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos + 64));
        __m512i b4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p4 + pos + 64));
        __m512i b5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p5 + pos + 64));
        __m512i b6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p6 + pos + 64));
        __m512i b7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p7 + pos + 64));

        r8_inv_body_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
        r8_inv_body_512<ZHi>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);

        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos), a0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos + 64), b0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), a1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos + 64), b1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), a2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos + 64), b2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), a3);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos + 64), b3);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p4 + pos), a4);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p4 + pos + 64), b4);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p5 + pos), a5);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p5 + pos + 64), b5);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p6 + pos), a6);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p6 + pos + 64), b6);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p7 + pos), a7);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p7 + pos + 64), b7);
    }

    if (pos + 64 <= bytes) {
        __m512i d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos));
        __m512i d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos));
        __m512i d2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos));
        __m512i d3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos));
        __m512i d4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p4 + pos));
        __m512i d5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p5 + pos));
        __m512i d6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p6 + pos));
        __m512i d7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p7 + pos));
        r8_inv_body_512<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos), d0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), d1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), d2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), d3);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p4 + pos), d4);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p5 + pos), d5);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p6 + pos), d6);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p7 + pos), d7);
        pos += 64;
    }

    if (pos + 32 <= bytes) {
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p4 + pos));
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p5 + pos));
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p6 + pos));
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p7 + pos));
        r8_inv_body_256<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7,
                             _mm512_castsi512_si256(vhi),
                             _mm512_castsi512_si256(vm0),
                             _mm512_castsi512_si256(vm1),
                             _mm512_castsi512_si256(vl0),
                             _mm512_castsi512_si256(vl1),
                             _mm512_castsi512_si256(vl2),
                             _mm512_castsi512_si256(vl3));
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

template <bool ZHi, bool AllValid, bool XorAcc, bool ColdPf = false>
CHEETAH_NOINLINE void gf256_r8_inv_from_ptrs_t(uint8_t* __restrict dst_base,
                                               size_t dst_row_step,
                                               const uint8_t* const* __restrict src_ptrs,
                                               size_t src_off,
                                               const uint8_t* __restrict tw7,
                                               size_t bytes,
                                               uint8_t /*valid_mask*/ = 0xFFu) noexcept {
    FusedSrcLane lanes[8] = {};
    if constexpr (!AllValid) {
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (src_ptrs[k] != nullptr) {
                lanes[k] = FusedSrcLane{src_ptrs[k] + src_off, ~size_t(0)};
            } else {
                lanes[k] = FusedSrcLane{kZeroVec128, size_t(0)};
            }
        }
    }

    const __m512i vhi = ZHi ? _mm512_setzero_si512() : zmm_broadcast_u8(tw7[0]);
    const __m512i vm0 = zmm_broadcast_u8(tw7[1]);
    const __m512i vm1 = zmm_broadcast_u8(tw7[2]);
    const __m512i vl0 = zmm_broadcast_u8(tw7[3]);
    const __m512i vl1 = zmm_broadcast_u8(tw7[4]);
    const __m512i vl2 = zmm_broadcast_u8(tw7[5]);
    const __m512i vl3 = zmm_broadcast_u8(tw7[6]);

    size_t pos = 0;
    if constexpr (AllValid && ColdPf) {
        for (; pos + 576 <= bytes; pos += 64) {
            const size_t spos = src_off + pos;
            const uint8_t* s;
            __m512i d0, d1, d2, d3, d4, d5, d6, d7;
            s = src_ptrs[0] + spos; _mm_prefetch(reinterpret_cast<const char*>(s + 512), _MM_HINT_NTA); d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));
            s = src_ptrs[1] + spos; _mm_prefetch(reinterpret_cast<const char*>(s + 512), _MM_HINT_NTA); d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));
            s = src_ptrs[2] + spos; _mm_prefetch(reinterpret_cast<const char*>(s + 512), _MM_HINT_NTA); d2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));
            s = src_ptrs[3] + spos; _mm_prefetch(reinterpret_cast<const char*>(s + 512), _MM_HINT_NTA); d3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));
            s = src_ptrs[4] + spos; _mm_prefetch(reinterpret_cast<const char*>(s + 512), _MM_HINT_NTA); d4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));
            s = src_ptrs[5] + spos; _mm_prefetch(reinterpret_cast<const char*>(s + 512), _MM_HINT_NTA); d5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));
            s = src_ptrs[6] + spos; _mm_prefetch(reinterpret_cast<const char*>(s + 512), _MM_HINT_NTA); d6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));
            s = src_ptrs[7] + spos; _mm_prefetch(reinterpret_cast<const char*>(s + 512), _MM_HINT_NTA); d7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));

            r8_inv_body_512<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);

            uint8_t* dp = dst_base + pos;
            if constexpr (XorAcc) {
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), d0)); dp += dst_row_step;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), d1)); dp += dst_row_step;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), d2)); dp += dst_row_step;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), d3)); dp += dst_row_step;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), d4)); dp += dst_row_step;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), d5)); dp += dst_row_step;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), d6)); dp += dst_row_step;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), d7));
            } else {
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d0); dp += dst_row_step;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d1); dp += dst_row_step;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d2); dp += dst_row_step;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d3); dp += dst_row_step;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d4); dp += dst_row_step;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d5); dp += dst_row_step;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d6); dp += dst_row_step;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d7);
            }
        }
    } else {
    for (; pos + 128 <= bytes; pos += 128) {
        const size_t spos = src_off + pos;
        __m512i a0, a1, a2, a3, a4, a5, a6, a7;
        __m512i b0, b1, b2, b3, b4, b5, b6, b7;
        if constexpr (AllValid) {
            const uint8_t* s;
            s = src_ptrs[0] + spos; a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
            s = src_ptrs[1] + spos; a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
            s = src_ptrs[2] + spos; a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
            s = src_ptrs[3] + spos; a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
            s = src_ptrs[4] + spos; a4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
            s = src_ptrs[5] + spos; a5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
            s = src_ptrs[6] + spos; a6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
            s = src_ptrs[7] + spos; a7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
        } else {
            const uint8_t* s;
            s = lanes[0].base + (pos & lanes[0].idx_mask); a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
            s = lanes[1].base + (pos & lanes[1].idx_mask); a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
            s = lanes[2].base + (pos & lanes[2].idx_mask); a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
            s = lanes[3].base + (pos & lanes[3].idx_mask); a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
            s = lanes[4].base + (pos & lanes[4].idx_mask); a4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
            s = lanes[5].base + (pos & lanes[5].idx_mask); a5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
            s = lanes[6].base + (pos & lanes[6].idx_mask); a6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
            s = lanes[7].base + (pos & lanes[7].idx_mask); a7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
        }

        r8_inv_body_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
        r8_inv_body_512<ZHi>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);

        uint8_t* dp = dst_base + pos;
        if constexpr (XorAcc) {
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), a0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp + 64)), b0));
            dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), a1));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp + 64)), b1));
            dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), a2));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp + 64)), b2));
            dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), a3));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp + 64)), b3));
            dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), a4));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp + 64)), b4));
            dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), a5));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp + 64)), b5));
            dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), a6));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp + 64)), b6));
            dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), a7));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp + 64)), b7));
        } else {
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a0); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), b0); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a1); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), b1); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a2); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), b2); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a3); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), b3); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a4); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), b4); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a5); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), b5); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a6); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), b6); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a7); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), b7);
        }
    }
    }

    for (; pos + 64 <= bytes; pos += 64) {
        __m512i d0, d1, d2, d3, d4, d5, d6, d7;
        if constexpr (AllValid) {
            const size_t spos = src_off + pos;
            d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_ptrs[0] + spos));
            d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_ptrs[1] + spos));
            d2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_ptrs[2] + spos));
            d3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_ptrs[3] + spos));
            d4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_ptrs[4] + spos));
            d5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_ptrs[5] + spos));
            d6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_ptrs[6] + spos));
            d7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_ptrs[7] + spos));
        } else {
            d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[0].base + (pos & lanes[0].idx_mask)));
            d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[1].base + (pos & lanes[1].idx_mask)));
            d2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[2].base + (pos & lanes[2].idx_mask)));
            d3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[3].base + (pos & lanes[3].idx_mask)));
            d4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[4].base + (pos & lanes[4].idx_mask)));
            d5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[5].base + (pos & lanes[5].idx_mask)));
            d6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[6].base + (pos & lanes[6].idx_mask)));
            d7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[7].base + (pos & lanes[7].idx_mask)));
        }
        r8_inv_body_512<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
        uint8_t* dp = dst_base + pos;
        if constexpr (XorAcc) {
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), d0)); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), d1)); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), d2)); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), d3)); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), d4)); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), d5)); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), d6)); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp)), d7));
        } else {
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d0); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d1); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d2); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d3); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d4); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d5); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d6); dp += dst_row_step;
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d7);
        }
    }

    if (pos + 32 <= bytes) {
        __m256i d0, d1, d2, d3, d4, d5, d6, d7;
        if constexpr (AllValid) {
            const size_t spos = src_off + pos;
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
        r8_inv_body_256<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7,
                             _mm512_castsi512_si256(vhi),
                             _mm512_castsi512_si256(vm0),
                             _mm512_castsi512_si256(vm1),
                             _mm512_castsi512_si256(vl0),
                             _mm512_castsi512_si256(vl1),
                             _mm512_castsi512_si256(vl2),
                             _mm512_castsi512_si256(vl3));
        uint8_t* dp = dst_base + pos;
        if constexpr (XorAcc) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), d0)); dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), d1)); dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), d2)); dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), d3)); dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), d4)); dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), d5)); dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), d6)); dp += dst_row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), d7));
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
                                                        size_t bytes,
                                                        uint8_t /*valid_mask*/ = 0xFFu) noexcept {
    FusedSrcLane lanes[8] = {};
    if constexpr (!AllValid) {
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (src_ptrs[k] != nullptr) {
                lanes[k] = FusedSrcLane{src_ptrs[k] + src_off, ~size_t(0)};
            } else {
                lanes[k] = FusedSrcLane{kZeroVec128, size_t(0)};
            }
        }
    }

    const __m512i vhi = ZHi ? _mm512_setzero_si512() : zmm_broadcast_u8(tw7[0]);
    const __m512i vm0 = zmm_broadcast_u8(tw7[1]);
    const __m512i vm1 = zmm_broadcast_u8(tw7[2]);
    const __m512i vl0 = zmm_broadcast_u8(tw7[3]);
    const __m512i vl1 = zmm_broadcast_u8(tw7[4]);
    const __m512i vl2 = zmm_broadcast_u8(tw7[5]);
    const __m512i vl3 = zmm_broadcast_u8(tw7[6]);
    const __m512i vw = zmm_broadcast_u8(w_lo);

    auto emit_pair_128 = [&](uint8_t* dl, uint8_t* dh, __m512i a, __m512i b) noexcept {
        const __m512i ta = _mm512_gf2p8mul_epi8(a, vw);
        const __m512i tb = _mm512_gf2p8mul_epi8(b, vw);
        const __m512i ha = _mm512_xor_si512(a, ta);
        const __m512i hb = _mm512_xor_si512(b, tb);
        if constexpr (InitDst) {
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dl), ta);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dl + 64), tb);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dh), ha);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dh + 64), hb);
        } else {
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dl),
                                _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dl)), ta));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dl + 64),
                                _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dl + 64)), tb));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dh),
                                _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dh)), ha));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dh + 64),
                                _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dh + 64)), hb));
        }
    };

    size_t pos = 0;
    if constexpr (AllValid && ColdPf) {
        for (; pos + 576 <= bytes; pos += 64) {
            const size_t spos = src_off + pos;
            const uint8_t* s;
            __m512i d0, d1, d2, d3, d4, d5, d6, d7;
            s = src_ptrs[0] + spos; _mm_prefetch(reinterpret_cast<const char*>(s + 512), _MM_HINT_NTA); d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));
            s = src_ptrs[1] + spos; _mm_prefetch(reinterpret_cast<const char*>(s + 512), _MM_HINT_NTA); d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));
            s = src_ptrs[2] + spos; _mm_prefetch(reinterpret_cast<const char*>(s + 512), _MM_HINT_NTA); d2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));
            s = src_ptrs[3] + spos; _mm_prefetch(reinterpret_cast<const char*>(s + 512), _MM_HINT_NTA); d3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));
            s = src_ptrs[4] + spos; _mm_prefetch(reinterpret_cast<const char*>(s + 512), _MM_HINT_NTA); d4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));
            s = src_ptrs[5] + spos; _mm_prefetch(reinterpret_cast<const char*>(s + 512), _MM_HINT_NTA); d5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));
            s = src_ptrs[6] + spos; _mm_prefetch(reinterpret_cast<const char*>(s + 512), _MM_HINT_NTA); d6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));
            s = src_ptrs[7] + spos; _mm_prefetch(reinterpret_cast<const char*>(s + 512), _MM_HINT_NTA); d7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s));

            r8_inv_body_512<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);

            auto emit_64_pf = [&](uint8_t* dl, uint8_t* dh, __m512i a) noexcept {
                const __m512i t = _mm512_gf2p8mul_epi8(a, vw);
                const __m512i h = _mm512_xor_si512(a, t);
                if constexpr (InitDst) {
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dl), t);
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dh), h);
                } else {
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dl),
                                        _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dl)), t));
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dh),
                                        _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dh)), h));
                }
            };
            uint8_t* dl = dst_lo + pos;
            uint8_t* dh = dst_hi + pos;
            emit_64_pf(dl, dh, d0); dl += dst_row_step; dh += dst_row_step;
            emit_64_pf(dl, dh, d1); dl += dst_row_step; dh += dst_row_step;
            emit_64_pf(dl, dh, d2); dl += dst_row_step; dh += dst_row_step;
            emit_64_pf(dl, dh, d3); dl += dst_row_step; dh += dst_row_step;
            emit_64_pf(dl, dh, d4); dl += dst_row_step; dh += dst_row_step;
            emit_64_pf(dl, dh, d5); dl += dst_row_step; dh += dst_row_step;
            emit_64_pf(dl, dh, d6); dl += dst_row_step; dh += dst_row_step;
            emit_64_pf(dl, dh, d7);
        }
    } else {
        for (; pos + 128 <= bytes; pos += 128) {
            const size_t spos = src_off + pos;
            __m512i a0, a1, a2, a3, a4, a5, a6, a7;
            __m512i b0, b1, b2, b3, b4, b5, b6, b7;
            if constexpr (AllValid) {
                const uint8_t* s;
                s = src_ptrs[0] + spos; a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
                s = src_ptrs[1] + spos; a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
                s = src_ptrs[2] + spos; a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
                s = src_ptrs[3] + spos; a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
                s = src_ptrs[4] + spos; a4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
                s = src_ptrs[5] + spos; a5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
                s = src_ptrs[6] + spos; a6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
                s = src_ptrs[7] + spos; a7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
            } else {
                const uint8_t* s;
                s = lanes[0].base + (pos & lanes[0].idx_mask); a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
                s = lanes[1].base + (pos & lanes[1].idx_mask); a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
                s = lanes[2].base + (pos & lanes[2].idx_mask); a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
                s = lanes[3].base + (pos & lanes[3].idx_mask); a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
                s = lanes[4].base + (pos & lanes[4].idx_mask); a4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
                s = lanes[5].base + (pos & lanes[5].idx_mask); a5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
                s = lanes[6].base + (pos & lanes[6].idx_mask); a6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
                s = lanes[7].base + (pos & lanes[7].idx_mask); a7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s)); b7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + 64));
            }

            r8_inv_body_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
            r8_inv_body_512<ZHi>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);

            uint8_t* dl = dst_lo + pos;
            uint8_t* dh = dst_hi + pos;
            emit_pair_128(dl, dh, a0, b0); dl += dst_row_step; dh += dst_row_step;
            emit_pair_128(dl, dh, a1, b1); dl += dst_row_step; dh += dst_row_step;
            emit_pair_128(dl, dh, a2, b2); dl += dst_row_step; dh += dst_row_step;
            emit_pair_128(dl, dh, a3, b3); dl += dst_row_step; dh += dst_row_step;
            emit_pair_128(dl, dh, a4, b4); dl += dst_row_step; dh += dst_row_step;
            emit_pair_128(dl, dh, a5, b5); dl += dst_row_step; dh += dst_row_step;
            emit_pair_128(dl, dh, a6, b6); dl += dst_row_step; dh += dst_row_step;
            emit_pair_128(dl, dh, a7, b7);
        }
    }

    for (; pos + 64 <= bytes; pos += 64) {
        __m512i d0, d1, d2, d3, d4, d5, d6, d7;
        const size_t spos = src_off + pos;
        if constexpr (AllValid) {
            d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_ptrs[0] + spos));
            d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_ptrs[1] + spos));
            d2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_ptrs[2] + spos));
            d3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_ptrs[3] + spos));
            d4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_ptrs[4] + spos));
            d5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_ptrs[5] + spos));
            d6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_ptrs[6] + spos));
            d7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_ptrs[7] + spos));
        } else {
            d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[0].base + (pos & lanes[0].idx_mask)));
            d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[1].base + (pos & lanes[1].idx_mask)));
            d2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[2].base + (pos & lanes[2].idx_mask)));
            d3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[3].base + (pos & lanes[3].idx_mask)));
            d4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[4].base + (pos & lanes[4].idx_mask)));
            d5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[5].base + (pos & lanes[5].idx_mask)));
            d6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[6].base + (pos & lanes[6].idx_mask)));
            d7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lanes[7].base + (pos & lanes[7].idx_mask)));
        }
        r8_inv_body_512<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
        auto emit_64 = [&](uint8_t* dl, uint8_t* dh, __m512i a) noexcept {
            const __m512i t = _mm512_gf2p8mul_epi8(a, vw);
            const __m512i h = _mm512_xor_si512(a, t);
            if constexpr (InitDst) {
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dl), t);
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dh), h);
            } else {
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dl),
                                    _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dl)), t));
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dh),
                                    _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dh)), h));
            }
        };
        uint8_t* dl = dst_lo + pos;
        uint8_t* dh = dst_hi + pos;
        emit_64(dl, dh, d0); dl += dst_row_step; dh += dst_row_step;
        emit_64(dl, dh, d1); dl += dst_row_step; dh += dst_row_step;
        emit_64(dl, dh, d2); dl += dst_row_step; dh += dst_row_step;
        emit_64(dl, dh, d3); dl += dst_row_step; dh += dst_row_step;
        emit_64(dl, dh, d4); dl += dst_row_step; dh += dst_row_step;
        emit_64(dl, dh, d5); dl += dst_row_step; dh += dst_row_step;
        emit_64(dl, dh, d6); dl += dst_row_step; dh += dst_row_step;
        emit_64(dl, dh, d7);
    }

    if (pos + 32 <= bytes) {
        __m256i d0, d1, d2, d3, d4, d5, d6, d7;
        if constexpr (AllValid) {
            const size_t spos = src_off + pos;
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
        r8_inv_body_256<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7,
                             _mm512_castsi512_si256(vhi),
                             _mm512_castsi512_si256(vm0),
                             _mm512_castsi512_si256(vm1),
                             _mm512_castsi512_si256(vl0),
                             _mm512_castsi512_si256(vl1),
                             _mm512_castsi512_si256(vl2),
                             _mm512_castsi512_si256(vl3));
        const __m256i vw256 = _mm512_castsi512_si256(vw);
        auto emit_32 = [&](uint8_t* dl, uint8_t* dh, __m256i a) noexcept {
            const __m256i t = _mm256_gf2p8mul_epi8(a, vw256);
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
    const __m512i vhi = ZHi ? _mm512_setzero_si512() : zmm_broadcast_u8(tw7[0]);
    const __m512i vm0 = zmm_broadcast_u8(tw7[1]);
    const __m512i vm1 = zmm_broadcast_u8(tw7[2]);
    const __m512i vl0 = zmm_broadcast_u8(tw7[3]);
    const __m512i vl1 = zmm_broadcast_u8(tw7[4]);
    const __m512i vl2 = zmm_broadcast_u8(tw7[5]);
    const __m512i vl3 = zmm_broadcast_u8(tw7[6]);

    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        const uint8_t* sp = src_base + pos;
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += row_step;
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += row_step;
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += row_step;
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += row_step;
        __m512i a4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += row_step;
        __m512i a5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += row_step;
        __m512i a6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += row_step;
        __m512i a7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64));

        r8_inv_body_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
        r8_inv_body_512<ZHi>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);

        uint8_t* ap = acc_base + pos;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap)), a0));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap + 64), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap + 64)), b0));
        ap += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap)), a1));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap + 64), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap + 64)), b1));
        ap += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap)), a2));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap + 64), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap + 64)), b2));
        ap += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap)), a3));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap + 64), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap + 64)), b3));
        ap += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap)), a4));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap + 64), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap + 64)), b4));
        ap += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap)), a5));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap + 64), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap + 64)), b5));
        ap += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap)), a6));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap + 64), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap + 64)), b6));
        ap += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap)), a7));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap + 64), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap + 64)), b7));
    }

    if (pos + 64 <= bytes) {
        const uint8_t* sp = src_base + pos;
        __m512i d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += row_step;
        __m512i d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += row_step;
        __m512i d2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += row_step;
        __m512i d3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += row_step;
        __m512i d4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += row_step;
        __m512i d5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += row_step;
        __m512i d6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += row_step;
        __m512i d7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp));
        r8_inv_body_512<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
        uint8_t* ap = acc_base + pos;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap)), d0)); ap += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap)), d1)); ap += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap)), d2)); ap += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap)), d3)); ap += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap)), d4)); ap += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap)), d5)); ap += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap)), d6)); ap += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ap), _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ap)), d7));
        pos += 64;
    }

    if (pos + 32 <= bytes) {
        const uint8_t* sp = src_base + pos;
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
        r8_inv_body_256<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7,
                             _mm512_castsi512_si256(vhi),
                             _mm512_castsi512_si256(vm0),
                             _mm512_castsi512_si256(vm1),
                             _mm512_castsi512_si256(vl0),
                             _mm512_castsi512_si256(vl1),
                             _mm512_castsi512_si256(vl2),
                             _mm512_castsi512_si256(vl3));
        uint8_t* ap = acc_base + pos;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d0)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d1)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d2)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d3)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d4)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d5)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d6)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d7));
    }
}

template <bool ZHi>
CHEETAH_NOINLINE void gf256_r8_fwd_oop_t(uint8_t* __restrict dst_base,
                                         const uint8_t* __restrict src_base,
                                         size_t row_step,
                                         const uint8_t* __restrict tw7,
                                         size_t bytes) noexcept {
    const __m512i vhi = ZHi ? _mm512_setzero_si512() : zmm_broadcast_u8(tw7[0]);
    const __m512i vm0 = zmm_broadcast_u8(tw7[1]);
    const __m512i vm1 = zmm_broadcast_u8(tw7[2]);
    const __m512i vl0 = zmm_broadcast_u8(tw7[3]);
    const __m512i vl1 = zmm_broadcast_u8(tw7[4]);
    const __m512i vl2 = zmm_broadcast_u8(tw7[5]);
    const __m512i vl3 = zmm_broadcast_u8(tw7[6]);

    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        const uint8_t* sp = src_base + pos;
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += row_step;
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += row_step;
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += row_step;
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += row_step;
        __m512i a4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += row_step;
        __m512i a5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += row_step;
        __m512i a6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += row_step;
        __m512i a7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64));

        r8_fwd_stage12_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1);
        r8_fwd_stage12_512<ZHi>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1);

        uint8_t* dp = dst_base + pos;
        r8_fwd_stage3_half_512(a0, a1, a2, a3, vl0, vl1);
        r8_fwd_stage3_half_512(b0, b1, b2, b3, vl0, vl1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a0); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), b0); dp += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a1); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), b1); dp += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a2); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), b2); dp += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a3); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), b3); dp += row_step;

        r8_fwd_stage3_half_512(a4, a5, a6, a7, vl2, vl3);
        r8_fwd_stage3_half_512(b4, b5, b6, b7, vl2, vl3);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a4); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), b4); dp += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a5); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), b5); dp += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a6); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), b6); dp += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a7); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64), b7);
    }

    if (pos + 64 <= bytes) {
        const uint8_t* sp = src_base + pos;
        __m512i d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += row_step;
        __m512i d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += row_step;
        __m512i d2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += row_step;
        __m512i d3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += row_step;
        __m512i d4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += row_step;
        __m512i d5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += row_step;
        __m512i d6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += row_step;
        __m512i d7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp));
        r8_fwd_stage12_512<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7, vhi, vm0, vm1);
        uint8_t* dp = dst_base + pos;
        r8_fwd_stage3_half_512(d0, d1, d2, d3, vl0, vl1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d0); dp += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d1); dp += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d2); dp += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d3); dp += row_step;
        r8_fwd_stage3_half_512(d4, d5, d6, d7, vl2, vl3);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d4); dp += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d5); dp += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d6); dp += row_step;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), d7);
        pos += 64;
    }

    if (pos + 32 <= bytes) {
        const uint8_t* sp = src_base + pos;
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
        r8_fwd_stage12_256<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7,
                                _mm512_castsi512_si256(vhi),
                                _mm512_castsi512_si256(vm0),
                                _mm512_castsi512_si256(vm1));
        uint8_t* dp = dst_base + pos;
        r8_fwd_stage3_half_256(d0, d1, d2, d3, _mm512_castsi512_si256(vl0), _mm512_castsi512_si256(vl1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d0); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d1); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d2); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d3); dp += row_step;
        r8_fwd_stage3_half_256(d4, d5, d6, d7, _mm512_castsi512_si256(vl2), _mm512_castsi512_si256(vl3));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d4); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d5); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d6); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), d7);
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
    const __m512i vhi = ZHi ? _mm512_setzero_si512() : zmm_broadcast_u8(tw7[0]);
    const __m512i vm0 = zmm_broadcast_u8(tw7[1]);
    const __m512i vm1 = zmm_broadcast_u8(tw7[2]);
    const __m512i vl0 = zmm_broadcast_u8(tw7[3]);
    const __m512i vl1 = zmm_broadcast_u8(tw7[4]);
    const __m512i vl2 = zmm_broadcast_u8(tw7[5]);
    const __m512i vl3 = zmm_broadcast_u8(tw7[6]);

    if constexpr (DoNt) {
        // Stage 8 output lanes into a 4 KiB L1D-hot buffer (512 B/lane) and flush each
        // parity shard sequentially via contiguous 512-bit NT stores, eliminating 8-way
        // WC-buffer & DRAM row-buffer thrashing on cold-DRAM egress!
        if ((bytes & size_t{63u}) == 0u && bytes >= size_t{256u}) {
            constexpr size_t kStageB = size_t{512u};
            alignas(64) uint8_t stg[8u * kStageB];
            for (size_t base = 0u; base < bytes; base += kStageB) {
                const size_t cur = (bytes - base < kStageB) ? (bytes - base) : kStageB;
                for (size_t i = 0u; i < cur; i += 64u) {
                    const uint8_t* sp = src_base + base + i;
                    __m512i d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
                    __m512i d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
                    __m512i d2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
                    __m512i d3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
                    __m512i d4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
                    __m512i d5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
                    __m512i d6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
                    __m512i d7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp));

                    r8_fwd_stage12_512<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7, vhi, vm0, vm1);

                    if constexpr (AllOut) {
                        r8_fwd_stage3_half_512(d0, d1, d2, d3, vl0, vl1);
                        _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 0u * kStageB + i), d0);
                        _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 1u * kStageB + i), d1);
                        _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 2u * kStageB + i), d2);
                        _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 3u * kStageB + i), d3);
                        r8_fwd_stage3_half_512(d4, d5, d6, d7, vl2, vl3);
                        _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 4u * kStageB + i), d4);
                        _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 5u * kStageB + i), d5);
                        _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 6u * kStageB + i), d6);
                        _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 7u * kStageB + i), d7);
                    } else {
                        if (dst_mask & 0x0Fu) {
                            r8_fwd_stage3_half_512(d0, d1, d2, d3, vl0, vl1);
                            if (dst_mask & 0x01u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 0u * kStageB + i), d0);
                            if (dst_mask & 0x02u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 1u * kStageB + i), d1);
                            if (dst_mask & 0x04u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 2u * kStageB + i), d2);
                            if (dst_mask & 0x08u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 3u * kStageB + i), d3);
                        }
                        if (dst_mask & 0xF0u) {
                            r8_fwd_stage3_half_512(d4, d5, d6, d7, vl2, vl3);
                            if (dst_mask & 0x10u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 4u * kStageB + i), d4);
                            if (dst_mask & 0x20u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 5u * kStageB + i), d5);
                            if (dst_mask & 0x40u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 6u * kStageB + i), d6);
                            if (dst_mask & 0x80u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 7u * kStageB + i), d7);
                        }
                    }
                }
                const size_t dbase = dst_off + base;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    if constexpr (!AllOut) {
                        if (((dst_mask >> k) & 1u) == 0u) continue;
                    }
                    uint8_t* dp = dst_ptrs[k] + dbase;
                    const uint8_t* sp = stg + static_cast<size_t>(k) * kStageB;
                    if ((reinterpret_cast<uintptr_t>(dp) & size_t{63u}) == 0u) {
                        for (size_t j = 0u; j < cur; j += 64u) {
                            _mm512_stream_si512(reinterpret_cast<__m512i*>(dp + j),
                                                _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + j)));
                        }
                    } else {
                        for (size_t j = 0u; j < cur; j += 64u) {
                            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + j),
                                                _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + j)));
                        }
                    }
                }
            }
            return;
        }
    }

    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        const uint8_t* sp = src_base + pos;
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += src_row_step;
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += src_row_step;
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += src_row_step;
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += src_row_step;
        __m512i a4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += src_row_step;
        __m512i a5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += src_row_step;
        __m512i a6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += src_row_step;
        __m512i a7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64));

        r8_fwd_stage12_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1);
        r8_fwd_stage12_512<ZHi>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1);

        const size_t dpos = dst_off + pos;
        if constexpr (AllOut) {
            r8_fwd_stage3_half_512(a0, a1, a2, a3, vl0, vl1);
            r8_fwd_stage3_half_512(b0, b1, b2, b3, vl0, vl1);
            store_vec512<DoNt>(dst_ptrs[0] + dpos, a0); store_vec512<DoNt>(dst_ptrs[0] + dpos + 64, b0);
            store_vec512<DoNt>(dst_ptrs[1] + dpos, a1); store_vec512<DoNt>(dst_ptrs[1] + dpos + 64, b1);
            store_vec512<DoNt>(dst_ptrs[2] + dpos, a2); store_vec512<DoNt>(dst_ptrs[2] + dpos + 64, b2);
            store_vec512<DoNt>(dst_ptrs[3] + dpos, a3); store_vec512<DoNt>(dst_ptrs[3] + dpos + 64, b3);

            r8_fwd_stage3_half_512(a4, a5, a6, a7, vl2, vl3);
            r8_fwd_stage3_half_512(b4, b5, b6, b7, vl2, vl3);
            store_vec512<DoNt>(dst_ptrs[4] + dpos, a4); store_vec512<DoNt>(dst_ptrs[4] + dpos + 64, b4);
            store_vec512<DoNt>(dst_ptrs[5] + dpos, a5); store_vec512<DoNt>(dst_ptrs[5] + dpos + 64, b5);
            store_vec512<DoNt>(dst_ptrs[6] + dpos, a6); store_vec512<DoNt>(dst_ptrs[6] + dpos + 64, b6);
            store_vec512<DoNt>(dst_ptrs[7] + dpos, a7); store_vec512<DoNt>(dst_ptrs[7] + dpos + 64, b7);
        } else {
            if (dst_mask & 0x0Fu) {
                r8_fwd_stage3_half_512(a0, a1, a2, a3, vl0, vl1);
                r8_fwd_stage3_half_512(b0, b1, b2, b3, vl0, vl1);
                if (dst_mask & 0x01u) { store_vec512<DoNt>(dst_ptrs[0] + dpos, a0); store_vec512<DoNt>(dst_ptrs[0] + dpos + 64, b0); }
                if (dst_mask & 0x02u) { store_vec512<DoNt>(dst_ptrs[1] + dpos, a1); store_vec512<DoNt>(dst_ptrs[1] + dpos + 64, b1); }
                if (dst_mask & 0x04u) { store_vec512<DoNt>(dst_ptrs[2] + dpos, a2); store_vec512<DoNt>(dst_ptrs[2] + dpos + 64, b2); }
                if (dst_mask & 0x08u) { store_vec512<DoNt>(dst_ptrs[3] + dpos, a3); store_vec512<DoNt>(dst_ptrs[3] + dpos + 64, b3); }
            }
            if (dst_mask & 0xF0u) {
                r8_fwd_stage3_half_512(a4, a5, a6, a7, vl2, vl3);
                r8_fwd_stage3_half_512(b4, b5, b6, b7, vl2, vl3);
                if (dst_mask & 0x10u) { store_vec512<DoNt>(dst_ptrs[4] + dpos, a4); store_vec512<DoNt>(dst_ptrs[4] + dpos + 64, b4); }
                if (dst_mask & 0x20u) { store_vec512<DoNt>(dst_ptrs[5] + dpos, a5); store_vec512<DoNt>(dst_ptrs[5] + dpos + 64, b5); }
                if (dst_mask & 0x40u) { store_vec512<DoNt>(dst_ptrs[6] + dpos, a6); store_vec512<DoNt>(dst_ptrs[6] + dpos + 64, b6); }
                if (dst_mask & 0x80u) { store_vec512<DoNt>(dst_ptrs[7] + dpos, a7); store_vec512<DoNt>(dst_ptrs[7] + dpos + 64, b7); }
            }
        }
    }

    if (pos + 64 <= bytes) {
        const uint8_t* sp = src_base + pos;
        __m512i d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
        __m512i d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
        __m512i d2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
        __m512i d3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
        __m512i d4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
        __m512i d5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
        __m512i d6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
        __m512i d7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp));
        r8_fwd_stage12_512<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7, vhi, vm0, vm1);
        const size_t dpos = dst_off + pos;
        if constexpr (AllOut) {
            r8_fwd_stage3_half_512(d0, d1, d2, d3, vl0, vl1);
            store_vec512<DoNt>(dst_ptrs[0] + dpos, d0);
            store_vec512<DoNt>(dst_ptrs[1] + dpos, d1);
            store_vec512<DoNt>(dst_ptrs[2] + dpos, d2);
            store_vec512<DoNt>(dst_ptrs[3] + dpos, d3);
            r8_fwd_stage3_half_512(d4, d5, d6, d7, vl2, vl3);
            store_vec512<DoNt>(dst_ptrs[4] + dpos, d4);
            store_vec512<DoNt>(dst_ptrs[5] + dpos, d5);
            store_vec512<DoNt>(dst_ptrs[6] + dpos, d6);
            store_vec512<DoNt>(dst_ptrs[7] + dpos, d7);
        } else {
            if (dst_mask & 0x0Fu) {
                r8_fwd_stage3_half_512(d0, d1, d2, d3, vl0, vl1);
                if (dst_mask & 0x01u) store_vec512<DoNt>(dst_ptrs[0] + dpos, d0);
                if (dst_mask & 0x02u) store_vec512<DoNt>(dst_ptrs[1] + dpos, d1);
                if (dst_mask & 0x04u) store_vec512<DoNt>(dst_ptrs[2] + dpos, d2);
                if (dst_mask & 0x08u) store_vec512<DoNt>(dst_ptrs[3] + dpos, d3);
            }
            if (dst_mask & 0xF0u) {
                r8_fwd_stage3_half_512(d4, d5, d6, d7, vl2, vl3);
                if (dst_mask & 0x10u) store_vec512<DoNt>(dst_ptrs[4] + dpos, d4);
                if (dst_mask & 0x20u) store_vec512<DoNt>(dst_ptrs[5] + dpos, d5);
                if (dst_mask & 0x40u) store_vec512<DoNt>(dst_ptrs[6] + dpos, d6);
                if (dst_mask & 0x80u) store_vec512<DoNt>(dst_ptrs[7] + dpos, d7);
            }
        }
        pos += 64;
    }

    if (pos + 32 <= bytes) {
        const uint8_t* sp = src_base + pos;
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
        r8_fwd_stage12_256<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7,
                                _mm512_castsi512_si256(vhi),
                                _mm512_castsi512_si256(vm0),
                                _mm512_castsi512_si256(vm1));
        const size_t dpos = dst_off + pos;
        if constexpr (AllOut) {
            r8_fwd_stage3_half_256(d0, d1, d2, d3, _mm512_castsi512_si256(vl0), _mm512_castsi512_si256(vl1));
            store_vec256<DoNt>(dst_ptrs[0] + dpos, d0);
            store_vec256<DoNt>(dst_ptrs[1] + dpos, d1);
            store_vec256<DoNt>(dst_ptrs[2] + dpos, d2);
            store_vec256<DoNt>(dst_ptrs[3] + dpos, d3);
            r8_fwd_stage3_half_256(d4, d5, d6, d7, _mm512_castsi512_si256(vl2), _mm512_castsi512_si256(vl3));
            store_vec256<DoNt>(dst_ptrs[4] + dpos, d4);
            store_vec256<DoNt>(dst_ptrs[5] + dpos, d5);
            store_vec256<DoNt>(dst_ptrs[6] + dpos, d6);
            store_vec256<DoNt>(dst_ptrs[7] + dpos, d7);
        } else {
            if (dst_mask & 0x0Fu) {
                r8_fwd_stage3_half_256(d0, d1, d2, d3, _mm512_castsi512_si256(vl0), _mm512_castsi512_si256(vl1));
                if (dst_mask & 0x01u) store_vec256<DoNt>(dst_ptrs[0] + dpos, d0);
                if (dst_mask & 0x02u) store_vec256<DoNt>(dst_ptrs[1] + dpos, d1);
                if (dst_mask & 0x04u) store_vec256<DoNt>(dst_ptrs[2] + dpos, d2);
                if (dst_mask & 0x08u) store_vec256<DoNt>(dst_ptrs[3] + dpos, d3);
            }
            if (dst_mask & 0xF0u) {
                r8_fwd_stage3_half_256(d4, d5, d6, d7, _mm512_castsi512_si256(vl2), _mm512_castsi512_si256(vl3));
                if (dst_mask & 0x10u) store_vec256<DoNt>(dst_ptrs[4] + dpos, d4);
                if (dst_mask & 0x20u) store_vec256<DoNt>(dst_ptrs[5] + dpos, d5);
                if (dst_mask & 0x40u) store_vec256<DoNt>(dst_ptrs[6] + dpos, d6);
                if (dst_mask & 0x80u) store_vec256<DoNt>(dst_ptrs[7] + dpos, d7);
            }
        }
    }
}

// ============================================================================
// Zero-fill, RAID-5 batch, and 2x64B ZMM Barycentric accumulators
// ============================================================================

inline void zero_fill_gf8_512(uint8_t* __restrict dst, size_t len, bool do_nt) noexcept {
    if (do_nt) {
        const __m512i z = _mm512_setzero_si512();
        size_t pos = 0;
        for (; pos + 256 <= len; pos += 256) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos), z);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 64), z);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 128), z);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 192), z);
        }
        for (; pos + 64 <= len; pos += 64) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos), z);
        }
        if (pos + 32 <= len) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), _mm512_castsi512_si256(z));
        }
    } else {
        std::memset(dst, 0, len);
    }
}

template <bool FirstBatch, bool DoNt>
CHEETAH_NOINLINE void raid5_xor_batch_512_t(uint8_t* __restrict dst,
                                            const uint8_t* const* srcs,
                                            uint32_t count,
                                            size_t off,
                                            size_t len) noexcept {
    size_t pos = 0;
    for (; pos + 128 <= len; pos += 128) {
        const size_t idx = off + pos;
        __m512i a0, a1;
        uint32_t j = 0;
        if constexpr (FirstBatch) {
            a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[0] + idx));
            a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[0] + idx + 64));
            j = 1u;
        } else {
            a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + idx));
            a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + idx + 64));
        }
        for (; j + 2u <= count; j += 2u) {
            const uint8_t* sa = srcs[j] + idx;
            const uint8_t* sb = srcs[j + 1u] + idx;
            a0 = zmm_xor3(a0,
                          _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sa)),
                          _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sb)));
            a1 = zmm_xor3(a1,
                          _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sa + 64)),
                          _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sb + 64)));
        }
        if (j < count) {
            const uint8_t* sj = srcs[j] + idx;
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sj)));
            a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sj + 64)));
        }
        store_vec512<DoNt>(dst + idx, a0);
        store_vec512<DoNt>(dst + idx + 64, a1);
    }
    if (pos + 64 <= len) {
        const size_t idx = off + pos;
        __m512i a0 = FirstBatch
                         ? _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[0] + idx))
                         : _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + idx));
        uint32_t j = FirstBatch ? 1u : 0u;
        for (; j + 2u <= count; j += 2u) {
            a0 = zmm_xor3(a0,
                          _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j] + idx)),
                          _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j + 1u] + idx)));
        }
        if (j < count) {
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j] + idx)));
        }
        store_vec512<DoNt>(dst + idx, a0);
    }
}

template <uint32_t NOut, bool FirstBatch, bool DoNt>
CHEETAH_NOINLINE void bary_accum_gf8_512_t(uint8_t* const* __restrict dsts,
                                           const uint8_t* const* __restrict srcs,
                                           const uint8_t* __restrict coeffs,
                                           uint32_t count,
                                           size_t off,
                                           size_t len) noexcept {
    size_t idx = off;
    const size_t end = off + len;

    for (; idx + 128 <= end; idx += 128) {
        __m512i a0_0 = FirstBatch ? _mm512_setzero_si512()
                                  : _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[0] + idx));
        __m512i a0_1 = FirstBatch ? _mm512_setzero_si512()
                                  : _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[0] + idx + 64));
        __m512i a1_0 = _mm512_setzero_si512();
        __m512i a1_1 = _mm512_setzero_si512();
        __m512i a2_0 = _mm512_setzero_si512();
        __m512i a2_1 = _mm512_setzero_si512();
        __m512i a3_0 = _mm512_setzero_si512();
        __m512i a3_1 = _mm512_setzero_si512();
        if constexpr (!FirstBatch && NOut >= 2u) {
            a1_0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[1] + idx));
            a1_1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[1] + idx + 64));
        }
        if constexpr (!FirstBatch && NOut >= 3u) {
            a2_0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[2] + idx));
            a2_1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[2] + idx + 64));
        }
        if constexpr (!FirstBatch && NOut >= 4u) {
            a3_0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[3] + idx));
            a3_1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[3] + idx + 64));
        }

        uint32_t j = 0;
        for (; j + 2u <= count; j += 2u) {
            const uint8_t* spa = srcs[j] + idx;
            const uint8_t* spb = srcs[j + 1u] + idx;
            const __m512i sa0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spa));
            const __m512i sa1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spa + 64));
            const __m512i sb0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spb));
            const __m512i sb1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spb + 64));
            const size_t coff = static_cast<size_t>(j) * 4u;
            {
                const __m512i vca = zmm_broadcast_u8(coeffs[coff + 0u]);
                const __m512i vcb = zmm_broadcast_u8(coeffs[coff + 4u]);
                a0_0 = zmm_xor3(a0_0, _mm512_gf2p8mul_epi8(sa0, vca), _mm512_gf2p8mul_epi8(sb0, vcb));
                a0_1 = zmm_xor3(a0_1, _mm512_gf2p8mul_epi8(sa1, vca), _mm512_gf2p8mul_epi8(sb1, vcb));
            }
            if constexpr (NOut >= 2u) {
                const __m512i vca = zmm_broadcast_u8(coeffs[coff + 1u]);
                const __m512i vcb = zmm_broadcast_u8(coeffs[coff + 5u]);
                a1_0 = zmm_xor3(a1_0, _mm512_gf2p8mul_epi8(sa0, vca), _mm512_gf2p8mul_epi8(sb0, vcb));
                a1_1 = zmm_xor3(a1_1, _mm512_gf2p8mul_epi8(sa1, vca), _mm512_gf2p8mul_epi8(sb1, vcb));
            }
            if constexpr (NOut >= 3u) {
                const __m512i vca = zmm_broadcast_u8(coeffs[coff + 2u]);
                const __m512i vcb = zmm_broadcast_u8(coeffs[coff + 6u]);
                a2_0 = zmm_xor3(a2_0, _mm512_gf2p8mul_epi8(sa0, vca), _mm512_gf2p8mul_epi8(sb0, vcb));
                a2_1 = zmm_xor3(a2_1, _mm512_gf2p8mul_epi8(sa1, vca), _mm512_gf2p8mul_epi8(sb1, vcb));
            }
            if constexpr (NOut >= 4u) {
                const __m512i vca = zmm_broadcast_u8(coeffs[coff + 3u]);
                const __m512i vcb = zmm_broadcast_u8(coeffs[coff + 7u]);
                a3_0 = zmm_xor3(a3_0, _mm512_gf2p8mul_epi8(sa0, vca), _mm512_gf2p8mul_epi8(sb0, vcb));
                a3_1 = zmm_xor3(a3_1, _mm512_gf2p8mul_epi8(sa1, vca), _mm512_gf2p8mul_epi8(sb1, vcb));
            }
        }
        if (j < count) {
            const uint8_t* sp = srcs[j] + idx;
            const __m512i s0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp));
            const __m512i s1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64));
            const size_t coff = static_cast<size_t>(j) * 4u;
            {
                const __m512i vc = zmm_broadcast_u8(coeffs[coff + 0u]);
                a0_0 = _mm512_xor_si512(a0_0, _mm512_gf2p8mul_epi8(s0, vc));
                a0_1 = _mm512_xor_si512(a0_1, _mm512_gf2p8mul_epi8(s1, vc));
            }
            if constexpr (NOut >= 2u) {
                const __m512i vc = zmm_broadcast_u8(coeffs[coff + 1u]);
                a1_0 = _mm512_xor_si512(a1_0, _mm512_gf2p8mul_epi8(s0, vc));
                a1_1 = _mm512_xor_si512(a1_1, _mm512_gf2p8mul_epi8(s1, vc));
            }
            if constexpr (NOut >= 3u) {
                const __m512i vc = zmm_broadcast_u8(coeffs[coff + 2u]);
                a2_0 = _mm512_xor_si512(a2_0, _mm512_gf2p8mul_epi8(s0, vc));
                a2_1 = _mm512_xor_si512(a2_1, _mm512_gf2p8mul_epi8(s1, vc));
            }
            if constexpr (NOut >= 4u) {
                const __m512i vc = zmm_broadcast_u8(coeffs[coff + 3u]);
                a3_0 = _mm512_xor_si512(a3_0, _mm512_gf2p8mul_epi8(s0, vc));
                a3_1 = _mm512_xor_si512(a3_1, _mm512_gf2p8mul_epi8(s1, vc));
            }
        }

        store_vec512<DoNt>(dsts[0] + idx, a0_0);
        store_vec512<DoNt>(dsts[0] + idx + 64, a0_1);
        if constexpr (NOut >= 2u) {
            store_vec512<DoNt>(dsts[1] + idx, a1_0);
            store_vec512<DoNt>(dsts[1] + idx + 64, a1_1);
        }
        if constexpr (NOut >= 3u) {
            store_vec512<DoNt>(dsts[2] + idx, a2_0);
            store_vec512<DoNt>(dsts[2] + idx + 64, a2_1);
        }
        if constexpr (NOut >= 4u) {
            store_vec512<DoNt>(dsts[3] + idx, a3_0);
            store_vec512<DoNt>(dsts[3] + idx + 64, a3_1);
        }
    }

    if (idx + 64 <= end) {
        __m512i a0 = FirstBatch ? _mm512_setzero_si512()
                                : _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[0] + idx));
        __m512i a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512();
        __m512i a3 = _mm512_setzero_si512();
        if constexpr (!FirstBatch && NOut >= 2u) {
            a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[1] + idx));
        }
        if constexpr (!FirstBatch && NOut >= 3u) {
            a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[2] + idx));
        }
        if constexpr (!FirstBatch && NOut >= 4u) {
            a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[3] + idx));
        }
        uint32_t j = 0;
        for (; j + 2u <= count; j += 2u) {
            const __m512i sa = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j] + idx));
            const __m512i sb = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j + 1u] + idx));
            const size_t coff = static_cast<size_t>(j) * 4u;
            a0 = zmm_xor3(a0,
                          _mm512_gf2p8mul_epi8(sa, zmm_broadcast_u8(coeffs[coff + 0u])),
                          _mm512_gf2p8mul_epi8(sb, zmm_broadcast_u8(coeffs[coff + 4u])));
            if constexpr (NOut >= 2u) {
                a1 = zmm_xor3(a1,
                              _mm512_gf2p8mul_epi8(sa, zmm_broadcast_u8(coeffs[coff + 1u])),
                              _mm512_gf2p8mul_epi8(sb, zmm_broadcast_u8(coeffs[coff + 5u])));
            }
            if constexpr (NOut >= 3u) {
                a2 = zmm_xor3(a2,
                              _mm512_gf2p8mul_epi8(sa, zmm_broadcast_u8(coeffs[coff + 2u])),
                              _mm512_gf2p8mul_epi8(sb, zmm_broadcast_u8(coeffs[coff + 6u])));
            }
            if constexpr (NOut >= 4u) {
                a3 = zmm_xor3(a3,
                              _mm512_gf2p8mul_epi8(sa, zmm_broadcast_u8(coeffs[coff + 3u])),
                              _mm512_gf2p8mul_epi8(sb, zmm_broadcast_u8(coeffs[coff + 7u])));
            }
        }
        if (j < count) {
            const __m512i s = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j] + idx));
            const size_t coff = static_cast<size_t>(j) * 4u;
            a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(s, zmm_broadcast_u8(coeffs[coff + 0u])));
            if constexpr (NOut >= 2u) {
                a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(s, zmm_broadcast_u8(coeffs[coff + 1u])));
            }
            if constexpr (NOut >= 3u) {
                a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(s, zmm_broadcast_u8(coeffs[coff + 2u])));
            }
            if constexpr (NOut >= 4u) {
                a3 = _mm512_xor_si512(a3, _mm512_gf2p8mul_epi8(s, zmm_broadcast_u8(coeffs[coff + 3u])));
            }
        }
        store_vec512<DoNt>(dsts[0] + idx, a0);
        if constexpr (NOut >= 2u) store_vec512<DoNt>(dsts[1] + idx, a1);
        if constexpr (NOut >= 3u) store_vec512<DoNt>(dsts[2] + idx, a2);
        if constexpr (NOut >= 4u) store_vec512<DoNt>(dsts[3] + idx, a3);
    }
}

// Spill-free 8-output GF(2^8) AVX-512+GFNI accumulator (8-byte coeff stride: coeffs[j * 8 + m]).
// 64 B main loop with 2-source vpternlogd fusion: 8 ZMM accs + 2 ZMM srcs + temps <= 28/32 ZMMs
// (strictly 0 ZMM spills on both GCC 13 and Clang 20!).
template <bool FirstBatch, bool DoNt>
CHEETAH_NOINLINE void bary_accum_8_gf8_512_t(uint8_t* const* __restrict dsts,
                                             const uint8_t* const* __restrict srcs,
                                             const uint8_t* __restrict coeffs,
                                             uint32_t count,
                                             size_t off,
                                             size_t len) noexcept {
    size_t idx = off;
    const size_t end = off + len;

    for (; idx + 64 <= end; idx += 64) {
        __m512i a0 = FirstBatch ? _mm512_setzero_si512() : _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[0] + idx));
        __m512i a1 = FirstBatch ? _mm512_setzero_si512() : _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[1] + idx));
        __m512i a2 = FirstBatch ? _mm512_setzero_si512() : _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[2] + idx));
        __m512i a3 = FirstBatch ? _mm512_setzero_si512() : _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[3] + idx));
        __m512i a4 = FirstBatch ? _mm512_setzero_si512() : _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[4] + idx));
        __m512i a5 = FirstBatch ? _mm512_setzero_si512() : _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[5] + idx));
        __m512i a6 = FirstBatch ? _mm512_setzero_si512() : _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[6] + idx));
        __m512i a7 = FirstBatch ? _mm512_setzero_si512() : _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[7] + idx));

        uint32_t j = 0;
        for (; j + 2u <= count; j += 2u) {
            const __m512i sa = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j] + idx));
            const __m512i sb = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j + 1u] + idx));
            const uint8_t* ca = coeffs + static_cast<size_t>(j) * 8u;
            const uint8_t* cb = ca + 8u;
            a0 = zmm_xor3(a0, _mm512_gf2p8mul_epi8(sa, zmm_broadcast_u8(ca[0])), _mm512_gf2p8mul_epi8(sb, zmm_broadcast_u8(cb[0])));
            a1 = zmm_xor3(a1, _mm512_gf2p8mul_epi8(sa, zmm_broadcast_u8(ca[1])), _mm512_gf2p8mul_epi8(sb, zmm_broadcast_u8(cb[1])));
            a2 = zmm_xor3(a2, _mm512_gf2p8mul_epi8(sa, zmm_broadcast_u8(ca[2])), _mm512_gf2p8mul_epi8(sb, zmm_broadcast_u8(cb[2])));
            a3 = zmm_xor3(a3, _mm512_gf2p8mul_epi8(sa, zmm_broadcast_u8(ca[3])), _mm512_gf2p8mul_epi8(sb, zmm_broadcast_u8(cb[3])));
            a4 = zmm_xor3(a4, _mm512_gf2p8mul_epi8(sa, zmm_broadcast_u8(ca[4])), _mm512_gf2p8mul_epi8(sb, zmm_broadcast_u8(cb[4])));
            a5 = zmm_xor3(a5, _mm512_gf2p8mul_epi8(sa, zmm_broadcast_u8(ca[5])), _mm512_gf2p8mul_epi8(sb, zmm_broadcast_u8(cb[5])));
            a6 = zmm_xor3(a6, _mm512_gf2p8mul_epi8(sa, zmm_broadcast_u8(ca[6])), _mm512_gf2p8mul_epi8(sb, zmm_broadcast_u8(cb[6])));
            a7 = zmm_xor3(a7, _mm512_gf2p8mul_epi8(sa, zmm_broadcast_u8(ca[7])), _mm512_gf2p8mul_epi8(sb, zmm_broadcast_u8(cb[7])));
        }
        if (j < count) {
            const __m512i s = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j] + idx));
            const uint8_t* c = coeffs + static_cast<size_t>(j) * 8u;
            a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(s, zmm_broadcast_u8(c[0])));
            a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(s, zmm_broadcast_u8(c[1])));
            a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(s, zmm_broadcast_u8(c[2])));
            a3 = _mm512_xor_si512(a3, _mm512_gf2p8mul_epi8(s, zmm_broadcast_u8(c[3])));
            a4 = _mm512_xor_si512(a4, _mm512_gf2p8mul_epi8(s, zmm_broadcast_u8(c[4])));
            a5 = _mm512_xor_si512(a5, _mm512_gf2p8mul_epi8(s, zmm_broadcast_u8(c[5])));
            a6 = _mm512_xor_si512(a6, _mm512_gf2p8mul_epi8(s, zmm_broadcast_u8(c[6])));
            a7 = _mm512_xor_si512(a7, _mm512_gf2p8mul_epi8(s, zmm_broadcast_u8(c[7])));
        }
        store_vec512<DoNt>(dsts[0] + idx, a0);
        store_vec512<DoNt>(dsts[1] + idx, a1);
        store_vec512<DoNt>(dsts[2] + idx, a2);
        store_vec512<DoNt>(dsts[3] + idx, a3);
        store_vec512<DoNt>(dsts[4] + idx, a4);
        store_vec512<DoNt>(dsts[5] + idx, a5);
        store_vec512<DoNt>(dsts[6] + idx, a6);
        store_vec512<DoNt>(dsts[7] + idx, a7);
    }
}

}  // namespace

// ============================================================================
// Public Group A: Memory / Scale / GL8 / RAID-5
// ============================================================================

CHEETAH_NOINLINE void copy_mem_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept {
    size_t pos = 0;
    for (; pos + 256 <= bytes; pos += 256) {
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
        const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 64));
        const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 128));
        const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 192));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), v0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 64), v1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 128), v2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 192), v3);
    }
    for (; pos + 64 <= bytes; pos += 64) {
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos),
                            _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos)));
    }
    if (pos + 32 <= bytes) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos)));
    }
}

CHEETAH_NOINLINE void store_mem_nt_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept {
    if ((reinterpret_cast<uintptr_t>(dst) & 63u) != 0u) {
        copy_mem_avx2(dst, src, bytes);
        return;
    }
    size_t pos = 0;
    for (; pos + 256 <= bytes; pos += 256) {
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
        const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 64));
        const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 128));
        const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 192));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos), v0);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 64), v1);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 128), v2);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 192), v3);
    }
    for (; pos + 64 <= bytes; pos += 64) {
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos),
                            _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos)));
    }
    if (pos + 32 <= bytes) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos)));
    }
}

CHEETAH_NOINLINE void xor_mem_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept {
    size_t pos = 0;
    for (; pos + 256 <= bytes; pos += 256) {
        const __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + pos));
        const __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + pos + 64));
        const __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + pos + 128));
        const __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + pos + 192));
        const __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
        const __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 64));
        const __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 128));
        const __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 192));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_xor_si512(a0, b0));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 64), _mm512_xor_si512(a1, b1));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 128), _mm512_xor_si512(a2, b2));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 192), _mm512_xor_si512(a3, b3));
    }
    for (; pos + 64 <= bytes; pos += 64) {
        const __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + pos));
        const __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_xor_si512(a0, b0));
    }
    if (pos + 32 <= bytes) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_xor_si256(a0, b0));
    }
}

void sfence_x86() noexcept { _mm_sfence(); }

CHEETAH_NOINLINE void gf256_scale_mem_gfni(uint8_t* dst, const uint8_t* src, uint8_t c, size_t bytes) noexcept {
    if (c == 0) { std::memset(dst, 0, bytes); return; }
    if (c == 1) { if (dst != src) copy_mem_avx2(dst, src, bytes); return; }
    const __m512i vc = zmm_broadcast_u8(c);
    size_t pos = 0;
    for (; pos + 256 <= bytes; pos += 256) {
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
        const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 64));
        const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 128));
        const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 192));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8mul_epi8(v0, vc));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 64), _mm512_gf2p8mul_epi8(v1, vc));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 128), _mm512_gf2p8mul_epi8(v2, vc));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 192), _mm512_gf2p8mul_epi8(v3, vc));
    }
    for (; pos + 64 <= bytes; pos += 64) {
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8mul_epi8(v0, vc));
    }
    if (pos + 32 <= bytes) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos),
                            _mm256_gf2p8mul_epi8(v0, _mm512_castsi512_si256(vc)));
    }
}

CHEETAH_NOINLINE void gf256_scale_store_nt_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, size_t bytes) noexcept {
    if ((reinterpret_cast<uintptr_t>(dst) & 63u) != 0u) {
        gf256_scale_mem_gfni(dst, src, c, bytes);
        return;
    }
    if (c == 0) {
        const __m512i z = _mm512_setzero_si512();
        size_t pos = 0;
        for (; pos + 256 <= bytes; pos += 256) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos), z);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 64), z);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 128), z);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 192), z);
        }
        for (; pos + 64 <= bytes; pos += 64) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos), z);
        }
        return;
    }
    if (c == 1) { store_mem_nt_avx2(dst, src, bytes); return; }
    const __m512i vc = zmm_broadcast_u8(c);
    size_t pos = 0;
    for (; pos + 256 <= bytes; pos += 256) {
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
        const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 64));
        const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 128));
        const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 192));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8mul_epi8(v0, vc));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 64), _mm512_gf2p8mul_epi8(v1, vc));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 128), _mm512_gf2p8mul_epi8(v2, vc));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 192), _mm512_gf2p8mul_epi8(v3, vc));
    }
    for (; pos + 64 <= bytes; pos += 64) {
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8mul_epi8(v0, vc));
    }
}

CHEETAH_NOINLINE void gf256_scale_xor_mem_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, size_t bytes) noexcept {
    if (c == 0) return;
    if (c == 1) { xor_mem_avx2(dst, src, bytes); return; }
    const __m512i vc = zmm_broadcast_u8(c);
    size_t pos = 0;
    for (; pos + 256 <= bytes; pos += 256) {
        const __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + pos));
        const __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + pos + 64));
        const __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + pos + 128));
        const __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + pos + 192));
        const __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
        const __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 64));
        const __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 128));
        const __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 192));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(b0, vc)));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 64), _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(b1, vc)));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 128), _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(b2, vc)));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 192), _mm512_xor_si512(a3, _mm512_gf2p8mul_epi8(b3, vc)));
    }
    for (; pos + 64 <= bytes; pos += 64) {
        const __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + pos));
        const __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(b0, vc)));
    }
    if (pos + 32 <= bytes) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos),
                            _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(b0, _mm512_castsi512_si256(vc))));
    }
}

CHEETAH_NOINLINE void gf256_xor_scale_inplace_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, size_t bytes) noexcept {
    if (c == 0) { std::memset(dst, 0, bytes); return; }
    if (c == 1) { xor_mem_avx2(dst, src, bytes); return; }
    const __m512i vc = zmm_broadcast_u8(c);
    size_t pos = 0;
    for (; pos + 256 <= bytes; pos += 256) {
        const __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + pos));
        const __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + pos + 64));
        const __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + pos + 128));
        const __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + pos + 192));
        const __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
        const __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 64));
        const __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 128));
        const __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 192));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, b0), vc));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 64), _mm512_gf2p8mul_epi8(_mm512_xor_si512(a1, b1), vc));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 128), _mm512_gf2p8mul_epi8(_mm512_xor_si512(a2, b2), vc));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 192), _mm512_gf2p8mul_epi8(_mm512_xor_si512(a3, b3), vc));
    }
    for (; pos + 64 <= bytes; pos += 64) {
        const __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + pos));
        const __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, b0), vc));
    }
    if (pos + 32 <= bytes) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos),
                            _mm256_gf2p8mul_epi8(_mm256_xor_si256(a0, b0), _mm512_castsi512_si256(vc)));
    }
}

CHEETAH_NOINLINE void gf256_gl8_load_scale_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint64_t mat, uint8_t c, size_t bytes) noexcept {
    if (c == 0) { std::memset(dst, 0, bytes); return; }
    const __m512i vmat = _mm512_set1_epi64(static_cast<long long>(mat));
    if (c == 1) {
        size_t pos = 0;
        for (; pos + 256 <= bytes; pos += 256) {
            const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
            const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 64));
            const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 128));
            const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 192));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8affine_epi64_epi8(v0, vmat, 0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 64), _mm512_gf2p8affine_epi64_epi8(v1, vmat, 0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 128), _mm512_gf2p8affine_epi64_epi8(v2, vmat, 0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 192), _mm512_gf2p8affine_epi64_epi8(v3, vmat, 0));
        }
        for (; pos + 64 <= bytes; pos += 64) {
            const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8affine_epi64_epi8(v0, vmat, 0));
        }
        return;
    }
    const __m512i vc = zmm_broadcast_u8(c);
    size_t pos = 0;
    for (; pos + 256 <= bytes; pos += 256) {
        const __m512i t0 = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos)), vmat, 0);
        const __m512i t1 = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 64)), vmat, 0);
        const __m512i t2 = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 128)), vmat, 0);
        const __m512i t3 = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 192)), vmat, 0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8mul_epi8(t0, vc));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 64), _mm512_gf2p8mul_epi8(t1, vc));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 128), _mm512_gf2p8mul_epi8(t2, vc));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 192), _mm512_gf2p8mul_epi8(t3, vc));
    }
    for (; pos + 64 <= bytes; pos += 64) {
        const __m512i t0 = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos)), vmat, 0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8mul_epi8(t0, vc));
    }
}

CHEETAH_NOINLINE void gf256_scale_gl8_store_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, uint64_t mat_inv, size_t bytes, bool nt_store) noexcept {
    const bool do_nt = nt_store && ((reinterpret_cast<uintptr_t>(dst) & 63u) == 0u);
    if (c == 0) {
        if (do_nt) {
            const __m512i z = _mm512_setzero_si512();
            size_t pos = 0;
            for (; pos + 256 <= bytes; pos += 256) {
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos), z);
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 64), z);
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 128), z);
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 192), z);
            }
            for (; pos + 64 <= bytes; pos += 64) {
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos), z);
            }
        } else {
            std::memset(dst, 0, bytes);
        }
        return;
    }
    const __m512i vmat = _mm512_set1_epi64(static_cast<long long>(mat_inv));
    if (c == 1) {
        size_t pos = 0;
        if (do_nt) {
            for (; pos + 256 <= bytes; pos += 256) {
                const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
                const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 64));
                const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 128));
                const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 192));
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8affine_epi64_epi8(v0, vmat, 0));
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 64), _mm512_gf2p8affine_epi64_epi8(v1, vmat, 0));
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 128), _mm512_gf2p8affine_epi64_epi8(v2, vmat, 0));
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 192), _mm512_gf2p8affine_epi64_epi8(v3, vmat, 0));
            }
            for (; pos + 64 <= bytes; pos += 64) {
                const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8affine_epi64_epi8(v0, vmat, 0));
            }
        } else {
            for (; pos + 256 <= bytes; pos += 256) {
                const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
                const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 64));
                const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 128));
                const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 192));
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8affine_epi64_epi8(v0, vmat, 0));
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 64), _mm512_gf2p8affine_epi64_epi8(v1, vmat, 0));
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 128), _mm512_gf2p8affine_epi64_epi8(v2, vmat, 0));
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 192), _mm512_gf2p8affine_epi64_epi8(v3, vmat, 0));
            }
            for (; pos + 64 <= bytes; pos += 64) {
                const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8affine_epi64_epi8(v0, vmat, 0));
            }
        }
        return;
    }
    const __m512i vc = zmm_broadcast_u8(c);
    size_t pos = 0;
    if (do_nt) {
        for (; pos + 256 <= bytes; pos += 256) {
            const __m512i v0 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos)), vc);
            const __m512i v1 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 64)), vc);
            const __m512i v2 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 128)), vc);
            const __m512i v3 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 192)), vc);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8affine_epi64_epi8(v0, vmat, 0));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 64), _mm512_gf2p8affine_epi64_epi8(v1, vmat, 0));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 128), _mm512_gf2p8affine_epi64_epi8(v2, vmat, 0));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 192), _mm512_gf2p8affine_epi64_epi8(v3, vmat, 0));
        }
        for (; pos + 64 <= bytes; pos += 64) {
            const __m512i v0 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos)), vc);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8affine_epi64_epi8(v0, vmat, 0));
        }
    } else {
        for (; pos + 256 <= bytes; pos += 256) {
            const __m512i v0 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos)), vc);
            const __m512i v1 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 64)), vc);
            const __m512i v2 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 128)), vc);
            const __m512i v3 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 192)), vc);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8affine_epi64_epi8(v0, vmat, 0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 64), _mm512_gf2p8affine_epi64_epi8(v1, vmat, 0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 128), _mm512_gf2p8affine_epi64_epi8(v2, vmat, 0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 192), _mm512_gf2p8affine_epi64_epi8(v3, vmat, 0));
        }
        for (; pos + 64 <= bytes; pos += 64) {
            const __m512i v0 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos)), vc);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_gf2p8affine_epi64_epi8(v0, vmat, 0));
        }
    }
}

void raid5_xor_batch_avx2(uint8_t* __restrict dst, const uint8_t* const* srcs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept {
    if (count == 0 || len == 0) return;
    const bool do_nt = nt_store && ((reinterpret_cast<uintptr_t>(dst + off) & 63u) == 0u);
    if (first_batch) {
        if (do_nt) raid5_xor_batch_512_t<true, true>(dst, srcs, count, off, len);
        else raid5_xor_batch_512_t<true, false>(dst, srcs, count, off, len);
    } else {
        if (do_nt) raid5_xor_batch_512_t<false, true>(dst, srcs, count, off, len);
        else raid5_xor_batch_512_t<false, false>(dst, srcs, count, off, len);
    }
}

// ============================================================================
// Public Group B: Barycentric Accumulators
// ============================================================================

void bary_accum_1_gf8_gfni(uint8_t* __restrict dst0, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept {
    if (len == 0) return;
    const bool do_nt = nt_store && ((reinterpret_cast<uintptr_t>(dst0 + off) & 63u) == 0u);
    if (count == 0) { if (first_batch) zero_fill_gf8_512(dst0 + off, len, do_nt); return; }
    uint8_t* dsts[1] = {dst0};
    if (first_batch) {
        if (do_nt) bary_accum_gf8_512_t<1u, true, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_gf8_512_t<1u, true, false>(dsts, srcs, coeffs, count, off, len);
    } else {
        if (do_nt) bary_accum_gf8_512_t<1u, false, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_gf8_512_t<1u, false, false>(dsts, srcs, coeffs, count, off, len);
    }
}

void bary_accum_2_gf8_gfni(uint8_t* __restrict dst0, uint8_t* __restrict dst1, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept {
    if (len == 0) return;
    const bool do_nt = nt_store && (((reinterpret_cast<uintptr_t>(dst0 + off) | reinterpret_cast<uintptr_t>(dst1 + off)) & 63u) == 0u);
    if (count == 0) {
        if (first_batch) { zero_fill_gf8_512(dst0 + off, len, do_nt); zero_fill_gf8_512(dst1 + off, len, do_nt); }
        return;
    }
    uint8_t* dsts[2] = {dst0, dst1};
    if (first_batch) {
        if (do_nt) bary_accum_gf8_512_t<2u, true, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_gf8_512_t<2u, true, false>(dsts, srcs, coeffs, count, off, len);
    } else {
        if (do_nt) bary_accum_gf8_512_t<2u, false, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_gf8_512_t<2u, false, false>(dsts, srcs, coeffs, count, off, len);
    }
}

void bary_accum_3_gf8_gfni(uint8_t* __restrict dst0, uint8_t* __restrict dst1, uint8_t* __restrict dst2, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept {
    if (len == 0) return;
    const bool do_nt = nt_store && (((reinterpret_cast<uintptr_t>(dst0 + off) | reinterpret_cast<uintptr_t>(dst1 + off) | reinterpret_cast<uintptr_t>(dst2 + off)) & 63u) == 0u);
    if (count == 0) {
        if (first_batch) {
            zero_fill_gf8_512(dst0 + off, len, do_nt); zero_fill_gf8_512(dst1 + off, len, do_nt);
            zero_fill_gf8_512(dst2 + off, len, do_nt);
        }
        return;
    }
    uint8_t* dsts[3] = {dst0, dst1, dst2};
    if (first_batch) {
        if (do_nt) bary_accum_gf8_512_t<3u, true, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_gf8_512_t<3u, true, false>(dsts, srcs, coeffs, count, off, len);
    } else {
        if (do_nt) bary_accum_gf8_512_t<3u, false, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_gf8_512_t<3u, false, false>(dsts, srcs, coeffs, count, off, len);
    }
}

void bary_accum_4_gf8_gfni(uint8_t* __restrict dst0, uint8_t* __restrict dst1, uint8_t* __restrict dst2, uint8_t* __restrict dst3, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept {
    if (len == 0) return;
    const bool do_nt = nt_store && (((reinterpret_cast<uintptr_t>(dst0 + off) | reinterpret_cast<uintptr_t>(dst1 + off) | reinterpret_cast<uintptr_t>(dst2 + off) | reinterpret_cast<uintptr_t>(dst3 + off)) & 63u) == 0u);
    if (count == 0) {
        if (first_batch) {
            zero_fill_gf8_512(dst0 + off, len, do_nt); zero_fill_gf8_512(dst1 + off, len, do_nt);
            zero_fill_gf8_512(dst2 + off, len, do_nt); zero_fill_gf8_512(dst3 + off, len, do_nt);
        }
        return;
    }
    uint8_t* dsts[4] = {dst0, dst1, dst2, dst3};
    if (first_batch) {
        if (do_nt) bary_accum_gf8_512_t<4u, true, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_gf8_512_t<4u, true, false>(dsts, srcs, coeffs, count, off, len);
    } else {
        if (do_nt) bary_accum_gf8_512_t<4u, false, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_gf8_512_t<4u, false, false>(dsts, srcs, coeffs, count, off, len);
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
    const bool do_nt = nt_store && ((mask & 63u) == 0u);
    if (count == 0) {
        if (first_batch) {
            for (uint32_t m = 0u; m < 8u; ++m) zero_fill_gf8_512(dsts[m] + off, len, do_nt);
        }
        return;
    }
    if (first_batch) {
        if (do_nt) bary_accum_8_gf8_512_t<true, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_8_gf8_512_t<true, false>(dsts, srcs, coeffs, count, off, len);
    } else {
        if (do_nt) bary_accum_8_gf8_512_t<false, true>(dsts, srcs, coeffs, count, off, len);
        else bary_accum_8_gf8_512_t<false, false>(dsts, srcs, coeffs, count, off, len);
    }
}

// ============================================================================
// Public Group C: Radix-2 Butterflies (all 11 variants)
// ============================================================================

void gf256_r2_fwd_gfni(uint8_t* px, uint8_t* py, uint8_t tw, size_t bytes, size_t pf_bytes, uint8_t unroll) noexcept {
    if (tw == 0) { xor_mem_avx2(py, px, bytes); return; }
    if (tw == 1) { gf256_r2_fwd_unit_512(px, py, bytes); return; }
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
    if (tw == 1) { gf256_r2_inv_unit_512(px, py, bytes); return; }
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
    const __m512i vw = zmm_broadcast_u8(tw);
    size_t pos = 0;
    for (; pos + 256 <= bytes; pos += 256) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
        const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 64));
        const __m512i x2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 128));
        const __m512i x3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 192));
        const __m512i d0 = _mm512_xor_si512(x0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos)));
        const __m512i d1 = _mm512_xor_si512(x1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 64)));
        const __m512i d2 = _mm512_xor_si512(x2, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 128)));
        const __m512i d3 = _mm512_xor_si512(x3, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 192)));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos),
                            _mm512_xor_si512(x0, _mm512_gf2p8mul_epi8(d0, vw)));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 64),
                            _mm512_xor_si512(x1, _mm512_gf2p8mul_epi8(d1, vw)));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 128),
                            _mm512_xor_si512(x2, _mm512_gf2p8mul_epi8(d2, vw)));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 192),
                            _mm512_xor_si512(x3, _mm512_gf2p8mul_epi8(d3, vw)));
    }
    for (; pos + 64 <= bytes; pos += 64) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
        const __m512i d0 = _mm512_xor_si512(x0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos)));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos),
                            _mm512_xor_si512(x0, _mm512_gf2p8mul_epi8(d0, vw)));
    }
    if (pos + 32 <= bytes) {
        const __m256i vw256 = _mm512_castsi512_si256(vw);
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i d0 = _mm256_xor_si256(x0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos),
                            _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(d0, vw256)));
    }
}

CHEETAH_NOINLINE void gf256_r2_fwd_lo_only_oop_gfni(uint8_t* __restrict dst, const uint8_t* __restrict px, const uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept {
    if (tw == 0) { copy_mem_avx2(dst, px, bytes); return; }
    if (tw == 1) {
        size_t pos = 0;
        for (; pos + 256 <= bytes; pos += 256) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
            const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 64));
            const __m512i x2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 128));
            const __m512i x3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 192));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
            const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 64));
            const __m512i y2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 128));
            const __m512i y3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 192));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_xor_si512(x0, y0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 64), _mm512_xor_si512(x1, y1));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 128), _mm512_xor_si512(x2, y2));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 192), _mm512_xor_si512(x3, y3));
        }
        for (; pos + 64 <= bytes; pos += 64) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_xor_si512(x0, y0));
        }
        if (pos + 32 <= bytes) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_xor_si256(x0, y0));
        }
        return;
    }
    const __m512i vw = zmm_broadcast_u8(tw);
    size_t pos = 0;
    for (; pos + 256 <= bytes; pos += 256) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
        const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 64));
        const __m512i x2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 128));
        const __m512i x3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 192));
        const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
        const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 64));
        const __m512i y2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 128));
        const __m512i y3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 192));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_xor_si512(x0, _mm512_gf2p8mul_epi8(y0, vw)));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 64), _mm512_xor_si512(x1, _mm512_gf2p8mul_epi8(y1, vw)));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 128), _mm512_xor_si512(x2, _mm512_gf2p8mul_epi8(y2, vw)));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 192), _mm512_xor_si512(x3, _mm512_gf2p8mul_epi8(y3, vw)));
    }
    for (; pos + 64 <= bytes; pos += 64) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
        const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_xor_si512(x0, _mm512_gf2p8mul_epi8(y0, vw)));
    }
    if (pos + 32 <= bytes) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos),
                            _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(y0, _mm512_castsi512_si256(vw))));
    }
}

CHEETAH_NOINLINE void gf256_r2_fwd_oop_gfni(uint8_t* __restrict dx, uint8_t* __restrict dy, const uint8_t* __restrict px, const uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept {
    gf256_r2_fwd_two_out_t<false>(dx, dy, px, py, tw, bytes);
}

CHEETAH_NOINLINE void gf256_r2_inv_zero_hi_gfni(uint8_t* __restrict px, uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept {
    if (tw == 0) { copy_mem_avx2(py, px, bytes); return; }
    if (tw == 1) { copy_mem_avx2(py, px, bytes); std::memset(px, 0, bytes); return; }
    const __m512i vscale = zmm_broadcast_u8(static_cast<uint8_t>(1u ^ tw));
    size_t pos = 0;
    for (; pos + 256 <= bytes; pos += 256) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
        const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 64));
        const __m512i x2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 128));
        const __m512i x3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 192));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos), x0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos + 64), x1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos + 128), x2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos + 192), x3);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos), _mm512_gf2p8mul_epi8(x0, vscale));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 64), _mm512_gf2p8mul_epi8(x1, vscale));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 128), _mm512_gf2p8mul_epi8(x2, vscale));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos + 192), _mm512_gf2p8mul_epi8(x3, vscale));
    }
    for (; pos + 64 <= bytes; pos += 64) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(py + pos), x0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(px + pos), _mm512_gf2p8mul_epi8(x0, vscale));
    }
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
        gf256_r2_inv_one_valid_512(dst_x, dst_y, src_x + src_off, static_cast<uint8_t>(1u ^ tw), bytes);
        return;
    }
    if (!src_x) {
        gf256_r2_inv_one_valid_512(dst_x, dst_y, src_y + src_off, tw, bytes);
        return;
    }
    const uint8_t* px = src_x + src_off;
    const uint8_t* py = src_y + src_off;
    if (tw == 0u) {
        size_t pos = 0;
        for (; pos + 128 <= bytes; pos += 128) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
            const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 64));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
            const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 64));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos), x0);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos + 64), x1);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos), _mm512_xor_si512(x0, y0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos + 64), _mm512_xor_si512(x1, y1));
        }
        for (; pos + 64 <= bytes; pos += 64) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos), x0);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos), _mm512_xor_si512(x0, y0));
        }
        if (pos + 32 <= bytes) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos), x0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos), _mm256_xor_si256(x0, y0));
        }
        return;
    }
    if (tw == 1u) {
        size_t pos = 0;
        for (; pos + 128 <= bytes; pos += 128) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
            const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 64));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
            const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 64));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos), y0);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos + 64), y1);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos), _mm512_xor_si512(x0, y0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos + 64), _mm512_xor_si512(x1, y1));
        }
        for (; pos + 64 <= bytes; pos += 64) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos), y0);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos), _mm512_xor_si512(x0, y0));
        }
        if (pos + 32 <= bytes) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos), y0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos), _mm256_xor_si256(x0, y0));
        }
        return;
    }
    const __m512i vw = zmm_broadcast_u8(tw);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
        const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos + 64));
        const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
        const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos + 64));
        const __m512i ny0 = _mm512_xor_si512(y0, x0);
        const __m512i ny1 = _mm512_xor_si512(y1, x1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos), ny0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos + 64), ny1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos), _mm512_xor_si512(x0, _mm512_gf2p8mul_epi8(ny0, vw)));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos + 64), _mm512_xor_si512(x1, _mm512_gf2p8mul_epi8(ny1, vw)));
    }
    for (; pos + 64 <= bytes; pos += 64) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(px + pos));
        const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(py + pos));
        const __m512i ny0 = _mm512_xor_si512(y0, x0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_y + pos), ny0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_x + pos), _mm512_xor_si512(x0, _mm512_gf2p8mul_epi8(ny0, vw)));
    }
    if (pos + 32 <= bytes) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i ny0 = _mm256_xor_si256(y0, x0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y + pos), ny0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_x + pos),
                            _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(ny0, _mm512_castsi512_si256(vw))));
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
        for (; pos + 128 <= bytes; pos += 128) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
            const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos + 64));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos));
            const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos + 64));
            const __m512i ax0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_x + pos));
            const __m512i ax1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_x + pos + 64));
            const __m512i ay0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_y + pos));
            const __m512i ay1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_y + pos + 64));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_x + pos), _mm512_xor_si512(ax0, x0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_x + pos + 64), _mm512_xor_si512(ax1, x1));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_y + pos), zmm_xor3(ay0, x0, y0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_y + pos + 64), zmm_xor3(ay1, x1, y1));
        }
        for (; pos + 64 <= bytes; pos += 64) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos));
            const __m512i ax0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_x + pos));
            const __m512i ay0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_y + pos));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_x + pos), _mm512_xor_si512(ax0, x0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_y + pos), zmm_xor3(ay0, x0, y0));
        }
        if (pos + 32 <= bytes) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
            const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos));
            const __m256i ay0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos), _mm256_xor_si256(ax0, x0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos), ymm_xor3(ay0, x0, y0));
        }
        return;
    }
    if (tw == 1u) {
        size_t pos = 0;
        for (; pos + 128 <= bytes; pos += 128) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
            const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos + 64));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos));
            const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos + 64));
            const __m512i ax0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_x + pos));
            const __m512i ax1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_x + pos + 64));
            const __m512i ay0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_y + pos));
            const __m512i ay1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_y + pos + 64));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_x + pos), _mm512_xor_si512(ax0, y0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_x + pos + 64), _mm512_xor_si512(ax1, y1));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_y + pos), zmm_xor3(ay0, x0, y0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_y + pos + 64), zmm_xor3(ay1, x1, y1));
        }
        for (; pos + 64 <= bytes; pos += 64) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
            const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos));
            const __m512i ax0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_x + pos));
            const __m512i ay0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_y + pos));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_x + pos), _mm512_xor_si512(ax0, y0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_y + pos), zmm_xor3(ay0, x0, y0));
        }
        if (pos + 32 <= bytes) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
            const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos));
            const __m256i ay0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos), _mm256_xor_si256(ax0, y0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos), ymm_xor3(ay0, x0, y0));
        }
        return;
    }
    const __m512i vw = zmm_broadcast_u8(tw);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
        const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos + 64));
        const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos));
        const __m512i y1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos + 64));
        const __m512i ny0 = _mm512_xor_si512(y0, x0);
        const __m512i ny1 = _mm512_xor_si512(y1, x1);
        const __m512i p0 = _mm512_gf2p8mul_epi8(ny0, vw);
        const __m512i p1 = _mm512_gf2p8mul_epi8(ny1, vw);
        const __m512i ax0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_x + pos));
        const __m512i ax1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_x + pos + 64));
        const __m512i ay0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_y + pos));
        const __m512i ay1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_y + pos + 64));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_x + pos), zmm_xor3(ax0, x0, p0));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_x + pos + 64), zmm_xor3(ax1, x1, p1));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_y + pos), _mm512_xor_si512(ay0, ny0));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_y + pos + 64), _mm512_xor_si512(ay1, ny1));
    }
    for (; pos + 64 <= bytes; pos += 64) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
        const __m512i y0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_y + pos));
        const __m512i ny0 = _mm512_xor_si512(y0, x0);
        const __m512i p0 = _mm512_gf2p8mul_epi8(ny0, vw);
        const __m512i ax0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_x + pos));
        const __m512i ay0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_y + pos));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_x + pos), zmm_xor3(ax0, x0, p0));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_y + pos), _mm512_xor_si512(ay0, ny0));
    }
    if (pos + 32 <= bytes) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y + pos));
        const __m256i ny0 = _mm256_xor_si256(y0, x0);
        const __m256i p0 = _mm256_gf2p8mul_epi8(ny0, _mm512_castsi512_si256(vw));
        const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos));
        const __m256i ay0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos), ymm_xor3(ax0, x0, p0));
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
        for (; pos + 128 <= bytes; pos += 128) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
            const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos + 64));
            const __m512i ax0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_x + pos));
            const __m512i ax1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_x + pos + 64));
            const __m512i ay0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_y + pos));
            const __m512i ay1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_y + pos + 64));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_x + pos), _mm512_xor_si512(ax0, x0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_x + pos + 64), _mm512_xor_si512(ax1, x1));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_y + pos), _mm512_xor_si512(ay0, x0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_y + pos + 64), _mm512_xor_si512(ay1, x1));
        }
        for (; pos + 64 <= bytes; pos += 64) {
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
            const __m512i ax0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_x + pos));
            const __m512i ay0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_y + pos));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_x + pos), _mm512_xor_si512(ax0, x0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_y + pos), _mm512_xor_si512(ay0, x0));
        }
        if (pos + 32 <= bytes) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
            const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos));
            const __m256i ay0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos), _mm256_xor_si256(ax0, x0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos), _mm256_xor_si256(ay0, x0));
        }
        return;
    }
    const __m512i vscale = zmm_broadcast_u8(static_cast<uint8_t>(1u ^ tw));
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
        const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos + 64));
        const __m512i ax0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_x + pos));
        const __m512i ax1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_x + pos + 64));
        const __m512i ay0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_y + pos));
        const __m512i ay1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_y + pos + 64));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_y + pos), _mm512_xor_si512(ay0, x0));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_y + pos + 64), _mm512_xor_si512(ay1, x1));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_x + pos), _mm512_xor_si512(ax0, _mm512_gf2p8mul_epi8(x0, vscale)));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_x + pos + 64), _mm512_xor_si512(ax1, _mm512_gf2p8mul_epi8(x1, vscale)));
    }
    for (; pos + 64 <= bytes; pos += 64) {
        const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_x + pos));
        const __m512i ax0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_x + pos));
        const __m512i ay0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc_y + pos));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_y + pos), _mm512_xor_si512(ay0, x0));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc_x + pos), _mm512_xor_si512(ax0, _mm512_gf2p8mul_epi8(x0, vscale)));
    }
    if (pos + 32 <= bytes) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_x + pos));
        const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_x + pos));
        const __m256i ay0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_y + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_y + pos), _mm256_xor_si256(ay0, x0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_x + pos),
                            _mm256_xor_si256(ax0, _mm256_gf2p8mul_epi8(x0, _mm512_castsi512_si256(vscale))));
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
        const bool do_nt = nt_store && ((reinterpret_cast<uintptr_t>(dx) & 63u) == 0u);
        if (do_nt) gf256_r2_fwd_one_out_t<true>(dx, src_x, src_y, tw, bytes);
        else gf256_r2_fwd_one_out_t<false>(dx, src_x, src_y, tw, bytes);
        return;
    }
    if (!dst_x && dst_y) {
        uint8_t* dy = dst_y + dst_off;
        const bool do_nt = nt_store && ((reinterpret_cast<uintptr_t>(dy) & 63u) == 0u);
        const uint8_t tw1 = static_cast<uint8_t>(tw ^ 1u);
        if (do_nt) gf256_r2_fwd_one_out_t<true>(dy, src_x, src_y, tw1, bytes);
        else gf256_r2_fwd_one_out_t<false>(dy, src_x, src_y, tw1, bytes);
        return;
    }
    uint8_t* dx = dst_x + dst_off;
    uint8_t* dy = dst_y + dst_off;
    const bool do_nt = nt_store &&
                       (((reinterpret_cast<uintptr_t>(dx) | reinterpret_cast<uintptr_t>(dy)) & 63u) == 0u);
    if (do_nt) gf256_r2_fwd_two_out_t<true>(dx, dy, src_x, src_y, tw, bytes);
    else gf256_r2_fwd_two_out_t<false>(dx, dy, src_x, src_y, tw, bytes);
}

// ============================================================================
// Public Group D: Radix-4 Cantor & Decoupled F4 (all 9 variants)
// ============================================================================

void gf256_r4_cantor_fwd_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, uint8_t tw02, uint8_t tw01, uint8_t tw23, size_t bytes) noexcept {
    if (tw02 == 0) gf256_r4_cantor_fwd_t<true>(p0, p1, p2, p3, 0, tw01, tw23, bytes);
    else gf256_r4_cantor_fwd_t<false>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
}

void gf256_r4_cantor_inv_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, uint8_t tw02, uint8_t tw01, uint8_t tw23, size_t bytes) noexcept {
    if (tw02 == 0) gf256_r4_cantor_inv_t<true>(p0, p1, p2, p3, 0, tw01, tw23, bytes);
    else gf256_r4_cantor_inv_t<false>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
}

void gf256_r4_decoupled_f4_fwd_prepared(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, const GF256DecoupledF4Prepared& prep, size_t bytes) noexcept {
    if (prep.mu0 == 0) gf256_r4_f4_zero_fwd_512(p0, p1, p2, p3, prep.omega, bytes);
    else gf256_r4_f4_gen_fwd_512(p0, p1, p2, p3, prep, bytes);
}

void gf256_r4_decoupled_f4_inv_prepared(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, const GF256DecoupledF4Prepared& prep, size_t bytes) noexcept {
    if (prep.mu0 == 0) gf256_r4_f4_zero_inv_512(p0, p1, p2, p3, prep.omega, bytes);
    else gf256_r4_f4_gen_inv_512(p0, p1, p2, p3, prep, bytes);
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
    const bool do_nt = nt_store && ((align_or & 63u) == 0u);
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

// ============================================================================
// Public Group E: Radix-8 Butterflies (all 7 variants)
// ============================================================================

void gf256_r8_fwd_gfni(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
    if (tw7[0] == 0) gf256_r8_fwd_t<true>(base, row_step, tw7, bytes);
    else gf256_r8_fwd_t<false>(base, row_step, tw7, bytes);
}

void gf256_r8_inv_gfni(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
    if (tw7[0] == 0) gf256_r8_inv_t<true>(base, row_step, tw7, bytes);
    else gf256_r8_inv_t<false>(base, row_step, tw7, bytes);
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
        if (tw7[0] == 0u) gf256_r8_inv_from_ptrs_t<true, false, false, false>(dst_base, dst_row_step, src_ptrs, src_off, tw7, bytes, valid_mask);
        else gf256_r8_inv_from_ptrs_t<false, false, false, false>(dst_base, dst_row_step, src_ptrs, src_off, tw7, bytes, valid_mask);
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
        if (tw7[0] == 0u) gf256_r8_inv_from_ptrs_t<true, false, true, false>(acc_base, acc_row_step, src_ptrs, src_off, tw7, bytes, valid_mask);
        else gf256_r8_inv_from_ptrs_t<false, false, true, false>(acc_base, acc_row_step, src_ptrs, src_off, tw7, bytes, valid_mask);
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
            if (zhi) gf256_r8_inv_from_ptrs_dual_acc_t<true, false, true, false>(dst_lo, dst_hi, dst_row_step, src_ptrs, src_off, tw7, w_lo, bytes, valid_mask);
            else gf256_r8_inv_from_ptrs_dual_acc_t<false, false, true, false>(dst_lo, dst_hi, dst_row_step, src_ptrs, src_off, tw7, w_lo, bytes, valid_mask);
        } else {
            if (zhi) gf256_r8_inv_from_ptrs_dual_acc_t<true, false, false, false>(dst_lo, dst_hi, dst_row_step, src_ptrs, src_off, tw7, w_lo, bytes, valid_mask);
            else gf256_r8_inv_from_ptrs_dual_acc_t<false, false, false, false>(dst_lo, dst_hi, dst_row_step, src_ptrs, src_off, tw7, w_lo, bytes, valid_mask);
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
    const bool do_nt = nt_store && ((align_or & 63u) == 0u);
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
    assert((bytes & 31u) == 0u);
    uint8_t* p0 = base;
    uint8_t* p1 = p0 + row_step;
    uint8_t* p2 = p1 + row_step;
    uint8_t* p3 = p2 + row_step;
    uint8_t* p4 = p3 + row_step;
    uint8_t* p5 = p4 + row_step;
    uint8_t* p6 = p5 + row_step;
    uint8_t* p7 = p6 + row_step;

    const __m512i vhi = ZHi ? _mm512_setzero_si512() : zmm_broadcast_u8(tw7[0]);
    const __m512i vm0 = zmm_broadcast_u8(tw7[1]);
    const __m512i vm1 = zmm_broadcast_u8(tw7[2]);
    const __m512i vl0 = zmm_broadcast_u8(tw7[3]);
    const __m512i vl1 = zmm_broadcast_u8(tw7[4]);
    const __m512i vl2 = zmm_broadcast_u8(tw7[5]);
    const __m512i vl3 = zmm_broadcast_u8(tw7[6]);

    const __m512i vlam0 = zmm_broadcast_u8(lam8[0]);
    const __m512i vlam1 = zmm_broadcast_u8(lam8[1]);
    const __m512i vlam2 = zmm_broadcast_u8(lam8[2]);
    const __m512i vlam3 = zmm_broadcast_u8(lam8[3]);
    const __m512i vlam4 = zmm_broadcast_u8(lam8[4]);
    const __m512i vlam5 = zmm_broadcast_u8(lam8[5]);
    const __m512i vlam6 = zmm_broadcast_u8(lam8[6]);
    const __m512i vlam7 = zmm_broadcast_u8(lam8[7]);

    size_t pos = 0;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (; pos + 64 <= bytes; pos += 64) {
        __m512i d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + pos));
        __m512i d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + pos));
        __m512i d2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + pos));
        __m512i d3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + pos));
        __m512i d4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p4 + pos));
        __m512i d5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p5 + pos));
        __m512i d6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p6 + pos));
        __m512i d7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p7 + pos));

        r8_fwd_stage12_512<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7, vhi, vm0, vm1);
        r8_fwd_stage3_half_512(d0, d1, d2, d3, vl0, vl1);
        r8_fwd_stage3_half_512(d4, d5, d6, d7, vl2, vl3);

        const size_t spos = src_off + pos;
        auto apply_lane = [&](__m512i& v, uint32_t k, __m512i vlam) {
            if constexpr (AllValid) {
                const __m512i pv = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(parity_ptrs[k] + spos));
                v = _mm512_gf2p8mul_epi8(_mm512_xor_si512(v, pv), vlam);
            } else if (parity_ptrs[k] != nullptr) {
                const __m512i pv = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(parity_ptrs[k] + spos));
                v = _mm512_gf2p8mul_epi8(_mm512_xor_si512(v, pv), vlam);
            } else {
                v = _mm512_setzero_si512();
            }
        };
        apply_lane(d0, 0u, vlam0);
        apply_lane(d1, 1u, vlam1);
        apply_lane(d2, 2u, vlam2);
        apply_lane(d3, 3u, vlam3);
        apply_lane(d4, 4u, vlam4);
        apply_lane(d5, 5u, vlam5);
        apply_lane(d6, 6u, vlam6);
        apply_lane(d7, 7u, vlam7);

        r8_inv_body_512<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);

        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p0 + pos), d0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p1 + pos), d1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p2 + pos), d2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p3 + pos), d3);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p4 + pos), d4);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p5 + pos), d5);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p6 + pos), d6);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p7 + pos), d7);
    }

    if (pos + 32 <= bytes) {
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p4 + pos));
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p5 + pos));
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p6 + pos));
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p7 + pos));
        r8_fwd_stage12_256<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7,
                                _mm512_castsi512_si256(vhi),
                                _mm512_castsi512_si256(vm0),
                                _mm512_castsi512_si256(vm1));
        r8_fwd_stage3_half_256(d0, d1, d2, d3, _mm512_castsi512_si256(vl0), _mm512_castsi512_si256(vl1));
        r8_fwd_stage3_half_256(d4, d5, d6, d7, _mm512_castsi512_si256(vl2), _mm512_castsi512_si256(vl3));
        const size_t spos = src_off + pos;
        auto apply_lane256 = [&](__m256i& v, uint32_t k, __m512i vlam) {
            if constexpr (AllValid) {
                const __m256i pv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(parity_ptrs[k] + spos));
                v = _mm256_gf2p8mul_epi8(_mm256_xor_si256(v, pv), _mm512_castsi512_si256(vlam));
            } else if (parity_ptrs[k] != nullptr) {
                const __m256i pv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(parity_ptrs[k] + spos));
                v = _mm256_gf2p8mul_epi8(_mm256_xor_si256(v, pv), _mm512_castsi512_si256(vlam));
            } else {
                v = _mm256_setzero_si256();
            }
        };
        apply_lane256(d0, 0u, vlam0);
        apply_lane256(d1, 1u, vlam1);
        apply_lane256(d2, 2u, vlam2);
        apply_lane256(d3, 3u, vlam3);
        apply_lane256(d4, 4u, vlam4);
        apply_lane256(d5, 5u, vlam5);
        apply_lane256(d6, 6u, vlam6);
        apply_lane256(d7, 7u, vlam7);
        r8_inv_body_256<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7,
                             _mm512_castsi512_si256(vhi),
                             _mm512_castsi512_si256(vm0),
                             _mm512_castsi512_si256(vm1),
                             _mm512_castsi512_si256(vl0),
                             _mm512_castsi512_si256(vl1),
                             _mm512_castsi512_si256(vl2),
                             _mm512_castsi512_si256(vl3));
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
        if ((bytes & size_t{63u}) == 0u && bytes >= size_t{256u}) {
            constexpr size_t kStageB = size_t{512u};
            alignas(64) uint8_t stage[8u * kStageB];
            uint8_t* stg = stage;
            CHEETAH_ASM_KEEP("+r"(stg));
            for (size_t base = 0u; base < bytes; base += kStageB) {
                const size_t cur = (bytes - base < kStageB) ? (bytes - base) : kStageB;
                const __m512i vhi_nt = ZHi ? _mm512_setzero_si512() : zmm_broadcast_u8(tw7[0]);
                const __m512i vm0_nt = zmm_broadcast_u8(tw7[1]);
                const __m512i vm1_nt = zmm_broadcast_u8(tw7[2]);
                for (size_t i = 0u; i < cur; i += 64u) {
                    const uint8_t* tw = tw7;
                    const uint8_t* sc = scales;
                    CHEETAH_ASM_KEEP("+r"(tw), "+r"(sc));
                    const uint8_t* sp = src_base + base + i;
                    __m512i d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
                    __m512i d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
                    __m512i d2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
                    __m512i d3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
                    __m512i d4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
                    __m512i d5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
                    __m512i d6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
                    __m512i d7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp));
                    if constexpr (!ZHi) {
                        d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d4, vhi_nt));
                        d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d5, vhi_nt));
                        d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d6, vhi_nt));
                        d3 = _mm512_xor_si512(d3, _mm512_gf2p8mul_epi8(d7, vhi_nt));
                    }
                    if (dst_mask & 0xF0u) {
                        d4 = _mm512_xor_si512(d4, d0);
                        d5 = _mm512_xor_si512(d5, d1);
                        d6 = _mm512_xor_si512(d6, d2);
                        d7 = _mm512_xor_si512(d7, d3);
                        d4 = _mm512_xor_si512(d4, _mm512_gf2p8mul_epi8(d6, vm1_nt));
                        d5 = _mm512_xor_si512(d5, _mm512_gf2p8mul_epi8(d7, vm1_nt));
                        d6 = _mm512_xor_si512(d6, d4);
                        d7 = _mm512_xor_si512(d7, d5);
                    }
                    if (dst_mask & 0x0Fu) {
                        d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d2, vm0_nt));
                        d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d3, vm0_nt));
                        d2 = _mm512_xor_si512(d2, d0);
                        d3 = _mm512_xor_si512(d3, d1);
                    }
                    if (dst_mask & 0x03u) {
                        d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d1, zmm_broadcast_u8(tw[3])));
                        if (dst_mask & 0x01u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 0u * kStageB + i), _mm512_gf2p8mul_epi8(d0, zmm_broadcast_u8(sc[0])));
                        if (dst_mask & 0x02u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 1u * kStageB + i), _mm512_gf2p8mul_epi8(_mm512_xor_si512(d1, d0), zmm_broadcast_u8(sc[1])));
                    }
                    if (dst_mask & 0x0Cu) {
                        d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d3, zmm_broadcast_u8(tw[4])));
                        if (dst_mask & 0x04u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 2u * kStageB + i), _mm512_gf2p8mul_epi8(d2, zmm_broadcast_u8(sc[2])));
                        if (dst_mask & 0x08u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 3u * kStageB + i), _mm512_gf2p8mul_epi8(_mm512_xor_si512(d3, d2), zmm_broadcast_u8(sc[3])));
                    }
                    if (dst_mask & 0x30u) {
                        d4 = _mm512_xor_si512(d4, _mm512_gf2p8mul_epi8(d5, zmm_broadcast_u8(tw[5])));
                        if (dst_mask & 0x10u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 4u * kStageB + i), _mm512_gf2p8mul_epi8(d4, zmm_broadcast_u8(sc[4])));
                        if (dst_mask & 0x20u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 5u * kStageB + i), _mm512_gf2p8mul_epi8(_mm512_xor_si512(d5, d4), zmm_broadcast_u8(sc[5])));
                    }
                    if (dst_mask & 0xC0u) {
                        d6 = _mm512_xor_si512(d6, _mm512_gf2p8mul_epi8(d7, zmm_broadcast_u8(tw[6])));
                        if (dst_mask & 0x40u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 6u * kStageB + i), _mm512_gf2p8mul_epi8(d6, zmm_broadcast_u8(sc[6])));
                        if (dst_mask & 0x80u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 7u * kStageB + i), _mm512_gf2p8mul_epi8(_mm512_xor_si512(d7, d6), zmm_broadcast_u8(sc[7])));
                    }
                }
                const size_t dbase = dst_off + base;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    if (((dst_mask >> k) & 1u) == 0u) continue;
                    uint8_t* dp = dst_ptrs[k] + dbase;
                    const uint8_t* sp = stg + static_cast<size_t>(k) * kStageB;
                    if ((reinterpret_cast<uintptr_t>(dp) & size_t{63u}) == 0u) {
                        for (size_t j = 0u; j < cur; j += 64u) {
                            _mm512_stream_si512(reinterpret_cast<__m512i*>(dp + j),
                                                _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + j)));
                        }
                    } else {
                        for (size_t j = 0u; j < cur; j += 64u) {
                            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + j),
                                                _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + j)));
                        }
                    }
                }
            }
            return;
        }
    }

    const __m512i vhi = ZHi ? _mm512_setzero_si512() : zmm_broadcast_u8(tw7[0]);
    const __m512i vm0 = zmm_broadcast_u8(tw7[1]);
    const __m512i vm1 = zmm_broadcast_u8(tw7[2]);

    auto stage12_sparse_512 = [&](__m512i& d0, __m512i& d1, __m512i& d2, __m512i& d3,
                                  __m512i& d4, __m512i& d5, __m512i& d6, __m512i& d7) noexcept {
        if constexpr (!ZHi) {
            d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d4, vhi));
            d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d5, vhi));
            d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d6, vhi));
            d3 = _mm512_xor_si512(d3, _mm512_gf2p8mul_epi8(d7, vhi));
        }
        if (dst_mask & 0xF0u) {
            d4 = _mm512_xor_si512(d4, d0);
            d5 = _mm512_xor_si512(d5, d1);
            d6 = _mm512_xor_si512(d6, d2);
            d7 = _mm512_xor_si512(d7, d3);
            d4 = _mm512_xor_si512(d4, _mm512_gf2p8mul_epi8(d6, vm1));
            d5 = _mm512_xor_si512(d5, _mm512_gf2p8mul_epi8(d7, vm1));
            d6 = _mm512_xor_si512(d6, d4);
            d7 = _mm512_xor_si512(d7, d5);
        }
        if (dst_mask & 0x0Fu) {
            d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d2, vm0));
            d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d3, vm0));
            d2 = _mm512_xor_si512(d2, d0);
            d3 = _mm512_xor_si512(d3, d1);
        }
    };

    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        const uint8_t* tw = tw7;
        const uint8_t* sc = scales;
        CHEETAH_ASM_KEEP("+r"(tw), "+r"(sc));
        const uint8_t* sp = src_base + pos;
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += src_row_step;
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += src_row_step;
        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += src_row_step;
        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += src_row_step;
        __m512i a4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += src_row_step;
        __m512i a5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += src_row_step;
        __m512i a6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64)); sp += src_row_step;
        __m512i a7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64));

        stage12_sparse_512(a0, a1, a2, a3, a4, a5, a6, a7);
        stage12_sparse_512(b0, b1, b2, b3, b4, b5, b6, b7);

        const size_t dpos = dst_off + pos;
        auto store_pair = [&](uint32_t k, __m512i va, __m512i vb) {
            const __m512i vsc = zmm_broadcast_u8(sc[k]);
            store_vec512<DoNt>(dst_ptrs[k] + dpos, _mm512_gf2p8mul_epi8(va, vsc));
            store_vec512<DoNt>(dst_ptrs[k] + dpos + 64, _mm512_gf2p8mul_epi8(vb, vsc));
        };
        if (dst_mask & 0x03u) {
            const __m512i vl = zmm_broadcast_u8(tw[3]);
            a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(a1, vl));
            b0 = _mm512_xor_si512(b0, _mm512_gf2p8mul_epi8(b1, vl));
            if (dst_mask & 0x01u) store_pair(0u, a0, b0);
            if (dst_mask & 0x02u) store_pair(1u, _mm512_xor_si512(a1, a0), _mm512_xor_si512(b1, b0));
        }
        if (dst_mask & 0x0Cu) {
            const __m512i vl = zmm_broadcast_u8(tw[4]);
            a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(a3, vl));
            b2 = _mm512_xor_si512(b2, _mm512_gf2p8mul_epi8(b3, vl));
            if (dst_mask & 0x04u) store_pair(2u, a2, b2);
            if (dst_mask & 0x08u) store_pair(3u, _mm512_xor_si512(a3, a2), _mm512_xor_si512(b3, b2));
        }
        if (dst_mask & 0x30u) {
            const __m512i vl = zmm_broadcast_u8(tw[5]);
            a4 = _mm512_xor_si512(a4, _mm512_gf2p8mul_epi8(a5, vl));
            b4 = _mm512_xor_si512(b4, _mm512_gf2p8mul_epi8(b5, vl));
            if (dst_mask & 0x10u) store_pair(4u, a4, b4);
            if (dst_mask & 0x20u) store_pair(5u, _mm512_xor_si512(a5, a4), _mm512_xor_si512(b5, b4));
        }
        if (dst_mask & 0xC0u) {
            const __m512i vl = zmm_broadcast_u8(tw[6]);
            a6 = _mm512_xor_si512(a6, _mm512_gf2p8mul_epi8(a7, vl));
            b6 = _mm512_xor_si512(b6, _mm512_gf2p8mul_epi8(b7, vl));
            if (dst_mask & 0x40u) store_pair(6u, a6, b6);
            if (dst_mask & 0x80u) store_pair(7u, _mm512_xor_si512(a7, a6), _mm512_xor_si512(b7, b6));
        }
    }

    if (pos + 64 <= bytes) {
        const uint8_t* sp = src_base + pos;
        __m512i d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
        __m512i d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
        __m512i d2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
        __m512i d3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
        __m512i d4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
        __m512i d5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
        __m512i d6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += src_row_step;
        __m512i d7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp));
        stage12_sparse_512(d0, d1, d2, d3, d4, d5, d6, d7);
        const size_t dpos = dst_off + pos;
        if (dst_mask & 0x03u) {
            d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d1, zmm_broadcast_u8(tw7[3])));
            if (dst_mask & 0x01u) store_vec512<DoNt>(dst_ptrs[0] + dpos, _mm512_gf2p8mul_epi8(d0, zmm_broadcast_u8(scales[0])));
            if (dst_mask & 0x02u) store_vec512<DoNt>(dst_ptrs[1] + dpos, _mm512_gf2p8mul_epi8(_mm512_xor_si512(d1, d0), zmm_broadcast_u8(scales[1])));
        }
        if (dst_mask & 0x0Cu) {
            d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d3, zmm_broadcast_u8(tw7[4])));
            if (dst_mask & 0x04u) store_vec512<DoNt>(dst_ptrs[2] + dpos, _mm512_gf2p8mul_epi8(d2, zmm_broadcast_u8(scales[2])));
            if (dst_mask & 0x08u) store_vec512<DoNt>(dst_ptrs[3] + dpos, _mm512_gf2p8mul_epi8(_mm512_xor_si512(d3, d2), zmm_broadcast_u8(scales[3])));
        }
        if (dst_mask & 0x30u) {
            d4 = _mm512_xor_si512(d4, _mm512_gf2p8mul_epi8(d5, zmm_broadcast_u8(tw7[5])));
            if (dst_mask & 0x10u) store_vec512<DoNt>(dst_ptrs[4] + dpos, _mm512_gf2p8mul_epi8(d4, zmm_broadcast_u8(scales[4])));
            if (dst_mask & 0x20u) store_vec512<DoNt>(dst_ptrs[5] + dpos, _mm512_gf2p8mul_epi8(_mm512_xor_si512(d5, d4), zmm_broadcast_u8(scales[5])));
        }
        if (dst_mask & 0xC0u) {
            d6 = _mm512_xor_si512(d6, _mm512_gf2p8mul_epi8(d7, zmm_broadcast_u8(tw7[6])));
            if (dst_mask & 0x40u) store_vec512<DoNt>(dst_ptrs[6] + dpos, _mm512_gf2p8mul_epi8(d6, zmm_broadcast_u8(scales[6])));
            if (dst_mask & 0x80u) store_vec512<DoNt>(dst_ptrs[7] + dpos, _mm512_gf2p8mul_epi8(_mm512_xor_si512(d7, d6), zmm_broadcast_u8(scales[7])));
        }
        pos += 64;
    }

    if (pos + 32 <= bytes) {
        const uint8_t* sp = src_base + pos;
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += src_row_step;
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
        r8_fwd_stage12_256<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7,
                                _mm512_castsi512_si256(vhi),
                                _mm512_castsi512_si256(vm0),
                                _mm512_castsi512_si256(vm1));
        const size_t dpos = dst_off + pos;
        if (dst_mask & 0x0Fu) {
            r8_fwd_stage3_half_256(d0, d1, d2, d3, _mm256_set1_epi8(static_cast<char>(tw7[3])), _mm256_set1_epi8(static_cast<char>(tw7[4])));
            if (dst_mask & 0x01u) store_vec256<DoNt>(dst_ptrs[0] + dpos, _mm256_gf2p8mul_epi8(d0, _mm256_set1_epi8(static_cast<char>(scales[0]))));
            if (dst_mask & 0x02u) store_vec256<DoNt>(dst_ptrs[1] + dpos, _mm256_gf2p8mul_epi8(d1, _mm256_set1_epi8(static_cast<char>(scales[1]))));
            if (dst_mask & 0x04u) store_vec256<DoNt>(dst_ptrs[2] + dpos, _mm256_gf2p8mul_epi8(d2, _mm256_set1_epi8(static_cast<char>(scales[2]))));
            if (dst_mask & 0x08u) store_vec256<DoNt>(dst_ptrs[3] + dpos, _mm256_gf2p8mul_epi8(d3, _mm256_set1_epi8(static_cast<char>(scales[3]))));
        }
        if (dst_mask & 0xF0u) {
            r8_fwd_stage3_half_256(d4, d5, d6, d7, _mm256_set1_epi8(static_cast<char>(tw7[5])), _mm256_set1_epi8(static_cast<char>(tw7[6])));
            if (dst_mask & 0x10u) store_vec256<DoNt>(dst_ptrs[4] + dpos, _mm256_gf2p8mul_epi8(d4, _mm256_set1_epi8(static_cast<char>(scales[4]))));
            if (dst_mask & 0x20u) store_vec256<DoNt>(dst_ptrs[5] + dpos, _mm256_gf2p8mul_epi8(d5, _mm256_set1_epi8(static_cast<char>(scales[5]))));
            if (dst_mask & 0x40u) store_vec256<DoNt>(dst_ptrs[6] + dpos, _mm256_gf2p8mul_epi8(d6, _mm256_set1_epi8(static_cast<char>(scales[6]))));
            if (dst_mask & 0x80u) store_vec256<DoNt>(dst_ptrs[7] + dpos, _mm256_gf2p8mul_epi8(d7, _mm256_set1_epi8(static_cast<char>(scales[7]))));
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
    if constexpr (DoNt) {
        if ((bytes & size_t{63u}) == 0u && bytes >= size_t{256u}) {
            constexpr size_t kStageB = size_t{512u};
            alignas(64) uint8_t stage[8u * kStageB];
            uint8_t* stg = stage;
            CHEETAH_ASM_KEEP("+r"(stg));
            for (size_t base = 0u; base < bytes; base += kStageB) {
                const size_t cur = (bytes - base < kStageB) ? (bytes - base) : kStageB;
                const __m512i vtw_nt = TwOne ? _mm512_setzero_si512() : zmm_broadcast_u8(tw_top);
                const __m512i vhi_nt = ZHi ? _mm512_setzero_si512() : zmm_broadcast_u8(tw7[0]);
                const __m512i vm0_nt = zmm_broadcast_u8(tw7[1]);
                const __m512i vm1_nt = zmm_broadcast_u8(tw7[2]);
                auto load_comb_nt = [&](const uint8_t* plo, const uint8_t* phi) noexcept -> __m512i {
                    const __m512i lo = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(plo));
                    const __m512i hi = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(phi));
                    if constexpr (TwOne) return _mm512_xor_si512(lo, hi);
                    else if constexpr (Unmerged) return _mm512_xor_si512(lo, _mm512_gf2p8mul_epi8(_mm512_xor_si512(lo, hi), vtw_nt));
                    else return _mm512_xor_si512(lo, _mm512_gf2p8mul_epi8(hi, vtw_nt));
                };
                for (size_t i = 0u; i < cur; i += 64u) {
                    const uint8_t* tw = tw7;
                    const uint8_t* sc = scales;
                    CHEETAH_ASM_KEEP("+r"(tw), "+r"(sc));
                    const uint8_t* slo = src_lo + base + i;
                    const uint8_t* shi = src_hi + base + i;
                    __m512i d0 = load_comb_nt(slo, shi); slo += src_row_step; shi += src_row_step;
                    __m512i d1 = load_comb_nt(slo, shi); slo += src_row_step; shi += src_row_step;
                    __m512i d2 = load_comb_nt(slo, shi); slo += src_row_step; shi += src_row_step;
                    __m512i d3 = load_comb_nt(slo, shi); slo += src_row_step; shi += src_row_step;
                    __m512i d4 = load_comb_nt(slo, shi); slo += src_row_step; shi += src_row_step;
                    __m512i d5 = load_comb_nt(slo, shi); slo += src_row_step; shi += src_row_step;
                    __m512i d6 = load_comb_nt(slo, shi); slo += src_row_step; shi += src_row_step;
                    __m512i d7 = load_comb_nt(slo, shi);
                    if constexpr (!ZHi) {
                        d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d4, vhi_nt));
                        d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d5, vhi_nt));
                        d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d6, vhi_nt));
                        d3 = _mm512_xor_si512(d3, _mm512_gf2p8mul_epi8(d7, vhi_nt));
                    }
                    if (dst_mask & 0xF0u) {
                        d4 = _mm512_xor_si512(d4, d0);
                        d5 = _mm512_xor_si512(d5, d1);
                        d6 = _mm512_xor_si512(d6, d2);
                        d7 = _mm512_xor_si512(d7, d3);
                        d4 = _mm512_xor_si512(d4, _mm512_gf2p8mul_epi8(d6, vm1_nt));
                        d5 = _mm512_xor_si512(d5, _mm512_gf2p8mul_epi8(d7, vm1_nt));
                        d6 = _mm512_xor_si512(d6, d4);
                        d7 = _mm512_xor_si512(d7, d5);
                    }
                    if (dst_mask & 0x0Fu) {
                        d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d2, vm0_nt));
                        d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d3, vm0_nt));
                        d2 = _mm512_xor_si512(d2, d0);
                        d3 = _mm512_xor_si512(d3, d1);
                    }
                    if (dst_mask & 0x03u) {
                        d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d1, zmm_broadcast_u8(tw[3])));
                        if (dst_mask & 0x01u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 0u * kStageB + i), _mm512_gf2p8mul_epi8(d0, zmm_broadcast_u8(sc[0])));
                        if (dst_mask & 0x02u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 1u * kStageB + i), _mm512_gf2p8mul_epi8(_mm512_xor_si512(d1, d0), zmm_broadcast_u8(sc[1])));
                    }
                    if (dst_mask & 0x0Cu) {
                        d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d3, zmm_broadcast_u8(tw[4])));
                        if (dst_mask & 0x04u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 2u * kStageB + i), _mm512_gf2p8mul_epi8(d2, zmm_broadcast_u8(sc[2])));
                        if (dst_mask & 0x08u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 3u * kStageB + i), _mm512_gf2p8mul_epi8(_mm512_xor_si512(d3, d2), zmm_broadcast_u8(sc[3])));
                    }
                    if (dst_mask & 0x30u) {
                        d4 = _mm512_xor_si512(d4, _mm512_gf2p8mul_epi8(d5, zmm_broadcast_u8(tw[5])));
                        if (dst_mask & 0x10u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 4u * kStageB + i), _mm512_gf2p8mul_epi8(d4, zmm_broadcast_u8(sc[4])));
                        if (dst_mask & 0x20u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 5u * kStageB + i), _mm512_gf2p8mul_epi8(_mm512_xor_si512(d5, d4), zmm_broadcast_u8(sc[5])));
                    }
                    if (dst_mask & 0xC0u) {
                        d6 = _mm512_xor_si512(d6, _mm512_gf2p8mul_epi8(d7, zmm_broadcast_u8(tw[6])));
                        if (dst_mask & 0x40u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 6u * kStageB + i), _mm512_gf2p8mul_epi8(d6, zmm_broadcast_u8(sc[6])));
                        if (dst_mask & 0x80u) _mm512_store_si512(reinterpret_cast<__m512i*>(stg + 7u * kStageB + i), _mm512_gf2p8mul_epi8(_mm512_xor_si512(d7, d6), zmm_broadcast_u8(sc[7])));
                    }
                }
                const size_t dbase = dst_off + base;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    if (((dst_mask >> k) & 1u) == 0u) continue;
                    uint8_t* dp = dst_ptrs[k] + dbase;
                    const uint8_t* sp = stg + static_cast<size_t>(k) * kStageB;
                    if ((reinterpret_cast<uintptr_t>(dp) & size_t{63u}) == 0u) {
                        for (size_t j = 0u; j < cur; j += 64u) {
                            _mm512_stream_si512(reinterpret_cast<__m512i*>(dp + j),
                                                _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + j)));
                        }
                    } else {
                        for (size_t j = 0u; j < cur; j += 64u) {
                            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + j),
                                                _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + j)));
                        }
                    }
                }
            }
            return;
        }
    }

    const __m512i vtw = TwOne ? _mm512_setzero_si512() : zmm_broadcast_u8(tw_top);
    const __m512i vhi = ZHi ? _mm512_setzero_si512() : zmm_broadcast_u8(tw7[0]);
    const __m512i vm0 = zmm_broadcast_u8(tw7[1]);
    const __m512i vm1 = zmm_broadcast_u8(tw7[2]);

    auto load_combine_512 = [&](const uint8_t* plo, const uint8_t* phi) noexcept -> __m512i {
        const __m512i lo = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(plo));
        const __m512i hi = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(phi));
        if constexpr (TwOne) {
            return _mm512_xor_si512(lo, hi);
        } else if constexpr (Unmerged) {
            return _mm512_xor_si512(lo, _mm512_gf2p8mul_epi8(_mm512_xor_si512(lo, hi), vtw));
        } else {
            return _mm512_xor_si512(lo, _mm512_gf2p8mul_epi8(hi, vtw));
        }
    };

    auto stage12_sparse_512 = [&](__m512i& d0, __m512i& d1, __m512i& d2, __m512i& d3,
                                  __m512i& d4, __m512i& d5, __m512i& d6, __m512i& d7) noexcept {
        if constexpr (!ZHi) {
            d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d4, vhi));
            d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d5, vhi));
            d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d6, vhi));
            d3 = _mm512_xor_si512(d3, _mm512_gf2p8mul_epi8(d7, vhi));
        }
        if (dst_mask & 0xF0u) {
            d4 = _mm512_xor_si512(d4, d0);
            d5 = _mm512_xor_si512(d5, d1);
            d6 = _mm512_xor_si512(d6, d2);
            d7 = _mm512_xor_si512(d7, d3);
            d4 = _mm512_xor_si512(d4, _mm512_gf2p8mul_epi8(d6, vm1));
            d5 = _mm512_xor_si512(d5, _mm512_gf2p8mul_epi8(d7, vm1));
            d6 = _mm512_xor_si512(d6, d4);
            d7 = _mm512_xor_si512(d7, d5);
        }
        if (dst_mask & 0x0Fu) {
            d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d2, vm0));
            d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d3, vm0));
            d2 = _mm512_xor_si512(d2, d0);
            d3 = _mm512_xor_si512(d3, d1);
        }
    };

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const uint8_t* tw = tw7;
        const uint8_t* sc = scales;
        CHEETAH_ASM_KEEP("+r"(tw), "+r"(sc));
        const uint8_t* slo = src_lo + pos;
        const uint8_t* shi = src_hi + pos;
        __m512i a0 = load_combine_512(slo, shi); __m512i b0 = load_combine_512(slo + 64, shi + 64); slo += src_row_step; shi += src_row_step;
        __m512i a1 = load_combine_512(slo, shi); __m512i b1 = load_combine_512(slo + 64, shi + 64); slo += src_row_step; shi += src_row_step;
        __m512i a2 = load_combine_512(slo, shi); __m512i b2 = load_combine_512(slo + 64, shi + 64); slo += src_row_step; shi += src_row_step;
        __m512i a3 = load_combine_512(slo, shi); __m512i b3 = load_combine_512(slo + 64, shi + 64); slo += src_row_step; shi += src_row_step;
        __m512i a4 = load_combine_512(slo, shi); __m512i b4 = load_combine_512(slo + 64, shi + 64); slo += src_row_step; shi += src_row_step;
        __m512i a5 = load_combine_512(slo, shi); __m512i b5 = load_combine_512(slo + 64, shi + 64); slo += src_row_step; shi += src_row_step;
        __m512i a6 = load_combine_512(slo, shi); __m512i b6 = load_combine_512(slo + 64, shi + 64); slo += src_row_step; shi += src_row_step;
        __m512i a7 = load_combine_512(slo, shi); __m512i b7 = load_combine_512(slo + 64, shi + 64);

        stage12_sparse_512(a0, a1, a2, a3, a4, a5, a6, a7);
        stage12_sparse_512(b0, b1, b2, b3, b4, b5, b6, b7);

        const size_t dpos = dst_off + pos;
        auto store_pair = [&](uint32_t k, __m512i va, __m512i vb) {
            const __m512i vsc = zmm_broadcast_u8(sc[k]);
            store_vec512<DoNt>(dst_ptrs[k] + dpos, _mm512_gf2p8mul_epi8(va, vsc));
            store_vec512<DoNt>(dst_ptrs[k] + dpos + 64, _mm512_gf2p8mul_epi8(vb, vsc));
        };
        if (dst_mask & 0x03u) {
            const __m512i vl = zmm_broadcast_u8(tw[3]);
            a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(a1, vl));
            b0 = _mm512_xor_si512(b0, _mm512_gf2p8mul_epi8(b1, vl));
            if (dst_mask & 0x01u) store_pair(0u, a0, b0);
            if (dst_mask & 0x02u) store_pair(1u, _mm512_xor_si512(a1, a0), _mm512_xor_si512(b1, b0));
        }
        if (dst_mask & 0x0Cu) {
            const __m512i vl = zmm_broadcast_u8(tw[4]);
            a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(a3, vl));
            b2 = _mm512_xor_si512(b2, _mm512_gf2p8mul_epi8(b3, vl));
            if (dst_mask & 0x04u) store_pair(2u, a2, b2);
            if (dst_mask & 0x08u) store_pair(3u, _mm512_xor_si512(a3, a2), _mm512_xor_si512(b3, b2));
        }
        if (dst_mask & 0x30u) {
            const __m512i vl = zmm_broadcast_u8(tw[5]);
            a4 = _mm512_xor_si512(a4, _mm512_gf2p8mul_epi8(a5, vl));
            b4 = _mm512_xor_si512(b4, _mm512_gf2p8mul_epi8(b5, vl));
            if (dst_mask & 0x10u) store_pair(4u, a4, b4);
            if (dst_mask & 0x20u) store_pair(5u, _mm512_xor_si512(a5, a4), _mm512_xor_si512(b5, b4));
        }
        if (dst_mask & 0xC0u) {
            const __m512i vl = zmm_broadcast_u8(tw[6]);
            a6 = _mm512_xor_si512(a6, _mm512_gf2p8mul_epi8(a7, vl));
            b6 = _mm512_xor_si512(b6, _mm512_gf2p8mul_epi8(b7, vl));
            if (dst_mask & 0x40u) store_pair(6u, a6, b6);
            if (dst_mask & 0x80u) store_pair(7u, _mm512_xor_si512(a7, a6), _mm512_xor_si512(b7, b6));
        }
    }

    if (pos + 64u <= bytes) {
        const uint8_t* slo = src_lo + pos;
        const uint8_t* shi = src_hi + pos;
        __m512i d0 = load_combine_512(slo, shi); slo += src_row_step; shi += src_row_step;
        __m512i d1 = load_combine_512(slo, shi); slo += src_row_step; shi += src_row_step;
        __m512i d2 = load_combine_512(slo, shi); slo += src_row_step; shi += src_row_step;
        __m512i d3 = load_combine_512(slo, shi); slo += src_row_step; shi += src_row_step;
        __m512i d4 = load_combine_512(slo, shi); slo += src_row_step; shi += src_row_step;
        __m512i d5 = load_combine_512(slo, shi); slo += src_row_step; shi += src_row_step;
        __m512i d6 = load_combine_512(slo, shi); slo += src_row_step; shi += src_row_step;
        __m512i d7 = load_combine_512(slo, shi);
        stage12_sparse_512(d0, d1, d2, d3, d4, d5, d6, d7);
        const size_t dpos = dst_off + pos;
        if (dst_mask & 0x03u) {
            d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d1, zmm_broadcast_u8(tw7[3])));
            if (dst_mask & 0x01u) store_vec512<DoNt>(dst_ptrs[0] + dpos, _mm512_gf2p8mul_epi8(d0, zmm_broadcast_u8(scales[0])));
            if (dst_mask & 0x02u) store_vec512<DoNt>(dst_ptrs[1] + dpos, _mm512_gf2p8mul_epi8(_mm512_xor_si512(d1, d0), zmm_broadcast_u8(scales[1])));
        }
        if (dst_mask & 0x0Cu) {
            d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d3, zmm_broadcast_u8(tw7[4])));
            if (dst_mask & 0x04u) store_vec512<DoNt>(dst_ptrs[2] + dpos, _mm512_gf2p8mul_epi8(d2, zmm_broadcast_u8(scales[2])));
            if (dst_mask & 0x08u) store_vec512<DoNt>(dst_ptrs[3] + dpos, _mm512_gf2p8mul_epi8(_mm512_xor_si512(d3, d2), zmm_broadcast_u8(scales[3])));
        }
        if (dst_mask & 0x30u) {
            d4 = _mm512_xor_si512(d4, _mm512_gf2p8mul_epi8(d5, zmm_broadcast_u8(tw7[5])));
            if (dst_mask & 0x10u) store_vec512<DoNt>(dst_ptrs[4] + dpos, _mm512_gf2p8mul_epi8(d4, zmm_broadcast_u8(scales[4])));
            if (dst_mask & 0x20u) store_vec512<DoNt>(dst_ptrs[5] + dpos, _mm512_gf2p8mul_epi8(_mm512_xor_si512(d5, d4), zmm_broadcast_u8(scales[5])));
        }
        if (dst_mask & 0xC0u) {
            d6 = _mm512_xor_si512(d6, _mm512_gf2p8mul_epi8(d7, zmm_broadcast_u8(tw7[6])));
            if (dst_mask & 0x40u) store_vec512<DoNt>(dst_ptrs[6] + dpos, _mm512_gf2p8mul_epi8(d6, zmm_broadcast_u8(scales[6])));
            if (dst_mask & 0x80u) store_vec512<DoNt>(dst_ptrs[7] + dpos, _mm512_gf2p8mul_epi8(_mm512_xor_si512(d7, d6), zmm_broadcast_u8(scales[7])));
        }
        pos += 64u;
    }

    if (pos + 32u <= bytes) {
        const __m256i vtw256 = _mm512_castsi512_si256(vtw);
        auto load_combine_256 = [&](const uint8_t* plo, const uint8_t* phi) noexcept -> __m256i {
            const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(plo));
            const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(phi));
            if constexpr (TwOne) return _mm256_xor_si256(lo, hi);
            else if constexpr (Unmerged) return _mm256_xor_si256(lo, _mm256_gf2p8mul_epi8(_mm256_xor_si256(lo, hi), vtw256));
            else return _mm256_xor_si256(lo, _mm256_gf2p8mul_epi8(hi, vtw256));
        };
        const uint8_t* slo = src_lo + pos;
        const uint8_t* shi = src_hi + pos;
        __m256i d0 = load_combine_256(slo, shi); slo += src_row_step; shi += src_row_step;
        __m256i d1 = load_combine_256(slo, shi); slo += src_row_step; shi += src_row_step;
        __m256i d2 = load_combine_256(slo, shi); slo += src_row_step; shi += src_row_step;
        __m256i d3 = load_combine_256(slo, shi); slo += src_row_step; shi += src_row_step;
        __m256i d4 = load_combine_256(slo, shi); slo += src_row_step; shi += src_row_step;
        __m256i d5 = load_combine_256(slo, shi); slo += src_row_step; shi += src_row_step;
        __m256i d6 = load_combine_256(slo, shi); slo += src_row_step; shi += src_row_step;
        __m256i d7 = load_combine_256(slo, shi);
        r8_fwd_stage12_256<ZHi>(d0, d1, d2, d3, d4, d5, d6, d7,
                                _mm512_castsi512_si256(vhi),
                                _mm512_castsi512_si256(vm0),
                                _mm512_castsi512_si256(vm1));
        const size_t dpos = dst_off + pos;
        if (dst_mask & 0x0Fu) {
            r8_fwd_stage3_half_256(d0, d1, d2, d3, _mm256_set1_epi8(static_cast<char>(tw7[3])), _mm256_set1_epi8(static_cast<char>(tw7[4])));
            if (dst_mask & 0x01u) store_vec256<DoNt>(dst_ptrs[0] + dpos, _mm256_gf2p8mul_epi8(d0, _mm256_set1_epi8(static_cast<char>(scales[0]))));
            if (dst_mask & 0x02u) store_vec256<DoNt>(dst_ptrs[1] + dpos, _mm256_gf2p8mul_epi8(d1, _mm256_set1_epi8(static_cast<char>(scales[1]))));
            if (dst_mask & 0x04u) store_vec256<DoNt>(dst_ptrs[2] + dpos, _mm256_gf2p8mul_epi8(d2, _mm256_set1_epi8(static_cast<char>(scales[2]))));
            if (dst_mask & 0x08u) store_vec256<DoNt>(dst_ptrs[3] + dpos, _mm256_gf2p8mul_epi8(d3, _mm256_set1_epi8(static_cast<char>(scales[3]))));
        }
        if (dst_mask & 0xF0u) {
            r8_fwd_stage3_half_256(d4, d5, d6, d7, _mm256_set1_epi8(static_cast<char>(tw7[5])), _mm256_set1_epi8(static_cast<char>(tw7[6])));
            if (dst_mask & 0x10u) store_vec256<DoNt>(dst_ptrs[4] + dpos, _mm256_gf2p8mul_epi8(d4, _mm256_set1_epi8(static_cast<char>(scales[4]))));
            if (dst_mask & 0x20u) store_vec256<DoNt>(dst_ptrs[5] + dpos, _mm256_gf2p8mul_epi8(d5, _mm256_set1_epi8(static_cast<char>(scales[5]))));
            if (dst_mask & 0x40u) store_vec256<DoNt>(dst_ptrs[6] + dpos, _mm256_gf2p8mul_epi8(d6, _mm256_set1_epi8(static_cast<char>(scales[6]))));
            if (dst_mask & 0x80u) store_vec256<DoNt>(dst_ptrs[7] + dpos, _mm256_gf2p8mul_epi8(d7, _mm256_set1_epi8(static_cast<char>(scales[7]))));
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
    const bool do_nt = nt_store && ((align_or & 63u) == 0u);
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
    const bool do_nt = nt_store && ((align_or & 63u) == 0u);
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
        if (erased_parent[j] != 0u) epts[E++] = subspace_pt[j];
    }
    if (E == 0u) {
        std::memset(out_logs, 0, n_par);
        return;
    }
    alignas(64) uint8_t prod[256];
    if (n_par <= 64u) {
        const __m512i pts = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(subspace_pt));
        __m512i acc0 = _mm512_set1_epi8(1);
        __m512i acc1 = _mm512_set1_epi8(1);
        uint32_t e = 0u;
        for (; e + 2u <= E; e += 2u) {
            const __m512i d0 = _mm512_xor_si512(pts, _mm512_set1_epi8(static_cast<char>(epts[e])));
            const __m512i d1 = _mm512_xor_si512(pts, _mm512_set1_epi8(static_cast<char>(epts[e + 1u])));
            acc0 = _mm512_mask_gf2p8mul_epi8(acc0, _mm512_test_epi8_mask(d0, d0), acc0, d0);
            acc1 = _mm512_mask_gf2p8mul_epi8(acc1, _mm512_test_epi8_mask(d1, d1), acc1, d1);
        }
        if (e < E) {
            const __m512i d0 = _mm512_xor_si512(pts, _mm512_set1_epi8(static_cast<char>(epts[e])));
            acc0 = _mm512_mask_gf2p8mul_epi8(acc0, _mm512_test_epi8_mask(d0, d0), acc0, d0);
        }
        acc0 = _mm512_gf2p8mul_epi8(acc0, acc1);
        _mm512_store_si512(reinterpret_cast<__m512i*>(prod), acc0);
    } else if (n_par <= 128u) {
        const __m512i pts0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(subspace_pt));
        const __m512i pts1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(subspace_pt + 64u));
        __m512i acc0 = _mm512_set1_epi8(1);
        __m512i acc1 = _mm512_set1_epi8(1);
        for (uint32_t e = 0u; e < E; ++e) {
            const __m512i ve = _mm512_set1_epi8(static_cast<char>(epts[e]));
            const __m512i d0 = _mm512_xor_si512(pts0, ve);
            const __m512i d1 = _mm512_xor_si512(pts1, ve);
            acc0 = _mm512_mask_gf2p8mul_epi8(acc0, _mm512_test_epi8_mask(d0, d0), acc0, d0);
            acc1 = _mm512_mask_gf2p8mul_epi8(acc1, _mm512_test_epi8_mask(d1, d1), acc1, d1);
        }
        _mm512_store_si512(reinterpret_cast<__m512i*>(prod), acc0);
        _mm512_store_si512(reinterpret_cast<__m512i*>(prod + 64u), acc1);
    } else {
        const __m512i pts0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(subspace_pt));
        const __m512i pts1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(subspace_pt + 64u));
        const __m512i pts2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(subspace_pt + 128u));
        const __m512i pts3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(subspace_pt + 192u));
        __m512i acc0 = _mm512_set1_epi8(1);
        __m512i acc1 = _mm512_set1_epi8(1);
        __m512i acc2 = _mm512_set1_epi8(1);
        __m512i acc3 = _mm512_set1_epi8(1);
        for (uint32_t e = 0u; e < E; ++e) {
            const __m512i ve = _mm512_set1_epi8(static_cast<char>(epts[e]));
            const __m512i d0 = _mm512_xor_si512(pts0, ve);
            const __m512i d1 = _mm512_xor_si512(pts1, ve);
            const __m512i d2 = _mm512_xor_si512(pts2, ve);
            const __m512i d3 = _mm512_xor_si512(pts3, ve);
            acc0 = _mm512_mask_gf2p8mul_epi8(acc0, _mm512_test_epi8_mask(d0, d0), acc0, d0);
            acc1 = _mm512_mask_gf2p8mul_epi8(acc1, _mm512_test_epi8_mask(d1, d1), acc1, d1);
            acc2 = _mm512_mask_gf2p8mul_epi8(acc2, _mm512_test_epi8_mask(d2, d2), acc2, d2);
            acc3 = _mm512_mask_gf2p8mul_epi8(acc3, _mm512_test_epi8_mask(d3, d3), acc3, d3);
        }
        _mm512_store_si512(reinterpret_cast<__m512i*>(prod), acc0);
        _mm512_store_si512(reinterpret_cast<__m512i*>(prod + 64u), acc1);
        _mm512_store_si512(reinterpret_cast<__m512i*>(prod + 128u), acc2);
        _mm512_store_si512(reinterpret_cast<__m512i*>(prod + 192u), acc3);
    }
    for (uint32_t i = 0u; i < n_par; ++i) {
        out_logs[i] = log_table[prod[i]];
    }
}

namespace {

// Low-register-pressure R8 forward/inverse helpers for single-pass T=16 register-resident decode
// (broadcasts twiddles on-demand so lo0..lo7 + hi0..hi7 + d0..d7 + <=3 temps = 27/32 ZMMs, 0 spills!).
static CHEETAH_FORCE_INLINE void r8_inv_512_ondemand(__m512i& d0, __m512i& d1, __m512i& d2, __m512i& d3,
                                                     __m512i& d4, __m512i& d5, __m512i& d6, __m512i& d7,
                                                     const uint8_t* tw) noexcept {
    CHEETAH_ASM_KEEP("+r"(tw));
    d1 = _mm512_xor_si512(d1, d0);
    d3 = _mm512_xor_si512(d3, d2);
    d5 = _mm512_xor_si512(d5, d4);
    d7 = _mm512_xor_si512(d7, d6);
    d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d1, zmm_broadcast_u8(tw[3])));
    d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d3, zmm_broadcast_u8(tw[4])));
    CHEETAH_ASM_KEEP("+r"(tw), "+v"(d0), "+v"(d2));
    d4 = _mm512_xor_si512(d4, _mm512_gf2p8mul_epi8(d5, zmm_broadcast_u8(tw[5])));
    d6 = _mm512_xor_si512(d6, _mm512_gf2p8mul_epi8(d7, zmm_broadcast_u8(tw[6])));

    d2 = _mm512_xor_si512(d2, d0);
    d3 = _mm512_xor_si512(d3, d1);
    d6 = _mm512_xor_si512(d6, d4);
    d7 = _mm512_xor_si512(d7, d5);
    CHEETAH_ASM_KEEP("+r"(tw));
    {
        const __m512i vm0 = zmm_broadcast_u8(tw[1]);
        d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d2, vm0));
        d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d3, vm0));
    }
    {
        const __m512i vm1 = zmm_broadcast_u8(tw[2]);
        d4 = _mm512_xor_si512(d4, _mm512_gf2p8mul_epi8(d6, vm1));
        d5 = _mm512_xor_si512(d5, _mm512_gf2p8mul_epi8(d7, vm1));
    }

    d4 = _mm512_xor_si512(d4, d0);
    d5 = _mm512_xor_si512(d5, d1);
    d6 = _mm512_xor_si512(d6, d2);
    d7 = _mm512_xor_si512(d7, d3);
    CHEETAH_ASM_KEEP("+r"(tw));
    {
        const __m512i vhi = zmm_broadcast_u8(tw[0]);
        d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d4, vhi));
        d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d5, vhi));
        d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d6, vhi));
        d3 = _mm512_xor_si512(d3, _mm512_gf2p8mul_epi8(d7, vhi));
    }
}

static CHEETAH_FORCE_INLINE void r8_fwd_512_ondemand(__m512i& d0, __m512i& d1, __m512i& d2, __m512i& d3,
                                                     __m512i& d4, __m512i& d5, __m512i& d6, __m512i& d7,
                                                     const uint8_t* tw) noexcept {
    CHEETAH_ASM_KEEP("+r"(tw));
    {
        const __m512i vhi = zmm_broadcast_u8(tw[0]);
        d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d4, vhi));
        d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d5, vhi));
        d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d6, vhi));
        d3 = _mm512_xor_si512(d3, _mm512_gf2p8mul_epi8(d7, vhi));
    }
    d4 = _mm512_xor_si512(d4, d0);
    d5 = _mm512_xor_si512(d5, d1);
    d6 = _mm512_xor_si512(d6, d2);
    d7 = _mm512_xor_si512(d7, d3);
    CHEETAH_ASM_KEEP("+r"(tw));
    {
        const __m512i vm0 = zmm_broadcast_u8(tw[1]);
        d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d2, vm0));
        d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d3, vm0));
    }
    {
        const __m512i vm1 = zmm_broadcast_u8(tw[2]);
        d4 = _mm512_xor_si512(d4, _mm512_gf2p8mul_epi8(d6, vm1));
        d5 = _mm512_xor_si512(d5, _mm512_gf2p8mul_epi8(d7, vm1));
    }
    d2 = _mm512_xor_si512(d2, d0);
    d3 = _mm512_xor_si512(d3, d1);
    d6 = _mm512_xor_si512(d6, d4);
    d7 = _mm512_xor_si512(d7, d5);
    CHEETAH_ASM_KEEP("+r"(tw));
    d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d1, zmm_broadcast_u8(tw[3])));
    d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d3, zmm_broadcast_u8(tw[4])));
    CHEETAH_ASM_KEEP("+r"(tw), "+v"(d0), "+v"(d2));
    d4 = _mm512_xor_si512(d4, _mm512_gf2p8mul_epi8(d5, zmm_broadcast_u8(tw[5])));
    d6 = _mm512_xor_si512(d6, _mm512_gf2p8mul_epi8(d7, zmm_broadcast_u8(tw[6])));
    d1 = _mm512_xor_si512(d1, d0);
    d3 = _mm512_xor_si512(d3, d2);
    d5 = _mm512_xor_si512(d5, d4);
    d7 = _mm512_xor_si512(d7, d6);
}

}  // namespace

// Single-pass 100%-register-resident 4-step T=16 Cantor LCH decode (0 bytes of h_later/tmp
// memory traffic, 0 stack lane buffers, <= 27/32 ZMMs!).
CHEETAH_NOINLINE void gf256_t16_alg5_decode_gfni(const R1T16Alg5Plan* __restrict plan,
                                                 size_t off,
                                                 size_t bytes,
                                                 bool /*nt_store*/) noexcept {
    if (bytes == 0u || plan->num_s1 == 0u) return;
    const uint32_t ns1 = plan->num_s1;
    const uint32_t ns4 = plan->num_s4;
    const R1SrcLane* par_lp = plan->par_lanes;
    CHEETAH_ASM_KEEP("+r"(par_lp));

    for (size_t pos = 0u; pos + 64u <= bytes; pos += 64u) {
        const size_t spos = off + pos;
        const R1T16Alg5Plan* pp = plan;
        CHEETAH_ASM_KEEP("+r"(pp));
        // Step 1: h = 0 peeled, accumulate lo = XOR_h(w_h * d_h) and hi = XOR_h(d_h), then once
        // after the loop form H = hi ^ lo = XOR_h((1 ^ w_h) * d_h)! 0 ZMM spills on GCC & Clang!
        __m512i lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7;
        __m512i hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7;
        {
            const R1T16Step1Half* sh = &pp->s1[0];
            CHEETAH_ASM_KEEP("+r"(sh));
            const R1SrcLane* ln = sh->lanes;
            hi0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ln[0].base + (spos & ln[0].idx_mask)));
            hi1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ln[1].base + (spos & ln[1].idx_mask)));
            hi2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ln[2].base + (spos & ln[2].idx_mask)));
            hi3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ln[3].base + (spos & ln[3].idx_mask)));
            hi4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ln[4].base + (spos & ln[4].idx_mask)));
            hi5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ln[5].base + (spos & ln[5].idx_mask)));
            hi6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ln[6].base + (spos & ln[6].idx_mask)));
            hi7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ln[7].base + (spos & ln[7].idx_mask)));
            r8_inv_512_ondemand(hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7, sh->tw7);
            const __m512i vw = zmm_broadcast_u8(sh->w_lo);
            lo0 = _mm512_gf2p8mul_epi8(hi0, vw);
            lo1 = _mm512_gf2p8mul_epi8(hi1, vw);
            lo2 = _mm512_gf2p8mul_epi8(hi2, vw);
            lo3 = _mm512_gf2p8mul_epi8(hi3, vw);
            lo4 = _mm512_gf2p8mul_epi8(hi4, vw);
            lo5 = _mm512_gf2p8mul_epi8(hi5, vw);
            lo6 = _mm512_gf2p8mul_epi8(hi6, vw);
            lo7 = _mm512_gf2p8mul_epi8(hi7, vw);
        }
        for (uint32_t h = 1u; h < ns1; ++h) {
            const R1T16Step1Half* sh = &pp->s1[h];
            CHEETAH_ASM_KEEP("+r"(sh));
            const R1SrcLane* ln = sh->lanes;
            __m512i d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ln[0].base + (spos & ln[0].idx_mask)));
            __m512i d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ln[1].base + (spos & ln[1].idx_mask)));
            __m512i d2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ln[2].base + (spos & ln[2].idx_mask)));
            __m512i d3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ln[3].base + (spos & ln[3].idx_mask)));
            __m512i d4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ln[4].base + (spos & ln[4].idx_mask)));
            __m512i d5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ln[5].base + (spos & ln[5].idx_mask)));
            __m512i d6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ln[6].base + (spos & ln[6].idx_mask)));
            __m512i d7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ln[7].base + (spos & ln[7].idx_mask)));
            r8_inv_512_ondemand(d0, d1, d2, d3, d4, d5, d6, d7, sh->tw7);
            const __m512i vw = zmm_broadcast_u8(sh->w_lo);
            hi0 = _mm512_xor_si512(hi0, d0); d0 = _mm512_gf2p8mul_epi8(d0, vw); lo0 = _mm512_xor_si512(lo0, d0);
            hi1 = _mm512_xor_si512(hi1, d1); d1 = _mm512_gf2p8mul_epi8(d1, vw); lo1 = _mm512_xor_si512(lo1, d1);
            hi2 = _mm512_xor_si512(hi2, d2); d2 = _mm512_gf2p8mul_epi8(d2, vw); lo2 = _mm512_xor_si512(lo2, d2);
            hi3 = _mm512_xor_si512(hi3, d3); d3 = _mm512_gf2p8mul_epi8(d3, vw); lo3 = _mm512_xor_si512(lo3, d3);
            hi4 = _mm512_xor_si512(hi4, d4); d4 = _mm512_gf2p8mul_epi8(d4, vw); lo4 = _mm512_xor_si512(lo4, d4);
            hi5 = _mm512_xor_si512(hi5, d5); d5 = _mm512_gf2p8mul_epi8(d5, vw); lo5 = _mm512_xor_si512(lo5, d5);
            hi6 = _mm512_xor_si512(hi6, d6); d6 = _mm512_gf2p8mul_epi8(d6, vw); lo6 = _mm512_xor_si512(lo6, d6);
            hi7 = _mm512_xor_si512(hi7, d7); d7 = _mm512_gf2p8mul_epi8(d7, vw); lo7 = _mm512_xor_si512(lo7, d7);
            CHEETAH_ASM_KEEP("+v"(lo0), "+v"(lo1), "+v"(lo2), "+v"(lo3), "+v"(lo4), "+v"(lo5), "+v"(lo6), "+v"(lo7));
            CHEETAH_ASM_KEEP("+v"(hi0), "+v"(hi1), "+v"(hi2), "+v"(hi3), "+v"(hi4), "+v"(hi5), "+v"(hi6), "+v"(hi7));
        }
        hi0 = _mm512_xor_si512(hi0, lo0); hi1 = _mm512_xor_si512(hi1, lo1);
        hi2 = _mm512_xor_si512(hi2, lo2); hi3 = _mm512_xor_si512(hi3, lo3);
        hi4 = _mm512_xor_si512(hi4, lo4); hi5 = _mm512_xor_si512(hi5, lo5);
        hi6 = _mm512_xor_si512(hi6, lo6); hi7 = _mm512_xor_si512(hi7, lo7);

        // Step 2+3 (in-register on lo0..lo7 and hi0..hi7; ZERO slab loads/stores!).
        {
            CHEETAH_ASM_KEEP("+r"(pp));
            r8_fwd_512_ondemand(lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7, pp->b0_tw7[0]);
            const uint8_t* lam0 = pp->blk0_lam;
            const R1SrcLane* pl0 = par_lp;
            CHEETAH_ASM_KEEP("+r"(lam0), "+r"(pl0));
            lo0 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(lo0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl0[0].base + (spos & pl0[0].idx_mask)))), zmm_broadcast_u8(lam0[0]));
            lo1 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(lo1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl0[1].base + (spos & pl0[1].idx_mask)))), zmm_broadcast_u8(lam0[1]));
            lo2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(lo2, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl0[2].base + (spos & pl0[2].idx_mask)))), zmm_broadcast_u8(lam0[2]));
            lo3 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(lo3, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl0[3].base + (spos & pl0[3].idx_mask)))), zmm_broadcast_u8(lam0[3]));
            CHEETAH_ASM_KEEP("+r"(lam0), "+r"(pl0));
            lo4 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(lo4, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl0[4].base + (spos & pl0[4].idx_mask)))), zmm_broadcast_u8(lam0[4]));
            lo5 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(lo5, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl0[5].base + (spos & pl0[5].idx_mask)))), zmm_broadcast_u8(lam0[5]));
            lo6 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(lo6, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl0[6].base + (spos & pl0[6].idx_mask)))), zmm_broadcast_u8(lam0[6]));
            lo7 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(lo7, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl0[7].base + (spos & pl0[7].idx_mask)))), zmm_broadcast_u8(lam0[7]));
            r8_inv_512_ondemand(lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7, pp->b0_tw7[0]);
            CHEETAH_ASM_KEEP("+r"(pp));
            r8_fwd_512_ondemand(hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7, pp->b0_tw7[1]);
            const uint8_t* lam1 = pp->blk0_lam + 8u;
            const R1SrcLane* pl1 = par_lp + 8u;
            CHEETAH_ASM_KEEP("+r"(lam1), "+r"(pl1));
            hi0 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(hi0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl1[0].base + (spos & pl1[0].idx_mask)))), zmm_broadcast_u8(lam1[0]));
            hi1 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(hi1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl1[1].base + (spos & pl1[1].idx_mask)))), zmm_broadcast_u8(lam1[1]));
            hi2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(hi2, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl1[2].base + (spos & pl1[2].idx_mask)))), zmm_broadcast_u8(lam1[2]));
            hi3 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(hi3, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl1[3].base + (spos & pl1[3].idx_mask)))), zmm_broadcast_u8(lam1[3]));
            CHEETAH_ASM_KEEP("+r"(lam1), "+r"(pl1));
            hi4 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(hi4, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl1[4].base + (spos & pl1[4].idx_mask)))), zmm_broadcast_u8(lam1[4]));
            hi5 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(hi5, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl1[5].base + (spos & pl1[5].idx_mask)))), zmm_broadcast_u8(lam1[5]));
            hi6 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(hi6, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl1[6].base + (spos & pl1[6].idx_mask)))), zmm_broadcast_u8(lam1[6]));
            hi7 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(hi7, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl1[7].base + (spos & pl1[7].idx_mask)))), zmm_broadcast_u8(lam1[7]));
            r8_inv_512_ondemand(hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7, pp->b0_tw7[1]);
        }

        // Convert (L, H) -> (L, L ^ H) in-register so Step 4a is branchless L ^ mul(hi, tw_top).
        hi0 = _mm512_xor_si512(hi0, lo0); hi1 = _mm512_xor_si512(hi1, lo1);
        hi2 = _mm512_xor_si512(hi2, lo2); hi3 = _mm512_xor_si512(hi3, lo3);
        hi4 = _mm512_xor_si512(hi4, lo4); hi5 = _mm512_xor_si512(hi5, lo5);
        hi6 = _mm512_xor_si512(hi6, lo6); hi7 = _mm512_xor_si512(hi7, lo7);

        // Step 4a: evaluate and store every erased half directly from (lo0..lo7, hi0..hi7)!
        for (uint32_t h = 0u; h < ns4; ++h) {
            const R1T16Step4Half* s4 = &pp->s4[h];
            CHEETAH_ASM_KEEP("+r"(s4));
            const __m512i vtw = zmm_broadcast_u8(s4->tw_top);
            __m512i d0 = _mm512_xor_si512(lo0, _mm512_gf2p8mul_epi8(hi0, vtw));
            __m512i d1 = _mm512_xor_si512(lo1, _mm512_gf2p8mul_epi8(hi1, vtw));
            __m512i d2 = _mm512_xor_si512(lo2, _mm512_gf2p8mul_epi8(hi2, vtw));
            __m512i d3 = _mm512_xor_si512(lo3, _mm512_gf2p8mul_epi8(hi3, vtw));
            __m512i d4 = _mm512_xor_si512(lo4, _mm512_gf2p8mul_epi8(hi4, vtw));
            __m512i d5 = _mm512_xor_si512(lo5, _mm512_gf2p8mul_epi8(hi5, vtw));
            __m512i d6 = _mm512_xor_si512(lo6, _mm512_gf2p8mul_epi8(hi6, vtw));
            __m512i d7 = _mm512_xor_si512(lo7, _mm512_gf2p8mul_epi8(hi7, vtw));
            const uint8_t* tw = s4->tw7;
            const uint8_t dm = s4->dst_mask;
            {
                const __m512i vhi = zmm_broadcast_u8(tw[0]);
                d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d4, vhi));
                d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d5, vhi));
                d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d6, vhi));
                d3 = _mm512_xor_si512(d3, _mm512_gf2p8mul_epi8(d7, vhi));
                d4 = _mm512_xor_si512(d4, d0); d5 = _mm512_xor_si512(d5, d1);
                d6 = _mm512_xor_si512(d6, d2); d7 = _mm512_xor_si512(d7, d3);
            }
            if (dm & 0x0Fu) {
                const __m512i vm0 = zmm_broadcast_u8(tw[1]);
                d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d2, vm0));
                d1 = _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(d3, vm0));
                d2 = _mm512_xor_si512(d2, d0); d3 = _mm512_xor_si512(d3, d1);
                d0 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(d1, zmm_broadcast_u8(tw[3])));
                d2 = _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(d3, zmm_broadcast_u8(tw[4])));
                d1 = _mm512_xor_si512(d1, d0); d3 = _mm512_xor_si512(d3, d2);
                if (dm & 0x01u) _mm512_storeu_si512(reinterpret_cast<__m512i*>(s4->dsts[0] + spos), _mm512_gf2p8mul_epi8(d0, zmm_broadcast_u8(s4->scales[0])));
                if (dm & 0x02u) _mm512_storeu_si512(reinterpret_cast<__m512i*>(s4->dsts[1] + spos), _mm512_gf2p8mul_epi8(d1, zmm_broadcast_u8(s4->scales[1])));
                if (dm & 0x04u) _mm512_storeu_si512(reinterpret_cast<__m512i*>(s4->dsts[2] + spos), _mm512_gf2p8mul_epi8(d2, zmm_broadcast_u8(s4->scales[2])));
                if (dm & 0x08u) _mm512_storeu_si512(reinterpret_cast<__m512i*>(s4->dsts[3] + spos), _mm512_gf2p8mul_epi8(d3, zmm_broadcast_u8(s4->scales[3])));
            }
            if (dm & 0xF0u) {
                const __m512i vm1 = zmm_broadcast_u8(tw[2]);
                d4 = _mm512_xor_si512(d4, _mm512_gf2p8mul_epi8(d6, vm1));
                d5 = _mm512_xor_si512(d5, _mm512_gf2p8mul_epi8(d7, vm1));
                d6 = _mm512_xor_si512(d6, d4); d7 = _mm512_xor_si512(d7, d5);
                d4 = _mm512_xor_si512(d4, _mm512_gf2p8mul_epi8(d5, zmm_broadcast_u8(tw[5])));
                d6 = _mm512_xor_si512(d6, _mm512_gf2p8mul_epi8(d7, zmm_broadcast_u8(tw[6])));
                d5 = _mm512_xor_si512(d5, d4); d7 = _mm512_xor_si512(d7, d6);
                if (dm & 0x10u) _mm512_storeu_si512(reinterpret_cast<__m512i*>(s4->dsts[4] + spos), _mm512_gf2p8mul_epi8(d4, zmm_broadcast_u8(s4->scales[4])));
                if (dm & 0x20u) _mm512_storeu_si512(reinterpret_cast<__m512i*>(s4->dsts[5] + spos), _mm512_gf2p8mul_epi8(d5, zmm_broadcast_u8(s4->scales[5])));
                if (dm & 0x40u) _mm512_storeu_si512(reinterpret_cast<__m512i*>(s4->dsts[6] + spos), _mm512_gf2p8mul_epi8(d6, zmm_broadcast_u8(s4->scales[6])));
                if (dm & 0x80u) _mm512_storeu_si512(reinterpret_cast<__m512i*>(s4->dsts[7] + spos), _mm512_gf2p8mul_epi8(d7, zmm_broadcast_u8(s4->scales[7])));
            }
        }
    }
}

// Single-pass workspace-backed 4-step T=64 Cantor LCH decode:
//   - Streams `cur` contiguous bytes (multiple of 128B, e.g. 256/512/1024B) per 8-shard leaf group
//     so 4K-strided caller shards (S=4096, 8192) sweep across multiple L1D sets & lock the HW
//     stream prefetcher instead of thrashing 2 L1D sets!
//   - Zero stack slab buffers (+0 B caller workspace via existing ws_buf), padded g_step = 8*cur + 64
//     eliminating internal 4K aliasing, Step 2a fused into Step 1 last block, Step 4a b=0 fused
//     into Step 3, sparse half-skip in Step 4a, 0 ZMM spills on GCC & Clang!
CHEETAH_NOINLINE void gf256_t64_alg5_decode_gfni(const R1T64Alg5Plan* __restrict plan,
                                                 uint8_t* __restrict ws_buf,
                                                 size_t tile_bytes,
                                                 size_t off,
                                                 size_t bytes) noexcept {
    if (bytes == 0u || plan->num_s1 == 0u || plan->num_s4 == 0u) return;
    const uint32_t ns1 = plan->num_s1;
    const uint32_t ns4 = plan->num_s4;
    const size_t t_step = (tile_bytes >= 128u) ? (tile_bytes & ~size_t{127u}) : size_t{128u};
    size_t s = 0u;

    for (; s + 128u <= bytes; ) {
        const size_t rem = (bytes - s) & ~size_t{127u};
        const size_t cur = (rem < t_step) ? rem : t_step;
        const size_t g_step = size_t{8u} * cur + size_t{64u};
        uint8_t* h_buf = ws_buf;
        uint8_t* tmp_buf = ws_buf + size_t{8u} * g_step + size_t{192u};
        const R1T64Alg5Plan* pp = plan;
        CHEETAH_ASM_KEEP("+r"(h_buf), "+r"(tmp_buf), "+r"(pp));
        const size_t spos_base = off + s;

        // Step 1 (+ Step 2a fused into the last bulk block):
        for (uint32_t b = 0u; b < ns1; ++b) {
            const R1T64Step1Blk* sb = &pp->s1[b];
            CHEETAH_ASM_KEEP("+r"(sb));
            const uint8_t any_mask = sb->g_any_mask;
            // Pass A: 8 leaf R8 IFFTs streaming `cur` contiguous bytes per 8-shard group!
            for (uint32_t g = 0u; g < 8u; ++g) {
                uint8_t* dst_g = tmp_buf + static_cast<size_t>(g) * g_step;
                if (((any_mask >> g) & 1u) == 0u) {
                    std::memset(dst_g, 0, size_t{8u} * cur);
                    continue;
                }
                const R1SrcLane* gl = sb->lanes + static_cast<size_t>(g) * 8u;
                const uint8_t* tw = sb->leaf_tw7 + static_cast<size_t>(g) * 7u;
                CHEETAH_ASM_KEEP("+r"(gl), "+r"(tw));
                const __m512i vhi = zmm_broadcast_u8(tw[0]);
                const __m512i vm0 = zmm_broadcast_u8(tw[1]);
                const __m512i vm1 = zmm_broadcast_u8(tw[2]);
                const __m512i vl0 = zmm_broadcast_u8(tw[3]);
                const __m512i vl1 = zmm_broadcast_u8(tw[4]);
                const __m512i vl2 = zmm_broadcast_u8(tw[5]);
                const __m512i vl3 = zmm_broadcast_u8(tw[6]);
                for (size_t p = 0u; p < cur; p += 128u) {
                    const size_t spos = spos_base + p;
                    const uint8_t* sp;
                    sp = gl[0].base + (spos & gl[0].idx_mask); __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u));
                    sp = gl[1].base + (spos & gl[1].idx_mask); __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u));
                    sp = gl[2].base + (spos & gl[2].idx_mask); __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u));
                    sp = gl[3].base + (spos & gl[3].idx_mask); __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u));
                    sp = gl[4].base + (spos & gl[4].idx_mask); __m512i a4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u));
                    sp = gl[5].base + (spos & gl[5].idx_mask); __m512i a5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u));
                    sp = gl[6].base + (spos & gl[6].idx_mask); __m512i a6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u));
                    sp = gl[7].base + (spos & gl[7].idx_mask); __m512i a7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u));
                    r8_inv_body_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
                    r8_inv_body_512<false>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
                    uint8_t* dp = dst_g + p;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a0); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b0); dp += cur;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a1); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b1); dp += cur;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a2); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b2); dp += cur;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a3); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b3); dp += cur;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a4); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b4); dp += cur;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a5); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b5); dp += cur;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a6); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b6); dp += cur;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a7); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b7);
                }
            }
            // Pass B: top R8 IFFT across all 8*cur bytes (+ fused Step 2a on last block!).
            const bool is_last = (b + 1u == ns1);
            const size_t g_bytes = size_t{8u} * cur;
            if (!is_last) {
                const uint8_t* ttw = sb->top_tw7;
                CHEETAH_ASM_KEEP("+r"(ttw));
                const __m512i vhi = zmm_broadcast_u8(ttw[0]);
                const __m512i vm0 = zmm_broadcast_u8(ttw[1]);
                const __m512i vm1 = zmm_broadcast_u8(ttw[2]);
                const __m512i vl0 = zmm_broadcast_u8(ttw[3]);
                const __m512i vl1 = zmm_broadcast_u8(ttw[4]);
                const __m512i vl2 = zmm_broadcast_u8(ttw[5]);
                const __m512i vl3 = zmm_broadcast_u8(ttw[6]);
                for (size_t off_g = 0u; off_g < g_bytes; off_g += 128u) {
                    const uint8_t* sp = tmp_buf + off_g;
                    __m512i a0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u));
                    r8_inv_body_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
                    r8_inv_body_512<false>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
                    uint8_t* dp = h_buf + off_g;
                    if (b == 0u) {
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a0); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b0); dp += g_step;
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a1); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b1); dp += g_step;
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a2); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b2); dp += g_step;
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a3); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b3); dp += g_step;
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a4); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b4); dp += g_step;
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a5); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b5); dp += g_step;
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a6); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b6); dp += g_step;
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a7); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b7);
                    } else {
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_load_si512(reinterpret_cast<const __m512i*>(dp)), a0));
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), _mm512_xor_si512(_mm512_load_si512(reinterpret_cast<const __m512i*>(dp + 64u)), b0)); dp += g_step;
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_load_si512(reinterpret_cast<const __m512i*>(dp)), a1));
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), _mm512_xor_si512(_mm512_load_si512(reinterpret_cast<const __m512i*>(dp + 64u)), b1)); dp += g_step;
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_load_si512(reinterpret_cast<const __m512i*>(dp)), a2));
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), _mm512_xor_si512(_mm512_load_si512(reinterpret_cast<const __m512i*>(dp + 64u)), b2)); dp += g_step;
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_load_si512(reinterpret_cast<const __m512i*>(dp)), a3));
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), _mm512_xor_si512(_mm512_load_si512(reinterpret_cast<const __m512i*>(dp + 64u)), b3)); dp += g_step;
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_load_si512(reinterpret_cast<const __m512i*>(dp)), a4));
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), _mm512_xor_si512(_mm512_load_si512(reinterpret_cast<const __m512i*>(dp + 64u)), b4)); dp += g_step;
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_load_si512(reinterpret_cast<const __m512i*>(dp)), a5));
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), _mm512_xor_si512(_mm512_load_si512(reinterpret_cast<const __m512i*>(dp + 64u)), b5)); dp += g_step;
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_load_si512(reinterpret_cast<const __m512i*>(dp)), a6));
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), _mm512_xor_si512(_mm512_load_si512(reinterpret_cast<const __m512i*>(dp + 64u)), b6)); dp += g_step;
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp), _mm512_xor_si512(_mm512_load_si512(reinterpret_cast<const __m512i*>(dp)), a7));
                        _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), _mm512_xor_si512(_mm512_load_si512(reinterpret_cast<const __m512i*>(dp + 64u)), b7));
                    }
                }
            } else {
                for (size_t off_g = 0u; off_g < g_bytes; off_g += 128u) {
                    const uint8_t* sp = tmp_buf + off_g;
                    __m512i a0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u));
                    {
                        const uint8_t* ttw = sb->top_tw7;
                        CHEETAH_ASM_KEEP("+r"(ttw));
                        const __m512i vhi = zmm_broadcast_u8(ttw[0]);
                        const __m512i vm0 = zmm_broadcast_u8(ttw[1]);
                        const __m512i vm1 = zmm_broadcast_u8(ttw[2]);
                        const __m512i vl0 = zmm_broadcast_u8(ttw[3]);
                        const __m512i vl1 = zmm_broadcast_u8(ttw[4]);
                        const __m512i vl2 = zmm_broadcast_u8(ttw[5]);
                        const __m512i vl3 = zmm_broadcast_u8(ttw[6]);
                        r8_inv_body_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
                        r8_inv_body_512<false>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
                    }
                    uint8_t* dp = h_buf + off_g;
                    if (b > 0u) {
                        uint8_t* hp = dp;
                        a0 = _mm512_xor_si512(a0, _mm512_load_si512(reinterpret_cast<const __m512i*>(hp))); b0 = _mm512_xor_si512(b0, _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u))); hp += g_step;
                        a1 = _mm512_xor_si512(a1, _mm512_load_si512(reinterpret_cast<const __m512i*>(hp))); b1 = _mm512_xor_si512(b1, _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u))); hp += g_step;
                        a2 = _mm512_xor_si512(a2, _mm512_load_si512(reinterpret_cast<const __m512i*>(hp))); b2 = _mm512_xor_si512(b2, _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u))); hp += g_step;
                        a3 = _mm512_xor_si512(a3, _mm512_load_si512(reinterpret_cast<const __m512i*>(hp))); b3 = _mm512_xor_si512(b3, _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u))); hp += g_step;
                        a4 = _mm512_xor_si512(a4, _mm512_load_si512(reinterpret_cast<const __m512i*>(hp))); b4 = _mm512_xor_si512(b4, _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u))); hp += g_step;
                        a5 = _mm512_xor_si512(a5, _mm512_load_si512(reinterpret_cast<const __m512i*>(hp))); b5 = _mm512_xor_si512(b5, _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u))); hp += g_step;
                        a6 = _mm512_xor_si512(a6, _mm512_load_si512(reinterpret_cast<const __m512i*>(hp))); b6 = _mm512_xor_si512(b6, _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u))); hp += g_step;
                        a7 = _mm512_xor_si512(a7, _mm512_load_si512(reinterpret_cast<const __m512i*>(hp))); b7 = _mm512_xor_si512(b7, _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u)));
                    }
                    {
                        const uint8_t* b0tw = pp->b0_top_tw7;
                        CHEETAH_ASM_KEEP("+r"(b0tw), "+v"(a0), "+v"(a7), "+v"(b0), "+v"(b7));
                        const __m512i vhi = zmm_broadcast_u8(b0tw[0]);
                        const __m512i vm0 = zmm_broadcast_u8(b0tw[1]);
                        const __m512i vm1 = zmm_broadcast_u8(b0tw[2]);
                        r8_fwd_stage12_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1);
                        r8_fwd_stage12_512<false>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1);
                        CHEETAH_ASM_KEEP("+r"(b0tw), "+v"(a0), "+v"(b0));
                        const __m512i vl0 = zmm_broadcast_u8(b0tw[3]);
                        const __m512i vl1 = zmm_broadcast_u8(b0tw[4]);
                        const __m512i vl2 = zmm_broadcast_u8(b0tw[5]);
                        const __m512i vl3 = zmm_broadcast_u8(b0tw[6]);
                        r8_fwd_stage3_half_512(a0, a1, a2, a3, vl0, vl1);
                        r8_fwd_stage3_half_512(a4, a5, a6, a7, vl2, vl3);
                        r8_fwd_stage3_half_512(b0, b1, b2, b3, vl0, vl1);
                        r8_fwd_stage3_half_512(b4, b5, b6, b7, vl2, vl3);
                    }
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a0); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b0); dp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a1); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b1); dp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a2); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b2); dp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a3); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b3); dp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a4); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b4); dp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a5); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b5); dp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a6); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b6); dp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dp), a7); _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 64u), b7);
                }
            }
        }

        // Step 2b: 8 leaf fused (FFT_8 + XOR parity + mul Lambda + IFFT_8), streaming `cur` bytes!
        for (uint32_t g = 0u; g < 8u; ++g) {
            uint8_t* gp_base = h_buf + static_cast<size_t>(g) * g_step;
            const uint8_t* tw = pp->b0_leaf_tw7 + static_cast<size_t>(g) * 7u;
            const uint8_t* lam = pp->blk0_lam + static_cast<size_t>(g) * 8u;
            const R1SrcLane* pl = pp->par_lanes + static_cast<size_t>(g) * 8u;
            CHEETAH_ASM_KEEP("+r"(tw), "+r"(lam), "+r"(pl));
            const __m512i vhi = zmm_broadcast_u8(tw[0]);
            const __m512i vm0 = zmm_broadcast_u8(tw[1]);
            const __m512i vm1 = zmm_broadcast_u8(tw[2]);
            const __m512i vl0 = zmm_broadcast_u8(tw[3]);
            const __m512i vl1 = zmm_broadcast_u8(tw[4]);
            const __m512i vl2 = zmm_broadcast_u8(tw[5]);
            const __m512i vl3 = zmm_broadcast_u8(tw[6]);
            for (size_t p = 0u; p < cur; p += 128u) {
                const size_t spos = spos_base + p;
                uint8_t* gp = gp_base + p;
                __m512i a0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp)); __m512i b0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp + 64u)); gp += cur;
                __m512i a1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp)); __m512i b1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp + 64u)); gp += cur;
                __m512i a2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp)); __m512i b2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp + 64u)); gp += cur;
                __m512i a3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp)); __m512i b3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp + 64u)); gp += cur;
                __m512i a4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp)); __m512i b4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp + 64u)); gp += cur;
                __m512i a5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp)); __m512i b5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp + 64u)); gp += cur;
                __m512i a6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp)); __m512i b6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp + 64u)); gp += cur;
                __m512i a7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp)); __m512i b7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp + 64u));
                r8_fwd_stage12_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1);
                r8_fwd_stage12_512<false>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1);
                r8_fwd_stage3_half_512(a0, a1, a2, a3, vl0, vl1);
                r8_fwd_stage3_half_512(a4, a5, a6, a7, vl2, vl3);
                r8_fwd_stage3_half_512(b0, b1, b2, b3, vl0, vl1);
                r8_fwd_stage3_half_512(b4, b5, b6, b7, vl2, vl3);
                const uint8_t* sp;
                __m512i vlam;
                sp = pl[0].base + (spos & pl[0].idx_mask); vlam = zmm_broadcast_u8(lam[0]); a0 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp))), vlam); b0 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(b0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u))), vlam);
                sp = pl[1].base + (spos & pl[1].idx_mask); vlam = zmm_broadcast_u8(lam[1]); a1 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp))), vlam); b1 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(b1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u))), vlam);
                sp = pl[2].base + (spos & pl[2].idx_mask); vlam = zmm_broadcast_u8(lam[2]); a2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a2, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp))), vlam); b2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(b2, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u))), vlam);
                sp = pl[3].base + (spos & pl[3].idx_mask); vlam = zmm_broadcast_u8(lam[3]); a3 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a3, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp))), vlam); b3 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(b3, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u))), vlam);
                sp = pl[4].base + (spos & pl[4].idx_mask); vlam = zmm_broadcast_u8(lam[4]); a4 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a4, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp))), vlam); b4 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(b4, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u))), vlam);
                sp = pl[5].base + (spos & pl[5].idx_mask); vlam = zmm_broadcast_u8(lam[5]); a5 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a5, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp))), vlam); b5 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(b5, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u))), vlam);
                sp = pl[6].base + (spos & pl[6].idx_mask); vlam = zmm_broadcast_u8(lam[6]); a6 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a6, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp))), vlam); b6 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(b6, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u))), vlam);
                sp = pl[7].base + (spos & pl[7].idx_mask); vlam = zmm_broadcast_u8(lam[7]); a7 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a7, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp))), vlam); b7 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(b7, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u))), vlam);
                r8_inv_body_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
                r8_inv_body_512<false>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
                gp = gp_base + p;
                _mm512_store_si512(reinterpret_cast<__m512i*>(gp), a0); _mm512_store_si512(reinterpret_cast<__m512i*>(gp + 64u), b0); gp += cur;
                _mm512_store_si512(reinterpret_cast<__m512i*>(gp), a1); _mm512_store_si512(reinterpret_cast<__m512i*>(gp + 64u), b1); gp += cur;
                _mm512_store_si512(reinterpret_cast<__m512i*>(gp), a2); _mm512_store_si512(reinterpret_cast<__m512i*>(gp + 64u), b2); gp += cur;
                _mm512_store_si512(reinterpret_cast<__m512i*>(gp), a3); _mm512_store_si512(reinterpret_cast<__m512i*>(gp + 64u), b3); gp += cur;
                _mm512_store_si512(reinterpret_cast<__m512i*>(gp), a4); _mm512_store_si512(reinterpret_cast<__m512i*>(gp + 64u), b4); gp += cur;
                _mm512_store_si512(reinterpret_cast<__m512i*>(gp), a5); _mm512_store_si512(reinterpret_cast<__m512i*>(gp + 64u), b5); gp += cur;
                _mm512_store_si512(reinterpret_cast<__m512i*>(gp), a6); _mm512_store_si512(reinterpret_cast<__m512i*>(gp + 64u), b6); gp += cur;
                _mm512_store_si512(reinterpret_cast<__m512i*>(gp), a7); _mm512_store_si512(reinterpret_cast<__m512i*>(gp + 64u), b7);
            }
        }

        // Step 3 (top R8 IFFT shift=0) fused with Step 4a block-0 Pass A -> writes tmp_buf directly!
        {
            const size_t g_bytes = size_t{8u} * cur;
            for (size_t off_g = 0u; off_g < g_bytes; off_g += 128u) {
                uint8_t* hp = h_buf + off_g;
                __m512i a0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp)); __m512i b0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u)); hp += g_step;
                __m512i a1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp)); __m512i b1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u)); hp += g_step;
                __m512i a2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp)); __m512i b2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u)); hp += g_step;
                __m512i a3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp)); __m512i b3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u)); hp += g_step;
                __m512i a4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp)); __m512i b4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u)); hp += g_step;
                __m512i a5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp)); __m512i b5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u)); hp += g_step;
                __m512i a6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp)); __m512i b6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u)); hp += g_step;
                __m512i a7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp)); __m512i b7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u));
                {
                    const uint8_t* b0tw = pp->b0_top_tw7;
                    CHEETAH_ASM_KEEP("+r"(b0tw));
                    const __m512i vhi = zmm_broadcast_u8(b0tw[0]);
                    const __m512i vm0 = zmm_broadcast_u8(b0tw[1]);
                    const __m512i vm1 = zmm_broadcast_u8(b0tw[2]);
                    const __m512i vl0 = zmm_broadcast_u8(b0tw[3]);
                    const __m512i vl1 = zmm_broadcast_u8(b0tw[4]);
                    const __m512i vl2 = zmm_broadcast_u8(b0tw[5]);
                    const __m512i vl3 = zmm_broadcast_u8(b0tw[6]);
                    r8_inv_body_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
                    r8_inv_body_512<false>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
                }
                if (ns4 > 1u) {
                    hp = h_buf + off_g;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(hp), a0); _mm512_store_si512(reinterpret_cast<__m512i*>(hp + 64u), b0); hp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(hp), a1); _mm512_store_si512(reinterpret_cast<__m512i*>(hp + 64u), b1); hp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(hp), a2); _mm512_store_si512(reinterpret_cast<__m512i*>(hp + 64u), b2); hp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(hp), a3); _mm512_store_si512(reinterpret_cast<__m512i*>(hp + 64u), b3); hp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(hp), a4); _mm512_store_si512(reinterpret_cast<__m512i*>(hp + 64u), b4); hp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(hp), a5); _mm512_store_si512(reinterpret_cast<__m512i*>(hp + 64u), b5); hp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(hp), a6); _mm512_store_si512(reinterpret_cast<__m512i*>(hp + 64u), b6); hp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(hp), a7); _mm512_store_si512(reinterpret_cast<__m512i*>(hp + 64u), b7);
                }
                {
                    const uint8_t* s4tw = pp->s4[0].top_tw7;
                    CHEETAH_ASM_KEEP("+r"(s4tw), "+v"(a0), "+v"(a7), "+v"(b0), "+v"(b7));
                    const __m512i vhi = zmm_broadcast_u8(s4tw[0]);
                    const __m512i vm0 = zmm_broadcast_u8(s4tw[1]);
                    const __m512i vm1 = zmm_broadcast_u8(s4tw[2]);
                    r8_fwd_stage12_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1);
                    r8_fwd_stage12_512<false>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1);
                    CHEETAH_ASM_KEEP("+r"(s4tw), "+v"(a0), "+v"(b0));
                    const __m512i vl0 = zmm_broadcast_u8(s4tw[3]);
                    const __m512i vl1 = zmm_broadcast_u8(s4tw[4]);
                    const __m512i vl2 = zmm_broadcast_u8(s4tw[5]);
                    const __m512i vl3 = zmm_broadcast_u8(s4tw[6]);
                    r8_fwd_stage3_half_512(a0, a1, a2, a3, vl0, vl1);
                    r8_fwd_stage3_half_512(a4, a5, a6, a7, vl2, vl3);
                    r8_fwd_stage3_half_512(b0, b1, b2, b3, vl0, vl1);
                    r8_fwd_stage3_half_512(b4, b5, b6, b7, vl2, vl3);
                }
                uint8_t* tp = tmp_buf + off_g;
                _mm512_store_si512(reinterpret_cast<__m512i*>(tp), a0); _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 64u), b0); tp += g_step;
                _mm512_store_si512(reinterpret_cast<__m512i*>(tp), a1); _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 64u), b1); tp += g_step;
                _mm512_store_si512(reinterpret_cast<__m512i*>(tp), a2); _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 64u), b2); tp += g_step;
                _mm512_store_si512(reinterpret_cast<__m512i*>(tp), a3); _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 64u), b3); tp += g_step;
                _mm512_store_si512(reinterpret_cast<__m512i*>(tp), a4); _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 64u), b4); tp += g_step;
                _mm512_store_si512(reinterpret_cast<__m512i*>(tp), a5); _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 64u), b5); tp += g_step;
                _mm512_store_si512(reinterpret_cast<__m512i*>(tp), a6); _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 64u), b6); tp += g_step;
                _mm512_store_si512(reinterpret_cast<__m512i*>(tp), a7); _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 64u), b7);
            }
        }

        // Step 4a: emit all dirty blocks (b=0 Pass A already completed above!).
        for (uint32_t b = 0u; b < ns4; ++b) {
            const R1T64Step4Blk* s4 = &pp->s4[b];
            CHEETAH_ASM_KEEP("+r"(s4));
            if (b > 0u) {
                const uint8_t* ttw = s4->top_tw7;
                CHEETAH_ASM_KEEP("+r"(ttw));
                const __m512i vhi = zmm_broadcast_u8(ttw[0]);
                const __m512i vm0 = zmm_broadcast_u8(ttw[1]);
                const __m512i vm1 = zmm_broadcast_u8(ttw[2]);
                const __m512i vl0 = zmm_broadcast_u8(ttw[3]);
                const __m512i vl1 = zmm_broadcast_u8(ttw[4]);
                const __m512i vl2 = zmm_broadcast_u8(ttw[5]);
                const __m512i vl3 = zmm_broadcast_u8(ttw[6]);
                const size_t g_bytes = size_t{8u} * cur;
                for (size_t off_g = 0u; off_g < g_bytes; off_g += 128u) {
                    const uint8_t* hp = h_buf + off_g;
                    __m512i a0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp)); __m512i b0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u)); hp += g_step;
                    __m512i a1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp)); __m512i b1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u)); hp += g_step;
                    __m512i a2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp)); __m512i b2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u)); hp += g_step;
                    __m512i a3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp)); __m512i b3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u)); hp += g_step;
                    __m512i a4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp)); __m512i b4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u)); hp += g_step;
                    __m512i a5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp)); __m512i b5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u)); hp += g_step;
                    __m512i a6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp)); __m512i b6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u)); hp += g_step;
                    __m512i a7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp)); __m512i b7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 64u));
                    r8_fwd_stage12_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1);
                    r8_fwd_stage12_512<false>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1);
                    r8_fwd_stage3_half_512(a0, a1, a2, a3, vl0, vl1);
                    r8_fwd_stage3_half_512(a4, a5, a6, a7, vl2, vl3);
                    r8_fwd_stage3_half_512(b0, b1, b2, b3, vl0, vl1);
                    r8_fwd_stage3_half_512(b4, b5, b6, b7, vl2, vl3);
                    uint8_t* tp = tmp_buf + off_g;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(tp), a0); _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 64u), b0); tp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(tp), a1); _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 64u), b1); tp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(tp), a2); _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 64u), b2); tp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(tp), a3); _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 64u), b3); tp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(tp), a4); _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 64u), b4); tp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(tp), a5); _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 64u), b5); tp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(tp), a6); _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 64u), b6); tp += g_step;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(tp), a7); _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 64u), b7);
                }
            }
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint8_t dm = s4->gmask[g];
                if (dm == 0u) continue;
                const uint8_t* tw = s4->leaf_tw7 + static_cast<size_t>(g) * 7u;
                const uint8_t* sc = s4->scales + static_cast<size_t>(g) * 8u;
                uint8_t* const* dp_arr = s4->dsts + static_cast<size_t>(g) * 8u;
                const uint8_t* sp_base = tmp_buf + static_cast<size_t>(g) * g_step;
                CHEETAH_ASM_KEEP("+r"(tw), "+r"(sc), "+r"(dp_arr));
                for (size_t p = 0u; p < cur; p += 128u) {
                    const size_t spos = spos_base + p;
                    const uint8_t* sp = sp_base + p;
                    __m512i a0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += cur;
                    __m512i a1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += cur;
                    __m512i a2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += cur;
                    __m512i a3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += cur;
                    __m512i a4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += cur;
                    __m512i a5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += cur;
                    __m512i a6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += cur;
                    __m512i a7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 64u));
                    {
                        const __m512i vhi = zmm_broadcast_u8(tw[0]);
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(a4, vhi)); b0 = _mm512_xor_si512(b0, _mm512_gf2p8mul_epi8(b4, vhi));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(a5, vhi)); b1 = _mm512_xor_si512(b1, _mm512_gf2p8mul_epi8(b5, vhi));
                        a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(a6, vhi)); b2 = _mm512_xor_si512(b2, _mm512_gf2p8mul_epi8(b6, vhi));
                        a3 = _mm512_xor_si512(a3, _mm512_gf2p8mul_epi8(a7, vhi)); b3 = _mm512_xor_si512(b3, _mm512_gf2p8mul_epi8(b7, vhi));
                    }
                    auto store_p = [&](uint32_t k, __m512i va, __m512i vb) noexcept {
                        const __m512i vsc = zmm_broadcast_u8(sc[k]);
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp_arr[k] + spos), _mm512_gf2p8mul_epi8(va, vsc));
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp_arr[k] + spos + 64u), _mm512_gf2p8mul_epi8(vb, vsc));
                    };
                    if (dm & 0xF0u) {
                        a4 = _mm512_xor_si512(a4, a0); b4 = _mm512_xor_si512(b4, b0);
                        a5 = _mm512_xor_si512(a5, a1); b5 = _mm512_xor_si512(b5, b1);
                        a6 = _mm512_xor_si512(a6, a2); b6 = _mm512_xor_si512(b6, b2);
                        a7 = _mm512_xor_si512(a7, a3); b7 = _mm512_xor_si512(b7, b3);
                        const __m512i vm1 = zmm_broadcast_u8(tw[2]);
                        a4 = _mm512_xor_si512(a4, _mm512_gf2p8mul_epi8(a6, vm1)); b4 = _mm512_xor_si512(b4, _mm512_gf2p8mul_epi8(b6, vm1));
                        a5 = _mm512_xor_si512(a5, _mm512_gf2p8mul_epi8(a7, vm1)); b5 = _mm512_xor_si512(b5, _mm512_gf2p8mul_epi8(b7, vm1));
                        a6 = _mm512_xor_si512(a6, a4); b6 = _mm512_xor_si512(b6, b4);
                        a7 = _mm512_xor_si512(a7, a5); b7 = _mm512_xor_si512(b7, b5);
                        const __m512i vl2 = zmm_broadcast_u8(tw[5]);
                        const __m512i vl3 = zmm_broadcast_u8(tw[6]);
                        r8_fwd_stage3_half_512(a4, a5, a6, a7, vl2, vl3);
                        r8_fwd_stage3_half_512(b4, b5, b6, b7, vl2, vl3);
                        if (dm & 0x10u) store_p(4u, a4, b4);
                        if (dm & 0x20u) store_p(5u, a5, b5);
                        if (dm & 0x40u) store_p(6u, a6, b6);
                        if (dm & 0x80u) store_p(7u, a7, b7);
                    }
                    if (dm & 0x0Fu) {
                        const __m512i vm0 = zmm_broadcast_u8(tw[1]);
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(a2, vm0)); b0 = _mm512_xor_si512(b0, _mm512_gf2p8mul_epi8(b2, vm0));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(a3, vm0)); b1 = _mm512_xor_si512(b1, _mm512_gf2p8mul_epi8(b3, vm0));
                        a2 = _mm512_xor_si512(a2, a0); b2 = _mm512_xor_si512(b2, b0);
                        a3 = _mm512_xor_si512(a3, a1); b3 = _mm512_xor_si512(b3, b1);
                        const __m512i vl0 = zmm_broadcast_u8(tw[3]);
                        const __m512i vl1 = zmm_broadcast_u8(tw[4]);
                        r8_fwd_stage3_half_512(a0, a1, a2, a3, vl0, vl1);
                        r8_fwd_stage3_half_512(b0, b1, b2, b3, vl0, vl1);
                        if (dm & 0x01u) store_p(0u, a0, b0);
                        if (dm & 0x02u) store_p(1u, a1, b1);
                        if (dm & 0x04u) store_p(2u, a2, b2);
                        if (dm & 0x08u) store_p(3u, a3, b3);
                    }
                }
            }
        }
        s += cur;
    }

    // 64B tail (uses ws_buf as 4 KiB h64 + 4 KiB tmp64 -> fits inside min 8 KiB workspace!).
    if (s + 64u <= bytes) {
        uint8_t* h64 = ws_buf;
        uint8_t* tmp64 = ws_buf + size_t{4096u};
        const size_t spos = off + s;
        const R1T64Alg5Plan* pp = plan;
        CHEETAH_ASM_KEEP("+r"(h64), "+r"(tmp64), "+r"(pp));
        for (uint32_t b = 0u; b < ns1; ++b) {
            const R1T64Step1Blk* sb = &pp->s1[b];
            CHEETAH_ASM_KEEP("+r"(sb));
            const uint8_t any_mask = sb->g_any_mask;
            for (uint32_t g = 0u; g < 8u; ++g) {
                uint8_t* dst_g = tmp64 + static_cast<size_t>(g) * size_t{512u};
                if (((any_mask >> g) & 1u) == 0u) {
                    std::memset(dst_g, 0, size_t{512u});
                    continue;
                }
                const R1SrcLane* gl = sb->lanes + static_cast<size_t>(g) * 8u;
                const uint8_t* tw = sb->leaf_tw7 + static_cast<size_t>(g) * 7u;
                __m512i d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(gl[0].base + (spos & gl[0].idx_mask)));
                __m512i d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(gl[1].base + (spos & gl[1].idx_mask)));
                __m512i d2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(gl[2].base + (spos & gl[2].idx_mask)));
                __m512i d3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(gl[3].base + (spos & gl[3].idx_mask)));
                __m512i d4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(gl[4].base + (spos & gl[4].idx_mask)));
                __m512i d5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(gl[5].base + (spos & gl[5].idx_mask)));
                __m512i d6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(gl[6].base + (spos & gl[6].idx_mask)));
                __m512i d7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(gl[7].base + (spos & gl[7].idx_mask)));
                r8_inv_body_512<false>(d0, d1, d2, d3, d4, d5, d6, d7,
                                       zmm_broadcast_u8(tw[0]), zmm_broadcast_u8(tw[1]), zmm_broadcast_u8(tw[2]),
                                       zmm_broadcast_u8(tw[3]), zmm_broadcast_u8(tw[4]), zmm_broadcast_u8(tw[5]), zmm_broadcast_u8(tw[6]));
                _mm512_store_si512(reinterpret_cast<__m512i*>(dst_g + 0u * 64u), d0);
                _mm512_store_si512(reinterpret_cast<__m512i*>(dst_g + 1u * 64u), d1);
                _mm512_store_si512(reinterpret_cast<__m512i*>(dst_g + 2u * 64u), d2);
                _mm512_store_si512(reinterpret_cast<__m512i*>(dst_g + 3u * 64u), d3);
                _mm512_store_si512(reinterpret_cast<__m512i*>(dst_g + 4u * 64u), d4);
                _mm512_store_si512(reinterpret_cast<__m512i*>(dst_g + 5u * 64u), d5);
                _mm512_store_si512(reinterpret_cast<__m512i*>(dst_g + 6u * 64u), d6);
                _mm512_store_si512(reinterpret_cast<__m512i*>(dst_g + 7u * 64u), d7);
            }
            const bool is_last = (b + 1u == ns1);
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint8_t* sp = tmp64 + static_cast<size_t>(i) * 64u;
                __m512i d0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 0u * 512u));
                __m512i d1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 1u * 512u));
                __m512i d2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 2u * 512u));
                __m512i d3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 3u * 512u));
                __m512i d4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 4u * 512u));
                __m512i d5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 5u * 512u));
                __m512i d6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 6u * 512u));
                __m512i d7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 7u * 512u));
                const uint8_t* ttw = sb->top_tw7;
                r8_inv_body_512<false>(d0, d1, d2, d3, d4, d5, d6, d7,
                                       zmm_broadcast_u8(ttw[0]), zmm_broadcast_u8(ttw[1]), zmm_broadcast_u8(ttw[2]),
                                       zmm_broadcast_u8(ttw[3]), zmm_broadcast_u8(ttw[4]), zmm_broadcast_u8(ttw[5]), zmm_broadcast_u8(ttw[6]));
                uint8_t* dp = h64 + static_cast<size_t>(i) * 64u;
                if (b > 0u) {
                    d0 = _mm512_xor_si512(d0, _mm512_load_si512(reinterpret_cast<const __m512i*>(dp + 0u * 512u)));
                    d1 = _mm512_xor_si512(d1, _mm512_load_si512(reinterpret_cast<const __m512i*>(dp + 1u * 512u)));
                    d2 = _mm512_xor_si512(d2, _mm512_load_si512(reinterpret_cast<const __m512i*>(dp + 2u * 512u)));
                    d3 = _mm512_xor_si512(d3, _mm512_load_si512(reinterpret_cast<const __m512i*>(dp + 3u * 512u)));
                    d4 = _mm512_xor_si512(d4, _mm512_load_si512(reinterpret_cast<const __m512i*>(dp + 4u * 512u)));
                    d5 = _mm512_xor_si512(d5, _mm512_load_si512(reinterpret_cast<const __m512i*>(dp + 5u * 512u)));
                    d6 = _mm512_xor_si512(d6, _mm512_load_si512(reinterpret_cast<const __m512i*>(dp + 6u * 512u)));
                    d7 = _mm512_xor_si512(d7, _mm512_load_si512(reinterpret_cast<const __m512i*>(dp + 7u * 512u)));
                }
                if (is_last) {
                    const uint8_t* b0tw = pp->b0_top_tw7;
                    r8_fwd_stage12_512<false>(d0, d1, d2, d3, d4, d5, d6, d7,
                                              zmm_broadcast_u8(b0tw[0]), zmm_broadcast_u8(b0tw[1]), zmm_broadcast_u8(b0tw[2]));
                    r8_fwd_stage3_half_512(d0, d1, d2, d3, zmm_broadcast_u8(b0tw[3]), zmm_broadcast_u8(b0tw[4]));
                    r8_fwd_stage3_half_512(d4, d5, d6, d7, zmm_broadcast_u8(b0tw[5]), zmm_broadcast_u8(b0tw[6]));
                }
                _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 0u * 512u), d0);
                _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 1u * 512u), d1);
                _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 2u * 512u), d2);
                _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 3u * 512u), d3);
                _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 4u * 512u), d4);
                _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 5u * 512u), d5);
                _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 6u * 512u), d6);
                _mm512_store_si512(reinterpret_cast<__m512i*>(dp + 7u * 512u), d7);
            }
        }
        for (uint32_t g = 0u; g < 8u; ++g) {
            uint8_t* gp = h64 + static_cast<size_t>(g) * size_t{512u};
            const uint8_t* tw = pp->b0_leaf_tw7 + static_cast<size_t>(g) * 7u;
            const uint8_t* lam = pp->blk0_lam + static_cast<size_t>(g) * 8u;
            const R1SrcLane* pl = pp->par_lanes + static_cast<size_t>(g) * 8u;
            __m512i d0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp + 0u * 64u));
            __m512i d1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp + 1u * 64u));
            __m512i d2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp + 2u * 64u));
            __m512i d3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp + 3u * 64u));
            __m512i d4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp + 4u * 64u));
            __m512i d5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp + 5u * 64u));
            __m512i d6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp + 6u * 64u));
            __m512i d7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(gp + 7u * 64u));
            const __m512i vhi = zmm_broadcast_u8(tw[0]);
            const __m512i vm0 = zmm_broadcast_u8(tw[1]);
            const __m512i vm1 = zmm_broadcast_u8(tw[2]);
            const __m512i vl0 = zmm_broadcast_u8(tw[3]);
            const __m512i vl1 = zmm_broadcast_u8(tw[4]);
            const __m512i vl2 = zmm_broadcast_u8(tw[5]);
            const __m512i vl3 = zmm_broadcast_u8(tw[6]);
            r8_fwd_stage12_512<false>(d0, d1, d2, d3, d4, d5, d6, d7, vhi, vm0, vm1);
            r8_fwd_stage3_half_512(d0, d1, d2, d3, vl0, vl1);
            r8_fwd_stage3_half_512(d4, d5, d6, d7, vl2, vl3);
            d0 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(d0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl[0].base + (spos & pl[0].idx_mask)))), zmm_broadcast_u8(lam[0]));
            d1 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(d1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl[1].base + (spos & pl[1].idx_mask)))), zmm_broadcast_u8(lam[1]));
            d2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(d2, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl[2].base + (spos & pl[2].idx_mask)))), zmm_broadcast_u8(lam[2]));
            d3 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(d3, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl[3].base + (spos & pl[3].idx_mask)))), zmm_broadcast_u8(lam[3]));
            d4 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(d4, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl[4].base + (spos & pl[4].idx_mask)))), zmm_broadcast_u8(lam[4]));
            d5 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(d5, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl[5].base + (spos & pl[5].idx_mask)))), zmm_broadcast_u8(lam[5]));
            d6 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(d6, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl[6].base + (spos & pl[6].idx_mask)))), zmm_broadcast_u8(lam[6]));
            d7 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(d7, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(pl[7].base + (spos & pl[7].idx_mask)))), zmm_broadcast_u8(lam[7]));
            r8_inv_body_512<false>(d0, d1, d2, d3, d4, d5, d6, d7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
            _mm512_store_si512(reinterpret_cast<__m512i*>(gp + 0u * 64u), d0);
            _mm512_store_si512(reinterpret_cast<__m512i*>(gp + 1u * 64u), d1);
            _mm512_store_si512(reinterpret_cast<__m512i*>(gp + 2u * 64u), d2);
            _mm512_store_si512(reinterpret_cast<__m512i*>(gp + 3u * 64u), d3);
            _mm512_store_si512(reinterpret_cast<__m512i*>(gp + 4u * 64u), d4);
            _mm512_store_si512(reinterpret_cast<__m512i*>(gp + 5u * 64u), d5);
            _mm512_store_si512(reinterpret_cast<__m512i*>(gp + 6u * 64u), d6);
            _mm512_store_si512(reinterpret_cast<__m512i*>(gp + 7u * 64u), d7);
        }
        for (uint32_t i = 0u; i < 8u; ++i) {
            CHEETAH_ASM_KEEP("+r"(i));
            uint8_t* hp = h64 + static_cast<size_t>(i) * 64u;
            __m512i d0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 0u * 512u));
            __m512i d1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 1u * 512u));
            __m512i d2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 2u * 512u));
            __m512i d3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 3u * 512u));
            __m512i d4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 4u * 512u));
            __m512i d5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 5u * 512u));
            __m512i d6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 6u * 512u));
            __m512i d7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 7u * 512u));
            const uint8_t* b0tw = pp->b0_top_tw7;
            CHEETAH_ASM_KEEP("+r"(b0tw));
            r8_inv_body_512<false>(d0, d1, d2, d3, d4, d5, d6, d7,
                                   zmm_broadcast_u8(b0tw[0]), zmm_broadcast_u8(b0tw[1]), zmm_broadcast_u8(b0tw[2]),
                                   zmm_broadcast_u8(b0tw[3]), zmm_broadcast_u8(b0tw[4]), zmm_broadcast_u8(b0tw[5]), zmm_broadcast_u8(b0tw[6]));
            if (ns4 > 1u) {
                _mm512_store_si512(reinterpret_cast<__m512i*>(hp + 0u * 512u), d0);
                _mm512_store_si512(reinterpret_cast<__m512i*>(hp + 1u * 512u), d1);
                _mm512_store_si512(reinterpret_cast<__m512i*>(hp + 2u * 512u), d2);
                _mm512_store_si512(reinterpret_cast<__m512i*>(hp + 3u * 512u), d3);
                _mm512_store_si512(reinterpret_cast<__m512i*>(hp + 4u * 512u), d4);
                _mm512_store_si512(reinterpret_cast<__m512i*>(hp + 5u * 512u), d5);
                _mm512_store_si512(reinterpret_cast<__m512i*>(hp + 6u * 512u), d6);
                _mm512_store_si512(reinterpret_cast<__m512i*>(hp + 7u * 512u), d7);
            }
            const uint8_t* s4tw = pp->s4[0].top_tw7;
            CHEETAH_ASM_KEEP("+r"(s4tw), "+v"(d0), "+v"(d7));
            r8_fwd_stage12_512<false>(d0, d1, d2, d3, d4, d5, d6, d7,
                                      zmm_broadcast_u8(s4tw[0]), zmm_broadcast_u8(s4tw[1]), zmm_broadcast_u8(s4tw[2]));
            r8_fwd_stage3_half_512(d0, d1, d2, d3, zmm_broadcast_u8(s4tw[3]), zmm_broadcast_u8(s4tw[4]));
            r8_fwd_stage3_half_512(d4, d5, d6, d7, zmm_broadcast_u8(s4tw[5]), zmm_broadcast_u8(s4tw[6]));
            uint8_t* tp = tmp64 + static_cast<size_t>(i) * 64u;
            _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 0u * 512u), d0);
            _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 1u * 512u), d1);
            _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 2u * 512u), d2);
            _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 3u * 512u), d3);
            _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 4u * 512u), d4);
            _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 5u * 512u), d5);
            _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 6u * 512u), d6);
            _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 7u * 512u), d7);
        }
        for (uint32_t b = 0u; b < ns4; ++b) {
            const R1T64Step4Blk* s4 = &pp->s4[b];
            if (b > 0u) {
                const uint8_t* ttw = s4->top_tw7;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    CHEETAH_ASM_KEEP("+r"(i));
                    const uint8_t* hp = h64 + static_cast<size_t>(i) * 64u;
                    __m512i d0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 0u * 512u));
                    __m512i d1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 1u * 512u));
                    __m512i d2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 2u * 512u));
                    __m512i d3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 3u * 512u));
                    __m512i d4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 4u * 512u));
                    __m512i d5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 5u * 512u));
                    __m512i d6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 6u * 512u));
                    __m512i d7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(hp + 7u * 512u));
                    r8_fwd_stage12_512<false>(d0, d1, d2, d3, d4, d5, d6, d7,
                                              zmm_broadcast_u8(ttw[0]), zmm_broadcast_u8(ttw[1]), zmm_broadcast_u8(ttw[2]));
                    r8_fwd_stage3_half_512(d0, d1, d2, d3, zmm_broadcast_u8(ttw[3]), zmm_broadcast_u8(ttw[4]));
                    r8_fwd_stage3_half_512(d4, d5, d6, d7, zmm_broadcast_u8(ttw[5]), zmm_broadcast_u8(ttw[6]));
                    uint8_t* tp = tmp64 + static_cast<size_t>(i) * 64u;
                    _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 0u * 512u), d0);
                    _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 1u * 512u), d1);
                    _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 2u * 512u), d2);
                    _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 3u * 512u), d3);
                    _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 4u * 512u), d4);
                    _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 5u * 512u), d5);
                    _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 6u * 512u), d6);
                    _mm512_store_si512(reinterpret_cast<__m512i*>(tp + 7u * 512u), d7);
                }
            }
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint8_t dm = s4->gmask[g];
                if (dm == 0u) continue;
                const uint8_t* tw = s4->leaf_tw7 + static_cast<size_t>(g) * 7u;
                const uint8_t* sc = s4->scales + static_cast<size_t>(g) * 8u;
                uint8_t* const* dp_arr = s4->dsts + static_cast<size_t>(g) * 8u;
                const uint8_t* sp = tmp64 + static_cast<size_t>(g) * size_t{512u};
                __m512i d0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 0u * 64u));
                __m512i d1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 1u * 64u));
                __m512i d2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 2u * 64u));
                __m512i d3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 3u * 64u));
                __m512i d4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 4u * 64u));
                __m512i d5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 5u * 64u));
                __m512i d6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 6u * 64u));
                __m512i d7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sp + 7u * 64u));
                r8_fwd_stage12_512<false>(d0, d1, d2, d3, d4, d5, d6, d7,
                                          zmm_broadcast_u8(tw[0]), zmm_broadcast_u8(tw[1]), zmm_broadcast_u8(tw[2]));
                if (dm & 0x0Fu) {
                    r8_fwd_stage3_half_512(d0, d1, d2, d3, zmm_broadcast_u8(tw[3]), zmm_broadcast_u8(tw[4]));
                    if (dm & 0x01u) _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp_arr[0] + spos), _mm512_gf2p8mul_epi8(d0, zmm_broadcast_u8(sc[0])));
                    if (dm & 0x02u) _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp_arr[1] + spos), _mm512_gf2p8mul_epi8(d1, zmm_broadcast_u8(sc[1])));
                    if (dm & 0x04u) _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp_arr[2] + spos), _mm512_gf2p8mul_epi8(d2, zmm_broadcast_u8(sc[2])));
                    if (dm & 0x08u) _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp_arr[3] + spos), _mm512_gf2p8mul_epi8(d3, zmm_broadcast_u8(sc[3])));
                }
                if (dm & 0xF0u) {
                    r8_fwd_stage3_half_512(d4, d5, d6, d7, zmm_broadcast_u8(tw[5]), zmm_broadcast_u8(tw[6]));
                    if (dm & 0x10u) _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp_arr[4] + spos), _mm512_gf2p8mul_epi8(d4, zmm_broadcast_u8(sc[4])));
                    if (dm & 0x20u) _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp_arr[5] + spos), _mm512_gf2p8mul_epi8(d5, zmm_broadcast_u8(sc[5])));
                    if (dm & 0x40u) _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp_arr[6] + spos), _mm512_gf2p8mul_epi8(d6, zmm_broadcast_u8(sc[6])));
                    if (dm & 0x80u) _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp_arr[7] + spos), _mm512_gf2p8mul_epi8(d7, zmm_broadcast_u8(sc[7])));
                }
            }
        }
    }
}

// ============================================================================
// Public Group F: Formal Derivatives (all 3 variants)
// ============================================================================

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
        for (; off + 128u <= vec_end; off += 128u) {
            const uint8_t* s0 = srcs[0] + off;
            __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0));
            __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + 64u));
            uint32_t k = 1u;
            for (; k + 2u <= cnt; k += 2u) {
                const uint8_t* sa = srcs[k] + off;
                const uint8_t* sb = srcs[k + 1u] + off;
                a0 = zmm_xor3(a0,
                              _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sa)),
                              _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sb)));
                a1 = zmm_xor3(a1,
                              _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sa + 64u)),
                              _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sb + 64u)));
            }
            if (k < cnt) {
                const uint8_t* sk = srcs[k] + off;
                a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sk)));
                a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sk + 64u)));
            }
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + off), a0);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + off + 64u), a1);
        }
        if (off + 64u <= vec_end) {
            __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[0] + off));
            uint32_t k = 1u;
            for (; k + 2u <= cnt; k += 2u) {
                a0 = zmm_xor3(a0,
                              _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[k] + off)),
                              _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[k + 1u] + off)));
            }
            if (k < cnt) {
                a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[k] + off)));
            }
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + off), a0);
            off += 64u;
        }
        if (off + 32u <= vec_end) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + off));
            uint32_t k = 1u;
            for (; k + 2u <= cnt; k += 2u) {
                a0 = ymm_xor3(a0,
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[k] + off)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[k + 1u] + off)));
            }
            if (k < cnt) {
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
    for (; off + 128u <= vec_bytes; off += 128u) {
        const uint8_t* s0 = srcs[0] + off;
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0));
        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + 64u));
        uint32_t k = 1u;
        for (; k + 2u <= cnt; k += 2u) {
            const uint8_t* sa = srcs[k] + off;
            const uint8_t* sb = srcs[k + 1u] + off;
            a0 = zmm_xor3(a0,
                          _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sa)),
                          _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sb)));
            a1 = zmm_xor3(a1,
                          _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sa + 64u)),
                          _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sb + 64u)));
        }
        if (k < cnt) {
            const uint8_t* sk = srcs[k] + off;
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sk)));
            a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sk + 64u)));
        }
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + off), a0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + off + 64u), a1);
    }
    if (off + 64u <= vec_bytes) {
        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[0] + off));
        uint32_t k = 1u;
        for (; k + 2u <= cnt; k += 2u) {
            a0 = zmm_xor3(a0,
                          _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[k] + off)),
                          _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[k + 1u] + off)));
        }
        if (k < cnt) {
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[k] + off)));
        }
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + off), a0);
        off += 64u;
    }
    if (off + 32u <= vec_bytes) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + off));
        uint32_t k = 1u;
        for (; k + 2u <= cnt; k += 2u) {
            a0 = ymm_xor3(a0,
                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[k] + off)),
                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[k + 1u] + off)));
        }
        if (k < cnt) {
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[k] + off)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
    }
}

CHEETAH_NOINLINE void formal_deriv_general_row_gfni(uint8_t* slab, uint32_t r, uint32_t n, size_t stride, size_t col_begin, size_t col_end, const uint8_t* deriv_scale) noexcept {
    uint8_t* dst = slab + static_cast<size_t>(r) * stride + col_begin;
    const size_t len = col_end - col_begin;
    if (len == 0u) return;
    const uint32_t log_n = log2_pow2_local(n);
    const uint8_t* srcs[32];
    uint8_t scales[32];
    uint32_t cnt = 0u;
    for (uint32_t j = 0; j < log_n; ++j) {
        const uint32_t bit = uint32_t{1} << j;
        if ((r & bit) == 0u && deriv_scale[j] != 0u) {
            srcs[cnt] = slab + static_cast<size_t>(r | bit) * stride + col_begin;
            scales[cnt] = deriv_scale[j];
            ++cnt;
        }
    }
    if (cnt == 0u) {
        std::memset(dst, 0, len);
        return;
    }

    const size_t vec_bytes = len & ~size_t(31u);
    size_t pos = 0;
    for (; pos + 128 <= vec_bytes; pos += 128) {
        __m512i a0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512();
        uint32_t k = 0;
        for (; k + 2u <= cnt; k += 2u) {
            const __m512i vca = zmm_broadcast_u8(scales[k]);
            const __m512i vcb = zmm_broadcast_u8(scales[k + 1u]);
            const __m512i sa0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[k] + pos));
            const __m512i sb0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[k + 1u] + pos));
            const __m512i sa1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[k] + pos + 64));
            const __m512i sb1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[k + 1u] + pos + 64));
            a0 = zmm_xor3(a0, _mm512_gf2p8mul_epi8(sa0, vca), _mm512_gf2p8mul_epi8(sb0, vcb));
            a1 = zmm_xor3(a1, _mm512_gf2p8mul_epi8(sa1, vca), _mm512_gf2p8mul_epi8(sb1, vcb));
        }
        if (k < cnt) {
            const __m512i vc = zmm_broadcast_u8(scales[k]);
            const __m512i s0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[k] + pos));
            const __m512i s1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[k] + pos + 64));
            a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(s0, vc));
            a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(s1, vc));
        }
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), a0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos + 64), a1);
    }
    if (pos + 64 <= vec_bytes) {
        __m512i a0 = _mm512_setzero_si512();
        uint32_t k = 0;
        for (; k + 2u <= cnt; k += 2u) {
            const __m512i vca = zmm_broadcast_u8(scales[k]);
            const __m512i vcb = zmm_broadcast_u8(scales[k + 1u]);
            const __m512i sa0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[k] + pos));
            const __m512i sb0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[k + 1u] + pos));
            a0 = zmm_xor3(a0, _mm512_gf2p8mul_epi8(sa0, vca), _mm512_gf2p8mul_epi8(sb0, vcb));
        }
        if (k < cnt) {
            const __m512i vc = zmm_broadcast_u8(scales[k]);
            const __m512i s0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[k] + pos));
            a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(s0, vc));
        }
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), a0);
        pos += 64;
    }
    if (pos + 32 <= vec_bytes) {
        __m256i a0 = _mm256_setzero_si256();
        uint32_t k = 0;
        for (; k + 2u <= cnt; k += 2u) {
            const __m256i vca = ymm_broadcast_u8(scales[k]);
            const __m256i vcb = ymm_broadcast_u8(scales[k + 1u]);
            const __m256i sa0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[k] + pos));
            const __m256i sb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[k + 1u] + pos));
            a0 = ymm_xor3(a0, _mm256_gf2p8mul_epi8(sa0, vca), _mm256_gf2p8mul_epi8(sb0, vcb));
        }
        if (k < cnt) {
            const __m256i vc = ymm_broadcast_u8(scales[k]);
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[k] + pos));
            a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(s0, vc));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), a0);
    }
    if (vec_bytes < len) {
        std::memset(dst + vec_bytes, 0, len - vec_bytes);
    }
}

// Fused single-pass L1d-tiled T=64 scaled Block-0 IFFT for Shard-EC Path B Verify-Only:
//   `dst_slab = IFFT_0(syn[0..R-1] * lam_par[0..R-1], 0)` (`bytes % 64 == 0`, 0 ZMM spills GCC+Clang!).
CHEETAH_NOINLINE void gf256_t64_scaled_inv_gfni(uint8_t* __restrict dst_slab,
                                                const uint8_t* __restrict syn_buf,
                                                size_t syn_stride,
                                                uint32_t R,
                                                const uint8_t* __restrict lam_par,
                                                const uint8_t* __restrict leaf_tw7,
                                                const uint8_t* __restrict top_tw7,
                                                size_t dst_stride,
                                                size_t bytes) noexcept {
    if (bytes == 0u) return;
    alignas(64) static constexpr uint8_t kZeroTile[256]{};
    constexpr size_t kTile = 256u;
    constexpr size_t kGStep = size_t{8u} * kTile + size_t{64u};  // 2112 B (+64B anti-4K-alias)
    alignas(64) uint8_t tmp_buf[size_t{8u} * kGStep];            // 16,896 B <= 24 KiB stack!

    for (size_t s = 0u; s < bytes; ) {
        const size_t rem = bytes - s;
        const size_t cur = (rem >= kTile) ? kTile : rem;
        const size_t g_step = size_t{8u} * cur + size_t{64u};
        uint8_t* tb = tmp_buf;
        CHEETAH_ASM_KEEP("+r"(tb));

        // Pass A: 8 leaf R8 IFFTs with branchless fused `syn[r] * lam_par[r]` in registers!
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t rbase = g * 8u;
            uint8_t* dst_g = tb + static_cast<size_t>(g) * g_step;
            if (rbase >= R) {
                std::memset(dst_g, 0, size_t{8u} * cur);
                continue;
            }
            const uint8_t* rp[8];
            uint8_t lc[8];
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t r = rbase + k;
                if (r < R && lam_par[r] != 0u) {
                    rp[k] = syn_buf + static_cast<size_t>(r) * syn_stride + s;
                    lc[k] = lam_par[r];
                } else {
                    rp[k] = kZeroTile;
                    lc[k] = 0u;
                }
            }
            const uint8_t* tw = leaf_tw7 + static_cast<size_t>(g) * 7u;
            const uint8_t* lcp = lc;
            const uint8_t* const* rpp = rp;
            CHEETAH_ASM_KEEP("+r"(tw), "+r"(lcp), "+r"(rpp));
            const __m512i vhi = zmm_broadcast_u8(tw[0]);
            const __m512i vm0 = zmm_broadcast_u8(tw[1]);
            const __m512i vm1 = zmm_broadcast_u8(tw[2]);
            const __m512i vl0 = zmm_broadcast_u8(tw[3]);
            const __m512i vl1 = zmm_broadcast_u8(tw[4]);
            const __m512i vl2 = zmm_broadcast_u8(tw[5]);
            const __m512i vl3 = zmm_broadcast_u8(tw[6]);
            size_t p = 0u;
            for (; p + 128u <= cur; p += 128u) {
                const __m512i c0 = zmm_broadcast_u8(lcp[0]);
                __m512i a0 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[0] + p)), c0);
                __m512i b0 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[0] + p + 64u)), c0);
                const __m512i c1 = zmm_broadcast_u8(lcp[1]);
                __m512i a1 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[1] + p)), c1);
                __m512i b1 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[1] + p + 64u)), c1);
                const __m512i c2 = zmm_broadcast_u8(lcp[2]);
                __m512i a2 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[2] + p)), c2);
                __m512i b2 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[2] + p + 64u)), c2);
                const __m512i c3 = zmm_broadcast_u8(lcp[3]);
                __m512i a3 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[3] + p)), c3);
                __m512i b3 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[3] + p + 64u)), c3);
                const __m512i c4 = zmm_broadcast_u8(lcp[4]);
                __m512i a4 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[4] + p)), c4);
                __m512i b4 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[4] + p + 64u)), c4);
                const __m512i c5 = zmm_broadcast_u8(lcp[5]);
                __m512i a5 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[5] + p)), c5);
                __m512i b5 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[5] + p + 64u)), c5);
                const __m512i c6 = zmm_broadcast_u8(lcp[6]);
                __m512i a6 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[6] + p)), c6);
                __m512i b6 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[6] + p + 64u)), c6);
                const __m512i c7 = zmm_broadcast_u8(lcp[7]);
                __m512i a7 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[7] + p)), c7);
                __m512i b7 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[7] + p + 64u)), c7);
                r8_inv_body_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
                r8_inv_body_512<false>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
                uint8_t* dp = dst_g + p;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a0); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b0); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a1); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b1); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a2); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b2); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a3); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b3); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a4); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b4); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a5); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b5); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a6); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b6); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a7); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b7);
            }
            if (p + 64u <= cur) {
                __m512i a0 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[0] + p)), zmm_broadcast_u8(lcp[0]));
                __m512i a1 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[1] + p)), zmm_broadcast_u8(lcp[1]));
                __m512i a2 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[2] + p)), zmm_broadcast_u8(lcp[2]));
                __m512i a3 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[3] + p)), zmm_broadcast_u8(lcp[3]));
                __m512i a4 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[4] + p)), zmm_broadcast_u8(lcp[4]));
                __m512i a5 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[5] + p)), zmm_broadcast_u8(lcp[5]));
                __m512i a6 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[6] + p)), zmm_broadcast_u8(lcp[6]));
                __m512i a7 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(rpp[7] + p)), zmm_broadcast_u8(lcp[7]));
                r8_inv_body_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
                uint8_t* dp = dst_g + p;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a0); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a1); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a2); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a3); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a4); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a5); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a6); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a7);
            }
        }

        // Pass B: top R8 IFFT from L1d `tmp_buf` directly to `dst_slab`!
        {
            const uint8_t* ttw = top_tw7;
            CHEETAH_ASM_KEEP("+r"(ttw));
            const __m512i vhi = zmm_broadcast_u8(ttw[0]);
            const __m512i vm0 = zmm_broadcast_u8(ttw[1]);
            const __m512i vm1 = zmm_broadcast_u8(ttw[2]);
            const __m512i vl0 = zmm_broadcast_u8(ttw[3]);
            const __m512i vl1 = zmm_broadcast_u8(ttw[4]);
            const __m512i vl2 = zmm_broadcast_u8(ttw[5]);
            const __m512i vl3 = zmm_broadcast_u8(ttw[6]);
            const size_t dst_gstep = size_t{8u} * dst_stride;
            for (uint32_t r_in = 0u; r_in < 8u; ++r_in) {
                const size_t r_off_tmp = static_cast<size_t>(r_in) * cur;
                const size_t r_off_dst = static_cast<size_t>(r_in) * dst_stride + s;
                size_t p = 0u;
                for (; p + 128u <= cur; p += 128u) {
                    const uint8_t* sp = tb + r_off_tmp + p;
                    __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += g_step;
                    __m512i a7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u));
                    r8_inv_body_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
                    r8_inv_body_512<false>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
                    uint8_t* dp = dst_slab + r_off_dst + p;
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a0); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b0); dp += dst_gstep;
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a1); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b1); dp += dst_gstep;
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a2); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b2); dp += dst_gstep;
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a3); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b3); dp += dst_gstep;
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a4); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b4); dp += dst_gstep;
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a5); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b5); dp += dst_gstep;
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a6); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b6); dp += dst_gstep;
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a7); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b7);
                }
                if (p + 64u <= cur) {
                    const uint8_t* sp = tb + r_off_tmp + p;
                    __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += g_step;
                    __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += g_step;
                    __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += g_step;
                    __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += g_step;
                    __m512i a4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += g_step;
                    __m512i a5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += g_step;
                    __m512i a6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += g_step;
                    __m512i a7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp));
                    r8_inv_body_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1, vl0, vl1, vl2, vl3);
                    uint8_t* dp = dst_slab + r_off_dst + p;
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a0); dp += dst_gstep;
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a1); dp += dst_gstep;
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a2); dp += dst_gstep;
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a3); dp += dst_gstep;
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a4); dp += dst_gstep;
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a5); dp += dst_gstep;
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a6); dp += dst_gstep;
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a7);
                }
            }
        }
        s += cur;
    }
}

// Fused single-pass L1d-tiled T=64 forward FFT + direct scaled emit into dirty shard slices:
//   - Reads ONLY `src_rows <= 64` rows from `src_slab` (0 `memcpy`, 0 `memset`, skips stage-5 when `<= 32`!).
//   - Runs leaf R8 in-place inside 2 KiB L1d `tmp_buf` and streams ONLY dirty rows directly into
//     `dst_ptrs[r]` (eliminating 100% of full-slab `slab2` writes & re-reads!). 0 ZMM spills GCC+Clang!
CHEETAH_NOINLINE void gf256_t64_fwd_emit_gfni(const uint8_t* __restrict src_slab,
                                              uint32_t src_rows,
                                              const uint8_t* __restrict top_tw7,
                                              const uint8_t* __restrict leaf_tw7,
                                              size_t stride,
                                              size_t bytes,
                                              uint8_t* const* __restrict dst_ptrs,
                                              const uint8_t* __restrict dst_scales,
                                              uint64_t xor_mask) noexcept {
    if (bytes == 0u) return;
    alignas(64) static constexpr uint8_t kZeroTile[256]{};
    constexpr size_t kTile = 256u;
    constexpr size_t kGStep = size_t{8u} * kTile + size_t{64u};  // 2112 B
    alignas(64) uint8_t tmp_buf[size_t{8u} * kGStep];            // 16,896 B <= 24 KiB stack!

    uint64_t dirty_mask = 0u;
    for (uint32_t r = 0u; r < 64u; ++r) {
        if (dst_ptrs[r] != nullptr) dirty_mask |= (uint64_t{1u} << r);
    }
    if (dirty_mask == 0u) return;

    const bool half_zero = (src_rows <= 32u);
    const size_t src_gstep = size_t{8u} * stride;

    for (size_t s = 0u; s < bytes; ) {
        const size_t rem = bytes - s;
        const size_t cur = (rem >= kTile) ? kTile : rem;
        const size_t g_step = size_t{8u} * cur + size_t{64u};
        uint8_t* tb = tmp_buf;
        CHEETAH_ASM_KEEP("+r"(tb));

        // Pass A: branchless top R8 forward FFT directly from `src_slab` into L1d `tmp_buf`!
        {
            const uint8_t* ttw = top_tw7;
            CHEETAH_ASM_KEEP("+r"(ttw));
            const __m512i vhi = zmm_broadcast_u8(ttw[0]);
            const __m512i vm0 = zmm_broadcast_u8(ttw[1]);
            const __m512i vm1 = zmm_broadcast_u8(ttw[2]);
            if (half_zero) {
                const __m512i zero = _mm512_setzero_si512();
                for (uint32_t r_in = 0u; r_in < 8u; ++r_in) {
                    const uint8_t* sp[4];
                    for (uint32_t g = 0u; g < 4u; ++g) {
                        const uint32_t r = g * 8u + r_in;
                        sp[g] = (r < src_rows) ? (src_slab + static_cast<size_t>(g) * src_gstep +
                                                  static_cast<size_t>(r_in) * stride + s)
                                               : kZeroTile;
                    }
                    const uint8_t* const* spp = sp;
                    CHEETAH_ASM_KEEP("+r"(spp));
                    const size_t r_off_tmp = static_cast<size_t>(r_in) * cur;
                    size_t p = 0u;
                    for (; p + 128u <= cur; p += 128u) {
                        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[0] + p));
                        __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[0] + p + 64u));
                        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[1] + p));
                        __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[1] + p + 64u));
                        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[2] + p));
                        __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[2] + p + 64u));
                        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[3] + p));
                        __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[3] + p + 64u));
                        __m512i a4 = zero, a5 = zero, a6 = zero, a7 = zero;
                        __m512i b4 = zero, b5 = zero, b6 = zero, b7 = zero;
                        r8_fwd_stage12_512<true>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1);
                        r8_fwd_stage12_512<true>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1);
                        const __m512i vl0 = zmm_broadcast_u8(ttw[3]);
                        const __m512i vl1 = zmm_broadcast_u8(ttw[4]);
                        r8_fwd_stage3_half_512(a0, a1, a2, a3, vl0, vl1);
                        r8_fwd_stage3_half_512(b0, b1, b2, b3, vl0, vl1);
                        const __m512i vl2 = zmm_broadcast_u8(ttw[5]);
                        const __m512i vl3 = zmm_broadcast_u8(ttw[6]);
                        r8_fwd_stage3_half_512(a4, a5, a6, a7, vl2, vl3);
                        r8_fwd_stage3_half_512(b4, b5, b6, b7, vl2, vl3);
                        uint8_t* dp = tb + r_off_tmp + p;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a0); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b0); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a1); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b1); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a2); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b2); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a3); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b3); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a4); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b4); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a5); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b5); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a6); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b6); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a7); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b7);
                    }
                    if (p + 64u <= cur) {
                        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[0] + p));
                        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[1] + p));
                        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[2] + p));
                        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[3] + p));
                        __m512i a4 = zero, a5 = zero, a6 = zero, a7 = zero;
                        r8_fwd_stage12_512<true>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1);
                        r8_fwd_stage3_half_512(a0, a1, a2, a3, zmm_broadcast_u8(ttw[3]), zmm_broadcast_u8(ttw[4]));
                        r8_fwd_stage3_half_512(a4, a5, a6, a7, zmm_broadcast_u8(ttw[5]), zmm_broadcast_u8(ttw[6]));
                        uint8_t* dp = tb + r_off_tmp + p;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a0); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a1); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a2); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a3); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a4); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a5); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a6); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a7);
                    }
                }
            } else {
                for (uint32_t r_in = 0u; r_in < 8u; ++r_in) {
                    const uint8_t* sp[8];
                    for (uint32_t g = 0u; g < 8u; ++g) {
                        const uint32_t r = g * 8u + r_in;
                        sp[g] = (r < src_rows) ? (src_slab + static_cast<size_t>(g) * src_gstep +
                                                  static_cast<size_t>(r_in) * stride + s)
                                               : kZeroTile;
                    }
                    const uint8_t* const* spp = sp;
                    CHEETAH_ASM_KEEP("+r"(spp));
                    const size_t r_off_tmp = static_cast<size_t>(r_in) * cur;
                    size_t p = 0u;
                    for (; p + 128u <= cur; p += 128u) {
                        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[0] + p)); __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[0] + p + 64u));
                        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[1] + p)); __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[1] + p + 64u));
                        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[2] + p)); __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[2] + p + 64u));
                        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[3] + p)); __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[3] + p + 64u));
                        __m512i a4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[4] + p)); __m512i b4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[4] + p + 64u));
                        __m512i a5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[5] + p)); __m512i b5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[5] + p + 64u));
                        __m512i a6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[6] + p)); __m512i b6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[6] + p + 64u));
                        __m512i a7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[7] + p)); __m512i b7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[7] + p + 64u));
                        r8_fwd_stage12_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1);
                        r8_fwd_stage12_512<false>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1);
                        const __m512i vl0 = zmm_broadcast_u8(ttw[3]);
                        const __m512i vl1 = zmm_broadcast_u8(ttw[4]);
                        r8_fwd_stage3_half_512(a0, a1, a2, a3, vl0, vl1);
                        r8_fwd_stage3_half_512(b0, b1, b2, b3, vl0, vl1);
                        const __m512i vl2 = zmm_broadcast_u8(ttw[5]);
                        const __m512i vl3 = zmm_broadcast_u8(ttw[6]);
                        r8_fwd_stage3_half_512(a4, a5, a6, a7, vl2, vl3);
                        r8_fwd_stage3_half_512(b4, b5, b6, b7, vl2, vl3);
                        uint8_t* dp = tb + r_off_tmp + p;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a0); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b0); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a1); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b1); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a2); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b2); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a3); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b3); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a4); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b4); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a5); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b5); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a6); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b6); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a7); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b7);
                    }
                    if (p + 64u <= cur) {
                        __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[0] + p));
                        __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[1] + p));
                        __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[2] + p));
                        __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[3] + p));
                        __m512i a4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[4] + p));
                        __m512i a5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[5] + p));
                        __m512i a6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[6] + p));
                        __m512i a7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(spp[7] + p));
                        r8_fwd_stage12_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1);
                        r8_fwd_stage3_half_512(a0, a1, a2, a3, zmm_broadcast_u8(ttw[3]), zmm_broadcast_u8(ttw[4]));
                        r8_fwd_stage3_half_512(a4, a5, a6, a7, zmm_broadcast_u8(ttw[5]), zmm_broadcast_u8(ttw[6]));
                        uint8_t* dp = tb + r_off_tmp + p;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a0); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a1); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a2); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a3); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a4); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a5); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a6); dp += g_step;
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a7);
                    }
                }
            }
        }

        // Pass B: in-place leaf R8 on L1d `tmp_buf` (skip clean groups!) + direct scaled emit of dirty rows!
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t gmask = static_cast<uint32_t>((dirty_mask >> (g * 8u)) & 0xFFu);
            if (gmask == 0u) continue;
            uint8_t* grp_buf = tb + static_cast<size_t>(g) * g_step;
            const uint8_t* tw = leaf_tw7 + static_cast<size_t>(g) * 7u;
            CHEETAH_ASM_KEEP("+r"(tw), "+r"(grp_buf));
            const __m512i vhi = zmm_broadcast_u8(tw[0]);
            const __m512i vm0 = zmm_broadcast_u8(tw[1]);
            const __m512i vm1 = zmm_broadcast_u8(tw[2]);
            size_t p = 0u;
            for (; p + 128u <= cur; p += 128u) {
                uint8_t* sp = grp_buf + p;
                __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += cur;
                __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += cur;
                __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += cur;
                __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += cur;
                __m512i a4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += cur;
                __m512i a5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += cur;
                __m512i a6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u)); sp += cur;
                __m512i a7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); __m512i b7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp + 64u));
                r8_fwd_stage12_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1);
                r8_fwd_stage12_512<false>(b0, b1, b2, b3, b4, b5, b6, b7, vhi, vm0, vm1);
                const __m512i vl0 = zmm_broadcast_u8(tw[3]);
                const __m512i vl1 = zmm_broadcast_u8(tw[4]);
                r8_fwd_stage3_half_512(a0, a1, a2, a3, vl0, vl1);
                r8_fwd_stage3_half_512(b0, b1, b2, b3, vl0, vl1);
                const __m512i vl2 = zmm_broadcast_u8(tw[5]);
                const __m512i vl3 = zmm_broadcast_u8(tw[6]);
                r8_fwd_stage3_half_512(a4, a5, a6, a7, vl2, vl3);
                r8_fwd_stage3_half_512(b4, b5, b6, b7, vl2, vl3);
                uint8_t* dp = grp_buf + p;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a0); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b0); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a1); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b1); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a2); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b2); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a3); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b3); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a4); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b4); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a5); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b5); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a6); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b6); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a7); _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp + 64u), b7);
            }
            if (p + 64u <= cur) {
                uint8_t* sp = grp_buf + p;
                __m512i a0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += cur;
                __m512i a1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += cur;
                __m512i a2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += cur;
                __m512i a3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += cur;
                __m512i a4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += cur;
                __m512i a5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += cur;
                __m512i a6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp)); sp += cur;
                __m512i a7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sp));
                r8_fwd_stage12_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, vhi, vm0, vm1);
                r8_fwd_stage3_half_512(a0, a1, a2, a3, zmm_broadcast_u8(tw[3]), zmm_broadcast_u8(tw[4]));
                r8_fwd_stage3_half_512(a4, a5, a6, a7, zmm_broadcast_u8(tw[5]), zmm_broadcast_u8(tw[6]));
                uint8_t* dp = grp_buf + p;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a0); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a1); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a2); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a3); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a4); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a5); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a6); dp += cur;
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dp), a7);
            }
            // Stream ONLY dirty rows in this 8-row group straight from L1d `grp_buf` -> shard slices!
            for (uint32_t m = gmask; m != 0u; m &= (m - 1u)) {
                const uint32_t k = static_cast<uint32_t>(__builtin_ctz(m));
                const uint32_t row_idx = g * 8u + k;
                const uint8_t* src_r = grp_buf + static_cast<size_t>(k) * cur;
                uint8_t* dst_r = dst_ptrs[row_idx] + s;
                const __m512i vsc = zmm_broadcast_u8(dst_scales[row_idx]);
                const bool do_xor = (((xor_mask >> row_idx) & 1u) != 0u);
                if (do_xor) {
                    for (size_t q = 0u; q < cur; q += 64u) {
                        const __m512i v = _mm512_gf2p8mul_epi8(
                            _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_r + q)), vsc);
                        _mm512_storeu_si512(
                            reinterpret_cast<__m512i*>(dst_r + q),
                            _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst_r + q)), v));
                    }
                } else {
                    for (size_t q = 0u; q < cur; q += 64u) {
                        const __m512i v = _mm512_gf2p8mul_epi8(
                            _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_r + q)), vsc);
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_r + q), v);
                    }
                }
            }
        }
        s += cur;
    }
}

}  // namespace cheetah_core::r1_avx512_gfni

#endif  // defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))
