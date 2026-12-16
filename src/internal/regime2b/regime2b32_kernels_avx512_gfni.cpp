// Strictly pure-POD 512-bit AVX-512F/BW/VL + GFNI leaf kernels for PhiLCH32 (GF(2^32)).
// ZERO STL headers directly included, ZERO COMDATs (-fno-exceptions), ZERO static constructors
// (.init_array), ZERO inner-loop ZMM/YMM stack spills, ZERO forwarding to AVX2 kernels.

#if defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))

#include "r2b32_kernel_table.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#if defined(_MSC_VER)
# include <intrin.h>
#endif

#include "cheetah_compiler.hpp"
#include "core/gf256.hpp"

namespace cheetah_core::r2b32 {

namespace {

static CHEETAH_FORCE_INLINE uint32_t ctz32(uint32_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(_tzcnt_u32(x));
#endif
}

static CHEETAH_FORCE_INLINE __m512i bc_u8_512(uint8_t c) noexcept {
    return gf256_mulmat_512(c);
}

static CHEETAH_FORCE_INLINE __m256i bc_u8_256(uint8_t c) noexcept {
    return gf256_mulmat_256(c);
}

static CHEETAH_FORCE_INLINE __m128i bc_u8_128(uint8_t c) noexcept {
    return gf256_mulmat_128(c);
}

static CHEETAH_FORCE_INLINE void store64_opt(uint8_t* dst, __m512i v, bool nt_aligned) noexcept {
    if (nt_aligned) {
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst), v);
    } else {
        _mm512_storeu_si512(dst, v);
    }
}

static CHEETAH_FORCE_INLINE void store128_opt(
    uint8_t* dst, __m256i v0, __m256i v1, __m256i v2, __m256i v3, bool nt_store) noexcept {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    if (nt_store && (addr & uintptr_t(63u)) == 0u) {
        const __m512i z01 = _mm512_inserti64x4(_mm512_castsi256_si512(v0), v1, 1);
        const __m512i z23 = _mm512_inserti64x4(_mm512_castsi256_si512(v2), v3, 1);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst), z01);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + 64u), z23);
    } else if (nt_store && (addr & uintptr_t(31u)) == 0u) {
        auto* dp = reinterpret_cast<__m256i*>(dst);
        _mm256_stream_si256(dp, v0);
        _mm256_stream_si256(dp + 1, v1);
        _mm256_stream_si256(dp + 2, v2);
        _mm256_stream_si256(dp + 3, v3);
    } else {
        auto* dp = reinterpret_cast<__m256i*>(dst);
        _mm256_storeu_si256(dp, v0);
        _mm256_storeu_si256(dp + 1, v1);
        _mm256_storeu_si256(dp + 2, v2);
        _mm256_storeu_si256(dp + 3, v3);
    }
}

// ============================================================================
// Basic Memory, Streaming NT Store, XOR, and Strided Gather/Scatter (512-bit)
// ============================================================================

CHEETAH_NOINLINE void avx512_copy_mem(uint8_t* __restrict dst,
                                      const uint8_t* __restrict src,
                                      size_t bytes) noexcept {
    if (dst == src || bytes == 0u) return;
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i v0 = _mm512_loadu_si512(src + pos);
        const __m512i v1 = _mm512_loadu_si512(src + pos + 64u);
        const __m512i v2 = _mm512_loadu_si512(src + pos + 128u);
        const __m512i v3 = _mm512_loadu_si512(src + pos + 192u);
        _mm512_storeu_si512(dst + pos, v0);
        _mm512_storeu_si512(dst + pos + 64u, v1);
        _mm512_storeu_si512(dst + pos + 128u, v2);
        _mm512_storeu_si512(dst + pos + 192u, v3);
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        _mm512_storeu_si512(dst + pos, _mm512_loadu_si512(src + pos));
    }
    for (; pos + 32u <= bytes; pos += 32u) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos)));
    }
    if (pos < bytes) std::memcpy(dst + pos, src + pos, bytes - pos);
}

CHEETAH_NOINLINE void avx512_store_mem_nt(uint8_t* __restrict dst,
                                          const uint8_t* __restrict src,
                                          size_t bytes) noexcept {
    if (bytes == 0u) return;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    if ((addr & uintptr_t(63u)) == 0u) {
        size_t pos = 0u;
        for (; pos + 256u <= bytes; pos += 256u) {
            const __m512i v0 = _mm512_loadu_si512(src + pos);
            const __m512i v1 = _mm512_loadu_si512(src + pos + 64u);
            const __m512i v2 = _mm512_loadu_si512(src + pos + 128u);
            const __m512i v3 = _mm512_loadu_si512(src + pos + 192u);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos), v0);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 64u), v1);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 128u), v2);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos + 192u), v3);
        }
        for (; pos + 64u <= bytes; pos += 64u) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + pos), _mm512_loadu_si512(src + pos));
        }
        for (; pos + 32u <= bytes; pos += 32u) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos)));
        }
        if (pos < bytes) std::memcpy(dst + pos, src + pos, bytes - pos);
        return;
    }
    if ((addr & uintptr_t(31u)) == 0u) {
        size_t pos = 0u;
        for (; pos + 128u <= bytes; pos += 128u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32u));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 64u));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 96u));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), v0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32u), v1);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 64u), v2);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 96u), v3);
        }
        for (; pos + 32u <= bytes; pos += 32u) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos)));
        }
        if (pos < bytes) std::memcpy(dst + pos, src + pos, bytes - pos);
        return;
    }
    avx512_copy_mem(dst, src, bytes);
}

CHEETAH_NOINLINE void avx512_xor_mem(uint8_t* __restrict dst,
                                     const uint8_t* __restrict src,
                                     size_t bytes) noexcept {
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i d0 = _mm512_xor_si512(_mm512_loadu_si512(dst + pos), _mm512_loadu_si512(src + pos));
        const __m512i d1 = _mm512_xor_si512(_mm512_loadu_si512(dst + pos + 64u), _mm512_loadu_si512(src + pos + 64u));
        const __m512i d2 = _mm512_xor_si512(_mm512_loadu_si512(dst + pos + 128u), _mm512_loadu_si512(src + pos + 128u));
        const __m512i d3 = _mm512_xor_si512(_mm512_loadu_si512(dst + pos + 192u), _mm512_loadu_si512(src + pos + 192u));
        _mm512_storeu_si512(dst + pos, d0);
        _mm512_storeu_si512(dst + pos + 64u, d1);
        _mm512_storeu_si512(dst + pos + 128u, d2);
        _mm512_storeu_si512(dst + pos + 192u, d3);
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        _mm512_storeu_si512(dst + pos, _mm512_xor_si512(_mm512_loadu_si512(dst + pos), _mm512_loadu_si512(src + pos)));
    }
    for (; pos + 32u <= bytes; pos += 32u) {
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const auto* sp = reinterpret_cast<const __m256i*>(src + pos);
        _mm256_storeu_si256(dp, _mm256_xor_si256(_mm256_loadu_si256(dp), _mm256_loadu_si256(sp)));
    }
    for (; pos < bytes; ++pos) dst[pos] ^= src[pos];
}

void avx512_sfence() noexcept {
    _mm_sfence();
}

CHEETAH_NOINLINE void avx512_gather_strided(uint8_t* __restrict dst,
                                            const uint8_t* __restrict src,
                                            uint32_t num_runs,
                                            size_t run_bytes,
                                            size_t run_stride) noexcept {
    constexpr uint32_t kPfDist = 6u;
    const uint32_t prime = (num_runs < kPfDist) ? num_runs : kPfDist;
    for (uint32_t p = 0u; p < prime; ++p) {
        const uint8_t* pfp = src + static_cast<size_t>(p) * run_stride;
        for (size_t off = 0u; off < run_bytes; off += 64u) {
            _mm_prefetch(reinterpret_cast<const char*>(pfp + off), _MM_HINT_T0);
        }
    }
    for (uint32_t m = 0u; m < num_runs; ++m) {
        if (m + kPfDist < num_runs) {
            const uint8_t* pfp = src + static_cast<size_t>(m + kPfDist) * run_stride;
            for (size_t off = 0u; off < run_bytes; off += 64u) {
                _mm_prefetch(reinterpret_cast<const char*>(pfp + off), _MM_HINT_T0);
            }
        }
        uint8_t* dp = dst + static_cast<size_t>(m) * run_bytes;
        const uint8_t* sp = src + static_cast<size_t>(m) * run_stride;
        size_t pos = 0u;
        for (; pos + 256u <= run_bytes; pos += 256u) {
            const __m512i v0 = _mm512_loadu_si512(sp + pos);
            const __m512i v1 = _mm512_loadu_si512(sp + pos + 64u);
            const __m512i v2 = _mm512_loadu_si512(sp + pos + 128u);
            const __m512i v3 = _mm512_loadu_si512(sp + pos + 192u);
            _mm512_storeu_si512(dp + pos, v0);
            _mm512_storeu_si512(dp + pos + 64u, v1);
            _mm512_storeu_si512(dp + pos + 128u, v2);
            _mm512_storeu_si512(dp + pos + 192u, v3);
        }
        for (; pos + 64u <= run_bytes; pos += 64u) {
            _mm512_storeu_si512(dp + pos, _mm512_loadu_si512(sp + pos));
        }
        for (; pos + 32u <= run_bytes; pos += 32u) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos)));
        }
        for (; pos < run_bytes; ++pos) dp[pos] = sp[pos];
    }
}

template <int NtMode>  // 0 = normal, 1 = 64B NT, 2 = 32B NT
CHEETAH_NOINLINE void scatter_strided_impl(uint8_t* __restrict dst,
                                           const uint8_t* __restrict src,
                                           uint32_t num_runs,
                                           size_t run_bytes,
                                           size_t run_stride) noexcept {
    constexpr uint32_t kPfDist = 6u;
    if constexpr (NtMode == 0) {
        const uint32_t prime = (num_runs < kPfDist) ? num_runs : kPfDist;
        for (uint32_t p = 0u; p < prime; ++p) {
            const uint8_t* pfp = dst + static_cast<size_t>(p) * run_stride;
            for (size_t off = 0u; off < run_bytes; off += 64u) {
                _mm_prefetch(reinterpret_cast<const char*>(pfp + off), _MM_HINT_T0);
            }
        }
    }
    for (uint32_t m = 0u; m < num_runs; ++m) {
        if constexpr (NtMode == 0) {
            if (m + kPfDist < num_runs) {
                const uint8_t* pfp = dst + static_cast<size_t>(m + kPfDist) * run_stride;
                for (size_t off = 0u; off < run_bytes; off += 64u) {
                    _mm_prefetch(reinterpret_cast<const char*>(pfp + off), _MM_HINT_T0);
                }
            }
        }
        uint8_t* dp = dst + static_cast<size_t>(m) * run_stride;
        const uint8_t* sp = src + static_cast<size_t>(m) * run_bytes;
        size_t pos = 0u;
        if constexpr (NtMode == 1) {
            for (; pos + 256u <= run_bytes; pos += 256u) {
                const __m512i v0 = _mm512_loadu_si512(sp + pos);
                const __m512i v1 = _mm512_loadu_si512(sp + pos + 64u);
                const __m512i v2 = _mm512_loadu_si512(sp + pos + 128u);
                const __m512i v3 = _mm512_loadu_si512(sp + pos + 192u);
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dp + pos), v0);
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dp + pos + 64u), v1);
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dp + pos + 128u), v2);
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dp + pos + 192u), v3);
            }
            for (; pos + 64u <= run_bytes; pos += 64u) {
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dp + pos), _mm512_loadu_si512(sp + pos));
            }
        } else if constexpr (NtMode == 2) {
            for (; pos + 128u <= run_bytes; pos += 128u) {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos + 32u));
                const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos + 64u));
                const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos + 96u));
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dp + pos), v0);
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dp + pos + 32u), v1);
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dp + pos + 64u), v2);
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dp + pos + 96u), v3);
            }
            for (; pos + 32u <= run_bytes; pos += 32u) {
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dp + pos),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos)));
            }
        } else {
            for (; pos + 256u <= run_bytes; pos += 256u) {
                const __m512i v0 = _mm512_loadu_si512(sp + pos);
                const __m512i v1 = _mm512_loadu_si512(sp + pos + 64u);
                const __m512i v2 = _mm512_loadu_si512(sp + pos + 128u);
                const __m512i v3 = _mm512_loadu_si512(sp + pos + 192u);
                _mm512_storeu_si512(dp + pos, v0);
                _mm512_storeu_si512(dp + pos + 64u, v1);
                _mm512_storeu_si512(dp + pos + 128u, v2);
                _mm512_storeu_si512(dp + pos + 192u, v3);
            }
            for (; pos + 64u <= run_bytes; pos += 64u) {
                _mm512_storeu_si512(dp + pos, _mm512_loadu_si512(sp + pos));
            }
            for (; pos + 32u <= run_bytes; pos += 32u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos)));
            }
            for (; pos < run_bytes; ++pos) dp[pos] = sp[pos];
        }
    }
}

void avx512_scatter_strided(uint8_t* __restrict dst,
                            const uint8_t* __restrict src,
                            uint32_t num_runs,
                            size_t run_bytes,
                            size_t run_stride,
                            bool nt_store) noexcept {
    if (nt_store) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
        if ((addr & 63u) == 0u && (run_bytes & 63u) == 0u && (run_stride & 63u) == 0u) {
            scatter_strided_impl<1>(dst, src, num_runs, run_bytes, run_stride);
            return;
        }
        if ((addr & 31u) == 0u && (run_bytes & 31u) == 0u && (run_stride & 31u) == 0u) {
            scatter_strided_impl<2>(dst, src, num_runs, run_bytes, run_stride);
            return;
        }
    }
    scatter_strided_impl<0>(dst, src, num_runs, run_bytes, run_stride);
}

CHEETAH_NOINLINE void avx512_scatter_xor_strided(uint8_t* __restrict acc,
                                                 const uint8_t* __restrict src,
                                                 uint32_t num_runs,
                                                 size_t run_bytes,
                                                 size_t run_stride) noexcept {
    constexpr uint32_t kPfDist = 6u;
    const uint32_t prime = (num_runs < kPfDist) ? num_runs : kPfDist;
    for (uint32_t p = 0u; p < prime; ++p) {
        const uint8_t* pfp = acc + static_cast<size_t>(p) * run_stride;
        for (size_t off = 0u; off < run_bytes; off += 64u) {
            _mm_prefetch(reinterpret_cast<const char*>(pfp + off), _MM_HINT_T0);
        }
    }
    for (uint32_t m = 0u; m < num_runs; ++m) {
        if (m + kPfDist < num_runs) {
            const uint8_t* pfp = acc + static_cast<size_t>(m + kPfDist) * run_stride;
            for (size_t off = 0u; off < run_bytes; off += 64u) {
                _mm_prefetch(reinterpret_cast<const char*>(pfp + off), _MM_HINT_T0);
            }
        }
        uint8_t* ap = acc + static_cast<size_t>(m) * run_stride;
        const uint8_t* sp = src + static_cast<size_t>(m) * run_bytes;
        size_t pos = 0u;
        for (; pos + 256u <= run_bytes; pos += 256u) {
            const __m512i d0 = _mm512_xor_si512(_mm512_loadu_si512(ap + pos), _mm512_loadu_si512(sp + pos));
            const __m512i d1 = _mm512_xor_si512(_mm512_loadu_si512(ap + pos + 64u), _mm512_loadu_si512(sp + pos + 64u));
            const __m512i d2 = _mm512_xor_si512(_mm512_loadu_si512(ap + pos + 128u), _mm512_loadu_si512(sp + pos + 128u));
            const __m512i d3 = _mm512_xor_si512(_mm512_loadu_si512(ap + pos + 192u), _mm512_loadu_si512(sp + pos + 192u));
            _mm512_storeu_si512(ap + pos, d0);
            _mm512_storeu_si512(ap + pos + 64u, d1);
            _mm512_storeu_si512(ap + pos + 128u, d2);
            _mm512_storeu_si512(ap + pos + 192u, d3);
        }
        for (; pos + 64u <= run_bytes; pos += 64u) {
            _mm512_storeu_si512(ap + pos, _mm512_xor_si512(_mm512_loadu_si512(ap + pos), _mm512_loadu_si512(sp + pos)));
        }
        for (; pos + 32u <= run_bytes; pos += 32u) {
            auto* dp = reinterpret_cast<__m256i*>(ap + pos);
            const auto* qp = reinterpret_cast<const __m256i*>(sp + pos);
            _mm256_storeu_si256(dp, _mm256_xor_si256(_mm256_loadu_si256(dp), _mm256_loadu_si256(qp)));
        }
        for (; pos < run_bytes; ++pos) ap[pos] ^= sp[pos];
    }
}

// ============================================================================
// Tier 0: Pure-GF(2^8) Collapsed Stages (128B/iter ZMM + 64B ZMM + 32B YMM)
// ============================================================================

static CHEETAH_FORCE_INLINE void b8_fwd_512(__m512i& x, __m512i& y, __m512i w) noexcept {
    x = _mm512_xor_si512(x, gf256_mul_m512(y, w));
    y = _mm512_xor_si512(y, x);
}

static CHEETAH_FORCE_INLINE void b8_inv_512(__m512i& x, __m512i& y, __m512i w) noexcept {
    y = _mm512_xor_si512(y, x);
    x = _mm512_xor_si512(x, gf256_mul_m512(y, w));
}

static CHEETAH_FORCE_INLINE void b8_fwd_256(__m256i& x, __m256i& y, __m256i w) noexcept {
    x = _mm256_xor_si256(x, gf256_mul_m256(y, w));
    y = _mm256_xor_si256(y, x);
}

static CHEETAH_FORCE_INLINE void b8_inv_256(__m256i& x, __m256i& y, __m256i w) noexcept {
    y = _mm256_xor_si256(y, x);
    x = _mm256_xor_si256(x, gf256_mul_m256(y, w));
}

template <bool ZHi>
static CHEETAH_FORCE_INLINE void sub_r8_fwd_core_512(
    __m512i& d0, __m512i& d1, __m512i& d2, __m512i& d3,
    __m512i& d4, __m512i& d5, __m512i& d6, __m512i& d7,
    __m512i w0, __m512i w1, __m512i w2, __m512i w3,
    __m512i w4, __m512i w5, __m512i w6) noexcept {
    if constexpr (!ZHi) {
        d0 = _mm512_xor_si512(d0, gf256_mul_m512(d4, w0));
        d1 = _mm512_xor_si512(d1, gf256_mul_m512(d5, w0));
        d2 = _mm512_xor_si512(d2, gf256_mul_m512(d6, w0));
        d3 = _mm512_xor_si512(d3, gf256_mul_m512(d7, w0));
    }
    d4 = _mm512_xor_si512(d4, d0);
    d5 = _mm512_xor_si512(d5, d1);
    d6 = _mm512_xor_si512(d6, d2);
    d7 = _mm512_xor_si512(d7, d3);
    b8_fwd_512(d0, d2, w1); b8_fwd_512(d1, d3, w1);
    b8_fwd_512(d4, d6, w2); b8_fwd_512(d5, d7, w2);
    b8_fwd_512(d0, d1, w3); b8_fwd_512(d2, d3, w4);
    b8_fwd_512(d4, d5, w5); b8_fwd_512(d6, d7, w6);
}

template <bool ZHi>
static CHEETAH_FORCE_INLINE void sub_r8_inv_core_512(
    __m512i& d0, __m512i& d1, __m512i& d2, __m512i& d3,
    __m512i& d4, __m512i& d5, __m512i& d6, __m512i& d7,
    __m512i w0, __m512i w1, __m512i w2, __m512i w3,
    __m512i w4, __m512i w5, __m512i w6) noexcept {
    b8_inv_512(d0, d1, w3); b8_inv_512(d2, d3, w4);
    b8_inv_512(d4, d5, w5); b8_inv_512(d6, d7, w6);
    b8_inv_512(d0, d2, w1); b8_inv_512(d1, d3, w1);
    b8_inv_512(d4, d6, w2); b8_inv_512(d5, d7, w2);
    d4 = _mm512_xor_si512(d4, d0);
    d5 = _mm512_xor_si512(d5, d1);
    d6 = _mm512_xor_si512(d6, d2);
    d7 = _mm512_xor_si512(d7, d3);
    if constexpr (!ZHi) {
        d0 = _mm512_xor_si512(d0, gf256_mul_m512(d4, w0));
        d1 = _mm512_xor_si512(d1, gf256_mul_m512(d5, w0));
        d2 = _mm512_xor_si512(d2, gf256_mul_m512(d6, w0));
        d3 = _mm512_xor_si512(d3, gf256_mul_m512(d7, w0));
    }
}

template <bool ZHi>
static CHEETAH_FORCE_INLINE void sub_r8_fwd_core_256(
    __m256i& d0, __m256i& d1, __m256i& d2, __m256i& d3,
    __m256i& d4, __m256i& d5, __m256i& d6, __m256i& d7,
    __m256i w0, __m256i w1, __m256i w2, __m256i w3,
    __m256i w4, __m256i w5, __m256i w6) noexcept {
    if constexpr (!ZHi) {
        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, w0));
        d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, w0));
        d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, w0));
        d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, w0));
    }
    d4 = _mm256_xor_si256(d4, d0);
    d5 = _mm256_xor_si256(d5, d1);
    d6 = _mm256_xor_si256(d6, d2);
    d7 = _mm256_xor_si256(d7, d3);
    b8_fwd_256(d0, d2, w1); b8_fwd_256(d1, d3, w1);
    b8_fwd_256(d4, d6, w2); b8_fwd_256(d5, d7, w2);
    b8_fwd_256(d0, d1, w3); b8_fwd_256(d2, d3, w4);
    b8_fwd_256(d4, d5, w5); b8_fwd_256(d6, d7, w6);
}

template <bool ZHi>
static CHEETAH_FORCE_INLINE void sub_r8_inv_core_256(
    __m256i& d0, __m256i& d1, __m256i& d2, __m256i& d3,
    __m256i& d4, __m256i& d5, __m256i& d6, __m256i& d7,
    __m256i w0, __m256i w1, __m256i w2, __m256i w3,
    __m256i w4, __m256i w5, __m256i w6) noexcept {
    b8_inv_256(d0, d1, w3); b8_inv_256(d2, d3, w4);
    b8_inv_256(d4, d5, w5); b8_inv_256(d6, d7, w6);
    b8_inv_256(d0, d2, w1); b8_inv_256(d1, d3, w1);
    b8_inv_256(d4, d6, w2); b8_inv_256(d5, d7, w2);
    d4 = _mm256_xor_si256(d4, d0);
    d5 = _mm256_xor_si256(d5, d1);
    d6 = _mm256_xor_si256(d6, d2);
    d7 = _mm256_xor_si256(d7, d3);
    if constexpr (!ZHi) {
        d0 = _mm256_xor_si256(d0, gf256_mul_m256(d4, w0));
        d1 = _mm256_xor_si256(d1, gf256_mul_m256(d5, w0));
        d2 = _mm256_xor_si256(d2, gf256_mul_m256(d6, w0));
        d3 = _mm256_xor_si256(d3, gf256_mul_m256(d7, w0));
    }
}

// 128B/iter (16 row ZMMs + 7 twiddle ZMMs = 23/32 ZMMs, 0 spills!) + 64B ZMM + 32B YMM tail.
template <bool ZHi, bool Forward>
CHEETAH_NOINLINE void sub_r8_inplace_t(uint8_t* __restrict base,
                                       size_t row_step,
                                       const uint8_t* __restrict tw7,
                                       size_t bytes) noexcept {
    const __m512i w0 = bc_u8_512(tw7[0]);
    const __m512i w1 = bc_u8_512(tw7[1]);
    const __m512i w2 = bc_u8_512(tw7[2]);
    const __m512i w3 = bc_u8_512(tw7[3]);
    const __m512i w4 = bc_u8_512(tw7[4]);
    const __m512i w5 = bc_u8_512(tw7[5]);
    const __m512i w6 = bc_u8_512(tw7[6]);

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        uint8_t* p = base + pos;
        __m512i a0 = _mm512_loadu_si512(p), b0 = _mm512_loadu_si512(p + 64u); p += row_step;
        __m512i a1 = _mm512_loadu_si512(p), b1 = _mm512_loadu_si512(p + 64u); p += row_step;
        __m512i a2 = _mm512_loadu_si512(p), b2 = _mm512_loadu_si512(p + 64u); p += row_step;
        __m512i a3 = _mm512_loadu_si512(p), b3 = _mm512_loadu_si512(p + 64u); p += row_step;
        __m512i a4 = _mm512_loadu_si512(p), b4 = _mm512_loadu_si512(p + 64u); p += row_step;
        __m512i a5 = _mm512_loadu_si512(p), b5 = _mm512_loadu_si512(p + 64u); p += row_step;
        __m512i a6 = _mm512_loadu_si512(p), b6 = _mm512_loadu_si512(p + 64u); p += row_step;
        __m512i a7 = _mm512_loadu_si512(p), b7 = _mm512_loadu_si512(p + 64u);
        if constexpr (Forward) {
            sub_r8_fwd_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, w0, w1, w2, w3, w4, w5, w6);
            sub_r8_fwd_core_512<ZHi>(b0, b1, b2, b3, b4, b5, b6, b7, w0, w1, w2, w3, w4, w5, w6);
        } else {
            sub_r8_inv_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, w0, w1, w2, w3, w4, w5, w6);
            sub_r8_inv_core_512<ZHi>(b0, b1, b2, b3, b4, b5, b6, b7, w0, w1, w2, w3, w4, w5, w6);
        }
        p = base + pos;
        _mm512_storeu_si512(p, a0); _mm512_storeu_si512(p + 64u, b0); p += row_step;
        _mm512_storeu_si512(p, a1); _mm512_storeu_si512(p + 64u, b1); p += row_step;
        _mm512_storeu_si512(p, a2); _mm512_storeu_si512(p + 64u, b2); p += row_step;
        _mm512_storeu_si512(p, a3); _mm512_storeu_si512(p + 64u, b3); p += row_step;
        _mm512_storeu_si512(p, a4); _mm512_storeu_si512(p + 64u, b4); p += row_step;
        _mm512_storeu_si512(p, a5); _mm512_storeu_si512(p + 64u, b5); p += row_step;
        _mm512_storeu_si512(p, a6); _mm512_storeu_si512(p + 64u, b6); p += row_step;
        _mm512_storeu_si512(p, a7); _mm512_storeu_si512(p + 64u, b7);
    }
    if (pos + 64u <= bytes) {
        uint8_t* p = base + pos;
        __m512i a0 = _mm512_loadu_si512(p); p += row_step;
        __m512i a1 = _mm512_loadu_si512(p); p += row_step;
        __m512i a2 = _mm512_loadu_si512(p); p += row_step;
        __m512i a3 = _mm512_loadu_si512(p); p += row_step;
        __m512i a4 = _mm512_loadu_si512(p); p += row_step;
        __m512i a5 = _mm512_loadu_si512(p); p += row_step;
        __m512i a6 = _mm512_loadu_si512(p); p += row_step;
        __m512i a7 = _mm512_loadu_si512(p);
        if constexpr (Forward) {
            sub_r8_fwd_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, w0, w1, w2, w3, w4, w5, w6);
        } else {
            sub_r8_inv_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, w0, w1, w2, w3, w4, w5, w6);
        }
        p = base + pos;
        _mm512_storeu_si512(p, a0); p += row_step;
        _mm512_storeu_si512(p, a1); p += row_step;
        _mm512_storeu_si512(p, a2); p += row_step;
        _mm512_storeu_si512(p, a3); p += row_step;
        _mm512_storeu_si512(p, a4); p += row_step;
        _mm512_storeu_si512(p, a5); p += row_step;
        _mm512_storeu_si512(p, a6); p += row_step;
        _mm512_storeu_si512(p, a7);
        pos += 64u;
    }
    if (pos + 32u <= bytes) {
        uint8_t* p = base + pos;
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); p += row_step;
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); p += row_step;
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); p += row_step;
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); p += row_step;
        __m256i a4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); p += row_step;
        __m256i a5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); p += row_step;
        __m256i a6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); p += row_step;
        __m256i a7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        if constexpr (Forward) {
            sub_r8_fwd_core_256<ZHi>(
                a0, a1, a2, a3, a4, a5, a6, a7,
                _mm512_castsi512_si256(w0), _mm512_castsi512_si256(w1), _mm512_castsi512_si256(w2),
                _mm512_castsi512_si256(w3), _mm512_castsi512_si256(w4), _mm512_castsi512_si256(w5),
                _mm512_castsi512_si256(w6));
        } else {
            sub_r8_inv_core_256<ZHi>(
                a0, a1, a2, a3, a4, a5, a6, a7,
                _mm512_castsi512_si256(w0), _mm512_castsi512_si256(w1), _mm512_castsi512_si256(w2),
                _mm512_castsi512_si256(w3), _mm512_castsi512_si256(w4), _mm512_castsi512_si256(w5),
                _mm512_castsi512_si256(w6));
        }
        p = base + pos;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a0); p += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a1); p += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a2); p += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a3); p += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a4); p += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a5); p += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a6); p += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a7);
    }
}

void avx512_sub_r8_fwd(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
    if (tw7[0] == 0u) sub_r8_inplace_t<true, true>(base, row_step, tw7, bytes);
    else sub_r8_inplace_t<false, true>(base, row_step, tw7, bytes);
}

void avx512_sub_r8_inv(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
    if (tw7[0] == 0u) sub_r8_inplace_t<true, false>(base, row_step, tw7, bytes);
    else sub_r8_inplace_t<false, false>(base, row_step, tw7, bytes);
}

template <bool ZHi>
CHEETAH_NOINLINE void sub_r8_fwd_oop_t(uint8_t* __restrict dst_base,
                                       const uint8_t* __restrict src_base,
                                       size_t row_step,
                                       const uint8_t* __restrict tw7,
                                       size_t bytes) noexcept {
    const __m512i w0 = bc_u8_512(tw7[0]);
    const __m512i w1 = bc_u8_512(tw7[1]);
    const __m512i w2 = bc_u8_512(tw7[2]);
    const __m512i w3 = bc_u8_512(tw7[3]);
    const __m512i w4 = bc_u8_512(tw7[4]);
    const __m512i w5 = bc_u8_512(tw7[5]);
    const __m512i w6 = bc_u8_512(tw7[6]);

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const uint8_t* sp = src_base + pos;
        __m512i a0 = _mm512_loadu_si512(sp), b0 = _mm512_loadu_si512(sp + 64u); sp += row_step;
        __m512i a1 = _mm512_loadu_si512(sp), b1 = _mm512_loadu_si512(sp + 64u); sp += row_step;
        __m512i a2 = _mm512_loadu_si512(sp), b2 = _mm512_loadu_si512(sp + 64u); sp += row_step;
        __m512i a3 = _mm512_loadu_si512(sp), b3 = _mm512_loadu_si512(sp + 64u); sp += row_step;
        __m512i a4 = _mm512_loadu_si512(sp), b4 = _mm512_loadu_si512(sp + 64u); sp += row_step;
        __m512i a5 = _mm512_loadu_si512(sp), b5 = _mm512_loadu_si512(sp + 64u); sp += row_step;
        __m512i a6 = _mm512_loadu_si512(sp), b6 = _mm512_loadu_si512(sp + 64u); sp += row_step;
        __m512i a7 = _mm512_loadu_si512(sp), b7 = _mm512_loadu_si512(sp + 64u);
        sub_r8_fwd_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, w0, w1, w2, w3, w4, w5, w6);
        sub_r8_fwd_core_512<ZHi>(b0, b1, b2, b3, b4, b5, b6, b7, w0, w1, w2, w3, w4, w5, w6);
        uint8_t* dp = dst_base + pos;
        _mm512_storeu_si512(dp, a0); _mm512_storeu_si512(dp + 64u, b0); dp += row_step;
        _mm512_storeu_si512(dp, a1); _mm512_storeu_si512(dp + 64u, b1); dp += row_step;
        _mm512_storeu_si512(dp, a2); _mm512_storeu_si512(dp + 64u, b2); dp += row_step;
        _mm512_storeu_si512(dp, a3); _mm512_storeu_si512(dp + 64u, b3); dp += row_step;
        _mm512_storeu_si512(dp, a4); _mm512_storeu_si512(dp + 64u, b4); dp += row_step;
        _mm512_storeu_si512(dp, a5); _mm512_storeu_si512(dp + 64u, b5); dp += row_step;
        _mm512_storeu_si512(dp, a6); _mm512_storeu_si512(dp + 64u, b6); dp += row_step;
        _mm512_storeu_si512(dp, a7); _mm512_storeu_si512(dp + 64u, b7);
    }
    if (pos + 64u <= bytes) {
        const uint8_t* sp = src_base + pos;
        __m512i a0 = _mm512_loadu_si512(sp); sp += row_step;
        __m512i a1 = _mm512_loadu_si512(sp); sp += row_step;
        __m512i a2 = _mm512_loadu_si512(sp); sp += row_step;
        __m512i a3 = _mm512_loadu_si512(sp); sp += row_step;
        __m512i a4 = _mm512_loadu_si512(sp); sp += row_step;
        __m512i a5 = _mm512_loadu_si512(sp); sp += row_step;
        __m512i a6 = _mm512_loadu_si512(sp); sp += row_step;
        __m512i a7 = _mm512_loadu_si512(sp);
        sub_r8_fwd_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, w0, w1, w2, w3, w4, w5, w6);
        uint8_t* dp = dst_base + pos;
        _mm512_storeu_si512(dp, a0); dp += row_step;
        _mm512_storeu_si512(dp, a1); dp += row_step;
        _mm512_storeu_si512(dp, a2); dp += row_step;
        _mm512_storeu_si512(dp, a3); dp += row_step;
        _mm512_storeu_si512(dp, a4); dp += row_step;
        _mm512_storeu_si512(dp, a5); dp += row_step;
        _mm512_storeu_si512(dp, a6); dp += row_step;
        _mm512_storeu_si512(dp, a7);
        pos += 64u;
    }
    if (pos + 32u <= bytes) {
        const uint8_t* sp = src_base + pos;
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i a4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i a5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i a6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i a7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
        sub_r8_fwd_core_256<ZHi>(
            a0, a1, a2, a3, a4, a5, a6, a7,
            _mm512_castsi512_si256(w0), _mm512_castsi512_si256(w1), _mm512_castsi512_si256(w2),
            _mm512_castsi512_si256(w3), _mm512_castsi512_si256(w4), _mm512_castsi512_si256(w5),
            _mm512_castsi512_si256(w6));
        uint8_t* dp = dst_base + pos;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), a0); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), a1); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), a2); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), a3); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), a4); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), a5); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), a6); dp += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), a7);
    }
}

void avx512_sub_r8_fwd_oop(uint8_t* dst_base, const uint8_t* src_base,
                           size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
    if (tw7[0] == 0u) sub_r8_fwd_oop_t<true>(dst_base, src_base, row_step, tw7, bytes);
    else sub_r8_fwd_oop_t<false>(dst_base, src_base, row_step, tw7, bytes);
}

template <bool ZHi>
CHEETAH_NOINLINE void sub_r8_inv_xor_acc_t(uint8_t* __restrict acc_base,
                                           const uint8_t* __restrict tmp_base,
                                           size_t row_step,
                                           const uint8_t* __restrict tw7,
                                           size_t bytes) noexcept {
    const __m512i w0 = bc_u8_512(tw7[0]);
    const __m512i w1 = bc_u8_512(tw7[1]);
    const __m512i w2 = bc_u8_512(tw7[2]);
    const __m512i w3 = bc_u8_512(tw7[3]);
    const __m512i w4 = bc_u8_512(tw7[4]);
    const __m512i w5 = bc_u8_512(tw7[5]);
    const __m512i w6 = bc_u8_512(tw7[6]);

    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const uint8_t* sp = tmp_base + pos;
        __m512i a0 = _mm512_loadu_si512(sp), b0 = _mm512_loadu_si512(sp + 64u); sp += row_step;
        __m512i a1 = _mm512_loadu_si512(sp), b1 = _mm512_loadu_si512(sp + 64u); sp += row_step;
        __m512i a2 = _mm512_loadu_si512(sp), b2 = _mm512_loadu_si512(sp + 64u); sp += row_step;
        __m512i a3 = _mm512_loadu_si512(sp), b3 = _mm512_loadu_si512(sp + 64u); sp += row_step;
        __m512i a4 = _mm512_loadu_si512(sp), b4 = _mm512_loadu_si512(sp + 64u); sp += row_step;
        __m512i a5 = _mm512_loadu_si512(sp), b5 = _mm512_loadu_si512(sp + 64u); sp += row_step;
        __m512i a6 = _mm512_loadu_si512(sp), b6 = _mm512_loadu_si512(sp + 64u); sp += row_step;
        __m512i a7 = _mm512_loadu_si512(sp), b7 = _mm512_loadu_si512(sp + 64u);
        sub_r8_inv_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, w0, w1, w2, w3, w4, w5, w6);
        sub_r8_inv_core_512<ZHi>(b0, b1, b2, b3, b4, b5, b6, b7, w0, w1, w2, w3, w4, w5, w6);
        uint8_t* ap = acc_base + pos;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a0));
        _mm512_storeu_si512(ap + 64u, _mm512_xor_si512(_mm512_loadu_si512(ap + 64u), b0)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a1));
        _mm512_storeu_si512(ap + 64u, _mm512_xor_si512(_mm512_loadu_si512(ap + 64u), b1)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a2));
        _mm512_storeu_si512(ap + 64u, _mm512_xor_si512(_mm512_loadu_si512(ap + 64u), b2)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a3));
        _mm512_storeu_si512(ap + 64u, _mm512_xor_si512(_mm512_loadu_si512(ap + 64u), b3)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a4));
        _mm512_storeu_si512(ap + 64u, _mm512_xor_si512(_mm512_loadu_si512(ap + 64u), b4)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a5));
        _mm512_storeu_si512(ap + 64u, _mm512_xor_si512(_mm512_loadu_si512(ap + 64u), b5)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a6));
        _mm512_storeu_si512(ap + 64u, _mm512_xor_si512(_mm512_loadu_si512(ap + 64u), b6)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a7));
        _mm512_storeu_si512(ap + 64u, _mm512_xor_si512(_mm512_loadu_si512(ap + 64u), b7));
    }
    if (pos + 64u <= bytes) {
        const uint8_t* sp = tmp_base + pos;
        __m512i a0 = _mm512_loadu_si512(sp); sp += row_step;
        __m512i a1 = _mm512_loadu_si512(sp); sp += row_step;
        __m512i a2 = _mm512_loadu_si512(sp); sp += row_step;
        __m512i a3 = _mm512_loadu_si512(sp); sp += row_step;
        __m512i a4 = _mm512_loadu_si512(sp); sp += row_step;
        __m512i a5 = _mm512_loadu_si512(sp); sp += row_step;
        __m512i a6 = _mm512_loadu_si512(sp); sp += row_step;
        __m512i a7 = _mm512_loadu_si512(sp);
        sub_r8_inv_core_512<ZHi>(a0, a1, a2, a3, a4, a5, a6, a7, w0, w1, w2, w3, w4, w5, w6);
        uint8_t* ap = acc_base + pos;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a0)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a1)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a2)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a3)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a4)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a5)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a6)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a7));
        pos += 64u;
    }
    if (pos + 32u <= bytes) {
        const uint8_t* sp = tmp_base + pos;
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i a4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i a5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i a6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i a7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
        sub_r8_inv_core_256<ZHi>(
            a0, a1, a2, a3, a4, a5, a6, a7,
            _mm512_castsi512_si256(w0), _mm512_castsi512_si256(w1), _mm512_castsi512_si256(w2),
            _mm512_castsi512_si256(w3), _mm512_castsi512_si256(w4), _mm512_castsi512_si256(w5),
            _mm512_castsi512_si256(w6));
        uint8_t* ap = acc_base + pos;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), a0)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), a1)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), a2)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), a3)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), a4)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), a5)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), a6)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), a7));
    }
}

void avx512_sub_r8_inv_xor_acc(uint8_t* acc_base, const uint8_t* tmp_base,
                               size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
    if (tw7[0] == 0u) sub_r8_inv_xor_acc_t<true>(acc_base, tmp_base, row_step, tw7, bytes);
    else sub_r8_inv_xor_acc_t<false>(acc_base, tmp_base, row_step, tw7, bytes);
}

template <bool Forward>
CHEETAH_NOINLINE void sub_r8_rows_loop(uint8_t* base,
                                       size_t row_step,
                                       uint32_t nrows,
                                       size_t stride,
                                       const uint8_t* tw7) noexcept {
    const __m512i w0 = bc_u8_512(tw7[0]);
    const __m512i w1 = bc_u8_512(tw7[1]);
    const __m512i w2 = bc_u8_512(tw7[2]);
    const __m512i w3 = bc_u8_512(tw7[3]);
    const __m512i w4 = bc_u8_512(tw7[4]);
    const __m512i w5 = bc_u8_512(tw7[5]);
    const __m512i w6 = bc_u8_512(tw7[6]);

    for (uint32_t i = 0u; i < nrows; ++i) {
        uint8_t* r0p = base + static_cast<size_t>(i) * stride;
        size_t pos = 0u;
        for (; pos + 64u <= stride; pos += 64u) {
            uint8_t* p = r0p + pos;
            __m512i a0 = _mm512_loadu_si512(p); p += row_step;
            __m512i a1 = _mm512_loadu_si512(p); p += row_step;
            __m512i a2 = _mm512_loadu_si512(p); p += row_step;
            __m512i a3 = _mm512_loadu_si512(p); p += row_step;
            __m512i a4 = _mm512_loadu_si512(p); p += row_step;
            __m512i a5 = _mm512_loadu_si512(p); p += row_step;
            __m512i a6 = _mm512_loadu_si512(p); p += row_step;
            __m512i a7 = _mm512_loadu_si512(p);
            if constexpr (Forward) {
                sub_r8_fwd_core_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, w0, w1, w2, w3, w4, w5, w6);
            } else {
                sub_r8_inv_core_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, w0, w1, w2, w3, w4, w5, w6);
            }
            p = r0p + pos;
            _mm512_storeu_si512(p, a0); p += row_step;
            _mm512_storeu_si512(p, a1); p += row_step;
            _mm512_storeu_si512(p, a2); p += row_step;
            _mm512_storeu_si512(p, a3); p += row_step;
            _mm512_storeu_si512(p, a4); p += row_step;
            _mm512_storeu_si512(p, a5); p += row_step;
            _mm512_storeu_si512(p, a6); p += row_step;
            _mm512_storeu_si512(p, a7);
        }
        if (pos + 32u <= stride) {
            uint8_t* p = r0p + pos;
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); p += row_step;
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); p += row_step;
            __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); p += row_step;
            __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); p += row_step;
            __m256i a4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); p += row_step;
            __m256i a5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); p += row_step;
            __m256i a6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); p += row_step;
            __m256i a7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
            if constexpr (Forward) {
                sub_r8_fwd_core_256<false>(
                    a0, a1, a2, a3, a4, a5, a6, a7,
                    _mm512_castsi512_si256(w0), _mm512_castsi512_si256(w1), _mm512_castsi512_si256(w2),
                    _mm512_castsi512_si256(w3), _mm512_castsi512_si256(w4), _mm512_castsi512_si256(w5),
                    _mm512_castsi512_si256(w6));
            } else {
                sub_r8_inv_core_256<false>(
                    a0, a1, a2, a3, a4, a5, a6, a7,
                    _mm512_castsi512_si256(w0), _mm512_castsi512_si256(w1), _mm512_castsi512_si256(w2),
                    _mm512_castsi512_si256(w3), _mm512_castsi512_si256(w4), _mm512_castsi512_si256(w5),
                    _mm512_castsi512_si256(w6));
            }
            p = r0p + pos;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a0); p += row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a1); p += row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a2); p += row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a3); p += row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a4); p += row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a5); p += row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a6); p += row_step;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a7);
        }
    }
}

void avx512_sub_r8_rows(uint8_t* base, size_t row_step, uint32_t nrows,
                        size_t stride, const uint8_t* tw7, bool forward) noexcept {
    if (forward) sub_r8_rows_loop<true>(base, row_step, nrows, stride, tw7);
    else sub_r8_rows_loop<false>(base, row_step, nrows, stride, tw7);
}

template <bool Z02, bool Z01, bool Z23, bool Forward>
static CHEETAH_FORCE_INLINE void sub_r4_core_512(
    __m512i& a0, __m512i& a1, __m512i& a2, __m512i& a3,
    __m512i v02, __m512i v01, __m512i v23) noexcept {
    if constexpr (Forward) {
        if constexpr (!Z02) {
            a0 = _mm512_xor_si512(a0, gf256_mul_m512(a2, v02));
            a1 = _mm512_xor_si512(a1, gf256_mul_m512(a3, v02));
        }
        a2 = _mm512_xor_si512(a2, a0);
        a3 = _mm512_xor_si512(a3, a1);
        if constexpr (!Z01) a0 = _mm512_xor_si512(a0, gf256_mul_m512(a1, v01));
        a1 = _mm512_xor_si512(a1, a0);
        if constexpr (!Z23) a2 = _mm512_xor_si512(a2, gf256_mul_m512(a3, v23));
        a3 = _mm512_xor_si512(a3, a2);
    } else {
        a1 = _mm512_xor_si512(a1, a0);
        if constexpr (!Z01) a0 = _mm512_xor_si512(a0, gf256_mul_m512(a1, v01));
        a3 = _mm512_xor_si512(a3, a2);
        if constexpr (!Z23) a2 = _mm512_xor_si512(a2, gf256_mul_m512(a3, v23));
        a2 = _mm512_xor_si512(a2, a0);
        a3 = _mm512_xor_si512(a3, a1);
        if constexpr (!Z02) {
            a0 = _mm512_xor_si512(a0, gf256_mul_m512(a2, v02));
            a1 = _mm512_xor_si512(a1, gf256_mul_m512(a3, v02));
        }
    }
}

template <bool Z02, bool Z01, bool Z23, bool Forward>
CHEETAH_NOINLINE void sub_r4_cantor_t(uint8_t* __restrict p0,
                                      uint8_t* __restrict p1,
                                      uint8_t* __restrict p2,
                                      uint8_t* __restrict p3,
                                      uint8_t m02, uint8_t m01, uint8_t m23,
                                      size_t bytes) noexcept {
    const __m512i v02 = bc_u8_512(m02);
    const __m512i v01 = bc_u8_512(m01);
    const __m512i v23 = bc_u8_512(m23);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        __m512i a0 = _mm512_loadu_si512(p0 + pos), b0 = _mm512_loadu_si512(p0 + pos + 64u);
        __m512i a1 = _mm512_loadu_si512(p1 + pos), b1 = _mm512_loadu_si512(p1 + pos + 64u);
        __m512i a2 = _mm512_loadu_si512(p2 + pos), b2 = _mm512_loadu_si512(p2 + pos + 64u);
        __m512i a3 = _mm512_loadu_si512(p3 + pos), b3 = _mm512_loadu_si512(p3 + pos + 64u);
        sub_r4_core_512<Z02, Z01, Z23, Forward>(a0, a1, a2, a3, v02, v01, v23);
        sub_r4_core_512<Z02, Z01, Z23, Forward>(b0, b1, b2, b3, v02, v01, v23);
        _mm512_storeu_si512(p0 + pos, a0); _mm512_storeu_si512(p0 + pos + 64u, b0);
        _mm512_storeu_si512(p1 + pos, a1); _mm512_storeu_si512(p1 + pos + 64u, b1);
        _mm512_storeu_si512(p2 + pos, a2); _mm512_storeu_si512(p2 + pos + 64u, b2);
        _mm512_storeu_si512(p3 + pos, a3); _mm512_storeu_si512(p3 + pos + 64u, b3);
    }
    if (pos + 64u <= bytes) {
        __m512i a0 = _mm512_loadu_si512(p0 + pos);
        __m512i a1 = _mm512_loadu_si512(p1 + pos);
        __m512i a2 = _mm512_loadu_si512(p2 + pos);
        __m512i a3 = _mm512_loadu_si512(p3 + pos);
        sub_r4_core_512<Z02, Z01, Z23, Forward>(a0, a1, a2, a3, v02, v01, v23);
        _mm512_storeu_si512(p0 + pos, a0);
        _mm512_storeu_si512(p1 + pos, a1);
        _mm512_storeu_si512(p2 + pos, a2);
        _mm512_storeu_si512(p3 + pos, a3);
    }
}

void avx512_sub_r4_fwd(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                       uint8_t m02, uint8_t m01, uint8_t m23, size_t bytes) noexcept {
    const uint32_t mask = (m02 == 0u ? 4u : 0u) | (m01 == 0u ? 2u : 0u) | (m23 == 0u ? 1u : 0u);
    switch (mask) {
        case 0u: sub_r4_cantor_t<false, false, false, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 1u: sub_r4_cantor_t<false, false, true,  true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 2u: sub_r4_cantor_t<false, true,  false, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 3u: sub_r4_cantor_t<false, true,  true,  true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 4u: sub_r4_cantor_t<true,  false, false, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 5u: sub_r4_cantor_t<true,  false, true,  true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 6u: sub_r4_cantor_t<true,  true,  false, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        default: sub_r4_cantor_t<true,  true,  true,  true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
    }
}

void avx512_sub_r4_inv(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                       uint8_t m02, uint8_t m01, uint8_t m23, size_t bytes) noexcept {
    const uint32_t mask = (m02 == 0u ? 4u : 0u) | (m01 == 0u ? 2u : 0u) | (m23 == 0u ? 1u : 0u);
    switch (mask) {
        case 0u: sub_r4_cantor_t<false, false, false, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 1u: sub_r4_cantor_t<false, false, true,  false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 2u: sub_r4_cantor_t<false, true,  false, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 3u: sub_r4_cantor_t<false, true,  true,  false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 4u: sub_r4_cantor_t<true,  false, false, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 5u: sub_r4_cantor_t<true,  false, true,  false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 6u: sub_r4_cantor_t<true,  true,  false, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        default: sub_r4_cantor_t<true,  true,  true,  false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
    }
}

CHEETAH_NOINLINE void avx512_sub_r4_inv_xor_acc(uint8_t* __restrict acc_base,
                                                const uint8_t* __restrict tmp_base,
                                                size_t row_step,
                                                uint8_t m02, uint8_t m01, uint8_t m23,
                                                size_t bytes) noexcept {
    const __m512i v02 = bc_u8_512(m02);
    const __m512i v01 = bc_u8_512(m01);
    const __m512i v23 = bc_u8_512(m23);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const uint8_t* sp = tmp_base + pos;
        __m512i a0 = _mm512_loadu_si512(sp), b0 = _mm512_loadu_si512(sp + 64u); sp += row_step;
        __m512i a1 = _mm512_loadu_si512(sp), b1 = _mm512_loadu_si512(sp + 64u); sp += row_step;
        __m512i a2 = _mm512_loadu_si512(sp), b2 = _mm512_loadu_si512(sp + 64u); sp += row_step;
        __m512i a3 = _mm512_loadu_si512(sp), b3 = _mm512_loadu_si512(sp + 64u);
        sub_r4_core_512<false, false, false, false>(a0, a1, a2, a3, v02, v01, v23);
        sub_r4_core_512<false, false, false, false>(b0, b1, b2, b3, v02, v01, v23);
        uint8_t* ap = acc_base + pos;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a0));
        _mm512_storeu_si512(ap + 64u, _mm512_xor_si512(_mm512_loadu_si512(ap + 64u), b0)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a1));
        _mm512_storeu_si512(ap + 64u, _mm512_xor_si512(_mm512_loadu_si512(ap + 64u), b1)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a2));
        _mm512_storeu_si512(ap + 64u, _mm512_xor_si512(_mm512_loadu_si512(ap + 64u), b2)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a3));
        _mm512_storeu_si512(ap + 64u, _mm512_xor_si512(_mm512_loadu_si512(ap + 64u), b3));
    }
    if (pos + 64u <= bytes) {
        const uint8_t* sp = tmp_base + pos;
        __m512i a0 = _mm512_loadu_si512(sp); sp += row_step;
        __m512i a1 = _mm512_loadu_si512(sp); sp += row_step;
        __m512i a2 = _mm512_loadu_si512(sp); sp += row_step;
        __m512i a3 = _mm512_loadu_si512(sp);
        sub_r4_core_512<false, false, false, false>(a0, a1, a2, a3, v02, v01, v23);
        uint8_t* ap = acc_base + pos;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a0)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a1)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a2)); ap += row_step;
        _mm512_storeu_si512(ap, _mm512_xor_si512(_mm512_loadu_si512(ap), a3));
        pos += 64u;
    }
    if (pos + 32u <= bytes) {
        const __m256i v02_256 = _mm512_castsi512_si256(v02);
        const __m256i v01_256 = _mm512_castsi512_si256(v01);
        const __m256i v23_256 = _mm512_castsi512_si256(v23);
        const uint8_t* sp = tmp_base + pos;
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += row_step;
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
        b8_inv_256(d0, d1, v01_256);
        b8_inv_256(d2, d3, v23_256);
        b8_inv_256(d0, d2, v02_256);
        b8_inv_256(d1, d3, v02_256);
        uint8_t* ap = acc_base + pos;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d0)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d1)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d2)); ap += row_step;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap)), d3));
    }
}

// Pure-GF(2^8) Radix-2 helpers (zero shuffles!) used by GF(2^16) & GF(2^32) subfield fastpaths.
CHEETAH_NOINLINE void unit_bfly_fwd_512(uint8_t* __restrict x, uint8_t* __restrict y, size_t bytes) noexcept {
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i x0 = _mm512_loadu_si512(x + pos), y0 = _mm512_loadu_si512(y + pos);
        const __m512i x1 = _mm512_loadu_si512(x + pos + 64u), y1 = _mm512_loadu_si512(y + pos + 64u);
        const __m512i x2 = _mm512_loadu_si512(x + pos + 128u), y2 = _mm512_loadu_si512(y + pos + 128u);
        const __m512i x3 = _mm512_loadu_si512(x + pos + 192u), y3 = _mm512_loadu_si512(y + pos + 192u);
        _mm512_storeu_si512(x + pos, _mm512_xor_si512(x0, y0)); _mm512_storeu_si512(y + pos, x0);
        _mm512_storeu_si512(x + pos + 64u, _mm512_xor_si512(x1, y1)); _mm512_storeu_si512(y + pos + 64u, x1);
        _mm512_storeu_si512(x + pos + 128u, _mm512_xor_si512(x2, y2)); _mm512_storeu_si512(y + pos + 128u, x2);
        _mm512_storeu_si512(x + pos + 192u, _mm512_xor_si512(x3, y3)); _mm512_storeu_si512(y + pos + 192u, x3);
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        const __m512i vx = _mm512_loadu_si512(x + pos), vy = _mm512_loadu_si512(y + pos);
        _mm512_storeu_si512(x + pos, _mm512_xor_si512(vx, vy));
        _mm512_storeu_si512(y + pos, vx);
    }
}

CHEETAH_NOINLINE void unit_bfly_inv_512(uint8_t* __restrict x, uint8_t* __restrict y, size_t bytes) noexcept {
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i x0 = _mm512_loadu_si512(x + pos), y0 = _mm512_loadu_si512(y + pos);
        const __m512i x1 = _mm512_loadu_si512(x + pos + 64u), y1 = _mm512_loadu_si512(y + pos + 64u);
        const __m512i x2 = _mm512_loadu_si512(x + pos + 128u), y2 = _mm512_loadu_si512(y + pos + 128u);
        const __m512i x3 = _mm512_loadu_si512(x + pos + 192u), y3 = _mm512_loadu_si512(y + pos + 192u);
        _mm512_storeu_si512(x + pos, y0); _mm512_storeu_si512(y + pos, _mm512_xor_si512(x0, y0));
        _mm512_storeu_si512(x + pos + 64u, y1); _mm512_storeu_si512(y + pos + 64u, _mm512_xor_si512(x1, y1));
        _mm512_storeu_si512(x + pos + 128u, y2); _mm512_storeu_si512(y + pos + 128u, _mm512_xor_si512(x2, y2));
        _mm512_storeu_si512(x + pos + 192u, y3); _mm512_storeu_si512(y + pos + 192u, _mm512_xor_si512(x3, y3));
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        const __m512i vx = _mm512_loadu_si512(x + pos), vy = _mm512_loadu_si512(y + pos);
        _mm512_storeu_si512(x + pos, vy);
        _mm512_storeu_si512(y + pos, _mm512_xor_si512(vx, vy));
    }
}

CHEETAH_NOINLINE void sub_r2_fwd_512(uint8_t* __restrict x, uint8_t* __restrict y,
                                     uint8_t w8, size_t bytes) noexcept {
    const __m512i vw = bc_u8_512(w8);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i y0 = _mm512_loadu_si512(y + pos);
        const __m512i y1 = _mm512_loadu_si512(y + pos + 64u);
        const __m512i y2 = _mm512_loadu_si512(y + pos + 128u);
        const __m512i y3 = _mm512_loadu_si512(y + pos + 192u);
        const __m512i x0 = _mm512_xor_si512(_mm512_loadu_si512(x + pos), gf256_mul_m512(y0, vw));
        const __m512i x1 = _mm512_xor_si512(_mm512_loadu_si512(x + pos + 64u), gf256_mul_m512(y1, vw));
        const __m512i x2 = _mm512_xor_si512(_mm512_loadu_si512(x + pos + 128u), gf256_mul_m512(y2, vw));
        const __m512i x3 = _mm512_xor_si512(_mm512_loadu_si512(x + pos + 192u), gf256_mul_m512(y3, vw));
        _mm512_storeu_si512(x + pos, x0); _mm512_storeu_si512(y + pos, _mm512_xor_si512(x0, y0));
        _mm512_storeu_si512(x + pos + 64u, x1); _mm512_storeu_si512(y + pos + 64u, _mm512_xor_si512(x1, y1));
        _mm512_storeu_si512(x + pos + 128u, x2); _mm512_storeu_si512(y + pos + 128u, _mm512_xor_si512(x2, y2));
        _mm512_storeu_si512(x + pos + 192u, x3); _mm512_storeu_si512(y + pos + 192u, _mm512_xor_si512(x3, y3));
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        const __m512i y0 = _mm512_loadu_si512(y + pos);
        const __m512i x0 = _mm512_xor_si512(_mm512_loadu_si512(x + pos), gf256_mul_m512(y0, vw));
        _mm512_storeu_si512(x + pos, x0);
        _mm512_storeu_si512(y + pos, _mm512_xor_si512(x0, y0));
    }
}

CHEETAH_NOINLINE void sub_r2_inv_512(uint8_t* __restrict x, uint8_t* __restrict y,
                                     uint8_t w8, size_t bytes) noexcept {
    const __m512i vw = bc_u8_512(w8);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i x0 = _mm512_loadu_si512(x + pos);
        const __m512i x1 = _mm512_loadu_si512(x + pos + 64u);
        const __m512i x2 = _mm512_loadu_si512(x + pos + 128u);
        const __m512i x3 = _mm512_loadu_si512(x + pos + 192u);
        const __m512i y0 = _mm512_xor_si512(x0, _mm512_loadu_si512(y + pos));
        const __m512i y1 = _mm512_xor_si512(x1, _mm512_loadu_si512(y + pos + 64u));
        const __m512i y2 = _mm512_xor_si512(x2, _mm512_loadu_si512(y + pos + 128u));
        const __m512i y3 = _mm512_xor_si512(x3, _mm512_loadu_si512(y + pos + 192u));
        _mm512_storeu_si512(y + pos, y0);
        _mm512_storeu_si512(y + pos + 64u, y1);
        _mm512_storeu_si512(y + pos + 128u, y2);
        _mm512_storeu_si512(y + pos + 192u, y3);
        _mm512_storeu_si512(x + pos, _mm512_xor_si512(x0, gf256_mul_m512(y0, vw)));
        _mm512_storeu_si512(x + pos + 64u, _mm512_xor_si512(x1, gf256_mul_m512(y1, vw)));
        _mm512_storeu_si512(x + pos + 128u, _mm512_xor_si512(x2, gf256_mul_m512(y2, vw)));
        _mm512_storeu_si512(x + pos + 192u, _mm512_xor_si512(x3, gf256_mul_m512(y3, vw)));
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        const __m512i x0 = _mm512_loadu_si512(x + pos);
        const __m512i y0 = _mm512_xor_si512(x0, _mm512_loadu_si512(y + pos));
        _mm512_storeu_si512(y + pos, y0);
        _mm512_storeu_si512(x + pos, _mm512_xor_si512(x0, gf256_mul_m512(y0, vw)));
    }
}

CHEETAH_NOINLINE void sub_scale_512(uint8_t* dst, const uint8_t* src, uint8_t w8, size_t bytes) noexcept {
    const __m512i vw = bc_u8_512(w8);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i s0 = _mm512_loadu_si512(src + pos);
        const __m512i s1 = _mm512_loadu_si512(src + pos + 64u);
        const __m512i s2 = _mm512_loadu_si512(src + pos + 128u);
        const __m512i s3 = _mm512_loadu_si512(src + pos + 192u);
        _mm512_storeu_si512(dst + pos, gf256_mul_m512(s0, vw));
        _mm512_storeu_si512(dst + pos + 64u, gf256_mul_m512(s1, vw));
        _mm512_storeu_si512(dst + pos + 128u, gf256_mul_m512(s2, vw));
        _mm512_storeu_si512(dst + pos + 192u, gf256_mul_m512(s3, vw));
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        _mm512_storeu_si512(dst + pos, gf256_mul_m512(_mm512_loadu_si512(src + pos), vw));
    }
}

CHEETAH_NOINLINE void sub_scale_xor_512(uint8_t* __restrict dst, const uint8_t* __restrict src,
                                        uint8_t w8, size_t bytes) noexcept {
    const __m512i vw = bc_u8_512(w8);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        _mm512_storeu_si512(dst + pos, _mm512_xor_si512(_mm512_loadu_si512(dst + pos), gf256_mul_m512(_mm512_loadu_si512(src + pos), vw)));
        _mm512_storeu_si512(dst + pos + 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + pos + 64u), gf256_mul_m512(_mm512_loadu_si512(src + pos + 64u), vw)));
        _mm512_storeu_si512(dst + pos + 128u, _mm512_xor_si512(_mm512_loadu_si512(dst + pos + 128u), gf256_mul_m512(_mm512_loadu_si512(src + pos + 128u), vw)));
        _mm512_storeu_si512(dst + pos + 192u, _mm512_xor_si512(_mm512_loadu_si512(dst + pos + 192u), gf256_mul_m512(_mm512_loadu_si512(src + pos + 192u), vw)));
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        _mm512_storeu_si512(dst + pos, _mm512_xor_si512(_mm512_loadu_si512(dst + pos), gf256_mul_m512(_mm512_loadu_si512(src + pos), vw)));
    }
}

CHEETAH_NOINLINE void sub_xor_scale_inplace_512(uint8_t* __restrict dst, const uint8_t* __restrict xor_src,
                                                uint8_t w8, size_t bytes) noexcept {
    const __m512i vw = bc_u8_512(w8);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        _mm512_storeu_si512(dst + pos, gf256_mul_m512(_mm512_xor_si512(_mm512_loadu_si512(dst + pos), _mm512_loadu_si512(xor_src + pos)), vw));
        _mm512_storeu_si512(dst + pos + 64u, gf256_mul_m512(_mm512_xor_si512(_mm512_loadu_si512(dst + pos + 64u), _mm512_loadu_si512(xor_src + pos + 64u)), vw));
        _mm512_storeu_si512(dst + pos + 128u, gf256_mul_m512(_mm512_xor_si512(_mm512_loadu_si512(dst + pos + 128u), _mm512_loadu_si512(xor_src + pos + 128u)), vw));
        _mm512_storeu_si512(dst + pos + 192u, gf256_mul_m512(_mm512_xor_si512(_mm512_loadu_si512(dst + pos + 192u), _mm512_loadu_si512(xor_src + pos + 192u)), vw));
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        _mm512_storeu_si512(dst + pos, gf256_mul_m512(_mm512_xor_si512(_mm512_loadu_si512(dst + pos), _mm512_loadu_si512(xor_src + pos)), vw));
    }
}

// ============================================================================
// Tier 1: Pure-GF(2^16) Collapsed Stages (128B 512-bit ZMM + 64B EVEX YMM tail)
//   Every 128B packet [32B b0 | 32B b1 | 32B b2 | 32B b3] = two 64B GF(2^16)
//   pairs -> 2x vshufi64x2 (0x44/0xEE) gives 64 GF(2^16) symbols in 2 ZMMs!
// ============================================================================

struct PlanarVec64 {
    __m512i lo;
    __m512i hi;
};

static CHEETAH_FORCE_INLINE PlanarVec64 load_planar16_128B(const uint8_t* p) noexcept {
    const __m512i z01 = _mm512_loadu_si512(p);
    const __m512i z23 = _mm512_loadu_si512(p + 64u);
    return PlanarVec64{
        _mm512_shuffle_i64x2(z01, z23, 0x44),
        _mm512_shuffle_i64x2(z01, z23, 0xEE),
    };
}

static CHEETAH_FORCE_INLINE void store_planar16_128B(uint8_t* p, PlanarVec64 v) noexcept {
    _mm512_storeu_si512(p, _mm512_shuffle_i64x2(v.lo, v.hi, 0x44));
    _mm512_storeu_si512(p + 64u, _mm512_shuffle_i64x2(v.lo, v.hi, 0xEE));
}

static CHEETAH_FORCE_INLINE void store_xor_planar16_128B(uint8_t* p, PlanarVec64 v) noexcept {
    const __m512i w01 = _mm512_shuffle_i64x2(v.lo, v.hi, 0x44);
    const __m512i w23 = _mm512_shuffle_i64x2(v.lo, v.hi, 0xEE);
    _mm512_storeu_si512(p, _mm512_xor_si512(_mm512_loadu_si512(p), w01));
    _mm512_storeu_si512(p + 64u, _mm512_xor_si512(_mm512_loadu_si512(p + 64u), w23));
}

static CHEETAH_FORCE_INLINE PlanarVec64 xor_planar16_64(PlanarVec64 a, PlanarVec64 b) noexcept {
    return PlanarVec64{_mm512_xor_si512(a.lo, b.lo), _mm512_xor_si512(a.hi, b.hi)};
}

static CHEETAH_FORCE_INLINE void mul_xor_planar16_512(
    PlanarVec64& acc, PlanarVec64 y, __m512i vk0, __m512i vk1, __m512i vk2) noexcept {
    const __m512i p0 = gf256_mul_m512(y.lo, vk0);
    const __m512i p1 = gf256_mul_m512(y.hi, vk1);
    const __m512i p2 = gf256_mul_m512(_mm512_xor_si512(y.lo, y.hi), vk2);
    acc.lo = _mm512_ternarylogic_epi32(acc.lo, p0, p1, 0x96);
    acc.hi = _mm512_ternarylogic_epi32(acc.hi, p0, p2, 0x96);
}

static CHEETAH_FORCE_INLINE void mul_xor_planar16_256(
    PlanarVec32& acc, PlanarVec32 y, __m256i vk0, __m256i vk1, __m256i vk2) noexcept {
    const __m256i p0 = gf256_mul_m256(y.lo, vk0);
    const __m256i p1 = gf256_mul_m256(y.hi, vk1);
    const __m256i p2 = gf256_mul_m256(_mm256_xor_si256(y.lo, y.hi), vk2);
    acc.lo = _mm256_ternarylogic_epi32(acc.lo, p0, p1, 0x96);
    acc.hi = _mm256_ternarylogic_epi32(acc.hi, p0, p2, 0x96);
}

template <TwiddleKind Kind>
static CHEETAH_FORCE_INLINE PlanarVec64 tower16_mul_512(
    PlanarVec64 a, __m512i vk0, __m512i vk1, __m512i vk2) noexcept {
    if constexpr (Kind == TwiddleKind::Zero) {
        const __m512i z = _mm512_setzero_si512();
        return PlanarVec64{z, z};
    } else if constexpr (Kind == TwiddleKind::One) {
        return a;
    } else if constexpr (Kind == TwiddleKind::Subfield) {
        return PlanarVec64{gf256_mul_m512(a.lo, vk0), gf256_mul_m512(a.hi, vk0)};
    } else if constexpr (Kind == TwiddleKind::ImaginaryUnitW1) {
        return PlanarVec64{gf256_mul_m512(a.hi, vk1), _mm512_xor_si512(a.lo, a.hi)};
    } else if constexpr (Kind == TwiddleKind::ImaginaryUnitK1) {
        return PlanarVec64{a.hi, gf256_mul_m512(_mm512_xor_si512(a.lo, a.hi), vk2)};
    } else if constexpr (Kind == TwiddleKind::Imaginary) {
        return PlanarVec64{gf256_mul_m512(a.hi, vk1),
                           gf256_mul_m512(_mm512_xor_si512(a.lo, a.hi), vk2)};
    } else if constexpr (Kind == TwiddleKind::DiagonalUnit) {
        return PlanarVec64{_mm512_xor_si512(a.lo, gf256_mul_m512(a.hi, vk1)), a.lo};
    } else if constexpr (Kind == TwiddleKind::DiagonalUnitK1) {
        const __m512i p0 = gf256_mul_m512(a.lo, vk0);
        return PlanarVec64{_mm512_xor_si512(p0, a.hi), p0};
    } else if constexpr (Kind == TwiddleKind::Diagonal) {
        const __m512i p0 = gf256_mul_m512(a.lo, vk0);
        return PlanarVec64{_mm512_xor_si512(p0, gf256_mul_m512(a.hi, vk1)), p0};
    } else if constexpr (Kind == TwiddleKind::UnitK0K1) {
        const __m512i s = _mm512_xor_si512(a.lo, a.hi);
        return PlanarVec64{s, _mm512_xor_si512(a.lo, gf256_mul_m512(s, vk2))};
    } else if constexpr (Kind == TwiddleKind::UnitK1K2) {
        const __m512i p0 = gf256_mul_m512(a.lo, vk0);
        const __m512i c0 = _mm512_xor_si512(p0, a.hi);
        return PlanarVec64{c0, _mm512_xor_si512(c0, a.lo)};
    } else if constexpr (Kind == TwiddleKind::UnitK0) {
        const __m512i s = _mm512_xor_si512(a.lo, a.hi);
        return PlanarVec64{_mm512_xor_si512(a.lo, gf256_mul_m512(a.hi, vk1)),
                           _mm512_xor_si512(a.lo, gf256_mul_m512(s, vk2))};
    } else if constexpr (Kind == TwiddleKind::UnitK1) {
        const __m512i s = _mm512_xor_si512(a.lo, a.hi);
        const __m512i p0 = gf256_mul_m512(a.lo, vk0);
        return PlanarVec64{_mm512_xor_si512(p0, a.hi), _mm512_xor_si512(p0, gf256_mul_m512(s, vk2))};
    } else if constexpr (Kind == TwiddleKind::UnitK2) {
        const __m512i s = _mm512_xor_si512(a.lo, a.hi);
        const __m512i p0 = gf256_mul_m512(a.lo, vk0);
        return PlanarVec64{_mm512_xor_si512(p0, gf256_mul_m512(a.hi, vk1)), _mm512_xor_si512(p0, s)};
    } else {
        const __m512i p0 = gf256_mul_m512(a.lo, vk0);
        const __m512i p1 = gf256_mul_m512(a.hi, vk1);
        const __m512i p2 = gf256_mul_m512(_mm512_xor_si512(a.lo, a.hi), vk2);
        return PlanarVec64{_mm512_xor_si512(p0, p1), _mm512_xor_si512(p0, p2)};
    }
}

template <TwiddleKind Kind>
static CHEETAH_FORCE_INLINE void tower16_bfly_fwd_512(
    PlanarVec64& x, PlanarVec64& y, __m512i vk0, __m512i vk1, __m512i vk2) noexcept {
    if constexpr (Kind == TwiddleKind::General) {
        mul_xor_planar16_512(x, y, vk0, vk1, vk2);
        y = xor_planar16_64(x, y);
    } else {
        const PlanarVec64 yw = tower16_mul_512<Kind>(y, vk0, vk1, vk2);
        x = xor_planar16_64(x, yw);
        y = xor_planar16_64(x, y);
    }
}

template <TwiddleKind Kind>
static CHEETAH_FORCE_INLINE void tower16_bfly_inv_512(
    PlanarVec64& x, PlanarVec64& y, __m512i vk0, __m512i vk1, __m512i vk2) noexcept {
    y = xor_planar16_64(x, y);
    if constexpr (Kind == TwiddleKind::General) {
        mul_xor_planar16_512(x, y, vk0, vk1, vk2);
    } else {
        const PlanarVec64 yw = tower16_mul_512<Kind>(y, vk0, vk1, vk2);
        x = xor_planar16_64(x, yw);
    }
}

template <TwiddleKind Kind>
CHEETAH_NOINLINE void tower16_scale_k(uint8_t* dst, const uint8_t* src,
                                      TowerTwiddle tw, size_t bytes) noexcept {
    const __m512i vk0 = bc_u8_512(tw.k0);
    const __m512i vk1 = bc_u8_512(tw.k1);
    const __m512i vk2 = bc_u8_512(tw.k2);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const PlanarVec64 in = load_planar16_128B(src + pos);
        store_planar16_128B(dst + pos, tower16_mul_512<Kind>(in, vk0, vk1, vk2));
    }
    if (pos + 64u <= bytes) {
        const auto* sp = reinterpret_cast<const __m256i*>(src + pos);
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const PlanarVec32 out = tower_mul_twiddle_vec<Kind>(
            PlanarVec32{_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1)},
            _mm512_castsi512_si256(vk0), _mm512_castsi512_si256(vk1), _mm512_castsi512_si256(vk2));
        _mm256_storeu_si256(dp, out.lo);
        _mm256_storeu_si256(dp + 1, out.hi);
    }
}

void tower16_scale_mem(uint8_t* dst, const uint8_t* src, const TowerTwiddle& tw, size_t bytes) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: std::memset(dst, 0, bytes); return;
        case TwiddleKind::One: avx512_copy_mem(dst, src, bytes); return;
        case TwiddleKind::Subfield: sub_scale_512(dst, src, tw.k0, bytes); return;
        case TwiddleKind::ImaginaryUnitW1: tower16_scale_k<TwiddleKind::ImaginaryUnitW1>(dst, src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower16_scale_k<TwiddleKind::ImaginaryUnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::Imaginary: tower16_scale_k<TwiddleKind::Imaginary>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower16_scale_k<TwiddleKind::DiagonalUnit>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower16_scale_k<TwiddleKind::DiagonalUnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::Diagonal: tower16_scale_k<TwiddleKind::Diagonal>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower16_scale_k<TwiddleKind::UnitK0K1>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower16_scale_k<TwiddleKind::UnitK1K2>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0: tower16_scale_k<TwiddleKind::UnitK0>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1: tower16_scale_k<TwiddleKind::UnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK2: tower16_scale_k<TwiddleKind::UnitK2>(dst, src, tw, bytes); return;
        case TwiddleKind::General:
        default: tower16_scale_k<TwiddleKind::General>(dst, src, tw, bytes); return;
    }
}

template <TwiddleKind Kind>
CHEETAH_NOINLINE void tower16_scale_xor_k(uint8_t* __restrict dst, const uint8_t* __restrict src,
                                          TowerTwiddle tw, size_t bytes) noexcept {
    const __m512i vk0 = bc_u8_512(tw.k0);
    const __m512i vk1 = bc_u8_512(tw.k1);
    const __m512i vk2 = bc_u8_512(tw.k2);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const PlanarVec64 prod = tower16_mul_512<Kind>(load_planar16_128B(src + pos), vk0, vk1, vk2);
        store_xor_planar16_128B(dst + pos, prod);
    }
    if (pos + 64u <= bytes) {
        const auto* sp = reinterpret_cast<const __m256i*>(src + pos);
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const PlanarVec32 prod = tower_mul_twiddle_vec<Kind>(
            PlanarVec32{_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1)},
            _mm512_castsi512_si256(vk0), _mm512_castsi512_si256(vk1), _mm512_castsi512_si256(vk2));
        _mm256_storeu_si256(dp, _mm256_xor_si256(_mm256_loadu_si256(dp), prod.lo));
        _mm256_storeu_si256(dp + 1, _mm256_xor_si256(_mm256_loadu_si256(dp + 1), prod.hi));
    }
}

void tower16_scale_xor_mem(uint8_t* dst, const uint8_t* src, const TowerTwiddle& tw, size_t bytes) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: return;
        case TwiddleKind::One: avx512_xor_mem(dst, src, bytes); return;
        case TwiddleKind::Subfield: sub_scale_xor_512(dst, src, tw.k0, bytes); return;
        case TwiddleKind::ImaginaryUnitW1: tower16_scale_xor_k<TwiddleKind::ImaginaryUnitW1>(dst, src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower16_scale_xor_k<TwiddleKind::ImaginaryUnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::Imaginary: tower16_scale_xor_k<TwiddleKind::Imaginary>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower16_scale_xor_k<TwiddleKind::DiagonalUnit>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower16_scale_xor_k<TwiddleKind::DiagonalUnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::Diagonal: tower16_scale_xor_k<TwiddleKind::Diagonal>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower16_scale_xor_k<TwiddleKind::UnitK0K1>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower16_scale_xor_k<TwiddleKind::UnitK1K2>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0: tower16_scale_xor_k<TwiddleKind::UnitK0>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1: tower16_scale_xor_k<TwiddleKind::UnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK2: tower16_scale_xor_k<TwiddleKind::UnitK2>(dst, src, tw, bytes); return;
        case TwiddleKind::General:
        default: tower16_scale_xor_k<TwiddleKind::General>(dst, src, tw, bytes); return;
    }
}

template <TwiddleKind Kind>
CHEETAH_NOINLINE void tower16_xor_scale_inplace_k(uint8_t* __restrict dst, const uint8_t* __restrict xor_src,
                                                  TowerTwiddle tw, size_t bytes) noexcept {
    const __m512i vk0 = bc_u8_512(tw.k0);
    const __m512i vk1 = bc_u8_512(tw.k1);
    const __m512i vk2 = bc_u8_512(tw.k2);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const __m512i z01 = _mm512_xor_si512(_mm512_loadu_si512(dst + pos), _mm512_loadu_si512(xor_src + pos));
        const __m512i z23 = _mm512_xor_si512(_mm512_loadu_si512(dst + pos + 64u), _mm512_loadu_si512(xor_src + pos + 64u));
        const PlanarVec64 in{_mm512_shuffle_i64x2(z01, z23, 0x44), _mm512_shuffle_i64x2(z01, z23, 0xEE)};
        store_planar16_128B(dst + pos, tower16_mul_512<Kind>(in, vk0, vk1, vk2));
    }
    if (pos + 64u <= bytes) {
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const auto* sp = reinterpret_cast<const __m256i*>(xor_src + pos);
        const PlanarVec32 in{
            _mm256_xor_si256(_mm256_loadu_si256(dp), _mm256_loadu_si256(sp)),
            _mm256_xor_si256(_mm256_loadu_si256(dp + 1), _mm256_loadu_si256(sp + 1))};
        const PlanarVec32 out = tower_mul_twiddle_vec<Kind>(
            in, _mm512_castsi512_si256(vk0), _mm512_castsi512_si256(vk1), _mm512_castsi512_si256(vk2));
        _mm256_storeu_si256(dp, out.lo);
        _mm256_storeu_si256(dp + 1, out.hi);
    }
}

void tower16_xor_scale_inplace_mem(uint8_t* dst, const uint8_t* xor_src,
                                   const TowerTwiddle& tw, size_t bytes) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: std::memset(dst, 0, bytes); return;
        case TwiddleKind::One: avx512_xor_mem(dst, xor_src, bytes); return;
        case TwiddleKind::Subfield: sub_xor_scale_inplace_512(dst, xor_src, tw.k0, bytes); return;
        case TwiddleKind::ImaginaryUnitW1: tower16_xor_scale_inplace_k<TwiddleKind::ImaginaryUnitW1>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower16_xor_scale_inplace_k<TwiddleKind::ImaginaryUnitK1>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::Imaginary: tower16_xor_scale_inplace_k<TwiddleKind::Imaginary>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower16_xor_scale_inplace_k<TwiddleKind::DiagonalUnit>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower16_xor_scale_inplace_k<TwiddleKind::DiagonalUnitK1>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::Diagonal: tower16_xor_scale_inplace_k<TwiddleKind::Diagonal>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower16_xor_scale_inplace_k<TwiddleKind::UnitK0K1>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower16_xor_scale_inplace_k<TwiddleKind::UnitK1K2>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::UnitK0: tower16_xor_scale_inplace_k<TwiddleKind::UnitK0>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::UnitK1: tower16_xor_scale_inplace_k<TwiddleKind::UnitK1>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::UnitK2: tower16_xor_scale_inplace_k<TwiddleKind::UnitK2>(dst, xor_src, tw, bytes); return;
        case TwiddleKind::General:
        default: tower16_xor_scale_inplace_k<TwiddleKind::General>(dst, xor_src, tw, bytes); return;
    }
}

template <TwiddleKind Kind, bool Forward>
CHEETAH_NOINLINE void tower16_r2_k(uint8_t* __restrict x, uint8_t* __restrict y,
                                   TowerTwiddle tw, size_t bytes) noexcept {
    const __m512i vk0 = bc_u8_512(tw.k0);
    const __m512i vk1 = bc_u8_512(tw.k1);
    const __m512i vk2 = bc_u8_512(tw.k2);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        PlanarVec64 vx0 = load_planar16_128B(x + pos);
        PlanarVec64 vy0 = load_planar16_128B(y + pos);
        PlanarVec64 vx1 = load_planar16_128B(x + pos + 128u);
        PlanarVec64 vy1 = load_planar16_128B(y + pos + 128u);
        if constexpr (Forward) {
            tower16_bfly_fwd_512<Kind>(vx0, vy0, vk0, vk1, vk2);
            tower16_bfly_fwd_512<Kind>(vx1, vy1, vk0, vk1, vk2);
        } else {
            tower16_bfly_inv_512<Kind>(vx0, vy0, vk0, vk1, vk2);
            tower16_bfly_inv_512<Kind>(vx1, vy1, vk0, vk1, vk2);
        }
        store_planar16_128B(x + pos, vx0); store_planar16_128B(y + pos, vy0);
        store_planar16_128B(x + pos + 128u, vx1); store_planar16_128B(y + pos + 128u, vy1);
    }
    if (pos + 128u <= bytes) {
        PlanarVec64 vx = load_planar16_128B(x + pos);
        PlanarVec64 vy = load_planar16_128B(y + pos);
        if constexpr (Forward) tower16_bfly_fwd_512<Kind>(vx, vy, vk0, vk1, vk2);
        else tower16_bfly_inv_512<Kind>(vx, vy, vk0, vk1, vk2);
        store_planar16_128B(x + pos, vx);
        store_planar16_128B(y + pos, vy);
        pos += 128u;
    }
    if (pos + 64u <= bytes) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        PlanarVec32 vx{_mm256_loadu_si256(xp), _mm256_loadu_si256(xp + 1)};
        PlanarVec32 vy{_mm256_loadu_si256(yp), _mm256_loadu_si256(yp + 1)};
        if constexpr (Forward) {
            tower_butterfly_fwd_vec<Kind>(
                vx, vy, _mm512_castsi512_si256(vk0), _mm512_castsi512_si256(vk1), _mm512_castsi512_si256(vk2));
        } else {
            tower_butterfly_inv_vec<Kind>(
                vx, vy, _mm512_castsi512_si256(vk0), _mm512_castsi512_si256(vk1), _mm512_castsi512_si256(vk2));
        }
        _mm256_storeu_si256(xp, vx.lo); _mm256_storeu_si256(xp + 1, vx.hi);
        _mm256_storeu_si256(yp, vy.lo); _mm256_storeu_si256(yp + 1, vy.hi);
    }
}

void avx512_tower16_r2_fwd(uint8_t* x, uint8_t* y, const TowerTwiddle& tw, size_t bytes) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: avx512_xor_mem(y, x, bytes); return;
        case TwiddleKind::One: unit_bfly_fwd_512(x, y, bytes); return;
        case TwiddleKind::Subfield: sub_r2_fwd_512(x, y, tw.k0, bytes); return;
        case TwiddleKind::ImaginaryUnitW1: tower16_r2_k<TwiddleKind::ImaginaryUnitW1, true>(x, y, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower16_r2_k<TwiddleKind::ImaginaryUnitK1, true>(x, y, tw, bytes); return;
        case TwiddleKind::Imaginary: tower16_r2_k<TwiddleKind::Imaginary, true>(x, y, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower16_r2_k<TwiddleKind::DiagonalUnit, true>(x, y, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower16_r2_k<TwiddleKind::DiagonalUnitK1, true>(x, y, tw, bytes); return;
        case TwiddleKind::Diagonal: tower16_r2_k<TwiddleKind::Diagonal, true>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower16_r2_k<TwiddleKind::UnitK0K1, true>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower16_r2_k<TwiddleKind::UnitK1K2, true>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK0: tower16_r2_k<TwiddleKind::UnitK0, true>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK1: tower16_r2_k<TwiddleKind::UnitK1, true>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK2: tower16_r2_k<TwiddleKind::UnitK2, true>(x, y, tw, bytes); return;
        case TwiddleKind::General:
        default: tower16_r2_k<TwiddleKind::General, true>(x, y, tw, bytes); return;
    }
}

void avx512_tower16_r2_inv(uint8_t* x, uint8_t* y, const TowerTwiddle& tw, size_t bytes) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: avx512_xor_mem(y, x, bytes); return;
        case TwiddleKind::One: unit_bfly_inv_512(x, y, bytes); return;
        case TwiddleKind::Subfield: sub_r2_inv_512(x, y, tw.k0, bytes); return;
        case TwiddleKind::ImaginaryUnitW1: tower16_r2_k<TwiddleKind::ImaginaryUnitW1, false>(x, y, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower16_r2_k<TwiddleKind::ImaginaryUnitK1, false>(x, y, tw, bytes); return;
        case TwiddleKind::Imaginary: tower16_r2_k<TwiddleKind::Imaginary, false>(x, y, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower16_r2_k<TwiddleKind::DiagonalUnit, false>(x, y, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower16_r2_k<TwiddleKind::DiagonalUnitK1, false>(x, y, tw, bytes); return;
        case TwiddleKind::Diagonal: tower16_r2_k<TwiddleKind::Diagonal, false>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower16_r2_k<TwiddleKind::UnitK0K1, false>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower16_r2_k<TwiddleKind::UnitK1K2, false>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK0: tower16_r2_k<TwiddleKind::UnitK0, false>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK1: tower16_r2_k<TwiddleKind::UnitK1, false>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK2: tower16_r2_k<TwiddleKind::UnitK2, false>(x, y, tw, bytes); return;
        case TwiddleKind::General:
        default: tower16_r2_k<TwiddleKind::General, false>(x, y, tw, bytes); return;
    }
}

void avx512_tower16_r2_fwd_lo_only(uint8_t* x, const uint8_t* y,
                                   const TowerTwiddle& tw, size_t bytes) noexcept {
    tower16_scale_xor_mem(x, y, tw, bytes);
}

CHEETAH_NOINLINE void sub_r2_inv_zero_hi_512(uint8_t* __restrict x, uint8_t* __restrict y,
                                             uint8_t w8, size_t bytes) noexcept {
    const __m512i vw = bc_u8_512(static_cast<uint8_t>(1u ^ w8));
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i v0 = _mm512_loadu_si512(x + pos);
        const __m512i v1 = _mm512_loadu_si512(x + pos + 64u);
        const __m512i v2 = _mm512_loadu_si512(x + pos + 128u);
        const __m512i v3 = _mm512_loadu_si512(x + pos + 192u);
        _mm512_storeu_si512(y + pos, v0);
        _mm512_storeu_si512(y + pos + 64u, v1);
        _mm512_storeu_si512(y + pos + 128u, v2);
        _mm512_storeu_si512(y + pos + 192u, v3);
        _mm512_storeu_si512(x + pos, gf256_mul_m512(v0, vw));
        _mm512_storeu_si512(x + pos + 64u, gf256_mul_m512(v1, vw));
        _mm512_storeu_si512(x + pos + 128u, gf256_mul_m512(v2, vw));
        _mm512_storeu_si512(x + pos + 192u, gf256_mul_m512(v3, vw));
    }
    for (; pos + 64u <= bytes; pos += 64u) {
        const __m512i v0 = _mm512_loadu_si512(x + pos);
        _mm512_storeu_si512(y + pos, v0);
        _mm512_storeu_si512(x + pos, gf256_mul_m512(v0, vw));
    }
}

CHEETAH_NOINLINE void tower16_r2_inv_zero_hi_gen(uint8_t* __restrict x, uint8_t* __restrict y,
                                                 TowerTwiddle tw_1m, size_t bytes) noexcept {
    const __m512i vk0 = bc_u8_512(tw_1m.k0);
    const __m512i vk1 = bc_u8_512(tw_1m.k1);
    const __m512i vk2 = bc_u8_512(tw_1m.k2);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const __m512i z01 = _mm512_loadu_si512(x + pos);
        const __m512i z23 = _mm512_loadu_si512(x + pos + 64u);
        _mm512_storeu_si512(y + pos, z01);
        _mm512_storeu_si512(y + pos + 64u, z23);
        const PlanarVec64 vx{_mm512_shuffle_i64x2(z01, z23, 0x44),
                             _mm512_shuffle_i64x2(z01, z23, 0xEE)};
        store_planar16_128B(x + pos, tower16_mul_512<TwiddleKind::General>(vx, vk0, vk1, vk2));
    }
    if (pos + 64u <= bytes) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const PlanarVec32 vx{_mm256_loadu_si256(xp), _mm256_loadu_si256(xp + 1)};
        _mm256_storeu_si256(yp, vx.lo);
        _mm256_storeu_si256(yp + 1, vx.hi);
        const PlanarVec32 out = tower_mul_twiddle_vec<TwiddleKind::General>(
            vx, _mm512_castsi512_si256(vk0), _mm512_castsi512_si256(vk1), _mm512_castsi512_si256(vk2));
        _mm256_storeu_si256(xp, out.lo);
        _mm256_storeu_si256(xp + 1, out.hi);
    }
}

void avx512_tower16_r2_inv_zero_hi(uint8_t* x, uint8_t* y,
                                   const TowerTwiddle& tw, uint8_t /*alpha*/, size_t bytes) noexcept {
    if (tw.kind == TwiddleKind::Zero) {
        avx512_copy_mem(y, x, bytes);
        return;
    }
    if (tw.kind == TwiddleKind::One) {
        avx512_copy_mem(y, x, bytes);
        std::memset(x, 0, bytes);
        return;
    }
    if (tw.kind == TwiddleKind::Subfield) {
        sub_r2_inv_zero_hi_512(x, y, tw.k0, bytes);
        return;
    }
    const TowerTwiddle tw_1m{static_cast<uint8_t>(tw.k0 ^ 1u), tw.k1,
                             static_cast<uint8_t>(tw.k2 ^ 1u), TwiddleKind::General};
    tower16_r2_inv_zero_hi_gen(x, y, tw_1m, bytes);
}

CHEETAH_NOINLINE void avx512_tower16_r2_fwd_oop(uint8_t* __restrict dx, uint8_t* __restrict dy,
                                                const uint8_t* __restrict sx, const uint8_t* __restrict sy,
                                                const TowerTwiddle& tw, size_t bytes) noexcept {
    if (tw.kind == TwiddleKind::Zero) {
        size_t pos = 0u;
        for (; pos + 128u <= bytes; pos += 128u) {
            const __m512i x0 = _mm512_loadu_si512(sx + pos), x1 = _mm512_loadu_si512(sx + pos + 64u);
            _mm512_storeu_si512(dx + pos, x0);
            _mm512_storeu_si512(dx + pos + 64u, x1);
            _mm512_storeu_si512(dy + pos, _mm512_xor_si512(x0, _mm512_loadu_si512(sy + pos)));
            _mm512_storeu_si512(dy + pos + 64u, _mm512_xor_si512(x1, _mm512_loadu_si512(sy + pos + 64u)));
        }
        if (pos + 64u <= bytes) {
            const __m512i x0 = _mm512_loadu_si512(sx + pos);
            _mm512_storeu_si512(dx + pos, x0);
            _mm512_storeu_si512(dy + pos, _mm512_xor_si512(x0, _mm512_loadu_si512(sy + pos)));
        }
        return;
    }
    if (tw.kind == TwiddleKind::One) {
        size_t pos = 0u;
        for (; pos + 128u <= bytes; pos += 128u) {
            const __m512i x0 = _mm512_loadu_si512(sx + pos), x1 = _mm512_loadu_si512(sx + pos + 64u);
            _mm512_storeu_si512(dx + pos, _mm512_xor_si512(x0, _mm512_loadu_si512(sy + pos)));
            _mm512_storeu_si512(dx + pos + 64u, _mm512_xor_si512(x1, _mm512_loadu_si512(sy + pos + 64u)));
            _mm512_storeu_si512(dy + pos, x0);
            _mm512_storeu_si512(dy + pos + 64u, x1);
        }
        if (pos + 64u <= bytes) {
            const __m512i x0 = _mm512_loadu_si512(sx + pos);
            _mm512_storeu_si512(dx + pos, _mm512_xor_si512(x0, _mm512_loadu_si512(sy + pos)));
            _mm512_storeu_si512(dy + pos, x0);
        }
        return;
    }
    if (tw.kind == TwiddleKind::Subfield) {
        const __m512i vw = bc_u8_512(tw.k0);
        size_t pos = 0u;
        for (; pos + 128u <= bytes; pos += 128u) {
            const __m512i y0 = _mm512_loadu_si512(sy + pos), y1 = _mm512_loadu_si512(sy + pos + 64u);
            const __m512i x0 = _mm512_xor_si512(_mm512_loadu_si512(sx + pos), gf256_mul_m512(y0, vw));
            const __m512i x1 = _mm512_xor_si512(_mm512_loadu_si512(sx + pos + 64u), gf256_mul_m512(y1, vw));
            _mm512_storeu_si512(dx + pos, x0); _mm512_storeu_si512(dy + pos, _mm512_xor_si512(x0, y0));
            _mm512_storeu_si512(dx + pos + 64u, x1); _mm512_storeu_si512(dy + pos + 64u, _mm512_xor_si512(x1, y1));
        }
        if (pos + 64u <= bytes) {
            const __m512i y0 = _mm512_loadu_si512(sy + pos);
            const __m512i x0 = _mm512_xor_si512(_mm512_loadu_si512(sx + pos), gf256_mul_m512(y0, vw));
            _mm512_storeu_si512(dx + pos, x0);
            _mm512_storeu_si512(dy + pos, _mm512_xor_si512(x0, y0));
        }
        return;
    }
    const __m512i vk0 = bc_u8_512(tw.k0);
    const __m512i vk1 = bc_u8_512(tw.k1);
    const __m512i vk2 = bc_u8_512(tw.k2);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        PlanarVec64 vx = load_planar16_128B(sx + pos);
        PlanarVec64 vy = load_planar16_128B(sy + pos);
        tower16_bfly_fwd_512<TwiddleKind::General>(vx, vy, vk0, vk1, vk2);
        store_planar16_128B(dx + pos, vx);
        store_planar16_128B(dy + pos, vy);
    }
    if (pos + 64u <= bytes) {
        const auto* sxp = reinterpret_cast<const __m256i*>(sx + pos);
        const auto* syp = reinterpret_cast<const __m256i*>(sy + pos);
        auto* dxp = reinterpret_cast<__m256i*>(dx + pos);
        auto* dyp = reinterpret_cast<__m256i*>(dy + pos);
        PlanarVec32 vx{_mm256_loadu_si256(sxp), _mm256_loadu_si256(sxp + 1)};
        PlanarVec32 vy{_mm256_loadu_si256(syp), _mm256_loadu_si256(syp + 1)};
        tower_butterfly_fwd_vec<TwiddleKind::General>(
            vx, vy, _mm512_castsi512_si256(vk0), _mm512_castsi512_si256(vk1), _mm512_castsi512_si256(vk2));
        _mm256_storeu_si256(dxp, vx.lo); _mm256_storeu_si256(dxp + 1, vx.hi);
        _mm256_storeu_si256(dyp, vy.lo); _mm256_storeu_si256(dyp + 1, vy.hi);
    }
}

CHEETAH_NOINLINE void avx512_tower16_r2_inv_xor_acc(uint8_t* __restrict ax, uint8_t* __restrict ay,
                                                    const uint8_t* __restrict tx, const uint8_t* __restrict ty,
                                                    const TowerTwiddle& tw, size_t bytes) noexcept {
    if (tw.kind == TwiddleKind::Zero || tw.kind == TwiddleKind::One || tw.kind == TwiddleKind::Subfield) {
        const __m512i vw = bc_u8_512(tw.k0);
        size_t pos = 0u;
        for (; pos + 128u <= bytes; pos += 128u) {
            const __m512i x0 = _mm512_loadu_si512(tx + pos), x1 = _mm512_loadu_si512(tx + pos + 64u);
            const __m512i y0 = _mm512_xor_si512(x0, _mm512_loadu_si512(ty + pos));
            const __m512i y1 = _mm512_xor_si512(x1, _mm512_loadu_si512(ty + pos + 64u));
            _mm512_storeu_si512(ax + pos, _mm512_ternarylogic_epi32(
                _mm512_loadu_si512(ax + pos), x0, gf256_mul_m512(y0, vw), 0x96));
            _mm512_storeu_si512(ax + pos + 64u, _mm512_ternarylogic_epi32(
                _mm512_loadu_si512(ax + pos + 64u), x1, gf256_mul_m512(y1, vw), 0x96));
            _mm512_storeu_si512(ay + pos, _mm512_xor_si512(_mm512_loadu_si512(ay + pos), y0));
            _mm512_storeu_si512(ay + pos + 64u, _mm512_xor_si512(_mm512_loadu_si512(ay + pos + 64u), y1));
        }
        if (pos + 64u <= bytes) {
            const __m512i x0 = _mm512_loadu_si512(tx + pos);
            const __m512i y0 = _mm512_xor_si512(x0, _mm512_loadu_si512(ty + pos));
            _mm512_storeu_si512(ax + pos, _mm512_ternarylogic_epi32(
                _mm512_loadu_si512(ax + pos), x0, gf256_mul_m512(y0, vw), 0x96));
            _mm512_storeu_si512(ay + pos, _mm512_xor_si512(_mm512_loadu_si512(ay + pos), y0));
        }
        return;
    }
    const __m512i vk0 = bc_u8_512(tw.k0);
    const __m512i vk1 = bc_u8_512(tw.k1);
    const __m512i vk2 = bc_u8_512(tw.k2);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        PlanarVec64 vx = load_planar16_128B(tx + pos);
        PlanarVec64 vy = load_planar16_128B(ty + pos);
        tower16_bfly_inv_512<TwiddleKind::General>(vx, vy, vk0, vk1, vk2);
        store_xor_planar16_128B(ax + pos, vx);
        store_xor_planar16_128B(ay + pos, vy);
    }
    if (pos + 64u <= bytes) {
        const auto* txp = reinterpret_cast<const __m256i*>(tx + pos);
        const auto* typ = reinterpret_cast<const __m256i*>(ty + pos);
        auto* axp = reinterpret_cast<__m256i*>(ax + pos);
        auto* ayp = reinterpret_cast<__m256i*>(ay + pos);
        PlanarVec32 vx{_mm256_loadu_si256(txp), _mm256_loadu_si256(txp + 1)};
        PlanarVec32 vy{_mm256_loadu_si256(typ), _mm256_loadu_si256(typ + 1)};
        tower_butterfly_inv_vec<TwiddleKind::General>(
            vx, vy, _mm512_castsi512_si256(vk0), _mm512_castsi512_si256(vk1), _mm512_castsi512_si256(vk2));
        _mm256_storeu_si256(axp, _mm256_xor_si256(_mm256_loadu_si256(axp), vx.lo));
        _mm256_storeu_si256(axp + 1, _mm256_xor_si256(_mm256_loadu_si256(axp + 1), vx.hi));
        _mm256_storeu_si256(ayp, _mm256_xor_si256(_mm256_loadu_si256(ayp), vy.lo));
        _mm256_storeu_si256(ayp + 1, _mm256_xor_si256(_mm256_loadu_si256(ayp + 1), vy.hi));
    }
}

// Fused GF(2^16) Radix-4 Cantor (all 9 twiddle ZMMs hoisted outside loop -> 21/32 ZMMs, 0 spills!).
template <bool Z02, bool Sub02, bool Forward>
static CHEETAH_FORCE_INLINE void tower16_r4_core_512(
    PlanarVec64& a0, PlanarVec64& a1, PlanarVec64& a2, PlanarVec64& a3,
    __m512i w02_0, __m512i w02_1, __m512i w02_2,
    __m512i w01_0, __m512i w01_1, __m512i w01_2,
    __m512i w23_0, __m512i w23_1, __m512i w23_2) noexcept {
    if constexpr (Forward) {
        if constexpr (Z02) {
            a2 = xor_planar16_64(a2, a0);
            a3 = xor_planar16_64(a3, a1);
        } else if constexpr (Sub02) {
            a0.lo = _mm512_xor_si512(a0.lo, gf256_mul_m512(a2.lo, w02_0));
            a0.hi = _mm512_xor_si512(a0.hi, gf256_mul_m512(a2.hi, w02_0));
            a2 = xor_planar16_64(a2, a0);
            a1.lo = _mm512_xor_si512(a1.lo, gf256_mul_m512(a3.lo, w02_0));
            a1.hi = _mm512_xor_si512(a1.hi, gf256_mul_m512(a3.hi, w02_0));
            a3 = xor_planar16_64(a3, a1);
        } else {
            mul_xor_planar16_512(a0, a2, w02_0, w02_1, w02_2);
            mul_xor_planar16_512(a1, a3, w02_0, w02_1, w02_2);
            a2 = xor_planar16_64(a2, a0);
            a3 = xor_planar16_64(a3, a1);
        }
        mul_xor_planar16_512(a0, a1, w01_0, w01_1, w01_2);
        a1 = xor_planar16_64(a1, a0);
        mul_xor_planar16_512(a2, a3, w23_0, w23_1, w23_2);
        a3 = xor_planar16_64(a3, a2);
    } else {
        a1 = xor_planar16_64(a1, a0);
        mul_xor_planar16_512(a0, a1, w01_0, w01_1, w01_2);
        a3 = xor_planar16_64(a3, a2);
        mul_xor_planar16_512(a2, a3, w23_0, w23_1, w23_2);
        a2 = xor_planar16_64(a2, a0);
        a3 = xor_planar16_64(a3, a1);
        if constexpr (Z02) {
        } else if constexpr (Sub02) {
            a0.lo = _mm512_xor_si512(a0.lo, gf256_mul_m512(a2.lo, w02_0));
            a0.hi = _mm512_xor_si512(a0.hi, gf256_mul_m512(a2.hi, w02_0));
            a1.lo = _mm512_xor_si512(a1.lo, gf256_mul_m512(a3.lo, w02_0));
            a1.hi = _mm512_xor_si512(a1.hi, gf256_mul_m512(a3.hi, w02_0));
        } else {
            mul_xor_planar16_512(a0, a2, w02_0, w02_1, w02_2);
            mul_xor_planar16_512(a1, a3, w02_0, w02_1, w02_2);
        }
    }
}

template <bool Z02, bool Sub02, bool Forward>
static CHEETAH_FORCE_INLINE void tower16_r4_core_256(
    PlanarVec32& a0, PlanarVec32& a1, PlanarVec32& a2, PlanarVec32& a3,
    __m256i w02_0, __m256i w02_1, __m256i w02_2,
    __m256i w01_0, __m256i w01_1, __m256i w01_2,
    __m256i w23_0, __m256i w23_1, __m256i w23_2) noexcept {
    if constexpr (Forward) {
        if constexpr (Z02) {
            a2 = tower_xor_vec(a2, a0);
            a3 = tower_xor_vec(a3, a1);
        } else if constexpr (Sub02) {
            a0.lo = _mm256_xor_si256(a0.lo, gf256_mul_m256(a2.lo, w02_0));
            a0.hi = _mm256_xor_si256(a0.hi, gf256_mul_m256(a2.hi, w02_0));
            a2 = tower_xor_vec(a2, a0);
            a1.lo = _mm256_xor_si256(a1.lo, gf256_mul_m256(a3.lo, w02_0));
            a1.hi = _mm256_xor_si256(a1.hi, gf256_mul_m256(a3.hi, w02_0));
            a3 = tower_xor_vec(a3, a1);
        } else {
            mul_xor_planar16_256(a0, a2, w02_0, w02_1, w02_2);
            mul_xor_planar16_256(a1, a3, w02_0, w02_1, w02_2);
            a2 = tower_xor_vec(a2, a0);
            a3 = tower_xor_vec(a3, a1);
        }
        mul_xor_planar16_256(a0, a1, w01_0, w01_1, w01_2);
        a1 = tower_xor_vec(a1, a0);
        mul_xor_planar16_256(a2, a3, w23_0, w23_1, w23_2);
        a3 = tower_xor_vec(a3, a2);
    } else {
        a1 = tower_xor_vec(a1, a0);
        mul_xor_planar16_256(a0, a1, w01_0, w01_1, w01_2);
        a3 = tower_xor_vec(a3, a2);
        mul_xor_planar16_256(a2, a3, w23_0, w23_1, w23_2);
        a2 = tower_xor_vec(a2, a0);
        a3 = tower_xor_vec(a3, a1);
        if constexpr (Z02) {
        } else if constexpr (Sub02) {
            a0.lo = _mm256_xor_si256(a0.lo, gf256_mul_m256(a2.lo, w02_0));
            a0.hi = _mm256_xor_si256(a0.hi, gf256_mul_m256(a2.hi, w02_0));
            a1.lo = _mm256_xor_si256(a1.lo, gf256_mul_m256(a3.lo, w02_0));
            a1.hi = _mm256_xor_si256(a1.hi, gf256_mul_m256(a3.hi, w02_0));
        } else {
            mul_xor_planar16_256(a0, a2, w02_0, w02_1, w02_2);
            mul_xor_planar16_256(a1, a3, w02_0, w02_1, w02_2);
        }
    }
}

template <bool Z02, bool Sub02, bool Forward>
CHEETAH_NOINLINE void tower16_r4_cantor_t(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                          uint8_t* __restrict p2, uint8_t* __restrict p3,
                                          const TowerTwiddle& tw02, const TowerTwiddle& tw01,
                                          const TowerTwiddle& tw23, size_t bytes) noexcept {
    const __m512i w02_0 = bc_u8_512(tw02.k0), w02_1 = bc_u8_512(tw02.k1), w02_2 = bc_u8_512(tw02.k2);
    const __m512i w01_0 = bc_u8_512(tw01.k0), w01_1 = bc_u8_512(tw01.k1), w01_2 = bc_u8_512(tw01.k2);
    const __m512i w23_0 = bc_u8_512(tw23.k0), w23_1 = bc_u8_512(tw23.k1), w23_2 = bc_u8_512(tw23.k2);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        PlanarVec64 a0 = load_planar16_128B(p0 + pos);
        PlanarVec64 a1 = load_planar16_128B(p1 + pos);
        PlanarVec64 a2 = load_planar16_128B(p2 + pos);
        PlanarVec64 a3 = load_planar16_128B(p3 + pos);
        tower16_r4_core_512<Z02, Sub02, Forward>(
            a0, a1, a2, a3, w02_0, w02_1, w02_2, w01_0, w01_1, w01_2, w23_0, w23_1, w23_2);
        store_planar16_128B(p0 + pos, a0);
        store_planar16_128B(p1 + pos, a1);
        store_planar16_128B(p2 + pos, a2);
        store_planar16_128B(p3 + pos, a3);
    }
    if (pos + 64u <= bytes) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);
        PlanarVec32 a0{_mm256_loadu_si256(q0), _mm256_loadu_si256(q0 + 1)};
        PlanarVec32 a1{_mm256_loadu_si256(q1), _mm256_loadu_si256(q1 + 1)};
        PlanarVec32 a2{_mm256_loadu_si256(q2), _mm256_loadu_si256(q2 + 1)};
        PlanarVec32 a3{_mm256_loadu_si256(q3), _mm256_loadu_si256(q3 + 1)};
        tower16_r4_core_256<Z02, Sub02, Forward>(
            a0, a1, a2, a3,
            _mm512_castsi512_si256(w02_0), _mm512_castsi512_si256(w02_1), _mm512_castsi512_si256(w02_2),
            _mm512_castsi512_si256(w01_0), _mm512_castsi512_si256(w01_1), _mm512_castsi512_si256(w01_2),
            _mm512_castsi512_si256(w23_0), _mm512_castsi512_si256(w23_1), _mm512_castsi512_si256(w23_2));
        _mm256_storeu_si256(q0, a0.lo); _mm256_storeu_si256(q0 + 1, a0.hi);
        _mm256_storeu_si256(q1, a1.lo); _mm256_storeu_si256(q1 + 1, a1.hi);
        _mm256_storeu_si256(q2, a2.lo); _mm256_storeu_si256(q2 + 1, a2.hi);
        _mm256_storeu_si256(q3, a3.lo); _mm256_storeu_si256(q3 + 1, a3.hi);
    }
}

void avx512_tower16_r4_fwd(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                           const TowerTwiddle& tw02, const TowerTwiddle& tw01,
                           const TowerTwiddle& tw23, size_t bytes) noexcept {
    if (tw02.kind == TwiddleKind::Zero) {
        tower16_r4_cantor_t<true, false, true>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    } else if (tw02.kind == TwiddleKind::Subfield || tw02.kind == TwiddleKind::One) {
        tower16_r4_cantor_t<false, true, true>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    } else {
        tower16_r4_cantor_t<false, false, true>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    }
}

void avx512_tower16_r4_inv(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                           const TowerTwiddle& tw02, const TowerTwiddle& tw01,
                           const TowerTwiddle& tw23, size_t bytes) noexcept {
    if (tw02.kind == TwiddleKind::Zero) {
        tower16_r4_cantor_t<true, false, false>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    } else if (tw02.kind == TwiddleKind::Subfield || tw02.kind == TwiddleKind::One) {
        tower16_r4_cantor_t<false, true, false>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    } else {
        tower16_r4_cantor_t<false, false, false>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    }
}

template <bool Z02, bool Sub02>
CHEETAH_NOINLINE void tower16_r4_inv_xor_acc_t(uint8_t* __restrict acc_base,
                                               const uint8_t* __restrict tmp_base,
                                               size_t row_step,
                                               const TowerTwiddle& tw02,
                                               const TowerTwiddle& tw01,
                                               const TowerTwiddle& tw23,
                                               size_t bytes) noexcept {
    const __m512i w02_0 = bc_u8_512(tw02.k0), w02_1 = bc_u8_512(tw02.k1), w02_2 = bc_u8_512(tw02.k2);
    const __m512i w01_0 = bc_u8_512(tw01.k0), w01_1 = bc_u8_512(tw01.k1), w01_2 = bc_u8_512(tw01.k2);
    const __m512i w23_0 = bc_u8_512(tw23.k0), w23_1 = bc_u8_512(tw23.k1), w23_2 = bc_u8_512(tw23.k2);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const uint8_t* sp = tmp_base + pos;
        PlanarVec64 a0 = load_planar16_128B(sp); sp += row_step;
        PlanarVec64 a1 = load_planar16_128B(sp); sp += row_step;
        PlanarVec64 a2 = load_planar16_128B(sp); sp += row_step;
        PlanarVec64 a3 = load_planar16_128B(sp);
        tower16_r4_core_512<Z02, Sub02, false>(
            a0, a1, a2, a3, w02_0, w02_1, w02_2, w01_0, w01_1, w01_2, w23_0, w23_1, w23_2);
        uint8_t* ap = acc_base + pos;
        store_xor_planar16_128B(ap, a0); ap += row_step;
        store_xor_planar16_128B(ap, a1); ap += row_step;
        store_xor_planar16_128B(ap, a2); ap += row_step;
        store_xor_planar16_128B(ap, a3);
    }
    if (pos + 64u <= bytes) {
        const uint8_t* sp = tmp_base + pos;
        PlanarVec32 a0{_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)),
                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u))}; sp += row_step;
        PlanarVec32 a1{_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)),
                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u))}; sp += row_step;
        PlanarVec32 a2{_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)),
                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u))}; sp += row_step;
        PlanarVec32 a3{_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)),
                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u))};
        tower16_r4_core_256<Z02, Sub02, false>(
            a0, a1, a2, a3,
            _mm512_castsi512_si256(w02_0), _mm512_castsi512_si256(w02_1), _mm512_castsi512_si256(w02_2),
            _mm512_castsi512_si256(w01_0), _mm512_castsi512_si256(w01_1), _mm512_castsi512_si256(w01_2),
            _mm512_castsi512_si256(w23_0), _mm512_castsi512_si256(w23_1), _mm512_castsi512_si256(w23_2));
        uint8_t* ap = acc_base + pos;
        auto xor64 = [](uint8_t* dst, PlanarVec32 v) noexcept {
            auto* dp = reinterpret_cast<__m256i*>(dst);
            _mm256_storeu_si256(dp, _mm256_xor_si256(_mm256_loadu_si256(dp), v.lo));
            _mm256_storeu_si256(dp + 1, _mm256_xor_si256(_mm256_loadu_si256(dp + 1), v.hi));
        };
        xor64(ap, a0); ap += row_step;
        xor64(ap, a1); ap += row_step;
        xor64(ap, a2); ap += row_step;
        xor64(ap, a3);
    }
}

void avx512_tower16_r4_inv_xor_acc(uint8_t* acc_base, const uint8_t* tmp_base, size_t row_step,
                                   const TowerTwiddle& tw02, const TowerTwiddle& tw01,
                                   const TowerTwiddle& tw23, size_t bytes) noexcept {
    if (tw02.kind == TwiddleKind::Zero) {
        tower16_r4_inv_xor_acc_t<true, false>(acc_base, tmp_base, row_step, tw02, tw01, tw23, bytes);
    } else if (tw02.kind == TwiddleKind::Subfield || tw02.kind == TwiddleKind::One) {
        tower16_r4_inv_xor_acc_t<false, true>(acc_base, tmp_base, row_step, tw02, tw01, tw23, bytes);
    } else {
        tower16_r4_inv_xor_acc_t<false, false>(acc_base, tmp_base, row_step, tw02, tw01, tw23, bytes);
    }
}

template <bool Forward>
CHEETAH_NOINLINE void tower16_r4_rows_loop(uint8_t* p0_base, uint8_t* p1_base,
                                           uint8_t* p2_base, uint8_t* p3_base,
                                           uint32_t nrows, size_t stride,
                                           const TowerTwiddle& tw02, const TowerTwiddle& tw01,
                                           const TowerTwiddle& tw23) noexcept {
    const __m512i w02_0 = bc_u8_512(tw02.k0), w02_1 = bc_u8_512(tw02.k1), w02_2 = bc_u8_512(tw02.k2);
    const __m512i w01_0 = bc_u8_512(tw01.k0), w01_1 = bc_u8_512(tw01.k1), w01_2 = bc_u8_512(tw01.k2);
    const __m512i w23_0 = bc_u8_512(tw23.k0), w23_1 = bc_u8_512(tw23.k1), w23_2 = bc_u8_512(tw23.k2);
    for (uint32_t i = 0u; i < nrows; ++i) {
        const size_t roff = static_cast<size_t>(i) * stride;
        size_t pos = 0u;
        for (; pos + 128u <= stride; pos += 128u) {
            PlanarVec64 a0 = load_planar16_128B(p0_base + roff + pos);
            PlanarVec64 a1 = load_planar16_128B(p1_base + roff + pos);
            PlanarVec64 a2 = load_planar16_128B(p2_base + roff + pos);
            PlanarVec64 a3 = load_planar16_128B(p3_base + roff + pos);
            tower16_r4_core_512<false, false, Forward>(
                a0, a1, a2, a3, w02_0, w02_1, w02_2, w01_0, w01_1, w01_2, w23_0, w23_1, w23_2);
            store_planar16_128B(p0_base + roff + pos, a0);
            store_planar16_128B(p1_base + roff + pos, a1);
            store_planar16_128B(p2_base + roff + pos, a2);
            store_planar16_128B(p3_base + roff + pos, a3);
        }
        if (pos + 64u <= stride) {
            auto* q0 = reinterpret_cast<__m256i*>(p0_base + roff + pos);
            auto* q1 = reinterpret_cast<__m256i*>(p1_base + roff + pos);
            auto* q2 = reinterpret_cast<__m256i*>(p2_base + roff + pos);
            auto* q3 = reinterpret_cast<__m256i*>(p3_base + roff + pos);
            PlanarVec32 a0{_mm256_loadu_si256(q0), _mm256_loadu_si256(q0 + 1)};
            PlanarVec32 a1{_mm256_loadu_si256(q1), _mm256_loadu_si256(q1 + 1)};
            PlanarVec32 a2{_mm256_loadu_si256(q2), _mm256_loadu_si256(q2 + 1)};
            PlanarVec32 a3{_mm256_loadu_si256(q3), _mm256_loadu_si256(q3 + 1)};
            tower16_r4_core_256<false, false, Forward>(
                a0, a1, a2, a3,
                _mm512_castsi512_si256(w02_0), _mm512_castsi512_si256(w02_1), _mm512_castsi512_si256(w02_2),
                _mm512_castsi512_si256(w01_0), _mm512_castsi512_si256(w01_1), _mm512_castsi512_si256(w01_2),
                _mm512_castsi512_si256(w23_0), _mm512_castsi512_si256(w23_1), _mm512_castsi512_si256(w23_2));
            _mm256_storeu_si256(q0, a0.lo); _mm256_storeu_si256(q0 + 1, a0.hi);
            _mm256_storeu_si256(q1, a1.lo); _mm256_storeu_si256(q1 + 1, a1.hi);
            _mm256_storeu_si256(q2, a2.lo); _mm256_storeu_si256(q2 + 1, a2.hi);
            _mm256_storeu_si256(q3, a3.lo); _mm256_storeu_si256(q3 + 1, a3.hi);
        }
    }
}

void avx512_tower16_r4_rows(uint8_t* p0_base, uint8_t* p1_base,
                            uint8_t* p2_base, uint8_t* p3_base,
                            uint32_t nrows, size_t stride,
                            const TowerTwiddle& tw02, const TowerTwiddle& tw01,
                            const TowerTwiddle& tw23, bool forward) noexcept {
    if (forward) tower16_r4_rows_loop<true>(p0_base, p1_base, p2_base, p3_base, nrows, stride, tw02, tw01, tw23);
    else tower16_r4_rows_loop<false>(p0_base, p1_base, p2_base, p3_base, nrows, stride, tw02, tw01, tw23);
}

// Stage-Decoupled Depth-1 F_4 Radix-4 (mu0 == 0, subfield GF(2^8), and general GF(2^16)).
CHEETAH_NOINLINE void sub_r4_f4_zero_fwd_512(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                             uint8_t* __restrict p2, uint8_t* __restrict p3,
                                             uint8_t omega, size_t bytes) noexcept {
    const __m512i vom = bc_u8_512(omega);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const __m512i a0 = _mm512_loadu_si512(p0 + pos), b0 = _mm512_loadu_si512(p0 + pos + 64u);
        const __m512i a1 = _mm512_loadu_si512(p1 + pos), b1 = _mm512_loadu_si512(p1 + pos + 64u);
        const __m512i a2 = _mm512_loadu_si512(p2 + pos), b2 = _mm512_loadu_si512(p2 + pos + 64u);
        const __m512i a3 = _mm512_loadu_si512(p3 + pos), b3 = _mm512_loadu_si512(p3 + pos + 64u);
        const __m512i sa = _mm512_xor_si512(a1, a3), sb = _mm512_xor_si512(b1, b3);
        const __m512i y2a = _mm512_ternarylogic_epi32(a0, a2, gf256_mul_m512(sa, vom), 0x96);
        const __m512i y2b = _mm512_ternarylogic_epi32(b0, b2, gf256_mul_m512(sb, vom), 0x96);
        _mm512_storeu_si512(p1 + pos, _mm512_xor_si512(a0, a1));
        _mm512_storeu_si512(p2 + pos, y2a);
        _mm512_storeu_si512(p3 + pos, _mm512_xor_si512(y2a, sa));
        _mm512_storeu_si512(p1 + pos + 64u, _mm512_xor_si512(b0, b1));
        _mm512_storeu_si512(p2 + pos + 64u, y2b);
        _mm512_storeu_si512(p3 + pos + 64u, _mm512_xor_si512(y2b, sb));
    }
    if (pos + 64u <= bytes) {
        const __m512i a0 = _mm512_loadu_si512(p0 + pos);
        const __m512i a1 = _mm512_loadu_si512(p1 + pos);
        const __m512i a2 = _mm512_loadu_si512(p2 + pos);
        const __m512i a3 = _mm512_loadu_si512(p3 + pos);
        const __m512i sa = _mm512_xor_si512(a1, a3);
        const __m512i y2a = _mm512_ternarylogic_epi32(a0, a2, gf256_mul_m512(sa, vom), 0x96);
        _mm512_storeu_si512(p1 + pos, _mm512_xor_si512(a0, a1));
        _mm512_storeu_si512(p2 + pos, y2a);
        _mm512_storeu_si512(p3 + pos, _mm512_xor_si512(y2a, sa));
    }
}

CHEETAH_NOINLINE void sub_r4_f4_zero_inv_512(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                             uint8_t* __restrict p2, uint8_t* __restrict p3,
                                             uint8_t omega, size_t bytes) noexcept {
    const __m512i vom = bc_u8_512(omega);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        const __m512i y0a = _mm512_loadu_si512(p0 + pos), y0b = _mm512_loadu_si512(p0 + pos + 64u);
        const __m512i y1a = _mm512_loadu_si512(p1 + pos), y1b = _mm512_loadu_si512(p1 + pos + 64u);
        const __m512i y2a = _mm512_loadu_si512(p2 + pos), y2b = _mm512_loadu_si512(p2 + pos + 64u);
        const __m512i y3a = _mm512_loadu_si512(p3 + pos), y3b = _mm512_loadu_si512(p3 + pos + 64u);
        const __m512i u1a = _mm512_xor_si512(y0a, y1a), u1b = _mm512_xor_si512(y0b, y1b);
        const __m512i sa = _mm512_xor_si512(y2a, y3a), sb = _mm512_xor_si512(y2b, y3b);
        _mm512_storeu_si512(p1 + pos, u1a);
        _mm512_storeu_si512(p2 + pos, _mm512_ternarylogic_epi32(y0a, y2a, gf256_mul_m512(sa, vom), 0x96));
        _mm512_storeu_si512(p3 + pos, _mm512_xor_si512(u1a, sa));
        _mm512_storeu_si512(p1 + pos + 64u, u1b);
        _mm512_storeu_si512(p2 + pos + 64u, _mm512_ternarylogic_epi32(y0b, y2b, gf256_mul_m512(sb, vom), 0x96));
        _mm512_storeu_si512(p3 + pos + 64u, _mm512_xor_si512(u1b, sb));
    }
    if (pos + 64u <= bytes) {
        const __m512i y0a = _mm512_loadu_si512(p0 + pos);
        const __m512i y1a = _mm512_loadu_si512(p1 + pos);
        const __m512i y2a = _mm512_loadu_si512(p2 + pos);
        const __m512i y3a = _mm512_loadu_si512(p3 + pos);
        const __m512i u1a = _mm512_xor_si512(y0a, y1a);
        const __m512i sa = _mm512_xor_si512(y2a, y3a);
        _mm512_storeu_si512(p1 + pos, u1a);
        _mm512_storeu_si512(p2 + pos, _mm512_ternarylogic_epi32(y0a, y2a, gf256_mul_m512(sa, vom), 0x96));
        _mm512_storeu_si512(p3 + pos, _mm512_xor_si512(u1a, sa));
    }
}

CHEETAH_NOINLINE void sub_r4_f4_gen_fwd_512(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                            uint8_t* __restrict p2, uint8_t* __restrict p3,
                                            uint8_t mu0, uint8_t omega, size_t bytes) noexcept {
    const uint8_t k2 = static_cast<uint8_t>(gf256_mul(mu0, mu0) ^ mu0);
    const uint8_t k3 = gf256_mul(mu0, k2);
    const __m512i vmu = bc_u8_512(mu0);
    const __m512i vk2 = bc_u8_512(k2);
    const __m512i vk3 = bc_u8_512(k3);
    const __m512i vom = bc_u8_512(omega);
    size_t pos = 0u;
    for (; pos + 64u <= bytes; pos += 64u) {
        const __m512i a0 = _mm512_loadu_si512(p0 + pos);
        const __m512i a1 = _mm512_loadu_si512(p1 + pos);
        const __m512i a2 = _mm512_loadu_si512(p2 + pos);
        const __m512i a3 = _mm512_loadu_si512(p3 + pos);
        const __m512i m1 = gf256_mul_m512(a1, vmu);
        const __m512i m2 = gf256_mul_m512(a2, vk2);
        const __m512i m3 = gf256_mul_m512(a3, vk2);
        const __m512i m4 = gf256_mul_m512(a3, vk3);
        const __m512i m5 = gf256_mul_m512(a3, vmu);
        const __m512i u0 = _mm512_xor_si512(_mm512_ternarylogic_epi32(a0, m1, m2, 0x96), m4);
        const __m512i u1 = _mm512_xor_si512(a1, m3);
        const __m512i u2 = _mm512_xor_si512(a2, m5);
        const __m512i s = _mm512_xor_si512(u1, a3);
        const __m512i y2 = _mm512_ternarylogic_epi32(u0, u2, gf256_mul_m512(s, vom), 0x96);
        _mm512_storeu_si512(p0 + pos, u0);
        _mm512_storeu_si512(p1 + pos, _mm512_xor_si512(u0, u1));
        _mm512_storeu_si512(p2 + pos, y2);
        _mm512_storeu_si512(p3 + pos, _mm512_xor_si512(y2, s));
    }
    if (pos + 32u <= bytes) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        const __m256i vmu2 = _mm512_castsi512_si256(vmu);
        const __m256i vk2_2 = _mm512_castsi512_si256(vk2);
        const __m256i vk3_2 = _mm512_castsi512_si256(vk3);
        const __m256i vom2 = _mm512_castsi512_si256(vom);
        const __m256i u0 = _mm256_xor_si256(
            _mm256_ternarylogic_epi32(a0, gf256_mul_m256(a1, vmu2), gf256_mul_m256(a2, vk2_2), 0x96),
            gf256_mul_m256(a3, vk3_2));
        const __m256i u1 = _mm256_xor_si256(a1, gf256_mul_m256(a3, vk2_2));
        const __m256i u2 = _mm256_xor_si256(a2, gf256_mul_m256(a3, vmu2));
        const __m256i s = _mm256_xor_si256(u1, a3);
        const __m256i y2 = _mm256_ternarylogic_epi32(u0, u2, gf256_mul_m256(s, vom2), 0x96);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos), u0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), _mm256_xor_si256(u0, u1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), y2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), _mm256_xor_si256(y2, s));
    }
}

CHEETAH_NOINLINE void sub_r4_f4_gen_inv_512(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                            uint8_t* __restrict p2, uint8_t* __restrict p3,
                                            uint8_t mu0, uint8_t omega, size_t bytes) noexcept {
    const uint8_t k2 = static_cast<uint8_t>(gf256_mul(mu0, mu0) ^ mu0);
    const uint8_t k3 = gf256_mul(mu0, k2);
    const __m512i vmu = bc_u8_512(mu0);
    const __m512i vk2 = bc_u8_512(k2);
    const __m512i vk3 = bc_u8_512(k3);
    const __m512i vom = bc_u8_512(omega);
    size_t pos = 0u;
    for (; pos + 64u <= bytes; pos += 64u) {
        const __m512i y0 = _mm512_loadu_si512(p0 + pos);
        const __m512i y1 = _mm512_loadu_si512(p1 + pos);
        const __m512i y2 = _mm512_loadu_si512(p2 + pos);
        const __m512i y3 = _mm512_loadu_si512(p3 + pos);
        const __m512i u1 = _mm512_xor_si512(y0, y1);
        const __m512i s = _mm512_xor_si512(y2, y3);
        const __m512i u2 = _mm512_ternarylogic_epi32(y0, y2, gf256_mul_m512(s, vom), 0x96);
        const __m512i u3 = _mm512_xor_si512(u1, s);
        const __m512i m1 = gf256_mul_m512(u1, vmu);
        const __m512i m2 = gf256_mul_m512(u2, vk2);
        const __m512i m3 = gf256_mul_m512(u3, vk2);
        const __m512i m4 = gf256_mul_m512(u3, vk3);
        const __m512i m5 = gf256_mul_m512(u3, vmu);
        _mm512_storeu_si512(p0 + pos, _mm512_xor_si512(_mm512_ternarylogic_epi32(y0, m1, m2, 0x96), m4));
        _mm512_storeu_si512(p1 + pos, _mm512_xor_si512(u1, m3));
        _mm512_storeu_si512(p2 + pos, _mm512_xor_si512(u2, m5));
        _mm512_storeu_si512(p3 + pos, u3);
    }
    if (pos + 32u <= bytes) {
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        const __m256i vmu2 = _mm512_castsi512_si256(vmu);
        const __m256i vk2_2 = _mm512_castsi512_si256(vk2);
        const __m256i vk3_2 = _mm512_castsi512_si256(vk3);
        const __m256i vom2 = _mm512_castsi512_si256(vom);
        const __m256i u1 = _mm256_xor_si256(y0, y1);
        const __m256i s = _mm256_xor_si256(y2, y3);
        const __m256i u2 = _mm256_ternarylogic_epi32(y0, y2, gf256_mul_m256(s, vom2), 0x96);
        const __m256i u3 = _mm256_xor_si256(u1, s);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos),
                            _mm256_xor_si256(
                                _mm256_ternarylogic_epi32(y0, gf256_mul_m256(u1, vmu2),
                                                          gf256_mul_m256(u2, vk2_2), 0x96),
                                gf256_mul_m256(u3, vk3_2)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), _mm256_xor_si256(u1, gf256_mul_m256(u3, vk2_2)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), _mm256_xor_si256(u2, gf256_mul_m256(u3, vmu2)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), u3);
    }
}

CHEETAH_NOINLINE void tower16_r4_f4_gen_fwd_512(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                                uint8_t* __restrict p2, uint8_t* __restrict p3,
                                                const TowerTwiddle* __restrict tw3,
                                                uint8_t omega, size_t bytes) noexcept {
    const __m512i t0_0 = bc_u8_512(tw3[0].k0), t0_1 = bc_u8_512(tw3[0].k1), t0_2 = bc_u8_512(tw3[0].k2);
    const __m512i t1_0 = bc_u8_512(tw3[1].k0), t1_1 = bc_u8_512(tw3[1].k1), t1_2 = bc_u8_512(tw3[1].k2);
    const __m512i t2_0 = bc_u8_512(tw3[2].k0), t2_1 = bc_u8_512(tw3[2].k1), t2_2 = bc_u8_512(tw3[2].k2);
    const __m512i vom = bc_u8_512(omega);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        PlanarVec64 a0 = load_planar16_128B(p0 + pos);
        PlanarVec64 a1 = load_planar16_128B(p1 + pos);
        PlanarVec64 a2 = load_planar16_128B(p2 + pos);
        const PlanarVec64 a3 = load_planar16_128B(p3 + pos);
        mul_xor_planar16_512(a0, a1, t0_0, t0_1, t0_2);
        mul_xor_planar16_512(a0, a2, t1_0, t1_1, t1_2);
        mul_xor_planar16_512(a0, a3, t2_0, t2_1, t2_2);
        mul_xor_planar16_512(a1, a3, t1_0, t1_1, t1_2);
        mul_xor_planar16_512(a2, a3, t0_0, t0_1, t0_2);
        const PlanarVec64 y1 = xor_planar16_64(a0, a1);
        const PlanarVec64 s = xor_planar16_64(a1, a3);
        const PlanarVec64 y2{
            _mm512_ternarylogic_epi32(a0.lo, a2.lo, gf256_mul_m512(s.lo, vom), 0x96),
            _mm512_ternarylogic_epi32(a0.hi, a2.hi, gf256_mul_m512(s.hi, vom), 0x96)};
        store_planar16_128B(p0 + pos, a0);
        store_planar16_128B(p1 + pos, y1);
        store_planar16_128B(p2 + pos, y2);
        store_planar16_128B(p3 + pos, xor_planar16_64(y2, s));
    }
    if (pos + 64u <= bytes) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);
        PlanarVec32 a0{_mm256_loadu_si256(q0), _mm256_loadu_si256(q0 + 1)};
        PlanarVec32 a1{_mm256_loadu_si256(q1), _mm256_loadu_si256(q1 + 1)};
        PlanarVec32 a2{_mm256_loadu_si256(q2), _mm256_loadu_si256(q2 + 1)};
        const PlanarVec32 a3{_mm256_loadu_si256(q3), _mm256_loadu_si256(q3 + 1)};
        const __m256i vom2 = _mm512_castsi512_si256(vom);
        mul_xor_planar16_256(a0, a1, _mm512_castsi512_si256(t0_0), _mm512_castsi512_si256(t0_1), _mm512_castsi512_si256(t0_2));
        mul_xor_planar16_256(a0, a2, _mm512_castsi512_si256(t1_0), _mm512_castsi512_si256(t1_1), _mm512_castsi512_si256(t1_2));
        mul_xor_planar16_256(a0, a3, _mm512_castsi512_si256(t2_0), _mm512_castsi512_si256(t2_1), _mm512_castsi512_si256(t2_2));
        mul_xor_planar16_256(a1, a3, _mm512_castsi512_si256(t1_0), _mm512_castsi512_si256(t1_1), _mm512_castsi512_si256(t1_2));
        mul_xor_planar16_256(a2, a3, _mm512_castsi512_si256(t0_0), _mm512_castsi512_si256(t0_1), _mm512_castsi512_si256(t0_2));
        const PlanarVec32 s = tower_xor_vec(a1, a3);
        const PlanarVec32 y2{
            _mm256_ternarylogic_epi32(a0.lo, a2.lo, gf256_mul_m256(s.lo, vom2), 0x96),
            _mm256_ternarylogic_epi32(a0.hi, a2.hi, gf256_mul_m256(s.hi, vom2), 0x96)};
        _mm256_storeu_si256(q0, a0.lo); _mm256_storeu_si256(q0 + 1, a0.hi);
        _mm256_storeu_si256(q1, _mm256_xor_si256(a0.lo, a1.lo)); _mm256_storeu_si256(q1 + 1, _mm256_xor_si256(a0.hi, a1.hi));
        _mm256_storeu_si256(q2, y2.lo); _mm256_storeu_si256(q2 + 1, y2.hi);
        _mm256_storeu_si256(q3, _mm256_xor_si256(y2.lo, s.lo)); _mm256_storeu_si256(q3 + 1, _mm256_xor_si256(y2.hi, s.hi));
    }
}

CHEETAH_NOINLINE void tower16_r4_f4_gen_inv_512(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                                uint8_t* __restrict p2, uint8_t* __restrict p3,
                                                const TowerTwiddle* __restrict tw3,
                                                uint8_t omega, size_t bytes) noexcept {
    const __m512i t0_0 = bc_u8_512(tw3[0].k0), t0_1 = bc_u8_512(tw3[0].k1), t0_2 = bc_u8_512(tw3[0].k2);
    const __m512i t1_0 = bc_u8_512(tw3[1].k0), t1_1 = bc_u8_512(tw3[1].k1), t1_2 = bc_u8_512(tw3[1].k2);
    const __m512i t2_0 = bc_u8_512(tw3[2].k0), t2_1 = bc_u8_512(tw3[2].k1), t2_2 = bc_u8_512(tw3[2].k2);
    const __m512i vom = bc_u8_512(omega);
    size_t pos = 0u;
    for (; pos + 128u <= bytes; pos += 128u) {
        PlanarVec64 a0 = load_planar16_128B(p0 + pos);
        PlanarVec64 a1 = load_planar16_128B(p1 + pos);
        PlanarVec64 a2 = load_planar16_128B(p2 + pos);
        PlanarVec64 a3 = load_planar16_128B(p3 + pos);
        a1 = xor_planar16_64(a0, a1);
        const PlanarVec64 s = xor_planar16_64(a2, a3);
        a2.lo = _mm512_ternarylogic_epi32(a0.lo, a2.lo, gf256_mul_m512(s.lo, vom), 0x96);
        a2.hi = _mm512_ternarylogic_epi32(a0.hi, a2.hi, gf256_mul_m512(s.hi, vom), 0x96);
        a3 = xor_planar16_64(a1, s);
        mul_xor_planar16_512(a0, a1, t0_0, t0_1, t0_2);
        mul_xor_planar16_512(a0, a2, t1_0, t1_1, t1_2);
        mul_xor_planar16_512(a0, a3, t2_0, t2_1, t2_2);
        mul_xor_planar16_512(a1, a3, t1_0, t1_1, t1_2);
        mul_xor_planar16_512(a2, a3, t0_0, t0_1, t0_2);
        store_planar16_128B(p0 + pos, a0);
        store_planar16_128B(p1 + pos, a1);
        store_planar16_128B(p2 + pos, a2);
        store_planar16_128B(p3 + pos, a3);
    }
    if (pos + 64u <= bytes) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);
        PlanarVec32 a0{_mm256_loadu_si256(q0), _mm256_loadu_si256(q0 + 1)};
        PlanarVec32 a1{_mm256_loadu_si256(q1), _mm256_loadu_si256(q1 + 1)};
        PlanarVec32 a2{_mm256_loadu_si256(q2), _mm256_loadu_si256(q2 + 1)};
        PlanarVec32 a3{_mm256_loadu_si256(q3), _mm256_loadu_si256(q3 + 1)};
        const __m256i vom2 = _mm512_castsi512_si256(vom);
        a1 = tower_xor_vec(a0, a1);
        const PlanarVec32 s = tower_xor_vec(a2, a3);
        a2.lo = _mm256_ternarylogic_epi32(a0.lo, a2.lo, gf256_mul_m256(s.lo, vom2), 0x96);
        a2.hi = _mm256_ternarylogic_epi32(a0.hi, a2.hi, gf256_mul_m256(s.hi, vom2), 0x96);
        a3 = tower_xor_vec(a1, s);
        mul_xor_planar16_256(a0, a1, _mm512_castsi512_si256(t0_0), _mm512_castsi512_si256(t0_1), _mm512_castsi512_si256(t0_2));
        mul_xor_planar16_256(a0, a2, _mm512_castsi512_si256(t1_0), _mm512_castsi512_si256(t1_1), _mm512_castsi512_si256(t1_2));
        mul_xor_planar16_256(a0, a3, _mm512_castsi512_si256(t2_0), _mm512_castsi512_si256(t2_1), _mm512_castsi512_si256(t2_2));
        mul_xor_planar16_256(a1, a3, _mm512_castsi512_si256(t1_0), _mm512_castsi512_si256(t1_1), _mm512_castsi512_si256(t1_2));
        mul_xor_planar16_256(a2, a3, _mm512_castsi512_si256(t0_0), _mm512_castsi512_si256(t0_1), _mm512_castsi512_si256(t0_2));
        _mm256_storeu_si256(q0, a0.lo); _mm256_storeu_si256(q0 + 1, a0.hi);
        _mm256_storeu_si256(q1, a1.lo); _mm256_storeu_si256(q1 + 1, a1.hi);
        _mm256_storeu_si256(q2, a2.lo); _mm256_storeu_si256(q2 + 1, a2.hi);
        _mm256_storeu_si256(q3, a3.lo); _mm256_storeu_si256(q3 + 1, a3.hi);
    }
}

void avx512_tower16_r4_f4_fwd(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                              const R2B32DecoupledF4& prep, size_t bytes) noexcept {
    if (prep.is_zero) {
        sub_r4_f4_zero_fwd_512(p0, p1, p2, p3, prep.omega, bytes);
    } else if (prep.is_subfield) {
        sub_r4_f4_gen_fwd_512(p0, p1, p2, p3, tower_lo(prep.mu0), prep.omega, bytes);
    } else {
        tower16_r4_f4_gen_fwd_512(p0, p1, p2, p3, prep.tw3, prep.omega, bytes);
    }
}

void avx512_tower16_r4_f4_inv(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                              const R2B32DecoupledF4& prep, size_t bytes) noexcept {
    if (prep.is_zero) {
        sub_r4_f4_zero_inv_512(p0, p1, p2, p3, prep.omega, bytes);
    } else if (prep.is_subfield) {
        sub_r4_f4_gen_inv_512(p0, p1, p2, p3, tower_lo(prep.mu0), prep.omega, bytes);
    } else {
        tower16_r4_f4_gen_inv_512(p0, p1, p2, p3, prep.tw3, prep.omega, bytes);
    }
}

// ============================================================================
// Tier 2: Full GF(2^32) 256B 512-bit ZMM + 128B 32-reg EVEX YMM Kernels
//   Main loop processes 2 packets (256B = 64 GF(2^32) symbols) via 4x vshufi64x2
//   unpack -> 9-mul ZMM Karatsuba + vpternlogd(0x96) -> 4x vshufi64x2 repack!
// ============================================================================

struct Tw32Vec512 {
    __m512i m0_0, m0_1, m0_2;
    __m512i m1_0, m1_1, m1_2;
    __m512i m2_0, m2_1, m2_2;
};

static CHEETAH_FORCE_INLINE Tw32Vec512 bc_lin_tw32_512(const LinTw32& tw) noexcept {
    return Tw32Vec512{
        bc_u8_512(tw.k[0]), bc_u8_512(tw.k[1]), bc_u8_512(tw.k[2]),
        bc_u8_512(tw.k[3]), bc_u8_512(tw.k[4]), bc_u8_512(tw.k[5]),
        bc_u8_512(tw.k[6]), bc_u8_512(tw.k[7]), bc_u8_512(tw.k[8]),
    };
}

static CHEETAH_FORCE_INLINE Tw32Vec512 bc_tower32_512(const Tower32Twiddle& tw) noexcept {
    return Tw32Vec512{
        bc_u8_512(tw.m0.k0), bc_u8_512(tw.m0.k1), bc_u8_512(tw.m0.k2),
        bc_u8_512(tw.m1.k0), bc_u8_512(tw.m1.k1), bc_u8_512(tw.m1.k2),
        bc_u8_512(tw.m2.k0), bc_u8_512(tw.m2.k1), bc_u8_512(tw.m2.k2),
    };
}

template <Twiddle32Kind Kind>
static CHEETAH_FORCE_INLINE void mul32_kind_512(
    __m512i a0, __m512i a1, __m512i a2, __m512i a3, const Tw32Vec512& v,
    __m512i& c0, __m512i& c1, __m512i& c2, __m512i& c3) noexcept {
    if constexpr (Kind == Twiddle32Kind::ImaginaryV) {
        const __m512i p1_0 = gf256_mul_m512(a2, v.m1_0);
        const __m512i p1_1 = gf256_mul_m512(a3, v.m1_1);
        const __m512i p1_2 = gf256_mul_m512(_mm512_xor_si512(a2, a3), v.m1_2);
        c0 = _mm512_xor_si512(p1_0, p1_1);
        c1 = _mm512_xor_si512(p1_0, p1_2);
        const __m512i s0 = _mm512_xor_si512(a0, a2);
        const __m512i s1 = _mm512_xor_si512(a1, a3);
        const __m512i p2_0 = gf256_mul_m512(s0, v.m2_0);
        const __m512i p2_1 = gf256_mul_m512(s1, v.m2_1);
        const __m512i p2_2 = gf256_mul_m512(_mm512_xor_si512(s0, s1), v.m2_2);
        c2 = _mm512_xor_si512(p2_0, p2_1);
        c3 = _mm512_xor_si512(p2_0, p2_2);
    } else if constexpr (Kind == Twiddle32Kind::DiagonalV) {
        const __m512i p0_0 = gf256_mul_m512(a0, v.m0_0);
        const __m512i p0_1 = gf256_mul_m512(a1, v.m0_1);
        const __m512i p0_2 = gf256_mul_m512(_mm512_xor_si512(a0, a1), v.m0_2);
        const __m512i p0_lo = _mm512_xor_si512(p0_0, p0_1);
        const __m512i p0_hi = _mm512_xor_si512(p0_0, p0_2);
        const __m512i p1_0 = gf256_mul_m512(a2, v.m1_0);
        const __m512i p1_1 = gf256_mul_m512(a3, v.m1_1);
        const __m512i p1_2 = gf256_mul_m512(_mm512_xor_si512(a2, a3), v.m1_2);
        c0 = _mm512_ternarylogic_epi32(p0_lo, p1_0, p1_1, 0x96);
        c1 = _mm512_ternarylogic_epi32(p0_hi, p1_0, p1_2, 0x96);
        c2 = p0_lo;
        c3 = p0_hi;
    } else {
        const __m512i p0_0 = gf256_mul_m512(a0, v.m0_0);
        const __m512i p0_1 = gf256_mul_m512(a1, v.m0_1);
        const __m512i p0_2 = gf256_mul_m512(_mm512_xor_si512(a0, a1), v.m0_2);
        const __m512i p0_lo = _mm512_xor_si512(p0_0, p0_1);
        const __m512i p0_hi = _mm512_xor_si512(p0_0, p0_2);

        const __m512i p1_0 = gf256_mul_m512(a2, v.m1_0);
        const __m512i p1_1 = gf256_mul_m512(a3, v.m1_1);
        const __m512i p1_2 = gf256_mul_m512(_mm512_xor_si512(a2, a3), v.m1_2);
        c0 = _mm512_ternarylogic_epi32(p0_lo, p1_0, p1_1, 0x96);
        c1 = _mm512_ternarylogic_epi32(p0_hi, p1_0, p1_2, 0x96);

        const __m512i s0 = _mm512_xor_si512(a0, a2);
        const __m512i s1 = _mm512_xor_si512(a1, a3);
        const __m512i p2_0 = gf256_mul_m512(s0, v.m2_0);
        const __m512i p2_1 = gf256_mul_m512(s1, v.m2_1);
        const __m512i p2_2 = gf256_mul_m512(_mm512_xor_si512(s0, s1), v.m2_2);
        c2 = _mm512_ternarylogic_epi32(p0_lo, p2_0, p2_1, 0x96);
        c3 = _mm512_ternarylogic_epi32(p0_hi, p2_0, p2_2, 0x96);
    }
}

template <Twiddle32Kind Kind>
static CHEETAH_FORCE_INLINE void mul32_kind_256(
    __m256i a0, __m256i a1, __m256i a2, __m256i a3, const Tw32Vec512& v,
    __m256i& c0, __m256i& c1, __m256i& c2, __m256i& c3) noexcept {
    if constexpr (Kind == Twiddle32Kind::ImaginaryV) {
        const __m256i p1_0 = gf256_mul_m256(a2, _mm512_castsi512_si256(v.m1_0));
        const __m256i p1_1 = gf256_mul_m256(a3, _mm512_castsi512_si256(v.m1_1));
        const __m256i p1_2 = gf256_mul_m256(_mm256_xor_si256(a2, a3), _mm512_castsi512_si256(v.m1_2));
        c0 = _mm256_xor_si256(p1_0, p1_1);
        c1 = _mm256_xor_si256(p1_0, p1_2);
        const __m256i s0 = _mm256_xor_si256(a0, a2);
        const __m256i s1 = _mm256_xor_si256(a1, a3);
        const __m256i p2_0 = gf256_mul_m256(s0, _mm512_castsi512_si256(v.m2_0));
        const __m256i p2_1 = gf256_mul_m256(s1, _mm512_castsi512_si256(v.m2_1));
        const __m256i p2_2 = gf256_mul_m256(_mm256_xor_si256(s0, s1), _mm512_castsi512_si256(v.m2_2));
        c2 = _mm256_xor_si256(p2_0, p2_1);
        c3 = _mm256_xor_si256(p2_0, p2_2);
    } else if constexpr (Kind == Twiddle32Kind::DiagonalV) {
        const __m256i p0_0 = gf256_mul_m256(a0, _mm512_castsi512_si256(v.m0_0));
        const __m256i p0_1 = gf256_mul_m256(a1, _mm512_castsi512_si256(v.m0_1));
        const __m256i p0_2 = gf256_mul_m256(_mm256_xor_si256(a0, a1), _mm512_castsi512_si256(v.m0_2));
        const __m256i p0_lo = _mm256_xor_si256(p0_0, p0_1);
        const __m256i p0_hi = _mm256_xor_si256(p0_0, p0_2);
        const __m256i p1_0 = gf256_mul_m256(a2, _mm512_castsi512_si256(v.m1_0));
        const __m256i p1_1 = gf256_mul_m256(a3, _mm512_castsi512_si256(v.m1_1));
        const __m256i p1_2 = gf256_mul_m256(_mm256_xor_si256(a2, a3), _mm512_castsi512_si256(v.m1_2));
        c0 = _mm256_ternarylogic_epi32(p0_lo, p1_0, p1_1, 0x96);
        c1 = _mm256_ternarylogic_epi32(p0_hi, p1_0, p1_2, 0x96);
        c2 = p0_lo;
        c3 = p0_hi;
    } else {
        const __m256i p0_0 = gf256_mul_m256(a0, _mm512_castsi512_si256(v.m0_0));
        const __m256i p0_1 = gf256_mul_m256(a1, _mm512_castsi512_si256(v.m0_1));
        const __m256i p0_2 = gf256_mul_m256(_mm256_xor_si256(a0, a1), _mm512_castsi512_si256(v.m0_2));
        const __m256i p0_lo = _mm256_xor_si256(p0_0, p0_1);
        const __m256i p0_hi = _mm256_xor_si256(p0_0, p0_2);

        const __m256i p1_0 = gf256_mul_m256(a2, _mm512_castsi512_si256(v.m1_0));
        const __m256i p1_1 = gf256_mul_m256(a3, _mm512_castsi512_si256(v.m1_1));
        const __m256i p1_2 = gf256_mul_m256(_mm256_xor_si256(a2, a3), _mm512_castsi512_si256(v.m1_2));
        c0 = _mm256_ternarylogic_epi32(p0_lo, p1_0, p1_1, 0x96);
        c1 = _mm256_ternarylogic_epi32(p0_hi, p1_0, p1_2, 0x96);

        const __m256i s0 = _mm256_xor_si256(a0, a2);
        const __m256i s1 = _mm256_xor_si256(a1, a3);
        const __m256i p2_0 = gf256_mul_m256(s0, _mm512_castsi512_si256(v.m2_0));
        const __m256i p2_1 = gf256_mul_m256(s1, _mm512_castsi512_si256(v.m2_1));
        const __m256i p2_2 = gf256_mul_m256(_mm256_xor_si256(s0, s1), _mm512_castsi512_si256(v.m2_2));
        c2 = _mm256_ternarylogic_epi32(p0_lo, p2_0, p2_1, 0x96);
        c3 = _mm256_ternarylogic_epi32(p0_hi, p2_0, p2_2, 0x96);
    }
}

template <Twiddle32Kind Kind>
static CHEETAH_FORCE_INLINE void mul32_wire256(
    __m512i p0_01, __m512i p0_23, __m512i p1_01, __m512i p1_23, const Tw32Vec512& v,
    __m512i& o0_01, __m512i& o0_23, __m512i& o1_01, __m512i& o1_23) noexcept {
    const __m512i a0 = _mm512_shuffle_i64x2(p0_01, p1_01, 0x44);
    const __m512i a1 = _mm512_shuffle_i64x2(p0_01, p1_01, 0xEE);
    const __m512i a2 = _mm512_shuffle_i64x2(p0_23, p1_23, 0x44);
    const __m512i a3 = _mm512_shuffle_i64x2(p0_23, p1_23, 0xEE);
    __m512i c0, c1, c2, c3;
    mul32_kind_512<Kind>(a0, a1, a2, a3, v, c0, c1, c2, c3);
    o0_01 = _mm512_shuffle_i64x2(c0, c1, 0x44);
    o0_23 = _mm512_shuffle_i64x2(c2, c3, 0x44);
    o1_01 = _mm512_shuffle_i64x2(c0, c1, 0xEE);
    o1_23 = _mm512_shuffle_i64x2(c2, c3, 0xEE);
}

template <Twiddle32Kind Kind>
CHEETAH_NOINLINE void tower32_scale_loop(uint8_t* dst, const uint8_t* src,
                                         const Tower32Twiddle& tw, size_t bytes) noexcept {
    const Tw32Vec512 v = bc_tower32_512(tw);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        __m512i o0, o1, o2, o3;
        mul32_wire256<Kind>(_mm512_loadu_si512(src + pos), _mm512_loadu_si512(src + pos + 64u),
                            _mm512_loadu_si512(src + pos + 128u), _mm512_loadu_si512(src + pos + 192u),
                            v, o0, o1, o2, o3);
        _mm512_storeu_si512(dst + pos, o0);
        _mm512_storeu_si512(dst + pos + 64u, o1);
        _mm512_storeu_si512(dst + pos + 128u, o2);
        _mm512_storeu_si512(dst + pos + 192u, o3);
    }
    if (pos + 128u <= bytes) {
        const auto* sp = reinterpret_cast<const __m256i*>(src + pos);
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        __m256i c0, c1, c2, c3;
        mul32_kind_256<Kind>(_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1),
                             _mm256_loadu_si256(sp + 2), _mm256_loadu_si256(sp + 3),
                             v, c0, c1, c2, c3);
        _mm256_storeu_si256(dp, c0); _mm256_storeu_si256(dp + 1, c1);
        _mm256_storeu_si256(dp + 2, c2); _mm256_storeu_si256(dp + 3, c3);
    }
}

void avx512_tower32_scale(uint8_t* dst, const uint8_t* src,
                          const Tower32Twiddle& tw, size_t bytes) noexcept {
    switch (tw.kind) {
        case Twiddle32Kind::Zero: std::memset(dst, 0, bytes); return;
        case Twiddle32Kind::One: if (dst != src) avx512_copy_mem(dst, src, bytes); return;
        case Twiddle32Kind::GF256:
        case Twiddle32Kind::GF65536: tower16_scale_mem(dst, src, tw.m0, bytes); return;
        case Twiddle32Kind::ImaginaryV: tower32_scale_loop<Twiddle32Kind::ImaginaryV>(dst, src, tw, bytes); return;
        case Twiddle32Kind::DiagonalV: tower32_scale_loop<Twiddle32Kind::DiagonalV>(dst, src, tw, bytes); return;
        case Twiddle32Kind::General32: tower32_scale_loop<Twiddle32Kind::General32>(dst, src, tw, bytes); return;
    }
}

template <Twiddle32Kind Kind>
CHEETAH_NOINLINE void tower32_scale_xor_loop(uint8_t* __restrict dst, const uint8_t* __restrict src,
                                             const Tower32Twiddle& tw, size_t bytes) noexcept {
    const Tw32Vec512 v = bc_tower32_512(tw);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        __m512i o0, o1, o2, o3;
        mul32_wire256<Kind>(_mm512_loadu_si512(src + pos), _mm512_loadu_si512(src + pos + 64u),
                            _mm512_loadu_si512(src + pos + 128u), _mm512_loadu_si512(src + pos + 192u),
                            v, o0, o1, o2, o3);
        _mm512_storeu_si512(dst + pos, _mm512_xor_si512(_mm512_loadu_si512(dst + pos), o0));
        _mm512_storeu_si512(dst + pos + 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + pos + 64u), o1));
        _mm512_storeu_si512(dst + pos + 128u, _mm512_xor_si512(_mm512_loadu_si512(dst + pos + 128u), o2));
        _mm512_storeu_si512(dst + pos + 192u, _mm512_xor_si512(_mm512_loadu_si512(dst + pos + 192u), o3));
    }
    if (pos + 128u <= bytes) {
        const auto* sp = reinterpret_cast<const __m256i*>(src + pos);
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        __m256i c0, c1, c2, c3;
        mul32_kind_256<Kind>(_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1),
                             _mm256_loadu_si256(sp + 2), _mm256_loadu_si256(sp + 3),
                             v, c0, c1, c2, c3);
        _mm256_storeu_si256(dp, _mm256_xor_si256(_mm256_loadu_si256(dp), c0));
        _mm256_storeu_si256(dp + 1, _mm256_xor_si256(_mm256_loadu_si256(dp + 1), c1));
        _mm256_storeu_si256(dp + 2, _mm256_xor_si256(_mm256_loadu_si256(dp + 2), c2));
        _mm256_storeu_si256(dp + 3, _mm256_xor_si256(_mm256_loadu_si256(dp + 3), c3));
    }
}

void avx512_tower32_scale_xor(uint8_t* __restrict dst, const uint8_t* __restrict src,
                              const Tower32Twiddle& tw, size_t bytes) noexcept {
    switch (tw.kind) {
        case Twiddle32Kind::Zero: return;
        case Twiddle32Kind::One: avx512_xor_mem(dst, src, bytes); return;
        case Twiddle32Kind::GF256:
        case Twiddle32Kind::GF65536: tower16_scale_xor_mem(dst, src, tw.m0, bytes); return;
        case Twiddle32Kind::ImaginaryV: tower32_scale_xor_loop<Twiddle32Kind::ImaginaryV>(dst, src, tw, bytes); return;
        case Twiddle32Kind::DiagonalV: tower32_scale_xor_loop<Twiddle32Kind::DiagonalV>(dst, src, tw, bytes); return;
        case Twiddle32Kind::General32: tower32_scale_xor_loop<Twiddle32Kind::General32>(dst, src, tw, bytes); return;
    }
}

template <Twiddle32Kind Kind>
CHEETAH_NOINLINE void tower32_xor_scale_inplace_loop(uint8_t* __restrict dst,
                                                     const uint8_t* __restrict xor_src,
                                                     const Tower32Twiddle& tw, size_t bytes) noexcept {
    const Tw32Vec512 v = bc_tower32_512(tw);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i x0 = _mm512_xor_si512(_mm512_loadu_si512(dst + pos), _mm512_loadu_si512(xor_src + pos));
        const __m512i x1 = _mm512_xor_si512(_mm512_loadu_si512(dst + pos + 64u), _mm512_loadu_si512(xor_src + pos + 64u));
        const __m512i x2 = _mm512_xor_si512(_mm512_loadu_si512(dst + pos + 128u), _mm512_loadu_si512(xor_src + pos + 128u));
        const __m512i x3 = _mm512_xor_si512(_mm512_loadu_si512(dst + pos + 192u), _mm512_loadu_si512(xor_src + pos + 192u));
        __m512i o0, o1, o2, o3;
        mul32_wire256<Kind>(x0, x1, x2, x3, v, o0, o1, o2, o3);
        _mm512_storeu_si512(dst + pos, o0);
        _mm512_storeu_si512(dst + pos + 64u, o1);
        _mm512_storeu_si512(dst + pos + 128u, o2);
        _mm512_storeu_si512(dst + pos + 192u, o3);
    }
    if (pos + 128u <= bytes) {
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const auto* xp = reinterpret_cast<const __m256i*>(xor_src + pos);
        __m256i c0, c1, c2, c3;
        mul32_kind_256<Kind>(
            _mm256_xor_si256(_mm256_loadu_si256(dp), _mm256_loadu_si256(xp)),
            _mm256_xor_si256(_mm256_loadu_si256(dp + 1), _mm256_loadu_si256(xp + 1)),
            _mm256_xor_si256(_mm256_loadu_si256(dp + 2), _mm256_loadu_si256(xp + 2)),
            _mm256_xor_si256(_mm256_loadu_si256(dp + 3), _mm256_loadu_si256(xp + 3)),
            v, c0, c1, c2, c3);
        _mm256_storeu_si256(dp, c0); _mm256_storeu_si256(dp + 1, c1);
        _mm256_storeu_si256(dp + 2, c2); _mm256_storeu_si256(dp + 3, c3);
    }
}

void avx512_tower32_xor_scale_inplace(uint8_t* __restrict dst, const uint8_t* __restrict xor_src,
                                      const Tower32Twiddle& tw, size_t bytes) noexcept {
    switch (tw.kind) {
        case Twiddle32Kind::Zero: std::memset(dst, 0, bytes); return;
        case Twiddle32Kind::One: avx512_xor_mem(dst, xor_src, bytes); return;
        case Twiddle32Kind::GF256:
        case Twiddle32Kind::GF65536: tower16_xor_scale_inplace_mem(dst, xor_src, tw.m0, bytes); return;
        case Twiddle32Kind::ImaginaryV: tower32_xor_scale_inplace_loop<Twiddle32Kind::ImaginaryV>(dst, xor_src, tw, bytes); return;
        case Twiddle32Kind::DiagonalV: tower32_xor_scale_inplace_loop<Twiddle32Kind::DiagonalV>(dst, xor_src, tw, bytes); return;
        case Twiddle32Kind::General32: tower32_xor_scale_inplace_loop<Twiddle32Kind::General32>(dst, xor_src, tw, bytes); return;
    }
}

template <Twiddle32Kind Kind>
static CHEETAH_FORCE_INLINE void tower32_r2_fwd_row(
    uint8_t* __restrict x, uint8_t* __restrict y, const Tw32Vec512& v, size_t bytes) noexcept {
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i y0 = _mm512_loadu_si512(y + pos);
        const __m512i y1 = _mm512_loadu_si512(y + pos + 64u);
        const __m512i y2 = _mm512_loadu_si512(y + pos + 128u);
        const __m512i y3 = _mm512_loadu_si512(y + pos + 192u);
        __m512i w0, w1, w2, w3;
        mul32_wire256<Kind>(y0, y1, y2, y3, v, w0, w1, w2, w3);
        const __m512i nx0 = _mm512_xor_si512(_mm512_loadu_si512(x + pos), w0);
        const __m512i nx1 = _mm512_xor_si512(_mm512_loadu_si512(x + pos + 64u), w1);
        const __m512i nx2 = _mm512_xor_si512(_mm512_loadu_si512(x + pos + 128u), w2);
        const __m512i nx3 = _mm512_xor_si512(_mm512_loadu_si512(x + pos + 192u), w3);
        _mm512_storeu_si512(x + pos, nx0); _mm512_storeu_si512(y + pos, _mm512_xor_si512(nx0, y0));
        _mm512_storeu_si512(x + pos + 64u, nx1); _mm512_storeu_si512(y + pos + 64u, _mm512_xor_si512(nx1, y1));
        _mm512_storeu_si512(x + pos + 128u, nx2); _mm512_storeu_si512(y + pos + 128u, _mm512_xor_si512(nx2, y2));
        _mm512_storeu_si512(x + pos + 192u, nx3); _mm512_storeu_si512(y + pos + 192u, _mm512_xor_si512(nx3, y3));
    }
    if (pos + 128u <= bytes) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i y0 = _mm256_loadu_si256(yp);
        const __m256i y1 = _mm256_loadu_si256(yp + 1);
        const __m256i y2 = _mm256_loadu_si256(yp + 2);
        const __m256i y3 = _mm256_loadu_si256(yp + 3);
        __m256i c0, c1, c2, c3;
        mul32_kind_256<Kind>(y0, y1, y2, y3, v, c0, c1, c2, c3);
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

template <Twiddle32Kind Kind>
static CHEETAH_FORCE_INLINE void tower32_r2_inv_row(
    uint8_t* __restrict x, uint8_t* __restrict y, const Tw32Vec512& v, size_t bytes) noexcept {
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i x0 = _mm512_loadu_si512(x + pos);
        const __m512i x1 = _mm512_loadu_si512(x + pos + 64u);
        const __m512i x2 = _mm512_loadu_si512(x + pos + 128u);
        const __m512i x3 = _mm512_loadu_si512(x + pos + 192u);
        const __m512i ny0 = _mm512_xor_si512(x0, _mm512_loadu_si512(y + pos));
        const __m512i ny1 = _mm512_xor_si512(x1, _mm512_loadu_si512(y + pos + 64u));
        const __m512i ny2 = _mm512_xor_si512(x2, _mm512_loadu_si512(y + pos + 128u));
        const __m512i ny3 = _mm512_xor_si512(x3, _mm512_loadu_si512(y + pos + 192u));
        _mm512_storeu_si512(y + pos, ny0);
        _mm512_storeu_si512(y + pos + 64u, ny1);
        _mm512_storeu_si512(y + pos + 128u, ny2);
        _mm512_storeu_si512(y + pos + 192u, ny3);
        __m512i w0, w1, w2, w3;
        mul32_wire256<Kind>(ny0, ny1, ny2, ny3, v, w0, w1, w2, w3);
        _mm512_storeu_si512(x + pos, _mm512_xor_si512(x0, w0));
        _mm512_storeu_si512(x + pos + 64u, _mm512_xor_si512(x1, w1));
        _mm512_storeu_si512(x + pos + 128u, _mm512_xor_si512(x2, w2));
        _mm512_storeu_si512(x + pos + 192u, _mm512_xor_si512(x3, w3));
    }
    if (pos + 128u <= bytes) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i x0 = _mm256_loadu_si256(xp);
        const __m256i x1 = _mm256_loadu_si256(xp + 1);
        const __m256i x2 = _mm256_loadu_si256(xp + 2);
        const __m256i x3 = _mm256_loadu_si256(xp + 3);
        const __m256i ny0 = _mm256_xor_si256(x0, _mm256_loadu_si256(yp));
        const __m256i ny1 = _mm256_xor_si256(x1, _mm256_loadu_si256(yp + 1));
        const __m256i ny2 = _mm256_xor_si256(x2, _mm256_loadu_si256(yp + 2));
        const __m256i ny3 = _mm256_xor_si256(x3, _mm256_loadu_si256(yp + 3));
        _mm256_storeu_si256(yp, ny0); _mm256_storeu_si256(yp + 1, ny1);
        _mm256_storeu_si256(yp + 2, ny2); _mm256_storeu_si256(yp + 3, ny3);
        __m256i c0, c1, c2, c3;
        mul32_kind_256<Kind>(ny0, ny1, ny2, ny3, v, c0, c1, c2, c3);
        _mm256_storeu_si256(xp, _mm256_xor_si256(x0, c0));
        _mm256_storeu_si256(xp + 1, _mm256_xor_si256(x1, c1));
        _mm256_storeu_si256(xp + 2, _mm256_xor_si256(x2, c2));
        _mm256_storeu_si256(xp + 3, _mm256_xor_si256(x3, c3));
    }
}

template <Twiddle32Kind Kind>
CHEETAH_NOINLINE void tower32_r2_fwd_loop(uint8_t* __restrict x, uint8_t* __restrict y,
                                          const Tower32Twiddle& tw, size_t bytes) noexcept {
    const Tw32Vec512 v = bc_tower32_512(tw);
    tower32_r2_fwd_row<Kind>(x, y, v, bytes);
}

void avx512_tower32_r2_fwd(uint8_t* __restrict x, uint8_t* __restrict y,
                           const Tower32Twiddle& tw, size_t bytes) noexcept {
    switch (tw.kind) {
        case Twiddle32Kind::Zero:
        case Twiddle32Kind::One:
        case Twiddle32Kind::GF256:
        case Twiddle32Kind::GF65536: avx512_tower16_r2_fwd(x, y, tw.m0, bytes); return;
        case Twiddle32Kind::ImaginaryV: tower32_r2_fwd_loop<Twiddle32Kind::ImaginaryV>(x, y, tw, bytes); return;
        case Twiddle32Kind::DiagonalV: tower32_r2_fwd_loop<Twiddle32Kind::DiagonalV>(x, y, tw, bytes); return;
        case Twiddle32Kind::General32: tower32_r2_fwd_loop<Twiddle32Kind::General32>(x, y, tw, bytes); return;
    }
}

template <Twiddle32Kind Kind>
CHEETAH_NOINLINE void tower32_r2_inv_loop(uint8_t* __restrict x, uint8_t* __restrict y,
                                          const Tower32Twiddle& tw, size_t bytes) noexcept {
    const Tw32Vec512 v = bc_tower32_512(tw);
    tower32_r2_inv_row<Kind>(x, y, v, bytes);
}

void avx512_tower32_r2_inv(uint8_t* __restrict x, uint8_t* __restrict y,
                           const Tower32Twiddle& tw, size_t bytes) noexcept {
    switch (tw.kind) {
        case Twiddle32Kind::Zero:
        case Twiddle32Kind::One:
        case Twiddle32Kind::GF256:
        case Twiddle32Kind::GF65536: avx512_tower16_r2_inv(x, y, tw.m0, bytes); return;
        case Twiddle32Kind::ImaginaryV: tower32_r2_inv_loop<Twiddle32Kind::ImaginaryV>(x, y, tw, bytes); return;
        case Twiddle32Kind::DiagonalV: tower32_r2_inv_loop<Twiddle32Kind::DiagonalV>(x, y, tw, bytes); return;
        case Twiddle32Kind::General32: tower32_r2_inv_loop<Twiddle32Kind::General32>(x, y, tw, bytes); return;
    }
}

void avx512_tower32_r2_fwd_lo_only(uint8_t* __restrict x, const uint8_t* __restrict y,
                                   const Tower32Twiddle& tw, size_t bytes) noexcept {
    avx512_tower32_scale_xor(x, y, tw, bytes);
}

template <Twiddle32Kind Kind>
CHEETAH_NOINLINE void tower32_r2_inv_zero_hi_loop(uint8_t* __restrict x, uint8_t* __restrict y,
                                                  const Tower32Twiddle& tw_1xor, size_t bytes) noexcept {
    const Tw32Vec512 v = bc_tower32_512(tw_1xor);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i x0 = _mm512_loadu_si512(x + pos);
        const __m512i x1 = _mm512_loadu_si512(x + pos + 64u);
        const __m512i x2 = _mm512_loadu_si512(x + pos + 128u);
        const __m512i x3 = _mm512_loadu_si512(x + pos + 192u);
        _mm512_storeu_si512(y + pos, x0);
        _mm512_storeu_si512(y + pos + 64u, x1);
        _mm512_storeu_si512(y + pos + 128u, x2);
        _mm512_storeu_si512(y + pos + 192u, x3);
        __m512i o0, o1, o2, o3;
        mul32_wire256<Kind>(x0, x1, x2, x3, v, o0, o1, o2, o3);
        _mm512_storeu_si512(x + pos, o0);
        _mm512_storeu_si512(x + pos + 64u, o1);
        _mm512_storeu_si512(x + pos + 128u, o2);
        _mm512_storeu_si512(x + pos + 192u, o3);
    }
    if (pos + 128u <= bytes) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i x0 = _mm256_loadu_si256(xp);
        const __m256i x1 = _mm256_loadu_si256(xp + 1);
        const __m256i x2 = _mm256_loadu_si256(xp + 2);
        const __m256i x3 = _mm256_loadu_si256(xp + 3);
        _mm256_storeu_si256(yp, x0); _mm256_storeu_si256(yp + 1, x1);
        _mm256_storeu_si256(yp + 2, x2); _mm256_storeu_si256(yp + 3, x3);
        __m256i c0, c1, c2, c3;
        mul32_kind_256<Kind>(x0, x1, x2, x3, v, c0, c1, c2, c3);
        _mm256_storeu_si256(xp, c0); _mm256_storeu_si256(xp + 1, c1);
        _mm256_storeu_si256(xp + 2, c2); _mm256_storeu_si256(xp + 3, c3);
    }
}

void avx512_tower32_r2_inv_zero_hi(uint8_t* __restrict x, uint8_t* __restrict y,
                                   const Tower32Twiddle& tw_1xor, size_t bytes) noexcept {
    switch (tw_1xor.kind) {
        case Twiddle32Kind::Zero:
            avx512_copy_mem(y, x, bytes);
            std::memset(x, 0, bytes);
            return;
        case Twiddle32Kind::One:
            avx512_copy_mem(y, x, bytes);
            return;
        case Twiddle32Kind::GF256:
            avx512_copy_mem(y, x, bytes);
            sub_scale_512(x, x, tw_1xor.m0.k0, bytes);
            return;
        case Twiddle32Kind::GF65536:
            avx512_copy_mem(y, x, bytes);
            tower16_scale_mem(x, x, tw_1xor.m0, bytes);
            return;
        case Twiddle32Kind::ImaginaryV:
            tower32_r2_inv_zero_hi_loop<Twiddle32Kind::ImaginaryV>(x, y, tw_1xor, bytes);
            return;
        case Twiddle32Kind::DiagonalV:
            tower32_r2_inv_zero_hi_loop<Twiddle32Kind::DiagonalV>(x, y, tw_1xor, bytes);
            return;
        case Twiddle32Kind::General32:
            tower32_r2_inv_zero_hi_loop<Twiddle32Kind::General32>(x, y, tw_1xor, bytes);
            return;
    }
}

template <Twiddle32Kind Kind>
CHEETAH_NOINLINE void tower32_r2_fwd_oop_loop(uint8_t* __restrict dx, uint8_t* __restrict dy,
                                              const uint8_t* __restrict sx, const uint8_t* __restrict sy,
                                              const Tower32Twiddle& tw, size_t bytes) noexcept {
    const Tw32Vec512 v = bc_tower32_512(tw);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i y0 = _mm512_loadu_si512(sy + pos);
        const __m512i y1 = _mm512_loadu_si512(sy + pos + 64u);
        const __m512i y2 = _mm512_loadu_si512(sy + pos + 128u);
        const __m512i y3 = _mm512_loadu_si512(sy + pos + 192u);
        __m512i w0, w1, w2, w3;
        mul32_wire256<Kind>(y0, y1, y2, y3, v, w0, w1, w2, w3);
        const __m512i nx0 = _mm512_xor_si512(_mm512_loadu_si512(sx + pos), w0);
        const __m512i nx1 = _mm512_xor_si512(_mm512_loadu_si512(sx + pos + 64u), w1);
        const __m512i nx2 = _mm512_xor_si512(_mm512_loadu_si512(sx + pos + 128u), w2);
        const __m512i nx3 = _mm512_xor_si512(_mm512_loadu_si512(sx + pos + 192u), w3);
        _mm512_storeu_si512(dx + pos, nx0); _mm512_storeu_si512(dy + pos, _mm512_xor_si512(nx0, y0));
        _mm512_storeu_si512(dx + pos + 64u, nx1); _mm512_storeu_si512(dy + pos + 64u, _mm512_xor_si512(nx1, y1));
        _mm512_storeu_si512(dx + pos + 128u, nx2); _mm512_storeu_si512(dy + pos + 128u, _mm512_xor_si512(nx2, y2));
        _mm512_storeu_si512(dx + pos + 192u, nx3); _mm512_storeu_si512(dy + pos + 192u, _mm512_xor_si512(nx3, y3));
    }
    if (pos + 128u <= bytes) {
        const auto* sxp = reinterpret_cast<const __m256i*>(sx + pos);
        const auto* syp = reinterpret_cast<const __m256i*>(sy + pos);
        auto* dxp = reinterpret_cast<__m256i*>(dx + pos);
        auto* dyp = reinterpret_cast<__m256i*>(dy + pos);
        const __m256i y0 = _mm256_loadu_si256(syp);
        const __m256i y1 = _mm256_loadu_si256(syp + 1);
        const __m256i y2 = _mm256_loadu_si256(syp + 2);
        const __m256i y3 = _mm256_loadu_si256(syp + 3);
        __m256i c0, c1, c2, c3;
        mul32_kind_256<Kind>(y0, y1, y2, y3, v, c0, c1, c2, c3);
        const __m256i nx0 = _mm256_xor_si256(_mm256_loadu_si256(sxp), c0);
        const __m256i nx1 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 1), c1);
        const __m256i nx2 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 2), c2);
        const __m256i nx3 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 3), c3);
        _mm256_storeu_si256(dxp, nx0); _mm256_storeu_si256(dyp, _mm256_xor_si256(nx0, y0));
        _mm256_storeu_si256(dxp + 1, nx1); _mm256_storeu_si256(dyp + 1, _mm256_xor_si256(nx1, y1));
        _mm256_storeu_si256(dxp + 2, nx2); _mm256_storeu_si256(dyp + 2, _mm256_xor_si256(nx2, y2));
        _mm256_storeu_si256(dxp + 3, nx3); _mm256_storeu_si256(dyp + 3, _mm256_xor_si256(nx3, y3));
    }
}

void avx512_tower32_r2_fwd_oop(uint8_t* __restrict dx, uint8_t* __restrict dy,
                               const uint8_t* __restrict sx, const uint8_t* __restrict sy,
                               const Tower32Twiddle& tw, size_t bytes) noexcept {
    switch (tw.kind) {
        case Twiddle32Kind::Zero:
        case Twiddle32Kind::One:
        case Twiddle32Kind::GF256:
        case Twiddle32Kind::GF65536: avx512_tower16_r2_fwd_oop(dx, dy, sx, sy, tw.m0, bytes); return;
        case Twiddle32Kind::ImaginaryV: tower32_r2_fwd_oop_loop<Twiddle32Kind::ImaginaryV>(dx, dy, sx, sy, tw, bytes); return;
        case Twiddle32Kind::DiagonalV: tower32_r2_fwd_oop_loop<Twiddle32Kind::DiagonalV>(dx, dy, sx, sy, tw, bytes); return;
        case Twiddle32Kind::General32: tower32_r2_fwd_oop_loop<Twiddle32Kind::General32>(dx, dy, sx, sy, tw, bytes); return;
    }
}

template <Twiddle32Kind Kind>
CHEETAH_NOINLINE void tower32_r2_inv_xor_acc_loop(uint8_t* __restrict ax, uint8_t* __restrict ay,
                                                  const uint8_t* __restrict tx, const uint8_t* __restrict ty,
                                                  const Tower32Twiddle& tw, size_t bytes) noexcept {
    const Tw32Vec512 v = bc_tower32_512(tw);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        const __m512i x0 = _mm512_loadu_si512(tx + pos);
        const __m512i x1 = _mm512_loadu_si512(tx + pos + 64u);
        const __m512i x2 = _mm512_loadu_si512(tx + pos + 128u);
        const __m512i x3 = _mm512_loadu_si512(tx + pos + 192u);
        const __m512i ny0 = _mm512_xor_si512(x0, _mm512_loadu_si512(ty + pos));
        const __m512i ny1 = _mm512_xor_si512(x1, _mm512_loadu_si512(ty + pos + 64u));
        const __m512i ny2 = _mm512_xor_si512(x2, _mm512_loadu_si512(ty + pos + 128u));
        const __m512i ny3 = _mm512_xor_si512(x3, _mm512_loadu_si512(ty + pos + 192u));
        _mm512_storeu_si512(ay + pos, _mm512_xor_si512(_mm512_loadu_si512(ay + pos), ny0));
        _mm512_storeu_si512(ay + pos + 64u, _mm512_xor_si512(_mm512_loadu_si512(ay + pos + 64u), ny1));
        _mm512_storeu_si512(ay + pos + 128u, _mm512_xor_si512(_mm512_loadu_si512(ay + pos + 128u), ny2));
        _mm512_storeu_si512(ay + pos + 192u, _mm512_xor_si512(_mm512_loadu_si512(ay + pos + 192u), ny3));
        __m512i w0, w1, w2, w3;
        mul32_wire256<Kind>(ny0, ny1, ny2, ny3, v, w0, w1, w2, w3);
        _mm512_storeu_si512(ax + pos, _mm512_ternarylogic_epi32(_mm512_loadu_si512(ax + pos), x0, w0, 0x96));
        _mm512_storeu_si512(ax + pos + 64u, _mm512_ternarylogic_epi32(_mm512_loadu_si512(ax + pos + 64u), x1, w1, 0x96));
        _mm512_storeu_si512(ax + pos + 128u, _mm512_ternarylogic_epi32(_mm512_loadu_si512(ax + pos + 128u), x2, w2, 0x96));
        _mm512_storeu_si512(ax + pos + 192u, _mm512_ternarylogic_epi32(_mm512_loadu_si512(ax + pos + 192u), x3, w3, 0x96));
    }
    if (pos + 128u <= bytes) {
        auto* axp = reinterpret_cast<__m256i*>(ax + pos);
        auto* ayp = reinterpret_cast<__m256i*>(ay + pos);
        const auto* txp = reinterpret_cast<const __m256i*>(tx + pos);
        const auto* typ = reinterpret_cast<const __m256i*>(ty + pos);
        const __m256i x0 = _mm256_loadu_si256(txp);
        const __m256i x1 = _mm256_loadu_si256(txp + 1);
        const __m256i x2 = _mm256_loadu_si256(txp + 2);
        const __m256i x3 = _mm256_loadu_si256(txp + 3);
        const __m256i ny0 = _mm256_xor_si256(x0, _mm256_loadu_si256(typ));
        const __m256i ny1 = _mm256_xor_si256(x1, _mm256_loadu_si256(typ + 1));
        const __m256i ny2 = _mm256_xor_si256(x2, _mm256_loadu_si256(typ + 2));
        const __m256i ny3 = _mm256_xor_si256(x3, _mm256_loadu_si256(typ + 3));
        _mm256_storeu_si256(ayp, _mm256_xor_si256(_mm256_loadu_si256(ayp), ny0));
        _mm256_storeu_si256(ayp + 1, _mm256_xor_si256(_mm256_loadu_si256(ayp + 1), ny1));
        _mm256_storeu_si256(ayp + 2, _mm256_xor_si256(_mm256_loadu_si256(ayp + 2), ny2));
        _mm256_storeu_si256(ayp + 3, _mm256_xor_si256(_mm256_loadu_si256(ayp + 3), ny3));
        __m256i c0, c1, c2, c3;
        mul32_kind_256<Kind>(ny0, ny1, ny2, ny3, v, c0, c1, c2, c3);
        _mm256_storeu_si256(axp, _mm256_ternarylogic_epi32(_mm256_loadu_si256(axp), x0, c0, 0x96));
        _mm256_storeu_si256(axp + 1, _mm256_ternarylogic_epi32(_mm256_loadu_si256(axp + 1), x1, c1, 0x96));
        _mm256_storeu_si256(axp + 2, _mm256_ternarylogic_epi32(_mm256_loadu_si256(axp + 2), x2, c2, 0x96));
        _mm256_storeu_si256(axp + 3, _mm256_ternarylogic_epi32(_mm256_loadu_si256(axp + 3), x3, c3, 0x96));
    }
}

void avx512_tower32_r2_inv_xor_acc(uint8_t* __restrict ax, uint8_t* __restrict ay,
                                   const uint8_t* __restrict tx, const uint8_t* __restrict ty,
                                   const Tower32Twiddle& tw, size_t bytes) noexcept {
    switch (tw.kind) {
        case Twiddle32Kind::Zero:
        case Twiddle32Kind::One:
        case Twiddle32Kind::GF256:
        case Twiddle32Kind::GF65536: avx512_tower16_r2_inv_xor_acc(ax, ay, tx, ty, tw.m0, bytes); return;
        case Twiddle32Kind::ImaginaryV: tower32_r2_inv_xor_acc_loop<Twiddle32Kind::ImaginaryV>(ax, ay, tx, ty, tw, bytes); return;
        case Twiddle32Kind::DiagonalV: tower32_r2_inv_xor_acc_loop<Twiddle32Kind::DiagonalV>(ax, ay, tx, ty, tw, bytes); return;
        case Twiddle32Kind::General32: tower32_r2_inv_xor_acc_loop<Twiddle32Kind::General32>(ax, ay, tx, ty, tw, bytes); return;
    }
}

// ============================================================================
// Pure-XOR Cantor Formal Derivative (512-bit ZMM + vpternlogd 2-source fusion)
// ============================================================================

CHEETAH_NOINLINE void avx512_xor_srcs_range(uint8_t* __restrict dst,
                                            const uint8_t* const* __restrict srcs,
                                            uint32_t cnt,
                                            size_t col_begin,
                                            size_t vec_end) noexcept {
    size_t off = col_begin;
    for (; off + 128u <= vec_end; off += 128u) {
        __m512i a0 = _mm512_loadu_si512(srcs[0] + off);
        __m512i a1 = _mm512_loadu_si512(srcs[0] + off + 64u);
        uint32_t k = 1u;
        for (; k + 1u < cnt; k += 2u) {
            a0 = _mm512_ternarylogic_epi64(a0, _mm512_loadu_si512(srcs[k] + off),
                                           _mm512_loadu_si512(srcs[k + 1u] + off), 0x96);
            a1 = _mm512_ternarylogic_epi64(a1, _mm512_loadu_si512(srcs[k] + off + 64u),
                                           _mm512_loadu_si512(srcs[k + 1u] + off + 64u), 0x96);
        }
        if (k < cnt) {
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(srcs[k] + off));
            a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(srcs[k] + off + 64u));
        }
        _mm512_storeu_si512(dst + off, a0);
        _mm512_storeu_si512(dst + off + 64u, a1);
    }
    if (off + 64u <= vec_end) {
        __m512i a0 = _mm512_loadu_si512(srcs[0] + off);
        uint32_t k = 1u;
        for (; k + 1u < cnt; k += 2u) {
            a0 = _mm512_ternarylogic_epi64(a0, _mm512_loadu_si512(srcs[k] + off),
                                           _mm512_loadu_si512(srcs[k + 1u] + off), 0x96);
        }
        if (k < cnt) a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(srcs[k] + off));
        _mm512_storeu_si512(dst + off, a0);
        off += 64u;
    }
    if (off + 32u <= vec_end) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + off));
        for (uint32_t k = 1u; k < cnt; ++k) {
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[k] + off)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
    }
}

CHEETAH_NOINLINE void avx512_formal_deriv_cantor_range(uint8_t* slab, uint32_t n, size_t stride,
                                                       size_t col_begin, size_t col_end) noexcept {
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
        avx512_xor_srcs_range(dst, srcs, cnt, col_begin, vec_end);
    }
}

CHEETAH_NOINLINE void avx512_formal_deriv_cantor_row(uint8_t* slab, uint32_t r,
                                                     uint32_t n, size_t stride) noexcept {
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
    avx512_xor_srcs_range(dst, srcs, cnt, 0u, vec_bytes);
}

// ============================================================================
// Streaming 1..4-Output Barycentric MAC (Tower32Twiddle & LinTw32, 256B ZMM)
// ============================================================================

static CHEETAH_FORCE_INLINE LinTw32 tower32_to_lin(const Tower32Twiddle& tw) noexcept {
    switch (tw.kind) {
        case Twiddle32Kind::Zero:
            return LinTw32{{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};
        case Twiddle32Kind::One:
            return LinTw32{{1u, 0u, 1u, 0u, 0u, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};
        case Twiddle32Kind::GF256:
        case Twiddle32Kind::GF65536:
            return LinTw32{{tw.m0.k0, tw.m0.k1, tw.m0.k2, 0u, 0u, 0u,
                            tw.m0.k0, tw.m0.k1, tw.m0.k2, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};
        case Twiddle32Kind::ImaginaryV:
            return LinTw32{{0u, 0u, 0u, tw.m1.k0, tw.m1.k1, tw.m1.k2,
                            tw.m2.k0, tw.m2.k1, tw.m2.k2, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};
        case Twiddle32Kind::DiagonalV:
            return LinTw32{{tw.m0.k0, tw.m0.k1, tw.m0.k2, tw.m1.k0, tw.m1.k1, tw.m1.k2,
                            0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};
        case Twiddle32Kind::General32:
        default:
            return LinTw32{{tw.m0.k0, tw.m0.k1, tw.m0.k2, tw.m1.k0, tw.m1.k1, tw.m1.k2,
                            tw.m2.k0, tw.m2.k1, tw.m2.k2, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};
    }
}

static CHEETAH_FORCE_INLINE void acc_lin32_planes_512(
    __m512i& acc0, __m512i& acc1, __m512i& acc2, __m512i& acc3,
    __m512i a0, __m512i a1, __m512i a2, __m512i a3,
    const LinTw32& tw) noexcept {
    const __m512i p0_0 = gf256_mul_m512(a0, bc_u8_512(tw.k[0]));
    const __m512i p0_1 = gf256_mul_m512(a1, bc_u8_512(tw.k[1]));
    const __m512i p0_2 = gf256_mul_m512(_mm512_xor_si512(a0, a1), bc_u8_512(tw.k[2]));
    const __m512i p0_lo = _mm512_xor_si512(p0_0, p0_1);
    const __m512i p0_hi = _mm512_xor_si512(p0_0, p0_2);

    const __m512i p1_0 = gf256_mul_m512(a2, bc_u8_512(tw.k[3]));
    const __m512i p1_1 = gf256_mul_m512(a3, bc_u8_512(tw.k[4]));
    const __m512i p1_2 = gf256_mul_m512(_mm512_xor_si512(a2, a3), bc_u8_512(tw.k[5]));
    acc0 = _mm512_ternarylogic_epi32(acc0, p0_lo, _mm512_xor_si512(p1_0, p1_1), 0x96);
    acc1 = _mm512_ternarylogic_epi32(acc1, p0_hi, _mm512_xor_si512(p1_0, p1_2), 0x96);

    const __m512i s0 = _mm512_xor_si512(a0, a2);
    const __m512i s1 = _mm512_xor_si512(a1, a3);
    const __m512i p2_0 = gf256_mul_m512(s0, bc_u8_512(tw.k[6]));
    const __m512i p2_1 = gf256_mul_m512(s1, bc_u8_512(tw.k[7]));
    const __m512i p2_2 = gf256_mul_m512(_mm512_xor_si512(s0, s1), bc_u8_512(tw.k[8]));
    acc2 = _mm512_ternarylogic_epi32(acc2, p0_lo, _mm512_xor_si512(p2_0, p2_1), 0x96);
    acc3 = _mm512_ternarylogic_epi32(acc3, p0_hi, _mm512_xor_si512(p2_0, p2_2), 0x96);
}

static CHEETAH_FORCE_INLINE void acc_lin32_planes_256(
    __m256i& acc0, __m256i& acc1, __m256i& acc2, __m256i& acc3,
    __m256i a0, __m256i a1, __m256i a2, __m256i a3,
    const LinTw32& tw) noexcept {
    const __m256i p0_0 = gf256_mul_m256(a0, bc_u8_256(tw.k[0]));
    const __m256i p0_1 = gf256_mul_m256(a1, bc_u8_256(tw.k[1]));
    const __m256i p0_2 = gf256_mul_m256(_mm256_xor_si256(a0, a1), bc_u8_256(tw.k[2]));
    const __m256i p0_lo = _mm256_xor_si256(p0_0, p0_1);
    const __m256i p0_hi = _mm256_xor_si256(p0_0, p0_2);

    const __m256i p1_0 = gf256_mul_m256(a2, bc_u8_256(tw.k[3]));
    const __m256i p1_1 = gf256_mul_m256(a3, bc_u8_256(tw.k[4]));
    const __m256i p1_2 = gf256_mul_m256(_mm256_xor_si256(a2, a3), bc_u8_256(tw.k[5]));
    acc0 = _mm256_ternarylogic_epi32(acc0, p0_lo, _mm256_xor_si256(p1_0, p1_1), 0x96);
    acc1 = _mm256_ternarylogic_epi32(acc1, p0_hi, _mm256_xor_si256(p1_0, p1_2), 0x96);

    const __m256i s0 = _mm256_xor_si256(a0, a2);
    const __m256i s1 = _mm256_xor_si256(a1, a3);
    const __m256i p2_0 = gf256_mul_m256(s0, bc_u8_256(tw.k[6]));
    const __m256i p2_1 = gf256_mul_m256(s1, bc_u8_256(tw.k[7]));
    const __m256i p2_2 = gf256_mul_m256(_mm256_xor_si256(s0, s1), bc_u8_256(tw.k[8]));
    acc2 = _mm256_ternarylogic_epi32(acc2, p0_lo, _mm256_xor_si256(p2_0, p2_1), 0x96);
    acc3 = _mm256_ternarylogic_epi32(acc3, p0_hi, _mm256_xor_si256(p2_0, p2_2), 0x96);
}

static CHEETAH_FORCE_INLINE void acc_lin32_planes_128(
    __m128i& acc0, __m128i& acc1, __m128i& acc2, __m128i& acc3,
    __m128i a0, __m128i a1, __m128i a2, __m128i a3,
    const LinTw32& tw) noexcept {
    const __m128i p0_0 = gf256_mul_m128(a0, bc_u8_128(tw.k[0]));
    const __m128i p0_1 = gf256_mul_m128(a1, bc_u8_128(tw.k[1]));
    const __m128i p0_2 = gf256_mul_m128(_mm_xor_si128(a0, a1), bc_u8_128(tw.k[2]));
    const __m128i p0_lo = _mm_xor_si128(p0_0, p0_1);
    const __m128i p0_hi = _mm_xor_si128(p0_0, p0_2);

    const __m128i p1_0 = gf256_mul_m128(a2, bc_u8_128(tw.k[3]));
    const __m128i p1_1 = gf256_mul_m128(a3, bc_u8_128(tw.k[4]));
    const __m128i p1_2 = gf256_mul_m128(_mm_xor_si128(a2, a3), bc_u8_128(tw.k[5]));
    acc0 = _mm_ternarylogic_epi32(acc0, p0_lo, _mm_xor_si128(p1_0, p1_1), 0x96);
    acc1 = _mm_ternarylogic_epi32(acc1, p0_hi, _mm_xor_si128(p1_0, p1_2), 0x96);

    const __m128i s0 = _mm_xor_si128(a0, a2);
    const __m128i s1 = _mm_xor_si128(a1, a3);
    const __m128i p2_0 = gf256_mul_m128(s0, bc_u8_128(tw.k[6]));
    const __m128i p2_1 = gf256_mul_m128(s1, bc_u8_128(tw.k[7]));
    const __m128i p2_2 = gf256_mul_m128(_mm_xor_si128(s0, s1), bc_u8_128(tw.k[8]));
    acc2 = _mm_ternarylogic_epi32(acc2, p0_lo, _mm_xor_si128(p2_0, p2_1), 0x96);
    acc3 = _mm_ternarylogic_epi32(acc3, p0_hi, _mm_xor_si128(p2_0, p2_2), 0x96);
}

static CHEETAH_FORCE_INLINE void load_planar32_256B_unpack(
    const uint8_t* p, __m512i& a0, __m512i& a1, __m512i& a2, __m512i& a3) noexcept {
    const __m512i p0_01 = _mm512_loadu_si512(p);
    const __m512i p0_23 = _mm512_loadu_si512(p + 64u);
    const __m512i p1_01 = _mm512_loadu_si512(p + 128u);
    const __m512i p1_23 = _mm512_loadu_si512(p + 192u);
    a0 = _mm512_shuffle_i64x2(p0_01, p1_01, 0x44);
    a1 = _mm512_shuffle_i64x2(p0_01, p1_01, 0xEE);
    a2 = _mm512_shuffle_i64x2(p0_23, p1_23, 0x44);
    a3 = _mm512_shuffle_i64x2(p0_23, p1_23, 0xEE);
}

static CHEETAH_FORCE_INLINE void store_planar32_256B_opt(
    uint8_t* dst, __m512i c0, __m512i c1, __m512i c2, __m512i c3, bool nt_store) noexcept {
    const __m512i w0 = _mm512_shuffle_i64x2(c0, c1, 0x44);
    const __m512i w1 = _mm512_shuffle_i64x2(c2, c3, 0x44);
    const __m512i w2 = _mm512_shuffle_i64x2(c0, c1, 0xEE);
    const __m512i w3 = _mm512_shuffle_i64x2(c2, c3, 0xEE);
    const bool nt64 = nt_store && ((reinterpret_cast<uintptr_t>(dst) & uintptr_t(63u)) == 0u);
    store64_opt(dst, w0, nt64);
    store64_opt(dst + 64u, w1, nt64);
    store64_opt(dst + 128u, w2, nt64);
    store64_opt(dst + 192u, w3, nt64);
}

CHEETAH_NOINLINE void bary32_accum_tw_tail64(
    uint8_t* __restrict dst, const uint8_t* const* __restrict srcs,
    const Tower32Twiddle* __restrict tw, uint32_t count, size_t tail_off,
    bool first_batch) noexcept {
    const auto* dp_in = reinterpret_cast<const __m128i*>(dst + tail_off);
    __m128i acc0 = first_batch ? _mm_setzero_si128() : _mm_loadu_si128(dp_in);
    __m128i acc1 = first_batch ? _mm_setzero_si128() : _mm_loadu_si128(dp_in + 1);
    __m128i acc2 = first_batch ? _mm_setzero_si128() : _mm_loadu_si128(dp_in + 2);
    __m128i acc3 = first_batch ? _mm_setzero_si128() : _mm_loadu_si128(dp_in + 3);
    for (uint32_t j = 0u; j < count; ++j) {
        const auto* sp = reinterpret_cast<const __m128i*>(srcs[j] + tail_off);
        const LinTw32 ltw = tower32_to_lin(tw[j]);
        acc_lin32_planes_128(acc0, acc1, acc2, acc3,
                             _mm_loadu_si128(sp), _mm_loadu_si128(sp + 1),
                             _mm_loadu_si128(sp + 2), _mm_loadu_si128(sp + 3), ltw);
    }
    auto* dp = reinterpret_cast<__m128i*>(dst + tail_off);
    _mm_storeu_si128(dp, acc0);
    _mm_storeu_si128(dp + 1, acc1);
    _mm_storeu_si128(dp + 2, acc2);
    _mm_storeu_si128(dp + 3, acc3);
}

CHEETAH_NOINLINE void bary32_accum_1_reg(
    uint8_t* __restrict dst0, const uint8_t* const* __restrict srcs,
    const Tower32Twiddle* __restrict tw0, uint32_t count, size_t off, size_t full128,
    bool first_batch, bool nt_store) noexcept {
    size_t pos = 0u;
    for (; pos + 256u <= full128; pos += 256u) {
        const size_t cur = off + pos;
        __m512i acc0, acc1, acc2, acc3;
        if (first_batch) {
            acc0 = acc1 = acc2 = acc3 = _mm512_setzero_si512();
        } else {
            load_planar32_256B_unpack(dst0 + cur, acc0, acc1, acc2, acc3);
        }
        for (uint32_t j = 0u; j < count; ++j) {
            __m512i a0, a1, a2, a3;
            load_planar32_256B_unpack(srcs[j] + cur, a0, a1, a2, a3);
            const LinTw32 ltw = tower32_to_lin(tw0[j]);
            acc_lin32_planes_512(acc0, acc1, acc2, acc3, a0, a1, a2, a3, ltw);
        }
        store_planar32_256B_opt(dst0 + cur, acc0, acc1, acc2, acc3, nt_store);
    }
    if (pos + 128u <= full128) {
        const size_t cur = off + pos;
        const auto* dp = reinterpret_cast<const __m256i*>(dst0 + cur);
        __m256i acc0 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp);
        __m256i acc1 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp + 1);
        __m256i acc2 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp + 2);
        __m256i acc3 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp + 3);
        for (uint32_t j = 0u; j < count; ++j) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + cur);
            const LinTw32 ltw = tower32_to_lin(tw0[j]);
            acc_lin32_planes_256(acc0, acc1, acc2, acc3,
                                 _mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1),
                                 _mm256_loadu_si256(sp + 2), _mm256_loadu_si256(sp + 3), ltw);
        }
        store128_opt(dst0 + cur, acc0, acc1, acc2, acc3, nt_store);
    }
}

CHEETAH_NOINLINE void bary32_accum_2_reg(
    uint8_t* __restrict dst0, uint8_t* __restrict dst1,
    const uint8_t* const* __restrict srcs,
    const Tower32Twiddle* __restrict tw0, const Tower32Twiddle* __restrict tw1,
    uint32_t count, size_t off, size_t full128,
    bool first_batch, bool nt_store) noexcept {
    size_t pos = 0u;
    for (; pos + 256u <= full128; pos += 256u) {
        const size_t cur = off + pos;
        __m512i a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3;
        if (first_batch) {
            a0_0 = a0_1 = a0_2 = a0_3 = _mm512_setzero_si512();
            a1_0 = a1_1 = a1_2 = a1_3 = _mm512_setzero_si512();
        } else {
            load_planar32_256B_unpack(dst0 + cur, a0_0, a0_1, a0_2, a0_3);
            load_planar32_256B_unpack(dst1 + cur, a1_0, a1_1, a1_2, a1_3);
        }
        for (uint32_t j = 0u; j < count; ++j) {
            __m512i x0, x1, x2, x3;
            load_planar32_256B_unpack(srcs[j] + cur, x0, x1, x2, x3);
            const LinTw32 l0 = tower32_to_lin(tw0[j]);
            const LinTw32 l1 = tower32_to_lin(tw1[j]);
            acc_lin32_planes_512(a0_0, a0_1, a0_2, a0_3, x0, x1, x2, x3, l0);
            acc_lin32_planes_512(a1_0, a1_1, a1_2, a1_3, x0, x1, x2, x3, l1);
        }
        store_planar32_256B_opt(dst0 + cur, a0_0, a0_1, a0_2, a0_3, nt_store);
        store_planar32_256B_opt(dst1 + cur, a1_0, a1_1, a1_2, a1_3, nt_store);
    }
    if (pos + 128u <= full128) {
        const size_t cur = off + pos;
        const auto* d0p = reinterpret_cast<const __m256i*>(dst0 + cur);
        const auto* d1p = reinterpret_cast<const __m256i*>(dst1 + cur);
        __m256i a0_0 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(d0p);
        __m256i a0_1 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(d0p + 1);
        __m256i a0_2 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(d0p + 2);
        __m256i a0_3 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(d0p + 3);
        __m256i a1_0 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(d1p);
        __m256i a1_1 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(d1p + 1);
        __m256i a1_2 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(d1p + 2);
        __m256i a1_3 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(d1p + 3);
        for (uint32_t j = 0u; j < count; ++j) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + cur);
            const __m256i x0 = _mm256_loadu_si256(sp), x1 = _mm256_loadu_si256(sp + 1);
            const __m256i x2 = _mm256_loadu_si256(sp + 2), x3 = _mm256_loadu_si256(sp + 3);
            acc_lin32_planes_256(a0_0, a0_1, a0_2, a0_3, x0, x1, x2, x3, tower32_to_lin(tw0[j]));
            acc_lin32_planes_256(a1_0, a1_1, a1_2, a1_3, x0, x1, x2, x3, tower32_to_lin(tw1[j]));
        }
        store128_opt(dst0 + cur, a0_0, a0_1, a0_2, a0_3, nt_store);
        store128_opt(dst1 + cur, a1_0, a1_1, a1_2, a1_3, nt_store);
    }
}

void avx512_bary32_accum_k(uint32_t k_out,
                           uint8_t* const* __restrict dsts,
                           const uint8_t* const* __restrict srcs,
                           const Tower32Twiddle* const* __restrict tws,
                           uint32_t count, size_t off, size_t len,
                           bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) {
            for (uint32_t d = 0u; d < k_out; ++d) std::memset(dsts[d] + off, 0, len);
        }
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        uint32_t d = 0u;
        for (; d + 1u < k_out; d += 2u) {
            bary32_accum_2_reg(dsts[d], dsts[d + 1u], srcs, tws[d], tws[d + 1u],
                               count, off, full128, first_batch, nt_store);
        }
        if (d < k_out) {
            bary32_accum_1_reg(dsts[d], srcs, tws[d], count, off, full128, first_batch, nt_store);
        }
    }
    if ((len & size_t(64u)) != 0u) {
        const size_t tail_off = off + full128;
        for (uint32_t d = 0u; d < k_out; ++d) {
            bary32_accum_tw_tail64(dsts[d], srcs, tws[d], count, tail_off, first_batch);
        }
    }
}

void avx512_bary32_accum_1(uint8_t* __restrict dst0, const uint8_t* const* __restrict srcs,
                           const Tower32Twiddle* __restrict tw0, uint32_t count,
                           size_t off, size_t len, bool first_batch, bool nt_store) noexcept {
    uint8_t* ds[1] = {dst0};
    const Tower32Twiddle* ts[1] = {tw0};
    avx512_bary32_accum_k(1u, ds, srcs, ts, count, off, len, first_batch, nt_store);
}

void avx512_bary32_accum_2(uint8_t* __restrict dst0, uint8_t* __restrict dst1,
                           const uint8_t* const* __restrict srcs,
                           const Tower32Twiddle* __restrict tw0,
                           const Tower32Twiddle* __restrict tw1, uint32_t count,
                           size_t off, size_t len, bool first_batch, bool nt_store) noexcept {
    uint8_t* ds[2] = {dst0, dst1};
    const Tower32Twiddle* ts[2] = {tw0, tw1};
    avx512_bary32_accum_k(2u, ds, srcs, ts, count, off, len, first_batch, nt_store);
}

void avx512_bary32_accum_3(uint8_t* const* __restrict dsts, const uint8_t* const* __restrict srcs,
                           const Tower32Twiddle* __restrict tw0,
                           const Tower32Twiddle* __restrict tw1,
                           const Tower32Twiddle* __restrict tw2, uint32_t count,
                           size_t off, size_t len, bool first_batch, bool nt_store) noexcept {
    const Tower32Twiddle* ts[3] = {tw0, tw1, tw2};
    avx512_bary32_accum_k(3u, dsts, srcs, ts, count, off, len, first_batch, nt_store);
}

void avx512_bary32_accum_4(uint8_t* const* __restrict dsts, const uint8_t* const* __restrict srcs,
                           const Tower32Twiddle* __restrict tw0,
                           const Tower32Twiddle* __restrict tw1,
                           const Tower32Twiddle* __restrict tw2,
                           const Tower32Twiddle* __restrict tw3, uint32_t count,
                           size_t off, size_t len, bool first_batch, bool nt_store) noexcept {
    const Tower32Twiddle* ts[4] = {tw0, tw1, tw2, tw3};
    avx512_bary32_accum_k(4u, dsts, srcs, ts, count, off, len, first_batch, nt_store);
}

// ============================================================================
// 512-bit AVX-512F/BW/VL + GFNI Locator & Utility Ops
// ============================================================================

static CHEETAH_FORCE_INLINE __m512i u32_shuf_mask_512() noexcept {
    return _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
}

static CHEETAH_FORCE_INLINE __m512i u32_perm16_mask_512() noexcept {
    return _mm512_setr_epi32(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
}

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

static CHEETAH_FORCE_INLINE void untranspose4x4_u32_256_fast(
    __m256i p0, __m256i p1, __m256i p2, __m256i p3,
    __m256i& o0, __m256i& o1, __m256i& o2, __m256i& o3) noexcept {
    const __m256i t0 = _mm256_unpacklo_epi8(p0, p1);
    const __m256i t1 = _mm256_unpackhi_epi8(p0, p1);
    const __m256i t2 = _mm256_unpacklo_epi8(p2, p3);
    const __m256i t3 = _mm256_unpackhi_epi8(p2, p3);
    o0 = _mm256_unpacklo_epi16(t0, t2);
    o1 = _mm256_unpackhi_epi16(t0, t2);
    o2 = _mm256_unpacklo_epi16(t1, t3);
    o3 = _mm256_unpackhi_epi16(t1, t3);
}

// 64 u32/iter (256B = 2 packets) 512-bit ordered pack + 32 u32 EVEX YMM tail (aliasing-SAFE).
CHEETAH_NOINLINE void avx512_pack_u32_to_planar(uint8_t* dst_planar,
                                                const uint32_t* src_u32,
                                                uint32_t n) noexcept {
    const __m512i shuf = u32_shuf_mask_512();
    const __m512i perm16 = u32_perm16_mask_512();
    uint32_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        const auto* sp = reinterpret_cast<const uint8_t*>(src_u32 + i);
        __m512i a0 = _mm512_loadu_si512(sp);
        __m512i a1 = _mm512_loadu_si512(sp + 64u);
        __m512i a2 = _mm512_loadu_si512(sp + 128u);
        __m512i a3 = _mm512_loadu_si512(sp + 192u);
        transpose4x4_u32_512(a0, a1, a2, a3, shuf);
        const __m512i b0 = _mm512_permutexvar_epi32(perm16, a0);
        const __m512i b1 = _mm512_permutexvar_epi32(perm16, a1);
        const __m512i b2 = _mm512_permutexvar_epi32(perm16, a2);
        const __m512i b3 = _mm512_permutexvar_epi32(perm16, a3);
        uint8_t* dp = dst_planar + static_cast<size_t>(i) * 4u;
        _mm512_storeu_si512(dp, _mm512_shuffle_i64x2(b0, b1, 0x44));
        _mm512_storeu_si512(dp + 64u, _mm512_shuffle_i64x2(b2, b3, 0x44));
        _mm512_storeu_si512(dp + 128u, _mm512_shuffle_i64x2(b0, b1, 0xEE));
        _mm512_storeu_si512(dp + 192u, _mm512_shuffle_i64x2(b2, b3, 0xEE));
    }
    if (i + 32u <= n) {
        const __m256i shuf256 = _mm512_castsi512_si256(shuf);
        const __m256i perm8 = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        const auto* sp = reinterpret_cast<const __m256i*>(src_u32 + i);
        __m256i a0 = _mm256_loadu_si256(sp);
        __m256i a1 = _mm256_loadu_si256(sp + 1);
        __m256i a2 = _mm256_loadu_si256(sp + 2);
        __m256i a3 = _mm256_loadu_si256(sp + 3);
        transpose4x4_u32_256(a0, a1, a2, a3, shuf256);
        auto* dp = reinterpret_cast<__m256i*>(dst_planar + static_cast<size_t>(i) * 4u);
        _mm256_storeu_si256(dp, _mm256_permutevar8x32_epi32(a0, perm8));
        _mm256_storeu_si256(dp + 1, _mm256_permutevar8x32_epi32(a1, perm8));
        _mm256_storeu_si256(dp + 2, _mm256_permutevar8x32_epi32(a2, perm8));
        _mm256_storeu_si256(dp + 3, _mm256_permutevar8x32_epi32(a3, perm8));
    }
}

// 64 u32/iter (256B = 2 packets) 512-bit ordered unpack + 32 u32 EVEX YMM tail (aliasing-SAFE).
CHEETAH_NOINLINE void avx512_unpack_planar_to_u32(uint32_t* dst_u32,
                                                  const uint8_t* src_planar,
                                                  uint32_t n) noexcept {
    const __m512i shuf = u32_shuf_mask_512();
    const __m512i perm16 = u32_perm16_mask_512();
    uint32_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        __m512i b0, b1, b2, b3;
        load_planar32_256B_unpack(src_planar + static_cast<size_t>(i) * 4u, b0, b1, b2, b3);
        const __m512i p0 = _mm512_permutexvar_epi32(perm16, b0);
        const __m512i p1 = _mm512_permutexvar_epi32(perm16, b1);
        const __m512i p2 = _mm512_permutexvar_epi32(perm16, b2);
        const __m512i p3 = _mm512_permutexvar_epi32(perm16, b3);
        __m512i o0, o1, o2, o3;
        untranspose4x4_u32_512(p0, p1, p2, p3, shuf, o0, o1, o2, o3);
        auto* dp = reinterpret_cast<uint8_t*>(dst_u32 + i);
        _mm512_storeu_si512(dp, o0);
        _mm512_storeu_si512(dp + 64u, o1);
        _mm512_storeu_si512(dp + 128u, o2);
        _mm512_storeu_si512(dp + 192u, o3);
    }
    if (i + 32u <= n) {
        const __m256i perm_inv = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
        const auto* sp = reinterpret_cast<const __m256i*>(src_planar + static_cast<size_t>(i) * 4u);
        const __m256i p0 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(sp), perm_inv);
        const __m256i p1 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(sp + 1), perm_inv);
        const __m256i p2 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(sp + 2), perm_inv);
        const __m256i p3 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(sp + 3), perm_inv);
        __m256i o0, o1, o2, o3;
        untranspose4x4_u32_256_fast(p0, p1, p2, p3, o0, o1, o2, o3);
        auto* dp = reinterpret_cast<__m256i*>(dst_u32 + i);
        _mm256_storeu_si256(dp, o0); _mm256_storeu_si256(dp + 1, o1);
        _mm256_storeu_si256(dp + 2, o2); _mm256_storeu_si256(dp + 3, o3);
    }
}

static CHEETAH_FORCE_INLINE void mul16_dyn_512_from_11b(
    __m512i a0t, __m512i a1t, __m512i b0t, __m512i b1t, __m512i valpha_mat, __m512i viso,
    __m512i& o0, __m512i& o1) noexcept {
    const __m512i p0t = _mm512_gf2p8mul_epi8(a0t, b0t);
    const __m512i p1t = _mm512_gf2p8mul_epi8(a1t, b1t);
    const __m512i p2t = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0t, a1t), _mm512_xor_si512(b0t, b1t));
    const __m512i p0 = _mm512_gf2p8affine_epi64_epi8(p0t, viso, 0);
    const __m512i p1 = gf256_mul_m512(_mm512_gf2p8affine_epi64_epi8(p1t, viso, 0), valpha_mat);
    o0 = _mm512_xor_si512(p0, p1);
    o1 = _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(p0t, p2t), viso, 0);
}

static CHEETAH_FORCE_INLINE void mul32_dyn_512(
    __m512i a0, __m512i a1, __m512i a2, __m512i a3,
    __m512i b0, __m512i b1, __m512i b2, __m512i b3,
    __m512i valpha, __m512i vbk0, __m512i vbk1, __m512i vbk2,
    __m512i& r0, __m512i& r1, __m512i& r2, __m512i& r3) noexcept {
    const __m512i viso = _mm512_set1_epi64(static_cast<long long>(kPascalIso11B11D));
    const __m512i a0t = _mm512_gf2p8affine_epi64_epi8(a0, viso, 0);
    const __m512i a1t = _mm512_gf2p8affine_epi64_epi8(a1, viso, 0);
    const __m512i a2t = _mm512_gf2p8affine_epi64_epi8(a2, viso, 0);
    const __m512i a3t = _mm512_gf2p8affine_epi64_epi8(a3, viso, 0);
    const __m512i b0t = _mm512_gf2p8affine_epi64_epi8(b0, viso, 0);
    const __m512i b1t = _mm512_gf2p8affine_epi64_epi8(b1, viso, 0);
    const __m512i b2t = _mm512_gf2p8affine_epi64_epi8(b2, viso, 0);
    const __m512i b3t = _mm512_gf2p8affine_epi64_epi8(b3, viso, 0);
    __m512i p0_lo, p0_hi, t_lo, t_hi, p2_lo, p2_hi;
    mul16_dyn_512_from_11b(a0t, a1t, b0t, b1t, valpha, viso, p0_lo, p0_hi);
    mul16_dyn_512_from_11b(a2t, a3t, b2t, b3t, valpha, viso, t_lo, t_hi);
    mul16_dyn_512_from_11b(_mm512_xor_si512(a0t, a2t), _mm512_xor_si512(a1t, a3t),
                           _mm512_xor_si512(b0t, b2t), _mm512_xor_si512(b1t, b3t),
                           valpha, viso, p2_lo, p2_hi);
    const __m512i bp0 = gf256_mul_m512(t_lo, vbk0);
    const __m512i bp1 = gf256_mul_m512(t_hi, vbk1);
    const __m512i bp2 = gf256_mul_m512(_mm512_xor_si512(t_lo, t_hi), vbk2);
    r0 = _mm512_ternarylogic_epi32(p0_lo, bp0, bp1, 0x96);
    r1 = _mm512_ternarylogic_epi32(p0_hi, bp0, bp2, 0x96);
    r2 = _mm512_xor_si512(p0_lo, p2_lo);
    r3 = _mm512_xor_si512(p0_hi, p2_hi);
}

static CHEETAH_FORCE_INLINE void mul16_dyn_256_from_11b(
    __m256i a0t, __m256i a1t, __m256i b0t, __m256i b1t, __m256i valpha_mat, __m256i viso,
    __m256i& o0, __m256i& o1) noexcept {
    const __m256i p0t = _mm256_gf2p8mul_epi8(a0t, b0t);
    const __m256i p1t = _mm256_gf2p8mul_epi8(a1t, b1t);
    const __m256i p2t = _mm256_gf2p8mul_epi8(_mm256_xor_si256(a0t, a1t), _mm256_xor_si256(b0t, b1t));
    const __m256i p0 = _mm256_gf2p8affine_epi64_epi8(p0t, viso, 0);
    const __m256i p1 = gf256_mul_m256(_mm256_gf2p8affine_epi64_epi8(p1t, viso, 0), valpha_mat);
    o0 = _mm256_xor_si256(p0, p1);
    o1 = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(p0t, p2t), viso, 0);
}

static CHEETAH_FORCE_INLINE void mul32_dyn_256(
    __m256i a0, __m256i a1, __m256i a2, __m256i a3,
    __m256i b0, __m256i b1, __m256i b2, __m256i b3,
    __m256i valpha, __m256i vbk0, __m256i vbk1, __m256i vbk2,
    __m256i& r0, __m256i& r1, __m256i& r2, __m256i& r3) noexcept {
    const __m256i viso = _mm256_set1_epi64x(static_cast<long long>(kPascalIso11B11D));
    const __m256i a0t = _mm256_gf2p8affine_epi64_epi8(a0, viso, 0);
    const __m256i a1t = _mm256_gf2p8affine_epi64_epi8(a1, viso, 0);
    const __m256i a2t = _mm256_gf2p8affine_epi64_epi8(a2, viso, 0);
    const __m256i a3t = _mm256_gf2p8affine_epi64_epi8(a3, viso, 0);
    const __m256i b0t = _mm256_gf2p8affine_epi64_epi8(b0, viso, 0);
    const __m256i b1t = _mm256_gf2p8affine_epi64_epi8(b1, viso, 0);
    const __m256i b2t = _mm256_gf2p8affine_epi64_epi8(b2, viso, 0);
    const __m256i b3t = _mm256_gf2p8affine_epi64_epi8(b3, viso, 0);
    __m256i p0_lo, p0_hi, t_lo, t_hi, p2_lo, p2_hi;
    mul16_dyn_256_from_11b(a0t, a1t, b0t, b1t, valpha, viso, p0_lo, p0_hi);
    mul16_dyn_256_from_11b(a2t, a3t, b2t, b3t, valpha, viso, t_lo, t_hi);
    mul16_dyn_256_from_11b(_mm256_xor_si256(a0t, a2t), _mm256_xor_si256(a1t, a3t),
                           _mm256_xor_si256(b0t, b2t), _mm256_xor_si256(b1t, b3t),
                           valpha, viso, p2_lo, p2_hi);
    const __m256i bp0 = gf256_mul_m256(t_lo, vbk0);
    const __m256i bp1 = gf256_mul_m256(t_hi, vbk1);
    const __m256i bp2 = gf256_mul_m256(_mm256_xor_si256(t_lo, t_hi), vbk2);
    r0 = _mm256_ternarylogic_epi32(p0_lo, bp0, bp1, 0x96);
    r1 = _mm256_ternarylogic_epi32(p0_hi, bp0, bp2, 0x96);
    r2 = _mm256_xor_si256(p0_lo, p2_lo);
    r3 = _mm256_xor_si256(p0_hi, p2_hi);
}

CHEETAH_NOINLINE void avx512_gf32_mul_planar(uint8_t* __restrict dst_a,
                                             const uint8_t* __restrict src_b,
                                             size_t bytes,
                                             uint8_t alpha,
                                             const TowerTwiddle& tw_beta) noexcept {
    const __m512i valpha = bc_u8_512(alpha);
    const __m512i vbk0 = bc_u8_512(tw_beta.k0);
    const __m512i vbk1 = bc_u8_512(tw_beta.k1);
    const __m512i vbk2 = bc_u8_512(tw_beta.k2);
    size_t pos = 0u;
    for (; pos + 256u <= bytes; pos += 256u) {
        __m512i a0, a1, a2, a3, b0, b1, b2, b3, r0, r1, r2, r3;
        load_planar32_256B_unpack(dst_a + pos, a0, a1, a2, a3);
        load_planar32_256B_unpack(src_b + pos, b0, b1, b2, b3);
        mul32_dyn_512(a0, a1, a2, a3, b0, b1, b2, b3, valpha, vbk0, vbk1, vbk2, r0, r1, r2, r3);
        _mm512_storeu_si512(dst_a + pos, _mm512_shuffle_i64x2(r0, r1, 0x44));
        _mm512_storeu_si512(dst_a + pos + 64u, _mm512_shuffle_i64x2(r2, r3, 0x44));
        _mm512_storeu_si512(dst_a + pos + 128u, _mm512_shuffle_i64x2(r0, r1, 0xEE));
        _mm512_storeu_si512(dst_a + pos + 192u, _mm512_shuffle_i64x2(r2, r3, 0xEE));
    }
    if (pos + 128u <= bytes) {
        auto* pa = reinterpret_cast<__m256i*>(dst_a + pos);
        const auto* pb = reinterpret_cast<const __m256i*>(src_b + pos);
        __m256i r0, r1, r2, r3;
        mul32_dyn_256(_mm256_loadu_si256(pa), _mm256_loadu_si256(pa + 1),
                      _mm256_loadu_si256(pa + 2), _mm256_loadu_si256(pa + 3),
                      _mm256_loadu_si256(pb), _mm256_loadu_si256(pb + 1),
                      _mm256_loadu_si256(pb + 2), _mm256_loadu_si256(pb + 3),
                      _mm512_castsi512_si256(valpha), _mm512_castsi512_si256(vbk0),
                      _mm512_castsi512_si256(vbk1), _mm512_castsi512_si256(vbk2),
                      r0, r1, r2, r3);
        _mm256_storeu_si256(pa, r0); _mm256_storeu_si256(pa + 1, r1);
        _mm256_storeu_si256(pa + 2, r2); _mm256_storeu_si256(pa + 3, r3);
    }
}

CHEETAH_NOINLINE void avx512_gf32_mul_u32(uint32_t* __restrict dst_a,
                                          const uint32_t* __restrict src_b,
                                          uint32_t n,
                                          uint8_t alpha,
                                          const TowerTwiddle& tw_beta) noexcept {
    const __m512i shuf = u32_shuf_mask_512();
    const __m512i valpha = bc_u8_512(alpha);
    const __m512i vbk0 = bc_u8_512(tw_beta.k0);
    const __m512i vbk1 = bc_u8_512(tw_beta.k1);
    const __m512i vbk2 = bc_u8_512(tw_beta.k2);
    uint32_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        auto* pa = reinterpret_cast<uint8_t*>(dst_a + i);
        const auto* pb = reinterpret_cast<const uint8_t*>(src_b + i);
        __m512i a0 = _mm512_loadu_si512(pa), a1 = _mm512_loadu_si512(pa + 64u);
        __m512i a2 = _mm512_loadu_si512(pa + 128u), a3 = _mm512_loadu_si512(pa + 192u);
        transpose4x4_u32_512(a0, a1, a2, a3, shuf);
        __m512i b0 = _mm512_loadu_si512(pb), b1 = _mm512_loadu_si512(pb + 64u);
        __m512i b2 = _mm512_loadu_si512(pb + 128u), b3 = _mm512_loadu_si512(pb + 192u);
        transpose4x4_u32_512(b0, b1, b2, b3, shuf);
        __m512i r0, r1, r2, r3, o0, o1, o2, o3;
        mul32_dyn_512(a0, a1, a2, a3, b0, b1, b2, b3, valpha, vbk0, vbk1, vbk2, r0, r1, r2, r3);
        untranspose4x4_u32_512(r0, r1, r2, r3, shuf, o0, o1, o2, o3);
        _mm512_storeu_si512(pa, o0); _mm512_storeu_si512(pa + 64u, o1);
        _mm512_storeu_si512(pa + 128u, o2); _mm512_storeu_si512(pa + 192u, o3);
    }
    if (i + 32u <= n) {
        const __m256i shuf256 = _mm512_castsi512_si256(shuf);
        auto* pa = reinterpret_cast<__m256i*>(dst_a + i);
        const auto* pb = reinterpret_cast<const __m256i*>(src_b + i);
        __m256i a0 = _mm256_loadu_si256(pa), a1 = _mm256_loadu_si256(pa + 1);
        __m256i a2 = _mm256_loadu_si256(pa + 2), a3 = _mm256_loadu_si256(pa + 3);
        transpose4x4_u32_256(a0, a1, a2, a3, shuf256);
        __m256i b0 = _mm256_loadu_si256(pb), b1 = _mm256_loadu_si256(pb + 1);
        __m256i b2 = _mm256_loadu_si256(pb + 2), b3 = _mm256_loadu_si256(pb + 3);
        transpose4x4_u32_256(b0, b1, b2, b3, shuf256);
        __m256i r0, r1, r2, r3, o0, o1, o2, o3;
        mul32_dyn_256(a0, a1, a2, a3, b0, b1, b2, b3,
                      _mm512_castsi512_si256(valpha), _mm512_castsi512_si256(vbk0),
                      _mm512_castsi512_si256(vbk1), _mm512_castsi512_si256(vbk2),
                      r0, r1, r2, r3);
        untranspose4x4_u32_256_fast(r0, r1, r2, r3, o0, o1, o2, o3);
        _mm256_storeu_si256(pa, o0); _mm256_storeu_si256(pa + 1, o1);
        _mm256_storeu_si256(pa + 2, o2); _mm256_storeu_si256(pa + 3, o3);
    }
}

// ============================================================================
// Within-32-Element LCH Leaf Stages st=0..4 (4 blocks = 512B/iter ZMM + 2-block YMM tail)
// ============================================================================

alignas(16) static constexpr uint8_t kLeafShufFwd16[3][16] = {
    {0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15},
    {0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15},
    {0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15},
};

alignas(16) static constexpr uint8_t kLeafShufInv16[3][16] = {
    {0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15},
    {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15},
    {0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15},
};

static CHEETAH_FORCE_INLINE void xor_lin_tw32(LinTw32& dst, const LinTw32& diff) noexcept {
    const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst.k));
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(diff.k));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst.k), _mm_xor_si128(a, b));
}

template <int St>
static CHEETAH_FORCE_INLINE void leaf_pack_xy_4blk(
    __m256i v0, __m256i v1, __m256i v2, __m256i v3, __m512i sh_fwd,
    __m512i& x, __m512i& y) noexcept {
    __m512i t01 = _mm512_inserti64x4(_mm512_castsi256_si512(v0), v1, 1);
    __m512i t23 = _mm512_inserti64x4(_mm512_castsi256_si512(v2), v3, 1);
    if constexpr (St == 3) {
        t01 = _mm512_permutex_epi64(t01, 0xD8);
        t23 = _mm512_permutex_epi64(t23, 0xD8);
    } else if constexpr (St < 3) {
        t01 = _mm512_permutex_epi64(_mm512_shuffle_epi8(t01, sh_fwd), 0xD8);
        t23 = _mm512_permutex_epi64(_mm512_shuffle_epi8(t23, sh_fwd), 0xD8);
    }
    x = _mm512_shuffle_i64x2(t01, t23, 0x88);
    y = _mm512_shuffle_i64x2(t01, t23, 0xDD);
}

template <int St>
static CHEETAH_FORCE_INLINE void leaf_unpack_xy_4blk(
    __m512i x, __m512i y, __m512i sh_inv,
    __m256i& v0, __m256i& v1, __m256i& v2, __m256i& v3) noexcept {
    const __m512i u0 = _mm512_shuffle_i64x2(x, y, 0x44);
    const __m512i u1 = _mm512_shuffle_i64x2(x, y, 0xEE);
    __m512i t01 = _mm512_shuffle_i64x2(u0, u0, 0xD8);
    __m512i t23 = _mm512_shuffle_i64x2(u1, u1, 0xD8);
    if constexpr (St == 3) {
        t01 = _mm512_permutex_epi64(t01, 0xD8);
        t23 = _mm512_permutex_epi64(t23, 0xD8);
    } else if constexpr (St < 3) {
        t01 = _mm512_shuffle_epi8(_mm512_permutex_epi64(t01, 0xD8), sh_inv);
        t23 = _mm512_shuffle_epi8(_mm512_permutex_epi64(t23, 0xD8), sh_inv);
    }
    v0 = _mm512_castsi512_si256(t01);
    v1 = _mm512_extracti64x4_epi64(t01, 1);
    v2 = _mm512_castsi512_si256(t23);
    v3 = _mm512_extracti64x4_epi64(t23, 1);
}

template <int St>
static CHEETAH_FORCE_INLINE void leaf_pack_xy_2blk(
    __m256i v0, __m256i v1, __m256i sh_fwd, __m256i& x, __m256i& y) noexcept {
    if constexpr (St == 4) {
        x = _mm256_permute2x128_si256(v0, v1, 0x20);
        y = _mm256_permute2x128_si256(v0, v1, 0x31);
    } else if constexpr (St == 3) {
        const __m256i t0 = _mm256_permute4x64_epi64(v0, 0xD8);
        const __m256i t1 = _mm256_permute4x64_epi64(v1, 0xD8);
        x = _mm256_permute2x128_si256(t0, t1, 0x20);
        y = _mm256_permute2x128_si256(t0, t1, 0x31);
    } else {
        const __m256i t0 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v0, sh_fwd), 0xD8);
        const __m256i t1 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v1, sh_fwd), 0xD8);
        x = _mm256_permute2x128_si256(t0, t1, 0x20);
        y = _mm256_permute2x128_si256(t0, t1, 0x31);
    }
}

template <int St>
static CHEETAH_FORCE_INLINE void leaf_unpack_xy_2blk(
    __m256i x, __m256i y, __m256i sh_inv, __m256i& v0, __m256i& v1) noexcept {
    if constexpr (St == 4) {
        v0 = _mm256_permute2x128_si256(x, y, 0x20);
        v1 = _mm256_permute2x128_si256(x, y, 0x31);
    } else if constexpr (St == 3) {
        v0 = _mm256_permute4x64_epi64(_mm256_permute2x128_si256(x, y, 0x20), 0xD8);
        v1 = _mm256_permute4x64_epi64(_mm256_permute2x128_si256(x, y, 0x31), 0xD8);
    } else {
        v0 = _mm256_shuffle_epi8(_mm256_permute4x64_epi64(_mm256_permute2x128_si256(x, y, 0x20), 0xD8), sh_inv);
        v1 = _mm256_shuffle_epi8(_mm256_permute4x64_epi64(_mm256_permute2x128_si256(x, y, 0x31), 0xD8), sh_inv);
    }
}

static CHEETAH_FORCE_INLINE __m512i make_leaf_tw4_mat_512(
    const LinTw32& t0, const LinTw32& t1, const LinTw32& t2, const LinTw32& t3, int b) noexcept {
    const __m256i v01 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(bc_u8_128(t0.k[b])), bc_u8_128(t1.k[b]), 1);
    const __m256i v23 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(bc_u8_128(t2.k[b])), bc_u8_128(t3.k[b]), 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(v01), v23, 1);
}

static CHEETAH_FORCE_INLINE __m512i make_leaf_tw4_rel_11b_512(
    const LinTw32& t0, const LinTw32& t1, const LinTw32& t2, const LinTw32& t3,
    int b, const uint8_t (*rel)[16], __m512i viso) noexcept {
    const __m256i v01 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_set1_epi8(static_cast<char>(t0.k[b]))),
        _mm_set1_epi8(static_cast<char>(t1.k[b])), 1);
    const __m256i v23 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_set1_epi8(static_cast<char>(t2.k[b]))),
        _mm_set1_epi8(static_cast<char>(t3.k[b])), 1);
    const __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(v01), v23, 1);
    const __m512i vr = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rel[b])));
    return _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(v, vr), viso, 0);
}

template <int St>
static CHEETAH_FORCE_INLINE void mul32_lin_rel_xor_512(
    __m512i& x0, __m512i& x1, __m512i& x2, __m512i& x3,
    __m512i y0, __m512i y1, __m512i y2, __m512i y3,
    const LinTw32& t0, const LinTw32& t1, const LinTw32& t2, const LinTw32& t3,
    const uint8_t (*rel)[16]) noexcept {
    if constexpr (St == 4) {
        const __m512i p0_0 = gf256_mul_m512(y0, make_leaf_tw4_mat_512(t0, t1, t2, t3, 0));
        const __m512i p0_1 = gf256_mul_m512(y1, make_leaf_tw4_mat_512(t0, t1, t2, t3, 1));
        const __m512i p0_2 = gf256_mul_m512(_mm512_xor_si512(y0, y1), make_leaf_tw4_mat_512(t0, t1, t2, t3, 2));
        const __m512i p0_lo = _mm512_xor_si512(p0_0, p0_1);
        const __m512i p0_hi = _mm512_xor_si512(p0_0, p0_2);

        const __m512i p1_0 = gf256_mul_m512(y2, make_leaf_tw4_mat_512(t0, t1, t2, t3, 3));
        const __m512i p1_1 = gf256_mul_m512(y3, make_leaf_tw4_mat_512(t0, t1, t2, t3, 4));
        const __m512i p1_2 = gf256_mul_m512(_mm512_xor_si512(y2, y3), make_leaf_tw4_mat_512(t0, t1, t2, t3, 5));
        x0 = _mm512_ternarylogic_epi32(x0, p0_lo, _mm512_xor_si512(p1_0, p1_1), 0x96);
        x1 = _mm512_ternarylogic_epi32(x1, p0_hi, _mm512_xor_si512(p1_0, p1_2), 0x96);

        const __m512i s0 = _mm512_xor_si512(y0, y2);
        const __m512i s1 = _mm512_xor_si512(y1, y3);
        const __m512i p2_0 = gf256_mul_m512(s0, make_leaf_tw4_mat_512(t0, t1, t2, t3, 6));
        const __m512i p2_1 = gf256_mul_m512(s1, make_leaf_tw4_mat_512(t0, t1, t2, t3, 7));
        const __m512i p2_2 = gf256_mul_m512(_mm512_xor_si512(s0, s1), make_leaf_tw4_mat_512(t0, t1, t2, t3, 8));
        x2 = _mm512_ternarylogic_epi32(x2, p0_lo, _mm512_xor_si512(p2_0, p2_1), 0x96);
        x3 = _mm512_ternarylogic_epi32(x3, p0_hi, _mm512_xor_si512(p2_0, p2_2), 0x96);
    } else {
        const __m512i viso = _mm512_set1_epi64(static_cast<long long>(kPascalIso11B11D));
        const __m512i y0t = _mm512_gf2p8affine_epi64_epi8(y0, viso, 0);
        const __m512i y1t = _mm512_gf2p8affine_epi64_epi8(y1, viso, 0);
        const __m512i y2t = _mm512_gf2p8affine_epi64_epi8(y2, viso, 0);
        const __m512i y3t = _mm512_gf2p8affine_epi64_epi8(y3, viso, 0);
        const __m512i p0_0 = _mm512_gf2p8mul_epi8(y0t, make_leaf_tw4_rel_11b_512(t0, t1, t2, t3, 0, rel, viso));
        const __m512i p0_1 = _mm512_gf2p8mul_epi8(y1t, make_leaf_tw4_rel_11b_512(t0, t1, t2, t3, 1, rel, viso));
        const __m512i p0_2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(y0t, y1t), make_leaf_tw4_rel_11b_512(t0, t1, t2, t3, 2, rel, viso));
        const __m512i p0_lo = _mm512_xor_si512(p0_0, p0_1);
        const __m512i p0_hi = _mm512_xor_si512(p0_0, p0_2);

        const __m512i p1_0 = _mm512_gf2p8mul_epi8(y2t, make_leaf_tw4_rel_11b_512(t0, t1, t2, t3, 3, rel, viso));
        const __m512i p1_1 = _mm512_gf2p8mul_epi8(y3t, make_leaf_tw4_rel_11b_512(t0, t1, t2, t3, 4, rel, viso));
        const __m512i p1_2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(y2t, y3t), make_leaf_tw4_rel_11b_512(t0, t1, t2, t3, 5, rel, viso));
        x0 = _mm512_xor_si512(x0, _mm512_gf2p8affine_epi64_epi8(_mm512_ternarylogic_epi32(p0_lo, p1_0, p1_1, 0x96), viso, 0));
        x1 = _mm512_xor_si512(x1, _mm512_gf2p8affine_epi64_epi8(_mm512_ternarylogic_epi32(p0_hi, p1_0, p1_2, 0x96), viso, 0));

        const __m512i s0 = _mm512_xor_si512(y0t, y2t);
        const __m512i s1 = _mm512_xor_si512(y1t, y3t);
        const __m512i p2_0 = _mm512_gf2p8mul_epi8(s0, make_leaf_tw4_rel_11b_512(t0, t1, t2, t3, 6, rel, viso));
        const __m512i p2_1 = _mm512_gf2p8mul_epi8(s1, make_leaf_tw4_rel_11b_512(t0, t1, t2, t3, 7, rel, viso));
        const __m512i p2_2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(s0, s1), make_leaf_tw4_rel_11b_512(t0, t1, t2, t3, 8, rel, viso));
        x2 = _mm512_xor_si512(x2, _mm512_gf2p8affine_epi64_epi8(_mm512_ternarylogic_epi32(p0_lo, p2_0, p2_1, 0x96), viso, 0));
        x3 = _mm512_xor_si512(x3, _mm512_gf2p8affine_epi64_epi8(_mm512_ternarylogic_epi32(p0_hi, p2_0, p2_2, 0x96), viso, 0));
    }
}

static CHEETAH_FORCE_INLINE __m256i make_leaf_tw2_mat_256(
    const LinTw32& t0, const LinTw32& t1, int b) noexcept {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(bc_u8_128(t0.k[b])), bc_u8_128(t1.k[b]), 1);
}

static CHEETAH_FORCE_INLINE __m256i make_leaf_tw2_rel_11b_256(
    const LinTw32& t0, const LinTw32& t1, int b, const uint8_t (*rel)[16], __m256i viso) noexcept {
    const __m256i v = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_set1_epi8(static_cast<char>(t0.k[b]))),
        _mm_set1_epi8(static_cast<char>(t1.k[b])), 1);
    const __m128i vr = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rel[b]));
    return _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(v, _mm256_broadcastsi128_si256(vr)), viso, 0);
}

template <int St>
static CHEETAH_FORCE_INLINE void mul32_lin_rel_xor_256(
    __m256i& x0, __m256i& x1, __m256i& x2, __m256i& x3,
    __m256i y0, __m256i y1, __m256i y2, __m256i y3,
    const LinTw32& t0, const LinTw32& t1, const uint8_t (*rel)[16]) noexcept {
    if constexpr (St == 4) {
        const __m256i p0_0 = gf256_mul_m256(y0, make_leaf_tw2_mat_256(t0, t1, 0));
        const __m256i p0_1 = gf256_mul_m256(y1, make_leaf_tw2_mat_256(t0, t1, 1));
        const __m256i p0_2 = gf256_mul_m256(_mm256_xor_si256(y0, y1), make_leaf_tw2_mat_256(t0, t1, 2));
        const __m256i p0_lo = _mm256_xor_si256(p0_0, p0_1);
        const __m256i p0_hi = _mm256_xor_si256(p0_0, p0_2);

        const __m256i p1_0 = gf256_mul_m256(y2, make_leaf_tw2_mat_256(t0, t1, 3));
        const __m256i p1_1 = gf256_mul_m256(y3, make_leaf_tw2_mat_256(t0, t1, 4));
        const __m256i p1_2 = gf256_mul_m256(_mm256_xor_si256(y2, y3), make_leaf_tw2_mat_256(t0, t1, 5));
        x0 = _mm256_ternarylogic_epi32(x0, p0_lo, _mm256_xor_si256(p1_0, p1_1), 0x96);
        x1 = _mm256_ternarylogic_epi32(x1, p0_hi, _mm256_xor_si256(p1_0, p1_2), 0x96);

        const __m256i s0 = _mm256_xor_si256(y0, y2);
        const __m256i s1 = _mm256_xor_si256(y1, y3);
        const __m256i p2_0 = gf256_mul_m256(s0, make_leaf_tw2_mat_256(t0, t1, 6));
        const __m256i p2_1 = gf256_mul_m256(s1, make_leaf_tw2_mat_256(t0, t1, 7));
        const __m256i p2_2 = gf256_mul_m256(_mm256_xor_si256(s0, s1), make_leaf_tw2_mat_256(t0, t1, 8));
        x2 = _mm256_ternarylogic_epi32(x2, p0_lo, _mm256_xor_si256(p2_0, p2_1), 0x96);
        x3 = _mm256_ternarylogic_epi32(x3, p0_hi, _mm256_xor_si256(p2_0, p2_2), 0x96);
    } else {
        const __m256i viso = _mm256_set1_epi64x(static_cast<long long>(kPascalIso11B11D));
        const __m256i y0t = _mm256_gf2p8affine_epi64_epi8(y0, viso, 0);
        const __m256i y1t = _mm256_gf2p8affine_epi64_epi8(y1, viso, 0);
        const __m256i y2t = _mm256_gf2p8affine_epi64_epi8(y2, viso, 0);
        const __m256i y3t = _mm256_gf2p8affine_epi64_epi8(y3, viso, 0);
        const __m256i p0_0 = _mm256_gf2p8mul_epi8(y0t, make_leaf_tw2_rel_11b_256(t0, t1, 0, rel, viso));
        const __m256i p0_1 = _mm256_gf2p8mul_epi8(y1t, make_leaf_tw2_rel_11b_256(t0, t1, 1, rel, viso));
        const __m256i p0_2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(y0t, y1t), make_leaf_tw2_rel_11b_256(t0, t1, 2, rel, viso));
        const __m256i p0_lo = _mm256_xor_si256(p0_0, p0_1);
        const __m256i p0_hi = _mm256_xor_si256(p0_0, p0_2);

        const __m256i p1_0 = _mm256_gf2p8mul_epi8(y2t, make_leaf_tw2_rel_11b_256(t0, t1, 3, rel, viso));
        const __m256i p1_1 = _mm256_gf2p8mul_epi8(y3t, make_leaf_tw2_rel_11b_256(t0, t1, 4, rel, viso));
        const __m256i p1_2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(y2t, y3t), make_leaf_tw2_rel_11b_256(t0, t1, 5, rel, viso));
        x0 = _mm256_xor_si256(x0, _mm256_gf2p8affine_epi64_epi8(_mm256_ternarylogic_epi32(p0_lo, p1_0, p1_1, 0x96), viso, 0));
        x1 = _mm256_xor_si256(x1, _mm256_gf2p8affine_epi64_epi8(_mm256_ternarylogic_epi32(p0_hi, p1_0, p1_2, 0x96), viso, 0));

        const __m256i s0 = _mm256_xor_si256(y0t, y2t);
        const __m256i s1 = _mm256_xor_si256(y1t, y3t);
        const __m256i p2_0 = _mm256_gf2p8mul_epi8(s0, make_leaf_tw2_rel_11b_256(t0, t1, 6, rel, viso));
        const __m256i p2_1 = _mm256_gf2p8mul_epi8(s1, make_leaf_tw2_rel_11b_256(t0, t1, 7, rel, viso));
        const __m256i p2_2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(s0, s1), make_leaf_tw2_rel_11b_256(t0, t1, 8, rel, viso));
        x2 = _mm256_xor_si256(x2, _mm256_gf2p8affine_epi64_epi8(_mm256_ternarylogic_epi32(p0_lo, p2_0, p2_1, 0x96), viso, 0));
        x3 = _mm256_xor_si256(x3, _mm256_gf2p8affine_epi64_epi8(_mm256_ternarylogic_epi32(p0_hi, p2_0, p2_2, 0x96), viso, 0));
    }
}

template <int St, bool Forward>
CHEETAH_NOINLINE void leaf_stage_pass_avx512(uint8_t* planar,
                                             uint32_t r_begin, uint32_t r_end,
                                             LinTw32* tw_cur,
                                             const LinTw32* blk_diff_st,
                                             const uint8_t (*rel_st)[16]) noexcept {
    const __m512i sh_fwd = (St < 3)
        ? _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kLeafShufFwd16[St < 3 ? St : 0])))
        : _mm512_setzero_si512();
    const __m512i sh_inv = (St < 3)
        ? _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kLeafShufInv16[St < 3 ? St : 0])))
        : _mm512_setzero_si512();

    uint32_t r = r_begin;
    for (; r + 4u <= r_end; r += 4u) {
        if (r > 0u) xor_lin_tw32(*tw_cur, blk_diff_st[ctz32(r)]);
        const LinTw32 tw0 = *tw_cur;
        xor_lin_tw32(*tw_cur, blk_diff_st[0]);
        const LinTw32 tw1 = *tw_cur;
        xor_lin_tw32(*tw_cur, blk_diff_st[1]);
        const LinTw32 tw2 = *tw_cur;
        xor_lin_tw32(*tw_cur, blk_diff_st[0]);
        const LinTw32 tw3 = *tw_cur;

        auto* p0 = reinterpret_cast<__m256i*>(planar + static_cast<size_t>(r) * 128u);
        auto* p1 = p0 + 4;
        auto* p2 = p0 + 8;
        auto* p3 = p0 + 12;

        __m512i x0, y0, x1, y1, x2, y2, x3, y3;
        leaf_pack_xy_4blk<St>(_mm256_loadu_si256(p0), _mm256_loadu_si256(p1),
                              _mm256_loadu_si256(p2), _mm256_loadu_si256(p3), sh_fwd, x0, y0);
        leaf_pack_xy_4blk<St>(_mm256_loadu_si256(p0 + 1), _mm256_loadu_si256(p1 + 1),
                              _mm256_loadu_si256(p2 + 1), _mm256_loadu_si256(p3 + 1), sh_fwd, x1, y1);
        leaf_pack_xy_4blk<St>(_mm256_loadu_si256(p0 + 2), _mm256_loadu_si256(p1 + 2),
                              _mm256_loadu_si256(p2 + 2), _mm256_loadu_si256(p3 + 2), sh_fwd, x2, y2);
        leaf_pack_xy_4blk<St>(_mm256_loadu_si256(p0 + 3), _mm256_loadu_si256(p1 + 3),
                              _mm256_loadu_si256(p2 + 3), _mm256_loadu_si256(p3 + 3), sh_fwd, x3, y3);

        if constexpr (Forward) {
            mul32_lin_rel_xor_512<St>(x0, x1, x2, x3, y0, y1, y2, y3, tw0, tw1, tw2, tw3, rel_st);
            y0 = _mm512_xor_si512(y0, x0);
            y1 = _mm512_xor_si512(y1, x1);
            y2 = _mm512_xor_si512(y2, x2);
            y3 = _mm512_xor_si512(y3, x3);
        } else {
            y0 = _mm512_xor_si512(y0, x0);
            y1 = _mm512_xor_si512(y1, x1);
            y2 = _mm512_xor_si512(y2, x2);
            y3 = _mm512_xor_si512(y3, x3);
            mul32_lin_rel_xor_512<St>(x0, x1, x2, x3, y0, y1, y2, y3, tw0, tw1, tw2, tw3, rel_st);
        }

        __m256i o0, o1, o2, o3;
        leaf_unpack_xy_4blk<St>(x0, y0, sh_inv, o0, o1, o2, o3);
        _mm256_storeu_si256(p0, o0); _mm256_storeu_si256(p1, o1);
        _mm256_storeu_si256(p2, o2); _mm256_storeu_si256(p3, o3);
        leaf_unpack_xy_4blk<St>(x1, y1, sh_inv, o0, o1, o2, o3);
        _mm256_storeu_si256(p0 + 1, o0); _mm256_storeu_si256(p1 + 1, o1);
        _mm256_storeu_si256(p2 + 1, o2); _mm256_storeu_si256(p3 + 1, o3);
        leaf_unpack_xy_4blk<St>(x2, y2, sh_inv, o0, o1, o2, o3);
        _mm256_storeu_si256(p0 + 2, o0); _mm256_storeu_si256(p1 + 2, o1);
        _mm256_storeu_si256(p2 + 2, o2); _mm256_storeu_si256(p3 + 2, o3);
        leaf_unpack_xy_4blk<St>(x3, y3, sh_inv, o0, o1, o2, o3);
        _mm256_storeu_si256(p0 + 3, o0); _mm256_storeu_si256(p1 + 3, o1);
        _mm256_storeu_si256(p2 + 3, o2); _mm256_storeu_si256(p3 + 3, o3);
    }

    if (r + 2u <= r_end) {
        if (r > 0u) xor_lin_tw32(*tw_cur, blk_diff_st[ctz32(r)]);
        const LinTw32 tw0 = *tw_cur;
        xor_lin_tw32(*tw_cur, blk_diff_st[0]);
        const LinTw32 tw1 = *tw_cur;

        const __m256i sh_fwd256 = _mm512_castsi512_si256(sh_fwd);
        const __m256i sh_inv256 = _mm512_castsi512_si256(sh_inv);
        auto* p0 = reinterpret_cast<__m256i*>(planar + static_cast<size_t>(r) * 128u);
        auto* p1 = p0 + 4;
        __m256i x0, y0, x1, y1, x2, y2, x3, y3;
        leaf_pack_xy_2blk<St>(_mm256_loadu_si256(p0), _mm256_loadu_si256(p1), sh_fwd256, x0, y0);
        leaf_pack_xy_2blk<St>(_mm256_loadu_si256(p0 + 1), _mm256_loadu_si256(p1 + 1), sh_fwd256, x1, y1);
        leaf_pack_xy_2blk<St>(_mm256_loadu_si256(p0 + 2), _mm256_loadu_si256(p1 + 2), sh_fwd256, x2, y2);
        leaf_pack_xy_2blk<St>(_mm256_loadu_si256(p0 + 3), _mm256_loadu_si256(p1 + 3), sh_fwd256, x3, y3);
        if constexpr (Forward) {
            mul32_lin_rel_xor_256<St>(x0, x1, x2, x3, y0, y1, y2, y3, tw0, tw1, rel_st);
            y0 = _mm256_xor_si256(y0, x0); y1 = _mm256_xor_si256(y1, x1);
            y2 = _mm256_xor_si256(y2, x2); y3 = _mm256_xor_si256(y3, x3);
        } else {
            y0 = _mm256_xor_si256(y0, x0); y1 = _mm256_xor_si256(y1, x1);
            y2 = _mm256_xor_si256(y2, x2); y3 = _mm256_xor_si256(y3, x3);
            mul32_lin_rel_xor_256<St>(x0, x1, x2, x3, y0, y1, y2, y3, tw0, tw1, rel_st);
        }
        __m256i nv0, nv1;
        leaf_unpack_xy_2blk<St>(x0, y0, sh_inv256, nv0, nv1);
        _mm256_storeu_si256(p0, nv0); _mm256_storeu_si256(p1, nv1);
        leaf_unpack_xy_2blk<St>(x1, y1, sh_inv256, nv0, nv1);
        _mm256_storeu_si256(p0 + 1, nv0); _mm256_storeu_si256(p1 + 1, nv1);
        leaf_unpack_xy_2blk<St>(x2, y2, sh_inv256, nv0, nv1);
        _mm256_storeu_si256(p0 + 2, nv0); _mm256_storeu_si256(p1 + 2, nv1);
        leaf_unpack_xy_2blk<St>(x3, y3, sh_inv256, nv0, nv1);
        _mm256_storeu_si256(p0 + 3, nv0); _mm256_storeu_si256(p1 + 3, nv1);
    }
}

void avx512_lch_leaf5_planar(uint8_t* planar, uint32_t n_blocks,
                             const LinTw32* base_tw5,
                             const LinTw32 (*blk_diff)[26],
                             const uint8_t (*rel_tw)[9][16],
                             bool forward) noexcept {
    LinTw32 cur[5];
    for (int s = 0; s < 5; ++s) cur[s] = base_tw5[s];
    constexpr uint32_t kTileBlks = 64u;
    for (uint32_t r0 = 0u; r0 < n_blocks; r0 += kTileBlks) {
        const uint32_t r1 = (r0 + kTileBlks < n_blocks) ? (r0 + kTileBlks) : n_blocks;
        if (forward) {
            leaf_stage_pass_avx512<4, true>(planar, r0, r1, &cur[4], blk_diff[4], rel_tw[4]);
            leaf_stage_pass_avx512<3, true>(planar, r0, r1, &cur[3], blk_diff[3], rel_tw[3]);
            leaf_stage_pass_avx512<2, true>(planar, r0, r1, &cur[2], blk_diff[2], rel_tw[2]);
            leaf_stage_pass_avx512<1, true>(planar, r0, r1, &cur[1], blk_diff[1], rel_tw[1]);
            leaf_stage_pass_avx512<0, true>(planar, r0, r1, &cur[0], blk_diff[0], rel_tw[0]);
        } else {
            leaf_stage_pass_avx512<0, false>(planar, r0, r1, &cur[0], blk_diff[0], rel_tw[0]);
            leaf_stage_pass_avx512<1, false>(planar, r0, r1, &cur[1], blk_diff[1], rel_tw[1]);
            leaf_stage_pass_avx512<2, false>(planar, r0, r1, &cur[2], blk_diff[2], rel_tw[2]);
            leaf_stage_pass_avx512<3, false>(planar, r0, r1, &cur[3], blk_diff[3], rel_tw[3]);
            leaf_stage_pass_avx512<4, false>(planar, r0, r1, &cur[4], blk_diff[4], rel_tw[4]);
        }
    }
}

// ============================================================================
// 32-Lane Batched Monic Subproduct Tree (512-bit ZMM + 32-reg EVEX YMM)
// ============================================================================

CHEETAH_NOINLINE void batch32_fft_planar_avx512(uint8_t* buf, uint32_t S, uint32_t q,
                                                const LinTw32 (*tw_s)[16], bool forward) noexcept {
    if (forward) {
        for (int s = static_cast<int>(q) - 1; s >= 0; --s) {
            const uint32_t st = static_cast<uint32_t>(s);
            const uint32_t half = uint32_t{1} << st;
            const uint32_t step = half << 1u;
            const uint32_t num_g = S >> (st + 1u);
            for (uint32_t g = 0u; g < num_g; ++g) {
                const Tw32Vec512 v = bc_lin_tw32_512(tw_s[st][g]);
                const uint32_t base = g * step;
                uint8_t* bx = buf + static_cast<size_t>(base) * 128u;
                uint8_t* by = bx + static_cast<size_t>(half) * 128u;
                tower32_r2_fwd_row<Twiddle32Kind::General32>(bx, by, v, static_cast<size_t>(half) * 128u);
            }
        }
    } else {
        for (uint32_t st = 0u; st < q; ++st) {
            const uint32_t half = uint32_t{1} << st;
            const uint32_t step = half << 1u;
            const uint32_t num_g = S >> (st + 1u);
            for (uint32_t g = 0u; g < num_g; ++g) {
                const Tw32Vec512 v = bc_lin_tw32_512(tw_s[st][g]);
                const uint32_t base = g * step;
                uint8_t* bx = buf + static_cast<size_t>(base) * 128u;
                uint8_t* by = bx + static_cast<size_t>(half) * 128u;
                tower32_r2_inv_row<Twiddle32Kind::General32>(bx, by, v, static_cast<size_t>(half) * 128u);
            }
        }
    }
}

CHEETAH_NOINLINE void batch32_apply_wrap_avx512(uint8_t* dst_poly, uint32_t S,
                                                uint32_t s_gam, uint32_t b_q,
                                                const uint8_t* degs32, uint32_t need) noexcept {
    const __m256i vdegs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(degs32));
    const __m256i vt = _mm256_set1_epi8(static_cast<char>(static_cast<uint8_t>(need - 1u)));
    const __m512i vm = _mm512_broadcast_i64x4(_mm256_cmpgt_epi8(vdegs, vt));
    const __m512i vg01 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_set1_epi8(static_cast<char>(s_gam & 0xFFu))),
        _mm256_set1_epi8(static_cast<char>((s_gam >> 8u) & 0xFFu)), 1);
    const __m512i vg23 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_set1_epi8(static_cast<char>((s_gam >> 16u) & 0xFFu))),
        _mm256_set1_epi8(static_cast<char>((s_gam >> 24u) & 0xFFu)), 1);
    const __m512i vb01 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_set1_epi8(static_cast<char>(b_q & 0xFFu))),
        _mm256_set1_epi8(static_cast<char>((b_q >> 8u) & 0xFFu)), 1);
    const __m512i vb23 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_set1_epi8(static_cast<char>((b_q >> 16u) & 0xFFu))),
        _mm256_set1_epi8(static_cast<char>((b_q >> 24u) & 0xFFu)), 1);

    uint8_t* pS = dst_poly + static_cast<size_t>(S) * 128u;
    // 0x78 = A ^ (B & C): 1 instruction for dst_poly[0] ^= (s_gam & mask)!
    _mm512_storeu_si512(dst_poly, _mm512_ternarylogic_epi32(_mm512_loadu_si512(dst_poly), vg01, vm, 0x78));
    _mm512_storeu_si512(dst_poly + 64u, _mm512_ternarylogic_epi32(_mm512_loadu_si512(dst_poly + 64u), vg23, vm, 0x78));
    _mm512_storeu_si512(pS, _mm512_and_si512(vb01, vm));
    _mm512_storeu_si512(pS + 64u, _mm512_and_si512(vb23, vm));
}

CHEETAH_NOINLINE void scale_128_lin_inplace_avx512(uint8_t* p, const LinTw32& tw) noexcept {
    const Tw32Vec512 v = bc_lin_tw32_512(tw);
    auto* vp = reinterpret_cast<__m256i*>(p);
    __m256i c0, c1, c2, c3;
    mul32_kind_256<Twiddle32Kind::General32>(
        _mm256_loadu_si256(vp), _mm256_loadu_si256(vp + 1),
        _mm256_loadu_si256(vp + 2), _mm256_loadu_si256(vp + 3), v, c0, c1, c2, c3);
    _mm256_storeu_si256(vp, c0); _mm256_storeu_si256(vp + 1, c1);
    _mm256_storeu_si256(vp + 2, c2); _mm256_storeu_si256(vp + 3, c3);
}

void avx512_subproduct_batch32(const uint32_t* roots,
                               const uint32_t* starts32,
                               const uint8_t* degs32,
                               uint32_t* out_polys,
                               uint8_t* work16k,
                               const LinTw32 (*tw_s)[16],
                               const uint32_t* s_gamma6,
                               const uint32_t* b6,
                               const LinTw32& tw_b0,
                               uint8_t alpha,
                               const TowerTwiddle& tw_beta) noexcept {
    auto row_p = [&](uint32_t idx) noexcept -> uint8_t* {
        return work16k + static_cast<size_t>(idx) * 128u;
    };
    auto* u32_tmp0 = reinterpret_cast<uint32_t*>(row_p(120u));
    auto* u32_tmp1 = reinterpret_cast<uint32_t*>(row_p(121u));
    auto* u32_tmp2 = reinterpret_cast<uint32_t*>(row_p(122u));
    uint8_t* pl_tmp = row_p(123u);
    uint8_t* mask_row = row_p(124u);

    const uint32_t b0 = b6[0];
    const uint32_t b1 = b6[1];
    const bool unit_b0 = (b0 == 1u);

    for (uint32_t j = 0u; j < 16u; ++j) {
        const uint32_t s0 = 2u * j;
        const uint32_t s1 = s0 + 1u;
        for (uint32_t b = 0u; b < 32u; ++b) {
            const uint32_t d = degs32[b];
            const uint32_t st = starts32[b];
            if (s1 < d) {
                const uint32_t r0 = roots[st + s0];
                const uint32_t r1 = roots[st + s1];
                u32_tmp0[b] = r0;
                u32_tmp1[b] = r1;
                u32_tmp2[b] = r0 ^ r1 ^ b0;
                reinterpret_cast<uint32_t*>(mask_row)[b] = b1;
            } else if (s0 < d) {
                u32_tmp0[b] = roots[st + s0];
                u32_tmp1[b] = 1u;
                u32_tmp2[b] = 1u;
                reinterpret_cast<uint32_t*>(mask_row)[b] = 0u;
            } else {
                u32_tmp0[b] = 1u;
                u32_tmp1[b] = 1u;
                u32_tmp2[b] = 0u;
                reinterpret_cast<uint32_t*>(mask_row)[b] = 0u;
            }
        }
        uint8_t* dst = row_p(3u * j);
        avx512_pack_u32_to_planar(dst, u32_tmp0, 32u);
        avx512_pack_u32_to_planar(pl_tmp, u32_tmp1, 32u);
        avx512_gf32_mul_planar(dst, pl_tmp, 128u, alpha, tw_beta);
        avx512_pack_u32_to_planar(dst + 128u, u32_tmp2, 32u);
        if (!unit_b0) scale_128_lin_inplace_avx512(dst + 128u, tw_b0);
        avx512_pack_u32_to_planar(dst + 256u, reinterpret_cast<const uint32_t*>(mask_row), 32u);
    }

    struct LvlCfg { uint32_t q, S, pairs, in_row, out_row, ba_row, bb_row; };
    static constexpr LvlCfg lvls[4] = {
        {2u,  4u, 8u,  0u, 48u, 88u, 92u},
        {3u,  8u, 4u, 48u,  0u, 88u, 96u},
        {4u, 16u, 2u,  0u, 36u, 70u, 86u},
        {5u, 32u, 1u, 36u, 36u, 70u,  0u},
    };
    for (uint32_t li = 0u; li < 4u; ++li) {
        const LvlCfg& lc = lvls[li];
        const uint32_t half_rows = (lc.S >> 1u) + 1u;
        const uint32_t out_stride_rows = lc.S + 1u;
        uint8_t* ba = row_p(lc.ba_row);
        uint8_t* bb = row_p(lc.bb_row);
        for (uint32_t j = 0u; j < lc.pairs; ++j) {
            const uint8_t* pa = row_p(lc.in_row + (2u * j) * half_rows);
            const uint8_t* pb = row_p(lc.in_row + (2u * j + 1u) * half_rows);
            avx512_copy_mem(ba, pa, static_cast<size_t>(half_rows) * 128u);
            std::memset(ba + static_cast<size_t>(half_rows) * 128u, 0,
                        static_cast<size_t>(lc.S - half_rows) * 128u);
            avx512_copy_mem(bb, pb, static_cast<size_t>(half_rows) * 128u);
            std::memset(bb + static_cast<size_t>(half_rows) * 128u, 0,
                        static_cast<size_t>(lc.S - half_rows) * 128u);

            batch32_fft_planar_avx512(ba, lc.S, lc.q, tw_s, true);
            batch32_fft_planar_avx512(bb, lc.S, lc.q, tw_s, true);
            avx512_gf32_mul_planar(ba, bb, static_cast<size_t>(lc.S) * 128u, alpha, tw_beta);
            batch32_fft_planar_avx512(ba, lc.S, lc.q, tw_s, false);

            uint8_t* dst = row_p(lc.out_row + j * out_stride_rows);
            avx512_copy_mem(dst, ba, static_cast<size_t>(lc.S) * 128u);
            const uint32_t need = (j + 1u) * lc.S;
            batch32_apply_wrap_avx512(dst, lc.S, s_gamma6[lc.q], b6[lc.q], degs32, need);
        }
    }

    for (uint32_t k = 0u; k < 33u; ++k) {
        avx512_unpack_planar_to_u32(u32_tmp0, row_p(36u + k), 32u);
        for (uint32_t b = 0u; b < 32u; ++b) {
            out_polys[b * 33u + k] = u32_tmp0[b];
        }
    }
}

// ============================================================================
// 32-Lane Register-Resident EVEX YMM Montgomery Batch Inversion (0 bounces, 0 spills!)
// ============================================================================

CHEETAH_NOINLINE void avx512_mont_fwd_pass(const uint32_t* __restrict vals,
                                           uint32_t* __restrict out,
                                           uint32_t n_blocks,
                                           uint32_t* __restrict final32_out,
                                           uint8_t alpha,
                                           const TowerTwiddle& tw_beta) noexcept {
    const __m256i shuf = _mm512_castsi512_si256(u32_shuf_mask_512());
    const __m256i valpha = bc_u8_256(alpha);
    const __m256i vbk0 = bc_u8_256(tw_beta.k0);
    const __m256i vbk1 = bc_u8_256(tw_beta.k1);
    const __m256i vbk2 = bc_u8_256(tw_beta.k2);

    const auto* vp0 = reinterpret_cast<const __m256i*>(vals);
    __m256i acc0 = _mm256_loadu_si256(vp0), acc1 = _mm256_loadu_si256(vp0 + 1);
    __m256i acc2 = _mm256_loadu_si256(vp0 + 2), acc3 = _mm256_loadu_si256(vp0 + 3);
    transpose4x4_u32_256(acc0, acc1, acc2, acc3, shuf);
    auto* out_b = reinterpret_cast<__m256i*>(out);
    _mm256_storeu_si256(out_b, acc0); _mm256_storeu_si256(out_b + 1, acc1);
    _mm256_storeu_si256(out_b + 2, acc2); _mm256_storeu_si256(out_b + 3, acc3);

    for (uint32_t i = 1u; i < n_blocks; ++i) {
        const auto* vp = reinterpret_cast<const __m256i*>(vals + static_cast<size_t>(i) * 32u);
        __m256i v0 = _mm256_loadu_si256(vp), v1 = _mm256_loadu_si256(vp + 1);
        __m256i v2 = _mm256_loadu_si256(vp + 2), v3 = _mm256_loadu_si256(vp + 3);
        transpose4x4_u32_256(v0, v1, v2, v3, shuf);
        __m256i r0, r1, r2, r3;
        mul32_dyn_256(v0, v1, v2, v3, acc0, acc1, acc2, acc3, valpha, vbk0, vbk1, vbk2, r0, r1, r2, r3);
        acc0 = r0; acc1 = r1; acc2 = r2; acc3 = r3;
        auto* dp = out_b + static_cast<size_t>(i) * 4u;
        _mm256_storeu_si256(dp, acc0); _mm256_storeu_si256(dp + 1, acc1);
        _mm256_storeu_si256(dp + 2, acc2); _mm256_storeu_si256(dp + 3, acc3);
    }

    __m256i f0, f1, f2, f3;
    untranspose4x4_u32_256_fast(acc0, acc1, acc2, acc3, f0, f1, f2, f3);
    auto* fp = reinterpret_cast<__m256i*>(final32_out);
    _mm256_storeu_si256(fp, f0); _mm256_storeu_si256(fp + 1, f1);
    _mm256_storeu_si256(fp + 2, f2); _mm256_storeu_si256(fp + 3, f3);
}

CHEETAH_NOINLINE void avx512_mont_bwd_pass(const uint32_t* __restrict vals,
                                           uint32_t* __restrict out,
                                           uint32_t n_blocks,
                                           const uint32_t* __restrict inv32_in,
                                           uint8_t* __restrict /*scratch256*/,
                                           uint8_t alpha,
                                           const TowerTwiddle& tw_beta) noexcept {
    const __m256i shuf = _mm512_castsi512_si256(u32_shuf_mask_512());
    const __m256i valpha = bc_u8_256(alpha);
    const __m256i vbk0 = bc_u8_256(tw_beta.k0);
    const __m256i vbk1 = bc_u8_256(tw_beta.k1);
    const __m256i vbk2 = bc_u8_256(tw_beta.k2);

    const auto* ip = reinterpret_cast<const __m256i*>(inv32_in);
    __m256i inv0 = _mm256_loadu_si256(ip), inv1 = _mm256_loadu_si256(ip + 1);
    __m256i inv2 = _mm256_loadu_si256(ip + 2), inv3 = _mm256_loadu_si256(ip + 3);
    transpose4x4_u32_256(inv0, inv1, inv2, inv3, shuf);

    auto* out_b = reinterpret_cast<__m256i*>(out);
    for (uint32_t i = n_blocks - 1u; i > 0u; --i) {
        const auto* prev = out_b + static_cast<size_t>(i - 1u) * 4u;
        __m256i r0, r1, r2, r3, o0, o1, o2, o3;
        mul32_dyn_256(inv0, inv1, inv2, inv3,
                      _mm256_loadu_si256(prev), _mm256_loadu_si256(prev + 1),
                      _mm256_loadu_si256(prev + 2), _mm256_loadu_si256(prev + 3),
                      valpha, vbk0, vbk1, vbk2, r0, r1, r2, r3);
        untranspose4x4_u32_256_fast(r0, r1, r2, r3, o0, o1, o2, o3);
        auto* dp = out_b + static_cast<size_t>(i) * 4u;
        _mm256_storeu_si256(dp, o0); _mm256_storeu_si256(dp + 1, o1);
        _mm256_storeu_si256(dp + 2, o2); _mm256_storeu_si256(dp + 3, o3);

        const auto* vp = reinterpret_cast<const __m256i*>(vals + static_cast<size_t>(i) * 32u);
        __m256i v0 = _mm256_loadu_si256(vp), v1 = _mm256_loadu_si256(vp + 1);
        __m256i v2 = _mm256_loadu_si256(vp + 2), v3 = _mm256_loadu_si256(vp + 3);
        transpose4x4_u32_256(v0, v1, v2, v3, shuf);
        mul32_dyn_256(inv0, inv1, inv2, inv3, v0, v1, v2, v3, valpha, vbk0, vbk1, vbk2, inv0, inv1, inv2, inv3);
    }

    __m256i o0, o1, o2, o3;
    untranspose4x4_u32_256_fast(inv0, inv1, inv2, inv3, o0, o1, o2, o3);
    _mm256_storeu_si256(out_b, o0); _mm256_storeu_si256(out_b + 1, o1);
    _mm256_storeu_si256(out_b + 2, o2); _mm256_storeu_si256(out_b + 3, o3);
}

// ============================================================================
// LinTw32 Few-Loss Barycentric Accumulators (XFER-03/04: Delayed Karatsuba,
// 1x2 & 2x2 Broadcast Reuse, 0 ZMM Spills, + ALGO-08 GF(2^16) Subfield MAC)
// ============================================================================

template <typename T>
static CHEETAH_FORCE_INLINE const T* pin_ptr512(const T* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(p));
#endif
    return p;
}

static CHEETAH_FORCE_INLINE __m512i zmm_xor3(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi64(a, b, c, 0x96);
}

static CHEETAH_FORCE_INLINE __m256i ymm_xor3(__m256i a, __m256i b, __m256i c) noexcept {
    return _mm256_ternarylogic_epi64(a, b, c, 0x96);
}

static CHEETAH_FORCE_INLINE void load_planar32_256B_01(
    const uint8_t* p, __m512i& a0, __m512i& a1) noexcept {
    const __m512i p0_01 = _mm512_loadu_si512(p);
    const __m512i p1_01 = _mm512_loadu_si512(p + 128u);
    a0 = _mm512_shuffle_i64x2(p0_01, p1_01, 0x44);
    a1 = _mm512_shuffle_i64x2(p0_01, p1_01, 0xEE);
}

static CHEETAH_FORCE_INLINE void load_planar32_256B_23(
    const uint8_t* p, __m512i& a2, __m512i& a3) noexcept {
    const __m512i p0_23 = _mm512_loadu_si512(p + 64u);
    const __m512i p1_23 = _mm512_loadu_si512(p + 192u);
    a2 = _mm512_shuffle_i64x2(p0_23, p1_23, 0x44);
    a3 = _mm512_shuffle_i64x2(p0_23, p1_23, 0xEE);
}

static CHEETAH_FORCE_INLINE void store_planar32_256B_accum(
    uint8_t* dst, __m512i c0, __m512i c1, __m512i c2, __m512i c3,
    bool first_batch, bool nt_store) noexcept {
    __m512i w0 = _mm512_shuffle_i64x2(c0, c1, 0x44);
    __m512i w2 = _mm512_shuffle_i64x2(c0, c1, 0xEE);
    __m512i w1 = _mm512_shuffle_i64x2(c2, c3, 0x44);
    __m512i w3 = _mm512_shuffle_i64x2(c2, c3, 0xEE);
    if (!first_batch) {
        w0 = _mm512_xor_si512(w0, _mm512_loadu_si512(dst));
        w1 = _mm512_xor_si512(w1, _mm512_loadu_si512(dst + 64u));
        w2 = _mm512_xor_si512(w2, _mm512_loadu_si512(dst + 128u));
        w3 = _mm512_xor_si512(w3, _mm512_loadu_si512(dst + 192u));
    }
    const bool nt64 = nt_store && ((reinterpret_cast<uintptr_t>(dst) & uintptr_t(63u)) == 0u);
    store64_opt(dst, w0, nt64);
    store64_opt(dst + 64u, w1, nt64);
    store64_opt(dst + 128u, w2, nt64);
    store64_opt(dst + 192u, w3, nt64);
}

static CHEETAH_FORCE_INLINE void load_gf16pair_128B_unpack(
    const uint8_t* p, __m512i& lo, __m512i& hi) noexcept {
    const __m512i p0 = _mm512_loadu_si512(p);
    const __m512i p1 = _mm512_loadu_si512(p + 64u);
    lo = _mm512_shuffle_i64x2(p0, p1, 0x44);  // [32B b0 | 32B b2]
    hi = _mm512_shuffle_i64x2(p0, p1, 0xEE);  // [32B b1 | 32B b3]
}

static CHEETAH_FORCE_INLINE void store_gf16pair_128B_accum(
    uint8_t* dst, __m512i lo, __m512i hi, bool first_batch, bool nt_store) noexcept {
    __m512i w0 = _mm512_shuffle_i64x2(lo, hi, 0x44);  // [32B c0 | 32B c1]
    __m512i w1 = _mm512_shuffle_i64x2(lo, hi, 0xEE);  // [32B c2 | 32B c3]
    if (!first_batch) {
        w0 = _mm512_xor_si512(w0, _mm512_loadu_si512(dst));
        w1 = _mm512_xor_si512(w1, _mm512_loadu_si512(dst + 64u));
    }
    const bool nt64 = nt_store && ((reinterpret_cast<uintptr_t>(dst) & uintptr_t(63u)) == 0u);
    store64_opt(dst, w0, nt64);
    store64_opt(dst + 64u, w1, nt64);
}

CHEETAH_NOINLINE void avx512_bary32_xor_accum(uint8_t* __restrict dst0,
                                              const uint8_t* const* __restrict srcs,
                                              uint32_t count, size_t len,
                                              bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) std::memset(dst0, 0, len);
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    const bool nt64 = nt_store && ((reinterpret_cast<uintptr_t>(dst0) & uintptr_t(63u)) == 0u);
    // For full128 > 8192 && !nt_store: 4-way unrolled pos64 (JB=4 -> 4/8 L1d ways, 4 prefetch streams,
    // 0 dst R/W inside the 4-shard bundle, 0 ZMM spills -> 45+ GB/s single-core!).
    if (full128 > 8192u && !nt_store) {
        uint32_t jb = 0u;
        for (; jb + 4u <= count; jb += 4u) {
            const bool fb = first_batch && (jb == 0u);
            const uint8_t* s0 = srcs[jb];
            const uint8_t* s1 = srcs[jb + 1u];
            const uint8_t* s2 = srcs[jb + 2u];
            const uint8_t* s3 = srcs[jb + 3u];
            for (size_t pos = 0u; pos + 128u <= full128; pos += 128u) {
                __m512i a0 = fb ? _mm512_setzero_si512() : _mm512_loadu_si512(dst0 + pos);
                __m512i a1 = fb ? _mm512_setzero_si512() : _mm512_loadu_si512(dst0 + pos + 64u);
                a0 = zmm_xor3(a0, _mm512_loadu_si512(s0 + pos), _mm512_loadu_si512(s1 + pos));
                a1 = zmm_xor3(a1, _mm512_loadu_si512(s0 + pos + 64u), _mm512_loadu_si512(s1 + pos + 64u));
                a0 = zmm_xor3(a0, _mm512_loadu_si512(s2 + pos), _mm512_loadu_si512(s3 + pos));
                a1 = zmm_xor3(a1, _mm512_loadu_si512(s2 + pos + 64u), _mm512_loadu_si512(s3 + pos + 64u));
                _mm512_storeu_si512(dst0 + pos, a0);
                _mm512_storeu_si512(dst0 + pos + 64u, a1);
            }
        }
        if (jb < count) {
            const bool fb = first_batch && (jb == 0u);
            for (size_t pos = 0u; pos + 128u <= full128; pos += 128u) {
                __m512i a0 = fb ? _mm512_setzero_si512() : _mm512_loadu_si512(dst0 + pos);
                __m512i a1 = fb ? _mm512_setzero_si512() : _mm512_loadu_si512(dst0 + pos + 64u);
                for (uint32_t j = jb; j < count; ++j) {
                    a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(srcs[j] + pos));
                    a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(srcs[j] + pos + 64u));
                }
                _mm512_storeu_si512(dst0 + pos, a0);
                _mm512_storeu_si512(dst0 + pos + 64u, a1);
            }
        }
        if ((len & size_t(64u)) != 0u) {
            __m512i a0 = first_batch ? _mm512_setzero_si512() : _mm512_loadu_si512(dst0 + full128);
            uint32_t j = 0u;
            for (; j + 1u < count; j += 2u) {
                a0 = zmm_xor3(a0, _mm512_loadu_si512(srcs[j] + full128),
                              _mm512_loadu_si512(srcs[j + 1u] + full128));
            }
            if (j < count) a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(srcs[j] + full128));
            _mm512_storeu_si512(dst0 + full128, a0);
        }
        return;
    }
    // 2-level JB=4 x L1-tiled j-outer streaming for L1/L2 tiles [1024..8192] without NT stores:
    if (full128 >= 1024u && !nt_store) {
        constexpr uint32_t kJBlock = 4u;
        constexpr size_t kXorTile = 16384u;
        for (uint32_t jb = 0u; jb < count; jb += kJBlock) {
            const uint32_t j_end = (jb + kJBlock < count) ? (jb + kJBlock) : count;
            const bool fb = first_batch && (jb == 0u);
            for (size_t base = 0u; base < full128; base += kXorTile) {
                const size_t tile_end = (base + kXorTile < full128) ? (base + kXorTile) : full128;
                uint32_t j = jb;
                if (fb) {
                    const uint8_t* s0 = srcs[jb];
                    for (size_t pos = base; pos + 256u <= tile_end; pos += 256u) {
                        _mm512_storeu_si512(dst0 + pos, _mm512_loadu_si512(s0 + pos));
                        _mm512_storeu_si512(dst0 + pos + 64u, _mm512_loadu_si512(s0 + pos + 64u));
                        _mm512_storeu_si512(dst0 + pos + 128u, _mm512_loadu_si512(s0 + pos + 128u));
                        _mm512_storeu_si512(dst0 + pos + 192u, _mm512_loadu_si512(s0 + pos + 192u));
                    }
                    if (((tile_end - base) & size_t(128u)) != 0u) {
                        const size_t pos = tile_end - 128u;
                        _mm512_storeu_si512(dst0 + pos, _mm512_loadu_si512(s0 + pos));
                        _mm512_storeu_si512(dst0 + pos + 64u, _mm512_loadu_si512(s0 + pos + 64u));
                    }
                    j = jb + 1u;
                }
                for (; j + 1u < j_end; j += 2u) {
                    const uint8_t* s0 = srcs[j];
                    const uint8_t* s1 = srcs[j + 1u];
                    for (size_t pos = base; pos + 256u <= tile_end; pos += 256u) {
                        _mm512_storeu_si512(dst0 + pos, zmm_xor3(_mm512_loadu_si512(dst0 + pos), _mm512_loadu_si512(s0 + pos), _mm512_loadu_si512(s1 + pos)));
                        _mm512_storeu_si512(dst0 + pos + 64u, zmm_xor3(_mm512_loadu_si512(dst0 + pos + 64u), _mm512_loadu_si512(s0 + pos + 64u), _mm512_loadu_si512(s1 + pos + 64u)));
                        _mm512_storeu_si512(dst0 + pos + 128u, zmm_xor3(_mm512_loadu_si512(dst0 + pos + 128u), _mm512_loadu_si512(s0 + pos + 128u), _mm512_loadu_si512(s1 + pos + 128u)));
                        _mm512_storeu_si512(dst0 + pos + 192u, zmm_xor3(_mm512_loadu_si512(dst0 + pos + 192u), _mm512_loadu_si512(s0 + pos + 192u), _mm512_loadu_si512(s1 + pos + 192u)));
                    }
                    if (((tile_end - base) & size_t(128u)) != 0u) {
                        const size_t pos = tile_end - 128u;
                        _mm512_storeu_si512(dst0 + pos, zmm_xor3(_mm512_loadu_si512(dst0 + pos), _mm512_loadu_si512(s0 + pos), _mm512_loadu_si512(s1 + pos)));
                        _mm512_storeu_si512(dst0 + pos + 64u, zmm_xor3(_mm512_loadu_si512(dst0 + pos + 64u), _mm512_loadu_si512(s0 + pos + 64u), _mm512_loadu_si512(s1 + pos + 64u)));
                    }
                }
                if (j < j_end) {
                    const uint8_t* s0 = srcs[j];
                    for (size_t pos = base; pos + 256u <= tile_end; pos += 256u) {
                        _mm512_storeu_si512(dst0 + pos, _mm512_xor_si512(_mm512_loadu_si512(dst0 + pos), _mm512_loadu_si512(s0 + pos)));
                        _mm512_storeu_si512(dst0 + pos + 64u, _mm512_xor_si512(_mm512_loadu_si512(dst0 + pos + 64u), _mm512_loadu_si512(s0 + pos + 64u)));
                        _mm512_storeu_si512(dst0 + pos + 128u, _mm512_xor_si512(_mm512_loadu_si512(dst0 + pos + 128u), _mm512_loadu_si512(s0 + pos + 128u)));
                        _mm512_storeu_si512(dst0 + pos + 192u, _mm512_xor_si512(_mm512_loadu_si512(dst0 + pos + 192u), _mm512_loadu_si512(s0 + pos + 192u)));
                    }
                    if (((tile_end - base) & size_t(128u)) != 0u) {
                        const size_t pos = tile_end - 128u;
                        _mm512_storeu_si512(dst0 + pos, _mm512_xor_si512(_mm512_loadu_si512(dst0 + pos), _mm512_loadu_si512(s0 + pos)));
                        _mm512_storeu_si512(dst0 + pos + 64u, _mm512_xor_si512(_mm512_loadu_si512(dst0 + pos + 64u), _mm512_loadu_si512(s0 + pos + 64u)));
                    }
                }
            }
        }
        if ((len & size_t(64u)) != 0u) {
            __m512i a0 = first_batch ? _mm512_setzero_si512() : _mm512_loadu_si512(dst0 + full128);
            uint32_t j = 0u;
            for (; j + 1u < count; j += 2u) {
                a0 = zmm_xor3(a0, _mm512_loadu_si512(srcs[j] + full128),
                              _mm512_loadu_si512(srcs[j + 1u] + full128));
            }
            if (j < count) a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(srcs[j] + full128));
            _mm512_storeu_si512(dst0 + full128, a0);
        }
        return;
    }
    size_t pos = 0u;
    for (; pos + 256u <= full128; pos += 256u) {
        __m512i a0 = first_batch ? _mm512_setzero_si512() : _mm512_loadu_si512(dst0 + pos);
        __m512i a1 = first_batch ? _mm512_setzero_si512() : _mm512_loadu_si512(dst0 + pos + 64u);
        __m512i a2 = first_batch ? _mm512_setzero_si512() : _mm512_loadu_si512(dst0 + pos + 128u);
        __m512i a3 = first_batch ? _mm512_setzero_si512() : _mm512_loadu_si512(dst0 + pos + 192u);
        uint32_t j = 0u;
        for (; j + 1u < count; j += 2u) {
            const uint8_t* s0 = srcs[j] + pos;
            const uint8_t* s1 = srcs[j + 1u] + pos;
            a0 = zmm_xor3(a0, _mm512_loadu_si512(s0), _mm512_loadu_si512(s1));
            a1 = zmm_xor3(a1, _mm512_loadu_si512(s0 + 64u), _mm512_loadu_si512(s1 + 64u));
            a2 = zmm_xor3(a2, _mm512_loadu_si512(s0 + 128u), _mm512_loadu_si512(s1 + 128u));
            a3 = zmm_xor3(a3, _mm512_loadu_si512(s0 + 192u), _mm512_loadu_si512(s1 + 192u));
        }
        if (j < count) {
            const uint8_t* s0 = srcs[j] + pos;
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(s0));
            a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(s0 + 64u));
            a2 = _mm512_xor_si512(a2, _mm512_loadu_si512(s0 + 128u));
            a3 = _mm512_xor_si512(a3, _mm512_loadu_si512(s0 + 192u));
        }
        store64_opt(dst0 + pos, a0, nt64);
        store64_opt(dst0 + pos + 64u, a1, nt64);
        store64_opt(dst0 + pos + 128u, a2, nt64);
        store64_opt(dst0 + pos + 192u, a3, nt64);
    }
    if (pos + 128u <= full128) {
        __m512i a0 = first_batch ? _mm512_setzero_si512() : _mm512_loadu_si512(dst0 + pos);
        __m512i a1 = first_batch ? _mm512_setzero_si512() : _mm512_loadu_si512(dst0 + pos + 64u);
        uint32_t j = 0u;
        for (; j + 1u < count; j += 2u) {
            const uint8_t* s0 = srcs[j] + pos;
            const uint8_t* s1 = srcs[j + 1u] + pos;
            a0 = zmm_xor3(a0, _mm512_loadu_si512(s0), _mm512_loadu_si512(s1));
            a1 = zmm_xor3(a1, _mm512_loadu_si512(s0 + 64u), _mm512_loadu_si512(s1 + 64u));
        }
        if (j < count) {
            const uint8_t* s0 = srcs[j] + pos;
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(s0));
            a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(s0 + 64u));
        }
        store64_opt(dst0 + pos, a0, nt64);
        store64_opt(dst0 + pos + 64u, a1, nt64);
    }
    if ((len & size_t(64u)) != 0u) {
        __m512i a0 = first_batch ? _mm512_setzero_si512() : _mm512_loadu_si512(dst0 + full128);
        uint32_t j = 0u;
        for (; j + 1u < count; j += 2u) {
            a0 = zmm_xor3(a0, _mm512_loadu_si512(srcs[j] + full128),
                          _mm512_loadu_si512(srcs[j + 1u] + full128));
        }
        if (j < count) a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(srcs[j] + full128));
        _mm512_storeu_si512(dst0 + full128, a0);
    }
}

CHEETAH_NOINLINE void avx512_bary32_accum_1_lin_tail64(
    uint8_t* __restrict dst0, const uint8_t* const* __restrict srcs,
    const LinTw32* __restrict tw0, uint32_t count, size_t tail_off, bool first_batch) noexcept {
    const auto* dp_in = reinterpret_cast<const __m128i*>(dst0 + tail_off);
    __m128i acc0 = first_batch ? _mm_setzero_si128() : _mm_loadu_si128(dp_in);
    __m128i acc1 = first_batch ? _mm_setzero_si128() : _mm_loadu_si128(dp_in + 1);
    __m128i acc2 = first_batch ? _mm_setzero_si128() : _mm_loadu_si128(dp_in + 2);
    __m128i acc3 = first_batch ? _mm_setzero_si128() : _mm_loadu_si128(dp_in + 3);
    for (uint32_t j = 0u; j < count; ++j) {
        const auto* sp = reinterpret_cast<const __m128i*>(srcs[j] + tail_off);
        acc_lin32_planes_128(acc0, acc1, acc2, acc3,
                             _mm_loadu_si128(sp), _mm_loadu_si128(sp + 1),
                             _mm_loadu_si128(sp + 2), _mm_loadu_si128(sp + 3), tw0[j]);
    }
    auto* dp = reinterpret_cast<__m128i*>(dst0 + tail_off);
    _mm_storeu_si128(dp, acc0); _mm_storeu_si128(dp + 1, acc1);
    _mm_storeu_si128(dp + 2, acc2); _mm_storeu_si128(dp + 3, acc3);
}

// XFER-03/04: 1x2 Broadcast-Reusing Delayed 3-Product Karatsuba (512 B = 2x256B superblocks,
// 12 acc + 8 src + 4 temp <= 24/32 ZMMs, -50% vpbroadcastb, -21.9% vpternlogq, 0 spills).
CHEETAH_NOINLINE void avx512_bary32_accum_1_dk_lin_main(
    uint8_t* __restrict dst0, const uint8_t* const* __restrict srcs,
    const LinTw32* __restrict tw0, uint32_t count, size_t full128,
    bool first_batch, bool nt_store) noexcept {
    constexpr uint32_t kJBlock = 32u;
    for (uint32_t jb = 0u; jb < count; jb += kJBlock) {
        const uint32_t j_end = (jb + kJBlock < count) ? (jb + kJBlock) : count;
        const bool fb = first_batch && (jb == 0u);
        const bool nt = nt_store && (j_end == count);
    size_t pos = 0u;
    for (; pos + 512u <= full128; pos += 512u) {
        const __m512i z = _mm512_setzero_si512();
        __m512i pa0 = z, pa1 = z, qa0 = z, qa1 = z, ra0 = z, ra1 = z;
        __m512i pb0 = z, pb1 = z, qb0 = z, qb1 = z, rb0 = z, rb1 = z;
        for (uint32_t j = jb; j < j_end; ++j) {
            const uint8_t* s = srcs[j] + pos;
            const uint8_t* tk = pin_ptr512(tw0[j].k);
            __m512i va0, va1, vb0, vb1;
            load_planar32_256B_01(s, va0, va1);
            load_planar32_256B_01(s + 256u, vb0, vb1);
            {
                const __m512i c0 = bc_u8_512(tk[0]);
                const __m512i ma = gf256_mul_m512(va0, c0);
                const __m512i mb = gf256_mul_m512(vb0, c0);
                const __m512i c1 = bc_u8_512(tk[1]);
                pa0 = zmm_xor3(pa0, ma, gf256_mul_m512(va1, c1));
                pb0 = zmm_xor3(pb0, mb, gf256_mul_m512(vb1, c1));
                const __m512i c2 = bc_u8_512(tk[2]);
                pa1 = zmm_xor3(pa1, ma, gf256_mul_m512(_mm512_xor_si512(va0, va1), c2));
                pb1 = zmm_xor3(pb1, mb, gf256_mul_m512(_mm512_xor_si512(vb0, vb1), c2));
            }
            __m512i va2, va3, vb2, vb3;
            load_planar32_256B_23(s, va2, va3);
            load_planar32_256B_23(s + 256u, vb2, vb3);
            tk = pin_ptr512(tk);
            {
                const __m512i c3 = bc_u8_512(tk[3]);
                const __m512i ma = gf256_mul_m512(va2, c3);
                const __m512i mb = gf256_mul_m512(vb2, c3);
                const __m512i c4 = bc_u8_512(tk[4]);
                qa0 = zmm_xor3(qa0, ma, gf256_mul_m512(va3, c4));
                qb0 = zmm_xor3(qb0, mb, gf256_mul_m512(vb3, c4));
                const __m512i c5 = bc_u8_512(tk[5]);
                qa1 = zmm_xor3(qa1, ma, gf256_mul_m512(_mm512_xor_si512(va2, va3), c5));
                qb1 = zmm_xor3(qb1, mb, gf256_mul_m512(_mm512_xor_si512(vb2, vb3), c5));
            }
            va0 = _mm512_xor_si512(va0, va2);
            va1 = _mm512_xor_si512(va1, va3);
            vb0 = _mm512_xor_si512(vb0, vb2);
            vb1 = _mm512_xor_si512(vb1, vb3);
            tk = pin_ptr512(tk);
            {
                const __m512i c6 = bc_u8_512(tk[6]);
                const __m512i ma = gf256_mul_m512(va0, c6);
                const __m512i mb = gf256_mul_m512(vb0, c6);
                const __m512i c7 = bc_u8_512(tk[7]);
                ra0 = zmm_xor3(ra0, ma, gf256_mul_m512(va1, c7));
                rb0 = zmm_xor3(rb0, mb, gf256_mul_m512(vb1, c7));
                const __m512i c8 = bc_u8_512(tk[8]);
                ra1 = zmm_xor3(ra1, ma, gf256_mul_m512(_mm512_xor_si512(va0, va1), c8));
                rb1 = zmm_xor3(rb1, mb, gf256_mul_m512(_mm512_xor_si512(vb0, vb1), c8));
            }
        }
        store_planar32_256B_accum(dst0 + pos,
                                  _mm512_xor_si512(pa0, qa0), _mm512_xor_si512(pa1, qa1),
                                  _mm512_xor_si512(pa0, ra0), _mm512_xor_si512(pa1, ra1),
                                  fb, nt);
        store_planar32_256B_accum(dst0 + pos + 256u,
                                  _mm512_xor_si512(pb0, qb0), _mm512_xor_si512(pb1, qb1),
                                  _mm512_xor_si512(pb0, rb0), _mm512_xor_si512(pb1, rb1),
                                  fb, nt);
    }
    if (pos + 256u <= full128) {
        const __m512i z = _mm512_setzero_si512();
        __m512i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;
        for (uint32_t j = jb; j < j_end; ++j) {
            __m512i a0, a1, a2, a3;
            load_planar32_256B_unpack(srcs[j] + pos, a0, a1, a2, a3);
            const uint8_t* tk = pin_ptr512(tw0[j].k);
            {
                const __m512i m = gf256_mul_m512(a0, bc_u8_512(tk[0]));
                p0 = zmm_xor3(p0, m, gf256_mul_m512(a1, bc_u8_512(tk[1])));
                p1 = zmm_xor3(p1, m, gf256_mul_m512(_mm512_xor_si512(a0, a1), bc_u8_512(tk[2])));
            }
            {
                const __m512i m = gf256_mul_m512(a2, bc_u8_512(tk[3]));
                q0 = zmm_xor3(q0, m, gf256_mul_m512(a3, bc_u8_512(tk[4])));
                q1 = zmm_xor3(q1, m, gf256_mul_m512(_mm512_xor_si512(a2, a3), bc_u8_512(tk[5])));
            }
            {
                const __m512i s0 = _mm512_xor_si512(a0, a2);
                const __m512i s1 = _mm512_xor_si512(a1, a3);
                const __m512i m = gf256_mul_m512(s0, bc_u8_512(tk[6]));
                r0 = zmm_xor3(r0, m, gf256_mul_m512(s1, bc_u8_512(tk[7])));
                r1 = zmm_xor3(r1, m, gf256_mul_m512(_mm512_xor_si512(s0, s1), bc_u8_512(tk[8])));
            }
        }
        store_planar32_256B_accum(dst0 + pos,
                                  _mm512_xor_si512(p0, q0), _mm512_xor_si512(p1, q1),
                                  _mm512_xor_si512(p0, r0), _mm512_xor_si512(p1, r1),
                                  fb, nt);
        pos += 256u;
    }
    if (pos + 128u <= full128) {
        const auto* dp = reinterpret_cast<const __m256i*>(dst0 + pos);
        __m256i acc0 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dp);
        __m256i acc1 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dp + 1);
        __m256i acc2 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dp + 2);
        __m256i acc3 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dp + 3);
        for (uint32_t j = jb; j < j_end; ++j) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + pos);
            acc_lin32_planes_256(acc0, acc1, acc2, acc3,
                                 _mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1),
                                 _mm256_loadu_si256(sp + 2), _mm256_loadu_si256(sp + 3), tw0[j]);
        }
        store128_opt(dst0 + pos, acc0, acc1, acc2, acc3, nt);
    }
    }
}

void avx512_bary32_accum_1_dk_lin(uint8_t* __restrict dst0,
                                  const uint8_t* const* __restrict srcs,
                                  const LinTw32* __restrict tw0,
                                  uint32_t count, size_t len,
                                  bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) std::memset(dst0, 0, len);
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        avx512_bary32_accum_1_dk_lin_main(dst0, srcs, tw0, count, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        avx512_bary32_accum_1_lin_tail64(dst0, srcs, tw0, count, full128, first_batch);
    }
}

void avx512_bary32_accum_1_lin(uint8_t* __restrict dst0,
                               const uint8_t* const* __restrict srcs,
                               const LinTw32* __restrict tw0,
                               uint32_t count, size_t len,
                               bool first_batch, bool nt_store) noexcept {
    avx512_bary32_accum_1_dk_lin(dst0, srcs, tw0, count, len, first_batch, nt_store);
}

// XFER-04: 2x2 Broadcast-Reusing GF(2^32) tile (512 B = 2x256B superblocks, 16 acc + 8 src + 3 temp = 27/32 ZMMs, 0 spills).
CHEETAH_NOINLINE void avx512_bary32_accum_2_lin_main(
    uint8_t* __restrict dst0, uint8_t* __restrict dst1,
    const uint8_t* const* __restrict srcs,
    const LinTw32* __restrict tw0, const LinTw32* __restrict tw1,
    uint32_t count, size_t full128, bool first_batch, bool nt_store) noexcept {
    constexpr uint32_t kJBlock = 32u;
    for (uint32_t jb = 0u; jb < count; jb += kJBlock) {
        const uint32_t j_end = (jb + kJBlock < count) ? (jb + kJBlock) : count;
        const bool fb = first_batch && (jb == 0u);
        const bool nt = nt_store && (j_end == count);
    size_t pos = 0u;
    for (; pos + 512u <= full128; pos += 512u) {
        const __m512i z = _mm512_setzero_si512();
        __m512i a0_0 = z, a0_1 = z, a0_2 = z, a0_3 = z;
        __m512i a1_0 = z, a1_1 = z, a1_2 = z, a1_3 = z;
        __m512i b0_0 = z, b0_1 = z, b0_2 = z, b0_3 = z;
        __m512i b1_0 = z, b1_1 = z, b1_2 = z, b1_3 = z;
        auto acc_2x2_p = [](__m512i& o0, __m512i& o1, __m512i& o2, __m512i& o3,
                            __m512i& q0, __m512i& q1, __m512i& q2, __m512i& q3,
                            __m512i va0, __m512i va1, __m512i vb0, __m512i vb1,
                            const uint8_t* tk) noexcept {
            tk = pin_ptr512(tk);
            const __m512i c0 = bc_u8_512(tk[0]);
            const __m512i pa0 = gf256_mul_m512(va0, c0);
            const __m512i pb0 = gf256_mul_m512(vb0, c0);
            tk = pin_ptr512(tk);
            {
                const __m512i c1 = bc_u8_512(tk[1]);
                const __m512i pa1 = gf256_mul_m512(va1, c1);
                o0 = zmm_xor3(o0, pa0, pa1);
                o2 = zmm_xor3(o2, pa0, pa1);
                const __m512i pb1 = gf256_mul_m512(vb1, c1);
                q0 = zmm_xor3(q0, pb0, pb1);
                q2 = zmm_xor3(q2, pb0, pb1);
            }
            tk = pin_ptr512(tk);
            {
                const __m512i c2 = bc_u8_512(tk[2]);
                const __m512i pa2 = gf256_mul_m512(_mm512_xor_si512(va0, va1), c2);
                o1 = zmm_xor3(o1, pa0, pa2);
                o3 = zmm_xor3(o3, pa0, pa2);
                const __m512i pb2 = gf256_mul_m512(_mm512_xor_si512(vb0, vb1), c2);
                q1 = zmm_xor3(q1, pb0, pb2);
                q3 = zmm_xor3(q3, pb0, pb2);
            }
        };
        auto acc_2x2_q = [](__m512i& o0, __m512i& o1, __m512i& q0, __m512i& q1,
                            __m512i va2, __m512i va3, __m512i vb2, __m512i vb3,
                            const uint8_t* tk) noexcept {
            tk = pin_ptr512(tk);
            const __m512i c3 = bc_u8_512(tk[3]);
            const __m512i pa0 = gf256_mul_m512(va2, c3);
            const __m512i pb0 = gf256_mul_m512(vb2, c3);
            tk = pin_ptr512(tk);
            {
                const __m512i c4 = bc_u8_512(tk[4]);
                o0 = zmm_xor3(o0, pa0, gf256_mul_m512(va3, c4));
                q0 = zmm_xor3(q0, pb0, gf256_mul_m512(vb3, c4));
            }
            tk = pin_ptr512(tk);
            {
                const __m512i c5 = bc_u8_512(tk[5]);
                o1 = zmm_xor3(o1, pa0, gf256_mul_m512(_mm512_xor_si512(va2, va3), c5));
                q1 = zmm_xor3(q1, pb0, gf256_mul_m512(_mm512_xor_si512(vb2, vb3), c5));
            }
        };
        auto acc_2x2_r = [](__m512i& o2, __m512i& o3, __m512i& q2, __m512i& q3,
                            __m512i ua0, __m512i ua1, __m512i ub0, __m512i ub1,
                            const uint8_t* tk) noexcept {
            tk = pin_ptr512(tk);
            const __m512i c6 = bc_u8_512(tk[6]);
            const __m512i pa0 = gf256_mul_m512(ua0, c6);
            const __m512i pb0 = gf256_mul_m512(ub0, c6);
            tk = pin_ptr512(tk);
            {
                const __m512i c7 = bc_u8_512(tk[7]);
                o2 = zmm_xor3(o2, pa0, gf256_mul_m512(ua1, c7));
                q2 = zmm_xor3(q2, pb0, gf256_mul_m512(ub1, c7));
            }
            tk = pin_ptr512(tk);
            {
                const __m512i c8 = bc_u8_512(tk[8]);
                o3 = zmm_xor3(o3, pa0, gf256_mul_m512(_mm512_xor_si512(ua0, ua1), c8));
                q3 = zmm_xor3(q3, pb0, gf256_mul_m512(_mm512_xor_si512(ub0, ub1), c8));
            }
        };
        for (uint32_t j = jb; j < j_end; ++j) {
            const uint8_t* s = pin_ptr512(srcs[j] + pos);
            __m512i va0, va1, vb0, vb1;
            load_planar32_256B_01(s, va0, va1);
            load_planar32_256B_01(s + 256u, vb0, vb1);
            acc_2x2_p(a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, va0, va1, vb0, vb1, tw0[j].k);
            acc_2x2_p(a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, va0, va1, vb0, vb1, tw1[j].k);
            s = pin_ptr512(s);
            __m512i va2, va3, vb2, vb3;
            load_planar32_256B_23(s, va2, va3);
            load_planar32_256B_23(s + 256u, vb2, vb3);
            acc_2x2_q(a0_0, a0_1, b0_0, b0_1, va2, va3, vb2, vb3, tw0[j].k);
            acc_2x2_q(a1_0, a1_1, b1_0, b1_1, va2, va3, vb2, vb3, tw1[j].k);
            va0 = _mm512_xor_si512(va0, va2);
            va1 = _mm512_xor_si512(va1, va3);
            vb0 = _mm512_xor_si512(vb0, vb2);
            vb1 = _mm512_xor_si512(vb1, vb3);
            acc_2x2_r(a0_2, a0_3, b0_2, b0_3, va0, va1, vb0, vb1, tw0[j].k);
            acc_2x2_r(a1_2, a1_3, b1_2, b1_3, va0, va1, vb0, vb1, tw1[j].k);
        }
        store_planar32_256B_accum(dst0 + pos, a0_0, a0_1, a0_2, a0_3, fb, nt);
        store_planar32_256B_accum(dst0 + pos + 256u, b0_0, b0_1, b0_2, b0_3, fb, nt);
        store_planar32_256B_accum(dst1 + pos, a1_0, a1_1, a1_2, a1_3, fb, nt);
        store_planar32_256B_accum(dst1 + pos + 256u, b1_0, b1_1, b1_2, b1_3, fb, nt);
    }
    if (pos + 256u <= full128) {
        const __m512i z = _mm512_setzero_si512();
        __m512i p0_0 = z, p1_0 = z, q0_0 = z, q1_0 = z, r0_0 = z, r1_0 = z;
        __m512i p0_1 = z, p1_1 = z, q0_1 = z, q1_1 = z, r0_1 = z, r1_1 = z;
        auto dk_step = [](__m512i& p0, __m512i& p1, __m512i& q0, __m512i& q1, __m512i& r0, __m512i& r1,
                          __m512i x0, __m512i x1, __m512i x01,
                          __m512i x2, __m512i x3, __m512i x23,
                          __m512i u0, __m512i u1, __m512i u01, const uint8_t* tk) noexcept {
            tk = pin_ptr512(tk);
            {
                const __m512i m = gf256_mul_m512(x0, bc_u8_512(tk[0]));
                p0 = zmm_xor3(p0, m, gf256_mul_m512(x1, bc_u8_512(tk[1])));
                p1 = zmm_xor3(p1, m, gf256_mul_m512(x01, bc_u8_512(tk[2])));
            }
            tk = pin_ptr512(tk);
            {
                const __m512i m = gf256_mul_m512(x2, bc_u8_512(tk[3]));
                q0 = zmm_xor3(q0, m, gf256_mul_m512(x3, bc_u8_512(tk[4])));
                q1 = zmm_xor3(q1, m, gf256_mul_m512(x23, bc_u8_512(tk[5])));
            }
            tk = pin_ptr512(tk);
            {
                const __m512i m = gf256_mul_m512(u0, bc_u8_512(tk[6]));
                r0 = zmm_xor3(r0, m, gf256_mul_m512(u1, bc_u8_512(tk[7])));
                r1 = zmm_xor3(r1, m, gf256_mul_m512(u01, bc_u8_512(tk[8])));
            }
        };
        for (uint32_t j = jb; j < j_end; ++j) {
            __m512i x0, x1, x2, x3;
            load_planar32_256B_unpack(srcs[j] + pos, x0, x1, x2, x3);
            const __m512i x01 = _mm512_xor_si512(x0, x1);
            const __m512i x23 = _mm512_xor_si512(x2, x3);
            const __m512i u0 = _mm512_xor_si512(x0, x2);
            const __m512i u1 = _mm512_xor_si512(x1, x3);
            const __m512i u01 = _mm512_xor_si512(u0, u1);
            dk_step(p0_0, p1_0, q0_0, q1_0, r0_0, r1_0, x0, x1, x01, x2, x3, x23, u0, u1, u01, tw0[j].k);
            dk_step(p0_1, p1_1, q0_1, q1_1, r0_1, r1_1, x0, x1, x01, x2, x3, x23, u0, u1, u01, tw1[j].k);
        }
        store_planar32_256B_accum(dst0 + pos,
                                  _mm512_xor_si512(p0_0, q0_0), _mm512_xor_si512(p1_0, q1_0),
                                  _mm512_xor_si512(p0_0, r0_0), _mm512_xor_si512(p1_0, r1_0),
                                  fb, nt);
        store_planar32_256B_accum(dst1 + pos,
                                  _mm512_xor_si512(p0_1, q0_1), _mm512_xor_si512(p1_1, q1_1),
                                  _mm512_xor_si512(p0_1, r0_1), _mm512_xor_si512(p1_1, r1_1),
                                  fb, nt);
        pos += 256u;
    }
    if (pos + 128u <= full128) {
        const auto* d0p = reinterpret_cast<const __m256i*>(dst0 + pos);
        const auto* d1p = reinterpret_cast<const __m256i*>(dst1 + pos);
        __m256i a0_0 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(d0p);
        __m256i a0_1 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(d0p + 1);
        __m256i a0_2 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(d0p + 2);
        __m256i a0_3 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(d0p + 3);
        __m256i a1_0 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(d1p);
        __m256i a1_1 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(d1p + 1);
        __m256i a1_2 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(d1p + 2);
        __m256i a1_3 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(d1p + 3);
        for (uint32_t j = jb; j < j_end; ++j) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + pos);
            const __m256i x0 = _mm256_loadu_si256(sp), x1 = _mm256_loadu_si256(sp + 1);
            const __m256i x2 = _mm256_loadu_si256(sp + 2), x3 = _mm256_loadu_si256(sp + 3);
            acc_lin32_planes_256(a0_0, a0_1, a0_2, a0_3, x0, x1, x2, x3, tw0[j]);
            acc_lin32_planes_256(a1_0, a1_1, a1_2, a1_3, x0, x1, x2, x3, tw1[j]);
        }
        store128_opt(dst0 + pos, a0_0, a0_1, a0_2, a0_3, nt);
        store128_opt(dst1 + pos, a1_0, a1_1, a1_2, a1_3, nt);
    }
    }
}

void avx512_bary32_accum_2_lin(uint8_t* __restrict dst0, uint8_t* __restrict dst1,
                               const uint8_t* const* __restrict srcs,
                               const LinTw32* __restrict tw0, const LinTw32* __restrict tw1,
                               uint32_t count, size_t len,
                               bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) {
            std::memset(dst0, 0, len);
            std::memset(dst1, 0, len);
        }
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        avx512_bary32_accum_2_lin_main(dst0, dst1, srcs, tw0, tw1, count, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        avx512_bary32_accum_1_lin_tail64(dst0, srcs, tw0, count, full128, first_batch);
        avx512_bary32_accum_1_lin_tail64(dst1, srcs, tw1, count, full128, first_batch);
    }
}

// XFER-03: Scalarized Delayed 3-Product Karatsuba for NR in {2, 3, 4} (6*NR scalar ZMMs <= 24,
// peak <= 30/32 ZMMs -> 0 spills on BOTH GCC 13 & Clang 20; 1 pass over sources!).
static CHEETAH_FORCE_INLINE void dk512_phase(__m512i& out0, __m512i& out1,
                                             __m512i x0, __m512i x1, __m512i x01,
                                             const uint8_t* tk3) noexcept {
    tk3 = pin_ptr512(tk3);
    const __m512i m = gf256_mul_m512(x0, bc_u8_512(tk3[0]));
    out0 = zmm_xor3(out0, m, gf256_mul_m512(x1, bc_u8_512(tk3[1])));
    out1 = zmm_xor3(out1, m, gf256_mul_m512(x01, bc_u8_512(tk3[2])));
}

static CHEETAH_FORCE_INLINE void dk256_phase(__m256i& out0, __m256i& out1,
                                             __m256i x0, __m256i x1, __m256i x01,
                                             const uint8_t* tk3) noexcept {
    tk3 = pin_ptr512(tk3);
    const __m256i m = gf256_mul_m256(x0, bc_u8_256(tk3[0]));
    out0 = ymm_xor3(out0, m, gf256_mul_m256(x1, bc_u8_256(tk3[1])));
    out1 = ymm_xor3(out1, m, gf256_mul_m256(x01, bc_u8_256(tk3[2])));
}

static CHEETAH_FORCE_INLINE void dk512_store_row(uint8_t* dst, __m512i p0, __m512i p1,
                                                 __m512i q0, __m512i q1, __m512i r0, __m512i r1,
                                                 bool first_batch, bool nt_store) noexcept {
    store_planar32_256B_accum(dst,
                              _mm512_xor_si512(p0, q0), _mm512_xor_si512(p1, q1),
                              _mm512_xor_si512(p0, r0), _mm512_xor_si512(p1, r1),
                              first_batch, nt_store);
}

static CHEETAH_FORCE_INLINE void dk256_store_row(uint8_t* dst, __m256i p0, __m256i p1,
                                                 __m256i q0, __m256i q1, __m256i r0, __m256i r1,
                                                 bool first_batch, bool nt_store) noexcept {
    __m256i c0 = _mm256_xor_si256(p0, q0);
    __m256i c1 = _mm256_xor_si256(p1, q1);
    __m256i c2 = _mm256_xor_si256(p0, r0);
    __m256i c3 = _mm256_xor_si256(p1, r1);
    if (!first_batch) {
        const auto* dp = reinterpret_cast<const __m256i*>(dst);
        c0 = _mm256_xor_si256(c0, _mm256_loadu_si256(dp));
        c1 = _mm256_xor_si256(c1, _mm256_loadu_si256(dp + 1));
        c2 = _mm256_xor_si256(c2, _mm256_loadu_si256(dp + 2));
        c3 = _mm256_xor_si256(c3, _mm256_loadu_si256(dp + 3));
    }
    store128_opt(dst, c0, c1, c2, c3, nt_store);
}

template <uint32_t NR>
CHEETAH_NOINLINE void avx512_bary32_accum_nr_dk_lin_main(
    uint8_t* __restrict dst0, uint8_t* __restrict dst1,
    uint8_t* __restrict dst2, uint8_t* __restrict dst3,
    const uint8_t* const* __restrict srcs,
    const LinTw32* __restrict tw0, const LinTw32* __restrict tw1,
    const LinTw32* __restrict tw2, const LinTw32* __restrict tw3,
    uint32_t count, size_t full128,
    bool first_batch, bool nt_store) noexcept {
    static_assert(NR >= 2u && NR <= 4u);
    constexpr uint32_t kJBlock = 32u;
    for (uint32_t jb = 0u; jb < count; jb += kJBlock) {
        const uint32_t j_end = (jb + kJBlock < count) ? (jb + kJBlock) : count;
        const bool fb = first_batch && (jb == 0u);
        const bool nt = nt_store && (j_end == count);
    size_t pos = 0u;
    for (; pos + 256u <= full128; pos += 256u) {
        const __m512i z = _mm512_setzero_si512();
        __m512i p0_0 = z, p1_0 = z, q0_0 = z, q1_0 = z, r0_0 = z, r1_0 = z;
        __m512i p0_1 = z, p1_1 = z, q0_1 = z, q1_1 = z, r0_1 = z, r1_1 = z;
        __m512i p0_2 = z, p1_2 = z, q0_2 = z, q1_2 = z, r0_2 = z, r1_2 = z;
        __m512i p0_3 = z, p1_3 = z, q0_3 = z, q1_3 = z, r0_3 = z, r1_3 = z;
        for (uint32_t j = jb; j < j_end; ++j) {
            const uint8_t* s = pin_ptr512(srcs[j] + pos);
            __m512i a0, a1;
            load_planar32_256B_01(s, a0, a1);
            {
                const __m512i a01 = _mm512_xor_si512(a0, a1);
                dk512_phase(p0_0, p1_0, a0, a1, a01, tw0[j].k);
                dk512_phase(p0_1, p1_1, a0, a1, a01, tw1[j].k);
                if constexpr (NR >= 3u) dk512_phase(p0_2, p1_2, a0, a1, a01, tw2[j].k);
                if constexpr (NR >= 4u) dk512_phase(p0_3, p1_3, a0, a1, a01, tw3[j].k);
            }
            s = pin_ptr512(s);
            __m512i a2, a3;
            load_planar32_256B_23(s, a2, a3);
            {
                const __m512i a23 = _mm512_xor_si512(a2, a3);
                dk512_phase(q0_0, q1_0, a2, a3, a23, tw0[j].k + 3);
                dk512_phase(q0_1, q1_1, a2, a3, a23, tw1[j].k + 3);
                if constexpr (NR >= 3u) dk512_phase(q0_2, q1_2, a2, a3, a23, tw2[j].k + 3);
                if constexpr (NR >= 4u) dk512_phase(q0_3, q1_3, a2, a3, a23, tw3[j].k + 3);
            }
            a0 = _mm512_xor_si512(a0, a2);
            a1 = _mm512_xor_si512(a1, a3);
            {
                const __m512i s01 = _mm512_xor_si512(a0, a1);
                dk512_phase(r0_0, r1_0, a0, a1, s01, tw0[j].k + 6);
                dk512_phase(r0_1, r1_1, a0, a1, s01, tw1[j].k + 6);
                if constexpr (NR >= 3u) dk512_phase(r0_2, r1_2, a0, a1, s01, tw2[j].k + 6);
                if constexpr (NR >= 4u) dk512_phase(r0_3, r1_3, a0, a1, s01, tw3[j].k + 6);
            }
        }
        dk512_store_row(dst0 + pos, p0_0, p1_0, q0_0, q1_0, r0_0, r1_0, fb, nt);
        dk512_store_row(dst1 + pos, p0_1, p1_1, q0_1, q1_1, r0_1, r1_1, fb, nt);
        if constexpr (NR >= 3u) {
            dk512_store_row(dst2 + pos, p0_2, p1_2, q0_2, q1_2, r0_2, r1_2, fb, nt);
        }
        if constexpr (NR >= 4u) {
            dk512_store_row(dst3 + pos, p0_3, p1_3, q0_3, q1_3, r0_3, r1_3, fb, nt);
        }
    }
    if (pos + 128u <= full128) {
        const __m256i z = _mm256_setzero_si256();
        __m256i p0_0 = z, p1_0 = z, q0_0 = z, q1_0 = z, r0_0 = z, r1_0 = z;
        __m256i p0_1 = z, p1_1 = z, q0_1 = z, q1_1 = z, r0_1 = z, r1_1 = z;
        __m256i p0_2 = z, p1_2 = z, q0_2 = z, q1_2 = z, r0_2 = z, r1_2 = z;
        __m256i p0_3 = z, p1_3 = z, q0_3 = z, q1_3 = z, r0_3 = z, r1_3 = z;
        for (uint32_t j = jb; j < j_end; ++j) {
            const auto* sp = pin_ptr512(reinterpret_cast<const __m256i*>(srcs[j] + pos));
            __m256i a0 = _mm256_loadu_si256(sp);
            __m256i a1 = _mm256_loadu_si256(sp + 1);
            {
                const __m256i a01 = _mm256_xor_si256(a0, a1);
                dk256_phase(p0_0, p1_0, a0, a1, a01, tw0[j].k);
                dk256_phase(p0_1, p1_1, a0, a1, a01, tw1[j].k);
                if constexpr (NR >= 3u) dk256_phase(p0_2, p1_2, a0, a1, a01, tw2[j].k);
                if constexpr (NR >= 4u) dk256_phase(p0_3, p1_3, a0, a1, a01, tw3[j].k);
            }
            const __m256i a2 = _mm256_loadu_si256(sp + 2);
            const __m256i a3 = _mm256_loadu_si256(sp + 3);
            {
                const __m256i a23 = _mm256_xor_si256(a2, a3);
                dk256_phase(q0_0, q1_0, a2, a3, a23, tw0[j].k + 3);
                dk256_phase(q0_1, q1_1, a2, a3, a23, tw1[j].k + 3);
                if constexpr (NR >= 3u) dk256_phase(q0_2, q1_2, a2, a3, a23, tw2[j].k + 3);
                if constexpr (NR >= 4u) dk256_phase(q0_3, q1_3, a2, a3, a23, tw3[j].k + 3);
            }
            a0 = _mm256_xor_si256(a0, a2);
            a1 = _mm256_xor_si256(a1, a3);
            {
                const __m256i s01 = _mm256_xor_si256(a0, a1);
                dk256_phase(r0_0, r1_0, a0, a1, s01, tw0[j].k + 6);
                dk256_phase(r0_1, r1_1, a0, a1, s01, tw1[j].k + 6);
                if constexpr (NR >= 3u) dk256_phase(r0_2, r1_2, a0, a1, s01, tw2[j].k + 6);
                if constexpr (NR >= 4u) dk256_phase(r0_3, r1_3, a0, a1, s01, tw3[j].k + 6);
            }
        }
        dk256_store_row(dst0 + pos, p0_0, p1_0, q0_0, q1_0, r0_0, r1_0, fb, nt);
        dk256_store_row(dst1 + pos, p0_1, p1_1, q0_1, q1_1, r0_1, r1_1, fb, nt);
        if constexpr (NR >= 3u) {
            dk256_store_row(dst2 + pos, p0_2, p1_2, q0_2, q1_2, r0_2, r1_2, fb, nt);
        }
        if constexpr (NR >= 4u) {
            dk256_store_row(dst3 + pos, p0_3, p1_3, q0_3, q1_3, r0_3, r1_3, fb, nt);
        }
    }
    }
}

void avx512_bary32_accum_2_dk_lin(uint8_t* __restrict dst0, uint8_t* __restrict dst1,
                                  const uint8_t* const* __restrict srcs,
                                  const LinTw32* __restrict tw0, const LinTw32* __restrict tw1,
                                  uint32_t count, size_t len,
                                  bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) {
            std::memset(dst0, 0, len);
            std::memset(dst1, 0, len);
        }
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        avx512_bary32_accum_nr_dk_lin_main<2u>(
            dst0, dst1, nullptr, nullptr, srcs, tw0, tw1, nullptr, nullptr,
            count, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        avx512_bary32_accum_1_lin_tail64(dst0, srcs, tw0, count, full128, first_batch);
        avx512_bary32_accum_1_lin_tail64(dst1, srcs, tw1, count, full128, first_batch);
    }
}

void avx512_bary32_accum_3_dk_lin(uint8_t* const* __restrict dsts,
                                  const uint8_t* const* __restrict srcs,
                                  const LinTw32* __restrict tw0,
                                  const LinTw32* __restrict tw1,
                                  const LinTw32* __restrict tw2,
                                  uint32_t count, size_t len,
                                  bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) {
            for (uint32_t r = 0u; r < 3u; ++r) std::memset(dsts[r], 0, len);
        }
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        avx512_bary32_accum_nr_dk_lin_main<3u>(
            dsts[0], dsts[1], dsts[2], nullptr, srcs, tw0, tw1, tw2, nullptr,
            count, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        avx512_bary32_accum_1_lin_tail64(dsts[0], srcs, tw0, count, full128, first_batch);
        avx512_bary32_accum_1_lin_tail64(dsts[1], srcs, tw1, count, full128, first_batch);
        avx512_bary32_accum_1_lin_tail64(dsts[2], srcs, tw2, count, full128, first_batch);
    }
}

void avx512_bary32_accum_4_dk_lin(uint8_t* const* __restrict dsts,
                                  const uint8_t* const* __restrict srcs,
                                  const LinTw32* __restrict tw0,
                                  const LinTw32* __restrict tw1,
                                  const LinTw32* __restrict tw2,
                                  const LinTw32* __restrict tw3,
                                  uint32_t count, size_t len,
                                  bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) {
            for (uint32_t r = 0u; r < 4u; ++r) std::memset(dsts[r], 0, len);
        }
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        avx512_bary32_accum_nr_dk_lin_main<4u>(
            dsts[0], dsts[1], dsts[2], dsts[3], srcs, tw0, tw1, tw2, tw3,
            count, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        avx512_bary32_accum_1_lin_tail64(dsts[0], srcs, tw0, count, full128, first_batch);
        avx512_bary32_accum_1_lin_tail64(dsts[1], srcs, tw1, count, full128, first_batch);
        avx512_bary32_accum_1_lin_tail64(dsts[2], srcs, tw2, count, full128, first_batch);
        avx512_bary32_accum_1_lin_tail64(dsts[3], srcs, tw3, count, full128, first_batch);
    }
}

CHEETAH_NOINLINE void avx512_bary32_accum_1_xor_lin_main(
    uint8_t* __restrict dst_w0, uint8_t* __restrict dst_xor,
    const uint8_t* const* __restrict srcs, const LinTw32* __restrict tw0,
    uint32_t count, size_t full128, bool first_batch, bool nt_store) noexcept {
    constexpr uint32_t kJBlock = 32u;
    for (uint32_t jb = 0u; jb < count; jb += kJBlock) {
        const uint32_t j_end = (jb + kJBlock < count) ? (jb + kJBlock) : count;
        const bool fb = first_batch && (jb == 0u);
        const bool nt = nt_store && (j_end == count);
    size_t pos = 0u;
    for (; pos + 256u <= full128; pos += 256u) {
        const __m512i z = _mm512_setzero_si512();
        __m512i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;
        __m512i x0 = fb ? z : _mm512_loadu_si512(dst_xor + pos);
        __m512i x1 = fb ? z : _mm512_loadu_si512(dst_xor + pos + 64u);
        __m512i x2 = fb ? z : _mm512_loadu_si512(dst_xor + pos + 128u);
        __m512i x3 = fb ? z : _mm512_loadu_si512(dst_xor + pos + 192u);
        for (uint32_t j = jb; j < j_end; ++j) {
            const uint8_t* s = srcs[j] + pos;
            const __m512i w0 = _mm512_loadu_si512(s);
            const __m512i w1 = _mm512_loadu_si512(s + 64u);
            const __m512i w2 = _mm512_loadu_si512(s + 128u);
            const __m512i w3 = _mm512_loadu_si512(s + 192u);
            x0 = _mm512_xor_si512(x0, w0);
            x1 = _mm512_xor_si512(x1, w1);
            x2 = _mm512_xor_si512(x2, w2);
            x3 = _mm512_xor_si512(x3, w3);
            const __m512i a0 = _mm512_shuffle_i64x2(w0, w2, 0x44);
            const __m512i a1 = _mm512_shuffle_i64x2(w0, w2, 0xEE);
            const __m512i a2 = _mm512_shuffle_i64x2(w1, w3, 0x44);
            const __m512i a3 = _mm512_shuffle_i64x2(w1, w3, 0xEE);
            const uint8_t* tk = pin_ptr512(tw0[j].k);
            dk512_phase(p0, p1, a0, a1, _mm512_xor_si512(a0, a1), tk);
            dk512_phase(q0, q1, a2, a3, _mm512_xor_si512(a2, a3), tk + 3);
            const __m512i u0 = _mm512_xor_si512(a0, a2);
            const __m512i u1 = _mm512_xor_si512(a1, a3);
            dk512_phase(r0, r1, u0, u1, _mm512_xor_si512(u0, u1), tk + 6);
        }
        dk512_store_row(dst_w0 + pos, p0, p1, q0, q1, r0, r1, fb, nt);
        const bool nt_x = nt && ((reinterpret_cast<uintptr_t>(dst_xor + pos) & uintptr_t(63u)) == 0u);
        store64_opt(dst_xor + pos, x0, nt_x);
        store64_opt(dst_xor + pos + 64u, x1, nt_x);
        store64_opt(dst_xor + pos + 128u, x2, nt_x);
        store64_opt(dst_xor + pos + 192u, x3, nt_x);
    }
    if (pos + 128u <= full128) {
        const auto* dwp = reinterpret_cast<const __m256i*>(dst_w0 + pos);
        const auto* dxp = reinterpret_cast<const __m256i*>(dst_xor + pos);
        __m256i aw0 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dwp);
        __m256i aw1 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dwp + 1);
        __m256i aw2 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dwp + 2);
        __m256i aw3 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dwp + 3);
        __m256i ax0 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dxp);
        __m256i ax1 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dxp + 1);
        __m256i ax2 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dxp + 2);
        __m256i ax3 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dxp + 3);
        for (uint32_t j = jb; j < j_end; ++j) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + pos);
            const __m256i x0 = _mm256_loadu_si256(sp), x1 = _mm256_loadu_si256(sp + 1);
            const __m256i x2 = _mm256_loadu_si256(sp + 2), x3 = _mm256_loadu_si256(sp + 3);
            ax0 = _mm256_xor_si256(ax0, x0); ax1 = _mm256_xor_si256(ax1, x1);
            ax2 = _mm256_xor_si256(ax2, x2); ax3 = _mm256_xor_si256(ax3, x3);
            acc_lin32_planes_256(aw0, aw1, aw2, aw3, x0, x1, x2, x3, tw0[j]);
        }
        store128_opt(dst_w0 + pos, aw0, aw1, aw2, aw3, nt);
        store128_opt(dst_xor + pos, ax0, ax1, ax2, ax3, nt);
    }
    }
}

void avx512_bary32_accum_1_xor_lin(uint8_t* __restrict dst_w0, uint8_t* __restrict dst_xor,
                                   const uint8_t* const* __restrict srcs,
                                   const LinTw32* __restrict tw0,
                                   uint32_t count, size_t len,
                                   bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) {
            std::memset(dst_w0, 0, len);
            std::memset(dst_xor, 0, len);
        }
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        avx512_bary32_accum_1_xor_lin_main(dst_w0, dst_xor, srcs, tw0, count, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        avx512_bary32_accum_1_lin_tail64(dst_w0, srcs, tw0, count, full128, first_batch);
        __m512i x = first_batch ? _mm512_setzero_si512() : _mm512_loadu_si512(dst_xor + full128);
        uint32_t j = 0u;
        for (; j + 1u < count; j += 2u) {
            x = zmm_xor3(x, _mm512_loadu_si512(srcs[j] + full128),
                         _mm512_loadu_si512(srcs[j + 1u] + full128));
        }
        if (j < count) x = _mm512_xor_si512(x, _mm512_loadu_si512(srcs[j] + full128));
        _mm512_storeu_si512(dst_xor + full128, x);
    }
}

// ============================================================================
// ALGO-08: GF(2^16)-Subfield-Factored GF(2^32) Residual Accumulators (NR=1..4)
//   - Full 128B packets [32B b0|32B b1|32B b2|32B b3]: 2x 64B GF(2^16) pairs
//     unpacked via 256B 2x broadcast-reuse loop (<= 25/32 ZMMs, 0 spills, 6 muls/4B!).
//   - Terminal 64B tail [16B b0|16B b1|16B b2|16B b3]: MANDATORY P0 split via
//     256-bit permute2x128 ([16B b0|16B b2] & [16B b1|16B b3]), NEVER [32B lo|32B hi]!
// ============================================================================

static CHEETAH_FORCE_INLINE void gf16sub512_pair_step(
    __m512i& al, __m512i& ah, __m512i& bl, __m512i& bh,
    __m512i alo, __m512i ahi, __m512i asum,
    __m512i blo, __m512i bhi, __m512i bsum,
    const TowerTwiddle* twp) noexcept {
    twp = pin_ptr512(twp);
    const __m512i c0 = bc_u8_512(twp->k0);
    const __m512i ma0 = gf256_mul_m512(alo, c0);
    const __m512i mb0 = gf256_mul_m512(blo, c0);
    const __m512i c1 = bc_u8_512(twp->k1);
    al = zmm_xor3(al, ma0, gf256_mul_m512(ahi, c1));
    bl = zmm_xor3(bl, mb0, gf256_mul_m512(bhi, c1));
    const __m512i c2 = bc_u8_512(twp->k2);
    ah = zmm_xor3(ah, ma0, gf256_mul_m512(asum, c2));
    bh = zmm_xor3(bh, mb0, gf256_mul_m512(bsum, c2));
}

static CHEETAH_FORCE_INLINE void gf16sub512_one_step(
    __m512i& al, __m512i& ah,
    __m512i alo, __m512i ahi, __m512i asum,
    const TowerTwiddle* twp) noexcept {
    twp = pin_ptr512(twp);
    const __m512i m0 = gf256_mul_m512(alo, bc_u8_512(twp->k0));
    al = zmm_xor3(al, m0, gf256_mul_m512(ahi, bc_u8_512(twp->k1)));
    ah = zmm_xor3(ah, m0, gf256_mul_m512(asum, bc_u8_512(twp->k2)));
}

static CHEETAH_FORCE_INLINE void gf16sub256_tail_step(
    __m256i& al, __m256i& ah,
    __m256i lo, __m256i hi, __m256i sum,
    const TowerTwiddle* twp) noexcept {
    twp = pin_ptr512(twp);
    const __m256i m0 = gf256_mul_m256(lo, bc_u8_256(twp->k0));
    al = ymm_xor3(al, m0, gf256_mul_m256(hi, bc_u8_256(twp->k1)));
    ah = ymm_xor3(ah, m0, gf256_mul_m256(sum, bc_u8_256(twp->k2)));
}

template <uint32_t NR, bool Row0Xor>
CHEETAH_NOINLINE void avx512vl_gf16sub_jouter_block(
    uint8_t* __restrict dst0, uint8_t* __restrict dst1,
    uint8_t* __restrict dst2, uint8_t* __restrict dst3,
    const uint8_t* const* __restrict srcs,
    const TowerTwiddle* __restrict tw0, const TowerTwiddle* __restrict tw1,
    const TowerTwiddle* __restrict tw2, const TowerTwiddle* __restrict tw3,
    uint32_t jb, uint32_t j_end, size_t base, size_t tile_end) noexcept {
    const __m256i z = _mm256_setzero_si256();
    for (uint32_t j = jb; j < j_end; ++j) {
        const uint8_t* s = srcs[j];
        __m256i k0_0 = z, k1_0 = z, k2_0 = z;
        __m256i k0_1 = z, k1_1 = z, k2_1 = z;
        __m256i k0_2 = z, k1_2 = z, k2_2 = z;
        __m256i k0_3 = z, k1_3 = z, k2_3 = z;
        if constexpr (!Row0Xor) {
            k0_0 = bc_u8_256(tw0[j].k0); k1_0 = bc_u8_256(tw0[j].k1); k2_0 = bc_u8_256(tw0[j].k2);
        }
        if constexpr (NR >= 2u) {
            k0_1 = bc_u8_256(tw1[j].k0); k1_1 = bc_u8_256(tw1[j].k1); k2_1 = bc_u8_256(tw1[j].k2);
        }
        if constexpr (NR >= 3u) {
            k0_2 = bc_u8_256(tw2[j].k0); k1_2 = bc_u8_256(tw2[j].k1); k2_2 = bc_u8_256(tw2[j].k2);
        }
        if constexpr (NR >= 4u) {
            k0_3 = bc_u8_256(tw3[j].k0); k1_3 = bc_u8_256(tw3[j].k1); k2_3 = bc_u8_256(tw3[j].k2);
        }
        auto do_64 = [&](size_t pos) noexcept {
            const auto* sp = reinterpret_cast<const __m256i*>(s + pos);
            const __m256i lo = _mm256_loadu_si256(sp);
            const __m256i hi = _mm256_loadu_si256(sp + 1);
            const __m256i sum = _mm256_xor_si256(lo, hi);
            if constexpr (Row0Xor) {
                auto* d0 = reinterpret_cast<__m256i*>(dst0 + pos);
                _mm256_storeu_si256(d0, _mm256_xor_si256(_mm256_loadu_si256(d0), lo));
                _mm256_storeu_si256(d0 + 1, _mm256_xor_si256(_mm256_loadu_si256(d0 + 1), hi));
            } else {
                auto* d0 = reinterpret_cast<__m256i*>(dst0 + pos);
                const __m256i m0 = gf256_mul_m256(lo, k0_0);
                _mm256_storeu_si256(d0, ymm_xor3(_mm256_loadu_si256(d0), m0, gf256_mul_m256(hi, k1_0)));
                _mm256_storeu_si256(d0 + 1, ymm_xor3(_mm256_loadu_si256(d0 + 1), m0, gf256_mul_m256(sum, k2_0)));
            }
            if constexpr (NR >= 2u) {
                auto* d1 = reinterpret_cast<__m256i*>(dst1 + pos);
                const __m256i m0 = gf256_mul_m256(lo, k0_1);
                _mm256_storeu_si256(d1, ymm_xor3(_mm256_loadu_si256(d1), m0, gf256_mul_m256(hi, k1_1)));
                _mm256_storeu_si256(d1 + 1, ymm_xor3(_mm256_loadu_si256(d1 + 1), m0, gf256_mul_m256(sum, k2_1)));
            }
            if constexpr (NR >= 3u) {
                auto* d2 = reinterpret_cast<__m256i*>(dst2 + pos);
                const __m256i m0 = gf256_mul_m256(lo, k0_2);
                _mm256_storeu_si256(d2, ymm_xor3(_mm256_loadu_si256(d2), m0, gf256_mul_m256(hi, k1_2)));
                _mm256_storeu_si256(d2 + 1, ymm_xor3(_mm256_loadu_si256(d2 + 1), m0, gf256_mul_m256(sum, k2_2)));
            }
            if constexpr (NR >= 4u) {
                auto* d3 = reinterpret_cast<__m256i*>(dst3 + pos);
                const __m256i m0 = gf256_mul_m256(lo, k0_3);
                _mm256_storeu_si256(d3, ymm_xor3(_mm256_loadu_si256(d3), m0, gf256_mul_m256(hi, k1_3)));
                _mm256_storeu_si256(d3 + 1, ymm_xor3(_mm256_loadu_si256(d3 + 1), m0, gf256_mul_m256(sum, k2_3)));
            }
        };
        for (size_t pos = base; pos + 64u <= tile_end; pos += 64u) {
            do_64(pos);
        }
    }
}

template <typename T>
static CHEETAH_FORCE_INLINE const T* pin_ptr512_dep(const T* p, __m256i dep) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(p) : "x"(dep));
#else
    (void)dep;
#endif
    return p;
}

static CHEETAH_FORCE_INLINE void fence_ymm2_512(__m256i& a, __m256i& b) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+x"(a), "+x"(b));
#else
    (void)a; (void)b;
#endif
}

// 4-way unrolled EVEX-YMM pos64 streaming for full128 > 8192 && !nt_store:
//   - Exactly 4 shard streams (4/8 L1d ways, <=256 KiB L2 footprint, zero set-conflict eviction!)
//   - Zero dst L1d R/W inside the 4-shard bundle, zero shuffles, zero branch inside pos!
//   - fence_ymm2_512 prevents compiler XOR-tree reassociation -> 0 %rsp spills on GCC & Clang!
template <uint32_t NR, bool Row0Xor>
CHEETAH_NOINLINE void avx512vl_gf16sub_u4_pos64(
    uint8_t* __restrict dst0, uint8_t* __restrict dst1,
    uint8_t* __restrict dst2, uint8_t* __restrict dst3,
    const uint8_t* const* __restrict srcs,
    const TowerTwiddle* __restrict tw0, const TowerTwiddle* __restrict tw1,
    const TowerTwiddle* __restrict tw2, const TowerTwiddle* __restrict tw3,
    uint32_t count_4, size_t full128, bool first_batch) noexcept {
    const __m256i z = _mm256_setzero_si256();
    for (uint32_t jb = 0u; jb < count_4; jb += 4u) {
        const bool fb = first_batch && (jb == 0u);
        const uint8_t* s0 = srcs[jb];
        const uint8_t* s1 = srcs[jb + 1u];
        const uint8_t* s2 = srcs[jb + 2u];
        const uint8_t* s3 = srcs[jb + 3u];
        const TowerTwiddle* bt0 = (!Row0Xor) ? (tw0 + jb) : nullptr;
        const TowerTwiddle* bt1 = (NR >= 2u) ? (tw1 + jb) : nullptr;
        const TowerTwiddle* bt2 = (NR >= 3u) ? (tw2 + jb) : nullptr;
        const TowerTwiddle* bt3 = (NR >= 4u) ? (tw3 + jb) : nullptr;
        for (size_t pos = 0u; pos + 64u <= full128; pos += 64u) {
            __m256i l0 = fb ? z : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst0 + pos));
            __m256i h0 = fb ? z : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst0 + pos + 32u));
            __m256i l1 = (NR >= 2u && !fb) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst1 + pos)) : z;
            __m256i h1 = (NR >= 2u && !fb) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst1 + pos + 32u)) : z;
            __m256i l2 = (NR >= 3u && !fb) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst2 + pos)) : z;
            __m256i h2 = (NR >= 3u && !fb) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst2 + pos + 32u)) : z;
            __m256i l3 = (NR >= 4u && !fb) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst3 + pos)) : z;
            __m256i h3 = (NR >= 4u && !fb) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst3 + pos + 32u)) : z;
            auto step = [&](const uint8_t* s, uint32_t o) noexcept {
                const auto* sp = reinterpret_cast<const __m256i*>(s + pos);
                const __m256i lo = _mm256_loadu_si256(sp);
                const __m256i hi = _mm256_loadu_si256(sp + 1);
                const __m256i sum = _mm256_xor_si256(lo, hi);
                auto row_mac = [&](__m256i& rl, __m256i& rh, const TowerTwiddle* tp) noexcept {
                    tp = pin_ptr512_dep(tp, lo);
                    const __m256i m = gf256_mul_m256(lo, bc_u8_256(tp->k0));
                    rl = ymm_xor3(rl, m, gf256_mul_m256(hi, bc_u8_256(tp->k1)));
                    rh = ymm_xor3(rh, m, gf256_mul_m256(sum, bc_u8_256(tp->k2)));
                    fence_ymm2_512(rl, rh);
                };
                if constexpr (Row0Xor) {
                    l0 = _mm256_xor_si256(l0, lo);
                    h0 = _mm256_xor_si256(h0, hi);
                    fence_ymm2_512(l0, h0);
                } else {
                    row_mac(l0, h0, bt0 + o);
                }
                if constexpr (NR >= 2u) row_mac(l1, h1, bt1 + o);
                if constexpr (NR >= 3u) row_mac(l2, h2, bt2 + o);
                if constexpr (NR >= 4u) row_mac(l3, h3, bt3 + o);
            };
            step(s0, 0u);
            step(s1, 1u);
            step(s2, 2u);
            step(s3, 3u);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst0 + pos), l0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst0 + pos + 32u), h0);
            if constexpr (NR >= 2u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst1 + pos), l1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst1 + pos + 32u), h1);
            }
            if constexpr (NR >= 3u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst2 + pos), l2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst2 + pos + 32u), h2);
            }
            if constexpr (NR >= 4u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst3 + pos), l3);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst3 + pos + 32u), h3);
            }
        }
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void avx512_bary32_accum_nr_gf16sub_main(
    uint8_t* __restrict dst0, uint8_t* __restrict dst1,
    uint8_t* __restrict dst2, uint8_t* __restrict dst3,
    const uint8_t* const* __restrict srcs,
    const TowerTwiddle* __restrict tw0, const TowerTwiddle* __restrict tw1,
    const TowerTwiddle* __restrict tw2, const TowerTwiddle* __restrict tw3,
    uint32_t count, size_t full128,
    bool first_batch, bool nt_store) noexcept {
    static_assert(NR >= 1u && NR <= 4u);
    if (full128 > 8192u && !nt_store) {
        bool row0_xor = false;
        if constexpr (NR >= 2u) {
            row0_xor = true;
            for (uint32_t j = 0u; j < count; ++j) {
                if (tw0[j].k0 != 1u || tw0[j].k1 != 0u || tw0[j].k2 != 1u) {
                    row0_xor = false;
                    break;
                }
            }
        }
        const uint32_t count_4 = count & ~uint32_t(3u);
        if (count_4 > 0u) {
            if (row0_xor) {
                avx512vl_gf16sub_u4_pos64<NR, true>(
                    dst0, dst1, dst2, dst3, srcs, tw0, tw1, tw2, tw3, count_4, full128, first_batch);
            } else {
                avx512vl_gf16sub_u4_pos64<NR, false>(
                    dst0, dst1, dst2, dst3, srcs, tw0, tw1, tw2, tw3, count_4, full128, first_batch);
            }
        }
        if (count_4 < count) {
            const bool fb = first_batch && (count_4 == 0u);
            if (fb) {
                std::memset(dst0, 0, full128);
                if constexpr (NR >= 2u) std::memset(dst1, 0, full128);
                if constexpr (NR >= 3u) std::memset(dst2, 0, full128);
                if constexpr (NR >= 4u) std::memset(dst3, 0, full128);
            }
            if (row0_xor) {
                avx512vl_gf16sub_jouter_block<NR, true>(
                    dst0, dst1, dst2, dst3, srcs, tw0, tw1, tw2, tw3, count_4, count, 0u, full128);
            } else {
                avx512vl_gf16sub_jouter_block<NR, false>(
                    dst0, dst1, dst2, dst3, srcs, tw0, tw1, tw2, tw3, count_4, count, 0u, full128);
            }
        }
        return;
    }
    // 2-level JB=4 x L1-tiled EVEX-YMM j-outer streaming for full128 in [1024..8192] && !nt_store:
    if (full128 >= 1024u && !nt_store) {
        constexpr uint32_t kJBlock = 4u;
        constexpr size_t kL1Tile = (NR == 1u) ? size_t{16384u} : ((NR == 2u) ? size_t{8192u} : size_t{4096u});
        for (uint32_t jb = 0u; jb < count; jb += kJBlock) {
            const uint32_t j_end = (jb + kJBlock < count) ? (jb + kJBlock) : count;
            const bool fb = first_batch && (jb == 0u);
            bool row0_xor = false;
            if constexpr (NR >= 2u) {
                row0_xor = true;
                for (uint32_t j = jb; j < j_end; ++j) {
                    if (tw0[j].k0 != 1u || tw0[j].k1 != 0u || tw0[j].k2 != 1u) {
                        row0_xor = false;
                        break;
                    }
                }
            }
            for (size_t base = 0u; base < full128; base += kL1Tile) {
                const size_t tile_end = (base + kL1Tile < full128) ? (base + kL1Tile) : full128;
                if (fb) {
                    std::memset(dst0 + base, 0, tile_end - base);
                    if constexpr (NR >= 2u) std::memset(dst1 + base, 0, tile_end - base);
                    if constexpr (NR >= 3u) std::memset(dst2 + base, 0, tile_end - base);
                    if constexpr (NR >= 4u) std::memset(dst3 + base, 0, tile_end - base);
                }
                if (row0_xor) {
                    avx512vl_gf16sub_jouter_block<NR, true>(
                        dst0, dst1, dst2, dst3, srcs, tw0, tw1, tw2, tw3, jb, j_end, base, tile_end);
                } else {
                    avx512vl_gf16sub_jouter_block<NR, false>(
                        dst0, dst1, dst2, dst3, srcs, tw0, tw1, tw2, tw3, jb, j_end, base, tile_end);
                }
            }
        }
        return;
    }
    constexpr uint32_t kJBlock = 32u;
    for (uint32_t jb = 0u; jb < count; jb += kJBlock) {
        const uint32_t j_end = (jb + kJBlock < count) ? (jb + kJBlock) : count;
        const bool fb = first_batch && (jb == 0u);
        const bool nt = nt_store && (j_end == count);
    size_t pos = 0u;
    for (; pos + 256u <= full128; pos += 256u) {
        const __m512i z = _mm512_setzero_si512();
        __m512i al0 = z, ah0 = z, bl0 = z, bh0 = z;
        __m512i al1 = z, ah1 = z, bl1 = z, bh1 = z;
        __m512i al2 = z, ah2 = z, bl2 = z, bh2 = z;
        __m512i al3 = z, ah3 = z, bl3 = z, bh3 = z;
        for (uint32_t j = jb; j < j_end; ++j) {
            const uint8_t* s = srcs[j] + pos;
            __m512i alo, ahi, blo, bhi;
            load_gf16pair_128B_unpack(s, alo, ahi);
            load_gf16pair_128B_unpack(s + 128u, blo, bhi);
            const __m512i asum = _mm512_xor_si512(alo, ahi);
            const __m512i bsum = _mm512_xor_si512(blo, bhi);
            gf16sub512_pair_step(al0, ah0, bl0, bh0, alo, ahi, asum, blo, bhi, bsum, &tw0[j]);
            if constexpr (NR >= 2u) gf16sub512_pair_step(al1, ah1, bl1, bh1, alo, ahi, asum, blo, bhi, bsum, &tw1[j]);
            if constexpr (NR >= 3u) gf16sub512_pair_step(al2, ah2, bl2, bh2, alo, ahi, asum, blo, bhi, bsum, &tw2[j]);
            if constexpr (NR >= 4u) gf16sub512_pair_step(al3, ah3, bl3, bh3, alo, ahi, asum, blo, bhi, bsum, &tw3[j]);
        }
        store_gf16pair_128B_accum(dst0 + pos, al0, ah0, fb, nt);
        store_gf16pair_128B_accum(dst0 + pos + 128u, bl0, bh0, fb, nt);
        if constexpr (NR >= 2u) {
            store_gf16pair_128B_accum(dst1 + pos, al1, ah1, fb, nt);
            store_gf16pair_128B_accum(dst1 + pos + 128u, bl1, bh1, fb, nt);
        }
        if constexpr (NR >= 3u) {
            store_gf16pair_128B_accum(dst2 + pos, al2, ah2, fb, nt);
            store_gf16pair_128B_accum(dst2 + pos + 128u, bl2, bh2, fb, nt);
        }
        if constexpr (NR >= 4u) {
            store_gf16pair_128B_accum(dst3 + pos, al3, ah3, fb, nt);
            store_gf16pair_128B_accum(dst3 + pos + 128u, bl3, bh3, fb, nt);
        }
    }
    if (pos + 128u <= full128) {
        const __m512i z = _mm512_setzero_si512();
        __m512i al0 = z, ah0 = z, al1 = z, ah1 = z, al2 = z, ah2 = z, al3 = z, ah3 = z;
        for (uint32_t j = jb; j < j_end; ++j) {
            __m512i alo, ahi;
            load_gf16pair_128B_unpack(srcs[j] + pos, alo, ahi);
            const __m512i asum = _mm512_xor_si512(alo, ahi);
            gf16sub512_one_step(al0, ah0, alo, ahi, asum, &tw0[j]);
            if constexpr (NR >= 2u) gf16sub512_one_step(al1, ah1, alo, ahi, asum, &tw1[j]);
            if constexpr (NR >= 3u) gf16sub512_one_step(al2, ah2, alo, ahi, asum, &tw2[j]);
            if constexpr (NR >= 4u) gf16sub512_one_step(al3, ah3, alo, ahi, asum, &tw3[j]);
        }
        store_gf16pair_128B_accum(dst0 + pos, al0, ah0, fb, nt);
        if constexpr (NR >= 2u) store_gf16pair_128B_accum(dst1 + pos, al1, ah1, fb, nt);
        if constexpr (NR >= 3u) store_gf16pair_128B_accum(dst2 + pos, al2, ah2, fb, nt);
        if constexpr (NR >= 4u) store_gf16pair_128B_accum(dst3 + pos, al3, ah3, fb, nt);
    }
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void avx512_bary32_accum_nr_gf16sub_tail64(
    uint8_t* __restrict dst0, uint8_t* __restrict dst1,
    uint8_t* __restrict dst2, uint8_t* __restrict dst3,
    const uint8_t* const* __restrict srcs,
    const TowerTwiddle* __restrict tw0, const TowerTwiddle* __restrict tw1,
    const TowerTwiddle* __restrict tw2, const TowerTwiddle* __restrict tw3,
    uint32_t count, size_t tail_off, bool first_batch) noexcept {
    static_assert(NR >= 1u && NR <= 4u);
    const __m256i z = _mm256_setzero_si256();
    __m256i al0 = z, ah0 = z, al1 = z, ah1 = z, al2 = z, ah2 = z, al3 = z, ah3 = z;
    auto load_tail = [&](const uint8_t* dst, __m256i& al, __m256i& ah) noexcept {
        const auto* dp = reinterpret_cast<const __m256i*>(dst + tail_off);
        const __m256i p0 = _mm256_loadu_si256(dp);      // [16B b0 | 16B b1]
        const __m256i p1 = _mm256_loadu_si256(dp + 1);  // [16B b2 | 16B b3]
        al = _mm256_permute2x128_si256(p0, p1, 0x20);   // [16B b0 | 16B b2]
        ah = _mm256_permute2x128_si256(p0, p1, 0x31);   // [16B b1 | 16B b3]
    };
    auto store_tail = [&](uint8_t* dst, __m256i al, __m256i ah) noexcept {
        auto* dp = reinterpret_cast<__m256i*>(dst + tail_off);
        _mm256_storeu_si256(dp, _mm256_permute2x128_si256(al, ah, 0x20));      // [16B c0 | 16B c1]
        _mm256_storeu_si256(dp + 1, _mm256_permute2x128_si256(al, ah, 0x31));  // [16B c2 | 16B c3]
    };
    if (!first_batch) {
        load_tail(dst0, al0, ah0);
        if constexpr (NR >= 2u) load_tail(dst1, al1, ah1);
        if constexpr (NR >= 3u) load_tail(dst2, al2, ah2);
        if constexpr (NR >= 4u) load_tail(dst3, al3, ah3);
    }
    for (uint32_t j = 0u; j < count; ++j) {
        const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + tail_off);
        const __m256i p0 = _mm256_loadu_si256(sp);      // [16B b0 | 16B b1]
        const __m256i p1 = _mm256_loadu_si256(sp + 1);  // [16B b2 | 16B b3]
        const __m256i lo = _mm256_permute2x128_si256(p0, p1, 0x20);  // [16B b0 | 16B b2]
        const __m256i hi = _mm256_permute2x128_si256(p0, p1, 0x31);  // [16B b1 | 16B b3]
        const __m256i sum = _mm256_xor_si256(lo, hi);
        gf16sub256_tail_step(al0, ah0, lo, hi, sum, &tw0[j]);
        if constexpr (NR >= 2u) gf16sub256_tail_step(al1, ah1, lo, hi, sum, &tw1[j]);
        if constexpr (NR >= 3u) gf16sub256_tail_step(al2, ah2, lo, hi, sum, &tw2[j]);
        if constexpr (NR >= 4u) gf16sub256_tail_step(al3, ah3, lo, hi, sum, &tw3[j]);
    }
    store_tail(dst0, al0, ah0);
    if constexpr (NR >= 2u) store_tail(dst1, al1, ah1);
    if constexpr (NR >= 3u) store_tail(dst2, al2, ah2);
    if constexpr (NR >= 4u) store_tail(dst3, al3, ah3);
}

void avx512_bary32_accum_1_gf16sub(uint8_t* __restrict dst0,
                                   const uint8_t* const* __restrict srcs,
                                   const TowerTwiddle* __restrict tw0,
                                   uint32_t count, size_t len,
                                   bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) std::memset(dst0, 0, len);
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        avx512_bary32_accum_nr_gf16sub_main<1u>(
            dst0, nullptr, nullptr, nullptr, srcs, tw0, nullptr, nullptr, nullptr,
            count, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        avx512_bary32_accum_nr_gf16sub_tail64<1u>(
            dst0, nullptr, nullptr, nullptr, srcs, tw0, nullptr, nullptr, nullptr,
            count, full128, first_batch);
    }
}

void avx512_bary32_accum_2_gf16sub(uint8_t* __restrict dst0,
                                   uint8_t* __restrict dst1,
                                   const uint8_t* const* __restrict srcs,
                                   const TowerTwiddle* __restrict tw0,
                                   const TowerTwiddle* __restrict tw1,
                                   uint32_t count, size_t len,
                                   bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) {
            std::memset(dst0, 0, len);
            std::memset(dst1, 0, len);
        }
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        avx512_bary32_accum_nr_gf16sub_main<2u>(
            dst0, dst1, nullptr, nullptr, srcs, tw0, tw1, nullptr, nullptr,
            count, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        avx512_bary32_accum_nr_gf16sub_tail64<2u>(
            dst0, dst1, nullptr, nullptr, srcs, tw0, tw1, nullptr, nullptr,
            count, full128, first_batch);
    }
}

void avx512_bary32_accum_3_gf16sub(uint8_t* const* __restrict dsts,
                                   const uint8_t* const* __restrict srcs,
                                   const TowerTwiddle* __restrict tw0,
                                   const TowerTwiddle* __restrict tw1,
                                   const TowerTwiddle* __restrict tw2,
                                   uint32_t count, size_t len,
                                   bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) {
            for (uint32_t r = 0u; r < 3u; ++r) std::memset(dsts[r], 0, len);
        }
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        avx512_bary32_accum_nr_gf16sub_main<3u>(
            dsts[0], dsts[1], dsts[2], nullptr, srcs, tw0, tw1, tw2, nullptr,
            count, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        avx512_bary32_accum_nr_gf16sub_tail64<3u>(
            dsts[0], dsts[1], dsts[2], nullptr, srcs, tw0, tw1, tw2, nullptr,
            count, full128, first_batch);
    }
}

void avx512_bary32_accum_4_gf16sub(uint8_t* const* __restrict dsts,
                                   const uint8_t* const* __restrict srcs,
                                   const TowerTwiddle* __restrict tw0,
                                   const TowerTwiddle* __restrict tw1,
                                   const TowerTwiddle* __restrict tw2,
                                   const TowerTwiddle* __restrict tw3,
                                   uint32_t count, size_t len,
                                   bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) {
            for (uint32_t r = 0u; r < 4u; ++r) std::memset(dsts[r], 0, len);
        }
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        avx512_bary32_accum_nr_gf16sub_main<4u>(
            dsts[0], dsts[1], dsts[2], dsts[3], srcs, tw0, tw1, tw2, tw3,
            count, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        avx512_bary32_accum_nr_gf16sub_tail64<4u>(
            dsts[0], dsts[1], dsts[2], dsts[3], srcs, tw0, tw1, tw2, tw3,
            count, full128, first_batch);
    }
}

// ============================================================================
// Fused L1d GF(2^32) LinTw32 Leaf, Zero-Copy St0 Ingress/Egress, Batched Rows
// ============================================================================

template <bool Forward>
CHEETAH_NOINLINE void tower32_leaf_lin_loop(uint8_t* slab, uint32_t size, size_t stride,
                                            uint32_t st_lo, uint32_t st_hi,
                                            const LinTw32* base_tw,
                                            const LinTw32 (*tw_diff_lin)[26]) noexcept {
    if constexpr (Forward) {
        for (int s = static_cast<int>(st_hi); s >= static_cast<int>(st_lo); --s) {
            const uint32_t st = static_cast<uint32_t>(s);
            const uint32_t half = uint32_t{1} << st;
            const uint32_t step = half << 1u;
            const uint32_t num_g = size >> (st + 1u);
            LinTw32 tw = base_tw[st];
            const LinTw32* diff_st = tw_diff_lin[st];
            for (uint32_t g = 0u; g < num_g; ++g) {
                if (g > 0u) xor_lin_tw32(tw, diff_st[ctz32(g)]);
                const Tw32Vec512 v = bc_lin_tw32_512(tw);
                uint8_t* gx = slab + static_cast<size_t>(g * step) * stride;
                uint8_t* gy = gx + static_cast<size_t>(half) * stride;
                for (uint32_t i = 0u; i < half; ++i) {
                    tower32_r2_fwd_row<Twiddle32Kind::General32>(
                        gx + static_cast<size_t>(i) * stride,
                        gy + static_cast<size_t>(i) * stride, v, stride);
                }
            }
        }
    } else {
        for (uint32_t st = st_lo; st <= st_hi; ++st) {
            const uint32_t half = uint32_t{1} << st;
            const uint32_t step = half << 1u;
            const uint32_t num_g = size >> (st + 1u);
            LinTw32 tw = base_tw[st];
            const LinTw32* diff_st = tw_diff_lin[st];
            for (uint32_t g = 0u; g < num_g; ++g) {
                if (g > 0u) xor_lin_tw32(tw, diff_st[ctz32(g)]);
                const Tw32Vec512 v = bc_lin_tw32_512(tw);
                uint8_t* gx = slab + static_cast<size_t>(g * step) * stride;
                uint8_t* gy = gx + static_cast<size_t>(half) * stride;
                for (uint32_t i = 0u; i < half; ++i) {
                    tower32_r2_inv_row<Twiddle32Kind::General32>(
                        gx + static_cast<size_t>(i) * stride,
                        gy + static_cast<size_t>(i) * stride, v, stride);
                }
            }
        }
    }
}

void avx512_tower32_leaf_lin(uint8_t* slab, uint32_t size, size_t stride,
                             uint32_t st_lo, uint32_t st_hi,
                             const LinTw32* base_tw, const LinTw32 (*tw_diff_lin)[26],
                             bool forward) noexcept {
    if (forward) tower32_leaf_lin_loop<true>(slab, size, stride, st_lo, st_hi, base_tw, tw_diff_lin);
    else tower32_leaf_lin_loop<false>(slab, size, stride, st_lo, st_hi, base_tw, tw_diff_lin);
}

CHEETAH_NOINLINE void avx512_tower32_st0_inv_from_ptrs(uint8_t* slab, uint32_t size, size_t stride,
                                                       const uint8_t* const* src_shards, size_t src_off,
                                                       const LinTw32& base_tw0,
                                                       const LinTw32* tw_diff_lin0) noexcept {
    LinTw32 tw = base_tw0;
    const uint32_t num_g = size >> 1u;
    for (uint32_t g = 0u; g < num_g; ++g) {
        if (g > 0u) xor_lin_tw32(tw, tw_diff_lin0[ctz32(g)]);
        const uint8_t* sx = src_shards[2u * g] + src_off;
        const uint8_t* sy = src_shards[2u * g + 1u] + src_off;
        uint8_t* dx = slab + static_cast<size_t>(2u * g) * stride;
        uint8_t* dy = dx + stride;
        // Subfield-collapsed GF(2^8)/GF(2^16) zero-copy Stage 0 fastpath:
        // In LinTw32, w < 65536 iff (k[3] | k[4] | k[5]) == 0 (since beta != 0).
        if ((tw.k[3] | tw.k[4] | tw.k[5]) == 0u) {
            if ((tw.k[0] | tw.k[1] | tw.k[2]) == 0u) {
                for (size_t pos = 0u; pos + 64u <= stride; pos += 64u) {
                    const __m512i x0 = _mm512_loadu_si512(sx + pos);
                    _mm512_storeu_si512(dx + pos, x0);
                    _mm512_storeu_si512(dy + pos, _mm512_xor_si512(x0, _mm512_loadu_si512(sy + pos)));
                }
                continue;
            }
            if (tw.k[1] == 0u && tw.k[0] == tw.k[2]) {
                const __m512i vw = bc_u8_512(tw.k[0]);
                for (size_t pos = 0u; pos + 64u <= stride; pos += 64u) {
                    const __m512i x0 = _mm512_loadu_si512(sx + pos);
                    const __m512i ny0 = _mm512_xor_si512(x0, _mm512_loadu_si512(sy + pos));
                    _mm512_storeu_si512(dy + pos, ny0);
                    _mm512_storeu_si512(dx + pos, _mm512_xor_si512(x0, gf256_mul_m512(ny0, vw)));
                }
                continue;
            }
            const __m512i vk0 = bc_u8_512(tw.k[0]);
            const __m512i vk1 = bc_u8_512(tw.k[1]);
            const __m512i vk2 = bc_u8_512(tw.k[2]);
            size_t pos = 0u;
            for (; pos + 256u <= stride; pos += 256u) {
                const __m512i x0 = _mm512_loadu_si512(sx + pos);
                const __m512i x1 = _mm512_loadu_si512(sx + pos + 64u);
                const __m512i x2 = _mm512_loadu_si512(sx + pos + 128u);
                const __m512i x3 = _mm512_loadu_si512(sx + pos + 192u);
                const __m512i ny0 = _mm512_xor_si512(x0, _mm512_loadu_si512(sy + pos));
                const __m512i ny1 = _mm512_xor_si512(x1, _mm512_loadu_si512(sy + pos + 64u));
                const __m512i ny2 = _mm512_xor_si512(x2, _mm512_loadu_si512(sy + pos + 128u));
                const __m512i ny3 = _mm512_xor_si512(x3, _mm512_loadu_si512(sy + pos + 192u));
                _mm512_storeu_si512(dy + pos, ny0);
                _mm512_storeu_si512(dy + pos + 64u, ny1);
                _mm512_storeu_si512(dy + pos + 128u, ny2);
                _mm512_storeu_si512(dy + pos + 192u, ny3);
                const __m512i lo0 = _mm512_shuffle_i64x2(ny0, ny1, 0x44);
                const __m512i hi0 = _mm512_shuffle_i64x2(ny0, ny1, 0xEE);
                const __m512i lo1 = _mm512_shuffle_i64x2(ny2, ny3, 0x44);
                const __m512i hi1 = _mm512_shuffle_i64x2(ny2, ny3, 0xEE);
                const __m512i m0a = gf256_mul_m512(lo0, vk0);
                const __m512i m0b = gf256_mul_m512(lo1, vk0);
                const __m512i cla = _mm512_xor_si512(m0a, gf256_mul_m512(hi0, vk1));
                const __m512i clb = _mm512_xor_si512(m0b, gf256_mul_m512(hi1, vk1));
                const __m512i cha = _mm512_xor_si512(m0a, gf256_mul_m512(_mm512_xor_si512(lo0, hi0), vk2));
                const __m512i chb = _mm512_xor_si512(m0b, gf256_mul_m512(_mm512_xor_si512(lo1, hi1), vk2));
                _mm512_storeu_si512(dx + pos, _mm512_xor_si512(x0, _mm512_shuffle_i64x2(cla, cha, 0x44)));
                _mm512_storeu_si512(dx + pos + 64u, _mm512_xor_si512(x1, _mm512_shuffle_i64x2(cla, cha, 0xEE)));
                _mm512_storeu_si512(dx + pos + 128u, _mm512_xor_si512(x2, _mm512_shuffle_i64x2(clb, chb, 0x44)));
                _mm512_storeu_si512(dx + pos + 192u, _mm512_xor_si512(x3, _mm512_shuffle_i64x2(clb, chb, 0xEE)));
            }
            if (pos + 128u <= stride) {
                const __m512i x0 = _mm512_loadu_si512(sx + pos);
                const __m512i x1 = _mm512_loadu_si512(sx + pos + 64u);
                const __m512i ny0 = _mm512_xor_si512(x0, _mm512_loadu_si512(sy + pos));
                const __m512i ny1 = _mm512_xor_si512(x1, _mm512_loadu_si512(sy + pos + 64u));
                _mm512_storeu_si512(dy + pos, ny0);
                _mm512_storeu_si512(dy + pos + 64u, ny1);
                const __m512i lo0 = _mm512_shuffle_i64x2(ny0, ny1, 0x44);
                const __m512i hi0 = _mm512_shuffle_i64x2(ny0, ny1, 0xEE);
                const __m512i m0a = gf256_mul_m512(lo0, vk0);
                const __m512i cla = _mm512_xor_si512(m0a, gf256_mul_m512(hi0, vk1));
                const __m512i cha = _mm512_xor_si512(m0a, gf256_mul_m512(_mm512_xor_si512(lo0, hi0), vk2));
                _mm512_storeu_si512(dx + pos, _mm512_xor_si512(x0, _mm512_shuffle_i64x2(cla, cha, 0x44)));
                _mm512_storeu_si512(dx + pos + 64u, _mm512_xor_si512(x1, _mm512_shuffle_i64x2(cla, cha, 0xEE)));
            }
            continue;
        }
        const Tw32Vec512 v = bc_lin_tw32_512(tw);
        size_t pos = 0u;
        for (; pos + 256u <= stride; pos += 256u) {
            const __m512i x0 = _mm512_loadu_si512(sx + pos);
            const __m512i x1 = _mm512_loadu_si512(sx + pos + 64u);
            const __m512i x2 = _mm512_loadu_si512(sx + pos + 128u);
            const __m512i x3 = _mm512_loadu_si512(sx + pos + 192u);
            const __m512i ny0 = _mm512_xor_si512(x0, _mm512_loadu_si512(sy + pos));
            const __m512i ny1 = _mm512_xor_si512(x1, _mm512_loadu_si512(sy + pos + 64u));
            const __m512i ny2 = _mm512_xor_si512(x2, _mm512_loadu_si512(sy + pos + 128u));
            const __m512i ny3 = _mm512_xor_si512(x3, _mm512_loadu_si512(sy + pos + 192u));
            _mm512_storeu_si512(dy + pos, ny0);
            _mm512_storeu_si512(dy + pos + 64u, ny1);
            _mm512_storeu_si512(dy + pos + 128u, ny2);
            _mm512_storeu_si512(dy + pos + 192u, ny3);
            __m512i w0, w1, w2, w3;
            mul32_wire256<Twiddle32Kind::General32>(ny0, ny1, ny2, ny3, v, w0, w1, w2, w3);
            _mm512_storeu_si512(dx + pos, _mm512_xor_si512(x0, w0));
            _mm512_storeu_si512(dx + pos + 64u, _mm512_xor_si512(x1, w1));
            _mm512_storeu_si512(dx + pos + 128u, _mm512_xor_si512(x2, w2));
            _mm512_storeu_si512(dx + pos + 192u, _mm512_xor_si512(x3, w3));
        }
        if (pos + 128u <= stride) {
            const auto* sxp = reinterpret_cast<const __m256i*>(sx + pos);
            const auto* syp = reinterpret_cast<const __m256i*>(sy + pos);
            auto* dxp = reinterpret_cast<__m256i*>(dx + pos);
            auto* dyp = reinterpret_cast<__m256i*>(dy + pos);
            const __m256i x0 = _mm256_loadu_si256(sxp), x1 = _mm256_loadu_si256(sxp + 1);
            const __m256i x2 = _mm256_loadu_si256(sxp + 2), x3 = _mm256_loadu_si256(sxp + 3);
            const __m256i ny0 = _mm256_xor_si256(x0, _mm256_loadu_si256(syp));
            const __m256i ny1 = _mm256_xor_si256(x1, _mm256_loadu_si256(syp + 1));
            const __m256i ny2 = _mm256_xor_si256(x2, _mm256_loadu_si256(syp + 2));
            const __m256i ny3 = _mm256_xor_si256(x3, _mm256_loadu_si256(syp + 3));
            _mm256_storeu_si256(dyp, ny0); _mm256_storeu_si256(dyp + 1, ny1);
            _mm256_storeu_si256(dyp + 2, ny2); _mm256_storeu_si256(dyp + 3, ny3);
            __m256i c0, c1, c2, c3;
            mul32_kind_256<Twiddle32Kind::General32>(ny0, ny1, ny2, ny3, v, c0, c1, c2, c3);
            _mm256_storeu_si256(dxp, _mm256_xor_si256(x0, c0));
            _mm256_storeu_si256(dxp + 1, _mm256_xor_si256(x1, c1));
            _mm256_storeu_si256(dxp + 2, _mm256_xor_si256(x2, c2));
            _mm256_storeu_si256(dxp + 3, _mm256_xor_si256(x3, c3));
        }
    }
}

CHEETAH_NOINLINE void avx512_tower32_st0_fwd_to_ptrs(const uint8_t* slab, uint32_t size, size_t stride,
                                                     uint8_t* const* dst_shards, size_t dst_off,
                                                     uint32_t out_lim, const LinTw32& base_tw0,
                                                     const LinTw32* tw_diff_lin0, bool nt_store) noexcept {
    LinTw32 tw = base_tw0;
    const uint32_t num_g = size >> 1u;
    for (uint32_t g = 0u; g < num_g; ++g) {
        if (g > 0u) xor_lin_tw32(tw, tw_diff_lin0[ctz32(g)]);
        const uint32_t r0 = 2u * g;
        if (r0 >= out_lim) break;
        const bool write_r1 = (r0 + 1u < out_lim);
        const Tw32Vec512 v = bc_lin_tw32_512(tw);
        const uint8_t* sx = slab + static_cast<size_t>(r0) * stride;
        const uint8_t* sy = sx + stride;
        uint8_t* dx = dst_shards[r0] + dst_off;
        uint8_t* dy = write_r1 ? (dst_shards[r0 + 1u] + dst_off) : nullptr;
        const bool nt_x = nt_store && ((reinterpret_cast<uintptr_t>(dx) & uintptr_t(63u)) == 0u);
        const bool nt_y = write_r1 && nt_store && ((reinterpret_cast<uintptr_t>(dy) & uintptr_t(63u)) == 0u);
        size_t pos = 0u;
        for (; pos + 256u <= stride; pos += 256u) {
            const __m512i y0 = _mm512_loadu_si512(sy + pos);
            const __m512i y1 = _mm512_loadu_si512(sy + pos + 64u);
            const __m512i y2 = _mm512_loadu_si512(sy + pos + 128u);
            const __m512i y3 = _mm512_loadu_si512(sy + pos + 192u);
            __m512i w0, w1, w2, w3;
            mul32_wire256<Twiddle32Kind::General32>(y0, y1, y2, y3, v, w0, w1, w2, w3);
            const __m512i nx0 = _mm512_xor_si512(_mm512_loadu_si512(sx + pos), w0);
            const __m512i nx1 = _mm512_xor_si512(_mm512_loadu_si512(sx + pos + 64u), w1);
            const __m512i nx2 = _mm512_xor_si512(_mm512_loadu_si512(sx + pos + 128u), w2);
            const __m512i nx3 = _mm512_xor_si512(_mm512_loadu_si512(sx + pos + 192u), w3);
            store64_opt(dx + pos, nx0, nt_x);
            store64_opt(dx + pos + 64u, nx1, nt_x);
            store64_opt(dx + pos + 128u, nx2, nt_x);
            store64_opt(dx + pos + 192u, nx3, nt_x);
            if (write_r1) {
                store64_opt(dy + pos, _mm512_xor_si512(nx0, y0), nt_y);
                store64_opt(dy + pos + 64u, _mm512_xor_si512(nx1, y1), nt_y);
                store64_opt(dy + pos + 128u, _mm512_xor_si512(nx2, y2), nt_y);
                store64_opt(dy + pos + 192u, _mm512_xor_si512(nx3, y3), nt_y);
            }
        }
        if (pos + 128u <= stride) {
            const auto* sxp = reinterpret_cast<const __m256i*>(sx + pos);
            const auto* syp = reinterpret_cast<const __m256i*>(sy + pos);
            const __m256i y0 = _mm256_loadu_si256(syp), y1 = _mm256_loadu_si256(syp + 1);
            const __m256i y2 = _mm256_loadu_si256(syp + 2), y3 = _mm256_loadu_si256(syp + 3);
            __m256i c0, c1, c2, c3;
            mul32_kind_256<Twiddle32Kind::General32>(y0, y1, y2, y3, v, c0, c1, c2, c3);
            const __m256i nx0 = _mm256_xor_si256(_mm256_loadu_si256(sxp), c0);
            const __m256i nx1 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 1), c1);
            const __m256i nx2 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 2), c2);
            const __m256i nx3 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 3), c3);
            store128_opt(dx + pos, nx0, nx1, nx2, nx3, nt_store);
            if (write_r1) {
                store128_opt(dy + pos, _mm256_xor_si256(nx0, y0), _mm256_xor_si256(nx1, y1),
                             _mm256_xor_si256(nx2, y2), _mm256_xor_si256(nx3, y3), nt_store);
            }
        }
    }
}

template <bool Forward>
CHEETAH_NOINLINE void tower32_r2_rows_lin_loop(uint8_t* x_base, uint8_t* y_base,
                                               uint32_t nrows, size_t stride,
                                               const LinTw32& tw) noexcept {
    const Tw32Vec512 v = bc_lin_tw32_512(tw);
    for (uint32_t i = 0u; i < nrows; ++i) {
        uint8_t* rx = x_base + static_cast<size_t>(i) * stride;
        uint8_t* ry = y_base + static_cast<size_t>(i) * stride;
        if constexpr (Forward) tower32_r2_fwd_row<Twiddle32Kind::General32>(rx, ry, v, stride);
        else tower32_r2_inv_row<Twiddle32Kind::General32>(rx, ry, v, stride);
    }
}

void avx512_tower32_r2_rows_lin(uint8_t* x_base, uint8_t* y_base,
                                uint32_t nrows, size_t stride,
                                const LinTw32& tw, bool forward) noexcept {
    if (forward) tower32_r2_rows_lin_loop<true>(x_base, y_base, nrows, stride, tw);
    else tower32_r2_rows_lin_loop<false>(x_base, y_base, nrows, stride, tw);
}

// ============================================================================
// NW-5 (EXP-3 / S2): Tower-Native sqrt(alpha)=0x2E 5-Const-Mul 7-Pt Toom-2.5
// Multi-Output GF(2^32) Barycentric MAC (AVX-512F/BW/VL + GFNI, 0 spills!)
// ============================================================================
// Plane-separated NR=4..8 accumulation:
//   - Forward eval (per source, 5 vgf2p8affineqb / 256B over 3 constants {0x6C,0xD7,0x2E})
//   - Independent 7-plane GF(2^8) MAC (NR<=8 outputs x 2 ZMM halves = 26/32 ZMMs, 0 spills)
//   - Combined 4x7 inverse + tower-reduction M_rec reconstruction once per strip

static CHEETAH_FORCE_INLINE bool toom7_decode_eval_tw32(
    const Tower32Twiddle& tw, uint8_t out7[7]) noexcept {
    uint8_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    if (!toom7_decode_default_tw32(tw, w0, w1, w2, w3)) return false;
    toom7_eval_u32_bytes(w0, w1, w2, w3, out7);
    return true;
}

static CHEETAH_FORCE_INLINE bool toom7_decode_eval_lin32(
    const LinTw32& tw, uint8_t out7[7]) noexcept {
    uint8_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    if (!toom7_decode_default_lin_tw32(tw, w0, w1, w2, w3)) return false;
    toom7_eval_u32_bytes(w0, w1, w2, w3, out7);
    return true;
}

static constexpr uint32_t kToom7GfniJB = 4u;
static constexpr uint32_t kToom7GfniChunk = 64u;  // 10 * 24 (exact multiple of kToom7GfniJB)

static CHEETAH_NOINLINE void toom7_gfni_eval_strip512(
    __m512i (*__restrict ev)[kToom7GfniJB][2],
    const uint8_t* const* __restrict srcs,
    uint32_t jb, size_t off_pos) noexcept {
    const __m512i v_invA  = bc_u8_512(0x6Cu);
    const __m512i v_zeta  = bc_u8_512(0xD7u);
    const __m512i v_gamma = bc_u8_512(0x2Eu);
    for (uint32_t j = 0u; j < jb; ++j) {
        const uint8_t* sp = srcs[j] + off_pos;
        for (uint32_t h = 0u; h < 2u; ++h) {
            __m512i a0, a1, a2, a3;
            load_planar32_256B_unpack(sp + static_cast<size_t>(h) * 256u, a0, a1, a2, a3);
            const __m512i m1  = gf256_mul_m512(a1, v_invA);
            const __m512i m3  = gf256_mul_m512(a3, v_invA);
            const __m512i bz  = _mm512_xor_si512(a2, m3);
            const __m512i mz  = gf256_mul_m512(bz, v_zeta);
            const __m512i s23 = _mm512_xor_si512(a2, a3);
            const __m512i mg1 = gf256_mul_m512(_mm512_xor_si512(m1, s23), v_gamma);
            const __m512i mg2 = gf256_mul_m512(m3, v_gamma);
            const __m512i e3  = zmm_xor3(a0, m1, mz);
            const __m512i e5  = _mm512_xor_si512(zmm_xor3(a0, a1, a3), mg1);
            ev[0][j][h] = a0;
            ev[1][j][h] = _mm512_xor_si512(a0, a2);
            ev[2][j][h] = a3;
            ev[3][j][h] = e3;
            ev[4][j][h] = _mm512_xor_si512(e3, bz);
            ev[5][j][h] = e5;
            ev[6][j][h] = zmm_xor3(e5, s23, mg2);
        }
    }
}

template <uint32_t NR>
static CHEETAH_NOINLINE void toom7_gfni_accum_plane512(
    __m512i (*__restrict dst_p)[2],
    const __m512i (*__restrict ev_p)[2],
    const uint8_t (*__restrict wp)[8],
    uint32_t jb, bool zero_init) noexcept {
    // Explicit scalar ZMM registers (NO local array) -> GCC/Clang keep all 2*NR accumulators
    // strictly in ZMM0..15 with 0 %rsp spills!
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
    auto mac2 = [](__m512i& x0, __m512i& x1, __m512i s00, __m512i s01, __m512i s10, __m512i s11,
                   uint8_t u0, uint8_t u1) noexcept {
        const __m512i c0 = bc_u8_512(u0), c1 = bc_u8_512(u1);
        x0 = zmm_xor3(x0, gf256_mul_m512(s00, c0), gf256_mul_m512(s10, c1));
        x1 = zmm_xor3(x1, gf256_mul_m512(s01, c0), gf256_mul_m512(s11, c1));
    };
    auto mac1 = [](__m512i& x0, __m512i& x1, __m512i s0, __m512i s1, uint8_t u0) noexcept {
        const __m512i c0 = bc_u8_512(u0);
        x0 = _mm512_xor_si512(x0, gf256_mul_m512(s0, c0));
        x1 = _mm512_xor_si512(x1, gf256_mul_m512(s1, c0));
    };
    uint32_t j = 0u;
    for (; j + 2u <= jb; j += 2u) {
        const __m512i s00 = ev_p[j][0], s01 = ev_p[j][1];
        const __m512i s10 = ev_p[j + 1u][0], s11 = ev_p[j + 1u][1];
        const uint8_t* w0 = pin_ptr512(wp[j]);
        const uint8_t* w1 = pin_ptr512(wp[j + 1u]);
        mac2(a0_0, a0_1, s00, s01, s10, s11, w0[0], w1[0]);
        if constexpr (NR >= 2u) mac2(a1_0, a1_1, s00, s01, s10, s11, w0[1], w1[1]);
        if constexpr (NR >= 3u) mac2(a2_0, a2_1, s00, s01, s10, s11, w0[2], w1[2]);
        if constexpr (NR >= 4u) mac2(a3_0, a3_1, s00, s01, s10, s11, w0[3], w1[3]);
        if constexpr (NR >= 5u) mac2(a4_0, a4_1, s00, s01, s10, s11, w0[4], w1[4]);
        if constexpr (NR >= 6u) mac2(a5_0, a5_1, s00, s01, s10, s11, w0[5], w1[5]);
        if constexpr (NR >= 7u) mac2(a6_0, a6_1, s00, s01, s10, s11, w0[6], w1[6]);
        if constexpr (NR >= 8u) mac2(a7_0, a7_1, s00, s01, s10, s11, w0[7], w1[7]);
    }
    if (j < jb) {
        const __m512i s0 = ev_p[j][0], s1 = ev_p[j][1];
        const uint8_t* w0 = pin_ptr512(wp[j]);
        mac1(a0_0, a0_1, s0, s1, w0[0]);
        if constexpr (NR >= 2u) mac1(a1_0, a1_1, s0, s1, w0[1]);
        if constexpr (NR >= 3u) mac1(a2_0, a2_1, s0, s1, w0[2]);
        if constexpr (NR >= 4u) mac1(a3_0, a3_1, s0, s1, w0[3]);
        if constexpr (NR >= 5u) mac1(a4_0, a4_1, s0, s1, w0[4]);
        if constexpr (NR >= 6u) mac1(a5_0, a5_1, s0, s1, w0[5]);
        if constexpr (NR >= 7u) mac1(a6_0, a6_1, s0, s1, w0[6]);
        if constexpr (NR >= 8u) mac1(a7_0, a7_1, s0, s1, w0[7]);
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
static CHEETAH_NOINLINE void toom7_gfni_reconstruct_strip512(
    uint8_t* const* __restrict dsts,
    const __m512i (*__restrict dst_acc)[8][2],
    size_t off_pos, bool first_batch, bool nt_store) noexcept {
    for (uint32_t r = 0u; r < NR; ++r) {
        uint8_t* dp = dsts[r] + off_pos;
        for (uint32_t h = 0u; h < 2u; ++h) {
            const __m512i p0 = dst_acc[0][r][h], p1 = dst_acc[1][r][h], p2 = dst_acc[2][r][h];
            const __m512i p3 = dst_acc[3][r][h], p4 = dst_acc[4][r][h], p5 = dst_acc[5][r][h];
            const __m512i p6 = dst_acc[6][r][h];
            const __m512i p01 = _mm512_xor_si512(p0, p1);
            const __m512i p34 = _mm512_xor_si512(p3, p4);
            const __m512i p56 = _mm512_xor_si512(p5, p6);
            __m512i c0 = zmm_xor3(gf256_mul_m512(p0, bc_u8_512(0xBDu)),
                                  gf256_mul_m512(p2, bc_u8_512(0x89u)),
                                  gf256_mul_m512(p3, bc_u8_512(0x03u)));
            c0 = zmm_xor3(c0, gf256_mul_m512(p4, bc_u8_512(0x67u)), gf256_mul_m512(p5, bc_u8_512(0xBEu)));
            c0 = _mm512_xor_si512(c0, gf256_mul_m512(p6, bc_u8_512(0x66u)));
            __m512i c1 = zmm_xor3(gf256_mul_m512(p0, bc_u8_512(0x2Eu)),
                                  gf256_mul_m512(p2, bc_u8_512(0x69u)),
                                  gf256_mul_m512(p3, bc_u8_512(0x4Du)));
            c1 = zmm_xor3(c1, gf256_mul_m512(p4, bc_u8_512(0xF4u)),
                              gf256_mul_m512(p5, bc_u8_512(0x19u)));
            c1 = _mm512_xor_si512(c1, gf256_mul_m512(p6, bc_u8_512(0x8Eu)));
            const __m512i c2 = zmm_xor3(gf256_mul_m512(p01, bc_u8_512(0xBDu)),
                                        gf256_mul_m512(p34, bc_u8_512(0x64u)),
                                        gf256_mul_m512(p56, bc_u8_512(0xD8u)));
            const __m512i c3 = zmm_xor3(gf256_mul_m512(p01, bc_u8_512(0x2Eu)),
                                        gf256_mul_m512(p34, bc_u8_512(0xB9u)),
                                        gf256_mul_m512(p56, bc_u8_512(0x97u)));
            store_planar32_256B_accum(dp + static_cast<size_t>(h) * 256u, c0, c1, c2, c3,
                                      first_batch, nt_store);
        }
    }
}

static CHEETAH_NOINLINE void toom7_gfni_eval_strip256(
    __m512i (*__restrict ev)[kToom7GfniJB],
    const uint8_t* const* __restrict srcs,
    uint32_t jb, size_t off_pos) noexcept {
    const __m512i v_invA  = bc_u8_512(0x6Cu);
    const __m512i v_zeta  = bc_u8_512(0xD7u);
    const __m512i v_gamma = bc_u8_512(0x2Eu);
    for (uint32_t j = 0u; j < jb; ++j) {
        __m512i a0, a1, a2, a3;
        load_planar32_256B_unpack(srcs[j] + off_pos, a0, a1, a2, a3);
        const __m512i m1  = gf256_mul_m512(a1, v_invA);
        const __m512i m3  = gf256_mul_m512(a3, v_invA);
        const __m512i bz  = _mm512_xor_si512(a2, m3);
        const __m512i mz  = gf256_mul_m512(bz, v_zeta);
        const __m512i s23 = _mm512_xor_si512(a2, a3);
        const __m512i mg1 = gf256_mul_m512(_mm512_xor_si512(m1, s23), v_gamma);
        const __m512i mg2 = gf256_mul_m512(m3, v_gamma);
        const __m512i e3  = zmm_xor3(a0, m1, mz);
        const __m512i e5  = _mm512_xor_si512(zmm_xor3(a0, a1, a3), mg1);
        ev[0][j] = a0;
        ev[1][j] = _mm512_xor_si512(a0, a2);
        ev[2][j] = a3;
        ev[3][j] = e3;
        ev[4][j] = _mm512_xor_si512(e3, bz);
        ev[5][j] = e5;
        ev[6][j] = zmm_xor3(e5, s23, mg2);
    }
}

template <uint32_t NR>
static CHEETAH_NOINLINE void toom7_gfni_accum_plane256(
    __m512i* __restrict dst_p,
    const __m512i* __restrict ev_p,
    const uint8_t (*__restrict wp)[8],
    uint32_t jb, bool zero_init) noexcept {
    const __m512i z = _mm512_setzero_si512();
    __m512i a0 = zero_init ? z : dst_p[0], a1 = z, a2 = z, a3 = z;
    __m512i a4 = z, a5 = z, a6 = z, a7 = z;
    if constexpr (NR >= 2u) { if (!zero_init) a1 = dst_p[1]; }
    if constexpr (NR >= 3u) { if (!zero_init) a2 = dst_p[2]; }
    if constexpr (NR >= 4u) { if (!zero_init) a3 = dst_p[3]; }
    if constexpr (NR >= 5u) { if (!zero_init) a4 = dst_p[4]; }
    if constexpr (NR >= 6u) { if (!zero_init) a5 = dst_p[5]; }
    if constexpr (NR >= 7u) { if (!zero_init) a6 = dst_p[6]; }
    if constexpr (NR >= 8u) { if (!zero_init) a7 = dst_p[7]; }
    auto m2 = [](__m512i& x, __m512i s0, __m512i s1, uint8_t u0, uint8_t u1) noexcept {
        x = zmm_xor3(x, gf256_mul_m512(s0, bc_u8_512(u0)),
                        gf256_mul_m512(s1, bc_u8_512(u1)));
    };
    auto m1 = [](__m512i& x, __m512i s0, uint8_t u0) noexcept {
        x = _mm512_xor_si512(x, gf256_mul_m512(s0, bc_u8_512(u0)));
    };
    uint32_t j = 0u;
    for (; j + 2u <= jb; j += 2u) {
        const __m512i s0 = ev_p[j], s1 = ev_p[j + 1u];
        const uint8_t* w0 = pin_ptr512(wp[j]);
        const uint8_t* w1 = pin_ptr512(wp[j + 1u]);
        m2(a0, s0, s1, w0[0], w1[0]);
        if constexpr (NR >= 2u) m2(a1, s0, s1, w0[1], w1[1]);
        if constexpr (NR >= 3u) m2(a2, s0, s1, w0[2], w1[2]);
        if constexpr (NR >= 4u) m2(a3, s0, s1, w0[3], w1[3]);
        if constexpr (NR >= 5u) m2(a4, s0, s1, w0[4], w1[4]);
        if constexpr (NR >= 6u) m2(a5, s0, s1, w0[5], w1[5]);
        if constexpr (NR >= 7u) m2(a6, s0, s1, w0[6], w1[6]);
        if constexpr (NR >= 8u) m2(a7, s0, s1, w0[7], w1[7]);
    }
    if (j < jb) {
        const __m512i s0 = ev_p[j];
        const uint8_t* w0 = pin_ptr512(wp[j]);
        m1(a0, s0, w0[0]);
        if constexpr (NR >= 2u) m1(a1, s0, w0[1]);
        if constexpr (NR >= 3u) m1(a2, s0, w0[2]);
        if constexpr (NR >= 4u) m1(a3, s0, w0[3]);
        if constexpr (NR >= 5u) m1(a4, s0, w0[4]);
        if constexpr (NR >= 6u) m1(a5, s0, w0[5]);
        if constexpr (NR >= 7u) m1(a6, s0, w0[6]);
        if constexpr (NR >= 8u) m1(a7, s0, w0[7]);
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

template <uint32_t NR>
static CHEETAH_NOINLINE void toom7_gfni_reconstruct_strip256(
    uint8_t* const* __restrict dsts,
    const __m512i (*__restrict dst_acc)[8],
    size_t off_pos, bool first_batch, bool nt_store) noexcept {
    for (uint32_t r = 0u; r < NR; ++r) {
        const __m512i p0 = dst_acc[0][r], p1 = dst_acc[1][r], p2 = dst_acc[2][r];
        const __m512i p3 = dst_acc[3][r], p4 = dst_acc[4][r], p5 = dst_acc[5][r];
        const __m512i p6 = dst_acc[6][r];
        const __m512i p01 = _mm512_xor_si512(p0, p1);
        const __m512i p34 = _mm512_xor_si512(p3, p4);
        const __m512i p56 = _mm512_xor_si512(p5, p6);
        __m512i c0 = zmm_xor3(gf256_mul_m512(p0, bc_u8_512(0xBDu)),
                              gf256_mul_m512(p2, bc_u8_512(0x89u)),
                              gf256_mul_m512(p3, bc_u8_512(0x03u)));
        c0 = zmm_xor3(c0, gf256_mul_m512(p4, bc_u8_512(0x67u)), gf256_mul_m512(p5, bc_u8_512(0xBEu)));
        c0 = _mm512_xor_si512(c0, gf256_mul_m512(p6, bc_u8_512(0x66u)));
        __m512i c1 = zmm_xor3(gf256_mul_m512(p0, bc_u8_512(0x2Eu)),
                              gf256_mul_m512(p2, bc_u8_512(0x69u)),
                              gf256_mul_m512(p3, bc_u8_512(0x4Du)));
        c1 = zmm_xor3(c1, gf256_mul_m512(p4, bc_u8_512(0xF4u)),
                          gf256_mul_m512(p5, bc_u8_512(0x19u)));
        c1 = _mm512_xor_si512(c1, gf256_mul_m512(p6, bc_u8_512(0x8Eu)));
        const __m512i c2 = zmm_xor3(gf256_mul_m512(p01, bc_u8_512(0xBDu)),
                                    gf256_mul_m512(p34, bc_u8_512(0x64u)),
                                    gf256_mul_m512(p56, bc_u8_512(0xD8u)));
        const __m512i c3 = zmm_xor3(gf256_mul_m512(p01, bc_u8_512(0x2Eu)),
                                    gf256_mul_m512(p34, bc_u8_512(0xB9u)),
                                    gf256_mul_m512(p56, bc_u8_512(0x97u)));
        store_planar32_256B_accum(dsts[r] + off_pos, c0, c1, c2, c3, first_batch, nt_store);
    }
}

static CHEETAH_NOINLINE void toom7_gfni_eval_strip128(
    __m256i (*__restrict ev)[kToom7GfniJB],
    const uint8_t* const* __restrict srcs,
    uint32_t jb, size_t off_pos) noexcept {
    const __m256i v_invA  = bc_u8_256(0x6Cu);
    const __m256i v_zeta  = bc_u8_256(0xD7u);
    const __m256i v_gamma = bc_u8_256(0x2Eu);
    for (uint32_t j = 0u; j < jb; ++j) {
        const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + off_pos);
        const __m256i a0 = _mm256_loadu_si256(sp);
        const __m256i a1 = _mm256_loadu_si256(sp + 1);
        const __m256i a2 = _mm256_loadu_si256(sp + 2);
        const __m256i a3 = _mm256_loadu_si256(sp + 3);
        const __m256i m1  = gf256_mul_m256(a1, v_invA);
        const __m256i m3  = gf256_mul_m256(a3, v_invA);
        const __m256i bz  = _mm256_xor_si256(a2, m3);
        const __m256i mz  = gf256_mul_m256(bz, v_zeta);
        const __m256i s23 = _mm256_xor_si256(a2, a3);
        const __m256i mg1 = gf256_mul_m256(_mm256_xor_si256(m1, s23), v_gamma);
        const __m256i mg2 = gf256_mul_m256(m3, v_gamma);
        const __m256i e3  = ymm_xor3(a0, m1, mz);
        const __m256i e5  = _mm256_xor_si256(ymm_xor3(a0, a1, a3), mg1);
        ev[0][j] = a0;
        ev[1][j] = _mm256_xor_si256(a0, a2);
        ev[2][j] = a3;
        ev[3][j] = e3;
        ev[4][j] = _mm256_xor_si256(e3, bz);
        ev[5][j] = e5;
        ev[6][j] = ymm_xor3(e5, s23, mg2);
    }
}

template <uint32_t NR>
static CHEETAH_NOINLINE void toom7_gfni_accum_plane128(
    __m256i* __restrict dst_p,
    const __m256i* __restrict ev_p,
    const uint8_t (*__restrict wp)[8],
    uint32_t jb, bool zero_init) noexcept {
    const __m256i z = _mm256_setzero_si256();
    __m256i a0 = zero_init ? z : dst_p[0], a1 = z, a2 = z, a3 = z;
    __m256i a4 = z, a5 = z, a6 = z, a7 = z;
    if constexpr (NR >= 2u) { if (!zero_init) a1 = dst_p[1]; }
    if constexpr (NR >= 3u) { if (!zero_init) a2 = dst_p[2]; }
    if constexpr (NR >= 4u) { if (!zero_init) a3 = dst_p[3]; }
    if constexpr (NR >= 5u) { if (!zero_init) a4 = dst_p[4]; }
    if constexpr (NR >= 6u) { if (!zero_init) a5 = dst_p[5]; }
    if constexpr (NR >= 7u) { if (!zero_init) a6 = dst_p[6]; }
    if constexpr (NR >= 8u) { if (!zero_init) a7 = dst_p[7]; }
    for (uint32_t j = 0u; j < jb; ++j) {
        const __m256i s = ev_p[j];
        const uint8_t* w = wp[j];
        a0 = _mm256_xor_si256(a0, gf256_mul_m256(s, bc_u8_256(w[0])));
        if constexpr (NR >= 2u) a1 = _mm256_xor_si256(a1, gf256_mul_m256(s, bc_u8_256(w[1])));
        if constexpr (NR >= 3u) a2 = _mm256_xor_si256(a2, gf256_mul_m256(s, bc_u8_256(w[2])));
        if constexpr (NR >= 4u) a3 = _mm256_xor_si256(a3, gf256_mul_m256(s, bc_u8_256(w[3])));
        if constexpr (NR >= 5u) a4 = _mm256_xor_si256(a4, gf256_mul_m256(s, bc_u8_256(w[4])));
        if constexpr (NR >= 6u) a5 = _mm256_xor_si256(a5, gf256_mul_m256(s, bc_u8_256(w[5])));
        if constexpr (NR >= 7u) a6 = _mm256_xor_si256(a6, gf256_mul_m256(s, bc_u8_256(w[6])));
        if constexpr (NR >= 8u) a7 = _mm256_xor_si256(a7, gf256_mul_m256(s, bc_u8_256(w[7])));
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

static CHEETAH_NOINLINE void toom7_gfni_reconstruct_row128(
    uint8_t* __restrict dp,
    const __m256i (*__restrict acc)[8], uint32_t r,
    bool first_batch, bool nt_store) noexcept {
    const __m256i p0 = acc[0][r], p1 = acc[1][r], p2 = acc[2][r];
    const __m256i p3 = acc[3][r], p4 = acc[4][r], p5 = acc[5][r], p6 = acc[6][r];
    const __m256i p01 = _mm256_xor_si256(p0, p1);
    const __m256i p34 = _mm256_xor_si256(p3, p4);
    const __m256i p56 = _mm256_xor_si256(p5, p6);
    __m256i c0 = ymm_xor3(gf256_mul_m256(p0, bc_u8_256(0xBDu)),
                          gf256_mul_m256(p2, bc_u8_256(0x89u)),
                          gf256_mul_m256(p3, bc_u8_256(0x03u)));
    c0 = ymm_xor3(c0, gf256_mul_m256(p4, bc_u8_256(0x67u)), gf256_mul_m256(p5, bc_u8_256(0xBEu)));
    c0 = _mm256_xor_si256(c0, gf256_mul_m256(p6, bc_u8_256(0x66u)));
    __m256i c1 = ymm_xor3(gf256_mul_m256(p0, bc_u8_256(0x2Eu)),
                          gf256_mul_m256(p2, bc_u8_256(0x69u)),
                          gf256_mul_m256(p3, bc_u8_256(0x4Du)));
    c1 = ymm_xor3(c1, gf256_mul_m256(p4, bc_u8_256(0xF4u)),
                      gf256_mul_m256(p5, bc_u8_256(0x19u)));
    c1 = _mm256_xor_si256(c1, gf256_mul_m256(p6, bc_u8_256(0x8Eu)));
    __m256i c2 = ymm_xor3(gf256_mul_m256(p01, bc_u8_256(0xBDu)),
                          gf256_mul_m256(p34, bc_u8_256(0x64u)),
                          gf256_mul_m256(p56, bc_u8_256(0xD8u)));
    __m256i c3 = ymm_xor3(gf256_mul_m256(p01, bc_u8_256(0x2Eu)),
                          gf256_mul_m256(p34, bc_u8_256(0xB9u)),
                          gf256_mul_m256(p56, bc_u8_256(0x97u)));
    if (!first_batch) {
        const auto* d256 = reinterpret_cast<const __m256i*>(dp);
        c0 = _mm256_xor_si256(c0, _mm256_loadu_si256(d256));
        c1 = _mm256_xor_si256(c1, _mm256_loadu_si256(d256 + 1));
        c2 = _mm256_xor_si256(c2, _mm256_loadu_si256(d256 + 2));
        c3 = _mm256_xor_si256(c3, _mm256_loadu_si256(d256 + 3));
    }
    store128_opt(dp, c0, c1, c2, c3, nt_store);
}

template <uint32_t NR>
static CHEETAH_NOINLINE void toom7_gfni_strip128(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t (*__restrict w7)[kToom7GfniChunk][8],
    uint32_t cur_n, size_t off_pos, bool first_batch, bool nt_store) noexcept {
    alignas(64) __m256i ev[7][kToom7GfniJB];
    alignas(64) __m256i acc[7][8];
    for (uint32_t j0 = 0u; j0 < cur_n; j0 += kToom7GfniJB) {
        const uint32_t jb = (j0 + kToom7GfniJB <= cur_n) ? kToom7GfniJB : (cur_n - j0);
        toom7_gfni_eval_strip128(ev, srcs + j0, jb, off_pos);
        const bool zi = (j0 == 0u);
        for (uint32_t p = 0u; p < 7u; ++p) {
            toom7_gfni_accum_plane128<NR>(acc[p], ev[p], w7[p] + j0, jb, zi);
        }
    }
    for (uint32_t r = 0u; r < NR; ++r) {
        toom7_gfni_reconstruct_row128(dsts[r] + off_pos, acc, r, first_batch, nt_store);
    }
}

// 64B quarter-lane tail: [16B b0 | 16B b1 | 16B b2 | 16B b3] using 128-bit XMM GFNI (0 spills!).
static CHEETAH_NOINLINE void toom7_gfni_eval_tail64(
    __m128i (*__restrict ev)[kToom7GfniJB],
    const uint8_t* const* __restrict srcs,
    uint32_t jb, size_t off_pos) noexcept {
    const __m128i v_invA  = bc_u8_128(0x6Cu);
    const __m128i v_zeta  = bc_u8_128(0xD7u);
    const __m128i v_gamma = bc_u8_128(0x2Eu);
    for (uint32_t j = 0u; j < jb; ++j) {
        const auto* sp = reinterpret_cast<const __m128i*>(srcs[j] + off_pos);
        const __m128i a0 = _mm_loadu_si128(sp);
        const __m128i a1 = _mm_loadu_si128(sp + 1);
        const __m128i a2 = _mm_loadu_si128(sp + 2);
        const __m128i a3 = _mm_loadu_si128(sp + 3);
        const __m128i m1  = gf256_mul_m128(a1, v_invA);
        const __m128i m3  = gf256_mul_m128(a3, v_invA);
        const __m128i bz  = _mm_xor_si128(a2, m3);
        const __m128i mz  = gf256_mul_m128(bz, v_zeta);
        const __m128i s23 = _mm_xor_si128(a2, a3);
        const __m128i mg1 = gf256_mul_m128(_mm_xor_si128(m1, s23), v_gamma);
        const __m128i mg2 = gf256_mul_m128(m3, v_gamma);
        const __m128i e3  = _mm_xor_si128(_mm_xor_si128(a0, m1), mz);
        const __m128i e5  = _mm_xor_si128(_mm_xor_si128(_mm_xor_si128(a0, a1), a3), mg1);
        ev[0][j] = a0;
        ev[1][j] = _mm_xor_si128(a0, a2);
        ev[2][j] = a3;
        ev[3][j] = e3;
        ev[4][j] = _mm_xor_si128(e3, bz);
        ev[5][j] = e5;
        ev[6][j] = _mm_xor_si128(_mm_xor_si128(e5, s23), mg2);
    }
}

template <uint32_t NR>
static CHEETAH_NOINLINE void toom7_gfni_accum_plane64(
    __m128i* __restrict dst_p,
    const __m128i* __restrict ev_p,
    const uint8_t (*__restrict wp)[8],
    uint32_t jb, bool zero_init) noexcept {
    const __m128i z = _mm_setzero_si128();
    __m128i a0 = zero_init ? z : dst_p[0], a1 = z, a2 = z, a3 = z;
    __m128i a4 = z, a5 = z, a6 = z, a7 = z;
    if constexpr (NR >= 2u) { if (!zero_init) a1 = dst_p[1]; }
    if constexpr (NR >= 3u) { if (!zero_init) a2 = dst_p[2]; }
    if constexpr (NR >= 4u) { if (!zero_init) a3 = dst_p[3]; }
    if constexpr (NR >= 5u) { if (!zero_init) a4 = dst_p[4]; }
    if constexpr (NR >= 6u) { if (!zero_init) a5 = dst_p[5]; }
    if constexpr (NR >= 7u) { if (!zero_init) a6 = dst_p[6]; }
    if constexpr (NR >= 8u) { if (!zero_init) a7 = dst_p[7]; }
    auto m1 = [](__m128i& x, __m128i s, uint8_t c) noexcept {
        x = _mm_xor_si128(x, gf256_mul_c128(s, c));
    };
    for (uint32_t j = 0u; j < jb; ++j) {
        const __m128i s = ev_p[j];
        const uint8_t* w = wp[j];
        m1(a0, s, w[0]);
        if constexpr (NR >= 2u) m1(a1, s, w[1]);
        if constexpr (NR >= 3u) m1(a2, s, w[2]);
        if constexpr (NR >= 4u) m1(a3, s, w[3]);
        if constexpr (NR >= 5u) m1(a4, s, w[4]);
        if constexpr (NR >= 6u) m1(a5, s, w[5]);
        if constexpr (NR >= 7u) m1(a6, s, w[6]);
        if constexpr (NR >= 8u) m1(a7, s, w[7]);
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

static CHEETAH_NOINLINE void toom7_gfni_reconstruct_row64(
    uint8_t* __restrict dp,
    const __m128i (*__restrict acc)[8], uint32_t r, bool first_batch) noexcept {
    const __m128i p0 = acc[0][r], p1 = acc[1][r], p2 = acc[2][r];
    const __m128i p3 = acc[3][r], p4 = acc[4][r], p5 = acc[5][r], p6 = acc[6][r];
    const __m128i p01 = _mm_xor_si128(p0, p1);
    const __m128i p34 = _mm_xor_si128(p3, p4);
    const __m128i p56 = _mm_xor_si128(p5, p6);
    auto m128 = [](__m128i v, uint8_t c) noexcept {
        return gf256_mul_c128(v, c);
    };
    __m128i c0 = _mm_xor_si128(_mm_xor_si128(m128(p0, 0xBDu), m128(p2, 0x89u)), m128(p3, 0x03u));
    c0 = _mm_xor_si128(_mm_xor_si128(c0, m128(p4, 0x67u)), _mm_xor_si128(m128(p5, 0xBEu), m128(p6, 0x66u)));
    __m128i c1 = _mm_xor_si128(_mm_xor_si128(m128(p0, 0x2Eu), m128(p2, 0x69u)), m128(p3, 0x4Du));
    c1 = _mm_xor_si128(_mm_xor_si128(c1, m128(p4, 0xF4u)),
                       _mm_xor_si128(m128(p5, 0x19u), m128(p6, 0x8Eu)));
    __m128i c2 = _mm_xor_si128(_mm_xor_si128(m128(p01, 0xBDu), m128(p34, 0x64u)), m128(p56, 0xD8u));
    __m128i c3 = _mm_xor_si128(_mm_xor_si128(m128(p01, 0x2Eu), m128(p34, 0xB9u)), m128(p56, 0x97u));
    auto* d128 = reinterpret_cast<__m128i*>(dp);
    if (!first_batch) {
        c0 = _mm_xor_si128(c0, _mm_loadu_si128(d128));
        c1 = _mm_xor_si128(c1, _mm_loadu_si128(d128 + 1));
        c2 = _mm_xor_si128(c2, _mm_loadu_si128(d128 + 2));
        c3 = _mm_xor_si128(c3, _mm_loadu_si128(d128 + 3));
    }
    _mm_storeu_si128(d128, c0);
    _mm_storeu_si128(d128 + 1, c1);
    _mm_storeu_si128(d128 + 2, c2);
    _mm_storeu_si128(d128 + 3, c3);
}

template <uint32_t NR>
static CHEETAH_NOINLINE void toom7_gfni_tail64(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t (*__restrict w7)[kToom7GfniChunk][8],
    uint32_t cur_n, size_t off_pos, bool first_batch) noexcept {
    alignas(64) __m128i ev[7][kToom7GfniJB];
    alignas(64) __m128i acc[7][8];
    for (uint32_t j0 = 0u; j0 < cur_n; j0 += kToom7GfniJB) {
        const uint32_t jb = (j0 + kToom7GfniJB <= cur_n) ? kToom7GfniJB : (cur_n - j0);
        toom7_gfni_eval_tail64(ev, srcs + j0, jb, off_pos);
        const bool zi = (j0 == 0u);
        for (uint32_t p = 0u; p < 7u; ++p) {
            toom7_gfni_accum_plane64<NR>(acc[p], ev[p], w7[p] + j0, jb, zi);
        }
    }
    for (uint32_t r = 0u; r < NR; ++r) {
        toom7_gfni_reconstruct_row64(dsts[r] + off_pos, acc, r, first_batch);
    }
}

template <uint32_t NR>
static CHEETAH_NOINLINE void toom7_gfni_strip256(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t (*__restrict w7)[kToom7GfniChunk][8],
    uint32_t cur_n, size_t off_pos,
    bool first_batch, bool nt_store) noexcept {
    alignas(64) __m512i ev256[7][kToom7GfniJB];
    alignas(64) __m512i acc256[7][8];
    for (uint32_t j0 = 0u; j0 < cur_n; j0 += kToom7GfniJB) {
        const uint32_t jb = (j0 + kToom7GfniJB <= cur_n) ? kToom7GfniJB : (cur_n - j0);
        toom7_gfni_eval_strip256(ev256, srcs + j0, jb, off_pos);
        const bool zi = (j0 == 0u);
        for (uint32_t p = 0u; p < 7u; ++p) {
            toom7_gfni_accum_plane256<NR>(acc256[p], ev256[p], w7[p] + j0, jb, zi);
        }
    }
    toom7_gfni_reconstruct_strip256<NR>(dsts, acc256, off_pos, first_batch, nt_store);
}

template <uint32_t NR>
static CHEETAH_NOINLINE void toom7_gfni_exec_512s(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t (*__restrict w7)[kToom7GfniChunk][8],
    uint32_t cur_n, size_t off, size_t n512_bytes,
    bool first_batch, bool nt_store) noexcept {
    alignas(64) __m512i ev512[7][kToom7GfniJB][2];
    alignas(64) __m512i acc512[7][8][2];
    for (size_t pos = 0u; n512_bytes - pos >= 512u; pos += 512u) {
        for (uint32_t j0 = 0u; j0 < cur_n; ) {
            const uint32_t rem_j = cur_n - j0;
            const uint32_t jb = (rem_j < kToom7GfniJB) ? rem_j : kToom7GfniJB;
            toom7_gfni_eval_strip512(ev512, srcs + j0, jb, off + pos);
            const bool zi = (j0 == 0u);
            for (uint32_t p = 0u; p < 7u; ++p) {
                toom7_gfni_accum_plane512<NR>(acc512[p], ev512[p], w7[p] + j0, jb, zi);
            }
            j0 += jb;
        }
        toom7_gfni_reconstruct_strip512<NR>(dsts, acc512, off + pos, first_batch, nt_store);
    }
}

template <uint32_t NR>
static CHEETAH_NOINLINE void toom7_gfni_exec_chunk(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t (*__restrict w7)[kToom7GfniChunk][8],
    uint32_t cur_n, size_t off, size_t len,
    bool first_batch, bool nt_store) noexcept {
    size_t pos = 0u;
    const size_t full512 = len & ~size_t(511u);
    if (full512 > 0u) {
        toom7_gfni_exec_512s<NR>(dsts, srcs, w7, cur_n, off, full512, first_batch, nt_store);
        pos = full512;
    }
    if (len - pos >= 256u) {
        toom7_gfni_strip256<NR>(dsts, srcs, w7, cur_n, off + pos, first_batch, nt_store);
        pos += 256u;
    }
    if (len - pos >= 128u) {
        toom7_gfni_strip128<NR>(dsts, srcs, w7, cur_n, off + pos, first_batch, nt_store);
        pos += 128u;
    }
    if (len - pos >= 64u) {
        toom7_gfni_tail64<NR>(dsts, srcs, w7, cur_n, off + pos, first_batch);
    }
}

static inline void toom7_gfni_dispatch_nr(
    uint32_t nr, uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t (*__restrict w7)[kToom7GfniChunk][8],
    uint32_t cur_n, size_t off, size_t len,
    bool first_batch, bool nt_store) noexcept {
    switch (nr) {
        case 8u: toom7_gfni_exec_chunk<8u>(dsts, srcs, w7, cur_n, off, len, first_batch, nt_store); break;
        case 7u: toom7_gfni_exec_chunk<7u>(dsts, srcs, w7, cur_n, off, len, first_batch, nt_store); break;
        case 6u: toom7_gfni_exec_chunk<6u>(dsts, srcs, w7, cur_n, off, len, first_batch, nt_store); break;
        case 5u: toom7_gfni_exec_chunk<5u>(dsts, srcs, w7, cur_n, off, len, first_batch, nt_store); break;
        default: toom7_gfni_exec_chunk<4u>(dsts, srcs, w7, cur_n, off, len, first_batch, nt_store); break;
    }
}

void avx512_bary32_accum_many(uint32_t k_out,
                              uint8_t* const* __restrict dsts,
                              const uint8_t* const* __restrict srcs,
                              const Tower32Twiddle* const* __restrict tws,
                              uint32_t count, size_t off, size_t len,
                              bool first_batch, bool nt_store) noexcept {
    if (k_out == 0u || len == 0u) return;
    if (count == 0u) {
        if (first_batch) {
            for (uint32_t r = 0u; r < k_out; ++r) std::memset(dsts[r] + off, 0, len);
        }
        return;
    }
    alignas(64) uint8_t w7[7][kToom7GfniChunk][8];
    for (uint32_t r0 = 0u; r0 < k_out; ) {
        const uint32_t rem = k_out - r0;
        if (rem <= 3u || (rem == 4u && len < 2048u)) {
            avx512_bary32_accum_k(rem, dsts + r0, srcs, tws + r0, count, off, len, first_batch, nt_store);
            r0 += rem;
            continue;
        }
        const uint32_t nr = (rem >= 8u) ? 8u : rem;
        for (uint32_t c0 = 0u; c0 < count; ) {
            const uint32_t rem_src = count - c0;
            const uint32_t cur_n = (rem_src < kToom7GfniChunk) ? rem_src : kToom7GfniChunk;
            const bool fb = first_batch && (c0 == 0u);
            const bool nt = nt_store && (cur_n == rem_src);
            bool all_def = true;
            for (uint32_t j = 0u; j < cur_n && all_def; ++j) {
                for (uint32_t r = 0u; r < nr; ++r) {
                    uint8_t e[7];
                    if (!toom7_decode_eval_tw32(tws[r0 + r][c0 + j], e)) {
                        all_def = false;
                        break;
                    }
                    for (uint32_t p = 0u; p < 7u; ++p) w7[p][j][r] = e[p];
                }
            }
            if (!all_def) {
                for (uint32_t sub = 0u; sub < nr; ) {
                    const uint32_t ksub = (nr - sub >= 4u) ? 4u : (nr - sub);
                    const Tower32Twiddle* sub_tw[4]{};
                    for (uint32_t q = 0u; q < ksub; ++q) sub_tw[q] = tws[r0 + sub + q] + c0;
                    avx512_bary32_accum_k(ksub, dsts + r0 + sub, srcs + c0, sub_tw,
                                          cur_n, off, len, fb, nt);
                    sub += ksub;
                }
            } else {
                toom7_gfni_dispatch_nr(nr, dsts + r0, srcs + c0, w7, cur_n, off, len, fb, nt);
            }
            c0 += cur_n;
        }
        r0 += nr;
    }
}

void avx512_bary32_accum_many_lin(uint32_t k_out,
                                  uint8_t* const* __restrict dsts,
                                  const uint8_t* const* __restrict srcs,
                                  const LinTw32* const* __restrict tws,
                                  uint32_t count, size_t len,
                                  bool first_batch, bool nt_store) noexcept {
    if (k_out == 0u || len == 0u) return;
    if (count == 0u) {
        if (first_batch) {
            for (uint32_t r = 0u; r < k_out; ++r) std::memset(dsts[r], 0, len);
        }
        return;
    }
    auto fallback_lin = [&](uint32_t rb, uint32_t nsub, uint32_t cb, uint32_t cn,
                            bool fb, bool nt) noexcept {
        for (uint32_t s = 0u; s < nsub; ) {
            const uint32_t ks = (nsub - s >= 4u) ? 4u : (nsub - s);
            uint8_t* const* d = dsts + rb + s;
            if (ks == 1u) {
                avx512_bary32_accum_1_dk_lin(d[0], srcs + cb, tws[rb + s] + cb, cn, len, fb, nt);
            } else if (ks == 2u) {
                avx512_bary32_accum_2_dk_lin(d[0], d[1], srcs + cb,
                                             tws[rb + s] + cb, tws[rb + s + 1u] + cb, cn, len, fb, nt);
            } else if (ks == 3u) {
                avx512_bary32_accum_3_dk_lin(d, srcs + cb,
                                             tws[rb + s] + cb, tws[rb + s + 1u] + cb,
                                             tws[rb + s + 2u] + cb, cn, len, fb, nt);
            } else {
                avx512_bary32_accum_4_dk_lin(d, srcs + cb,
                                             tws[rb + s] + cb, tws[rb + s + 1u] + cb,
                                             tws[rb + s + 2u] + cb, tws[rb + s + 3u] + cb, cn, len, fb, nt);
            }
            s += ks;
        }
    };
    // #987-measured crossover: LinTw32 is pre-folded for bary32_accum_4_dk_lin (zero decode),
    // so below 3 KiB (or rem == 4 below 8 KiB) the fixed LinTw32->Toom7 decode overhead exceeds
    // the 7/9 arithmetic win; above 3 KiB Toom-2.5 wins cleanly (1.09x at 4K -> 1.83x at 64K).
    if (len < 3072u) {
        fallback_lin(0u, k_out, 0u, count, first_batch, nt_store);
        return;
    }
    alignas(64) uint8_t w7[7][kToom7GfniChunk][8];
    for (uint32_t r0 = 0u; r0 < k_out; ) {
        const uint32_t rem = k_out - r0;
        if (rem <= 3u || (rem == 4u && len < 8192u)) {
            fallback_lin(r0, rem, 0u, count, first_batch, nt_store);
            r0 += rem;
            continue;
        }
        const uint32_t nr = (rem >= 8u) ? 8u : rem;
        for (uint32_t c0 = 0u; c0 < count; ) {
            const uint32_t rem_src = count - c0;
            const uint32_t cur_n = (rem_src < kToom7GfniChunk) ? rem_src : kToom7GfniChunk;
            const bool fb = first_batch && (c0 == 0u);
            const bool nt = nt_store && (cur_n == rem_src);
            bool all_def = true;
            for (uint32_t j = 0u; j < cur_n && all_def; ++j) {
                for (uint32_t r = 0u; r < nr; ++r) {
                    uint8_t e[7];
                    if (!toom7_decode_eval_lin32(tws[r0 + r][c0 + j], e)) {
                        all_def = false;
                        break;
                    }
                    for (uint32_t p = 0u; p < 7u; ++p) w7[p][j][r] = e[p];
                }
            }
            if (!all_def) {
                fallback_lin(r0, nr, c0, cur_n, fb, nt);
            } else {
                toom7_gfni_dispatch_nr(nr, dsts + r0, srcs + c0, w7, cur_n, 0u, len, fb, nt);
            }
            c0 += cur_n;
        }
        r0 += nr;
    }
}

// ============================================================================
// C-3d Workstream 2: Hoisted Pre-Evaluated Toom-2.5 & 3-Plane Sub16 Kernels
// (ZERO per-call twiddle decode, ZERO stack lift, ZERO ZMM spills!)
// ============================================================================

template <uint32_t NR>
static CHEETAH_NOINLINE void avx512_toom7_precomp_exec_512s(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w7_planes[7],
    uint32_t count, size_t off, size_t n512_bytes,
    bool first_batch, bool nt_store) noexcept {
    alignas(64) __m512i ev512[7][kToom7GfniJB][2];
    alignas(64) __m512i acc512[7][8][2];
    for (size_t pos = 0u; n512_bytes - pos >= 512u; pos += 512u) {
        for (uint32_t j0 = 0u; j0 < count; ) {
            const uint32_t rem_j = count - j0;
            const uint32_t jb = (rem_j < kToom7GfniJB) ? rem_j : kToom7GfniJB;
            toom7_gfni_eval_strip512(ev512, srcs + j0, jb, off + pos);
            const bool zi = (j0 == 0u);
            for (uint32_t p = 0u; p < 7u; ++p) {
                const auto* wp = reinterpret_cast<const uint8_t (*)[8]>(w7_planes[p]) + j0;
                toom7_gfni_accum_plane512<NR>(acc512[p], ev512[p], wp, jb, zi);
            }
            j0 += jb;
        }
        toom7_gfni_reconstruct_strip512<NR>(dsts, acc512, off + pos, first_batch, nt_store);
    }
}

template <uint32_t NR>
static CHEETAH_NOINLINE void avx512_toom7_precomp_strip256(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w7_planes[7],
    uint32_t count, size_t off_pos,
    bool first_batch, bool nt_store) noexcept {
    alignas(64) __m512i ev256[7][kToom7GfniJB];
    alignas(64) __m512i acc256[7][8];
    for (uint32_t j0 = 0u; j0 < count; ) {
        const uint32_t rem_j = count - j0;
        const uint32_t jb = (rem_j < kToom7GfniJB) ? rem_j : kToom7GfniJB;
        toom7_gfni_eval_strip256(ev256, srcs + j0, jb, off_pos);
        const bool zi = (j0 == 0u);
        for (uint32_t p = 0u; p < 7u; ++p) {
            const auto* wp = reinterpret_cast<const uint8_t (*)[8]>(w7_planes[p]) + j0;
            toom7_gfni_accum_plane256<NR>(acc256[p], ev256[p], wp, jb, zi);
        }
        j0 += jb;
    }
    toom7_gfni_reconstruct_strip256<NR>(dsts, acc256, off_pos, first_batch, nt_store);
}

template <uint32_t NR>
static CHEETAH_NOINLINE void avx512_toom7_precomp_strip128(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w7_planes[7],
    uint32_t count, size_t off_pos,
    bool first_batch, bool nt_store) noexcept {
    alignas(64) __m256i ev[7][kToom7GfniJB];
    alignas(64) __m256i acc[7][8];
    for (uint32_t j0 = 0u; j0 < count; ) {
        const uint32_t rem_j = count - j0;
        const uint32_t jb = (rem_j < kToom7GfniJB) ? rem_j : kToom7GfniJB;
        toom7_gfni_eval_strip128(ev, srcs + j0, jb, off_pos);
        const bool zi = (j0 == 0u);
        for (uint32_t p = 0u; p < 7u; ++p) {
            const auto* wp = reinterpret_cast<const uint8_t (*)[8]>(w7_planes[p]) + j0;
            toom7_gfni_accum_plane128<NR>(acc[p], ev[p], wp, jb, zi);
        }
        j0 += jb;
    }
    for (uint32_t r = 0u; r < NR; ++r) {
        toom7_gfni_reconstruct_row128(dsts[r] + off_pos, acc, r, first_batch, nt_store);
    }
}

template <uint32_t NR>
static CHEETAH_NOINLINE void avx512_toom7_precomp_tail64(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w7_planes[7],
    uint32_t count, size_t off_pos, bool first_batch) noexcept {
    alignas(64) __m128i ev[7][kToom7GfniJB];
    alignas(64) __m128i acc[7][8];
    for (uint32_t j0 = 0u; j0 < count; ) {
        const uint32_t rem_j = count - j0;
        const uint32_t jb = (rem_j < kToom7GfniJB) ? rem_j : kToom7GfniJB;
        toom7_gfni_eval_tail64(ev, srcs + j0, jb, off_pos);
        const bool zi = (j0 == 0u);
        for (uint32_t p = 0u; p < 7u; ++p) {
            const auto* wp = reinterpret_cast<const uint8_t (*)[8]>(w7_planes[p]) + j0;
            toom7_gfni_accum_plane64<NR>(acc[p], ev[p], wp, jb, zi);
        }
        j0 += jb;
    }
    for (uint32_t r = 0u; r < NR; ++r) {
        toom7_gfni_reconstruct_row64(dsts[r] + off_pos, acc, r, first_batch);
    }
}

template <uint32_t NR>
static CHEETAH_NOINLINE void avx512_toom7_precomp_exec(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w7_planes[7],
    uint32_t count, size_t off, size_t len,
    bool first_batch, bool nt_store) noexcept {
    size_t pos = 0u;
    const size_t full512 = len & ~size_t(511u);
    if (full512 > 0u) {
        avx512_toom7_precomp_exec_512s<NR>(dsts, srcs, w7_planes, count, off, full512, first_batch, nt_store);
        pos = full512;
    }
    if (len - pos >= 256u) {
        avx512_toom7_precomp_strip256<NR>(dsts, srcs, w7_planes, count, off + pos, first_batch, nt_store);
        pos += 256u;
    }
    if (len - pos >= 128u) {
        avx512_toom7_precomp_strip128<NR>(dsts, srcs, w7_planes, count, off + pos, first_batch, nt_store);
        pos += 128u;
    }
    if (len - pos >= 64u) {
        avx512_toom7_precomp_tail64<NR>(dsts, srcs, w7_planes, count, off + pos, first_batch);
    }
}

void avx512_bary32_accum_toom7_precomp(uint32_t nr,
                                       uint8_t* const* __restrict dsts,
                                       const uint8_t* const* __restrict srcs,
                                       const uint8_t* const w7_planes[7],
                                       uint32_t count, size_t off, size_t len,
                                       bool first_batch, bool nt_store) noexcept {
    if (nr == 0u || nr > 8u || len == 0u) return;
    if (count == 0u) {
        if (first_batch) {
            for (uint32_t r = 0u; r < nr; ++r) std::memset(dsts[r] + off, 0, len);
        }
        return;
    }
    switch (nr) {
        case 8u: avx512_toom7_precomp_exec<8u>(dsts, srcs, w7_planes, count, off, len, first_batch, nt_store); break;
        case 7u: avx512_toom7_precomp_exec<7u>(dsts, srcs, w7_planes, count, off, len, first_batch, nt_store); break;
        case 6u: avx512_toom7_precomp_exec<6u>(dsts, srcs, w7_planes, count, off, len, first_batch, nt_store); break;
        case 5u: avx512_toom7_precomp_exec<5u>(dsts, srcs, w7_planes, count, off, len, first_batch, nt_store); break;
        case 4u: avx512_toom7_precomp_exec<4u>(dsts, srcs, w7_planes, count, off, len, first_batch, nt_store); break;
        case 3u: avx512_toom7_precomp_exec<3u>(dsts, srcs, w7_planes, count, off, len, first_batch, nt_store); break;
        case 2u: avx512_toom7_precomp_exec<2u>(dsts, srcs, w7_planes, count, off, len, first_batch, nt_store); break;
        default: avx512_toom7_precomp_exec<1u>(dsts, srcs, w7_planes, count, off, len, first_batch, nt_store); break;
    }
}

// Zero-spill 3-plane GF(2^16)-subfield GF(2^32) multi-output accumulator (NR in [1..8]):
// Processes 256B strips (2 ZMMs/plane) via 1-plane-at-a-time toom7_gfni_accum_plane512<NR>
// (16 ZMM accumulators, mac2 vpternlogd $0x96, 2x fewer broadcasts, ZERO ZMM spills!).
static CHEETAH_NOINLINE void avx512_sub16_eval_strip256(
    __m512i (*__restrict ev)[kToom7GfniJB][2],
    const uint8_t* const* __restrict srcs,
    uint32_t jb, size_t off_pos) noexcept {
    for (uint32_t j = 0u; j < jb; ++j) {
        const uint8_t* sp = srcs[j] + off_pos;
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
}

template <uint32_t NR>
static CHEETAH_NOINLINE void avx512_sub16_precomp_256s(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w3_planes[3],
    uint32_t count, size_t off, size_t full256,
    bool first_batch, bool nt_store) noexcept {
    alignas(64) __m512i ev[3][kToom7GfniJB][2];
    alignas(64) __m512i acc[3][8][2];
    for (size_t pos = 0u; full256 - pos >= 256u; pos += 256u) {
        const size_t p_off = off + pos;
        for (uint32_t j0 = 0u; j0 < count; ) {
            const uint32_t rem_j = count - j0;
            const uint32_t jb = (rem_j < kToom7GfniJB) ? rem_j : kToom7GfniJB;
            avx512_sub16_eval_strip256(ev, srcs + j0, jb, p_off);
            const bool zi = (j0 == 0u);
            for (uint32_t p = 0u; p < 3u; ++p) {
                const auto* wp = reinterpret_cast<const uint8_t (*)[8]>(w3_planes[p]) + j0;
                toom7_gfni_accum_plane512<NR>(acc[p], ev[p], wp, jb, zi);
            }
            j0 += jb;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            uint8_t* dp = dsts[r] + p_off;
            const bool use_nt = first_batch && nt_store && ((reinterpret_cast<uintptr_t>(dp) & 63u) == 0u);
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
                    _mm512_storeu_si512(dph, o0);
                    _mm512_storeu_si512(dph + 64u, o1);
                } else if (use_nt) {
                    _mm512_stream_si512(reinterpret_cast<__m512i*>(dph), o0);
                    _mm512_stream_si512(reinterpret_cast<__m512i*>(dph + 64u), o1);
                } else {
                    _mm512_storeu_si512(dph, o0);
                    _mm512_storeu_si512(dph + 64u, o1);
                }
            }
        }
    }
}

template <uint32_t NR>
static CHEETAH_NOINLINE void avx512_sub16_precomp_strip128(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w3_planes[3],
    uint32_t count, size_t off_pos,
    bool first_batch, bool nt_store) noexcept {
    alignas(64) __m512i ev[3][kToom7GfniJB];
    alignas(64) __m512i acc[3][8];
    for (uint32_t j0 = 0u; j0 < count; ) {
        const uint32_t rem_j = count - j0;
        const uint32_t jb = (rem_j < kToom7GfniJB) ? rem_j : kToom7GfniJB;
        for (uint32_t j = 0u; j < jb; ++j) {
            const uint8_t* sp = srcs[j0 + j] + off_pos;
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
            const auto* wp = reinterpret_cast<const uint8_t (*)[8]>(w3_planes[p]) + j0;
            toom7_gfni_accum_plane256<NR>(acc[p], ev[p], wp, jb, zi);
        }
        j0 += jb;
    }
    for (uint32_t r = 0u; r < NR; ++r) {
        uint8_t* dp = dsts[r] + off_pos;
        const __m512i p0 = acc[0][r];
        const __m512i lo = _mm512_xor_si512(p0, acc[1][r]);
        const __m512i hi = _mm512_xor_si512(acc[2][r], p0);
        __m512i o0 = _mm512_shuffle_i64x2(lo, hi, 0x44);
        __m512i o1 = _mm512_shuffle_i64x2(lo, hi, 0xEE);
        if (!first_batch) {
            o0 = _mm512_xor_si512(o0, _mm512_loadu_si512(dp));
            o1 = _mm512_xor_si512(o1, _mm512_loadu_si512(dp + 64u));
            _mm512_storeu_si512(dp, o0);
            _mm512_storeu_si512(dp + 64u, o1);
        } else if (nt_store && ((reinterpret_cast<uintptr_t>(dp) & 63u) == 0u)) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dp), o0);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dp + 64u), o1);
        } else {
            _mm512_storeu_si512(dp, o0);
            _mm512_storeu_si512(dp + 64u, o1);
        }
    }
}

template <uint32_t NR>
static CHEETAH_NOINLINE void avx512_sub16_precomp_tail64(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w3_planes[3],
    uint32_t count, size_t off_pos, bool first_batch) noexcept {
    alignas(64) __m256i ev[3][kToom7GfniJB];
    alignas(64) __m256i acc[3][8];
    for (uint32_t j0 = 0u; j0 < count; ) {
        const uint32_t rem_j = count - j0;
        const uint32_t jb = (rem_j < kToom7GfniJB) ? rem_j : kToom7GfniJB;
        for (uint32_t j = 0u; j < jb; ++j) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j0 + j] + off_pos);
            const __m256i v0 = _mm256_loadu_si256(sp);
            const __m256i v1 = _mm256_loadu_si256(sp + 1);
            const __m256i e0 = _mm256_permute2x128_si256(v0, v1, 0x20);
            const __m256i e1 = _mm256_permute2x128_si256(v0, v1, 0x31);
            ev[0][j] = e0;
            ev[1][j] = e1;
            ev[2][j] = _mm256_xor_si256(e0, e1);
        }
        const bool zi = (j0 == 0u);
        for (uint32_t p = 0u; p < 3u; ++p) {
            const auto* wp = reinterpret_cast<const uint8_t (*)[8]>(w3_planes[p]) + j0;
            toom7_gfni_accum_plane128<NR>(acc[p], ev[p], wp, jb, zi);
        }
        j0 += jb;
    }
    for (uint32_t r = 0u; r < NR; ++r) {
        auto* dp = reinterpret_cast<__m256i*>(dsts[r] + off_pos);
        const __m256i p0 = acc[0][r];
        const __m256i lo = _mm256_xor_si256(p0, acc[1][r]);
        const __m256i hi = _mm256_xor_si256(acc[2][r], p0);
        __m256i o0 = _mm256_permute2x128_si256(lo, hi, 0x20);
        __m256i o1 = _mm256_permute2x128_si256(lo, hi, 0x31);
        if (!first_batch) {
            o0 = _mm256_xor_si256(o0, _mm256_loadu_si256(dp));
            o1 = _mm256_xor_si256(o1, _mm256_loadu_si256(dp + 1));
        }
        _mm256_storeu_si256(dp, o0);
        _mm256_storeu_si256(dp + 1, o1);
    }
}

template <uint32_t NR>
static inline void avx512_sub16_precomp_exec(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w3_planes[3],
    uint32_t count, size_t off, size_t len,
    bool first_batch, bool nt_store) noexcept {
    size_t pos = 0u;
    const size_t full256 = len & ~size_t(255u);
    if (full256 > 0u) {
        avx512_sub16_precomp_256s<NR>(dsts, srcs, w3_planes, count, off, full256, first_batch, nt_store);
        pos = full256;
    }
    if (len - pos >= 128u) {
        avx512_sub16_precomp_strip128<NR>(dsts, srcs, w3_planes, count, off + pos, first_batch, nt_store);
        pos += 128u;
    }
    if (len - pos >= 64u) {
        avx512_sub16_precomp_tail64<NR>(dsts, srcs, w3_planes, count, off + pos, first_batch);
    }
}

void avx512_bary32_accum_sub16_precomp(uint32_t nr,
                                       uint8_t* const* __restrict dsts,
                                       const uint8_t* const* __restrict srcs,
                                       const uint8_t* const w3_planes[3],
                                       uint32_t count, size_t off, size_t len,
                                       bool first_batch, bool nt_store) noexcept {
    if (nr == 0u || nr > 8u || len == 0u) return;
    if (count == 0u) {
        if (first_batch) {
            for (uint32_t r = 0u; r < nr; ++r) std::memset(dsts[r] + off, 0, len);
        }
        return;
    }
    switch (nr) {
        case 8u: avx512_sub16_precomp_exec<8u>(dsts, srcs, w3_planes, count, off, len, first_batch, nt_store); break;
        case 7u: avx512_sub16_precomp_exec<7u>(dsts, srcs, w3_planes, count, off, len, first_batch, nt_store); break;
        case 6u: avx512_sub16_precomp_exec<6u>(dsts, srcs, w3_planes, count, off, len, first_batch, nt_store); break;
        case 5u: avx512_sub16_precomp_exec<5u>(dsts, srcs, w3_planes, count, off, len, first_batch, nt_store); break;
        case 4u: avx512_sub16_precomp_exec<4u>(dsts, srcs, w3_planes, count, off, len, first_batch, nt_store); break;
        case 3u: avx512_sub16_precomp_exec<3u>(dsts, srcs, w3_planes, count, off, len, first_batch, nt_store); break;
        case 2u: avx512_sub16_precomp_exec<2u>(dsts, srcs, w3_planes, count, off, len, first_batch, nt_store); break;
        default: avx512_sub16_precomp_exec<1u>(dsts, srcs, w3_planes, count, off, len, first_batch, nt_store); break;
    }
}

// ============================================================================
// Pure-POD Constexpr Dispatch Tables (ZERO .init_array static constructors)
// ============================================================================

static constexpr R2B32LocatorOps kR2B32LocatorOpsAvx512Gfni = {
    &avx512_pack_u32_to_planar,
    &avx512_unpack_planar_to_u32,
    &avx512_gf32_mul_planar,
    &avx512_gf32_mul_u32,
    &avx512_lch_leaf5_planar,
    &avx512_subproduct_batch32,
    &avx512_mont_fwd_pass,
    &avx512_mont_bwd_pass,
    &avx512_bary32_xor_accum,
    &avx512_bary32_accum_1_lin,
    &avx512_bary32_accum_2_lin,
    &avx512_bary32_accum_1_xor_lin,
    &avx512_tower32_leaf_lin,
    &avx512_tower32_st0_inv_from_ptrs,
    &avx512_tower32_st0_fwd_to_ptrs,
    &avx512_tower32_r2_rows_lin,
    &avx512_tower16_r4_rows,
    &avx512_sub_r8_rows,
    &avx512_gather_strided,
    &avx512_scatter_strided,
    &avx512_scatter_xor_strided,
    &avx512_bary32_accum_3_dk_lin,
    &avx512_bary32_accum_4_dk_lin,
    &avx512_bary32_accum_1_dk_lin,
    &avx512_bary32_accum_2_dk_lin,
    &avx512_bary32_accum_3_dk_lin,
    &avx512_bary32_accum_4_dk_lin,
    nullptr,
    &avx512_bary32_accum_many_lin,
};

// ============================================================================
// M-CH-3: Native Packed-64B Quarter-Lane S=64 Deferred-Shear Range Encoder
//   - Direct Radix-8 ZMM pointer ingress (0 memcpy, 0 pad_64_to_128, 0 spills)
//   - Native packed-64B [16B b0 | 16B b1 | 16B b2 | 16B b3] ZMM lanes
//   - Two-level 256 -> 65,536 deferred GF(2^16) / GF(2^32) shear (256x fewer GF32 shears!)
// ============================================================================

static CHEETAH_FORCE_INLINE __m256i mul16_packed32_256(
    __m256i y, __m256i vk0, __m256i vk12) noexcept {
    const __m256i ye = _mm256_permute2x128_si256(y, y, 0x00);
    const __m256i yo = _mm256_permute2x128_si256(y, y, 0x11);
    const __m256i ym = _mm256_mask_xor_epi64(yo, __mmask8{0x0Cu}, ye, yo);
    return _mm256_xor_si256(gf256_mul_m256(ye, vk0),
                            gf256_mul_m256(ym, vk12));
}

static CHEETAH_NOINLINE void apply_shear16_packed64_512(
    uint8_t* __restrict slab64,
    uint32_t t_dim,
    uint32_t hi16,
    const R2B32S64DeferredTables* __restrict tbl) noexcept {
    const uint32_t q = uint32_t{1u} << t_dim;
    for (uint32_t st = 0u; st < t_dim; ++st) {
        uint16_t w16 = 0u;
        uint32_t bits = hi16;
        while (bits != 0u) {
            const uint32_t b = ctz32(bits);
            w16 ^= tbl->sbar_hi16[st][b];
            bits &= bits - 1u;
        }
        if (w16 == 0u) continue;
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        if (w16 == 1u) {
            for (uint32_t g = 0u; g < q; g += step) {
                for (uint32_t i = 0u; i < half; ++i) {
                    uint8_t* xp = slab64 + static_cast<size_t>(g + i) * size_t{64u};
                    const uint8_t* yp = slab64 + static_cast<size_t>(g + half + i) * size_t{64u};
                    _mm512_store_si512(xp, _mm512_xor_si512(_mm512_load_si512(xp), _mm512_load_si512(yp)));
                }
            }
        } else if ((w16 >> 8u) == 0u) {
            const __m512i vk = bc_u8_512(static_cast<uint8_t>(w16));
            for (uint32_t g = 0u; g < q; g += step) {
                for (uint32_t i = 0u; i < half; ++i) {
                    uint8_t* xp = slab64 + static_cast<size_t>(g + i) * size_t{64u};
                    const uint8_t* yp = slab64 + static_cast<size_t>(g + half + i) * size_t{64u};
                    const __m512i x = _mm512_load_si512(xp);
                    const __m512i y = _mm512_load_si512(yp);
                    _mm512_store_si512(xp, _mm512_xor_si512(x, gf256_mul_m512(y, vk)));
                }
            }
        } else {
            const TowerTwiddle tw = make_tower_twiddle(w16, tbl->alpha);
            const __m512i vk0 = bc_u8_512(tw.k0);
            const __m512i vk12 = _mm512_mask_mov_epi64(
                bc_u8_512(tw.k1), __mmask8{0xCCu}, bc_u8_512(tw.k2));
            for (uint32_t g = 0u; g < q; g += step) {
                for (uint32_t i = 0u; i < half; ++i) {
                    uint8_t* xp = slab64 + static_cast<size_t>(g + i) * size_t{64u};
                    const uint8_t* yp = slab64 + static_cast<size_t>(g + half + i) * size_t{64u};
                    const __m512i x = _mm512_load_si512(xp);
                    const __m512i y = _mm512_load_si512(yp);
                    const __m512i ye = _mm512_shuffle_i64x2(y, y, 0xA0);
                    const __m512i yo = _mm512_shuffle_i64x2(y, y, 0xF5);
                    const __m512i ym = _mm512_mask_xor_epi64(yo, __mmask8{0xCCu}, ye, yo);
                    const __m512i out = _mm512_ternarylogic_epi32(
                        x, gf256_mul_m512(ye, vk0), gf256_mul_m512(ym, vk12), 0x96);
                    _mm512_store_si512(xp, out);
                }
            }
        }
    }
}

static CHEETAH_NOINLINE void apply_shear32_packed64_512(
    uint8_t* __restrict slab64,
    uint32_t t_dim,
    uint32_t hi32,
    const R2B32S64DeferredTables* __restrict tbl) noexcept {
    const uint32_t q = uint32_t{1u} << t_dim;
    for (uint32_t st = 0u; st < t_dim; ++st) {
        uint32_t w32 = 0u;
        uint32_t bits = hi32;
        while (bits != 0u) {
            const uint32_t b = ctz32(bits);
            w32 ^= tbl->sbar_hi32[st][b];
            bits &= bits - 1u;
        }
        if (w32 == 0u) continue;
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        if (w32 == 1u) {
            for (uint32_t g = 0u; g < q; g += step) {
                for (uint32_t i = 0u; i < half; ++i) {
                    uint8_t* xp = slab64 + static_cast<size_t>(g + i) * size_t{64u};
                    const uint8_t* yp = slab64 + static_cast<size_t>(g + half + i) * size_t{64u};
                    _mm512_store_si512(xp, _mm512_xor_si512(_mm512_load_si512(xp), _mm512_load_si512(yp)));
                }
            }
        } else if ((w32 >> 16u) == 0u) {
            const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w32), tbl->alpha);
            const __m512i vk0 = bc_u8_512(tw.k0);
            const __m512i vk12 = _mm512_mask_mov_epi64(
                bc_u8_512(tw.k1), __mmask8{0xCCu}, bc_u8_512(tw.k2));
            for (uint32_t g = 0u; g < q; g += step) {
                for (uint32_t i = 0u; i < half; ++i) {
                    uint8_t* xp = slab64 + static_cast<size_t>(g + i) * size_t{64u};
                    const uint8_t* yp = slab64 + static_cast<size_t>(g + half + i) * size_t{64u};
                    const __m512i x = _mm512_load_si512(xp);
                    const __m512i y = _mm512_load_si512(yp);
                    const __m512i ye = _mm512_shuffle_i64x2(y, y, 0xA0);
                    const __m512i yo = _mm512_shuffle_i64x2(y, y, 0xF5);
                    const __m512i ym = _mm512_mask_xor_epi64(yo, __mmask8{0xCCu}, ye, yo);
                    const __m512i out = _mm512_ternarylogic_epi32(
                        x, gf256_mul_m512(ye, vk0), gf256_mul_m512(ym, vk12), 0x96);
                    _mm512_store_si512(xp, out);
                }
            }
        } else {
            const LinTw32 ltw = make_lin_tw32(w32, tbl->alpha, tbl->beta);
            const __m256i m0_k0 = bc_u8_256(ltw.k[0]);
            const __m256i m0_k12 = _mm256_mask_mov_epi64(
                bc_u8_256(ltw.k[1]), __mmask8{0x0Cu}, bc_u8_256(ltw.k[2]));
            const __m256i m1_k0 = bc_u8_256(ltw.k[3]);
            const __m256i m1_k12 = _mm256_mask_mov_epi64(
                bc_u8_256(ltw.k[4]), __mmask8{0x0Cu}, bc_u8_256(ltw.k[5]));
            const __m256i m2_k0 = bc_u8_256(ltw.k[6]);
            const __m256i m2_k12 = _mm256_mask_mov_epi64(
                bc_u8_256(ltw.k[7]), __mmask8{0x0Cu}, bc_u8_256(ltw.k[8]));
            for (uint32_t g = 0u; g < q; g += step) {
                for (uint32_t i = 0u; i < half; ++i) {
                    auto* xp = reinterpret_cast<__m256i*>(slab64 + static_cast<size_t>(g + i) * size_t{64u});
                    const auto* yp = reinterpret_cast<const __m256i*>(
                        slab64 + static_cast<size_t>(g + half + i) * size_t{64u});
                    const __m256i y_lo = _mm256_load_si256(yp);
                    const __m256i y_hi = _mm256_load_si256(yp + 1);
                    const __m256i p0 = mul16_packed32_256(y_lo, m0_k0, m0_k12);
                    const __m256i p1 = mul16_packed32_256(y_hi, m1_k0, m1_k12);
                    const __m256i p2 = mul16_packed32_256(_mm256_xor_si256(y_lo, y_hi), m2_k0, m2_k12);
                    const __m256i x_lo = _mm256_load_si256(xp);
                    const __m256i x_hi = _mm256_load_si256(xp + 1);
                    _mm256_store_si256(xp, _mm256_ternarylogic_epi32(x_lo, p0, p1, 0x96));
                    _mm256_store_si256(xp + 1, _mm256_ternarylogic_epi32(x_hi, p0, p2, 0x96));
                }
            }
        }
    }
}

static CHEETAH_NOINLINE void apply_gf8_s64_generic_512(
    uint8_t* __restrict leaf64,
    uint32_t t_dim,
    uint32_t lo,
    const R2B32S64DeferredTables* __restrict tbl) noexcept {
    const uint32_t q = uint32_t{1u} << t_dim;
    uint32_t st = 0u;
    while (st < t_dim) {
        const uint32_t rem = t_dim - st;
        if (rem == 1u) {
            const uint32_t half = uint32_t{1u} << st;
            const uint32_t step = half << 1u;
            for (uint32_t g = 0u; g < q; g += step) {
                const __m512i w = bc_u8_512(tbl->lo_tw8[st][(lo + g) >> (st + 1u)]);
                for (uint32_t i = 0u; i < half; ++i) {
                    uint8_t* xp = leaf64 + static_cast<size_t>(g + i) * size_t{64u};
                    uint8_t* yp = leaf64 + static_cast<size_t>(g + half + i) * size_t{64u};
                    __m512i x = _mm512_load_si512(xp);
                    __m512i y = _mm512_load_si512(yp);
                    b8_inv_512(x, y, w);
                    _mm512_store_si512(xp, x);
                    _mm512_store_si512(yp, y);
                }
            }
            st += 1u;
        } else if (rem >= 3u && rem != 4u) {
            const uint32_t eighth = uint32_t{1u} << st;
            const uint32_t grp_sz = eighth << 3u;
            const size_t rstep = static_cast<size_t>(eighth) * size_t{64u};
            for (uint32_t g = 0u; g < q; g += grp_sz) {
                const uint32_t gs = lo + g;
                const __m512i w0 = bc_u8_512(tbl->lo_tw8[st + 2u][gs >> (st + 3u)]);
                const __m512i w1 = bc_u8_512(tbl->lo_tw8[st + 1u][gs >> (st + 2u)]);
                const __m512i w2 = bc_u8_512(tbl->lo_tw8[st + 1u][(gs + 4u * eighth) >> (st + 2u)]);
                const __m512i w3 = bc_u8_512(tbl->lo_tw8[st][gs >> (st + 1u)]);
                const __m512i w4 = bc_u8_512(tbl->lo_tw8[st][(gs + 2u * eighth) >> (st + 1u)]);
                const __m512i w5 = bc_u8_512(tbl->lo_tw8[st][(gs + 4u * eighth) >> (st + 1u)]);
                const __m512i w6 = bc_u8_512(tbl->lo_tw8[st][(gs + 6u * eighth) >> (st + 1u)]);
                for (uint32_t i = 0u; i < eighth; ++i) {
                    uint8_t* p = leaf64 + static_cast<size_t>(g + i) * size_t{64u};
                    __m512i a0 = _mm512_load_si512(p + 0u * rstep);
                    __m512i a1 = _mm512_load_si512(p + 1u * rstep);
                    __m512i a2 = _mm512_load_si512(p + 2u * rstep);
                    __m512i a3 = _mm512_load_si512(p + 3u * rstep);
                    __m512i a4 = _mm512_load_si512(p + 4u * rstep);
                    __m512i a5 = _mm512_load_si512(p + 5u * rstep);
                    __m512i a6 = _mm512_load_si512(p + 6u * rstep);
                    __m512i a7 = _mm512_load_si512(p + 7u * rstep);
                    sub_r8_inv_core_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, w0, w1, w2, w3, w4, w5, w6);
                    _mm512_store_si512(p + 0u * rstep, a0);
                    _mm512_store_si512(p + 1u * rstep, a1);
                    _mm512_store_si512(p + 2u * rstep, a2);
                    _mm512_store_si512(p + 3u * rstep, a3);
                    _mm512_store_si512(p + 4u * rstep, a4);
                    _mm512_store_si512(p + 5u * rstep, a5);
                    _mm512_store_si512(p + 6u * rstep, a6);
                    _mm512_store_si512(p + 7u * rstep, a7);
                }
            }
            st += 3u;
        } else {
            const uint32_t quarter = uint32_t{1u} << st;
            const uint32_t grp_sz = quarter << 2u;
            const size_t rstep = static_cast<size_t>(quarter) * size_t{64u};
            for (uint32_t g = 0u; g < q; g += grp_sz) {
                const uint32_t gs = lo + g;
                const __m512i w02 = bc_u8_512(tbl->lo_tw8[st + 1u][gs >> (st + 2u)]);
                const __m512i w01 = bc_u8_512(tbl->lo_tw8[st][gs >> (st + 1u)]);
                const __m512i w23 = bc_u8_512(tbl->lo_tw8[st][(gs + 2u * quarter) >> (st + 1u)]);
                for (uint32_t i = 0u; i < quarter; ++i) {
                    uint8_t* p = leaf64 + static_cast<size_t>(g + i) * size_t{64u};
                    __m512i a0 = _mm512_load_si512(p + 0u * rstep);
                    __m512i a1 = _mm512_load_si512(p + 1u * rstep);
                    __m512i a2 = _mm512_load_si512(p + 2u * rstep);
                    __m512i a3 = _mm512_load_si512(p + 3u * rstep);
                    sub_r4_core_512<false, false, false, false>(a0, a1, a2, a3, w02, w01, w23);
                    _mm512_store_si512(p + 0u * rstep, a0);
                    _mm512_store_si512(p + 1u * rstep, a1);
                    _mm512_store_si512(p + 2u * rstep, a2);
                    _mm512_store_si512(p + 3u * rstep, a3);
                }
            }
            st += 2u;
        }
    }
}

template <bool UseVp>
CHEETAH_NOINLINE void avx512_encode_s64_range_impl(
    const uint8_t* const* u8_ptrs,
    const void* const* vp_ptrs,
    size_t data_base_off,
    uint32_t bulk_k,
    size_t bi_begin,
    size_t bi_end,
    uint8_t* __restrict acc64_out,
    uint8_t* __restrict scratch_8k,
    const R2B32S64DeferredTables* __restrict tbl,
    uint32_t pf_dist) noexcept {
    const uint32_t t_dim = tbl->t_dim;
    const uint32_t T = tbl->T;
    const size_t slab64 = static_cast<size_t>(T) * size_t{64u};
    uint8_t* const leaf64 = scratch_8k;
    uint8_t* const hi64 = scratch_8k + slab64;
    alignas(64) uint8_t acc_coset16[64u * 64u];

    auto load_ptr = [&](size_t idx) noexcept -> const uint8_t* {
        if constexpr (UseVp) {
            return static_cast<const uint8_t*>(vp_ptrs[idx]) + data_base_off;
        } else {
            return u8_ptrs[idx] + data_base_off;
        }
    };

    const size_t end_shards = bi_end * static_cast<size_t>(T);
    const size_t k_limit = (end_shards < static_cast<size_t>(bulk_k))
                               ? end_shards
                               : static_cast<size_t>(bulk_k);
    bool acc_init = false;

    for (size_t bi32 = bi_begin; bi32 < bi_end; ) {
        const uint32_t cur_hi32 = static_cast<uint32_t>(((bi32 + size_t{1u}) * T) >> 16u);
        size_t bi32_end = bi32 + size_t{1u};
        while (bi32_end < bi_end &&
               static_cast<uint32_t>(((bi32_end + size_t{1u}) * T) >> 16u) == cur_hi32) {
            ++bi32_end;
        }

        bool coset16_init = false;
        for (size_t bi16 = bi32; bi16 < bi32_end; ) {
            const uint32_t cur_hi = static_cast<uint32_t>(((bi16 + size_t{1u}) * T) >> 8u);
            const uint32_t cur_hi16 = cur_hi & 0xFFu;
            size_t bi16_end = bi16 + size_t{1u};
            while (bi16_end < bi32_end &&
                   static_cast<uint32_t>(((bi16_end + size_t{1u}) * T) >> 8u) == cur_hi) {
                ++bi16_end;
            }

            bool hi_init = false;
            for (size_t b = bi16; b < bi16_end; ++b) {
                const size_t pos = b * static_cast<size_t>(T);
                const uint32_t rem_k = (pos < static_cast<size_t>(bulk_k))
                                           ? static_cast<uint32_t>(static_cast<size_t>(bulk_k) - pos)
                                           : 0u;
                const uint32_t take = (rem_k < T) ? rem_k : T;
                const uint32_t lo = static_cast<uint32_t>((b + size_t{1u}) * T) & 0xFFu;

                if (t_dim == 6u && take == 64u) {
                    // Hot 16.7M+64 fastpath: direct Radix-8 ZMM ingress (st=0..2) -> leaf64 (4 KiB)
                    // followed by fused Radix-8 (st=3..5) directly into hi64 (4 KiB)!
                    for (uint32_t g = 0u; g < 64u; g += 8u) {
                        if (pf_dist > 0u) {
                            const size_t pf_base = pos + static_cast<size_t>(g) + static_cast<size_t>(pf_dist);
                            if (pf_base + size_t{8u} <= k_limit) {
                                _mm_prefetch(reinterpret_cast<const char*>(load_ptr(pf_base + 0u)), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(load_ptr(pf_base + 1u)), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(load_ptr(pf_base + 2u)), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(load_ptr(pf_base + 3u)), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(load_ptr(pf_base + 4u)), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(load_ptr(pf_base + 5u)), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(load_ptr(pf_base + 6u)), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(load_ptr(pf_base + 7u)), _MM_HINT_T0);
                            }
                        }
                        const size_t p0 = pos + static_cast<size_t>(g);
                        __m512i a0 = _mm512_loadu_si512(load_ptr(p0 + 0u));
                        __m512i a1 = _mm512_loadu_si512(load_ptr(p0 + 1u));
                        __m512i a2 = _mm512_loadu_si512(load_ptr(p0 + 2u));
                        __m512i a3 = _mm512_loadu_si512(load_ptr(p0 + 3u));
                        __m512i a4 = _mm512_loadu_si512(load_ptr(p0 + 4u));
                        __m512i a5 = _mm512_loadu_si512(load_ptr(p0 + 5u));
                        __m512i a6 = _mm512_loadu_si512(load_ptr(p0 + 6u));
                        __m512i a7 = _mm512_loadu_si512(load_ptr(p0 + 7u));
                        const uint32_t gs = lo + g;
                        const __m512i w0 = bc_u8_512(tbl->lo_tw8[2][gs >> 3u]);
                        const __m512i w1 = bc_u8_512(tbl->lo_tw8[1][gs >> 2u]);
                        const __m512i w2 = bc_u8_512(tbl->lo_tw8[1][(gs + 4u) >> 2u]);
                        const __m512i w3 = bc_u8_512(tbl->lo_tw8[0][gs >> 1u]);
                        const __m512i w4 = bc_u8_512(tbl->lo_tw8[0][(gs + 2u) >> 1u]);
                        const __m512i w5 = bc_u8_512(tbl->lo_tw8[0][(gs + 4u) >> 1u]);
                        const __m512i w6 = bc_u8_512(tbl->lo_tw8[0][(gs + 6u) >> 1u]);
                        sub_r8_inv_core_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, w0, w1, w2, w3, w4, w5, w6);
                        uint8_t* lp = leaf64 + static_cast<size_t>(g) * size_t{64u};
                        _mm512_store_si512(lp + 0u * 64u, a0);
                        _mm512_store_si512(lp + 1u * 64u, a1);
                        _mm512_store_si512(lp + 2u * 64u, a2);
                        _mm512_store_si512(lp + 3u * 64u, a3);
                        _mm512_store_si512(lp + 4u * 64u, a4);
                        _mm512_store_si512(lp + 5u * 64u, a5);
                        _mm512_store_si512(lp + 6u * 64u, a6);
                        _mm512_store_si512(lp + 7u * 64u, a7);
                    }
                    const __m512i w0 = bc_u8_512(tbl->lo_tw8[5][lo >> 6u]);
                    const __m512i w1 = bc_u8_512(tbl->lo_tw8[4][lo >> 5u]);
                    const __m512i w2 = bc_u8_512(tbl->lo_tw8[4][(lo + 32u) >> 5u]);
                    const __m512i w3 = bc_u8_512(tbl->lo_tw8[3][lo >> 4u]);
                    const __m512i w4 = bc_u8_512(tbl->lo_tw8[3][(lo + 16u) >> 4u]);
                    const __m512i w5 = bc_u8_512(tbl->lo_tw8[3][(lo + 32u) >> 4u]);
                    const __m512i w6 = bc_u8_512(tbl->lo_tw8[3][(lo + 48u) >> 4u]);
                    if (!hi_init) {
                        for (uint32_t i = 0u; i < 8u; ++i) {
                            const uint8_t* sp = leaf64 + static_cast<size_t>(i) * size_t{64u};
                            __m512i a0 = _mm512_load_si512(sp + 0u * 512u);
                            __m512i a1 = _mm512_load_si512(sp + 1u * 512u);
                            __m512i a2 = _mm512_load_si512(sp + 2u * 512u);
                            __m512i a3 = _mm512_load_si512(sp + 3u * 512u);
                            __m512i a4 = _mm512_load_si512(sp + 4u * 512u);
                            __m512i a5 = _mm512_load_si512(sp + 5u * 512u);
                            __m512i a6 = _mm512_load_si512(sp + 6u * 512u);
                            __m512i a7 = _mm512_load_si512(sp + 7u * 512u);
                            sub_r8_inv_core_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, w0, w1, w2, w3, w4, w5, w6);
                            uint8_t* dp = hi64 + static_cast<size_t>(i) * size_t{64u};
                            _mm512_store_si512(dp + 0u * 512u, a0);
                            _mm512_store_si512(dp + 1u * 512u, a1);
                            _mm512_store_si512(dp + 2u * 512u, a2);
                            _mm512_store_si512(dp + 3u * 512u, a3);
                            _mm512_store_si512(dp + 4u * 512u, a4);
                            _mm512_store_si512(dp + 5u * 512u, a5);
                            _mm512_store_si512(dp + 6u * 512u, a6);
                            _mm512_store_si512(dp + 7u * 512u, a7);
                        }
                        hi_init = true;
                    } else {
                        for (uint32_t i = 0u; i < 8u; ++i) {
                            const uint8_t* sp = leaf64 + static_cast<size_t>(i) * size_t{64u};
                            __m512i a0 = _mm512_load_si512(sp + 0u * 512u);
                            __m512i a1 = _mm512_load_si512(sp + 1u * 512u);
                            __m512i a2 = _mm512_load_si512(sp + 2u * 512u);
                            __m512i a3 = _mm512_load_si512(sp + 3u * 512u);
                            __m512i a4 = _mm512_load_si512(sp + 4u * 512u);
                            __m512i a5 = _mm512_load_si512(sp + 5u * 512u);
                            __m512i a6 = _mm512_load_si512(sp + 6u * 512u);
                            __m512i a7 = _mm512_load_si512(sp + 7u * 512u);
                            sub_r8_inv_core_512<false>(a0, a1, a2, a3, a4, a5, a6, a7, w0, w1, w2, w3, w4, w5, w6);
                            uint8_t* dp = hi64 + static_cast<size_t>(i) * size_t{64u};
                            _mm512_store_si512(dp + 0u * 512u, _mm512_xor_si512(_mm512_load_si512(dp + 0u * 512u), a0));
                            _mm512_store_si512(dp + 1u * 512u, _mm512_xor_si512(_mm512_load_si512(dp + 1u * 512u), a1));
                            _mm512_store_si512(dp + 2u * 512u, _mm512_xor_si512(_mm512_load_si512(dp + 2u * 512u), a2));
                            _mm512_store_si512(dp + 3u * 512u, _mm512_xor_si512(_mm512_load_si512(dp + 3u * 512u), a3));
                            _mm512_store_si512(dp + 4u * 512u, _mm512_xor_si512(_mm512_load_si512(dp + 4u * 512u), a4));
                            _mm512_store_si512(dp + 5u * 512u, _mm512_xor_si512(_mm512_load_si512(dp + 5u * 512u), a5));
                            _mm512_store_si512(dp + 6u * 512u, _mm512_xor_si512(_mm512_load_si512(dp + 6u * 512u), a6));
                            _mm512_store_si512(dp + 7u * 512u, _mm512_xor_si512(_mm512_load_si512(dp + 7u * 512u), a7));
                        }
                    }
                } else {
                    for (uint32_t i = 0u; i < take; ++i) {
                        _mm512_store_si512(leaf64 + static_cast<size_t>(i) * size_t{64u},
                                           _mm512_loadu_si512(load_ptr(pos + static_cast<size_t>(i))));
                    }
                    if (take < T) {
                        const __m512i z = _mm512_setzero_si512();
                        for (uint32_t i = take; i < T; ++i) {
                            _mm512_store_si512(leaf64 + static_cast<size_t>(i) * size_t{64u}, z);
                        }
                    }
                    apply_gf8_s64_generic_512(leaf64, t_dim, lo, tbl);
                    if (!hi_init) {
                        for (size_t off = 0u; off < slab64; off += 64u) {
                            _mm512_store_si512(hi64 + off, _mm512_load_si512(leaf64 + off));
                        }
                        hi_init = true;
                    } else {
                        for (size_t off = 0u; off < slab64; off += 64u) {
                            _mm512_store_si512(
                                hi64 + off,
                                _mm512_xor_si512(_mm512_load_si512(hi64 + off), _mm512_load_si512(leaf64 + off)));
                        }
                    }
                }
            }

            if (hi_init) {
                if (cur_hi16 != 0u) {
                    apply_shear16_packed64_512(hi64, t_dim, cur_hi16, tbl);
                }
                if (!coset16_init) {
                    for (size_t off = 0u; off < slab64; off += 64u) {
                        _mm512_store_si512(acc_coset16 + off, _mm512_load_si512(hi64 + off));
                    }
                    coset16_init = true;
                } else {
                    for (size_t off = 0u; off < slab64; off += 64u) {
                        _mm512_store_si512(
                            acc_coset16 + off,
                            _mm512_xor_si512(_mm512_load_si512(acc_coset16 + off),
                                             _mm512_load_si512(hi64 + off)));
                    }
                }
            }
            bi16 = bi16_end;
        }

        if (coset16_init) {
            if (cur_hi32 != 0u) {
                apply_shear32_packed64_512(acc_coset16, t_dim, cur_hi32, tbl);
            }
            if (!acc_init) {
                for (size_t off = 0u; off < slab64; off += 64u) {
                    _mm512_storeu_si512(acc64_out + off, _mm512_load_si512(acc_coset16 + off));
                }
                acc_init = true;
            } else {
                for (size_t off = 0u; off < slab64; off += 64u) {
                    _mm512_storeu_si512(
                        acc64_out + off,
                        _mm512_xor_si512(_mm512_loadu_si512(acc64_out + off),
                                         _mm512_load_si512(acc_coset16 + off)));
                }
            }
        }
        bi32 = bi32_end;
    }

    if (!acc_init) {
        std::memset(acc64_out, 0, slab64);
    }
}

void avx512_encode_s64_range(const uint8_t* const* u8_ptrs,
                             const void* const* vp_ptrs,
                             size_t data_base_off,
                             uint32_t bulk_k,
                             size_t bi_begin,
                             size_t bi_end,
                             uint8_t* __restrict acc64_out,
                             uint8_t* __restrict scratch_8k, const R2B32S64DeferredTables* __restrict tbl,
                             uint32_t pf_dist) noexcept {
    if (u8_ptrs != nullptr) {
        avx512_encode_s64_range_impl<false>(
            u8_ptrs, nullptr, data_base_off, bulk_k, bi_begin, bi_end, acc64_out, scratch_8k, tbl, pf_dist);
    } else {
        avx512_encode_s64_range_impl<true>(
            nullptr, vp_ptrs, data_base_off, bulk_k, bi_begin, bi_end, acc64_out, scratch_8k, tbl, pf_dist);
    }
}

static constexpr R2B32KernelTable kR2B32Avx512GfniTable = {
    "AVX512_GFNI",
    &avx512_copy_mem,
    &avx512_store_mem_nt,
    &avx512_xor_mem,
    &avx512_sfence,
    &avx512_sub_r8_fwd,
    &avx512_sub_r8_inv,
    &avx512_sub_r8_fwd_oop,
    &avx512_sub_r8_inv_xor_acc,
    &avx512_sub_r4_fwd,
    &avx512_sub_r4_inv,
    &avx512_sub_r4_inv_xor_acc,
    &avx512_tower16_r4_fwd,
    &avx512_tower16_r4_inv,
    &avx512_tower16_r4_inv_xor_acc,
    &avx512_tower16_r4_f4_fwd,
    &avx512_tower16_r4_f4_inv,
    &avx512_tower16_r2_fwd,
    &avx512_tower16_r2_inv,
    &avx512_tower16_r2_fwd_lo_only,
    &avx512_tower16_r2_inv_zero_hi,
    &avx512_tower16_r2_fwd_oop,
    &avx512_tower16_r2_inv_xor_acc,
    &avx512_tower32_scale,
    &avx512_tower32_scale_xor,
    &avx512_tower32_xor_scale_inplace,
    &avx512_tower32_r2_fwd,
    &avx512_tower32_r2_inv,
    &avx512_tower32_r2_fwd_lo_only,
    &avx512_tower32_r2_inv_zero_hi,
    &avx512_tower32_r2_fwd_oop,
    &avx512_tower32_r2_inv_xor_acc,
    &avx512_bary32_accum_1,
    &avx512_bary32_accum_2,
    &avx512_bary32_accum_3,
    &avx512_bary32_accum_4,
    &avx512_formal_deriv_cantor_range,
    &avx512_formal_deriv_cantor_row,
    &kR2B32LocatorOpsAvx512Gfni,
    true,
    &avx512_bary32_accum_1_gf16sub,
    &avx512_bary32_accum_2_gf16sub,
    &avx512_bary32_accum_3_gf16sub,
    &avx512_bary32_accum_4_gf16sub,
    &avx512_bary32_accum_many,
    nullptr,
    &avx512_bary32_accum_toom7_precomp,
    &avx512_bary32_accum_sub16_precomp,
    nullptr,
    nullptr,
    nullptr,
    &avx512_encode_s64_range,
};

}  // namespace

const R2B32KernelTable& r2b32_kernels_avx512_gfni() noexcept {
    return kR2B32Avx512GfniTable;
}

}  // namespace cheetah_core::r2b32

#endif  // defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))
