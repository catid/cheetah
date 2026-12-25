#include <cassert>
// Strictly pure-POD 512-bit AVX-512F/BW/VL + GFNI leaf kernels for Regime 0
// (Direct Matrix / RAID-5 / RAID-6).
// ZERO STL containers/templates -> ZERO COMDAT symbol poisoning across baseline TUs.

#if defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))

#if (defined(__GNUC__) || defined(__clang__)) && defined(__ELF__)
#if !defined(_MSC_VER)
__asm__(".pushsection .text\n\t.balign 4096\n\t.popsection");
#endif
#endif

#include "regime0_kernels_gfni.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"

namespace cheetah_core::r0_avx512_gfni {

namespace {

constexpr uint32_t kSourceBatch = 32u;

#if defined(__clang__)
#define CHEETAH_UNROLL_FULL _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__)
#define CHEETAH_UNROLL_FULL _Pragma("GCC unroll 16")
#else
#define CHEETAH_UNROLL_FULL
#endif

inline size_t min_sz(size_t a, size_t b) noexcept { return (a < b) ? a : b; }
inline uint32_t min_u32(uint32_t a, uint32_t b) noexcept { return (a < b) ? a : b; }

// Detect >= 16 KiB L1d/L2 power-of-two set-aliasing across source pointers (e.g. 64 KiB pitch).
static CHEETAH_FORCE_INLINE bool matmul_ptrs_l2_aliased(const uint8_t* p0,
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

// Detect >= 64 KiB L2 way-stride set-aliasing across source pointers (1 MiB 16-way L2 = 64 KiB/way).
static CHEETAH_FORCE_INLINE bool matmul_ptrs_l2_64k_aliased(const uint8_t* p0,
                                                            const uint8_t* p1,
                                                            const uint8_t* p2,
                                                            const uint8_t* p3) noexcept {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(p0);
    const uintptr_t a1 = reinterpret_cast<uintptr_t>(p1);
    const uintptr_t a2 = reinterpret_cast<uintptr_t>(p2);
    const uintptr_t a3 = reinterpret_cast<uintptr_t>(p3);
    const uint32_t c01 = (((a0 ^ a1) & uintptr_t{0xFFC0u}) == 0u) ? 1u : 0u;
    const uint32_t c12 = (((a1 ^ a2) & uintptr_t{0xFFC0u}) == 0u) ? 1u : 0u;
    const uint32_t c23 = (((a2 ^ a3) & uintptr_t{0xFFC0u}) == 0u) ? 1u : 0u;
    return (c01 + c12 + c23) >= 2u;
}

static CHEETAH_FORCE_INLINE void pack_panel_bytes_512(uint8_t* __restrict dst,
                                                      const uint8_t* __restrict src,
                                                      size_t len) noexcept {
    size_t pos = 0;
    for (; pos + 256u <= len; pos += 256u) {
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
        const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 64));
        const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 128));
        const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos + 192));
        _mm512_store_si512(reinterpret_cast<__m512i*>(dst + pos), v0);
        _mm512_store_si512(reinterpret_cast<__m512i*>(dst + pos + 64), v1);
        _mm512_store_si512(reinterpret_cast<__m512i*>(dst + pos + 128), v2);
        _mm512_store_si512(reinterpret_cast<__m512i*>(dst + pos + 192), v3);
    }
    for (; pos + 64u <= len; pos += 64u) {
        _mm512_store_si512(reinterpret_cast<__m512i*>(dst + pos),
                           _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos)));
    }
    if (pos < len) std::memcpy(dst + pos, src + pos, len - pos);
}

static CHEETAH_FORCE_INLINE __m512i zmm_broadcast_u8(uint8_t c) noexcept {
    return gf256_mulmat_512(c);
}

static CHEETAH_FORCE_INLINE __m256i ymm_broadcast_u8(uint8_t c) noexcept {
    return gf256_mulmat_256(c);
}

static CHEETAH_FORCE_INLINE __m512i zmm_xor3(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi32(a, b, c, 0x96);
}

static CHEETAH_FORCE_INLINE __m256i ymm_xor3(__m256i a, __m256i b, __m256i c) noexcept {
    return _mm256_ternarylogic_epi32(a, b, c, 0x96);
}

template <int Rows, bool Row0Ones>
CHEETAH_NOINLINE void gf256_matmul_tile_32B_ymm(uint8_t* const* __restrict dsts,
                                                const uint8_t* const* __restrict srcs,
                                                const uint8_t* __restrict col_mat,
                                                uint32_t num_src,
                                                size_t offset,
                                                size_t len,
                                                bool first_batch,
                                                bool col0_is_ones) noexcept {
    static_assert(Rows >= 1 && Rows <= 16, "Keep <= 16 EVEX YMM accumulators for zero spills");
    const bool preload_src0 = (col0_is_ones && first_batch);
    const uint32_t j_start = preload_src0 ? 1u : 0u;
    for (size_t pos = 0; pos + 32 <= len; pos += 32) {
        const size_t cur = offset + pos;
        __m256i acc[Rows];
        if (preload_src0) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + cur));
            for (int r = 0; r < Rows; ++r) {
                acc[r] = s0;
            }
        } else if (first_batch) {
            for (int r = 0; r < Rows; ++r) {
                acc[r] = _mm256_setzero_si256();
            }
        } else {
            for (int r = 0; r < Rows; ++r) {
                acc[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[r] + cur));
            }
        }

        const uint8_t* cm = col_mat + static_cast<size_t>(j_start) * Rows;
        uint32_t j = j_start;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (; j + 2u <= num_src; j += 2u, cm += 2 * Rows) {
            const __m256i sv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur));
            const __m256i sv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j + 1u] + cur));
            if constexpr (Row0Ones) {
                acc[0] = ymm_xor3(acc[0], sv0, sv1);
            }
            for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                const __m256i p0 = gf256_mul_m256(sv0, ymm_broadcast_u8(cm[r]));
                const __m256i p1 = gf256_mul_m256(sv1, ymm_broadcast_u8(cm[Rows + r]));
                acc[r] = ymm_xor3(acc[r], p0, p1);
            }
        }
        if (j < num_src) {
            const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur));
            if constexpr (Row0Ones) {
                acc[0] = _mm256_xor_si256(acc[0], sv);
            }
            for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                const __m256i vc = ymm_broadcast_u8(cm[r]);
                acc[r] = _mm256_xor_si256(acc[r], gf256_mul_m256(sv, vc));
            }
        }
        for (int r = 0; r < Rows; ++r) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[r] + cur), acc[r]);
        }
    }
}

template <int Rows, bool Row0Ones, bool NtStore = false>
CHEETAH_NOINLINE void gf256_matmul_tile_64B(uint8_t* const* __restrict dsts,
                                            const uint8_t* const* __restrict srcs,
                                            const uint8_t* __restrict col_mat,
                                            uint32_t num_src,
                                            size_t offset,
                                            size_t len,
                                            bool first_batch,
                                            bool col0_is_ones) noexcept {
    static_assert(Rows >= 1 && Rows <= 16, "Keep <= 16 ZMM accumulators for zero spills");
    const bool preload_src0 = (col0_is_ones && first_batch);
    const uint32_t j_start = preload_src0 ? 1u : 0u;
    size_t pos = 0;

    for (; pos + 64 <= len; pos += 64) {
        const size_t cur = offset + pos;
        __m512i acc[Rows];
        if (preload_src0) {
            const __m512i s0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[0] + cur));
            CHEETAH_UNROLL_FULL
            for (int r = 0; r < Rows; ++r) {
                acc[r] = s0;
            }
        } else if (first_batch) {
            CHEETAH_UNROLL_FULL
            for (int r = 0; r < Rows; ++r) {
                acc[r] = _mm512_setzero_si512();
            }
        } else {
            CHEETAH_UNROLL_FULL
            for (int r = 0; r < Rows; ++r) {
                acc[r] = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dsts[r] + cur));
            }
        }

        const uint8_t* cm = col_mat + static_cast<size_t>(j_start) * Rows;
        uint32_t j = j_start;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (; j + 2u <= num_src; j += 2u, cm += 2 * Rows) {
            const __m512i sv0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j] + cur));
            const __m512i sv1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j + 1u] + cur));
            if constexpr (Row0Ones) {
                acc[0] = zmm_xor3(acc[0], sv0, sv1);
            }
            CHEETAH_UNROLL_FULL
            for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                const __m512i p0 = gf256_mul_m512(sv0, zmm_broadcast_u8(cm[r]));
                const __m512i p1 = gf256_mul_m512(sv1, zmm_broadcast_u8(cm[Rows + r]));
                acc[r] = zmm_xor3(acc[r], p0, p1);
            }
        }
        if (j < num_src) {
            const __m512i sv = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j] + cur));
            if constexpr (Row0Ones) {
                acc[0] = _mm512_xor_si512(acc[0], sv);
            }
            CHEETAH_UNROLL_FULL
            for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                const __m512i vc = zmm_broadcast_u8(cm[r]);
                acc[r] = _mm512_xor_si512(acc[r], gf256_mul_m512(sv, vc));
            }
        }
        CHEETAH_UNROLL_FULL
        for (int r = 0; r < Rows; ++r) {
            if constexpr (NtStore) {
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dsts[r] + cur), acc[r]);
            } else {
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dsts[r] + cur), acc[r]);
            }
        }
    }

    if (pos + 32 <= len) {
        gf256_matmul_tile_32B_ymm<Rows, Row0Ones>(
            dsts, srcs, col_mat, num_src, offset + pos, len - pos, first_batch, col0_is_ones);
    }
}

template <int Rows, int Vecs, bool Row0Ones, bool NtStore = false, bool PrefetchSrc = NtStore>
CHEETAH_NOINLINE void gf256_matmul_tile_wide(uint8_t* const* __restrict dsts,
                                             const uint8_t* const* __restrict srcs,
                                             const uint8_t* __restrict col_mat,
                                             uint32_t num_src,
                                             size_t offset,
                                             size_t len,
                                             bool first_batch,
                                             bool col0_is_ones) noexcept {
    static_assert(Rows * Vecs <= 16, "Keep <= 16 ZMM accumulators for zero spills");
    constexpr size_t kStep = static_cast<size_t>(Vecs) * 64u;
    const bool preload_src0 = (col0_is_ones && first_batch);
    const uint32_t j_start = preload_src0 ? 1u : 0u;
    size_t pos = 0;

    for (; pos + kStep <= len; pos += kStep) {
        const size_t cur = offset + pos;
        __m512i acc[Rows][Vecs];
        if (preload_src0) {
            const uint8_t* s0 = srcs[0] + cur;
            if constexpr (PrefetchSrc) {
                constexpr size_t kPfDist = (kStep < size_t{256u}) ? size_t{512u} : (kStep * 2u);
                if (len - pos >= kPfDist + kStep) {
                    CHEETAH_UNROLL_FULL
                    for (int v = 0; v < Vecs; ++v) {
                        _mm_prefetch(
                            reinterpret_cast<const char*>(s0 + kPfDist + static_cast<size_t>(v) * 64u),
                            _MM_HINT_T0);
                    }
                }
            }
            CHEETAH_UNROLL_FULL
            for (int v = 0; v < Vecs; ++v) {
                const __m512i sv0 = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(s0 + static_cast<size_t>(v) * 64u));
                CHEETAH_UNROLL_FULL
                for (int r = 0; r < Rows; ++r) {
                    acc[r][v] = sv0;
                }
            }
        } else if (first_batch) {
            CHEETAH_UNROLL_FULL
            for (int r = 0; r < Rows; ++r) {
                CHEETAH_UNROLL_FULL
                for (int v = 0; v < Vecs; ++v) {
                    acc[r][v] = _mm512_setzero_si512();
                }
            }
        } else {
            CHEETAH_UNROLL_FULL
            for (int r = 0; r < Rows; ++r) {
                CHEETAH_UNROLL_FULL
                for (int v = 0; v < Vecs; ++v) {
                    acc[r][v] = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(
                        dsts[r] + cur + static_cast<size_t>(v) * 64u));
                }
            }
        }

        const uint8_t* cm = col_mat + static_cast<size_t>(j_start) * Rows;
        uint32_t j = j_start;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; j + 2u <= num_src; j += 2u, cm += 2 * Rows) {
            const uint8_t* sa = srcs[j] + cur;
            const uint8_t* sb = srcs[j + 1u] + cur;
            if constexpr (PrefetchSrc) {
                constexpr size_t kPfDist = (kStep < size_t{256u}) ? size_t{512u} : (kStep * 2u);
                if (len - pos >= kPfDist + kStep) {
                    CHEETAH_UNROLL_FULL
                    for (int v = 0; v < Vecs; ++v) {
                        _mm_prefetch(reinterpret_cast<const char*>(sa + kPfDist + static_cast<size_t>(v) * 64u),
                                     _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(sb + kPfDist + static_cast<size_t>(v) * 64u),
                                     _MM_HINT_T0);
                    }
                }
            }
            __m512i sva[Vecs];
            __m512i svb[Vecs];
            CHEETAH_UNROLL_FULL
            for (int v = 0; v < Vecs; ++v) {
                sva[v] = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(sa + static_cast<size_t>(v) * 64u));
                svb[v] = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(sb + static_cast<size_t>(v) * 64u));
            }
            if constexpr (Row0Ones) {
                CHEETAH_UNROLL_FULL
                for (int v = 0; v < Vecs; ++v) {
                    acc[0][v] = zmm_xor3(acc[0][v], sva[v], svb[v]);
                }
            }
            CHEETAH_UNROLL_FULL
            for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                const __m512i vca = zmm_broadcast_u8(cm[r]);
                const __m512i vcb = zmm_broadcast_u8(cm[Rows + r]);
                CHEETAH_UNROLL_FULL
                for (int v = 0; v < Vecs; ++v) {
                    const __m512i pa = gf256_mul_m512(sva[v], vca);
                    const __m512i pb = gf256_mul_m512(svb[v], vcb);
                    acc[r][v] = zmm_xor3(acc[r][v], pa, pb);
                }
            }
        }
        if (j < num_src) {
            const uint8_t* sj = srcs[j] + cur;
            if constexpr (PrefetchSrc) {
                constexpr size_t kPfDist = (kStep < size_t{256u}) ? size_t{512u} : (kStep * 2u);
                if (len - pos >= kPfDist + kStep) {
                    CHEETAH_UNROLL_FULL
                    for (int v = 0; v < Vecs; ++v) {
                        _mm_prefetch(
                            reinterpret_cast<const char*>(sj + kPfDist + static_cast<size_t>(v) * 64u),
                            _MM_HINT_T0);
                    }
                }
            }
            __m512i sv[Vecs];
            CHEETAH_UNROLL_FULL
            for (int v = 0; v < Vecs; ++v) {
                sv[v] = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(sj + static_cast<size_t>(v) * 64u));
            }
            if constexpr (Row0Ones) {
                CHEETAH_UNROLL_FULL
                for (int v = 0; v < Vecs; ++v) {
                    acc[0][v] = _mm512_xor_si512(acc[0][v], sv[v]);
                }
            }
            CHEETAH_UNROLL_FULL
            for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                const __m512i vc = zmm_broadcast_u8(cm[r]);
                CHEETAH_UNROLL_FULL
                for (int v = 0; v < Vecs; ++v) {
                    acc[r][v] = _mm512_xor_si512(acc[r][v], gf256_mul_m512(sv[v], vc));
                }
            }
        }

        CHEETAH_UNROLL_FULL
        for (int r = 0; r < Rows; ++r) {
            CHEETAH_UNROLL_FULL
            for (int v = 0; v < Vecs; ++v) {
                if constexpr (NtStore) {
                    _mm512_stream_si512(
                        reinterpret_cast<__m512i*>(dsts[r] + cur + static_cast<size_t>(v) * 64u),
                        acc[r][v]);
                } else {
                    _mm512_storeu_si512(
                        reinterpret_cast<__m512i*>(dsts[r] + cur + static_cast<size_t>(v) * 64u),
                        acc[r][v]);
                }
            }
        }
    }

    // Dedicated single-pass 128B (2-ZMM) remainder for Vecs == 4 (e.g. S=1408 = 5*256 + 128):
    // tail-calls tile_wide<Rows, 2> with the full remaining length (which in turn tail-calls
    // tile_64B if >= 64B remain), keeping BOTH functions at literal 0 ZMM spills!
    if constexpr (Vecs == 4) {
        if (pos + 128u <= len) {
            gf256_matmul_tile_wide<Rows, 2, Row0Ones, NtStore, PrefetchSrc>(
                dsts, srcs, col_mat, num_src, offset + pos, len - pos, first_batch, col0_is_ones);
            return;
        }
    }

    if (pos < len) {
        gf256_matmul_tile_64B<Rows, Row0Ones, NtStore>(
            dsts, srcs, col_mat, num_src, offset + pos, len - pos, first_batch, col0_is_ones);
    }
}

// Dedicated zero-array 4-row AVX-512+GFNI 1-pass encode kernel (Row0Ones && Col0Ones).
// Scalar __m512i accumulators + r-outer/v-inner schedule guarantee 0 stack-protector canary,
// 0 dynamic stack realignment, 0 ZMM/YMM spills, and single-frame inline 128B + 64B remainders!
CHEETAH_NOINLINE void gf256_encode_4row_1pass_512(uint8_t* const* __restrict dsts,
                                                  const uint8_t* const* __restrict srcs,
                                                  const uint8_t* __restrict col_mat,
                                                  uint32_t num_src,
                                                  size_t offset,
                                                  size_t len) noexcept {
    const size_t end = offset + len;
    size_t cur = offset;
    if (num_src < 2u) [[unlikely]] {
        const size_t full64 = len & ~size_t{63u};
        if (full64 > 0u) {
            gf256_matmul_tile_wide<4, 4, true, false, false>(
                dsts, srcs, col_mat, num_src, offset, full64, true, true);
            cur += full64;
        }
        if (cur < end) {
            const size_t vec32 = (end - cur) & ~size_t{31u};
            if (vec32 > 0u) {
                gf256_matmul_tile_32B_ymm<4, true>(
                    dsts, srcs, col_mat, num_src, cur, vec32, true, true);
                cur += vec32;
            }
            for (; cur < end; ++cur) {
                for (int r = 0; r < 4; ++r) {
                    uint8_t a = 0u;
                    for (uint32_t j = 0u; j < num_src; ++j) {
                        a ^= gf256_mul(col_mat[static_cast<size_t>(j) * 4u + r], srcs[j][cur]);
                    }
                    dsts[r][cur] = a;
                }
            }
        }
        return;
    }

    for (; cur + 256u <= end; cur += 256u) {
        const uint8_t* s0 = srcs[0] + cur;
        const uint8_t* s1 = srcs[1] + cur;
        __m512i a00, a01, a02, a03;
        __m512i a10, a11, a12, a13;
        __m512i a20, a21, a22, a23;
        __m512i a30, a31, a32, a33;
        {
            const __m512i u0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0));
            const __m512i u1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + 64u));
            const __m512i u2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + 128u));
            const __m512i u3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + 192u));
            const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1));
            const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1 + 64u));
            const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1 + 128u));
            const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1 + 192u));

            a00 = _mm512_xor_si512(u0, v0);
            a01 = _mm512_xor_si512(u1, v1);
            a02 = _mm512_xor_si512(u2, v2);
            a03 = _mm512_xor_si512(u3, v3);

            const __m512i c1 = zmm_broadcast_u8(col_mat[5]);
            a10 = _mm512_xor_si512(u0, gf256_mul_m512(v0, c1));
            a11 = _mm512_xor_si512(u1, gf256_mul_m512(v1, c1));
            a12 = _mm512_xor_si512(u2, gf256_mul_m512(v2, c1));
            a13 = _mm512_xor_si512(u3, gf256_mul_m512(v3, c1));

            const __m512i c2 = zmm_broadcast_u8(col_mat[6]);
            a20 = _mm512_xor_si512(u0, gf256_mul_m512(v0, c2));
            a21 = _mm512_xor_si512(u1, gf256_mul_m512(v1, c2));
            a22 = _mm512_xor_si512(u2, gf256_mul_m512(v2, c2));
            a23 = _mm512_xor_si512(u3, gf256_mul_m512(v3, c2));

            const __m512i c3 = zmm_broadcast_u8(col_mat[7]);
            a30 = _mm512_xor_si512(u0, gf256_mul_m512(v0, c3));
            a31 = _mm512_xor_si512(u1, gf256_mul_m512(v1, c3));
            a32 = _mm512_xor_si512(u2, gf256_mul_m512(v2, c3));
            a33 = _mm512_xor_si512(u3, gf256_mul_m512(v3, c3));
        }

        const uint8_t* cm = col_mat + 8u;
        uint32_t j = 2u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; j + 2u <= num_src; j += 2u, cm += 8u) {
            const uint8_t* sa = srcs[j] + cur;
            const uint8_t* sb = srcs[j + 1u] + cur;
            const __m512i xa0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sa));
            const __m512i xb0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sb));
            const __m512i xa1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sa + 64u));
            const __m512i xb1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sb + 64u));
            const __m512i xa2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sa + 128u));
            const __m512i xb2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sb + 128u));
            const __m512i xa3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sa + 192u));
            const __m512i xb3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sb + 192u));

            a00 = zmm_xor3(a00, xa0, xb0);
            a01 = zmm_xor3(a01, xa1, xb1);
            a02 = zmm_xor3(a02, xa2, xb2);
            a03 = zmm_xor3(a03, xa3, xb3);

            {
                const __m512i vca = zmm_broadcast_u8(cm[1]);
                const __m512i vcb = zmm_broadcast_u8(cm[5]);
                a10 = zmm_xor3(a10, gf256_mul_m512(xa0, vca), gf256_mul_m512(xb0, vcb));
                a11 = zmm_xor3(a11, gf256_mul_m512(xa1, vca), gf256_mul_m512(xb1, vcb));
                a12 = zmm_xor3(a12, gf256_mul_m512(xa2, vca), gf256_mul_m512(xb2, vcb));
                a13 = zmm_xor3(a13, gf256_mul_m512(xa3, vca), gf256_mul_m512(xb3, vcb));
            }
            {
                const __m512i vca = zmm_broadcast_u8(cm[2]);
                const __m512i vcb = zmm_broadcast_u8(cm[6]);
                a20 = zmm_xor3(a20, gf256_mul_m512(xa0, vca), gf256_mul_m512(xb0, vcb));
                a21 = zmm_xor3(a21, gf256_mul_m512(xa1, vca), gf256_mul_m512(xb1, vcb));
                a22 = zmm_xor3(a22, gf256_mul_m512(xa2, vca), gf256_mul_m512(xb2, vcb));
                a23 = zmm_xor3(a23, gf256_mul_m512(xa3, vca), gf256_mul_m512(xb3, vcb));
            }
            {
                const __m512i vca = zmm_broadcast_u8(cm[3]);
                const __m512i vcb = zmm_broadcast_u8(cm[7]);
                a30 = zmm_xor3(a30, gf256_mul_m512(xa0, vca), gf256_mul_m512(xb0, vcb));
                a31 = zmm_xor3(a31, gf256_mul_m512(xa1, vca), gf256_mul_m512(xb1, vcb));
                a32 = zmm_xor3(a32, gf256_mul_m512(xa2, vca), gf256_mul_m512(xb2, vcb));
                a33 = zmm_xor3(a33, gf256_mul_m512(xa3, vca), gf256_mul_m512(xb3, vcb));
            }
        }
        if (j < num_src) {
            const uint8_t* sj = srcs[j] + cur;
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sj));
            const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sj + 64u));
            const __m512i x2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sj + 128u));
            const __m512i x3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sj + 192u));
            a00 = _mm512_xor_si512(a00, x0);
            a01 = _mm512_xor_si512(a01, x1);
            a02 = _mm512_xor_si512(a02, x2);
            a03 = _mm512_xor_si512(a03, x3);
            {
                const __m512i vc = zmm_broadcast_u8(cm[1]);
                a10 = _mm512_xor_si512(a10, gf256_mul_m512(x0, vc));
                a11 = _mm512_xor_si512(a11, gf256_mul_m512(x1, vc));
                a12 = _mm512_xor_si512(a12, gf256_mul_m512(x2, vc));
                a13 = _mm512_xor_si512(a13, gf256_mul_m512(x3, vc));
            }
            {
                const __m512i vc = zmm_broadcast_u8(cm[2]);
                a20 = _mm512_xor_si512(a20, gf256_mul_m512(x0, vc));
                a21 = _mm512_xor_si512(a21, gf256_mul_m512(x1, vc));
                a22 = _mm512_xor_si512(a22, gf256_mul_m512(x2, vc));
                a23 = _mm512_xor_si512(a23, gf256_mul_m512(x3, vc));
            }
            {
                const __m512i vc = zmm_broadcast_u8(cm[3]);
                a30 = _mm512_xor_si512(a30, gf256_mul_m512(x0, vc));
                a31 = _mm512_xor_si512(a31, gf256_mul_m512(x1, vc));
                a32 = _mm512_xor_si512(a32, gf256_mul_m512(x2, vc));
                a33 = _mm512_xor_si512(a33, gf256_mul_m512(x3, vc));
            }
        }
        uint8_t* d0 = dsts[0] + cur;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d0), a00);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d0 + 64u), a01);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d0 + 128u), a02);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d0 + 192u), a03);
        uint8_t* d1 = dsts[1] + cur;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d1), a10);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d1 + 64u), a11);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d1 + 128u), a12);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d1 + 192u), a13);
        uint8_t* d2 = dsts[2] + cur;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d2), a20);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d2 + 64u), a21);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d2 + 128u), a22);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d2 + 192u), a23);
        uint8_t* d3 = dsts[3] + cur;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d3), a30);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d3 + 64u), a31);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d3 + 128u), a32);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d3 + 192u), a33);
    }

    if (cur + 128u <= end) {
        const uint8_t* s0 = srcs[0] + cur;
        const uint8_t* s1 = srcs[1] + cur;
        const __m512i u0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0));
        const __m512i u1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + 64u));
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1));
        const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s1 + 64u));
        __m512i b00 = _mm512_xor_si512(u0, v0);
        __m512i b01 = _mm512_xor_si512(u1, v1);
        const __m512i c1 = zmm_broadcast_u8(col_mat[5]);
        __m512i b10 = _mm512_xor_si512(u0, gf256_mul_m512(v0, c1));
        __m512i b11 = _mm512_xor_si512(u1, gf256_mul_m512(v1, c1));
        const __m512i c2 = zmm_broadcast_u8(col_mat[6]);
        __m512i b20 = _mm512_xor_si512(u0, gf256_mul_m512(v0, c2));
        __m512i b21 = _mm512_xor_si512(u1, gf256_mul_m512(v1, c2));
        const __m512i c3 = zmm_broadcast_u8(col_mat[7]);
        __m512i b30 = _mm512_xor_si512(u0, gf256_mul_m512(v0, c3));
        __m512i b31 = _mm512_xor_si512(u1, gf256_mul_m512(v1, c3));

        const uint8_t* cm = col_mat + 8u;
        uint32_t j = 2u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; j + 2u <= num_src; j += 2u, cm += 8u) {
            const uint8_t* sa = srcs[j] + cur;
            const uint8_t* sb = srcs[j + 1u] + cur;
            const __m512i xa0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sa));
            const __m512i xb0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sb));
            const __m512i xa1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sa + 64u));
            const __m512i xb1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sb + 64u));
            b00 = zmm_xor3(b00, xa0, xb0);
            b01 = zmm_xor3(b01, xa1, xb1);
            {
                const __m512i vca = zmm_broadcast_u8(cm[1]);
                const __m512i vcb = zmm_broadcast_u8(cm[5]);
                b10 = zmm_xor3(b10, gf256_mul_m512(xa0, vca), gf256_mul_m512(xb0, vcb));
                b11 = zmm_xor3(b11, gf256_mul_m512(xa1, vca), gf256_mul_m512(xb1, vcb));
            }
            {
                const __m512i vca = zmm_broadcast_u8(cm[2]);
                const __m512i vcb = zmm_broadcast_u8(cm[6]);
                b20 = zmm_xor3(b20, gf256_mul_m512(xa0, vca), gf256_mul_m512(xb0, vcb));
                b21 = zmm_xor3(b21, gf256_mul_m512(xa1, vca), gf256_mul_m512(xb1, vcb));
            }
            {
                const __m512i vca = zmm_broadcast_u8(cm[3]);
                const __m512i vcb = zmm_broadcast_u8(cm[7]);
                b30 = zmm_xor3(b30, gf256_mul_m512(xa0, vca), gf256_mul_m512(xb0, vcb));
                b31 = zmm_xor3(b31, gf256_mul_m512(xa1, vca), gf256_mul_m512(xb1, vcb));
            }
        }
        if (j < num_src) {
            const uint8_t* sj = srcs[j] + cur;
            const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sj));
            const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sj + 64u));
            b00 = _mm512_xor_si512(b00, x0);
            b01 = _mm512_xor_si512(b01, x1);
            {
                const __m512i vc = zmm_broadcast_u8(cm[1]);
                b10 = _mm512_xor_si512(b10, gf256_mul_m512(x0, vc));
                b11 = _mm512_xor_si512(b11, gf256_mul_m512(x1, vc));
            }
            {
                const __m512i vc = zmm_broadcast_u8(cm[2]);
                b20 = _mm512_xor_si512(b20, gf256_mul_m512(x0, vc));
                b21 = _mm512_xor_si512(b21, gf256_mul_m512(x1, vc));
            }
            {
                const __m512i vc = zmm_broadcast_u8(cm[3]);
                b30 = _mm512_xor_si512(b30, gf256_mul_m512(x0, vc));
                b31 = _mm512_xor_si512(b31, gf256_mul_m512(x1, vc));
            }
        }
        uint8_t* d0 = dsts[0] + cur;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d0), b00);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d0 + 64u), b01);
        uint8_t* d1 = dsts[1] + cur;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d1), b10);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d1 + 64u), b11);
        uint8_t* d2 = dsts[2] + cur;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d2), b20);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d2 + 64u), b21);
        uint8_t* d3 = dsts[3] + cur;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d3), b30);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d3 + 64u), b31);
        cur += 128u;
    }

    if (cur + 64u <= end) {
        const __m512i u0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[0] + cur));
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[1] + cur));
        __m512i c0 = _mm512_xor_si512(u0, v0);
        __m512i c1 = _mm512_xor_si512(u0, gf256_mul_m512(v0, zmm_broadcast_u8(col_mat[5])));
        __m512i c2 = _mm512_xor_si512(u0, gf256_mul_m512(v0, zmm_broadcast_u8(col_mat[6])));
        __m512i c3 = _mm512_xor_si512(u0, gf256_mul_m512(v0, zmm_broadcast_u8(col_mat[7])));

        const uint8_t* cm = col_mat + 8u;
        uint32_t j = 2u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; j + 2u <= num_src; j += 2u, cm += 8u) {
            const __m512i xa = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j] + cur));
            const __m512i xb = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j + 1u] + cur));
            c0 = zmm_xor3(c0, xa, xb);
            c1 = zmm_xor3(c1, gf256_mul_m512(xa, zmm_broadcast_u8(cm[1])),
                              gf256_mul_m512(xb, zmm_broadcast_u8(cm[5])));
            c2 = zmm_xor3(c2, gf256_mul_m512(xa, zmm_broadcast_u8(cm[2])),
                              gf256_mul_m512(xb, zmm_broadcast_u8(cm[6])));
            c3 = zmm_xor3(c3, gf256_mul_m512(xa, zmm_broadcast_u8(cm[3])),
                              gf256_mul_m512(xb, zmm_broadcast_u8(cm[7])));
        }
        if (j < num_src) {
            const __m512i x = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j] + cur));
            c0 = _mm512_xor_si512(c0, x);
            c1 = _mm512_xor_si512(c1, gf256_mul_m512(x, zmm_broadcast_u8(cm[1])));
            c2 = _mm512_xor_si512(c2, gf256_mul_m512(x, zmm_broadcast_u8(cm[2])));
            c3 = _mm512_xor_si512(c3, gf256_mul_m512(x, zmm_broadcast_u8(cm[3])));
        }
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dsts[0] + cur), c0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dsts[1] + cur), c1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dsts[2] + cur), c2);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dsts[3] + cur), c3);
        cur += 64u;
    }

    if (cur < end) [[unlikely]] {
        const size_t rem = end - cur;
        const size_t vec32 = rem & ~size_t{31u};
        if (vec32 > 0u) {
            gf256_matmul_tile_32B_ymm<4, true>(
                dsts, srcs, col_mat, num_src, cur, vec32, true, true);
            cur += vec32;
        }
        for (; cur < end; ++cur) {
            for (int r = 0; r < 4; ++r) {
                uint8_t a = 0u;
                for (uint32_t j = 0u; j < num_src; ++j) {
                    a ^= gf256_mul(col_mat[static_cast<size_t>(j) * 4u + r], srcs[j][cur]);
                }
                dsts[r][cur] = a;
            }
        }
    }
}

// Single-step helper for 1-pass pretransposed AVX-512+GFNI encode (`first_batch == true`,
// `NtStore == false`). Keeping NV=4, NV=2, NV=1 in one function lets S=1408 (5*256 + 128)
// execute in a single stack frame with a single vzeroupper and 0 ZMM spills!
template <int Rows, int NV, bool Row0Ones, bool Col0Ones>
static CHEETAH_FORCE_INLINE void gf256_encode_1pass_step_512(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* __restrict col_mat,
    uint32_t num_src,
    size_t at) noexcept {
    __m512i acc[Rows][NV];
    uint32_t j = 0u;
    if constexpr (Col0Ones) {
        // Paired j = 0, 1 seed: acc[r] = D_0 ^ c_{r,1} D_1 (eliminates odd tail on even K!).
        const uint8_t* s0 = srcs[0] + at;
        const uint8_t* s1 = srcs[1] + at;
        __m512i sv0[NV];
        __m512i sv1[NV];
        CHEETAH_UNROLL_FULL
        for (int v = 0; v < NV; ++v) {
            sv0[v] = _mm512_loadu_si512(
                reinterpret_cast<const __m512i*>(s0 + static_cast<size_t>(v) * 64u));
            sv1[v] = _mm512_loadu_si512(
                reinterpret_cast<const __m512i*>(s1 + static_cast<size_t>(v) * 64u));
        }
        const uint8_t* cm1 = col_mat + Rows;
        CHEETAH_ASM_KEEP("+r"(cm1));
        CHEETAH_UNROLL_FULL
        for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
            const __m512i vc1 = zmm_broadcast_u8(cm1[r]);
            CHEETAH_UNROLL_FULL
            for (int v = 0; v < NV; ++v) {
                acc[r][v] = _mm512_xor_si512(sv0[v], gf256_mul_m512(sv1[v], vc1));
            }
        }
        if constexpr (Row0Ones) {
            CHEETAH_UNROLL_FULL
            for (int v = 0; v < NV; ++v) {
                acc[0][v] = _mm512_xor_si512(sv0[v], sv1[v]);
            }
        }
        j = 2u;
    } else {
        const uint8_t* s0 = srcs[0] + at;
        __m512i sv0[NV];
        CHEETAH_UNROLL_FULL
        for (int v = 0; v < NV; ++v) {
            sv0[v] = _mm512_loadu_si512(
                reinterpret_cast<const __m512i*>(s0 + static_cast<size_t>(v) * 64u));
        }
        if constexpr (Row0Ones) {
            CHEETAH_UNROLL_FULL
            for (int v = 0; v < NV; ++v) {
                acc[0][v] = sv0[v];
            }
        }
        const uint8_t* cm0 = col_mat;
        CHEETAH_UNROLL_FULL
        for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
            __m512i vc0 = zmm_broadcast_u8(cm0[r]);
            CHEETAH_ASM_KEEP("+v"(vc0));
            CHEETAH_UNROLL_FULL
            for (int v = 0; v < NV; ++v) {
                acc[r][v] = gf256_mul_m512(sv0[v], vc0);
            }
        }
        j = 1u;
    }

    const uint8_t* cm = col_mat + static_cast<size_t>(j) * Rows;
    if constexpr (Rows * NV < 16) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; j + 2u <= num_src; j += 2u, cm += 2 * Rows) {
            const uint8_t* const* sp = srcs;
            CHEETAH_ASM_KEEP("+r"(cm), "+r"(sp));
            const uint8_t* sa = sp[j] + at;
            const uint8_t* sb = sp[j + 1u] + at;
            __m512i sva[NV];
            __m512i svb[NV];
            CHEETAH_UNROLL_FULL
            for (int v = 0; v < NV; ++v) {
                sva[v] = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(sa + static_cast<size_t>(v) * 64u));
                svb[v] = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(sb + static_cast<size_t>(v) * 64u));
            }
            if constexpr (Row0Ones) {
                CHEETAH_UNROLL_FULL
                for (int v = 0; v < NV; ++v) {
                    acc[0][v] = zmm_xor3(acc[0][v], sva[v], svb[v]);
                }
            }
            CHEETAH_UNROLL_FULL
            for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                const __m512i vca = zmm_broadcast_u8(cm[r]);
                const __m512i vcb = zmm_broadcast_u8(cm[Rows + r]);
                CHEETAH_UNROLL_FULL
                for (int v = 0; v < NV; ++v) {
                    const __m512i pa = gf256_mul_m512(sva[v], vca);
                    const __m512i pb = gf256_mul_m512(svb[v], vcb);
                    acc[r][v] = zmm_xor3(acc[r][v], pa, pb);
                }
            }
        }
    }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (; j < num_src; ++j, cm += Rows) {
        const uint8_t* const* sp = srcs;
        CHEETAH_ASM_KEEP("+r"(cm), "+r"(sp));
        const uint8_t* sj = sp[j] + at;
        __m512i sv[NV];
        CHEETAH_UNROLL_FULL
        for (int v = 0; v < NV; ++v) {
            sv[v] = _mm512_loadu_si512(
                reinterpret_cast<const __m512i*>(sj + static_cast<size_t>(v) * 64u));
        }
        if constexpr (Row0Ones) {
            CHEETAH_UNROLL_FULL
            for (int v = 0; v < NV; ++v) {
                acc[0][v] = _mm512_xor_si512(acc[0][v], sv[v]);
            }
        }
        CHEETAH_UNROLL_FULL
        for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
            __m512i vc = zmm_broadcast_u8(cm[r]);
            CHEETAH_ASM_KEEP("+v"(vc));
            CHEETAH_UNROLL_FULL
            for (int v = 0; v < NV; ++v) {
                acc[r][v] = _mm512_xor_si512(acc[r][v], gf256_mul_m512(sv[v], vc));
            }
        }
    }

    uint8_t* const* dp = dsts;
    CHEETAH_ASM_KEEP("+r"(dp));
    CHEETAH_UNROLL_FULL
    for (int r = 0; r < Rows; ++r) {
        uint8_t* dr = dp[r] + at;
        CHEETAH_UNROLL_FULL
        for (int v = 0; v < NV; ++v) {
            _mm512_storeu_si512(
                reinterpret_cast<__m512i*>(dr + static_cast<size_t>(v) * 64u),
                acc[r][v]);
        }
    }
}

template <int Rows, int Vecs, bool Row0Ones, bool Col0Ones>
static CHEETAH_NOINLINE size_t gf256_encode_1pass_main_loop_512(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* __restrict col_mat,
    uint32_t num_src,
    size_t cur,
    size_t end) noexcept {
    constexpr size_t kStep = static_cast<size_t>(Vecs) * 64u;
    for (; cur + kStep <= end; cur += kStep) {
        gf256_encode_1pass_step_512<Rows, Vecs, Row0Ones, Col0Ones>(
            dsts, srcs, col_mat, num_src, cur);
    }
    return cur;
}

template <int Rows, int Vecs, bool Row0Ones, bool Col0Ones>
CHEETAH_NOINLINE void gf256_encode_1pass_wide_512(uint8_t* const* __restrict dsts,
                                                  const uint8_t* const* __restrict srcs,
                                                  const uint8_t* __restrict col_mat,
                                                  uint32_t num_src,
                                                  size_t offset,
                                                  size_t len) noexcept {
    static_assert(Rows * Vecs <= 16, "Keep <= 16 ZMM accumulators for zero spills");
    const size_t end = offset + len;
    size_t cur = offset;
    if (num_src < 2u) [[unlikely]] {
        const size_t full64 = len & ~size_t{63u};
        if (full64 > 0u) {
            gf256_matmul_tile_wide<Rows, Vecs, Row0Ones, false, false>(
                dsts, srcs, col_mat, num_src, offset, full64, true, Col0Ones);
            cur += full64;
        }
        goto tail_lt64;
    }
    cur = gf256_encode_1pass_main_loop_512<Rows, Vecs, Row0Ones, Col0Ones>(
        dsts, srcs, col_mat, num_src, cur, end);
    if constexpr (Vecs >= 4) {
        if (cur + 128u <= end) {
            gf256_encode_1pass_step_512<Rows, 2, Row0Ones, Col0Ones>(
                dsts, srcs, col_mat, num_src, cur);
            cur += 128u;
        }
    }
    if constexpr (Vecs >= 2) {
        if (cur + 64u <= end) {
            gf256_encode_1pass_step_512<Rows, 1, Row0Ones, Col0Ones>(
                dsts, srcs, col_mat, num_src, cur);
            cur += 64u;
        }
    }
tail_lt64:
    if (cur < end) [[unlikely]] {
        const size_t rem = end - cur;
        const size_t vec32 = rem & ~size_t{31u};
        if (vec32 > 0u) {
            gf256_matmul_tile_32B_ymm<Rows, Row0Ones>(
                dsts, srcs, col_mat, num_src, cur, vec32, true, Col0Ones);
            cur += vec32;
        }
        for (; cur < end; ++cur) {
            for (int r = 0; r < Rows; ++r) {
                uint8_t a = 0u;
                for (uint32_t j = 0u; j < num_src; ++j) {
                    a ^= gf256_mul(col_mat[static_cast<size_t>(j) * Rows + r], srcs[j][cur]);
                }
                dsts[r][cur] = a;
            }
        }
    }
}

// Workaround for LLVM/Clang 18 x86 EVEX MC encoder bug on VGF2P8AFFINEQB {1to4}/{1to8}
// memory broadcasts with non-zero displacement (LLVM 18 fails to divide disp8 by 8 on
// VGF2P8AFFINEQB broadcast operands, reading +64/+128 instead of +8/+16). Explicit
// VPBROADCASTQ m64 -> YMM/ZMM uses Tuple1Scalar disp8*8 accurately on all compilers
// and runs purely on load pipes with zero ALU uops.
static CHEETAH_FORCE_INLINE __m512i zmm_bcast_u64_safe(const uint64_t& m) noexcept {
#if defined(__clang__)
    __m512i v;
    __asm__("vpbroadcastq %1, %0" : "=v"(v) : "m"(m));
    return v;
#else
    return _mm512_set1_epi64(static_cast<long long>(m));
#endif
}

static CHEETAH_FORCE_INLINE __m256i ymm_bcast_u64_safe(const uint64_t& m) noexcept {
#if defined(__clang__)
    __m256i v;
    __asm__("vpbroadcastq %1, %0" : "=v"(v) : "m"(m));
    return v;
#else
    return _mm256_set1_epi64x(static_cast<long long>(m));
#endif
}

struct PackedTowerKara64 {
    uint64_t m0;  // kGF256MulMat11D[w0]
    uint64_t m1;  // kGF256MulMat11D[gf256_mul(alpha, w1)]
    uint64_t m2;  // kGF256MulMat11D[w0 ^ w1]
};

static CHEETAH_FORCE_INLINE PackedTowerKara64 make_tower_kara64_prefold(uint16_t w, uint8_t alpha) noexcept {
    const uint8_t w0 = static_cast<uint8_t>(w & 0xFFu);
    const uint8_t w1 = static_cast<uint8_t>(w >> 8u);
    return PackedTowerKara64{
        kGF256MulMat11D[w0],
        kGF256MulMat11D[gf256_mul(alpha, w1)],
        kGF256MulMat11D[static_cast<uint8_t>(w0 ^ w1)],
    };
}

struct PlanarVec64 {
    __m512i lo;
    __m512i hi;
};

static CHEETAH_FORCE_INLINE __m512i tower_deinterleave_shuffle_mask_512() noexcept {
    const __m128i m = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    return _mm512_broadcast_i32x4(m);
}

static CHEETAH_FORCE_INLINE PlanarVec64 tower_load_altmap_128B(const uint8_t* ptr) noexcept {
    const __m512i p0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ptr));
    const __m512i p1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ptr + 64));
    return PlanarVec64{
        _mm512_shuffle_i64x2(p0, p1, 0x44),
        _mm512_shuffle_i64x2(p0, p1, 0xEE),
    };
}

static CHEETAH_FORCE_INLINE void tower_store_altmap_128B(uint8_t* ptr, PlanarVec64 v, bool nt = false) noexcept {
    const __m512i o0 = _mm512_shuffle_i64x2(v.lo, v.hi, 0x44);
    const __m512i o1 = _mm512_shuffle_i64x2(v.lo, v.hi, 0xEE);
    if (nt) {
        _mm512_stream_si512(reinterpret_cast<__m512i*>(ptr), o0);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(ptr + 64), o1);
    } else {
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ptr), o0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ptr + 64), o1);
    }
}

static CHEETAH_FORCE_INLINE void tower_commit_altmap_128B(uint8_t* ptr, PlanarVec64 v,
                                                          bool first_batch, bool nt) noexcept {
    __m512i o0 = _mm512_shuffle_i64x2(v.lo, v.hi, 0x44);
    __m512i o1 = _mm512_shuffle_i64x2(v.lo, v.hi, 0xEE);
    if (!first_batch) {
        o0 = _mm512_xor_si512(o0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ptr)));
        o1 = _mm512_xor_si512(o1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ptr + 64)));
    }
    if (nt) {
        _mm512_stream_si512(reinterpret_cast<__m512i*>(ptr), o0);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(ptr + 64), o1);
    } else {
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ptr), o0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ptr + 64), o1);
    }
}

static CHEETAH_FORCE_INLINE PlanarVec64 tower_load_interleaved_128B(const uint8_t* ptr,
                                                                    __m512i shuf) noexcept {
    const __m512i t0 = _mm512_shuffle_epi8(
        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ptr)), shuf);
    const __m512i t1 = _mm512_shuffle_epi8(
        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ptr + 64)), shuf);
    return PlanarVec64{
        _mm512_unpacklo_epi64(t0, t1),
        _mm512_unpackhi_epi64(t0, t1),
    };
}

static CHEETAH_FORCE_INLINE void tower_store_interleaved_128B(uint8_t* ptr, PlanarVec64 v, bool nt = false) noexcept {
    const __m512i o0 = _mm512_unpacklo_epi8(v.lo, v.hi);
    const __m512i o1 = _mm512_unpackhi_epi8(v.lo, v.hi);
    if (nt) {
        _mm512_stream_si512(reinterpret_cast<__m512i*>(ptr), o0);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(ptr + 64), o1);
    } else {
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ptr), o0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ptr + 64), o1);
    }
}

static CHEETAH_FORCE_INLINE void tower_commit_interleaved_128B(uint8_t* ptr, PlanarVec64 v,
                                                               bool first_batch, bool nt) noexcept {
    __m512i o0 = _mm512_unpacklo_epi8(v.lo, v.hi);
    __m512i o1 = _mm512_unpackhi_epi8(v.lo, v.hi);
    if (!first_batch) {
        o0 = _mm512_xor_si512(o0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ptr)));
        o1 = _mm512_xor_si512(o1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ptr + 64)));
    }
    if (nt) {
        _mm512_stream_si512(reinterpret_cast<__m512i*>(ptr), o0);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(ptr + 64), o1);
    } else {
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ptr), o0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(ptr + 64), o1);
    }
}

CHEETAH_NOINLINE void gf65536_matmul_tail_lt64_scalar(uint8_t* const* __restrict dsts,
                                                      uint32_t num_dst,
                                                      const uint8_t* const* __restrict srcs,
                                                      uint32_t num_src,
                                                      const uint16_t* __restrict row_major_mat,
                                                      uint8_t alpha,
                                                      size_t cur_off,
                                                      size_t tail_bytes,
                                                      bool planar_altmap) noexcept {
    const size_t h = tail_bytes >> 1u;
    if (h == 0u) return;
    for (uint32_t r = 0u; r < num_dst; ++r) {
        const uint16_t* mrow = row_major_mat + static_cast<size_t>(r) * num_src;
        uint8_t* dp = dsts[r] + cur_off;
        for (size_t s = 0u; s < h; ++s) {
            uint8_t a0 = 0u, a1 = 0u, a2 = 0u;
            for (uint32_t j = 0u; j < num_src; ++j) {
                const uint8_t* sp = srcs[j] + cur_off;
                const uint8_t x0 = planar_altmap ? sp[s] : sp[2u * s];
                const uint8_t x1 = planar_altmap ? sp[h + s] : sp[2u * s + 1u];
                const uint16_t w = mrow[j];
                const uint8_t w0 = static_cast<uint8_t>(w & 0xFFu);
                const uint8_t w1 = static_cast<uint8_t>(w >> 8u);
                a0 ^= gf256_mul(w0, x0);
                a1 ^= gf256_mul(w1, x1);
                a2 ^= gf256_mul(static_cast<uint8_t>(w0 ^ w1), static_cast<uint8_t>(x0 ^ x1));
            }
            const uint8_t y0 = static_cast<uint8_t>(a0 ^ gf256_mul(alpha, a1));
            const uint8_t y1 = static_cast<uint8_t>(a0 ^ a2);
            if (planar_altmap) {
                dp[s] = y0;
                dp[h + s] = y1;
            } else {
                dp[2u * s] = y0;
                dp[2u * s + 1u] = y1;
            }
        }
    }
}

template <int Rows, bool PlanarAltmap, bool Row0Ones>
CHEETAH_NOINLINE void gf65536_matmul_tile_64B_ymm(uint8_t* const* __restrict dsts,
                                                  const uint8_t* const* __restrict srcs,
                                                  const PackedTowerKara64* __restrict col_mat,
                                                  uint32_t num_src,
                                                  size_t offset,
                                                  size_t len,
                                                  bool first_batch,
                                                  bool col0_is_ones,
                                                  bool nt_store = false) noexcept {
    static_assert(Rows >= 1 && Rows <= 8, "Keep <= 16 planar EVEX YMM accumulators for zero spills");
    const bool preload_src0 = (col0_is_ones && first_batch);
    const uint32_t j_start = preload_src0 ? 1u : 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (size_t pos = 0; pos + 64 <= len; pos += 64) {
        const size_t cur = offset + pos;
        __m256i acc_lo[Rows];
        __m256i acc_hi[Rows];
        if (preload_src0) {
            const auto* s0p = reinterpret_cast<const __m256i*>(srcs[0] + cur);
            __m256i s0_lo, s0_hi;
            if constexpr (PlanarAltmap) {
                s0_lo = _mm256_loadu_si256(s0p);
                s0_hi = _mm256_loadu_si256(s0p + 1);
            } else {
                const PlanarVec32 p = tower_deinterleave_inlane_64B(
                    _mm256_loadu_si256(s0p), _mm256_loadu_si256(s0p + 1));
                s0_lo = p.lo;
                s0_hi = p.hi;
            }
            CHEETAH_UNROLL_FULL
            for (int r = 0; r < Rows; ++r) {
                acc_lo[r] = s0_lo;
                acc_hi[r] = s0_hi;
            }
        } else {
            CHEETAH_UNROLL_FULL
            for (int r = 0; r < Rows; ++r) {
                acc_lo[r] = _mm256_setzero_si256();
                acc_hi[r] = _mm256_setzero_si256();
            }
        }

        const PackedTowerKara64* cm = col_mat + static_cast<size_t>(j_start) * Rows;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t j = j_start; j < num_src; ++j, cm += Rows) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + cur);
            __m256i s_lo, s_hi;
            if constexpr (PlanarAltmap) {
                s_lo = _mm256_loadu_si256(sp);
                s_hi = _mm256_loadu_si256(sp + 1);
            } else {
                const PlanarVec32 p = tower_deinterleave_inlane_64B(
                    _mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1));
                s_lo = p.lo;
                s_hi = p.hi;
            }
            if constexpr (Row0Ones) {
                acc_lo[0] = _mm256_xor_si256(acc_lo[0], s_lo);
                acc_hi[0] = _mm256_xor_si256(acc_hi[0], s_hi);
            }
            if constexpr (!Row0Ones || Rows > 1) {
                const __m256i s_xor = _mm256_xor_si256(s_lo, s_hi);
                CHEETAH_UNROLL_FULL
                for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                    const __m256i p0 = _mm256_gf2p8affine_epi64_epi8(s_lo,  ymm_bcast_u64_safe(cm[r].m0), 0);
                    const __m256i p1 = _mm256_gf2p8affine_epi64_epi8(s_hi,  ymm_bcast_u64_safe(cm[r].m1), 0);
                    const __m256i p2 = _mm256_gf2p8affine_epi64_epi8(s_xor, ymm_bcast_u64_safe(cm[r].m2), 0);
                    acc_lo[r] = ymm_xor3(acc_lo[r], p0, p1);
                    acc_hi[r] = ymm_xor3(acc_hi[r], p0, p2);
                }
            }
        }

        CHEETAH_UNROLL_FULL
        for (int r = 0; r < Rows; ++r) {
            __m256i out_lo = acc_lo[r];
            __m256i out_hi = acc_hi[r];
            auto* dp = reinterpret_cast<__m256i*>(dsts[r] + cur);
            if constexpr (PlanarAltmap) {
                if (!first_batch) {
                    out_lo = _mm256_xor_si256(out_lo, _mm256_loadu_si256(dp));
                    out_hi = _mm256_xor_si256(out_hi, _mm256_loadu_si256(dp + 1));
                }
                if (nt_store) {
                    _mm256_stream_si256(dp, out_lo);
                    _mm256_stream_si256(dp + 1, out_hi);
                } else {
                    _mm256_storeu_si256(dp, out_lo);
                    _mm256_storeu_si256(dp + 1, out_hi);
                }
            } else {
                __m256i out0, out1;
                tower_interleave_inlane_64B(PlanarVec32{out_lo, out_hi}, out0, out1);
                if (!first_batch) {
                    out0 = _mm256_xor_si256(out0, _mm256_loadu_si256(dp));
                    out1 = _mm256_xor_si256(out1, _mm256_loadu_si256(dp + 1));
                }
                if (nt_store) {
                    _mm256_stream_si256(dp, out0);
                    _mm256_stream_si256(dp + 1, out1);
                } else {
                    _mm256_storeu_si256(dp, out0);
                    _mm256_storeu_si256(dp + 1, out1);
                }
            }
        }
    }
}

template <int Rows, bool PlanarAltmap, bool Row0Ones>
CHEETAH_NOINLINE void gf65536_matmul_tile_128B(uint8_t* const* __restrict dsts,
                                               const uint8_t* const* __restrict srcs,
                                               const PackedTowerKara64* __restrict col_mat,
                                               uint32_t num_src,
                                               size_t offset,
                                               size_t len,
                                               bool first_batch,
                                               bool col0_is_ones,
                                               bool nt_store = false) noexcept {
    static_assert(Rows >= 1 && Rows <= 8, "Keep <= 16 planar ZMM accumulators for zero spills");
    const bool preload_src0 = (col0_is_ones && first_batch);
    const uint32_t j_start = preload_src0 ? 1u : 0u;
    size_t pos = 0;

    if constexpr (Rows <= 4) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; pos + 256 <= len; pos += 256) {
            const size_t cur0 = offset + pos;
            const size_t cur1 = cur0 + 128u;
            __m512i acc0_lo[Rows], acc0_hi[Rows];
            __m512i acc1_lo[Rows], acc1_hi[Rows];
            if (preload_src0) {
                PlanarVec64 s0, s1;
                if constexpr (PlanarAltmap) {
                    s0 = tower_load_altmap_128B(srcs[0] + cur0);
                    s1 = tower_load_altmap_128B(srcs[0] + cur1);
                } else {
                    const __m512i shuf = tower_deinterleave_shuffle_mask_512();
                    s0 = tower_load_interleaved_128B(srcs[0] + cur0, shuf);
                    s1 = tower_load_interleaved_128B(srcs[0] + cur1, shuf);
                }
                CHEETAH_UNROLL_FULL
                for (int r = 0; r < Rows; ++r) {
                    acc0_lo[r] = s0.lo; acc0_hi[r] = s0.hi;
                    acc1_lo[r] = s1.lo; acc1_hi[r] = s1.hi;
                }
            } else {
                CHEETAH_UNROLL_FULL
                for (int r = 0; r < Rows; ++r) {
                    acc0_lo[r] = _mm512_setzero_si512(); acc0_hi[r] = _mm512_setzero_si512();
                    acc1_lo[r] = _mm512_setzero_si512(); acc1_hi[r] = _mm512_setzero_si512();
                }
            }

            const PackedTowerKara64* cm = col_mat + static_cast<size_t>(j_start) * Rows;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (uint32_t j = j_start; j < num_src; ++j, cm += Rows) {
                PlanarVec64 s0, s1;
                if constexpr (PlanarAltmap) {
                    s0 = tower_load_altmap_128B(srcs[j] + cur0);
                    s1 = tower_load_altmap_128B(srcs[j] + cur1);
                } else {
                    const __m512i shuf = tower_deinterleave_shuffle_mask_512();
                    s0 = tower_load_interleaved_128B(srcs[j] + cur0, shuf);
                    s1 = tower_load_interleaved_128B(srcs[j] + cur1, shuf);
                }
                if constexpr (Row0Ones) {
                    acc0_lo[0] = _mm512_xor_si512(acc0_lo[0], s0.lo);
                    acc0_hi[0] = _mm512_xor_si512(acc0_hi[0], s0.hi);
                    acc1_lo[0] = _mm512_xor_si512(acc1_lo[0], s1.lo);
                    acc1_hi[0] = _mm512_xor_si512(acc1_hi[0], s1.hi);
                }
                if constexpr (!Row0Ones || Rows > 1) {
                    const __m512i s0_xor = _mm512_xor_si512(s0.lo, s0.hi);
                    const __m512i s1_xor = _mm512_xor_si512(s1.lo, s1.hi);
                    CHEETAH_UNROLL_FULL
                    for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                        const __m512i vm0  = zmm_bcast_u64_safe(cm[r].m0);
                        const __m512i vm1  = zmm_bcast_u64_safe(cm[r].m1);
                        const __m512i vm2  = zmm_bcast_u64_safe(cm[r].m2);
                        const __m512i p0_0 = _mm512_gf2p8affine_epi64_epi8(s0.lo, vm0, 0);
                        const __m512i p0_1 = _mm512_gf2p8affine_epi64_epi8(s1.lo, vm0, 0);
                        acc0_lo[r] = zmm_xor3(acc0_lo[r], p0_0, _mm512_gf2p8affine_epi64_epi8(s0.hi,  vm1, 0));
                        acc0_hi[r] = zmm_xor3(acc0_hi[r], p0_0, _mm512_gf2p8affine_epi64_epi8(s0_xor, vm2, 0));
                        acc1_lo[r] = zmm_xor3(acc1_lo[r], p0_1, _mm512_gf2p8affine_epi64_epi8(s1.hi,  vm1, 0));
                        acc1_hi[r] = zmm_xor3(acc1_hi[r], p0_1, _mm512_gf2p8affine_epi64_epi8(s1_xor, vm2, 0));
                    }
                }
            }

            CHEETAH_UNROLL_FULL
            for (int r = 0; r < Rows; ++r) {
                if constexpr (PlanarAltmap) {
                    tower_commit_altmap_128B(dsts[r] + cur0, PlanarVec64{acc0_lo[r], acc0_hi[r]}, first_batch, nt_store);
                    tower_commit_altmap_128B(dsts[r] + cur1, PlanarVec64{acc1_lo[r], acc1_hi[r]}, first_batch, nt_store);
                } else {
                    tower_commit_interleaved_128B(dsts[r] + cur0, PlanarVec64{acc0_lo[r], acc0_hi[r]}, first_batch, nt_store);
                    tower_commit_interleaved_128B(dsts[r] + cur1, PlanarVec64{acc1_lo[r], acc1_hi[r]}, first_batch, nt_store);
                }
            }
        }
    }

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (; pos + 128 <= len; pos += 128) {
        const size_t cur = offset + pos;
        __m512i acc_lo[Rows];
        __m512i acc_hi[Rows];
        if (preload_src0) {
            PlanarVec64 s0;
            if constexpr (PlanarAltmap) {
                s0 = tower_load_altmap_128B(srcs[0] + cur);
            } else {
                s0 = tower_load_interleaved_128B(srcs[0] + cur, tower_deinterleave_shuffle_mask_512());
            }
            CHEETAH_UNROLL_FULL
            for (int r = 0; r < Rows; ++r) {
                acc_lo[r] = s0.lo;
                acc_hi[r] = s0.hi;
            }
        } else {
            CHEETAH_UNROLL_FULL
            for (int r = 0; r < Rows; ++r) {
                acc_lo[r] = _mm512_setzero_si512();
                acc_hi[r] = _mm512_setzero_si512();
            }
        }

        const PackedTowerKara64* cm = col_mat + static_cast<size_t>(j_start) * Rows;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t j = j_start; j < num_src; ++j, cm += Rows) {
            PlanarVec64 s;
            if constexpr (PlanarAltmap) {
                s = tower_load_altmap_128B(srcs[j] + cur);
            } else {
                s = tower_load_interleaved_128B(srcs[j] + cur, tower_deinterleave_shuffle_mask_512());
            }
            if constexpr (Row0Ones) {
                acc_lo[0] = _mm512_xor_si512(acc_lo[0], s.lo);
                acc_hi[0] = _mm512_xor_si512(acc_hi[0], s.hi);
            }
            if constexpr (!Row0Ones || Rows > 1) {
                const __m512i s_xor = _mm512_xor_si512(s.lo, s.hi);
                CHEETAH_UNROLL_FULL
                for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                    const __m512i p0 = _mm512_gf2p8affine_epi64_epi8(s.lo,  zmm_bcast_u64_safe(cm[r].m0), 0);
                    const __m512i p1 = _mm512_gf2p8affine_epi64_epi8(s.hi,  zmm_bcast_u64_safe(cm[r].m1), 0);
                    const __m512i p2 = _mm512_gf2p8affine_epi64_epi8(s_xor, zmm_bcast_u64_safe(cm[r].m2), 0);
                    acc_lo[r] = zmm_xor3(acc_lo[r], p0, p1);
                    acc_hi[r] = zmm_xor3(acc_hi[r], p0, p2);
                }
            }
        }

        CHEETAH_UNROLL_FULL
        for (int r = 0; r < Rows; ++r) {
            if constexpr (PlanarAltmap) {
                tower_commit_altmap_128B(dsts[r] + cur, PlanarVec64{acc_lo[r], acc_hi[r]}, first_batch, nt_store);
            } else {
                tower_commit_interleaved_128B(dsts[r] + cur, PlanarVec64{acc_lo[r], acc_hi[r]}, first_batch, nt_store);
            }
        }
    }

    if (pos + 64 <= len) {
        gf65536_matmul_tile_64B_ymm<Rows, PlanarAltmap, Row0Ones>(
            dsts, srcs, col_mat, num_src, offset + pos, len - pos, first_batch, col0_is_ones, nt_store);
    }
}

#undef CHEETAH_UNROLL_FULL

}  // namespace

CHEETAH_NOINLINE void copy_shard_avx2(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    if (dst == src || bytes == 0) return;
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
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + pos));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + pos), v0);
    }
    if (pos + 32 <= bytes) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), v0);
        pos += 32;
    }
    if (pos < bytes) {
        std::memcpy(dst + pos, src + pos, bytes - pos);
    }
}

static CHEETAH_NOINLINE void raid5_xor_stripe_core(uint8_t* __restrict dst,
                                                   const uint8_t* const* __restrict srcs,
                                                   uint32_t num_src,
                                                   size_t offset,
                                                   size_t len,
                                                   bool first_batch,
                                                   bool nt_store) noexcept;

CHEETAH_NOINLINE void raid5_xor_stripe(uint8_t* __restrict dst,
                                       const uint8_t* const* __restrict srcs,
                                       uint32_t num_src,
                                       size_t offset,
                                       size_t len,
                                       bool first_batch,
                                       bool nt_store) noexcept {
    if (num_src == 0 || len == 0) {
        if (first_batch && len > 0) std::memset(dst + offset, 0, len);
        return;
    }
    if (num_src > 8u && len >= 1024u &&
        matmul_ptrs_l2_aliased(srcs[0], srcs[1], srcs[2], srcs[3])) [[unlikely]] {
        const bool use_nt64 =
            nt_store && (((reinterpret_cast<uintptr_t>(dst) + offset) & size_t{63u}) == 0u);
        if (use_nt64 && first_batch) {
            size_t sub = 0u;
            for (; sub + 512u <= len; sub += 512u) {
                const size_t cur = offset + sub;
                const uint8_t* s0p = srcs[0] + cur;
                __m512i a0 = _mm512_loadu_si512(s0p +   0u);
                __m512i a1 = _mm512_loadu_si512(s0p +  64u);
                __m512i a2 = _mm512_loadu_si512(s0p + 128u);
                __m512i a3 = _mm512_loadu_si512(s0p + 192u);
                __m512i a4 = _mm512_loadu_si512(s0p + 256u);
                __m512i a5 = _mm512_loadu_si512(s0p + 320u);
                __m512i a6 = _mm512_loadu_si512(s0p + 384u);
                __m512i a7 = _mm512_loadu_si512(s0p + 448u);
                if (sub + 1024u <= len) {
                    _mm_prefetch(reinterpret_cast<const char*>(s0p + 512u), _MM_HINT_T0);
                }
                for (uint32_t j = 1u; j < num_src; ++j) {
                    const uint8_t* sjp = srcs[j] + cur;
                    if (sub + 1024u <= len) {
                        _mm_prefetch(reinterpret_cast<const char*>(sjp + 512u), _MM_HINT_T0);
                    }
                    a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(sjp +   0u));
                    a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(sjp +  64u));
                    a2 = _mm512_xor_si512(a2, _mm512_loadu_si512(sjp + 128u));
                    a3 = _mm512_xor_si512(a3, _mm512_loadu_si512(sjp + 192u));
                    a4 = _mm512_xor_si512(a4, _mm512_loadu_si512(sjp + 256u));
                    a5 = _mm512_xor_si512(a5, _mm512_loadu_si512(sjp + 320u));
                    a6 = _mm512_xor_si512(a6, _mm512_loadu_si512(sjp + 384u));
                    a7 = _mm512_xor_si512(a7, _mm512_loadu_si512(sjp + 448u));
                }
                uint8_t* dp = dst + cur;
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dp +   0u), a0);
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dp +  64u), a1);
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dp + 128u), a2);
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dp + 192u), a3);
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dp + 256u), a4);
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dp + 320u), a5);
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dp + 384u), a6);
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dp + 448u), a7);
            }
            for (; sub + 64u <= len; sub += 64u) {
                const size_t cur = offset + sub;
                __m512i a0 = _mm512_loadu_si512(srcs[0] + cur);
                for (uint32_t j = 1u; j < num_src; ++j) {
                    a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(srcs[j] + cur));
                }
                _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + cur), a0);
            }
            _mm_sfence();
            if (sub < len) {
                for (uint32_t jb = 0u; jb < num_src; ) {
                    const uint32_t jcnt = min_u32(8u, num_src - jb);
                    raid5_xor_stripe_core(dst, srcs + jb, jcnt, offset + sub, len - sub,
                                          jb == 0u, false);
                    jb += jcnt;
                }
            }
            return;
        }
        if (!nt_store) {
            constexpr size_t kL1Strip = 4096u;
            for (size_t sub = 0u; sub < len; sub += kL1Strip) {
                const size_t slen = min_sz(kL1Strip, len - sub);
                for (uint32_t jb = 0u; jb < num_src; ) {
                    const uint32_t jcnt = min_u32(8u, num_src - jb);
                    raid5_xor_stripe_core(dst, srcs + jb, jcnt, offset + sub, slen,
                                          first_batch && (jb == 0u), false);
                    jb += jcnt;
                }
            }
            return;
        }
    }
    raid5_xor_stripe_core(dst, srcs, num_src, offset, len, first_batch, nt_store);
}

static CHEETAH_NOINLINE void raid5_xor_stripe_core(uint8_t* __restrict dst,
                                                   const uint8_t* const* __restrict srcs,
                                                   uint32_t num_src,
                                                   size_t offset,
                                                   size_t len,
                                                   bool first_batch,
                                                   bool nt_store) noexcept {
    const bool use_nt64 = nt_store && (((reinterpret_cast<uintptr_t>(dst) + offset) & size_t{63u}) == 0u);

    // Dedicated branch-free single-source RMW XOR fastpath (!first_batch && !use_nt64 && num_src == 1u).
    if (!first_batch && !use_nt64 && num_src == 1u) {
        uint8_t* __restrict d = dst + offset;
        const uint8_t* __restrict s0 = srcs[0] + offset;
        size_t p = 0u;
        for (; p + 256u <= len; p += 256u) {
            _mm512_storeu_si512(d + p,        _mm512_xor_si512(_mm512_loadu_si512(d + p),        _mm512_loadu_si512(s0 + p)));
            _mm512_storeu_si512(d + p + 64u,  _mm512_xor_si512(_mm512_loadu_si512(d + p + 64u),  _mm512_loadu_si512(s0 + p + 64u)));
            _mm512_storeu_si512(d + p + 128u, _mm512_xor_si512(_mm512_loadu_si512(d + p + 128u), _mm512_loadu_si512(s0 + p + 128u)));
            _mm512_storeu_si512(d + p + 192u, _mm512_xor_si512(_mm512_loadu_si512(d + p + 192u), _mm512_loadu_si512(s0 + p + 192u)));
        }
        for (; p + 64u <= len; p += 64u) {
            _mm512_storeu_si512(d + p, _mm512_xor_si512(_mm512_loadu_si512(d + p), _mm512_loadu_si512(s0 + p)));
        }
        if (p < len) {
            const __mmask64 km = (uint64_t{1} << static_cast<uint32_t>(len - p)) - uint64_t{1};
            _mm512_mask_storeu_epi8(
                d + p, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d + p), _mm512_maskz_loadu_epi8(km, s0 + p)));
        }
        return;
    }

    // Clean-room 256B (4xZMM) 3-input vpternlogq pointer-pipelined pure-XOR kernel
    // (Correspondence with Jeff Reid).
    size_t pos = 0;
    for (; pos + 256u <= len; pos += 256u) {
        const size_t cur = offset + pos;
        __m512i v0, v1, v2, v3;
        uint32_t j = 0u;
        if (first_batch) {
            const uint8_t* s0 = srcs[0] + cur;
            if (num_src >= 3u) [[likely]] {
                const uint8_t* s1 = srcs[1] + cur;
                const uint8_t* s2 = srcs[2] + cur;
                v0 = zmm_xor3(_mm512_loadu_si512(s0),        _mm512_loadu_si512(s1),        _mm512_loadu_si512(s2));
                v1 = zmm_xor3(_mm512_loadu_si512(s0 + 64u),  _mm512_loadu_si512(s1 + 64u),  _mm512_loadu_si512(s2 + 64u));
                v2 = zmm_xor3(_mm512_loadu_si512(s0 + 128u), _mm512_loadu_si512(s1 + 128u), _mm512_loadu_si512(s2 + 128u));
                v3 = zmm_xor3(_mm512_loadu_si512(s0 + 192u), _mm512_loadu_si512(s1 + 192u), _mm512_loadu_si512(s2 + 192u));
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
            v0 = zmm_xor3(v0, _mm512_loadu_si512(sa),        _mm512_loadu_si512(sb));
            v1 = zmm_xor3(v1, _mm512_loadu_si512(sa + 64u),  _mm512_loadu_si512(sb + 64u));
            v2 = zmm_xor3(v2, _mm512_loadu_si512(sa + 128u), _mm512_loadu_si512(sb + 128u));
            v3 = zmm_xor3(v3, _mm512_loadu_si512(sa + 192u), _mm512_loadu_si512(sb + 192u));
        }
        if (j < num_src) {
            const uint8_t* sj = srcs[j] + cur;
            v0 = _mm512_xor_si512(v0, _mm512_loadu_si512(sj));
            v1 = _mm512_xor_si512(v1, _mm512_loadu_si512(sj + 64u));
            v2 = _mm512_xor_si512(v2, _mm512_loadu_si512(sj + 128u));
            v3 = _mm512_xor_si512(v3, _mm512_loadu_si512(sj + 192u));
        }
        uint8_t* d = dst + cur;
        if (use_nt64) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d),        v0);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d + 64u),  v1);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d + 128u), v2);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d + 192u), v3);
        } else {
            _mm512_storeu_si512(d,        v0);
            _mm512_storeu_si512(d + 64u,  v1);
            _mm512_storeu_si512(d + 128u, v2);
            _mm512_storeu_si512(d + 192u, v3);
        }
    }

    if (pos + 128u <= len) {
        const size_t cur = offset + pos;
        __m512i v0 = first_batch ? _mm512_loadu_si512(srcs[0] + cur)       : _mm512_loadu_si512(dst + cur);
        __m512i v1 = first_batch ? _mm512_loadu_si512(srcs[0] + cur + 64u) : _mm512_loadu_si512(dst + cur + 64u);
        uint32_t j = first_batch ? 1u : 0u;
        for (; j + 2u <= num_src; j += 2u) {
            const uint8_t* sa = srcs[j] + cur;
            const uint8_t* sb = srcs[j + 1u] + cur;
            v0 = zmm_xor3(v0, _mm512_loadu_si512(sa),       _mm512_loadu_si512(sb));
            v1 = zmm_xor3(v1, _mm512_loadu_si512(sa + 64u), _mm512_loadu_si512(sb + 64u));
        }
        if (j < num_src) {
            const uint8_t* sj = srcs[j] + cur;
            v0 = _mm512_xor_si512(v0, _mm512_loadu_si512(sj));
            v1 = _mm512_xor_si512(v1, _mm512_loadu_si512(sj + 64u));
        }
        if (use_nt64) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + cur),       v0);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + cur + 64u), v1);
        } else {
            _mm512_storeu_si512(dst + cur,       v0);
            _mm512_storeu_si512(dst + cur + 64u, v1);
        }
        pos += 128u;
    }

    if (pos + 64u <= len) {
        const size_t cur = offset + pos;
        __m512i v = first_batch ? _mm512_loadu_si512(srcs[0] + cur) : _mm512_loadu_si512(dst + cur);
        uint32_t j = first_batch ? 1u : 0u;
        for (; j + 2u <= num_src; j += 2u) {
            v = zmm_xor3(v, _mm512_loadu_si512(srcs[j] + cur), _mm512_loadu_si512(srcs[j + 1u] + cur));
        }
        if (j < num_src) {
            v = _mm512_xor_si512(v, _mm512_loadu_si512(srcs[j] + cur));
        }
        if (use_nt64) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + cur), v);
        } else {
            _mm512_storeu_si512(dst + cur, v);
        }
        pos += 64u;
    }
    if (use_nt64 && pos > 0u) _mm_sfence();

    if (pos < len) {
        const size_t cur = offset + pos;
        const __mmask64 km = (uint64_t{1} << static_cast<uint32_t>(len - pos)) - uint64_t{1};
        __m512i v = first_batch ? _mm512_maskz_loadu_epi8(km, srcs[0] + cur)
                                : _mm512_maskz_loadu_epi8(km, dst + cur);
        uint32_t j = first_batch ? 1u : 0u;
        for (; j + 2u <= num_src; j += 2u) {
            v = zmm_xor3(v, _mm512_maskz_loadu_epi8(km, srcs[j] + cur),
                            _mm512_maskz_loadu_epi8(km, srcs[j + 1u] + cur));
        }
        if (j < num_src) {
            v = _mm512_xor_si512(v, _mm512_maskz_loadu_epi8(km, srcs[j] + cur));
        }
        _mm512_mask_storeu_epi8(dst + cur, km, v);
    }
}

CHEETAH_NOINLINE void raid6_pq_stripe(uint8_t* __restrict dst_p,
                                      uint8_t* __restrict dst_q,
                                      const uint8_t* const* __restrict srcs,
                                      const uint8_t* __restrict coefs_q,
                                      uint32_t num_src,
                                      size_t offset,
                                      size_t len,
                                      bool first_batch,
                                      bool nt_store) noexcept {
    if (num_src == 0 || len == 0) {
        if (first_batch && len > 0) {
            std::memset(dst_p + offset, 0, len);
            std::memset(dst_q + offset, 0, len);
        }
        return;
    }
    if (num_src > 8u && len >= 1024u &&
        matmul_ptrs_l2_aliased(srcs[0], srcs[1], srcs[2], srcs[3])) [[unlikely]] {
        for (uint32_t jb = 0u; jb < num_src; ) {
            const uint32_t jcnt = min_u32(8u, num_src - jb);
            raid6_pq_stripe(dst_p, dst_q, srcs + jb, coefs_q + jb, jcnt, offset, len,
                            first_batch && (jb == 0u), nt_store && (jb + jcnt == num_src));
            jb += jcnt;
        }
        return;
    }
    const bool use_nt64 = nt_store &&
                          ((((reinterpret_cast<uintptr_t>(dst_p) + offset) |
                             (reinterpret_cast<uintptr_t>(dst_q) + offset)) & size_t{63u}) == 0u);

    const bool col0_ones = first_batch && (coefs_q[0] == 1u);
    size_t pos = 0;
    for (; pos + 256u <= len; pos += 256u) {
        const size_t cur = offset + pos;
        __m512i p0, p1, p2, p3;
        __m512i q0, q1, q2, q3;
        uint32_t j = 0u;
        if (first_batch) {
            const uint8_t* s0 = srcs[0] + cur;
            const __m512i a0 = _mm512_loadu_si512(s0);
            const __m512i a1 = _mm512_loadu_si512(s0 + 64u);
            const __m512i a2 = _mm512_loadu_si512(s0 + 128u);
            const __m512i a3 = _mm512_loadu_si512(s0 + 192u);
            if (num_src >= 2u) [[likely]] {
                const uint8_t* s1 = srcs[1] + cur;
                const __m512i b0 = _mm512_loadu_si512(s1);
                const __m512i b1 = _mm512_loadu_si512(s1 + 64u);
                const __m512i b2 = _mm512_loadu_si512(s1 + 128u);
                const __m512i b3 = _mm512_loadu_si512(s1 + 192u);
                const __m512i vc1 = zmm_broadcast_u8(coefs_q[1]);
                p0 = _mm512_xor_si512(a0, b0);
                p1 = _mm512_xor_si512(a1, b1);
                p2 = _mm512_xor_si512(a2, b2);
                p3 = _mm512_xor_si512(a3, b3);
                if (col0_ones) [[likely]] {
                    q0 = _mm512_xor_si512(a0, gf256_mul_m512(b0, vc1));
                    q1 = _mm512_xor_si512(a1, gf256_mul_m512(b1, vc1));
                    q2 = _mm512_xor_si512(a2, gf256_mul_m512(b2, vc1));
                    q3 = _mm512_xor_si512(a3, gf256_mul_m512(b3, vc1));
                } else {
                    const __m512i vc0 = zmm_broadcast_u8(coefs_q[0]);
                    q0 = _mm512_xor_si512(gf256_mul_m512(a0, vc0), gf256_mul_m512(b0, vc1));
                    q1 = _mm512_xor_si512(gf256_mul_m512(a1, vc0), gf256_mul_m512(b1, vc1));
                    q2 = _mm512_xor_si512(gf256_mul_m512(a2, vc0), gf256_mul_m512(b2, vc1));
                    q3 = _mm512_xor_si512(gf256_mul_m512(a3, vc0), gf256_mul_m512(b3, vc1));
                }
                j = 2u;
            } else {
                p0 = a0; p1 = a1; p2 = a2; p3 = a3;
                if (col0_ones) {
                    q0 = a0; q1 = a1; q2 = a2; q3 = a3;
                } else {
                    const __m512i vc0 = zmm_broadcast_u8(coefs_q[0]);
                    q0 = gf256_mul_m512(a0, vc0);
                    q1 = gf256_mul_m512(a1, vc0);
                    q2 = gf256_mul_m512(a2, vc0);
                    q3 = gf256_mul_m512(a3, vc0);
                }
                j = 1u;
            }
        } else {
            p0 = _mm512_loadu_si512(dst_p + cur);
            p1 = _mm512_loadu_si512(dst_p + cur + 64u);
            p2 = _mm512_loadu_si512(dst_p + cur + 128u);
            p3 = _mm512_loadu_si512(dst_p + cur + 192u);
            q0 = _mm512_loadu_si512(dst_q + cur);
            q1 = _mm512_loadu_si512(dst_q + cur + 64u);
            q2 = _mm512_loadu_si512(dst_q + cur + 128u);
            q3 = _mm512_loadu_si512(dst_q + cur + 192u);
        }

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (; j + 2u <= num_src; j += 2u) {
            const uint8_t* sa = srcs[j] + cur;
            const uint8_t* sb = srcs[j + 1u] + cur;
            const __m512i vca = zmm_broadcast_u8(coefs_q[j]);
            const __m512i vcb = zmm_broadcast_u8(coefs_q[j + 1u]);

            const __m512i da0 = _mm512_loadu_si512(sa);
            const __m512i db0 = _mm512_loadu_si512(sb);
            p0 = zmm_xor3(p0, da0, db0);
            q0 = zmm_xor3(q0, gf256_mul_m512(da0, vca), gf256_mul_m512(db0, vcb));

            const __m512i da1 = _mm512_loadu_si512(sa + 64u);
            const __m512i db1 = _mm512_loadu_si512(sb + 64u);
            p1 = zmm_xor3(p1, da1, db1);
            q1 = zmm_xor3(q1, gf256_mul_m512(da1, vca), gf256_mul_m512(db1, vcb));

            const __m512i da2 = _mm512_loadu_si512(sa + 128u);
            const __m512i db2 = _mm512_loadu_si512(sb + 128u);
            p2 = zmm_xor3(p2, da2, db2);
            q2 = zmm_xor3(q2, gf256_mul_m512(da2, vca), gf256_mul_m512(db2, vcb));

            const __m512i da3 = _mm512_loadu_si512(sa + 192u);
            const __m512i db3 = _mm512_loadu_si512(sb + 192u);
            p3 = zmm_xor3(p3, da3, db3);
            q3 = zmm_xor3(q3, gf256_mul_m512(da3, vca), gf256_mul_m512(db3, vcb));
        }
        if (j < num_src) {
            const uint8_t* sj = srcs[j] + cur;
            const __m512i vc = zmm_broadcast_u8(coefs_q[j]);
            const __m512i d0 = _mm512_loadu_si512(sj);
            const __m512i d1 = _mm512_loadu_si512(sj + 64u);
            const __m512i d2 = _mm512_loadu_si512(sj + 128u);
            const __m512i d3 = _mm512_loadu_si512(sj + 192u);
            p0 = _mm512_xor_si512(p0, d0);
            p1 = _mm512_xor_si512(p1, d1);
            p2 = _mm512_xor_si512(p2, d2);
            p3 = _mm512_xor_si512(p3, d3);
            q0 = _mm512_xor_si512(q0, gf256_mul_m512(d0, vc));
            q1 = _mm512_xor_si512(q1, gf256_mul_m512(d1, vc));
            q2 = _mm512_xor_si512(q2, gf256_mul_m512(d2, vc));
            q3 = _mm512_xor_si512(q3, gf256_mul_m512(d3, vc));
        }

        if (use_nt64) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_p + cur),        p0);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_p + cur + 64u),  p1);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_p + cur + 128u), p2);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_p + cur + 192u), p3);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_q + cur),        q0);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_q + cur + 64u),  q1);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_q + cur + 128u), q2);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_q + cur + 192u), q3);
        } else {
            _mm512_storeu_si512(dst_p + cur,        p0);
            _mm512_storeu_si512(dst_p + cur + 64u,  p1);
            _mm512_storeu_si512(dst_p + cur + 128u, p2);
            _mm512_storeu_si512(dst_p + cur + 192u, p3);
            _mm512_storeu_si512(dst_q + cur,        q0);
            _mm512_storeu_si512(dst_q + cur + 64u,  q1);
            _mm512_storeu_si512(dst_q + cur + 128u, q2);
            _mm512_storeu_si512(dst_q + cur + 192u, q3);
        }
    }

    for (; pos + 64u <= len; pos += 64u) {
        const size_t cur = offset + pos;
        __m512i p, q;
        uint32_t j = 0u;
        if (first_batch) {
            const __m512i a = _mm512_loadu_si512(srcs[0] + cur);
            p = a;
            q = col0_ones ? a : gf256_mul_m512(a, zmm_broadcast_u8(coefs_q[0]));
            j = 1u;
        } else {
            p = _mm512_loadu_si512(dst_p + cur);
            q = _mm512_loadu_si512(dst_q + cur);
        }
        for (; j + 2u <= num_src; j += 2u) {
            const __m512i da = _mm512_loadu_si512(srcs[j] + cur);
            const __m512i db = _mm512_loadu_si512(srcs[j + 1u] + cur);
            const __m512i vca = zmm_broadcast_u8(coefs_q[j]);
            const __m512i vcb = zmm_broadcast_u8(coefs_q[j + 1u]);
            p = zmm_xor3(p, da, db);
            q = zmm_xor3(q, gf256_mul_m512(da, vca), gf256_mul_m512(db, vcb));
        }
        if (j < num_src) {
            const __m512i d = _mm512_loadu_si512(srcs[j] + cur);
            p = _mm512_xor_si512(p, d);
            q = _mm512_xor_si512(q, gf256_mul_m512(d, zmm_broadcast_u8(coefs_q[j])));
        }
        if (use_nt64) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_p + cur), p);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_q + cur), q);
        } else {
            _mm512_storeu_si512(dst_p + cur, p);
            _mm512_storeu_si512(dst_q + cur, q);
        }
    }
    if (use_nt64 && pos > 0u) _mm_sfence();

    if (pos < len) {
        const size_t cur = offset + pos;
        const __mmask64 km = (uint64_t{1} << static_cast<uint32_t>(len - pos)) - uint64_t{1};
        __m512i p, q;
        uint32_t j = 0u;
        if (first_batch) {
            const __m512i a = _mm512_maskz_loadu_epi8(km, srcs[0] + cur);
            p = a;
            q = col0_ones ? a : gf256_mul_m512(a, zmm_broadcast_u8(coefs_q[0]));
            j = 1u;
        } else {
            p = _mm512_maskz_loadu_epi8(km, dst_p + cur);
            q = _mm512_maskz_loadu_epi8(km, dst_q + cur);
        }
        for (; j + 2u <= num_src; j += 2u) {
            const __m512i da = _mm512_maskz_loadu_epi8(km, srcs[j] + cur);
            const __m512i db = _mm512_maskz_loadu_epi8(km, srcs[j + 1u] + cur);
            p = zmm_xor3(p, da, db);
            q = zmm_xor3(q, gf256_mul_m512(da, zmm_broadcast_u8(coefs_q[j])),
                            gf256_mul_m512(db, zmm_broadcast_u8(coefs_q[j + 1u])));
        }
        if (j < num_src) {
            const __m512i d = _mm512_maskz_loadu_epi8(km, srcs[j] + cur);
            p = _mm512_xor_si512(p, d);
            q = _mm512_xor_si512(q, gf256_mul_m512(d, zmm_broadcast_u8(coefs_q[j])));
        }
        _mm512_mask_storeu_epi8(dst_p + cur, km, p);
        _mm512_mask_storeu_epi8(dst_q + cur, km, q);
    }
}

CHEETAH_NOINLINE void raid6_solve_two_data_inplace_gfni(uint8_t* __restrict buf_a,
                                                        uint8_t* __restrict buf_b,
                                                        uint8_t coef_a_sp,
                                                        uint8_t coef_inv_diff,
                                                        size_t offset,
                                                        size_t len) noexcept {
    const uint8_t ga_inv = gf256_mul(coef_a_sp, coef_inv_diff);
    const __m512i v_ga_inv = zmm_broadcast_u8(ga_inv);
    const __m512i v_inv = zmm_broadcast_u8(coef_inv_diff);
    size_t pos = 0;

    for (; pos + 128 <= len; pos += 128) {
        const size_t cur = offset + pos;
        const __m512i sp0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(buf_a + cur));
        const __m512i sq0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(buf_b + cur));
        const __m512i sp1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(buf_a + cur + 64));
        const __m512i sq1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(buf_b + cur + 64));

        const __m512i mp0 = gf256_mul_m512(sp0, v_ga_inv);
        const __m512i mq0 = gf256_mul_m512(sq0, v_inv);
        const __m512i db0 = _mm512_xor_si512(mp0, mq0);
        const __m512i da0 = zmm_xor3(sp0, mp0, mq0);

        const __m512i mp1 = gf256_mul_m512(sp1, v_ga_inv);
        const __m512i mq1 = gf256_mul_m512(sq1, v_inv);
        const __m512i db1 = _mm512_xor_si512(mp1, mq1);
        const __m512i da1 = zmm_xor3(sp1, mp1, mq1);

        _mm512_storeu_si512(reinterpret_cast<__m512i*>(buf_a + cur), da0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(buf_b + cur), db0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(buf_a + cur + 64), da1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(buf_b + cur + 64), db1);
    }

    for (; pos + 64 <= len; pos += 64) {
        const size_t cur = offset + pos;
        const __m512i sp0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(buf_a + cur));
        const __m512i sq0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(buf_b + cur));

        const __m512i mp0 = gf256_mul_m512(sp0, v_ga_inv);
        const __m512i mq0 = gf256_mul_m512(sq0, v_inv);
        const __m512i db0 = _mm512_xor_si512(mp0, mq0);
        const __m512i da0 = zmm_xor3(sp0, mp0, mq0);

        _mm512_storeu_si512(reinterpret_cast<__m512i*>(buf_a + cur), da0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(buf_b + cur), db0);
    }

    if (pos + 32 <= len) {
        const size_t cur = offset + pos;
        const __m256i v_ga_inv256 = _mm512_castsi512_si256(v_ga_inv);
        const __m256i v_inv256 = _mm512_castsi512_si256(v_inv);
        const __m256i sp0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf_a + cur));
        const __m256i sq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf_b + cur));
        const __m256i mp0 = gf256_mul_m256(sp0, v_ga_inv256);
        const __m256i mq0 = gf256_mul_m256(sq0, v_inv256);
        const __m256i db0 = _mm256_xor_si256(mp0, mq0);
        const __m256i da0 = ymm_xor3(sp0, mp0, mq0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf_a + cur), da0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf_b + cur), db0);
        pos += 32;
    }

    for (; pos < len; ++pos) {
        const size_t cur = offset + pos;
        const uint8_t p = buf_a[cur];
        const uint8_t q = buf_b[cur];
        const uint8_t db = gf256_mul(coef_inv_diff, gf256_add(gf256_mul(coef_a_sp, p), q));
        buf_b[cur] = db;
        buf_a[cur] = static_cast<uint8_t>(p ^ db);
    }
}

namespace {

template <bool PlanarAltmap>
CHEETAH_NOINLINE void solve_two_data_inplace_gf65536_impl(uint8_t* __restrict buf_a,
                                                          uint8_t* __restrict buf_b,
                                                          TowerTwiddle tw_a,
                                                          TowerTwiddle tw_b,
                                                          size_t offset,
                                                          size_t len) noexcept {
    const __m512i va0 = zmm_broadcast_u8(tw_a.k0);
    const __m512i va1 = zmm_broadcast_u8(tw_a.k1);
    const __m512i va2 = zmm_broadcast_u8(tw_a.k2);
    const __m512i vb0 = zmm_broadcast_u8(tw_b.k0);
    const __m512i vb1 = zmm_broadcast_u8(tw_b.k1);
    const __m512i vb2 = zmm_broadcast_u8(tw_b.k2);
    const __m512i shuf = tower_deinterleave_shuffle_mask_512();

    size_t pos = 0;
    for (; pos + 128 <= len; pos += 128) {
        const size_t cur = offset + pos;
        const PlanarVec64 sp = PlanarAltmap ? tower_load_altmap_128B(buf_a + cur)
                                            : tower_load_interleaved_128B(buf_a + cur, shuf);
        const PlanarVec64 sq = PlanarAltmap ? tower_load_altmap_128B(buf_b + cur)
                                            : tower_load_interleaved_128B(buf_b + cur, shuf);

        const __m512i p0 = gf256_mul_m512(sp.lo, va0);
        const __m512i p1 = gf256_mul_m512(sp.hi, va1);
        const __m512i p2 = gf256_mul_m512(_mm512_xor_si512(sp.lo, sp.hi), va2);

        const __m512i q0 = gf256_mul_m512(sq.lo, vb0);
        const __m512i q1 = gf256_mul_m512(sq.hi, vb1);
        const __m512i q2 = gf256_mul_m512(_mm512_xor_si512(sq.lo, sq.hi), vb2);

        const __m512i db_lo = _mm512_xor_si512(zmm_xor3(p0, p1, q0), q1);
        const __m512i db_hi = _mm512_xor_si512(zmm_xor3(p0, p2, q0), q2);
        const __m512i da_lo = _mm512_xor_si512(sp.lo, db_lo);
        const __m512i da_hi = _mm512_xor_si512(sp.hi, db_hi);

        if constexpr (PlanarAltmap) {
            tower_store_altmap_128B(buf_a + cur, PlanarVec64{da_lo, da_hi});
            tower_store_altmap_128B(buf_b + cur, PlanarVec64{db_lo, db_hi});
        } else {
            tower_store_interleaved_128B(buf_a + cur, PlanarVec64{da_lo, da_hi});
            tower_store_interleaved_128B(buf_b + cur, PlanarVec64{db_lo, db_hi});
        }
    }

    if (pos + 64 <= len) {
        const size_t cur = offset + pos;
        auto* pa = reinterpret_cast<__m256i*>(buf_a + cur);
        auto* pb = reinterpret_cast<__m256i*>(buf_b + cur);
        const __m256i va0_256 = _mm512_castsi512_si256(va0);
        const __m256i va1_256 = _mm512_castsi512_si256(va1);
        const __m256i va2_256 = _mm512_castsi512_si256(va2);
        const __m256i vb0_256 = _mm512_castsi512_si256(vb0);
        const __m256i vb1_256 = _mm512_castsi512_si256(vb1);
        const __m256i vb2_256 = _mm512_castsi512_si256(vb2);

        __m256i sp_lo, sp_hi, sq_lo, sq_hi;
        if constexpr (PlanarAltmap) {
            sp_lo = _mm256_loadu_si256(pa);
            sp_hi = _mm256_loadu_si256(pa + 1);
            sq_lo = _mm256_loadu_si256(pb);
            sq_hi = _mm256_loadu_si256(pb + 1);
        } else {
            const PlanarVec32 p =
                tower_deinterleave_inlane_64B(_mm256_loadu_si256(pa), _mm256_loadu_si256(pa + 1));
            const PlanarVec32 q =
                tower_deinterleave_inlane_64B(_mm256_loadu_si256(pb), _mm256_loadu_si256(pb + 1));
            sp_lo = p.lo;
            sp_hi = p.hi;
            sq_lo = q.lo;
            sq_hi = q.hi;
        }

        const __m256i p0 = gf256_mul_m256(sp_lo, va0_256);
        const __m256i p1 = gf256_mul_m256(sp_hi, va1_256);
        const __m256i p2 = gf256_mul_m256(_mm256_xor_si256(sp_lo, sp_hi), va2_256);

        const __m256i q0 = gf256_mul_m256(sq_lo, vb0_256);
        const __m256i q1 = gf256_mul_m256(sq_hi, vb1_256);
        const __m256i q2 = gf256_mul_m256(_mm256_xor_si256(sq_lo, sq_hi), vb2_256);

        const __m256i db_lo = _mm256_xor_si256(ymm_xor3(p0, p1, q0), q1);
        const __m256i db_hi = _mm256_xor_si256(ymm_xor3(p0, p2, q0), q2);
        const __m256i da_lo = _mm256_xor_si256(sp_lo, db_lo);
        const __m256i da_hi = _mm256_xor_si256(sp_hi, db_hi);

        if constexpr (PlanarAltmap) {
            _mm256_storeu_si256(pa, da_lo);
            _mm256_storeu_si256(pa + 1, da_hi);
            _mm256_storeu_si256(pb, db_lo);
            _mm256_storeu_si256(pb + 1, db_hi);
        } else {
            __m256i out0, out1;
            tower_interleave_inlane_64B(PlanarVec32{da_lo, da_hi}, out0, out1);
            _mm256_storeu_si256(pa, out0);
            _mm256_storeu_si256(pa + 1, out1);
            tower_interleave_inlane_64B(PlanarVec32{db_lo, db_hi}, out0, out1);
            _mm256_storeu_si256(pb, out0);
            _mm256_storeu_si256(pb + 1, out1);
        }
    }
}

}  // namespace

void solve_two_data_inplace_gf65536_gfni(uint8_t* __restrict buf_a,
                                         uint8_t* __restrict buf_b,
                                         uint16_t coef_a_sp,
                                         uint16_t coef_inv_diff,
                                         uint8_t alpha,
                                         bool planar_altmap,
                                         size_t offset,
                                         size_t len) noexcept {
    if (len < 64u) return;
    const uint16_t w_a = tower_mul(coef_a_sp, coef_inv_diff, alpha);
    const TowerTwiddle tw_a = make_tower_twiddle(w_a, alpha);
    const TowerTwiddle tw_b = make_tower_twiddle(coef_inv_diff, alpha);
    if (planar_altmap) {
        solve_two_data_inplace_gf65536_impl<true>(buf_a, buf_b, tw_a, tw_b, offset, len);
    } else {
        solve_two_data_inplace_gf65536_impl<false>(buf_a, buf_b, tw_a, tw_b, offset, len);
    }
}

namespace {

// XFER-01: 4-KiB L1d conflict-free source micro-panel for set-aliased GF8 matmul.
// Packs JB=16 sources x TW=256 B (4 KiB contiguous stack panel, 1 L1d way/set, 0 WS growth)
// once per (jb, sub), hoists col_buf once per jb, and caps aliased dst tiles at 8 rows (<8,2>
// 128B wide tile = 16 ZMMs, 8 aliased dsts + 1 sp way = 9 <= 12-way Zen 5 L1d!).
CHEETAH_NOINLINE void gf256_matmul_aliased_packed_512(uint8_t* const* dsts,
                                                      uint32_t num_dst,
                                                      const uint8_t* const* srcs,
                                                      uint32_t num_src,
                                                      const uint8_t* row_major_mat,
                                                      size_t offset,
                                                      size_t len,
                                                      bool row0_is_ones,
                                                      bool col0_is_ones,
                                                      bool nt_store = false) noexcept {
    // 4-KiB L1D-packed source panel (`16 x 256 B`, `kPackJb = 16`) accumulates intermediate
    // `jb` batches in WB cache and streams the final `is_final` batch via NT stores when active.
    constexpr uint32_t kPackJb = 16u;
    constexpr size_t kPackTw = 256u;
    constexpr uint32_t kHoistGroups8 = 2u;  // hoist up to 16 dst rows once per jb
    alignas(64) uint8_t sp[kPackJb][kPackTw];
    const uint8_t* sp_ptrs[kPackJb];
    for (uint32_t j = 0u; j < kPackJb; ++j) sp_ptrs[j] = sp[j];

    uint8_t hoist8[kHoistGroups8][8u * kPackJb];
    uint8_t tail_col[8u * kPackJb];
    uint8_t rem_col[8u * kPackJb];
    uint8_t* dp[8];
    bool did_nt = false;

    auto pack_cb = [&](uint8_t* dst_cb, uint32_t r0, uint32_t rcnt, uint32_t jb, uint32_t jcnt) {
        for (uint32_t j = 0u; j < jcnt; ++j) {
            for (uint32_t r = 0u; r < rcnt; ++r) {
                dst_cb[j * rcnt + r] =
                    row_major_mat[static_cast<size_t>(r0 + r) * num_src + (jb + j)];
            }
        }
    };

    auto dispatch_tile = [&](uint32_t r0, uint32_t rcnt, const uint8_t* cb, uint32_t jcnt,
                             size_t cur_off, size_t p_len, size_t vec_len, bool first,
                             bool allow_nt_tile) {
        const bool blk_row0 = row0_is_ones && (r0 == 0u);
        const bool eff_col0 = first && col0_is_ones;
        for (uint32_t r = 0u; r < rcnt; ++r) dp[r] = dsts[r0 + r] + cur_off;
        size_t done_vec = 0u;
        if (allow_nt_tile) {
            const size_t nt_len = p_len & ~size_t{63u};
            if (nt_len > 0u) {
                bool aligned64 = true;
                for (uint32_t r = 0u; r < rcnt; ++r) {
                    if ((reinterpret_cast<uintptr_t>(dp[r]) & size_t{63u}) != 0u) {
                        aligned64 = false;
                        break;
                    }
                }
                if (aligned64) {
                    if (blk_row0) {
                        switch (rcnt) {
                            case 8: gf256_matmul_tile_wide<8, 2, true, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            case 6: gf256_matmul_tile_wide<6, 2, true, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            case 4: gf256_matmul_tile_wide<4, 4, true, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            case 3: gf256_matmul_tile_wide<3, 4, true, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            case 2: gf256_matmul_tile_wide<2, 4, true, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            case 1: gf256_matmul_tile_wide<1, 4, true, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            default: break;
                        }
                    } else {
                        switch (rcnt) {
                            case 8: gf256_matmul_tile_wide<8, 2, false, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            case 6: gf256_matmul_tile_wide<6, 2, false, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            case 4: gf256_matmul_tile_wide<4, 4, false, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            case 3: gf256_matmul_tile_wide<3, 4, false, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            case 2: gf256_matmul_tile_wide<2, 4, false, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            case 1: gf256_matmul_tile_wide<1, 4, false, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            default: break;
                        }
                    }
                    done_vec = nt_len;
                    did_nt = true;
                }
            }
        }
        if (vec_len > done_vec) {
            const size_t rem_vec = vec_len - done_vec;
            if (blk_row0) {
                switch (rcnt) {
                    case 8: gf256_matmul_tile_wide<8, 2, true>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    case 6: gf256_matmul_tile_wide<6, 2, true>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    case 4: gf256_matmul_tile_wide<4, 4, true>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    case 3: gf256_matmul_tile_wide<3, 4, true>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    case 2: gf256_matmul_tile_wide<2, 4, true>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    case 1: gf256_matmul_tile_wide<1, 4, true>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    default: break;
                }
            } else {
                switch (rcnt) {
                    case 8: gf256_matmul_tile_wide<8, 2, false>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    case 6: gf256_matmul_tile_wide<6, 2, false>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    case 4: gf256_matmul_tile_wide<4, 4, false>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    case 3: gf256_matmul_tile_wide<3, 4, false>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    case 2: gf256_matmul_tile_wide<2, 4, false>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    case 1: gf256_matmul_tile_wide<1, 4, false>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    default: break;
                }
            }
        }
        for (size_t pos = vec_len; pos < p_len; ++pos) {
            for (uint32_t r = 0u; r < rcnt; ++r) {
                uint8_t acc = first ? 0u : dp[r][pos];
                for (uint32_t j = 0u; j < jcnt; ++j) {
                    acc ^= gf256_mul(cb[j * rcnt + r], sp[j][pos]);
                }
                dp[r][pos] = acc;
            }
        }
    };

    const uint32_t rem_dst = num_dst & 7u;
    const uint32_t rem_r0 = num_dst - rem_dst;
    const bool single_rem_tile =
        (rem_dst == 6u || rem_dst == 4u || rem_dst == 3u || rem_dst == 2u || rem_dst == 1u);

    for (uint32_t jb = 0u; jb < num_src; ) {
        const uint32_t jcnt = min_u32(kPackJb, num_src - jb);
        const bool first = (jb == 0u);
        const bool is_final = (jb + jcnt == num_src);
        const bool allow_nt_batch = nt_store && is_final;
        for (uint32_t g = 0u; g < kHoistGroups8 && (g + 1u) * 8u <= num_dst; ++g) {
            pack_cb(hoist8[g], g * 8u, 8u, jb, jcnt);
        }
        if (single_rem_tile) {
            pack_cb(rem_col, rem_r0, rem_dst, jb, jcnt);
        }
        for (size_t sub = 0u; sub < len; ) {
            const size_t p_len = min_sz(kPackTw, len - sub);
            const size_t vec_len = p_len & ~size_t(31u);
            const size_t cur_off = offset + sub;
            for (uint32_t j = 0u; j < jcnt; ++j) {
                pack_panel_bytes_512(sp[j], srcs[jb + j] + cur_off, p_len);
            }
            uint32_t r0 = 0u;
            uint32_t g = 0u;
            while (num_dst - r0 >= 8u) {
                if (g < kHoistGroups8) {
                    dispatch_tile(r0, 8u, hoist8[g], jcnt, cur_off, p_len, vec_len, first,
                                  allow_nt_batch);
                } else {
                    pack_cb(tail_col, r0, 8u, jb, jcnt);
                    dispatch_tile(r0, 8u, tail_col, jcnt, cur_off, p_len, vec_len, first,
                                  allow_nt_batch);
                }
                r0 += 8u;
                ++g;
            }
            if (single_rem_tile && r0 == rem_r0) {
                dispatch_tile(r0, rem_dst, rem_col, jcnt, cur_off, p_len, vec_len, first,
                              allow_nt_batch);
                r0 += rem_dst;
            } else {
                while (num_dst - r0 >= 6u) { pack_cb(tail_col, r0, 6u, jb, jcnt); dispatch_tile(r0, 6u, tail_col, jcnt, cur_off, p_len, vec_len, first, allow_nt_batch); r0 += 6u; }
                while (num_dst - r0 >= 4u) { pack_cb(tail_col, r0, 4u, jb, jcnt); dispatch_tile(r0, 4u, tail_col, jcnt, cur_off, p_len, vec_len, first, allow_nt_batch); r0 += 4u; }
                while (num_dst - r0 >= 3u) { pack_cb(tail_col, r0, 3u, jb, jcnt); dispatch_tile(r0, 3u, tail_col, jcnt, cur_off, p_len, vec_len, first, allow_nt_batch); r0 += 3u; }
                while (num_dst - r0 >= 2u) { pack_cb(tail_col, r0, 2u, jb, jcnt); dispatch_tile(r0, 2u, tail_col, jcnt, cur_off, p_len, vec_len, first, allow_nt_batch); r0 += 2u; }
                while (num_dst - r0 >= 1u) { pack_cb(tail_col, r0, 1u, jb, jcnt); dispatch_tile(r0, 1u, tail_col, jcnt, cur_off, p_len, vec_len, first, allow_nt_batch); r0 += 1u; }
            }
            sub += p_len;
        }
        jb += jcnt;
    }
    if (did_nt) {
        _mm_sfence();
    }
}

// Low-row aliased GF8 helper (num_dst <= 16): caps source batch at 8 (zero memcpy, fits 12-way L1d)
// and caps dst tiles at 8 rows (<8,2> 128B wide tile) to eliminate 16-way L1d thrashing.
CHEETAH_NOINLINE void gf256_matmul_aliased_small_512(uint8_t* const* dsts,
                                                     uint32_t num_dst,
                                                     const uint8_t* const* srcs,
                                                     uint32_t num_src,
                                                     const uint8_t* row_major_mat,
                                                     size_t offset,
                                                     size_t len,
                                                     size_t chunk_bytes,
                                                     bool row0_is_ones,
                                                     bool col0_is_ones) noexcept {
    constexpr uint32_t kAliasedJb = 8u;
    const size_t c_step = (chunk_bytes > 0) ? min_sz(chunk_bytes, size_t{4096u}) : size_t{4096u};
    uint8_t col_buf[8u * kAliasedJb];
    auto run_row_block = [&](uint32_t r0, uint32_t rcnt) {
        const bool blk_row0 = row0_is_ones && (r0 == 0u);
        for (size_t c_off = 0; c_off < len; ) {
            const size_t c_len = min_sz(c_step, len - c_off);
            const size_t vec_len = c_len & ~size_t(31u);
            for (uint32_t jb = 0; jb < num_src; ) {
                const uint32_t jcnt = min_u32(kAliasedJb, num_src - jb);
                if (rcnt == 4u) {
                    const uint8_t* r0p = row_major_mat + static_cast<size_t>(r0) * num_src + jb;
                    const uint8_t* r1p = r0p + num_src;
                    const uint8_t* r2p = r1p + num_src;
                    const uint8_t* r3p = r2p + num_src;
                    uint32_t j = 0u;
                    for (; j + 4u <= jcnt; j += 4u) {
                        uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                        std::memcpy(&w0, r0p + j, 4u);
                        std::memcpy(&w1, r1p + j, 4u);
                        std::memcpy(&w2, r2p + j, 4u);
                        std::memcpy(&w3, r3p + j, 4u);
                        const __m128i t01 =
                            _mm_unpacklo_epi8(_mm_cvtsi32_si128(static_cast<int>(w0)),
                                              _mm_cvtsi32_si128(static_cast<int>(w1)));
                        const __m128i t23 =
                            _mm_unpacklo_epi8(_mm_cvtsi32_si128(static_cast<int>(w2)),
                                              _mm_cvtsi32_si128(static_cast<int>(w3)));
                        _mm_storeu_si128(
                            reinterpret_cast<__m128i*>(col_buf + static_cast<size_t>(j) * 4u),
                            _mm_unpacklo_epi16(t01, t23));
                    }
                    for (; j < jcnt; ++j) {
                        col_buf[j * 4u + 0u] = r0p[j];
                        col_buf[j * 4u + 1u] = r1p[j];
                        col_buf[j * 4u + 2u] = r2p[j];
                        col_buf[j * 4u + 3u] = r3p[j];
                    }
                } else {
                    for (uint32_t j = 0; j < jcnt; ++j) {
                        for (uint32_t r = 0; r < rcnt; ++r) {
                            col_buf[j * rcnt + r] =
                                row_major_mat[static_cast<size_t>(r0 + r) * num_src + (jb + j)];
                        }
                    }
                }
                const bool first = (jb == 0u);
                if (vec_len > 0) {
                    uint8_t* const* d_ptr = dsts + r0;
                    const uint8_t* const* s_ptr = srcs + jb;
                    if (blk_row0) {
                        switch (rcnt) {
                            case 8: gf256_matmul_tile_wide<8, 2, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 6: gf256_matmul_tile_wide<6, 2, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 4: gf256_matmul_tile_wide<4, 4, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 3: gf256_matmul_tile_wide<3, 4, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 2: gf256_matmul_tile_wide<2, 4, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 1: gf256_matmul_tile_wide<1, 4, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            default: break;
                        }
                    } else {
                        switch (rcnt) {
                            case 8: gf256_matmul_tile_wide<8, 2, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 6: gf256_matmul_tile_wide<6, 2, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 4: gf256_matmul_tile_wide<4, 4, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 3: gf256_matmul_tile_wide<3, 4, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 2: gf256_matmul_tile_wide<2, 4, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 1: gf256_matmul_tile_wide<1, 4, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            default: break;
                        }
                    }
                }
                for (size_t pos = vec_len; pos < c_len; ++pos) {
                    const size_t cur = offset + c_off + pos;
                    for (uint32_t r = 0; r < rcnt; ++r) {
                        uint8_t acc = first ? 0u : dsts[r0 + r][cur];
                        for (uint32_t j = 0; j < jcnt; ++j) {
                            acc ^= gf256_mul(col_buf[j * rcnt + r], srcs[jb + j][cur]);
                        }
                        dsts[r0 + r][cur] = acc;
                    }
                }
                jb += jcnt;
            }
            c_off += c_len;
        }
    };
    uint32_t r = 0;
    while (num_dst - r >= 8u) { run_row_block(r, 8u); r += 8u; }
    while (num_dst - r >= 6u) { run_row_block(r, 6u); r += 6u; }
    while (num_dst - r >= 4u) { run_row_block(r, 4u); r += 4u; }
    while (num_dst - r >= 3u) { run_row_block(r, 3u); r += 3u; }
    while (num_dst - r >= 2u) { run_row_block(r, 2u); r += 2u; }
    while (num_dst - r >= 1u) { run_row_block(r, 1u); r += 1u; }
}

// XFER-01: 2-KiB L1d conflict-free source micro-panel for set-aliased GF16 matmul.
CHEETAH_NOINLINE void gf65536_matmul_aliased_packed_512(uint8_t* const* dsts,
                                                        uint32_t num_dst,
                                                        const uint8_t* const* srcs,
                                                        uint32_t num_src,
                                                        const uint16_t* row_major_mat,
                                                        uint8_t alpha,
                                                        size_t offset,
                                                        size_t len,
                                                        bool planar_altmap,
                                                        size_t chunk_bytes,
                                                        bool row0_is_ones,
                                                        bool col0_is_ones) noexcept {
    constexpr uint32_t kPackJb = 6u;
    constexpr size_t kPackTw = 256u;
    alignas(64) uint8_t sp[kPackJb][kPackTw];
    const uint8_t* sp_ptrs[kPackJb];
    for (uint32_t j = 0u; j < kPackJb; ++j) sp_ptrs[j] = sp[j];

    // Direct hoisted PackedTowerKara64 (2 * 48 * 24 B = 2,304 B stack, 0 col_buf, 0 per-256B copies):
    //   hoist8[0] holds rows 0..7 (or single <=8-row tile);
    //   hoist8[1] holds rows 8..15 (or single tail tile in {1,2,3,4,6}, or scratch for >16 rows).
    PackedTowerKara64 hoist8[2u][8u * kPackJb];
    uint8_t* dp[8];
    (void)chunk_bytes;

    auto run_tile = [&](uint32_t r0, uint32_t rcnt, const PackedTowerKara64* cm,
                        uint32_t jcnt, size_t cur_off, size_t p_len, bool first) {
        const bool blk_row0 = row0_is_ones && (r0 == 0u);
        const bool eff_col0 = first && col0_is_ones;
        for (uint32_t r = 0u; r < rcnt; ++r) dp[r] = dsts[r0 + r] + cur_off;
        if (planar_altmap) {
            if (blk_row0) {
                switch (rcnt) {
                    case 8: gf65536_matmul_tile_128B<8, true, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 6: gf65536_matmul_tile_128B<6, true, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 4: gf65536_matmul_tile_128B<4, true, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 3: gf65536_matmul_tile_128B<3, true, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 2: gf65536_matmul_tile_128B<2, true, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 1: gf65536_matmul_tile_128B<1, true, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    default: break;
                }
            } else {
                switch (rcnt) {
                    case 8: gf65536_matmul_tile_128B<8, true, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 6: gf65536_matmul_tile_128B<6, true, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 4: gf65536_matmul_tile_128B<4, true, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 3: gf65536_matmul_tile_128B<3, true, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 2: gf65536_matmul_tile_128B<2, true, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 1: gf65536_matmul_tile_128B<1, true, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    default: break;
                }
            }
        } else {
            if (blk_row0) {
                switch (rcnt) {
                    case 8: gf65536_matmul_tile_128B<8, false, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 6: gf65536_matmul_tile_128B<6, false, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 4: gf65536_matmul_tile_128B<4, false, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 3: gf65536_matmul_tile_128B<3, false, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 2: gf65536_matmul_tile_128B<2, false, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 1: gf65536_matmul_tile_128B<1, false, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    default: break;
                }
            } else {
                switch (rcnt) {
                    case 8: gf65536_matmul_tile_128B<8, false, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 6: gf65536_matmul_tile_128B<6, false, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 4: gf65536_matmul_tile_128B<4, false, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 3: gf65536_matmul_tile_128B<3, false, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 2: gf65536_matmul_tile_128B<2, false, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 1: gf65536_matmul_tile_128B<1, false, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    default: break;
                }
            }
        }
    };

    auto pack_tw = [&](PackedTowerKara64* dst_cm, uint32_t r0, uint32_t rcnt, uint32_t jb,
                       uint32_t jcnt) {
        for (uint32_t j = 0u; j < jcnt; ++j) {
            for (uint32_t r = 0u; r < rcnt; ++r) {
                const uint16_t w = row_major_mat[static_cast<size_t>(r0 + r) * num_src + (jb + j)];
                dst_cm[j * rcnt + r] = make_tower_kara64_prefold(w, alpha);
            }
        }
    };

    auto is_single_tile = [](uint32_t n) noexcept -> bool {
        return n == 8u || n == 6u || n == 4u || n == 3u || n == 2u || n == 1u;
    };

    for (uint32_t jb = 0u; jb < num_src; ) {
        const uint32_t jcnt = min_u32(kPackJb, num_src - jb);
        const bool first = (jb == 0u);
        const bool hoist_g0 = (num_dst >= 8u);
        const uint32_t rem_after_8 = hoist_g0 ? (num_dst - 8u) : num_dst;
        const bool hoist_only_rem = (!hoist_g0 && is_single_tile(num_dst));
        const bool hoist_g1 = (hoist_g0 && num_dst <= 16u && is_single_tile(rem_after_8));

        if (hoist_g0) pack_tw(hoist8[0], 0u, 8u, jb, jcnt);
        else if (hoist_only_rem) pack_tw(hoist8[0], 0u, num_dst, jb, jcnt);
        if (hoist_g1) pack_tw(hoist8[1], 8u, rem_after_8, jb, jcnt);

        for (size_t sub = 0u; sub < len; ) {
            const size_t p_len = min_sz(kPackTw, len - sub);
            const size_t cur_off = offset + sub;
            for (uint32_t j = 0u; j < jcnt; ++j) {
                pack_panel_bytes_512(sp[j], srcs[jb + j] + cur_off, p_len);
            }
            if (hoist_only_rem) {
                run_tile(0u, num_dst, hoist8[0], jcnt, cur_off, p_len, first);
            } else if (hoist_g0 && (rem_after_8 == 0u || hoist_g1)) {
                run_tile(0u, 8u, hoist8[0], jcnt, cur_off, p_len, first);
                if (hoist_g1) run_tile(8u, rem_after_8, hoist8[1], jcnt, cur_off, p_len, first);
            } else {
                uint32_t r0 = 0u;
                if (hoist_g0) {
                    run_tile(0u, 8u, hoist8[0], jcnt, cur_off, p_len, first);
                    r0 = 8u;
                }
                while (num_dst - r0 >= 8u) { pack_tw(hoist8[1], r0, 8u, jb, jcnt); run_tile(r0, 8u, hoist8[1], jcnt, cur_off, p_len, first); r0 += 8u; }
                while (num_dst - r0 >= 6u) { pack_tw(hoist8[1], r0, 6u, jb, jcnt); run_tile(r0, 6u, hoist8[1], jcnt, cur_off, p_len, first); r0 += 6u; }
                while (num_dst - r0 >= 4u) { pack_tw(hoist8[1], r0, 4u, jb, jcnt); run_tile(r0, 4u, hoist8[1], jcnt, cur_off, p_len, first); r0 += 4u; }
                while (num_dst - r0 >= 3u) { pack_tw(hoist8[1], r0, 3u, jb, jcnt); run_tile(r0, 3u, hoist8[1], jcnt, cur_off, p_len, first); r0 += 3u; }
                while (num_dst - r0 >= 2u) { pack_tw(hoist8[1], r0, 2u, jb, jcnt); run_tile(r0, 2u, hoist8[1], jcnt, cur_off, p_len, first); r0 += 2u; }
                while (num_dst - r0 >= 1u) { pack_tw(hoist8[1], r0, 1u, jb, jcnt); run_tile(r0, 1u, hoist8[1], jcnt, cur_off, p_len, first); r0 += 1u; }
            }
            sub += p_len;
        }
        jb += jcnt;
    }
}
}  // namespace

CHEETAH_NOINLINE static void transpose_col_block_outofline(
    uint8_t* __restrict col_buf,
    const uint8_t* __restrict row_major_mat,
    uint32_t num_src,
    uint32_t r0,
    uint32_t rcnt,
    uint32_t jb,
    uint32_t jcnt) noexcept {
    if (rcnt == 4u) {
        const uint8_t* r0p = row_major_mat + static_cast<size_t>(r0) * num_src + jb;
        const uint8_t* r1p = r0p + num_src;
        const uint8_t* r2p = r1p + num_src;
        const uint8_t* r3p = r2p + num_src;
        uint32_t j = 0u;
        for (; j + 4u <= jcnt; j += 4u) {
            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
            std::memcpy(&w0, r0p + j, 4u);
            std::memcpy(&w1, r1p + j, 4u);
            std::memcpy(&w2, r2p + j, 4u);
            std::memcpy(&w3, r3p + j, 4u);
            const __m128i t01 =
                _mm_unpacklo_epi8(_mm_cvtsi32_si128(static_cast<int>(w0)),
                                  _mm_cvtsi32_si128(static_cast<int>(w1)));
            const __m128i t23 =
                _mm_unpacklo_epi8(_mm_cvtsi32_si128(static_cast<int>(w2)),
                                  _mm_cvtsi32_si128(static_cast<int>(w3)));
            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(col_buf + static_cast<size_t>(j) * 4u),
                _mm_unpacklo_epi16(t01, t23));
        }
        for (; j < jcnt; ++j) {
            col_buf[j * 4u + 0u] = r0p[j];
            col_buf[j * 4u + 1u] = r1p[j];
            col_buf[j * 4u + 2u] = r2p[j];
            col_buf[j * 4u + 3u] = r3p[j];
        }
    } else {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (uint32_t j = 0; j < jcnt; ++j) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
            for (uint32_t r = 0; r < rcnt; ++r) {
                col_buf[j * rcnt + r] =
                    row_major_mat[static_cast<size_t>(r0 + r) * num_src + (jb + j)];
            }
        }
    }
}

static CHEETAH_FORCE_INLINE void dispatch_nt_tiles_512_helper(
    bool blk_row0,
    uint32_t rcnt,
    uint8_t* const* d_ptr,
    const uint8_t* const* s_ptr,
    const uint8_t* col_buf,
    uint32_t jcnt,
    size_t off,
    size_t nt_len,
    bool fb,
    bool col0_is_ones) noexcept {
    if (blk_row0) {
        switch (rcnt) {
            case 16: gf256_matmul_tile_64B<16, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 12: gf256_matmul_tile_64B<12, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 8:  gf256_matmul_tile_wide<8, 2, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 7:  gf256_matmul_tile_wide<7, 2, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 6:  gf256_matmul_tile_wide<6, 2, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 5:  gf256_matmul_tile_wide<5, 2, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 4:  gf256_matmul_tile_wide<4, 4, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 3:  gf256_matmul_tile_wide<3, 4, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 2:  gf256_matmul_tile_wide<2, 4, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 1:  gf256_matmul_tile_wide<1, 4, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            default: break;
        }
    } else {
        switch (rcnt) {
            case 16: gf256_matmul_tile_64B<16, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 12: gf256_matmul_tile_64B<12, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 8:  gf256_matmul_tile_wide<8, 2, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 7:  gf256_matmul_tile_wide<7, 2, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 6:  gf256_matmul_tile_wide<6, 2, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 5:  gf256_matmul_tile_wide<5, 2, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 4:  gf256_matmul_tile_wide<4, 4, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 3:  gf256_matmul_tile_wide<3, 4, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 2:  gf256_matmul_tile_wide<2, 4, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 1:  gf256_matmul_tile_wide<1, 4, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            default: break;
        }
    }
}

void gf256_matmul_dispatch_range(uint8_t* const* dsts,
                                 uint32_t num_dst,
                                 const uint8_t* const* srcs,
                                 uint32_t num_src,
                                 const uint8_t* row_major_mat,
                                 size_t offset,
                                 size_t len,
                                 size_t chunk_bytes,
                                 bool row0_is_ones,
                                 bool col0_is_ones,
                                 bool nt_store) noexcept {
    if (num_dst == 0 || len == 0) return;
    if (num_src == 0) {
        for (uint32_t r = 0; r < num_dst; ++r) std::memset(dsts[r] + offset, 0, len);
        return;
    }
    const bool aliased =
        (num_src >= 12u && len >= 1024u &&
         matmul_ptrs_l2_aliased(srcs[0], srcs[1], srcs[2], srcs[3])) ||
        (!row0_is_ones && num_dst >= 9u && num_src > 8u && num_src + num_dst >= 16u &&
         len >= 16384u &&
         ((num_dst >= 16u && matmul_ptrs_l2_aliased(srcs[0], srcs[1], srcs[2], srcs[3])) ||
          matmul_ptrs_l2_64k_aliased(srcs[0], srcs[1], srcs[2], srcs[3])));
    // For single-pass NT writes with <= 8 dst rows (e.g. 16+4 cold DRAM encode/decode),
    // bypass the aliased helpers completely: NT stores allocate 0 L1D/L2 ways, each source
    // is streamed once with zero cross-tile reuse, and skipping `sp` packing avoids memcpy.
    if (aliased && !(nt_store && num_dst <= 8u && num_src <= kSourceBatch)) [[unlikely]] {
        if (num_dst >= 9u) {
            gf256_matmul_aliased_packed_512(dsts, num_dst, srcs, num_src, row_major_mat, offset,
                                            len, row0_is_ones, col0_is_ones, nt_store);
        } else {
            gf256_matmul_aliased_small_512(dsts, num_dst, srcs, num_src, row_major_mat, offset,
                                           len, chunk_bytes, row0_is_ones, col0_is_ones);
        }
        return;
    }
    const bool single_pass_tile =
        (num_src <= kSourceBatch) &&
        (num_dst <= 8u || num_dst == 12u || num_dst == 16u);
    const size_t c_step = (single_pass_tile || chunk_bytes == 0u) ? len : chunk_bytes;
    const bool allow_nt = nt_store;
    bool did_nt = false;

    uint8_t col_buf[16u * kSourceBatch];

    auto transpose_col_block = [&](uint32_t r0, uint32_t rcnt, uint32_t jb, uint32_t jcnt) noexcept {
        transpose_col_block_outofline(col_buf, row_major_mat, num_src, r0, rcnt, jb, jcnt);
    };

    auto run_row_block = [&](uint32_t r0, uint32_t rcnt) {
        const bool blk_row0 = row0_is_ones && (r0 == 0u);
        const bool single_jb = (num_src <= kSourceBatch);
        if (single_jb) {
            transpose_col_block(r0, rcnt, 0u, num_src);
        }
        for (size_t c_off = 0; c_off < len; c_off += c_step) {
            const size_t c_len = min_sz(c_step, len - c_off);
            const size_t vec_len = c_len & ~size_t(31u);
            for (uint32_t jb = 0; jb < num_src; jb += kSourceBatch) {
                const uint32_t jcnt = min_u32(kSourceBatch, num_src - jb);
                if (!single_jb) {
                    transpose_col_block(r0, rcnt, jb, jcnt);
                }
                const bool first = (jb == 0u);
                const bool is_final = (jb + jcnt == num_src);
                uint8_t* const* d_ptr = dsts + r0;
                const uint8_t* const* s_ptr = srcs + jb;
                size_t done_vec = 0u;
                if (allow_nt && is_final) {
                    const size_t nt_len = c_len & ~size_t{63u};
                    if (nt_len > 0u) {
                        bool aligned64 = true;
                        for (uint32_t r = 0; r < rcnt; ++r) {
                            if (((reinterpret_cast<uintptr_t>(d_ptr[r]) + offset + c_off) & size_t{63u}) != 0u) {
                                aligned64 = false;
                                break;
                            }
                        }
                        if (aligned64) {
                            if (first) [[likely]] {
                                dispatch_nt_tiles_512_helper(blk_row0, rcnt, d_ptr, s_ptr, col_buf, jcnt, offset + c_off, nt_len, true, col0_is_ones);
                            } else {
                                dispatch_nt_tiles_512_helper(blk_row0, rcnt, d_ptr, s_ptr, col_buf, jcnt, offset + c_off, nt_len, false, col0_is_ones);
                            }
                            done_vec = nt_len;
                            did_nt = true;
                        }
                    }
                }
                if (vec_len > done_vec) {
                    const size_t rem_vec = vec_len - done_vec;
                    const size_t rem_off = offset + c_off + done_vec;
                    if (blk_row0) {
                        switch (rcnt) {
                            case 16: gf256_matmul_tile_64B<16, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 12: gf256_matmul_tile_64B<12, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 8:  gf256_matmul_tile_wide<8, 2, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 7:  gf256_matmul_tile_wide<7, 2, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 6:  gf256_matmul_tile_wide<6, 2, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 5:  gf256_matmul_tile_wide<5, 2, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 4:  gf256_matmul_tile_wide<4, 4, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 3:  gf256_matmul_tile_wide<3, 4, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 2:  gf256_matmul_tile_wide<2, 4, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 1:  gf256_matmul_tile_wide<1, 4, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            default: break;
                        }
                    } else {
                        switch (rcnt) {
                            case 16: gf256_matmul_tile_64B<16, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 12: gf256_matmul_tile_64B<12, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 8:  gf256_matmul_tile_wide<8, 2, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 7:  gf256_matmul_tile_wide<7, 2, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 6:  gf256_matmul_tile_wide<6, 2, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 5:  gf256_matmul_tile_wide<5, 2, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 4:  gf256_matmul_tile_wide<4, 4, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 3:  gf256_matmul_tile_wide<3, 4, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 2:  gf256_matmul_tile_wide<2, 4, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 1:  gf256_matmul_tile_wide<1, 4, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            default: break;
                        }
                    }
                }
                for (size_t pos = vec_len; pos < c_len; ++pos) {
                    const size_t cur = offset + c_off + pos;
                    for (uint32_t r = 0; r < rcnt; ++r) {
                        uint8_t acc = first ? 0u : dsts[r0 + r][cur];
                        for (uint32_t j = 0; j < jcnt; ++j) {
                            acc ^= gf256_mul(col_buf[j * rcnt + r], srcs[jb + j][cur]);
                        }
                        dsts[r0 + r][cur] = acc;
                    }
                }
            }
        }
    };

    uint32_t r = 0;
    while (r + 16u <= num_dst) { run_row_block(r, 16u); r += 16u; }
    while (r + 12u <= num_dst) { run_row_block(r, 12u); r += 12u; }
    while (r + 8u <= num_dst)  { run_row_block(r, 8u);  r += 8u;  }
    while (r + 7u <= num_dst)  { run_row_block(r, 7u);  r += 7u;  }
    while (r + 6u <= num_dst)  { run_row_block(r, 6u);  r += 6u;  }
    while (r + 5u <= num_dst)  { run_row_block(r, 5u);  r += 5u;  }
    while (r + 4u <= num_dst)  { run_row_block(r, 4u);  r += 4u;  }
    while (r + 3u <= num_dst)  { run_row_block(r, 3u);  r += 3u;  }
    while (r + 2u <= num_dst)  { run_row_block(r, 2u);  r += 2u;  }
    while (r + 1u <= num_dst)  { run_row_block(r, 1u);  r += 1u;  }
    if (did_nt) {
        _mm_sfence();
    }
}

void gf256_encode_1pass_pretransposed(uint8_t* const* __restrict dsts,
                                      uint32_t num_dst,
                                      const uint8_t* const* __restrict srcs,
                                      uint32_t num_src,
                                      const uint8_t* __restrict col_mat,
                                      size_t offset,
                                      size_t len,
                                      bool row0_is_ones,
                                      bool col0_is_ones) noexcept {
    if (num_dst == 0u || len == 0u) [[unlikely]] return;
    if (num_src == 0u) [[unlikely]] {
        for (uint32_t r = 0u; r < num_dst; ++r) std::memset(dsts[r] + offset, 0, len);
        return;
    }
    if (row0_is_ones && col0_is_ones) [[likely]] {
        switch (num_dst) {
            case 1u:
                raid5_xor_stripe(dsts[0], srcs, num_src, offset, len, true);
                return;
            case 2u:
                gf256_encode_1pass_wide_512<2, 4, true, true>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 4u:
                gf256_encode_4row_1pass_512(dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 3u:
                gf256_encode_1pass_wide_512<3, 4, true, true>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 5u:
                gf256_encode_1pass_wide_512<5, 2, true, true>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 6u:
                gf256_encode_1pass_wide_512<6, 2, true, true>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 7u:
                gf256_encode_1pass_wide_512<7, 2, true, true>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 8u:
                gf256_encode_1pass_wide_512<8, 2, true, true>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            default:
                break;
        }
    }
    if (row0_is_ones) {
        switch (num_dst) {
            case 1u:
                raid5_xor_stripe(dsts[0], srcs, num_src, offset, len, true);
                return;
            case 2u:
                gf256_encode_1pass_wide_512<2, 4, true, false>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 4u:
                gf256_encode_1pass_wide_512<4, 4, true, false>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 3u:
                gf256_encode_1pass_wide_512<3, 4, true, false>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 5u:
                gf256_encode_1pass_wide_512<5, 2, true, false>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 6u:
                gf256_encode_1pass_wide_512<6, 2, true, false>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 7u:
                gf256_encode_1pass_wide_512<7, 2, true, false>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 8u:
                gf256_encode_1pass_wide_512<8, 2, true, false>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            default:
                break;
        }
    } else if (col0_is_ones) {
        switch (num_dst) {
            case 1u:
                gf256_encode_1pass_wide_512<1, 4, false, true>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 2u:
                gf256_encode_1pass_wide_512<2, 4, false, true>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 4u:
                gf256_encode_1pass_wide_512<4, 4, false, true>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 3u:
                gf256_encode_1pass_wide_512<3, 4, false, true>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 5u:
                gf256_encode_1pass_wide_512<5, 2, false, true>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 6u:
                gf256_encode_1pass_wide_512<6, 2, false, true>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 7u:
                gf256_encode_1pass_wide_512<7, 2, false, true>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 8u:
                gf256_encode_1pass_wide_512<8, 2, false, true>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            default:
                break;
        }
    } else {
        switch (num_dst) {
            case 1u:
                gf256_encode_1pass_wide_512<1, 4, false, false>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 2u:
                gf256_encode_1pass_wide_512<2, 4, false, false>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 4u:
                gf256_encode_1pass_wide_512<4, 4, false, false>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 3u:
                gf256_encode_1pass_wide_512<3, 4, false, false>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 5u:
                gf256_encode_1pass_wide_512<5, 2, false, false>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 6u:
                gf256_encode_1pass_wide_512<6, 2, false, false>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 7u:
                gf256_encode_1pass_wide_512<7, 2, false, false>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            case 8u:
                gf256_encode_1pass_wide_512<8, 2, false, false>(
                    dsts, srcs, col_mat, num_src, offset, len);
                return;
            default:
                break;
        }
    }
}

static CHEETAH_NOINLINE void gf65536_matmul_unaliased_512(uint8_t* const* dsts,
                                                          uint32_t num_dst,
                                                          const uint8_t* const* srcs,
                                                          uint32_t num_src,
                                                          const uint16_t* row_major_mat,
                                                          uint8_t alpha,
                                                          size_t offset,
                                                          size_t bulk_len,
                                                          bool planar_altmap,
                                                          size_t chunk_bytes,
                                                          bool row0_is_ones,
                                                          bool col0_is_ones,
                                                          bool nt_store) noexcept {
    // 128-entry PackedTowerKara64 (3,072 B stack <= 12,288 B worker limit):
    //   num_dst <= 4 -> j_batch = 32 (4 * 32 = 128 entries; 16+4 and 28+4 remain single-batch!)
    //   num_dst >= 5 -> j_batch = 16 (8 * 16 = 128 entries; 16 * 16 KiB = 256 KiB L2-resident!)
    const uint32_t j_batch = (num_dst <= 4u) ? 32u : 16u;
    constexpr uint32_t max_rows = 8u;
    size_t c_step = bulk_len;
    if (chunk_bytes > 0u) {
        c_step = (chunk_bytes >= size_t{128u}) ? (chunk_bytes & ~size_t{63u}) : size_t{64u};
    } else if ((num_dst > max_rows || num_src > j_batch) &&
               static_cast<size_t>(num_src) * bulk_len >= (size_t{512u} << 10)) {
        c_step = size_t{16384u};
    }
    if (c_step == 0u) c_step = bulk_len;

    const bool single_jb = (num_src <= j_batch);
    bool did_nt = false;
    PackedTowerKara64 col_buf[128u];

    auto pack_block = [&](uint32_t r0, uint32_t rcnt, uint32_t jb, uint32_t jcnt) noexcept {
        for (uint32_t j = 0u; j < jcnt; ++j) {
            for (uint32_t r = 0u; r < rcnt; ++r) {
                const uint16_t w = row_major_mat[static_cast<size_t>(r0 + r) * num_src + (jb + j)];
                col_buf[j * rcnt + r] = make_tower_kara64_prefold(w, alpha);
            }
        }
    };

    auto exec_tile = [&](uint32_t r0, uint32_t rcnt, uint32_t jb, uint32_t jcnt,
                         size_t c_off, size_t c_len) noexcept {
        const bool blk_row0 = row0_is_ones && (r0 == 0u);
        const bool first = (jb == 0u);
        const bool is_final = (jb + jcnt == num_src);
        uint8_t* const* d_ptr = dsts + r0;
        const uint8_t* const* s_ptr = srcs + jb;
        bool use_nt64 = nt_store && first && is_final && (c_len >= 64u);
        if (use_nt64) {
            for (uint32_t r = 0u; r < rcnt; ++r) {
                if (((reinterpret_cast<uintptr_t>(d_ptr[r]) + offset + c_off) & size_t{63u}) != 0u) {
                    use_nt64 = false;
                    break;
                }
            }
            did_nt |= use_nt64;
        }
        const bool eff_col0 = first && col0_is_ones;
        if (planar_altmap) {
            if (blk_row0) {
                switch (rcnt) {
                    case 8: gf65536_matmul_tile_128B<8, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 6: gf65536_matmul_tile_128B<6, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 4: gf65536_matmul_tile_128B<4, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 3: gf65536_matmul_tile_128B<3, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 2: gf65536_matmul_tile_128B<2, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 1: gf65536_matmul_tile_128B<1, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    default: break;
                }
            } else {
                switch (rcnt) {
                    case 8: gf65536_matmul_tile_128B<8, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 6: gf65536_matmul_tile_128B<6, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 4: gf65536_matmul_tile_128B<4, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 3: gf65536_matmul_tile_128B<3, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 2: gf65536_matmul_tile_128B<2, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 1: gf65536_matmul_tile_128B<1, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    default: break;
                }
            }
        } else {
            if (blk_row0) {
                switch (rcnt) {
                    case 8: gf65536_matmul_tile_128B<8, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 6: gf65536_matmul_tile_128B<6, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 4: gf65536_matmul_tile_128B<4, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 3: gf65536_matmul_tile_128B<3, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 2: gf65536_matmul_tile_128B<2, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 1: gf65536_matmul_tile_128B<1, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    default: break;
                }
            } else {
                switch (rcnt) {
                    case 8: gf65536_matmul_tile_128B<8, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 6: gf65536_matmul_tile_128B<6, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 4: gf65536_matmul_tile_128B<4, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 3: gf65536_matmul_tile_128B<3, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 2: gf65536_matmul_tile_128B<2, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    case 1: gf65536_matmul_tile_128B<1, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, eff_col0, use_nt64); break;
                    default: break;
                }
            }
        }
    };

    if (single_jb && num_dst <= max_rows) {
        uint32_t r0 = 0u;
        auto run_single = [&](uint32_t rcnt) {
            pack_block(r0, rcnt, 0u, num_src);
            for (size_t c_off = 0u; c_off < bulk_len; c_off += c_step) {
                exec_tile(r0, rcnt, 0u, num_src, c_off, min_sz(c_step, bulk_len - c_off));
            }
            r0 += rcnt;
        };
        if (num_dst == 8u) run_single(8u);
        else {
            while (r0 + 6u <= num_dst) run_single(6u);
            while (r0 + 4u <= num_dst) run_single(4u);
            while (r0 + 3u <= num_dst) run_single(3u);
            while (r0 + 2u <= num_dst) run_single(2u);
            while (r0 + 1u <= num_dst) run_single(1u);
        }
    } else {
        for (size_t c_off = 0u; c_off < bulk_len; c_off += c_step) {
            const size_t c_len = min_sz(c_step, bulk_len - c_off);
            auto run_row_group = [&](uint32_t r0, uint32_t rcnt) {
                for (uint32_t jb = 0u; jb < num_src; jb += j_batch) {
                    const uint32_t jcnt = min_u32(j_batch, num_src - jb);
                    pack_block(r0, rcnt, jb, jcnt);
                    exec_tile(r0, rcnt, jb, jcnt, c_off, c_len);
                }
            };
            uint32_t r = 0u;
            while (r + 8u <= num_dst) { run_row_group(r, 8u); r += 8u; }
            while (r + 6u <= num_dst) { run_row_group(r, 6u); r += 6u; }
            while (r + 4u <= num_dst) { run_row_group(r, 4u); r += 4u; }
            while (r + 3u <= num_dst) { run_row_group(r, 3u); r += 3u; }
            while (r + 2u <= num_dst) { run_row_group(r, 2u); r += 2u; }
            while (r + 1u <= num_dst) { run_row_group(r, 1u); r += 1u; }
        }
    }
    if (did_nt) _mm_sfence();
}

void gf65536_matmul_dispatch_range(uint8_t* const* dsts,
                                   uint32_t num_dst,
                                   const uint8_t* const* srcs,
                                   uint32_t num_src,
                                   const uint16_t* row_major_mat,
                                   uint8_t alpha,
                                   size_t offset,
                                   size_t len,
                                   bool planar_altmap,
                                   size_t chunk_bytes,
                                   bool row0_is_ones,
                                   bool col0_is_ones,
                                   bool nt_store) noexcept {
    if (num_dst == 0 || len == 0) return;
    if (num_src == 0) {
        for (uint32_t r = 0; r < num_dst; ++r) std::memset(dsts[r] + offset, 0, len);
        return;
    }
    const size_t bulk_len = len & ~size_t{63u};
    const size_t tail_len = len & size_t{63u};
    if (bulk_len > 0u) {
        const bool aliased = (num_src >= 12u) && (bulk_len >= 1024u) &&
                             matmul_ptrs_l2_aliased(srcs[0], srcs[1], srcs[2], srcs[3]);
        const bool aliased_64k = aliased && (bulk_len >= 65536u) &&
                                 matmul_ptrs_l2_64k_aliased(srcs[0], srcs[1], srcs[2], srcs[3]);
        if (!nt_store && ((aliased && num_dst >= 9u) || (aliased_64k && num_dst >= 4u))) [[unlikely]] {
            gf65536_matmul_aliased_packed_512(dsts, num_dst, srcs, num_src, row_major_mat, alpha,
                                              offset, bulk_len, planar_altmap, chunk_bytes,
                                              row0_is_ones, col0_is_ones);
        } else {
            gf65536_matmul_unaliased_512(dsts, num_dst, srcs, num_src, row_major_mat, alpha,
                                         offset, bulk_len, planar_altmap, chunk_bytes,
                                         row0_is_ones, col0_is_ones, nt_store);
        }
    }
    if (tail_len >= 2u) [[unlikely]] {
        gf65536_matmul_tail_lt64_scalar(dsts, num_dst, srcs, num_src, row_major_mat, alpha,
                                        offset + bulk_len, tail_len, planar_altmap);
    }
}

bool gf256_build_cauchy_merged_repair_gfni(uint8_t* merged_mat,
                                           const uint32_t* erased_data,
                                           uint32_t ed,
                                           const uint32_t* surv_data,
                                           uint32_t sd,
                                           const uint32_t* surv_parity,
                                           uint32_t K) noexcept {
    if (ed == 0u) return true;
    if (!merged_mat || !erased_data || !surv_data || !surv_parity ||
        sd + ed != K || ed > 16u || K == 0u || K > 64u) {
        return false;
    }

    alignas(16) uint8_t x_arr[16]{};
    alignas(16) uint8_t y_arr[16]{};
    alignas(16) uint8_t s_arr[80]{};
    alignas(16) uint8_t w_arr[80]{};
    alignas(16) uint8_t alpha_arr[16]{};

    for (uint32_t b = 0u; b < ed; ++b) {
        if (erased_data[b] >= K) return false;
        x_arr[b] = gf256_affine_eval_scalar(static_cast<uint8_t>(erased_data[b]), kPascalIso11B11D, 0u);
    }
    for (uint32_t c = 0u; c < sd; ++c) {
        if (surv_data[c] >= K) return false;
        s_arr[c] = gf256_affine_eval_scalar(static_cast<uint8_t>(surv_data[c]), kPascalIso11B11D, 0u);
    }
    for (uint32_t a = 0u; a < ed; ++a) {
        const uint32_t yv = K + surv_parity[a];
        if (yv >= 256u) return false;
        const uint8_t yt = gf256_affine_eval_scalar(static_cast<uint8_t>(yv), kPascalIso11B11D, 0u);
        y_arr[a] = yt;
        s_arr[sd + a] = yt;
    }

    const __m128i vid = _mm_set1_epi64x(static_cast<long long>(kGF256AffineIdentity));
    const __m128i viso = _mm_set1_epi64x(static_cast<long long>(kPascalIso11B11D));
    const __m128i vzero = _mm_setzero_si128();
    const __m128i vone = _mm_set1_epi8(1);
    const __m128i vk = _mm_set1_epi8(static_cast<char>(
        gf256_affine_eval_scalar(static_cast<uint8_t>(K), kPascalIso11B11D, 0u)));
    const __m128i vidx = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m128i vx = _mm_load_si128(reinterpret_cast<const __m128i*>(x_arr));
    const __m128i vy = _mm_load_si128(reinterpret_cast<const __m128i*>(y_arr));
    const uint32_t ed_mask = (uint32_t{1u} << ed) - 1u;

    // alpha[b] = prod_a (X[b] ^ Y[a]) / ((K ^ X[b]) * prod_{u != b} (X[b] ^ X[u]))
    __m128i a_num = vone;
    __m128i a_den = _mm_xor_si128(vx, vk);
    for (uint32_t u = 0u; u < ed; ++u) {
        const __m128i vy_u = _mm_set1_epi8(static_cast<char>(y_arr[u]));
        const __m128i vx_u = _mm_set1_epi8(static_cast<char>(x_arr[u]));
        a_num = _mm_gf2p8mul_epi8(a_num, _mm_xor_si128(vx, vy_u));
        const __m128i eq_u = _mm_cmpeq_epi8(vidx, _mm_set1_epi8(static_cast<char>(u)));
        const __m128i diff_x = _mm_sub_epi8(_mm_xor_si128(vx, vx_u), eq_u);
        a_den = _mm_gf2p8mul_epi8(a_den, diff_x);
    }
    if ((static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(a_den, vzero))) & ed_mask) != 0u) {
        return false;
    }
    const __m128i valpha = _mm_gf2p8mul_epi8(a_num, _mm_gf2p8affineinv_epi64_epi8(a_den, vid, 0));
    _mm_store_si128(reinterpret_cast<__m128i*>(alpha_arr), valpha);

    // beta[a] = K * prod_b (Y[a] ^ X[b]) / (Y[a] * prod_{v != a} (Y[a] ^ Y[v]))
    __m128i b_num = vk;
    __m128i b_den = vy;
    for (uint32_t v = 0u; v < ed; ++v) {
        const __m128i vx_v = _mm_set1_epi8(static_cast<char>(x_arr[v]));
        const __m128i vy_v = _mm_set1_epi8(static_cast<char>(y_arr[v]));
        b_num = _mm_gf2p8mul_epi8(b_num, _mm_xor_si128(vy, vx_v));
        const __m128i eq_v = _mm_cmpeq_epi8(vidx, _mm_set1_epi8(static_cast<char>(v)));
        const __m128i diff_y = _mm_sub_epi8(_mm_xor_si128(vy, vy_v), eq_v);
        b_den = _mm_gf2p8mul_epi8(b_den, diff_y);
    }
    if ((static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(b_den, vzero))) & ed_mask) != 0u) {
        return false;
    }
    const __m128i vbeta = _mm_gf2p8mul_epi8(b_num, _mm_gf2p8affineinv_epi64_epi8(b_den, vid, 0));

    // gamma[c] = (K ^ Z[c]) * prod_u (Z[c] ^ X[u]) / prod_u (Z[c] ^ Y[u])
    for (uint32_t off = 0u; off < sd; off += 16u) {
        const uint32_t clen = min_u32(16u, sd - off);
        const uint32_t cmask = (uint32_t{1u} << clen) - 1u;
        const __m128i vz = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s_arr + off));
        __m128i g_num = _mm_xor_si128(vz, vk);
        __m128i g_den = vone;
        for (uint32_t u = 0u; u < ed; ++u) {
            const __m128i vx_u = _mm_set1_epi8(static_cast<char>(x_arr[u]));
            const __m128i vy_u = _mm_set1_epi8(static_cast<char>(y_arr[u]));
            g_num = _mm_gf2p8mul_epi8(g_num, _mm_xor_si128(vz, vx_u));
            g_den = _mm_gf2p8mul_epi8(g_den, _mm_xor_si128(vz, vy_u));
        }
        if ((static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(g_den, vzero))) & cmask) != 0u) {
            return false;
        }
        const __m128i vgam = _mm_gf2p8mul_epi8(g_num, _mm_gf2p8affineinv_epi64_epi8(g_den, vid, 0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(w_arr + off), vgam);
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(w_arr + sd), vbeta);

    // merged_mat[b, col] = alpha[b] * w[col] / (X[b] ^ S[col])
    for (uint32_t b = 0u; b < ed; ++b) {
        const __m128i vab = _mm_set1_epi8(static_cast<char>(alpha_arr[b]));
        const __m128i vxb = _mm_set1_epi8(static_cast<char>(x_arr[b]));
        uint8_t* dst_row = merged_mat + static_cast<size_t>(b) * K;
        for (uint32_t col = 0u; col < K; col += 16u) {
            const uint32_t clen = min_u32(16u, K - col);
            const uint32_t cmask = (uint32_t{1u} << clen) - 1u;
            const __m128i vs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s_arr + col));
            const __m128i vw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_arr + col));
            const __m128i diff = _mm_xor_si128(vs, vxb);
            if ((static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(diff, vzero))) & cmask) != 0u) {
                return false;
            }
            const __m128i inv_diff = _mm_gf2p8affineinv_epi64_epi8(diff, vid, 0);
            const __m128i vrow_11b = _mm_gf2p8mul_epi8(_mm_gf2p8mul_epi8(vw, vab), inv_diff);
            const __m128i vrow = _mm_gf2p8affine_epi64_epi8(vrow_11b, viso, 0);
            if (clen == 16u) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + col), vrow);
            } else {
                alignas(16) uint8_t tmp[16];
                _mm_store_si128(reinterpret_cast<__m128i*>(tmp), vrow);
                std::memcpy(dst_row + col, tmp, clen);
            }
        }
    }
    return true;
}

CHEETAH_NOINLINE uint8_t xor_cmp_or_reduce(const uint8_t* __restrict a,
                                           const uint8_t* __restrict b,
                                           size_t len) noexcept {
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    __m512i acc2 = _mm512_setzero_si512();
    __m512i acc3 = _mm512_setzero_si512();
    size_t i = 0u;
    for (; i + 256u <= len; i += 256u) {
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
    uint8_t acc = _mm256_testz_si256(acc256, acc256) ? uint8_t{0u} : uint8_t{1u};
    for (; i < len; ++i) {
        acc = static_cast<uint8_t>(acc | static_cast<uint8_t>(a[i] ^ b[i]));
    }
    return acc;
}

namespace {

template <int Rows, int U, bool Row0Ones>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
CHEETAH_NOINLINE void gf256_mac_rmw_4out_512_u(uint8_t* const dsts[4],
                                               const uint8_t* const* __restrict srcs,
                                               const uint8_t* __restrict row_major_mat,
                                               uint32_t mat_stride,
                                               size_t len) noexcept {
    uint8_t* __restrict d0 = dsts[0];
    uint8_t* __restrict d1 = (Rows >= 2) ? dsts[1] : nullptr;
    uint8_t* __restrict d2 = (Rows >= 3) ? dsts[2] : nullptr;
    uint8_t* __restrict d3 = (Rows >= 4) ? dsts[3] : nullptr;

    const uint8_t* r0 = row_major_mat;
    const uint8_t* r1 = (Rows >= 2) ? (row_major_mat + mat_stride) : row_major_mat;
    const uint8_t* r2 = (Rows >= 3) ? (row_major_mat + 2u * mat_stride) : row_major_mat;
    const uint8_t* r3 = (Rows >= 4) ? (row_major_mat + 3u * mat_stride) : row_major_mat;

    // Hoist all <= 16 GFNI bit-matrices into pure ZMM registers outside the byte loop
    // (<= 8 acc + <= 16 mat + 2 src + 2 tmp = <= 28 / 32 ZMMs => 0 stack arrays, 0 spills!).
    const __m512i m0_0 = (!Row0Ones)            ? gf256_mulmat_512(r0[0]) : _mm512_setzero_si512();
    const __m512i m0_1 = (!Row0Ones && U >= 2)  ? gf256_mulmat_512(r0[1]) : _mm512_setzero_si512();
    const __m512i m0_2 = (!Row0Ones && U >= 3)  ? gf256_mulmat_512(r0[2]) : _mm512_setzero_si512();
    const __m512i m0_3 = (!Row0Ones && U >= 4)  ? gf256_mulmat_512(r0[3]) : _mm512_setzero_si512();

    const __m512i m1_0 = (Rows >= 2)            ? gf256_mulmat_512(r1[0]) : _mm512_setzero_si512();
    const __m512i m1_1 = (Rows >= 2 && U >= 2)  ? gf256_mulmat_512(r1[1]) : _mm512_setzero_si512();
    const __m512i m1_2 = (Rows >= 2 && U >= 3)  ? gf256_mulmat_512(r1[2]) : _mm512_setzero_si512();
    const __m512i m1_3 = (Rows >= 2 && U >= 4)  ? gf256_mulmat_512(r1[3]) : _mm512_setzero_si512();

    const __m512i m2_0 = (Rows >= 3)            ? gf256_mulmat_512(r2[0]) : _mm512_setzero_si512();
    const __m512i m2_1 = (Rows >= 3 && U >= 2)  ? gf256_mulmat_512(r2[1]) : _mm512_setzero_si512();
    const __m512i m2_2 = (Rows >= 3 && U >= 3)  ? gf256_mulmat_512(r2[2]) : _mm512_setzero_si512();
    const __m512i m2_3 = (Rows >= 3 && U >= 4)  ? gf256_mulmat_512(r2[3]) : _mm512_setzero_si512();

    const __m512i m3_0 = (Rows >= 4)            ? gf256_mulmat_512(r3[0]) : _mm512_setzero_si512();
    const __m512i m3_1 = (Rows >= 4 && U >= 2)  ? gf256_mulmat_512(r3[1]) : _mm512_setzero_si512();
    const __m512i m3_2 = (Rows >= 4 && U >= 3)  ? gf256_mulmat_512(r3[2]) : _mm512_setzero_si512();
    const __m512i m3_3 = (Rows >= 4 && U >= 4)  ? gf256_mulmat_512(r3[3]) : _mm512_setzero_si512();

    const uint8_t* __restrict s_p0 = srcs[0];
    const uint8_t* __restrict s_p1 = (U >= 2) ? srcs[1] : nullptr;
    const uint8_t* __restrict s_p2 = (U >= 3) ? srcs[2] : nullptr;
    const uint8_t* __restrict s_p3 = (U >= 4) ? srcs[3] : nullptr;

    size_t pos = 0u;
    if constexpr (U == 1) {
        for (; pos + 256u <= len; pos += 256u) {
            const __m512i x0 = _mm512_loadu_si512(s_p0 + pos);
            const __m512i x1 = _mm512_loadu_si512(s_p0 + pos + 64u);
            const __m512i x2 = _mm512_loadu_si512(s_p0 + pos + 128u);
            const __m512i x3 = _mm512_loadu_si512(s_p0 + pos + 192u);
            if constexpr (Row0Ones) {
                _mm512_storeu_si512(d0 + pos,        _mm512_xor_si512(_mm512_loadu_si512(d0 + pos),        x0));
                _mm512_storeu_si512(d0 + pos + 64u,  _mm512_xor_si512(_mm512_loadu_si512(d0 + pos + 64u),  x1));
                _mm512_storeu_si512(d0 + pos + 128u, _mm512_xor_si512(_mm512_loadu_si512(d0 + pos + 128u), x2));
                _mm512_storeu_si512(d0 + pos + 192u, _mm512_xor_si512(_mm512_loadu_si512(d0 + pos + 192u), x3));
            } else {
                _mm512_storeu_si512(d0 + pos,        _mm512_xor_si512(_mm512_loadu_si512(d0 + pos),        gf256_mul_m512(x0, m0_0)));
                _mm512_storeu_si512(d0 + pos + 64u,  _mm512_xor_si512(_mm512_loadu_si512(d0 + pos + 64u),  gf256_mul_m512(x1, m0_0)));
                _mm512_storeu_si512(d0 + pos + 128u, _mm512_xor_si512(_mm512_loadu_si512(d0 + pos + 128u), gf256_mul_m512(x2, m0_0)));
                _mm512_storeu_si512(d0 + pos + 192u, _mm512_xor_si512(_mm512_loadu_si512(d0 + pos + 192u), gf256_mul_m512(x3, m0_0)));
            }
            if constexpr (Rows >= 2) {
                _mm512_storeu_si512(d1 + pos,        _mm512_xor_si512(_mm512_loadu_si512(d1 + pos),        gf256_mul_m512(x0, m1_0)));
                _mm512_storeu_si512(d1 + pos + 64u,  _mm512_xor_si512(_mm512_loadu_si512(d1 + pos + 64u),  gf256_mul_m512(x1, m1_0)));
                _mm512_storeu_si512(d1 + pos + 128u, _mm512_xor_si512(_mm512_loadu_si512(d1 + pos + 128u), gf256_mul_m512(x2, m1_0)));
                _mm512_storeu_si512(d1 + pos + 192u, _mm512_xor_si512(_mm512_loadu_si512(d1 + pos + 192u), gf256_mul_m512(x3, m1_0)));
            }
            if constexpr (Rows >= 3) {
                _mm512_storeu_si512(d2 + pos,        _mm512_xor_si512(_mm512_loadu_si512(d2 + pos),        gf256_mul_m512(x0, m2_0)));
                _mm512_storeu_si512(d2 + pos + 64u,  _mm512_xor_si512(_mm512_loadu_si512(d2 + pos + 64u),  gf256_mul_m512(x1, m2_0)));
                _mm512_storeu_si512(d2 + pos + 128u, _mm512_xor_si512(_mm512_loadu_si512(d2 + pos + 128u), gf256_mul_m512(x2, m2_0)));
                _mm512_storeu_si512(d2 + pos + 192u, _mm512_xor_si512(_mm512_loadu_si512(d2 + pos + 192u), gf256_mul_m512(x3, m2_0)));
            }
            if constexpr (Rows >= 4) {
                _mm512_storeu_si512(d3 + pos,        _mm512_xor_si512(_mm512_loadu_si512(d3 + pos),        gf256_mul_m512(x0, m3_0)));
                _mm512_storeu_si512(d3 + pos + 64u,  _mm512_xor_si512(_mm512_loadu_si512(d3 + pos + 64u),  gf256_mul_m512(x1, m3_0)));
                _mm512_storeu_si512(d3 + pos + 128u, _mm512_xor_si512(_mm512_loadu_si512(d3 + pos + 128u), gf256_mul_m512(x2, m3_0)));
                _mm512_storeu_si512(d3 + pos + 192u, _mm512_xor_si512(_mm512_loadu_si512(d3 + pos + 192u), gf256_mul_m512(x3, m3_0)));
            }
        }
    }

    for (; pos + 128u <= len; pos += 128u) {
        __m512i a0_0 = _mm512_loadu_si512(d0 + pos);
        __m512i a0_1 = _mm512_loadu_si512(d0 + pos + 64u);
        __m512i a1_0 = (Rows >= 2) ? _mm512_loadu_si512(d1 + pos) : _mm512_setzero_si512();
        __m512i a1_1 = (Rows >= 2) ? _mm512_loadu_si512(d1 + pos + 64u) : _mm512_setzero_si512();
        __m512i a2_0 = (Rows >= 3) ? _mm512_loadu_si512(d2 + pos) : _mm512_setzero_si512();
        __m512i a2_1 = (Rows >= 3) ? _mm512_loadu_si512(d2 + pos + 64u) : _mm512_setzero_si512();
        __m512i a3_0 = (Rows >= 4) ? _mm512_loadu_si512(d3 + pos) : _mm512_setzero_si512();
        __m512i a3_1 = (Rows >= 4) ? _mm512_loadu_si512(d3 + pos + 64u) : _mm512_setzero_si512();

        const __m512i s0_0 = _mm512_loadu_si512(s_p0 + pos);
        const __m512i s0_1 = _mm512_loadu_si512(s_p0 + pos + 64u);
        if constexpr (U >= 2) {
            const __m512i s1_0 = _mm512_loadu_si512(s_p1 + pos);
            const __m512i s1_1 = _mm512_loadu_si512(s_p1 + pos + 64u);
            if constexpr (Row0Ones) {
                a0_0 = zmm_xor3(a0_0, s0_0, s1_0);
                a0_1 = zmm_xor3(a0_1, s0_1, s1_1);
            } else {
                a0_0 = zmm_xor3(a0_0, gf256_mul_m512(s0_0, m0_0), gf256_mul_m512(s1_0, m0_1));
                a0_1 = zmm_xor3(a0_1, gf256_mul_m512(s0_1, m0_0), gf256_mul_m512(s1_1, m0_1));
            }
            if constexpr (Rows >= 2) {
                a1_0 = zmm_xor3(a1_0, gf256_mul_m512(s0_0, m1_0), gf256_mul_m512(s1_0, m1_1));
                a1_1 = zmm_xor3(a1_1, gf256_mul_m512(s0_1, m1_0), gf256_mul_m512(s1_1, m1_1));
            }
            if constexpr (Rows >= 3) {
                a2_0 = zmm_xor3(a2_0, gf256_mul_m512(s0_0, m2_0), gf256_mul_m512(s1_0, m2_1));
                a2_1 = zmm_xor3(a2_1, gf256_mul_m512(s0_1, m2_0), gf256_mul_m512(s1_1, m2_1));
            }
            if constexpr (Rows >= 4) {
                a3_0 = zmm_xor3(a3_0, gf256_mul_m512(s0_0, m3_0), gf256_mul_m512(s1_0, m3_1));
                a3_1 = zmm_xor3(a3_1, gf256_mul_m512(s0_1, m3_0), gf256_mul_m512(s1_1, m3_1));
            }
        } else {
            if constexpr (Row0Ones) {
                a0_0 = _mm512_xor_si512(a0_0, s0_0);
                a0_1 = _mm512_xor_si512(a0_1, s0_1);
            } else {
                a0_0 = _mm512_xor_si512(a0_0, gf256_mul_m512(s0_0, m0_0));
                a0_1 = _mm512_xor_si512(a0_1, gf256_mul_m512(s0_1, m0_0));
            }
            if constexpr (Rows >= 2) {
                a1_0 = _mm512_xor_si512(a1_0, gf256_mul_m512(s0_0, m1_0));
                a1_1 = _mm512_xor_si512(a1_1, gf256_mul_m512(s0_1, m1_0));
            }
            if constexpr (Rows >= 3) {
                a2_0 = _mm512_xor_si512(a2_0, gf256_mul_m512(s0_0, m2_0));
                a2_1 = _mm512_xor_si512(a2_1, gf256_mul_m512(s0_1, m2_0));
            }
            if constexpr (Rows >= 4) {
                a3_0 = _mm512_xor_si512(a3_0, gf256_mul_m512(s0_0, m3_0));
                a3_1 = _mm512_xor_si512(a3_1, gf256_mul_m512(s0_1, m3_0));
            }
        }

        if constexpr (U == 3) {
            const __m512i s2_0 = _mm512_loadu_si512(s_p2 + pos);
            const __m512i s2_1 = _mm512_loadu_si512(s_p2 + pos + 64u);
            if constexpr (Row0Ones) {
                a0_0 = _mm512_xor_si512(a0_0, s2_0);
                a0_1 = _mm512_xor_si512(a0_1, s2_1);
            } else {
                a0_0 = _mm512_xor_si512(a0_0, gf256_mul_m512(s2_0, m0_2));
                a0_1 = _mm512_xor_si512(a0_1, gf256_mul_m512(s2_1, m0_2));
            }
            if constexpr (Rows >= 2) {
                a1_0 = _mm512_xor_si512(a1_0, gf256_mul_m512(s2_0, m1_2));
                a1_1 = _mm512_xor_si512(a1_1, gf256_mul_m512(s2_1, m1_2));
            }
            if constexpr (Rows >= 3) {
                a2_0 = _mm512_xor_si512(a2_0, gf256_mul_m512(s2_0, m2_2));
                a2_1 = _mm512_xor_si512(a2_1, gf256_mul_m512(s2_1, m2_2));
            }
            if constexpr (Rows >= 4) {
                a3_0 = _mm512_xor_si512(a3_0, gf256_mul_m512(s2_0, m3_2));
                a3_1 = _mm512_xor_si512(a3_1, gf256_mul_m512(s2_1, m3_2));
            }
        } else if constexpr (U >= 4) {
            const __m512i s2_0 = _mm512_loadu_si512(s_p2 + pos);
            const __m512i s2_1 = _mm512_loadu_si512(s_p2 + pos + 64u);
            const __m512i s3_0 = _mm512_loadu_si512(s_p3 + pos);
            const __m512i s3_1 = _mm512_loadu_si512(s_p3 + pos + 64u);
            if constexpr (Row0Ones) {
                a0_0 = zmm_xor3(a0_0, s2_0, s3_0);
                a0_1 = zmm_xor3(a0_1, s2_1, s3_1);
            } else {
                a0_0 = zmm_xor3(a0_0, gf256_mul_m512(s2_0, m0_2), gf256_mul_m512(s3_0, m0_3));
                a0_1 = zmm_xor3(a0_1, gf256_mul_m512(s2_1, m0_2), gf256_mul_m512(s3_1, m0_3));
            }
            if constexpr (Rows >= 2) {
                a1_0 = zmm_xor3(a1_0, gf256_mul_m512(s2_0, m1_2), gf256_mul_m512(s3_0, m1_3));
                a1_1 = zmm_xor3(a1_1, gf256_mul_m512(s2_1, m1_2), gf256_mul_m512(s3_1, m1_3));
            }
            if constexpr (Rows >= 3) {
                a2_0 = zmm_xor3(a2_0, gf256_mul_m512(s2_0, m2_2), gf256_mul_m512(s3_0, m2_3));
                a2_1 = zmm_xor3(a2_1, gf256_mul_m512(s2_1, m2_2), gf256_mul_m512(s3_1, m2_3));
            }
            if constexpr (Rows >= 4) {
                a3_0 = zmm_xor3(a3_0, gf256_mul_m512(s2_0, m3_2), gf256_mul_m512(s3_0, m3_3));
                a3_1 = zmm_xor3(a3_1, gf256_mul_m512(s2_1, m3_2), gf256_mul_m512(s3_1, m3_3));
            }
        }

        _mm512_storeu_si512(d0 + pos, a0_0);
        _mm512_storeu_si512(d0 + pos + 64u, a0_1);
        if constexpr (Rows >= 2) {
            _mm512_storeu_si512(d1 + pos, a1_0);
            _mm512_storeu_si512(d1 + pos + 64u, a1_1);
        }
        if constexpr (Rows >= 3) {
            _mm512_storeu_si512(d2 + pos, a2_0);
            _mm512_storeu_si512(d2 + pos + 64u, a2_1);
        }
        if constexpr (Rows >= 4) {
            _mm512_storeu_si512(d3 + pos, a3_0);
            _mm512_storeu_si512(d3 + pos + 64u, a3_1);
        }
    }

    auto step_1vec = [&](size_t p, __mmask64 km) noexcept {
        __m512i a0 = _mm512_maskz_loadu_epi8(km, d0 + p);
        __m512i a1 = (Rows >= 2) ? _mm512_maskz_loadu_epi8(km, d1 + p) : _mm512_setzero_si512();
        __m512i a2 = (Rows >= 3) ? _mm512_maskz_loadu_epi8(km, d2 + p) : _mm512_setzero_si512();
        __m512i a3 = (Rows >= 4) ? _mm512_maskz_loadu_epi8(km, d3 + p) : _mm512_setzero_si512();

        auto acc_src = [&](const uint8_t* sp, __m512i q0, __m512i q1, __m512i q2, __m512i q3) noexcept {
            const __m512i sx = _mm512_maskz_loadu_epi8(km, sp + p);
            if constexpr (Row0Ones) a0 = _mm512_xor_si512(a0, sx);
            else a0 = _mm512_xor_si512(a0, gf256_mul_m512(sx, q0));
            if constexpr (Rows >= 2) a1 = _mm512_xor_si512(a1, gf256_mul_m512(sx, q1));
            if constexpr (Rows >= 3) a2 = _mm512_xor_si512(a2, gf256_mul_m512(sx, q2));
            if constexpr (Rows >= 4) a3 = _mm512_xor_si512(a3, gf256_mul_m512(sx, q3));
        };
        acc_src(s_p0, m0_0, m1_0, m2_0, m3_0);
        if constexpr (U >= 2) acc_src(s_p1, m0_1, m1_1, m2_1, m3_1);
        if constexpr (U >= 3) acc_src(s_p2, m0_2, m1_2, m2_2, m3_2);
        if constexpr (U >= 4) acc_src(s_p3, m0_3, m1_3, m2_3, m3_3);

        _mm512_mask_storeu_epi8(d0 + p, km, a0);
        if constexpr (Rows >= 2) _mm512_mask_storeu_epi8(d1 + p, km, a1);
        if constexpr (Rows >= 3) _mm512_mask_storeu_epi8(d2 + p, km, a2);
        if constexpr (Rows >= 4) _mm512_mask_storeu_epi8(d3 + p, km, a3);
    };

    if (pos + 64u <= len) {
        step_1vec(pos, ~__mmask64{0});
        pos += 64u;
    }
    if (pos < len) {
        const __mmask64 km = (uint64_t{1} << static_cast<uint32_t>(len - pos)) - uint64_t{1};
        step_1vec(pos, km);
    }
}

template <int Rows, bool Row0Ones>
inline void gf256_mac_rmw_4out_512_dispatch_u(uint8_t* const dsts[4],
                                              const uint8_t* const* __restrict srcs,
                                              uint32_t ucnt,
                                              const uint8_t* __restrict mp,
                                              uint32_t mat_stride,
                                              size_t len) noexcept {
    switch (ucnt) {
        case 1u: gf256_mac_rmw_4out_512_u<Rows, 1, Row0Ones>(dsts, srcs, mp, mat_stride, len); break;
        case 2u: gf256_mac_rmw_4out_512_u<Rows, 2, Row0Ones>(dsts, srcs, mp, mat_stride, len); break;
        case 3u: gf256_mac_rmw_4out_512_u<Rows, 3, Row0Ones>(dsts, srcs, mp, mat_stride, len); break;
        case 4u: gf256_mac_rmw_4out_512_u<Rows, 4, Row0Ones>(dsts, srcs, mp, mat_stride, len); break;
        default: break;
    }
}

template <int Rows, bool Row0Ones, bool HasXorSrc>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
CHEETAH_NOINLINE void gf256_mac_rmw_1src_8out_512_t(uint8_t* const dsts[8],
                                                    const uint8_t* __restrict s_p0,
                                                    const uint8_t* __restrict s_p1,
                                                    const uint8_t* __restrict coeffs,
                                                    size_t len) noexcept {
    static_assert(Rows >= 1 && Rows <= 8, "1..8 RMW output rows");
    uint8_t* __restrict d0 = dsts[0];
    uint8_t* __restrict d1 = (Rows >= 2) ? dsts[1] : nullptr;
    uint8_t* __restrict d2 = (Rows >= 3) ? dsts[2] : nullptr;
    uint8_t* __restrict d3 = (Rows >= 4) ? dsts[3] : nullptr;
    uint8_t* __restrict d4 = (Rows >= 5) ? dsts[4] : nullptr;
    uint8_t* __restrict d5 = (Rows >= 6) ? dsts[5] : nullptr;
    uint8_t* __restrict d6 = (Rows >= 7) ? dsts[6] : nullptr;
    uint8_t* __restrict d7 = (Rows >= 8) ? dsts[7] : nullptr;

    const __m512i m0 = (!Row0Ones)   ? gf256_mulmat_512(coeffs[0]) : _mm512_setzero_si512();
    const __m512i m1 = (Rows >= 2)   ? gf256_mulmat_512(coeffs[1]) : _mm512_setzero_si512();
    const __m512i m2 = (Rows >= 3)   ? gf256_mulmat_512(coeffs[2]) : _mm512_setzero_si512();
    const __m512i m3 = (Rows >= 4)   ? gf256_mulmat_512(coeffs[3]) : _mm512_setzero_si512();
    const __m512i m4 = (Rows >= 5)   ? gf256_mulmat_512(coeffs[4]) : _mm512_setzero_si512();
    const __m512i m5 = (Rows >= 6)   ? gf256_mulmat_512(coeffs[5]) : _mm512_setzero_si512();
    const __m512i m6 = (Rows >= 7)   ? gf256_mulmat_512(coeffs[6]) : _mm512_setzero_si512();
    const __m512i m7 = (Rows >= 8)   ? gf256_mulmat_512(coeffs[7]) : _mm512_setzero_si512();

    size_t pos = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable) vectorize(disable)
#endif
    for (; pos + 256u <= len; pos += 256u) {
        __m512i x0 = _mm512_loadu_si512(s_p0 + pos);
        __m512i x1 = _mm512_loadu_si512(s_p0 + pos + 64u);
        __m512i x2 = _mm512_loadu_si512(s_p0 + pos + 128u);
        __m512i x3 = _mm512_loadu_si512(s_p0 + pos + 192u);
        if constexpr (HasXorSrc) {
            x0 = _mm512_xor_si512(x0, _mm512_loadu_si512(s_p1 + pos));
            x1 = _mm512_xor_si512(x1, _mm512_loadu_si512(s_p1 + pos + 64u));
            x2 = _mm512_xor_si512(x2, _mm512_loadu_si512(s_p1 + pos + 128u));
            x3 = _mm512_xor_si512(x3, _mm512_loadu_si512(s_p1 + pos + 192u));
        }
        if constexpr (Row0Ones) {
            _mm512_storeu_si512(d0 + pos,        _mm512_xor_si512(_mm512_loadu_si512(d0 + pos),        x0));
            _mm512_storeu_si512(d0 + pos + 64u,  _mm512_xor_si512(_mm512_loadu_si512(d0 + pos + 64u),  x1));
            _mm512_storeu_si512(d0 + pos + 128u, _mm512_xor_si512(_mm512_loadu_si512(d0 + pos + 128u), x2));
            _mm512_storeu_si512(d0 + pos + 192u, _mm512_xor_si512(_mm512_loadu_si512(d0 + pos + 192u), x3));
        } else {
            _mm512_storeu_si512(d0 + pos,        _mm512_xor_si512(_mm512_loadu_si512(d0 + pos),        gf256_mul_m512(x0, m0)));
            _mm512_storeu_si512(d0 + pos + 64u,  _mm512_xor_si512(_mm512_loadu_si512(d0 + pos + 64u),  gf256_mul_m512(x1, m0)));
            _mm512_storeu_si512(d0 + pos + 128u, _mm512_xor_si512(_mm512_loadu_si512(d0 + pos + 128u), gf256_mul_m512(x2, m0)));
            _mm512_storeu_si512(d0 + pos + 192u, _mm512_xor_si512(_mm512_loadu_si512(d0 + pos + 192u), gf256_mul_m512(x3, m0)));
        }
        if constexpr (Rows >= 2) {
            auto rmw_row = [&](uint8_t* __restrict dr, __m512i mr) noexcept {
                _mm512_storeu_si512(dr + pos,        _mm512_xor_si512(_mm512_loadu_si512(dr + pos),        gf256_mul_m512(x0, mr)));
                _mm512_storeu_si512(dr + pos + 64u,  _mm512_xor_si512(_mm512_loadu_si512(dr + pos + 64u),  gf256_mul_m512(x1, mr)));
                _mm512_storeu_si512(dr + pos + 128u, _mm512_xor_si512(_mm512_loadu_si512(dr + pos + 128u), gf256_mul_m512(x2, mr)));
                _mm512_storeu_si512(dr + pos + 192u, _mm512_xor_si512(_mm512_loadu_si512(dr + pos + 192u), gf256_mul_m512(x3, mr)));
            };
            rmw_row(d1, m1);
            if constexpr (Rows >= 3) rmw_row(d2, m2);
            if constexpr (Rows >= 4) rmw_row(d3, m3);
            if constexpr (Rows >= 5) rmw_row(d4, m4);
            if constexpr (Rows >= 6) rmw_row(d5, m5);
            if constexpr (Rows >= 7) rmw_row(d6, m6);
            if constexpr (Rows >= 8) rmw_row(d7, m7);
        }
    }

#if defined(__clang__)
#pragma clang loop unroll(disable) vectorize(disable)
#endif
    for (; pos + 64u <= len; pos += 64u) {
        __m512i sx = _mm512_loadu_si512(s_p0 + pos);
        if constexpr (HasXorSrc) sx = _mm512_xor_si512(sx, _mm512_loadu_si512(s_p1 + pos));
        if constexpr (Row0Ones) {
            _mm512_storeu_si512(d0 + pos, _mm512_xor_si512(_mm512_loadu_si512(d0 + pos), sx));
        } else {
            _mm512_storeu_si512(d0 + pos, _mm512_xor_si512(_mm512_loadu_si512(d0 + pos), gf256_mul_m512(sx, m0)));
        }
        if constexpr (Rows >= 2) _mm512_storeu_si512(d1 + pos, _mm512_xor_si512(_mm512_loadu_si512(d1 + pos), gf256_mul_m512(sx, m1)));
        if constexpr (Rows >= 3) _mm512_storeu_si512(d2 + pos, _mm512_xor_si512(_mm512_loadu_si512(d2 + pos), gf256_mul_m512(sx, m2)));
        if constexpr (Rows >= 4) _mm512_storeu_si512(d3 + pos, _mm512_xor_si512(_mm512_loadu_si512(d3 + pos), gf256_mul_m512(sx, m3)));
        if constexpr (Rows >= 5) _mm512_storeu_si512(d4 + pos, _mm512_xor_si512(_mm512_loadu_si512(d4 + pos), gf256_mul_m512(sx, m4)));
        if constexpr (Rows >= 6) _mm512_storeu_si512(d5 + pos, _mm512_xor_si512(_mm512_loadu_si512(d5 + pos), gf256_mul_m512(sx, m5)));
        if constexpr (Rows >= 7) _mm512_storeu_si512(d6 + pos, _mm512_xor_si512(_mm512_loadu_si512(d6 + pos), gf256_mul_m512(sx, m6)));
        if constexpr (Rows >= 8) _mm512_storeu_si512(d7 + pos, _mm512_xor_si512(_mm512_loadu_si512(d7 + pos), gf256_mul_m512(sx, m7)));
    }

    if (pos < len) {
        const __mmask64 km = (uint64_t{1} << static_cast<uint32_t>(len - pos)) - uint64_t{1};
        __m512i sx = _mm512_maskz_loadu_epi8(km, s_p0 + pos);
        if constexpr (HasXorSrc) sx = _mm512_xor_si512(sx, _mm512_maskz_loadu_epi8(km, s_p1 + pos));
        if constexpr (Row0Ones) {
            _mm512_mask_storeu_epi8(d0 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d0 + pos), sx));
        } else {
            _mm512_mask_storeu_epi8(d0 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d0 + pos), gf256_mul_m512(sx, m0)));
        }
        if constexpr (Rows >= 2) _mm512_mask_storeu_epi8(d1 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d1 + pos), gf256_mul_m512(sx, m1)));
        if constexpr (Rows >= 3) _mm512_mask_storeu_epi8(d2 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d2 + pos), gf256_mul_m512(sx, m2)));
        if constexpr (Rows >= 4) _mm512_mask_storeu_epi8(d3 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d3 + pos), gf256_mul_m512(sx, m3)));
        if constexpr (Rows >= 5) _mm512_mask_storeu_epi8(d4 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d4 + pos), gf256_mul_m512(sx, m4)));
        if constexpr (Rows >= 6) _mm512_mask_storeu_epi8(d5 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d5 + pos), gf256_mul_m512(sx, m5)));
        if constexpr (Rows >= 7) _mm512_mask_storeu_epi8(d6 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d6 + pos), gf256_mul_m512(sx, m6)));
        if constexpr (Rows >= 8) _mm512_mask_storeu_epi8(d7 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d7 + pos), gf256_mul_m512(sx, m7)));
    }
    (void)s_p1;
}

template <int Rows, bool Row0Ones>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
CHEETAH_NOINLINE void gf256_mac_rmw_2src_8out_512_t(uint8_t* const dsts[8],
                                                    const uint8_t* __restrict a0,
                                                    const uint8_t* __restrict b0,
                                                    const uint8_t* __restrict a1,
                                                    const uint8_t* __restrict b1,
                                                    const uint8_t* __restrict coeffs0,
                                                    const uint8_t* __restrict coeffs1,
                                                    size_t len) noexcept {
    static_assert(Rows >= 1 && Rows <= 6, "1..6 RMW output rows (<= 19 live ZMMs, 0 spills)");
    uint8_t* __restrict d0 = dsts[0];
    uint8_t* __restrict d1 = (Rows >= 2) ? dsts[1] : nullptr;
    uint8_t* __restrict d2 = (Rows >= 3) ? dsts[2] : nullptr;
    uint8_t* __restrict d3 = (Rows >= 4) ? dsts[3] : nullptr;
    uint8_t* __restrict d4 = (Rows >= 5) ? dsts[4] : nullptr;
    uint8_t* __restrict d5 = (Rows >= 6) ? dsts[5] : nullptr;

    const __m512i m0_0 = (!Row0Ones) ? gf256_mulmat_512(coeffs0[0]) : _mm512_setzero_si512();
    const __m512i m0_1 = (Rows >= 2) ? gf256_mulmat_512(coeffs0[1]) : _mm512_setzero_si512();
    const __m512i m0_2 = (Rows >= 3) ? gf256_mulmat_512(coeffs0[2]) : _mm512_setzero_si512();
    const __m512i m0_3 = (Rows >= 4) ? gf256_mulmat_512(coeffs0[3]) : _mm512_setzero_si512();
    const __m512i m0_4 = (Rows >= 5) ? gf256_mulmat_512(coeffs0[4]) : _mm512_setzero_si512();
    const __m512i m0_5 = (Rows >= 6) ? gf256_mulmat_512(coeffs0[5]) : _mm512_setzero_si512();

    const __m512i m1_0 = (!Row0Ones) ? gf256_mulmat_512(coeffs1[0]) : _mm512_setzero_si512();
    const __m512i m1_1 = (Rows >= 2) ? gf256_mulmat_512(coeffs1[1]) : _mm512_setzero_si512();
    const __m512i m1_2 = (Rows >= 3) ? gf256_mulmat_512(coeffs1[2]) : _mm512_setzero_si512();
    const __m512i m1_3 = (Rows >= 4) ? gf256_mulmat_512(coeffs1[3]) : _mm512_setzero_si512();
    const __m512i m1_4 = (Rows >= 5) ? gf256_mulmat_512(coeffs1[4]) : _mm512_setzero_si512();
    const __m512i m1_5 = (Rows >= 6) ? gf256_mulmat_512(coeffs1[5]) : _mm512_setzero_si512();

    const bool has_b0 = (b0 != nullptr);
    const bool has_b1 = (b1 != nullptr);
    size_t pos = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable) vectorize(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (; pos + 128u <= len; pos += 128u) {
        __m512i x0 = _mm512_loadu_si512(a0 + pos);
        __m512i x1 = _mm512_loadu_si512(a0 + pos + 64u);
        if (has_b0) {
            x0 = _mm512_xor_si512(x0, _mm512_loadu_si512(b0 + pos));
            x1 = _mm512_xor_si512(x1, _mm512_loadu_si512(b0 + pos + 64u));
        }
        __m512i y0 = _mm512_loadu_si512(a1 + pos);
        __m512i y1 = _mm512_loadu_si512(a1 + pos + 64u);
        if (has_b1) {
            y0 = _mm512_xor_si512(y0, _mm512_loadu_si512(b1 + pos));
            y1 = _mm512_xor_si512(y1, _mm512_loadu_si512(b1 + pos + 64u));
        }
        if constexpr (Row0Ones) {
            const __m512i xy0 = _mm512_xor_si512(x0, y0);
            const __m512i xy1 = _mm512_xor_si512(x1, y1);
            _mm512_storeu_si512(d0 + pos,       _mm512_xor_si512(_mm512_loadu_si512(d0 + pos),       xy0));
            _mm512_storeu_si512(d0 + pos + 64u, _mm512_xor_si512(_mm512_loadu_si512(d0 + pos + 64u), xy1));
        } else {
            const __m512i p0 = _mm512_xor_si512(gf256_mul_m512(x0, m0_0), gf256_mul_m512(y0, m1_0));
            const __m512i p1 = _mm512_xor_si512(gf256_mul_m512(x1, m0_0), gf256_mul_m512(y1, m1_0));
            _mm512_storeu_si512(d0 + pos,       _mm512_xor_si512(_mm512_loadu_si512(d0 + pos),       p0));
            _mm512_storeu_si512(d0 + pos + 64u, _mm512_xor_si512(_mm512_loadu_si512(d0 + pos + 64u), p1));
        }
        if constexpr (Rows >= 2) {
            auto rmw_row = [&](uint8_t* __restrict dr, __m512i mr0, __m512i mr1) noexcept {
                const __m512i p0 = _mm512_xor_si512(gf256_mul_m512(x0, mr0), gf256_mul_m512(y0, mr1));
                const __m512i p1 = _mm512_xor_si512(gf256_mul_m512(x1, mr0), gf256_mul_m512(y1, mr1));
                _mm512_storeu_si512(dr + pos,       _mm512_xor_si512(_mm512_loadu_si512(dr + pos),       p0));
                _mm512_storeu_si512(dr + pos + 64u, _mm512_xor_si512(_mm512_loadu_si512(dr + pos + 64u), p1));
            };
            rmw_row(d1, m0_1, m1_1);
            if constexpr (Rows >= 3) rmw_row(d2, m0_2, m1_2);
            if constexpr (Rows >= 4) rmw_row(d3, m0_3, m1_3);
            if constexpr (Rows >= 5) rmw_row(d4, m0_4, m1_4);
            if constexpr (Rows >= 6) rmw_row(d5, m0_5, m1_5);
        }
    }

#if defined(__clang__)
#pragma clang loop unroll(disable) vectorize(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (; pos + 64u <= len; pos += 64u) {
        __m512i sx = _mm512_loadu_si512(a0 + pos);
        if (has_b0) sx = _mm512_xor_si512(sx, _mm512_loadu_si512(b0 + pos));
        __m512i sy = _mm512_loadu_si512(a1 + pos);
        if (has_b1) sy = _mm512_xor_si512(sy, _mm512_loadu_si512(b1 + pos));
        if constexpr (Row0Ones) {
            _mm512_storeu_si512(d0 + pos, _mm512_xor_si512(_mm512_loadu_si512(d0 + pos), _mm512_xor_si512(sx, sy)));
        } else {
            _mm512_storeu_si512(d0 + pos, _mm512_xor_si512(_mm512_loadu_si512(d0 + pos),
                _mm512_xor_si512(gf256_mul_m512(sx, m0_0), gf256_mul_m512(sy, m1_0))));
        }
        if constexpr (Rows >= 2) _mm512_storeu_si512(d1 + pos, _mm512_xor_si512(_mm512_loadu_si512(d1 + pos), _mm512_xor_si512(gf256_mul_m512(sx, m0_1), gf256_mul_m512(sy, m1_1))));
        if constexpr (Rows >= 3) _mm512_storeu_si512(d2 + pos, _mm512_xor_si512(_mm512_loadu_si512(d2 + pos), _mm512_xor_si512(gf256_mul_m512(sx, m0_2), gf256_mul_m512(sy, m1_2))));
        if constexpr (Rows >= 4) _mm512_storeu_si512(d3 + pos, _mm512_xor_si512(_mm512_loadu_si512(d3 + pos), _mm512_xor_si512(gf256_mul_m512(sx, m0_3), gf256_mul_m512(sy, m1_3))));
        if constexpr (Rows >= 5) _mm512_storeu_si512(d4 + pos, _mm512_xor_si512(_mm512_loadu_si512(d4 + pos), _mm512_xor_si512(gf256_mul_m512(sx, m0_4), gf256_mul_m512(sy, m1_4))));
        if constexpr (Rows >= 6) _mm512_storeu_si512(d5 + pos, _mm512_xor_si512(_mm512_loadu_si512(d5 + pos), _mm512_xor_si512(gf256_mul_m512(sx, m0_5), gf256_mul_m512(sy, m1_5))));
    }

    if (pos < len) {
        const __mmask64 km = (uint64_t{1} << static_cast<uint32_t>(len - pos)) - uint64_t{1};
        __m512i sx = _mm512_maskz_loadu_epi8(km, a0 + pos);
        if (has_b0) sx = _mm512_xor_si512(sx, _mm512_maskz_loadu_epi8(km, b0 + pos));
        __m512i sy = _mm512_maskz_loadu_epi8(km, a1 + pos);
        if (has_b1) sy = _mm512_xor_si512(sy, _mm512_maskz_loadu_epi8(km, b1 + pos));
        if constexpr (Row0Ones) {
            _mm512_mask_storeu_epi8(d0 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d0 + pos), _mm512_xor_si512(sx, sy)));
        } else {
            _mm512_mask_storeu_epi8(d0 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d0 + pos),
                _mm512_xor_si512(gf256_mul_m512(sx, m0_0), gf256_mul_m512(sy, m1_0))));
        }
        if constexpr (Rows >= 2) _mm512_mask_storeu_epi8(d1 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d1 + pos), _mm512_xor_si512(gf256_mul_m512(sx, m0_1), gf256_mul_m512(sy, m1_1))));
        if constexpr (Rows >= 3) _mm512_mask_storeu_epi8(d2 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d2 + pos), _mm512_xor_si512(gf256_mul_m512(sx, m0_2), gf256_mul_m512(sy, m1_2))));
        if constexpr (Rows >= 4) _mm512_mask_storeu_epi8(d3 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d3 + pos), _mm512_xor_si512(gf256_mul_m512(sx, m0_3), gf256_mul_m512(sy, m1_3))));
        if constexpr (Rows >= 5) _mm512_mask_storeu_epi8(d4 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d4 + pos), _mm512_xor_si512(gf256_mul_m512(sx, m0_4), gf256_mul_m512(sy, m1_4))));
        if constexpr (Rows >= 6) _mm512_mask_storeu_epi8(d5 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d5 + pos), _mm512_xor_si512(gf256_mul_m512(sx, m0_5), gf256_mul_m512(sy, m1_5))));
    }
}

template <int Rows, int Srcs, bool Row0Ones>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
CHEETAH_NOINLINE void gf256_mac_rmw_4src_8out_512_t(uint8_t* const dsts[8],
                                                    const uint8_t* const a[4],
                                                    const uint8_t* const b[4],
                                                    const uint8_t* __restrict row_major_coeffs,
                                                    uint32_t coeff_stride,
                                                    size_t len) noexcept {
    static_assert(Srcs == 3 || Srcs == 4, "3 or 4 fused sources");
    static_assert(Rows >= 1 && Rows <= ((Srcs == 3) ? (Row0Ones ? 5 : 4) : (Row0Ones ? 4 : 3)), "<= 18 live ZMMs, 0 spills");
    uint8_t* __restrict d0 = dsts[0];
    uint8_t* __restrict d1 = (Rows >= 2) ? dsts[1] : nullptr;
    uint8_t* __restrict d2 = (Rows >= 3) ? dsts[2] : nullptr;
    uint8_t* __restrict d3 = (Rows >= 4) ? dsts[3] : nullptr;
    uint8_t* __restrict d4 = (Rows >= 5) ? dsts[4] : nullptr;
    uint8_t* __restrict d5 = (Rows >= 6) ? dsts[5] : nullptr;

    const uint8_t* __restrict a0 = a[0];
    const uint8_t* __restrict a1 = a[1];
    const uint8_t* __restrict a2 = a[2];
    const uint8_t* __restrict a3 = (Srcs >= 4) ? a[3] : nullptr;
    const uint8_t* __restrict b0 = b[0];
    const uint8_t* __restrict b1 = b[1];
    const uint8_t* __restrict b2 = b[2];
    const uint8_t* __restrict b3 = (Srcs >= 4) ? b[3] : nullptr;

    auto ld_m = [&](int r, int s) noexcept -> __m512i {
        if constexpr (Srcs < 4) {
            if (s >= 3) return _mm512_setzero_si512();
        }
        if (r >= Rows || (Row0Ones && r == 0)) return _mm512_setzero_si512();
        return gf256_mulmat_512(row_major_coeffs[static_cast<size_t>(r) * coeff_stride + static_cast<size_t>(s)]);
    };

    const __m512i m0_0 = ld_m(0, 0), m1_0 = ld_m(0, 1), m2_0 = ld_m(0, 2), m3_0 = ld_m(0, 3);
    const __m512i m0_1 = ld_m(1, 0), m1_1 = ld_m(1, 1), m2_1 = ld_m(1, 2), m3_1 = ld_m(1, 3);
    const __m512i m0_2 = ld_m(2, 0), m1_2 = ld_m(2, 1), m2_2 = ld_m(2, 2), m3_2 = ld_m(2, 3);
    const __m512i m0_3 = ld_m(3, 0), m1_3 = ld_m(3, 1), m2_3 = ld_m(3, 2), m3_3 = ld_m(3, 3);
    const __m512i m0_4 = ld_m(4, 0), m1_4 = ld_m(4, 1), m2_4 = ld_m(4, 2), m3_4 = ld_m(4, 3);
    const __m512i m0_5 = ld_m(5, 0), m1_5 = ld_m(5, 1), m2_5 = ld_m(5, 2), m3_5 = ld_m(5, 3);

    const bool has_b0 = (b0 != nullptr);
    const bool has_b1 = (b1 != nullptr);
    const bool has_b2 = (b2 != nullptr);
    const bool has_b3 = (Srcs >= 4) && (b3 != nullptr);

    size_t pos = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable) vectorize(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (; pos + 64u <= len; pos += 64u) {
        __m512i s0 = _mm512_loadu_si512(a0 + pos);
        if (has_b0) s0 = _mm512_xor_si512(s0, _mm512_loadu_si512(b0 + pos));
        __m512i s1 = _mm512_loadu_si512(a1 + pos);
        if (has_b1) s1 = _mm512_xor_si512(s1, _mm512_loadu_si512(b1 + pos));
        __m512i s2 = _mm512_loadu_si512(a2 + pos);
        if (has_b2) s2 = _mm512_xor_si512(s2, _mm512_loadu_si512(b2 + pos));
        __m512i s3 = _mm512_setzero_si512();
        if constexpr (Srcs >= 4) {
            s3 = _mm512_loadu_si512(a3 + pos);
            if (has_b3) s3 = _mm512_xor_si512(s3, _mm512_loadu_si512(b3 + pos));
        }

        auto rmw_mul_row = [&](uint8_t* __restrict dr, __m512i c0, __m512i c1, __m512i c2, __m512i c3) noexcept {
            __m512i acc = _mm512_xor_si512(_mm512_loadu_si512(dr + pos), gf256_mul_m512(s0, c0));
            acc = _mm512_xor_si512(acc, gf256_mul_m512(s1, c1));
            acc = _mm512_xor_si512(acc, gf256_mul_m512(s2, c2));
            if constexpr (Srcs >= 4) {
                acc = _mm512_xor_si512(acc, gf256_mul_m512(s3, c3));
            }
#if defined(__GNUC__) || defined(__clang__)
            CHEETAH_ASM_KEEP("+v"(acc));
#endif
            _mm512_storeu_si512(dr + pos, acc);
        };

        if constexpr (Row0Ones) {
            __m512i xsum = _mm512_ternarylogic_epi64(s0, s1, s2, 0x96);
            if constexpr (Srcs >= 4) xsum = _mm512_xor_si512(xsum, s3);
            __m512i v0 = _mm512_xor_si512(_mm512_loadu_si512(d0 + pos), xsum);
#if defined(__GNUC__) || defined(__clang__)
            CHEETAH_ASM_KEEP("+v"(v0));
#endif
            _mm512_storeu_si512(d0 + pos, v0);
        } else {
            rmw_mul_row(d0, m0_0, m1_0, m2_0, m3_0);
        }
        if constexpr (Rows >= 2) rmw_mul_row(d1, m0_1, m1_1, m2_1, m3_1);
        if constexpr (Rows >= 3) rmw_mul_row(d2, m0_2, m1_2, m2_2, m3_2);
        if constexpr (Rows >= 4) rmw_mul_row(d3, m0_3, m1_3, m2_3, m3_3);
        if constexpr (Rows >= 5) rmw_mul_row(d4, m0_4, m1_4, m2_4, m3_4);
        if constexpr (Rows >= 6) rmw_mul_row(d5, m0_5, m1_5, m2_5, m3_5);
    }

    if (pos < len) {
        const __mmask64 km = (uint64_t{1} << static_cast<uint32_t>(len - pos)) - uint64_t{1};
        __m512i s0 = _mm512_maskz_loadu_epi8(km, a0 + pos);
        if (has_b0) s0 = _mm512_xor_si512(s0, _mm512_maskz_loadu_epi8(km, b0 + pos));
        __m512i s1 = _mm512_maskz_loadu_epi8(km, a1 + pos);
        if (has_b1) s1 = _mm512_xor_si512(s1, _mm512_maskz_loadu_epi8(km, b1 + pos));
        __m512i s2 = _mm512_maskz_loadu_epi8(km, a2 + pos);
        if (has_b2) s2 = _mm512_xor_si512(s2, _mm512_maskz_loadu_epi8(km, b2 + pos));
        __m512i s3 = _mm512_setzero_si512();
        if constexpr (Srcs >= 4) {
            s3 = _mm512_maskz_loadu_epi8(km, a3 + pos);
            if (has_b3) s3 = _mm512_xor_si512(s3, _mm512_maskz_loadu_epi8(km, b3 + pos));
        }

        auto eval_row = [&](__m512i c0, __m512i c1, __m512i c2, __m512i c3) noexcept -> __m512i {
            __m512i acc = _mm512_xor_si512(gf256_mul_m512(s0, c0), gf256_mul_m512(s1, c1));
            if constexpr (Srcs == 3) {
                acc = _mm512_xor_si512(acc, gf256_mul_m512(s2, c2));
            } else {
                acc = _mm512_xor_si512(acc, _mm512_xor_si512(gf256_mul_m512(s2, c2), gf256_mul_m512(s3, c3)));
            }
            return acc;
        };

        if constexpr (Row0Ones) {
            __m512i xsum = _mm512_ternarylogic_epi64(s0, s1, s2, 0x96);
            if constexpr (Srcs >= 4) xsum = _mm512_xor_si512(xsum, s3);
            _mm512_mask_storeu_epi8(d0 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d0 + pos), xsum));
        } else {
            _mm512_mask_storeu_epi8(d0 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d0 + pos), eval_row(m0_0, m1_0, m2_0, m3_0)));
        }
        if constexpr (Rows >= 2) _mm512_mask_storeu_epi8(d1 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d1 + pos), eval_row(m0_1, m1_1, m2_1, m3_1)));
        if constexpr (Rows >= 3) _mm512_mask_storeu_epi8(d2 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d2 + pos), eval_row(m0_2, m1_2, m2_2, m3_2)));
        if constexpr (Rows >= 4) _mm512_mask_storeu_epi8(d3 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d3 + pos), eval_row(m0_3, m1_3, m2_3, m3_3)));
        if constexpr (Rows >= 5) _mm512_mask_storeu_epi8(d4 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d4 + pos), eval_row(m0_4, m1_4, m2_4, m3_4)));
        if constexpr (Rows >= 6) _mm512_mask_storeu_epi8(d5 + pos, km, _mm512_xor_si512(_mm512_maskz_loadu_epi8(km, d5 + pos), eval_row(m0_5, m1_5, m2_5, m3_5)));
    }
}

}  // namespace

CHEETAH_NOINLINE void gf256_mac_rmw_1src_8out(uint8_t* const dsts[8],
                                              uint32_t num_dst,
                                              const uint8_t* __restrict src,
                                              const uint8_t* __restrict src_xor,
                                              const uint8_t* __restrict coeffs,
                                              bool row0_is_ones,
                                              size_t len) noexcept {
    if (num_dst == 0u || num_dst > 8u || !src || len == 0u) return;
    if (row0_is_ones && num_dst == 1u) {
        if (src_xor) {
            const uint8_t* s2[2] = {src, src_xor};
            raid5_xor_stripe(dsts[0], s2, 2u, 0u, len, false);
        } else {
            const uint8_t* s1[1] = {src};
            raid5_xor_stripe(dsts[0], s1, 1u, 0u, len, false);
        }
        return;
    }
    if (src_xor != nullptr) {
        if (row0_is_ones) {
            switch (num_dst) {
                case 8u: gf256_mac_rmw_1src_8out_512_t<8, true, true>(dsts, src, src_xor, coeffs, len); break;
                case 7u: gf256_mac_rmw_1src_8out_512_t<7, true, true>(dsts, src, src_xor, coeffs, len); break;
                case 6u: gf256_mac_rmw_1src_8out_512_t<6, true, true>(dsts, src, src_xor, coeffs, len); break;
                case 5u: gf256_mac_rmw_1src_8out_512_t<5, true, true>(dsts, src, src_xor, coeffs, len); break;
                case 4u: gf256_mac_rmw_1src_8out_512_t<4, true, true>(dsts, src, src_xor, coeffs, len); break;
                case 3u: gf256_mac_rmw_1src_8out_512_t<3, true, true>(dsts, src, src_xor, coeffs, len); break;
                case 2u: gf256_mac_rmw_1src_8out_512_t<2, true, true>(dsts, src, src_xor, coeffs, len); break;
                default: break;
            }
        } else {
            switch (num_dst) {
                case 8u: gf256_mac_rmw_1src_8out_512_t<8, false, true>(dsts, src, src_xor, coeffs, len); break;
                case 7u: gf256_mac_rmw_1src_8out_512_t<7, false, true>(dsts, src, src_xor, coeffs, len); break;
                case 6u: gf256_mac_rmw_1src_8out_512_t<6, false, true>(dsts, src, src_xor, coeffs, len); break;
                case 5u: gf256_mac_rmw_1src_8out_512_t<5, false, true>(dsts, src, src_xor, coeffs, len); break;
                case 4u: gf256_mac_rmw_1src_8out_512_t<4, false, true>(dsts, src, src_xor, coeffs, len); break;
                case 3u: gf256_mac_rmw_1src_8out_512_t<3, false, true>(dsts, src, src_xor, coeffs, len); break;
                case 2u: gf256_mac_rmw_1src_8out_512_t<2, false, true>(dsts, src, src_xor, coeffs, len); break;
                case 1u: gf256_mac_rmw_1src_8out_512_t<1, false, true>(dsts, src, src_xor, coeffs, len); break;
                default: break;
            }
        }
        return;
    }
    if (row0_is_ones) {
        switch (num_dst) {
            case 8u: gf256_mac_rmw_1src_8out_512_t<8, true, false>(dsts, src, nullptr, coeffs, len); break;
            case 7u: gf256_mac_rmw_1src_8out_512_t<7, true, false>(dsts, src, nullptr, coeffs, len); break;
            case 6u: gf256_mac_rmw_1src_8out_512_t<6, true, false>(dsts, src, nullptr, coeffs, len); break;
            case 5u: gf256_mac_rmw_1src_8out_512_t<5, true, false>(dsts, src, nullptr, coeffs, len); break;
            case 4u: gf256_mac_rmw_1src_8out_512_t<4, true, false>(dsts, src, nullptr, coeffs, len); break;
            case 3u: gf256_mac_rmw_1src_8out_512_t<3, true, false>(dsts, src, nullptr, coeffs, len); break;
            case 2u: gf256_mac_rmw_1src_8out_512_t<2, true, false>(dsts, src, nullptr, coeffs, len); break;
            default: break;
        }
    } else {
        switch (num_dst) {
            case 8u: gf256_mac_rmw_1src_8out_512_t<8, false, false>(dsts, src, nullptr, coeffs, len); break;
            case 7u: gf256_mac_rmw_1src_8out_512_t<7, false, false>(dsts, src, nullptr, coeffs, len); break;
            case 6u: gf256_mac_rmw_1src_8out_512_t<6, false, false>(dsts, src, nullptr, coeffs, len); break;
            case 5u: gf256_mac_rmw_1src_8out_512_t<5, false, false>(dsts, src, nullptr, coeffs, len); break;
            case 4u: gf256_mac_rmw_1src_8out_512_t<4, false, false>(dsts, src, nullptr, coeffs, len); break;
            case 3u: gf256_mac_rmw_1src_8out_512_t<3, false, false>(dsts, src, nullptr, coeffs, len); break;
            case 2u: gf256_mac_rmw_1src_8out_512_t<2, false, false>(dsts, src, nullptr, coeffs, len); break;
            case 1u: gf256_mac_rmw_1src_8out_512_t<1, false, false>(dsts, src, nullptr, coeffs, len); break;
            default: break;
        }
    }
}

CHEETAH_NOINLINE void gf256_mac_rmw_2src_8out(uint8_t* const dsts[8],
                                              uint32_t num_dst,
                                              const uint8_t* __restrict a0,
                                              const uint8_t* __restrict b0,
                                              const uint8_t* __restrict a1,
                                              const uint8_t* __restrict b1,
                                              const uint8_t* __restrict coeffs0,
                                              const uint8_t* __restrict coeffs1,
                                              bool row0_is_ones,
                                              size_t len) noexcept {
    if (num_dst == 0u || num_dst > 8u || !a0 || !a1 || len == 0u) return;
    for (uint32_t rl = 0u; rl < num_dst; rl += 6u) {
        const uint32_t take = (num_dst - rl > 6u) ? 6u : (num_dst - rl);
        uint8_t* const* sub_d = dsts + rl;
        const uint8_t* sub_c0 = coeffs0 + rl;
        const uint8_t* sub_c1 = coeffs1 + rl;
        const bool sub_r0 = (row0_is_ones && rl == 0u);
        if (sub_r0) {
            switch (take) {
                case 6u: gf256_mac_rmw_2src_8out_512_t<6, true>(sub_d, a0, b0, a1, b1, sub_c0, sub_c1, len); break;
                case 5u: gf256_mac_rmw_2src_8out_512_t<5, true>(sub_d, a0, b0, a1, b1, sub_c0, sub_c1, len); break;
                case 4u: gf256_mac_rmw_2src_8out_512_t<4, true>(sub_d, a0, b0, a1, b1, sub_c0, sub_c1, len); break;
                case 3u: gf256_mac_rmw_2src_8out_512_t<3, true>(sub_d, a0, b0, a1, b1, sub_c0, sub_c1, len); break;
                case 2u: gf256_mac_rmw_2src_8out_512_t<2, true>(sub_d, a0, b0, a1, b1, sub_c0, sub_c1, len); break;
                default: break;
            }
        } else {
            switch (take) {
                case 6u: gf256_mac_rmw_2src_8out_512_t<6, false>(sub_d, a0, b0, a1, b1, sub_c0, sub_c1, len); break;
                case 5u: gf256_mac_rmw_2src_8out_512_t<5, false>(sub_d, a0, b0, a1, b1, sub_c0, sub_c1, len); break;
                case 4u: gf256_mac_rmw_2src_8out_512_t<4, false>(sub_d, a0, b0, a1, b1, sub_c0, sub_c1, len); break;
                case 3u: gf256_mac_rmw_2src_8out_512_t<3, false>(sub_d, a0, b0, a1, b1, sub_c0, sub_c1, len); break;
                case 2u: gf256_mac_rmw_2src_8out_512_t<2, false>(sub_d, a0, b0, a1, b1, sub_c0, sub_c1, len); break;
                case 1u: gf256_mac_rmw_2src_8out_512_t<1, false>(sub_d, a0, b0, a1, b1, sub_c0, sub_c1, len); break;
                default: break;
            }
        }
    }
}

CHEETAH_NOINLINE void gf256_mac_rmw_4out(uint8_t* const dsts[4],
                                         uint32_t num_dst,
                                         const uint8_t* const* __restrict srcs,
                                         uint32_t num_src,
                                         const uint8_t* __restrict row_major_mat,
                                         bool row0_is_ones,
                                         size_t len) noexcept {
    if (num_dst == 0u || num_src == 0u || len == 0u) return;
    if (row0_is_ones && num_dst == 1u) {
        raid5_xor_stripe(dsts[0], srcs, num_src, 0u, len, false);
        return;
    }
    for (uint32_t ub = 0u; ub < num_src; ub += 4u) {
        const uint32_t ucnt = (num_src - ub >= 4u) ? 4u : (num_src - ub);
        const uint8_t* const* sp = srcs + ub;
        const uint8_t* mp = row_major_mat + ub;
        if (row0_is_ones) {
            switch (num_dst) {
                case 4u: gf256_mac_rmw_4out_512_dispatch_u<4, true>(dsts, sp, ucnt, mp, num_src, len); break;
                case 3u: gf256_mac_rmw_4out_512_dispatch_u<3, true>(dsts, sp, ucnt, mp, num_src, len); break;
                case 2u: gf256_mac_rmw_4out_512_dispatch_u<2, true>(dsts, sp, ucnt, mp, num_src, len); break;
                default: break;
            }
        } else {
            switch (num_dst) {
                case 4u: gf256_mac_rmw_4out_512_dispatch_u<4, false>(dsts, sp, ucnt, mp, num_src, len); break;
                case 3u: gf256_mac_rmw_4out_512_dispatch_u<3, false>(dsts, sp, ucnt, mp, num_src, len); break;
                case 2u: gf256_mac_rmw_4out_512_dispatch_u<2, false>(dsts, sp, ucnt, mp, num_src, len); break;
                case 1u: gf256_mac_rmw_4out_512_dispatch_u<1, false>(dsts, sp, ucnt, mp, num_src, len); break;
                default: break;
            }
        }
    }
}

CHEETAH_NOINLINE void gf256_mac_rmw_4src_8out(uint8_t* const dsts[8],
                                              uint32_t num_dst,
                                              const uint8_t* const a[4],
                                              const uint8_t* const b[4],
                                              uint32_t num_src,
                                              const uint8_t* __restrict row_major_coeffs,
                                              uint32_t coeff_stride,
                                              bool row0_is_ones,
                                              size_t len) noexcept {
    if (num_dst == 0u || num_dst > 8u || (num_src != 3u && num_src != 4u) || len == 0u) return;
    uint32_t rl = 0u;
    while (rl < num_dst) {
        const bool sub_r0 = (row0_is_ones && rl == 0u);
        const uint32_t cap = (num_src == 3u) ? (sub_r0 ? 5u : 4u) : (sub_r0 ? 4u : 3u);
        const uint32_t take = (num_dst - rl > cap) ? cap : (num_dst - rl);
        uint8_t* const* sub_d = dsts + rl;
        const uint8_t* sub_c = row_major_coeffs + static_cast<size_t>(rl) * coeff_stride;
        if (num_src == 3u) {
            if (sub_r0) {
                switch (take) {
                    case 5u: gf256_mac_rmw_4src_8out_512_t<5, 3, true>(sub_d, a, b, sub_c, coeff_stride, len); break;
                    case 4u: gf256_mac_rmw_4src_8out_512_t<4, 3, true>(sub_d, a, b, sub_c, coeff_stride, len); break;
                    case 3u: gf256_mac_rmw_4src_8out_512_t<3, 3, true>(sub_d, a, b, sub_c, coeff_stride, len); break;
                    case 2u: gf256_mac_rmw_4src_8out_512_t<2, 3, true>(sub_d, a, b, sub_c, coeff_stride, len); break;
                    case 1u: gf256_mac_rmw_4src_8out_512_t<1, 3, true>(sub_d, a, b, sub_c, coeff_stride, len); break;
                    default: break;
                }
            } else {
                switch (take) {
                    case 4u: gf256_mac_rmw_4src_8out_512_t<4, 3, false>(sub_d, a, b, sub_c, coeff_stride, len); break;
                    case 3u: gf256_mac_rmw_4src_8out_512_t<3, 3, false>(sub_d, a, b, sub_c, coeff_stride, len); break;
                    case 2u: gf256_mac_rmw_4src_8out_512_t<2, 3, false>(sub_d, a, b, sub_c, coeff_stride, len); break;
                    case 1u: gf256_mac_rmw_4src_8out_512_t<1, 3, false>(sub_d, a, b, sub_c, coeff_stride, len); break;
                    default: break;
                }
            }
        } else {
            if (sub_r0) {
                switch (take) {
                    case 4u: gf256_mac_rmw_4src_8out_512_t<4, 4, true>(sub_d, a, b, sub_c, coeff_stride, len); break;
                    case 3u: gf256_mac_rmw_4src_8out_512_t<3, 4, true>(sub_d, a, b, sub_c, coeff_stride, len); break;
                    case 2u: gf256_mac_rmw_4src_8out_512_t<2, 4, true>(sub_d, a, b, sub_c, coeff_stride, len); break;
                    case 1u: gf256_mac_rmw_4src_8out_512_t<1, 4, true>(sub_d, a, b, sub_c, coeff_stride, len); break;
                    default: break;
                }
            } else {
                switch (take) {
                    case 3u: gf256_mac_rmw_4src_8out_512_t<3, 4, false>(sub_d, a, b, sub_c, coeff_stride, len); break;
                    case 2u: gf256_mac_rmw_4src_8out_512_t<2, 4, false>(sub_d, a, b, sub_c, coeff_stride, len); break;
                    case 1u: gf256_mac_rmw_4src_8out_512_t<1, 4, false>(sub_d, a, b, sub_c, coeff_stride, len); break;
                    default: break;
                }
            }
        }
        rl += take;
    }
}

void gf256_matmul_pkt64_acc(uint8_t* const* dsts,
                            uint32_t num_dst,
                            const uint8_t* const* srcs,
                            uint32_t num_src,
                            const uint8_t* col_mat,
                            bool first_batch,
                            bool row0_is_ones,
                            bool col0_is_ones) noexcept {
    if (num_dst == 0u || num_src == 0u) return;
    assert(num_dst <= 8u && num_src <= 8u);
    uint32_t r = 0u;
    auto run_grp = [&](uint32_t r0, uint32_t rcnt) noexcept {
        uint8_t sub_col[8u * 8u];
        const uint8_t* cm = col_mat;
        if (r0 != 0u || rcnt != num_dst) {
            for (uint32_t j = 0u; j < num_src; ++j) {
                for (uint32_t dr = 0u; dr < rcnt; ++dr) {
                    sub_col[j * rcnt + dr] = col_mat[j * num_dst + r0 + dr];
                }
            }
            cm = sub_col;
        }
        const bool blk_r0 = row0_is_ones && (r0 == 0u);
        const bool eff_c0 = first_batch && col0_is_ones;
        uint8_t* const* dp = dsts + r0;
        if (blk_r0) {
            switch (rcnt) {
                case 8u: gf256_matmul_tile_wide<8, 1, true>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                case 6u: gf256_matmul_tile_wide<6, 1, true>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                case 4u: gf256_matmul_tile_wide<4, 1, true>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                case 3u: gf256_matmul_tile_wide<3, 1, true>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                case 2u: gf256_matmul_tile_wide<2, 1, true>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                default: gf256_matmul_tile_wide<1, 1, true>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
            }
        } else {
            switch (rcnt) {
                case 8u: gf256_matmul_tile_wide<8, 1, false>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                case 6u: gf256_matmul_tile_wide<6, 1, false>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                case 4u: gf256_matmul_tile_wide<4, 1, false>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                case 3u: gf256_matmul_tile_wide<3, 1, false>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                case 2u: gf256_matmul_tile_wide<2, 1, false>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                default: gf256_matmul_tile_wide<1, 1, false>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
            }
        }
    };
    if (num_dst == 8u) { run_grp(0u, 8u); return; }
    if (num_dst == 6u) { run_grp(0u, 6u); return; }
    if (num_dst >= 6u) { run_grp(0u, 6u); r = 6u; }
    while (num_dst - r >= 4u) { run_grp(r, 4u); r += 4u; }
    if (num_dst - r == 3u) { run_grp(r, 3u); return; }
    if (num_dst - r == 2u) { run_grp(r, 2u); return; }
    if (num_dst - r == 1u) { run_grp(r, 1u); return; }
}

}  // namespace cheetah_core::r0_avx512_gfni

#endif  // defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))
