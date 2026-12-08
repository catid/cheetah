// Strictly pure-POD 512-bit AVX-512F/BW/VL + GFNI leaf kernels for Regime 0
// (Direct Matrix / RAID-5 / RAID-6).
// ZERO STL containers/templates -> ZERO COMDAT symbol poisoning across baseline TUs.

#if defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))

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

inline size_t min_sz(size_t a, size_t b) noexcept { return (a < b) ? a : b; }
inline uint32_t min_u32(uint32_t a, uint32_t b) noexcept { return (a < b) ? a : b; }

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
                const __m256i p0 = _mm256_gf2p8mul_epi8(sv0, ymm_broadcast_u8(cm[r]));
                const __m256i p1 = _mm256_gf2p8mul_epi8(sv1, ymm_broadcast_u8(cm[Rows + r]));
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
                acc[r] = _mm256_xor_si256(acc[r], _mm256_gf2p8mul_epi8(sv, vc));
            }
        }
        for (int r = 0; r < Rows; ++r) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[r] + cur), acc[r]);
        }
    }
}

template <int Rows, bool Row0Ones>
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
            for (int r = 0; r < Rows; ++r) {
                acc[r] = s0;
            }
        } else if (first_batch) {
            for (int r = 0; r < Rows; ++r) {
                acc[r] = _mm512_setzero_si512();
            }
        } else {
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
            for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                const __m512i p0 = _mm512_gf2p8mul_epi8(sv0, zmm_broadcast_u8(cm[r]));
                const __m512i p1 = _mm512_gf2p8mul_epi8(sv1, zmm_broadcast_u8(cm[Rows + r]));
                acc[r] = zmm_xor3(acc[r], p0, p1);
            }
        }
        if (j < num_src) {
            const __m512i sv = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j] + cur));
            if constexpr (Row0Ones) {
                acc[0] = _mm512_xor_si512(acc[0], sv);
            }
            for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                const __m512i vc = zmm_broadcast_u8(cm[r]);
                acc[r] = _mm512_xor_si512(acc[r], _mm512_gf2p8mul_epi8(sv, vc));
            }
        }
        for (int r = 0; r < Rows; ++r) {
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dsts[r] + cur), acc[r]);
        }
    }

    if (pos + 32 <= len) {
        gf256_matmul_tile_32B_ymm<Rows, Row0Ones>(
            dsts, srcs, col_mat, num_src, offset + pos, len - pos, first_batch, col0_is_ones);
    }
}

template <int Rows, int Vecs, bool Row0Ones>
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
            for (int v = 0; v < Vecs; ++v) {
                const __m512i sv0 = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(s0 + static_cast<size_t>(v) * 64u));
                for (int r = 0; r < Rows; ++r) {
                    acc[r][v] = sv0;
                }
            }
        } else if (first_batch) {
            for (int r = 0; r < Rows; ++r) {
                for (int v = 0; v < Vecs; ++v) {
                    acc[r][v] = _mm512_setzero_si512();
                }
            }
        } else {
            for (int r = 0; r < Rows; ++r) {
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
#endif
        for (; j + 2u <= num_src; j += 2u, cm += 2 * Rows) {
            const uint8_t* sa = srcs[j] + cur;
            const uint8_t* sb = srcs[j + 1u] + cur;
            __m512i sva[Vecs];
            __m512i svb[Vecs];
            for (int v = 0; v < Vecs; ++v) {
                sva[v] = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(sa + static_cast<size_t>(v) * 64u));
                svb[v] = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(sb + static_cast<size_t>(v) * 64u));
            }
            if constexpr (Row0Ones) {
                for (int v = 0; v < Vecs; ++v) {
                    acc[0][v] = zmm_xor3(acc[0][v], sva[v], svb[v]);
                }
            }
            for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                const __m512i vca = zmm_broadcast_u8(cm[r]);
                const __m512i vcb = zmm_broadcast_u8(cm[Rows + r]);
                for (int v = 0; v < Vecs; ++v) {
                    const __m512i pa = _mm512_gf2p8mul_epi8(sva[v], vca);
                    const __m512i pb = _mm512_gf2p8mul_epi8(svb[v], vcb);
                    acc[r][v] = zmm_xor3(acc[r][v], pa, pb);
                }
            }
        }
        if (j < num_src) {
            const uint8_t* sj = srcs[j] + cur;
            __m512i sv[Vecs];
            for (int v = 0; v < Vecs; ++v) {
                sv[v] = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(sj + static_cast<size_t>(v) * 64u));
            }
            if constexpr (Row0Ones) {
                for (int v = 0; v < Vecs; ++v) {
                    acc[0][v] = _mm512_xor_si512(acc[0][v], sv[v]);
                }
            }
            for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                const __m512i vc = zmm_broadcast_u8(cm[r]);
                for (int v = 0; v < Vecs; ++v) {
                    acc[r][v] = _mm512_xor_si512(acc[r][v], _mm512_gf2p8mul_epi8(sv[v], vc));
                }
            }
        }

        for (int r = 0; r < Rows; ++r) {
            for (int v = 0; v < Vecs; ++v) {
                _mm512_storeu_si512(
                    reinterpret_cast<__m512i*>(dsts[r] + cur + static_cast<size_t>(v) * 64u),
                    acc[r][v]);
            }
        }
    }

    if (pos < len) {
        gf256_matmul_tile_64B<Rows, Row0Ones>(
            dsts, srcs, col_mat, num_src, offset + pos, len - pos, first_batch, col0_is_ones);
    }
}

struct PackedTowerCoef {
    uint8_t k0;
    uint8_t k1;
    uint8_t k2;
    uint8_t pad;
};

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

static CHEETAH_FORCE_INLINE void tower_store_altmap_128B(uint8_t* ptr, PlanarVec64 v) noexcept {
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(ptr), _mm512_shuffle_i64x2(v.lo, v.hi, 0x44));
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(ptr + 64), _mm512_shuffle_i64x2(v.lo, v.hi, 0xEE));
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

static CHEETAH_FORCE_INLINE void tower_store_interleaved_128B(uint8_t* ptr, PlanarVec64 v) noexcept {
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(ptr), _mm512_unpacklo_epi8(v.lo, v.hi));
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(ptr + 64), _mm512_unpackhi_epi8(v.lo, v.hi));
}

template <int Rows, bool PlanarAltmap, bool Row0Ones>
CHEETAH_NOINLINE void gf65536_matmul_tile_64B_ymm(uint8_t* const* __restrict dsts,
                                                  const uint8_t* const* __restrict srcs,
                                                  const PackedTowerCoef* __restrict col_mat,
                                                  uint32_t num_src,
                                                  size_t offset,
                                                  size_t len,
                                                  bool first_batch,
                                                  bool col0_is_ones) noexcept {
    static_assert(Rows >= 1 && Rows <= 8, "Keep <= 16 planar EVEX YMM accumulators for zero spills");
    const bool preload_src0 = (col0_is_ones && first_batch);
    const uint32_t j_start = preload_src0 ? 1u : 0u;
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
            for (int r = 0; r < Rows; ++r) {
                acc_lo[r] = s0_lo;
                acc_hi[r] = s0_hi;
            }
        } else if (first_batch) {
            for (int r = 0; r < Rows; ++r) {
                acc_lo[r] = _mm256_setzero_si256();
                acc_hi[r] = _mm256_setzero_si256();
            }
        } else {
            for (int r = 0; r < Rows; ++r) {
                const auto* dp = reinterpret_cast<const __m256i*>(dsts[r] + cur);
                if constexpr (PlanarAltmap) {
                    acc_lo[r] = _mm256_loadu_si256(dp);
                    acc_hi[r] = _mm256_loadu_si256(dp + 1);
                } else {
                    const PlanarVec32 p = tower_deinterleave_inlane_64B(
                        _mm256_loadu_si256(dp), _mm256_loadu_si256(dp + 1));
                    acc_lo[r] = p.lo;
                    acc_hi[r] = p.hi;
                }
            }
        }

        const PackedTowerCoef* cm = col_mat + static_cast<size_t>(j_start) * Rows;
#if defined(__clang__)
#pragma clang loop unroll(disable)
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
                for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                    const __m256i p0 = _mm256_gf2p8mul_epi8(s_lo, ymm_broadcast_u8(cm[r].k0));
                    const __m256i p1 = _mm256_gf2p8mul_epi8(s_hi, ymm_broadcast_u8(cm[r].k1));
                    const __m256i p2 = _mm256_gf2p8mul_epi8(s_xor, ymm_broadcast_u8(cm[r].k2));
                    acc_lo[r] = ymm_xor3(acc_lo[r], p0, p1);
                    acc_hi[r] = ymm_xor3(acc_hi[r], p0, p2);
                }
            }
        }

        for (int r = 0; r < Rows; ++r) {
            auto* dp = reinterpret_cast<__m256i*>(dsts[r] + cur);
            if constexpr (PlanarAltmap) {
                _mm256_storeu_si256(dp, acc_lo[r]);
                _mm256_storeu_si256(dp + 1, acc_hi[r]);
            } else {
                __m256i out0, out1;
                tower_interleave_inlane_64B(PlanarVec32{acc_lo[r], acc_hi[r]}, out0, out1);
                _mm256_storeu_si256(dp, out0);
                _mm256_storeu_si256(dp + 1, out1);
            }
        }
    }
}

template <int Rows, bool PlanarAltmap, bool Row0Ones>
CHEETAH_NOINLINE void gf65536_matmul_tile_128B(uint8_t* const* __restrict dsts,
                                               const uint8_t* const* __restrict srcs,
                                               const PackedTowerCoef* __restrict col_mat,
                                               uint32_t num_src,
                                               size_t offset,
                                               size_t len,
                                               bool first_batch,
                                               bool col0_is_ones) noexcept {
    static_assert(Rows >= 1 && Rows <= 8, "Keep <= 16 planar ZMM accumulators for zero spills");
    const bool preload_src0 = (col0_is_ones && first_batch);
    const uint32_t j_start = preload_src0 ? 1u : 0u;
    const __m512i shuf = tower_deinterleave_shuffle_mask_512();
    size_t pos = 0;

    for (; pos + 128 <= len; pos += 128) {
        const size_t cur = offset + pos;
        __m512i acc_lo[Rows];
        __m512i acc_hi[Rows];
        if (preload_src0) {
            const PlanarVec64 s0 = PlanarAltmap
                                       ? tower_load_altmap_128B(srcs[0] + cur)
                                       : tower_load_interleaved_128B(srcs[0] + cur, shuf);
            for (int r = 0; r < Rows; ++r) {
                acc_lo[r] = s0.lo;
                acc_hi[r] = s0.hi;
            }
        } else if (first_batch) {
            for (int r = 0; r < Rows; ++r) {
                acc_lo[r] = _mm512_setzero_si512();
                acc_hi[r] = _mm512_setzero_si512();
            }
        } else {
            for (int r = 0; r < Rows; ++r) {
                const PlanarVec64 d = PlanarAltmap
                                          ? tower_load_altmap_128B(dsts[r] + cur)
                                          : tower_load_interleaved_128B(dsts[r] + cur, shuf);
                acc_lo[r] = d.lo;
                acc_hi[r] = d.hi;
            }
        }

        const PackedTowerCoef* cm = col_mat + static_cast<size_t>(j_start) * Rows;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t j = j_start; j < num_src; ++j, cm += Rows) {
            const PlanarVec64 s = PlanarAltmap
                                      ? tower_load_altmap_128B(srcs[j] + cur)
                                      : tower_load_interleaved_128B(srcs[j] + cur, shuf);
            if constexpr (Row0Ones) {
                acc_lo[0] = _mm512_xor_si512(acc_lo[0], s.lo);
                acc_hi[0] = _mm512_xor_si512(acc_hi[0], s.hi);
            }
            if constexpr (!Row0Ones || Rows > 1) {
                const __m512i s_xor = _mm512_xor_si512(s.lo, s.hi);
                for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                    const __m512i p0 = _mm512_gf2p8mul_epi8(s.lo, zmm_broadcast_u8(cm[r].k0));
                    const __m512i p1 = _mm512_gf2p8mul_epi8(s.hi, zmm_broadcast_u8(cm[r].k1));
                    const __m512i p2 = _mm512_gf2p8mul_epi8(s_xor, zmm_broadcast_u8(cm[r].k2));
                    acc_lo[r] = zmm_xor3(acc_lo[r], p0, p1);
                    acc_hi[r] = zmm_xor3(acc_hi[r], p0, p2);
                }
            }
        }

        for (int r = 0; r < Rows; ++r) {
            if constexpr (PlanarAltmap) {
                tower_store_altmap_128B(dsts[r] + cur, PlanarVec64{acc_lo[r], acc_hi[r]});
            } else {
                tower_store_interleaved_128B(dsts[r] + cur, PlanarVec64{acc_lo[r], acc_hi[r]});
            }
        }
    }

    if (pos + 64 <= len) {
        gf65536_matmul_tile_64B_ymm<Rows, PlanarAltmap, Row0Ones>(
            dsts, srcs, col_mat, num_src, offset + pos, len - pos, first_batch, col0_is_ones);
    }
}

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

CHEETAH_NOINLINE void raid5_xor_stripe(uint8_t* __restrict dst,
                                       const uint8_t* const* __restrict srcs,
                                       uint32_t num_src,
                                       size_t offset,
                                       size_t len,
                                       bool first_batch) noexcept {
    if (num_src == 0 || len == 0) {
        if (first_batch && len > 0) std::memset(dst + offset, 0, len);
        return;
    }

    size_t pos = 0;
    for (; pos + 128 <= len; pos += 128) {
        const size_t cur = offset + pos;
        __m512i v0, v1;
        uint32_t j = 0;
        if (first_batch) {
            const uint8_t* s0 = srcs[0] + cur;
            v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0));
            v1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s0 + 64));
            j = 1u;
        } else {
            const uint8_t* d = dst + cur;
            v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(d));
            v1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(d + 64));
        }
        for (; j + 2u <= num_src; j += 2u) {
            const uint8_t* sa = srcs[j] + cur;
            const uint8_t* sb = srcs[j + 1u] + cur;
            v0 = zmm_xor3(v0,
                          _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sa)),
                          _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sb)));
            v1 = zmm_xor3(v1,
                          _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sa + 64)),
                          _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sb + 64)));
        }
        if (j < num_src) {
            const uint8_t* sj = srcs[j] + cur;
            v0 = _mm512_xor_si512(v0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sj)));
            v1 = _mm512_xor_si512(v1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sj + 64)));
        }
        uint8_t* d = dst + cur;
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d), v0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(d + 64), v1);
    }

    for (; pos + 64 <= len; pos += 64) {
        const size_t cur = offset + pos;
        __m512i v = first_batch
                        ? _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[0] + cur))
                        : _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + cur));
        uint32_t j = first_batch ? 1u : 0u;
        for (; j + 2u <= num_src; j += 2u) {
            v = zmm_xor3(v,
                         _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j] + cur)),
                         _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j + 1u] + cur)));
        }
        if (j < num_src) {
            v = _mm512_xor_si512(v, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j] + cur)));
        }
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + cur), v);
    }

    if (pos + 32 <= len) {
        const size_t cur = offset + pos;
        __m256i v = first_batch
                        ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + cur))
                        : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + cur));
        uint32_t j = first_batch ? 1u : 0u;
        for (; j + 2u <= num_src; j += 2u) {
            v = ymm_xor3(v,
                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur)),
                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j + 1u] + cur)));
        }
        if (j < num_src) {
            v = _mm256_xor_si256(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + cur), v);
        pos += 32;
    }

    for (; pos < len; ++pos) {
        const size_t cur = offset + pos;
        uint8_t acc = first_batch ? srcs[0][cur] : dst[cur];
        for (uint32_t j = first_batch ? 1u : 0u; j < num_src; ++j) {
            acc ^= srcs[j][cur];
        }
        dst[cur] = acc;
    }
}

CHEETAH_NOINLINE void raid6_pq_stripe(uint8_t* __restrict dst_p,
                                      uint8_t* __restrict dst_q,
                                      const uint8_t* const* __restrict srcs,
                                      const uint8_t* __restrict coefs_q,
                                      uint32_t num_src,
                                      size_t offset,
                                      size_t len,
                                      bool first_batch) noexcept {
    if (num_src == 0 || len == 0) {
        if (first_batch && len > 0) {
            std::memset(dst_p + offset, 0, len);
            std::memset(dst_q + offset, 0, len);
        }
        return;
    }

    size_t pos = 0;
    for (; pos + 128 <= len; pos += 128) {
        const size_t cur = offset + pos;
        __m512i p0, p1, q0, q1;
        if (first_batch) {
            p0 = p1 = _mm512_setzero_si512();
            q0 = q1 = _mm512_setzero_si512();
        } else {
            p0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst_p + cur));
            p1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst_p + cur + 64));
            q0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst_q + cur));
            q1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst_q + cur + 64));
        }

        uint32_t j = 0;
        for (; j + 2u <= num_src; j += 2u) {
            const uint8_t* sa = srcs[j] + cur;
            const uint8_t* sb = srcs[j + 1u] + cur;
            const __m512i vca = zmm_broadcast_u8(coefs_q[j]);
            const __m512i vcb = zmm_broadcast_u8(coefs_q[j + 1u]);

            const __m512i da0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sa));
            const __m512i db0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sb));
            p0 = zmm_xor3(p0, da0, db0);
            q0 = zmm_xor3(q0, _mm512_gf2p8mul_epi8(da0, vca), _mm512_gf2p8mul_epi8(db0, vcb));

            const __m512i da1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sa + 64));
            const __m512i db1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sb + 64));
            p1 = zmm_xor3(p1, da1, db1);
            q1 = zmm_xor3(q1, _mm512_gf2p8mul_epi8(da1, vca), _mm512_gf2p8mul_epi8(db1, vcb));
        }
        if (j < num_src) {
            const uint8_t* sj = srcs[j] + cur;
            const __m512i vc = zmm_broadcast_u8(coefs_q[j]);
            const __m512i d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sj));
            const __m512i d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sj + 64));
            p0 = _mm512_xor_si512(p0, d0);
            p1 = _mm512_xor_si512(p1, d1);
            q0 = _mm512_xor_si512(q0, _mm512_gf2p8mul_epi8(d0, vc));
            q1 = _mm512_xor_si512(q1, _mm512_gf2p8mul_epi8(d1, vc));
        }

        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_p + cur), p0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_p + cur + 64), p1);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_q + cur), q0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_q + cur + 64), q1);
    }

    for (; pos + 64 <= len; pos += 64) {
        const size_t cur = offset + pos;
        __m512i p = first_batch ? _mm512_setzero_si512()
                                : _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst_p + cur));
        __m512i q = first_batch ? _mm512_setzero_si512()
                                : _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst_q + cur));
        uint32_t j = 0;
        for (; j + 2u <= num_src; j += 2u) {
            const __m512i da = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j] + cur));
            const __m512i db = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j + 1u] + cur));
            const __m512i vca = zmm_broadcast_u8(coefs_q[j]);
            const __m512i vcb = zmm_broadcast_u8(coefs_q[j + 1u]);
            p = zmm_xor3(p, da, db);
            q = zmm_xor3(q, _mm512_gf2p8mul_epi8(da, vca), _mm512_gf2p8mul_epi8(db, vcb));
        }
        if (j < num_src) {
            const __m512i d = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(srcs[j] + cur));
            const __m512i vc = zmm_broadcast_u8(coefs_q[j]);
            p = _mm512_xor_si512(p, d);
            q = _mm512_xor_si512(q, _mm512_gf2p8mul_epi8(d, vc));
        }
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_p + cur), p);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_q + cur), q);
    }

    if (pos + 32 <= len) {
        const size_t cur = offset + pos;
        __m256i p = first_batch ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_p + cur));
        __m256i q = first_batch ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_q + cur));
        uint32_t j = 0;
        for (; j + 2u <= num_src; j += 2u) {
            const __m256i da = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur));
            const __m256i db = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j + 1u] + cur));
            const __m256i vca = ymm_broadcast_u8(coefs_q[j]);
            const __m256i vcb = ymm_broadcast_u8(coefs_q[j + 1u]);
            p = ymm_xor3(p, da, db);
            q = ymm_xor3(q, _mm256_gf2p8mul_epi8(da, vca), _mm256_gf2p8mul_epi8(db, vcb));
        }
        if (j < num_src) {
            const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur));
            const __m256i vc = ymm_broadcast_u8(coefs_q[j]);
            p = _mm256_xor_si256(p, d);
            q = _mm256_xor_si256(q, _mm256_gf2p8mul_epi8(d, vc));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_p + cur), p);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + cur), q);
        pos += 32;
    }

    for (; pos < len; ++pos) {
        const size_t cur = offset + pos;
        uint8_t p = first_batch ? 0u : dst_p[cur];
        uint8_t q = first_batch ? 0u : dst_q[cur];
        for (uint32_t j = 0; j < num_src; ++j) {
            const uint8_t d = srcs[j][cur];
            p ^= d;
            q ^= gf256_mul(coefs_q[j], d);
        }
        dst_p[cur] = p;
        dst_q[cur] = q;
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

        const __m512i mp0 = _mm512_gf2p8mul_epi8(sp0, v_ga_inv);
        const __m512i mq0 = _mm512_gf2p8mul_epi8(sq0, v_inv);
        const __m512i db0 = _mm512_xor_si512(mp0, mq0);
        const __m512i da0 = zmm_xor3(sp0, mp0, mq0);

        const __m512i mp1 = _mm512_gf2p8mul_epi8(sp1, v_ga_inv);
        const __m512i mq1 = _mm512_gf2p8mul_epi8(sq1, v_inv);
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

        const __m512i mp0 = _mm512_gf2p8mul_epi8(sp0, v_ga_inv);
        const __m512i mq0 = _mm512_gf2p8mul_epi8(sq0, v_inv);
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
        const __m256i mp0 = _mm256_gf2p8mul_epi8(sp0, v_ga_inv256);
        const __m256i mq0 = _mm256_gf2p8mul_epi8(sq0, v_inv256);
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

void gf256_matmul_dispatch_range(uint8_t* const* dsts,
                                 uint32_t num_dst,
                                 const uint8_t* const* srcs,
                                 uint32_t num_src,
                                 const uint8_t* row_major_mat,
                                 size_t offset,
                                 size_t len,
                                 size_t chunk_bytes,
                                 bool row0_is_ones,
                                 bool col0_is_ones) noexcept {
    if (num_dst == 0 || len == 0) return;
    if (num_src == 0) {
        for (uint32_t r = 0; r < num_dst; ++r) std::memset(dsts[r] + offset, 0, len);
        return;
    }
    const size_t c_step = (chunk_bytes > 0) ? chunk_bytes : len;

    uint8_t col_buf[16u * kSourceBatch];

    auto run_row_block = [&](uint32_t r0, uint32_t rcnt) {
        const bool blk_row0 = row0_is_ones && (r0 == 0u);
        for (size_t c_off = 0; c_off < len; c_off += c_step) {
            const size_t c_len = min_sz(c_step, len - c_off);
            const size_t vec_len = c_len & ~size_t(31u);
            for (uint32_t jb = 0; jb < num_src; jb += kSourceBatch) {
                const uint32_t jcnt = min_u32(kSourceBatch, num_src - jb);
                for (uint32_t j = 0; j < jcnt; ++j) {
                    for (uint32_t r = 0; r < rcnt; ++r) {
                        col_buf[j * rcnt + r] =
                            row_major_mat[static_cast<size_t>(r0 + r) * num_src + (jb + j)];
                    }
                }
                const bool first = (jb == 0u);
                if (vec_len > 0) {
                    uint8_t* const* d_ptr = dsts + r0;
                    const uint8_t* const* s_ptr = srcs + jb;
                    if (blk_row0) {
                        switch (rcnt) {
                            case 16: gf256_matmul_tile_64B<16, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 12: gf256_matmul_tile_64B<12, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 8:  gf256_matmul_tile_wide<8, 2, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 6:  gf256_matmul_tile_wide<6, 2, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 4:  gf256_matmul_tile_wide<4, 4, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 3:  gf256_matmul_tile_wide<3, 4, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 2:  gf256_matmul_tile_wide<2, 4, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 1:  gf256_matmul_tile_wide<1, 4, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            default: break;
                        }
                    } else {
                        switch (rcnt) {
                            case 16: gf256_matmul_tile_64B<16, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 12: gf256_matmul_tile_64B<12, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 8:  gf256_matmul_tile_wide<8, 2, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 6:  gf256_matmul_tile_wide<6, 2, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 4:  gf256_matmul_tile_wide<4, 4, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 3:  gf256_matmul_tile_wide<3, 4, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 2:  gf256_matmul_tile_wide<2, 4, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 1:  gf256_matmul_tile_wide<1, 4, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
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
    while (r + 6u <= num_dst)  { run_row_block(r, 6u);  r += 6u;  }
    while (r + 4u <= num_dst)  { run_row_block(r, 4u);  r += 4u;  }
    while (r + 3u <= num_dst)  { run_row_block(r, 3u);  r += 3u;  }
    while (r + 2u <= num_dst)  { run_row_block(r, 2u);  r += 2u;  }
    while (r + 1u <= num_dst)  { run_row_block(r, 1u);  r += 1u;  }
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
                                   bool col0_is_ones) noexcept {
    if (num_dst == 0 || len == 0) return;
    if (num_src == 0) {
        for (uint32_t r = 0; r < num_dst; ++r) std::memset(dsts[r] + offset, 0, len);
        return;
    }
    const size_t c_step = (chunk_bytes > 0) ? chunk_bytes : len;

    PackedTowerCoef col_buf[8u * kSourceBatch];

    auto run_row_block = [&](uint32_t r0, uint32_t rcnt) {
        const bool blk_row0 = row0_is_ones && (r0 == 0u);
        for (size_t c_off = 0; c_off < len; c_off += c_step) {
            const size_t c_len = min_sz(c_step, len - c_off);
            for (uint32_t jb = 0; jb < num_src; jb += kSourceBatch) {
                const uint32_t jcnt = min_u32(kSourceBatch, num_src - jb);
                for (uint32_t j = 0; j < jcnt; ++j) {
                    for (uint32_t r = 0; r < rcnt; ++r) {
                        const uint16_t w =
                            row_major_mat[static_cast<size_t>(r0 + r) * num_src + (jb + j)];
                        const TowerTwiddle tw = make_tower_twiddle(w, alpha);
                        col_buf[j * rcnt + r] = PackedTowerCoef{tw.k0, tw.k1, tw.k2, 0};
                    }
                }
                const bool first = (jb == 0u);
                uint8_t* const* d_ptr = dsts + r0;
                const uint8_t* const* s_ptr = srcs + jb;
                if (planar_altmap) {
                    if (blk_row0) {
                        switch (rcnt) {
                            case 8: gf65536_matmul_tile_128B<8, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 6: gf65536_matmul_tile_128B<6, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 4: gf65536_matmul_tile_128B<4, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 3: gf65536_matmul_tile_128B<3, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 2: gf65536_matmul_tile_128B<2, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 1: gf65536_matmul_tile_128B<1, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            default: break;
                        }
                    } else {
                        switch (rcnt) {
                            case 8: gf65536_matmul_tile_128B<8, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 6: gf65536_matmul_tile_128B<6, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 4: gf65536_matmul_tile_128B<4, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 3: gf65536_matmul_tile_128B<3, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 2: gf65536_matmul_tile_128B<2, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 1: gf65536_matmul_tile_128B<1, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            default: break;
                        }
                    }
                } else {
                    if (blk_row0) {
                        switch (rcnt) {
                            case 8: gf65536_matmul_tile_128B<8, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 6: gf65536_matmul_tile_128B<6, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 4: gf65536_matmul_tile_128B<4, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 3: gf65536_matmul_tile_128B<3, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 2: gf65536_matmul_tile_128B<2, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 1: gf65536_matmul_tile_128B<1, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            default: break;
                        }
                    } else {
                        switch (rcnt) {
                            case 8: gf65536_matmul_tile_128B<8, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 6: gf65536_matmul_tile_128B<6, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 4: gf65536_matmul_tile_128B<4, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 3: gf65536_matmul_tile_128B<3, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 2: gf65536_matmul_tile_128B<2, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 1: gf65536_matmul_tile_128B<1, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            default: break;
                        }
                    }
                }
            }
        }
    };

    uint32_t r = 0;
    while (r + 8u <= num_dst) { run_row_block(r, 8u); r += 8u; }
    while (r + 6u <= num_dst) { run_row_block(r, 6u); r += 6u; }
    while (r + 4u <= num_dst) { run_row_block(r, 4u); r += 4u; }
    while (r + 3u <= num_dst) { run_row_block(r, 3u); r += 3u; }
    while (r + 2u <= num_dst) { run_row_block(r, 2u); r += 2u; }
    while (r + 1u <= num_dst) { run_row_block(r, 1u); r += 1u; }
}

}  // namespace cheetah_core::r0_avx512_gfni

#endif  // defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))
