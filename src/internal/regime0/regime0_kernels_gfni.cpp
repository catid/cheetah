// Strictly pure-POD AVX2 + VEX GFNI leaf kernels for Regime 0 (Direct Matrix / RAID-5 / RAID-6).
// ZERO STL containers/templates -> ZERO COMDAT symbol poisoning across baseline TUs!

#if defined(__x86_64__) || defined(_M_X64)

#include "regime0_kernels_gfni.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"

namespace cheetah_core::r0_gfni {

namespace {

constexpr uint32_t kSourceBatch = 32u;

inline size_t min_sz(size_t a, size_t b) noexcept { return (a < b) ? a : b; }
inline uint32_t min_u32(uint32_t a, uint32_t b) noexcept { return (a < b) ? a : b; }

template <int Rows, bool Row0Ones>
CHEETAH_NOINLINE void gf256_matmul_tile_32B(uint8_t* const* __restrict dsts,
                                                     const uint8_t* const* __restrict srcs,
                                                     const uint8_t* __restrict col_mat,
                                                     uint32_t num_src,
                                                     size_t offset,
                                                     size_t len,
                                                     bool first_batch,
                                                     bool col0_is_ones) noexcept {
    static_assert(Rows >= 1 && Rows <= 12, "Keep <= 12 YMM accumulators for zero spills");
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
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t j = j_start; j < num_src; ++j, cm += Rows) {
            const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur));
            if constexpr (Row0Ones) {
                acc[0] = _mm256_xor_si256(acc[0], sv);
            }
            for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                const __m256i vc = _mm256_set1_epi8(static_cast<char>(cm[r]));
                acc[r] = _mm256_xor_si256(acc[r], _mm256_gf2p8mul_epi8(sv, vc));
            }
        }
        for (int r = 0; r < Rows; ++r) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[r] + cur), acc[r]);
        }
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
    static_assert(Rows * Vecs <= 10);
    constexpr size_t kStep = static_cast<size_t>(Vecs) * 32u;
    const bool preload_src0 = (col0_is_ones && first_batch);
    const uint32_t j_start = preload_src0 ? 1u : 0u;
    size_t pos = 0;
    for (; pos + kStep <= len; pos += kStep) {
        const size_t cur = offset + pos;
        __m256i acc[Rows][Vecs];
        if (preload_src0) {
            const uint8_t* s0 = srcs[0] + cur;
            for (int v = 0; v < Vecs; ++v) {
                const __m256i sv0 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(s0 + static_cast<size_t>(v) * 32u));
                for (int r = 0; r < Rows; ++r) {
                    acc[r][v] = sv0;
                }
            }
        } else if (first_batch) {
            for (int r = 0; r < Rows; ++r) {
                for (int v = 0; v < Vecs; ++v) {
                    acc[r][v] = _mm256_setzero_si256();
                }
            }
        } else {
            for (int r = 0; r < Rows; ++r) {
                for (int v = 0; v < Vecs; ++v) {
                    acc[r][v] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                        dsts[r] + cur + static_cast<size_t>(v) * 32u));
                }
            }
        }
        const uint8_t* cm = col_mat + static_cast<size_t>(j_start) * Rows;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t j = j_start; j < num_src; ++j, cm += Rows) {
            const uint8_t* sj = srcs[j] + cur;
            for (int v = 0; v < Vecs; ++v) {
                const __m256i sv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(sj + static_cast<size_t>(v) * 32u));
                if constexpr (Row0Ones) {
                    acc[0][v] = _mm256_xor_si256(acc[0][v], sv);
                }
                for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                    const __m256i vc = _mm256_set1_epi8(static_cast<char>(cm[r]));
                    acc[r][v] = _mm256_xor_si256(acc[r][v], _mm256_gf2p8mul_epi8(sv, vc));
                }
            }
        }
        for (int r = 0; r < Rows; ++r) {
            for (int v = 0; v < Vecs; ++v) {
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(dsts[r] + cur + static_cast<size_t>(v) * 32u),
                    acc[r][v]);
            }
        }
    }
    if (pos < len) {
        gf256_matmul_tile_32B<Rows, Row0Ones>(
            dsts, srcs, col_mat, num_src, offset + pos, len - pos, first_batch, col0_is_ones);
    }
}

struct PackedTowerCoef {
    uint8_t k0;
    uint8_t k1;
    uint8_t k2;
    uint8_t pad;
};

template <int Rows, bool PlanarAltmap, bool Row0Ones>
CHEETAH_NOINLINE void gf65536_matmul_tile_64B(uint8_t* const* __restrict dsts,
                                                       const uint8_t* const* __restrict srcs,
                                                       const PackedTowerCoef* __restrict col_mat,
                                                       uint32_t num_src,
                                                       size_t offset,
                                                       size_t len,
                                                       bool first_batch,
                                                       bool col0_is_ones) noexcept {
    static_assert(Rows >= 1 && Rows <= 5, "Keep <= 10 planar YMM accumulators for zero spills");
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
                    const __m256i p0 = _mm256_gf2p8mul_epi8(
                        s_lo, _mm256_set1_epi8(static_cast<char>(cm[r].k0)));
                    acc_lo[r] = _mm256_xor_si256(acc_lo[r], p0);
                    acc_hi[r] = _mm256_xor_si256(acc_hi[r], p0);

                    const __m256i p1 = _mm256_gf2p8mul_epi8(
                        s_hi, _mm256_set1_epi8(static_cast<char>(cm[r].k1)));
                    acc_lo[r] = _mm256_xor_si256(acc_lo[r], p1);

                    const __m256i p2 = _mm256_gf2p8mul_epi8(
                        s_xor, _mm256_set1_epi8(static_cast<char>(cm[r].k2)));
                    acc_hi[r] = _mm256_xor_si256(acc_hi[r], p2);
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

}  // namespace

CHEETAH_NOINLINE void copy_shard_avx2(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    if (dst == src || bytes == 0) return;
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 96));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), v1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 64), v2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 96), v3);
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
        __m256i v0, v1, v2, v3;
        uint32_t j_start = 0;
        if (first_batch) {
            const uint8_t* s0 = srcs[0] + cur;
            v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0));
            v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32));
            v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 64));
            v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 96));
            j_start = 1;
        } else {
            uint8_t* d = dst + cur;
            v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d));
            v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + 32));
            v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + 64));
            v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + 96));
        }
        for (uint32_t j = j_start; j < num_src; ++j) {
            const uint8_t* sj = srcs[j] + cur;
            v0 = _mm256_xor_si256(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj)));
            v1 = _mm256_xor_si256(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 32)));
            v2 = _mm256_xor_si256(v2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 64)));
            v3 = _mm256_xor_si256(v3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 96)));
        }
        uint8_t* d = dst + cur;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 32), v1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 64), v2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 96), v3);
    }

    for (; pos + 32 <= len; pos += 32) {
        const size_t cur = offset + pos;
        __m256i v = first_batch
                        ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + cur))
                        : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + cur));
        for (uint32_t j = first_batch ? 1u : 0u; j < num_src; ++j) {
            v = _mm256_xor_si256(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + cur), v);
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
        __m256i p0, p1, p2, p3;
        __m256i q0, q1, q2, q3;
        if (first_batch) {
            p0 = p1 = p2 = p3 = _mm256_setzero_si256();
            q0 = q1 = q2 = q3 = _mm256_setzero_si256();
        } else {
            p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_p + cur));
            p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_p + cur + 32));
            p2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_p + cur + 64));
            p3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_p + cur + 96));
            q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_q + cur));
            q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_q + cur + 32));
            q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_q + cur + 64));
            q3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_q + cur + 96));
        }

        for (uint32_t j = 0; j < num_src; ++j) {
            const uint8_t* sj = srcs[j] + cur;
            const __m256i vc = _mm256_set1_epi8(static_cast<char>(coefs_q[j]));
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj));
            p0 = _mm256_xor_si256(p0, d0);
            q0 = _mm256_xor_si256(q0, _mm256_gf2p8mul_epi8(d0, vc));

            const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 32));
            p1 = _mm256_xor_si256(p1, d1);
            q1 = _mm256_xor_si256(q1, _mm256_gf2p8mul_epi8(d1, vc));

            const __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 64));
            p2 = _mm256_xor_si256(p2, d2);
            q2 = _mm256_xor_si256(q2, _mm256_gf2p8mul_epi8(d2, vc));

            const __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 96));
            p3 = _mm256_xor_si256(p3, d3);
            q3 = _mm256_xor_si256(q3, _mm256_gf2p8mul_epi8(d3, vc));
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_p + cur), p0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_p + cur + 32), p1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_p + cur + 64), p2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_p + cur + 96), p3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + cur), q0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + cur + 32), q1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + cur + 64), q2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + cur + 96), q3);
    }

    for (; pos + 32 <= len; pos += 32) {
        const size_t cur = offset + pos;
        __m256i p = first_batch ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_p + cur));
        __m256i q = first_batch ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_q + cur));
        for (uint32_t j = 0; j < num_src; ++j) {
            const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur));
            const __m256i vc = _mm256_set1_epi8(static_cast<char>(coefs_q[j]));
            p = _mm256_xor_si256(p, d);
            q = _mm256_xor_si256(q, _mm256_gf2p8mul_epi8(d, vc));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_p + cur), p);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + cur), q);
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
    const __m256i v_ga_inv = _mm256_set1_epi8(static_cast<char>(gf256_mul(coef_a_sp, coef_inv_diff)));
    const __m256i v_inv = _mm256_set1_epi8(static_cast<char>(coef_inv_diff));
    size_t pos = 0;
    for (; pos + 64 <= len; pos += 64) {
        const size_t cur = offset + pos;
        const __m256i sp0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf_a + cur));
        const __m256i sq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf_b + cur));
        const __m256i sp1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf_a + cur + 32));
        const __m256i sq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf_b + cur + 32));

        const __m256i db0 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(sp0, v_ga_inv),
                                             _mm256_gf2p8mul_epi8(sq0, v_inv));
        const __m256i da0 = _mm256_xor_si256(sp0, db0);
        const __m256i db1 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(sp1, v_ga_inv),
                                             _mm256_gf2p8mul_epi8(sq1, v_inv));
        const __m256i da1 = _mm256_xor_si256(sp1, db1);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf_a + cur), da0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf_b + cur), db0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf_a + cur + 32), da1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf_b + cur + 32), db1);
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

    uint8_t col_buf[12u * kSourceBatch];

    auto run_row_block = [&](uint32_t r0, uint32_t rcnt) {
        const bool blk_row0 = row0_is_ones && (r0 == 0u);
        for (size_t c_off = 0; c_off < len; c_off += chunk_bytes) {
            const size_t c_len = min_sz(chunk_bytes, len - c_off);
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
                            case 12: gf256_matmul_tile_32B<12, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 10: gf256_matmul_tile_32B<10, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 8:  gf256_matmul_tile_32B<8, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 4:  gf256_matmul_tile_wide<4, 2, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 3:  gf256_matmul_tile_wide<3, 2, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 2:  gf256_matmul_tile_wide<2, 4, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 1:  gf256_matmul_tile_wide<1, 4, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            default: break;
                        }
                    } else {
                        switch (rcnt) {
                            case 12: gf256_matmul_tile_32B<12, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 10: gf256_matmul_tile_32B<10, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 8:  gf256_matmul_tile_32B<8, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 4:  gf256_matmul_tile_wide<4, 2, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 3:  gf256_matmul_tile_wide<3, 2, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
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
    while (r + 12u <= num_dst) { run_row_block(r, 12u); r += 12u; }
    while (r + 10u <= num_dst) { run_row_block(r, 10u); r += 10u; }
    while (r + 8u <= num_dst)  { run_row_block(r, 8u);  r += 8u;  }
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

    PackedTowerCoef col_buf[5u * kSourceBatch];

    auto run_row_block = [&](uint32_t r0, uint32_t rcnt) {
        const bool blk_row0 = row0_is_ones && (r0 == 0u);
        for (size_t c_off = 0; c_off < len; c_off += chunk_bytes) {
            const size_t c_len = min_sz(chunk_bytes, len - c_off);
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
                            case 5: gf65536_matmul_tile_64B<5, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 4: gf65536_matmul_tile_64B<4, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 2: gf65536_matmul_tile_64B<2, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 1: gf65536_matmul_tile_64B<1, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            default: break;
                        }
                    } else {
                        switch (rcnt) {
                            case 5: gf65536_matmul_tile_64B<5, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 4: gf65536_matmul_tile_64B<4, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 2: gf65536_matmul_tile_64B<2, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 1: gf65536_matmul_tile_64B<1, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            default: break;
                        }
                    }
                } else {
                    if (blk_row0) {
                        switch (rcnt) {
                            case 4: gf65536_matmul_tile_64B<4, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 2: gf65536_matmul_tile_64B<2, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 1: gf65536_matmul_tile_64B<1, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            default: break;
                        }
                    } else {
                        switch (rcnt) {
                            case 4: gf65536_matmul_tile_64B<4, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 2: gf65536_matmul_tile_64B<2, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            case 1: gf65536_matmul_tile_64B<1, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones); break;
                            default: break;
                        }
                    }
                }
            }
        }
    };

    uint32_t r = 0;
    if (planar_altmap) {
        while (r + 5u <= num_dst) { run_row_block(r, 5u); r += 5u; }
    }
    while (r + 4u <= num_dst) { run_row_block(r, 4u); r += 4u; }
    while (r + 2u <= num_dst) { run_row_block(r, 2u); r += 2u; }
    while (r + 1u <= num_dst) { run_row_block(r, 1u); r += 1u; }
}

}  // namespace cheetah_core::r0_gfni

#endif  // defined(__x86_64__) || defined(_M_X64)
