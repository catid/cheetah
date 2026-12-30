#include <cassert>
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

static CHEETAH_FORCE_INLINE void pack_panel_bytes_avx2(uint8_t* __restrict dst,
                                                       const uint8_t* __restrict src,
                                                       size_t len) noexcept {
    size_t pos = 0;
    for (; pos + 128u <= len; pos += 128u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 96));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + pos), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + pos + 32), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + pos + 64), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + pos + 96), v3);
    }
    for (; pos + 32u <= len; pos += 32u) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + pos),
                           _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos)));
    }
    if (pos < len) std::memcpy(dst + pos, src + pos, len - pos);
}

template <int Rows, bool Row0Ones, bool NtStore = false>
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
                const __m256i vc = gf256_mulmat_256(cm[r]);
                acc[r] = _mm256_xor_si256(acc[r], gf256_mul_m256(sv, vc));
            }
        }
        for (int r = 0; r < Rows; ++r) {
            if constexpr (NtStore) {
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dsts[r] + cur), acc[r]);
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[r] + cur), acc[r]);
            }
        }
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
    static_assert(Rows * Vecs <= 12);
    constexpr size_t kStep = static_cast<size_t>(Vecs) * 32u;
    const bool preload_src0 = (col0_is_ones && first_batch);
    const uint32_t j_start = preload_src0 ? 1u : 0u;
    size_t pos = 0;
    for (; pos + kStep <= len; pos += kStep) {
        const size_t cur = offset + pos;
        __m256i acc[Rows][Vecs];
        if (preload_src0) {
            const uint8_t* s0 = srcs[0] + cur;
            if constexpr (PrefetchSrc) {
                constexpr size_t kPfDist = 512u;
                if (len - pos >= kPfDist + kStep) {
                    for (size_t pv = 0u; pv < kStep; pv += 64u) {
                        _mm_prefetch(reinterpret_cast<const char*>(s0 + kPfDist + pv),
                                     _MM_HINT_T0);
                    }
                }
            }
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
            if constexpr (PrefetchSrc) {
                constexpr size_t kPfDist = 512u;
                if (len - pos >= kPfDist + kStep) {
                    for (size_t pv = 0u; pv < kStep; pv += 64u) {
                        _mm_prefetch(reinterpret_cast<const char*>(sj + kPfDist + pv),
                                     _MM_HINT_T0);
                    }
                }
            }
            __m256i sv[Vecs];
            for (int v = 0; v < Vecs; ++v) {
                sv[v] = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(sj + static_cast<size_t>(v) * 32u));
            }
            if constexpr (Row0Ones) {
                for (int v = 0; v < Vecs; ++v) {
                    acc[0][v] = _mm256_xor_si256(acc[0][v], sv[v]);
                }
            }
            for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                const __m256i vc = gf256_mulmat_256(cm[r]);
                for (int v = 0; v < Vecs; ++v) {
                    acc[r][v] = _mm256_xor_si256(acc[r][v], gf256_mul_m256(sv[v], vc));
                }
            }
        }
        for (int r = 0; r < Rows; ++r) {
            for (int v = 0; v < Vecs; ++v) {
                if constexpr (NtStore) {
                    _mm256_stream_si256(
                        reinterpret_cast<__m256i*>(dsts[r] + cur + static_cast<size_t>(v) * 32u),
                        acc[r][v]);
                } else {
                    _mm256_storeu_si256(
                        reinterpret_cast<__m256i*>(dsts[r] + cur + static_cast<size_t>(v) * 32u),
                        acc[r][v]);
                }
            }
        }
    }
    if (pos < len) {
        gf256_matmul_tile_32B<Rows, Row0Ones, NtStore>(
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
                                                       bool col0_is_ones,
                                                       bool nt_store = false) noexcept {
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
                    const __m256i p0 = gf256_mul_c256(s_lo, cm[r].k0);
                    acc_lo[r] = _mm256_xor_si256(acc_lo[r], p0);
                    acc_hi[r] = _mm256_xor_si256(acc_hi[r], p0);

                    const __m256i p1 = gf256_mul_c256(s_hi, cm[r].k1);
                    acc_lo[r] = _mm256_xor_si256(acc_lo[r], p1);

                    const __m256i p2 = gf256_mul_c256(s_xor, cm[r].k2);
                    acc_hi[r] = _mm256_xor_si256(acc_hi[r], p2);
                }
            }
        }

        for (int r = 0; r < Rows; ++r) {
            auto* dp = reinterpret_cast<__m256i*>(dsts[r] + cur);
            if constexpr (PlanarAltmap) {
                if (nt_store) {
                    _mm256_stream_si256(dp, acc_lo[r]);
                    _mm256_stream_si256(dp + 1, acc_hi[r]);
                } else {
                    _mm256_storeu_si256(dp, acc_lo[r]);
                    _mm256_storeu_si256(dp + 1, acc_hi[r]);
                }
            } else {
                __m256i out0, out1;
                tower_interleave_inlane_64B(PlanarVec32{acc_lo[r], acc_hi[r]}, out0, out1);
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
    if (!nt_store && num_src > 8u && len >= 1024u &&
        matmul_ptrs_l2_aliased(srcs[0], srcs[1], srcs[2], srcs[3])) [[unlikely]] {
        for (uint32_t jb = 0u; jb < num_src; ) {
            const uint32_t jcnt = min_u32(8u, num_src - jb);
            raid5_xor_stripe_core(dst, srcs + jb, jcnt, offset, len, first_batch && (jb == 0u),
                                  false);
            jb += jcnt;
        }
        return;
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
        if (use_nt64) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d), v0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 32), v1);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 64), v2);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 96), v3);
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 32), v1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 64), v2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 96), v3);
        }
    }

    for (; pos + 32 <= len; pos += 32) {
        const size_t cur = offset + pos;
        __m256i v = first_batch
                        ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + cur))
                        : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + cur));
        for (uint32_t j = first_batch ? 1u : 0u; j < num_src; ++j) {
            v = _mm256_xor_si256(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur)));
        }
        if (use_nt64) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + cur), v);
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + cur), v);
        }
    }
    if (use_nt64 && pos > 0u) _mm_sfence();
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
            const __m256i vc = gf256_mulmat_256(coefs_q[j]);
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj));
            p0 = _mm256_xor_si256(p0, d0);
            q0 = _mm256_xor_si256(q0, gf256_mul_m256(d0, vc));

            const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 32));
            p1 = _mm256_xor_si256(p1, d1);
            q1 = _mm256_xor_si256(q1, gf256_mul_m256(d1, vc));

            const __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 64));
            p2 = _mm256_xor_si256(p2, d2);
            q2 = _mm256_xor_si256(q2, gf256_mul_m256(d2, vc));

            const __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 96));
            p3 = _mm256_xor_si256(p3, d3);
            q3 = _mm256_xor_si256(q3, gf256_mul_m256(d3, vc));
        }

        if (use_nt64) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst_p + cur), p0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst_p + cur + 32), p1);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst_p + cur + 64), p2);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst_p + cur + 96), p3);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst_q + cur), q0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst_q + cur + 32), q1);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst_q + cur + 64), q2);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst_q + cur + 96), q3);
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_p + cur), p0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_p + cur + 32), p1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_p + cur + 64), p2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_p + cur + 96), p3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + cur), q0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + cur + 32), q1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + cur + 64), q2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + cur + 96), q3);
        }
    }

    for (; pos + 32 <= len; pos += 32) {
        const size_t cur = offset + pos;
        __m256i p = first_batch ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_p + cur));
        __m256i q = first_batch ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_q + cur));
        for (uint32_t j = 0; j < num_src; ++j) {
            const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur));
            const __m256i vc = gf256_mulmat_256(coefs_q[j]);
            p = _mm256_xor_si256(p, d);
            q = _mm256_xor_si256(q, gf256_mul_m256(d, vc));
        }
        if (use_nt64) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst_p + cur), p);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst_q + cur), q);
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_p + cur), p);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + cur), q);
        }
    }
    if (use_nt64 && pos > 0u) _mm_sfence();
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
    const __m256i v_ga_inv = gf256_mulmat_256(gf256_mul(coef_a_sp, coef_inv_diff));
    const __m256i v_inv = gf256_mulmat_256(coef_inv_diff);
    size_t pos = 0;
    for (; pos + 64 <= len; pos += 64) {
        const size_t cur = offset + pos;
        const __m256i sp0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf_a + cur));
        const __m256i sq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf_b + cur));
        const __m256i sp1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf_a + cur + 32));
        const __m256i sq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf_b + cur + 32));

        const __m256i db0 = _mm256_xor_si256(gf256_mul_m256(sp0, v_ga_inv),
                                             gf256_mul_m256(sq0, v_inv));
        const __m256i da0 = _mm256_xor_si256(sp0, db0);
        const __m256i db1 = _mm256_xor_si256(gf256_mul_m256(sp1, v_ga_inv),
                                             gf256_mul_m256(sq1, v_inv));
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

namespace {

template <bool PlanarAltmap>
CHEETAH_NOINLINE void solve_two_data_inplace_gf65536_impl(uint8_t* __restrict buf_a,
                                                          uint8_t* __restrict buf_b,
                                                          TowerTwiddle tw_a,
                                                          TowerTwiddle tw_b,
                                                          size_t offset,
                                                          size_t len) noexcept {
    const uint8_t a0 = tw_a.k0, a1 = tw_a.k1, a2 = tw_a.k2;
    const uint8_t b0 = tw_b.k0, b1 = tw_b.k1, b2 = tw_b.k2;
    const __m256i mask_ff = _mm256_set1_epi16(0x00FF);

    for (size_t pos = 0; pos + 64 <= len; pos += 64) {
        const size_t cur = offset + pos;
        auto* pa = reinterpret_cast<__m256i*>(buf_a + cur);
        auto* pb = reinterpret_cast<__m256i*>(buf_b + cur);

        __m256i sp_lo, sp_hi;
        if constexpr (PlanarAltmap) {
            sp_lo = _mm256_loadu_si256(pa);
            sp_hi = _mm256_loadu_si256(pa + 1);
        } else {
            const __m256i v0 = _mm256_loadu_si256(pa);
            const __m256i v1 = _mm256_loadu_si256(pa + 1);
            sp_lo = _mm256_packus_epi16(_mm256_and_si256(v0, mask_ff), _mm256_and_si256(v1, mask_ff));
            sp_hi = _mm256_packus_epi16(_mm256_srli_epi16(v0, 8), _mm256_srli_epi16(v1, 8));
        }

        const __m256i p0 = gf256_mul_c256(sp_lo, a0);
        const __m256i p1 = gf256_mul_c256(sp_hi, a1);
        const __m256i p2 = gf256_mul_c256(_mm256_xor_si256(sp_lo, sp_hi), a2);
        __m256i db_lo = _mm256_xor_si256(p0, p1);
        __m256i db_hi = _mm256_xor_si256(p0, p2);

        __m256i sq_lo, sq_hi;
        if constexpr (PlanarAltmap) {
            sq_lo = _mm256_loadu_si256(pb);
            sq_hi = _mm256_loadu_si256(pb + 1);
        } else {
            const __m256i v0 = _mm256_loadu_si256(pb);
            const __m256i v1 = _mm256_loadu_si256(pb + 1);
            sq_lo = _mm256_packus_epi16(_mm256_and_si256(v0, mask_ff), _mm256_and_si256(v1, mask_ff));
            sq_hi = _mm256_packus_epi16(_mm256_srli_epi16(v0, 8), _mm256_srli_epi16(v1, 8));
        }

        const __m256i q0 = gf256_mul_c256(sq_lo, b0);
        const __m256i q1 = gf256_mul_c256(sq_hi, b1);
        const __m256i q2 = gf256_mul_c256(_mm256_xor_si256(sq_lo, sq_hi), b2);
        db_lo = _mm256_xor_si256(db_lo, _mm256_xor_si256(q0, q1));
        db_hi = _mm256_xor_si256(db_hi, _mm256_xor_si256(q0, q2));

        const __m256i da_lo = _mm256_xor_si256(sp_lo, db_lo);
        const __m256i da_hi = _mm256_xor_si256(sp_hi, db_hi);

        if constexpr (PlanarAltmap) {
            _mm256_storeu_si256(pa, da_lo);
            _mm256_storeu_si256(pa + 1, da_hi);
            _mm256_storeu_si256(pb, db_lo);
            _mm256_storeu_si256(pb + 1, db_hi);
        } else {
            _mm256_storeu_si256(pa, _mm256_unpacklo_epi8(da_lo, da_hi));
            _mm256_storeu_si256(pa + 1, _mm256_unpackhi_epi8(da_lo, da_hi));
            _mm256_storeu_si256(pb, _mm256_unpacklo_epi8(db_lo, db_hi));
            _mm256_storeu_si256(pb + 1, _mm256_unpackhi_epi8(db_lo, db_hi));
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

// XFER-01: 4-KiB L1d conflict-free source micro-panel (`16 x 256 B`) for set-aliased GF8 AVX2+GFNI matmul.
// Caps aliased dst tiles at 8 rows (8 aliased dsts + 1 sp way = 9 <= 12-way Zen 5 L1d!).
CHEETAH_NOINLINE void gf256_matmul_aliased_packed_avx2(uint8_t* const* dsts,
                                                       uint32_t num_dst,
                                                       const uint8_t* const* srcs,
                                                       uint32_t num_src,
                                                       const uint8_t* row_major_mat,
                                                       size_t offset,
                                                       size_t len,
                                                       size_t /*chunk_bytes*/,
                                                       bool row0_is_ones,
                                                       bool col0_is_ones,
                                                       bool nt_store = false) noexcept {
    // 4-KiB L1D-packed source panel (`16 x 256 B`) covers `12 <= num_src <= 16` in one pass.
    constexpr uint32_t kPackJb = 16u;
    constexpr size_t kPackTw = 256u;
    constexpr uint32_t kHoistGroups8 = 2u;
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
                            case 8: gf256_matmul_tile_32B<8, true, true>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            case 4: gf256_matmul_tile_wide<4, 2, true, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            case 3: gf256_matmul_tile_wide<3, 2, true, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            case 2: gf256_matmul_tile_wide<2, 4, true, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            case 1: gf256_matmul_tile_wide<1, 4, true, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            default: break;
                        }
                    } else {
                        switch (rcnt) {
                            case 8: gf256_matmul_tile_32B<8, false, true>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            case 4: gf256_matmul_tile_wide<4, 2, false, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
                            case 3: gf256_matmul_tile_wide<3, 2, false, true, false>(dp, sp_ptrs, cb, jcnt, 0u, nt_len, first, eff_col0); break;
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
                    case 8: gf256_matmul_tile_32B<8, true>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    case 4: gf256_matmul_tile_wide<4, 2, true>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    case 3: gf256_matmul_tile_wide<3, 2, true>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    case 2: gf256_matmul_tile_wide<2, 4, true>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    case 1: gf256_matmul_tile_wide<1, 4, true>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    default: break;
                }
            } else {
                switch (rcnt) {
                    case 8: gf256_matmul_tile_32B<8, false>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    case 4: gf256_matmul_tile_wide<4, 2, false>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
                    case 3: gf256_matmul_tile_wide<3, 2, false>(dp, sp_ptrs, cb, jcnt, done_vec, rem_vec, first, eff_col0); break;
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
        (rem_dst == 4u || rem_dst == 3u || rem_dst == 2u || rem_dst == 1u);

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
                pack_panel_bytes_avx2(sp[j], srcs[jb + j] + cur_off, p_len);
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

// Low-row aliased GF8 AVX2 helper (num_dst <= 8): caps source batch at 8 (zero memcpy).
CHEETAH_NOINLINE void gf256_matmul_aliased_small_avx2(uint8_t* const* dsts,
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
                            case 8: gf256_matmul_tile_32B<8, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 4: gf256_matmul_tile_wide<4, 2, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 3: gf256_matmul_tile_wide<3, 2, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 2: gf256_matmul_tile_wide<2, 4, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 1: gf256_matmul_tile_wide<1, 4, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            default: break;
                        }
                    } else {
                        switch (rcnt) {
                            case 8: gf256_matmul_tile_32B<8, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 4: gf256_matmul_tile_wide<4, 2, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
                            case 3: gf256_matmul_tile_wide<3, 2, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, vec_len, first, col0_is_ones); break;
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
    while (num_dst - r >= 4u) { run_row_block(r, 4u); r += 4u; }
    while (num_dst - r >= 3u) { run_row_block(r, 3u); r += 3u; }
    while (num_dst - r >= 2u) { run_row_block(r, 2u); r += 2u; }
    while (num_dst - r >= 1u) { run_row_block(r, 1u); r += 1u; }
}

// XFER-01: 2-KiB L1d conflict-free source micro-panel (`8 x 256 B`) for set-aliased GF16 AVX2+GFNI matmul.
CHEETAH_NOINLINE void gf65536_matmul_aliased_packed_avx2(uint8_t* const* dsts,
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
    constexpr uint32_t kPackJb = 8u;
    constexpr size_t kPackTw = 256u;
    constexpr uint32_t kHoistGroups = 2u;  // up to 10 planar / 8 interleaved dst rows hoisted
    alignas(64) uint8_t sp[kPackJb][kPackTw];
    const uint8_t* sp_ptrs[kPackJb];
    for (uint32_t j = 0u; j < kPackJb; ++j) sp_ptrs[j] = sp[j];

    PackedTowerCoef hoist[kHoistGroups][5u * kPackJb];
    PackedTowerCoef col_buf[5u * kPackJb];
    uint8_t* dp[5];
    (void)chunk_bytes;
    const uint32_t main_rcnt = planar_altmap ? 5u : 4u;

    auto run_tile = [&](uint32_t r0, uint32_t rcnt, const PackedTowerCoef* cm,
                        uint32_t jcnt, size_t cur_off, size_t p_len, bool first) {
        const bool blk_row0 = row0_is_ones && (r0 == 0u);
        const bool eff_col0 = first && col0_is_ones;
        for (uint32_t r = 0u; r < rcnt; ++r) dp[r] = dsts[r0 + r] + cur_off;
        if (planar_altmap) {
            if (blk_row0) {
                switch (rcnt) {
                    case 5: gf65536_matmul_tile_64B<5, true, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 4: gf65536_matmul_tile_64B<4, true, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 2: gf65536_matmul_tile_64B<2, true, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 1: gf65536_matmul_tile_64B<1, true, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    default: break;
                }
            } else {
                switch (rcnt) {
                    case 5: gf65536_matmul_tile_64B<5, true, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 4: gf65536_matmul_tile_64B<4, true, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 2: gf65536_matmul_tile_64B<2, true, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 1: gf65536_matmul_tile_64B<1, true, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    default: break;
                }
            }
        } else {
            if (blk_row0) {
                switch (rcnt) {
                    case 4: gf65536_matmul_tile_64B<4, false, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 2: gf65536_matmul_tile_64B<2, false, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 1: gf65536_matmul_tile_64B<1, false, true>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    default: break;
                }
            } else {
                switch (rcnt) {
                    case 4: gf65536_matmul_tile_64B<4, false, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 2: gf65536_matmul_tile_64B<2, false, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    case 1: gf65536_matmul_tile_64B<1, false, false>(dp, sp_ptrs, cm, jcnt, 0u, p_len, first, eff_col0); break;
                    default: break;
                }
            }
        }
    };

    auto pack_tw = [&](PackedTowerCoef* dst_cm, uint32_t r0, uint32_t rcnt, uint32_t jb,
                       uint32_t jcnt) {
        for (uint32_t j = 0u; j < jcnt; ++j) {
            for (uint32_t r = 0u; r < rcnt; ++r) {
                const uint16_t w = row_major_mat[static_cast<size_t>(r0 + r) * num_src + (jb + j)];
                const TowerTwiddle tw = make_tower_twiddle(w, alpha);
                dst_cm[j * rcnt + r] = PackedTowerCoef{tw.k0, tw.k1, tw.k2, 0};
            }
        }
    };

    for (uint32_t jb = 0u; jb < num_src; ) {
        const uint32_t jcnt = min_u32(kPackJb, num_src - jb);
        const bool first = (jb == 0u);
        for (uint32_t g = 0u; g < kHoistGroups && (g + 1u) * main_rcnt <= num_dst; ++g) {
            pack_tw(hoist[g], g * main_rcnt, main_rcnt, jb, jcnt);
        }
        for (size_t sub = 0u; sub < len; ) {
            const size_t p_len = min_sz(kPackTw, len - sub);
            const size_t cur_off = offset + sub;
            for (uint32_t j = 0u; j < jcnt; ++j) {
                pack_panel_bytes_avx2(sp[j], srcs[jb + j] + cur_off, p_len);
            }
            uint32_t r0 = 0u;
            uint32_t g = 0u;
            while (num_dst - r0 >= main_rcnt) {
                if (g < kHoistGroups) {
                    run_tile(r0, main_rcnt, hoist[g], jcnt, cur_off, p_len, first);
                } else {
                    pack_tw(col_buf, r0, main_rcnt, jb, jcnt);
                    run_tile(r0, main_rcnt, col_buf, jcnt, cur_off, p_len, first);
                }
                r0 += main_rcnt;
                ++g;
            }
            while (num_dst - r0 >= 4u) { pack_tw(col_buf, r0, 4u, jb, jcnt); run_tile(r0, 4u, col_buf, jcnt, cur_off, p_len, first); r0 += 4u; }
            while (num_dst - r0 >= 2u) { pack_tw(col_buf, r0, 2u, jb, jcnt); run_tile(r0, 2u, col_buf, jcnt, cur_off, p_len, first); r0 += 2u; }
            while (num_dst - r0 >= 1u) { pack_tw(col_buf, r0, 1u, jb, jcnt); run_tile(r0, 1u, col_buf, jcnt, cur_off, p_len, first); r0 += 1u; }
            sub += p_len;
        }
        jb += jcnt;
    }
}

}  // namespace

CHEETAH_NOINLINE static void transpose_col_block_avx2_outofline(
    uint8_t* __restrict col_buf,
    const uint8_t* __restrict row_major_mat,
    uint32_t num_src,
    uint32_t r0,
    uint32_t rcnt,
    uint32_t jb,
    uint32_t jcnt) noexcept {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
    for (uint32_t j = 0u; j < jcnt; ++j) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (uint32_t r = 0u; r < rcnt; ++r) {
            col_buf[j * rcnt + r] =
                row_major_mat[static_cast<size_t>(r0 + r) * num_src + (jb + j)];
        }
    }
}

static CHEETAH_FORCE_INLINE void dispatch_nt_avx2_helper(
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
            case 12: gf256_matmul_tile_32B<12, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 10: gf256_matmul_tile_32B<10, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 8:  gf256_matmul_tile_32B<8, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 7:  gf256_matmul_tile_32B<7, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 6:  gf256_matmul_tile_wide<6, 2, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 5:  gf256_matmul_tile_wide<5, 2, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 4:  gf256_matmul_tile_wide<4, 2, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 3:  gf256_matmul_tile_wide<3, 2, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 2:  gf256_matmul_tile_wide<2, 4, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 1:  gf256_matmul_tile_wide<1, 4, true, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            default: break;
        }
    } else {
        switch (rcnt) {
            case 12: gf256_matmul_tile_32B<12, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 10: gf256_matmul_tile_32B<10, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 8:  gf256_matmul_tile_32B<8, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 7:  gf256_matmul_tile_32B<7, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 6:  gf256_matmul_tile_wide<6, 2, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 5:  gf256_matmul_tile_wide<5, 2, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 4:  gf256_matmul_tile_wide<4, 2, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
            case 3:  gf256_matmul_tile_wide<3, 2, false, true>(d_ptr, s_ptr, col_buf, jcnt, off, nt_len, fb, col0_is_ones); break;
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
    const bool aliased = (num_src >= 12u) && (len >= 1024u) &&
                         matmul_ptrs_l2_aliased(srcs[0], srcs[1], srcs[2], srcs[3]);
    if (aliased && !(nt_store && num_dst <= 8u && num_src <= kSourceBatch)) [[unlikely]] {
        if (num_dst >= 9u) {
            gf256_matmul_aliased_packed_avx2(dsts, num_dst, srcs, num_src, row_major_mat, offset,
                                             len, chunk_bytes, row0_is_ones, col0_is_ones, nt_store);
        } else {
            gf256_matmul_aliased_small_avx2(dsts, num_dst, srcs, num_src, row_major_mat, offset,
                                            len, chunk_bytes, row0_is_ones, col0_is_ones);
        }
        return;
    }
    const bool single_pass_tile =
        (num_src <= kSourceBatch) &&
        (num_dst <= 8u || num_dst == 10u || num_dst == 12u);
    const size_t c_step = (single_pass_tile || chunk_bytes == 0u) ? len : chunk_bytes;
    const bool allow_nt = nt_store;
    bool did_nt = false;

    uint8_t col_buf[12u * kSourceBatch];

    auto run_row_block = [&](uint32_t r0, uint32_t rcnt) {
        const bool blk_row0 = row0_is_ones && (r0 == 0u);
        const bool single_jb = (num_src <= kSourceBatch);
        if (single_jb) {
            transpose_col_block_avx2_outofline(col_buf, row_major_mat, num_src, r0, rcnt, 0u, num_src);
        }
        for (size_t c_off = 0; c_off < len; c_off += c_step) {
            const size_t c_len = min_sz(c_step, len - c_off);
            const size_t vec_len = c_len & ~size_t(31u);
            for (uint32_t jb = 0; jb < num_src; jb += kSourceBatch) {
                const uint32_t jcnt = min_u32(kSourceBatch, num_src - jb);
                if (!single_jb) {
                    transpose_col_block_avx2_outofline(col_buf, row_major_mat, num_src, r0, rcnt, jb, jcnt);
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
                                dispatch_nt_avx2_helper(blk_row0, rcnt, d_ptr, s_ptr, col_buf, jcnt, offset + c_off, nt_len, true, col0_is_ones);
                            } else {
                                dispatch_nt_avx2_helper(blk_row0, rcnt, d_ptr, s_ptr, col_buf, jcnt, offset + c_off, nt_len, false, col0_is_ones);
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
                            case 12: gf256_matmul_tile_32B<12, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 10: gf256_matmul_tile_32B<10, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 8:  gf256_matmul_tile_32B<8, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 7:  gf256_matmul_tile_32B<7, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 6:  gf256_matmul_tile_wide<6, 2, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 5:  gf256_matmul_tile_wide<5, 2, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 4:  gf256_matmul_tile_wide<4, 2, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 3:  gf256_matmul_tile_wide<3, 2, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 2:  gf256_matmul_tile_wide<2, 4, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 1:  gf256_matmul_tile_wide<1, 4, true>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            default: break;
                        }
                    } else {
                        switch (rcnt) {
                            case 12: gf256_matmul_tile_32B<12, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 10: gf256_matmul_tile_32B<10, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 8:  gf256_matmul_tile_32B<8, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 7:  gf256_matmul_tile_32B<7, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 6:  gf256_matmul_tile_wide<6, 2, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 5:  gf256_matmul_tile_wide<5, 2, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 4:  gf256_matmul_tile_wide<4, 2, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
                            case 3:  gf256_matmul_tile_wide<3, 2, false>(d_ptr, s_ptr, col_buf, jcnt, rem_off, rem_vec, first, col0_is_ones); break;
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

    // L1D-strip-fused 4 + rem (num_dst in 5..7, single_jb): process both full-cache-line
    // row blocks (<4, 2> 64B + <rem, 2/4> 64B/128B) inside each 2 KiB L1D strip so Pass 2
    // hits 100% in L1D (`<= 32 * 2 KiB`) with zero L3/DRAM re-reads!
    if (num_dst == 7u && (num_src <= kSourceBatch) && (len >= size_t{2048u}) &&
        !(num_src >= 9u && matmul_ptrs_l2_aliased(srcs[0], srcs[1], srcs[2], srcs[3]))) {
        const uint32_t rem_r = num_dst - 4u;
        uint8_t col_buf_b[4u * kSourceBatch];
        transpose_col_block_avx2_outofline(col_buf, row_major_mat, num_src, 0u, 4u, 0u, num_src);
        transpose_col_block_avx2_outofline(col_buf_b, row_major_mat, num_src, 4u, rem_r, 0u, num_src);
        bool aligned64_all = allow_nt;
        if (aligned64_all) {
            for (uint32_t rr = 0u; rr < num_dst; ++rr) {
                if (((reinterpret_cast<uintptr_t>(dsts[rr]) + offset) & size_t{63u}) != 0u) {
                    aligned64_all = false;
                    break;
                }
            }
        }
        constexpr size_t kL1Strip = size_t{2048u};
        size_t c_off = 0u;
        for (; c_off + 64u <= len; ) {
            const size_t rem = len - c_off;
            const size_t step = (rem >= kL1Strip) ? kL1Strip : (rem & ~size_t{63u});
            if (step == 0u) break;
            if (aligned64_all) {
                if (row0_is_ones) {
                    gf256_matmul_tile_wide<4, 2, true, true, false>(dsts, srcs, col_buf, num_src, offset + c_off, step, true, col0_is_ones);
                } else {
                    gf256_matmul_tile_wide<4, 2, false, true, false>(dsts, srcs, col_buf, num_src, offset + c_off, step, true, col0_is_ones);
                }
                if (rem_r == 3u) {
                    gf256_matmul_tile_wide<3, 2, false, true, false>(dsts + 4u, srcs, col_buf_b, num_src, offset + c_off, step, true, col0_is_ones);
                } else if (rem_r == 2u) {
                    gf256_matmul_tile_wide<2, 4, false, true, false>(dsts + 4u, srcs, col_buf_b, num_src, offset + c_off, step, true, col0_is_ones);
                } else {
                    gf256_matmul_tile_wide<1, 4, false, true, false>(dsts + 4u, srcs, col_buf_b, num_src, offset + c_off, step, true, col0_is_ones);
                }
                did_nt = true;
            } else {
                if (row0_is_ones) {
                    gf256_matmul_tile_wide<4, 2, true, false, false>(dsts, srcs, col_buf, num_src, offset + c_off, step, true, col0_is_ones);
                } else {
                    gf256_matmul_tile_wide<4, 2, false, false, false>(dsts, srcs, col_buf, num_src, offset + c_off, step, true, col0_is_ones);
                }
                if (rem_r == 3u) {
                    gf256_matmul_tile_wide<3, 2, false, false, false>(dsts + 4u, srcs, col_buf_b, num_src, offset + c_off, step, true, col0_is_ones);
                } else if (rem_r == 2u) {
                    gf256_matmul_tile_wide<2, 4, false, false, false>(dsts + 4u, srcs, col_buf_b, num_src, offset + c_off, step, true, col0_is_ones);
                } else {
                    gf256_matmul_tile_wide<1, 4, false, false, false>(dsts + 4u, srcs, col_buf_b, num_src, offset + c_off, step, true, col0_is_ones);
                }
            }
            c_off += step;
        }
        if (c_off < len) {
            for (size_t pos = c_off; pos < len; ++pos) {
                const size_t cur = offset + pos;
                for (uint32_t rr = 0u; rr < 4u; ++rr) {
                    uint8_t acc = 0u;
                    for (uint32_t j = 0u; j < num_src; ++j) acc ^= gf256_mul(col_buf[j * 4u + rr], srcs[j][cur]);
                    dsts[rr][cur] = acc;
                }
                for (uint32_t rr = 0u; rr < rem_r; ++rr) {
                    uint8_t acc = 0u;
                    for (uint32_t j = 0u; j < num_src; ++j) acc ^= gf256_mul(col_buf_b[j * rem_r + rr], srcs[j][cur]);
                    dsts[4u + rr][cur] = acc;
                }
            }
        }
        if (did_nt) _mm_sfence();
        return;
    }

    uint32_t r = 0;
    while (r + 12u <= num_dst) { run_row_block(r, 12u); r += 12u; }
    while (r + 10u <= num_dst) { run_row_block(r, 10u); r += 10u; }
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
    if (num_dst == 0u || len == 0u) return;
    if (num_src == 0u) {
        for (uint32_t r = 0u; r < num_dst; ++r) std::memset(dsts[r] + offset, 0, len);
        return;
    }
    const size_t vec_len = len & ~size_t{31u};
    if (vec_len > 0u) {
        if (row0_is_ones) {
            switch (num_dst) {
                case 1u:
                    raid5_xor_stripe(dsts[0], srcs, num_src, offset, vec_len, true);
                    break;
                case 2u:
                    gf256_matmul_tile_wide<2, 4, true>(
                        dsts, srcs, col_mat, num_src, offset, vec_len, true, col0_is_ones);
                    break;
                case 4u:
                    gf256_matmul_tile_wide<4, 2, true>(
                        dsts, srcs, col_mat, num_src, offset, vec_len, true, col0_is_ones);
                    break;
                case 3u:
                    gf256_matmul_tile_wide<3, 2, true>(
                        dsts, srcs, col_mat, num_src, offset, vec_len, true, col0_is_ones);
                    break;
                case 5u:
                    gf256_matmul_tile_32B<5, true>(
                        dsts, srcs, col_mat, num_src, offset, vec_len, true, col0_is_ones);
                    break;
                case 6u:
                    gf256_matmul_tile_32B<6, true>(
                        dsts, srcs, col_mat, num_src, offset, vec_len, true, col0_is_ones);
                    break;
                case 7u:
                    gf256_matmul_tile_32B<7, true>(
                        dsts, srcs, col_mat, num_src, offset, vec_len, true, col0_is_ones);
                    break;
                case 8u:
                    gf256_matmul_tile_32B<8, true>(
                        dsts, srcs, col_mat, num_src, offset, vec_len, true, col0_is_ones);
                    break;
                default:
                    break;
            }
        } else {
            switch (num_dst) {
                case 1u:
                    gf256_matmul_tile_wide<1, 4, false>(
                        dsts, srcs, col_mat, num_src, offset, vec_len, true, col0_is_ones);
                    break;
                case 2u:
                    gf256_matmul_tile_wide<2, 4, false>(
                        dsts, srcs, col_mat, num_src, offset, vec_len, true, col0_is_ones);
                    break;
                case 4u:
                    gf256_matmul_tile_wide<4, 2, false>(
                        dsts, srcs, col_mat, num_src, offset, vec_len, true, col0_is_ones);
                    break;
                case 3u:
                    gf256_matmul_tile_wide<3, 2, false>(
                        dsts, srcs, col_mat, num_src, offset, vec_len, true, col0_is_ones);
                    break;
                case 5u:
                    gf256_matmul_tile_32B<5, false>(
                        dsts, srcs, col_mat, num_src, offset, vec_len, true, col0_is_ones);
                    break;
                case 6u:
                    gf256_matmul_tile_32B<6, false>(
                        dsts, srcs, col_mat, num_src, offset, vec_len, true, col0_is_ones);
                    break;
                case 7u:
                    gf256_matmul_tile_32B<7, false>(
                        dsts, srcs, col_mat, num_src, offset, vec_len, true, col0_is_ones);
                    break;
                case 8u:
                    gf256_matmul_tile_32B<8, false>(
                        dsts, srcs, col_mat, num_src, offset, vec_len, true, col0_is_ones);
                    break;
                default:
                    break;
            }
        }
    }
    if (vec_len < len) {
        for (size_t pos = vec_len; pos < len; ++pos) {
            const size_t cur = offset + pos;
            for (uint32_t r = 0u; r < num_dst; ++r) {
                uint8_t acc = 0u;
                for (uint32_t j = 0u; j < num_src; ++j) {
                    acc ^= gf256_mul(col_mat[static_cast<size_t>(j) * num_dst + r], srcs[j][cur]);
                }
                dsts[r][cur] = acc;
            }
        }
    }
}

static CHEETAH_NOINLINE void gf65536_matmul_tail_lt64_avx2_scalar(
    uint8_t* const* __restrict dsts,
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
    if (bulk_len == 0u) {
        if (tail_len >= 2u) {
            gf65536_matmul_tail_lt64_avx2_scalar(dsts, num_dst, srcs, num_src, row_major_mat,
                                                 alpha, offset, tail_len, planar_altmap);
        }
        return;
    }
    const bool aliased = (num_src >= 12u) && (bulk_len >= 1024u) &&
                         matmul_ptrs_l2_aliased(srcs[0], srcs[1], srcs[2], srcs[3]);
    if (aliased && !nt_store && num_dst >= 6u) [[unlikely]] {
        gf65536_matmul_aliased_packed_avx2(dsts, num_dst, srcs, num_src, row_major_mat, alpha,
                                           offset, bulk_len, planar_altmap, chunk_bytes, row0_is_ones,
                                           col0_is_ones);
        if (tail_len >= 2u) [[unlikely]] {
            gf65536_matmul_tail_lt64_avx2_scalar(dsts, num_dst, srcs, num_src, row_major_mat,
                                                 alpha, offset + bulk_len, tail_len, planar_altmap);
        }
        return;
    }
    size_t c_step = bulk_len;
    if (chunk_bytes > 0u) {
        c_step = (chunk_bytes >= size_t{128u}) ? (chunk_bytes & ~size_t{63u}) : size_t{64u};
    } else if ((num_dst > 5u || num_src > kSourceBatch) &&
               static_cast<size_t>(num_src) * bulk_len >= (size_t{512u} << 10)) {
        c_step = size_t{16384u};
    }
    if (c_step == 0u) c_step = bulk_len;
    bool did_nt = false;

    PackedTowerCoef col_buf[5u * kSourceBatch];

    auto run_row_block_strip = [&](uint32_t r0, uint32_t rcnt, size_t c_off, size_t c_len) {
        const bool blk_row0 = row0_is_ones && (r0 == 0u);
        {
            for (uint32_t jb = 0; jb < num_src; jb += kSourceBatch) {
                const uint32_t jcnt = min_u32(kSourceBatch, num_src - jb);
                for (uint32_t j = 0; j < jcnt; ++j) {
                    for (uint32_t r = 0; r < rcnt; ++r) {
                        const uint16_t w =
                            row_major_mat[static_cast<size_t>(r0 + r) * num_src + (jb + j)];
                        const uint8_t w0 = static_cast<uint8_t>(w & 0xFFu);
                        const uint8_t w1 = static_cast<uint8_t>(w >> 8u);
                        col_buf[j * rcnt + r] =
                            PackedTowerCoef{w0, gf256_mul(alpha, w1), static_cast<uint8_t>(w0 ^ w1), 0};
                    }
                }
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
                if (planar_altmap) {
                    if (blk_row0) {
                        switch (rcnt) {
                            case 5: gf65536_matmul_tile_64B<5, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones, use_nt64); break;
                            case 4: gf65536_matmul_tile_64B<4, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones, use_nt64); break;
                            case 2: gf65536_matmul_tile_64B<2, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones, use_nt64); break;
                            case 1: gf65536_matmul_tile_64B<1, true, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones, use_nt64); break;
                            default: break;
                        }
                    } else {
                        switch (rcnt) {
                            case 5: gf65536_matmul_tile_64B<5, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones, use_nt64); break;
                            case 4: gf65536_matmul_tile_64B<4, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones, use_nt64); break;
                            case 2: gf65536_matmul_tile_64B<2, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones, use_nt64); break;
                            case 1: gf65536_matmul_tile_64B<1, true, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones, use_nt64); break;
                            default: break;
                        }
                    }
                } else {
                    if (blk_row0) {
                        switch (rcnt) {
                            case 4: gf65536_matmul_tile_64B<4, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones, use_nt64); break;
                            case 2: gf65536_matmul_tile_64B<2, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones, use_nt64); break;
                            case 1: gf65536_matmul_tile_64B<1, false, true>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones, use_nt64); break;
                            default: break;
                        }
                    } else {
                        switch (rcnt) {
                            case 4: gf65536_matmul_tile_64B<4, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones, use_nt64); break;
                            case 2: gf65536_matmul_tile_64B<2, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones, use_nt64); break;
                            case 1: gf65536_matmul_tile_64B<1, false, false>(d_ptr, s_ptr, col_buf, jcnt, offset + c_off, c_len, first, col0_is_ones, use_nt64); break;
                            default: break;
                        }
                    }
                }
            }
        }
    };

    for (size_t c_off = 0; c_off < bulk_len; c_off += c_step) {
        const size_t c_len = min_sz(c_step, bulk_len - c_off);
        uint32_t r = 0;
        if (planar_altmap) {
            while (r + 5u <= num_dst) { run_row_block_strip(r, 5u, c_off, c_len); r += 5u; }
        }
        while (r + 4u <= num_dst) { run_row_block_strip(r, 4u, c_off, c_len); r += 4u; }
        while (r + 2u <= num_dst) { run_row_block_strip(r, 2u, c_off, c_len); r += 2u; }
        while (r + 1u <= num_dst) { run_row_block_strip(r, 1u, c_off, c_len); r += 1u; }
    }
    if (tail_len >= 2u) [[unlikely]] {
        gf65536_matmul_tail_lt64_avx2_scalar(dsts, num_dst, srcs, num_src, row_major_mat,
                                             alpha, offset + bulk_len, tail_len, planar_altmap);
    }
    if (did_nt) _mm_sfence();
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
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();
    size_t i = 0u;
    for (; i + 128u <= len; i += 128u) {
        acc0 = _mm256_or_si256(acc0, _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i))));
        acc1 = _mm256_or_si256(acc1, _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32u))));
        acc2 = _mm256_or_si256(acc2, _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 64u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 64u))));
        acc3 = _mm256_or_si256(acc3, _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 96u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 96u))));
    }
    for (; i + 32u <= len; i += 32u) {
        acc0 = _mm256_or_si256(acc0, _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i))));
    }
    const __m256i acc256 = _mm256_or_si256(_mm256_or_si256(acc0, acc1),
                                           _mm256_or_si256(acc2, acc3));
    uint8_t acc = _mm256_testz_si256(acc256, acc256) ? uint8_t{0u} : uint8_t{1u};
    for (; i < len; ++i) {
        acc = static_cast<uint8_t>(acc | static_cast<uint8_t>(a[i] ^ b[i]));
    }
    return acc;
}

namespace {

template <int Rows, bool Row0Ones>
CHEETAH_NOINLINE void gf256_mac_rmw_4out_256_t(uint8_t* const dsts[4],
                                               const uint8_t* const* __restrict srcs,
                                               uint32_t num_src,
                                               const uint8_t* __restrict row_major_mat,
                                               uint32_t mat_stride,
                                               size_t len) noexcept {
    alignas(32) __m256i mat[Rows][8];
    for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
        const uint8_t* row_p = row_major_mat + static_cast<size_t>(r) * mat_stride;
        for (uint32_t u = 0u; u < num_src; ++u) {
            mat[r][u] = gf256_mulmat_256(row_p[u]);
        }
    }
    size_t pos = 0u;
    for (; pos + 64u <= len; pos += 64u) {
        __m256i a0[Rows], a1[Rows];
        for (int r = 0; r < Rows; ++r) {
            a0[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[r] + pos));
            a1[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[r] + pos + 32u));
        }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t u = 0u; u < num_src; ++u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[u] + pos));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[u] + pos + 32u));
            if constexpr (Row0Ones) {
                a0[0] = _mm256_xor_si256(a0[0], s0);
                a1[0] = _mm256_xor_si256(a1[0], s1);
            }
            for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                const __m256i mr = mat[r][u];
                a0[r] = _mm256_xor_si256(a0[r], gf256_mul_m256(s0, mr));
                a1[r] = _mm256_xor_si256(a1[r], gf256_mul_m256(s1, mr));
            }
        }
        for (int r = 0; r < Rows; ++r) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[r] + pos), a0[r]);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[r] + pos + 32u), a1[r]);
        }
    }
    for (; pos + 32u <= len; pos += 32u) {
        __m256i a0[Rows];
        for (int r = 0; r < Rows; ++r) {
            a0[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[r] + pos));
        }
        for (uint32_t u = 0u; u < num_src; ++u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[u] + pos));
            if constexpr (Row0Ones) a0[0] = _mm256_xor_si256(a0[0], s0);
            for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                a0[r] = _mm256_xor_si256(a0[r], gf256_mul_m256(s0, mat[r][u]));
            }
        }
        for (int r = 0; r < Rows; ++r) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[r] + pos), a0[r]);
        }
    }
    for (; pos < len; ++pos) {
        uint8_t acc[Rows];
        for (int r = 0; r < Rows; ++r) acc[r] = dsts[r][pos];
        for (uint32_t u = 0u; u < num_src; ++u) {
            const uint8_t sv = srcs[u][pos];
            if constexpr (Row0Ones) acc[0] ^= sv;
            for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                const uint8_t c = row_major_mat[static_cast<size_t>(r) * mat_stride + u];
                acc[r] ^= gf256_mul(sv, c);
            }
        }
        for (int r = 0; r < Rows; ++r) dsts[r][pos] = acc[r];
    }
    (void)mat;
}

template <int Rows, bool Row0Ones, bool HasXorSrc>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
CHEETAH_NOINLINE void gf256_mac_rmw_1src_8out_256_t(uint8_t* const dsts[8],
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

    const __m256i m0 = (!Row0Ones) ? gf256_mulmat_256(coeffs[0]) : _mm256_setzero_si256();
    const __m256i m1 = (Rows >= 2) ? gf256_mulmat_256(coeffs[1]) : _mm256_setzero_si256();
    const __m256i m2 = (Rows >= 3) ? gf256_mulmat_256(coeffs[2]) : _mm256_setzero_si256();
    const __m256i m3 = (Rows >= 4) ? gf256_mulmat_256(coeffs[3]) : _mm256_setzero_si256();
    const __m256i m4 = (Rows >= 5) ? gf256_mulmat_256(coeffs[4]) : _mm256_setzero_si256();
    const __m256i m5 = (Rows >= 6) ? gf256_mulmat_256(coeffs[5]) : _mm256_setzero_si256();
    const __m256i m6 = (Rows >= 7) ? gf256_mulmat_256(coeffs[6]) : _mm256_setzero_si256();
    const __m256i m7 = (Rows >= 8) ? gf256_mulmat_256(coeffs[7]) : _mm256_setzero_si256();

    size_t pos = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable) vectorize(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (; pos + 64u <= len; pos += 64u) {
        __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_p0 + pos));
        __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_p0 + pos + 32u));
        if constexpr (HasXorSrc) {
            x0 = _mm256_xor_si256(x0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_p1 + pos)));
            x1 = _mm256_xor_si256(x1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_p1 + pos + 32u)));
        }
        if constexpr (Row0Ones) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + pos),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + pos)), x0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + pos + 32u),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + pos + 32u)), x1));
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + pos),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + pos)), gf256_mul_m256(x0, m0)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + pos + 32u),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + pos + 32u)), gf256_mul_m256(x1, m0)));
        }
        if constexpr (Rows >= 2) {
            auto rmw_row = [&](uint8_t* __restrict dr, __m256i mr) noexcept {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + pos),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + pos)), gf256_mul_m256(x0, mr)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + pos + 32u),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + pos + 32u)), gf256_mul_m256(x1, mr)));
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
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (; pos + 32u <= len; pos += 32u) {
        __m256i sx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_p0 + pos));
        if constexpr (HasXorSrc) {
            sx = _mm256_xor_si256(sx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_p1 + pos)));
        }
        if constexpr (Row0Ones) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + pos),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + pos)), sx));
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + pos),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + pos)), gf256_mul_m256(sx, m0)));
        }
        if constexpr (Rows >= 2) _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + pos), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + pos)), gf256_mul_m256(sx, m1)));
        if constexpr (Rows >= 3) _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + pos), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + pos)), gf256_mul_m256(sx, m2)));
        if constexpr (Rows >= 4) _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + pos), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + pos)), gf256_mul_m256(sx, m3)));
        if constexpr (Rows >= 5) _mm256_storeu_si256(reinterpret_cast<__m256i*>(d4 + pos), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d4 + pos)), gf256_mul_m256(sx, m4)));
        if constexpr (Rows >= 6) _mm256_storeu_si256(reinterpret_cast<__m256i*>(d5 + pos), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d5 + pos)), gf256_mul_m256(sx, m5)));
        if constexpr (Rows >= 7) _mm256_storeu_si256(reinterpret_cast<__m256i*>(d6 + pos), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d6 + pos)), gf256_mul_m256(sx, m6)));
        if constexpr (Rows >= 8) _mm256_storeu_si256(reinterpret_cast<__m256i*>(d7 + pos), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d7 + pos)), gf256_mul_m256(sx, m7)));
    }

    for (; pos < len; ++pos) {
        uint8_t sv = s_p0[pos];
        if constexpr (HasXorSrc) sv ^= s_p1[pos];
        if constexpr (Row0Ones) d0[pos] ^= sv;
        else                    d0[pos] ^= gf256_mul(sv, coeffs[0]);
        if constexpr (Rows >= 2) d1[pos] ^= gf256_mul(sv, coeffs[1]);
        if constexpr (Rows >= 3) d2[pos] ^= gf256_mul(sv, coeffs[2]);
        if constexpr (Rows >= 4) d3[pos] ^= gf256_mul(sv, coeffs[3]);
        if constexpr (Rows >= 5) d4[pos] ^= gf256_mul(sv, coeffs[4]);
        if constexpr (Rows >= 6) d5[pos] ^= gf256_mul(sv, coeffs[5]);
        if constexpr (Rows >= 7) d6[pos] ^= gf256_mul(sv, coeffs[6]);
        if constexpr (Rows >= 8) d7[pos] ^= gf256_mul(sv, coeffs[7]);
    }
    (void)s_p1;
    (void)coeffs;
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
                case 8u: gf256_mac_rmw_1src_8out_256_t<8, true, true>(dsts, src, src_xor, coeffs, len); break;
                case 7u: gf256_mac_rmw_1src_8out_256_t<7, true, true>(dsts, src, src_xor, coeffs, len); break;
                case 6u: gf256_mac_rmw_1src_8out_256_t<6, true, true>(dsts, src, src_xor, coeffs, len); break;
                case 5u: gf256_mac_rmw_1src_8out_256_t<5, true, true>(dsts, src, src_xor, coeffs, len); break;
                case 4u: gf256_mac_rmw_1src_8out_256_t<4, true, true>(dsts, src, src_xor, coeffs, len); break;
                case 3u: gf256_mac_rmw_1src_8out_256_t<3, true, true>(dsts, src, src_xor, coeffs, len); break;
                case 2u: gf256_mac_rmw_1src_8out_256_t<2, true, true>(dsts, src, src_xor, coeffs, len); break;
                default: break;
            }
        } else {
            switch (num_dst) {
                case 8u: gf256_mac_rmw_1src_8out_256_t<8, false, true>(dsts, src, src_xor, coeffs, len); break;
                case 7u: gf256_mac_rmw_1src_8out_256_t<7, false, true>(dsts, src, src_xor, coeffs, len); break;
                case 6u: gf256_mac_rmw_1src_8out_256_t<6, false, true>(dsts, src, src_xor, coeffs, len); break;
                case 5u: gf256_mac_rmw_1src_8out_256_t<5, false, true>(dsts, src, src_xor, coeffs, len); break;
                case 4u: gf256_mac_rmw_1src_8out_256_t<4, false, true>(dsts, src, src_xor, coeffs, len); break;
                case 3u: gf256_mac_rmw_1src_8out_256_t<3, false, true>(dsts, src, src_xor, coeffs, len); break;
                case 2u: gf256_mac_rmw_1src_8out_256_t<2, false, true>(dsts, src, src_xor, coeffs, len); break;
                case 1u: gf256_mac_rmw_1src_8out_256_t<1, false, true>(dsts, src, src_xor, coeffs, len); break;
                default: break;
            }
        }
        return;
    }
    if (row0_is_ones) {
        switch (num_dst) {
            case 8u: gf256_mac_rmw_1src_8out_256_t<8, true, false>(dsts, src, nullptr, coeffs, len); break;
            case 7u: gf256_mac_rmw_1src_8out_256_t<7, true, false>(dsts, src, nullptr, coeffs, len); break;
            case 6u: gf256_mac_rmw_1src_8out_256_t<6, true, false>(dsts, src, nullptr, coeffs, len); break;
            case 5u: gf256_mac_rmw_1src_8out_256_t<5, true, false>(dsts, src, nullptr, coeffs, len); break;
            case 4u: gf256_mac_rmw_1src_8out_256_t<4, true, false>(dsts, src, nullptr, coeffs, len); break;
            case 3u: gf256_mac_rmw_1src_8out_256_t<3, true, false>(dsts, src, nullptr, coeffs, len); break;
            case 2u: gf256_mac_rmw_1src_8out_256_t<2, true, false>(dsts, src, nullptr, coeffs, len); break;
            default: break;
        }
    } else {
        switch (num_dst) {
            case 8u: gf256_mac_rmw_1src_8out_256_t<8, false, false>(dsts, src, nullptr, coeffs, len); break;
            case 7u: gf256_mac_rmw_1src_8out_256_t<7, false, false>(dsts, src, nullptr, coeffs, len); break;
            case 6u: gf256_mac_rmw_1src_8out_256_t<6, false, false>(dsts, src, nullptr, coeffs, len); break;
            case 5u: gf256_mac_rmw_1src_8out_256_t<5, false, false>(dsts, src, nullptr, coeffs, len); break;
            case 4u: gf256_mac_rmw_1src_8out_256_t<4, false, false>(dsts, src, nullptr, coeffs, len); break;
            case 3u: gf256_mac_rmw_1src_8out_256_t<3, false, false>(dsts, src, nullptr, coeffs, len); break;
            case 2u: gf256_mac_rmw_1src_8out_256_t<2, false, false>(dsts, src, nullptr, coeffs, len); break;
            case 1u: gf256_mac_rmw_1src_8out_256_t<1, false, false>(dsts, src, nullptr, coeffs, len); break;
            default: break;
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
    for (uint32_t ub = 0u; ub < num_src; ub += 8u) {
        const uint32_t ucnt = (num_src - ub >= 8u) ? 8u : (num_src - ub);
        const uint8_t* const* sp = srcs + ub;
        const uint8_t* mp = row_major_mat + ub;
        if (row0_is_ones) {
            switch (num_dst) {
                case 4u: gf256_mac_rmw_4out_256_t<4, true>(dsts, sp, ucnt, mp, num_src, len); break;
                case 3u: gf256_mac_rmw_4out_256_t<3, true>(dsts, sp, ucnt, mp, num_src, len); break;
                case 2u: gf256_mac_rmw_4out_256_t<2, true>(dsts, sp, ucnt, mp, num_src, len); break;
                case 1u: raid5_xor_stripe(dsts[0], sp, ucnt, 0u, len, false); break;
                default: break;
            }
        } else {
            switch (num_dst) {
                case 4u: gf256_mac_rmw_4out_256_t<4, false>(dsts, sp, ucnt, mp, num_src, len); break;
                case 3u: gf256_mac_rmw_4out_256_t<3, false>(dsts, sp, ucnt, mp, num_src, len); break;
                case 2u: gf256_mac_rmw_4out_256_t<2, false>(dsts, sp, ucnt, mp, num_src, len); break;
                case 1u: gf256_mac_rmw_4out_256_t<1, false>(dsts, sp, ucnt, mp, num_src, len); break;
                default: break;
            }
        }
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
                case 8u: gf256_matmul_tile_32B<8, true>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                case 4u: gf256_matmul_tile_wide<4, 2, true>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                case 3u: gf256_matmul_tile_wide<3, 2, true>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                case 2u: gf256_matmul_tile_wide<2, 2, true>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                default: gf256_matmul_tile_wide<1, 2, true>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
            }
        } else {
            switch (rcnt) {
                case 8u: gf256_matmul_tile_32B<8, false>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                case 4u: gf256_matmul_tile_wide<4, 2, false>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                case 3u: gf256_matmul_tile_wide<3, 2, false>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                case 2u: gf256_matmul_tile_wide<2, 2, false>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
                default: gf256_matmul_tile_wide<1, 2, false>(dp, srcs, cm, num_src, 0u, 64u, first_batch, eff_c0); break;
            }
        }
    };
    if (num_dst == 8u) { run_grp(0u, 8u); return; }
    while (num_dst - r >= 4u) { run_grp(r, 4u); r += 4u; }
    if (num_dst - r == 3u) { run_grp(r, 3u); return; }
    if (num_dst - r == 2u) { run_grp(r, 2u); return; }
    if (num_dst - r == 1u) { run_grp(r, 1u); return; }
}

}  // namespace cheetah_core::r0_gfni

#endif  // defined(__x86_64__) || defined(_M_X64)
