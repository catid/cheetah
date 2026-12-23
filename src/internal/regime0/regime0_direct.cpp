#if defined(__x86_64__) || defined(_M_X64)

#include "core/regime0_direct.hpp"
#include "core/shard_layout.hpp"
#include "core/topology.hpp"
#include "regime0_kernels_gfni.hpp"
#include "shard_ec/shard_ec_kernels.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace cheetah_core {

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
namespace r0_kns = cheetah_core::r0_avx512_gfni;
#else
namespace r0_kns = cheetah_core::r0_gfni;
#endif

namespace {
struct R0DirectByteCmpSec {
    CHEETAH_FORCE_INLINE uint8_t xor_cmp_or_reduce(const uint8_t* a,
                                                  const uint8_t* b,
                                                  size_t len) const noexcept {
        return r0_kns::xor_cmp_or_reduce(a, b, len);
    }
};
inline constexpr R0DirectByteCmpSec kR0DirectByteCmpSec{};

inline bool r0_should_use_nt_force_only(size_t shard_bytes,
                                        uint8_t nt_policy) noexcept {
    return (nt_policy == 2u) && (shard_bytes >= size_t{64u});
}

inline bool r0_should_use_nt_single_pass(uint32_t num_src,
                                         size_t shard_bytes,
                                         size_t hw_l3_per_ccd,
                                         PinnedThreadPool* pool,
                                         uint8_t nt_policy,
                                         uint32_t src_batch_cap) noexcept {
    if (nt_policy == 1u) return false;
    if (nt_policy == 2u) return shard_bytes >= size_t{64u};
    if (num_src > src_batch_cap || shard_bytes < size_t{262144u}) return false;
    const uint32_t eff_ccds =
        (pool != nullptr && pool->num_threads() > 1u)
            ? std::max<uint32_t>(1u, pool->num_active_ccds())
            : 1u;
    const uint64_t per_ccd =
        (hw_l3_per_ccd >= (1ULL << 20)) ? static_cast<uint64_t>(hw_l3_per_ccd) : (32ULL << 20);
    const uint64_t team_l3_bytes =
        (static_cast<uint64_t>(eff_ccds) > std::numeric_limits<uint64_t>::max() / per_ccd)
            ? std::numeric_limits<uint64_t>::max()
            : static_cast<uint64_t>(eff_ccds) * per_ccd;
    const uint64_t working_shards = static_cast<uint64_t>(num_src) + 1ULL;
    return static_cast<uint64_t>(shard_bytes) > (team_l3_bytes / working_shards);
}

inline bool r0_should_use_nt(uint32_t N,
                             size_t shard_bytes,
                             size_t hw_l3_per_ccd,
                             PinnedThreadPool* pool,
                             uint8_t nt_policy = 0u) noexcept {
    if (nt_policy == 1u || N == 0u) return false;
    if (nt_policy == 2u) return shard_bytes >= size_t{64u};
    if (shard_bytes < size_t{65536u}) return false;
    const bool is_mt = (pool != nullptr && pool->num_threads() > 1u);
    if (!is_mt) {
        return (shard_bytes >= size_t{262144u}) ||
               (shard_bytes >= size_t{65536u} && N >= 12u);
    }
    const uint32_t eff_ccds = std::max<uint32_t>(1u, pool->num_active_ccds());
    if (eff_ccds > 2u) {
        return (shard_bytes >= size_t{262144u}) ||
               (shard_bytes >= size_t{65536u} && N >= 12u);
    }
    const uint64_t per_ccd = static_cast<uint64_t>(hw_l3_per_ccd);
    const uint64_t ccd_cnt = static_cast<uint64_t>(eff_ccds);
    if (per_ccd == 0ULL || ccd_cnt > std::numeric_limits<uint64_t>::max() / per_ccd) {
        return false;
    }
    const uint64_t team_l3_bytes = ccd_cnt * per_ccd;
    const uint64_t half_l3 = team_l3_bytes >> 1u;
    if (half_l3 == 0ULL) return false;
    return static_cast<uint64_t>(shard_bytes) > (half_l3 / static_cast<uint64_t>(N));
}

}  // namespace
#define CHEETAH_R0_SEC_KERNELS() kR0DirectByteCmpSec

using r0_kns::copy_shard_avx2;
using r0_kns::gf256_build_cauchy_merged_repair_gfni;

namespace {

inline bool all_dsts_aligned64_at(uint8_t* const* dsts,
                                  uint32_t num_dst,
                                  size_t offset) noexcept {
    for (uint32_t r = 0u; r < num_dst; ++r) {
        if (((reinterpret_cast<uintptr_t>(dsts[r]) + offset) & uintptr_t{63u}) != 0u) {
            return false;
        }
    }
    return true;
}

inline size_t direct_phys_bytes64(size_t shard_bytes) noexcept {
    if (shard_bytes == 0u) return 0u;
    return (shard_bytes <= (std::numeric_limits<size_t>::max() - size_t{63u}))
               ? std::max<size_t>(size_t{64u}, (shard_bytes + size_t{63u}) & ~size_t{63u})
               : (shard_bytes & ~size_t{63u});
}

CHEETAH_NOINLINE_NOVEC void raid5_xor_stripe_tail(uint8_t* __restrict dst,
                                                  const uint8_t* const* __restrict srcs,
                                                  uint32_t num_src,
                                                  size_t tail_off,
                                                  size_t tail,
                                                  bool first_batch) noexcept {
    if (num_src == 0u) {
        if (first_batch) std::memset(dst + tail_off, 0, tail);
        return;
    }
    alignas(64) uint8_t dst_pkt[64]{};
    alignas(64) uint8_t src_pkts[8][64]{};
    const uint8_t* sp[8];
    for (uint32_t u = 0u; u < 8u; ++u) sp[u] = src_pkts[u];
    if (!first_batch) {
        std::memcpy(dst_pkt, dst + tail_off, tail);
    }
    for (uint32_t jb = 0u; jb < num_src; jb += 8u) {
        const uint32_t jcnt = std::min<uint32_t>(8u, num_src - jb);
        for (uint32_t u = 0u; u < jcnt; ++u) {
            std::memcpy(src_pkts[u], srcs[jb + u] + tail_off, tail);
        }
        r0_kns::raid5_xor_stripe(dst_pkt, sp, jcnt, 0u, 64u, first_batch && (jb == 0u));
    }
    std::memcpy(dst + tail_off, dst_pkt, tail);
}

inline void raid5_xor_stripe(uint8_t* __restrict dst,
                             const uint8_t* const* __restrict srcs,
                             uint32_t num_src,
                             size_t offset,
                             size_t len,
                             bool first_batch,
                             bool nt_store = false) noexcept {
    const size_t bulk = len & ~size_t{63u};
    if (bulk > 0u) [[likely]] {
        r0_kns::raid5_xor_stripe(dst, srcs, num_src, offset, bulk, first_batch, nt_store);
    }
    if (const size_t tail = len & size_t{63u}; tail > 0u) [[unlikely]] {
        raid5_xor_stripe_tail(dst, srcs, num_src, offset + bulk, tail, first_batch);
    }
}

inline void copy_buf_to_stripe(uint8_t* dst,
                               const uint8_t* src,
                               size_t len,
                               bool use_nt) noexcept {
    if (use_nt && ((reinterpret_cast<uintptr_t>(dst) & size_t{63u}) == 0u) && len >= size_t{64u}) {
        raid5_xor_stripe(dst, &src, 1u, 0u, len, /*first_batch=*/true, /*nt_store=*/true);
    } else {
        copy_shard_avx2(dst, src, len);
    }
}

CHEETAH_NOINLINE_NOVEC void raid6_pq_stripe_tail(uint8_t* __restrict dst_p,
                                                 uint8_t* __restrict dst_q,
                                                 const uint8_t* const* __restrict srcs,
                                                 const uint8_t* __restrict coefs_q,
                                                 uint32_t num_src,
                                                 size_t tail_off,
                                                 size_t tail,
                                                 bool first_batch) noexcept {
    if (num_src == 0u) {
        if (first_batch) {
            std::memset(dst_p + tail_off, 0, tail);
            std::memset(dst_q + tail_off, 0, tail);
        }
        return;
    }
    alignas(64) uint8_t p_pkt[64]{};
    alignas(64) uint8_t q_pkt[64]{};
    alignas(64) uint8_t src_pkts[8][64]{};
    const uint8_t* sp[8];
    for (uint32_t u = 0u; u < 8u; ++u) sp[u] = src_pkts[u];
    if (!first_batch) {
        std::memcpy(p_pkt, dst_p + tail_off, tail);
        std::memcpy(q_pkt, dst_q + tail_off, tail);
    }
    for (uint32_t jb = 0u; jb < num_src; jb += 8u) {
        const uint32_t jcnt = std::min<uint32_t>(8u, num_src - jb);
        for (uint32_t u = 0u; u < jcnt; ++u) {
            std::memcpy(src_pkts[u], srcs[jb + u] + tail_off, tail);
        }
        r0_kns::raid6_pq_stripe(p_pkt, q_pkt, sp, coefs_q + jb, jcnt, 0u, 64u,
                                first_batch && (jb == 0u));
    }
    std::memcpy(dst_p + tail_off, p_pkt, tail);
    std::memcpy(dst_q + tail_off, q_pkt, tail);
}

inline void raid6_pq_stripe(uint8_t* __restrict dst_p,
                            uint8_t* __restrict dst_q,
                            const uint8_t* const* __restrict srcs,
                            const uint8_t* __restrict coefs_q,
                            uint32_t num_src,
                            size_t offset,
                            size_t len,
                            bool first_batch,
                            bool nt_store = false) noexcept {
    const size_t bulk = len & ~size_t{63u};
    if (bulk > 0u) [[likely]] {
        r0_kns::raid6_pq_stripe(dst_p, dst_q, srcs, coefs_q, num_src, offset, bulk, first_batch,
                                nt_store);
    }
    if (const size_t tail = len & size_t{63u}; tail > 0u) [[unlikely]] {
        raid6_pq_stripe_tail(dst_p, dst_q, srcs, coefs_q, num_src, offset + bulk, tail,
                             first_batch);
    }
}

CHEETAH_NOINLINE_NOVEC void raid6_solve_two_data_inplace_tail(uint8_t* __restrict buf_a,
                                                              uint8_t* __restrict buf_b,
                                                              uint8_t coef_a_sp,
                                                              uint8_t coef_inv_diff,
                                                              size_t tail_off,
                                                              size_t tail) noexcept {
    alignas(64) uint8_t a_pkt[64]{};
    alignas(64) uint8_t b_pkt[64]{};
    std::memcpy(a_pkt, buf_a + tail_off, tail);
    std::memcpy(b_pkt, buf_b + tail_off, tail);
    r0_kns::raid6_solve_two_data_inplace_gfni(a_pkt, b_pkt, coef_a_sp, coef_inv_diff, 0u, 64u);
    std::memcpy(buf_a + tail_off, a_pkt, tail);
    std::memcpy(buf_b + tail_off, b_pkt, tail);
}

inline void raid6_solve_two_data_inplace_gfni(uint8_t* __restrict buf_a,
                                              uint8_t* __restrict buf_b,
                                              uint8_t coef_a_sp,
                                              uint8_t coef_inv_diff,
                                              size_t offset,
                                              size_t len) noexcept {
    const size_t bulk = len & ~size_t{63u};
    if (bulk > 0u) [[likely]] {
        r0_kns::raid6_solve_two_data_inplace_gfni(buf_a, buf_b, coef_a_sp, coef_inv_diff, offset,
                                                  bulk);
    }
    if (const size_t tail = len & size_t{63u}; tail > 0u) [[unlikely]] {
        raid6_solve_two_data_inplace_tail(buf_a, buf_b, coef_a_sp, coef_inv_diff, offset + bulk,
                                          tail);
    }
}

CHEETAH_NOINLINE_NOVEC void solve_two_data_inplace_gf65536_tail(uint8_t* __restrict buf_a,
                                                                uint8_t* __restrict buf_b,
                                                                uint16_t coef_a_sp,
                                                                uint16_t coef_inv_diff,
                                                                uint8_t alpha,
                                                                bool planar_altmap,
                                                                size_t tail_off,
                                                                size_t tail) noexcept {
    const ShardTailLayout tl = make_shard_tail_layout(tail, uint8_t{2u}, uint8_t{64u}, planar_altmap);
    alignas(64) uint8_t a_pkt[64];
    alignas(64) uint8_t b_pkt[64];
    stage_tail_in(a_pkt, buf_a + tail_off, tl);
    stage_tail_in(b_pkt, buf_b + tail_off, tl);
    r0_kns::solve_two_data_inplace_gf65536_gfni(a_pkt, b_pkt, coef_a_sp, coef_inv_diff, alpha,
                                                planar_altmap, 0u, 64u);
    commit_tail_out(buf_a + tail_off, a_pkt, tl);
    commit_tail_out(buf_b + tail_off, b_pkt, tl);
}

inline void solve_two_data_inplace_gf65536_gfni(uint8_t* __restrict buf_a,
                                                uint8_t* __restrict buf_b,
                                                uint16_t coef_a_sp,
                                                uint16_t coef_inv_diff,
                                                uint8_t alpha,
                                                bool planar_altmap,
                                                size_t offset,
                                                size_t len) noexcept {
    const size_t bulk = len & ~size_t{63u};
    if (bulk > 0u) [[likely]] {
        r0_kns::solve_two_data_inplace_gf65536_gfni(buf_a, buf_b, coef_a_sp, coef_inv_diff, alpha,
                                                    planar_altmap, offset, bulk);
    }
    if (const size_t tail = len & size_t{63u}; tail > 0u) [[unlikely]] {
        solve_two_data_inplace_gf65536_tail(buf_a, buf_b, coef_a_sp, coef_inv_diff, alpha,
                                            planar_altmap, offset + bulk, tail);
    }
}

CHEETAH_NOINLINE_NOVEC void gf256_matmul_dispatch_range_tail(uint8_t* const* dsts,
                                                             uint32_t num_dst,
                                                             const uint8_t* const* srcs,
                                                             uint32_t num_src,
                                                             const uint8_t* row_major_mat,
                                                             size_t tail_off,
                                                             size_t tail,
                                                             bool row0_is_ones,
                                                             bool col0_is_ones) noexcept {
    if (num_dst == 0u) return;
    if (num_src == 0u) {
        for (uint32_t r = 0u; r < num_dst; ++r) {
            std::memset(dsts[r] + tail_off, 0, tail);
        }
        return;
    }
    alignas(64) uint8_t src_pkts[8][64]{};
    alignas(64) uint8_t dst_pkts[8][64];
    uint8_t col_mat[8 * 8];
    const uint8_t* sp[8];
    uint8_t* dp[8];
    for (uint32_t u = 0u; u < 8u; ++u) sp[u] = src_pkts[u];
    for (uint32_t r = 0u; r < 8u; ++r) dp[r] = dst_pkts[r];
    for (uint32_t r0 = 0u; r0 < num_dst; r0 += 8u) {
        const uint32_t rcnt = std::min<uint32_t>(8u, num_dst - r0);
        for (uint32_t jb = 0u; jb < num_src; jb += 8u) {
            const uint32_t jcnt = std::min<uint32_t>(8u, num_src - jb);
            for (uint32_t u = 0u; u < jcnt; ++u) {
                std::memcpy(src_pkts[u], srcs[jb + u] + tail_off, tail);
            }
            for (uint32_t u = 0u; u < jcnt; ++u) {
                for (uint32_t r = 0u; r < rcnt; ++r) {
                    col_mat[u * rcnt + r] =
                        row_major_mat[static_cast<size_t>(r0 + r) * num_src + jb + u];
                }
            }
            r0_kns::gf256_matmul_pkt64_acc(
                dp, rcnt, sp, jcnt, col_mat,
                /*first_batch=*/(jb == 0u),
                /*row0_is_ones=*/(r0 == 0u && row0_is_ones),
                /*col0_is_ones=*/(jb == 0u && col0_is_ones));
        }
        for (uint32_t r = 0u; r < rcnt; ++r) {
            std::memcpy(dsts[r0 + r] + tail_off, dst_pkts[r], tail);
        }
    }
}

inline void gf256_matmul_dispatch_range(uint8_t* const* dsts,
                                        uint32_t num_dst,
                                        const uint8_t* const* srcs,
                                        uint32_t num_src,
                                        const uint8_t* row_major_mat,
                                        size_t offset,
                                        size_t len,
                                        size_t chunk_bytes,
                                        bool row0_is_ones = false,
                                        bool col0_is_ones = false,
                                        bool nt_store = false) noexcept {
    const size_t bulk = len & ~size_t{63u};
    if (bulk > 0u) [[likely]] {
        const bool eff_nt = nt_store && all_dsts_aligned64_at(dsts, num_dst, offset);
        r0_kns::gf256_matmul_dispatch_range(dsts, num_dst, srcs, num_src, row_major_mat, offset,
                                            bulk, chunk_bytes, row0_is_ones, col0_is_ones, eff_nt);
    }
    if (const size_t tail = len & size_t{63u}; tail > 0u) [[unlikely]] {
        gf256_matmul_dispatch_range_tail(dsts, num_dst, srcs, num_src, row_major_mat,
                                         offset + bulk, tail, row0_is_ones, col0_is_ones);
    }
}

CHEETAH_NOINLINE_NOVEC void gf256_encode_1pass_pretransposed_tail(
    uint8_t* const* __restrict dsts,
    uint32_t num_dst,
    const uint8_t* const* __restrict srcs,
    uint32_t num_src,
    const uint8_t* __restrict col_mat,
    size_t tail_off,
    size_t tail,
    bool row0_is_ones,
    bool col0_is_ones) noexcept {
    if (num_dst == 0u) return;
    if (num_src == 0u) {
        for (uint32_t r = 0u; r < num_dst; ++r) {
            std::memset(dsts[r] + tail_off, 0, tail);
        }
        return;
    }
    alignas(64) uint8_t src_pkts[8][64]{};
    alignas(64) uint8_t dst_pkts[16][64];
    alignas(64) uint8_t tmp_pkts[16][64];
    const uint8_t* sp[8];
    uint8_t* dp[16];
    uint8_t* tp[16];
    for (uint32_t u = 0u; u < 8u; ++u) sp[u] = src_pkts[u];
    for (uint32_t r = 0u; r < 16u; ++r) {
        dp[r] = dst_pkts[r];
        tp[r] = tmp_pkts[r];
    }
    for (uint32_t jb = 0u; jb < num_src; jb += 8u) {
        const uint32_t jcnt = std::min<uint32_t>(8u, num_src - jb);
        for (uint32_t u = 0u; u < jcnt; ++u) {
            std::memcpy(src_pkts[u], srcs[jb + u] + tail_off, tail);
        }
        r0_kns::gf256_encode_1pass_pretransposed(
            (jb == 0u) ? dp : tp, num_dst, sp, jcnt,
            col_mat + static_cast<size_t>(jb) * num_dst, 0u, 64u,
            row0_is_ones, (jb == 0u) && col0_is_ones);
        if (jb > 0u) {
            for (uint32_t r = 0u; r < num_dst; ++r) {
                for (size_t b = 0u; b < tail; ++b) {
                    dst_pkts[r][b] ^= tmp_pkts[r][b];
                }
            }
        }
    }
    for (uint32_t r = 0u; r < num_dst; ++r) {
        std::memcpy(dsts[r] + tail_off, dst_pkts[r], tail);
    }
}

inline void gf256_encode_1pass_pretransposed(uint8_t* const* __restrict dsts,
                                             uint32_t num_dst,
                                             const uint8_t* const* __restrict srcs,
                                             uint32_t num_src,
                                             const uint8_t* __restrict col_mat,
                                             size_t offset,
                                             size_t len,
                                             bool row0_is_ones,
                                             bool col0_is_ones) noexcept {
    const size_t bulk = len & ~size_t{63u};
    if (bulk > 0u) [[likely]] {
        r0_kns::gf256_encode_1pass_pretransposed(dsts, num_dst, srcs, num_src, col_mat, offset,
                                                 bulk, row0_is_ones, col0_is_ones);
    }
    if (const size_t tail = len & size_t{63u}; tail > 0u) [[unlikely]] {
        gf256_encode_1pass_pretransposed_tail(dsts, num_dst, srcs, num_src, col_mat, offset + bulk,
                                              tail, row0_is_ones, col0_is_ones);
    }
}

CHEETAH_NOINLINE_NOVEC void gf65536_matmul_dispatch_range_tail(uint8_t* const* dsts,
                                                               uint32_t num_dst,
                                                               const uint8_t* const* srcs,
                                                               uint32_t num_src,
                                                               const uint16_t* row_major_mat,
                                                               uint8_t alpha,
                                                               size_t tail_off,
                                                               size_t tail,
                                                               bool planar_altmap,
                                                               bool row0_is_ones,
                                                               bool col0_is_ones) noexcept {
    if (num_dst == 0u) return;
    if (num_src == 0u) {
        for (uint32_t r = 0u; r < num_dst; ++r) {
            std::memset(dsts[r] + tail_off, 0, tail);
        }
        return;
    }
    const ShardTailLayout tl = make_shard_tail_layout(tail, uint8_t{2u}, uint8_t{64u}, planar_altmap);
    alignas(64) uint8_t src_pkts[8][64];
    alignas(64) uint8_t dst_pkts[4][64];
    alignas(64) uint8_t tmp_pkts[4][64];
    uint16_t sub_mat[4 * 8];
    const uint8_t* sp[8];
    uint8_t* dp[4];
    uint8_t* tp[4];
    for (uint32_t u = 0u; u < 8u; ++u) sp[u] = src_pkts[u];
    for (uint32_t r = 0u; r < 4u; ++r) {
        dp[r] = dst_pkts[r];
        tp[r] = tmp_pkts[r];
    }
    for (uint32_t r0 = 0u; r0 < num_dst; r0 += 4u) {
        const uint32_t rcnt = std::min<uint32_t>(4u, num_dst - r0);
        for (uint32_t jb = 0u; jb < num_src; jb += 8u) {
            const uint32_t jcnt = std::min<uint32_t>(8u, num_src - jb);
            for (uint32_t u = 0u; u < jcnt; ++u) {
                stage_tail_in(src_pkts[u], srcs[jb + u] + tail_off, tl);
            }
            for (uint32_t r = 0u; r < rcnt; ++r) {
                std::memcpy(sub_mat + static_cast<size_t>(r) * jcnt,
                            row_major_mat + static_cast<size_t>(r0 + r) * num_src + jb,
                            static_cast<size_t>(jcnt) * sizeof(uint16_t));
            }
            r0_kns::gf65536_matmul_dispatch_range(
                (jb == 0u) ? dp : tp, rcnt, sp, jcnt, sub_mat, alpha, 0u, 64u, planar_altmap, 64u,
                /*row0_is_ones=*/(r0 == 0u && row0_is_ones),
                /*col0_is_ones=*/(jb == 0u && col0_is_ones));
            if (jb > 0u) {
                for (uint32_t r = 0u; r < rcnt; ++r) {
                    for (size_t b = 0u; b < 64u; ++b) {
                        dst_pkts[r][b] ^= tmp_pkts[r][b];
                    }
                }
            }
        }
        for (uint32_t r = 0u; r < rcnt; ++r) {
            commit_tail_out(dsts[r0 + r] + tail_off, dst_pkts[r], tl);
        }
    }
}

inline void gf65536_matmul_dispatch_range(uint8_t* const* dsts,
                                          uint32_t num_dst,
                                          const uint8_t* const* srcs,
                                          uint32_t num_src,
                                          const uint16_t* row_major_mat,
                                          uint8_t alpha,
                                          size_t offset,
                                          size_t len,
                                          bool planar_altmap,
                                          size_t chunk_bytes,
                                          bool row0_is_ones = false,
                                          bool col0_is_ones = false,
                                          bool nt_store = false) noexcept {
    const size_t bulk = len & ~size_t{63u};
    if (bulk > 0u) [[likely]] {
        r0_kns::gf65536_matmul_dispatch_range(dsts, num_dst, srcs, num_src, row_major_mat, alpha,
                                              offset, bulk, planar_altmap, chunk_bytes,
                                              row0_is_ones, col0_is_ones, nt_store);
    }
    if (const size_t tail = len & size_t{63u}; tail > 0u) [[unlikely]] {
        gf65536_matmul_dispatch_range_tail(dsts, num_dst, srcs, num_src, row_major_mat, alpha,
                                           offset + bulk, tail, planar_altmap, row0_is_ones,
                                           col0_is_ones);
    }
}

// Explicit #1909 normalized-Cauchy row-0 / col-0 all-ones checks.
CHEETAH_NOINLINE_NOVEC bool direct_row0_all_ones_u8(const NothrowVec<uint8_t>& mat,
                                                    uint32_t K,
                                                    uint32_t M) noexcept {
    if (K == 0u || M == 0u || mat.size() < static_cast<size_t>(M) * K) return false;
    for (uint32_t j = 0u; j < K; ++j) {
        if (mat[j] != uint8_t{1u}) return false;
    }
    return true;
}

CHEETAH_NOINLINE_NOVEC bool direct_col0_all_ones_u8(const NothrowVec<uint8_t>& mat,
                                                    uint32_t K,
                                                    uint32_t M) noexcept {
    if (K == 0u || M == 0u || mat.size() < static_cast<size_t>(M) * K) return false;
    for (uint32_t r = 0u; r < M; ++r) {
        if (mat[static_cast<size_t>(r) * K] != uint8_t{1u}) return false;
    }
    return true;
}

CHEETAH_NOINLINE_NOVEC bool direct_is_normalized_cauchy_u8(const NothrowVec<uint8_t>& mat,
                                                           uint32_t K,
                                                           uint32_t M,
                                                           bool is_raid5,
                                                           bool is_raid6) noexcept {
    if (is_raid5 || is_raid6 || M < 3u || K == 0u || K + M > 256u) return false;
    if (!direct_row0_all_ones_u8(mat, K, M) || !direct_col0_all_ones_u8(mat, K, M)) return false;
    const uint8_t k8 = static_cast<uint8_t>(K);
    const uint8_t inv_k = gf256_inv(k8);
    for (uint32_t r = 1u; r < M; ++r) {
        const uint8_t xr = static_cast<uint8_t>(K + r);
        const uint8_t row_scale = gf256_mul(xr, inv_k);
        const uint8_t* prow = mat.data() + static_cast<size_t>(r) * K;
        for (uint32_t j = 1u; j < K; ++j) {
            const uint8_t j8 = static_cast<uint8_t>(j);
            const uint8_t diff = static_cast<uint8_t>(xr ^ j8);
            if (diff == 0u) return false;
            const uint8_t expected =
                gf256_mul(gf256_mul(row_scale, static_cast<uint8_t>(k8 ^ j8)), gf256_inv(diff));
            if (prow[j] != expected) return false;
        }
    }
    return true;
}

CHEETAH_NOINLINE_NOVEC bool direct_row0_all_ones_u16(const NothrowVec<uint16_t>& mat,
                                                     uint32_t K,
                                                     uint32_t M) noexcept {
    if (K == 0u || M == 0u || mat.size() < static_cast<size_t>(M) * K) return false;
    for (uint32_t j = 0u; j < K; ++j) {
        if (mat[j] != uint16_t{1u}) return false;
    }
    return true;
}

CHEETAH_NOINLINE_NOVEC bool direct_col0_all_ones_u16(const NothrowVec<uint16_t>& mat,
                                                     uint32_t K,
                                                     uint32_t M) noexcept {
    if (K == 0u || M == 0u || mat.size() < static_cast<size_t>(M) * K) return false;
    for (uint32_t r = 0u; r < M; ++r) {
        if (mat[static_cast<size_t>(r) * K] != uint16_t{1u}) return false;
    }
    return true;
}

CHEETAH_NOINLINE_NOVEC bool direct_is_normalized_cauchy_u16(const NothrowVec<uint16_t>& mat,
                                                            uint32_t K,
                                                            uint32_t M,
                                                            uint8_t alpha,
                                                            bool is_raid5) noexcept {
    if (is_raid5 || M < 2u || K == 0u || K + M > 65536u) return false;
    if (!direct_row0_all_ones_u16(mat, K, M) || !direct_col0_all_ones_u16(mat, K, M)) return false;
    if (K >= 2u) {
        const uint16_t k16 = static_cast<uint16_t>(K);
        const uint16_t inv_k = tower_inv(k16, alpha);
        const uint16_t x1 = static_cast<uint16_t>(K + 1u);
        const uint16_t rs1 = tower_mul(x1, inv_k, alpha);
        for (uint32_t j = 1u; j < K; ++j) {
            const uint16_t j16 = static_cast<uint16_t>(j);
            const uint16_t num = tower_mul(rs1, static_cast<uint16_t>(k16 ^ j16), alpha);
            const uint16_t expected =
                tower_mul(num, tower_inv(static_cast<uint16_t>(x1 ^ j16), alpha), alpha);
            if (mat[static_cast<size_t>(K) + j] != expected) return false;
        }
        const uint16_t k_xor_1 = static_cast<uint16_t>(k16 ^ uint16_t{1u});
        for (uint32_t r = 2u; r < M; ++r) {
            const uint16_t xr = static_cast<uint16_t>(K + r);
            const uint16_t num = tower_mul(tower_mul(xr, inv_k, alpha), k_xor_1, alpha);
            const uint16_t expected =
                tower_mul(num, tower_inv(static_cast<uint16_t>(xr ^ uint16_t{1u}), alpha), alpha);
            if (mat[static_cast<size_t>(r) * K + 1u] != expected) return false;
        }
    }
    return true;
}

// O(e^2) partial-fraction inverse of normalized Cauchy submatrix over GF(2^8):
//   B[a, b] = ((Y_a / K) * (K ^ X_b)) / (Y_a ^ X_b),  Y_a = K + surv_parity[a], X_b = erased_data[b].
//   Verifies every used submatrix entry B[a, b] against `parity_mat` in O(e^2) (zero false positives).
//   (B^{-1})[b, a] = alpha[b] * beta[a] / (Y_a ^ X_b).
CHEETAH_NOINLINE_NOVEC bool gf256_invert_cauchy_normalized_ws(
    uint8_t* inv,
    const uint8_t* parity_mat,
    const uint32_t* erased_data,
    const uint32_t* surv_parity,
    uint32_t ed,
    uint32_t K,
    bool verify_matrix = true) noexcept {
    if (ed == 0u) return true;
    if (!parity_mat || ed > 256u || K == 0u || K >= 256u) return false;
    const uint8_t k8 = static_cast<uint8_t>(K);
    if (verify_matrix) {
        const uint8_t inv_k8 = gf256_inv(k8);
        for (uint32_t a = 0u; a < ed; ++a) {
            const uint8_t ya = static_cast<uint8_t>(K + surv_parity[a]);
            const uint8_t row_scale = gf256_mul(ya, inv_k8);
            const uint8_t* prow = parity_mat + static_cast<size_t>(surv_parity[a]) * K;
            for (uint32_t b = 0u; b < ed; ++b) {
                const uint8_t xb = static_cast<uint8_t>(erased_data[b]);
                const uint8_t diff = static_cast<uint8_t>(ya ^ xb);
                if (diff == 0u) return false;
                const uint8_t expected =
                    gf256_mul(gf256_mul(row_scale, static_cast<uint8_t>(k8 ^ xb)), gf256_inv(diff));
                if (prow[erased_data[b]] != expected) return false;
            }
        }
    }
    uint8_t alpha[256];
    uint8_t beta[256];
    for (uint32_t b = 0u; b < ed; ++b) {
        const uint8_t xb = static_cast<uint8_t>(erased_data[b]);
        uint8_t num = 1u;
        for (uint32_t a = 0u; a < ed; ++a) {
            const uint8_t ya = static_cast<uint8_t>(K + surv_parity[a]);
            num = gf256_mul(num, static_cast<uint8_t>(xb ^ ya));
        }
        uint8_t den = static_cast<uint8_t>(k8 ^ xb);
        for (uint32_t u = 0u; u < ed; ++u) {
            if (u == b) continue;
            den = gf256_mul(den, static_cast<uint8_t>(xb ^ static_cast<uint8_t>(erased_data[u])));
        }
        if (den == 0u) return false;
        alpha[b] = gf256_mul(num, gf256_inv(den));
    }
    for (uint32_t a = 0u; a < ed; ++a) {
        const uint8_t ya = static_cast<uint8_t>(K + surv_parity[a]);
        uint8_t num = k8;
        for (uint32_t b = 0u; b < ed; ++b) {
            num = gf256_mul(num, static_cast<uint8_t>(ya ^ static_cast<uint8_t>(erased_data[b])));
        }
        uint8_t den = ya;
        for (uint32_t v = 0u; v < ed; ++v) {
            if (v == a) continue;
            den = gf256_mul(
                den, static_cast<uint8_t>(ya ^ static_cast<uint8_t>(K + surv_parity[v])));
        }
        if (den == 0u) return false;
        beta[a] = gf256_mul(num, gf256_inv(den));
    }
    for (uint32_t b = 0u; b < ed; ++b) {
        const uint8_t xb = static_cast<uint8_t>(erased_data[b]);
        const uint8_t ab = alpha[b];
        uint8_t* row = inv + static_cast<size_t>(b) * ed;
        for (uint32_t a = 0u; a < ed; ++a) {
            const uint8_t ya = static_cast<uint8_t>(K + surv_parity[a]);
            const uint8_t diff = static_cast<uint8_t>(ya ^ xb);
            if (diff == 0u) return false;
            row[a] = gf256_mul(gf256_mul(ab, beta[a]), gf256_inv(diff));
        }
    }
    return true;
}

// O(e*K) merged single-pass normalized-Cauchy repair matrix over GF(2^8):
//   maps [surv_data[0..sd-1], surv_parity[0..ed-1]] (K columns) -> erased_data[0..ed-1] (ed rows).
//   Verifies all `ed` selected parity rows against `parity_mat` in O(e*K) (zero false positives).
CHEETAH_NOINLINE_NOVEC bool gf256_build_cauchy_merged_repair(
    uint8_t* merged_mat,
    const uint8_t* parity_mat,
    const uint32_t* erased_data,
    uint32_t ed,
    const uint32_t* surv_data,
    uint32_t sd,
    const uint32_t* surv_parity,
    uint32_t K,
    bool verify_matrix = true) noexcept {
    if (ed == 0u) return true;
    if (!parity_mat || sd + ed != K || ed > 256u || K == 0u || K >= 256u) return false;
    const uint8_t k8 = static_cast<uint8_t>(K);
    if (verify_matrix) {
        const uint8_t inv_k8 = gf256_inv(k8);
        for (uint32_t a = 0u; a < ed; ++a) {
            const uint8_t ya = static_cast<uint8_t>(K + surv_parity[a]);
            const uint8_t row_scale = gf256_mul(ya, inv_k8);
            const uint8_t* prow = parity_mat + static_cast<size_t>(surv_parity[a]) * K;
            for (uint32_t j = 0u; j < K; ++j) {
                const uint8_t j8 = static_cast<uint8_t>(j);
                const uint8_t diff = static_cast<uint8_t>(ya ^ j8);
                if (diff == 0u) return false;
                const uint8_t expected =
                    gf256_mul(gf256_mul(row_scale, static_cast<uint8_t>(k8 ^ j8)), gf256_inv(diff));
                if (prow[j] != expected) return false;
            }
        }
    }
    uint8_t alpha[256];
    uint8_t beta[256];
    for (uint32_t b = 0u; b < ed; ++b) {
        const uint8_t xb = static_cast<uint8_t>(erased_data[b]);
        uint8_t num = 1u;
        for (uint32_t a = 0u; a < ed; ++a) {
            num = gf256_mul(num, static_cast<uint8_t>(xb ^ static_cast<uint8_t>(K + surv_parity[a])));
        }
        uint8_t den = static_cast<uint8_t>(k8 ^ xb);
        for (uint32_t u = 0u; u < ed; ++u) {
            if (u == b) continue;
            den = gf256_mul(den, static_cast<uint8_t>(xb ^ static_cast<uint8_t>(erased_data[u])));
        }
        if (den == 0u) return false;
        alpha[b] = gf256_mul(num, gf256_inv(den));
    }
    for (uint32_t a = 0u; a < ed; ++a) {
        const uint8_t ya = static_cast<uint8_t>(K + surv_parity[a]);
        uint8_t num = k8;
        for (uint32_t b = 0u; b < ed; ++b) {
            num = gf256_mul(num, static_cast<uint8_t>(ya ^ static_cast<uint8_t>(erased_data[b])));
        }
        uint8_t den = ya;
        for (uint32_t v = 0u; v < ed; ++v) {
            if (v == a) continue;
            den = gf256_mul(
                den, static_cast<uint8_t>(ya ^ static_cast<uint8_t>(K + surv_parity[v])));
        }
        if (den == 0u) return false;
        beta[a] = gf256_mul(num, gf256_inv(den));
    }
    uint8_t gamma[256];
    for (uint32_t c = 0u; c < sd; ++c) {
        const uint8_t z = static_cast<uint8_t>(surv_data[c]);
        uint8_t num = static_cast<uint8_t>(k8 ^ z);
        uint8_t den = 1u;
        for (uint32_t u = 0u; u < ed; ++u) {
            num = gf256_mul(num, static_cast<uint8_t>(z ^ static_cast<uint8_t>(erased_data[u])));
            den = gf256_mul(den, static_cast<uint8_t>(z ^ static_cast<uint8_t>(K + surv_parity[u])));
        }
        if (den == 0u) return false;
        gamma[c] = gf256_mul(num, gf256_inv(den));
    }
    for (uint32_t b = 0u; b < ed; ++b) {
        const uint8_t xb = static_cast<uint8_t>(erased_data[b]);
        const uint8_t ab = alpha[b];
        uint8_t* row = merged_mat + static_cast<size_t>(b) * K;
        for (uint32_t c = 0u; c < sd; ++c) {
            const uint8_t z = static_cast<uint8_t>(surv_data[c]);
            const uint8_t diff = static_cast<uint8_t>(xb ^ z);
            if (diff == 0u) return false;
            row[c] = gf256_mul(gf256_mul(ab, gamma[c]), gf256_inv(diff));
        }
        for (uint32_t a = 0u; a < ed; ++a) {
            const uint8_t ya = static_cast<uint8_t>(K + surv_parity[a]);
            const uint8_t diff = static_cast<uint8_t>(ya ^ xb);
            if (diff == 0u) return false;
            row[sd + a] = gf256_mul(gf256_mul(ab, beta[a]), gf256_inv(diff));
        }
    }
    return true;
}

// O(e^2) partial-fraction inverse of normalized Cauchy submatrix over GF(2^16) tower.
// For ed >= 2, `scratch_2ed` must provide at least `2 * ed` uint16_t entries (fits inside `b_mat`).
// Verifies every used submatrix entry B[a, b] against `parity_mat` in O(e^2) (zero false positives).
CHEETAH_NOINLINE_NOVEC bool gf65536_invert_cauchy_normalized_ws(
    uint16_t* inv,
    uint16_t* scratch_2ed,
    const uint16_t* parity_mat,
    const uint32_t* erased_data,
    const uint32_t* surv_parity,
    uint32_t ed,
    uint32_t K,
    uint8_t tower_alpha) noexcept {
    if (ed == 0u) return true;
    if (!parity_mat || K == 0u || K >= 65536u) return false;
    const uint16_t k16 = static_cast<uint16_t>(K);
    const uint16_t inv_k16 = tower_inv(k16, tower_alpha);
    for (uint32_t a = 0u; a < ed; ++a) {
        const uint16_t ya = static_cast<uint16_t>(K + surv_parity[a]);
        const uint16_t row_scale = tower_mul(ya, inv_k16, tower_alpha);
        const uint16_t* prow = parity_mat + static_cast<size_t>(surv_parity[a]) * K;
        for (uint32_t b = 0u; b < ed; ++b) {
            const uint16_t xb = static_cast<uint16_t>(erased_data[b]);
            const uint16_t diff = static_cast<uint16_t>(ya ^ xb);
            if (diff == 0u) return false;
            const uint16_t expected = tower_mul(
                tower_mul(row_scale, static_cast<uint16_t>(k16 ^ xb), tower_alpha),
                tower_inv(diff, tower_alpha), tower_alpha);
            if (prow[erased_data[b]] != expected) return false;
        }
    }
    if (ed == 1u) {
        const uint16_t xb = static_cast<uint16_t>(erased_data[0]);
        const uint16_t ya = static_cast<uint16_t>(K + surv_parity[0]);
        const uint16_t num = tower_mul(k16, static_cast<uint16_t>(ya ^ xb), tower_alpha);
        const uint16_t den = tower_mul(ya, static_cast<uint16_t>(k16 ^ xb), tower_alpha);
        if (den == 0u) return false;
        inv[0] = tower_mul(num, tower_inv(den, tower_alpha), tower_alpha);
        return true;
    }
    uint16_t* alpha_w = scratch_2ed;
    uint16_t* beta_w = scratch_2ed + ed;
    for (uint32_t b = 0u; b < ed; ++b) {
        const uint16_t xb = static_cast<uint16_t>(erased_data[b]);
        uint16_t num = 1u;
        for (uint32_t a = 0u; a < ed; ++a) {
            const uint16_t ya = static_cast<uint16_t>(K + surv_parity[a]);
            num = tower_mul(num, static_cast<uint16_t>(xb ^ ya), tower_alpha);
        }
        uint16_t den = static_cast<uint16_t>(k16 ^ xb);
        for (uint32_t u = 0u; u < ed; ++u) {
            if (u == b) continue;
            den = tower_mul(den, static_cast<uint16_t>(xb ^ static_cast<uint16_t>(erased_data[u])),
                            tower_alpha);
        }
        if (den == 0u) return false;
        alpha_w[b] = tower_mul(num, tower_inv(den, tower_alpha), tower_alpha);
    }
    for (uint32_t a = 0u; a < ed; ++a) {
        const uint16_t ya = static_cast<uint16_t>(K + surv_parity[a]);
        uint16_t num = k16;
        for (uint32_t b = 0u; b < ed; ++b) {
            num = tower_mul(num, static_cast<uint16_t>(ya ^ static_cast<uint16_t>(erased_data[b])),
                            tower_alpha);
        }
        uint16_t den = ya;
        for (uint32_t v = 0u; v < ed; ++v) {
            if (v == a) continue;
            den = tower_mul(
                den, static_cast<uint16_t>(ya ^ static_cast<uint16_t>(K + surv_parity[v])),
                tower_alpha);
        }
        if (den == 0u) return false;
        beta_w[a] = tower_mul(num, tower_inv(den, tower_alpha), tower_alpha);
    }
    for (uint32_t b = 0u; b < ed; ++b) {
        const uint16_t xb = static_cast<uint16_t>(erased_data[b]);
        const uint16_t ab = alpha_w[b];
        uint16_t* row = inv + static_cast<size_t>(b) * ed;
        for (uint32_t a = 0u; a < ed; ++a) {
            const uint16_t ya = static_cast<uint16_t>(K + surv_parity[a]);
            const uint16_t diff = static_cast<uint16_t>(ya ^ xb);
            if (diff == 0u) return false;
            row[a] = tower_mul(tower_mul(ab, beta_w[a], tower_alpha),
                               tower_inv(diff, tower_alpha), tower_alpha);
        }
    }
    return true;
}

// O(e*K) merged single-pass normalized-Cauchy repair matrix over GF(2^16) tower.
// Verifies all `ed` selected parity rows against `parity_mat` in O(e*K) (zero false positives).
CHEETAH_NOINLINE_NOVEC bool gf65536_build_cauchy_merged_repair(
    uint16_t* merged_mat,
    const uint16_t* parity_mat,
    const uint32_t* erased_data,
    uint32_t ed,
    const uint32_t* surv_data,
    uint32_t sd,
    const uint32_t* surv_parity,
    uint32_t K,
    uint8_t tower_alpha) {
    if (ed == 0u) return true;
    if (!parity_mat || sd + ed != K || K == 0u || K >= 65536u) return false;
    const uint16_t k16 = static_cast<uint16_t>(K);
    const uint16_t inv_k16 = tower_inv(k16, tower_alpha);
    for (uint32_t a = 0u; a < ed; ++a) {
        const uint16_t ya = static_cast<uint16_t>(K + surv_parity[a]);
        const uint16_t row_scale = tower_mul(ya, inv_k16, tower_alpha);
        const uint16_t* prow = parity_mat + static_cast<size_t>(surv_parity[a]) * K;
        for (uint32_t j = 0u; j < K; ++j) {
            const uint16_t j16 = static_cast<uint16_t>(j);
            const uint16_t diff = static_cast<uint16_t>(ya ^ j16);
            if (diff == 0u) return false;
            const uint16_t expected = tower_mul(
                tower_mul(row_scale, static_cast<uint16_t>(k16 ^ j16), tower_alpha),
                tower_inv(diff, tower_alpha), tower_alpha);
            if (prow[j] != expected) return false;
        }
    }
    std::vector<uint16_t> alpha_w(ed);
    std::vector<uint16_t> beta_w(ed);
    std::vector<uint16_t> gamma_w(sd);
    for (uint32_t b = 0u; b < ed; ++b) {
        const uint16_t xb = static_cast<uint16_t>(erased_data[b]);
        uint16_t num = 1u;
        for (uint32_t a = 0u; a < ed; ++a) {
            num = tower_mul(
                num, static_cast<uint16_t>(xb ^ static_cast<uint16_t>(K + surv_parity[a])),
                tower_alpha);
        }
        uint16_t den = static_cast<uint16_t>(k16 ^ xb);
        for (uint32_t u = 0u; u < ed; ++u) {
            if (u == b) continue;
            den = tower_mul(den, static_cast<uint16_t>(xb ^ static_cast<uint16_t>(erased_data[u])),
                            tower_alpha);
        }
        if (den == 0u) return false;
        alpha_w[b] = tower_mul(num, tower_inv(den, tower_alpha), tower_alpha);
    }
    for (uint32_t a = 0u; a < ed; ++a) {
        const uint16_t ya = static_cast<uint16_t>(K + surv_parity[a]);
        uint16_t num = k16;
        for (uint32_t b = 0u; b < ed; ++b) {
            num = tower_mul(num, static_cast<uint16_t>(ya ^ static_cast<uint16_t>(erased_data[b])),
                            tower_alpha);
        }
        uint16_t den = ya;
        for (uint32_t v = 0u; v < ed; ++v) {
            if (v == a) continue;
            den = tower_mul(
                den, static_cast<uint16_t>(ya ^ static_cast<uint16_t>(K + surv_parity[v])),
                tower_alpha);
        }
        if (den == 0u) return false;
        beta_w[a] = tower_mul(num, tower_inv(den, tower_alpha), tower_alpha);
    }
    for (uint32_t c = 0u; c < sd; ++c) {
        const uint16_t z = static_cast<uint16_t>(surv_data[c]);
        uint16_t num = static_cast<uint16_t>(k16 ^ z);
        uint16_t den = 1u;
        for (uint32_t u = 0u; u < ed; ++u) {
            num = tower_mul(num, static_cast<uint16_t>(z ^ static_cast<uint16_t>(erased_data[u])),
                            tower_alpha);
            den = tower_mul(
                den, static_cast<uint16_t>(z ^ static_cast<uint16_t>(K + surv_parity[u])),
                tower_alpha);
        }
        if (den == 0u) return false;
        gamma_w[c] = tower_mul(num, tower_inv(den, tower_alpha), tower_alpha);
    }
    for (uint32_t b = 0u; b < ed; ++b) {
        const uint16_t xb = static_cast<uint16_t>(erased_data[b]);
        const uint16_t ab = alpha_w[b];
        uint16_t* row = merged_mat + static_cast<size_t>(b) * K;
        for (uint32_t c = 0u; c < sd; ++c) {
            const uint16_t z = static_cast<uint16_t>(surv_data[c]);
            const uint16_t diff = static_cast<uint16_t>(xb ^ z);
            if (diff == 0u) return false;
            row[c] = tower_mul(tower_mul(ab, gamma_w[c], tower_alpha),
                               tower_inv(diff, tower_alpha), tower_alpha);
        }
        for (uint32_t a = 0u; a < ed; ++a) {
            const uint16_t ya = static_cast<uint16_t>(K + surv_parity[a]);
            const uint16_t diff = static_cast<uint16_t>(ya ^ xb);
            if (diff == 0u) return false;
            row[sd + a] = tower_mul(tower_mul(ab, beta_w[a], tower_alpha),
                                    tower_inv(diff, tower_alpha), tower_alpha);
        }
    }
    return true;
}

constexpr size_t kPreparedDirectMaxCoeffBytes = size_t{4u} * 1024u * 1024u;

// Zero-allocation Gauss-Jordan inversion over GF(2^8).
// Overwrites `mat` in place; writes inverse into `inv`.
CHEETAH_NOINLINE_NOVEC bool gf256_invert_matrix_ws(
    uint8_t* mat,
    uint8_t* inv,
    uint32_t dim) noexcept {
    std::memset(inv, 0, static_cast<size_t>(dim) * dim);
    for (uint32_t i = 0; i < dim; ++i) {
        inv[static_cast<size_t>(i) * dim + i] = 1u;
    }
    for (uint32_t col = 0; col < dim; ++col) {
        uint32_t pivot = col;
        while (pivot < dim && mat[static_cast<size_t>(pivot) * dim + col] == 0u) {
            ++pivot;
        }
        if (pivot == dim) return false;
        if (pivot != col) {
            uint8_t* r_col = mat + static_cast<size_t>(col) * dim;
            uint8_t* r_piv = mat + static_cast<size_t>(pivot) * dim;
            uint8_t* i_col = inv + static_cast<size_t>(col) * dim;
            uint8_t* i_piv = inv + static_cast<size_t>(pivot) * dim;
            for (uint32_t j = 0; j < dim; ++j) {
                std::swap(r_col[j], r_piv[j]);
                std::swap(i_col[j], i_piv[j]);
            }
        }
        const uint8_t inv_piv = gf256_inv(mat[static_cast<size_t>(col) * dim + col]);
        uint8_t* r_col = mat + static_cast<size_t>(col) * dim;
        uint8_t* i_col = inv + static_cast<size_t>(col) * dim;
        for (uint32_t j = 0; j < dim; ++j) {
            r_col[j] = gf256_mul(r_col[j], inv_piv);
            i_col[j] = gf256_mul(i_col[j], inv_piv);
        }
        for (uint32_t row = 0; row < dim; ++row) {
            if (row == col) continue;
            uint8_t* r_row = mat + static_cast<size_t>(row) * dim;
            const uint8_t factor = r_row[col];
            if (factor == 0u) continue;
            uint8_t* i_row = inv + static_cast<size_t>(row) * dim;
            for (uint32_t j = 0; j < dim; ++j) {
                r_row[j] ^= gf256_mul(factor, r_col[j]);
                i_row[j] ^= gf256_mul(factor, i_col[j]);
            }
        }
    }
    return true;
}

// Zero-allocation Gauss-Jordan inversion over GF(2^16) quadratic tower.
// Overwrites `mat` in place; writes inverse into `inv`.
CHEETAH_NOINLINE_NOVEC bool gf65536_invert_matrix_ws(
    uint16_t* mat,
    uint16_t* inv,
    uint32_t dim,
    uint8_t alpha) noexcept {
    std::memset(inv, 0, static_cast<size_t>(dim) * dim * sizeof(uint16_t));
    for (uint32_t i = 0; i < dim; ++i) {
        inv[static_cast<size_t>(i) * dim + i] = 1u;
    }
    for (uint32_t col = 0; col < dim; ++col) {
        uint32_t pivot = col;
        while (pivot < dim && mat[static_cast<size_t>(pivot) * dim + col] == 0u) {
            ++pivot;
        }
        if (pivot == dim) return false;
        if (pivot != col) {
            uint16_t* r_col = mat + static_cast<size_t>(col) * dim;
            uint16_t* r_piv = mat + static_cast<size_t>(pivot) * dim;
            uint16_t* i_col = inv + static_cast<size_t>(col) * dim;
            uint16_t* i_piv = inv + static_cast<size_t>(pivot) * dim;
            for (uint32_t j = 0; j < dim; ++j) {
                std::swap(r_col[j], r_piv[j]);
                std::swap(i_col[j], i_piv[j]);
            }
        }
        const uint16_t inv_piv = tower_inv(mat[static_cast<size_t>(col) * dim + col], alpha);
        uint16_t* r_col = mat + static_cast<size_t>(col) * dim;
        uint16_t* i_col = inv + static_cast<size_t>(col) * dim;
        for (uint32_t j = 0; j < dim; ++j) {
            r_col[j] = tower_mul(r_col[j], inv_piv, alpha);
            i_col[j] = tower_mul(i_col[j], inv_piv, alpha);
        }
        for (uint32_t row = 0; row < dim; ++row) {
            if (row == col) continue;
            uint16_t* r_row = mat + static_cast<size_t>(row) * dim;
            const uint16_t factor = r_row[col];
            if (factor == 0u) continue;
            uint16_t* i_row = inv + static_cast<size_t>(row) * dim;
            for (uint32_t j = 0; j < dim; ++j) {
                r_row[j] ^= tower_mul(factor, r_col[j], alpha);
                i_row[j] ^= tower_mul(factor, i_col[j], alpha);
            }
        }
    }
    return true;
}

constexpr size_t kDefaultChunkBytes = 4096;
constexpr uint32_t kSourceBatch = 32;

struct alignas(64) CacheLine64 {
    uint8_t bytes[64];
};

inline bool is_aligned64_ptr(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & size_t{63u}) == 0u;
}

inline uint32_t clamp_chunk_bytes(size_t req) noexcept {
    constexpr size_t kMaxChunkBytes = size_t{0xFFFFFFC0u};
    size_t c = (req == 0u) ? kDefaultChunkBytes : req;
    if (c >= kMaxChunkBytes) return static_cast<uint32_t>(kMaxChunkBytes);
    c = (c + 63u) & ~size_t(63u);
    return static_cast<uint32_t>(std::max<size_t>(64u, c));
}

constexpr uint32_t kDirectGF16VerifyStackMaxK = 1024u;

// Compute active Direct worker count strictly in uint64_t (>= 64 KiB work/thread,
// accounting for total stripe bytes `(K + num_dst) * S` and row passes so cold Direct
// stripes scale cleanly across CCDs; capped to one CCD when work < 768 KiB; never wraps).
inline uint32_t compute_direct_active_threads(uint32_t K,
                                              size_t shard_bytes,
                                              PinnedThreadPool* pool,
                                              uint32_t num_dst = 1u) noexcept {
    if (!pool || pool->num_threads() <= 1u) return 1u;
    const uint32_t pool_t = pool->num_threads();
    const uint64_t k_sz = std::max<uint64_t>(uint64_t{1u}, static_cast<uint64_t>(K));
    const uint64_t m_sz = std::max<uint64_t>(uint64_t{1u}, static_cast<uint64_t>(num_dst));
    const uint64_t s64 = static_cast<uint64_t>(shard_bytes);
    auto sat_mul = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        return (a != 0ull && b > std::numeric_limits<uint64_t>::max() / a)
                   ? std::numeric_limits<uint64_t>::max()
                   : (a * b);
    };
    const uint64_t total_work_bytes = sat_mul(k_sz + m_sz, s64);
    uint64_t max_useful = std::max<uint64_t>(uint64_t{1u}, total_work_bytes / (uint64_t{64u} * 1024u));
    const uint32_t ccd0_team = pool->thread_context(0u).ccd_team_size;
    if (total_work_bytes < (uint64_t{768u} * 1024u) && ccd0_team > 0u &&
        max_useful > static_cast<uint64_t>(ccd0_team)) {
        max_useful = static_cast<uint64_t>(ccd0_team);
    }
    return static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(pool_t), max_useful));
}

template <typename Fn>
CHEETAH_NOINLINE void r0_invoke_1t_range(const Fn& fn, size_t a, size_t b) {
    fn(a, b);
}

template <typename Fn>
CHEETAH_NOINLINE void r0_invoke_1t_matmul(const Fn& fn, uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
    fn(r0, rcnt, off, len);
}

template <typename Fn>
CHEETAH_NOINLINE void dispatch_subset_chunks(PinnedThreadPool* pool,
                                             uint32_t active_t,
                                             size_t total_chunks,
                                             Fn&& fn) {
    if (total_chunks == 0u) return;
    if (!pool || active_t <= 1u || total_chunks <= 1u) {
        r0_invoke_1t_range(fn, size_t{0}, total_chunks);
        return;
    }
    const Fn* fn_ptr = &fn;
    if (!pool->dispatch_subset_chunks(
            total_chunks, active_t, [fn_ptr](uint32_t, size_t sb, size_t se) noexcept {
                if (sb < se) (*fn_ptr)(sb, se);
            })) {
        r0_invoke_1t_range(fn, size_t{0}, total_chunks);
    }
}

template <typename Fn>
void run_stripe_parallel_active(uint32_t active_t, size_t shard_bytes, PinnedThreadPool* pool, Fn&& fn) {
    if (shard_bytes == 0) {
        return;
    }
    if (!pool || active_t <= 1u) [[likely]] {
        r0_invoke_1t_range(fn, size_t{0}, shard_bytes);
        return;
    }
    const unsigned unit_shift = (shard_bytes >= size_t{1048576u})
                                    ? 12u
                                    : ((shard_bytes >= size_t{65536u}) ? 9u : 6u);
    const size_t unit_bytes = size_t{1u} << unit_shift;
    const size_t num_units = (shard_bytes + unit_bytes - size_t{1u}) >> unit_shift;
    if (num_units <= 1u) {
        r0_invoke_1t_range(fn, size_t{0}, shard_bytes);
        return;
    }
    struct StripeLoopCtx {
        const Fn* fn;
        size_t shard_bytes;
        unsigned unit_shift;
    };
    const StripeLoopCtx lctx{&fn, shard_bytes, unit_shift};
    const StripeLoopCtx* lp = &lctx;
    dispatch_subset_chunks(pool, active_t, num_units, [lp](size_t sb, size_t se) {
        const size_t off = sb << lp->unit_shift;
        const size_t end = std::min(lp->shard_bytes, se << lp->unit_shift);
        if (off < end) (*lp->fn)(off, end - off);
    });
}

template <typename Fn>
void run_stripe_parallel(uint32_t K, size_t shard_bytes, PinnedThreadPool* pool, Fn&& fn, uint32_t num_dst = 1u) {
    const uint32_t active_t = compute_direct_active_threads(K, shard_bytes, pool, num_dst);
    run_stripe_parallel_active(active_t, shard_bytes, pool, std::forward<Fn>(fn));
}

// Decouples thread partitioning (4 KiB page-grouped chunks on S >= 64 KiB, 64B cache-line stripes
// below, plus 2D row-tile x chunk splitting when num_units < active_t && num_dst > 1) from inner
// L1d source tiling `cb`. Every task owns strictly distinct (dst_row, chunk) lines -> 0 false sharing!
template <typename Fn>
void run_matmul_2d_parallel_active(uint32_t active_t,
                                   uint32_t num_dst,
                                   size_t tile_bytes,
                                   PinnedThreadPool* pool,
                                   Fn&& fn) {
    if (num_dst == 0 || tile_bytes == 0) {
        return;
    }
    if (!pool || active_t <= 1u) [[likely]] {
        r0_invoke_1t_matmul(fn, uint32_t{0}, num_dst, size_t{0}, tile_bytes);
        return;
    }
    const size_t nt = static_cast<size_t>(std::min<uint32_t>(active_t, pool->num_threads()));
    if (nt <= 1u) {
        r0_invoke_1t_matmul(fn, uint32_t{0}, num_dst, size_t{0}, tile_bytes);
        return;
    }
    const unsigned unit_shift = (tile_bytes >= size_t{1048576u})
                                    ? 12u
                                    : ((tile_bytes >= size_t{65536u}) ? 9u : 6u);
    const size_t unit_bytes = size_t{1u} << unit_shift;
    const size_t num_units = (tile_bytes + unit_bytes - size_t{1u}) >> unit_shift;
    if (num_units <= 1u && num_dst <= 1u) {
        r0_invoke_1t_matmul(fn, uint32_t{0}, num_dst, size_t{0}, tile_bytes);
        return;
    }
    struct MatmulLoopCtx {
        const Fn* fn;
        size_t tile_bytes;
        size_t num_units;
        uint32_t num_dst;
        uint32_t want_row_tiles;
        unsigned unit_shift;
    };
    if (num_units >= nt || num_dst == 1u) {
        const MatmulLoopCtx mctx{&fn, tile_bytes, num_units, num_dst, 1u, unit_shift};
        const MatmulLoopCtx* mp = &mctx;
        dispatch_subset_chunks(pool, static_cast<uint32_t>(nt), num_units,
                               [mp](size_t sb, size_t se) {
            const size_t off = sb << mp->unit_shift;
            const size_t end = std::min(mp->tile_bytes, se << mp->unit_shift);
            if (off < end) (*mp->fn)(uint32_t{0}, mp->num_dst, off, end - off);
        });
        return;
    }
    const uint32_t want_row_tiles =
        std::min<uint32_t>(num_dst, static_cast<uint32_t>((nt + num_units - 1u) / num_units));
    const size_t total_tasks = static_cast<size_t>(want_row_tiles) * num_units;
    const MatmulLoopCtx mctx{&fn, tile_bytes, num_units, num_dst, want_row_tiles, unit_shift};
    const MatmulLoopCtx* mp = &mctx;
    dispatch_subset_chunks(pool, static_cast<uint32_t>(nt), total_tasks,
                           [mp](size_t tb, size_t te) {
        size_t cur = tb;
        while (cur < te) {
            const uint32_t rt = static_cast<uint32_t>(cur / mp->num_units);
            const size_t s0 = cur % mp->num_units;
            const size_t row_end_task = std::min(te, static_cast<size_t>(rt + 1u) * mp->num_units);
            const size_t s1 = s0 + (row_end_task - cur);
            const uint32_t r0 = (mp->num_dst * rt) / mp->want_row_tiles;
            const uint32_t r1 = (mp->num_dst * (rt + 1u)) / mp->want_row_tiles;
            const size_t off = s0 << mp->unit_shift;
            const size_t end = std::min(mp->tile_bytes, s1 << mp->unit_shift);
            if (r0 < r1 && off < end) {
                (*mp->fn)(r0, r1 - r0, off, end - off);
            }
            cur = row_end_task;
        }
    });
}

template <typename Fn>
void run_matmul_2d_parallel(uint32_t K,
                            uint32_t num_dst,
                            size_t shard_bytes,
                            PinnedThreadPool* pool,
                            Fn&& fn) {
    const uint32_t active_t = compute_direct_active_threads(K, shard_bytes, pool, num_dst);
    run_matmul_2d_parallel_active(active_t, num_dst, shard_bytes, pool, std::forward<Fn>(fn));
}

struct DirectGF256Scratch {
    uint32_t* erased_data = nullptr;
    uint32_t* surv_data = nullptr;
    uint32_t* erased_parity = nullptr;
    uint32_t* surv_parity = nullptr;
    const uint8_t** srcs_buf = nullptr;
    uint8_t* coefs_buf = nullptr;
    uint8_t* b_mat = nullptr;
    uint8_t* b_inv = nullptr;
    uint8_t* syn_mat = nullptr;
    uint8_t** dst_ptrs = nullptr;
    uint8_t** syn_wptrs = nullptr;
    const uint8_t** syn_rptrs = nullptr;
    const uint8_t** shifted_srcs = nullptr;
    uint8_t** shifted_dsts = nullptr;
    uint8_t* syn_buf = nullptr;
    size_t syn_tile = 0u;
    bool has_syn_buf = false;
};

DirectGF256Scratch layout_direct_gf256_ws(CheckedWorkspaceLayout& lay,
                                          size_t K,
                                          size_t M,
                                          size_t chunk_bytes,
                                          size_t shard_bytes) noexcept {
    DirectGF256Scratch s{};
    if (M == 0u) return s;
    const size_t max_ed = std::min(K, M);
    s.erased_data = lay.alloc_array<uint32_t>(max_ed);
    s.surv_data = lay.alloc_array<uint32_t>(K);
    s.erased_parity = lay.alloc_array<uint32_t>(M);
    s.surv_parity = lay.alloc_array<uint32_t>(M);
    s.srcs_buf = lay.alloc_array<const uint8_t*>(K);
    s.coefs_buf = lay.alloc_array<uint8_t>(K);
    if (M >= 3u) {
        s.b_mat = lay.alloc_matrix<uint8_t>(max_ed, max_ed);
        s.b_inv = lay.alloc_matrix<uint8_t>(max_ed, max_ed);
        s.syn_mat = lay.alloc_matrix<uint8_t>(M, K);
        s.dst_ptrs = lay.alloc_array<uint8_t*>(M);
        s.syn_wptrs = lay.alloc_array<uint8_t*>(max_ed);
        s.syn_rptrs = lay.alloc_array<const uint8_t*>(max_ed);
        s.shifted_srcs = lay.alloc_array<const uint8_t*>(K);
        s.shifted_dsts = lay.alloc_array<uint8_t*>(max_ed);
        // Monotone high-water reservation: separate reservation from runtime two-phase use
        // so workspace_bytes(S1) <= workspace_bytes(S2) for all S1 <= S2 (plateaus at base_tile).
        s.has_syn_buf = (shard_bytes > 0u);
        if (s.has_syn_buf) {
            const size_t base_tile = std::max<size_t>(chunk_bytes, size_t{4096u});
            s.syn_tile = std::min<size_t>(direct_phys_bytes64(shard_bytes), base_tile);
            s.syn_buf = lay.alloc_matrix<uint8_t>(max_ed, s.syn_tile);
        }
    }
    return s;
}

struct DirectGF65536Scratch {
    uint32_t* erased_data = nullptr;
    uint32_t* surv_data = nullptr;
    uint32_t* erased_parity = nullptr;
    uint32_t* surv_parity = nullptr;
    const uint8_t** srcs_buf = nullptr;
    uint16_t* b_mat = nullptr;
    uint16_t* b_inv = nullptr;
    uint16_t* syn_mat = nullptr;
    uint8_t** dst_ptrs = nullptr;
    uint8_t** syn_wptrs = nullptr;
    const uint8_t** syn_rptrs = nullptr;
    const uint8_t** shifted_srcs = nullptr;
    uint8_t** shifted_dsts = nullptr;
    uint8_t* syn_buf = nullptr;
    size_t syn_tile = 0u;
    bool has_syn_buf = false;
};

DirectGF65536Scratch layout_direct_gf65536_ws(CheckedWorkspaceLayout& lay,
                                              size_t K,
                                              size_t M,
                                              size_t chunk_bytes,
                                              size_t shard_bytes) noexcept {
    DirectGF65536Scratch s{};
    if (M == 0u) return s;
    const size_t max_ed = std::min(K, M);
    s.erased_data = lay.alloc_array<uint32_t>(max_ed);
    s.surv_data = lay.alloc_array<uint32_t>(K);
    s.erased_parity = lay.alloc_array<uint32_t>(M);
    s.surv_parity = lay.alloc_array<uint32_t>(M);
    s.srcs_buf = lay.alloc_array<const uint8_t*>(K);
    if (M >= 2u) {
        s.b_mat = lay.alloc_matrix<uint16_t>(max_ed, max_ed);
        s.b_inv = lay.alloc_matrix<uint16_t>(max_ed, max_ed);
        s.syn_mat = lay.alloc_matrix<uint16_t>(M, K);
        s.dst_ptrs = lay.alloc_array<uint8_t*>(M);
        s.syn_wptrs = lay.alloc_array<uint8_t*>(max_ed);
        s.syn_rptrs = lay.alloc_array<const uint8_t*>(max_ed);
        s.shifted_srcs = lay.alloc_array<const uint8_t*>(K);
        s.shifted_dsts = lay.alloc_array<uint8_t*>(max_ed);
        // Monotone high-water reservation: separate reservation from runtime two-phase use
        // so workspace_bytes(S1) <= workspace_bytes(S2) for all S1 <= S2 (plateaus at base_tile).
        s.has_syn_buf = (shard_bytes > 0u);
        if (s.has_syn_buf) {
            const size_t base_tile = std::max<size_t>(chunk_bytes, size_t{4096u});
            s.syn_tile = std::min<size_t>(direct_phys_bytes64(shard_bytes), base_tile);
            s.syn_buf = lay.alloc_matrix<uint8_t>(max_ed, s.syn_tile);
        }
    }
    return s;
}

}  // namespace

// ============================================================================
// Public Kernel Functions
// ============================================================================

#if !defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
void regime0_copy_shard_avx2(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    copy_shard_avx2(dst, src, bytes);
}

void regime0_raid5_xor_avx2(uint8_t* dst,
                            const uint8_t* const* srcs,
                            uint32_t num_src,
                            size_t bytes) noexcept {
    if (bytes == 0) {
        return;
    }
    if (num_src == 0) {
        std::memset(dst, 0, bytes);
        return;
    }
    if (num_src == 1) {
        regime0_copy_shard_avx2(dst, srcs[0], bytes);
        return;
    }
    for (size_t off = 0; off < bytes; off += kDefaultChunkBytes) {
        const size_t len = std::min(kDefaultChunkBytes, bytes - off);
        for (uint32_t jb = 0; jb < num_src; jb += kSourceBatch) {
            const uint32_t jcnt = std::min(kSourceBatch, num_src - jb);
            raid5_xor_stripe(dst, srcs + jb, jcnt, off, len, jb == 0);
        }
    }
}

void regime0_raid6_pq_gfni(uint8_t* dst_p,
                           uint8_t* dst_q,
                           const uint8_t* const* srcs,
                           const uint8_t* coefs_q,
                           uint32_t num_src,
                           size_t bytes) noexcept {
    if (bytes == 0) {
        return;
    }
    for (size_t off = 0; off < bytes; off += kDefaultChunkBytes) {
        const size_t len = std::min(kDefaultChunkBytes, bytes - off);
        for (uint32_t jb = 0; jb < num_src; jb += kSourceBatch) {
            const uint32_t jcnt = std::min(kSourceBatch, num_src - jb);
            raid6_pq_stripe(dst_p, dst_q, srcs + jb, coefs_q + jb, jcnt, off, len, jb == 0);
        }
    }
}

void regime0_matmul_gf256_gfni(uint8_t* const* dsts,
                               uint32_t num_dst,
                               const uint8_t* const* srcs,
                               uint32_t num_src,
                               const uint8_t* row_major_mat,
                               size_t bytes,
                               size_t chunk_bytes) noexcept {
    gf256_matmul_dispatch_range(dsts, num_dst, srcs, num_src, row_major_mat, 0, bytes,
                                clamp_chunk_bytes(chunk_bytes));
}

void regime0_matmul_gf65536_gfni(uint8_t* const* dsts,
                                 uint32_t num_dst,
                                 const uint8_t* const* srcs,
                                 uint32_t num_src,
                                 const uint16_t* row_major_mat,
                                 uint8_t alpha,
                                 size_t bytes,
                                 bool planar_altmap,
                                 size_t chunk_bytes) noexcept {
    gf65536_matmul_dispatch_range(dsts, num_dst, srcs, num_src, row_major_mat, alpha, 0, bytes,
                                  planar_altmap, clamp_chunk_bytes(chunk_bytes));
}
#endif  // !defined(CHEETAH_INSTANTIATE_AVX512_GFNI)

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
namespace avx512_backend {
#endif

struct Regime0RepairAccess {
    static const RepairPlanVtable vtable_gf256;
    static const RepairPlanVtable vtable_gf65536;

    static size_t workspace_bytes_gf256(const IErasureCodec* codec,
                                        const void* ctx,
                                        const PreparedRepairPlan& plan,
                                        size_t shard_bytes) noexcept;
    static CodecStatus prepare_gf256(const IErasureCodec* codec,
                                     const void* ctx,
                                     const uint8_t* erased_mask,
                                     DecodeMode mode,
                                     PreparedRepairPlan& out_plan);
    static CodecStatus execute_gf256(const IErasureCodec* codec,
                                     const void* ctx,
                                     const PreparedRepairPlan& plan,
                                     uint8_t* const* shards,
                                     size_t shard_bytes,
                                     CodecWorkspace& workspace,
                                     PinnedThreadPool* pool);

    static size_t workspace_bytes_gf65536(const IErasureCodec* codec,
                                          const void* ctx,
                                          const PreparedRepairPlan& plan,
                                          size_t shard_bytes) noexcept;
    static CodecStatus prepare_gf65536(const IErasureCodec* codec,
                                       const void* ctx,
                                       const uint8_t* erased_mask,
                                       DecodeMode mode,
                                       PreparedRepairPlan& out_plan);
    static CodecStatus execute_gf65536(const IErasureCodec* codec,
                                       const void* ctx,
                                       const PreparedRepairPlan& plan,
                                       uint8_t* const* shards,
                                       size_t shard_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool);
    static CodecStatus execute_gf256_par(const Regime0DirectGF256* self,
                                         const void* pay_ptr,
                                         const PreparedRepairPlan& plan,
                                         uint8_t* const* shards,
                                         size_t shard_bytes,
                                         PinnedThreadPool* pool);
    static CodecStatus execute_gf65536_par(const Regime0DirectGF65536* self,
                                           const void* pay_ptr,
                                           const PreparedRepairPlan& plan,
                                           uint8_t* const* shards,
                                           size_t shard_bytes,
                                           PinnedThreadPool* pool);
};

// ============================================================================
// Regime0DirectGF256 Implementation
// ============================================================================

Regime0DirectGF256::Regime0DirectGF256(uint32_t N,
                                       uint32_t K,
                                       uint32_t chunk_bytes,
                                       std::vector<uint8_t> custom_eval_points) {
    if (N == 0 || K == 0 || K > N || N > 256) {
        { valid_ = false; return; }
    }
    const uint32_t M = N - K;
    cfg_.family = CodecFamily::Regime0_AffineGFNI;
    cfg_.N = N;
    cfg_.K = K;
    cfg_.M = M;
    cfg_.symbol_bits = 8;
    cfg_.stage_radices[0] = StageRadix::DirectMatrix;
    cfg_.num_stages = 1;
    cfg_.chunk_bytes = static_cast<uint32_t>(clamp_chunk_bytes(chunk_bytes));
    {
        const auto topo = discover_topology();
        hw_l3_bytes_per_ccd_ =
            (topo.caches.l3_bytes_per_ccd >= (1ULL << 20))
                ? topo.caches.l3_bytes_per_ccd
                : (size_t{32u} * 1024u * 1024u);
    }
    cfg_.use_planar_layout = false;
    cfg_.basis.field_bits = 8;

    if (!custom_eval_points.empty()) {
        valid_ = false;
        return;
    }

    if (!parity_mat_.try_assign(static_cast<size_t>(M) * K, uint8_t{0})) {
        oom_ = true;
        valid_ = false;
        return;
    }
    if (M == 0) {
        set_repair_plan_vtable(&Regime0RepairAccess::vtable_gf256, nullptr);
        return;
    }

    // Cache geometry-invariant workspace prefix so workspace_bytes(shard_bytes) runs inline
    // with exact overflow and byte-count parity with layout_direct_gf256_ws.
    {
        CheckedWorkspaceLayout ws_lay;
        (void)layout_direct_gf256_ws(ws_lay, cfg_.K, cfg_.M, cfg_.chunk_bytes, size_t{0u});
        ws_prefix_bytes_ = ws_lay.total_bytes();
        ws_max_ed_ = std::min<size_t>(cfg_.K, cfg_.M);
        ws_base_tile_ = std::max<size_t>(cfg_.chunk_bytes, size_t{4096u});
    }

    if (M == 1) {
        is_raid5_fastpath_ = true;
        row0_ones_ = true;
        col0_ones_ = true;
        std::fill(parity_mat_.begin(), parity_mat_.end(), uint8_t{1});
        set_repair_plan_vtable(&Regime0RepairAccess::vtable_gf256, nullptr);
        return;
    }

    if (M == 2) {
        // RAID-6: P = XOR_j D_j, Q = XOR_j g^j * D_j (g = 0x02 has order 255 >= K <= 254).
        if (!raid6_q_coefs_.try_resize(K)) {
            oom_ = true;
            valid_ = false;
            return;
        }
        is_raid6_fastpath_ = true;
        row0_ones_ = true;
        col0_ones_ = true;
        for (uint32_t j = 0; j < K; ++j) {
            const uint8_t gj = kGF256Tables.exp_table[j];
            raid6_q_coefs_[j] = gj;
            parity_mat_[j] = 1;
            parity_mat_[K + j] = gj;
        }
        set_repair_plan_vtable(&Regime0RepairAccess::vtable_gf256, nullptr);
        return;
    }

    // Row-0 & Col-0 All-Ones Normalized Cauchy matrix:
    //   C'[r, j] = ((K + r) / K) * (K ^ j) / ((K + r) ^ j)
    // Exact MDS (diagonal scaling of Cauchy) with C'[0, j] == 1 and C'[r, 0] == 1.
    // Filled via a tiny no-vectorize helper so setup never spills YMM registers.
    auto fill_cauchy = [&]() CHEETAH_NOINLINE_NOVEC {
        const uint8_t k8 = static_cast<uint8_t>(K);
        const uint8_t inv_k8 = gf256_inv(k8);
        for (uint32_t r = 0; r < M; ++r) {
            const uint8_t xr = static_cast<uint8_t>(K + r);
            const uint8_t row_scale = gf256_mul(xr, inv_k8);
            for (uint32_t j = 0; j < K; ++j) {
                const uint8_t yj = static_cast<uint8_t>(j);
                const uint8_t num = gf256_mul(row_scale, static_cast<uint8_t>(k8 ^ yj));
                const uint8_t inv_den = gf256_inv(static_cast<uint8_t>(xr ^ yj));
                parity_mat_[static_cast<size_t>(r) * K + j] = gf256_mul(num, inv_den);
            }
        }
    };
    fill_cauchy();
    row0_ones_ = direct_row0_all_ones_u8(parity_mat_, cfg_.K, cfg_.M);
    col0_ones_ = direct_col0_all_ones_u8(parity_mat_, cfg_.K, cfg_.M);
    is_norm_cauchy_ = direct_is_normalized_cauchy_u8(
        parity_mat_, cfg_.K, cfg_.M, is_raid5_fastpath_, is_raid6_fastpath_);

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
    const bool single_tile_m = (M >= 1u && M <= 8u);
#else
    const bool single_tile_m = (M >= 1u && M <= 4u) || (M == 8u);
#endif
    if (single_tile_m && K <= 32u) {
        for (uint32_t j = 0u; j < K; ++j) {
            for (uint32_t r = 0u; r < M; ++r) {
                col_parity_mat_[static_cast<size_t>(j) * M + r] =
                    parity_mat_[static_cast<size_t>(r) * K + j];
            }
        }
        has_col_parity_mat_ = true;
    }
    set_repair_plan_vtable(&Regime0RepairAccess::vtable_gf256, nullptr);
}

size_t Regime0DirectGF256::workspace_bytes(size_t shard_bytes) const noexcept {
    if (cfg_.M == 0u || shard_bytes == 0u) return 0u;
    if (cfg_.M < 3u) return ws_prefix_bytes_;
    if (ws_prefix_bytes_ == kWorkspaceOverflow) [[unlikely]] return kWorkspaceOverflow;
    const size_t syn_tile = std::min<size_t>(direct_phys_bytes64(shard_bytes), ws_base_tile_);
    size_t syn_bytes = 0u;
    size_t syn_aligned = 0u;
    size_t total = 0u;
    if (!checked_mul_sz(ws_max_ed_, syn_tile, syn_bytes) ||
        !checked_align64_sz(syn_bytes, syn_aligned) ||
        !checked_add_sz(ws_prefix_bytes_, syn_aligned, total)) {
        return kWorkspaceOverflow;
    }
    return total;
}

size_t Regime0DirectGF256::verify_workspace_bytes(size_t /*shard_bytes*/) const noexcept {
    // 100% stack-resident across all M (K <= 256): 0B external workspace!
    return 0u;
}

CodecStatus Regime0DirectGF256::encode(const uint8_t* const* data_shards,
                                       uint8_t* const* parity_shards,
                                       size_t shard_bytes,
                                       CodecWorkspace& /*workspace*/,
                                       PinnedThreadPool* pool) const {
    if (!valid_) return CodecStatus::InvalidArguments;
    if (cfg_.M == 0 || shard_bytes == 0) {
        return CodecStatus::Ok;
    }
    if (!data_shards || !parity_shards) {
        return CodecStatus::InvalidArguments;
    }
    for (uint32_t j = 0; j < cfg_.K; ++j) {
        if (!data_shards[j]) return CodecStatus::InvalidArguments;
    }
    for (uint32_t r = 0; r < cfg_.M; ++r) {
        if (!parity_shards[r]) return CodecStatus::InvalidArguments;
    }

    const size_t cb = cfg_.chunk_bytes;
    [[maybe_unused]] const bool use_nt_force = r0_should_use_nt_force_only(shard_bytes, cfg_.nt_policy);
    if (is_raid5_fastpath_) {
        const bool use_nt_r5 = r0_should_use_nt_single_pass(
            cfg_.K, shard_bytes, hw_l3_bytes_per_ccd_, pool, cfg_.nt_policy, kSourceBatch);
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0; jb < cfg_.K; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                    raid5_xor_stripe(parity_shards[0], data_shards + jb, jcnt, off + sub, slen,
                                     jb == 0, use_nt_r5 && (jb + jcnt == cfg_.K));
                }
            }
        });
        return CodecStatus::Ok;
    }

    if (is_raid6_fastpath_) {
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0; jb < cfg_.K; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                    raid6_pq_stripe(parity_shards[0], parity_shards[1], data_shards + jb,
                                    raid6_q_coefs_.data() + jb, jcnt, off + sub, slen, jb == 0,
                                    use_nt_force && (jb + jcnt == cfg_.K));
                }
            }
        }, /*num_dst=*/2u);
        return CodecStatus::Ok;
    }
    const bool use_nt =
        r0_should_use_nt(cfg_.N, shard_bytes, hw_l3_bytes_per_ccd_, pool, cfg_.nt_policy);
    if (pool == nullptr || pool->num_threads() <= 1u) [[likely]] {
        if (has_col_parity_mat_ && !use_nt && shard_bytes <= size_t{4096u}) [[likely]] {
            gf256_encode_1pass_pretransposed(
                parity_shards, cfg_.M, data_shards, cfg_.K, col_parity_mat_,
                size_t{0}, shard_bytes, row0_ones_, col0_ones_);
            return CodecStatus::Ok;
        }
        gf256_matmul_dispatch_range(
            parity_shards, cfg_.M, data_shards, cfg_.K, parity_mat_.data(),
            size_t{0}, shard_bytes, cb, row0_ones_, col0_ones_, use_nt);
        return CodecStatus::Ok;
    }
    run_matmul_2d_parallel(cfg_.K, cfg_.M, shard_bytes, pool,
                           [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                               if (has_col_parity_mat_ && !use_nt && r0 == 0u && rcnt == cfg_.M &&
                                   len <= size_t{4096u}) {
                                   gf256_encode_1pass_pretransposed(
                                       parity_shards, cfg_.M, data_shards, cfg_.K, col_parity_mat_,
                                       off, len, row0_ones_, col0_ones_);
                                   return;
                               }
                               gf256_matmul_dispatch_range(
                                   parity_shards + r0, rcnt, data_shards, cfg_.K,
                                   parity_mat_.data() + static_cast<size_t>(r0) * cfg_.K, off, len,
                                   cb, /*row0_is_ones=*/(r0 == 0u && row0_ones_),
                                   /*col0_is_ones=*/col0_ones_,
                                   /*nt_store=*/use_nt);
                           });
    return CodecStatus::Ok;
}

CodecStatus Regime0DirectGF256::encode_prevalidated(const uint8_t* const* data_u8,
                                                    const void* const* /*data_vp*/,
                                                    uint8_t* const* par_u8,
                                                    void* const* /*par_vp*/,
                                                    size_t shard_bytes,
                                                    CodecWorkspace& /*workspace*/,
                                                    PinnedThreadPool* pool) const {
    if (!valid_) return CodecStatus::InvalidArguments;
    if (!data_u8 || !par_u8) {
        return CodecStatus::UnsupportedConfig;
    }
    if (cfg_.M == 0u || shard_bytes == 0u) {
        return CodecStatus::Ok;
    }
    const size_t cb = cfg_.chunk_bytes;
    [[maybe_unused]] const bool use_nt_force = r0_should_use_nt_force_only(shard_bytes, cfg_.nt_policy);
    if (is_raid5_fastpath_) {
        const bool use_nt_r5 = r0_should_use_nt_single_pass(
            cfg_.K, shard_bytes, hw_l3_bytes_per_ccd_, pool, cfg_.nt_policy, kSourceBatch);
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0; jb < cfg_.K; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                    raid5_xor_stripe(par_u8[0], data_u8 + jb, jcnt, off + sub, slen, jb == 0,
                                     use_nt_r5 && (jb + jcnt == cfg_.K));
                }
            }
        });
        return CodecStatus::Ok;
    }
    if (is_raid6_fastpath_) {
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0; jb < cfg_.K; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                    raid6_pq_stripe(par_u8[0], par_u8[1], data_u8 + jb,
                                    raid6_q_coefs_.data() + jb, jcnt, off + sub, slen, jb == 0,
                                    use_nt_force && (jb + jcnt == cfg_.K));
                }
            }
        }, /*num_dst=*/2u);
        return CodecStatus::Ok;
    }
    const bool use_nt =
        r0_should_use_nt(cfg_.N, shard_bytes, hw_l3_bytes_per_ccd_, pool, cfg_.nt_policy);
    if (pool == nullptr || pool->num_threads() <= 1u) [[likely]] {
        if (has_col_parity_mat_ && !use_nt && shard_bytes <= size_t{4096u}) [[likely]] {
            gf256_encode_1pass_pretransposed(
                par_u8, cfg_.M, data_u8, cfg_.K, col_parity_mat_,
                size_t{0}, shard_bytes, row0_ones_, col0_ones_);
            return CodecStatus::Ok;
        }
        gf256_matmul_dispatch_range(
            par_u8, cfg_.M, data_u8, cfg_.K, parity_mat_.data(),
            size_t{0}, shard_bytes, cb, row0_ones_, col0_ones_, use_nt);
        return CodecStatus::Ok;
    }
    run_matmul_2d_parallel(cfg_.K, cfg_.M, shard_bytes, pool,
                           [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                               if (has_col_parity_mat_ && !use_nt && r0 == 0u && rcnt == cfg_.M &&
                                   len <= size_t{4096u}) {
                                   gf256_encode_1pass_pretransposed(
                                       par_u8, cfg_.M, data_u8, cfg_.K, col_parity_mat_,
                                       off, len, row0_ones_, col0_ones_);
                                   return;
                               }
                               gf256_matmul_dispatch_range(
                                   par_u8 + r0, rcnt, data_u8, cfg_.K,
                                   parity_mat_.data() + static_cast<size_t>(r0) * cfg_.K, off, len,
                                   cb, /*row0_is_ones=*/(r0 == 0u && row0_ones_),
                                   /*col0_is_ones=*/col0_ones_,
                                   /*nt_store=*/use_nt);
                           });
    return CodecStatus::Ok;
}

CodecStatus Regime0DirectGF256::decode(uint8_t* const* shards,
                                       const uint8_t* erased_mask,
                                       size_t shard_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool,
                                       DecodeMode mode) const {
    if ((pool == nullptr || pool->num_threads() <= 1u) &&
        valid_ && shards && erased_mask &&
        cfg_.N <= 32u && cfg_.M >= 3u && cfg_.M <= 8u &&
        !is_raid5_fastpath_ && !is_raid6_fastpath_ &&
        (mode == DecodeMode::RecoverDataOnly || mode == DecodeMode::RecoverAllErased)) [[likely]] {
        const size_t req_ws = Regime0DirectGF256::workspace_bytes(shard_bytes);
        if (req_ws != kWorkspaceOverflow && workspace.capacity_bytes() >= req_ws &&
            (req_ws == 0u || (workspace.data() && is_aligned64_ptr(workspace.data())))) [[likely]] {
            const bool recover_all = (mode == DecodeMode::RecoverAllErased);
            uint32_t erased_data[8];
            uint32_t surv_data[32];
            uint32_t surv_parity[8];
            uint32_t ed = 0u, sd = 0u, ep = 0u, sp = 0u;
            for (uint32_t i = 0u; i < cfg_.K; ++i) {
                if (!shards[i]) return CodecStatus::InvalidArguments;
                if (erased_mask[i] != 0u) {
                    if (ed >= cfg_.M) {
                        return exec_repair_main(shards, erased_mask, shard_bytes, workspace, pool, mode);
                    }
                    erased_data[ed++] = i;
                } else {
                    surv_data[sd++] = i;
                }
            }
            for (uint32_t r = 0u; r < cfg_.M; ++r) {
                const uint32_t idx = cfg_.K + r;
                if (erased_mask[idx] != 0u) {
                    if (ed + ep >= cfg_.M) {
                        return exec_repair_main(shards, erased_mask, shard_bytes, workspace, pool, mode);
                    }
                    if (recover_all && !shards[idx]) return CodecStatus::InvalidArguments;
                    ++ep;
                } else {
                    if (!shards[idx]) return CodecStatus::InvalidArguments;
                    surv_parity[sp++] = r;
                }
            }
            if (sp < ed) return CodecStatus::TooManyErasures;
            if (ed + ep == 0u || shard_bytes == 0u || (!recover_all && ed == 0u)) {
                return CodecStatus::Ok;
            }
            const size_t cb = cfg_.chunk_bytes;
            if (ed == 1u && (!recover_all || ep == 0u) && row0_ones_ && surv_parity[0] == 0u) {
                const uint32_t ea = erased_data[0];
                const bool use_nt_ed1 = r0_should_use_nt_single_pass(
                    sd + 1u, shard_bytes, hw_l3_bytes_per_ccd_, nullptr, cfg_.nt_policy, kSourceBatch);
                if (sd == 0u) {
                    copy_buf_to_stripe(shards[ea], shards[cfg_.K], shard_bytes, use_nt_ed1);
                } else {
                    const uint8_t* s_ptrs[32];
                    for (uint32_t c = 0u; c < sd; ++c) s_ptrs[c] = shards[surv_data[c]];
                    s_ptrs[sd] = shards[cfg_.K];
                    const uint32_t scnt = sd + 1u;
                    for (size_t sub = 0u; sub < shard_bytes; sub += cb) {
                        const size_t slen = std::min(cb, shard_bytes - sub);
                        raid5_xor_stripe(shards[ea], s_ptrs, scnt, sub, slen, true, use_nt_ed1);
                    }
                }
                return CodecStatus::Ok;
            }
            const uint32_t ep_regen = recover_all ? ep : 0u;
            const uint32_t total_dst = ed + ep_regen;
            if (ed > 0u && !(ed == 2u && row0_ones_ && surv_parity[0] == 0u) &&
                sd > 0u && total_dst <= 8u && is_norm_cauchy_ && ep_regen == 0u) [[likely]] {
                alignas(64) uint8_t merged_mat[8u * 32u];
                if (gf256_build_cauchy_merged_repair_gfni(
                        merged_mat, erased_data, ed, surv_data, sd, surv_parity, cfg_.K)) [[likely]] {
                    const uint8_t* m_src[32];
                    for (uint32_t c = 0u; c < sd; ++c) m_src[c] = shards[surv_data[c]];
                    for (uint32_t a = 0u; a < ed; ++a) m_src[sd + a] = shards[cfg_.K + surv_parity[a]];
                    uint8_t* m_dst[8];
                    for (uint32_t b = 0u; b < ed; ++b) m_dst[b] = shards[erased_data[b]];
                    bool m_row0_ones = true;
                    for (uint32_t j = 0u; j < cfg_.K; ++j) {
                        if (merged_mat[j] != 1u) { m_row0_ones = false; break; }
                    }
                    bool m_col0_ones = true;
                    for (uint32_t r = 0u; r < ed; ++r) {
                        if (merged_mat[static_cast<size_t>(r) * cfg_.K] != 1u) { m_col0_ones = false; break; }
                    }
                    const bool use_nt = r0_should_use_nt(
                        cfg_.N, shard_bytes, hw_l3_bytes_per_ccd_, nullptr, cfg_.nt_policy);
                    gf256_matmul_dispatch_range(
                        m_dst, ed, m_src, cfg_.K, merged_mat, 0u, shard_bytes, cb,
                        m_row0_ones, m_col0_ones, use_nt);
                    return CodecStatus::Ok;
                }
            }
        }
    }
    return exec_repair_main(shards, erased_mask, shard_bytes, workspace, pool, mode);
}

CHEETAH_NOINLINE CodecStatus Regime0DirectGF256::exec_repair_main(uint8_t* const* shards,
                                                                  const uint8_t* erased_mask,
                                                                  size_t shard_bytes,
                                                                  CodecWorkspace& workspace,
                                                                  PinnedThreadPool* pool,
                                                                  DecodeMode mode) const {
    if (!valid_) return CodecStatus::InvalidArguments;
    if (!shards || !erased_mask) {
        return CodecStatus::InvalidArguments;
    }
    if (mode != DecodeMode::RecoverAllErased && mode != DecodeMode::RecoverDataOnly) {
        return CodecStatus::InvalidArguments;
    }
    uint32_t erased_count = 0u;
    uint32_t ed_cnt = 0u;
    const bool recover_all = (mode == DecodeMode::RecoverAllErased);
    for (uint32_t i = 0; i < cfg_.N; ++i) {
        const bool is_erased = (erased_mask[i] != 0);
        if (is_erased) {
            ++erased_count;
            if (i < cfg_.K) ++ed_cnt;
        }
        const bool need = !is_erased || recover_all || (i < cfg_.K);
        if (need) {
            if (!shards[i]) return CodecStatus::InvalidArguments;
        }
    }
    if (erased_count > cfg_.M) {
        return CodecStatus::TooManyErasures;
    }
    if (erased_count == 0 || shard_bytes == 0) {
        return CodecStatus::Ok;
    }
    if (mode == DecodeMode::RecoverDataOnly && ed_cnt == 0) {
        return CodecStatus::Ok;
    }

    const size_t req_ws = Regime0DirectGF256::workspace_bytes(shard_bytes);
    if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (req_ws > 0u && (!workspace.data() || !is_aligned64_ptr(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
    }

    CheckedWorkspaceLayout lay(workspace.data(), workspace.capacity_bytes());
    const DirectGF256Scratch ws_s =
        layout_direct_gf256_ws(lay, cfg_.K, cfg_.M, cfg_.chunk_bytes, shard_bytes);
    if (lay.overflow) {
        return CodecStatus::WorkspaceTooSmall;
    }

    uint32_t* erased_data = ws_s.erased_data;
    uint32_t* surv_data = ws_s.surv_data;
    uint32_t* erased_parity = ws_s.erased_parity;
    uint32_t* surv_parity = ws_s.surv_parity;
    const uint8_t** srcs_buf = ws_s.srcs_buf;

    uint32_t ed = 0, sd = 0, ep = 0, sp = 0;
    for (uint32_t i = 0; i < cfg_.N; ++i) {
        if (erased_mask[i] != 0) {
            if (i < cfg_.K) erased_data[ed++] = i;
            else erased_parity[ep++] = i - cfg_.K;
        } else {
            if (i < cfg_.K) surv_data[sd++] = i;
            else surv_parity[sp++] = i - cfg_.K;
        }
    }

    const size_t cb = cfg_.chunk_bytes;

    // Fastpath R == 1 (pure RAID-5 XOR).
    if (is_raid5_fastpath_) {
        const uint32_t target = (ed > 0) ? erased_data[0] : cfg_.K;
        if (target == cfg_.K && mode == DecodeMode::RecoverDataOnly) {
            return CodecStatus::Ok;
        }
        uint32_t scnt = 0;
        for (uint32_t i = 0; i < cfg_.N; ++i) {
            if (i != target) srcs_buf[scnt++] = shards[i];
        }
        const bool use_nt = r0_should_use_nt_single_pass(
            scnt, shard_bytes, hw_l3_bytes_per_ccd_, pool, cfg_.nt_policy, kSourceBatch);
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0; jb < scnt; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, scnt - jb);
                    raid5_xor_stripe(shards[target], srcs_buf + jb, jcnt, off + sub, slen,
                                     jb == 0, use_nt && (jb + jcnt == scnt));
                }
            }
        });
        return CodecStatus::Ok;
    }

    // Fastpath R == 2 (fused RAID-6).
    if (is_raid6_fastpath_) {
        return exec_repair_r6(shards, erased_mask, shard_bytes, workspace, pool, mode, &ws_s, ed);
    }
    return exec_repair_gen(shards, shard_bytes, pool, mode, &ws_s, ed, sd, ep, sp);
}

CHEETAH_NOINLINE CodecStatus Regime0DirectGF256::exec_repair_r6(uint8_t* const* shards,
                                                                const uint8_t* erased_mask,
                                                                size_t shard_bytes,
                                                                CodecWorkspace& workspace,
                                                                PinnedThreadPool* pool,
                                                                DecodeMode mode,
                                                                const void* ws_s_ptr,
                                                                uint32_t ed) const {
    const auto& ws_s = *static_cast<const DirectGF256Scratch*>(ws_s_ptr);
    uint32_t* erased_data = ws_s.erased_data;
    const uint8_t** srcs_buf = ws_s.srcs_buf;
    uint8_t* coefs_buf = ws_s.coefs_buf;
    const size_t cb = cfg_.chunk_bytes;
    {
        const bool p_erased = (erased_mask[cfg_.K] != 0);
        const bool q_erased = (erased_mask[cfg_.K + 1] != 0);
        if (ed == 0) {
            if (mode == DecodeMode::RecoverDataOnly) return CodecStatus::Ok;
            if (p_erased && q_erased) {
                return Regime0DirectGF256::encode(shards, shards + cfg_.K, shard_bytes, workspace, pool);
            }
            const bool use_nt_r6 = r0_should_use_nt_force_only(shard_bytes, cfg_.nt_policy);
            if (p_erased) {
                run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                    for (size_t sub = 0; sub < len; sub += cb) {
                        const size_t slen = std::min(cb, len - sub);
                        for (uint32_t jb = 0; jb < cfg_.K; jb += kSourceBatch) {
                            const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                            raid5_xor_stripe(shards[cfg_.K], shards + jb, jcnt, off + sub, slen,
                                             jb == 0, use_nt_r6 && (jb + jcnt == cfg_.K));
                        }
                    }
                });
                return CodecStatus::Ok;
            }
            uint8_t* dst_q[1] = {shards[cfg_.K + 1]};
            run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                gf256_matmul_dispatch_range(dst_q, 1, shards, cfg_.K, raid6_q_coefs_.data(), off,
                                            len, cb, /*row0_is_ones=*/false, /*col0_is_ones=*/true,
                                            /*nt_store=*/use_nt_r6);
            });
            return CodecStatus::Ok;
        }

        const bool use_nt_r6_d = r0_should_use_nt_force_only(shard_bytes, cfg_.nt_policy);
        if (ed == 1) {
            const uint32_t ea = erased_data[0];
            if (!p_erased) {
                uint32_t scnt = 0;
                for (uint32_t j = 0; j < cfg_.K; ++j) {
                    if (j != ea) srcs_buf[scnt++] = shards[j];
                }
                srcs_buf[scnt++] = shards[cfg_.K];
                const bool data_nt = use_nt_r6_d && !(q_erased && mode == DecodeMode::RecoverAllErased);
                run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                    for (size_t sub = 0; sub < len; sub += cb) {
                        const size_t slen = std::min(cb, len - sub);
                        for (uint32_t jb = 0; jb < scnt; jb += kSourceBatch) {
                            const uint32_t jcnt = std::min(kSourceBatch, scnt - jb);
                            raid5_xor_stripe(shards[ea], srcs_buf + jb, jcnt, off + sub, slen,
                                             jb == 0, data_nt && (jb + jcnt == scnt));
                        }
                    }
                });
                if (q_erased && mode == DecodeMode::RecoverAllErased) {
                    uint8_t* dst_q[1] = {shards[cfg_.K + 1]};
                    run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                        gf256_matmul_dispatch_range(dst_q, 1, shards, cfg_.K, raid6_q_coefs_.data(),
                                                    off, len, cb, /*row0_is_ones=*/false,
                                                    /*col0_is_ones=*/true, /*nt_store=*/use_nt_r6_d);
                    });
                }
                return CodecStatus::Ok;
            } else {
                uint32_t scnt = 0;
                const uint8_t inv_ga = gf256_inv(raid6_q_coefs_[ea]);
                for (uint32_t j = 0; j < cfg_.K; ++j) {
                    if (j == ea) continue;
                    srcs_buf[scnt] = shards[j];
                    coefs_buf[scnt] = gf256_mul(raid6_q_coefs_[j], inv_ga);
                    ++scnt;
                }
                srcs_buf[scnt] = shards[cfg_.K + 1];
                coefs_buf[scnt] = inv_ga;
                ++scnt;
                const bool data_nt = use_nt_r6_d && (mode != DecodeMode::RecoverAllErased);
                uint8_t* dst_a[1] = {shards[ea]};
                run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                    gf256_matmul_dispatch_range(dst_a, 1, srcs_buf, scnt, coefs_buf, off, len, cb,
                                                /*row0_is_ones=*/false, /*col0_is_ones=*/false,
                                                /*nt_store=*/data_nt);
                });
                if (mode == DecodeMode::RecoverAllErased) {
                    run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                        for (size_t sub = 0; sub < len; sub += cb) {
                            const size_t slen = std::min(cb, len - sub);
                            for (uint32_t jb = 0; jb < cfg_.K; jb += kSourceBatch) {
                                const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                                raid5_xor_stripe(shards[cfg_.K], shards + jb, jcnt, off + sub, slen,
                                                 jb == 0, use_nt_r6_d && (jb + jcnt == cfg_.K));
                            }
                        }
                    });
                }
                return CodecStatus::Ok;
            }
        }

        // Two data shards erased (ea, eb); both P and Q present!
        const uint32_t ea = erased_data[0];
        const uint32_t eb = erased_data[1];
        uint32_t rem_k = 0;
        for (uint32_t j = 0; j < cfg_.K; ++j) {
            if (j == ea || j == eb) continue;
            srcs_buf[rem_k] = shards[j];
            coefs_buf[rem_k] = raid6_q_coefs_[j];
            ++rem_k;
        }
        const uint8_t ga = raid6_q_coefs_[ea];
        const uint8_t gb = raid6_q_coefs_[eb];
        const uint8_t inv_diff = gf256_inv(static_cast<uint8_t>(ga ^ gb));

        if (use_nt_r6_d) {
            run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) noexcept {
                constexpr size_t kNtStg = 512u;
                alignas(64) uint8_t stg_a[kNtStg];
                alignas(64) uint8_t stg_b[kNtStg];
                const uint8_t* bsrcs[kSourceBatch];
                for (size_t s2 = 0u; s2 < len; s2 += kNtStg) {
                    const size_t s2len = std::min(kNtStg, len - s2);
                    const size_t cur = off + s2;
                    if (rem_k == 0u) {
                        copy_shard_avx2(stg_a, shards[cfg_.K] + cur, s2len);
                        copy_shard_avx2(stg_b, shards[cfg_.K + 1u] + cur, s2len);
                    } else {
                        for (uint32_t jb = 0u; jb < rem_k; jb += kSourceBatch) {
                            const uint32_t jcnt = std::min(kSourceBatch, rem_k - jb);
                            for (uint32_t u = 0u; u < jcnt; ++u) bsrcs[u] = srcs_buf[jb + u] + cur;
                            raid6_pq_stripe(stg_a, stg_b, bsrcs, coefs_buf + jb, jcnt, 0u, s2len, jb == 0u);
                        }
                        const uint8_t* p_only[1] = {shards[cfg_.K] + cur};
                        const uint8_t* q_only[1] = {shards[cfg_.K + 1u] + cur};
                        raid5_xor_stripe(stg_a, p_only, 1u, 0u, s2len, false);
                        raid5_xor_stripe(stg_b, q_only, 1u, 0u, s2len, false);
                    }
                    raid6_solve_two_data_inplace_gfni(stg_a, stg_b, ga, inv_diff, 0u, s2len);
                    copy_buf_to_stripe(shards[ea] + cur, stg_a, s2len, true);
                    copy_buf_to_stripe(shards[eb] + cur, stg_b, s2len, true);
                }
            }, /*num_dst=*/2u);
        } else {
            run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) noexcept {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                if (rem_k == 0) {
                    copy_shard_avx2(shards[ea] + off + sub, shards[cfg_.K] + off + sub, slen);
                    copy_shard_avx2(shards[eb] + off + sub, shards[cfg_.K + 1] + off + sub,
                                    slen);
                } else {
                    for (uint32_t jb = 0; jb < rem_k; jb += kSourceBatch) {
                        const uint32_t jcnt = std::min(kSourceBatch, rem_k - jb);
                        raid6_pq_stripe(shards[ea], shards[eb], srcs_buf + jb,
                                        coefs_buf + jb, jcnt, off + sub, slen, jb == 0);
                    }
                    const uint8_t* p_only[1] = {shards[cfg_.K]};
                    const uint8_t* q_only[1] = {shards[cfg_.K + 1]};
                    raid5_xor_stripe(shards[ea], p_only, 1, off + sub, slen, false);
                    raid5_xor_stripe(shards[eb], q_only, 1, off + sub, slen, false);
                }
                raid6_solve_two_data_inplace_gfni(shards[ea], shards[eb], ga, inv_diff, off + sub,
                                                  slen);
            }
            }, /*num_dst=*/2u);
        }
        return CodecStatus::Ok;
    }
}

CHEETAH_NOINLINE CodecStatus Regime0DirectGF256::exec_repair_gen(uint8_t* const* shards,
                                                                 size_t shard_bytes,
                                                                 PinnedThreadPool* pool,
                                                                 DecodeMode mode,
                                                                 const void* ws_s_ptr,
                                                                 uint32_t ed,
                                                                 uint32_t sd,
                                                                 uint32_t ep,
                                                                 uint32_t sp) const {
    const auto& ws_s = *static_cast<const DirectGF256Scratch*>(ws_s_ptr);
    uint32_t* erased_data = ws_s.erased_data;
    uint32_t* surv_data = ws_s.surv_data;
    uint32_t* erased_parity = ws_s.erased_parity;
    uint32_t* surv_parity = ws_s.surv_parity;
    const uint8_t** srcs_buf = ws_s.srcs_buf;
    uint8_t* coefs_buf = ws_s.coefs_buf;
    const size_t cb = cfg_.chunk_bytes;

    // General decode (M >= 3):
    //   - Explicitly verify row-0 / col-0 all-ones normalized Cauchy (#1909).
    //   - ed == 1 surviving row-0 -> pure XOR (0 muls); lost row-0 -> 1-pass 1-row matmul.
    //   - ed == 2 surviving row-0 -> 1-MAC + 1-XOR (raid6_pq_stripe + inplace 2x2 solve).
    //   - ed >= 3 (or ed == 2 lost row-0) -> O(e^2) scaled-Cauchy inverse + Schur complement.
    (void)erased_parity;
    const bool row0_ones = row0_ones_;

    bool parity_regenerated = false;
    const bool use_nt =
        r0_should_use_nt(cfg_.N, shard_bytes, hw_l3_bytes_per_ccd_, pool, cfg_.nt_policy);
    const bool no_ep_regen = !(mode == DecodeMode::RecoverAllErased && ep > 0u);
    const bool use_nt_data = r0_should_use_nt_force_only(shard_bytes, cfg_.nt_policy) && no_ep_regen;

    if (ed > 0) {
        if (sp < ed) {
            return CodecStatus::TooManyErasures;
        }
        bool handled_fast = false;

        if (ed == 1u) {
            const uint32_t ea = erased_data[0];
            const bool use_nt_ed1 =
                r0_should_use_nt_single_pass(sd + 1u, shard_bytes, hw_l3_bytes_per_ccd_, pool,
                                             cfg_.nt_policy, kSourceBatch) &&
                no_ep_regen;
            if (row0_ones && surv_parity[0] == 0u) {
                if (sd == 0u) {
                    run_stripe_parallel(1u, shard_bytes, pool, [&](size_t off, size_t len) {
                        copy_buf_to_stripe(shards[ea] + off, shards[cfg_.K] + off, len, use_nt_ed1);
                    });
                } else {
                    for (uint32_t c = 0u; c < sd; ++c) srcs_buf[c] = shards[surv_data[c]];
                    srcs_buf[sd] = shards[cfg_.K];
                    const uint32_t scnt = sd + 1u;
                    run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                        for (size_t sub = 0u; sub < len; sub += cb) {
                            const size_t slen = std::min(cb, len - sub);
                            for (uint32_t jb = 0u; jb < scnt; jb += kSourceBatch) {
                                const uint32_t jcnt = std::min(kSourceBatch, scnt - jb);
                                raid5_xor_stripe(shards[ea], srcs_buf + jb, jcnt, off + sub, slen,
                                                 jb == 0u, use_nt_ed1 && (jb + jcnt == scnt));
                            }
                        }
                    });
                }
                handled_fast = true;
            } else {
                const uint32_t r_sel = surv_parity[0];
                const uint8_t* prow = parity_mat_.data() + static_cast<size_t>(r_sel) * cfg_.K;
                const uint8_t g_ea = prow[ea];
                if (g_ea == 0u) return CodecStatus::InternalError;
                const uint8_t inv_ga = gf256_inv(g_ea);
                for (uint32_t c = 0u; c < sd; ++c) {
                    srcs_buf[c] = shards[surv_data[c]];
                    coefs_buf[c] = gf256_mul(prow[surv_data[c]], inv_ga);
                }
                srcs_buf[sd] = shards[cfg_.K + r_sel];
                coefs_buf[sd] = inv_ga;
                const uint32_t scnt = sd + 1u;
                uint8_t* dst1[1] = {shards[ea]};
                run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                    gf256_matmul_dispatch_range(dst1, 1u, srcs_buf, scnt, coefs_buf, off, len, cb,
                                                /*row0_is_ones=*/false, /*col0_is_ones=*/false,
                                                /*nt_store=*/use_nt_ed1);
                });
                handled_fast = true;
            }
        } else if (ed == 2u && row0_ones && surv_parity[0] == 0u) {
            const uint32_t ea = erased_data[0];
            const uint32_t eb = erased_data[1];
            const uint32_t r1 = surv_parity[1];
            const uint8_t* prow1 = parity_mat_.data() + static_cast<size_t>(r1) * cfg_.K;
            const uint8_t ga = prow1[ea];
            const uint8_t gb = prow1[eb];
            if (ga != gb) {
                const uint8_t inv_diff = gf256_inv(static_cast<uint8_t>(ga ^ gb));
                for (uint32_t c = 0u; c < sd; ++c) {
                    srcs_buf[c] = shards[surv_data[c]];
                    coefs_buf[c] = prow1[surv_data[c]];
                }
                if (use_nt_data) {
                    run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) noexcept {
                        constexpr size_t kNtStg = 512u;
                        alignas(64) uint8_t stg_a[kNtStg];
                        alignas(64) uint8_t stg_b[kNtStg];
                        const uint8_t* bsrcs[kSourceBatch];
                        for (size_t s2 = 0u; s2 < len; s2 += kNtStg) {
                            const size_t s2len = std::min(kNtStg, len - s2);
                            const size_t cur = off + s2;
                            if (sd == 0u) {
                                copy_shard_avx2(stg_a, shards[cfg_.K] + cur, s2len);
                                copy_shard_avx2(stg_b, shards[cfg_.K + r1] + cur, s2len);
                            } else {
                                for (uint32_t jb = 0u; jb < sd; jb += kSourceBatch) {
                                    const uint32_t jcnt = std::min(kSourceBatch, sd - jb);
                                    for (uint32_t u = 0u; u < jcnt; ++u) bsrcs[u] = srcs_buf[jb + u] + cur;
                                    raid6_pq_stripe(stg_a, stg_b, bsrcs, coefs_buf + jb, jcnt, 0u, s2len, jb == 0u);
                                }
                                const uint8_t* p0_only[1] = {shards[cfg_.K] + cur};
                                const uint8_t* p1_only[1] = {shards[cfg_.K + r1] + cur};
                                raid5_xor_stripe(stg_a, p0_only, 1u, 0u, s2len, false);
                                raid5_xor_stripe(stg_b, p1_only, 1u, 0u, s2len, false);
                            }
                            raid6_solve_two_data_inplace_gfni(stg_a, stg_b, ga, inv_diff, 0u, s2len);
                            copy_buf_to_stripe(shards[ea] + cur, stg_a, s2len, true);
                            copy_buf_to_stripe(shards[eb] + cur, stg_b, s2len, true);
                        }
                    }, /*num_dst=*/2u);
                } else {
                    run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) noexcept {
                    for (size_t sub = 0; sub < len; sub += cb) {
                        const size_t slen = std::min(cb, len - sub);
                        if (sd == 0u) {
                            copy_shard_avx2(shards[ea] + off + sub, shards[cfg_.K] + off + sub, slen);
                            copy_shard_avx2(shards[eb] + off + sub,
                                            shards[cfg_.K + r1] + off + sub, slen);
                        } else {
                            for (uint32_t jb = 0u; jb < sd; jb += kSourceBatch) {
                                const uint32_t jcnt = std::min(kSourceBatch, sd - jb);
                                raid6_pq_stripe(shards[ea], shards[eb], srcs_buf + jb,
                                                coefs_buf + jb, jcnt, off + sub, slen, jb == 0u);
                            }
                            const uint8_t* p0_only[1] = {shards[cfg_.K]};
                            const uint8_t* p1_only[1] = {shards[cfg_.K + r1]};
                            raid5_xor_stripe(shards[ea], p0_only, 1u, off + sub, slen, false);
                            raid5_xor_stripe(shards[eb], p1_only, 1u, off + sub, slen, false);
                        }
                        raid6_solve_two_data_inplace_gfni(shards[ea], shards[eb], ga, inv_diff,
                                                          off + sub, slen);
                    }
                    }, /*num_dst=*/2u);
                }
                handled_fast = true;
            }
        }

        if (!handled_fast) {
            const uint32_t ep_regen = (mode == DecodeMode::RecoverAllErased) ? ep : 0u;
            const uint32_t total_dst = ed + ep_regen;
            const bool can_merged_1pass =
                (sd > 0u) &&
                ((cfg_.K <= 32u && total_dst <= 8u) ||
                 (shard_bytes >= size_t{256u} && cfg_.K <= 64u && total_dst <= 16u));

            if (can_merged_1pass) {
                const CodecStatus merged_st =
                    exec_repair_gen_merged(shards, shard_bytes, pool, ws_s_ptr, ed, sd, ep_regen, use_nt);
                if (merged_st != CodecStatus::Ok) return merged_st;
                parity_regenerated = (ep_regen > 0u);
            } else {
                const CodecStatus schur_st =
                    exec_repair_gen_schur(shards, shard_bytes, pool, ws_s_ptr, ed, sd, use_nt_data);
                if (schur_st != CodecStatus::Ok) return schur_st;
            }
        }
    }

    if (!parity_regenerated && mode == DecodeMode::RecoverAllErased && ep > 0) {
        exec_repair_gen_par(shards, shard_bytes, pool, ws_s_ptr, ep, use_nt);
    }
    return CodecStatus::Ok;
}

CHEETAH_NOINLINE CodecStatus Regime0DirectGF256::build_repair_gen_merged_mat(
    uint8_t* merged_mat,
    const void* ws_s_ptr,
    uint32_t ed,
    uint32_t sd,
    uint32_t ep_regen,
    bool& out_row0_ones,
    bool& out_col0_ones) const {
    const auto& ws_s = *static_cast<const DirectGF256Scratch*>(ws_s_ptr);
    uint32_t* erased_data = ws_s.erased_data;
    uint32_t* surv_data = ws_s.surv_data;
    uint32_t* erased_parity = ws_s.erased_parity;
    uint32_t* surv_parity = ws_s.surv_parity;
    uint8_t* b_mat = ws_s.b_mat;
    uint8_t* b_inv = ws_s.b_inv;
    const uint32_t total_dst = ed + ep_regen;
    bool built_mdec = false;
    if (is_norm_cauchy_) {
        built_mdec = gf256_build_cauchy_merged_repair_gfni(
            merged_mat, erased_data, ed, surv_data, sd, surv_parity, cfg_.K);
        if (!built_mdec) {
            built_mdec = gf256_build_cauchy_merged_repair(
                merged_mat, parity_mat_.data(), erased_data, ed, surv_data, sd,
                surv_parity, cfg_.K, false);
        }
    }
    if (!built_mdec) {
        bool inv_ok = false;
        if (is_norm_cauchy_) {
            inv_ok = gf256_invert_cauchy_normalized_ws(b_inv, parity_mat_.data(), erased_data,
                                                       surv_parity, ed, cfg_.K, false);
        }
        if (!inv_ok) {
            for (uint32_t a = 0; a < ed; ++a) {
                const uint8_t* prow = parity_mat_.data() + static_cast<size_t>(surv_parity[a]) * cfg_.K;
                for (uint32_t b = 0; b < ed; ++b) {
                    b_mat[static_cast<size_t>(a) * ed + b] = prow[erased_data[b]];
                }
            }
            if (!gf256_invert_matrix_ws(b_mat, b_inv, ed)) {
                return CodecStatus::InternalError;
            }
        }
        for (uint32_t b = 0; b < ed; ++b) {
            uint8_t* drow = merged_mat + static_cast<size_t>(b) * cfg_.K;
            for (uint32_t c = 0; c < sd; ++c) {
                const uint32_t z = surv_data[c];
                uint8_t acc = 0;
                for (uint32_t a = 0; a < ed; ++a) {
                    const uint8_t p_az = parity_mat_[static_cast<size_t>(surv_parity[a]) * cfg_.K + z];
                    acc ^= gf256_mul(b_inv[static_cast<size_t>(b) * ed + a], p_az);
                }
                drow[c] = acc;
            }
            for (uint32_t a = 0; a < ed; ++a) {
                drow[sd + a] = b_inv[static_cast<size_t>(b) * ed + a];
            }
        }
    }
    for (uint32_t r = 0; r < ep_regen; ++r) {
        const uint8_t* prow = parity_mat_.data() + static_cast<size_t>(erased_parity[r]) * cfg_.K;
        uint8_t* mrow = merged_mat + static_cast<size_t>(ed + r) * cfg_.K;
        for (uint32_t c = 0; c < sd; ++c) {
            uint8_t acc = prow[surv_data[c]];
            for (uint32_t b = 0; b < ed; ++b) {
                acc ^= gf256_mul(prow[erased_data[b]], merged_mat[static_cast<size_t>(b) * cfg_.K + c]);
            }
            mrow[c] = acc;
        }
        for (uint32_t a = 0; a < ed; ++a) {
            uint8_t acc = 0;
            for (uint32_t b = 0; b < ed; ++b) {
                acc ^= gf256_mul(prow[erased_data[b]], merged_mat[static_cast<size_t>(b) * cfg_.K + sd + a]);
            }
            mrow[sd + a] = acc;
        }
    }
    out_row0_ones = true;
    for (uint32_t j = 0; j < cfg_.K; ++j) {
        if (merged_mat[j] != 1u) { out_row0_ones = false; break; }
    }
    out_col0_ones = true;
    for (uint32_t r = 0; r < total_dst; ++r) {
        if (merged_mat[static_cast<size_t>(r) * cfg_.K] != 1u) { out_col0_ones = false; break; }
    }
    return CodecStatus::Ok;
}

CHEETAH_NOINLINE CodecStatus Regime0DirectGF256::exec_repair_gen_merged(uint8_t* const* shards,
                                                                        size_t shard_bytes,
                                                                        PinnedThreadPool* pool,
                                                                        const void* ws_s_ptr,
                                                                        uint32_t ed,
                                                                        uint32_t sd,
                                                                        uint32_t ep_regen,
                                                                        bool use_nt) const {
    const auto& ws_s = *static_cast<const DirectGF256Scratch*>(ws_s_ptr);
    uint8_t merged_mat_m2[2u * 64u];
    uint8_t* merged_mat = (ws_s.syn_mat != nullptr) ? ws_s.syn_mat : merged_mat_m2;
    bool m_row0_ones = false;
    bool m_col0_ones = false;
    const CodecStatus st = build_repair_gen_merged_mat(
        merged_mat, ws_s_ptr, ed, sd, ep_regen, m_row0_ones, m_col0_ones);
    if (st != CodecStatus::Ok) return st;
    const uint8_t** m_src = ws_s.srcs_buf;
    for (uint32_t c = 0; c < sd; ++c) m_src[c] = shards[ws_s.surv_data[c]];
    for (uint32_t a = 0; a < ed; ++a) m_src[sd + a] = shards[cfg_.K + ws_s.surv_parity[a]];
    uint8_t* m_dst2[2]{};
    uint8_t** m_dst = (ws_s.dst_ptrs != nullptr) ? ws_s.dst_ptrs : m_dst2;
    for (uint32_t b = 0; b < ed; ++b) m_dst[b] = shards[ws_s.erased_data[b]];
    for (uint32_t r = 0; r < ep_regen; ++r) m_dst[ed + r] = shards[cfg_.K + ws_s.erased_parity[r]];
    const uint32_t total_dst = ed + ep_regen;
    const size_t cb = cfg_.chunk_bytes;
    run_matmul_2d_parallel(
        cfg_.K, total_dst, shard_bytes, pool,
        [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
            gf256_matmul_dispatch_range(
                m_dst + r0, rcnt, m_src, cfg_.K,
                merged_mat + static_cast<size_t>(r0) * cfg_.K, off, len, cb,
                (m_row0_ones && r0 == 0u), m_col0_ones, use_nt);
        });
    return CodecStatus::Ok;
}

CHEETAH_NOINLINE CodecStatus Regime0DirectGF256::exec_repair_gen_schur(uint8_t* const* shards,
                                                                       size_t shard_bytes,
                                                                       PinnedThreadPool* pool,
                                                                       const void* ws_s_ptr,
                                                                       uint32_t ed,
                                                                       uint32_t sd,
                                                                       bool use_nt) const {
    const auto& ws_s = *static_cast<const DirectGF256Scratch*>(ws_s_ptr);
    uint32_t* erased_data = ws_s.erased_data;
    uint32_t* surv_data = ws_s.surv_data;
    uint32_t* surv_parity = ws_s.surv_parity;
    const uint8_t** srcs_buf = ws_s.srcs_buf;
    uint8_t* b_mat = ws_s.b_mat;
    uint8_t* b_inv = ws_s.b_inv;
    uint8_t* syn_mat = ws_s.syn_mat;
    (void)use_nt;
    uint8_t** dst_ptrs = ws_s.dst_ptrs;
    const uint8_t** syn_rptrs = ws_s.syn_rptrs;
    const bool has_syn_buf = ws_s.has_syn_buf;
    const size_t cb = cfg_.chunk_bytes;
    const bool row0_ones = row0_ones_;
    const bool col0_ones = col0_ones_;
    const bool is_norm_cauchy = is_norm_cauchy_;
    {
                bool inv_ok = false;
                if (is_norm_cauchy) {
                    inv_ok = gf256_invert_cauchy_normalized_ws(b_inv, parity_mat_.data(), erased_data,
                                                               surv_parity, ed, cfg_.K,
                                                               /*verify_matrix=*/false);
                }
                if (!inv_ok) {
                    for (uint32_t a = 0; a < ed; ++a) {
                        const uint8_t* prow =
                            parity_mat_.data() + static_cast<size_t>(surv_parity[a]) * cfg_.K;
                        for (uint32_t b = 0; b < ed; ++b) {
                            b_mat[static_cast<size_t>(a) * ed + b] = prow[erased_data[b]];
                        }
                    }
                    if (!gf256_invert_matrix_ws(b_mat, b_inv, ed)) {
                        return CodecStatus::InternalError;
                    }
                }
                for (uint32_t a = 0; a < ed; ++a) {
                    dst_ptrs[a] = shards[erased_data[a]];
                }

                if (sd == 0) {
                    for (uint32_t a = 0; a < ed; ++a) {
                        syn_rptrs[a] = shards[cfg_.K + surv_parity[a]];
                    }
                    run_matmul_2d_parallel(cfg_.K, ed, shard_bytes, pool,
                                           [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                                               gf256_matmul_dispatch_range(
                                                   dst_ptrs + r0, rcnt, syn_rptrs, ed,
                                                   b_inv + static_cast<size_t>(r0) * ed, off, len, cb,
                                                   false, false, use_nt);
                                           });
                } else {
                    for (uint32_t c = 0; c < sd; ++c) {
                        srcs_buf[c] = shards[surv_data[c]];
                    }
                    for (uint32_t a = 0; a < ed; ++a) {
                        const uint8_t* prow =
                            parity_mat_.data() + static_cast<size_t>(surv_parity[a]) * cfg_.K;
                        uint8_t* srow = syn_mat + static_cast<size_t>(a) * sd;
                        for (uint32_t c = 0; c < sd; ++c) {
                            srow[c] = prow[surv_data[c]];
                        }
                    }
                    const bool syn_row0_ones = (row0_ones && surv_parity[0] == 0u);
                    const bool syn_col0_ones = (col0_ones && surv_data[0] == 0u);

                    const uint32_t active_t = compute_direct_active_threads(cfg_.K, shard_bytes, pool, ed);
                    const bool use_two_phase =
                        has_syn_buf &&
                        (ed > 16u ||
                         (active_t > 1u && (shard_bytes / 64u) < active_t && ed > 1u));
                    if (!use_two_phase) {
                        // 1D fused L1d-local syndrome + B^{-1} solve (ed <= 16, stack-only, zero allocs!).
                        run_stripe_parallel_active(active_t, shard_bytes, pool, [&](size_t off, size_t len) {
                            alignas(64) uint8_t stack_syn[1024];
                            const size_t kSub = (ed <= 2u)
                                                    ? size_t{512u}
                                                    : ((ed <= 4u) ? size_t{256u}
                                                                  : ((ed <= 8u) ? size_t{128u} : size_t{64u}));
                            uint8_t* dst_sub_ptrs[16];
                            const uint8_t* syn_ptrs[16];

                            for (size_t outer = 0; outer < len; outer += cb) {
                                const size_t olen = std::min(cb, len - outer);
                                gf256_matmul_dispatch_range(dst_ptrs, ed, srcs_buf, sd,
                                                            syn_mat, off + outer, olen, olen,
                                                            syn_row0_ones, syn_col0_ones);
                                for (size_t sub = 0; sub < olen; sub += kSub) {
                                    const size_t slen = std::min(kSub, olen - sub);
                                    const size_t cur = off + outer + sub;
                                    for (uint32_t a = 0; a < ed; ++a) {
                                        uint8_t* buf = stack_syn + static_cast<size_t>(a) * kSub;
                                        const uint8_t* xor_pair[2] = {
                                            dst_ptrs[a] + cur,
                                            shards[cfg_.K + surv_parity[a]] + cur,
                                        };
                                        raid5_xor_stripe(buf, xor_pair, 2u, 0u, slen, true);
                                        syn_ptrs[a] = buf;
                                        dst_sub_ptrs[a] = dst_ptrs[a] + cur;
                                    }
                                    gf256_matmul_dispatch_range(dst_sub_ptrs, ed, syn_ptrs, ed,
                                                                b_inv, 0, slen, slen,
                                                                /*row0_is_ones=*/false,
                                                                /*col0_is_ones=*/false,
                                                                /*nt_store=*/use_nt);
                                }
                            }
                        });
                    } else {
                        exec_repair_gen_schur_2p(shards, shard_bytes, pool, ws_s_ptr, ed, sd, active_t,
                                                 syn_row0_ones, syn_col0_ones, use_nt);
                    }
                }
    }
    return CodecStatus::Ok;
}

CHEETAH_NOINLINE void Regime0DirectGF256::exec_repair_gen_schur_2p(uint8_t* const* shards,
                                                                   size_t shard_bytes,
                                                                   PinnedThreadPool* pool,
                                                                   const void* ws_s_ptr,
                                                                   uint32_t ed,
                                                                   uint32_t sd,
                                                                   uint32_t active_t,
                                                                   bool syn_row0_ones,
                                                                   bool syn_col0_ones,
                                                                   bool use_nt) const {
    const auto& ws_s = *static_cast<const DirectGF256Scratch*>(ws_s_ptr);
    uint32_t* surv_parity = ws_s.surv_parity;
    const uint8_t** srcs_buf = ws_s.srcs_buf;
    uint8_t* b_inv = ws_s.b_inv;
    uint8_t* syn_mat = ws_s.syn_mat;
    uint8_t** dst_ptrs = ws_s.dst_ptrs;
    uint8_t** syn_wptrs = ws_s.syn_wptrs;
    const uint8_t** syn_rptrs = ws_s.syn_rptrs;
    const uint8_t** shifted_srcs = ws_s.shifted_srcs;
    uint8_t** shifted_dsts = ws_s.shifted_dsts;
    uint8_t* syn_buf = ws_s.syn_buf;
    const size_t syn_tile = ws_s.syn_tile;
    const size_t cb = cfg_.chunk_bytes;
    for (uint32_t a = 0; a < ed; ++a) {
        syn_wptrs[a] = syn_buf + static_cast<size_t>(a) * syn_tile;
        syn_rptrs[a] = syn_wptrs[a];
    }
    for (size_t s_off = 0u; s_off < shard_bytes; s_off += syn_tile) {
        const size_t cur_len = std::min(syn_tile, shard_bytes - s_off);
        for (uint32_t c = 0; c < sd; ++c) shifted_srcs[c] = srcs_buf[c] + s_off;
        for (uint32_t a = 0; a < ed; ++a) shifted_dsts[a] = dst_ptrs[a] + s_off;
        run_matmul_2d_parallel_active(
            active_t, ed, cur_len, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                gf256_matmul_dispatch_range(syn_wptrs + r0, rcnt, shifted_srcs, sd,
                                            syn_mat + static_cast<size_t>(r0) * sd,
                                            off, len, cb,
                                            /*row0_is_ones=*/(syn_row0_ones && r0 == 0u),
                                            /*col0_is_ones=*/syn_col0_ones);
                for (uint32_t r = 0; r < rcnt; ++r) {
                    const uint8_t* p_one[1] = {shards[cfg_.K + surv_parity[r0 + r]] + s_off};
                    raid5_xor_stripe(syn_wptrs[r0 + r], p_one, 1, off, len, false);
                }
            });
        run_matmul_2d_parallel_active(
            active_t, ed, cur_len, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                gf256_matmul_dispatch_range(shifted_dsts + r0, rcnt, syn_rptrs, ed,
                                            b_inv + static_cast<size_t>(r0) * ed, off,
                                            len, cb, /*row0_is_ones=*/false, /*col0_is_ones=*/false,
                                            /*nt_store=*/use_nt);
            });
    }
}

CHEETAH_NOINLINE void Regime0DirectGF256::exec_repair_gen_par(uint8_t* const* shards,
                                                              size_t shard_bytes,
                                                              PinnedThreadPool* pool,
                                                              const void* ws_s_ptr,
                                                              uint32_t ep,
                                                              bool use_nt) const {
    const auto& ws_s = *static_cast<const DirectGF256Scratch*>(ws_s_ptr);
    uint32_t* erased_parity = ws_s.erased_parity;
    uint8_t* syn_mat = ws_s.syn_mat;
    uint8_t** dst_ptrs = ws_s.dst_ptrs;
    const size_t cb = cfg_.chunk_bytes;
    const bool row0_ones = row0_ones_;
    const bool col0_ones = col0_ones_;
    {
        if (ep == 1u && row0_ones && erased_parity[0] == 0u) {
            const bool use_nt_ep1 = r0_should_use_nt_force_only(shard_bytes, cfg_.nt_policy);
            run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                for (size_t sub = 0u; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    for (uint32_t jb = 0u; jb < cfg_.K; jb += kSourceBatch) {
                        const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                        raid5_xor_stripe(shards[cfg_.K], shards + jb, jcnt, off + sub, slen,
                                         jb == 0u, use_nt_ep1 && (jb + jcnt == cfg_.K));
                    }
                }
            });
        } else {
            for (uint32_t r = 0; r < ep; ++r) {
                const uint32_t pidx = erased_parity[r];
                dst_ptrs[r] = shards[cfg_.K + pidx];
                std::memcpy(syn_mat + static_cast<size_t>(r) * cfg_.K,
                            parity_mat_.data() + static_cast<size_t>(pidx) * cfg_.K, cfg_.K);
            }
            run_matmul_2d_parallel(
                cfg_.K, ep, shard_bytes, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                    gf256_matmul_dispatch_range(dst_ptrs + r0, rcnt, shards, cfg_.K,
                                                syn_mat + static_cast<size_t>(r0) * cfg_.K, off,
                                                len, cb,
                                                /*row0_is_ones=*/(row0_ones && erased_parity[r0] == 0u),
                                                /*col0_is_ones=*/col0_ones,
                                                /*nt_store=*/use_nt);
                });
        }
    }

}

ShardECWireDescriptor Regime0DirectGF256::describe_shard_ec() const noexcept {
    ShardECWireDescriptor d{};
    d.family = ShardECFamily::DirectGF8;
    d.supports_verify = (cfg_.M > 0u);
    d.supports_correct = (cfg_.M > 0u);
    d.field_bits = 8u;
    d.sym_bytes = 1u;
    d.packet_bytes = 64u;
    d.planar_altmap = false;
    d.K = cfg_.K;
    d.R = cfg_.M;
    d.N = cfg_.N;
    d.eff_cap = 256u;
    d.is_highrate = (cfg_.M <= cfg_.K);
    d.is_raid5 = is_raid5_fastpath_;
    d.is_raid6 = is_raid6_fastpath_;
    d.direct_parity_mat_8 = parity_mat_.empty() ? nullptr : parity_mat_.data();
    d.direct_canonical_cauchy = !parity_mat_.empty();
    d.raid6_q_coefs_8 = raid6_q_coefs_.empty() ? nullptr : raid6_q_coefs_.data();
    return d;
}

CodecStatus Regime0DirectGF256::verify_fused(const void* const* original_data,
                                             const void* const* recovery_data,
                                             size_t shard_bytes,
                                             CodecWorkspace& /*workspace*/,
                                             bool& out_match,
                                             PinnedThreadPool* pool,
                                             bool prevalidated) const {
    out_match = false;
    if (!valid_) return CodecStatus::InvalidArguments;
    if (!original_data || !recovery_data) {
        return CodecStatus::InvalidArguments;
    }
    if (cfg_.M == 0u) return CodecStatus::UnsupportedConfig;
    if (shard_bytes == 0u) {
        out_match = true;
        return CodecStatus::Ok;
    }
    if (!prevalidated) {
        for (uint32_t j = 0u; j < cfg_.K; ++j) {
            if (!original_data[j]) return CodecStatus::InvalidArguments;
        }
        for (uint32_t r = 0u; r < cfg_.M; ++r) {
            if (!recovery_data[r]) return CodecStatus::InvalidArguments;
        }
    }

    const auto& sec = CHEETAH_R0_SEC_KERNELS();
    std::atomic<uint32_t> mismatch{0u};

    if (is_raid5_fastpath_) {
        const auto* p_rec = static_cast<const uint8_t*>(recovery_data[0]);
        if (cfg_.K == 1u) {
            const auto* d0 = static_cast<const uint8_t*>(original_data[0]);
            run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                constexpr size_t kSub = 4096u;
                for (size_t sub = 0u; sub < len; ) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t slen = std::min(kSub, len - sub);
                    if (sec.xor_cmp_or_reduce(d0 + off + sub, p_rec + off + sub, slen) != 0u) {
                        mismatch.store(1u, std::memory_order_relaxed);
                        return;
                    }
                    sub += slen;
                }
            });
            out_match = (mismatch.load(std::memory_order_acquire) == 0u);
            return CodecStatus::Ok;
        }
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            constexpr size_t kSub = 4096u;
            alignas(64) uint8_t tmp[kSub];
            const uint8_t* bsrcs[kSourceBatch];
            for (size_t sub = 0u; sub < len; ) {
                if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                const size_t slen = std::min(kSub, len - sub);
                const size_t cur = off + sub;
                for (uint32_t jb = 0u; jb < cfg_.K; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                    for (uint32_t u = 0u; u < jcnt; ++u) {
                        bsrcs[u] = static_cast<const uint8_t*>(original_data[jb + u]) + cur;
                    }
                    raid5_xor_stripe(tmp, bsrcs, jcnt, 0u, slen, jb == 0u);
                }
                if (sec.xor_cmp_or_reduce(tmp, p_rec + cur, slen) != 0u) {
                    mismatch.store(1u, std::memory_order_relaxed);
                    return;
                }
                sub += slen;
            }
        });
        out_match = (mismatch.load(std::memory_order_acquire) == 0u);
        return CodecStatus::Ok;
    }

    if (is_raid6_fastpath_) {
        const auto* p_rec = static_cast<const uint8_t*>(recovery_data[0]);
        const auto* q_rec = static_cast<const uint8_t*>(recovery_data[1]);
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            constexpr size_t kSub = 2048u;
            alignas(64) uint8_t tmp_p[kSub];
            alignas(64) uint8_t tmp_q[kSub];
            const uint8_t* bsrcs[kSourceBatch];
            for (size_t sub = 0u; sub < len; ) {
                if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                const size_t slen = std::min(kSub, len - sub);
                const size_t cur = off + sub;
                for (uint32_t jb = 0u; jb < cfg_.K; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                    for (uint32_t u = 0u; u < jcnt; ++u) {
                        bsrcs[u] = static_cast<const uint8_t*>(original_data[jb + u]) + cur;
                    }
                    raid6_pq_stripe(tmp_p, tmp_q, bsrcs, raid6_q_coefs_.data() + jb, jcnt,
                                    0u, slen, jb == 0u);
                }
                if (sec.xor_cmp_or_reduce(tmp_p, p_rec + cur, slen) != 0u ||
                    sec.xor_cmp_or_reduce(tmp_q, q_rec + cur, slen) != 0u) {
                    mismatch.store(1u, std::memory_order_relaxed);
                    return;
                }
                sub += slen;
            }
        }, /*num_dst=*/2u);
        out_match = (mismatch.load(std::memory_order_acquire) == 0u);
        return CodecStatus::Ok;
    }

    // Single parallel dispatch over full shard_bytes (OPT-1): bounded stack-resident (0B WS!);
    // the 64B-aligned bulk path dispatches single-pass pretransposed whenever the destination
    // group fits the pretransposed path (falling back to batched `gf256_matmul_dispatch_range`
    // otherwise), while any trailing < 64B tail uses `verify_tail_lt64`.
    auto verify_tail_lt64 = [&](uint32_t r0, uint32_t rcnt, size_t tail_off,
                                size_t tail) CHEETAH_NOINLINE_NOVEC {
        alignas(64) uint8_t src_pkts[8][64]{};
        alignas(64) uint8_t dst_pkts[4][64];
        uint8_t col_mat[4 * 8];
        const uint8_t* sp[8];
        uint8_t* dp[4];
        for (uint32_t u = 0u; u < 8u; ++u) sp[u] = src_pkts[u];
        for (uint32_t r = 0u; r < 4u; ++r) dp[r] = dst_pkts[r];
        for (uint32_t dr = 0u; dr < rcnt; dr += 4u) {
            if (mismatch.load(std::memory_order_relaxed) != 0u) return;
            const uint32_t rows = std::min<uint32_t>(4u, rcnt - dr);
            const uint32_t r_abs = r0 + dr;
            for (uint32_t jb = 0u; jb < cfg_.K; jb += 8u) {
                const uint32_t jcnt = std::min<uint32_t>(8u, cfg_.K - jb);
                for (uint32_t u = 0u; u < jcnt; ++u) {
                    std::memcpy(src_pkts[u],
                                static_cast<const uint8_t*>(original_data[jb + u]) + tail_off,
                                tail);
                }
                for (uint32_t u = 0u; u < jcnt; ++u) {
                    for (uint32_t r = 0u; r < rows; ++r) {
                        col_mat[u * rows + r] =
                            parity_mat_[static_cast<size_t>(r_abs + r) * cfg_.K + jb + u];
                    }
                }
                r0_kns::gf256_matmul_pkt64_acc(
                    dp, rows, sp, jcnt, col_mat,
                    /*first_batch=*/(jb == 0u),
                    /*row0_is_ones=*/(r_abs == 0u && row0_ones_),
                    /*col0_is_ones=*/(jb == 0u && col0_ones_));
            }
            for (uint32_t r = 0u; r < rows; ++r) {
                const auto* rec_u =
                    static_cast<const uint8_t*>(recovery_data[r_abs + r]) + tail_off;
                if (sec.xor_cmp_or_reduce(dst_pkts[r], rec_u, tail) != 0u) {
                    mismatch.store(1u, std::memory_order_relaxed);
                    return;
                }
            }
        }
    };
    if ((pool == nullptr || pool->num_threads() <= 1u) &&
        has_col_parity_mat_ && cfg_.K <= 64u && cfg_.M <= 4u && shard_bytes <= size_t{2048u}) [[likely]] {
        const size_t bulk_len = shard_bytes & ~size_t{63u};
        if (bulk_len > 0u) [[likely]] {
            auto verify_small_1t_bulk = [&](size_t blen) CHEETAH_NOINLINE -> bool {
                alignas(64) uint8_t acc[4u * 2048u];
                const uint8_t* wsrcs[64];
                for (uint32_t j = 0u; j < cfg_.K; ++j) {
                    wsrcs[j] = static_cast<const uint8_t*>(original_data[j]);
                }
                uint8_t* dsts[4] = {acc, acc + 2048u, acc + 4096u, acc + 6144u};
                r0_kns::gf256_encode_1pass_pretransposed(
                    dsts, cfg_.M, wsrcs,
                    cfg_.K, col_parity_mat_, 0u, blen, row0_ones_, col0_ones_);
                for (uint32_t r = 0u; r < cfg_.M; ++r) {
                    if (sec.xor_cmp_or_reduce(
                            dsts[r], static_cast<const uint8_t*>(recovery_data[r]), blen) != 0u) {
                        return false;
                    }
                }
                return true;
            };
            if (!verify_small_1t_bulk(bulk_len)) {
                out_match = false;
                return CodecStatus::Ok;
            }
        }
        if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
            verify_tail_lt64(0u, cfg_.M, bulk_len, tail);
            out_match = (mismatch.load(std::memory_order_relaxed) == 0u);
            return CodecStatus::Ok;
        }
        out_match = true;
        return CodecStatus::Ok;
    }
    if (cfg_.K <= 64u) {
        auto verify_bulk_le64 = [&](uint32_t r0, uint32_t rcnt, size_t off,
                                    size_t bulk_len) CHEETAH_NOINLINE {
            constexpr uint32_t kMaxRows = 4u;
            constexpr size_t kSub = 2048u;
            alignas(64) uint8_t acc[kMaxRows * kSub];
            uint8_t sub_col_mat[kMaxRows * 64u];
            const uint8_t* wsrcs[64];
            uint8_t* dsts[kMaxRows];
            for (uint32_t u = 0u; u < kMaxRows; ++u) dsts[u] = acc + u * kSub;
            const bool single_grp = (rcnt <= kMaxRows);
            const uint8_t* hoisted_col = nullptr;
            if (single_grp) {
                if (has_col_parity_mat_ && r0 == 0u && rcnt == cfg_.M) {
                    hoisted_col = col_parity_mat_;
                } else {
                    for (uint32_t j = 0u; j < cfg_.K; ++j) {
                        for (uint32_t r = 0u; r < rcnt; ++r) {
                            sub_col_mat[j * rcnt + r] =
                                parity_mat_[static_cast<size_t>(r0 + r) * cfg_.K + j];
                        }
                    }
                    hoisted_col = sub_col_mat;
                }
            }
            for (size_t sub = 0u; sub < bulk_len; ) {
                if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                const size_t slen = std::min(kSub, bulk_len - sub);
                const size_t cur = off + sub;
                for (uint32_t j = 0u; j < cfg_.K; ++j) {
                    wsrcs[j] = static_cast<const uint8_t*>(original_data[j]) + cur;
                }
                for (uint32_t dr = 0u; dr < rcnt; dr += kMaxRows) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const uint32_t rows = std::min<uint32_t>(kMaxRows, rcnt - dr);
                    const uint32_t r_abs = r0 + dr;
                    const uint8_t* cm = hoisted_col;
                    if (!cm) {
                        if (has_col_parity_mat_ && r_abs == 0u && rows == cfg_.M) {
                            cm = col_parity_mat_;
                        } else {
                            for (uint32_t j = 0u; j < cfg_.K; ++j) {
                                for (uint32_t r = 0u; r < rows; ++r) {
                                    sub_col_mat[j * rows + r] =
                                        parity_mat_[static_cast<size_t>(r_abs + r) * cfg_.K + j];
                                }
                            }
                            cm = sub_col_mat;
                        }
                    }
                    r0_kns::gf256_encode_1pass_pretransposed(
                        dsts, rows, wsrcs, cfg_.K, cm, 0u, slen,
                        /*row0_is_ones=*/(r_abs == 0u && row0_ones_), col0_ones_);
                    for (uint32_t u = 0u; u < rows; ++u) {
                        const auto* rec_u =
                            static_cast<const uint8_t*>(recovery_data[r_abs + u]) + cur;
                        if (sec.xor_cmp_or_reduce(dsts[u], rec_u, slen) != 0u) {
                            mismatch.store(1u, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
                sub += slen;
            }
        };
        run_matmul_2d_parallel(
            cfg_.K, cfg_.M, shard_bytes, pool,
            [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                const size_t bulk_len = len & ~size_t{63u};
                if (bulk_len > 0u) verify_bulk_le64(r0, rcnt, off, bulk_len);
                if (const size_t tail = len & size_t{63u};
                    tail > 0u && mismatch.load(std::memory_order_relaxed) == 0u) {
                    verify_tail_lt64(r0, rcnt, off + bulk_len, tail);
                }
            });
    } else {
        auto verify_bulk_gt64 = [&](uint32_t r0, uint32_t rcnt, size_t off,
                                    size_t bulk_len) CHEETAH_NOINLINE {
            constexpr uint32_t kMaxRows = 4u;
            constexpr size_t kSub = 1024u;
            alignas(64) uint8_t acc[kMaxRows * kSub];
            uint8_t sub_col_mat[kMaxRows * 256u];
            const uint8_t* wsrcs[256];
            uint8_t* dsts[kMaxRows];
            for (uint32_t u = 0u; u < kMaxRows; ++u) dsts[u] = acc + u * kSub;
            const bool single_grp = (rcnt <= kMaxRows);
            if (single_grp) {
                for (uint32_t j = 0u; j < cfg_.K; ++j) {
                    for (uint32_t r = 0u; r < rcnt; ++r) {
                        sub_col_mat[j * rcnt + r] =
                            parity_mat_[static_cast<size_t>(r0 + r) * cfg_.K + j];
                    }
                }
            }
            for (size_t sub = 0u; sub < bulk_len; ) {
                if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                const size_t slen = std::min(kSub, bulk_len - sub);
                const size_t cur = off + sub;
                for (uint32_t j = 0u; j < cfg_.K; ++j) {
                    wsrcs[j] = static_cast<const uint8_t*>(original_data[j]) + cur;
                }
                for (uint32_t dr = 0u; dr < rcnt; dr += kMaxRows) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const uint32_t rows = std::min<uint32_t>(kMaxRows, rcnt - dr);
                    const uint32_t r_abs = r0 + dr;
                    if (!single_grp) {
                        for (uint32_t j = 0u; j < cfg_.K; ++j) {
                            for (uint32_t r = 0u; r < rows; ++r) {
                                sub_col_mat[j * rows + r] =
                                    parity_mat_[static_cast<size_t>(r_abs + r) * cfg_.K + j];
                            }
                        }
                    }
                    r0_kns::gf256_encode_1pass_pretransposed(
                        dsts, rows, wsrcs, cfg_.K, sub_col_mat, 0u, slen,
                        /*row0_is_ones=*/(r_abs == 0u && row0_ones_), col0_ones_);
                    for (uint32_t u = 0u; u < rows; ++u) {
                        const auto* rec_u =
                            static_cast<const uint8_t*>(recovery_data[r_abs + u]) + cur;
                        if (sec.xor_cmp_or_reduce(dsts[u], rec_u, slen) != 0u) {
                            mismatch.store(1u, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
                sub += slen;
            }
        };
        run_matmul_2d_parallel(
            cfg_.K, cfg_.M, shard_bytes, pool,
            [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                const size_t bulk_len = len & ~size_t{63u};
                if (bulk_len > 0u) verify_bulk_gt64(r0, rcnt, off, bulk_len);
                if (const size_t tail = len & size_t{63u};
                    tail > 0u && mismatch.load(std::memory_order_relaxed) == 0u) {
                    verify_tail_lt64(r0, rcnt, off + bulk_len, tail);
                }
            });
    }
    out_match = (mismatch.load(std::memory_order_acquire) == 0u);
    return CodecStatus::Ok;
}

CodecStatus Regime0DirectGF256::encode_slice_zero_null(const void* const* data_shards,
                                                       size_t byte_offset,
                                                       uint8_t* const* parity_out,
                                                       size_t slice_bytes,
                                                       CodecWorkspace& workspace,
                                                       PinnedThreadPool* pool) const {
    if (!valid_) return CodecStatus::InvalidArguments;
    size_t slice_end = 0u;
    if ((byte_offset & 63u) != 0u || !data_shards || !parity_out ||
        !checked_add_sz(byte_offset, slice_bytes, slice_end)) {
        return CodecStatus::InvalidArguments;
    }
    if (cfg_.M == 0u || slice_bytes == 0u) return CodecStatus::Ok;
    for (uint32_t r = 0u; r < cfg_.M; ++r) {
        if (!parity_out[r]) return CodecStatus::InvalidArguments;
    }

    const size_t req_ws = workspace_bytes(slice_bytes);
    if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (req_ws > 0u && (!workspace.data() || !is_aligned64_ptr(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
    }
    CheckedWorkspaceLayout lay(workspace.data(), workspace.capacity_bytes());
    const DirectGF256Scratch ws_s =
        layout_direct_gf256_ws(lay, cfg_.K, cfg_.M, cfg_.chunk_bytes, slice_bytes);
    if (lay.overflow) return CodecStatus::WorkspaceTooSmall;

    uint32_t sd = 0u;
    for (uint32_t j = 0u; j < cfg_.K; ++j) {
        if (data_shards[j] != nullptr) {
            ws_s.srcs_buf[sd] = static_cast<const uint8_t*>(data_shards[j]) + byte_offset;
            ws_s.surv_data[sd] = j;
            ++sd;
        }
    }
    if (sd == 0u) {
        for (uint32_t r = 0u; r < cfg_.M; ++r) std::memset(parity_out[r], 0, slice_bytes);
        return CodecStatus::Ok;
    }

    const size_t cb = cfg_.chunk_bytes;
    if (is_raid5_fastpath_) {
        run_stripe_parallel(sd, slice_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0u; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0u; jb < sd; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, sd - jb);
                    raid5_xor_stripe(parity_out[0], ws_s.srcs_buf + jb, jcnt, off + sub, slen,
                                     jb == 0u);
                }
            }
        });
        return CodecStatus::Ok;
    }

    if (is_raid6_fastpath_) {
        for (uint32_t c = 0u; c < sd; ++c) {
            ws_s.coefs_buf[c] = raid6_q_coefs_[ws_s.surv_data[c]];
        }
        run_stripe_parallel(sd, slice_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0u; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0u; jb < sd; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, sd - jb);
                    raid6_pq_stripe(parity_out[0], parity_out[1], ws_s.srcs_buf + jb,
                                    ws_s.coefs_buf + jb, jcnt, off + sub, slen, jb == 0u);
                }
            }
        }, /*num_dst=*/2u);
        return CodecStatus::Ok;
    }

    const uint8_t* mat_ptr = parity_mat_.data();
    const bool col0_ones = col0_ones_ && (data_shards[0] != nullptr);
    if (sd < cfg_.K) {
        for (uint32_t r = 0u; r < cfg_.M; ++r) {
            const uint8_t* prow = parity_mat_.data() + static_cast<size_t>(r) * cfg_.K;
            uint8_t* drow = ws_s.syn_mat + static_cast<size_t>(r) * sd;
            for (uint32_t c = 0u; c < sd; ++c) drow[c] = prow[ws_s.surv_data[c]];
        }
        mat_ptr = ws_s.syn_mat;
    }
    // Keep Shard-EC syndrome generation on slot 0's CCD when total work < 2 MiB
    // (matching shard_ec_thread_cap's two_ccd_bytes so syn_buf stays 100% hot in one
    // CCD L3 across encode_slice_zero_null -> xor_or_reduce -> verify -> commit).
    uint32_t syn_active_t = compute_direct_active_threads(sd, slice_bytes, pool, cfg_.M);
    if (pool != nullptr && syn_active_t > 1u) {
        const uint64_t n_syn = static_cast<uint64_t>(sd) + static_cast<uint64_t>(cfg_.M);
        const uint64_t s64 = static_cast<uint64_t>(slice_bytes);
        const uint64_t total_work =
            (n_syn != 0ull && s64 > std::numeric_limits<uint64_t>::max() / n_syn)
                ? std::numeric_limits<uint64_t>::max()
                : (n_syn * s64);
        const uint32_t ccd0_team = pool->thread_context(0u).ccd_team_size;
        if (total_work < (uint64_t{2u} * 1024u * 1024u) && ccd0_team > 0u &&
            syn_active_t > ccd0_team) {
            syn_active_t = ccd0_team;
        }
    }
    run_matmul_2d_parallel_active(syn_active_t, cfg_.M, slice_bytes, pool,
                                  [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                                      gf256_matmul_dispatch_range(
                                          parity_out + r0, rcnt, ws_s.srcs_buf, sd,
                                          mat_ptr + static_cast<size_t>(r0) * sd, off, len, cb,
                                          /*row0_is_ones=*/(r0 == 0u && row0_ones_), /*col0_is_ones=*/col0_ones);
                                  });
    return CodecStatus::Ok;
}

// ============================================================================
// Regime0DirectGF65536 Implementation
// ============================================================================

Regime0DirectGF65536::Regime0DirectGF65536(uint32_t N,
                                           uint32_t K,
                                           uint8_t alpha,
                                           bool planar_altmap,
                                           uint32_t chunk_bytes,
                                           std::vector<uint16_t> custom_eval_points)
    : alpha_(alpha), planar_altmap_(planar_altmap) {
    if (N == 0 || K == 0 || K > N || N > 65536) {
        { valid_ = false; return; }
    }
    if (!gf65536_is_valid_alpha(alpha)) {
        { valid_ = false; return; }
    }
    const uint32_t M = N - K;
    cfg_.family = CodecFamily::Regime0_AffineGFNI;
    cfg_.N = N;
    cfg_.K = K;
    cfg_.M = M;
    cfg_.symbol_bits = 16;
    cfg_.stage_radices[0] = StageRadix::DirectMatrix;
    cfg_.num_stages = 1;
    cfg_.chunk_bytes = static_cast<uint32_t>(clamp_chunk_bytes(chunk_bytes));
    cfg_.use_planar_layout = planar_altmap;
    cfg_.basis.field_bits = 16;
    cfg_.basis.tower_alpha = alpha;
    {
        const auto topo = discover_topology();
        if (topo.caches.l3_bytes_per_ccd >= (1ULL << 20)) {
            hw_l3_bytes_per_ccd_ = static_cast<size_t>(topo.caches.l3_bytes_per_ccd);
        }
    }

    if (!custom_eval_points.empty()) {
        valid_ = false;
        return;
    }

    if (!parity_mat_.try_assign(static_cast<size_t>(M) * K, uint16_t{0})) {
        oom_ = true;
        valid_ = false;
        return;
    }
    if (M == 0) {
        set_repair_plan_vtable(&Regime0RepairAccess::vtable_gf65536, nullptr);
        return;
    }

    if (M == 1) {
        is_raid5_fastpath_ = true;
        row0_ones_ = true;
        col0_ones_ = true;
        std::fill(parity_mat_.begin(), parity_mat_.end(), uint16_t{1});
        set_repair_plan_vtable(&Regime0RepairAccess::vtable_gf65536, nullptr);
        return;
    }

    // Row-0 & Col-0 All-Ones Normalized Cauchy matrix over GF(2^16) (M >= 2):
    //   C'[r, j] = ((K + r) / K) * (K ^ j) / ((K + r) ^ j)
    const uint16_t k16 = static_cast<uint16_t>(K);
    const uint16_t inv_k16 = tower_inv(k16, alpha_);
    for (uint32_t r = 0; r < M; ++r) {
        const uint16_t xr = static_cast<uint16_t>(K + r);
        const uint16_t row_scale = tower_mul(xr, inv_k16, alpha_);
        for (uint32_t j = 0; j < K; ++j) {
            const uint16_t yj = static_cast<uint16_t>(j);
            const uint16_t num = tower_mul(row_scale, static_cast<uint16_t>(k16 ^ yj), alpha_);
            const uint16_t inv_den = tower_inv(static_cast<uint16_t>(xr ^ yj), alpha_);
            parity_mat_[static_cast<size_t>(r) * K + j] = tower_mul(num, inv_den, alpha_);
        }
    }
    row0_ones_ = direct_row0_all_ones_u16(parity_mat_, cfg_.K, cfg_.M);
    col0_ones_ = direct_col0_all_ones_u16(parity_mat_, cfg_.K, cfg_.M);
    is_norm_cauchy_ = direct_is_normalized_cauchy_u16(
        parity_mat_, cfg_.K, cfg_.M, alpha_, is_raid5_fastpath_);
    set_repair_plan_vtable(&Regime0RepairAccess::vtable_gf65536, nullptr);
}

size_t Regime0DirectGF65536::workspace_bytes(size_t shard_bytes) const noexcept {
    if (cfg_.M == 0u || shard_bytes == 0u) return 0u;
    CheckedWorkspaceLayout lay;
    (void)layout_direct_gf65536_ws(lay, cfg_.K, cfg_.M, cfg_.chunk_bytes, shard_bytes);
    return lay.total_bytes();
}

size_t Regime0DirectGF65536::verify_workspace_bytes(size_t shard_bytes) const noexcept {
    if (cfg_.M <= 1u || shard_bytes == 0u || cfg_.K <= kDirectGF16VerifyStackMaxK) return 0u;
    // Large K > 1024 only needs the K-entry shifted source pointer table!
    CheckedWorkspaceLayout lay;
    (void)lay.alloc_array<const uint8_t*>(cfg_.K);
    return lay.total_bytes();
}

CodecStatus Regime0DirectGF65536::encode(const uint8_t* const* data_shards,
                                         uint8_t* const* parity_shards,
                                         size_t shard_bytes,
                                         CodecWorkspace& /*workspace*/,
                                         PinnedThreadPool* pool) const {
    if (!valid_) return CodecStatus::InvalidArguments;
    if ((shard_bytes & 1u) != 0u) {
        return CodecStatus::InvalidArguments;
    }
    if (cfg_.M == 0 || shard_bytes == 0) {
        return CodecStatus::Ok;
    }
    if (!data_shards || !parity_shards) {
        return CodecStatus::InvalidArguments;
    }
    for (uint32_t j = 0; j < cfg_.K; ++j) {
        if (!data_shards[j]) return CodecStatus::InvalidArguments;
    }
    for (uint32_t r = 0; r < cfg_.M; ++r) {
        if (!parity_shards[r]) return CodecStatus::InvalidArguments;
    }

    const size_t cb = cfg_.chunk_bytes;
    if (is_raid5_fastpath_) {
        const bool use_nt_r5 = r0_should_use_nt_single_pass(
            cfg_.K, shard_bytes, hw_l3_bytes_per_ccd_, pool, cfg_.nt_policy, kSourceBatch);
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0; jb < cfg_.K; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                    raid5_xor_stripe(parity_shards[0], data_shards + jb, jcnt, off + sub, slen,
                                     jb == 0, use_nt_r5 && (jb + jcnt == cfg_.K));
                }
            }
        });
        return CodecStatus::Ok;
    }
    const bool use_nt =
        r0_should_use_nt(cfg_.N, shard_bytes, hw_l3_bytes_per_ccd_, pool, cfg_.nt_policy);

    run_matmul_2d_parallel(cfg_.K, cfg_.M, shard_bytes, pool,
                           [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                               gf65536_matmul_dispatch_range(
                                   parity_shards + r0, rcnt, data_shards, cfg_.K,
                                   parity_mat_.data() + static_cast<size_t>(r0) * cfg_.K, alpha_,
                                   off, len, planar_altmap_, cb,
                                   /*row0_is_ones=*/(r0 == 0u && row0_ones_),
                                   /*col0_is_ones=*/col0_ones_,
                                   /*nt_store=*/use_nt);
                           });
    return CodecStatus::Ok;
}

CodecStatus Regime0DirectGF65536::encode_prevalidated(const uint8_t* const* data_u8,
                                                      const void* const* /*data_vp*/,
                                                      uint8_t* const* par_u8,
                                                      void* const* /*par_vp*/,
                                                      size_t shard_bytes,
                                                      CodecWorkspace& /*workspace*/,
                                                      PinnedThreadPool* pool) const {
    if (!valid_) return CodecStatus::InvalidArguments;
    if (!data_u8 || !par_u8) {
        return CodecStatus::UnsupportedConfig;
    }
    if (cfg_.M == 0u || shard_bytes == 0u) {
        return CodecStatus::Ok;
    }
    const size_t cb = cfg_.chunk_bytes;
    if (is_raid5_fastpath_) {
        const bool use_nt_r5 = r0_should_use_nt_single_pass(
            cfg_.K, shard_bytes, hw_l3_bytes_per_ccd_, pool, cfg_.nt_policy, kSourceBatch);
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0; jb < cfg_.K; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                    raid5_xor_stripe(par_u8[0], data_u8 + jb, jcnt, off + sub, slen, jb == 0,
                                     use_nt_r5 && (jb + jcnt == cfg_.K));
                }
            }
        });
        return CodecStatus::Ok;
    }
    const bool use_nt =
        r0_should_use_nt(cfg_.N, shard_bytes, hw_l3_bytes_per_ccd_, pool, cfg_.nt_policy);
    if (pool == nullptr || pool->num_threads() <= 1u) [[likely]] {
        gf65536_matmul_dispatch_range(
            par_u8, cfg_.M, data_u8, cfg_.K, parity_mat_.data(), alpha_,
            size_t{0}, shard_bytes, planar_altmap_, cb, row0_ones_, col0_ones_, use_nt);
        return CodecStatus::Ok;
    }
    run_matmul_2d_parallel(cfg_.K, cfg_.M, shard_bytes, pool,
                           [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                               gf65536_matmul_dispatch_range(
                                   par_u8 + r0, rcnt, data_u8, cfg_.K,
                                   parity_mat_.data() + static_cast<size_t>(r0) * cfg_.K, alpha_,
                                   off, len, planar_altmap_, cb,
                                   /*row0_is_ones=*/(r0 == 0u && row0_ones_),
                                   /*col0_is_ones=*/col0_ones_,
                                   /*nt_store=*/use_nt);
                           });
    return CodecStatus::Ok;
}

CodecStatus Regime0DirectGF65536::decode(uint8_t* const* shards,
                                         const uint8_t* erased_mask,
                                         size_t shard_bytes,
                                         CodecWorkspace& workspace,
                                         PinnedThreadPool* pool,
                                         DecodeMode mode) const {
    return exec_repair_main(shards, erased_mask, shard_bytes, workspace, pool, mode);
}

CHEETAH_NOINLINE CodecStatus Regime0DirectGF65536::exec_repair_main(uint8_t* const* shards,
                                                                    const uint8_t* erased_mask,
                                                                    size_t shard_bytes,
                                                                    CodecWorkspace& workspace,
                                                                    PinnedThreadPool* pool,
                                                                    DecodeMode mode) const {
    if (!valid_) return CodecStatus::InvalidArguments;
    if ((shard_bytes & 1u) != 0u || !shards || !erased_mask) {
        return CodecStatus::InvalidArguments;
    }
    if (mode != DecodeMode::RecoverAllErased && mode != DecodeMode::RecoverDataOnly) {
        return CodecStatus::InvalidArguments;
    }
    uint32_t erased_count = 0u;
    uint32_t ed_cnt = 0u;
    const bool recover_all = (mode == DecodeMode::RecoverAllErased);
    for (uint32_t i = 0; i < cfg_.N; ++i) {
        const bool is_erased = (erased_mask[i] != 0);
        if (is_erased) {
            ++erased_count;
            if (i < cfg_.K) ++ed_cnt;
        }
        const bool need = !is_erased || recover_all || (i < cfg_.K);
        if (need) {
            if (!shards[i]) return CodecStatus::InvalidArguments;
        }
    }
    if (erased_count > cfg_.M) {
        return CodecStatus::TooManyErasures;
    }
    if (erased_count == 0 || shard_bytes == 0) {
        return CodecStatus::Ok;
    }
    if (mode == DecodeMode::RecoverDataOnly && ed_cnt == 0) {
        return CodecStatus::Ok;
    }

    const size_t req_ws = Regime0DirectGF65536::workspace_bytes(shard_bytes);
    if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (req_ws > 0u && (!workspace.data() || !is_aligned64_ptr(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
    }

    CheckedWorkspaceLayout lay(workspace.data(), workspace.capacity_bytes());
    const DirectGF65536Scratch ws_s =
        layout_direct_gf65536_ws(lay, cfg_.K, cfg_.M, cfg_.chunk_bytes, shard_bytes);
    if (lay.overflow) {
        return CodecStatus::WorkspaceTooSmall;
    }

    uint32_t* erased_data = ws_s.erased_data;
    uint32_t* surv_data = ws_s.surv_data;
    uint32_t* erased_parity = ws_s.erased_parity;
    uint32_t* surv_parity = ws_s.surv_parity;
    const uint8_t** srcs_buf = ws_s.srcs_buf;

    uint32_t ed = 0, sd = 0, ep = 0, sp = 0;
    for (uint32_t i = 0; i < cfg_.N; ++i) {
        if (erased_mask[i] != 0) {
            if (i < cfg_.K) erased_data[ed++] = i;
            else erased_parity[ep++] = i - cfg_.K;
        } else {
            if (i < cfg_.K) surv_data[sd++] = i;
            else surv_parity[sp++] = i - cfg_.K;
        }
    }

    const size_t cb = cfg_.chunk_bytes;
    if (is_raid5_fastpath_) {
        const uint32_t target = (ed > 0) ? erased_data[0] : cfg_.K;
        if (target == cfg_.K && mode == DecodeMode::RecoverDataOnly) {
            return CodecStatus::Ok;
        }
        uint32_t scnt = 0;
        for (uint32_t i = 0; i < cfg_.N; ++i) {
            if (i != target) srcs_buf[scnt++] = shards[i];
        }
        const bool use_nt = r0_should_use_nt_single_pass(
            scnt, shard_bytes, hw_l3_bytes_per_ccd_, pool, cfg_.nt_policy, kSourceBatch);
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0; jb < scnt; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, scnt - jb);
                    raid5_xor_stripe(shards[target], srcs_buf + jb, jcnt, off + sub, slen,
                                     jb == 0, use_nt && (jb + jcnt == scnt));
                }
            }
        });
        return CodecStatus::Ok;
    }

    return exec_repair_gen(shards, shard_bytes, pool, mode, &ws_s, ed, sd, ep, sp);
}

CHEETAH_NOINLINE CodecStatus Regime0DirectGF65536::exec_repair_gen(uint8_t* const* shards,
                                                                   size_t shard_bytes,
                                                                   PinnedThreadPool* pool,
                                                                   DecodeMode mode,
                                                                   const void* ws_s_ptr,
                                                                   uint32_t ed,
                                                                   uint32_t sd,
                                                                   uint32_t ep,
                                                                   uint32_t sp) const {
    const auto& ws_s = *static_cast<const DirectGF65536Scratch*>(ws_s_ptr);
    uint32_t* erased_data = ws_s.erased_data;
    uint32_t* surv_data = ws_s.surv_data;
    uint32_t* erased_parity = ws_s.erased_parity;
    uint32_t* surv_parity = ws_s.surv_parity;
    const uint8_t** srcs_buf = ws_s.srcs_buf;
    const size_t cb = cfg_.chunk_bytes;
    (void)erased_parity;
    uint16_t* syn_mat = ws_s.syn_mat;
    const bool row0_ones = row0_ones_;
    const bool col0_ones = col0_ones_;

    if (ed > 0) {
        if (sp < ed) {
            return CodecStatus::TooManyErasures;
        }
        const bool use_nt_data =
            r0_should_use_nt_force_only(shard_bytes, cfg_.nt_policy) &&
            !(mode == DecodeMode::RecoverAllErased && ep > 0u);
        bool handled_fast = false;

        if (ed == 1u) {
            const uint32_t ea = erased_data[0];
            if (row0_ones && surv_parity[0] == 0u) {
                if (sd == 0u) {
                    run_stripe_parallel(1u, shard_bytes, pool, [&](size_t off, size_t len) {
                        copy_buf_to_stripe(shards[ea] + off, shards[cfg_.K] + off, len, use_nt_data);
                    });
                } else {
                    for (uint32_t c = 0u; c < sd; ++c) srcs_buf[c] = shards[surv_data[c]];
                    srcs_buf[sd] = shards[cfg_.K];
                    const uint32_t scnt = sd + 1u;
                    run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                        for (size_t sub = 0u; sub < len; sub += cb) {
                            const size_t slen = std::min(cb, len - sub);
                            for (uint32_t jb = 0u; jb < scnt; jb += kSourceBatch) {
                                const uint32_t jcnt = std::min(kSourceBatch, scnt - jb);
                                raid5_xor_stripe(shards[ea], srcs_buf + jb, jcnt, off + sub, slen,
                                                 jb == 0u, use_nt_data && (jb + jcnt == scnt));
                            }
                        }
                    });
                }
                handled_fast = true;
            } else {
                const uint32_t r_sel = surv_parity[0];
                const uint16_t* prow = parity_mat_.data() + static_cast<size_t>(r_sel) * cfg_.K;
                const uint16_t g_ea = prow[ea];
                if (g_ea == 0u) return CodecStatus::InternalError;
                const uint16_t inv_ga = tower_inv(g_ea, alpha_);
                for (uint32_t c = 0u; c < sd; ++c) {
                    srcs_buf[c] = shards[surv_data[c]];
                    syn_mat[c] = tower_mul(prow[surv_data[c]], inv_ga, alpha_);
                }
                srcs_buf[sd] = shards[cfg_.K + r_sel];
                syn_mat[sd] = inv_ga;
                const uint32_t scnt = sd + 1u;
                uint8_t* dst1[1] = {shards[ea]};
                run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                    gf65536_matmul_dispatch_range(dst1, 1u, srcs_buf, scnt, syn_mat, alpha_, off,
                                                  len, planar_altmap_, cb, /*row0_is_ones=*/false,
                                                  /*col0_is_ones=*/false, /*nt_store=*/use_nt_data);
                });
                handled_fast = true;
            }
        } else if (ed == 2u && row0_ones && surv_parity[0] == 0u) {
            const uint32_t ea = erased_data[0];
            const uint32_t eb = erased_data[1];
            const uint32_t r1 = surv_parity[1];
            const uint16_t* prow1 = parity_mat_.data() + static_cast<size_t>(r1) * cfg_.K;
            const uint16_t ga = prow1[ea];
            const uint16_t gb = prow1[eb];
            if (ga != gb) {
                const uint16_t inv_diff = tower_inv(static_cast<uint16_t>(ga ^ gb), alpha_);
                for (uint32_t c = 0u; c < sd; ++c) {
                    srcs_buf[c] = shards[surv_data[c]];
                    syn_mat[c] = uint16_t{1u};
                    syn_mat[sd + c] = prow1[surv_data[c]];
                }
                const bool syn_col0 = (col0_ones && sd > 0u && surv_data[0] == 0u);
                uint8_t* dst2[2] = {shards[ea], shards[eb]};
                if (use_nt_data) {
                    run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) noexcept {
                        constexpr uint32_t kSrcB = 24u;
                        constexpr size_t kNtStg = 256u;
                        alignas(64) uint8_t stg_a[kNtStg];
                        alignas(64) uint8_t stg_b[kNtStg];
                        alignas(64) uint8_t tmp_ab[2u * kNtStg];
                        uint16_t sub_mat[2u * kSrcB];
                        const uint8_t* bsrcs[kSrcB];
                        uint8_t* stg_dst2[2] = {stg_a, stg_b};
                        uint8_t* tmp_dst2[2] = {tmp_ab, tmp_ab + kNtStg};
                        for (size_t s2 = 0u; s2 < len; s2 += kNtStg) {
                            const size_t s2len = std::min(kNtStg, len - s2);
                            const size_t cur = off + s2;
                            if (sd == 0u) {
                                copy_shard_avx2(stg_a, shards[cfg_.K] + cur, s2len);
                                copy_shard_avx2(stg_b, shards[cfg_.K + r1] + cur, s2len);
                            } else {
                                for (uint32_t jb = 0u; jb < sd; jb += kSrcB) {
                                    const uint32_t jcnt = std::min<uint32_t>(kSrcB, sd - jb);
                                    for (uint32_t u = 0u; u < jcnt; ++u) {
                                        bsrcs[u] = srcs_buf[jb + u] + cur;
                                    }
                                    std::memcpy(sub_mat, syn_mat + jb,
                                                static_cast<size_t>(jcnt) * sizeof(uint16_t));
                                    std::memcpy(sub_mat + jcnt, syn_mat + sd + jb,
                                                static_cast<size_t>(jcnt) * sizeof(uint16_t));
                                    gf65536_matmul_dispatch_range(
                                        (jb == 0u) ? stg_dst2 : tmp_dst2, 2u, bsrcs, jcnt, sub_mat,
                                        alpha_, 0u, s2len, planar_altmap_, kNtStg,
                                        /*row0_is_ones=*/true,
                                        /*col0_is_ones=*/(jb == 0u && syn_col0));
                                    if (jb > 0u) {
                                        const uint8_t* xp0[1] = {tmp_dst2[0]};
                                        const uint8_t* xp1[1] = {tmp_dst2[1]};
                                        raid5_xor_stripe(stg_a, xp0, 1u, 0u, s2len, false);
                                        raid5_xor_stripe(stg_b, xp1, 1u, 0u, s2len, false);
                                    }
                                }
                                const uint8_t* p0_only[1] = {shards[cfg_.K] + cur};
                                const uint8_t* p1_only[1] = {shards[cfg_.K + r1] + cur};
                                raid5_xor_stripe(stg_a, p0_only, 1u, 0u, s2len, false);
                                raid5_xor_stripe(stg_b, p1_only, 1u, 0u, s2len, false);
                            }
                            solve_two_data_inplace_gf65536_gfni(stg_a, stg_b, ga, inv_diff, alpha_,
                                                                planar_altmap_, 0u, s2len);
                            copy_buf_to_stripe(shards[ea] + cur, stg_a, s2len, true);
                            copy_buf_to_stripe(shards[eb] + cur, stg_b, s2len, true);
                        }
                    }, /*num_dst=*/2u);
                } else {
                    run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) noexcept {
                    for (size_t sub = 0u; sub < len; sub += cb) {
                        const size_t slen = std::min(cb, len - sub);
                        if (sd == 0u) {
                            copy_shard_avx2(shards[ea] + off + sub, shards[cfg_.K] + off + sub, slen);
                            copy_shard_avx2(shards[eb] + off + sub,
                                            shards[cfg_.K + r1] + off + sub, slen);
                        } else {
                            gf65536_matmul_dispatch_range(dst2, 2u, srcs_buf, sd, syn_mat, alpha_,
                                                          off + sub, slen, planar_altmap_, slen,
                                                          /*row0_is_ones=*/true,
                                                          /*col0_is_ones=*/syn_col0);
                            const uint8_t* p0_only[1] = {shards[cfg_.K]};
                            const uint8_t* p1_only[1] = {shards[cfg_.K + r1]};
                            raid5_xor_stripe(shards[ea], p0_only, 1u, off + sub, slen, false);
                            raid5_xor_stripe(shards[eb], p1_only, 1u, off + sub, slen, false);
                        }
                        solve_two_data_inplace_gf65536_gfni(shards[ea], shards[eb], ga, inv_diff,
                                                            alpha_, planar_altmap_, off + sub, slen);
                    }
                    }, /*num_dst=*/2u);
                }
                handled_fast = true;
            }
        }
        if (!handled_fast) {
            const CodecStatus schur_st =
                exec_repair_gen_schur(shards, shard_bytes, pool, ws_s_ptr, ed, sd, use_nt_data);
            if (schur_st != CodecStatus::Ok) return schur_st;
        }
    }

    if (mode == DecodeMode::RecoverAllErased && ep > 0) {
        const bool use_nt_par =
            r0_should_use_nt(cfg_.N, shard_bytes, hw_l3_bytes_per_ccd_, pool, cfg_.nt_policy);
        exec_repair_gen_par(shards, shard_bytes, pool, ws_s_ptr, ep, use_nt_par);
    }
    return CodecStatus::Ok;
}

CHEETAH_NOINLINE CodecStatus Regime0DirectGF65536::exec_repair_gen_schur(uint8_t* const* shards,
                                                                         size_t shard_bytes,
                                                                         PinnedThreadPool* pool,
                                                                         const void* ws_s_ptr,
                                                                         uint32_t ed,
                                                                         uint32_t sd,
                                                                         bool use_nt) const {
    const auto& ws_s = *static_cast<const DirectGF65536Scratch*>(ws_s_ptr);
    uint32_t* erased_data = ws_s.erased_data;
    uint32_t* surv_data = ws_s.surv_data;
    uint32_t* surv_parity = ws_s.surv_parity;
    const uint8_t** srcs_buf = ws_s.srcs_buf;
    const size_t cb = cfg_.chunk_bytes;
    uint16_t* b_mat = ws_s.b_mat;
    uint16_t* b_inv = ws_s.b_inv;
    uint16_t* syn_mat = ws_s.syn_mat;
    uint8_t** dst_ptrs = ws_s.dst_ptrs;
    const uint8_t** syn_rptrs = ws_s.syn_rptrs;
    const bool has_syn_buf = ws_s.has_syn_buf;
    const bool row0_ones = row0_ones_;
    const bool col0_ones = col0_ones_;
    const bool is_norm_cauchy = is_norm_cauchy_;
    {
            bool inv_ok = false;
            if (is_norm_cauchy) {
                inv_ok = gf65536_invert_cauchy_normalized_ws(b_inv, b_mat, parity_mat_.data(),
                                                             erased_data, surv_parity, ed, cfg_.K,
                                                             alpha_);
            }
            if (!inv_ok) {
                for (uint32_t a = 0; a < ed; ++a) {
                    const uint16_t* prow =
                        parity_mat_.data() + static_cast<size_t>(surv_parity[a]) * cfg_.K;
                    for (uint32_t b = 0; b < ed; ++b) {
                        b_mat[static_cast<size_t>(a) * ed + b] = prow[erased_data[b]];
                    }
                }
                if (!gf65536_invert_matrix_ws(b_mat, b_inv, ed, alpha_)) {
                    return CodecStatus::InternalError;
                }
            }
            for (uint32_t a = 0; a < ed; ++a) {
                dst_ptrs[a] = shards[erased_data[a]];
            }

            if (sd == 0) {
                for (uint32_t a = 0; a < ed; ++a) {
                    syn_rptrs[a] = shards[cfg_.K + surv_parity[a]];
                }
                run_matmul_2d_parallel(cfg_.K, ed, shard_bytes, pool,
                                       [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                                           gf65536_matmul_dispatch_range(
                                               dst_ptrs + r0, rcnt, syn_rptrs, ed,
                                               b_inv + static_cast<size_t>(r0) * ed, alpha_, off,
                                               len, planar_altmap_, cb, /*row0_is_ones=*/false,
                                               /*col0_is_ones=*/false, /*nt_store=*/use_nt);
                                       });
            } else {
                for (uint32_t c = 0; c < sd; ++c) {
                    srcs_buf[c] = shards[surv_data[c]];
                }
                for (uint32_t a = 0; a < ed; ++a) {
                    const uint16_t* prow =
                        parity_mat_.data() + static_cast<size_t>(surv_parity[a]) * cfg_.K;
                    uint16_t* srow = syn_mat + static_cast<size_t>(a) * sd;
                    for (uint32_t c = 0; c < sd; ++c) {
                        srow[c] = prow[surv_data[c]];
                    }
                }
                const bool syn_row0_ones = (row0_ones && surv_parity[0] == 0u);
                const bool syn_col0_ones = (col0_ones && surv_data[0] == 0u);

                const uint32_t active_t = compute_direct_active_threads(cfg_.K, shard_bytes, pool, ed);
                const bool use_two_phase =
                    has_syn_buf &&
                    (ed > 16u ||
                     (active_t > 1u && (shard_bytes / 64u) < active_t && ed > 1u));
                if (!use_two_phase) {
                    run_stripe_parallel_active(active_t, shard_bytes, pool, [&](size_t off, size_t len) {
                        constexpr size_t kSub = 64;
                        alignas(64) uint8_t stack_syn[16u * kSub];
                        uint8_t* dst_sub_ptrs[16];
                        const uint8_t* syn_ptrs[16];

                        for (size_t outer = 0; outer < len; outer += cb) {
                            const size_t olen = std::min(cb, len - outer);
                            gf65536_matmul_dispatch_range(dst_ptrs, ed, srcs_buf, sd,
                                                          syn_mat, alpha_, off + outer, olen,
                                                          planar_altmap_, olen,
                                                          syn_row0_ones, syn_col0_ones);
                            for (uint32_t a = 0; a < ed; ++a) {
                                const uint8_t* p_one[1] = {shards[cfg_.K + surv_parity[a]]};
                                raid5_xor_stripe(dst_ptrs[a], p_one, 1, off + outer, olen, false);
                            }
                            for (size_t sub = 0; sub < olen; sub += kSub) {
                                const size_t slen = std::min(kSub, olen - sub);
                                const size_t cur = off + outer + sub;
                                for (uint32_t a = 0; a < ed; ++a) {
                                    uint8_t* buf = stack_syn + static_cast<size_t>(a) * slen;
                                    copy_shard_avx2(buf, dst_ptrs[a] + cur, slen);
                                    syn_ptrs[a] = buf;
                                    dst_sub_ptrs[a] = dst_ptrs[a] + cur;
                                }
                                gf65536_matmul_dispatch_range(dst_sub_ptrs, ed, syn_ptrs,
                                                              ed, b_inv, alpha_, 0, slen,
                                                              planar_altmap_, slen,
                                                              /*row0_is_ones=*/false,
                                                              /*col0_is_ones=*/false,
                                                              /*nt_store=*/use_nt);
                            }
                        }
                    });
                } else {
                    exec_repair_gen_schur_2p(shards, shard_bytes, pool, ws_s_ptr, ed, sd, active_t,
                                             syn_row0_ones, syn_col0_ones, use_nt);
                }
            }
    }
    return CodecStatus::Ok;
}

CHEETAH_NOINLINE void Regime0DirectGF65536::exec_repair_gen_schur_2p(uint8_t* const* shards,
                                                                     size_t shard_bytes,
                                                                     PinnedThreadPool* pool,
                                                                     const void* ws_s_ptr,
                                                                     uint32_t ed,
                                                                     uint32_t sd,
                                                                     uint32_t active_t,
                                                                     bool syn_row0_ones,
                                                                     bool syn_col0_ones,
                                                                     bool use_nt) const {
    const auto& ws_s = *static_cast<const DirectGF65536Scratch*>(ws_s_ptr);
    uint32_t* surv_parity = ws_s.surv_parity;
    const uint8_t** srcs_buf = ws_s.srcs_buf;
    const size_t cb = cfg_.chunk_bytes;
    uint16_t* b_inv = ws_s.b_inv;
    uint16_t* syn_mat = ws_s.syn_mat;
    uint8_t** dst_ptrs = ws_s.dst_ptrs;
    uint8_t** syn_wptrs = ws_s.syn_wptrs;
    const uint8_t** syn_rptrs = ws_s.syn_rptrs;
    const uint8_t** shifted_srcs = ws_s.shifted_srcs;
    uint8_t** shifted_dsts = ws_s.shifted_dsts;
    uint8_t* syn_buf = ws_s.syn_buf;
    const size_t syn_tile = ws_s.syn_tile;
    for (uint32_t a = 0; a < ed; ++a) {
        syn_wptrs[a] = syn_buf + static_cast<size_t>(a) * syn_tile;
        syn_rptrs[a] = syn_wptrs[a];
    }
    for (size_t s_off = 0u; s_off < shard_bytes; s_off += syn_tile) {
        const size_t cur_len = std::min(syn_tile, shard_bytes - s_off);
        for (uint32_t c = 0; c < sd; ++c) shifted_srcs[c] = srcs_buf[c] + s_off;
        for (uint32_t a = 0; a < ed; ++a) shifted_dsts[a] = dst_ptrs[a] + s_off;
        run_matmul_2d_parallel_active(
            active_t, ed, cur_len, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                gf65536_matmul_dispatch_range(syn_wptrs + r0, rcnt, shifted_srcs, sd,
                                              syn_mat + static_cast<size_t>(r0) * sd,
                                              alpha_, off, len, planar_altmap_, cb,
                                              /*row0_is_ones=*/(syn_row0_ones && r0 == 0u),
                                              /*col0_is_ones=*/syn_col0_ones);
                for (uint32_t r = 0; r < rcnt; ++r) {
                    const uint8_t* p_one[1] = {shards[cfg_.K + surv_parity[r0 + r]] + s_off};
                    raid5_xor_stripe(syn_wptrs[r0 + r], p_one, 1, off, len, false);
                }
            });
        run_matmul_2d_parallel_active(
            active_t, ed, cur_len, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                gf65536_matmul_dispatch_range(shifted_dsts + r0, rcnt, syn_rptrs, ed,
                                              b_inv + static_cast<size_t>(r0) * ed,
                                              alpha_, off, len, planar_altmap_, cb,
                                              /*row0_is_ones=*/false, /*col0_is_ones=*/false,
                                              /*nt_store=*/use_nt);
            });
    }
}

CHEETAH_NOINLINE void Regime0DirectGF65536::exec_repair_gen_par(uint8_t* const* shards,
                                                                size_t shard_bytes,
                                                                PinnedThreadPool* pool,
                                                                const void* ws_s_ptr,
                                                                uint32_t ep,
                                                                bool use_nt) const {
    const auto& ws_s = *static_cast<const DirectGF65536Scratch*>(ws_s_ptr);
    uint32_t* erased_parity = ws_s.erased_parity;
    uint16_t* syn_mat = ws_s.syn_mat;
    uint8_t** dst_ptrs = ws_s.dst_ptrs;
    const size_t cb = cfg_.chunk_bytes;
    const bool row0_ones = row0_ones_;
    const bool col0_ones = col0_ones_;
    {
        if (ep == 1u && row0_ones && erased_parity[0] == 0u) {
            const bool use_nt_ep1 = r0_should_use_nt_force_only(shard_bytes, cfg_.nt_policy);
            run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                for (size_t sub = 0u; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    for (uint32_t jb = 0u; jb < cfg_.K; jb += kSourceBatch) {
                        const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                        raid5_xor_stripe(shards[cfg_.K], shards + jb, jcnt, off + sub, slen,
                                         jb == 0u, use_nt_ep1 && (jb + jcnt == cfg_.K));
                    }
                }
            });
        } else {
            for (uint32_t r = 0; r < ep; ++r) {
                const uint32_t pidx = erased_parity[r];
                dst_ptrs[r] = shards[cfg_.K + pidx];
                std::memcpy(syn_mat + static_cast<size_t>(r) * cfg_.K,
                            parity_mat_.data() + static_cast<size_t>(pidx) * cfg_.K,
                            cfg_.K * sizeof(uint16_t));
            }
            run_matmul_2d_parallel(
                cfg_.K, ep, shard_bytes, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                    gf65536_matmul_dispatch_range(dst_ptrs + r0, rcnt, shards, cfg_.K,
                                                  syn_mat + static_cast<size_t>(r0) * cfg_.K,
                                                  alpha_, off, len, planar_altmap_, cb,
                                                  /*row0_is_ones=*/(row0_ones && erased_parity[r0] == 0u),
                                                  /*col0_is_ones=*/col0_ones,
                                                  /*nt_store=*/use_nt);
                });
        }
    }

}

ShardECWireDescriptor Regime0DirectGF65536::describe_shard_ec() const noexcept {
    ShardECWireDescriptor d{};
    d.family = ShardECFamily::DirectGF16;
    d.supports_verify = (cfg_.M > 0u);
    d.supports_correct = (cfg_.M > 0u);
    d.field_bits = 16u;
    d.sym_bytes = 2u;
    d.packet_bytes = 64u;
    d.planar_altmap = planar_altmap_;
    d.tower_alpha = alpha_;
    d.K = cfg_.K;
    d.R = cfg_.M;
    d.N = cfg_.N;
    d.eff_cap = 65536u;
    d.is_highrate = (cfg_.M <= cfg_.K);
    d.is_raid5 = is_raid5_fastpath_;
    d.direct_parity_mat_16 = parity_mat_.empty() ? nullptr : parity_mat_.data();
    d.direct_canonical_cauchy = !parity_mat_.empty();
    return d;
}

CodecStatus Regime0DirectGF65536::verify_fused(const void* const* original_data,
                                               const void* const* recovery_data,
                                               size_t shard_bytes,
                                               CodecWorkspace& workspace,
                                               bool& out_match,
                                               PinnedThreadPool* pool,
                                               bool prevalidated) const {
    out_match = false;
    if (!valid_) return CodecStatus::InvalidArguments;
    if ((shard_bytes & 1u) != 0u || !original_data || !recovery_data) {
        return CodecStatus::InvalidArguments;
    }
    if (cfg_.M == 0u) return CodecStatus::UnsupportedConfig;
    if (shard_bytes == 0u) {
        out_match = true;
        return CodecStatus::Ok;
    }
    if (!prevalidated) {
        for (uint32_t j = 0u; j < cfg_.K; ++j) {
            if (!original_data[j]) return CodecStatus::InvalidArguments;
        }
        for (uint32_t r = 0u; r < cfg_.M; ++r) {
            if (!recovery_data[r]) return CodecStatus::InvalidArguments;
        }
    }

    const auto& sec = CHEETAH_R0_SEC_KERNELS();
    std::atomic<uint32_t> mismatch{0u};

    if (is_raid5_fastpath_) {
        const auto* p_rec = static_cast<const uint8_t*>(recovery_data[0]);
        if (cfg_.K == 1u) {
            const auto* d0 = static_cast<const uint8_t*>(original_data[0]);
            run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                constexpr size_t kSub = 4096u;
                for (size_t sub = 0u; sub < len; ) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t slen = std::min(kSub, len - sub);
                    if (sec.xor_cmp_or_reduce(d0 + off + sub, p_rec + off + sub, slen) != 0u) {
                        mismatch.store(1u, std::memory_order_relaxed);
                        return;
                    }
                    sub += slen;
                }
            });
            out_match = (mismatch.load(std::memory_order_acquire) == 0u);
            return CodecStatus::Ok;
        }
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            constexpr size_t kSub = 4096u;
            alignas(64) uint8_t tmp[kSub];
            const uint8_t* bsrcs[kSourceBatch];
            for (size_t sub = 0u; sub < len; ) {
                if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                const size_t slen = std::min(kSub, len - sub);
                const size_t cur = off + sub;
                for (uint32_t jb = 0u; jb < cfg_.K; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                    for (uint32_t u = 0u; u < jcnt; ++u) {
                        bsrcs[u] = static_cast<const uint8_t*>(original_data[jb + u]) + cur;
                    }
                    raid5_xor_stripe(tmp, bsrcs, jcnt, 0u, slen, jb == 0u);
                }
                if (sec.xor_cmp_or_reduce(tmp, p_rec + cur, slen) != 0u) {
                    mismatch.store(1u, std::memory_order_relaxed);
                    return;
                }
                sub += slen;
            }
        });
        out_match = (mismatch.load(std::memory_order_acquire) == 0u);
        return CodecStatus::Ok;
    }

    if (cfg_.K <= kDirectGF16VerifyStackMaxK) {
        if (cfg_.K <= 16u) {
            run_matmul_2d_parallel(
                cfg_.K, cfg_.M, shard_bytes, pool,
                [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                    constexpr uint32_t kMaxRows = 4u;
                    constexpr size_t kSub = 512u;
                    alignas(64) uint8_t acc[kMaxRows * kSub];
                    const uint8_t* wsrcs[16];
                    uint8_t* dst5[kMaxRows];
                    for (uint32_t u = 0u; u < kMaxRows; ++u) dst5[u] = acc + u * kSub;
                    for (size_t sub = 0u; sub < len; ) {
                        if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                        const size_t slen = std::min(kSub, len - sub);
                        const size_t cur = off + sub;
                        for (uint32_t j = 0u; j < cfg_.K; ++j) {
                            wsrcs[j] = static_cast<const uint8_t*>(original_data[j]) + cur;
                        }
                        for (uint32_t dr = 0u; dr < rcnt; dr += kMaxRows) {
                            if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                            const uint32_t rows = std::min<uint32_t>(kMaxRows, rcnt - dr);
                            const uint32_t r_abs = r0 + dr;
                            gf65536_matmul_dispatch_range(
                                dst5, rows, wsrcs, cfg_.K,
                                parity_mat_.data() + static_cast<size_t>(r_abs) * cfg_.K, alpha_, 0u,
                                slen, planar_altmap_, kSub, /*row0_is_ones=*/(r_abs == 0u && row0_ones_),
                                /*col0_is_ones=*/col0_ones_);
                            for (uint32_t u = 0u; u < rows; ++u) {
                                const auto* rec_u =
                                    static_cast<const uint8_t*>(recovery_data[r_abs + u]) + cur;
                                if (sec.xor_cmp_or_reduce(dst5[u], rec_u, slen) != 0u) {
                                    mismatch.store(1u, std::memory_order_relaxed);
                                    return;
                                }
                            }
                        }
                        sub += slen;
                    }
                });
        } else if (cfg_.K <= 64u) {
            run_matmul_2d_parallel(
                cfg_.K, cfg_.M, shard_bytes, pool,
                [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                    constexpr uint32_t kMaxRows = 4u;
                    constexpr size_t kSub = 512u;
                    alignas(64) uint8_t acc[kMaxRows * kSub];
                    const uint8_t* wsrcs[64];
                    uint8_t* dst5[kMaxRows];
                    for (uint32_t u = 0u; u < kMaxRows; ++u) dst5[u] = acc + u * kSub;
                    for (size_t sub = 0u; sub < len; ) {
                        if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                        const size_t slen = std::min(kSub, len - sub);
                        const size_t cur = off + sub;
                        for (uint32_t j = 0u; j < cfg_.K; ++j) {
                            wsrcs[j] = static_cast<const uint8_t*>(original_data[j]) + cur;
                        }
                        for (uint32_t dr = 0u; dr < rcnt; dr += kMaxRows) {
                            if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                            const uint32_t rows = std::min<uint32_t>(kMaxRows, rcnt - dr);
                            const uint32_t r_abs = r0 + dr;
                            gf65536_matmul_dispatch_range(
                                dst5, rows, wsrcs, cfg_.K,
                                parity_mat_.data() + static_cast<size_t>(r_abs) * cfg_.K, alpha_, 0u,
                                slen, planar_altmap_, kSub, /*row0_is_ones=*/(r_abs == 0u && row0_ones_),
                                /*col0_is_ones=*/col0_ones_);
                            for (uint32_t u = 0u; u < rows; ++u) {
                                const auto* rec_u =
                                    static_cast<const uint8_t*>(recovery_data[r_abs + u]) + cur;
                                if (sec.xor_cmp_or_reduce(dst5[u], rec_u, slen) != 0u) {
                                    mismatch.store(1u, std::memory_order_relaxed);
                                    return;
                                }
                            }
                        }
                        sub += slen;
                    }
                });
        } else {
            run_matmul_2d_parallel(
                cfg_.K, cfg_.M, shard_bytes, pool,
                [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                    constexpr uint32_t kMaxRows = 4u;
                    constexpr size_t kSub = 256u;
                    constexpr uint32_t kSrcBatch = 32u;
                    alignas(64) uint8_t acc[kMaxRows * kSub];
                    alignas(64) uint8_t tmp[kMaxRows * kSub];
                    uint16_t sub_mat[kMaxRows * kSrcBatch];
                    const uint8_t* wsrcs[kSrcBatch];
                    uint8_t* dst5[kMaxRows];
                    uint8_t* tdst5[kMaxRows];
                    for (uint32_t u = 0u; u < kMaxRows; ++u) {
                        dst5[u] = acc + u * kSub;
                        tdst5[u] = tmp + u * kSub;
                    }
                    for (size_t sub = 0u; sub < len; ) {
                        if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                        const size_t slen = std::min(kSub, len - sub);
                        const size_t cur = off + sub;
                        for (uint32_t dr = 0u; dr < rcnt; dr += kMaxRows) {
                            if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                            const uint32_t rows = std::min<uint32_t>(kMaxRows, rcnt - dr);
                            const uint32_t r_abs = r0 + dr;
                            for (uint32_t jb = 0u; jb < cfg_.K; jb += kSrcBatch) {
                                const uint32_t jcnt = std::min<uint32_t>(kSrcBatch, cfg_.K - jb);
                                for (uint32_t u = 0u; u < jcnt; ++u) {
                                    wsrcs[u] = static_cast<const uint8_t*>(original_data[jb + u]) + cur;
                                }
                                for (uint32_t u = 0u; u < rows; ++u) {
                                    std::memcpy(
                                        sub_mat + static_cast<size_t>(u) * jcnt,
                                        parity_mat_.data() + static_cast<size_t>(r_abs + u) * cfg_.K + jb,
                                        static_cast<size_t>(jcnt) * sizeof(uint16_t));
                                }
                                gf65536_matmul_dispatch_range(
                                    (jb == 0u) ? dst5 : tdst5, rows, wsrcs, jcnt, sub_mat, alpha_, 0u,
                                    slen, planar_altmap_, kSub,
                                    /*row0_is_ones=*/(r_abs == 0u && row0_ones_),
                                    /*col0_is_ones=*/(jb == 0u && col0_ones_));
                                if (jb > 0u) {
                                    for (uint32_t u = 0u; u < rows; ++u) {
                                        const uint8_t* xp[1] = {tdst5[u]};
                                        raid5_xor_stripe(dst5[u], xp, 1u, 0u, slen, false);
                                    }
                                }
                            }
                            for (uint32_t u = 0u; u < rows; ++u) {
                                const auto* rec_u =
                                    static_cast<const uint8_t*>(recovery_data[r_abs + u]) + cur;
                                if (sec.xor_cmp_or_reduce(dst5[u], rec_u, slen) != 0u) {
                                    mismatch.store(1u, std::memory_order_relaxed);
                                    return;
                                }
                            }
                        }
                        sub += slen;
                    }
                });
        }
        out_match = (mismatch.load(std::memory_order_acquire) == 0u);
        return CodecStatus::Ok;
    }

    // Large K > 1024 fallback: external scratch holds ONLY the K-entry pointer table!
    const size_t req_ws = verify_workspace_bytes(shard_bytes);
    if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (req_ws > 0u && (!workspace.data() || !is_aligned64_ptr(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
    }
    CheckedWorkspaceLayout lay(workspace.data(), workspace.capacity_bytes());
    const uint8_t** srcs_buf = lay.alloc_array<const uint8_t*>(cfg_.K);
    if (lay.overflow || !srcs_buf) return CodecStatus::WorkspaceTooSmall;

    constexpr size_t kBigTile = 1024u;
    for (size_t base = 0u; base < shard_bytes; ) {
        if (mismatch.load(std::memory_order_acquire) != 0u) break;
        const size_t cur_len = std::min(kBigTile, shard_bytes - base);
        for (uint32_t j = 0u; j < cfg_.K; ++j) {
            srcs_buf[j] = static_cast<const uint8_t*>(original_data[j]) + base;
        }
        run_matmul_2d_parallel(
            cfg_.K, cfg_.M, cur_len, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                alignas(64) uint8_t tmp[2u * kBigTile];
                uint8_t* dst2[2] = {tmp, tmp + kBigTile};
                for (uint32_t dr = 0u; dr < rcnt; dr += 2u) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const uint32_t rows = std::min<uint32_t>(2u, rcnt - dr);
                    const uint32_t r_abs = r0 + dr;
                    gf65536_matmul_dispatch_range(
                        dst2, rows, srcs_buf, cfg_.K,
                        parity_mat_.data() + static_cast<size_t>(r_abs) * cfg_.K, alpha_, off, len,
                        planar_altmap_, kBigTile, /*row0_is_ones=*/(r_abs == 0u && row0_ones_),
                        /*col0_is_ones=*/col0_ones_);
                    for (uint32_t u = 0u; u < rows; ++u) {
                        const auto* rec_u =
                            static_cast<const uint8_t*>(recovery_data[r_abs + u]) + base + off;
                        if (sec.xor_cmp_or_reduce(dst2[u] + off, rec_u, len) != 0u) {
                            mismatch.store(1u, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            });
        base += cur_len;
    }
    out_match = (mismatch.load(std::memory_order_acquire) == 0u);
    return CodecStatus::Ok;
}

CodecStatus Regime0DirectGF65536::encode_slice_zero_null(const void* const* data_shards,
                                                         size_t byte_offset,
                                                         uint8_t* const* parity_out,
                                                         size_t slice_bytes,
                                                         CodecWorkspace& workspace,
                                                         PinnedThreadPool* pool) const {
    if (!valid_) return CodecStatus::InvalidArguments;
    size_t slice_end = 0u;
    if ((slice_bytes & 1u) != 0u || (byte_offset & 63u) != 0u || !data_shards || !parity_out ||
        !checked_add_sz(byte_offset, slice_bytes, slice_end)) {
        return CodecStatus::InvalidArguments;
    }
    if (cfg_.M == 0u || slice_bytes == 0u) return CodecStatus::Ok;
    for (uint32_t r = 0u; r < cfg_.M; ++r) {
        if (!parity_out[r]) return CodecStatus::InvalidArguments;
    }

    const size_t req_ws = workspace_bytes(slice_bytes);
    if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (req_ws > 0u && (!workspace.data() || !is_aligned64_ptr(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
    }
    CheckedWorkspaceLayout lay(workspace.data(), workspace.capacity_bytes());
    const DirectGF65536Scratch ws_s =
        layout_direct_gf65536_ws(lay, cfg_.K, cfg_.M, cfg_.chunk_bytes, slice_bytes);
    if (lay.overflow) return CodecStatus::WorkspaceTooSmall;

    uint32_t sd = 0u;
    for (uint32_t j = 0u; j < cfg_.K; ++j) {
        if (data_shards[j] != nullptr) {
            ws_s.srcs_buf[sd] = static_cast<const uint8_t*>(data_shards[j]) + byte_offset;
            ws_s.surv_data[sd] = j;
            ++sd;
        }
    }
    if (sd == 0u) {
        for (uint32_t r = 0u; r < cfg_.M; ++r) std::memset(parity_out[r], 0, slice_bytes);
        return CodecStatus::Ok;
    }

    const size_t cb = cfg_.chunk_bytes;
    if (is_raid5_fastpath_) {
        run_stripe_parallel(sd, slice_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0u; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0u; jb < sd; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, sd - jb);
                    raid5_xor_stripe(parity_out[0], ws_s.srcs_buf + jb, jcnt, off + sub, slen,
                                     jb == 0u);
                }
            }
        });
        return CodecStatus::Ok;
    }

    const uint16_t* mat_ptr = parity_mat_.data();
    const bool col0_ones = col0_ones_ && (data_shards[0] != nullptr);
    if (sd < cfg_.K) {
        for (uint32_t r = 0u; r < cfg_.M; ++r) {
            const uint16_t* prow = parity_mat_.data() + static_cast<size_t>(r) * cfg_.K;
            uint16_t* drow = ws_s.syn_mat + static_cast<size_t>(r) * sd;
            for (uint32_t c = 0u; c < sd; ++c) drow[c] = prow[ws_s.surv_data[c]];
        }
        mat_ptr = ws_s.syn_mat;
    }
    run_matmul_2d_parallel(sd, cfg_.M, slice_bytes, pool,
                           [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                               gf65536_matmul_dispatch_range(
                                   parity_out + r0, rcnt, ws_s.srcs_buf, sd,
                                   mat_ptr + static_cast<size_t>(r0) * sd, alpha_, off, len,
                                   planar_altmap_, cb, /*row0_is_ones=*/(r0 == 0u && row0_ones_),
                                   /*col0_is_ones=*/col0_ones);
                           });
    return CodecStatus::Ok;
}

// ============================================================================
// Regime0RepairAccess: Prepared Repair Plan Vtable (ALGO-01 / POLISH-05 / 7.5a)
// ============================================================================

namespace {

enum class DirectDataExecKind : uint8_t {
    None = 0,
    Raid5Xor = 1,
    Row0SingleXor = 2,
    Row0TwoFast = 3,
    MergedMatrix = 4,
    FallbackDecode = 5
};

enum class DirectParExecKind : uint8_t {
    None = 0,
    Raid5Xor = 1,
    Raid6PQ = 2,
    Raid6QOnly = 3,
    Row0OnlyXor = 4,
    Matrix = 5,
    MatrixStreamed = 6
};

struct DirectGF256RepairPayload final : IPreparedRepairPayload {
    DirectDataExecKind data_kind = DirectDataExecKind::None;
    DirectParExecKind par_kind = DirectParExecKind::None;
    uint32_t r1 = 0u;
    uint8_t ga = 0u;
    uint8_t inv_diff = 0u;
    bool regen_row0_ones = false;
    bool regen_col0_ones = false;
    std::vector<uint8_t> merged_mat;      // ed x K (or 1 x K)
    std::vector<uint8_t> two_coefs_q;     // sd entries for Row0TwoFast
    std::vector<uint8_t> erased_par_mat;  // ep x K for Matrix
};

struct DirectGF65536RepairPayload final : IPreparedRepairPayload {
    DirectDataExecKind data_kind = DirectDataExecKind::None;
    DirectParExecKind par_kind = DirectParExecKind::None;
    uint32_t r1 = 0u;
    uint16_t ga = 0u;
    uint16_t inv_diff = 0u;
    bool two_col0_ones = false;
    bool regen_row0_ones = false;
    bool regen_col0_ones = false;
    std::vector<uint16_t> merged_mat;      // ed x K (or 1 x K)
    std::vector<uint16_t> two_syn_mat;     // 2 x sd for Row0TwoFast
    std::vector<uint16_t> erased_par_mat;  // ep x K for Matrix
};

}  // namespace

const RepairPlanVtable Regime0RepairAccess::vtable_gf256 = {
    &Regime0RepairAccess::workspace_bytes_gf256,
    &Regime0RepairAccess::prepare_gf256,
    &Regime0RepairAccess::execute_gf256,
};

const RepairPlanVtable Regime0RepairAccess::vtable_gf65536 = {
    &Regime0RepairAccess::workspace_bytes_gf65536,
    &Regime0RepairAccess::prepare_gf65536,
    &Regime0RepairAccess::execute_gf65536,
};

size_t Regime0RepairAccess::workspace_bytes_gf256(const IErasureCodec* /*codec*/,
                                                  const void* /*ctx*/,
                                                  const PreparedRepairPlan& /*plan*/,
                                                  size_t /*shard_bytes*/) noexcept {
    // K <= 256, M <= 255: all pointer tables fit cleanly on the stack -> 0B workspace!
    return 0u;
}

CodecStatus Regime0RepairAccess::prepare_gf256(const IErasureCodec* codec,
                                               const void* /*ctx*/,
                                               const uint8_t* erased_mask,
                                               DecodeMode mode,
                                               PreparedRepairPlan& out_plan) {
    const auto* self = static_cast<const Regime0DirectGF256*>(codec);
    if (!self || !self->init_valid()) {
        out_plan = PreparedRepairPlan{};
        return CodecStatus::InvalidArguments;
    }
    const uint32_t K = self->cfg_.K;
    const uint32_t M = self->cfg_.M;
    const CodecStatus st =
        build_repair_descriptor(K, M, 8u, 64u, false, erased_mask, mode, out_plan.desc);
    if (st != CodecStatus::Ok) return st;

    out_plan.owner_codec = static_cast<const void*>(codec);
    out_plan.codec_tag = static_cast<uint64_t>(codec->family());

    auto pay = std::make_shared<DirectGF256RepairPayload>();
    auto fill_pay = [](const Regime0DirectGF256* self_p, DecodeMode mode_p,
                       PreparedRepairPlan& plan_p, DirectGF256RepairPayload* pay_p)
                        CHEETAH_NOINLINE -> CodecStatus {
        const uint32_t K = self_p->cfg_.K;
        const uint32_t M = self_p->cfg_.M;
        (void)M;
        auto* self = self_p;
        const DecodeMode mode = mode_p;
        auto& out_plan = plan_p;
        auto* pay = pay_p;
        const uint32_t ed = out_plan.desc.erased_data_count;
        const uint32_t ep = out_plan.desc.erased_parity_count;
        const uint32_t sd = K - ed;

        if (out_plan.desc.total_erased_count == 0u ||
            (mode == DecodeMode::RecoverDataOnly && ed == 0u)) {
            out_plan.desc.strategy = RepairStrategy::ZeroLoss;
            out_plan.desc.coeff_bytes = 0u;
            return CodecStatus::Ok;
        }
        if (self->is_raid5_fastpath_) {
            if (ed > 0u) pay->data_kind = DirectDataExecKind::Raid5Xor;
            else pay->par_kind = DirectParExecKind::Raid5Xor;
            out_plan.desc.strategy = RepairStrategy::SingleXor;
            out_plan.desc.coeff_bytes = 0u;
            return CodecStatus::Ok;
        }

    if (self->is_raid6_fastpath_) {
        const bool p_erased = (out_plan.desc.erased_mask[K] != 0u);
        const bool q_erased = (out_plan.desc.erased_mask[K + 1u] != 0u);
        if (ed == 0u) {
            if (p_erased && q_erased) {
                pay->par_kind = DirectParExecKind::Raid6PQ;
                out_plan.desc.strategy = RepairStrategy::DirectRow0Fast;
            } else if (p_erased) {
                pay->par_kind = DirectParExecKind::Row0OnlyXor;
                out_plan.desc.strategy = RepairStrategy::SingleXor;
            } else {
                pay->par_kind = DirectParExecKind::Raid6QOnly;
                out_plan.desc.strategy = RepairStrategy::ScaledCauchy;
            }
        } else if (ed == 1u) {
            const uint32_t ea = out_plan.desc.erased_data_indices[0];
            if (!p_erased) {
                pay->data_kind = DirectDataExecKind::Row0SingleXor;
                if (q_erased && mode == DecodeMode::RecoverAllErased) {
                    pay->par_kind = DirectParExecKind::Raid6QOnly;
                    out_plan.desc.strategy = RepairStrategy::DirectRow0Fast;
                } else {
                    out_plan.desc.strategy = RepairStrategy::SingleXor;
                }
            } else {
                const uint8_t inv_ga = gf256_inv(self->raid6_q_coefs_[ea]);
                pay->data_kind = DirectDataExecKind::MergedMatrix;
                pay->merged_mat.resize(K);
                for (uint32_t c = 0u; c < sd; ++c) {
                    const uint32_t z = out_plan.desc.selected_survivor_indices[c];
                    pay->merged_mat[c] = gf256_mul(self->raid6_q_coefs_[z], inv_ga);
                }
                pay->merged_mat[sd] = inv_ga;
                if (mode == DecodeMode::RecoverAllErased) {
                    pay->par_kind = DirectParExecKind::Row0OnlyXor;
                }
                out_plan.desc.strategy = RepairStrategy::ScaledCauchy;
            }
        } else {
            // ed == 2; both P and Q survive!
            const uint32_t ea = out_plan.desc.erased_data_indices[0];
            const uint32_t eb = out_plan.desc.erased_data_indices[1];
            const uint8_t ga = self->raid6_q_coefs_[ea];
            const uint8_t gb = self->raid6_q_coefs_[eb];
            pay->data_kind = DirectDataExecKind::Row0TwoFast;
            pay->r1 = 1u;
            pay->ga = ga;
            pay->inv_diff = gf256_inv(static_cast<uint8_t>(ga ^ gb));
            pay->two_coefs_q.resize(sd);
            for (uint32_t c = 0u; c < sd; ++c) {
                pay->two_coefs_q[c] =
                    self->raid6_q_coefs_[out_plan.desc.selected_survivor_indices[c]];
            }
            out_plan.desc.strategy = RepairStrategy::DirectRow0Fast;
        }
        out_plan.desc.coeff_bytes =
            pay->merged_mat.size() + pay->two_coefs_q.size() + pay->erased_par_mat.size();
        return CodecStatus::Ok;
    }

    // General M >= 3 Direct GF(2^8): cached constructor-verified normalized-Cauchy flags.
    const bool row0_ones = self->row0_ones_;
    const bool col0_ones = self->col0_ones_;
    const bool is_norm_cauchy = self->is_norm_cauchy_;

    std::vector<uint32_t> surv_parity;
    surv_parity.reserve(ed);
    for (uint32_t a = 0u; a < ed; ++a) {
        surv_parity.push_back(out_plan.desc.selected_survivor_indices[sd + a] - K);
    }

    if (ed == 1u) {
        const uint32_t ea = out_plan.desc.erased_data_indices[0];
        if (row0_ones && surv_parity[0] == 0u) {
            pay->data_kind = DirectDataExecKind::Row0SingleXor;
        } else {
            const uint32_t r_sel = surv_parity[0];
            const uint8_t* prow = self->parity_mat_.data() + static_cast<size_t>(r_sel) * K;
            const uint8_t g_ea = prow[ea];
            if (g_ea == 0u) return CodecStatus::InternalError;
            const uint8_t inv_ga = gf256_inv(g_ea);
            pay->data_kind = DirectDataExecKind::MergedMatrix;
            pay->merged_mat.resize(K);
            for (uint32_t c = 0u; c < sd; ++c) {
                pay->merged_mat[c] =
                    gf256_mul(prow[out_plan.desc.selected_survivor_indices[c]], inv_ga);
            }
            pay->merged_mat[sd] = inv_ga;
        }
    } else if (ed == 2u && row0_ones && surv_parity[0] == 0u) {
        const uint32_t ea = out_plan.desc.erased_data_indices[0];
        const uint32_t eb = out_plan.desc.erased_data_indices[1];
        const uint32_t r1 = surv_parity[1];
        const uint8_t* prow1 = self->parity_mat_.data() + static_cast<size_t>(r1) * K;
        const uint8_t ga = prow1[ea];
        const uint8_t gb = prow1[eb];
        if (ga != gb) {
            pay->data_kind = DirectDataExecKind::Row0TwoFast;
            pay->r1 = r1;
            pay->ga = ga;
            pay->inv_diff = gf256_inv(static_cast<uint8_t>(ga ^ gb));
            pay->two_coefs_q.resize(sd);
            for (uint32_t c = 0u; c < sd; ++c) {
                pay->two_coefs_q[c] = prow1[out_plan.desc.selected_survivor_indices[c]];
            }
        }
    }

    if (ed > 0u && pay->data_kind == DirectDataExecKind::None) {
        pay->data_kind = DirectDataExecKind::MergedMatrix;
        pay->merged_mat.assign(static_cast<size_t>(ed) * K, 0u);
        bool ok = false;
        if (is_norm_cauchy) {
            ok = gf256_build_cauchy_merged_repair_gfni(
                pay->merged_mat.data(),
                out_plan.desc.erased_data_indices.data(), ed,
                out_plan.desc.selected_survivor_indices.data(), sd, surv_parity.data(), K);
            if (!ok) {
                ok = gf256_build_cauchy_merged_repair(
                    pay->merged_mat.data(), self->parity_mat_.data(),
                    out_plan.desc.erased_data_indices.data(), ed,
                    out_plan.desc.selected_survivor_indices.data(), sd, surv_parity.data(), K,
                    /*verify_matrix=*/false);
            }
        }
        if (!ok) {
            std::vector<uint8_t> b_mat(static_cast<size_t>(ed) * ed, 0u);
            std::vector<uint8_t> b_inv(static_cast<size_t>(ed) * ed, 0u);
            for (uint32_t a = 0u; a < ed; ++a) {
                const uint8_t* prow =
                    self->parity_mat_.data() + static_cast<size_t>(surv_parity[a]) * K;
                for (uint32_t b = 0u; b < ed; ++b) {
                    b_mat[static_cast<size_t>(a) * ed + b] =
                        prow[out_plan.desc.erased_data_indices[b]];
                }
            }
            if (!gf256_invert_matrix_ws(b_mat.data(), b_inv.data(), ed)) {
                return CodecStatus::InternalError;
            }
            for (uint32_t b = 0u; b < ed; ++b) {
                uint8_t* drow = pay->merged_mat.data() + static_cast<size_t>(b) * K;
                for (uint32_t c = 0u; c < sd; ++c) {
                    const uint32_t z = out_plan.desc.selected_survivor_indices[c];
                    uint8_t acc = 0u;
                    for (uint32_t a = 0u; a < ed; ++a) {
                        const uint8_t p_az =
                            self->parity_mat_[static_cast<size_t>(surv_parity[a]) * K + z];
                        acc ^= gf256_mul(b_inv[static_cast<size_t>(b) * ed + a], p_az);
                    }
                    drow[c] = acc;
                }
                for (uint32_t a = 0u; a < ed; ++a) {
                    drow[sd + a] = b_inv[static_cast<size_t>(b) * ed + a];
                }
            }
        }
    }

    if (mode == DecodeMode::RecoverAllErased && ep > 0u) {
        if (ep == 1u && row0_ones && out_plan.desc.erased_parity_indices[0] == 0u) {
            pay->par_kind = DirectParExecKind::Row0OnlyXor;
        } else {
            pay->par_kind = DirectParExecKind::Matrix;
            pay->regen_row0_ones = (row0_ones && out_plan.desc.erased_parity_indices[0] == 0u);
            pay->regen_col0_ones = col0_ones;
            pay->erased_par_mat.resize(static_cast<size_t>(ep) * K);
            for (uint32_t r = 0u; r < ep; ++r) {
                const uint32_t pidx = out_plan.desc.erased_parity_indices[r];
                std::memcpy(pay->erased_par_mat.data() + static_cast<size_t>(r) * K,
                            self->parity_mat_.data() + static_cast<size_t>(pidx) * K, K);
            }
        }
    }

    if (ed == 0u) {
        out_plan.desc.strategy = (pay->par_kind == DirectParExecKind::Row0OnlyXor)
                                     ? RepairStrategy::SingleXor
                                     : RepairStrategy::ScaledCauchy;
    } else if (pay->data_kind == DirectDataExecKind::Row0SingleXor &&
               pay->par_kind == DirectParExecKind::None) {
        out_plan.desc.strategy = RepairStrategy::SingleXor;
    } else if (pay->data_kind == DirectDataExecKind::Row0SingleXor ||
               pay->data_kind == DirectDataExecKind::Row0TwoFast) {
        out_plan.desc.strategy = RepairStrategy::DirectRow0Fast;
    } else {
        out_plan.desc.strategy = RepairStrategy::ScaledCauchy;
    }

        out_plan.desc.coeff_bytes =
            pay->merged_mat.size() + pay->two_coefs_q.size() + pay->erased_par_mat.size();
        return CodecStatus::Ok;
    };
    const CodecStatus fst = fill_pay(self, mode, out_plan, pay.get());
    if (fst != CodecStatus::Ok) return fst;
    out_plan.payload = std::move(pay);
    return CodecStatus::Ok;
}

CodecStatus Regime0RepairAccess::execute_gf256(const IErasureCodec* codec,
                                               const void* /*ctx*/,
                                               const PreparedRepairPlan& plan,
                                               uint8_t* const* shards,
                                               size_t shard_bytes,
                                               CodecWorkspace& /*workspace*/,
                                               PinnedThreadPool* pool) {
    const auto* self = static_cast<const Regime0DirectGF256*>(codec);
    const auto* pay = plan.payload_as<DirectGF256RepairPayload>();
    if (!pay || !shards ||
        plan.desc.erased_mask.size() != self->cfg_.N) {
        return CodecStatus::InvalidArguments;
    }
    const uint32_t K = self->cfg_.K;
    const uint32_t N = self->cfg_.N;
    const DecodeMode mode = plan.desc.decode_mode;
    for (uint32_t i = 0u; i < N; ++i) {
        const bool need = (plan.desc.erased_mask[i] == 0u) ||
                          (mode == DecodeMode::RecoverAllErased) || (i < K);
        if (need) {
            if (!shards[i]) return CodecStatus::InvalidArguments;
        }
    }
    if (shard_bytes == 0u ||
        (pay->data_kind == DirectDataExecKind::None && pay->par_kind == DirectParExecKind::None)) {
        return CodecStatus::Ok;
    }

    const size_t cb = self->cfg_.chunk_bytes;
    const uint32_t ed = plan.desc.erased_data_count;
    const uint32_t ep = plan.desc.erased_parity_count;
    const uint32_t sd = K - ed;

    switch (pay->data_kind) {
        case DirectDataExecKind::None:
            break;
        case DirectDataExecKind::Raid5Xor:
        case DirectDataExecKind::Row0SingleXor: {
            const uint32_t ea = plan.desc.erased_data_indices[0];
            const bool use_nt_d =
                r0_should_use_nt_single_pass(K, shard_bytes, self->hw_l3_bytes_per_ccd_, pool,
                                             self->cfg_.nt_policy, kSourceBatch) &&
                (pay->par_kind == DirectParExecKind::None);
            if (sd == 0u) {
                const uint32_t src_idx = plan.desc.selected_survivor_indices[0];
                run_stripe_parallel(1u, shard_bytes, pool, [&](size_t off, size_t len) {
                    copy_buf_to_stripe(shards[ea] + off, shards[src_idx] + off, len, use_nt_d);
                });
            } else {
                run_stripe_parallel(K, shard_bytes, pool, [&](size_t off, size_t len) {
                    const uint8_t* bsrcs[kSourceBatch];
                    for (size_t sub = 0u; sub < len; sub += cb) {
                        const size_t slen = std::min(cb, len - sub);
                        for (uint32_t jb = 0u; jb < K; jb += kSourceBatch) {
                            const uint32_t jcnt = std::min(kSourceBatch, K - jb);
                            for (uint32_t u = 0u; u < jcnt; ++u) {
                                bsrcs[u] = shards[plan.desc.selected_survivor_indices[jb + u]];
                            }
                            raid5_xor_stripe(shards[ea], bsrcs, jcnt, off + sub, slen, jb == 0u,
                                             use_nt_d && (jb + jcnt == K));
                        }
                    }
                });
            }
            break;
        }
        case DirectDataExecKind::Row0TwoFast: {
            const uint32_t ea = plan.desc.erased_data_indices[0];
            const uint32_t eb = plan.desc.erased_data_indices[1];
            const bool use_nt_d =
                r0_should_use_nt_force_only(shard_bytes, self->cfg_.nt_policy) &&
                (pay->par_kind == DirectParExecKind::None);
            run_stripe_parallel(K, shard_bytes, pool, [&](size_t off, size_t len) {
                const uint8_t* bsrcs[kSourceBatch];
                if (use_nt_d) {
                    constexpr size_t kNtStg = 512u;
                    alignas(64) uint8_t stg_a[kNtStg];
                    alignas(64) uint8_t stg_b[kNtStg];
                    for (size_t s2 = 0u; s2 < len; s2 += kNtStg) {
                        const size_t s2len = std::min(kNtStg, len - s2);
                        const size_t cur = off + s2;
                        if (sd == 0u) {
                            copy_shard_avx2(stg_a, shards[K] + cur, s2len);
                            copy_shard_avx2(stg_b, shards[K + pay->r1] + cur, s2len);
                        } else {
                            for (uint32_t jb = 0u; jb < sd; jb += kSourceBatch) {
                                const uint32_t jcnt = std::min(kSourceBatch, sd - jb);
                                for (uint32_t u = 0u; u < jcnt; ++u) {
                                    bsrcs[u] = shards[plan.desc.selected_survivor_indices[jb + u]] + cur;
                                }
                                raid6_pq_stripe(stg_a, stg_b, bsrcs, pay->two_coefs_q.data() + jb,
                                                jcnt, 0u, s2len, jb == 0u);
                            }
                            const uint8_t* p0_only[1] = {shards[K] + cur};
                            const uint8_t* p1_only[1] = {shards[K + pay->r1] + cur};
                            raid5_xor_stripe(stg_a, p0_only, 1u, 0u, s2len, false);
                            raid5_xor_stripe(stg_b, p1_only, 1u, 0u, s2len, false);
                        }
                        raid6_solve_two_data_inplace_gfni(stg_a, stg_b, pay->ga, pay->inv_diff, 0u, s2len);
                        copy_buf_to_stripe(shards[ea] + cur, stg_a, s2len, true);
                        copy_buf_to_stripe(shards[eb] + cur, stg_b, s2len, true);
                    }
                    return;
                }
                for (size_t sub = 0u; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    if (sd == 0u) {
                        copy_shard_avx2(shards[ea] + off + sub, shards[K] + off + sub, slen);
                        copy_shard_avx2(shards[eb] + off + sub, shards[K + pay->r1] + off + sub,
                                        slen);
                    } else {
                        for (uint32_t jb = 0u; jb < sd; jb += kSourceBatch) {
                            const uint32_t jcnt = std::min(kSourceBatch, sd - jb);
                            for (uint32_t u = 0u; u < jcnt; ++u) {
                                bsrcs[u] = shards[plan.desc.selected_survivor_indices[jb + u]];
                            }
                            raid6_pq_stripe(shards[ea], shards[eb], bsrcs,
                                            pay->two_coefs_q.data() + jb, jcnt, off + sub, slen,
                                            jb == 0u);
                        }
                        const uint8_t* p0_only[1] = {shards[K]};
                        const uint8_t* p1_only[1] = {shards[K + pay->r1]};
                        raid5_xor_stripe(shards[ea], p0_only, 1u, off + sub, slen, false);
                        raid5_xor_stripe(shards[eb], p1_only, 1u, off + sub, slen, false);
                    }
                    raid6_solve_two_data_inplace_gfni(shards[ea], shards[eb], pay->ga,
                                                      pay->inv_diff, off + sub, slen);
                }
            }, /*num_dst=*/2u);
            break;
        }
        case DirectDataExecKind::MergedMatrix: {
            const bool use_nt =
                r0_should_use_nt(N, shard_bytes, self->hw_l3_bytes_per_ccd_, pool, self->cfg_.nt_policy) &&
                (pay->par_kind == DirectParExecKind::None);
            if (K <= 64u && ed <= 32u) {
                run_matmul_2d_parallel(K, ed, shard_bytes, pool,
                                       [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                                           const uint8_t* srcs64[64];
                                           uint8_t* dsts32[32];
                                           for (uint32_t c = 0u; c < K; ++c) {
                                               srcs64[c] = shards[plan.desc.selected_survivor_indices[c]];
                                           }
                                           for (uint32_t b = 0u; b < rcnt; ++b) {
                                               dsts32[b] = shards[plan.desc.erased_data_indices[r0 + b]];
                                           }
                                           gf256_matmul_dispatch_range(
                                               dsts32, rcnt, srcs64, K,
                                               pay->merged_mat.data() + static_cast<size_t>(r0) * K,
                                               off, len, cb, false, false, use_nt);
                                       });
            } else {
                run_matmul_2d_parallel(
                    K, ed, shard_bytes, pool,
                    [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                        constexpr uint32_t kRowB = 4u;
                        constexpr uint32_t kSrcB = 24u;
                        constexpr size_t kSubB = 128u;
                        alignas(64) uint8_t tmp[kRowB * kSubB];
                        alignas(64) uint8_t acc[kRowB * kSubB];
                        uint8_t sub_mat[kRowB * kSrcB];
                        const uint8_t* bsrcs[kSrcB];
                        uint8_t* bdsts[kRowB];
                        uint8_t* tdsts[kRowB];
                        uint8_t* adsts[kRowB];
                        for (uint32_t u = 0u; u < kRowB; ++u) {
                            tdsts[u] = tmp + u * kSubB;
                            adsts[u] = acc + u * kSubB;
                        }
                        for (size_t sub = 0u; sub < len; sub += kSubB) {
                            const size_t slen = std::min(kSubB, len - sub);
                            const size_t cur = off + sub;
                            for (uint32_t dr = 0u; dr < rcnt; dr += kRowB) {
                                const uint32_t rows = std::min<uint32_t>(kRowB, rcnt - dr);
                                const uint32_t r_abs = r0 + dr;
                                for (uint32_t u = 0u; u < rows; ++u) {
                                    bdsts[u] = shards[plan.desc.erased_data_indices[r_abs + u]] + cur;
                                }
                                uint8_t** const first_dsts = use_nt ? adsts : bdsts;
                                for (uint32_t jb = 0u; jb < K; jb += kSrcB) {
                                    const uint32_t jcnt = std::min<uint32_t>(kSrcB, K - jb);
                                    for (uint32_t u = 0u; u < jcnt; ++u) {
                                        bsrcs[u] =
                                            shards[plan.desc.selected_survivor_indices[jb + u]] + cur;
                                    }
                                    for (uint32_t u = 0u; u < rows; ++u) {
                                        std::memcpy(
                                            sub_mat + static_cast<size_t>(u) * jcnt,
                                            pay->merged_mat.data() + static_cast<size_t>(r_abs + u) * K + jb,
                                            jcnt);
                                    }
                                    gf256_matmul_dispatch_range(
                                        (jb == 0u) ? first_dsts : tdsts, rows, bsrcs, jcnt, sub_mat,
                                        0u, slen, kSubB);
                                    if (jb > 0u) {
                                        for (uint32_t u = 0u; u < rows; ++u) {
                                            const uint8_t* xp[1] = {tdsts[u]};
                                            raid5_xor_stripe(first_dsts[u], xp, 1u, 0u, slen, false);
                                        }
                                    }
                                }
                                if (use_nt) {
                                    for (uint32_t u = 0u; u < rows; ++u) {
                                        copy_buf_to_stripe(bdsts[u], adsts[u], slen, true);
                                    }
                                }
                            }
                        }
                    });
            }
            break;
        }
        case DirectDataExecKind::FallbackDecode:
            return CodecStatus::InternalError;
    }

    (void)ep;
    return execute_gf256_par(self, pay, plan, shards, shard_bytes, pool);
}

CHEETAH_NOINLINE CodecStatus Regime0RepairAccess::execute_gf256_par(
    const Regime0DirectGF256* self,
    const void* pay_ptr,
    const PreparedRepairPlan& plan,
    uint8_t* const* shards,
    size_t shard_bytes,
    PinnedThreadPool* pool) {
    const auto* pay = static_cast<const DirectGF256RepairPayload*>(pay_ptr);
    const uint32_t K = self->cfg_.K;
    const uint32_t ep = plan.desc.erased_parity_count;
    const size_t cb = self->cfg_.chunk_bytes;
    const bool use_nt =
        r0_should_use_nt(self->cfg_.N, shard_bytes, self->hw_l3_bytes_per_ccd_, pool, self->cfg_.nt_policy);
    switch (pay->par_kind) {
        case DirectParExecKind::None:
            break;
        case DirectParExecKind::Raid5Xor:
        case DirectParExecKind::Row0OnlyXor: {
            run_stripe_parallel(K, shard_bytes, pool, [&](size_t off, size_t len) {
                for (size_t sub = 0u; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    for (uint32_t jb = 0u; jb < K; jb += kSourceBatch) {
                        const uint32_t jcnt = std::min(kSourceBatch, K - jb);
                        raid5_xor_stripe(shards[K], shards + jb, jcnt, off + sub, slen, jb == 0u,
                                         use_nt && (jb + jcnt == K));
                    }
                }
            });
            break;
        }
        case DirectParExecKind::Raid6PQ: {
            run_stripe_parallel(K, shard_bytes, pool, [&](size_t off, size_t len) {
                for (size_t sub = 0u; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    for (uint32_t jb = 0u; jb < K; jb += kSourceBatch) {
                        const uint32_t jcnt = std::min(kSourceBatch, K - jb);
                        raid6_pq_stripe(shards[K], shards[K + 1u], shards + jb,
                                        self->raid6_q_coefs_.data() + jb, jcnt, off + sub, slen,
                                        jb == 0u, use_nt && (jb + jcnt == K));
                    }
                }
            }, /*num_dst=*/2u);
            break;
        }
        case DirectParExecKind::Raid6QOnly: {
            uint8_t* dst_q[1] = {shards[K + 1u]};
            run_stripe_parallel(K, shard_bytes, pool, [&](size_t off, size_t len) {
                gf256_matmul_dispatch_range(dst_q, 1u, shards, K, self->raid6_q_coefs_.data(), off,
                                            len, cb, /*row0_is_ones=*/false, /*col0_is_ones=*/true,
                                            /*nt_store=*/use_nt);
            });
            break;
        }
        case DirectParExecKind::Matrix: {
            run_matmul_2d_parallel(
                K, ep, shard_bytes, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                    uint8_t* sub_dsts[16];
                    for (uint32_t dr = 0u; dr < rcnt; dr += 16u) {
                        const uint32_t rows = std::min<uint32_t>(16u, rcnt - dr);
                        const uint32_t r_abs = r0 + dr;
                        for (uint32_t u = 0u; u < rows; ++u) {
                            sub_dsts[u] = shards[K + plan.desc.erased_parity_indices[r_abs + u]];
                        }
                        gf256_matmul_dispatch_range(
                            sub_dsts, rows, shards, K,
                            pay->erased_par_mat.data() + static_cast<size_t>(r_abs) * K, off, len, cb,
                            /*row0_is_ones=*/(pay->regen_row0_ones && r_abs == 0u),
                            /*col0_is_ones=*/pay->regen_col0_ones,
                            /*nt_store=*/use_nt);
                    }
                });
            break;
        }
        case DirectParExecKind::MatrixStreamed:
            return CodecStatus::InternalError;
    }

    return CodecStatus::Ok;
}

size_t Regime0RepairAccess::workspace_bytes_gf65536(const IErasureCodec* codec,
                                                    const void* /*ctx*/,
                                                    const PreparedRepairPlan& plan,
                                                    size_t shard_bytes) noexcept {
    const auto* self = static_cast<const Regime0DirectGF65536*>(codec);
    const auto* pay = plan.payload_as<DirectGF65536RepairPayload>();
    if (self && self->cfg_.M > 0u && (shard_bytes & size_t{1u}) != 0u) {
        return kWorkspaceOverflow;
    }
    if (shard_bytes == 0u || !pay ||
        (pay->data_kind == DirectDataExecKind::None && pay->par_kind == DirectParExecKind::None)) {
        return 0u;
    }
    if (pay->data_kind == DirectDataExecKind::FallbackDecode) {
        return self->workspace_bytes(shard_bytes);
    }
    const bool need_srcs = (pay->data_kind != DirectDataExecKind::None &&
                            pay->data_kind != DirectDataExecKind::Raid5Xor);
    const uint32_t need_dsts = std::max(
        (pay->data_kind == DirectDataExecKind::MergedMatrix) ? plan.desc.erased_data_count : 0u,
        (pay->par_kind == DirectParExecKind::Matrix) ? plan.desc.erased_parity_count : 0u);
    if ((!need_srcs || self->cfg_.K <= kDirectGF16VerifyStackMaxK) &&
        need_dsts <= 128u) {
        return 0u;
    }
    CheckedWorkspaceLayout lay;
    if (need_srcs) {
        (void)lay.alloc_array<const uint8_t*>(self->cfg_.K);
    }
    if (need_dsts > 0u) {
        (void)lay.alloc_array<uint8_t*>(need_dsts);
    }
    return lay.total_bytes();
}

CodecStatus Regime0RepairAccess::prepare_gf65536(const IErasureCodec* codec,
                                                 const void* /*ctx*/,
                                                 const uint8_t* erased_mask,
                                                 DecodeMode mode,
                                                 PreparedRepairPlan& out_plan) {
    const auto* self = static_cast<const Regime0DirectGF65536*>(codec);
    if (!self || !self->init_valid()) {
        out_plan = PreparedRepairPlan{};
        return CodecStatus::InvalidArguments;
    }
    const uint32_t K = self->cfg_.K;
    const uint32_t M = self->cfg_.M;
    const CodecStatus st = build_repair_descriptor(
        K, M, 16u, 64u, self->planar_altmap_, erased_mask, mode, out_plan.desc);
    if (st != CodecStatus::Ok) return st;

    out_plan.owner_codec = static_cast<const void*>(codec);
    out_plan.codec_tag = static_cast<uint64_t>(codec->family());

    auto pay = std::make_shared<DirectGF65536RepairPayload>();
    auto fill_pay = [](const Regime0DirectGF65536* self_p, DecodeMode mode_p,
                       PreparedRepairPlan& plan_p, DirectGF65536RepairPayload* pay_p)
                        CHEETAH_NOINLINE -> CodecStatus {
        const uint32_t K = self_p->cfg_.K;
        const uint32_t M = self_p->cfg_.M;
        (void)M;
        auto* self = self_p;
        const DecodeMode mode = mode_p;
        auto& out_plan = plan_p;
        auto* pay = pay_p;
        const uint32_t ed = out_plan.desc.erased_data_count;
        const uint32_t ep = out_plan.desc.erased_parity_count;
        const uint32_t sd = K - ed;

        if (out_plan.desc.total_erased_count == 0u ||
            (mode == DecodeMode::RecoverDataOnly && ed == 0u)) {
            out_plan.desc.strategy = RepairStrategy::ZeroLoss;
            out_plan.desc.coeff_bytes = 0u;
            return CodecStatus::Ok;
        }
        if (self->is_raid5_fastpath_) {
            if (ed > 0u) pay->data_kind = DirectDataExecKind::Raid5Xor;
            else pay->par_kind = DirectParExecKind::Raid5Xor;
            out_plan.desc.strategy = RepairStrategy::SingleXor;
            out_plan.desc.coeff_bytes = 0u;
            return CodecStatus::Ok;
        }

    const bool row0_ones = self->row0_ones_;
    const bool col0_ones = self->col0_ones_;
    const bool is_norm_cauchy = self->is_norm_cauchy_;

    std::vector<uint32_t> surv_parity;
    surv_parity.reserve(ed);
    for (uint32_t a = 0u; a < ed; ++a) {
        surv_parity.push_back(out_plan.desc.selected_survivor_indices[sd + a] - K);
    }

    if (ed == 1u) {
        const uint32_t ea = out_plan.desc.erased_data_indices[0];
        if (row0_ones && surv_parity[0] == 0u) {
            pay->data_kind = DirectDataExecKind::Row0SingleXor;
        } else {
            const uint32_t r_sel = surv_parity[0];
            const uint16_t* prow = self->parity_mat_.data() + static_cast<size_t>(r_sel) * K;
            const uint16_t g_ea = prow[ea];
            if (g_ea == 0u) return CodecStatus::InternalError;
            const uint16_t inv_ga = tower_inv(g_ea, self->alpha_);
            pay->data_kind = DirectDataExecKind::MergedMatrix;
            pay->merged_mat.resize(K);
            for (uint32_t c = 0u; c < sd; ++c) {
                pay->merged_mat[c] =
                    tower_mul(prow[out_plan.desc.selected_survivor_indices[c]], inv_ga, self->alpha_);
            }
            pay->merged_mat[sd] = inv_ga;
        }
    } else if (ed == 2u && row0_ones && surv_parity[0] == 0u) {
        const uint32_t ea = out_plan.desc.erased_data_indices[0];
        const uint32_t eb = out_plan.desc.erased_data_indices[1];
        const uint32_t r1 = surv_parity[1];
        const uint16_t* prow1 = self->parity_mat_.data() + static_cast<size_t>(r1) * K;
        const uint16_t ga = prow1[ea];
        const uint16_t gb = prow1[eb];
        if (ga != gb) {
            pay->data_kind = DirectDataExecKind::Row0TwoFast;
            pay->r1 = r1;
            pay->ga = ga;
            pay->inv_diff = tower_inv(static_cast<uint16_t>(ga ^ gb), self->alpha_);
            pay->two_col0_ones =
                (col0_ones && sd > 0u && out_plan.desc.selected_survivor_indices[0] == 0u);
            pay->two_syn_mat.resize(static_cast<size_t>(2u) * sd);
            for (uint32_t c = 0u; c < sd; ++c) {
                pay->two_syn_mat[c] = uint16_t{1u};
                pay->two_syn_mat[sd + c] = prow1[out_plan.desc.selected_survivor_indices[c]];
            }
        }
    }

    if (ed > 0u && pay->data_kind == DirectDataExecKind::None) {
        const size_t mat_bytes = static_cast<size_t>(ed) * K * sizeof(uint16_t);
        if (mat_bytes <= kPreparedDirectMaxCoeffBytes) {
            pay->data_kind = DirectDataExecKind::MergedMatrix;
            pay->merged_mat.assign(static_cast<size_t>(ed) * K, uint16_t{0u});
            bool ok = false;
            if (is_norm_cauchy) {
                ok = gf65536_build_cauchy_merged_repair(
                    pay->merged_mat.data(), self->parity_mat_.data(),
                    out_plan.desc.erased_data_indices.data(), ed,
                    out_plan.desc.selected_survivor_indices.data(), sd, surv_parity.data(), K,
                    self->alpha_);
            }
            if (!ok) {
                std::vector<uint16_t> b_mat(static_cast<size_t>(ed) * ed, uint16_t{0u});
                std::vector<uint16_t> b_inv(static_cast<size_t>(ed) * ed, uint16_t{0u});
                for (uint32_t a = 0u; a < ed; ++a) {
                    const uint16_t* prow =
                        self->parity_mat_.data() + static_cast<size_t>(surv_parity[a]) * K;
                    for (uint32_t b = 0u; b < ed; ++b) {
                        b_mat[static_cast<size_t>(a) * ed + b] =
                            prow[out_plan.desc.erased_data_indices[b]];
                    }
                }
                if (!gf65536_invert_matrix_ws(b_mat.data(), b_inv.data(), ed, self->alpha_)) {
                    return CodecStatus::InternalError;
                }
                for (uint32_t b = 0u; b < ed; ++b) {
                    uint16_t* drow = pay->merged_mat.data() + static_cast<size_t>(b) * K;
                    for (uint32_t c = 0u; c < sd; ++c) {
                        const uint32_t z = out_plan.desc.selected_survivor_indices[c];
                        uint16_t acc = 0u;
                        for (uint32_t a = 0u; a < ed; ++a) {
                            const uint16_t p_az =
                                self->parity_mat_[static_cast<size_t>(surv_parity[a]) * K + z];
                            acc ^= tower_mul(b_inv[static_cast<size_t>(b) * ed + a], p_az,
                                             self->alpha_);
                        }
                        drow[c] = acc;
                    }
                    for (uint32_t a = 0u; a < ed; ++a) {
                        drow[sd + a] = b_inv[static_cast<size_t>(b) * ed + a];
                    }
                }
            }
        } else {
            pay->data_kind = DirectDataExecKind::FallbackDecode;
        }
    }

    if (pay->data_kind != DirectDataExecKind::FallbackDecode &&
        mode == DecodeMode::RecoverAllErased && ep > 0u) {
        if (ep == 1u && row0_ones && out_plan.desc.erased_parity_indices[0] == 0u) {
            pay->par_kind = DirectParExecKind::Row0OnlyXor;
        } else {
            pay->regen_row0_ones = (row0_ones && out_plan.desc.erased_parity_indices[0] == 0u);
            pay->regen_col0_ones = col0_ones;
            const size_t par_bytes = static_cast<size_t>(ep) * K * sizeof(uint16_t);
            if (par_bytes <= kPreparedDirectMaxCoeffBytes) {
                pay->par_kind = DirectParExecKind::Matrix;
                pay->erased_par_mat.resize(static_cast<size_t>(ep) * K);
                for (uint32_t r = 0u; r < ep; ++r) {
                    const uint32_t pidx = out_plan.desc.erased_parity_indices[r];
                    std::memcpy(pay->erased_par_mat.data() + static_cast<size_t>(r) * K,
                                self->parity_mat_.data() + static_cast<size_t>(pidx) * K,
                                static_cast<size_t>(K) * sizeof(uint16_t));
                }
            } else {
                pay->par_kind = DirectParExecKind::MatrixStreamed;
            }
        }
    }

    if (pay->data_kind == DirectDataExecKind::FallbackDecode) {
        out_plan.desc.strategy = RepairStrategy::FallbackDecode;
    } else if (ed == 0u) {
        out_plan.desc.strategy = (pay->par_kind == DirectParExecKind::Row0OnlyXor)
                                     ? RepairStrategy::SingleXor
                                     : RepairStrategy::ScaledCauchy;
    } else if (pay->data_kind == DirectDataExecKind::Row0SingleXor &&
               pay->par_kind == DirectParExecKind::None) {
        out_plan.desc.strategy = RepairStrategy::SingleXor;
    } else if (pay->data_kind == DirectDataExecKind::Row0SingleXor ||
               pay->data_kind == DirectDataExecKind::Row0TwoFast) {
        out_plan.desc.strategy = RepairStrategy::DirectRow0Fast;
    } else {
        out_plan.desc.strategy = RepairStrategy::ScaledCauchy;
    }

        out_plan.desc.coeff_bytes =
            (pay->merged_mat.size() + pay->two_syn_mat.size() + pay->erased_par_mat.size()) *
            sizeof(uint16_t);
        return CodecStatus::Ok;
    };
    const CodecStatus fst = fill_pay(self, mode, out_plan, pay.get());
    if (fst != CodecStatus::Ok) return fst;
    out_plan.payload = std::move(pay);
    return CodecStatus::Ok;
}

CodecStatus Regime0RepairAccess::execute_gf65536(const IErasureCodec* codec,
                                                 const void* /*ctx*/,
                                                 const PreparedRepairPlan& plan,
                                                 uint8_t* const* shards,
                                                 size_t shard_bytes,
                                                 CodecWorkspace& workspace,
                                                 PinnedThreadPool* pool) {
    const auto* self = static_cast<const Regime0DirectGF65536*>(codec);
    const auto* pay = plan.payload_as<DirectGF65536RepairPayload>();
    if (!pay || !shards || (shard_bytes & 1u) != 0u ||
        plan.desc.erased_mask.size() != self->cfg_.N) {
        return CodecStatus::InvalidArguments;
    }
    if (pay->data_kind == DirectDataExecKind::FallbackDecode) {
        return self->decode(shards, plan.desc.erased_mask.data(), shard_bytes, workspace, pool,
                            plan.desc.decode_mode);
    }

    const uint32_t K = self->cfg_.K;
    const uint32_t N = self->cfg_.N;
    const DecodeMode mode = plan.desc.decode_mode;
    for (uint32_t i = 0u; i < N; ++i) {
        const bool need = (plan.desc.erased_mask[i] == 0u) ||
                          (mode == DecodeMode::RecoverAllErased) || (i < K);
        if (need) {
            if (!shards[i]) return CodecStatus::InvalidArguments;
        }
    }
    if (shard_bytes == 0u ||
        (pay->data_kind == DirectDataExecKind::None && pay->par_kind == DirectParExecKind::None)) {
        return CodecStatus::Ok;
    }

    const uint32_t ed = plan.desc.erased_data_count;
    const uint32_t ep = plan.desc.erased_parity_count;
    const uint32_t sd = K - ed;
    const bool need_srcs = (pay->data_kind != DirectDataExecKind::None &&
                            pay->data_kind != DirectDataExecKind::Raid5Xor);
    const uint32_t need_dsts = std::max(
        (pay->data_kind == DirectDataExecKind::MergedMatrix) ? ed : 0u,
        (pay->par_kind == DirectParExecKind::Matrix) ? ep : 0u);

    const uint8_t** srcs = nullptr;
    uint8_t** dsts = nullptr;

    if ((need_srcs && K > kDirectGF16VerifyStackMaxK) || need_dsts > 128u) {
        const size_t req_ws = workspace_bytes_gf65536(codec, nullptr, plan, shard_bytes);
        if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (req_ws > 0u && (!workspace.data() || !is_aligned64_ptr(workspace.data()))) {
            return CodecStatus::UnalignedBuffer;
        }
        CheckedWorkspaceLayout lay(workspace.data(), workspace.capacity_bytes());
        if (need_srcs) {
            srcs = lay.alloc_array<const uint8_t*>(K);
        }
        if (need_dsts > 0u) {
            dsts = lay.alloc_array<uint8_t*>(need_dsts);
        }
        if (lay.overflow || (need_srcs && !srcs) || (need_dsts > 0u && !dsts)) {
            return CodecStatus::WorkspaceTooSmall;
        }
    }

    const size_t cb = self->cfg_.chunk_bytes;

    switch (pay->data_kind) {
        case DirectDataExecKind::None:
            break;
        case DirectDataExecKind::Raid5Xor: {
            const uint32_t ea = plan.desc.erased_data_indices[0];
            const bool use_nt_d =
                r0_should_use_nt_force_only(shard_bytes, self->cfg_.nt_policy) &&
                (pay->par_kind == DirectParExecKind::None);
            if (sd == 0u) {
                run_stripe_parallel(1u, shard_bytes, pool, [&](size_t off, size_t len) {
                    copy_buf_to_stripe(shards[ea] + off, shards[K] + off, len, use_nt_d);
                });
            } else {
                // Zero-workspace RAID-5 XOR directly over the two contiguous survivor spans
                // [0, ea) and [ea+1, K] (works for arbitrary K <= 65535 with 0 B workspace).
                run_stripe_parallel(K, shard_bytes, pool, [&](size_t off, size_t len) {
                    const uint32_t tail_cnt = K - ea;  // [ea+1 .. K] inclusive of P_0
                    for (size_t sub = 0u; sub < len; sub += cb) {
                        const size_t slen = std::min(cb, len - sub);
                        bool first = true;
                        for (uint32_t jb = 0u; jb < ea; ) {
                            const uint32_t jcnt = std::min<uint32_t>(kSourceBatch, ea - jb);
                            raid5_xor_stripe(shards[ea], shards + jb, jcnt, off + sub, slen, first,
                                             /*nt_store=*/false);
                            first = false;
                            jb += jcnt;
                        }
                        for (uint32_t jb = 0u; jb < tail_cnt; ) {
                            const uint32_t jcnt = std::min<uint32_t>(kSourceBatch, tail_cnt - jb);
                            const bool is_last = (jb + jcnt == tail_cnt);
                            raid5_xor_stripe(shards[ea], shards + (ea + 1u + jb), jcnt, off + sub,
                                             slen, first, use_nt_d && is_last);
                            first = false;
                            jb += jcnt;
                        }
                    }
                });
            }
            break;
        }
        case DirectDataExecKind::Row0SingleXor: {
            const uint32_t ea = plan.desc.erased_data_indices[0];
            const bool use_nt_d =
                r0_should_use_nt_single_pass(K, shard_bytes, self->hw_l3_bytes_per_ccd_, pool,
                                             self->cfg_.nt_policy, kSourceBatch) &&
                (pay->par_kind == DirectParExecKind::None);
            if (sd == 0u) {
                const uint32_t src_idx = plan.desc.selected_survivor_indices[0];
                run_stripe_parallel(1u, shard_bytes, pool, [&](size_t off, size_t len) {
                    copy_buf_to_stripe(shards[ea] + off, shards[src_idx] + off, len, use_nt_d);
                });
            } else {
                run_stripe_parallel(K, shard_bytes, pool, [&](size_t off, size_t len) {
                    const uint8_t* bsrcs[kSourceBatch];
                    for (size_t sub = 0u; sub < len; sub += cb) {
                        const size_t slen = std::min(cb, len - sub);
                        for (uint32_t jb = 0u; jb < K; jb += kSourceBatch) {
                            const uint32_t jcnt = std::min(kSourceBatch, K - jb);
                            for (uint32_t u = 0u; u < jcnt; ++u) {
                                bsrcs[u] = shards[plan.desc.selected_survivor_indices[jb + u]];
                            }
                            raid5_xor_stripe(shards[ea], bsrcs, jcnt, off + sub, slen, jb == 0u,
                                             use_nt_d && (jb + jcnt == K));
                        }
                    }
                });
            }
            break;
        }
        case DirectDataExecKind::Row0TwoFast: {
            const uint32_t ea = plan.desc.erased_data_indices[0];
            const uint32_t eb = plan.desc.erased_data_indices[1];
            const bool use_nt_d =
                r0_should_use_nt_force_only(shard_bytes, self->cfg_.nt_policy) &&
                (pay->par_kind == DirectParExecKind::None);
            if (srcs != nullptr && sd > 0u) {
                for (uint32_t c = 0u; c < sd; ++c) {
                    srcs[c] = shards[plan.desc.selected_survivor_indices[c]];
                }
            }
            uint8_t* dst2[2] = {shards[ea], shards[eb]};
            run_stripe_parallel(K, shard_bytes, pool, [&](size_t off, size_t len) {
                if (use_nt_d) {
                    constexpr uint32_t kSrcB = 24u;
                    constexpr size_t kSubB = 256u;
                    alignas(64) uint8_t stg_a[kSubB];
                    alignas(64) uint8_t stg_b[kSubB];
                    alignas(64) uint8_t tmp[2u * kSubB];
                    uint16_t sub_mat[2u * kSrcB];
                    const uint8_t* bsrcs[kSrcB];
                    uint8_t* sdst2[2] = {stg_a, stg_b};
                    uint8_t* tdst2[2] = {tmp, tmp + kSubB};
                    for (size_t s2 = 0u; s2 < len; s2 += kSubB) {
                        const size_t s2len = std::min(kSubB, len - s2);
                        const size_t cur = off + s2;
                        if (sd == 0u) {
                            copy_shard_avx2(stg_a, shards[K] + cur, s2len);
                            copy_shard_avx2(stg_b, shards[K + pay->r1] + cur, s2len);
                        } else {
                            for (uint32_t jb = 0u; jb < sd; jb += kSrcB) {
                                const uint32_t jcnt = std::min<uint32_t>(kSrcB, sd - jb);
                                for (uint32_t u = 0u; u < jcnt; ++u) {
                                    const uint8_t* base_src =
                                        (srcs != nullptr)
                                            ? srcs[jb + u]
                                            : shards[plan.desc.selected_survivor_indices[jb + u]];
                                    bsrcs[u] = base_src + cur;
                                }
                                std::memcpy(sub_mat, pay->two_syn_mat.data() + jb,
                                            static_cast<size_t>(jcnt) * sizeof(uint16_t));
                                std::memcpy(sub_mat + jcnt, pay->two_syn_mat.data() + sd + jb,
                                            static_cast<size_t>(jcnt) * sizeof(uint16_t));
                                gf65536_matmul_dispatch_range(
                                    (jb == 0u) ? sdst2 : tdst2, 2u, bsrcs, jcnt, sub_mat,
                                    self->alpha_, 0u, s2len, self->planar_altmap_, kSubB,
                                    /*row0_is_ones=*/true,
                                    /*col0_is_ones=*/(jb == 0u && pay->two_col0_ones));
                                if (jb > 0u) {
                                    const uint8_t* xp0[1] = {tdst2[0]};
                                    const uint8_t* xp1[1] = {tdst2[1]};
                                    raid5_xor_stripe(stg_a, xp0, 1u, 0u, s2len, false);
                                    raid5_xor_stripe(stg_b, xp1, 1u, 0u, s2len, false);
                                }
                            }
                            const uint8_t* p0_only[1] = {shards[K] + cur};
                            const uint8_t* p1_only[1] = {shards[K + pay->r1] + cur};
                            raid5_xor_stripe(stg_a, p0_only, 1u, 0u, s2len, false);
                            raid5_xor_stripe(stg_b, p1_only, 1u, 0u, s2len, false);
                        }
                        solve_two_data_inplace_gf65536_gfni(stg_a, stg_b, pay->ga, pay->inv_diff,
                                                            self->alpha_, self->planar_altmap_,
                                                            0u, s2len);
                        copy_buf_to_stripe(shards[ea] + cur, stg_a, s2len, true);
                        copy_buf_to_stripe(shards[eb] + cur, stg_b, s2len, true);
                    }
                    return;
                }
                for (size_t sub = 0u; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    if (sd == 0u) {
                        copy_shard_avx2(shards[ea] + off + sub, shards[K] + off + sub, slen);
                        copy_shard_avx2(shards[eb] + off + sub, shards[K + pay->r1] + off + sub,
                                        slen);
                    } else if (srcs != nullptr) {
                        gf65536_matmul_dispatch_range(dst2, 2u, srcs, sd, pay->two_syn_mat.data(),
                                                      self->alpha_, off + sub, slen,
                                                      self->planar_altmap_, slen,
                                                      /*row0_is_ones=*/true,
                                                      /*col0_is_ones=*/pay->two_col0_ones);
                        const uint8_t* p0_only[1] = {shards[K]};
                        const uint8_t* p1_only[1] = {shards[K + pay->r1]};
                        raid5_xor_stripe(shards[ea], p0_only, 1u, off + sub, slen, false);
                        raid5_xor_stripe(shards[eb], p1_only, 1u, off + sub, slen, false);
                    } else if (sd <= 32u) {
                        const uint8_t* s32[32];
                        for (uint32_t c = 0u; c < sd; ++c) {
                            s32[c] = shards[plan.desc.selected_survivor_indices[c]];
                        }
                        gf65536_matmul_dispatch_range(dst2, 2u, s32, sd, pay->two_syn_mat.data(),
                                                      self->alpha_, off + sub, slen,
                                                      self->planar_altmap_, slen,
                                                      /*row0_is_ones=*/true,
                                                      /*col0_is_ones=*/pay->two_col0_ones);
                        const uint8_t* p0_only[1] = {shards[K]};
                        const uint8_t* p1_only[1] = {shards[K + pay->r1]};
                        raid5_xor_stripe(shards[ea], p0_only, 1u, off + sub, slen, false);
                        raid5_xor_stripe(shards[eb], p1_only, 1u, off + sub, slen, false);
                    } else {
                        constexpr uint32_t kSrcB = 24u;
                        constexpr size_t kSubB = 256u;
                        alignas(64) uint8_t tmp[2u * kSubB];
                        uint16_t sub_mat[2u * kSrcB];
                        const uint8_t* bsrcs[kSrcB];
                        uint8_t* tdst2[2] = {tmp, tmp + kSubB};
                        for (size_t s2 = 0u; s2 < slen; s2 += kSubB) {
                            const size_t s2len = std::min(kSubB, slen - s2);
                            const size_t cur = off + sub + s2;
                            uint8_t* cdst2[2] = {shards[ea] + cur, shards[eb] + cur};
                            for (uint32_t jb = 0u; jb < sd; jb += kSrcB) {
                                const uint32_t jcnt = std::min<uint32_t>(kSrcB, sd - jb);
                                for (uint32_t u = 0u; u < jcnt; ++u) {
                                    bsrcs[u] =
                                        shards[plan.desc.selected_survivor_indices[jb + u]] + cur;
                                }
                                std::memcpy(sub_mat, pay->two_syn_mat.data() + jb,
                                            static_cast<size_t>(jcnt) * sizeof(uint16_t));
                                std::memcpy(sub_mat + jcnt, pay->two_syn_mat.data() + sd + jb,
                                            static_cast<size_t>(jcnt) * sizeof(uint16_t));
                                gf65536_matmul_dispatch_range(
                                    (jb == 0u) ? cdst2 : tdst2, 2u, bsrcs, jcnt, sub_mat,
                                    self->alpha_, 0u, s2len, self->planar_altmap_, kSubB,
                                    /*row0_is_ones=*/true,
                                    /*col0_is_ones=*/(jb == 0u && pay->two_col0_ones));
                                if (jb > 0u) {
                                    const uint8_t* xp0[1] = {tdst2[0]};
                                    const uint8_t* xp1[1] = {tdst2[1]};
                                    raid5_xor_stripe(cdst2[0], xp0, 1u, 0u, s2len, false);
                                    raid5_xor_stripe(cdst2[1], xp1, 1u, 0u, s2len, false);
                                }
                            }
                        }
                        const uint8_t* p0_only[1] = {shards[K]};
                        const uint8_t* p1_only[1] = {shards[K + pay->r1]};
                        raid5_xor_stripe(shards[ea], p0_only, 1u, off + sub, slen, false);
                        raid5_xor_stripe(shards[eb], p1_only, 1u, off + sub, slen, false);
                    }
                    solve_two_data_inplace_gf65536_gfni(shards[ea], shards[eb], pay->ga,
                                                        pay->inv_diff, self->alpha_,
                                                        self->planar_altmap_, off + sub, slen);
                }
            }, /*num_dst=*/2u);
            break;
        }
        case DirectDataExecKind::MergedMatrix: {
            const bool use_nt_m =
                r0_should_use_nt(N, shard_bytes, self->hw_l3_bytes_per_ccd_, pool, self->cfg_.nt_policy) &&
                (pay->par_kind == DirectParExecKind::None);
            if (srcs != nullptr && dsts != nullptr) {
                for (uint32_t c = 0u; c < K; ++c) {
                    srcs[c] = shards[plan.desc.selected_survivor_indices[c]];
                }
                for (uint32_t b = 0u; b < ed; ++b) {
                    dsts[b] = shards[plan.desc.erased_data_indices[b]];
                }
                run_matmul_2d_parallel(K, ed, shard_bytes, pool,
                                       [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                                           gf65536_matmul_dispatch_range(
                                               dsts + r0, rcnt, srcs, K,
                                               pay->merged_mat.data() + static_cast<size_t>(r0) * K,
                                               self->alpha_, off, len, self->planar_altmap_, cb,
                                               false, false, use_nt_m);
                                       });
            } else if (K <= 32u && ed <= 16u) {
                run_matmul_2d_parallel(K, ed, shard_bytes, pool,
                                       [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                                           const uint8_t* s32[32];
                                           uint8_t* d16[16];
                                           for (uint32_t c = 0u; c < K; ++c) {
                                               s32[c] = shards[plan.desc.selected_survivor_indices[c]];
                                           }
                                           for (uint32_t b = 0u; b < rcnt; ++b) {
                                               d16[b] = shards[plan.desc.erased_data_indices[r0 + b]];
                                           }
                                           gf65536_matmul_dispatch_range(
                                               d16, rcnt, s32, K,
                                               pay->merged_mat.data() + static_cast<size_t>(r0) * K,
                                               self->alpha_, off, len, self->planar_altmap_, cb,
                                               false, false, use_nt_m);
                                       });
            } else {
                run_matmul_2d_parallel(
                    K, ed, shard_bytes, pool,
                    [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                        constexpr uint32_t kRowB = 4u;
                        constexpr uint32_t kSrcB = 16u;
                        constexpr size_t kSubB = 128u;
                        alignas(64) uint8_t tmp[kRowB * kSubB];
                        alignas(64) uint8_t acc[kRowB * kSubB];
                        uint16_t sub_mat[kRowB * kSrcB];
                        const uint8_t* bsrcs[kSrcB];
                        uint8_t* bdsts[kRowB];
                        uint8_t* tdsts[kRowB];
                        uint8_t* adsts[kRowB];
                        for (uint32_t u = 0u; u < kRowB; ++u) {
                            tdsts[u] = tmp + u * kSubB;
                            adsts[u] = acc + u * kSubB;
                        }
                        for (size_t sub = 0u; sub < len; sub += kSubB) {
                            const size_t slen = std::min(kSubB, len - sub);
                            const size_t cur = off + sub;
                            for (uint32_t dr = 0u; dr < rcnt; dr += kRowB) {
                                const uint32_t rows = std::min<uint32_t>(kRowB, rcnt - dr);
                                const uint32_t r_abs = r0 + dr;
                                for (uint32_t u = 0u; u < rows; ++u) {
                                    bdsts[u] = shards[plan.desc.erased_data_indices[r_abs + u]] + cur;
                                }
                                uint8_t** const first_dsts = use_nt_m ? adsts : bdsts;
                                for (uint32_t jb = 0u; jb < K; jb += kSrcB) {
                                    const uint32_t jcnt = std::min<uint32_t>(kSrcB, K - jb);
                                    for (uint32_t u = 0u; u < jcnt; ++u) {
                                        bsrcs[u] =
                                            shards[plan.desc.selected_survivor_indices[jb + u]] + cur;
                                    }
                                    for (uint32_t u = 0u; u < rows; ++u) {
                                        std::memcpy(
                                            sub_mat + static_cast<size_t>(u) * jcnt,
                                            pay->merged_mat.data() + static_cast<size_t>(r_abs + u) * K + jb,
                                            static_cast<size_t>(jcnt) * sizeof(uint16_t));
                                    }
                                    gf65536_matmul_dispatch_range(
                                        (jb == 0u) ? first_dsts : tdsts, rows, bsrcs, jcnt, sub_mat,
                                        self->alpha_, 0u, slen, self->planar_altmap_, kSubB);
                                    if (jb > 0u) {
                                        for (uint32_t u = 0u; u < rows; ++u) {
                                            const uint8_t* xp[1] = {tdsts[u]};
                                            raid5_xor_stripe(first_dsts[u], xp, 1u, 0u, slen, false);
                                        }
                                    }
                                }
                                if (use_nt_m) {
                                    for (uint32_t u = 0u; u < rows; ++u) {
                                        copy_buf_to_stripe(bdsts[u], adsts[u], slen, true);
                                    }
                                }
                            }
                        }
                    });
            }
            break;
        }
        case DirectDataExecKind::FallbackDecode:
            return CodecStatus::InternalError;
    }

    (void)ep;
    return execute_gf65536_par(self, pay, plan, shards, shard_bytes, pool);
}

CHEETAH_NOINLINE CodecStatus Regime0RepairAccess::execute_gf65536_par(
    const Regime0DirectGF65536* self,
    const void* pay_ptr,
    const PreparedRepairPlan& plan,
    uint8_t* const* shards,
    size_t shard_bytes,
    PinnedThreadPool* pool) {
    const auto* pay = static_cast<const DirectGF65536RepairPayload*>(pay_ptr);
    const uint32_t K = self->cfg_.K;
    const uint32_t ep = plan.desc.erased_parity_count;
    const size_t cb = self->cfg_.chunk_bytes;
    const bool use_nt =
        r0_should_use_nt(self->cfg_.N, shard_bytes, self->hw_l3_bytes_per_ccd_, pool, self->cfg_.nt_policy);
    switch (pay->par_kind) {
        case DirectParExecKind::None:
            break;
        case DirectParExecKind::Raid5Xor:
        case DirectParExecKind::Row0OnlyXor: {
            run_stripe_parallel(K, shard_bytes, pool, [&](size_t off, size_t len) {
                for (size_t sub = 0u; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    for (uint32_t jb = 0u; jb < K; jb += kSourceBatch) {
                        const uint32_t jcnt = std::min(kSourceBatch, K - jb);
                        raid5_xor_stripe(shards[K], shards + jb, jcnt, off + sub, slen, jb == 0u,
                                         use_nt && (jb + jcnt == K));
                    }
                }
            });
            break;
        }
        case DirectParExecKind::Matrix: {
            run_matmul_2d_parallel(
                K, ep, shard_bytes, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                    uint8_t* sub_dsts[16];
                    for (uint32_t dr = 0u; dr < rcnt; dr += 16u) {
                        const uint32_t rows = std::min<uint32_t>(16u, rcnt - dr);
                        const uint32_t r_abs = r0 + dr;
                        for (uint32_t u = 0u; u < rows; ++u) {
                            sub_dsts[u] = shards[K + plan.desc.erased_parity_indices[r_abs + u]];
                        }
                        gf65536_matmul_dispatch_range(
                            sub_dsts, rows, shards, K,
                            pay->erased_par_mat.data() + static_cast<size_t>(r_abs) * K, self->alpha_, off,
                            len, self->planar_altmap_, cb,
                            /*row0_is_ones=*/(pay->regen_row0_ones && r_abs == 0u),
                            /*col0_is_ones=*/pay->regen_col0_ones,
                            /*nt_store=*/use_nt);
                    }
                });
            break;
        }
        case DirectParExecKind::MatrixStreamed: {
            for (uint32_t r = 0u; r < ep; ++r) {
                const uint32_t pidx = plan.desc.erased_parity_indices[r];
                uint8_t* dst1[1] = {shards[K + pidx]};
                const uint16_t* prow = self->parity_mat_.data() + static_cast<size_t>(pidx) * K;
                const bool r0_ones = (pay->regen_row0_ones && r == 0u);
                run_stripe_parallel(K, shard_bytes, pool, [&](size_t off, size_t len) {
                    gf65536_matmul_dispatch_range(dst1, 1u, shards, K, prow, self->alpha_, off, len,
                                                  self->planar_altmap_, cb, r0_ones,
                                                  pay->regen_col0_ones, /*nt_store=*/use_nt);
                });
            }
            break;
        }
        case DirectParExecKind::Raid6PQ:
        case DirectParExecKind::Raid6QOnly:
            return CodecStatus::InternalError;
    }

    return CodecStatus::Ok;
}

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
}  // namespace avx512_backend

std::unique_ptr<IErasureCodec> make_regime0_direct_gf256_avx512(
    uint32_t N,
    uint32_t K,
    uint32_t chunk_bytes,
    bool* out_oom) {
    if (out_oom) *out_oom = false;
    std::unique_ptr<avx512_backend::Regime0DirectGF256> c(
        new (std::nothrow) avx512_backend::Regime0DirectGF256(N, K, chunk_bytes));
    if (!c) {
        if (out_oom) *out_oom = true;
        return nullptr;
    }
    if (!c->init_valid()) {
        if (out_oom && c->init_oom()) *out_oom = true;
        return nullptr;
    }
    return c;
}

std::unique_ptr<IErasureCodec> make_regime0_direct_gf65536_avx512(
    uint32_t N,
    uint32_t K,
    uint8_t alpha,
    bool planar_altmap,
    uint32_t chunk_bytes,
    bool* out_oom) {
    if (out_oom) *out_oom = false;
    std::unique_ptr<avx512_backend::Regime0DirectGF65536> c(
        new (std::nothrow) avx512_backend::Regime0DirectGF65536(
            N, K, alpha, planar_altmap, chunk_bytes));
    if (!c) {
        if (out_oom) *out_oom = true;
        return nullptr;
    }
    if (!c->init_valid()) {
        if (out_oom && c->init_oom()) *out_oom = true;
        return nullptr;
    }
    return c;
}
#endif

}  // namespace cheetah_core

#endif  // defined(__x86_64__) || defined(_M_X64)
