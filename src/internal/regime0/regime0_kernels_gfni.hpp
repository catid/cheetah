#pragma once

#include <cstddef>
#include <cstdint>

namespace cheetah_core::r0_gfni {

void copy_shard_avx2(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept;

void raid5_xor_stripe(uint8_t* __restrict dst,
                      const uint8_t* const* __restrict srcs,
                      uint32_t num_src,
                      size_t offset,
                      size_t len,
                      bool first_batch,
                      bool nt_store = false) noexcept;

void raid6_pq_stripe(uint8_t* __restrict dst_p,
                     uint8_t* __restrict dst_q,
                     const uint8_t* const* __restrict srcs,
                     const uint8_t* __restrict coefs_q,
                     uint32_t num_src,
                     size_t offset,
                     size_t len,
                     bool first_batch,
                     bool nt_store = false) noexcept;

void raid6_solve_two_data_inplace_gfni(uint8_t* __restrict buf_a,
                                       uint8_t* __restrict buf_b,
                                       uint8_t coef_a_sp,
                                       uint8_t coef_inv_diff,
                                       size_t offset,
                                       size_t len) noexcept;

// Requires `len` to be a multiple of 64 bytes (standard 64B GF(2^16) stripe contract).
void solve_two_data_inplace_gf65536_gfni(uint8_t* __restrict buf_a,
                                         uint8_t* __restrict buf_b,
                                         uint16_t coef_a_sp,
                                         uint16_t coef_inv_diff,
                                         uint8_t alpha,
                                         bool planar_altmap,
                                         size_t offset,
                                         size_t len) noexcept;

void gf256_matmul_dispatch_range(uint8_t* const* dsts,
                                 uint32_t num_dst,
                                 const uint8_t* const* srcs,
                                 uint32_t num_src,
                                 const uint8_t* row_major_mat,
                                 size_t offset,
                                 size_t len,
                                 size_t chunk_bytes,
                                 bool row0_is_ones = false,
                                 bool col0_is_ones = false,
                                 bool nt_store = false) noexcept;

// Contract: num_dst <= 8 && num_src <= 8 (64-byte single-packet accumulator).
void gf256_matmul_pkt64_acc(uint8_t* const* dsts,
                            uint32_t num_dst,
                            const uint8_t* const* srcs,
                            uint32_t num_src,
                            const uint8_t* col_mat,
                            bool first_batch,
                            bool row0_is_ones,
                            bool col0_is_ones) noexcept;

void gf256_encode_1pass_pretransposed(uint8_t* const* __restrict dsts,
                                      uint32_t num_dst,
                                      const uint8_t* const* __restrict srcs,
                                      uint32_t num_src,
                                      const uint8_t* __restrict col_mat,
                                      size_t offset,
                                      size_t len,
                                      bool row0_is_ones,
                                      bool col0_is_ones) noexcept;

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
                                   bool row0_is_ones = false,
                                   bool col0_is_ones = false,
                                   bool nt_store = false) noexcept;

// XMM GFNI normalized-Cauchy merged repair matrix builder for GF(2^8) (ed <= 16, K <= 64).
// Returns false on unsupported dimensions or degenerate denominators so caller falls back cleanly.
bool gf256_build_cauchy_merged_repair_gfni(uint8_t* merged_mat,
                                           const uint32_t* erased_data,
                                           uint32_t ed,
                                           const uint32_t* surv_data,
                                           uint32_t sd,
                                           const uint32_t* surv_parity,
                                           uint32_t K) noexcept;

uint8_t xor_cmp_or_reduce(const uint8_t* a, const uint8_t* b, size_t len) noexcept;

void gf256_mac_rmw_4out(uint8_t* const dsts[4],
                        uint32_t num_dst,
                        const uint8_t* const* srcs,
                        uint32_t num_src,
                        const uint8_t* row_major_mat,
                        bool row0_is_ones,
                        size_t len) noexcept;

void gf256_mac_rmw_1src_8out(uint8_t* const dsts[8],
                             uint32_t num_dst,
                             const uint8_t* src,
                             const uint8_t* src_xor,
                             const uint8_t* coeffs,
                             bool row0_is_ones,
                             size_t len) noexcept;

}  // namespace cheetah_core::r0_gfni

#if defined(CHEETAH_HAS_AVX512_GFNI)
namespace cheetah_core::r0_avx512_gfni {

void copy_shard_avx2(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept;

void raid5_xor_stripe(uint8_t* __restrict dst,
                      const uint8_t* const* __restrict srcs,
                      uint32_t num_src,
                      size_t offset,
                      size_t len,
                      bool first_batch,
                      bool nt_store = false) noexcept;

void raid6_pq_stripe(uint8_t* __restrict dst_p,
                     uint8_t* __restrict dst_q,
                     const uint8_t* const* __restrict srcs,
                     const uint8_t* __restrict coefs_q,
                     uint32_t num_src,
                     size_t offset,
                     size_t len,
                     bool first_batch,
                     bool nt_store = false) noexcept;

void raid6_solve_two_data_inplace_gfni(uint8_t* __restrict buf_a,
                                       uint8_t* __restrict buf_b,
                                       uint8_t coef_a_sp,
                                       uint8_t coef_inv_diff,
                                       size_t offset,
                                       size_t len) noexcept;

// Requires `len` to be a multiple of 64 bytes (standard 64B GF(2^16) stripe contract).
void solve_two_data_inplace_gf65536_gfni(uint8_t* __restrict buf_a,
                                         uint8_t* __restrict buf_b,
                                         uint16_t coef_a_sp,
                                         uint16_t coef_inv_diff,
                                         uint8_t alpha,
                                         bool planar_altmap,
                                         size_t offset,
                                         size_t len) noexcept;

void gf256_matmul_dispatch_range(uint8_t* const* dsts,
                                 uint32_t num_dst,
                                 const uint8_t* const* srcs,
                                 uint32_t num_src,
                                 const uint8_t* row_major_mat,
                                 size_t offset,
                                 size_t len,
                                 size_t chunk_bytes,
                                 bool row0_is_ones = false,
                                 bool col0_is_ones = false,
                                 bool nt_store = false) noexcept;

// Contract: num_dst <= 8 && num_src <= 8 (64-byte single-packet accumulator).
void gf256_matmul_pkt64_acc(uint8_t* const* dsts,
                            uint32_t num_dst,
                            const uint8_t* const* srcs,
                            uint32_t num_src,
                            const uint8_t* col_mat,
                            bool first_batch,
                            bool row0_is_ones,
                            bool col0_is_ones) noexcept;

void gf256_encode_1pass_pretransposed(uint8_t* const* __restrict dsts,
                                      uint32_t num_dst,
                                      const uint8_t* const* __restrict srcs,
                                      uint32_t num_src,
                                      const uint8_t* __restrict col_mat,
                                      size_t offset,
                                      size_t len,
                                      bool row0_is_ones,
                                      bool col0_is_ones) noexcept;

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
                                   bool row0_is_ones = false,
                                   bool col0_is_ones = false,
                                   bool nt_store = false) noexcept;

bool gf256_build_cauchy_merged_repair_gfni(uint8_t* merged_mat,
                                           const uint32_t* erased_data,
                                           uint32_t ed,
                                           const uint32_t* surv_data,
                                           uint32_t sd,
                                           const uint32_t* surv_parity,
                                           uint32_t K) noexcept;

uint8_t xor_cmp_or_reduce(const uint8_t* a, const uint8_t* b, size_t len) noexcept;

void gf256_mac_rmw_4out(uint8_t* const dsts[4],
                        uint32_t num_dst,
                        const uint8_t* const* srcs,
                        uint32_t num_src,
                        const uint8_t* row_major_mat,
                        bool row0_is_ones,
                        size_t len) noexcept;

void gf256_mac_rmw_1src_8out(uint8_t* const dsts[8],
                             uint32_t num_dst,
                             const uint8_t* src,
                             const uint8_t* src_xor,
                             const uint8_t* coeffs,
                             bool row0_is_ones,
                             size_t len) noexcept;

void gf256_mac_rmw_2src_8out(uint8_t* const dsts[8],
                             uint32_t num_dst,
                             const uint8_t* a0,
                             const uint8_t* b0,
                             const uint8_t* a1,
                             const uint8_t* b1,
                             const uint8_t* coeffs0,
                             const uint8_t* coeffs1,
                             bool row0_is_ones,
                             size_t len) noexcept;

void gf256_mac_rmw_4src_8out(uint8_t* const dsts[8],
                             uint32_t num_dst,
                             const uint8_t* const a[4],
                             const uint8_t* const b[4],
                             uint32_t num_src,
                             const uint8_t* row_major_coeffs,
                             uint32_t coeff_stride,
                             bool row0_is_ones,
                             size_t len) noexcept;

}  // namespace cheetah_core::r0_avx512_gfni
#endif
