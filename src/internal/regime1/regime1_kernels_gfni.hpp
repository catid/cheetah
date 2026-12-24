#pragma once

#include <cstddef>
#include <cstdint>

namespace cheetah_core {

struct GF256DecoupledF4Prepared {
    uint8_t mu0 = 0;
    uint8_t k2 = 0;
    uint8_t k3 = 0;
    uint8_t omega = 0;
};

namespace r1_gfni {

using cheetah_core::GF256DecoupledF4Prepared;

void copy_mem_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept;
void store_mem_nt_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept;
void xor_mem_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept;
void sfence_x86() noexcept;

void gf256_scale_mem_gfni(uint8_t* dst, const uint8_t* src, uint8_t c, size_t bytes) noexcept;
void gf256_scale_store_nt_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, size_t bytes) noexcept;
void gf256_scale_xor_mem_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, size_t bytes) noexcept;
void gf256_xor_scale_inplace_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, size_t bytes) noexcept;
void gf256_gl8_load_scale_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint64_t mat, uint8_t c, size_t bytes) noexcept;
void gf256_scale_gl8_store_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, uint64_t mat_inv, size_t bytes, bool nt_store) noexcept;

void raid5_xor_batch_avx2(uint8_t* __restrict dst, const uint8_t* const* srcs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept;

// Spill-free multi-output GF(2^8) barycentric streaming accumulators (<= 12 live YMMs).
// `coeffs` is 4-byte-strided per source: coeffs[j * 4 + m] for source j in [0..count), output m in [0..NOut).
void bary_accum_1_gf8_gfni(uint8_t* __restrict dst0, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept;
void bary_accum_2_gf8_gfni(uint8_t* __restrict dst0, uint8_t* __restrict dst1, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept;
void bary_accum_3_gf8_gfni(uint8_t* __restrict dst0, uint8_t* __restrict dst1, uint8_t* __restrict dst2, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept;
void bary_accum_4_gf8_gfni(uint8_t* __restrict dst0, uint8_t* __restrict dst1, uint8_t* __restrict dst2, uint8_t* __restrict dst3, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept;
// Spill-free 8-output GF(2^8) streaming accumulator (8-byte coeff stride: coeffs[j * 8 + m]).
void bary_accum_8_gf8_gfni(uint8_t* const* __restrict dsts, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept;

void gf256_r2_fwd_gfni(uint8_t* px, uint8_t* py, uint8_t tw, size_t bytes, size_t pf_bytes, uint8_t unroll) noexcept;
void gf256_r2_fwd_oop_gfni(uint8_t* __restrict dx, uint8_t* __restrict dy, const uint8_t* __restrict px, const uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept;
void gf256_r2_inv_gfni(uint8_t* px, uint8_t* py, uint8_t tw, size_t bytes, size_t pf_bytes, uint8_t unroll) noexcept;
void gf256_r2_fwd_lo_only_gfni(uint8_t* px, const uint8_t* py, uint8_t tw, size_t bytes) noexcept;
void gf256_r2_fwd_lo_only_oop_gfni(uint8_t* __restrict dst, const uint8_t* __restrict px, const uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept;
// Requires `bytes` to be a multiple of 64 bytes (standard 64B LCH slab contract).
void gf256_r2_inv_lo_only_gfni(uint8_t* __restrict px, const uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept;
void gf256_r2_inv_zero_hi_gfni(uint8_t* __restrict px, uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept;

void gf256_r4_cantor_fwd_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, uint8_t tw02, uint8_t tw01, uint8_t tw23, size_t bytes) noexcept;
void gf256_r4_cantor_inv_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, uint8_t tw02, uint8_t tw01, uint8_t tw23, size_t bytes) noexcept;

void gf256_r4_decoupled_f4_fwd_prepared(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, const GF256DecoupledF4Prepared& prep, size_t bytes) noexcept;
void gf256_r4_decoupled_f4_inv_prepared(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, const GF256DecoupledF4Prepared& prep, size_t bytes) noexcept;

void gf256_r8_fwd_gfni(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;
void gf256_r8_inv_gfni(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;

// Fused out-of-place / direct-pointer ingress, XOR-accumulate, and egress LCH kernels
// (strictly 256-bit VEX AVX2 + GFNI, 0 EVEX, 0 inner-loop YMM spills; caller guards !has_gl8_conj).
void gf256_r2_inv_from_ptrs_gfni(uint8_t* __restrict dst_x,
                                 uint8_t* __restrict dst_y,
                                 const uint8_t* __restrict src_x,
                                 const uint8_t* __restrict src_y,
                                 size_t src_off,
                                 uint8_t tw,
                                 size_t bytes) noexcept;
void gf256_r2_inv_xor_acc_gfni(uint8_t* __restrict acc_x,
                               uint8_t* __restrict acc_y,
                               const uint8_t* __restrict src_x,
                               const uint8_t* __restrict src_y,
                               uint8_t tw,
                               size_t bytes) noexcept;
void gf256_r2_inv_zero_hi_xor_acc_gfni(uint8_t* __restrict acc_x,
                                       uint8_t* __restrict acc_y,
                                       const uint8_t* __restrict src_x,
                                       uint8_t tw,
                                       size_t bytes) noexcept;
void gf256_r2_inv_from_ptrs_xor_acc_gfni(uint8_t* __restrict acc_x,
                                         uint8_t* __restrict acc_y,
                                         const uint8_t* __restrict src_x,
                                         const uint8_t* __restrict src_y,
                                         size_t src_off,
                                         uint8_t tw,
                                         size_t bytes) noexcept;
void gf256_r2_fwd_to_ptrs_gfni(uint8_t* __restrict dst_x,
                               uint8_t* __restrict dst_y,
                               size_t dst_off,
                               const uint8_t* __restrict src_x,
                               const uint8_t* __restrict src_y,
                               uint8_t tw,
                               size_t bytes,
                               bool nt_store) noexcept;

void gf256_r4_cantor_inv_from_ptrs_gfni(uint8_t* __restrict dst_base,
                                        size_t dst_row_step,
                                        const uint8_t* const* __restrict src_ptrs,
                                        size_t src_off,
                                        uint8_t tw02,
                                        uint8_t tw01,
                                        uint8_t tw23,
                                        size_t bytes) noexcept;
void gf256_r4_cantor_inv_xor_acc_gfni(uint8_t* __restrict acc_base,
                                      const uint8_t* __restrict src_base,
                                      size_t row_step,
                                      uint8_t tw02,
                                      uint8_t tw01,
                                      uint8_t tw23,
                                      size_t bytes) noexcept;
void gf256_r4_cantor_inv_from_ptrs_xor_acc_gfni(uint8_t* __restrict acc_base,
                                                size_t acc_row_step,
                                                const uint8_t* const* __restrict src_ptrs,
                                                size_t src_off,
                                                uint8_t tw02,
                                                uint8_t tw01,
                                                uint8_t tw23,
                                                size_t bytes) noexcept;
void gf256_r4_cantor_fwd_oop_gfni(uint8_t* __restrict dst_base,
                                  const uint8_t* __restrict src_base,
                                  size_t row_step,
                                  uint8_t tw02,
                                  uint8_t tw01,
                                  uint8_t tw23,
                                  size_t bytes) noexcept;
void gf256_r4_cantor_fwd_to_ptrs_gfni(uint8_t* const* __restrict dst_ptrs,
                                      size_t dst_off,
                                      const uint8_t* __restrict src_base,
                                      size_t src_row_step,
                                      uint8_t tw02,
                                      uint8_t tw01,
                                      uint8_t tw23,
                                      size_t bytes,
                                      bool nt_store) noexcept;

void gf256_r8_inv_from_ptrs_gfni(uint8_t* __restrict dst_base,
                                 size_t dst_row_step,
                                 const uint8_t* const* __restrict src_ptrs,
                                 size_t src_off,
                                 const uint8_t* __restrict tw7,
                                 size_t bytes,
                                 bool cold_pf = false) noexcept;
void gf256_r8_inv_xor_acc_gfni(uint8_t* __restrict acc_base,
                               const uint8_t* __restrict src_base,
                               size_t row_step,
                               const uint8_t* __restrict tw7,
                               size_t bytes) noexcept;
void gf256_r8_inv_from_ptrs_xor_acc_gfni(uint8_t* __restrict acc_base,
                                         size_t acc_row_step,
                                         const uint8_t* const* __restrict src_ptrs,
                                         size_t src_off,
                                         const uint8_t* __restrict tw7,
                                         size_t bytes,
                                         bool cold_pf = false) noexcept;
void gf256_r8_inv_from_ptrs_dual_acc_gfni(uint8_t* __restrict dst_lo,
                                          uint8_t* __restrict dst_hi,
                                          size_t dst_row_step,
                                          const uint8_t* const* __restrict src_ptrs,
                                          size_t src_off,
                                          const uint8_t* __restrict tw7,
                                          uint8_t w_lo,
                                          size_t bytes,
                                          bool init_dst,
                                          bool cold_pf = false) noexcept;
void gf256_r8_fwd_oop_gfni(uint8_t* __restrict dst_base,
                           const uint8_t* __restrict src_base,
                           size_t row_step,
                           const uint8_t* __restrict tw7,
                           size_t bytes) noexcept;
void gf256_r8_fwd_to_ptrs_gfni(uint8_t* const* __restrict dst_ptrs,
                               size_t dst_off,
                               const uint8_t* __restrict src_base,
                               size_t src_row_step,
                               const uint8_t* __restrict tw7,
                               size_t bytes,
                               bool nt_store) noexcept;
void gf256_r8_fwd_xor_scale_inv_gfni(uint8_t* __restrict base,
                                     size_t row_step,
                                     const uint8_t* const* __restrict parity_ptrs,
                                     size_t src_off,
                                     const uint8_t* __restrict lam8,
                                     const uint8_t* __restrict tw7,
                                     size_t bytes) noexcept;
void gf256_r8_fwd_scale_to_ptrs_gfni(uint8_t* const* __restrict dst_ptrs,
                                     size_t dst_off,
                                     const uint8_t* __restrict scales,
                                     const uint8_t* __restrict src_base,
                                     size_t src_row_step,
                                     const uint8_t* __restrict tw7,
                                     size_t bytes,
                                     bool nt_store) noexcept;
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
                                              bool unmerged_t16 = false) noexcept;
void gf256_eval_locator_logs_gfni(const uint8_t* __restrict erased_parent,
                                  const uint8_t* __restrict subspace_pt,
                                  const uint8_t* __restrict log_table,
                                  uint32_t n_par,
                                  uint8_t* __restrict out_logs) noexcept;

void formal_deriv_cantor_range_avx2(uint8_t* slab, uint32_t n, size_t stride, size_t col_begin, size_t col_end) noexcept;
void formal_deriv_cantor_row_avx2(uint8_t* slab, uint32_t r, uint32_t n, size_t stride) noexcept;
void formal_deriv_general_row_gfni(uint8_t* slab, uint32_t r, uint32_t n, size_t stride, size_t col_begin, size_t col_end, const uint8_t* deriv_scale) noexcept;


void quotient_strip_gf8_gfni(uint8_t* const dsts[4],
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
                             size_t off,
                             size_t slen) noexcept;

}  // namespace r1_gfni

#if defined(CHEETAH_HAS_AVX512_GFNI)
namespace r1_avx512_gfni {

using cheetah_core::GF256DecoupledF4Prepared;

void copy_mem_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept;
void store_mem_nt_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept;
void xor_mem_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept;
void sfence_x86() noexcept;

void gf256_scale_mem_gfni(uint8_t* dst, const uint8_t* src, uint8_t c, size_t bytes) noexcept;
void gf256_scale_store_nt_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, size_t bytes) noexcept;
void gf256_scale_xor_mem_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, size_t bytes) noexcept;
void gf256_xor_scale_inplace_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, size_t bytes) noexcept;
void gf256_gl8_load_scale_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint64_t mat, uint8_t c, size_t bytes) noexcept;
void gf256_scale_gl8_store_gfni(uint8_t* __restrict dst, const uint8_t* __restrict src, uint8_t c, uint64_t mat_inv, size_t bytes, bool nt_store) noexcept;

void raid5_xor_batch_avx2(uint8_t* __restrict dst, const uint8_t* const* srcs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept;

void bary_accum_1_gf8_gfni(uint8_t* __restrict dst0, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept;
void bary_accum_2_gf8_gfni(uint8_t* __restrict dst0, uint8_t* __restrict dst1, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept;
void bary_accum_3_gf8_gfni(uint8_t* __restrict dst0, uint8_t* __restrict dst1, uint8_t* __restrict dst2, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept;
void bary_accum_4_gf8_gfni(uint8_t* __restrict dst0, uint8_t* __restrict dst1, uint8_t* __restrict dst2, uint8_t* __restrict dst3, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept;
// Spill-free 8-output GF(2^8) streaming accumulator (8-byte coeff stride: coeffs[j * 8 + m]).
void bary_accum_8_gf8_gfni(uint8_t* const* __restrict dsts, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coeffs, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept;

void gf256_r2_fwd_gfni(uint8_t* px, uint8_t* py, uint8_t tw, size_t bytes, size_t pf_bytes, uint8_t unroll) noexcept;
void gf256_r2_fwd_oop_gfni(uint8_t* __restrict dx, uint8_t* __restrict dy, const uint8_t* __restrict px, const uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept;
void gf256_r2_inv_gfni(uint8_t* px, uint8_t* py, uint8_t tw, size_t bytes, size_t pf_bytes, uint8_t unroll) noexcept;
void gf256_r2_fwd_lo_only_gfni(uint8_t* px, const uint8_t* py, uint8_t tw, size_t bytes) noexcept;
void gf256_r2_fwd_lo_only_oop_gfni(uint8_t* __restrict dst, const uint8_t* __restrict px, const uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept;
// Requires `bytes` to be a multiple of 64 bytes (standard 64B LCH slab contract).
void gf256_r2_inv_lo_only_gfni(uint8_t* __restrict px, const uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept;
void gf256_r2_inv_zero_hi_gfni(uint8_t* __restrict px, uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept;

void gf256_r4_cantor_fwd_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, uint8_t tw02, uint8_t tw01, uint8_t tw23, size_t bytes) noexcept;
void gf256_r4_cantor_inv_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, uint8_t tw02, uint8_t tw01, uint8_t tw23, size_t bytes) noexcept;

void gf256_r4_decoupled_f4_fwd_prepared(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, const GF256DecoupledF4Prepared& prep, size_t bytes) noexcept;
void gf256_r4_decoupled_f4_inv_prepared(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, const GF256DecoupledF4Prepared& prep, size_t bytes) noexcept;

void gf256_r8_fwd_gfni(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;
void gf256_r8_inv_gfni(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;

void gf256_r2_inv_from_ptrs_gfni(uint8_t* __restrict dst_x, uint8_t* __restrict dst_y, const uint8_t* __restrict src_x, const uint8_t* __restrict src_y, size_t src_off, uint8_t tw, size_t bytes) noexcept;
void gf256_r2_inv_xor_acc_gfni(uint8_t* __restrict acc_x, uint8_t* __restrict acc_y, const uint8_t* __restrict src_x, const uint8_t* __restrict src_y, uint8_t tw, size_t bytes) noexcept;
void gf256_r2_inv_zero_hi_xor_acc_gfni(uint8_t* __restrict acc_x, uint8_t* __restrict acc_y, const uint8_t* __restrict src_x, uint8_t tw, size_t bytes) noexcept;
void gf256_r2_inv_from_ptrs_xor_acc_gfni(uint8_t* __restrict acc_x, uint8_t* __restrict acc_y, const uint8_t* __restrict src_x, const uint8_t* __restrict src_y, size_t src_off, uint8_t tw, size_t bytes) noexcept;
void gf256_r2_fwd_to_ptrs_gfni(uint8_t* __restrict dst_x, uint8_t* __restrict dst_y, size_t dst_off, const uint8_t* __restrict src_x, const uint8_t* __restrict src_y, uint8_t tw, size_t bytes, bool nt_store) noexcept;

void gf256_r4_cantor_inv_from_ptrs_gfni(uint8_t* __restrict dst_base, size_t dst_row_step, const uint8_t* const* __restrict src_ptrs, size_t src_off, uint8_t tw02, uint8_t tw01, uint8_t tw23, size_t bytes) noexcept;
void gf256_r4_cantor_inv_xor_acc_gfni(uint8_t* __restrict acc_base, const uint8_t* __restrict src_base, size_t row_step, uint8_t tw02, uint8_t tw01, uint8_t tw23, size_t bytes) noexcept;
void gf256_r4_cantor_inv_from_ptrs_xor_acc_gfni(uint8_t* __restrict acc_base, size_t acc_row_step, const uint8_t* const* __restrict src_ptrs, size_t src_off, uint8_t tw02, uint8_t tw01, uint8_t tw23, size_t bytes) noexcept;
void gf256_r4_cantor_fwd_oop_gfni(uint8_t* __restrict dst_base, const uint8_t* __restrict src_base, size_t row_step, uint8_t tw02, uint8_t tw01, uint8_t tw23, size_t bytes) noexcept;
void gf256_r4_cantor_fwd_to_ptrs_gfni(uint8_t* const* __restrict dst_ptrs, size_t dst_off, const uint8_t* __restrict src_base, size_t src_row_step, uint8_t tw02, uint8_t tw01, uint8_t tw23, size_t bytes, bool nt_store) noexcept;

void gf256_r8_inv_from_ptrs_gfni(uint8_t* __restrict dst_base, size_t dst_row_step, const uint8_t* const* __restrict src_ptrs, size_t src_off, const uint8_t* __restrict tw7, size_t bytes, bool cold_pf = false) noexcept;
void gf256_r8_inv_xor_acc_gfni(uint8_t* __restrict acc_base, const uint8_t* __restrict src_base, size_t row_step, const uint8_t* __restrict tw7, size_t bytes) noexcept;
void gf256_r8_inv_from_ptrs_xor_acc_gfni(uint8_t* __restrict acc_base, size_t acc_row_step, const uint8_t* const* __restrict src_ptrs, size_t src_off, const uint8_t* __restrict tw7, size_t bytes, bool cold_pf = false) noexcept;
void gf256_r8_inv_from_ptrs_dual_acc_gfni(uint8_t* __restrict dst_lo, uint8_t* __restrict dst_hi, size_t dst_row_step, const uint8_t* const* __restrict src_ptrs, size_t src_off, const uint8_t* __restrict tw7, uint8_t w_lo, size_t bytes, bool init_dst, bool cold_pf = false) noexcept;
void gf256_r8_fwd_oop_gfni(uint8_t* __restrict dst_base, const uint8_t* __restrict src_base, size_t row_step, const uint8_t* __restrict tw7, size_t bytes) noexcept;
void gf256_r8_fwd_to_ptrs_gfni(uint8_t* const* __restrict dst_ptrs, size_t dst_off, const uint8_t* __restrict src_base, size_t src_row_step, const uint8_t* __restrict tw7, size_t bytes, bool nt_store) noexcept;
void gf256_r8_fwd_xor_scale_inv_gfni(uint8_t* __restrict base, size_t row_step, const uint8_t* const* __restrict parity_ptrs, size_t src_off, const uint8_t* __restrict lam8, const uint8_t* __restrict tw7, size_t bytes) noexcept;
void gf256_r8_fwd_scale_to_ptrs_gfni(uint8_t* const* __restrict dst_ptrs, size_t dst_off, const uint8_t* __restrict scales, const uint8_t* __restrict src_base, size_t src_row_step, const uint8_t* __restrict tw7, size_t bytes, bool nt_store) noexcept;
void gf256_r8_fwd_scale_to_ptrs_from_t16_gfni(uint8_t* const* __restrict dst_ptrs, size_t dst_off, const uint8_t* __restrict scales, const uint8_t* __restrict src_lo, const uint8_t* __restrict src_hi, size_t src_row_step, uint8_t tw_top, const uint8_t* __restrict tw7, size_t bytes, bool nt_store, bool unmerged_t16 = false) noexcept;
void gf256_eval_locator_logs_gfni(const uint8_t* __restrict erased_parent, const uint8_t* __restrict subspace_pt, const uint8_t* __restrict log_table, uint32_t n_par, uint8_t* __restrict out_logs) noexcept;

alignas(64) inline constexpr uint8_t kR1ZeroVec128[128] = {};

struct R1SrcLane {
    const uint8_t* base;
    size_t idx_mask;
};

struct R1T16Step1Half {
    R1SrcLane lanes[8];
    uint8_t tw7[7];
    uint8_t w_lo;
};

struct R1T16Step4Half {
    uint8_t* dsts[8];
    uint8_t scales[8];
    uint8_t tw7[7];
    uint8_t tw_top;
    uint8_t dst_mask;
};

struct R1T16Alg5Plan {
    R1T16Step1Half s1[30];
    uint32_t num_s1;
    R1SrcLane par_lanes[16];
    uint8_t blk0_lam[16];
    uint8_t b0_tw7[2][7];
    R1T16Step4Half s4[30];
    uint32_t num_s4;
};

void gf256_t16_alg5_decode_gfni(const R1T16Alg5Plan* __restrict plan,
                                size_t off,
                                size_t bytes,
                                bool nt_store) noexcept;

struct R1T64Step1Blk {
    R1SrcLane lanes[64];
    uint8_t leaf_tw7[8u * 7u];
    uint8_t top_tw7[7];
    uint8_t g_any_mask;
};

struct R1T64Step4Blk {
    uint8_t* dsts[64];
    uint8_t scales[64];
    uint8_t leaf_tw7[8u * 7u];
    uint8_t top_tw7[7];
    uint8_t leaf_active_mask;
    uint8_t gmask[8];
};

struct R1T64Alg5Plan {
    R1T64Step1Blk s1[3];
    uint32_t num_s1;
    R1SrcLane par_lanes[64];
    uint8_t blk0_lam[64];
    uint8_t b0_top_tw7[7];
    uint8_t b0_leaf_tw7[8u * 7u];
    R1T64Step4Blk s4[3];
    uint32_t num_s4;
};

void gf256_t64_alg5_decode_gfni(const R1T64Alg5Plan* __restrict plan,
                                uint8_t* __restrict ws_buf,
                                size_t tile_bytes,
                                size_t off,
                                size_t bytes) noexcept;

void gf256_t64_scaled_inv_gfni(uint8_t* __restrict dst_slab,
                               const uint8_t* __restrict syn_buf,
                               size_t syn_stride,
                               uint32_t R,
                               const uint8_t* __restrict lam_par,
                               const uint8_t* __restrict leaf_tw7,
                               const uint8_t* __restrict top_tw7,
                               size_t dst_stride,
                               size_t bytes) noexcept;

void gf256_t64_fwd_emit_gfni(const uint8_t* __restrict src_slab,
                             uint32_t src_rows,
                             const uint8_t* __restrict top_tw7,
                             const uint8_t* __restrict leaf_tw7,
                             size_t stride,
                             size_t bytes,
                             uint8_t* const* __restrict dst_ptrs,
                             const uint8_t* __restrict dst_scales,
                             uint64_t xor_mask) noexcept;

void formal_deriv_cantor_range_avx2(uint8_t* slab, uint32_t n, size_t stride, size_t col_begin, size_t col_end) noexcept;
void formal_deriv_cantor_row_avx2(uint8_t* slab, uint32_t r, uint32_t n, size_t stride) noexcept;
void formal_deriv_general_row_gfni(uint8_t* slab, uint32_t r, uint32_t n, size_t stride, size_t col_begin, size_t col_end, const uint8_t* deriv_scale) noexcept;


void quotient_strip_gf8_gfni(uint8_t* const dsts[4],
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
                             size_t off,
                             size_t slen) noexcept;

}  // namespace r1_avx512_gfni
#endif

}  // namespace cheetah_core
