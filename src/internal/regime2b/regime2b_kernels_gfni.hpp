#pragma once

// Strictly pure-POD AVX2 + VEX GFNI leaf kernel declarations for Regime 2B
// (Subfield-Collapsed Quadratic Tower LCH-AFFT over GF(2^16)).
// Compiled with per-file -mavx2 -mgfni -mbmi -mbmi2 -mpopcnt -mno-avx512* in
// regime2b_kernels_gfni.cpp; caller regime2b_tower_lch.cpp compiles with ZERO
// non-baseline SIMD flags (zero COMDAT poisoning across baseline TUs).

#include <cstddef>
#include <cstdint>

#include "core/gf65536_tower.hpp"

namespace cheetah_core {

// Pre-folded Stage-Decoupled F_4 twiddle bundle hoisted outside butterfly loops.
struct DecoupledF4Prepared {
    uint16_t mu0 = 0;
    uint8_t omega = 0;
    uint8_t is_zero = 0;
    uint8_t is_subfield = 0;
    TowerTwiddle tw3[3]{};
};

inline DecoupledF4Prepared prepare_decoupled_f4(uint16_t mu0,
                                                uint8_t omega,
                                                uint8_t alpha) noexcept {
    DecoupledF4Prepared p{};
    p.mu0 = mu0;
    p.omega = omega;
    if (mu0 == 0) {
        p.is_zero = 1;
        return p;
    }
    if (tower_hi(mu0) == 0) {
        p.is_subfield = 1;
        return p;
    }
    const uint16_t k2 = static_cast<uint16_t>(tower_square(mu0, alpha) ^ mu0);
    const uint16_t k3 = tower_mul(mu0, k2, alpha);
    p.tw3[0] = make_tower_twiddle(mu0, alpha);
    p.tw3[1] = make_tower_twiddle(k2, alpha);
    p.tw3[2] = make_tower_twiddle(k3, alpha);
    return p;
}

namespace r2b_gfni {

using cheetah_core::DecoupledF4Prepared;
using cheetah_core::prepare_decoupled_f4;

// Power-of-two n (or 0 no-op); outputs strictly canonical in [0, 65534].
void fwht_mod_65535_avx2(uint16_t* data, uint32_t n) noexcept;
// Power-of-two n (or 0 no-op); normalizes arbitrary nonzero u8 mask bytes to 1.
void fwht_mod_65535_from_u8_avx2(const uint8_t* __restrict erased,
                                 uint16_t* __restrict dst,
                                 uint32_t n) noexcept;
// Arbitrary n; exact pointwise product mod 65535, outputs canonical in [0, 65534].
void mul_mod_65535_array_avx2(uint16_t* __restrict dst,
                              const uint16_t* __restrict rhs,
                              uint32_t n) noexcept;
// Arbitrary out_len; subspace_log must cover XOR domain of [0..out_len-1] with erasures.
void add_subspace_log_xor_avx2(uint16_t* __restrict dst,
                               const uint16_t* __restrict subspace_log,
                               uint32_t out_len,
                               const uint32_t* __restrict erasures,
                               uint32_t num_e,
                               bool init_zero) noexcept;
// Arbitrary base_offset and out_len; subspace_log must cover XOR domain with pos_e/neg_e.
void add_subspace_log_signed_xor_avx2(uint16_t* __restrict dst,
                                      const uint16_t* __restrict subspace_log,
                                      uint32_t base_offset,
                                      uint32_t out_len,
                                      const uint32_t* __restrict pos_e,
                                      uint32_t num_pos,
                                      const uint32_t* __restrict neg_e,
                                      uint32_t num_neg,
                                      bool init_zero) noexcept;
// Arbitrary coset_size; outputs strictly canonical in [0, 65534].
void splat_coset_consts_avx2(uint16_t* __restrict dst,
                             const uint16_t* __restrict coset_const,
                             uint32_t num_cosets,
                             uint32_t coset_size,
                             bool add_to_dst) noexcept;
// n_par must be a multiple of 32 (>= 32); coset_counts has length n_par / 32.
uint32_t scan_erased_cosets32_avx2(const uint8_t* __restrict erased,
                                   uint32_t n_par,
                                   uint8_t* __restrict coset_counts) noexcept;
uint32_t count_nonzero_u8_avx2(const uint8_t* __restrict mask,
                               uint32_t len,
                               uint32_t* __restrict out_last_idx) noexcept;
uint32_t extract_erased_u32_avx2(const uint8_t* __restrict mask,
                                 uint32_t len,
                                 uint32_t* __restrict out_idx) noexcept;
void lch_eval_cosets32_gfni(const uint16_t* __restrict poly,
                            uint32_t tau,
                            const uint32_t* __restrict coset_ids,
                            uint32_t num_cosets,
                            const uint16_t* const* __restrict stage_tw_raw,
                            const uint16_t* __restrict sbar_gamma,
                            const uint16_t* __restrict lead_s_vals,
                            uint16_t subfield_stage_mask,
                            uint8_t alpha,
                            uint8_t* __restrict wc_buf64,
                            uint8_t* __restrict out_lo,
                            uint8_t* __restrict out_hi) noexcept;
// coset_size must be a multiple of 8; num_cosets <= 32.
void transpose_cosets32_to_u16_avx2(const uint8_t* __restrict in_lo,
                                    const uint8_t* __restrict in_hi,
                                    uint32_t coset_size,
                                    uint32_t num_cosets,
                                    const uint32_t* __restrict coset_ids,
                                    uint16_t* __restrict dst_vals) noexcept;

void copy_mem_avx2(uint8_t* __restrict dst,
                   const uint8_t* __restrict src,
                   size_t bytes) noexcept;
void store_mem_nt_avx2(uint8_t* __restrict dst,
                       const uint8_t* __restrict src,
                       size_t bytes) noexcept;
void gather_strided_avx2(uint8_t* __restrict dst,
                         const uint8_t* __restrict src,
                         uint32_t num_runs,
                         size_t run_bytes,
                         size_t run_stride) noexcept;
void scatter_strided_avx2(uint8_t* __restrict dst,
                          const uint8_t* __restrict src,
                          uint32_t num_runs,
                          size_t run_bytes,
                          size_t run_stride,
                          bool nt_store) noexcept;
void scatter_xor_strided_avx2(uint8_t* __restrict acc,
                              const uint8_t* __restrict src,
                              uint32_t num_runs,
                              size_t run_bytes,
                              size_t run_stride) noexcept;
void copy_deinterleave_64B(uint8_t* __restrict dst_planar,
                           const uint8_t* __restrict src_interleaved,
                           size_t bytes) noexcept;
void copy_interleave_64B(uint8_t* __restrict dst_interleaved,
                         const uint8_t* __restrict src_planar,
                         size_t bytes,
                         bool nt_store) noexcept;
void apply_gl8_affine_inplace(uint8_t* __restrict buf,
                              uint64_t mat,
                              size_t bytes) noexcept;
void xor_mem_avx2(uint8_t* __restrict dst,
                  const uint8_t* __restrict src,
                  size_t bytes) noexcept;
void raid5_xor_batch_avx2(uint8_t* __restrict dst,
                          const uint8_t* const* __restrict srcs,
                          uint32_t num_src,
                          size_t offset,
                          size_t len,
                          bool first_batch,
                          bool nt_store) noexcept;

void sub_r4_cantor_fwd_gfni(uint8_t* p0,
                            uint8_t* p1,
                            uint8_t* p2,
                            uint8_t* p3,
                            uint8_t m02,
                            uint8_t m01,
                            uint8_t m23,
                            size_t bytes) noexcept;
void sub_r4_cantor_inv_gfni(uint8_t* p0,
                            uint8_t* p1,
                            uint8_t* p2,
                            uint8_t* p3,
                            uint8_t m02,
                            uint8_t m01,
                            uint8_t m23,
                            size_t bytes) noexcept;
void sub_r4_cantor_fwd_to_ptrs_gfni(const uint8_t* src_base,
                                    size_t src_stride,
                                    uint8_t* const* dst4,
                                    uint8_t write_mask,
                                    uint8_t m02,
                                    uint8_t m01,
                                    uint8_t m23,
                                    size_t bytes,
                                    bool nt_store) noexcept;
void sub_r4_cantor_inv_from_ptrs_gfni(uint8_t* __restrict dst_base,
                                      size_t dst_stride,
                                      const uint8_t* const* __restrict src4,
                                      uint8_t present_mask,
                                      uint8_t m02,
                                      uint8_t m01,
                                      uint8_t m23,
                                      size_t bytes) noexcept;
void sub_r4_cantor_inv_xor_acc_gfni(uint8_t* __restrict acc_base,
                                    const uint8_t* __restrict tmp_base,
                                    size_t row_step,
                                    uint8_t m02,
                                    uint8_t m01,
                                    uint8_t m23,
                                    size_t bytes) noexcept;

void sub_r8_fwd_gfni(uint8_t* base,
                     size_t row_step,
                     const uint8_t* tw7,
                     size_t bytes) noexcept;
void sub_r8_inv_gfni(uint8_t* base,
                     size_t row_step,
                     const uint8_t* tw7,
                     size_t bytes) noexcept;
void sub_r8_fwd_oop_gfni(uint8_t* dst_base,
                         const uint8_t* src_base,
                         size_t row_step,
                         const uint8_t* tw7,
                         size_t bytes) noexcept;
void sub_r8_fwd_to_ptrs_gfni(const uint8_t* src_base,
                             size_t src_stride,
                             uint8_t* const* dst8,
                             uint8_t write_mask,
                             const uint8_t* tw7,
                             size_t bytes,
                             bool nt_store) noexcept;
void sub_r8_inv_from_ptrs_gfni(uint8_t* dst_base,
                               size_t dst_stride,
                               const uint8_t* const* src8,
                               uint8_t present_mask,
                               const uint8_t* tw7,
                               size_t bytes) noexcept;
void sub_r8_inv_xor_acc_gfni(uint8_t* acc_base,
                             const uint8_t* tmp_base,
                             size_t row_step,
                             const uint8_t* tw7,
                             size_t bytes) noexcept;

void tower_scale_mem_gfni(uint8_t* dst,
                          const uint8_t* src,
                          const TowerTwiddle& tw,
                          size_t bytes) noexcept;
void tower_scale_store_gfni(uint8_t* dst,
                            const uint8_t* src,
                            const TowerTwiddle& tw,
                            size_t bytes,
                            bool nt_store) noexcept;
void tower_scale_xor_mem_gfni(uint8_t* dst,
                              const uint8_t* src,
                              const TowerTwiddle& tw,
                              size_t bytes) noexcept;
void tower_xor_scale_inplace_gfni(uint8_t* dst,
                                  const uint8_t* xor_src,
                                  const TowerTwiddle& tw,
                                  size_t bytes) noexcept;

void tower_r2_fwd_gfni(uint8_t* x,
                       uint8_t* y,
                       const TowerTwiddle& tw,
                       size_t bytes,
                       size_t pf_bytes,
                       uint8_t unroll) noexcept;
void tower_r2_inv_gfni(uint8_t* x,
                       uint8_t* y,
                       const TowerTwiddle& tw,
                       size_t bytes,
                       size_t pf_bytes,
                       uint8_t unroll) noexcept;
void tower_r2_fwd_lo_only_gfni(uint8_t* x,
                               const uint8_t* y,
                               const TowerTwiddle& tw,
                               size_t bytes) noexcept;
void tower_r2_inv_lo_only_gfni(uint8_t* __restrict x,
                               const uint8_t* __restrict y,
                               const TowerTwiddle& tw,
                               size_t bytes) noexcept;
void tower_r2_inv_zero_hi_gfni(uint8_t* x,
                               uint8_t* y,
                               const TowerTwiddle& tw,
                               uint8_t alpha,
                               size_t bytes) noexcept;
void tower_r2_fwd_oop_gfni(uint8_t* dx,
                           uint8_t* dy,
                           const uint8_t* sx,
                           const uint8_t* sy,
                           const TowerTwiddle& tw,
                           size_t bytes) noexcept;
void tower_r2_fwd_lo_only_oop_gfni(uint8_t* dx,
                                   const uint8_t* sx,
                                   const uint8_t* sy,
                                   const TowerTwiddle& tw,
                                   size_t bytes) noexcept;
void tower_r2_inv_xor_acc_gfni(uint8_t* ax,
                               uint8_t* ay,
                               const uint8_t* tx,
                               const uint8_t* ty,
                               const TowerTwiddle& tw,
                               size_t bytes) noexcept;
void tower_r2_inv_zero_hi_xor_acc_gfni(uint8_t* ax,
                                       uint8_t* ay,
                                       const uint8_t* tx,
                                       const TowerTwiddle& tw,
                                       uint8_t alpha,
                                       size_t bytes) noexcept;

void tower_r4_cantor_fwd_gfni(uint8_t* p0,
                              uint8_t* p1,
                              uint8_t* p2,
                              uint8_t* p3,
                              const TowerTwiddle& tw02,
                              const TowerTwiddle& tw01,
                              const TowerTwiddle& tw23,
                              size_t bytes) noexcept;
void tower_r4_cantor_inv_gfni(uint8_t* p0,
                              uint8_t* p1,
                              uint8_t* p2,
                              uint8_t* p3,
                              const TowerTwiddle& tw02,
                              const TowerTwiddle& tw01,
                              const TowerTwiddle& tw23,
                              size_t bytes) noexcept;
void tower_r4_cantor_inv_xor_acc_gfni(uint8_t* acc_base,
                                      const uint8_t* tmp_base,
                                      size_t row_step,
                                      const TowerTwiddle& tw02,
                                      const TowerTwiddle& tw01,
                                      const TowerTwiddle& tw23,
                                      size_t bytes) noexcept;
void tower_r4_decoupled_f4_fwd_prepared(uint8_t* p0,
                                        uint8_t* p1,
                                        uint8_t* p2,
                                        uint8_t* p3,
                                        const DecoupledF4Prepared& prep,
                                        size_t bytes) noexcept;
void tower_r4_decoupled_f4_inv_prepared(uint8_t* p0,
                                        uint8_t* p1,
                                        uint8_t* p2,
                                        uint8_t* p3,
                                        const DecoupledF4Prepared& prep,
                                        size_t bytes) noexcept;

void bary_accum_1_gfni(uint8_t* __restrict dst0,
                       const uint8_t* const* __restrict srcs,
                       const TowerTwiddle* __restrict tw0,
                       uint32_t count,
                       size_t off,
                       size_t len,
                       bool first_batch,
                       bool nt_store) noexcept;
void bary_accum_2_gfni(uint8_t* __restrict dst0,
                       uint8_t* __restrict dst1,
                       const uint8_t* const* __restrict srcs,
                       const TowerTwiddle* __restrict tw0,
                       const TowerTwiddle* __restrict tw1,
                       uint32_t count,
                       size_t off,
                       size_t len,
                       bool first_batch,
                       bool nt_store) noexcept;
void bary_accum_3_gfni(uint8_t* const* __restrict dsts,
                       const uint8_t* const* __restrict srcs,
                       const TowerTwiddle* __restrict tw0,
                       const TowerTwiddle* __restrict tw1,
                       const TowerTwiddle* __restrict tw2,
                       uint32_t count,
                       size_t off,
                       size_t len,
                       bool first_batch,
                       bool nt_store) noexcept;
void bary_accum_4_gfni(uint8_t* const* __restrict dsts,
                       const uint8_t* const* __restrict srcs,
                       const TowerTwiddle* __restrict tw0,
                       const TowerTwiddle* __restrict tw1,
                       const TowerTwiddle* __restrict tw2,
                       const TowerTwiddle* __restrict tw3,
                       uint32_t count,
                       size_t off,
                       size_t len,
                       bool first_batch,
                       bool nt_store) noexcept;

void formal_deriv_cantor_range_avx2(uint8_t* slab,
                                    uint32_t n,
                                    size_t stride,
                                    size_t col_begin,
                                    size_t col_end) noexcept;
void formal_deriv_cantor_row_avx2(uint8_t* slab,
                                  uint32_t r,
                                  uint32_t n,
                                  size_t stride) noexcept;
void formal_deriv_general_row_gfni(uint8_t* slab,
                                   uint32_t r,
                                   uint32_t n,
                                   size_t stride,
                                   size_t col_begin,
                                   size_t col_end,
                                   const TowerTwiddle* deriv_tw) noexcept;

void sfence_x86() noexcept;

void quotient_strip_byte_gfni(uint8_t* const dsts[4],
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

void quotient_strip_tower_gfni(uint8_t* const dsts[4],
                               uint32_t num_dst,
                               const uint8_t* const* shards,
                               const uint32_t* dirty_slots,
                               const uint16_t dirty_off[4],
                               const uint16_t dirty_cnt[4],
                               const uint32_t* clean_slots,
                               const uint32_t* batch_off,
                               const uint8_t* batch_cnt,
                               const TowerTwiddle* q_tw_col4,
                               uint32_t num_batches,
                               size_t off,
                               size_t slen) noexcept;

}  // namespace r2b_gfni

#if defined(CHEETAH_HAS_AVX512_GFNI)
namespace r2b_avx512_gfni {

using cheetah_core::DecoupledF4Prepared;
using cheetah_core::prepare_decoupled_f4;

void fwht_mod_65535_avx2(uint16_t* data, uint32_t n) noexcept;
void fwht_mod_65535_from_u8_avx2(const uint8_t* __restrict erased, uint16_t* __restrict dst, uint32_t n) noexcept;
void mul_mod_65535_array_avx2(uint16_t* __restrict dst, const uint16_t* __restrict rhs, uint32_t n) noexcept;
void add_subspace_log_xor_avx2(uint16_t* __restrict dst, const uint16_t* __restrict subspace_log, uint32_t out_len, const uint32_t* __restrict erasures, uint32_t num_e, bool init_zero) noexcept;
void add_subspace_log_signed_xor_avx2(uint16_t* __restrict dst, const uint16_t* __restrict subspace_log, uint32_t base_offset, uint32_t out_len, const uint32_t* __restrict pos_e, uint32_t num_pos, const uint32_t* __restrict neg_e, uint32_t num_neg, bool init_zero) noexcept;
void splat_coset_consts_avx2(uint16_t* __restrict dst, const uint16_t* __restrict coset_const, uint32_t num_cosets, uint32_t coset_size, bool add_to_dst) noexcept;
uint32_t scan_erased_cosets32_avx2(const uint8_t* __restrict erased, uint32_t n_par, uint8_t* __restrict coset_counts) noexcept;
uint32_t count_nonzero_u8_avx2(const uint8_t* __restrict mask, uint32_t len, uint32_t* __restrict out_last_idx) noexcept;
uint32_t extract_erased_u32_avx2(const uint8_t* __restrict mask, uint32_t len, uint32_t* __restrict out_idx) noexcept;
void lch_eval_cosets32_gfni(const uint16_t* __restrict poly, uint32_t tau, const uint32_t* __restrict coset_ids, uint32_t num_cosets, const uint16_t* const* __restrict stage_tw_raw, const uint16_t* __restrict sbar_gamma, const uint16_t* __restrict lead_s_vals, uint16_t subfield_stage_mask, uint8_t alpha, uint8_t* __restrict wc_buf64, uint8_t* __restrict out_lo, uint8_t* __restrict out_hi) noexcept;
void transpose_cosets32_to_u16_avx2(const uint8_t* __restrict in_lo, const uint8_t* __restrict in_hi, uint32_t coset_size, uint32_t num_cosets, const uint32_t* __restrict coset_ids, uint16_t* __restrict dst_vals) noexcept;

void copy_mem_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept;
void store_mem_nt_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept;
void gather_strided_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, uint32_t num_runs, size_t run_bytes, size_t run_stride) noexcept;
void scatter_strided_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, uint32_t num_runs, size_t run_bytes, size_t run_stride, bool nt_store) noexcept;
void scatter_xor_strided_avx2(uint8_t* __restrict acc, const uint8_t* __restrict src, uint32_t num_runs, size_t run_bytes, size_t run_stride) noexcept;
void copy_deinterleave_64B(uint8_t* __restrict dst_planar, const uint8_t* __restrict src_interleaved, size_t bytes) noexcept;
void copy_interleave_64B(uint8_t* __restrict dst_interleaved, const uint8_t* __restrict src_planar, size_t bytes, bool nt_store) noexcept;
void apply_gl8_affine_inplace(uint8_t* __restrict buf, uint64_t mat, size_t bytes) noexcept;
void xor_mem_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept;
void raid5_xor_batch_avx2(uint8_t* __restrict dst, const uint8_t* const* __restrict srcs, uint32_t num_src, size_t offset, size_t len, bool first_batch, bool nt_store) noexcept;

void sub_r4_cantor_fwd_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, uint8_t m02, uint8_t m01, uint8_t m23, size_t bytes) noexcept;
void sub_r4_cantor_inv_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, uint8_t m02, uint8_t m01, uint8_t m23, size_t bytes) noexcept;
void sub_r4_cantor_fwd_to_ptrs_gfni(const uint8_t* src_base, size_t src_stride, uint8_t* const* dst4, uint8_t write_mask, uint8_t m02, uint8_t m01, uint8_t m23, size_t bytes, bool nt_store) noexcept;
void sub_r4_cantor_inv_from_ptrs_gfni(uint8_t* __restrict dst_base, size_t dst_stride, const uint8_t* const* __restrict src4, uint8_t present_mask, uint8_t m02, uint8_t m01, uint8_t m23, size_t bytes) noexcept;
void sub_r4_cantor_inv_xor_acc_gfni(uint8_t* __restrict acc_base, const uint8_t* __restrict tmp_base, size_t row_step, uint8_t m02, uint8_t m01, uint8_t m23, size_t bytes) noexcept;

void sub_r8_fwd_gfni(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;
void sub_r8_inv_gfni(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;
void sub_r8_fwd_oop_gfni(uint8_t* dst_base, const uint8_t* src_base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;
void sub_r8_fwd_to_ptrs_gfni(const uint8_t* src_base, size_t src_stride, uint8_t* const* dst8, uint8_t write_mask, const uint8_t* tw7, size_t bytes, bool nt_store) noexcept;
void sub_r8_inv_from_ptrs_gfni(uint8_t* dst_base, size_t dst_stride, const uint8_t* const* src8, uint8_t present_mask, const uint8_t* tw7, size_t bytes) noexcept;
void sub_r8_inv_xor_acc_gfni(uint8_t* acc_base, const uint8_t* tmp_base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;

void tower_scale_mem_gfni(uint8_t* dst, const uint8_t* src, const TowerTwiddle& tw, size_t bytes) noexcept;
void tower_scale_store_gfni(uint8_t* dst, const uint8_t* src, const TowerTwiddle& tw, size_t bytes, bool nt_store) noexcept;
void tower_scale_xor_mem_gfni(uint8_t* dst, const uint8_t* src, const TowerTwiddle& tw, size_t bytes) noexcept;
void tower_xor_scale_inplace_gfni(uint8_t* dst, const uint8_t* xor_src, const TowerTwiddle& tw, size_t bytes) noexcept;

void tower_r2_fwd_gfni(uint8_t* x, uint8_t* y, const TowerTwiddle& tw, size_t bytes, size_t pf_bytes, uint8_t unroll) noexcept;
void tower_r2_inv_gfni(uint8_t* x, uint8_t* y, const TowerTwiddle& tw, size_t bytes, size_t pf_bytes, uint8_t unroll) noexcept;
void tower_r2_fwd_lo_only_gfni(uint8_t* x, const uint8_t* y, const TowerTwiddle& tw, size_t bytes) noexcept;
void tower_r2_inv_lo_only_gfni(uint8_t* __restrict x, const uint8_t* __restrict y, const TowerTwiddle& tw, size_t bytes) noexcept;
void tower_r2_inv_zero_hi_gfni(uint8_t* x, uint8_t* y, const TowerTwiddle& tw, uint8_t alpha, size_t bytes) noexcept;
void tower_r2_fwd_oop_gfni(uint8_t* dx, uint8_t* dy, const uint8_t* sx, const uint8_t* sy, const TowerTwiddle& tw, size_t bytes) noexcept;
void tower_r2_fwd_lo_only_oop_gfni(uint8_t* dx, const uint8_t* sx, const uint8_t* sy, const TowerTwiddle& tw, size_t bytes) noexcept;
void tower_r2_inv_xor_acc_gfni(uint8_t* ax, uint8_t* ay, const uint8_t* tx, const uint8_t* ty, const TowerTwiddle& tw, size_t bytes) noexcept;
void tower_r2_inv_zero_hi_xor_acc_gfni(uint8_t* ax, uint8_t* ay, const uint8_t* tx, const TowerTwiddle& tw, uint8_t alpha, size_t bytes) noexcept;

void tower_r4_cantor_fwd_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, const TowerTwiddle& tw02, const TowerTwiddle& tw01, const TowerTwiddle& tw23, size_t bytes) noexcept;
void tower_r4_cantor_inv_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, const TowerTwiddle& tw02, const TowerTwiddle& tw01, const TowerTwiddle& tw23, size_t bytes) noexcept;
void tower_r4_cantor_inv_xor_acc_gfni(uint8_t* acc_base, const uint8_t* tmp_base, size_t row_step, const TowerTwiddle& tw02, const TowerTwiddle& tw01, const TowerTwiddle& tw23, size_t bytes) noexcept;
void tower_r4_decoupled_f4_fwd_prepared(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, const DecoupledF4Prepared& prep, size_t bytes) noexcept;
void tower_r4_decoupled_f4_inv_prepared(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, const DecoupledF4Prepared& prep, size_t bytes) noexcept;

// Fused 3-stage GF(2^16) Tower Radix-8 butterflies (C-3d W1; 64B-planar ALTMAP, bytes % 64 == 0).
// Preconditions: row_step / stride >= bytes; out-of-place / pointer-fused outputs disjoint from inputs
// and mutually disjoint; tw7[0..6] = {st2, st1_lo, st1_hi, st0_0, st0_1, st0_2, st0_3};
// `present_mask` bit i == 0 treats src8[i] as zero (never dereferenced); `write_mask` bit i == 0 skips dst8[i].
void tower_r8_fwd_gfni(uint8_t* base, size_t row_step, const TowerTwiddle* tw7, size_t bytes) noexcept;
void tower_r8_inv_gfni(uint8_t* base, size_t row_step, const TowerTwiddle* tw7, size_t bytes) noexcept;
void tower_r8_fwd_oop_gfni(uint8_t* dst_base, const uint8_t* src_base, size_t row_step, const TowerTwiddle* tw7, size_t bytes) noexcept;
void tower_r8_fwd_to_ptrs_gfni(const uint8_t* src_base, size_t src_stride, uint8_t* const* dst8, uint8_t write_mask, const TowerTwiddle* tw7, size_t bytes, bool nt_store) noexcept;
void tower_r8_inv_from_ptrs_gfni(uint8_t* dst_base, size_t dst_stride, const uint8_t* const* src8, uint8_t present_mask, const TowerTwiddle* tw7, size_t bytes) noexcept;
void tower_r8_inv_xor_acc_gfni(uint8_t* acc_base, const uint8_t* tmp_base, size_t row_step, const TowerTwiddle* tw7, size_t bytes) noexcept;

void bary_accum_1_gfni(uint8_t* __restrict dst0, const uint8_t* const* __restrict srcs, const TowerTwiddle* __restrict tw0, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept;
void bary_accum_2_gfni(uint8_t* __restrict dst0, uint8_t* __restrict dst1, const uint8_t* const* __restrict srcs, const TowerTwiddle* __restrict tw0, const TowerTwiddle* __restrict tw1, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept;
void bary_accum_3_gfni(uint8_t* const* __restrict dsts, const uint8_t* const* __restrict srcs, const TowerTwiddle* __restrict tw0, const TowerTwiddle* __restrict tw1, const TowerTwiddle* __restrict tw2, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept;
void bary_accum_4_gfni(uint8_t* const* __restrict dsts, const uint8_t* const* __restrict srcs, const TowerTwiddle* __restrict tw0, const TowerTwiddle* __restrict tw1, const TowerTwiddle* __restrict tw2, const TowerTwiddle* __restrict tw3, uint32_t count, size_t off, size_t len, bool first_batch, bool nt_store) noexcept;
void bary_accum_8_gfni(uint8_t* const* __restrict dsts, const uint8_t* const* __restrict srcs, const TowerTwiddle* const* __restrict tw8, uint32_t count, size_t off, size_t len, bool first_batch) noexcept;

void formal_deriv_cantor_range_avx2(uint8_t* slab, uint32_t n, size_t stride, size_t col_begin, size_t col_end) noexcept;
void formal_deriv_cantor_row_avx2(uint8_t* slab, uint32_t r, uint32_t n, size_t stride) noexcept;
void formal_deriv_general_row_gfni(uint8_t* slab, uint32_t r, uint32_t n, size_t stride, size_t col_begin, size_t col_end, const TowerTwiddle* deriv_tw) noexcept;

void sfence_x86() noexcept;

void quotient_strip_byte_gfni(uint8_t* const dsts[4],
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

void quotient_strip_tower_gfni(uint8_t* const dsts[4],
                               uint32_t num_dst,
                               const uint8_t* const* shards,
                               const uint32_t* dirty_slots,
                               const uint16_t dirty_off[4],
                               const uint16_t dirty_cnt[4],
                               const uint32_t* clean_slots,
                               const uint32_t* batch_off,
                               const uint8_t* batch_cnt,
                               const TowerTwiddle* q_tw_col4,
                               uint32_t num_batches,
                               size_t off,
                               size_t slen) noexcept;

}  // namespace r2b_avx512_gfni
#endif

}  // namespace cheetah_core
