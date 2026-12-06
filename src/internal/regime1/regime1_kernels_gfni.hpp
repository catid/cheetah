#pragma once

#include <cstddef>
#include <cstdint>

namespace fafft::r1_gfni {

struct GF256DecoupledF4Prepared {
    uint8_t mu0 = 0;
    uint8_t k2 = 0;
    uint8_t k3 = 0;
    uint8_t omega = 0;
};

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

void gf256_r2_fwd_gfni(uint8_t* px, uint8_t* py, uint8_t tw, size_t bytes, size_t pf_bytes, uint8_t unroll) noexcept;
void gf256_r2_fwd_oop_gfni(uint8_t* __restrict dx, uint8_t* __restrict dy, const uint8_t* __restrict px, const uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept;
void gf256_r2_inv_gfni(uint8_t* px, uint8_t* py, uint8_t tw, size_t bytes, size_t pf_bytes, uint8_t unroll) noexcept;
void gf256_r2_fwd_lo_only_gfni(uint8_t* px, const uint8_t* py, uint8_t tw, size_t bytes) noexcept;
void gf256_r2_fwd_lo_only_oop_gfni(uint8_t* __restrict dst, const uint8_t* __restrict px, const uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept;
void gf256_r2_inv_zero_hi_gfni(uint8_t* __restrict px, uint8_t* __restrict py, uint8_t tw, size_t bytes) noexcept;

void gf256_r4_cantor_fwd_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, uint8_t tw02, uint8_t tw01, uint8_t tw23, size_t bytes) noexcept;
void gf256_r4_cantor_inv_gfni(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, uint8_t tw02, uint8_t tw01, uint8_t tw23, size_t bytes) noexcept;

void gf256_r4_decoupled_f4_fwd_prepared(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, const GF256DecoupledF4Prepared& prep, size_t bytes) noexcept;
void gf256_r4_decoupled_f4_inv_prepared(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, const GF256DecoupledF4Prepared& prep, size_t bytes) noexcept;

void gf256_r8_fwd_gfni(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;
void gf256_r8_inv_gfni(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;

void formal_deriv_cantor_range_avx2(uint8_t* slab, uint32_t n, size_t stride, size_t col_begin, size_t col_end) noexcept;
void formal_deriv_cantor_row_avx2(uint8_t* slab, uint32_t r, uint32_t n, size_t stride) noexcept;
void formal_deriv_general_row_gfni(uint8_t* slab, uint32_t r, uint32_t n, size_t stride, size_t col_begin, size_t col_end, const uint8_t* deriv_scale) noexcept;

}  // namespace fafft::r1_gfni
