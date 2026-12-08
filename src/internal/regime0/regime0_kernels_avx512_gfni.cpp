#if defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))
#include "regime0_kernels_gfni.hpp"

namespace cheetah_core::r0_avx512_gfni {

void copy_shard_avx2(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    r0_gfni::copy_shard_avx2(dst, src, bytes);
}
void raid5_xor_stripe(uint8_t* __restrict dst, const uint8_t* const* __restrict srcs, uint32_t num_src, size_t offset, size_t len, bool first_batch) noexcept {
    r0_gfni::raid5_xor_stripe(dst, srcs, num_src, offset, len, first_batch);
}
void raid6_pq_stripe(uint8_t* __restrict dst_p, uint8_t* __restrict dst_q, const uint8_t* const* __restrict srcs, const uint8_t* __restrict coefs_q, uint32_t num_src, size_t offset, size_t len, bool first_batch) noexcept {
    r0_gfni::raid6_pq_stripe(dst_p, dst_q, srcs, coefs_q, num_src, offset, len, first_batch);
}
void raid6_solve_two_data_inplace_gfni(uint8_t* __restrict buf_a, uint8_t* __restrict buf_b, uint8_t coef_a_sp, uint8_t coef_inv_diff, size_t offset, size_t len) noexcept {
    r0_gfni::raid6_solve_two_data_inplace_gfni(buf_a, buf_b, coef_a_sp, coef_inv_diff, offset, len);
}
void gf256_matmul_dispatch_range(uint8_t* const* dsts, uint32_t num_dst, const uint8_t* const* srcs, uint32_t num_src, const uint8_t* row_major_mat, size_t offset, size_t len, size_t chunk_bytes, bool row0_is_ones, bool col0_is_ones) noexcept {
    r0_gfni::gf256_matmul_dispatch_range(dsts, num_dst, srcs, num_src, row_major_mat, offset, len, chunk_bytes, row0_is_ones, col0_is_ones);
}
void gf65536_matmul_dispatch_range(uint8_t* const* dsts, uint32_t num_dst, const uint8_t* const* srcs, uint32_t num_src, const uint16_t* row_major_mat, uint8_t alpha, size_t offset, size_t len, bool planar_altmap, size_t chunk_bytes, bool row0_is_ones, bool col0_is_ones) noexcept {
    r0_gfni::gf65536_matmul_dispatch_range(dsts, num_dst, srcs, num_src, row_major_mat, alpha, offset, len, planar_altmap, chunk_bytes, row0_is_ones, col0_is_ones);
}

}  // namespace cheetah_core::r0_avx512_gfni
#endif
