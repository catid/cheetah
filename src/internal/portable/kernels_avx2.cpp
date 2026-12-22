// Pure x86 AVX2 (WITHOUT GFNI!) leaf kernels:
//   -mavx2 -mno-gfni -mno-avx512* -mno-bmi -mno-bmi2 -mno-popcnt
// Targets Haswell, Broadwell, Skylake, Coffee Lake, AMD Zen 1/2/3.
// ZERO STL headers -> ZERO COMDAT symbol poisoning!

#if defined(__x86_64__) || defined(_M_X64)

#define CHEETAH_PK_IMPL_AVX2 1
#include "vec_ops_avx2.hpp"
#include "portable_kernels_template.hpp"

namespace cheetah_core::portable {

const PortableKernelTable& get_portable_kernels_avx2() noexcept {
    return PortableKernelImpl<Avx2LutOps>::portable_table();
}

void gf8_mac_rmw_4out_avx2(uint8_t* const dsts[4], uint32_t num_dst,
                                  const uint8_t* const* srcs, uint32_t num_src,
                                  const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept {
    PortableKernelImpl<Avx2LutOps>::gf8_mac_rmw_4out(
        dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
}

void gf8_mac_rmw_1src_8out_avx2(uint8_t* const dsts[8], uint32_t num_dst,
                                const uint8_t* src, const uint8_t* src_xor,
                                const uint8_t* coeffs, bool row0_is_ones, size_t len) noexcept {
    Avx2LutOps::gf8_mac_rmw_1src_8out(dsts, num_dst, src, src_xor, coeffs, row0_is_ones, len);
}

}  // namespace cheetah_core::portable

namespace cheetah_core::shard_ec {

const ShardECKernelTable& get_shard_ec_kernels_avx2() noexcept {
    return PortableKernelImpl<Avx2LutOps>::shard_ec_table();
}

}  // namespace cheetah_core::shard_ec

#endif  // defined(__x86_64__) || defined(_M_X64)
