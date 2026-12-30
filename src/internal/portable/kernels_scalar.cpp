// Pure portable C++20 Scalar leaf kernels (ZERO SIMD flags, ZERO STL, ZERO COMDAT).

#define CHEETAH_PK_IMPL_SCALAR 1
#include "vec_ops_scalar.hpp"
#include "portable_kernels_template.hpp"

namespace cheetah_core::portable {

const PortableKernelTable& get_portable_kernels_scalar() noexcept {
    return PortableKernelImpl<ScalarOps>::portable_table();
}

void gf8_mac_rmw_4out_scalar(uint8_t* const dsts[4], uint32_t num_dst,
                                  const uint8_t* const* srcs, uint32_t num_src,
                                  const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept {
    PortableKernelImpl<ScalarOps>::gf8_mac_rmw_4out(
        dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
}

}  // namespace cheetah_core::portable

namespace cheetah_core::shard_ec {

const ShardECKernelTable& get_shard_ec_kernels_scalar() noexcept {
    return PortableKernelImpl<ScalarOps>::shard_ec_table();
}

}  // namespace cheetah_core::shard_ec
