// Pure portable C++20 Scalar leaf kernels (ZERO SIMD flags, ZERO STL, ZERO COMDAT).

#define CHEETAH_PK_IMPL_SCALAR 1
#include "vec_ops_scalar.hpp"
#include "portable_kernels_template.hpp"

namespace cheetah_core::portable {

const PortableKernelTable& get_portable_kernels_scalar() noexcept {
    return PortableKernelImpl<ScalarOps>::portable_table();
}

}  // namespace cheetah_core::portable

namespace cheetah_core::shard_ec {

const ShardECKernelTable& get_shard_ec_kernels_scalar() noexcept {
    return PortableKernelImpl<ScalarOps>::shard_ec_table();
}

}  // namespace cheetah_core::shard_ec
