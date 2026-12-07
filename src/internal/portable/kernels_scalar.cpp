// Pure portable C++20 Scalar leaf kernels (ZERO SIMD flags, ZERO STL, ZERO COMDAT).

#define CHEETAH_PK_IMPL_SCALAR 1
#include "vec_ops_scalar.hpp"
#include "portable_kernels_template.hpp"

namespace fafft::portable {

const PortableKernelTable& get_portable_kernels_scalar() noexcept {
    return PortableKernelImpl<ScalarOps>::portable_table();
}

}  // namespace fafft::portable

namespace fafft::shard_ec {

const ShardECKernelTable& get_shard_ec_kernels_scalar() noexcept {
    return PortableKernelImpl<ScalarOps>::shard_ec_table();
}

}  // namespace fafft::shard_ec
