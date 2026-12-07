// Pure ARM NEON leaf kernels (AArch64 vqtbl1q_u8 / ARMv7+ vtbl2_u8).
// Targets Raspberry Pi 3/4/5, Apple Silicon (M1-M4), AWS Graviton, Snapdragon ARM64.
// ZERO STL headers -> ZERO COMDAT symbol poisoning!

#if defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64)

#define CHEETAH_PK_IMPL_NEON 1
#include "vec_ops_neon.hpp"
#include "portable_kernels_template.hpp"

namespace cheetah_core::portable {

const PortableKernelTable& get_portable_kernels_neon() noexcept {
    return PortableKernelImpl<NeonOps>::portable_table();
}

}  // namespace cheetah_core::portable

namespace cheetah_core::shard_ec {

const ShardECKernelTable& get_shard_ec_kernels_neon() noexcept {
    return PortableKernelImpl<NeonOps>::shard_ec_table();
}

}  // namespace cheetah_core::shard_ec

#endif  // defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64)
