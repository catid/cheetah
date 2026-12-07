// Pure x86 SSSE3 leaf kernels (-mssse3 -mno-avx -mno-avx2 -mno-gfni -mno-bmi -mno-bmi2 -mno-popcnt).
// ZERO STL headers -> ZERO COMDAT symbol poisoning!

#if defined(__x86_64__) || defined(_M_X64)

#define CHEETAH_PK_IMPL_SSSE3 1
#include "vec_ops_ssse3.hpp"
#include "portable_kernels_template.hpp"

namespace cheetah_core::portable {

const PortableKernelTable& get_portable_kernels_ssse3() noexcept {
    return PortableKernelImpl<Ssse3Ops>::portable_table();
}

}  // namespace cheetah_core::portable

namespace cheetah_core::shard_ec {

const ShardECKernelTable& get_shard_ec_kernels_ssse3() noexcept {
    return PortableKernelImpl<Ssse3Ops>::shard_ec_table();
}

}  // namespace cheetah_core::shard_ec

#endif  // defined(__x86_64__) || defined(_M_X64)
