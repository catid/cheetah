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

}  // namespace cheetah_core::portable

namespace cheetah_core::shard_ec {

const ShardECKernelTable& get_shard_ec_kernels_avx2() noexcept {
    return PortableKernelImpl<Avx2LutOps>::shard_ec_table();
}

}  // namespace cheetah_core::shard_ec

#endif  // defined(__x86_64__) || defined(_M_X64)
