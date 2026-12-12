// Pure x86 Plain AVX-512F/BW/VL (WITHOUT GFNI!) leaf kernels:
//   -mavx2 -mavx512f -mavx512bw -mavx512vl -mno-gfni -mno-bmi -mno-bmi2 -mno-popcnt
//   -mno-avx512dq -mno-avx512cd -mno-avx512vbmi -mno-avx512vbmi2
// Targets Skylake-X, Cascade Lake, Cooper Lake, and all non-GFNI AVX-512 CPUs.
// ZERO GFNI, ZERO VBMI/DQ/CD, ZERO BMI/POPCNT, ZERO STL, ZERO COMDAT!

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)

#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512VL__)
# error "src/internal/portable/kernels_avx512.cpp must be compiled with AVX-512F+BW+VL"
#endif
#if defined(__GFNI__) || defined(__AVX512VBMI__) || defined(__AVX512VBMI2__)
# error "src/internal/portable/kernels_avx512.cpp forbids GFNI and AVX512VBMI/VBMI2"
#endif

#define CHEETAH_PK_IMPL_AVX512 1
#include "vec_ops_avx512.hpp"
#include "portable_kernels_template.hpp"

namespace cheetah_core::portable {

const PortableKernelTable& get_portable_kernels_avx512() noexcept {
    return PortableKernelImpl<Avx512LutOps>::portable_table();
}

}  // namespace cheetah_core::portable

namespace cheetah_core::shard_ec {

const ShardECKernelTable& get_shard_ec_kernels_avx512() noexcept {
    return PortableKernelImpl<Avx512LutOps>::shard_ec_table();
}

}  // namespace cheetah_core::shard_ec

#endif  // (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
