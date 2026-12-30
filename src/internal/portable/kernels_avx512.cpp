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

void gf8_mac_rmw_4out_avx512(uint8_t* const dsts[4], uint32_t num_dst,
                                  const uint8_t* const* srcs, uint32_t num_src,
                                  const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept {
    PortableKernelImpl<Avx512LutOps>::gf8_mac_rmw_4out(
        dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
}

void gf8_mac_rmw_1src_8out_avx512(uint8_t* const dsts[8], uint32_t num_dst,
                                  const uint8_t* src, const uint8_t* src_xor,
                                  const uint8_t* coeffs, bool row0_is_ones, size_t len) noexcept {
    Avx512LutOps::gf8_mac_rmw_1src_8out(dsts, num_dst, src, src_xor, coeffs, row0_is_ones, len);
}

}  // namespace cheetah_core::portable

namespace cheetah_core::shard_ec {

const ShardECKernelTable& get_shard_ec_kernels_avx512() noexcept {
    return PortableKernelImpl<Avx512LutOps>::shard_ec_table();
}

}  // namespace cheetah_core::shard_ec

#endif  // (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
