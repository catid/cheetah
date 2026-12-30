// Isolated ARMv8-A FEAT_PMULL (64-bit vmull_p64 carryless polynomial multiply, NO SHA3, NO SVE)
// NEON leaf kernels for Raspberry Pi 5 (Cortex-A76), mid-range Android arm64-v8a, and Apple Silicon.
// Dispatched at runtime ONLY when AT_HWCAP HWCAP_PMULL (or Apple Silicon FEAT_PMULL) is verified.
// Baseline kernels_neon.cpp remains strict ARMv8.0-A (+nocrypto+nosha3+nosve).
// ZERO STL headers -> ZERO COMDAT symbol poisoning!

#if defined(__aarch64__) || defined(_M_ARM64)

#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_ARM64)
# include <arm64_neon.h>
#else
# include <arm_neon.h>
#endif

#if defined(CHEETAH_SWIFTPM_BUILD) && defined(__clang__) && !defined(__ARM_FEATURE_CRYPTO) && !defined(__ARM_FEATURE_PMULL)
# pragma clang attribute push(__attribute__((target("aes,pmull"))), apply_to=function)
# define CHEETAH_SWIFTPM_POP_PMULL 1
# define __ARM_FEATURE_CRYPTO 1
#endif

#ifndef CHEETAH_BASELINE_ARMV80_ONLY
# define CHEETAH_BASELINE_ARMV80_ONLY 1
#endif
#if !defined(__ARM_FEATURE_CRYPTO) && !defined(__ARM_FEATURE_PMULL) && !defined(CHEETAH_SWIFTPM_BUILD)
# error "kernels_neon_pmull.cpp must be compiled with +crypto / +pmull"
#endif
#if !defined(CHEETAH_SWIFTPM_BUILD) && (defined(__ARM_FEATURE_SHA3) || defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_SVE2))
# error "kernels_neon_pmull.cpp must be compiled with +nosha3+nosve so SHA3/SVE never leak into PMULL tier"
#endif

#define CHEETAH_PK_IMPL_NEON 1
#define CHEETAH_NEON_PMULL64_TIER 1
#define CHEETAH_NEON_OPS_STRUCT_NAME NeonPmullOps
#define CHEETAH_NEON_OPS_KNAME "NEON"
#include "vec_ops_neon.hpp"
#include "portable_kernels_template.hpp"

namespace cheetah_core::portable {

const PortableKernelTable& get_portable_kernels_neon_pmull() noexcept {
    return PortableKernelImpl<NeonPmullOps>::portable_table();
}

void gf8_delta_neon_pmull(uint8_t* const* dsts, uint32_t rows, const uint8_t* src,
                          const uint8_t* other, const uint8_t* coeffs, bool ones, size_t len) noexcept {
    NeonPmullOps::gf8_delta(dsts, rows, src, other, coeffs, ones, len);
}

void gf8_mac_rmw_4out_neon_pmull(uint8_t* const dsts[4], uint32_t num_dst,
                                 const uint8_t* const* srcs, uint32_t num_src,
                                 const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept {
    PortableKernelImpl<NeonPmullOps>::gf8_mac_rmw_4out(
        dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
}

}  // namespace cheetah_core::portable

namespace cheetah_core::shard_ec {

const ShardECKernelTable& get_shard_ec_kernels_neon_pmull() noexcept {
    return PortableKernelImpl<NeonPmullOps>::shard_ec_table();
}

}  // namespace cheetah_core::shard_ec

#if defined(CHEETAH_SWIFTPM_POP_PMULL)
# undef __ARM_FEATURE_CRYPTO
# undef CHEETAH_SWIFTPM_POP_PMULL
# pragma clang attribute pop
#endif

#endif  // defined(__aarch64__) || defined(_M_ARM64)
