// Isolated ARMv8.2-A FEAT_SHA3 (EOR3 / BCAX / XAR) NEON leaf kernels.
// Dispatched at runtime ONLY when AT_HWCAP HWCAP_SHA3 (or Apple Silicon FEAT_SHA3)
// is reported by the OS. Baseline kernels_neon.cpp remains strict ARMv8.0-A.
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

#if defined(CHEETAH_SWIFTPM_BUILD) && defined(__clang__) && !defined(__ARM_FEATURE_SHA3)
# pragma clang attribute push(__attribute__((target("sha3"))), apply_to=function)
# define CHEETAH_SWIFTPM_POP_SHA3 1
# define __ARM_FEATURE_SHA3 1
#endif

#undef CHEETAH_BASELINE_ARMV80_ONLY
#if !defined(__ARM_FEATURE_SHA3)
# error "kernels_neon_sha3.cpp must be compiled with +sha3 (__ARM_FEATURE_SHA3)"
#endif
#if !defined(CHEETAH_SWIFTPM_BUILD) && (defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_SVE2))
# error "kernels_neon_sha3.cpp must be compiled with +nosve so SVE instructions never leak into SHA3-only tier"
#endif

#define CHEETAH_PK_IMPL_NEON 1
#define CHEETAH_NEON_OPS_STRUCT_NAME NeonSha3Ops
#define CHEETAH_NEON_OPS_KNAME "NEON_SHA3"
#include "vec_ops_neon.hpp"
#include "portable_kernels_template.hpp"

namespace cheetah_core::portable {

const PortableKernelTable& get_portable_kernels_neon_sha3() noexcept {
    return PortableKernelImpl<NeonSha3Ops>::portable_table();
}

void gf8_delta_neon_sha3(uint8_t* const* dsts, uint32_t rows, const uint8_t* src,
                         const uint8_t* other, const uint8_t* coeffs, bool ones, size_t len) noexcept {
    NeonSha3Ops::gf8_delta(dsts, rows, src, other, coeffs, ones, len);
}

void gf8_mac_rmw_4out_neon_sha3(uint8_t* const dsts[4], uint32_t num_dst,
                                const uint8_t* const* srcs, uint32_t num_src,
                                const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept {
    PortableKernelImpl<NeonSha3Ops>::gf8_mac_rmw_4out(
        dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
}

}  // namespace cheetah_core::portable

namespace cheetah_core::shard_ec {

const ShardECKernelTable& get_shard_ec_kernels_neon_sha3() noexcept {
    return PortableKernelImpl<NeonSha3Ops>::shard_ec_table();
}

}  // namespace cheetah_core::shard_ec

#if defined(CHEETAH_SWIFTPM_POP_SHA3)
# undef __ARM_FEATURE_SHA3
# undef CHEETAH_SWIFTPM_POP_SHA3
# pragma clang attribute pop
#endif

#endif  // defined(__aarch64__) || defined(_M_ARM64)
