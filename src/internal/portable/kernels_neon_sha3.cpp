// Isolated ARMv8.0-A + FEAT_SHA3 (EOR3) NEON leaf kernels.
// Runtime-dispatched on Apple Silicon (M1-M5), AWS Graviton 3/4, Neoverse V1/V2/N2,
// and ARMv8.2+ CPUs advertising FEAT_SHA3 (HWCAP_SHA3 / hw.optional.arm.FEAT_SHA3).
// ZERO STL headers -> ZERO COMDAT symbol poisoning!

#if defined(__aarch64__) || defined(_M_ARM64)

#if defined(CHEETAH_BASELINE_ARMV80_ONLY)
# undef CHEETAH_BASELINE_ARMV80_ONLY
#endif

#if !defined(__ARM_FEATURE_SHA3)
# error "kernels_neon_sha3.cpp must be compiled with +sha3 (__ARM_FEATURE_SHA3)"
#endif

#define CHEETAH_PK_IMPL_NEON 1
#define CHEETAH_NEON_OPS_NAME NeonSha3Ops
#include "vec_ops_neon.hpp"
#include "portable_kernels_template.hpp"

namespace cheetah_core::portable {

const PortableKernelTable& get_portable_kernels_neon_sha3() noexcept {
    return PortableKernelImpl<NeonSha3Ops>::portable_table();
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

#endif  // defined(__aarch64__) || defined(_M_ARM64)
