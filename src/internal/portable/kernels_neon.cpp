// Pure ARMv8.0-A / ARMv7 NEON leaf kernels (AArch64 vqtbl1q_u8 / ARMv7+ vtbl2_u8).
// Targets Raspberry Pi 3/4/5, Apple Silicon (M1-M5), AWS Graviton, Neoverse, Snapdragon ARM64.
// ZERO STL headers -> ZERO COMDAT symbol poisoning!

#if defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64)

#define CHEETAH_PK_IMPL_NEON 1
#define CHEETAH_NEON_OPS_STRUCT_NAME NeonOps
#include "core/cpu_caps.hpp"
#include "vec_ops_neon.hpp"
#include "portable_kernels_template.hpp"

namespace cheetah_core::portable {

const PortableKernelTable& get_portable_kernels_neon_armv80() noexcept {
    return PortableKernelImpl<NeonOps>::portable_table();
}

#if defined(__aarch64__) || defined(_M_ARM64)
void gf8_delta_neon_armv80(uint8_t* const* dsts, uint32_t rows, const uint8_t* src,
                       const uint8_t* other, const uint8_t* coeffs, bool ones, size_t len) noexcept {
    NeonOps::gf8_delta(dsts, rows, src, other, coeffs, ones, len);
}
#endif

void gf8_mac_rmw_4out_neon_armv80(uint8_t* const dsts[4], uint32_t num_dst,
                                  const uint8_t* const* srcs, uint32_t num_src,
                                  const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept {
    PortableKernelImpl<NeonOps>::gf8_mac_rmw_4out(
        dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
}

const PortableKernelTable& get_portable_kernels_neon() noexcept {
#if defined(CHEETAH_HAS_ARM64_SVE2) && defined(__aarch64__)
    if (cheetah_internal::arm64_has_sve2()) {
        return get_portable_kernels_sve2();
    }
#endif
#if (defined(CHEETAH_HAS_ARM64_SHA3) || defined(CHEETAH_HAS_NEON_SHA3) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(_M_ARM64))
    if (cheetah_internal::arm64_has_sha3()) {
        return get_portable_kernels_neon_sha3();
    }
#endif
#if (defined(CHEETAH_HAS_ARM64_PMULL) || defined(CHEETAH_HAS_NEON_PMULL) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(_M_ARM64))
    if (cheetah_internal::arm64_has_pmull()) {
        return get_portable_kernels_neon_pmull();
    }
#endif
    return get_portable_kernels_neon_armv80();
}

void gf8_mac_rmw_4out_neon(uint8_t* const dsts[4], uint32_t num_dst,
                           const uint8_t* const* srcs, uint32_t num_src,
                           const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept {
#if defined(CHEETAH_HAS_ARM64_SVE2) && defined(__aarch64__)
    if (cheetah_internal::arm64_has_sve2()) {
        gf8_mac_rmw_4out_sve2(dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
        return;
    }
#endif
#if (defined(CHEETAH_HAS_ARM64_SHA3) || defined(CHEETAH_HAS_NEON_SHA3) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(_M_ARM64))
    if (cheetah_internal::arm64_has_sha3()) {
        gf8_mac_rmw_4out_neon_sha3(dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
        return;
    }
#endif
#if (defined(CHEETAH_HAS_ARM64_PMULL) || defined(CHEETAH_HAS_NEON_PMULL) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(_M_ARM64))
    if (cheetah_internal::arm64_has_pmull()) {
        gf8_mac_rmw_4out_neon_pmull(dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
        return;
    }
#endif
    gf8_mac_rmw_4out_neon_armv80(dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
}

}  // namespace cheetah_core::portable

namespace cheetah_core::shard_ec {

const ShardECKernelTable& get_shard_ec_kernels_neon_armv80() noexcept {
    return PortableKernelImpl<NeonOps>::shard_ec_table();
}

const ShardECKernelTable& get_shard_ec_kernels_neon() noexcept {
#if defined(CHEETAH_HAS_ARM64_SVE2) && defined(__aarch64__)
    if (cheetah_internal::arm64_has_sve2()) {
        return get_shard_ec_kernels_sve2();
    }
#endif
#if (defined(CHEETAH_HAS_ARM64_SHA3) || defined(CHEETAH_HAS_NEON_SHA3) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(_M_ARM64))
    if (cheetah_internal::arm64_has_sha3()) {
        return get_shard_ec_kernels_neon_sha3();
    }
#endif
#if (defined(CHEETAH_HAS_ARM64_PMULL) || defined(CHEETAH_HAS_NEON_PMULL) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(_M_ARM64))
    if (cheetah_internal::arm64_has_pmull()) {
        return get_shard_ec_kernels_neon_pmull();
    }
#endif
    return get_shard_ec_kernels_neon_armv80();
}

}  // namespace cheetah_core::shard_ec

#endif  // defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64)
