#pragma once

// Strictly pure-POD, zero-STL kernel table declarations for Cheetah's portable
// multi-ISA backends: Scalar, x86 SSSE3, x86 AVX2 (no-GFNI), and ARM NEON.
//
// Each ISA leaf .cpp file compiles with its own isolated ISA flags and zero STL
// headers, exporting ONLY one getter function and ZERO COMDAT groups.

#include <cstddef>
#include <cstdint>

#include "fafft/gf65536_tower.hpp"
#include "regime2a/r2a_kernel_table.hpp"
#include "regime2b/r2b32_kernel_table.hpp"

namespace fafft::portable {

struct PortableKernelTable {
    const char* isa_name;

    // Pure-GF(2^8) byte-slice primitives (nbytes may be any size; SIMD fastpaths on >= 16/32B)
    void (*xor_buf)(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t nbytes) noexcept;
    void (*scale_buf)(uint8_t* dst, const uint8_t* src, size_t nbytes, uint8_t c) noexcept;
    void (*scale_xor_buf)(uint8_t* __restrict dst, const uint8_t* __restrict src,
                          size_t nbytes, uint8_t c) noexcept;
    void (*affine_inplace)(uint8_t* __restrict buf, uint64_t mat, size_t nbytes) noexcept;
    void (*gf8_matmul_4out)(uint8_t* const* __restrict dsts,
                            uint32_t num_dst,
                            const uint8_t* const* __restrict srcs,
                            uint32_t num_src,
                            const uint8_t* __restrict row_major_mat,
                            bool row0_is_ones,
                            bool col0_is_ones,
                            size_t offset,
                            size_t len) noexcept;

    // Pure-GF(2^8) LCH Radix-2 and fused Radix-4 butterflies
    void (*gf8_r2_fwd)(uint8_t* __restrict x, uint8_t* __restrict y,
                       size_t nbytes, uint8_t w) noexcept;
    void (*gf8_r2_inv)(uint8_t* __restrict x, uint8_t* __restrict y,
                       size_t nbytes, uint8_t w) noexcept;
    void (*gf8_r2_inv_zero_hi)(uint8_t* __restrict x, uint8_t* __restrict y,
                               size_t nbytes, uint8_t w) noexcept;
    void (*gf8_r4_fwd)(uint8_t* __restrict p0, uint8_t* __restrict p1,
                       uint8_t* __restrict p2, uint8_t* __restrict p3,
                       size_t nbytes,
                       uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept;
    void (*gf8_r4_inv)(uint8_t* __restrict p0, uint8_t* __restrict p1,
                       uint8_t* __restrict p2, uint8_t* __restrict p3,
                       size_t nbytes,
                       uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept;
    void (*gf8_r4_fwd_batch)(uint8_t* base, uint32_t quarter,
                             size_t row_stride, size_t nbytes,
                             uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept;
    void (*gf8_r4_inv_batch)(uint8_t* base, uint32_t quarter,
                             size_t row_stride, size_t nbytes,
                             uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept;

    // Planar 64B ALTMAP ([32B lo | 32B hi] repeating, bytes % 64 == 0) GF(2^16) Tower primitives
    void (*deinterleave_64B)(uint8_t* __restrict dst_planar,
                             const uint8_t* __restrict src_interleaved,
                             size_t bytes) noexcept;
    void (*interleave_64B)(uint8_t* __restrict dst_interleaved,
                           const uint8_t* __restrict src_planar,
                           size_t bytes) noexcept;
    void (*tower_scale_planar)(uint8_t* dst, const uint8_t* src,
                               const TowerTwiddle& tw, size_t bytes) noexcept;
    void (*tower_scale_xor_planar)(uint8_t* __restrict dst, const uint8_t* __restrict src,
                                   const TowerTwiddle& tw, size_t bytes) noexcept;
    void (*tower_r2_fwd_planar)(uint8_t* __restrict x, uint8_t* __restrict y,
                                const TowerTwiddle& tw, size_t bytes) noexcept;
    void (*tower_r2_inv_planar)(uint8_t* __restrict x, uint8_t* __restrict y,
                                const TowerTwiddle& tw, size_t bytes) noexcept;
    void (*tower_r2_inv_zero_hi_planar)(uint8_t* __restrict x, uint8_t* __restrict y,
                                        const TowerTwiddle& tw, size_t bytes) noexcept;
    void (*tower_r4_fwd_planar)(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                uint8_t* __restrict p2, uint8_t* __restrict p3,
                                const TowerTwiddle& tw02,
                                const TowerTwiddle& tw01,
                                const TowerTwiddle& tw23,
                                size_t bytes) noexcept;
    void (*tower_r4_inv_planar)(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                uint8_t* __restrict p2, uint8_t* __restrict p3,
                                const TowerTwiddle& tw02,
                                const TowerTwiddle& tw01,
                                const TowerTwiddle& tw23,
                                size_t bytes) noexcept;
    void (*tower_r4_fwd_planar_batch)(uint8_t* base, uint32_t quarter,
                                      size_t row_stride, size_t bytes,
                                      const TowerTwiddle& tw02,
                                      const TowerTwiddle& tw01,
                                      const TowerTwiddle& tw23) noexcept;
    void (*tower_r4_inv_planar_batch)(uint8_t* base, uint32_t quarter,
                                      size_t row_stride, size_t bytes,
                                      const TowerTwiddle& tw02,
                                      const TowerTwiddle& tw01,
                                      const TowerTwiddle& tw23) noexcept;

    // Full Regime 2A (FAFFT Variants 3A / 3B / 4B / 4C) kernel table for this ISA
    const fafft::r2a::R2AKernelTable* r2a;

    // Full PhiLCH32 (Regime 2B GF(2^32) up to 4M shards) kernel table for this ISA
    const fafft::r2b32::R2B32KernelTable* r2b32;
};

const PortableKernelTable& get_portable_kernels_scalar() noexcept;

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
const PortableKernelTable& get_portable_kernels_ssse3() noexcept;
const PortableKernelTable& get_portable_kernels_avx2() noexcept;
#endif

#if defined(CHEETAH_HAS_NEON) && (defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64))
const PortableKernelTable& get_portable_kernels_neon() noexcept;
#endif

}  // namespace fafft::portable
