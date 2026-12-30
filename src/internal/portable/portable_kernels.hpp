#pragma once

// Strictly pure-POD, zero-STL kernel table declarations for Cheetah's portable
// multi-ISA backends: Scalar, x86 SSSE3, x86 AVX2 (no-GFNI), x86 plain AVX-512
// (F/BW/VL, no-GFNI), and ARM NEON.
//
// Each ISA leaf .cpp file compiles with its own isolated ISA flags and zero STL
// headers, exporting ONLY one getter function and ZERO COMDAT groups.

#include <cstddef>
#include <cstdint>

#include "core/gf65536_tower.hpp"
#include "regime2b/r2b32_kernel_table.hpp"

namespace cheetah_core::portable {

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

    // Full PhiLCH32 (Regime 2B GF(2^32) up to 16.7M shards) kernel table for this ISA
    const cheetah_core::r2b32::R2B32KernelTable* r2b32;

    // Optional multi-row GF(2^16) Direct/Cauchy matrix-vector multiply (XFER-02; nullptr => loop fallback).
    // Computes for r in [0, num_dst):
    //   dsts[r][dst_offset .. dst_offset + len) (^)= XOR_{j=0..num_src-1}
    //       tw[r * num_src + j] * srcs[j][src_offset .. src_offset + len)
    // Requires len > 0 and (len & 63) == 0. Payload shard slices (dsts[r] + dst_offset,
    // srcs[j] + src_offset) may have arbitrary 1-byte alignment (matching cheetah.h); any
    // backend fastpath using aligned vector loads/stores must check pointer alignment dynamically.
    // row_major_tw is naturally aligned for TowerTwiddle.
    // When src_planar == false, each source is deinterleaved ONCE across all rows (M*K -> K).
    // When dst_planar == false, each output row is interleaved on store.
    void (*gf16_matmul)(uint8_t* const* __restrict dsts,
                        uint32_t num_dst,
                        size_t dst_offset,
                        const uint8_t* const* __restrict srcs,
                        uint32_t num_src,
                        size_t src_offset,
                        const TowerTwiddle* __restrict row_major_tw,
                        size_t len,
                        bool src_planar,
                        bool dst_planar,
                        bool xor_acc) noexcept = nullptr;

    // Optional SIMD FWHT mod 65535 primitives for portable GF(2^16) LCH locators (XFER-14;
    // nullptr => baseline scalar fallback in portable_codecs.cpp).
    void (*fwht_mod65535_u16)(uint16_t* arr, uint32_t n) noexcept = nullptr;
    void (*fwht_mul_mod65535_u16)(uint16_t* __restrict dst,
                                  const uint16_t* __restrict ker,
                                  uint32_t n) noexcept = nullptr;

    // Optional zero-copy pointer-fused GF(2^8) Radix-4 ingress/egress for bounded q <= 128
    // deferred-shear codecs (nullptr => memcpy + gf8_r4 fallback; nullptr entries in s[4]
    // are treated as zero vectors and nullptr entries in d[4] skip storing).
    // Preconditions: dst_base[0..3] (stride dst_row_step >= bytes) mutually disjoint and
    // disjoint from non-null s[0..3] over [src_off, src_off + bytes); non-null d[0..3] (at
    // dst_off) mutually disjoint and disjoint from src_base[0..3] (stride src_row_step >= bytes).
    void (*gf8_r4_inv_from_ptrs)(uint8_t* __restrict dst_base, size_t dst_row_step,
                                 const uint8_t* const s[4], size_t src_off, size_t bytes,
                                 uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept = nullptr;
    void (*gf8_r4_fwd_to_ptrs)(uint8_t* const d[4], size_t dst_off,
                               const uint8_t* __restrict src_base, size_t src_row_step,
                               size_t bytes,
                               uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept = nullptr;

    // Optional SIMD int32_t FWHT + branchless mod-255 locator for portable GF(2^8) LCH
    // (n_par <= 256 power of 2, n_dim = log2(n_par); nullptr => scalar fallback).
    void (*eval_locator_logs_gf8)(const uint8_t* __restrict erased_parent,
                                  const int32_t* __restrict fwht_log_g32,
                                  uint32_t n_par,
                                  uint32_t n_dim,
                                  uint8_t* __restrict out_logs) noexcept = nullptr;

    // CH-ALG-R4-01: Fiber-batched Quotient Decoding strip kernels (1..4 outputs, <= 16 sources/batch).
    void (*quotient_strip_gf8)(uint8_t* const dsts[4],
                               uint32_t num_dst,
                               const uint8_t* const* shards,
                               const uint32_t* dirty_slots,
                               const uint16_t dirty_off[4],
                               const uint16_t dirty_cnt[4],
                               const uint32_t* clean_slots,
                               const uint32_t* batch_off,
                               const uint8_t* batch_cnt,
                               const uint8_t* q_byte_col4,
                               uint32_t num_batches,
                               size_t sub,
                               size_t slen) noexcept = nullptr;

    void (*quotient_strip_tower_planar)(uint8_t* const dsts[4],
                                        uint32_t num_dst,
                                        const uint8_t* const* shards,
                                        const uint32_t* dirty_slots,
                                        const uint16_t dirty_off[4],
                                        const uint16_t dirty_cnt[4],
                                        const uint32_t* clean_slots,
                                        const uint32_t* batch_off,
                                        const uint8_t* batch_cnt,
                                        const TowerTwiddle* q_tw_col4,
                                        uint32_t num_batches,
                                        size_t sub,
                                        size_t slen) noexcept = nullptr;
};

const PortableKernelTable& get_portable_kernels_scalar() noexcept;
void gf8_mac_rmw_4out_scalar(uint8_t* const dsts[4], uint32_t num_dst,
                             const uint8_t* const* srcs, uint32_t num_src,
                             const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept;

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
const PortableKernelTable& get_portable_kernels_ssse3() noexcept;
const PortableKernelTable& get_portable_kernels_avx2() noexcept;
void gf8_mac_rmw_4out_ssse3(uint8_t* const dsts[4], uint32_t num_dst,
                            const uint8_t* const* srcs, uint32_t num_src,
                            const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept;
void gf8_mac_rmw_4out_avx2(uint8_t* const dsts[4], uint32_t num_dst,
                           const uint8_t* const* srcs, uint32_t num_src,
                           const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept;
void gf8_mac_rmw_1src_8out_avx2(uint8_t* const dsts[8], uint32_t num_dst,
                                const uint8_t* src, const uint8_t* src_xor,
                                const uint8_t* coeffs, bool row0_is_ones, size_t len) noexcept;
# if defined(CHEETAH_HAS_AVX512_PORTABLE)
const PortableKernelTable& get_portable_kernels_avx512() noexcept;
void gf8_mac_rmw_4out_avx512(uint8_t* const dsts[4], uint32_t num_dst,
                             const uint8_t* const* srcs, uint32_t num_src,
                             const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept;
void gf8_mac_rmw_1src_8out_avx512(uint8_t* const dsts[8], uint32_t num_dst,
                                  const uint8_t* src, const uint8_t* src_xor,
                                  const uint8_t* coeffs, bool row0_is_ones, size_t len) noexcept;
# endif
#endif

#if (defined(CHEETAH_HAS_NEON) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64))
const PortableKernelTable& get_portable_kernels_neon() noexcept;
const PortableKernelTable& get_portable_kernels_neon_armv80() noexcept;
void gf8_mac_rmw_4out_neon(uint8_t* const dsts[4], uint32_t num_dst,
                           const uint8_t* const* srcs, uint32_t num_src,
                           const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept;
#if defined(__aarch64__) || defined(_M_ARM64)
void gf8_delta_neon_armv80(uint8_t* const* dsts, uint32_t rows, const uint8_t* src,
                       const uint8_t* other, const uint8_t* coeffs, bool ones, size_t len) noexcept;
#endif
void gf8_mac_rmw_4out_neon_armv80(uint8_t* const dsts[4], uint32_t num_dst,
                                  const uint8_t* const* srcs, uint32_t num_src,
                                  const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept;
# if (defined(CHEETAH_HAS_ARM64_PMULL) || defined(CHEETAH_HAS_NEON_PMULL) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(_M_ARM64))
const PortableKernelTable& get_portable_kernels_neon_pmull() noexcept;
void gf8_delta_neon_pmull(uint8_t* const* dsts, uint32_t rows, const uint8_t* src,
                          const uint8_t* other, const uint8_t* coeffs, bool ones, size_t len) noexcept;
void gf8_mac_rmw_4out_neon_pmull(uint8_t* const dsts[4], uint32_t num_dst,
                                 const uint8_t* const* srcs, uint32_t num_src,
                                 const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept;
# endif
# if (defined(CHEETAH_HAS_ARM64_SHA3) || defined(CHEETAH_HAS_NEON_SHA3) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(_M_ARM64))
const PortableKernelTable& get_portable_kernels_neon_sha3() noexcept;
void gf8_delta_neon_sha3(uint8_t* const* dsts, uint32_t rows, const uint8_t* src,
                       const uint8_t* other, const uint8_t* coeffs, bool ones, size_t len) noexcept;
void gf8_mac_rmw_4out_neon_sha3(uint8_t* const dsts[4], uint32_t num_dst,
                                const uint8_t* const* srcs, uint32_t num_src,
                                const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept;
# endif
# if defined(CHEETAH_HAS_ARM64_SVE2) && defined(__aarch64__)
const PortableKernelTable& get_portable_kernels_sve2() noexcept;
void gf8_delta_sve2(uint8_t* const* dsts, uint32_t rows, const uint8_t* src,
                       const uint8_t* other, const uint8_t* coeffs, bool ones, size_t len) noexcept;
void gf8_mac_rmw_4out_sve2(uint8_t* const dsts[4], uint32_t num_dst,
                           const uint8_t* const* srcs, uint32_t num_src,
                           const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept;
# endif
#endif

#if defined(__wasm__) && (defined(CHEETAH_HAS_WASM_SIMD128) || defined(__wasm_simd128__))
const PortableKernelTable& get_portable_kernels_wasm_simd128() noexcept;
void gf8_mac_rmw_4out_wasm_simd128(uint8_t* const dsts[4], uint32_t num_dst,
                                   const uint8_t* const* srcs, uint32_t num_src,
                                   const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept;
#endif

}  // namespace cheetah_core::portable
