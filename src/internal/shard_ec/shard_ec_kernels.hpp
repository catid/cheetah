#pragma once

// Strictly pure-POD, zero-STL, zero-COMDAT kernel table for Cheetah Shard-EC
// (verify_fused, syndrome formation, deterministic first-nonzero/diff lane scanning,
// native-packet multi-column projection dot products, and GF8/GF16/GF32 row scaling).
//
// Architectural discipline (Zero-SIGILL / Zero-COMDAT / 5-ISA Bit-Exact Wire Parity):
//   - Scalar, SSSE3, AVX2 (no-GFNI), and ARM NEON tables are exported from their
//     respective isolated-ISA leaf TUs (or portable_kernels_template.hpp).
//   - AVX2+GFNI table is exported from `src/internal/shard_ec/shard_ec_kernels_gfni.cpp`
//     (strictly 256-bit VEX AVX2 + VEX GFNI, 0 EVEX, 0 inner-loop YMM spills).
//   - `get_shard_ec_kernels(uint32_t isa_tier)` is defined ONLY in baseline-ISA
//     `src/internal/shard_ec/shard_ec.cpp` so this header emits ZERO weak/COMDAT symbols.

#include <cstddef>
#include <cstdint>

namespace cheetah_core::shard_ec {

struct PuUpdatePairPtrs {
    const uint8_t* old_ptr;
    const uint8_t* new_ptr;
    uint32_t       rel_idx;
    uint32_t       pad0;
};

struct PuRational32Plan {
    uint16_t w_col_major[32 * 32]; // [j * 32 + i] for j in 0..num_active-1, i in 0..31
    uint16_t sc[1024];             // [r] for r in 0..num_rows-1
    uint16_t hi[4][5];             // [g][lev] for g in 0..3, lev in 0..4
    uint8_t  tw_idx[1024];         // [b + j + h] low-byte twiddle in GF(256)
    uint8_t  levels[4];            // [g] active tower-shift levels (0..5)
    uint16_t num_rows;             // active parity rows in window (64..1024, multiple of 32)
    uint8_t  num_active;           // active updates in chunk (1..32)
    uint8_t  pad0;
};

struct PuCompact64Plan {
    uint16_t inv[64];              // [b + h] inverse-FFT GF(2^16) twiddles
    uint16_t scale0;               // t / D(X) constant across 64-row parity coset
    uint8_t  tw_idx[64];           // [j + h] forward-FFT GF(256) twiddles
};

struct ShardECKernelTable {
    const char* isa_name;

    // ------------------------------------------------------------------------
    // Field-independent bytewise primitives (arbitrary alignment & arbitrary `len` in v1.1+,
    // vectorized 64B/32B/16B bulk loops with exact scalar/masked byte tail handling)
    // ------------------------------------------------------------------------

    // Computes `dst[i] ^= src[i]` for `i in [0..len)` and returns the bitwise OR
    // of all resulting bytes in `dst[0..len)` (0 iff resulting `dst` is all-zero).
    uint8_t (*xor_and_or_reduce)(uint8_t* __restrict dst,
                                 const uint8_t* __restrict src,
                                 size_t len) noexcept;

    // Read-only fused compare: returns bitwise OR of `(a[i] ^ b[i])` over `[0..len)`
    // (0 iff `a` and `b` are byte-identical). Does NOT modify `a` or `b`.
    uint8_t (*xor_cmp_or_reduce)(const uint8_t* __restrict a,
                                 const uint8_t* __restrict b,
                                 size_t len) noexcept;

    // Returns bitwise OR of all bytes in `buf[0..len)` (0 iff `buf` is all-zero).
    uint8_t (*or_reduce)(const uint8_t* __restrict buf,
                         size_t len) noexcept;

    // Computes `dst[i] ^= src[i]` for `i in [0..len)`.
    void (*mem_xor)(uint8_t* __restrict dst,
                    const uint8_t* __restrict src,
                    size_t len) noexcept;

    // Non-destructive 3-operand XOR: `dst[i] = a[i] ^ b[i]` for `i in [0..len)`.
    void (*mem_xor3)(uint8_t* __restrict dst,
                     const uint8_t* __restrict a,
                     const uint8_t* __restrict b,
                     size_t len) noexcept;

    // Fused 1-pass ternary XOR accumulate: `dst[i] ^= a[i] ^ b[i]` for `i in [0..len)`.
    void (*mem_xor_acc2)(uint8_t* __restrict dst,
                         const uint8_t* __restrict a,
                         const uint8_t* __restrict b,
                         size_t len) noexcept;

    // ------------------------------------------------------------------------
    // Deterministic first-nonzero / first-diff symbol lane scanners
    //   - Guarantee exact `1T == 64T` deterministic `bad_lane` selection.
    //   - Return smallest symbol lane index `l` where `sym != 0` (or `a != b`),
    //     or `~size_t{0}` (`SIZE_MAX`) if every lane is zero (or equal).
    //   - Layouts (`len % 64 == 0`):
    //       GF8:  lane `l` at byte `l` (`l in [0..len)`).
    //       GF16: if `planar_altmap`: 64B packets `[32B lo | 32B hi]`, lane `32*p + k`
    //             at `(64*p + k, 64*p + 32 + k)`; else interleaved `(2*l, 2*l + 1)`.
    //       GF32: 128B planar packets `[32B b0 | 32B b1 | 32B b2 | 32B b3]` (32 lanes
    //             per 128B packet), plus optional final 64B quarter-lane tail when
    //             `(len & 127) == 64` (16 lanes `[16B b0 | 16B b1 | 16B b2 | 16B b3]`).
    // ------------------------------------------------------------------------

    size_t (*first_nonzero_lane_gf8)(const uint8_t* buf, size_t len) noexcept;
    size_t (*first_nonzero_lane_gf16)(const uint8_t* buf,
                                      size_t len,
                                      bool planar_altmap) noexcept;
    size_t (*first_nonzero_lane_gf32)(const uint8_t* buf, size_t len) noexcept;

    size_t (*first_diff_lane_gf8)(const uint8_t* a,
                                  const uint8_t* b,
                                  size_t len) noexcept;
    size_t (*first_diff_lane_gf16)(const uint8_t* a,
                                   const uint8_t* b,
                                   size_t len,
                                   bool planar_altmap) noexcept;
    size_t (*first_diff_lane_gf32)(const uint8_t* a,
                                   const uint8_t* b,
                                   size_t len) noexcept;

    // ------------------------------------------------------------------------
    // Native-packet multi-column syndrome projection dot products
    //   - Weight arrays `weight_cols[c]` (`0 <= c < num_cols`) are pre-filled by the
    //     baseline-ISA orchestrator in the EXACT wire-packet layout of `syn_row`
    //     (reused across all `R` rows -> O(1) SplitMix64 work per tile!).
    //   - XOR-accumulates into `acc_out[0..num_cols-1]` (caller initializes `acc_out`).
    //   - `len % 64 == 0`; payload buffers `syn_row` and each `weight_cols[c]` slice are
    //     64B-aligned, while the `weight_cols` pointer table and `acc_out` require only
    //     natural alignment (`alignof(const uint8_t*)` and `alignof(uint8_t)` /
    //     `alignof(uint16_t)` / `alignof(uint32_t)` respectively).
    // ------------------------------------------------------------------------

    // GF(2^8) (0x11D): `1 <= num_cols <= 4`, `acc_out[c] ^= XOR_i gf256_mul(syn[i], w[c][i])`.
    void (*project_dot_gf8)(const uint8_t* __restrict syn_row,
                            const uint8_t* const* __restrict weight_cols,
                            uint32_t num_cols,
                            size_t len,
                            uint8_t* __restrict acc_out) noexcept;

    // GF(2^16) tower `u^2 + u + alpha`: `1 <= num_cols <= 2`.
    void (*project_dot_gf16)(const uint8_t* __restrict syn_row,
                             const uint8_t* const* __restrict weight_cols,
                             uint32_t num_cols,
                             size_t len,
                             uint8_t alpha,
                             bool planar_altmap,
                             uint16_t* __restrict acc_out) noexcept;

    // GF(2^32) iterated tower `(alpha, beta)`: `1 <= num_cols <= 2`, supports
    // full 128B planar packets + optional final 64B quarter-lane tail (`(len & 127) == 64`).
    void (*project_dot_gf32)(const uint8_t* __restrict syn_row,
                             const uint8_t* const* __restrict weight_cols,
                             uint32_t num_cols,
                             size_t len,
                             uint8_t alpha,
                             uint16_t beta,
                             uint32_t* __restrict acc_out) noexcept;

    // ------------------------------------------------------------------------
    // Constant-scalar row multiply / multiply-accumulate (`len % 64 == 0`)
    //   - `xor_acc == false`: `dst = c * src` (`dst == src` in-place is SAFE!)
    //   - `xor_acc == true`:  `dst ^= c * src` (`dst` must not alias `src`)
    // ------------------------------------------------------------------------

    void (*scale_gf8)(uint8_t* dst,
                      const uint8_t* src,
                      size_t len,
                      uint8_t c,
                      bool xor_acc) noexcept;

    void (*scale_gf16)(uint8_t* dst,
                       const uint8_t* src,
                       size_t len,
                       uint16_t c,
                       uint8_t alpha,
                       bool planar_altmap,
                       bool xor_acc) noexcept;

    void (*scale_gf32)(uint8_t* dst,
                       const uint8_t* src,
                       size_t len,
                       uint32_t c,
                       uint8_t alpha,
                       uint16_t beta,
                       bool xor_acc) noexcept;

    // Interleaved little-endian uint32_t GF(2^32) row scaling (`len % 64 == 0`,
    // 16 elements per 64B, used by Shard-EC solver LCH FFT/IFFT stages `st >= 5`).
    //   - `xor_acc == false`: `dst = c * src` (`dst == src` in-place is SAFE!)
    //   - `xor_acc == true`:  `dst ^= c * src` (`dst` must not alias `src`)
    void (*scale_gf32_interleaved)(uint8_t* dst,
                                   const uint8_t* src,
                                   size_t len,
                                   uint32_t c,
                                   uint8_t alpha,
                                   uint16_t beta,
                                   bool xor_acc) noexcept;

    // ------------------------------------------------------------------------
    // Elementwise Galois field polynomial evaluation products (arbitrary `count`)
    //   - Computes `dst[i] = mul(dst[i], src[i])` for `i in [0..count)`.
    //   - `dst` and `src` MUST NOT alias (`__restrict`).
    //   - Little-endian interleaved elements (`uint8_t`, `uint16_t`, `uint32_t`).
    // ------------------------------------------------------------------------

    void (*pointwise_mul_gf8)(uint8_t* __restrict dst,
                              const uint8_t* __restrict src,
                              size_t count) noexcept;

    void (*pointwise_mul_gf16)(uint16_t* __restrict dst,
                               const uint16_t* __restrict src,
                               size_t count,
                               uint8_t alpha) noexcept;

    void (*pointwise_mul_gf32)(uint32_t* __restrict dst,
                               const uint32_t* __restrict src,
                               size_t count,
                               uint8_t alpha,
                               uint16_t beta) noexcept;

    // ------------------------------------------------------------------------
    // Fused read-only scale-XOR-compare-OR reduction (`len % 64 == 0`, C-4a)
    //   - Returns nonzero iff any byte of `(c * src) ^ cmp` is nonzero across `[0, len)`.
    //   - Nullable (`nullptr` falls back to scratch `scale_gf* + xor_cmp_or_reduce`).
    // ------------------------------------------------------------------------

    uint32_t (*scale_xor_cmp_gf8)(const uint8_t* src,
                                  const uint8_t* cmp,
                                  size_t len,
                                  uint8_t c) noexcept = nullptr;

    uint32_t (*scale_xor_cmp_gf16)(const uint8_t* src,
                                   const uint8_t* cmp,
                                   size_t len,
                                   uint16_t c,
                                   uint8_t alpha,
                                   bool planar_altmap) noexcept = nullptr;

    uint32_t (*scale_xor_cmp_gf32)(const uint8_t* src,
                                   const uint8_t* cmp,
                                   size_t len,
                                   uint32_t c,
                                   uint8_t alpha,
                                   uint16_t beta) noexcept = nullptr;

    // ------------------------------------------------------------------------
    // Optional SIMD accelerators (nullable; clean fallback in shard_ec.cpp)
    // ------------------------------------------------------------------------

    // Evaluates P(x) = sum_{j=0}^{len-1} coeffs[j] * x^j over GF(2^8) (0x11D)
    // at all 256 field elements x in [0..255]; sets bit (x & 63) of root_bits[x >> 6]
    // iff P(x) == 0.
    void (*eval_poly_gf8_256)(const uint8_t* coeffs,
                              size_t len,
                              uint64_t root_bits[4]) noexcept = nullptr;

    // Batched projection weight packet fill: for k in [0..n_pkts), writes 64B packet
    // `dst + 64*k = mus[k] * lam_pkt64` (eliminates per-64B indirect call overhead).
    void (*fill_proj_weights_gf8)(uint8_t* __restrict dst,
                                  const uint8_t* __restrict lam_pkt64,
                                  const uint8_t* __restrict mus,
                                  size_t n_pkts) noexcept = nullptr;

    void (*fill_proj_weights_gf16)(uint8_t* __restrict dst,
                                   const uint8_t* __restrict lam_pkt64,
                                   const uint16_t* __restrict mus,
                                   size_t n_pkts,
                                   uint8_t alpha,
                                   bool planar_altmap) noexcept = nullptr;

    // Interleaved unaligned Berlekamp-Massey dot product & AXPY (`dst[i] ^= coef * src[i]`).
    uint8_t (*bm_dot_gf8)(const uint8_t* a,
                          const uint8_t* b,
                          size_t n) noexcept = nullptr;

    void (*bm_axpy_gf8)(uint8_t* __restrict dst,
                        const uint8_t* __restrict src,
                        size_t n,
                        uint8_t coef) noexcept = nullptr;

    uint16_t (*bm_dot_gf16)(const uint16_t* a,
                            const uint16_t* b,
                            size_t n,
                            uint8_t alpha) noexcept = nullptr;

    void (*bm_axpy_gf16)(uint16_t* __restrict dst,
                         const uint16_t* __restrict src,
                         size_t n,
                         uint16_t coef,
                         uint8_t alpha) noexcept = nullptr;

    // Fused read-only 2-source scale-XOR-compare-OR reduction (`len % 64 == 0`):
    // returns nonzero iff any byte of `(c0 * src0) ^ (c1 * src1) ^ cmp` is nonzero.
    uint32_t (*scale2_xor_cmp_gf8)(const uint8_t* src0,
                                   const uint8_t* src1,
                                   const uint8_t* cmp,
                                   size_t len,
                                   uint8_t c0,
                                   uint8_t c1) noexcept = nullptr;

    uint32_t (*scale2_xor_cmp_gf16)(const uint8_t* src0,
                                    const uint8_t* src1,
                                    const uint8_t* cmp,
                                    size_t len,
                                    uint16_t c0,
                                    uint16_t c1,
                                    uint8_t alpha,
                                    bool planar_altmap) noexcept = nullptr;

    uint32_t (*scale2_xor_cmp_gf32)(const uint8_t* src0,
                                    const uint8_t* src1,
                                    const uint8_t* cmp,
                                    size_t len,
                                    uint32_t c0,
                                    uint32_t c1,
                                    uint8_t alpha,
                                    uint16_t beta) noexcept = nullptr;

    // Single-call planar Berlekamp-Massey over GF(2^16) (`n_target <= 512`, 0 per-step shuffles).
    // `planar_scratch` must point to >= 6 * 640 = 3840 B (64B-aligned) caller buffer.
    void (*berlekamp_massey_gf16)(uint16_t* C,
                                  uint16_t* B,
                                  uint32_t& c_len,
                                  uint32_t& b_len,
                                  uint32_t& L,
                                  uint32_t& m,
                                  uint32_t& b_val,
                                  uint32_t& i_cur,
                                  const uint16_t* S,
                                  uint32_t n_target,
                                  uint8_t alpha,
                                  uint8_t* planar_scratch) noexcept = nullptr;

    // Interleaved Berlekamp-Massey dot product & AXPY over GF(2^32).
    uint32_t (*bm_dot_gf32)(const uint32_t* a,
                            const uint32_t* b,
                            size_t n,
                            uint8_t alpha,
                            uint16_t beta) noexcept = nullptr;

    void (*bm_axpy_gf32)(uint32_t* __restrict dst,
                         const uint32_t* __restrict src,
                         size_t n,
                         uint32_t coef,
                         uint8_t alpha,
                         uint16_t beta) noexcept = nullptr;

    // Fused up-to-4-row constant-scalar multiply / multiply-accumulate from ONE shared `src`:
    //   For k in [0..n_dst) (`1 <= n_dst <= 4`), `dsts[k] (^)= cs[k] * src` over `len` bytes.
    void (*scale4_gf8)(uint8_t* const dsts[4],
                       const uint8_t cs[4],
                       uint32_t n_dst,
                       const uint8_t* __restrict src,
                       size_t len,
                       bool xor_acc) noexcept;

    void (*scale4_gf16)(uint8_t* const dsts[4],
                        const uint16_t cs[4],
                        uint32_t n_dst,
                        const uint8_t* __restrict src,
                        size_t len,
                        uint8_t alpha,
                        bool planar_altmap,
                        bool xor_acc) noexcept;

    void (*scale4_gf32)(uint8_t* const dsts[4],
                        const uint32_t cs[4],
                        uint32_t n_dst,
                        const uint8_t* __restrict src,
                        size_t len,
                        uint8_t alpha,
                        uint16_t beta,
                        bool xor_acc) noexcept;

    // Fused 1-pass Radix-2 butterfly in-place on `(lo, hi)` (`len % 64 == 0`):
    //   inverse == false: lo ^= tw * hi; hi ^= lo;
    //   inverse == true:  hi ^= lo; lo ^= tw * hi;
    void (*r2_bfly_gf8)(uint8_t* __restrict lo,
                        uint8_t* __restrict hi,
                        size_t len,
                        uint8_t tw,
                        bool inverse) noexcept = nullptr;

    void (*r2_bfly_gf16)(uint8_t* __restrict lo,
                         uint8_t* __restrict hi,
                         size_t len,
                         uint16_t tw,
                         uint8_t alpha,
                         bool planar_altmap,
                         bool inverse) noexcept = nullptr;

    // Optional guarded high-rate Cantor GF(2^16) (alpha = 0x20, planar 64B ALTMAP) parity-update
    // fast paths reusing caller workspace (0 stack temporaries, 0 hot-path allocations):
    //   1) pu_rational32_gf16: U=32 scattered updates -> R=1024 parities (S % 64 == 0)
    //   2) pu_compact64_gf16:  U<=64 updates inside one aligned 64-point coset -> R=64 parities (S % 64 == 0)
    // slice_bytes == 0u: expand `plan` once into `ws_shared` (1T pre-dispatch).
    // slice_bytes > 0u:  read `ws_shared` (const) and process `[slice_off, slice_off + slice_bytes)`
    //                    using per-thread mutable `ws_worker`.
    void (*pu_rational32_gf16)(const PuRational32Plan* __restrict plan,
                               const PuUpdatePairPtrs* __restrict pairs,
                               void* const* __restrict recovery_data,
                               size_t slice_off,
                               size_t slice_bytes,
                               void* __restrict ws_shared,
                               void* __restrict ws_worker) noexcept = nullptr;

    void (*pu_compact64_gf16)(const PuCompact64Plan* __restrict plan,
                              const PuUpdatePairPtrs* __restrict pairs,
                              uint32_t num_updates,
                              void* const* __restrict recovery_data,
                              size_t slice_off,
                              size_t slice_bytes,
                              void* __restrict ws_shared,
                              void* __restrict ws_worker) noexcept = nullptr;

    // Monic Subfield-Projection GF(2^16) root locator over standard Cantor PhiLCH16
    // (`alpha == 0x20`, `5 <= deg <= 32`, `n_par in {256, 512, 1024, 2048, 4096}`,
    // `p_monic[deg] == 1`). Writes up to `deg` distinct root coordinates `c in [0, n_par)`
    // into `out_coords[0..deg-1]` and returns the count found (`0..deg`), `> deg` on
    // early invalid-degree overflow, or `~0u` if declined by an ISA crossover gate.
    uint32_t (*locate_roots_philch16)(const uint16_t* p_monic,
                                      uint32_t deg,
                                      uint32_t n_par,
                                      uint32_t* out_coords) noexcept = nullptr;
};

// Per-ISA kernel table getters (implemented in isolated leaf TUs).
const ShardECKernelTable& get_shard_ec_kernels_scalar() noexcept;

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
const ShardECKernelTable& get_shard_ec_kernels_ssse3() noexcept;
const ShardECKernelTable& get_shard_ec_kernels_avx2() noexcept;
const ShardECKernelTable& get_shard_ec_kernels_gfni() noexcept;
# if defined(CHEETAH_HAS_AVX512_PORTABLE)
const ShardECKernelTable& get_shard_ec_kernels_avx512() noexcept;
# endif
# if defined(CHEETAH_HAS_AVX512_GFNI)
const ShardECKernelTable& get_shard_ec_kernels_avx512_gfni() noexcept;
# endif
#endif

#if (defined(CHEETAH_HAS_NEON) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64))
const ShardECKernelTable& get_shard_ec_kernels_neon() noexcept;
const ShardECKernelTable& get_shard_ec_kernels_neon_armv80() noexcept;
# if (defined(CHEETAH_HAS_ARM64_PMULL) || defined(CHEETAH_HAS_NEON_PMULL) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(_M_ARM64))
const ShardECKernelTable& get_shard_ec_kernels_neon_pmull() noexcept;
# endif
# if (defined(CHEETAH_HAS_ARM64_SHA3) || defined(CHEETAH_HAS_NEON_SHA3) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(_M_ARM64))
const ShardECKernelTable& get_shard_ec_kernels_neon_sha3() noexcept;
# endif
# if defined(CHEETAH_HAS_ARM64_SVE2) && defined(__aarch64__)
const ShardECKernelTable& get_shard_ec_kernels_sve2() noexcept;
# endif
#endif

#if defined(__wasm__) && (defined(CHEETAH_HAS_WASM_SIMD128) || defined(__wasm_simd128__))
const ShardECKernelTable& get_shard_ec_kernels_wasm_simd128() noexcept;
#endif

// Runtime ISA dispatch by numeric CheetahCpuIsa value:
//   1 = CHEETAH_ISA_SCALAR, 2 = CHEETAH_ISA_SSSE3, 3 = CHEETAH_ISA_AVX2,
//   4 = CHEETAH_ISA_AVX2_GFNI, 5 = CHEETAH_ISA_NEON, 6 = CHEETAH_ISA_AVX512_GFNI,
//   7 = CHEETAH_ISA_AVX512
//   (unknown/unavailable falls back to Scalar).
const ShardECKernelTable& get_shard_ec_kernels(uint32_t isa_tier) noexcept;

}  // namespace cheetah_core::shard_ec
