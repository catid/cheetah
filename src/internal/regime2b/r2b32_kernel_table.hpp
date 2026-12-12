#pragma once

// Strictly pure-POD, zero-STL kernel table for PhiLCH32 (Regime 2B GF(2^32)
// Double-Subfield-Collapsed Tower-LCH, N <= 16,777,216).
//
// Packet-strided 128-byte planar slab contract:
//   Every slab row holds (bytes / 128) independent 128B packets of 32 GF(2^32)
//   symbols arranged as [32B b0 | 32B b1 | 32B b2 | 32B b3] (bytes % 128 == 0):
//     - GF(2^8) collapsed stages:  every byte lane is independent -> sub_r8 / sub_r4.
//     - GF(2^16) collapsed stages: every 128B packet is 2 consecutive 64B GF(2^16)
//       pairs [32B b0|32B b1] and [32B b2|32B b3] -> tower16_r4 / tower16_r2.
//     - GF(2^32) bottom stages:    2-level pre-folded Karatsuba -> tower32_*.
//
// Implemented on AVX2+GFNI in regime2b32_kernels_gfni.cpp and across all 4
// portable backends (AVX2, SSSE3, NEON, Scalar) in portable_kernels_template.hpp.

#include <cstddef>
#include <cstdint>

#include "core/gf65536_tower.hpp"

namespace cheetah_core::r2b32 {

struct R2B32DecoupledF4 {
    uint16_t mu0 = 0;
    uint8_t omega = 0;
    uint8_t is_zero = 0;
    uint8_t is_subfield = 0;
    uint8_t pad[3]{};
    TowerTwiddle tw3[3]{};
};

static inline R2B32DecoupledF4 prepare_r2b32_decoupled_f4(uint16_t mu0,
                                                          uint8_t omega,
                                                          uint8_t alpha) noexcept {
    R2B32DecoupledF4 p{};
    p.mu0 = mu0;
    p.omega = omega;
    if (mu0 == 0u) {
        p.is_zero = 1u;
        return p;
    }
    if (tower_hi(mu0) == 0u) {
        p.is_subfield = 1u;
        return p;
    }
    const uint16_t k2 = static_cast<uint16_t>(tower_square(mu0, alpha) ^ mu0);
    const uint16_t k3 = tower_mul(mu0, k2, alpha);
    p.tw3[0] = make_tower_twiddle(mu0, alpha);
    p.tw3[1] = make_tower_twiddle(k2, alpha);
    p.tw3[2] = make_tower_twiddle(k3, alpha);
    return p;
}

// Unconditional 16-byte F2-linear pre-folded GF(2^32) twiddle:
//   L(W0 + W1*v) = (F(W0), F(beta*W1), F(W0^W1)) with NO kind-based zeroing.
//   Satisfies L(A ^ B) == L(A) ^ L(B) for ALL A, B in GF(2^32) without exception.
struct LinTw32 {
    uint8_t k[16];  // [0..2]=m0, [3..5]=m1, [6..8]=m2, [9..15]=0
};

static inline constexpr LinTw32 make_lin_tw32(uint32_t w,
                                              uint8_t alpha = kDefaultTowerAlpha,
                                              uint16_t beta = kDefaultTower32Beta) noexcept {
    const uint16_t w0 = tower32_lo16(w);
    const uint16_t w1 = tower32_hi16(w);
    const TowerTwiddle m0 = make_tower_twiddle(w0, alpha);
    const TowerTwiddle m1 = make_tower_twiddle(tower_mul(beta, w1, alpha), alpha);
    const TowerTwiddle m2 = make_tower_twiddle(static_cast<uint16_t>(w0 ^ w1), alpha);
    return LinTw32{{m0.k0, m0.k1, m0.k2,
                    m1.k0, m1.k1, m1.k2,
                    m2.k0, m2.k1, m2.k2,
                    0u, 0u, 0u, 0u, 0u, 0u, 0u}};
}

// Optional SIMD locator & utility ops (nullptr on portable backends -> 100% bit-exact scalar fallback).
struct R2B32LocatorOps {
    // Pack/unpack n uint32_t words (n % 32 == 0) <-> n/32 128B planar packets (aliasing dst==src SAFE).
    void (*pack_u32_to_planar)(uint8_t* dst_planar, const uint32_t* src_u32, uint32_t n) noexcept;
    void (*unpack_planar_to_u32)(uint32_t* dst_u32, const uint8_t* src_planar, uint32_t n) noexcept;

    // Dynamic 32-wide GF(2^32) pointwise multiply: dst_a[i] = gf_mul(dst_a[i], src_b[i]).
    void (*gf32_mul_planar)(uint8_t* __restrict dst_a,
                            const uint8_t* __restrict src_b,
                            size_t bytes,
                            uint8_t alpha,
                            const TowerTwiddle& tw_beta) noexcept;
    void (*gf32_mul_u32)(uint32_t* __restrict dst_a,
                         const uint32_t* __restrict src_b,
                         uint32_t n,
                         uint8_t alpha,
                         const TowerTwiddle& tw_beta) noexcept;

    // Within-32-element stages st=0..4 on n_blocks (>= 2, even) 128B planar packets.
    void (*lch_leaf5_planar)(uint8_t* planar,
                             uint32_t n_blocks,
                             const LinTw32* base_tw5,
                             const LinTw32 (*blk_diff)[26],
                             const uint8_t (*rel_tw)[9][16],
                             bool forward) noexcept;

    // 32-lane batched monic subproduct tree for 32 leaves of degrees degs32[0..31] <= 32.
    // `work16k` must be 64B-aligned with capacity >= 16384 bytes.
    void (*subproduct_batch32)(const uint32_t* roots,
                               const uint32_t* starts32,
                               const uint8_t* degs32,
                               uint32_t* out_polys,
                               uint8_t* work16k,
                               const LinTw32 (*tw_s)[16],
                               const uint32_t* s_gamma6,
                               const uint32_t* b6,
                               const LinTw32& tw_b0,
                               uint8_t alpha,
                               const TowerTwiddle& tw_beta) noexcept;

    // 32-lane SIMD Montgomery batch inversion (2-phase: fwd -> baseline 32 scalar inv -> bwd).
    // `n_blocks = n / 32 >= 2`, `out` must not alias `vals`.
    void (*mont_fwd_pass)(const uint32_t* __restrict vals,
                          uint32_t* __restrict out,
                          uint32_t n_blocks,
                          uint32_t* __restrict final32_out,
                          uint8_t alpha,
                          const TowerTwiddle& tw_beta) noexcept;
    void (*mont_bwd_pass)(const uint32_t* __restrict vals,
                          uint32_t* __restrict out,
                          uint32_t n_blocks,
                          const uint32_t* __restrict inv32_in,
                          uint8_t* __restrict scratch256,
                          uint8_t alpha,
                          const TowerTwiddle& tw_beta) noexcept;

    // Register-resident branchless LinTw32 few-loss / barycentric accumulators (len > 0, len % 64 == 0).
    // Note: `srcs[j]` already points to the tile offset; writes to `dst[0 .. len)`.
    void (*bary32_xor_accum)(uint8_t* __restrict dst0,
                             const uint8_t* const* __restrict srcs,
                             uint32_t count, size_t len,
                             bool first_batch, bool nt_store) noexcept;
    void (*bary32_accum_1_lin)(uint8_t* __restrict dst0,
                               const uint8_t* const* __restrict srcs,
                               const LinTw32* __restrict tw0,
                               uint32_t count, size_t len,
                               bool first_batch, bool nt_store) noexcept;
    void (*bary32_accum_2_lin)(uint8_t* __restrict dst0,
                               uint8_t* __restrict dst1,
                               const uint8_t* const* __restrict srcs,
                               const LinTw32* __restrict tw0,
                               const LinTw32* __restrict tw1,
                               uint32_t count, size_t len,
                               bool first_batch, bool nt_store) noexcept;
    void (*bary32_accum_1_xor_lin)(uint8_t* __restrict dst_w0,
                                   uint8_t* __restrict dst_xor,
                                   const uint8_t* const* __restrict srcs,
                                   const LinTw32* __restrict tw0,
                                   uint32_t count, size_t len,
                                   bool first_batch, bool nt_store) noexcept;

    // Step 6B: Fused L1d GF(2^32) LinTw32 leaf, zero-copy St0 ingress/egress, and batched row stages.
    void (*tower32_leaf_lin)(uint8_t* slab,
                             uint32_t size,
                             size_t stride,
                             uint32_t st_lo,
                             uint32_t st_hi,
                             const LinTw32* base_tw,
                             const LinTw32 (*tw_diff_lin)[26],
                             bool forward) noexcept;
    void (*tower32_st0_inv_from_ptrs)(uint8_t* slab,
                                      uint32_t size,
                                      size_t stride,
                                      const uint8_t* const* src_shards,
                                      size_t src_off,
                                      const LinTw32& base_tw0,
                                      const LinTw32* tw_diff_lin0) noexcept;
    void (*tower32_st0_fwd_to_ptrs)(const uint8_t* slab,
                                    uint32_t size,
                                    size_t stride,
                                    uint8_t* const* dst_shards,
                                    size_t dst_off,
                                    uint32_t out_lim,
                                    const LinTw32& base_tw0,
                                    const LinTw32* tw_diff_lin0,
                                    bool nt_store) noexcept;
    void (*tower32_r2_rows_lin)(uint8_t* x_base,
                                uint8_t* y_base,
                                uint32_t nrows,
                                size_t stride,
                                const LinTw32& tw,
                                bool forward) noexcept;
    void (*tower16_r4_rows)(uint8_t* p0_base,
                            uint8_t* p1_base,
                            uint8_t* p2_base,
                            uint8_t* p3_base,
                            uint32_t nrows,
                            size_t stride,
                            const TowerTwiddle& tw02,
                            const TowerTwiddle& tw01,
                            const TowerTwiddle& tw23,
                            bool forward) noexcept;
    void (*sub_r8_rows)(uint8_t* base,
                        size_t row_step,
                        uint32_t nrows,
                        size_t stride,
                        const uint8_t* tw7,
                        bool forward) noexcept;
    void (*gather_strided)(uint8_t* __restrict dst,
                           const uint8_t* __restrict src,
                           uint32_t num_runs,
                           size_t run_bytes,
                           size_t run_stride) noexcept;
    void (*scatter_strided)(uint8_t* __restrict dst,
                            const uint8_t* __restrict src,
                            uint32_t num_runs,
                            size_t run_bytes,
                            size_t run_stride,
                            bool nt_store) noexcept;
    void (*scatter_xor_strided)(uint8_t* __restrict acc,
                                const uint8_t* __restrict src,
                                uint32_t num_runs,
                                size_t run_bytes,
                                size_t run_stride) noexcept;

    // Optional multi-output LinTw32 / delayed 3-product Karatsuba accumulators (XFER-03/04).
    // All default to nullptr so Track 3 & Track 4 remain 100% decoupled; orchestrator falls
    // back to bary32_accum_{1,2}_lin / Tower32Twiddle when nullptr.
    // Preserves full 128B [32B x 4] planar packets + optional 64B [16B x 4] quarter-lane tail.
    void (*bary32_accum_3_lin)(uint8_t* const* __restrict dsts,
                               const uint8_t* const* __restrict srcs,
                               const LinTw32* __restrict tw0,
                               const LinTw32* __restrict tw1,
                               const LinTw32* __restrict tw2,
                               uint32_t count, size_t len,
                               bool first_batch, bool nt_store) noexcept = nullptr;
    void (*bary32_accum_4_lin)(uint8_t* const* __restrict dsts,
                               const uint8_t* const* __restrict srcs,
                               const LinTw32* __restrict tw0,
                               const LinTw32* __restrict tw1,
                               const LinTw32* __restrict tw2,
                               const LinTw32* __restrict tw3,
                               uint32_t count, size_t len,
                               bool first_batch, bool nt_store) noexcept = nullptr;
    void (*bary32_accum_1_dk_lin)(uint8_t* __restrict dst0,
                                  const uint8_t* const* __restrict srcs,
                                  const LinTw32* __restrict tw0,
                                  uint32_t count, size_t len,
                                  bool first_batch, bool nt_store) noexcept = nullptr;
    void (*bary32_accum_2_dk_lin)(uint8_t* __restrict dst0,
                                  uint8_t* __restrict dst1,
                                  const uint8_t* const* __restrict srcs,
                                  const LinTw32* __restrict tw0,
                                  const LinTw32* __restrict tw1,
                                  uint32_t count, size_t len,
                                  bool first_batch, bool nt_store) noexcept = nullptr;
    void (*bary32_accum_3_dk_lin)(uint8_t* const* __restrict dsts,
                                  const uint8_t* const* __restrict srcs,
                                  const LinTw32* __restrict tw0,
                                  const LinTw32* __restrict tw1,
                                  const LinTw32* __restrict tw2,
                                  uint32_t count, size_t len,
                                  bool first_batch, bool nt_store) noexcept = nullptr;
    void (*bary32_accum_4_dk_lin)(uint8_t* const* __restrict dsts,
                                  const uint8_t* const* __restrict srcs,
                                  const LinTw32* __restrict tw0,
                                  const LinTw32* __restrict tw1,
                                  const LinTw32* __restrict tw2,
                                  const LinTw32* __restrict tw3,
                                  uint32_t count, size_t len,
                                  bool first_batch, bool nt_store) noexcept = nullptr;

    // Optional genuine-GF(2^32) fused 2-stage Radix-4 row butterfly (XFER-19; nullptr => R2 fallback).
    void (*tower32_r4_rows_lin)(uint8_t* p0_base,
                                uint8_t* p1_base,
                                uint8_t* p2_base,
                                uint8_t* p3_base,
                                uint32_t nrows,
                                size_t stride,
                                const LinTw32& tw02,
                                const LinTw32& tw01,
                                const LinTw32& tw23,
                                bool forward) noexcept = nullptr;
};

struct R2B32KernelTable {
    const char* isa_name;

    // Basic aligned/unaligned memory & XOR helpers
    void (*copy_mem)(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept;
    void (*store_mem_nt)(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept;
    void (*xor_mem)(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept;
    void (*sfence)() noexcept;

    // Tier 0: Pure-GF(2^8) collapsed stages (bytes % 128 == 0)
    void (*sub_r8_fwd)(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;
    void (*sub_r8_inv)(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;
    void (*sub_r8_fwd_oop)(uint8_t* dst_base, const uint8_t* src_base,
                           size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;
    void (*sub_r8_inv_xor_acc)(uint8_t* acc_base, const uint8_t* tmp_base,
                               size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;
    void (*sub_r4_fwd)(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                       uint8_t m02, uint8_t m01, uint8_t m23, size_t bytes) noexcept;
    void (*sub_r4_inv)(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                       uint8_t m02, uint8_t m01, uint8_t m23, size_t bytes) noexcept;
    void (*sub_r4_inv_xor_acc)(uint8_t* acc_base, const uint8_t* tmp_base,
                               size_t row_step, uint8_t m02, uint8_t m01, uint8_t m23,
                               size_t bytes) noexcept;

    // Tier 1: Pure-GF(2^16) collapsed stages (bytes % 128 == 0)
    void (*tower16_r4_fwd)(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                           const TowerTwiddle& tw02, const TowerTwiddle& tw01,
                           const TowerTwiddle& tw23, size_t bytes) noexcept;
    void (*tower16_r4_inv)(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                           const TowerTwiddle& tw02, const TowerTwiddle& tw01,
                           const TowerTwiddle& tw23, size_t bytes) noexcept;
    void (*tower16_r4_inv_xor_acc)(uint8_t* acc_base, const uint8_t* tmp_base,
                                   size_t row_step, const TowerTwiddle& tw02,
                                   const TowerTwiddle& tw01, const TowerTwiddle& tw23,
                                   size_t bytes) noexcept;
    void (*tower16_r4_f4_fwd)(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                              const R2B32DecoupledF4& prep, size_t bytes) noexcept;
    void (*tower16_r4_f4_inv)(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                              const R2B32DecoupledF4& prep, size_t bytes) noexcept;
    void (*tower16_r2_fwd)(uint8_t* x, uint8_t* y, const TowerTwiddle& tw, size_t bytes) noexcept;
    void (*tower16_r2_inv)(uint8_t* x, uint8_t* y, const TowerTwiddle& tw, size_t bytes) noexcept;
    void (*tower16_r2_fwd_lo_only)(uint8_t* x, const uint8_t* y,
                                   const TowerTwiddle& tw, size_t bytes) noexcept;
    void (*tower16_r2_inv_zero_hi)(uint8_t* x, uint8_t* y,
                                   const TowerTwiddle& tw, uint8_t alpha, size_t bytes) noexcept;
    void (*tower16_r2_fwd_oop)(uint8_t* dx, uint8_t* dy, const uint8_t* sx, const uint8_t* sy,
                               const TowerTwiddle& tw, size_t bytes) noexcept;
    void (*tower16_r2_inv_xor_acc)(uint8_t* ax, uint8_t* ay, const uint8_t* tx, const uint8_t* ty,
                                   const TowerTwiddle& tw, size_t bytes) noexcept;

    // Tier 2: Full GF(2^32) 128B packet-strided primitives (bytes % 128 == 0)
    void (*tower32_scale)(uint8_t* dst, const uint8_t* src,
                          const Tower32Twiddle& tw, size_t bytes) noexcept;
    void (*tower32_scale_xor)(uint8_t* __restrict dst, const uint8_t* __restrict src,
                              const Tower32Twiddle& tw, size_t bytes) noexcept;
    void (*tower32_xor_scale_inplace)(uint8_t* __restrict dst, const uint8_t* __restrict xor_src,
                                      const Tower32Twiddle& tw, size_t bytes) noexcept;
    void (*tower32_r2_fwd)(uint8_t* __restrict x, uint8_t* __restrict y,
                           const Tower32Twiddle& tw, size_t bytes) noexcept;
    void (*tower32_r2_inv)(uint8_t* __restrict x, uint8_t* __restrict y,
                           const Tower32Twiddle& tw, size_t bytes) noexcept;
    void (*tower32_r2_fwd_lo_only)(uint8_t* __restrict x, const uint8_t* __restrict y,
                                   const Tower32Twiddle& tw, size_t bytes) noexcept;
    // Note: tw_1xor = make_tower32_twiddle(w ^ 1u, alpha, beta).
    void (*tower32_r2_inv_zero_hi)(uint8_t* __restrict x, uint8_t* __restrict y,
                                   const Tower32Twiddle& tw_1xor, size_t bytes) noexcept;
    void (*tower32_r2_fwd_oop)(uint8_t* __restrict dx, uint8_t* __restrict dy,
                               const uint8_t* __restrict sx, const uint8_t* __restrict sy,
                               const Tower32Twiddle& tw, size_t bytes) noexcept;
    void (*tower32_r2_inv_xor_acc)(uint8_t* __restrict ax, uint8_t* __restrict ay,
                                   const uint8_t* __restrict tx, const uint8_t* __restrict ty,
                                   const Tower32Twiddle& tw, size_t bytes) noexcept;

    // Streaming 1..4-output Barycentric MAC (len > 0, len % 64 == 0; handles 128B + optional 64B tail)
    void (*bary32_accum_1)(uint8_t* __restrict dst0,
                           const uint8_t* const* __restrict srcs,
                           const Tower32Twiddle* __restrict tw0,
                           uint32_t count, size_t off, size_t len,
                           bool first_batch, bool nt_store) noexcept;
    void (*bary32_accum_2)(uint8_t* __restrict dst0, uint8_t* __restrict dst1,
                           const uint8_t* const* __restrict srcs,
                           const Tower32Twiddle* __restrict tw0,
                           const Tower32Twiddle* __restrict tw1,
                           uint32_t count, size_t off, size_t len,
                           bool first_batch, bool nt_store) noexcept;
    void (*bary32_accum_3)(uint8_t* const* __restrict dsts,
                           const uint8_t* const* __restrict srcs,
                           const Tower32Twiddle* __restrict tw0,
                           const Tower32Twiddle* __restrict tw1,
                           const Tower32Twiddle* __restrict tw2,
                           uint32_t count, size_t off, size_t len,
                           bool first_batch, bool nt_store) noexcept;
    void (*bary32_accum_4)(uint8_t* const* __restrict dsts,
                           const uint8_t* const* __restrict srcs,
                           const Tower32Twiddle* __restrict tw0,
                           const Tower32Twiddle* __restrict tw1,
                           const Tower32Twiddle* __restrict tw2,
                           const Tower32Twiddle* __restrict tw3,
                           uint32_t count, size_t off, size_t len,
                           bool first_batch, bool nt_store) noexcept;

    // Pure-XOR Cantor formal derivative on slab (col_begin, col_end multiples of 64B)
    void (*formal_deriv_cantor_range)(uint8_t* slab, uint32_t n, size_t stride,
                                      size_t col_begin, size_t col_end) noexcept;
    void (*formal_deriv_cantor_row)(uint8_t* slab, uint32_t r, uint32_t n, size_t stride) noexcept;

    // Optional accelerated SIMD locator ops (defaults to nullptr on portable backends!)
    const R2B32LocatorOps* loc_ops = nullptr;

    // Explicit streaming non-temporal store capability (requires distinct store_mem_nt + sfence).
    bool has_nt_stores = false;

    // Optional GF(2^16)-subfield-factored GF(2^32) residual accumulators (ALGO-08 / XFER-09).
    // All weights in `tw*` lie in GF(2^16) < GF(2^32) (6 byte muls / 4B symbol vs 9).
    // Mandatory P0 wire-layout split:
    //   - `len & ~127`: full 128B GF(2^32) packets [32B b0 | 32B b1 | 32B b2 | 32B b3]
    //     processed as two independent 64B GF(2^16) pairs (b0,b1) and (b2,b3).
    //   - `len & 64`: terminal 64B quarter-lane tail [16B b0 | 16B b1 | 16B b2 | 16B b3]
    //     MUST be processed as two 16B-plane GF(2^16) pairs (b0,b1) and (b2,b3), NEVER
    //     as a 32B-plane GF(2^16) ALTMAP packet!
    // Default to nullptr; orchestrator falls back cleanly to LinTw32 / Tower32Twiddle.
    void (*bary32_accum_1_gf16sub)(uint8_t* __restrict dst0,
                                   const uint8_t* const* __restrict srcs,
                                   const TowerTwiddle* __restrict tw0,
                                   uint32_t count, size_t len,
                                   bool first_batch, bool nt_store) noexcept = nullptr;
    void (*bary32_accum_2_gf16sub)(uint8_t* __restrict dst0,
                                   uint8_t* __restrict dst1,
                                   const uint8_t* const* __restrict srcs,
                                   const TowerTwiddle* __restrict tw0,
                                   const TowerTwiddle* __restrict tw1,
                                   uint32_t count, size_t len,
                                   bool first_batch, bool nt_store) noexcept = nullptr;
    void (*bary32_accum_3_gf16sub)(uint8_t* const* __restrict dsts,
                                   const uint8_t* const* __restrict srcs,
                                   const TowerTwiddle* __restrict tw0,
                                   const TowerTwiddle* __restrict tw1,
                                   const TowerTwiddle* __restrict tw2,
                                   uint32_t count, size_t len,
                                   bool first_batch, bool nt_store) noexcept = nullptr;
    void (*bary32_accum_4_gf16sub)(uint8_t* const* __restrict dsts,
                                   const uint8_t* const* __restrict srcs,
                                   const TowerTwiddle* __restrict tw0,
                                   const TowerTwiddle* __restrict tw1,
                                   const TowerTwiddle* __restrict tw2,
                                   const TowerTwiddle* __restrict tw3,
                                   uint32_t count, size_t len,
                                   bool first_batch, bool nt_store) noexcept = nullptr;
};

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
const R2B32KernelTable& r2b32_kernels_avx2_gfni() noexcept;
# if defined(CHEETAH_HAS_AVX512_GFNI)
const R2B32KernelTable& r2b32_kernels_avx512_gfni() noexcept;
# endif
#endif

}  // namespace cheetah_core::r2b32
