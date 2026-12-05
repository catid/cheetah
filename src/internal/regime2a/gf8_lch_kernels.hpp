#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <memory>
#include <vector>

#include "fafft/codec_api.hpp"
#include "fafft/gf256.hpp"
#include "fafft/gf65536_tower.hpp"
#include "fafft/topology.hpp"

namespace fafft::r2a {

// ============================================================================
// Common Utility Helpers
// ============================================================================

inline uint32_t cached_hw_num_ccds() noexcept {
    static const uint32_t hw_ccds = []() noexcept -> uint32_t {
        const HardwareTopology topo = discover_topology();
        return static_cast<uint32_t>(std::max(1, topo.num_ccds));
    }();
    return hw_ccds;
}

inline uint32_t max_pool_ccd_team(const PinnedThreadPool& pool) noexcept {
    uint32_t max_team = 1u;
    const uint32_t nt = pool.num_threads();
    for (uint32_t t = 0; t < nt; ++t) {
        max_team = std::max(max_team, pool.thread_context(t).ccd_team_size);
    }
    return max_team;
}

constexpr uint32_t next_pow2_u32(uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < v) p <<= 1;
    return p;
}

constexpr size_t align64_sz(size_t v) noexcept {
    return (v + 63u) & ~size_t(63u);
}

constexpr size_t shrink_plane_tile_32(size_t p_tile) noexcept {
    const size_t half = (p_tile / 2u) & ~size_t(31u);
    return (half >= 32u) ? half : size_t{32u};
}

inline bool is_aligned64(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 63u) == 0u;
}

// ============================================================================
// Exact GF(2^32) = GF(2^16)[v] / (v^2 + v + beta) Tower Arithmetic
// Matches prototypes/gf_tower.py and src/optimizer/level1_algebraic_hc.cpp.
// ============================================================================

constexpr uint32_t gf32_pack(uint16_t lo, uint16_t hi) noexcept {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

constexpr uint32_t gf32_pack4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) noexcept {
    return gf32_pack(tower_pack(b0, b1), tower_pack(b2, b3));
}

constexpr uint16_t gf32_lo(uint32_t x) noexcept { return static_cast<uint16_t>(x & 0xFFFFu); }
constexpr uint16_t gf32_hi(uint32_t x) noexcept { return static_cast<uint16_t>(x >> 16); }

constexpr uint32_t gf32_mul(uint32_t a, uint32_t b, uint8_t alpha, uint16_t beta) noexcept {
    const uint16_t a0 = gf32_lo(a);
    const uint16_t a1 = gf32_hi(a);
    const uint16_t b0 = gf32_lo(b);
    const uint16_t b1 = gf32_hi(b);
    const uint16_t p0 = tower_mul(a0, b0, alpha);
    const uint16_t a1b1 = tower_mul(a1, b1, alpha);
    const uint16_t p1 = tower_mul(beta, a1b1, alpha);
    const uint16_t p2 = tower_mul(static_cast<uint16_t>(a0 ^ a1),
                                  static_cast<uint16_t>(b0 ^ b1), alpha);
    return gf32_pack(static_cast<uint16_t>(p0 ^ p1), static_cast<uint16_t>(p0 ^ p2));
}

constexpr uint32_t gf32_square(uint32_t a, uint8_t alpha, uint16_t beta) noexcept {
    const uint16_t a0 = gf32_lo(a);
    const uint16_t a1 = gf32_hi(a);
    const uint16_t a0_sq = tower_square(a0, alpha);
    const uint16_t a1_sq = tower_square(a1, alpha);
    return gf32_pack(static_cast<uint16_t>(a0_sq ^ tower_mul(beta, a1_sq, alpha)), a1_sq);
}

constexpr uint16_t gf32_norm16(uint32_t a, uint8_t alpha, uint16_t beta) noexcept {
    const uint16_t a0 = gf32_lo(a);
    const uint16_t a1 = gf32_hi(a);
    const uint16_t t0 = tower_mul(a0, static_cast<uint16_t>(a0 ^ a1), alpha);
    const uint16_t t1 = tower_mul(beta, tower_square(a1, alpha), alpha);
    return static_cast<uint16_t>(t0 ^ t1);
}

constexpr uint32_t gf32_inv(uint32_t a, uint8_t alpha, uint16_t beta) noexcept {
    if (a == 0u) return 0u;
    const uint16_t n = gf32_norm16(a, alpha, beta);
    const uint16_t inv_n = tower_inv(n, alpha);
    const uint16_t a0 = gf32_lo(a);
    const uint16_t a1 = gf32_hi(a);
    return gf32_pack(tower_mul(static_cast<uint16_t>(a0 ^ a1), inv_n, alpha),
                     tower_mul(a1, inv_n, alpha));
}

constexpr uint32_t gf32_div(uint32_t a, uint32_t b, uint8_t alpha, uint16_t beta) noexcept {
    if (a == 0u || b == 0u) return 0u;
    return gf32_mul(a, gf32_inv(b, alpha, beta), alpha, beta);
}

constexpr uint16_t gf32_beta_delta(uint8_t alpha, uint16_t beta) noexcept {
    uint16_t acc = 0;
    uint16_t cur = beta;
    for (int r = 0; r < 8; ++r) {
        acc = static_cast<uint16_t>(acc ^ cur);
        cur = tower_square(cur, alpha);
    }
    return acc;
}

constexpr uint16_t gf32_canonical_beta(uint8_t alpha) noexcept {
    // Pick smallest b0 in 0..255 with beta = b0 + alpha*u such that delta = u (0x0100)
    // and Tr_{GF(2^16)/F_2}(beta) = Tr_{GF(2^8)/F_2}(alpha) == 1.
    for (uint16_t b0 = 0; b0 < 256; ++b0) {
        const uint16_t cand = tower_pack(static_cast<uint8_t>(b0), alpha);
        if (gf32_beta_delta(alpha, cand) == 0x0100u) {
            return cand;
        }
    }
    return tower_pack(0, alpha);
}

constexpr uint32_t gf32_phi8(uint32_t a, uint8_t alpha, uint16_t beta) noexcept {
    const uint16_t delta = gf32_beta_delta(alpha, beta);
    const uint16_t f0 = tower_frobenius(gf32_lo(a));
    const uint16_t f1 = tower_frobenius(gf32_hi(a));
    const uint16_t out0 = static_cast<uint16_t>(f0 ^ tower_mul(f1, delta, alpha));
    return gf32_pack(out0, f1);
}

constexpr uint32_t gf32_phi16(uint32_t a) noexcept {
    return gf32_pack(static_cast<uint16_t>(gf32_lo(a) ^ gf32_hi(a)), gf32_hi(a));
}

// ============================================================================
// Pure-GF(2^8) Basis & LCH Context (Arbitrary Ordered Basis + Affine Shift)
// ============================================================================

inline constexpr std::array<uint8_t, 8> kCanonicalCantorBasis8 = {
    0x01, 0xBC, 0x5C, 0x0C, 0xAE, 0x5A, 0x0E, 0x84
};

// Solve x^2 + x = rhs in GF(2^8) (exists iff Tr(rhs) == 0). Returns r0 (LSB 0), r1 = r0 ^ 1.
bool gf256_solve_artin_schreier(uint8_t rhs, uint8_t& r0, uint8_t& r1) noexcept;

// Build a GF(2^8) Cantor basis (v_0 = 1, v_k^2 + v_k = v_{k-1}, v_0..v_6 span H_0).
std::array<uint8_t, 8> make_cantor_basis8(uint8_t root_bits = 0) noexcept;

// Check F_2 linear independence of `n` uint8_t vectors.
int f2_rank_u8(const uint8_t* vecs, int n) noexcept;

// Complete `r` linearly independent vectors (0 <= r <= 8) to a full 8-dim basis of GF(2^8),
// preserving vecs[0..r-1] unchanged and preferring canonical Cantor basis vectors for completion.
std::array<uint8_t, 8> complete_basis8(const uint8_t* partial, int r) noexcept;

// Same as complete_basis8, except when `r < 8` and `gamma != 0` lies outside span(partial[0..r-1]),
// completes out[0..6] outside `gamma` and sets out[7] = gamma ^ out[0] ^ ... ^ out[6] so that
// `gamma + span(out)` places 0 strictly at the tail coset index 255!
std::array<uint8_t, 8> complete_basis8_tail_zero(const uint8_t* partial, int r, uint8_t gamma) noexcept;

// Complete `r` linearly independent trace-0 vectors (0 <= r <= 7) to a 7-dim basis of H_0.
std::array<uint8_t, 7> complete_h0_basis7(const uint8_t* partial, int r) noexcept;

struct LchGF8Context {
    int dim = 0;
    uint8_t gamma = 0;
    bool is_cantor = false;
    std::array<uint8_t, 8> basis{};
    std::array<uint8_t, 8> b{};          // b[j] = s_j(v_j)
    std::array<uint8_t, 8> b_inv{};
    std::array<uint8_t, 9> c{};          // c[j] = linear coeff s_j'(0) (c[0]=1, c[j+1]=b[j]*c[j])
    std::array<uint8_t, 8> c_bar{};      // c[j] / b[j]
    std::array<uint8_t, 8> s_t1{};       // coeff of t^1 in s_bar_j(t)
    std::array<uint8_t, 8> s_t2{};       // coeff of t^2 in s_bar_j(t)
    std::array<std::array<uint8_t, 8>, 8> sbar_basis{};  // sbar_basis[stage][k] = s_bar_stage(v_k)
    std::array<uint8_t, 8> sbar_gamma{};                 // s_bar_stage(gamma)
    std::array<uint8_t, 8> f4_omega{};   // kF4_W / kF4_W2 if (stage, stage+1) is F_4-decoupled, else 0
    std::array<uint8_t, 256> points{};   // point(idx) = gamma ^ XOR_{bit j} v_j
    std::array<uint8_t, 256> subsp_pts{};// subspace_point(idx) = XOR_{bit j} v_j
    std::array<std::array<uint8_t, 128>, 8> tw{};        // tw[stage][blk >> (stage+1)]
    std::array<std::array<uint8_t, 4>, 256> top_taylor{};// Xbar_q(t) mod t^4 for q=0..255

    void init(const uint8_t* v, int d, uint8_t g) noexcept;
    uint8_t eval_s(int stage, uint8_t x) const noexcept;
    uint8_t eval_s_bar(int stage, uint8_t x) const noexcept;
    uint8_t normalizer_p(uint32_t idx) const noexcept;
};

struct LchKernelOpts {
    std::array<StageRadix, 16> stage_radices{};
    uint8_t num_stage_radices = 0;
    uint8_t unroll_factor = 2;
    uint8_t prefetch_distance = 0;
    uint8_t fusion_depth = 3;
    bool use_nt_stores = false;
};

LchKernelOpts make_kernel_opts(const ScheduleConfig& sc, uint8_t fusion_depth = 3,
                               bool use_nt_stores = false) noexcept;

inline StageRadix desired_radix_for_stage(const LchKernelOpts& opts, int stage_top, int remaining) noexcept {
    if (opts.num_stage_radices > 0u) {
        const StageRadix r = opts.stage_radices[static_cast<size_t>(
            std::min<int>(stage_top, opts.num_stage_radices - 1))];
        if (r == StageRadix::Radix8 && remaining >= 3) return StageRadix::Radix8;
        if ((r == StageRadix::Radix4_DecoupledF4 || r == StageRadix::Radix4_Cantor) && remaining >= 2) {
            return r;
        }
        if (r == StageRadix::Radix2) return StageRadix::Radix2;
    }
    if (remaining >= 3) return StageRadix::Radix8;
    if (remaining >= 2) return StageRadix::Radix4_Cantor;
    return StageRadix::Radix2;
}

inline bool should_peel_r2_for_f4(const LchGF8Context& ctx, StageRadix rad, int s, int min_s = 0) noexcept {
    return (rad == StageRadix::Radix4_DecoupledF4 && s >= min_s + 2 &&
            ctx.f4_omega[static_cast<size_t>(s - 1)] == 0u &&
            ctx.f4_omega[static_cast<size_t>(s - 2)] != 0u);
}

// ============================================================================
// Spill-Free Pure-GF(2^8) AVX2+GFNI SIMD Primitives (Strictly <= 16 YMM)
// ============================================================================

// Pure-GF(2^8) Radix-2 forward/inverse loops (fastpaths for w==0, w==1, unroll 1/2/4)
void gf8_r2_fwd_loop(uint8_t* __restrict lo, uint8_t* __restrict hi, size_t nbytes,
                     uint8_t tw, uint8_t unroll, uint8_t prefetch_dist,
                     bool nt_store = false) noexcept;
void gf8_r2_inv_loop(uint8_t* __restrict lo, uint8_t* __restrict hi, size_t nbytes,
                     uint8_t tw, uint8_t unroll, uint8_t prefetch_dist,
                     bool nt_store = false) noexcept;

// Pure-GF(2^8) Standard Cantor Radix-4 forward/inverse (2x-unrolled, 13 YMM, 0 spills)
void gf8_r4_cantor_fwd_loop(uint8_t* base, size_t stride, size_t nbytes,
                            uint8_t w_hi, uint8_t w0, uint8_t w1,
                            uint8_t prefetch_dist) noexcept;
void gf8_r4_cantor_inv_loop(uint8_t* base, size_t stride, size_t nbytes,
                            uint8_t w_hi, uint8_t w0, uint8_t w1,
                            uint8_t prefetch_dist) noexcept;

// Pure-GF(2^8) Stage-Decoupled Depth-1 F_4-Endomorphism Radix-4 (1-mul fastpath for mu0 in {0,1})
void gf8_r4_decoupled_f4_fwd_loop(uint8_t* base, size_t stride, size_t nbytes,
                                  uint8_t mu0, uint8_t omega,
                                  uint8_t prefetch_dist) noexcept;
void gf8_r4_decoupled_f4_inv_loop(uint8_t* base, size_t stride, size_t nbytes,
                                  uint8_t mu0, uint8_t omega,
                                  uint8_t prefetch_dist) noexcept;

// Pure-GF(2^8) Spill-Free Radix-8 fused 3-stage butterfly (16 YMM max, 0 spills)
void gf8_r8_fwd_loop(uint8_t* base, size_t stride, size_t nbytes,
                     uint8_t w2, uint8_t w1_0, uint8_t w1_1,
                     uint8_t w0_0, uint8_t w0_1, uint8_t w0_2, uint8_t w0_3) noexcept;
void gf8_r8_inv_loop(uint8_t* base, size_t stride, size_t nbytes,
                     uint8_t w2, uint8_t w1_0, uint8_t w1_1,
                     uint8_t w0_0, uint8_t w0_1, uint8_t w0_2, uint8_t w0_3) noexcept;

// Complete recursive L1d/L2-fused Pure-GF(2^8) LCH FFT / IFFT on a contiguous slab
// of `size` rows (stride >= nbytes, nbytes % 32 == 0).
// Optional pruning: input_limit (only rows [0..input_limit) nonzero on forward),
//                   output_limit (only rows [0..output_limit) needed on forward).
void gf8_lch_fft_slab(const LchGF8Context& ctx, uint8_t* slab, size_t stride, size_t nbytes,
                      uint32_t shift, uint32_t size, const LchKernelOpts& opts,
                      uint32_t input_limit = 0, uint32_t output_limit = 0) noexcept;
void gf8_lch_ifft_slab(const LchGF8Context& ctx, uint8_t* slab, size_t stride, size_t nbytes,
                       uint32_t shift, uint32_t size, const LchKernelOpts& opts,
                       uint32_t input_limit = 0) noexcept;

// 1-pass register-accumulated Pure-GF(2^8) LCH formal derivative on `size` rows.
// Optional `extra_xor_src` (when non-null) fuses `dst[i] ^= extra_xor_src[i]` in the same write pass!
void gf8_lch_formal_deriv_slab(const LchGF8Context& ctx, uint8_t* __restrict dst,
                               const uint8_t* __restrict src, size_t stride, size_t nbytes,
                               uint32_t size, const uint8_t* __restrict extra_xor_src = nullptr) noexcept;

// ============================================================================
// Zero-Mul AVX2 Binomial Taylor & Monomial <-> Cantor Conversions
// ============================================================================

void taylor_expand_binomial_avx2(uint8_t* slab, size_t stride, size_t nbytes,
                                 size_t n, size_t shift_deg) noexcept;
void taylor_unexpand_binomial_avx2(uint8_t* slab, size_t stride, size_t nbytes,
                                   size_t n, size_t shift_deg) noexcept;

// Exact zero-mul Monomial <-> Cantor conversion for n in {4, 8, 16, 32, 64, 128, 256}.
// n=16 runs 100% register-resident in ymm0..ymm15 (32 vpxor, 0 intermediate loads/stores).
void monomial_to_cantor_gf256_avx2(uint8_t* slab, size_t stride, size_t nbytes, size_t n) noexcept;
void cantor_to_monomial_gf256_avx2(uint8_t* slab, size_t stride, size_t nbytes, size_t n) noexcept;

// ============================================================================
// Vector Scaling, XOR, Rem<->Point, Fold/Unfold, Planar GF(2^16) & GF(2^32) Ops
// ============================================================================

void gf8_xor_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t nbytes) noexcept;
void gf8_scale_avx2(uint8_t* dst, const uint8_t* src,
                    size_t nbytes, uint8_t c) noexcept;
void gf8_xor_scale_acc_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src,
                            size_t nbytes, uint8_t c) noexcept;

// Variant 3B Rem <-> Point involution: lo[i] ^= a0_tilde * hi[i] (noop if a0_tilde == 0).
void v3b_rem_point_toggle_avx2(uint8_t* __restrict lo, const uint8_t* __restrict hi,
                               size_t nbytes, uint8_t a0_tilde) noexcept;

// Variant 3B batched column gather/scatter with monomial a_1^k scaling (breaks 256-way L1d aliasing!).
void v3b_gather_scale_256_avx2(uint8_t* __restrict c_buf,
                               const uint8_t* __restrict col_base,
                               size_t row_stride,
                               size_t plane_bytes,
                               const uint8_t* __restrict pow_tab_a1) noexcept;
void v3b_scatter_unscale_256_avx2(uint8_t* __restrict col_base,
                                  const uint8_t* __restrict c_buf,
                                  size_t row_stride,
                                  size_t plane_bytes,
                                  const uint8_t* __restrict inv_pow_tab_a1,
                                  uint8_t* __restrict opt_q1_acc = nullptr,
                                  uint8_t a1_inv = 0u) noexcept;

// Variant 3B fused 1-pass orbit ingress/egress (load/store + optional toggle + optional tower mul).
void v3b_load_orbit_gf16_avx2(uint8_t* __restrict dst_lo, uint8_t* __restrict dst_hi,
                              const uint8_t* __restrict src, size_t nbytes_plane,
                              bool wire_is_planar, uint8_t toggle_a0) noexcept;
void v3b_store_orbit_gf16_avx2(uint8_t* __restrict dst,
                               const uint8_t* __restrict src_lo, const uint8_t* __restrict src_hi,
                               size_t nbytes_plane, bool wire_is_planar,
                               uint8_t toggle_a0, bool use_nt_stores = false) noexcept;
void v3b_load_orbit_weighted_gf16_avx2(uint8_t* __restrict dst_lo, uint8_t* __restrict dst_hi,
                                       const uint8_t* __restrict src, size_t nbytes_plane,
                                       bool wire_is_planar, uint8_t toggle_a0,
                                       const TowerTwiddle& tw) noexcept;
void v3b_reveal_store_orbit_gf16_avx2(uint8_t* __restrict dst,
                                      const uint8_t* __restrict src_lo,
                                      const uint8_t* __restrict src_hi,
                                      size_t nbytes_plane, bool wire_is_planar,
                                      const TowerTwiddle& tw, uint8_t toggle_a0,
                                      bool use_nt_stores = false) noexcept;

// Fused 2-stage planar GF(2^16) Tower Radix-4 butterflies (50% less L1d traffic for Variant 3A!).
void tower_r4_fwd_planar_avx2(uint8_t* lo0, uint8_t* hi0,
                              uint8_t* lo1, uint8_t* hi1,
                              uint8_t* lo2, uint8_t* hi2,
                              uint8_t* lo3, uint8_t* hi3,
                              size_t nbytes,
                              const TowerTwiddle& tw_hi,
                              const TowerTwiddle& tw_0,
                              const TowerTwiddle& tw_1) noexcept;
void tower_r4_inv_planar_avx2(uint8_t* lo0, uint8_t* hi0,
                              uint8_t* lo1, uint8_t* hi1,
                              uint8_t* lo2, uint8_t* hi2,
                              uint8_t* lo3, uint8_t* hi3,
                              size_t nbytes,
                              const TowerTwiddle& tw_hi,
                              const TowerTwiddle& tw_0,
                              const TowerTwiddle& tw_1) noexcept;

// 32-lane VEX GFNI Hasse logarithmic derivative:
//   out_log_der[r] = XOR_{i=0..n_e-1} t_e[i] / (beta[r]^2 ^ t_e[i]*beta[r] ^ n_e[i]) for r=0..255.
void hasse_log_deriv_gfni(const uint8_t* __restrict beta_256,
                          const uint8_t* __restrict beta2_256,
                          const uint8_t* __restrict t_e,
                          const uint8_t* __restrict n_e,
                          size_t n_e_orb,
                          uint8_t* __restrict out_log_der_256) noexcept;

// 32-lane VEX GFNI Variant 3B Mode-A quadratic-factor locator + batch tower_inv!
// Evaluates exact Lambda_orb(x_p) (for surviving) and 1/Lambda_orb'(x_p) (for erased)
// across `n_orbits` (multiple of 32) orbits directly in GFNI without 65,536-pt FWHT!
void v3b_quadratic_locator_gfni(const uint8_t* __restrict orb_xlo,
                                const uint8_t* __restrict orb_xhi,
                                const uint8_t* __restrict orb_x2lo,
                                const uint8_t* __restrict orb_x2hi,
                                const uint8_t* __restrict orb_a1,
                                uint32_t n_orbits,
                                const uint8_t* __restrict t_e,
                                const uint8_t* __restrict n_e,
                                size_t n_e_orb,
                                const uint8_t* __restrict active_erased,
                                bool has_punctured_zero_coset,
                                uint8_t alpha,
                                uint16_t* __restrict out_lam,
                                uint16_t* __restrict out_lam_d_inv) noexcept;

// Variant 3A 1-mul Frobenius fold / unfold:
//   fold:   out_lo = in_a ^ m0 * in_b,   out_hi = in_b
//   unfold: out_a  = in_lo ^ m0 * in_hi, out_b  = in_hi
void frob_fold_1mul_avx2(uint8_t* __restrict out_lo, uint8_t* __restrict out_hi,
                         const uint8_t* __restrict in_a, const uint8_t* __restrict in_b,
                         size_t nbytes, uint8_t m0) noexcept;
void frob_unfold_1mul_avx2(uint8_t* __restrict out_a, uint8_t* __restrict out_b,
                           const uint8_t* __restrict in_lo, const uint8_t* __restrict in_hi,
                           size_t nbytes, uint8_t m0) noexcept;

// Planar GF(2^16) constant twiddle multiply (safe in-place: dst == src) and LCH butterflies
void tower_mul_planar_const_avx2(uint8_t* dst_lo, uint8_t* dst_hi,
                                 const uint8_t* src_lo, const uint8_t* src_hi,
                                 size_t nbytes, const TowerTwiddle& tw) noexcept;
void tower_butterfly_fwd_planar_avx2(uint8_t* __restrict x_lo, uint8_t* __restrict x_hi,
                                     uint8_t* __restrict y_lo, uint8_t* __restrict y_hi,
                                     size_t nbytes, const TowerTwiddle& tw) noexcept;
void tower_butterfly_inv_planar_avx2(uint8_t* __restrict x_lo, uint8_t* __restrict x_hi,
                                     uint8_t* __restrict y_lo, uint8_t* __restrict y_hi,
                                     size_t nbytes, const TowerTwiddle& tw) noexcept;

// Planar <-> Interleaved 64B wire conversion for GF(2^16) (2-byte symbols)
void load_shard_gf16_planar_avx2(uint8_t* __restrict dst_lo, uint8_t* __restrict dst_hi,
                                 const uint8_t* __restrict src, size_t nbytes_plane,
                                 bool wire_is_planar) noexcept;
void store_shard_gf16_planar_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src_lo,
                                  const uint8_t* __restrict src_hi, size_t nbytes_plane,
                                  bool wire_is_planar, bool use_nt_stores = false) noexcept;

// Planar <-> Interleaved 128B wire conversion for GF(2^32) (4-byte symbols)
// Each plane has `nbytes_plane` bytes (multiple of 32B); total shard slice = 4 * nbytes_plane.
// Also supports a 64B tail (nbytes_plane == 16) safely via zero-padded 32B buffer!
void load_shard_gf32_planar_avx2(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                 uint8_t* __restrict p2, uint8_t* __restrict p3,
                                 const uint8_t* __restrict src, size_t shard_slice_bytes,
                                 bool wire_is_planar) noexcept;
void store_shard_gf32_planar_avx2(uint8_t* __restrict dst,
                                  const uint8_t* __restrict p0, const uint8_t* __restrict p1,
                                  const uint8_t* __restrict p2, const uint8_t* __restrict p3,
                                  size_t shard_slice_bytes, bool wire_is_planar,
                                  bool use_nt_stores = false) noexcept;

// Planar GF(2^32) constant multiply (safe in-place): (dst0..3) = (src0..3) * w in GF(2^32)
void gf32_mul_planar_const_avx2(uint8_t* d0, uint8_t* d1,
                                uint8_t* d2, uint8_t* d3,
                                const uint8_t* s0, const uint8_t* s1,
                                const uint8_t* s2, const uint8_t* s3,
                                size_t nbytes_plane, uint32_t w,
                                uint8_t alpha, uint16_t beta) noexcept;

// Variant 4B exact leaf conversion (4 planes: A0, A1, B0, B1 <-> L0_lo, L0_hi, L1_lo, L1_hi)
void v4b_rem_to_point_avx2(uint8_t* __restrict p0, uint8_t* __restrict p1,
                           uint8_t* __restrict p2, uint8_t* __restrict p3,
                           size_t nbytes_plane, uint8_t y0_star,
                           const TowerTwiddle& tw_a01) noexcept;
void v4b_point_to_rem_avx2(uint8_t* __restrict p0, uint8_t* __restrict p1,
                           uint8_t* __restrict p2, uint8_t* __restrict p3,
                           size_t nbytes_plane, uint8_t y0_star,
                           const TowerTwiddle& tw_a01) noexcept;

// ============================================================================
// Active-Parent & Full-Field FWHT Locator Evaluator over GF(2^16) (mod 65535)
// ============================================================================

struct FwhtGF16Table {
    uint8_t alpha = kDefaultTowerAlpha;
    std::array<uint16_t, 65536> exp_val{};      // exp_val[i] = g^i (exp_val[65535] = 1)
    std::array<uint16_t, 65536> log_val{};      // log_val[x] = log_g(x) (log_val[0] = 0)
    std::array<uint16_t, 65536> fwht_kernel{};  // FWHT(log_val) mod 65535
};

// Thread-safe immutable cache keyed by valid tower alpha (Tr(alpha) == 1).
std::shared_ptr<const FwhtGF16Table> get_fwht_gf16_table(uint8_t alpha);

// In-place Walsh-Hadamard transform mod 65535 on length `n` (power of 2, n <= 65536).
void fwht_mod65535(uint32_t* arr, uint32_t n) noexcept;

// Evaluate prod_{u in erased_pts, u != x} (x ^ u) for ALL x in 0..65535 using caller scratch
// `scratch_u32` (length >= 65536) and output `out_u16` (length >= 65536). Zero heap allocs!
void fwht_locator_all_values_gf16(const FwhtGF16Table& tab,
                                  const uint16_t* erased_pts, size_t num_erased,
                                  uint32_t* scratch_u32, uint16_t* out_u16) noexcept;

// Same as fwht_locator_all_values_gf16, but outputs discrete logs mod 65535 into `out_log_u16`
// (length >= 65536; may alias `scratch_u32`), avoiding 65,536 random exp_val lookups when
// callers only query a subset of points or combine logs before a single exp_val lookup!
void fwht_locator_logs_all_gf16(const FwhtGF16Table& tab,
                                const uint16_t* erased_pts, size_t num_erased,
                                uint16_t* out_log_u16) noexcept;

// Evaluate prod_{e in erased_idx, e != i} (omega_i ^ omega_e) on an active parent of size
// n_pts = 2^m (m <= 16) using precomputed `log_by_idx[0..n_pts-1]` and `kernel[0..n_pts-1]`.
void fwht_locator_active_parent_gf16(const FwhtGF16Table& tab,
                                     const uint16_t* log_by_idx,
                                     const uint16_t* kernel_scaled,
                                     uint32_t n_pts,
                                     const uint32_t* erased_idx, size_t num_erased,
                                     uint32_t* scratch_u32, uint16_t* out_u16) noexcept;

}  // namespace fafft::r2a
