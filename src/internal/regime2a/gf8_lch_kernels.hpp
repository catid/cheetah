#pragma once

// Baseline-ISA orchestration header for Regime 2A (Frobenius-Folded ARS + FAFFT).
// Contains ZERO SIMD intrinsics; all vector kernels dispatch through R2AKernelTable.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "fafft/codec_api.hpp"
#include "fafft/gf256.hpp"
#include "fafft/gf65536_tower.hpp"
#include "fafft/topology.hpp"
#include "r2a_kernel_table.hpp"

namespace fafft::r2a {

// ============================================================================
// Common Utility Helpers
// ============================================================================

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
// Pure-GF(2^8) Basis & LCH Context Helpers (Baseline ISA, r2a_math.cpp)
// ============================================================================

inline constexpr std::array<uint8_t, 8> kCanonicalCantorBasis8 = {
    0x01, 0xBC, 0x5C, 0x0C, 0xAE, 0x5A, 0x0E, 0x84
};

bool gf256_solve_artin_schreier(uint8_t rhs, uint8_t& r0, uint8_t& r1) noexcept;
std::array<uint8_t, 8> make_cantor_basis8(uint8_t root_bits = 0) noexcept;
int f2_rank_u8(const uint8_t* vecs, int n) noexcept;
std::array<uint8_t, 8> complete_basis8(const uint8_t* partial, int r) noexcept;
std::array<uint8_t, 8> complete_basis8_tail_zero(const uint8_t* partial, int r, uint8_t gamma) noexcept;
std::array<uint8_t, 7> complete_h0_basis7(const uint8_t* partial, int r) noexcept;

LchKernelOpts make_kernel_opts(const ScheduleConfig& sc, uint8_t fusion_depth = 3,
                               bool use_nt_stores = false) noexcept;

inline StageRadix desired_radix_for_stage(const LchKernelOpts& opts, int stage_top, int remaining) noexcept {
    return static_cast<StageRadix>(desired_radix_u8(opts, stage_top, remaining));
}

inline bool should_peel_r2_for_f4(const LchGF8Context& ctx, StageRadix rad, int s, int min_s = 0) noexcept {
    return should_peel_r2_for_f4_u8(ctx, static_cast<uint8_t>(rad), s, min_s);
}

// Thread-safe immutable FWHT table cache keyed by valid tower alpha (Tr(alpha) == 1).
std::shared_ptr<const FwhtGF16Table> get_fwht_gf16_table(uint8_t alpha);

// Portable scalar FWHT mod 65535 (used for one-time table construction & scalar fallback).
void fwht_mod65535_scalar(uint32_t* arr, uint32_t n) noexcept;

// Baseline-ISA forwarding mixin inherited by Variant 3A / 3B / 4B Impl structs.
// Routes every vector kernel call through `kt` with original default arguments.
struct R2ADispatch {
    const R2AKernelTable* kt = nullptr;

    inline void sfence() const noexcept {
        if (kt && kt->sfence) kt->sfence();
    }

    inline void gf8_r2_fwd_loop(uint8_t* lo, uint8_t* hi, size_t nbytes,
                                uint8_t tw, uint8_t unroll, uint8_t prefetch_dist,
                                bool nt_store = false) const noexcept {
        kt->gf8_r2_fwd_loop(lo, hi, nbytes, tw, unroll, prefetch_dist, nt_store);
    }
    inline void gf8_r2_inv_loop(uint8_t* lo, uint8_t* hi, size_t nbytes,
                                uint8_t tw, uint8_t unroll, uint8_t prefetch_dist,
                                bool nt_store = false) const noexcept {
        kt->gf8_r2_inv_loop(lo, hi, nbytes, tw, unroll, prefetch_dist, nt_store);
    }
    inline void gf8_r4_cantor_fwd_loop(uint8_t* base, size_t stride, size_t nbytes,
                                       uint8_t w_hi, uint8_t w0, uint8_t w1,
                                       uint8_t prefetch_dist) const noexcept {
        kt->gf8_r4_cantor_fwd_loop(base, stride, nbytes, w_hi, w0, w1, prefetch_dist);
    }
    inline void gf8_r4_cantor_inv_loop(uint8_t* base, size_t stride, size_t nbytes,
                                       uint8_t w_hi, uint8_t w0, uint8_t w1,
                                       uint8_t prefetch_dist) const noexcept {
        kt->gf8_r4_cantor_inv_loop(base, stride, nbytes, w_hi, w0, w1, prefetch_dist);
    }
    inline void gf8_r4_decoupled_f4_fwd_loop(uint8_t* base, size_t stride, size_t nbytes,
                                             uint8_t mu0, uint8_t omega,
                                             uint8_t prefetch_dist) const noexcept {
        kt->gf8_r4_decoupled_f4_fwd_loop(base, stride, nbytes, mu0, omega, prefetch_dist);
    }
    inline void gf8_r4_decoupled_f4_inv_loop(uint8_t* base, size_t stride, size_t nbytes,
                                             uint8_t mu0, uint8_t omega,
                                             uint8_t prefetch_dist) const noexcept {
        kt->gf8_r4_decoupled_f4_inv_loop(base, stride, nbytes, mu0, omega, prefetch_dist);
    }
    inline void gf8_r8_fwd_loop(uint8_t* base, size_t stride, size_t nbytes,
                                uint8_t w2, uint8_t w1_0, uint8_t w1_1,
                                uint8_t w0_0, uint8_t w0_1, uint8_t w0_2, uint8_t w0_3) const noexcept {
        kt->gf8_r8_fwd_loop(base, stride, nbytes, w2, w1_0, w1_1, w0_0, w0_1, w0_2, w0_3);
    }
    inline void gf8_r8_inv_loop(uint8_t* base, size_t stride, size_t nbytes,
                                uint8_t w2, uint8_t w1_0, uint8_t w1_1,
                                uint8_t w0_0, uint8_t w0_1, uint8_t w0_2, uint8_t w0_3) const noexcept {
        kt->gf8_r8_inv_loop(base, stride, nbytes, w2, w1_0, w1_1, w0_0, w0_1, w0_2, w0_3);
    }
    inline void gf8_lch_fft_slab(const LchGF8Context& ctx, uint8_t* slab, size_t stride, size_t nbytes,
                                 uint32_t shift, uint32_t size, const LchKernelOpts& opts,
                                 uint32_t input_limit = 0, uint32_t output_limit = 0) const noexcept {
        kt->gf8_lch_fft_slab(ctx, slab, stride, nbytes, shift, size, opts, input_limit, output_limit);
    }
    inline void gf8_lch_ifft_slab(const LchGF8Context& ctx, uint8_t* slab, size_t stride, size_t nbytes,
                                  uint32_t shift, uint32_t size, const LchKernelOpts& opts,
                                  uint32_t input_limit = 0) const noexcept {
        kt->gf8_lch_ifft_slab(ctx, slab, stride, nbytes, shift, size, opts, input_limit);
    }
    inline void gf8_lch_formal_deriv_slab(const LchGF8Context& ctx, uint8_t* dst,
                                          const uint8_t* src, size_t stride, size_t nbytes,
                                          uint32_t size, const uint8_t* extra_xor_src = nullptr) const noexcept {
        kt->gf8_lch_formal_deriv_slab(ctx, dst, src, stride, nbytes, size, extra_xor_src);
    }
    inline void taylor_expand_binomial_avx2(uint8_t* slab, size_t stride, size_t nbytes,
                                            size_t n, size_t shift_deg) const noexcept {
        kt->taylor_expand_binomial(slab, stride, nbytes, n, shift_deg);
    }
    inline void taylor_unexpand_binomial_avx2(uint8_t* slab, size_t stride, size_t nbytes,
                                              size_t n, size_t shift_deg) const noexcept {
        kt->taylor_unexpand_binomial(slab, stride, nbytes, n, shift_deg);
    }
    inline void monomial_to_cantor_gf256_avx2(uint8_t* slab, size_t stride, size_t nbytes, size_t n) const noexcept {
        kt->monomial_to_cantor_gf256(slab, stride, nbytes, n);
    }
    inline void cantor_to_monomial_gf256_avx2(uint8_t* slab, size_t stride, size_t nbytes, size_t n) const noexcept {
        kt->cantor_to_monomial_gf256(slab, stride, nbytes, n);
    }
    inline void gf8_xor_avx2(uint8_t* dst, const uint8_t* src, size_t nbytes) const noexcept {
        kt->gf8_xor(dst, src, nbytes);
    }
    inline void gf8_scale_avx2(uint8_t* dst, const uint8_t* src, size_t nbytes, uint8_t c) const noexcept {
        kt->gf8_scale(dst, src, nbytes, c);
    }
    inline void gf8_xor_scale_acc_avx2(uint8_t* dst, const uint8_t* src, size_t nbytes, uint8_t c) const noexcept {
        kt->gf8_xor_scale_acc(dst, src, nbytes, c);
    }
    inline void v3b_rem_point_toggle_avx2(uint8_t* lo, const uint8_t* hi,
                                          size_t nbytes, uint8_t a0_tilde) const noexcept {
        kt->v3b_rem_point_toggle(lo, hi, nbytes, a0_tilde);
    }
    inline void v3b_gather_scale_256_avx2(uint8_t* c_buf, const uint8_t* col_base,
                                          size_t row_stride, size_t plane_bytes,
                                          const uint8_t* pow_tab_a1) const noexcept {
        kt->v3b_gather_scale_256(c_buf, col_base, row_stride, plane_bytes, pow_tab_a1);
    }
    inline void v3b_scatter_unscale_256_avx2(uint8_t* col_base, const uint8_t* c_buf,
                                             size_t row_stride, size_t plane_bytes,
                                             const uint8_t* inv_pow_tab_a1,
                                             uint8_t* opt_q1_acc = nullptr,
                                             uint8_t a1_inv = 0u) const noexcept {
        kt->v3b_scatter_unscale_256(col_base, c_buf, row_stride, plane_bytes,
                                    inv_pow_tab_a1, opt_q1_acc, a1_inv);
    }
    inline void v3b_gather_scale_taylor16_256_avx2(uint8_t* c_buf, const uint8_t* col_base,
                                                   size_t row_stride, size_t plane_bytes,
                                                   const uint8_t* pow_tab_a1) const noexcept {
        if (kt->v3b_gather_scale_taylor16_256 != nullptr) {
            kt->v3b_gather_scale_taylor16_256(c_buf, col_base, row_stride, plane_bytes, pow_tab_a1);
        } else {
            kt->v3b_gather_scale_256(c_buf, col_base, row_stride, plane_bytes, pow_tab_a1);
            kt->taylor_expand_binomial(c_buf, plane_bytes, plane_bytes, 256u, 16u);
        }
    }
    inline void v3b_taylor16_unexpand_scatter_unscale_256_avx2(uint8_t* col_base, uint8_t* c_buf,
                                                               size_t row_stride, size_t plane_bytes,
                                                               const uint8_t* inv_pow_tab_a1,
                                                               uint8_t* opt_q1_acc = nullptr,
                                                               uint8_t a1_inv = 0u) const noexcept {
        if (kt->v3b_taylor16_unexpand_scatter_unscale_256 != nullptr) {
            kt->v3b_taylor16_unexpand_scatter_unscale_256(col_base, c_buf, row_stride, plane_bytes,
                                                          inv_pow_tab_a1, opt_q1_acc, a1_inv);
        } else {
            kt->taylor_unexpand_binomial(c_buf, plane_bytes, plane_bytes, 256u, 16u);
            kt->v3b_scatter_unscale_256(col_base, c_buf, row_stride, plane_bytes,
                                        inv_pow_tab_a1, opt_q1_acc, a1_inv);
        }
    }
    inline void m2c_16x16_grid_256_avx2(uint8_t* slab, size_t stride, size_t nbytes) const noexcept {
        if (kt->m2c_16x16_grid_256 != nullptr) {
            kt->m2c_16x16_grid_256(slab, stride, nbytes);
        } else {
            for (size_t j = 0u; j < 16u; ++j) {
                kt->monomial_to_cantor_gf256(slab + (16u * j) * stride, stride, nbytes, 16u);
            }
            for (size_t k = 0u; k < 16u; ++k) {
                kt->monomial_to_cantor_gf256(slab + k * stride, 16u * stride, nbytes, 16u);
            }
        }
    }
    inline void c2m_16x16_grid_256_avx2(uint8_t* slab, size_t stride, size_t nbytes) const noexcept {
        if (kt->c2m_16x16_grid_256 != nullptr) {
            kt->c2m_16x16_grid_256(slab, stride, nbytes);
        } else {
            for (size_t k = 0u; k < 16u; ++k) {
                kt->cantor_to_monomial_gf256(slab + k * stride, 16u * stride, nbytes, 16u);
            }
            for (size_t j = 0u; j < 16u; ++j) {
                kt->cantor_to_monomial_gf256(slab + (16u * j) * stride, stride, nbytes, 16u);
            }
        }
    }
    inline void v3b_gather_scale_m2c_256_avx2(uint8_t* c_buf, const uint8_t* col_base,
                                              size_t row_stride, size_t plane_bytes,
                                              const uint8_t* pow_tab_a1) const noexcept {
        if (kt->v3b_gather_scale_taylor16_256 != nullptr) {
            kt->v3b_gather_scale_taylor16_256(c_buf, col_base, row_stride, plane_bytes, pow_tab_a1);
            m2c_16x16_grid_256_avx2(c_buf, plane_bytes, plane_bytes);
        } else {
            kt->v3b_gather_scale_256(c_buf, col_base, row_stride, plane_bytes, pow_tab_a1);
            kt->monomial_to_cantor_gf256(c_buf, plane_bytes, plane_bytes, 256u);
        }
    }
    inline void v3b_c2m_scatter_unscale_256_avx2(uint8_t* col_base, uint8_t* c_buf,
                                                 size_t row_stride, size_t plane_bytes,
                                                 const uint8_t* inv_pow_tab_a1,
                                                 uint8_t* opt_q1_acc = nullptr,
                                                 uint8_t a1_inv = 0u) const noexcept {
        if (kt->v3b_taylor16_unexpand_scatter_unscale_256 != nullptr) {
            c2m_16x16_grid_256_avx2(c_buf, plane_bytes, plane_bytes);
            kt->v3b_taylor16_unexpand_scatter_unscale_256(col_base, c_buf, row_stride, plane_bytes,
                                                          inv_pow_tab_a1, opt_q1_acc, a1_inv);
        } else {
            kt->cantor_to_monomial_gf256(c_buf, plane_bytes, plane_bytes, 256u);
            kt->v3b_scatter_unscale_256(col_base, c_buf, row_stride, plane_bytes,
                                        inv_pow_tab_a1, opt_q1_acc, a1_inv);
        }
    }
    inline void v3b_load_orbit_gf16_avx2(uint8_t* dst_lo, uint8_t* dst_hi,
                                         const uint8_t* src, size_t nbytes_plane,
                                         bool wire_is_planar, uint8_t toggle_a0) const noexcept {
        kt->v3b_load_orbit_gf16(dst_lo, dst_hi, src, nbytes_plane, wire_is_planar, toggle_a0);
    }
    inline void v3b_store_orbit_gf16_avx2(uint8_t* dst,
                                          const uint8_t* src_lo, const uint8_t* src_hi,
                                          size_t nbytes_plane, bool wire_is_planar,
                                          uint8_t toggle_a0, bool use_nt_stores = false) const noexcept {
        kt->v3b_store_orbit_gf16(dst, src_lo, src_hi, nbytes_plane, wire_is_planar,
                                 toggle_a0, use_nt_stores);
    }
    inline void v3b_load_orbit_weighted_gf16_avx2(uint8_t* dst_lo, uint8_t* dst_hi,
                                                  const uint8_t* src, size_t nbytes_plane,
                                                  bool wire_is_planar, uint8_t toggle_a0,
                                                  const TowerTwiddle& tw) const noexcept {
        kt->v3b_load_orbit_weighted_gf16(dst_lo, dst_hi, src, nbytes_plane, wire_is_planar,
                                         toggle_a0, tw);
    }
    inline void v3b_reveal_store_orbit_gf16_avx2(uint8_t* dst,
                                                 const uint8_t* src_lo, const uint8_t* src_hi,
                                                 size_t nbytes_plane, bool wire_is_planar,
                                                 const TowerTwiddle& tw, uint8_t toggle_a0,
                                                 bool use_nt_stores = false) const noexcept {
        kt->v3b_reveal_store_orbit_gf16(dst, src_lo, src_hi, nbytes_plane, wire_is_planar,
                                        tw, toggle_a0, use_nt_stores);
    }
    inline void tower_r4_fwd_planar_avx2(uint8_t* lo0, uint8_t* hi0,
                                         uint8_t* lo1, uint8_t* hi1,
                                         uint8_t* lo2, uint8_t* hi2,
                                         uint8_t* lo3, uint8_t* hi3,
                                         size_t nbytes,
                                         const TowerTwiddle& tw_hi,
                                         const TowerTwiddle& tw_0,
                                         const TowerTwiddle& tw_1) const noexcept {
        kt->tower_r4_fwd_planar(lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3, nbytes, tw_hi, tw_0, tw_1);
    }
    inline void tower_r4_inv_planar_avx2(uint8_t* lo0, uint8_t* hi0,
                                         uint8_t* lo1, uint8_t* hi1,
                                         uint8_t* lo2, uint8_t* hi2,
                                         uint8_t* lo3, uint8_t* hi3,
                                         size_t nbytes,
                                         const TowerTwiddle& tw_hi,
                                         const TowerTwiddle& tw_0,
                                         const TowerTwiddle& tw_1) const noexcept {
        kt->tower_r4_inv_planar(lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3, nbytes, tw_hi, tw_0, tw_1);
    }
    inline void hasse_log_deriv_gfni(const uint8_t* beta_256, const uint8_t* beta2_256,
                                     const uint8_t* t_e, const uint8_t* n_e,
                                     size_t n_e_orb, uint8_t* out_log_der_256) const noexcept {
        kt->hasse_log_deriv(beta_256, beta2_256, t_e, n_e, n_e_orb, out_log_der_256);
    }
    inline void v3b_quadratic_locator_gfni(const uint8_t* orb_xlo, const uint8_t* orb_xhi,
                                           const uint8_t* orb_x2lo, const uint8_t* orb_x2hi,
                                           const uint8_t* orb_a1, uint32_t n_orbits,
                                           const uint8_t* t_e, const uint8_t* n_e,
                                           size_t n_e_orb, const uint8_t* active_erased,
                                           bool has_punctured_zero_coset, uint8_t alpha,
                                           uint16_t* out_lam, uint16_t* out_lam_d_inv) const noexcept {
        kt->v3b_quadratic_locator(orb_xlo, orb_xhi, orb_x2lo, orb_x2hi, orb_a1, n_orbits,
                                  t_e, n_e, n_e_orb, active_erased, has_punctured_zero_coset,
                                  alpha, out_lam, out_lam_d_inv);
    }
    inline void frob_fold_1mul_avx2(uint8_t* out_lo, uint8_t* out_hi,
                                    const uint8_t* in_a, const uint8_t* in_b,
                                    size_t nbytes, uint8_t m0) const noexcept {
        kt->frob_fold_1mul(out_lo, out_hi, in_a, in_b, nbytes, m0);
    }
    inline void frob_unfold_1mul_avx2(uint8_t* out_a, uint8_t* out_b,
                                      const uint8_t* in_lo, const uint8_t* in_hi,
                                      size_t nbytes, uint8_t m0) const noexcept {
        kt->frob_unfold_1mul(out_a, out_b, in_lo, in_hi, nbytes, m0);
    }
    inline void tower_mul_planar_const_avx2(uint8_t* dst_lo, uint8_t* dst_hi,
                                            const uint8_t* src_lo, const uint8_t* src_hi,
                                            size_t nbytes, const TowerTwiddle& tw) const noexcept {
        kt->tower_mul_planar_const(dst_lo, dst_hi, src_lo, src_hi, nbytes, tw);
    }
    inline void tower_butterfly_fwd_planar_avx2(uint8_t* x_lo, uint8_t* x_hi,
                                                uint8_t* y_lo, uint8_t* y_hi,
                                                size_t nbytes, const TowerTwiddle& tw) const noexcept {
        kt->tower_butterfly_fwd_planar(x_lo, x_hi, y_lo, y_hi, nbytes, tw);
    }
    inline void tower_butterfly_inv_planar_avx2(uint8_t* x_lo, uint8_t* x_hi,
                                                uint8_t* y_lo, uint8_t* y_hi,
                                                size_t nbytes, const TowerTwiddle& tw) const noexcept {
        kt->tower_butterfly_inv_planar(x_lo, x_hi, y_lo, y_hi, nbytes, tw);
    }
    inline void load_shard_gf16_planar_avx2(uint8_t* dst_lo, uint8_t* dst_hi,
                                            const uint8_t* src, size_t nbytes_plane,
                                            bool wire_is_planar) const noexcept {
        kt->load_shard_gf16_planar(dst_lo, dst_hi, src, nbytes_plane, wire_is_planar);
    }
    inline void store_shard_gf16_planar_avx2(uint8_t* dst,
                                             const uint8_t* src_lo, const uint8_t* src_hi,
                                             size_t nbytes_plane, bool wire_is_planar,
                                             bool use_nt_stores = false) const noexcept {
        kt->store_shard_gf16_planar(dst, src_lo, src_hi, nbytes_plane, wire_is_planar, use_nt_stores);
    }
    inline void load_shard_gf32_planar_avx2(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                            const uint8_t* src, size_t shard_slice_bytes,
                                            bool wire_is_planar) const noexcept {
        kt->load_shard_gf32_planar(p0, p1, p2, p3, src, shard_slice_bytes, wire_is_planar);
    }
    inline void store_shard_gf32_planar_avx2(uint8_t* dst,
                                             const uint8_t* p0, const uint8_t* p1,
                                             const uint8_t* p2, const uint8_t* p3,
                                             size_t shard_slice_bytes, bool wire_is_planar,
                                             bool use_nt_stores = false) const noexcept {
        kt->store_shard_gf32_planar(dst, p0, p1, p2, p3, shard_slice_bytes, wire_is_planar, use_nt_stores);
    }
    inline void gf32_mul_planar_const_avx2(uint8_t* d0, uint8_t* d1, uint8_t* d2, uint8_t* d3,
                                           const uint8_t* s0, const uint8_t* s1,
                                           const uint8_t* s2, const uint8_t* s3,
                                           size_t nbytes_plane, uint32_t w,
                                           uint8_t alpha, uint16_t beta) const noexcept {
        kt->gf32_mul_planar_const(d0, d1, d2, d3, s0, s1, s2, s3, nbytes_plane, w, alpha, beta);
    }
    inline void v4b_rem_to_point_avx2(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                      size_t nbytes_plane, uint8_t y0_star,
                                      const TowerTwiddle& tw_a01) const noexcept {
        kt->v4b_rem_to_point(p0, p1, p2, p3, nbytes_plane, y0_star, tw_a01);
    }
    inline void v4b_point_to_rem_avx2(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                      size_t nbytes_plane, uint8_t y0_star,
                                      const TowerTwiddle& tw_a01) const noexcept {
        kt->v4b_point_to_rem(p0, p1, p2, p3, nbytes_plane, y0_star, tw_a01);
    }
    inline void fwht_mod65535(uint32_t* arr, uint32_t n, uint16_t* tmp_u16) const noexcept {
        kt->fwht_mod65535(arr, n, tmp_u16);
    }
    inline void fwht_locator_all_values_gf16(const FwhtGF16Table& tab,
                                             const uint16_t* erased_pts, size_t num_erased,
                                             uint32_t* scratch_u32, uint16_t* out_u16) const noexcept {
        kt->fwht_locator_all_values_gf16(tab, erased_pts, num_erased, scratch_u32, out_u16);
    }
    inline void fwht_locator_logs_all_gf16(const FwhtGF16Table& tab,
                                           const uint16_t* erased_pts, size_t num_erased,
                                           uint16_t* out_log_u16) const noexcept {
        kt->fwht_locator_logs_all_gf16(tab, erased_pts, num_erased, out_log_u16);
    }
    inline void fwht_locator_active_parent_gf16(const FwhtGF16Table& tab,
                                                const uint16_t* log_by_idx,
                                                const uint16_t* kernel_scaled,
                                                uint32_t n_pts,
                                                const uint32_t* erased_idx, size_t num_erased,
                                                uint32_t* scratch_u32, uint16_t* out_u16) const noexcept {
        kt->fwht_locator_active_parent_gf16(tab, log_by_idx, kernel_scaled, n_pts,
                                            erased_idx, num_erased, scratch_u32, out_u16);
    }
};

}  // namespace fafft::r2a
