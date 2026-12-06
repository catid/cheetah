#pragma once

// Strictly pure-POD, zero-STL kernel table and context structures for Regime 2A
// (Frobenius-Folded ARS + FAFFT Variants 3A, 3B, 4B).
//
// Safe to include from per-file SIMD leaf translation units (AVX2+GFNI, AVX2,
// SSSE3, NEON, Scalar) WITHOUT dragging in <vector>, <array>, <memory>, <mutex>,
// or topology.hpp -> guarantees ZERO COMDAT symbol poisoning across baseline TUs!

#include <cstddef>
#include <cstdint>

#include "fafft/gf256.hpp"
#include "fafft/gf65536_tower.hpp"

namespace fafft::r2a {

// Pure-POD radix tag matching fafft::StageRadix numeric values.
enum : uint8_t {
    kR2ARadix2 = 0,
    kR2ARadix4_Cantor = 1,
    kR2ARadix4_DecoupledF4 = 2,
    kR2ARadix8 = 3,
    kR2ARadix16 = 4,
    kR2ADirectMatrix = 5,
};

struct LchGF8Context {
    int dim = 0;
    uint8_t gamma = 0;
    bool is_cantor = false;
    uint8_t basis[8]{};
    uint8_t b[8]{};               // b[j] = s_j(v_j)
    uint8_t b_inv[8]{};
    uint8_t c[9]{};               // c[j] = linear coeff s_j'(0) (c[0]=1, c[j+1]=b[j]*c[j])
    uint8_t c_bar[8]{};           // c[j] / b[j]
    uint8_t s_t1[8]{};            // coeff of t^1 in s_bar_j(t)
    uint8_t s_t2[8]{};            // coeff of t^2 in s_bar_j(t)
    uint8_t sbar_basis[8][8]{};   // sbar_basis[stage][k] = s_bar_stage(v_k)
    uint8_t sbar_gamma[8]{};      // s_bar_stage(gamma)
    uint8_t f4_omega[8]{};        // kF4_W / kF4_W2 if (stage, stage+1) is F_4-decoupled, else 0
    uint8_t points[256]{};        // point(idx) = gamma ^ XOR_{bit j} v_j
    uint8_t subsp_pts[256]{};     // subspace_point(idx) = XOR_{bit j} v_j
    uint8_t tw[8][128]{};         // tw[stage][blk >> (stage+1)]
    uint8_t top_taylor[256][4]{}; // Xbar_q(t) mod t^4 for q=0..255

    void init(const uint8_t* v, int d, uint8_t g) noexcept;
    uint8_t eval_s(int stage, uint8_t x) const noexcept;
    uint8_t eval_s_bar(int stage, uint8_t x) const noexcept;
    uint8_t normalizer_p(uint32_t idx) const noexcept;
};

struct LchKernelOpts {
    uint8_t stage_radices[16]{};  // values match fafft::StageRadix / kR2ARadix*
    uint8_t num_stage_radices = 0;
    uint8_t unroll_factor = 2;
    uint8_t prefetch_distance = 0;
    uint8_t fusion_depth = 3;
    bool use_nt_stores = false;
};

static inline uint8_t desired_radix_u8(const LchKernelOpts& opts, int stage_top, int remaining) noexcept {
    if (opts.num_stage_radices > 0u) {
        const int idx = (stage_top < static_cast<int>(opts.num_stage_radices) - 1)
                            ? stage_top
                            : static_cast<int>(opts.num_stage_radices) - 1;
        const uint8_t r = opts.stage_radices[idx];
        if (r == kR2ARadix8 && remaining >= 3) return kR2ARadix8;
        if ((r == kR2ARadix4_DecoupledF4 || r == kR2ARadix4_Cantor) && remaining >= 2) {
            return r;
        }
        if (r == kR2ARadix2) return kR2ARadix2;
    }
    if (remaining >= 3) return kR2ARadix8;
    if (remaining >= 2) return kR2ARadix4_Cantor;
    return kR2ARadix2;
}

static inline bool should_peel_r2_for_f4_u8(const LchGF8Context& ctx, uint8_t rad, int s, int min_s = 0) noexcept {
    return (rad == kR2ARadix4_DecoupledF4 && s >= min_s + 2 &&
            ctx.f4_omega[s - 1] == 0u &&
            ctx.f4_omega[s - 2] != 0u);
}

struct FwhtGF16Table {
    uint8_t alpha = kDefaultTowerAlpha;
    uint16_t exp_val[65536]{};     // exp_val[i] = g^i (exp_val[65535] = 1)
    uint16_t log_val[65536]{};     // log_val[x] = log_g(x) (log_val[0] = 0)
    uint16_t fwht_kernel[65536]{}; // FWHT(log_val) mod 65535
};

// Complete ISA-agnostic vector kernel dispatch table for FAFFT Variants 3A, 3B, 4B.
// Every backend (AVX2+GFNI, AVX2, SSSE3, NEON, Scalar) populates all entries with
// bit-exact implementations sharing the exact same wire format and memory contracts.
struct R2AKernelTable {
    const char* isa_name;

    void (*gf8_r2_fwd_loop)(uint8_t* __restrict lo, uint8_t* __restrict hi, size_t nbytes,
                            uint8_t tw, uint8_t unroll, uint8_t prefetch_dist,
                            bool nt_store) noexcept;
    void (*gf8_r2_inv_loop)(uint8_t* __restrict lo, uint8_t* __restrict hi, size_t nbytes,
                            uint8_t tw, uint8_t unroll, uint8_t prefetch_dist,
                            bool nt_store) noexcept;

    void (*gf8_r4_cantor_fwd_loop)(uint8_t* base, size_t stride, size_t nbytes,
                                   uint8_t w_hi, uint8_t w0, uint8_t w1,
                                   uint8_t prefetch_dist) noexcept;
    void (*gf8_r4_cantor_inv_loop)(uint8_t* base, size_t stride, size_t nbytes,
                                   uint8_t w_hi, uint8_t w0, uint8_t w1,
                                   uint8_t prefetch_dist) noexcept;

    void (*gf8_r4_decoupled_f4_fwd_loop)(uint8_t* base, size_t stride, size_t nbytes,
                                         uint8_t mu0, uint8_t omega,
                                         uint8_t prefetch_dist) noexcept;
    void (*gf8_r4_decoupled_f4_inv_loop)(uint8_t* base, size_t stride, size_t nbytes,
                                         uint8_t mu0, uint8_t omega,
                                         uint8_t prefetch_dist) noexcept;

    void (*gf8_r8_fwd_loop)(uint8_t* base, size_t stride, size_t nbytes,
                            uint8_t w2, uint8_t w1_0, uint8_t w1_1,
                            uint8_t w0_0, uint8_t w0_1, uint8_t w0_2, uint8_t w0_3) noexcept;
    void (*gf8_r8_inv_loop)(uint8_t* base, size_t stride, size_t nbytes,
                            uint8_t w2, uint8_t w1_0, uint8_t w1_1,
                            uint8_t w0_0, uint8_t w0_1, uint8_t w0_2, uint8_t w0_3) noexcept;

    void (*gf8_lch_fft_slab)(const LchGF8Context& ctx, uint8_t* slab, size_t stride, size_t nbytes,
                             uint32_t shift, uint32_t size, const LchKernelOpts& opts,
                             uint32_t input_limit, uint32_t output_limit) noexcept;
    void (*gf8_lch_ifft_slab)(const LchGF8Context& ctx, uint8_t* slab, size_t stride, size_t nbytes,
                              uint32_t shift, uint32_t size, const LchKernelOpts& opts,
                              uint32_t input_limit) noexcept;
    void (*gf8_lch_formal_deriv_slab)(const LchGF8Context& ctx, uint8_t* __restrict dst,
                                      const uint8_t* __restrict src, size_t stride, size_t nbytes,
                                      uint32_t size, const uint8_t* __restrict extra_xor_src) noexcept;

    void (*taylor_expand_binomial)(uint8_t* slab, size_t stride, size_t nbytes,
                                   size_t n, size_t shift_deg) noexcept;
    void (*taylor_unexpand_binomial)(uint8_t* slab, size_t stride, size_t nbytes,
                                     size_t n, size_t shift_deg) noexcept;
    void (*monomial_to_cantor_gf256)(uint8_t* slab, size_t stride, size_t nbytes, size_t n) noexcept;
    void (*cantor_to_monomial_gf256)(uint8_t* slab, size_t stride, size_t nbytes, size_t n) noexcept;

    void (*gf8_xor)(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t nbytes) noexcept;
    void (*gf8_scale)(uint8_t* dst, const uint8_t* src, size_t nbytes, uint8_t c) noexcept;
    void (*gf8_xor_scale_acc)(uint8_t* __restrict dst, const uint8_t* __restrict src,
                              size_t nbytes, uint8_t c) noexcept;

    void (*v3b_rem_point_toggle)(uint8_t* __restrict lo, const uint8_t* __restrict hi,
                                 size_t nbytes, uint8_t a0_tilde) noexcept;
    void (*v3b_gather_scale_256)(uint8_t* __restrict c_buf,
                                 const uint8_t* __restrict col_base,
                                 size_t row_stride,
                                 size_t plane_bytes,
                                 const uint8_t* __restrict pow_tab_a1) noexcept;
    void (*v3b_scatter_unscale_256)(uint8_t* __restrict col_base,
                                    const uint8_t* __restrict c_buf,
                                    size_t row_stride,
                                    size_t plane_bytes,
                                    const uint8_t* __restrict inv_pow_tab_a1,
                                    uint8_t* __restrict opt_q1_acc,
                                    uint8_t a1_inv) noexcept;
    void (*v3b_load_orbit_gf16)(uint8_t* __restrict dst_lo, uint8_t* __restrict dst_hi,
                                const uint8_t* __restrict src, size_t nbytes_plane,
                                bool wire_is_planar, uint8_t toggle_a0) noexcept;
    void (*v3b_store_orbit_gf16)(uint8_t* __restrict dst,
                                 const uint8_t* __restrict src_lo, const uint8_t* __restrict src_hi,
                                 size_t nbytes_plane, bool wire_is_planar,
                                 uint8_t toggle_a0, bool use_nt_stores) noexcept;
    void (*v3b_load_orbit_weighted_gf16)(uint8_t* __restrict dst_lo, uint8_t* __restrict dst_hi,
                                         const uint8_t* __restrict src, size_t nbytes_plane,
                                         bool wire_is_planar, uint8_t toggle_a0,
                                         const TowerTwiddle& tw) noexcept;
    void (*v3b_reveal_store_orbit_gf16)(uint8_t* __restrict dst,
                                        const uint8_t* __restrict src_lo,
                                        const uint8_t* __restrict src_hi,
                                        size_t nbytes_plane, bool wire_is_planar,
                                        const TowerTwiddle& tw, uint8_t toggle_a0,
                                        bool use_nt_stores) noexcept;

    void (*tower_r4_fwd_planar)(uint8_t* lo0, uint8_t* hi0,
                                uint8_t* lo1, uint8_t* hi1,
                                uint8_t* lo2, uint8_t* hi2,
                                uint8_t* lo3, uint8_t* hi3,
                                size_t nbytes,
                                const TowerTwiddle& tw_hi,
                                const TowerTwiddle& tw_0,
                                const TowerTwiddle& tw_1) noexcept;
    void (*tower_r4_inv_planar)(uint8_t* lo0, uint8_t* hi0,
                                uint8_t* lo1, uint8_t* hi1,
                                uint8_t* lo2, uint8_t* hi2,
                                uint8_t* lo3, uint8_t* hi3,
                                size_t nbytes,
                                const TowerTwiddle& tw_hi,
                                const TowerTwiddle& tw_0,
                                const TowerTwiddle& tw_1) noexcept;

    void (*hasse_log_deriv)(const uint8_t* __restrict beta_256,
                            const uint8_t* __restrict beta2_256,
                            const uint8_t* __restrict t_e,
                            const uint8_t* __restrict n_e,
                            size_t n_e_orb,
                            uint8_t* __restrict out_log_der_256) noexcept;
    void (*v3b_quadratic_locator)(const uint8_t* __restrict orb_xlo,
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

    void (*frob_fold_1mul)(uint8_t* __restrict out_lo, uint8_t* __restrict out_hi,
                           const uint8_t* __restrict in_a, const uint8_t* __restrict in_b,
                           size_t nbytes, uint8_t m0) noexcept;
    void (*frob_unfold_1mul)(uint8_t* __restrict out_a, uint8_t* __restrict out_b,
                             const uint8_t* __restrict in_lo, const uint8_t* __restrict in_hi,
                             size_t nbytes, uint8_t m0) noexcept;

    void (*tower_mul_planar_const)(uint8_t* dst_lo, uint8_t* dst_hi,
                                   const uint8_t* src_lo, const uint8_t* src_hi,
                                   size_t nbytes, const TowerTwiddle& tw) noexcept;
    void (*tower_butterfly_fwd_planar)(uint8_t* __restrict x_lo, uint8_t* __restrict x_hi,
                                       uint8_t* __restrict y_lo, uint8_t* __restrict y_hi,
                                       size_t nbytes, const TowerTwiddle& tw) noexcept;
    void (*tower_butterfly_inv_planar)(uint8_t* __restrict x_lo, uint8_t* __restrict x_hi,
                                       uint8_t* __restrict y_lo, uint8_t* __restrict y_hi,
                                       size_t nbytes, const TowerTwiddle& tw) noexcept;

    void (*load_shard_gf16_planar)(uint8_t* __restrict dst_lo, uint8_t* __restrict dst_hi,
                                   const uint8_t* __restrict src, size_t nbytes_plane,
                                   bool wire_is_planar) noexcept;
    void (*store_shard_gf16_planar)(uint8_t* __restrict dst,
                                    const uint8_t* __restrict src_lo,
                                    const uint8_t* __restrict src_hi,
                                    size_t nbytes_plane, bool wire_is_planar,
                                    bool use_nt_stores) noexcept;

    void (*load_shard_gf32_planar)(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                   uint8_t* __restrict p2, uint8_t* __restrict p3,
                                   const uint8_t* __restrict src, size_t shard_slice_bytes,
                                   bool wire_is_planar) noexcept;
    void (*store_shard_gf32_planar)(uint8_t* __restrict dst,
                                    const uint8_t* __restrict p0, const uint8_t* __restrict p1,
                                    const uint8_t* __restrict p2, const uint8_t* __restrict p3,
                                    size_t shard_slice_bytes, bool wire_is_planar,
                                    bool use_nt_stores) noexcept;

    void (*gf32_mul_planar_const)(uint8_t* d0, uint8_t* d1,
                                  uint8_t* d2, uint8_t* d3,
                                  const uint8_t* s0, const uint8_t* s1,
                                  const uint8_t* s2, const uint8_t* s3,
                                  size_t nbytes_plane, uint32_t w,
                                  uint8_t alpha, uint16_t beta) noexcept;

    void (*v4b_rem_to_point)(uint8_t* __restrict p0, uint8_t* __restrict p1,
                             uint8_t* __restrict p2, uint8_t* __restrict p3,
                             size_t nbytes_plane, uint8_t y0_star,
                             const TowerTwiddle& tw_a01) noexcept;
    void (*v4b_point_to_rem)(uint8_t* __restrict p0, uint8_t* __restrict p1,
                             uint8_t* __restrict p2, uint8_t* __restrict p3,
                             size_t nbytes_plane, uint8_t y0_star,
                             const TowerTwiddle& tw_a01) noexcept;

    void (*fwht_mod65535)(uint32_t* arr, uint32_t n, uint16_t* tmp_u16) noexcept;
    void (*fwht_locator_all_values_gf16)(const FwhtGF16Table& tab,
                                         const uint16_t* erased_pts, size_t num_erased,
                                         uint32_t* scratch_u32, uint16_t* out_u16) noexcept;
    void (*fwht_locator_logs_all_gf16)(const FwhtGF16Table& tab,
                                       const uint16_t* erased_pts, size_t num_erased,
                                       uint16_t* out_log_u16) noexcept;
    void (*fwht_locator_active_parent_gf16)(const FwhtGF16Table& tab,
                                            const uint16_t* log_by_idx,
                                            const uint16_t* kernel_scaled,
                                            uint32_t n_pts,
                                            const uint32_t* erased_idx, size_t num_erased,
                                            uint32_t* scratch_u32, uint16_t* out_u16) noexcept;

    void (*sfence)() noexcept;

    // Optional Stage-3 fused Variant 3B kernels (nullable; portable ISAs default to nullptr).
    void (*v3b_gather_scale_taylor16_256)(uint8_t* __restrict c_buf,
                                          const uint8_t* __restrict col_base,
                                          size_t row_stride,
                                          size_t plane_bytes,
                                          const uint8_t* __restrict pow_tab_a1) noexcept = nullptr;
    void (*v3b_taylor16_unexpand_scatter_unscale_256)(uint8_t* __restrict col_base,
                                                      uint8_t* __restrict c_buf,
                                                      size_t row_stride,
                                                      size_t plane_bytes,
                                                      const uint8_t* __restrict inv_pow_tab_a1,
                                                      uint8_t* __restrict opt_q1_acc,
                                                      uint8_t a1_inv) noexcept = nullptr;
    void (*m2c_16x16_grid_256)(uint8_t* slab, size_t stride, size_t nbytes) noexcept = nullptr;
    void (*c2m_16x16_grid_256)(uint8_t* slab, size_t stride, size_t nbytes) noexcept = nullptr;
};

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
const R2AKernelTable& r2a_kernels_avx2_gfni() noexcept;
#endif

// Default safe fallback resolved at runtime (AVX2+GFNI only if CPU supports it, else portable).
const R2AKernelTable& r2a_default_kernels() noexcept;

}  // namespace fafft::r2a
