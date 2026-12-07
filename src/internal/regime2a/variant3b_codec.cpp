#include "fafft/regime2a_frobenius_ars.hpp"
#include "gf8_lch_kernels.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "shard_ec/shard_ec_kernels.hpp"

namespace fafft {

using namespace r2a;

namespace {

struct V3bPtrSlice {
    const uint8_t* const* u8 = nullptr;
    const void* const* vp = nullptr;

    inline const uint8_t* get(uint32_t idx) const noexcept {
        return u8 ? u8[idx] : static_cast<const uint8_t*>(vp[idx]);
    }
};

struct V3bVerifyCtx {
    const shard_ec::ShardECKernelTable* sec = nullptr;
    std::atomic<uint32_t>* mismatch = nullptr;
};

inline uint32_t sec_isa_tier_from_r2a_name_3b(const char* name) noexcept {
    if (!name) return 1u;
    if (std::strcmp(name, "AVX2+GFNI") == 0 || std::strcmp(name, "AVX2_GFNI") == 0) return 4u;
    if (std::strcmp(name, "AVX2") == 0) return 3u;
    if (std::strcmp(name, "SSSE3") == 0) return 2u;
    if (std::strcmp(name, "NEON") == 0) return 5u;
    return 1u;
}

inline void team_sync(SpinBarrier* bar) noexcept {
    if (bar != nullptr) {
        bar->arrive_and_wait();
    }
}

bool is_valid_h0_cantor_basis(const std::array<uint32_t, 32>& bv) noexcept {
    if (bv[0] != 1u) return false;
    for (int k = 0; k < 7; ++k) {
        if (bv[static_cast<size_t>(k)] > 255u) return false;
        const uint8_t vk = static_cast<uint8_t>(bv[static_cast<size_t>(k)]);
        if (gf256_trace(vk) != 0u) return false;
        if (k > 0) {
            const uint8_t prev = static_cast<uint8_t>(bv[static_cast<size_t>(k - 1)]);
            if (static_cast<uint8_t>(gf256_square(vk) ^ vk) != prev) return false;
        }
    }
    return true;
}

// Exact Remainder-space multiplication twiddle over GF(2^8)[x] / (x^2 + x + y_tilde):
// Given w = w0 + w1*u in u-basis (u^2 + u = alpha) and x_j = a0_tilde + u (x_j^2 + x_j = y_tilde),
// w = (w0 ^ a0_tilde*w1) + w1*x_j. Since Tr(y_tilde) == 1, make_tower_twiddle(v0 + v1*x, y_tilde)
// computes (A + B*x_j) * w mod (x_j^2 + x_j + y_tilde) in 3 vgf2p8mulb with ZERO Rem<->Point toggles!
inline TowerTwiddle make_rem_twiddle(uint16_t w_u, uint8_t a0_t, uint8_t yt) noexcept {
    const uint8_t w0 = tower_lo(w_u);
    const uint8_t w1 = tower_hi(w_u);
    const uint8_t v0 = static_cast<uint8_t>(w0 ^ gf256_mul(a0_t, w1));
    return make_tower_twiddle(tower_pack(v0, w1), yt);
}

// Skew slab row stride by +64B whenever raw row size is a multiple of 1024B to
// break 256-way L1d set aliasing and Zen 5 4K-aliasing on column gather/scatter!
constexpr size_t slab_row_stride(uint32_t M_cnt, size_t plane_bytes) noexcept {
    const size_t raw = static_cast<size_t>(M_cnt) * plane_bytes;
    return (raw >= 1024u && (raw & 1023u) == 0u) ? (raw + 64u) : raw;
}

constexpr size_t slab_total_bytes(uint32_t M_cnt, size_t plane_bytes) noexcept {
    return align64_sz(static_cast<size_t>(256u) * slab_row_stride(M_cnt, plane_bytes));
}

// Per-thread scratch layout: 256 rows for in-place strided c_buf + 2 rows for Hasse tmp_lo/tmp_hi.
constexpr size_t kThreadScratchRows = 258u;

inline constexpr size_t v3b_mul_div_u32(size_t n, size_t b, uint32_t d) noexcept {
    if (d == 0u) return 0u;
    const size_t q = n / d;
    const size_t r = n % d;
    return q * b + static_cast<size_t>((static_cast<uint64_t>(r) * static_cast<uint64_t>(b)) / d);
}

inline constexpr bool v3b_slot_fits_one(size_t raw, size_t avail) noexcept {
    return raw != kWorkspaceOverflow && raw <= avail;
}

inline constexpr bool v3b_slot_aligned(size_t raw, size_t& out) noexcept {
    return raw != kWorkspaceOverflow && checked_align64_sz(raw, out);
}

inline constexpr bool v3b_slots_fit(uint32_t count, size_t s_sz, size_t avail) noexcept {
    size_t prod = 0u;
    return s_sz > 0u && checked_mul_sz(static_cast<size_t>(count), s_sz, prod) && prod <= avail;
}

}  // namespace

struct Regime2AVariant3BCodec::DecodePlan::Data {
    const Regime2AVariant3BCodec::Impl* owner = nullptr;
    std::vector<uint8_t> mask;
    uint32_t erased_cnt = 0;
    uint32_t erased_data_cnt = 0;
    bool is_modeB = false;

    // Mode A precomputed locator & coset masks
    std::vector<uint16_t> a_lam;
    std::vector<uint16_t> a_lam_d_inv;
    std::vector<uint8_t> a_is_erased;
    std::vector<uint8_t> a_is_virt;
    std::array<uint8_t, 256> a_coset_has_erased_all{};
    std::array<uint8_t, 256> a_coset_has_erased_data{};
    std::array<uint8_t, 256> a_coset_has_surv_virt{};

    // Mode B precomputed locator & coset masks
    std::vector<uint16_t> b_lam_orb_surv;
    std::vector<uint16_t> b_lam_orb_d_inv;
    std::vector<uint8_t> b_is_erased_orb;
    std::array<uint8_t, 256> b_coset_has_erased_all{};
    std::array<uint8_t, 256> b_coset_has_erased_data{};
    uint8_t b_lam_h0[256]{};
    uint8_t b_lam_h1[256]{};
    uint8_t b_lam_h2_inv[256]{};
    uint8_t b_lam_h3[256]{};
    uint8_t b_is_erased_hasse[256]{};
    bool b_need_orb_all = false;
    bool b_need_orb_data = false;
    bool b_need_hasse_all = false;
    bool b_need_hasse_data = false;
};

struct Regime2AVariant3BCodec::Impl : R2ADispatch {
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t M = 0;
    uint8_t alpha = kDefaultTowerAlpha;
    bool point_evaluated = false;
    bool wire_is_planar = true;
    bool use_nt_stores = false;
    LchKernelOpts kopts{};

    // Lower 128-pt Cantor chain on H_1 = alpha + H_0, and 256-pt Cantor chain on GF(2^8)
    std::array<uint8_t, 8> h256_basis{};
    LchGF8Context ctx_low128{};
    LchGF8Context ctx_h256{};
    std::array<uint8_t, 128> y_tilde{};
    std::array<uint8_t, 128> a0_tilde{};
    std::array<uint8_t, 256> beta_256{};
    std::array<uint8_t, 256> beta2_256{};

    // Upper 8-dim GF(2^8) chain for a_1 cosets
    std::array<uint8_t, 8> up_basis{};
    uint8_t up_gamma = 0;
    LchGF8Context ctx_up{};
    int zero_coset = -1;

    // Sparse top-Taylor table for Mode B Step 3 Q_m extraction
    struct SparseCoeff { uint16_t j; uint8_t c; };
    std::array<std::vector<SparseCoeff>, 4> up_top_taylor_sparse;

    // Precomputed a_1^k and a_1^{-k} tables
    std::array<std::array<uint8_t, 256>, 256> pow_tab{};
    std::array<std::array<uint8_t, 256>, 256> inv_pow_tab{};

    // Rate profile & parent geometry
    Regime2ARateProfile profile = Regime2ARateProfile::HighRate;
    uint16_t num_hasse = 0;
    bool hasse_mode = false;
    bool hasse_direct_high = false;
    uint32_t blk_M = 1;
    uint32_t n_par_M = 1;
    uint32_t blk_orbits = 128;
    uint32_t n_par_orbits = 128;
    uint32_t num_blocks = 1;
    int blk_dim_M = 0;
    int n_dim_M = 0;
    bool has_punctured_zero_coset = false;

    // Slot assignments
    std::vector<uint8_t> code_slot_is_hasse;
    std::vector<uint32_t> code_slot_idx;
    std::vector<int32_t> orbit_pos_to_shard;  // length n_par_orbits (-1 if not a code shard)
    std::array<int32_t, 256> hasse_r_to_shard{};
    std::vector<uint16_t> eval_points;        // N GF(2^16) points (hi==0 => Hasse beta_r)

    // Precomputed orbit evaluation points & planar GFNI locator tables (length n_par_orbits)
    std::vector<uint16_t> parent_orbit_pts;
    std::vector<uint8_t> orb_xlo;
    std::vector<uint8_t> orb_xhi;
    std::vector<uint8_t> orb_x2lo;
    std::vector<uint8_t> orb_x2hi;
    std::vector<uint8_t> orb_a1;
    std::vector<uint8_t> orb_norm;

    // Cached FWHT table & cached fallback encode plan (for MidRateFull / non-direct Mode B)
    std::shared_ptr<const FwhtGF16Table> fwht_tab;
    DecodePlan cached_enc_plan{};

    // Parallel tiling parameters
    uint32_t max_team_threads = 1;
    uint32_t hw_num_ccds = 1;
    uint32_t max_parallel_slots = 1;
    size_t max_plane_tile = 32;

    uint16_t orbit_point(uint32_t coset_idx, uint32_t leaf_j) const noexcept {
        const uint8_t a1 = ctx_up.points[coset_idx];
        const uint8_t a0 = gf256_mul(a1, a0_tilde[leaf_j]);
        return tower_pack(a0, a1);
    }

    // ------------------------------------------------------------------------
    // Cooperative Variant 3B Forward Block (Remainder output in c_buf!):
    //   coeffs_slab: 256 rows x M_cnt cols with skewed row_stride.
    //   Uses in-place strided c_buf (0 a_buf/b_buf memcpys!), batched
    //   v3b_gather_scale_256_avx2, output-pruned upper FFT, and per-coset skip!
    // ------------------------------------------------------------------------
    template <typename NeedCosetFn, typename EmitOrbitFn, typename EmitHasseFn>
    void forward_block_coop(uint8_t* coeffs_slab,
                            uint32_t blk_coset_shift,
                            uint32_t M_cnt,
                            size_t plane_bytes,
                            bool emit_zero_hasse,
                            uint8_t* team_scratch,
                            uint32_t tid,
                            uint32_t team_size,
                            SpinBarrier* bar,
                            NeedCosetFn&& need_coset,
                            EmitOrbitFn&& emit_orbit,
                            EmitHasseFn&& emit_hasse) const noexcept {
        // Compute highest needed coset for output pruning on upper M_cnt-pt LCH FFT
        uint32_t last_needed_m = 0u;
        for (uint32_t m = 0u; m < M_cnt; ++m) {
            const uint8_t a1 = ctx_up.points[blk_coset_shift + m];
            const bool want = (a1 == 0u) ? emit_zero_hasse : static_cast<bool>(need_coset(m));
            if (want) last_needed_m = m + 1u;
        }
        if (last_needed_m == 0u) return;

        const size_t row_stride = slab_row_stride(M_cnt, plane_bytes);
        const uint32_t up_out_lim = (last_needed_m <= (M_cnt >> 1))
            ? next_pow2_u32(last_needed_m) : 0u;

        // Step 1: Upper M_cnt-point pure-GF(2^8) LCH FFT on each of 256 rows (in-place!)
        if (M_cnt > 1u) {
            for (uint32_t k = tid; k < 256u; k += team_size) {
                uint8_t* row = coeffs_slab + static_cast<size_t>(k) * row_stride;
                gf8_lch_fft_slab(ctx_up, row, plane_bytes, plane_bytes,
                                 blk_coset_shift, M_cnt, kopts, 0u, up_out_lim);
            }
            team_sync(bar);
        }

        // Steps 2..5: Process each needed coset m in [0..last_needed_m) in L1d-private c_buf!
        uint8_t* c_buf = team_scratch + static_cast<size_t>(tid) * kThreadScratchRows * plane_bytes;

        for (uint32_t m = tid; m < last_needed_m; m += team_size) {
            const uint32_t coset = blk_coset_shift + m;
            const uint8_t a1 = ctx_up.points[coset];
            if (a1 == 0u) {
                if (emit_zero_hasse) {
                    const uint8_t* col_base = coeffs_slab + static_cast<size_t>(m) * plane_bytes;
                    for (uint32_t k = 0; k < 256u; ++k) {
                        std::memcpy(c_buf + static_cast<size_t>(k) * plane_bytes,
                                    col_base + static_cast<size_t>(k) * row_stride,
                                    plane_bytes);
                    }
                    monomial_to_cantor_gf256_avx2(c_buf, plane_bytes, plane_bytes, 256u);
                    gf8_lch_fft_slab(ctx_h256, c_buf, plane_bytes, plane_bytes, 0u, 256u, kopts);
                    for (uint32_t r = 0; r < 256u; ++r) {
                        emit_hasse(r, c_buf + static_cast<size_t>(r) * plane_bytes);
                    }
                }
                continue;
            }
            if (!need_coset(m)) continue;

            // Step 2+3: Fused Gather+Scale+Taylor_16 + 16x16 Monomial->Cantor (L1d-resident!)
            v3b_gather_scale_m2c_256_avx2(c_buf, coeffs_slab + static_cast<size_t>(m) * plane_bytes,
                                          row_stride, plane_bytes, pow_tab[a1].data());
            // Step 4: Paired 128-point Cantor LCH FFT on H_1 (A & B contiguous 2*plane_bytes!)
            gf8_lch_fft_slab(ctx_low128, c_buf, 2u * plane_bytes, 2u * plane_bytes, 0u, 128u, kopts);
            // Step 5: Emit Remainder (A(y~_j), B(y~_j)) directly from interleaved c_buf rows!
            const uint32_t base_pos = 128u * m;
            for (uint32_t j = 0; j < 128u; ++j) {
                const uint8_t* aj = c_buf + static_cast<size_t>(2u * j) * plane_bytes;
                emit_orbit(base_pos + j, aj, aj + plane_bytes);
            }
        }
        team_sync(bar);
    }

    // ------------------------------------------------------------------------
    // Cooperative Variant 3B Inverse Block (Remainder input into c_buf!):
    //   Uses in-place strided c_buf (0 a_buf/b_buf memcpys!), input-pruned
    //   128-pt & upper IFFTs, and batched v3b_scatter_unscale_256_avx2 (+ Q_1).
    // ------------------------------------------------------------------------
    template <typename LoadOrbitFn, typename LoadHasseFn>
    void inverse_block_coop(uint8_t* coeffs_slab,
                            uint32_t blk_coset_shift,
                            uint32_t M_cnt,
                            size_t plane_bytes,
                            bool load_zero_hasse,
                            uint8_t* team_scratch,
                            uint32_t tid,
                            uint32_t team_size,
                            SpinBarrier* bar,
                            LoadOrbitFn&& load_orbit,
                            LoadHasseFn&& load_hasse,
                            uint8_t* per_thread_q1_acc = nullptr,
                            uint32_t up_input_limit = 0u) const noexcept {
        const size_t row_stride = slab_row_stride(M_cnt, plane_bytes);
        uint8_t* c_buf = team_scratch + static_cast<size_t>(tid) * kThreadScratchRows * plane_bytes;
        uint8_t* my_q1 = (per_thread_q1_acc != nullptr)
            ? (per_thread_q1_acc + static_cast<size_t>(tid) * 256u * plane_bytes) : nullptr;
        const uint32_t active_M = (up_input_limit > 0u && up_input_limit < M_cnt) ? up_input_limit : M_cnt;

        for (uint32_t m = tid; m < M_cnt; m += team_size) {
            uint8_t* col_base = coeffs_slab + static_cast<size_t>(m) * plane_bytes;
            if (m >= active_M) {
                for (uint32_t k = 0; k < 256u; ++k) {
                    std::memset(col_base + static_cast<size_t>(k) * row_stride, 0, plane_bytes);
                }
                continue;
            }
            const uint32_t coset = blk_coset_shift + m;
            const uint8_t a1 = ctx_up.points[coset];
            if (a1 == 0u) {
                if (load_zero_hasse) {
                    for (uint32_t r = 0; r < 256u; ++r) {
                        load_hasse(r, c_buf + static_cast<size_t>(r) * plane_bytes);
                    }
                    gf8_lch_ifft_slab(ctx_h256, c_buf, plane_bytes, plane_bytes, 0u, 256u, kopts);
                    cantor_to_monomial_gf256_avx2(c_buf, plane_bytes, plane_bytes, 256u);
                    for (uint32_t k = 0; k < 256u; ++k) {
                        std::memcpy(col_base + static_cast<size_t>(k) * row_stride,
                                    c_buf + static_cast<size_t>(k) * plane_bytes, plane_bytes);
                    }
                } else {
                    for (uint32_t k = 0; k < 256u; ++k) {
                        std::memset(col_base + static_cast<size_t>(k) * row_stride, 0, plane_bytes);
                    }
                }
                continue;
            }
            // Step 5^-1: Load 128 orbits directly into strided c_buf[2*j] / c_buf[2*j+1]
            const uint32_t base_pos = 128u * m;
            uint32_t last_nz_j = 0u;
            for (uint32_t j = 0; j < 128u; ++j) {
                uint8_t* aj = c_buf + static_cast<size_t>(2u * j) * plane_bytes;
                if (load_orbit(base_pos + j, aj, aj + plane_bytes)) {
                    last_nz_j = j + 1u;
                } else {
                    std::memset(aj, 0, 2u * plane_bytes);
                }
            }
            if (last_nz_j == 0u) {
                for (uint32_t k = 0; k < 256u; ++k) {
                    std::memset(col_base + static_cast<size_t>(k) * row_stride, 0, plane_bytes);
                }
                continue;
            }
            // Step 4^-1: Paired 128-point Cantor LCH IFFT on H_1 (pruned to pow2 <= 64!)
            const uint32_t j_lim = (last_nz_j <= 64u) ? next_pow2_u32(last_nz_j) : 0u;
            gf8_lch_ifft_slab(ctx_low128, c_buf, 2u * plane_bytes, 2u * plane_bytes, 0u, 128u, kopts, j_lim);
            // Step 3^-1 + 2^-1: 16x16 Cantor->Monomial + Fused Taylor_16_Unexpand+Scatter+Unscale (+ Q_1)
            const uint8_t a1_inv = gf256_inv(a1);
            v3b_c2m_scatter_unscale_256_avx2(col_base, c_buf, row_stride, plane_bytes,
                                             inv_pow_tab[a1].data(), my_q1, a1_inv);
        }
        team_sync(bar);

        // Step 1^-1: Upper M_cnt-point pure-GF(2^8) LCH IFFT on all 256 rows
        if (M_cnt > 1u) {
            const uint32_t m_lim = (active_M <= (M_cnt >> 1)) ? next_pow2_u32(active_M) : 0u;
            for (uint32_t k = tid; k < 256u; k += team_size) {
                uint8_t* row = coeffs_slab + static_cast<size_t>(k) * row_stride;
                gf8_lch_ifft_slab(ctx_up, row, plane_bytes, plane_bytes,
                                  blk_coset_shift, M_cnt, kopts, m_lim);
            }
            team_sync(bar);
        }
    }

    // Cooperative Variant 3B Formal Derivative: Z_k(y) = d/dy(P_k(y)) ^ ([k even] ? P_{k+1}(y) : 0)
    // Single-pass register-accumulated with fused extra_xor_src!
    void formal_deriv_block_coop(uint8_t* __restrict dst_slab,
                                 const uint8_t* __restrict src_slab,
                                 uint32_t M_cnt,
                                 size_t plane_bytes,
                                 uint32_t tid,
                                 uint32_t team_size,
                                 SpinBarrier* bar) const noexcept {
        const size_t row_stride = slab_row_stride(M_cnt, plane_bytes);
        for (uint32_t k = tid; k < 256u; k += team_size) {
            uint8_t* dst_row = dst_slab + static_cast<size_t>(k) * row_stride;
            const uint8_t* src_row = src_slab + static_cast<size_t>(k) * row_stride;
            const uint8_t* extra = ((k & 1u) == 0u)
                ? (src_slab + static_cast<size_t>(k + 1u) * row_stride)
                : nullptr;
            gf8_lch_formal_deriv_slab(ctx_up, dst_row, src_row, plane_bytes, plane_bytes, M_cnt, extra);
        }
        team_sync(bar);
    }

    // ------------------------------------------------------------------------
    // Unified Store-or-Verify Egress Helpers (0 external R*v_tile buffer!)
    // ------------------------------------------------------------------------
    inline void emit_shard_gf16(uint8_t* dst_or_rec,
                                const uint8_t* lo,
                                const uint8_t* hi,
                                size_t plane_bytes,
                                const V3bVerifyCtx* vctx) const noexcept {
        if (!vctx) {
            store_shard_gf16_planar_avx2(dst_or_rec, lo, hi, plane_bytes, wire_is_planar,
                                         use_nt_stores);
            return;
        }
        if (vctx->mismatch->load(std::memory_order_relaxed) != 0u) return;
        constexpr size_t kChunkPlane = 2048u;
        alignas(64) uint8_t vbuf[2u * kChunkPlane];
        for (size_t off_p = 0u; off_p < plane_bytes; off_p += kChunkPlane) {
            const size_t cp = std::min(kChunkPlane, plane_bytes - off_p);
            store_shard_gf16_planar_avx2(vbuf, lo + off_p, hi + off_p, cp, wire_is_planar, false);
            if (vctx->sec->xor_cmp_or_reduce(vbuf, dst_or_rec + 2u * off_p, 2u * cp) != 0u) {
                vctx->mismatch->store(1u, std::memory_order_relaxed);
                return;
            }
        }
    }

    inline void emit_orbit_gf16(uint8_t* dst_or_rec,
                                const uint8_t* lo,
                                const uint8_t* hi,
                                size_t plane_bytes,
                                uint8_t tog,
                                const V3bVerifyCtx* vctx) const noexcept {
        if (!vctx) {
            v3b_store_orbit_gf16_avx2(dst_or_rec, lo, hi, plane_bytes, wire_is_planar, tog,
                                      use_nt_stores);
            return;
        }
        if (vctx->mismatch->load(std::memory_order_relaxed) != 0u) return;
        constexpr size_t kChunkPlane = 2048u;
        alignas(64) uint8_t vbuf[2u * kChunkPlane];
        for (size_t off_p = 0u; off_p < plane_bytes; off_p += kChunkPlane) {
            const size_t cp = std::min(kChunkPlane, plane_bytes - off_p);
            v3b_store_orbit_gf16_avx2(vbuf, lo + off_p, hi + off_p, cp, wire_is_planar, tog, false);
            if (vctx->sec->xor_cmp_or_reduce(vbuf, dst_or_rec + 2u * off_p, 2u * cp) != 0u) {
                vctx->mismatch->store(1u, std::memory_order_relaxed);
                return;
            }
        }
    }

    inline void emit_reveal_orbit_gf16(uint8_t* dst_or_rec,
                                       const uint8_t* lo,
                                       const uint8_t* hi,
                                       size_t plane_bytes,
                                       const TowerTwiddle& tw,
                                       uint8_t tog,
                                       const V3bVerifyCtx* vctx) const noexcept {
        if (!vctx) {
            v3b_reveal_store_orbit_gf16_avx2(dst_or_rec, lo, hi, plane_bytes, wire_is_planar, tw,
                                             tog, use_nt_stores);
            return;
        }
        if (vctx->mismatch->load(std::memory_order_relaxed) != 0u) return;
        constexpr size_t kChunkPlane = 2048u;
        alignas(64) uint8_t vbuf[2u * kChunkPlane];
        for (size_t off_p = 0u; off_p < plane_bytes; off_p += kChunkPlane) {
            const size_t cp = std::min(kChunkPlane, plane_bytes - off_p);
            v3b_reveal_store_orbit_gf16_avx2(vbuf, lo + off_p, hi + off_p, cp, wire_is_planar, tw,
                                             tog, false);
            if (vctx->sec->xor_cmp_or_reduce(vbuf, dst_or_rec + 2u * off_p, 2u * cp) != 0u) {
                vctx->mismatch->store(1u, std::memory_order_relaxed);
                return;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Per-Tile Encode (Cooperative across team_size threads)
    //   parity_write_mask: optional length-M mask; when non-null, ONLY parity
    //   indices p with parity_write_mask[p] != 0 are written (strict const-safety!).
    // ------------------------------------------------------------------------
    CHEETAH_NOINLINE void encode_tile_coop(V3bPtrSlice data_shards,
                                            uint8_t* const* parity_shards,
                                            const void* const* verify_rec_shards,
                                            size_t byte_off,
                                            size_t plane_bytes,
                                            uint8_t* slot_ws,
                                            uint32_t tid,
                                            uint32_t team_size,
                                            SpinBarrier* bar,
                                            const uint8_t* parity_write_mask = nullptr,
                                            const V3bVerifyCtx* vctx = nullptr) const noexcept {
        auto parity_ptr = [&](uint32_t p_idx) noexcept -> uint8_t* {
            return (vctx && verify_rec_shards)
                       ? const_cast<uint8_t*>(static_cast<const uint8_t*>(verify_rec_shards[p_idx]))
                       : parity_shards[p_idx];
        };
        const uint32_t work_M = hasse_mode ? (hasse_direct_high ? blk_M : 256u) : blk_M;
        const size_t row_stride = slab_row_stride(work_M, plane_bytes);
        const size_t row_bytes = static_cast<size_t>(work_M) * plane_bytes;
        const size_t slab_sz = slab_total_bytes(work_M, plane_bytes);
        uint8_t* slabA = slot_ws;
        uint8_t* slabB = slabA + slab_sz;
        uint8_t* team_scratch = slabB + slab_sz;
        uint8_t* q1_scratch = team_scratch + align64_sz(static_cast<size_t>(team_size) * kThreadScratchRows * plane_bytes);

        auto should_write_parity = [&](uint32_t p_idx) noexcept -> bool {
            return (parity_write_mask == nullptr) || (parity_write_mask[p_idx] != 0u);
        };

        auto load_data_orbit = [&](uint32_t global_pos, uint8_t* lo, uint8_t* hi) -> bool {
            const int32_t s = orbit_pos_to_shard[global_pos];
            if (s < 0 || static_cast<uint32_t>(s) >= K) return false;
            const uint8_t tog = point_evaluated ? a0_tilde[global_pos & 127u] : uint8_t{0u};
            v3b_load_orbit_gf16_avx2(lo, hi, data_shards.get(static_cast<uint32_t>(s)) + byte_off,
                                     plane_bytes, wire_is_planar, tog);
            return true;
        };

        auto coset_has_target_parity = [&](uint32_t coset_base_pos) noexcept -> bool {
            for (uint32_t j = 0u; j < 128u; ++j) {
                const int32_t s = orbit_pos_to_shard[coset_base_pos + j];
                if (s >= static_cast<int32_t>(K) && should_write_parity(static_cast<uint32_t>(s) - K)) {
                    return true;
                }
            }
            return false;
        };

        if (hasse_mode && hasse_direct_high) {
            // Check whether ANY Hasse parity shard needs to be written
            bool need_hasse_out = false;
            for (uint32_t r = 0u; r < 256u; ++r) {
                const int32_t s = hasse_r_to_shard[r];
                if (s >= static_cast<int32_t>(K) && should_write_parity(static_cast<uint32_t>(s) - K)) {
                    need_hasse_out = true;
                    break;
                }
            }

            // Zero accumulator slabA (and per-thread Q_1 accumulators if Hasse outputs needed)
            for (uint32_t k = tid; k < 256u; k += team_size) {
                std::memset(slabA + static_cast<size_t>(k) * row_stride, 0, row_bytes);
            }
            if (need_hasse_out) {
                std::memset(q1_scratch + static_cast<size_t>(tid) * 256u * plane_bytes, 0,
                            256u * plane_bytes);
            }
            team_sync(bar);

            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t blk_base = blk * blk_orbits;
                uint32_t blk_last_m = 0u;
                for (uint32_t m = 0u; m < blk_M; ++m) {
                    const uint32_t base = blk_base + 128u * m;
                    for (uint32_t j = 0u; j < 128u; ++j) {
                        const int32_t s = orbit_pos_to_shard[base + j];
                        if (s >= 0 && static_cast<uint32_t>(s) < K) { blk_last_m = m + 1u; break; }
                    }
                }
                if (blk_last_m == 0u) continue;
                inverse_block_coop(
                    slabB, blk * blk_M, blk_M, plane_bytes, false,
                    team_scratch, tid, team_size, bar,
                    [&](uint32_t local_pos, uint8_t* lo, uint8_t* hi) {
                        return load_data_orbit(blk_base + local_pos, lo, hi);
                    },
                    [](uint32_t, uint8_t*) {},
                    need_hasse_out ? q1_scratch : nullptr,
                    blk_last_m);
                for (uint32_t k = tid; k < 256u; k += team_size) {
                    const size_t off = static_cast<size_t>(k) * row_stride;
                    gf8_xor_avx2(slabA + off, slabB + off, row_bytes);
                }
                team_sync(bar);
            }

            // Step 1: Upper blk_M-pt LCH FFT on Block 0
            if (blk_M > 1u) {
                for (uint32_t k = tid; k < 256u; k += team_size) {
                    gf8_lch_fft_slab(ctx_up, slabA + static_cast<size_t>(k) * row_stride,
                                     plane_bytes, plane_bytes, 0u, blk_M, kopts);
                }
                team_sync(bar);
            }

            // Emit Block 0 parity orbits AND accumulate Block 0 nonzero a_1 into Q_1
            uint8_t* c_buf = team_scratch + static_cast<size_t>(tid) * kThreadScratchRows * plane_bytes;
            uint8_t* my_q1 = q1_scratch + static_cast<size_t>(tid) * 256u * plane_bytes;

            for (uint32_t m = tid; m < blk_M; m += team_size) {
                const uint8_t a1 = ctx_up.points[m];
                if (a1 == 0u) continue;
                const uint8_t* col_base = slabA + static_cast<size_t>(m) * plane_bytes;
                if (need_hasse_out) {
                    const uint8_t a1_inv = gf256_inv(a1);
                    for (uint32_t k = 0; k < 256u; ++k) {
                        gf8_xor_scale_acc_avx2(my_q1 + static_cast<size_t>(k) * plane_bytes,
                                               col_base + static_cast<size_t>(k) * row_stride,
                                               plane_bytes, a1_inv);
                    }
                }
                const uint32_t base_pos = 128u * m;
                if (!coset_has_target_parity(base_pos)) continue;

                v3b_gather_scale_m2c_256_avx2(c_buf, col_base, row_stride, plane_bytes, pow_tab[a1].data());
                gf8_lch_fft_slab(ctx_low128, c_buf, 2u * plane_bytes, 2u * plane_bytes, 0u, 128u, kopts);
                for (uint32_t j = 0; j < 128u; ++j) {
                    const int32_t s = orbit_pos_to_shard[base_pos + j];
                    if (s >= static_cast<int32_t>(K)) {
                        const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                        if (should_write_parity(p_idx)) {
                            const uint8_t* aj = c_buf + static_cast<size_t>(2u * j) * plane_bytes;
                            const uint8_t tog = point_evaluated ? a0_tilde[j] : uint8_t{0u};
                            emit_orbit_gf16(parity_ptr(p_idx) + byte_off, aj, aj + plane_bytes,
                                            plane_bytes, tog, vctx);
                        }
                    }
                }
            }
            team_sync(bar);

            if (need_hasse_out) {
                if (tid == 0u) {
                    uint8_t* q1_tot = q1_scratch;
                    for (uint32_t t = 1u; t < team_size; ++t) {
                        gf8_xor_avx2(q1_tot, q1_scratch + static_cast<size_t>(t) * 256u * plane_bytes,
                                     256u * plane_bytes);
                    }
                    const uint8_t* q0_col = slabA + static_cast<size_t>(static_cast<uint32_t>(zero_coset)) * plane_bytes;
                    for (uint32_t k = 0; k < 256u; ++k) {
                        std::memcpy(c_buf + static_cast<size_t>(k) * plane_bytes,
                                    q0_col + static_cast<size_t>(k) * row_stride, plane_bytes);
                    }
                    for (uint32_t k = 0; k < 256u; k += 2u) {
                        gf8_xor_avx2(q1_tot + static_cast<size_t>(k) * plane_bytes,
                                     c_buf + static_cast<size_t>(k + 1u) * plane_bytes, plane_bytes);
                    }
                    monomial_to_cantor_gf256_avx2(c_buf, plane_bytes, plane_bytes, 256u);
                    gf8_lch_fft_slab(ctx_h256, c_buf, plane_bytes, plane_bytes, 0u, 256u, kopts);
                    monomial_to_cantor_gf256_avx2(q1_tot, plane_bytes, plane_bytes, 256u);
                    gf8_lch_fft_slab(ctx_h256, q1_tot, plane_bytes, plane_bytes, 0u, 256u, kopts);
                    for (uint32_t r = 0; r < 256u; ++r) {
                        const int32_t s = hasse_r_to_shard[r];
                        if (s >= static_cast<int32_t>(K)) {
                            const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                            if (should_write_parity(p_idx)) {
                                emit_shard_gf16(parity_ptr(p_idx) + byte_off,
                                                c_buf + static_cast<size_t>(r) * plane_bytes,
                                                q1_tot + static_cast<size_t>(r) * plane_bytes,
                                                plane_bytes, vctx);
                            }
                        }
                    }
                }
                team_sync(bar);
            }
            return;
        }

        if (profile == Regime2ARateProfile::LowRate) {
            const uint32_t data_m_lim = (K + 127u) / 128u;
            inverse_block_coop(
                slabA, 0u, blk_M, plane_bytes, false,
                team_scratch, tid, team_size, bar,
                [&](uint32_t local_pos, uint8_t* lo, uint8_t* hi) {
                    return load_data_orbit(local_pos, lo, hi);
                },
                [](uint32_t, uint8_t*) {},
                nullptr, data_m_lim);

            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t blk_base = blk * blk_orbits;
                bool blk_has_parity = false;
                for (uint32_t m = 0u; m < blk_M; ++m) {
                    if (coset_has_target_parity(blk_base + 128u * m)) {
                        blk_has_parity = true;
                        break;
                    }
                }
                if (!blk_has_parity) continue;
                for (uint32_t k = tid; k < 256u; k += team_size) {
                    const size_t off = static_cast<size_t>(k) * row_stride;
                    std::memcpy(slabB + off, slabA + off, row_bytes);
                }
                team_sync(bar);
                forward_block_coop(
                    slabB, blk * blk_M, blk_M, plane_bytes, false,
                    team_scratch, tid, team_size, bar,
                    [&](uint32_t m) { return coset_has_target_parity(blk_base + 128u * m); },
                    [&](uint32_t local_pos, const uint8_t* lo, const uint8_t* hi) {
                        const int32_t s = orbit_pos_to_shard[blk_base + local_pos];
                        if (s >= static_cast<int32_t>(K)) {
                            const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                            if (should_write_parity(p_idx)) {
                                const uint8_t tog = point_evaluated ? a0_tilde[local_pos & 127u] : uint8_t{0u};
                                emit_orbit_gf16(parity_ptr(p_idx) + byte_off, lo, hi, plane_bytes,
                                                tog, vctx);
                            }
                        }
                    },
                    [](uint32_t, const uint8_t*) {});
            }
            return;
        }

        // High-Rate Direct Encode (Mode A): sum block inverses for blk = 1..num_blocks-1, then 1 forward on blk 0!
        for (uint32_t k = tid; k < 256u; k += team_size) {
            std::memset(slabA + static_cast<size_t>(k) * row_stride, 0, row_bytes);
        }
        team_sync(bar);

        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            const uint32_t blk_base = blk * blk_orbits;
            uint32_t blk_last_m = 0u;
            for (uint32_t m = 0u; m < blk_M; ++m) {
                const uint32_t base = blk_base + 128u * m;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const int32_t s = orbit_pos_to_shard[base + j];
                    if (s >= 0 && static_cast<uint32_t>(s) < K) { blk_last_m = m + 1u; break; }
                }
            }
            if (blk_last_m == 0u) continue;
            inverse_block_coop(
                slabB, blk * blk_M, blk_M, plane_bytes, false,
                team_scratch, tid, team_size, bar,
                [&](uint32_t local_pos, uint8_t* lo, uint8_t* hi) {
                    return load_data_orbit(blk_base + local_pos, lo, hi);
                },
                [](uint32_t, uint8_t*) {},
                nullptr, blk_last_m);
            for (uint32_t k = tid; k < 256u; k += team_size) {
                const size_t off = static_cast<size_t>(k) * row_stride;
                gf8_xor_avx2(slabA + off, slabB + off, row_bytes);
            }
            team_sync(bar);
        }

        forward_block_coop(
            slabA, 0u, blk_M, plane_bytes, false,
            team_scratch, tid, team_size, bar,
            [&](uint32_t m) { return coset_has_target_parity(128u * m); },
            [&](uint32_t local_pos, const uint8_t* lo, const uint8_t* hi) {
                const int32_t s = orbit_pos_to_shard[local_pos];
                if (s >= static_cast<int32_t>(K)) {
                    const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                    if (should_write_parity(p_idx)) {
                        const uint8_t tog = point_evaluated ? a0_tilde[local_pos & 127u] : uint8_t{0u};
                        emit_orbit_gf16(parity_ptr(p_idx) + byte_off, lo, hi, plane_bytes, tog,
                                        vctx);
                    }
                }
            },
            [](uint32_t, const uint8_t*) {});
    }

    uint32_t detect_single_data_block_erasure(const uint8_t* erased_mask,
                                              uint32_t erased_cnt,
                                              uint32_t erased_data_cnt) const noexcept {
        if (hasse_mode || profile != Regime2ARateProfile::HighRate ||
            has_punctured_zero_coset || M != blk_orbits) {
            return 0u;
        }
        if (erased_data_cnt == 0u || erased_cnt != erased_data_cnt) return 0u;
        uint32_t target_blk = 0u;
        for (uint32_t s = 0u; s < K; ++s) {
            if (erased_mask[s] != 0u) {
                const uint32_t blk = code_slot_idx[s] / blk_orbits;
                if (blk == 0u) return 0u;
                if (target_blk == 0u) target_blk = blk;
                else if (target_blk != blk) return 0u;
            }
        }
        return target_blk;
    }

    // Exact Single-Block Coset Recovery for Mode-A HighRate (0 FWHT, 0 GF(2^16) muls, 100% encode speed!):
    //   I_{target_blk}(D_{target_blk}) = I_0(P_0) ^ XOR_{b != 0, b != target_blk} I_b(D_b)
    CHEETAH_NOINLINE void recover_single_blk_tile_coop(uint8_t* const* shards,
                                                        const uint8_t* erased_mask,
                                                        uint32_t target_blk,
                                                        size_t byte_off,
                                                        size_t plane_bytes,
                                                        uint8_t* slot_ws,
                                                        uint32_t tid,
                                                        uint32_t team_size,
                                                        SpinBarrier* bar) const noexcept {
        const size_t row_stride = slab_row_stride(blk_M, plane_bytes);
        const size_t row_bytes = static_cast<size_t>(blk_M) * plane_bytes;
        const size_t slab_sz = slab_total_bytes(blk_M, plane_bytes);
        uint8_t* slabA = slot_ws;
        uint8_t* slabB = slabA + slab_sz;
        uint8_t* team_scratch = slabB + slab_sz;

        for (uint32_t k = tid; k < 256u; k += team_size) {
            std::memset(slabA + static_cast<size_t>(k) * row_stride, 0, row_bytes);
        }
        team_sync(bar);

        for (uint32_t blk = 0u; blk < num_blocks; ++blk) {
            if (blk == target_blk) continue;
            const uint32_t blk_base = blk * blk_orbits;
            uint32_t blk_last_m = 0u;
            for (uint32_t m = 0u; m < blk_M; ++m) {
                const uint32_t base = blk_base + 128u * m;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    if (orbit_pos_to_shard[base + j] >= 0) { blk_last_m = m + 1u; break; }
                }
            }
            if (blk_last_m == 0u) continue;
            inverse_block_coop(
                slabB, blk * blk_M, blk_M, plane_bytes, false,
                team_scratch, tid, team_size, bar,
                [&](uint32_t local_pos, uint8_t* lo, uint8_t* hi) -> bool {
                    const uint32_t global_pos = blk_base + local_pos;
                    const int32_t s = orbit_pos_to_shard[global_pos];
                    if (s < 0) return false;
                    const uint8_t tog = point_evaluated ? a0_tilde[global_pos & 127u] : uint8_t{0u};
                    v3b_load_orbit_gf16_avx2(lo, hi, shards[s] + byte_off, plane_bytes, wire_is_planar, tog);
                    return true;
                },
                [](uint32_t, uint8_t*) {},
                nullptr, blk_last_m);
            for (uint32_t k = tid; k < 256u; k += team_size) {
                const size_t off = static_cast<size_t>(k) * row_stride;
                gf8_xor_avx2(slabA + off, slabB + off, row_bytes);
            }
            team_sync(bar);
        }

        const uint32_t tgt_base = target_blk * blk_orbits;
        forward_block_coop(
            slabA, target_blk * blk_M, blk_M, plane_bytes, false,
            team_scratch, tid, team_size, bar,
            [&](uint32_t m) -> bool {
                const uint32_t base = tgt_base + 128u * m;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const int32_t s = orbit_pos_to_shard[base + j];
                    if (s >= 0 && erased_mask[s] != 0u) return true;
                }
                return false;
            },
            [&](uint32_t local_pos, const uint8_t* lo, const uint8_t* hi) {
                const int32_t s = orbit_pos_to_shard[tgt_base + local_pos];
                if (s >= 0 && erased_mask[s] != 0u) {
                    const uint8_t tog = point_evaluated ? a0_tilde[local_pos & 127u] : uint8_t{0u};
                    v3b_store_orbit_gf16_avx2(shards[s] + byte_off, lo, hi, plane_bytes,
                                              wire_is_planar, tog, use_nt_stores);
                }
            },
            [](uint32_t, const uint8_t*) {});
    }

    CHEETAH_NOINLINE_NOVEC
    CodecStatus dispatch_single_blk_recover(uint8_t* const* shards,
                                            const uint8_t* erased_mask,
                                            uint32_t target_blk,
                                            size_t shard_bytes,
                                            CodecWorkspace& workspace,
                                            PinnedThreadPool* pool,
                                            ParallelStrategy strat) const noexcept {
        const uint32_t wm = blk_M;
        const size_t base_off = encode_fallback_ws_bytes() + align64_sz(locator_ws_bytes());
        uint8_t* base_ws = workspace.data() + base_off;
        const size_t avail_ws = workspace.capacity_bytes() - base_off;
        const bool use_pool = (pool != nullptr && pool->num_threads() > 1u &&
                               strat != ParallelStrategy::SingleThread);
        const size_t num_stripes = shard_bytes / 64u;

        auto run_single = [&]() noexcept {
            size_t p_tile = choose_plane_tile_for(wm, shard_bytes, ParallelStrategy::SingleThread, 1u);
            while (p_tile > 32u && !v3b_slot_fits_one(slot_ws_bytes_for(wm, p_tile, 1u), avail_ws)) {
                p_tile = shrink_plane_tile_32(p_tile);
            }
            const size_t tile_b = 2u * p_tile;
            for (size_t off = 0; off < shard_bytes; ) {
                const size_t cur_b = std::min(tile_b, shard_bytes - off);
                recover_single_blk_tile_coop(shards, erased_mask, target_blk, off, cur_b / 2u,
                                             base_ws, 0u, 1u, nullptr);
                off += cur_b;
            }
            if (use_nt_stores) sfence();
        };

        if (!use_pool) { run_single(); return CodecStatus::Ok; }

        if (strat == ParallelStrategy::ShardChunkParallel && num_stripes >= 2u) {
            const uint32_t req_slots = static_cast<uint32_t>(std::min<size_t>(pool->num_threads(), num_stripes));
            size_t p_tile = choose_plane_tile_for(wm, shard_bytes, strat, req_slots);
            size_t s_sz = 0u;
            bool s_ok = v3b_slot_aligned(slot_ws_bytes_for(wm, p_tile, 1u), s_sz);
            while (p_tile > 32u && (!s_ok || !v3b_slots_fit(req_slots, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v3b_slot_aligned(slot_ws_bytes_for(wm, p_tile, 1u), s_sz);
            }
            const uint32_t max_fit = (s_ok && s_sz > 0u)
                ? static_cast<uint32_t>(std::min<size_t>(avail_ws / s_sz, std::numeric_limits<uint32_t>::max()))
                : 0u;
            const uint32_t active_slots = static_cast<uint32_t>(
                std::min<size_t>({static_cast<size_t>(pool->num_threads()), num_stripes, static_cast<size_t>(max_fit)}));
            if (active_slots >= 2u) {
                pool->dispatch_shard_chunk_parallel(active_slots, [&](const ThreadContext& ctx,
                                                                      size_t cb, size_t ce) {
                    uint8_t* my_ws = base_ws + static_cast<size_t>(ctx.global_tid) * s_sz;
                    const size_t sb = v3b_mul_div_u32(num_stripes, cb, active_slots) * 64u;
                    const size_t se = std::min(shard_bytes, v3b_mul_div_u32(num_stripes, ce, active_slots) * 64u);
                    const size_t tile_b = 2u * p_tile;
                    for (size_t off = sb; off < se; ) {
                        const size_t cur_b = std::min(tile_b, se - off);
                        recover_single_blk_tile_coop(shards, erased_mask, target_blk, off, cur_b / 2u,
                                                     my_ws, 0u, 1u, nullptr);
                        off += cur_b;
                    }
                    if (use_nt_stores) sfence();
                });
                return CodecStatus::Ok;
            }
        }

        if (strat == ParallelStrategy::Hybrid2DCCD || strat == ParallelStrategy::ShardChunkParallel) {
            const uint32_t n_ccds = pool->num_active_ccds();
            const uint32_t max_team = max_pool_ccd_team(*pool);
            size_t p_tile = choose_plane_tile_for(wm, shard_bytes, ParallelStrategy::Hybrid2DCCD, n_ccds);
            size_t s_sz = 0u;
            bool s_ok = v3b_slot_aligned(slot_ws_bytes_for(wm, p_tile, max_team), s_sz);
            while (p_tile > 32u && (!s_ok || !v3b_slots_fit(n_ccds, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v3b_slot_aligned(slot_ws_bytes_for(wm, p_tile, max_team), s_sz);
            }
            if (s_ok && v3b_slots_fit(n_ccds, s_sz, avail_ws)) {
                pool->dispatch_2d_ccd_hybrid(num_stripes, [&](const ThreadContext& ctx,
                                                              size_t sb_str, size_t se_str) {
                    uint8_t* ccd_ws = base_ws + static_cast<size_t>(ctx.ccd_index) * s_sz;
                    const size_t sb = sb_str * 64u;
                    const size_t se = se_str * 64u;
                    const size_t tile_b = 2u * p_tile;
                    for (size_t off = sb; off < se; ) {
                        const size_t cur_b = std::min(tile_b, se - off);
                        recover_single_blk_tile_coop(shards, erased_mask, target_blk, off, cur_b / 2u,
                                                     ccd_ws, ctx.local_tid, ctx.ccd_team_size, ctx.ccd_barrier);
                        off += cur_b;
                    }
                    if (use_nt_stores) sfence();
                });
                return CodecStatus::Ok;
            }
        }

        {
            const uint32_t team_sz = pool->num_threads();
            size_t p_tile = choose_plane_tile_for(wm, shard_bytes, ParallelStrategy::ButterflyParallel, 1u);
            while (p_tile > 32u && !v3b_slot_fits_one(slot_ws_bytes_for(wm, p_tile, team_sz), avail_ws)) {
                p_tile = shrink_plane_tile_32(p_tile);
            }
            if (!v3b_slot_fits_one(slot_ws_bytes_for(wm, p_tile, team_sz), avail_ws)) { run_single(); return CodecStatus::Ok; }
            const size_t tile_b = 2u * p_tile;
            pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
                for (size_t off = 0; off < shard_bytes; ) {
                    const size_t cur_b = std::min(tile_b, shard_bytes - off);
                    recover_single_blk_tile_coop(shards, erased_mask, target_blk, off, cur_b / 2u,
                                                 base_ws, ctx.global_tid, ctx.num_threads, ctx.global_barrier);
                    off += cur_b;
                }
                if (use_nt_stores) sfence();
            });
        }
        return CodecStatus::Ok;
    }

    // ------------------------------------------------------------------------
    // Locator Views & Preparation (Runs ONCE per decode or inside create_decode_plan)
    // ------------------------------------------------------------------------
    struct ModeALocator {
        const uint16_t* lam = nullptr;          // n_par_orbits
        const uint16_t* lam_d_inv = nullptr;    // n_par_orbits (1 / Lambda'(x_e))
        const uint8_t* is_erased = nullptr;     // n_par_orbits (actual + punctured)
        const uint8_t* is_virt = nullptr;       // n_par_orbits (Alg-5 padded erasures)
        std::array<uint8_t, 256> coset_has_erased_all{};
        std::array<uint8_t, 256> coset_has_erased_data{};
        std::array<uint8_t, 256> coset_has_surv_virt{};
        bool need_parity_reencode = false;
        bool has_erased_data = false;
    };

    struct ModeBLocator {
        const uint16_t* lam_orb_surv = nullptr;     // 32768
        const uint16_t* lam_orb_d_inv = nullptr;    // 32768
        const uint8_t* is_erased_orb = nullptr;     // 32768
        std::array<uint8_t, 256> coset_has_erased_all{};
        std::array<uint8_t, 256> coset_has_erased_data{};
        uint8_t lam_h0[256]{};
        uint8_t lam_h1[256]{};
        uint8_t lam_h2_inv[256]{};
        uint8_t lam_h3[256]{};
        uint8_t is_erased_hasse[256]{};
        bool need_orb_rec = false;
        bool need_hasse_rec = false;
    };

    void prepare_modeA_locator(const uint8_t* erased_mask,
                               DecodeMode mode,
                               uint8_t* loc_ws,
                               ModeALocator& loc) const noexcept {
        uint8_t* ptr = loc_ws;
        uint16_t* lam_w = reinterpret_cast<uint16_t*>(ptr);
        ptr += align64_sz(static_cast<size_t>(n_par_orbits) * sizeof(uint16_t));
        uint16_t* lam_d_inv_w = reinterpret_cast<uint16_t*>(ptr);
        ptr += align64_sz(static_cast<size_t>(n_par_orbits) * sizeof(uint16_t));
        uint8_t* is_erased_w = ptr;
        ptr += align64_sz(static_cast<size_t>(n_par_orbits));
        uint8_t* is_virt_w = ptr;
        ptr += align64_sz(static_cast<size_t>(n_par_orbits));
        uint16_t* erased_pts = reinterpret_cast<uint16_t*>(ptr);
        ptr += align64_sz(65536u * sizeof(uint16_t));
        uint32_t* fwht_scratch = reinterpret_cast<uint32_t*>(ptr);
        ptr += align64_sz(65536u * sizeof(uint32_t));
        uint16_t* fwht_out = reinterpret_cast<uint16_t*>(ptr);

        loc.lam = lam_w;
        loc.lam_d_inv = lam_d_inv_w;
        loc.is_erased = is_erased_w;
        loc.is_virt = is_virt_w;

        std::memset(is_erased_w, 0, n_par_orbits);
        std::memset(is_virt_w, 0, n_par_orbits);
        loc.coset_has_erased_all.fill(0u);
        loc.coset_has_erased_data.fill(0u);
        loc.coset_has_surv_virt.fill(0u);
        loc.has_erased_data = false;
        loc.need_parity_reencode = false;

        for (uint32_t s = 0; s < N; ++s) {
            if (erased_mask[s] != 0u) {
                const uint32_t pos = code_slot_idx[s];
                is_erased_w[pos] = 1u;
                loc.coset_has_erased_all[pos >> 7] = 1u;
                if (s < K) {
                    loc.has_erased_data = true;
                    loc.coset_has_erased_data[pos >> 7] = 1u;
                } else if (mode == DecodeMode::RecoverAllErased) {
                    loc.need_parity_reencode = true;
                }
            }
        }
        // Mark unused punctured slots as erased (excluding a_1 == 0 coset, handled via s_8(x)!)
        if (profile == Regime2ARateProfile::LowRate) {
            for (uint32_t pos = blk_orbits; pos < n_par_orbits; ++pos) {
                if (orbit_pos_to_shard[pos] < 0 && ctx_up.points[pos >> 7] != 0u) {
                    is_erased_w[pos] = 1u;
                }
            }
        } else if (profile == Regime2ARateProfile::HighRate) {
            for (uint32_t pos = 0u; pos < blk_orbits; ++pos) {
                if (orbit_pos_to_shard[pos] < 0 && ctx_up.points[pos >> 7] != 0u) {
                    is_erased_w[pos] = 1u;
                }
            }
        } else {
            for (uint32_t pos = 0u; pos < n_par_orbits; ++pos) {
                if (orbit_pos_to_shard[pos] < 0 && ctx_up.points[pos >> 7] != 0u) {
                    is_erased_w[pos] = 1u;
                }
            }
        }

        // For HighRate Alg-5, pad virt_erased to exact target_virt = blk_orbits - (128 if s_8 else 0)
        std::memcpy(is_virt_w, is_erased_w, n_par_orbits);
        const uint8_t* active_erased = is_erased_w;
        if (profile == Regime2ARateProfile::HighRate) {
            uint32_t cnt = 0;
            for (uint32_t pos = 0; pos < n_par_orbits; ++pos) cnt += is_virt_w[pos];
            const uint32_t target_virt = has_punctured_zero_coset ? (blk_orbits - 128u) : blk_orbits;
            assert(cnt <= target_virt);
            for (uint32_t s = K; s < N && cnt < target_virt; ++s) {
                const uint32_t pos = code_slot_idx[s];
                if (!is_virt_w[pos]) { is_virt_w[pos] = 1u; ++cnt; }
            }
            for (uint32_t s = K; s > 0u && cnt < target_virt; --s) {
                const uint32_t pos = code_slot_idx[s - 1u];
                if (!is_virt_w[pos]) { is_virt_w[pos] = 1u; ++cnt; }
            }
            assert(cnt == target_virt);
            active_erased = is_virt_w;
            for (uint32_t m = 0u; m < blk_M; ++m) {
                if (ctx_up.points[m] == 0u) continue;
                const uint32_t base = 128u * m;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    if (!is_virt_w[base + j]) { loc.coset_has_surv_virt[m] = 1u; break; }
                }
            }
        }

        // Count erased orbits
        size_t n_e_orb = 0;
        for (uint32_t pos = 0; pos < n_par_orbits; ++pos) {
            n_e_orb += active_erased[pos];
        }

        // Fastpath: 32-lane VEX GFNI quadratic-factor locator + batch tower_inv when work <= 600k!
        if (static_cast<uint64_t>(n_par_orbits) * static_cast<uint64_t>(n_e_orb) <= 600000ULL) {
            uint8_t* t_e = reinterpret_cast<uint8_t*>(erased_pts);
            uint8_t* n_e = t_e + 32768u;
            size_t idx = 0;
            for (uint32_t pos = 0; pos < n_par_orbits; ++pos) {
                if (active_erased[pos]) {
                    t_e[idx] = orb_a1[pos];
                    n_e[idx] = orb_norm[pos];
                    ++idx;
                }
            }
            v3b_quadratic_locator_gfni(orb_xlo.data(), orb_xhi.data(),
                                       orb_x2lo.data(), orb_x2hi.data(),
                                       orb_a1.data(), n_par_orbits,
                                       t_e, n_e, n_e_orb, active_erased,
                                       has_punctured_zero_coset, alpha,
                                       lam_w, lam_d_inv_w);
            return;
        }

        // Large-parent path: 16-lane AVX2 FWHT returning logs directly (avoids 65,536 exp_val lookups!)
        size_t n_epts = 0;
        for (uint32_t pos = 0; pos < n_par_orbits; ++pos) {
            if (active_erased[pos]) {
                const uint16_t xi = parent_orbit_pts[pos];
                erased_pts[n_epts++] = xi;
                erased_pts[n_epts++] = tower_frobenius(xi);
            }
        }
        const FwhtGF16Table& tab = *fwht_tab;
        (void)fwht_out;
        uint16_t* log_all = reinterpret_cast<uint16_t*>(fwht_scratch);
        fwht_locator_logs_all_gf16(tab, erased_pts, n_epts, log_all);
        for (uint32_t pos = 0; pos < n_par_orbits; ++pos) {
            const uint8_t a1 = orb_a1[pos];
            if (a1 == 0u) {
                lam_w[pos] = 0u;
                lam_d_inv_w[pos] = 0u;
                continue;
            }
            uint32_t lg = log_all[parent_orbit_pts[pos]];
            if (has_punctured_zero_coset) {
                lg += tab.log_val[a1];
                if (lg >= 65535u) lg -= 65535u;
            }
            if (active_erased[pos]) {
                lam_w[pos] = 0u;
                lam_d_inv_w[pos] = tab.exp_val[65535u - lg];
            } else {
                lam_w[pos] = tab.exp_val[lg];
                lam_d_inv_w[pos] = 0u;
            }
        }
    }

    void prepare_modeB_locator(const uint8_t* erased_mask,
                               DecodeMode mode,
                               uint8_t* loc_ws,
                               ModeBLocator& loc,
                               bool* out_need_orb_all = nullptr,
                               bool* out_need_orb_data = nullptr,
                               bool* out_need_hasse_all = nullptr,
                               bool* out_need_hasse_data = nullptr) const noexcept {
        uint8_t* ptr = loc_ws;
        uint16_t* lam_orb_surv_w = reinterpret_cast<uint16_t*>(ptr);
        ptr += align64_sz(32768u * sizeof(uint16_t));
        uint16_t* lam_orb_d_inv_w = reinterpret_cast<uint16_t*>(ptr);
        ptr += align64_sz(32768u * sizeof(uint16_t));
        uint8_t* is_erased_orb_w = ptr;
        ptr += align64_sz(32768u);
        uint16_t* erased_pts = reinterpret_cast<uint16_t*>(ptr);
        ptr += align64_sz(65792u * sizeof(uint16_t));
        uint16_t* tot_all = reinterpret_cast<uint16_t*>(ptr);

        loc.lam_orb_surv = lam_orb_surv_w;
        loc.lam_orb_d_inv = lam_orb_d_inv_w;
        loc.is_erased_orb = is_erased_orb_w;
        loc.coset_has_erased_all.fill(0u);
        loc.coset_has_erased_data.fill(0u);

        std::memset(is_erased_orb_w, 0, 32768u);
        std::memset(loc.is_erased_hasse, 0, 256u);
        bool need_orb_all = false, need_orb_data = false;
        bool need_hasse_all = false, need_hasse_data = false;

        for (uint32_t pos = 0; pos < 32768u; ++pos) {
            if (orb_a1[pos] != 0u && orbit_pos_to_shard[pos] < 0) {
                if (!hasse_direct_high || pos < blk_orbits) {
                    is_erased_orb_w[pos] = 1u;
                }
            }
        }
        for (uint32_t r = 0; r < 256u; ++r) {
            if (hasse_r_to_shard[r] < 0) loc.is_erased_hasse[r] = 1u;
        }
        for (uint32_t s = 0; s < N; ++s) {
            if (erased_mask[s] != 0u) {
                if (code_slot_is_hasse[s]) {
                    loc.is_erased_hasse[code_slot_idx[s]] = 1u;
                    need_hasse_all = true;
                    if (s < K) need_hasse_data = true;
                } else {
                    const uint32_t pos = code_slot_idx[s];
                    is_erased_orb_w[pos] = 1u;
                    need_orb_all = true;
                    loc.coset_has_erased_all[pos >> 7] = 1u;
                    if (s < K) {
                        need_orb_data = true;
                        loc.coset_has_erased_data[pos >> 7] = 1u;
                    }
                }
            }
        }
        loc.need_orb_rec = (mode == DecodeMode::RecoverAllErased) ? need_orb_all : need_orb_data;
        loc.need_hasse_rec = (mode == DecodeMode::RecoverAllErased) ? need_hasse_all : need_hasse_data;
        if (out_need_orb_all) *out_need_orb_all = need_orb_all;
        if (out_need_orb_data) *out_need_orb_data = need_orb_data;
        if (out_need_hasse_all) *out_need_hasse_all = need_hasse_all;
        if (out_need_hasse_data) *out_need_hasse_data = need_hasse_data;

        // Stage-3 #2F: Single-FWHT Weight-2 Hasse locator (orbits weight 1, Hasse points weight 2)
        size_t n_epts = 0u;
        for (uint32_t pos = 0; pos < 32768u; ++pos) {
            if (is_erased_orb_w[pos]) {
                const uint16_t xi = parent_orbit_pts[pos];
                erased_pts[n_epts++] = xi;
                erased_pts[n_epts++] = tower_frobenius(xi);
            }
        }
        for (uint32_t r = 0; r < 256u; ++r) {
            if (loc.is_erased_hasse[r]) {
                const uint16_t b = static_cast<uint16_t>(beta_256[r]);
                erased_pts[n_epts++] = b;
                erased_pts[n_epts++] = b;
            }
        }
        assert(n_epts <= 65792u);

        const FwhtGF16Table& tab = *fwht_tab;
        fwht_locator_logs_all_gf16(tab, erased_pts, n_epts, tot_all);

        for (uint32_t pos = 0; pos < 32768u; ++pos) {
            if (orb_a1[pos] == 0u) {
                lam_orb_surv_w[pos] = 0u;
                lam_orb_d_inv_w[pos] = 0u;
                continue;
            }
            const uint16_t xi = parent_orbit_pts[pos];
            const uint32_t tot = tot_all[xi];
            if (is_erased_orb_w[pos]) {
                lam_orb_surv_w[pos] = 0u;
                lam_orb_d_inv_w[pos] = tab.exp_val[65535u - tot];
            } else {
                lam_orb_surv_w[pos] = tab.exp_val[tot];
                lam_orb_d_inv_w[pos] = 0u;
            }
        }

        // 32-lane VEX GFNI Hasse logarithmic derivative (reuses erased_pts after FWHT completes!)
        uint8_t* t_e = reinterpret_cast<uint8_t*>(erased_pts);
        uint8_t* n_e = t_e + 32768u;
        size_t n_e_orb = 0;
        for (uint32_t pos = 0; pos < 32768u; ++pos) {
            if (is_erased_orb_w[pos]) {
                t_e[n_e_orb] = orb_a1[pos];
                n_e[n_e_orb] = orb_norm[pos];
                ++n_e_orb;
            }
        }
        alignas(32) uint8_t log_der[256];
        hasse_log_deriv_gfni(beta_256.data(), beta2_256.data(), t_e, n_e, n_e_orb, log_der);

        for (uint32_t r = 0; r < 256u; ++r) {
            const uint8_t beta = beta_256[r];
            const uint16_t v16 = tab.exp_val[tot_all[beta]];
            const uint8_t v_r = tower_lo(v16);
            assert(tower_hi(v16) == 0u);
            const uint8_t v_der = gf256_mul(v_r, log_der[r]);
            if (loc.is_erased_hasse[r]) {
                loc.lam_h0[r] = 0u;
                loc.lam_h1[r] = 0u;
                loc.lam_h2_inv[r] = gf256_inv(v_r);
                loc.lam_h3[r] = v_der;
            } else {
                loc.lam_h0[r] = v_r;
                loc.lam_h1[r] = v_der;
                loc.lam_h2_inv[r] = 0u;
                loc.lam_h3[r] = 0u;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Per-Tile Decode — Mode A (N <= 32,640: Alg-4, Alg-5, MidRateFull)
    //   100% Remainder-space arithmetic via make_rem_twiddle + fused 1-pass load/reveal!
    // ------------------------------------------------------------------------
    CHEETAH_NOINLINE void decode_modeA_tile_coop(uint8_t* const* shards,
                                                  const uint8_t* erased_mask,
                                                  const ModeALocator& loc,
                                                  DecodeMode mode,
                                                  size_t byte_off,
                                                  size_t plane_bytes,
                                                  uint8_t* slot_ws,
                                                  uint32_t tid,
                                                  uint32_t team_size,
                                                  SpinBarrier* bar,
                                                  const V3bVerifyCtx* vctx = nullptr) const noexcept {
        const size_t row_stride = slab_row_stride(blk_M, plane_bytes);
        const size_t row_bytes = static_cast<size_t>(blk_M) * plane_bytes;
        const size_t slab_sz = slab_total_bytes(blk_M, plane_bytes);
        uint8_t* slabA = slot_ws;
        uint8_t* slabB = slabA + slab_sz;
        uint8_t* team_scratch = slabB + slab_sz;

        auto load_rem_orbit = [&](uint32_t global_pos, uint8_t* lo, uint8_t* hi) -> bool {
            const int32_t s = orbit_pos_to_shard[global_pos];
            if (s < 0) return false;
            const uint8_t tog = point_evaluated ? a0_tilde[global_pos & 127u] : uint8_t{0u};
            v3b_load_orbit_gf16_avx2(lo, hi, shards[s] + byte_off, plane_bytes, wire_is_planar, tog);
            return true;
        };

        auto load_weighted_rem_orbit = [&](uint32_t global_pos, uint8_t* lo, uint8_t* hi) -> bool {
            const int32_t s = orbit_pos_to_shard[global_pos];
            if (s < 0) return false;
            const uint32_t j = global_pos & 127u;
            const uint8_t tog = point_evaluated ? a0_tilde[j] : uint8_t{0u};
            const TowerTwiddle tw = make_rem_twiddle(loc.lam[global_pos], a0_tilde[j], y_tilde[j]);
            v3b_load_orbit_weighted_gf16_avx2(lo, hi, shards[s] + byte_off, plane_bytes, wire_is_planar, tog, tw);
            return true;
        };

        const auto& coset_need_out = (mode == DecodeMode::RecoverAllErased)
            ? loc.coset_has_erased_all : loc.coset_has_erased_data;

        if (profile == Regime2ARateProfile::MidRateFull) {
            inverse_block_coop(
                slabA, 0u, n_par_M, plane_bytes, false,
                team_scratch, tid, team_size, bar,
                [&](uint32_t pos, uint8_t* lo, uint8_t* hi) -> bool {
                    if (loc.is_erased[pos] || ctx_up.points[pos >> 7] == 0u) return false;
                    return load_weighted_rem_orbit(pos, lo, hi);
                },
                [](uint32_t, uint8_t*) {});

            formal_deriv_block_coop(slabB, slabA, n_par_M, plane_bytes, tid, team_size, bar);

            forward_block_coop(
                slabB, 0u, n_par_M, plane_bytes, false,
                team_scratch, tid, team_size, bar,
                [&](uint32_t m) { return coset_need_out[m] != 0u; },
                [&](uint32_t pos, const uint8_t* lo, const uint8_t* hi) {
                    if (!loc.is_erased[pos]) return;
                    const int32_t s = orbit_pos_to_shard[pos];
                    if (s < 0) return;
                    if (mode == DecodeMode::RecoverDataOnly && static_cast<uint32_t>(s) >= K) return;
                    const uint32_t j = pos & 127u;
                    const TowerTwiddle tw = make_rem_twiddle(loc.lam_d_inv[pos], a0_tilde[j], y_tilde[j]);
                    const uint8_t tog = point_evaluated ? a0_tilde[j] : uint8_t{0u};
                    emit_reveal_orbit_gf16(shards[s] + byte_off, lo, hi, plane_bytes, tw, tog,
                                           vctx);
                },
                [](uint32_t, const uint8_t*) {});
            return;
        }

        if (profile == Regime2ARateProfile::LowRate) {
            if (loc.has_erased_data) {
                inverse_block_coop(
                    slabB, 0u, blk_M, plane_bytes, false,
                    team_scratch, tid, team_size, bar,
                    [&](uint32_t pos, uint8_t* lo, uint8_t* hi) -> bool {
                        if (loc.is_erased[pos] || ctx_up.points[pos >> 7] == 0u) return false;
                        return load_weighted_rem_orbit(pos, lo, hi);
                    },
                    [](uint32_t, uint8_t*) {});
                formal_deriv_block_coop(slabA, slabB, blk_M, plane_bytes, tid, team_size, bar);

                const uint8_t c_blk = ctx_up.c[static_cast<size_t>(blk_dim_M)];
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    const uint32_t blk_base = blk * blk_orbits;
                    inverse_block_coop(
                        slabB, blk * blk_M, blk_M, plane_bytes, false,
                        team_scratch, tid, team_size, bar,
                        [&](uint32_t local_pos, uint8_t* lo, uint8_t* hi) -> bool {
                            const uint32_t pos = blk_base + local_pos;
                            if (loc.is_erased[pos] || ctx_up.points[pos >> 7] == 0u) return false;
                            return load_weighted_rem_orbit(pos, lo, hi);
                        },
                        [](uint32_t, uint8_t*) {});
                    const uint8_t shift_y = ctx_up.subsp_pts[blk * blk_M];
                    const uint8_t s_shift = ctx_up.eval_s(blk_dim_M, shift_y);
                    const uint8_t factor = gf256_div(c_blk, s_shift);
                    for (uint32_t k = tid; k < 256u; k += team_size) {
                        const size_t off = static_cast<size_t>(k) * row_stride;
                        gf8_xor_scale_acc_avx2(slabA + off, slabB + off, row_bytes, factor);
                    }
                    team_sync(bar);
                }

                forward_block_coop(
                    slabA, 0u, blk_M, plane_bytes, false,
                    team_scratch, tid, team_size, bar,
                    [&](uint32_t m) { return loc.coset_has_erased_data[m] != 0u; },
                    [&](uint32_t pos, const uint8_t* lo, const uint8_t* hi) {
                        if (!loc.is_erased[pos]) return;
                        const int32_t s = orbit_pos_to_shard[pos];
                        if (s < 0 || static_cast<uint32_t>(s) >= K) return;
                        const uint32_t j = pos & 127u;
                        const TowerTwiddle tw = make_rem_twiddle(loc.lam_d_inv[pos], a0_tilde[j], y_tilde[j]);
                        const uint8_t tog = point_evaluated ? a0_tilde[j] : uint8_t{0u};
                        emit_reveal_orbit_gf16(shards[s] + byte_off, lo, hi, plane_bytes, tw, tog,
                                               vctx);
                    },
                    [](uint32_t, const uint8_t*) {});
            }

            if (loc.need_parity_reencode) {
                encode_tile_coop(V3bPtrSlice{const_cast<const uint8_t* const*>(shards), nullptr},
                                 shards + K, nullptr, byte_off, plane_bytes, slot_ws, tid,
                                 team_size, bar, erased_mask + K, vctx);
            }
            return;
        }

        // Alg-5 High-Rate Decoder (100% Remainder space!)
        if (loc.has_erased_data) {
            for (uint32_t k = tid; k < 256u; k += team_size) {
                std::memset(slabA + static_cast<size_t>(k) * row_stride, 0, row_bytes);
            }
            team_sync(bar);

            // Step 1: Sum block IFFTs over blocks 1..num_blocks-1 (zeroing virt_erased!)
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t blk_base = blk * blk_orbits;
                uint32_t blk_last_m = 0u;
                for (uint32_t m = 0u; m < blk_M; ++m) {
                    const uint32_t base = blk_base + 128u * m;
                    for (uint32_t j = 0u; j < 128u; ++j) {
                        const uint32_t pos = base + j;
                        if (!loc.is_virt[pos] && orbit_pos_to_shard[pos] >= 0) {
                            blk_last_m = m + 1u;
                            break;
                        }
                    }
                }
                if (blk_last_m == 0u) continue;
                inverse_block_coop(
                    slabB, blk * blk_M, blk_M, plane_bytes, false,
                    team_scratch, tid, team_size, bar,
                    [&](uint32_t local_pos, uint8_t* lo, uint8_t* hi) -> bool {
                        const uint32_t pos = blk_base + local_pos;
                        if (loc.is_virt[pos]) return false;
                        return load_rem_orbit(pos, lo, hi);
                    },
                    [](uint32_t, uint8_t*) {},
                    nullptr, blk_last_m);
                for (uint32_t k = tid; k < 256u; k += team_size) {
                    const size_t off = static_cast<size_t>(k) * row_stride;
                    gf8_xor_avx2(slabA + off, slabB + off, row_bytes);
                }
                team_sync(bar);
            }

            // Step 2: Evaluate h_later on Block 0, cancel ftilde[0..blk_orbits), multiply by lam in Rem space!
            // Note: slabB >= 2 * blk_orbits * plane_bytes, and Step 3 skips all virt/zero slots so no memset needed!
            uint8_t* z_eval0_lo = slabB;
            uint8_t* z_eval0_hi = slabB + static_cast<size_t>(blk_orbits) * plane_bytes;

            forward_block_coop(
                slabA, 0u, blk_M, plane_bytes, false,
                team_scratch, tid, team_size, bar,
                [&](uint32_t m) { return loc.coset_has_surv_virt[m] != 0u; },
                [&](uint32_t pos, const uint8_t* h_lo, const uint8_t* h_hi) {
                    if (loc.is_virt[pos] || ctx_up.points[pos >> 7] == 0u) return;
                    uint8_t* zlo = z_eval0_lo + static_cast<size_t>(pos) * plane_bytes;
                    uint8_t* zhi = z_eval0_hi + static_cast<size_t>(pos) * plane_bytes;
                    if (load_rem_orbit(pos, zlo, zhi)) {
                        gf8_xor_avx2(zlo, h_lo, plane_bytes);
                        gf8_xor_avx2(zhi, h_hi, plane_bytes);
                    } else {
                        std::memcpy(zlo, h_lo, plane_bytes);
                        std::memcpy(zhi, h_hi, plane_bytes);
                    }
                    const uint32_t j = pos & 127u;
                    const TowerTwiddle tw = make_rem_twiddle(loc.lam[pos], a0_tilde[j], y_tilde[j]);
                    tower_mul_planar_const_avx2(zlo, zhi, zlo, zhi, plane_bytes, tw);
                },
                [](uint32_t, const uint8_t*) {});

            // Step 3: Invert z_eval0 -> z_coeffs in slabA!
            uint32_t z0_last_m = 0u;
            for (uint32_t m = 0u; m < blk_M; ++m) {
                if (loc.coset_has_surv_virt[m]) z0_last_m = m + 1u;
            }
            inverse_block_coop(
                slabA, 0u, blk_M, plane_bytes, false,
                team_scratch, tid, team_size, bar,
                [&](uint32_t pos, uint8_t* lo, uint8_t* hi) -> bool {
                    if (loc.is_virt[pos] || ctx_up.points[pos >> 7] == 0u) return false;
                    std::memcpy(lo, z_eval0_lo + static_cast<size_t>(pos) * plane_bytes, plane_bytes);
                    std::memcpy(hi, z_eval0_hi + static_cast<size_t>(pos) * plane_bytes, plane_bytes);
                    return true;
                },
                [](uint32_t, uint8_t*) {},
                nullptr, z0_last_m);

            // Step 4: Evaluate z_coeffs ONLY on data blocks & cosets with missing data orbits!
            const uint8_t c_n = ctx_up.c[static_cast<size_t>(n_dim_M)];
            const uint8_t p_nt = ctx_up.normalizer_p(n_par_M - blk_M);
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t blk_coset = blk * blk_M;
                bool has_missing = false;
                for (uint32_t m = 0u; m < blk_M; ++m) {
                    if (loc.coset_has_erased_data[blk_coset + m]) { has_missing = true; break; }
                }
                if (!has_missing) continue;
                for (uint32_t k = tid; k < 256u; k += team_size) {
                    const size_t off = static_cast<size_t>(k) * row_stride;
                    std::memcpy(slabB + off, slabA + off, row_bytes);
                }
                team_sync(bar);
                const uint32_t blk_base = blk * blk_orbits;
                const uint8_t s_blk = ctx_up.eval_s(blk_dim_M, ctx_up.subsp_pts[blk_coset]);
                const uint8_t blk_factor = gf256_div(c_n, gf256_mul(p_nt, s_blk));
                forward_block_coop(
                    slabB, blk_coset, blk_M, plane_bytes, false,
                    team_scratch, tid, team_size, bar,
                    [&](uint32_t m) { return loc.coset_has_erased_data[blk_coset + m] != 0u; },
                    [&](uint32_t local_pos, const uint8_t* lo, const uint8_t* hi) {
                        const uint32_t pos = blk_base + local_pos;
                        if (!loc.is_erased[pos]) return;
                        const int32_t s = orbit_pos_to_shard[pos];
                        if (s < 0 || static_cast<uint32_t>(s) >= K) return;
                        const uint32_t j = pos & 127u;
                        const uint16_t reveal = tower_mul(blk_factor, loc.lam_d_inv[pos], alpha);
                        const TowerTwiddle tw = make_rem_twiddle(reveal, a0_tilde[j], y_tilde[j]);
                        const uint8_t tog = point_evaluated ? a0_tilde[j] : uint8_t{0u};
                        emit_reveal_orbit_gf16(shards[s] + byte_off, lo, hi, plane_bytes, tw, tog,
                                               vctx);
                    },
                    [](uint32_t, const uint8_t*) {});
            }
        }

        if (loc.need_parity_reencode) {
            encode_tile_coop(V3bPtrSlice{const_cast<const uint8_t* const*>(shards), nullptr},
                             shards + K, nullptr, byte_off, plane_bytes, slot_ws, tid, team_size,
                             bar, erased_mask + K, vctx);
        }
    }

    // ------------------------------------------------------------------------
    // Per-Tile Decode — Mode B (N in (32,640, 32,896] or Hasse-promoted!)
    //   Exact Full-Parent Hybrid Orbit + Multiplicity-2 Hasse Recovery (H^[0..3])!
    // ------------------------------------------------------------------------
    CHEETAH_NOINLINE void decode_modeB_tile_coop(uint8_t* const* shards,
                                                  const ModeBLocator& loc,
                                                  DecodeMode mode,
                                                  size_t byte_off,
                                                  size_t plane_bytes,
                                                  uint8_t* slot_ws,
                                                  uint32_t tid,
                                                  uint32_t team_size,
                                                  SpinBarrier* bar,
                                                  const V3bVerifyCtx* vctx = nullptr) const noexcept {
        constexpr uint32_t kFullM = 256u;
        const size_t full_row_stride = slab_row_stride(kFullM, plane_bytes);
        const size_t slab_sz = slab_total_bytes(kFullM, plane_bytes);
        uint8_t* slabA = slot_ws;             // phat_main (256 x 256)
        uint8_t* slabB = slabA + slab_sz;     // formal deriv Z (256 x 256)
        uint8_t* team_scratch = slabB + slab_sz;
        uint8_t* hasse_ws = team_scratch + align64_sz(static_cast<size_t>(team_size) * kThreadScratchRows * plane_bytes);
        uint8_t* phat_h1 = hasse_ws;
        uint8_t* q_mon[4] = {
            hasse_ws + 1u * 256u * plane_bytes,
            hasse_ws + 2u * 256u * plane_bytes,
            hasse_ws + 3u * 256u * plane_bytes,
            hasse_ws + 4u * 256u * plane_bytes
        };
        uint8_t* main_hd[4] = {
            nullptr,
            hasse_ws + 5u * 256u * plane_bytes,
            hasse_ws + 6u * 256u * plane_bytes,
            hasse_ws + 7u * 256u * plane_bytes
        };
        uint8_t* phat_top_mon = hasse_ws + 8u * 256u * plane_bytes;
        uint8_t* top_hd1 = hasse_ws + 9u * 256u * plane_bytes;
        uint8_t* top_hd2 = hasse_ws + 10u * 256u * plane_bytes;

        uint8_t* my_tmp_lo = team_scratch + (static_cast<size_t>(tid) * kThreadScratchRows + 256u) * plane_bytes;
        uint8_t* my_tmp_hi = my_tmp_lo + plane_bytes;

        // 1. Precompute weighted Hasse P_hat'(beta) on surviving Hasse points
        for (uint32_t r = tid; r < 256u; r += team_size) {
            uint8_t* dst = phat_h1 + static_cast<size_t>(r) * plane_bytes;
            if (loc.is_erased_hasse[r]) {
                std::memset(dst, 0, plane_bytes);
            } else {
                const int32_t s = hasse_r_to_shard[r];
                assert(s >= 0);
                load_shard_gf16_planar_avx2(my_tmp_lo, my_tmp_hi, shards[s] + byte_off, plane_bytes, wire_is_planar);
                gf8_scale_avx2(dst, my_tmp_hi, plane_bytes, loc.lam_h0[r]);
                gf8_xor_scale_acc_avx2(dst, my_tmp_lo, plane_bytes, loc.lam_h1[r]);
            }
        }
        team_sync(bar);

        // 2. Interpolate phat_main(x) (deg < 65,536) via ONE Full-Parent Variant-3B Inverse!
        inverse_block_coop(
            slabA, 0u, kFullM, plane_bytes, true,
            team_scratch, tid, team_size, bar,
            [&](uint32_t pos, uint8_t* lo, uint8_t* hi) -> bool {
                if (loc.is_erased_orb[pos]) return false;
                const int32_t s = orbit_pos_to_shard[pos];
                if (s < 0) return false;
                const uint32_t j = pos & 127u;
                const uint8_t tog = point_evaluated ? a0_tilde[j] : uint8_t{0u};
                const TowerTwiddle tw = make_rem_twiddle(loc.lam_orb_surv[pos], a0_tilde[j], y_tilde[j]);
                v3b_load_orbit_weighted_gf16_avx2(lo, hi, shards[s] + byte_off, plane_bytes,
                                                  wire_is_planar, tog, tw);
                return true;
            },
            [&](uint32_t r, uint8_t* lo) {
                if (loc.is_erased_hasse[r]) {
                    std::memset(lo, 0, plane_bytes);
                    return;
                }
                const int32_t s = hasse_r_to_shard[r];
                assert(s >= 0);
                load_shard_gf16_planar_avx2(lo, my_tmp_hi, shards[s] + byte_off, plane_bytes, wire_is_planar);
                gf8_scale_avx2(lo, lo, plane_bytes, loc.lam_h0[r]);
            });

        // 3. Extract Q_m[k] using precomputed sparse top_taylor coefficients!
        const int max_ord = loc.need_hasse_rec ? 3 : 1;
        for (uint32_t k = tid; k < 256u; k += team_size) {
            const uint8_t* row = slabA + static_cast<size_t>(k) * full_row_stride;
            for (int m = 0; m <= max_ord; ++m) {
                uint8_t* qmk = q_mon[m] + static_cast<size_t>(k) * plane_bytes;
                const auto& sp = up_top_taylor_sparse[static_cast<size_t>(m)];
                if (sp.empty()) {
                    std::memset(qmk, 0, plane_bytes);
                } else {
                    const auto first = sp[0];
                    const uint8_t* p0 = row + static_cast<size_t>(first.j) * plane_bytes;
                    if (first.c == 1u) std::memcpy(qmk, p0, plane_bytes);
                    else gf8_scale_avx2(qmk, p0, plane_bytes, first.c);
                    for (size_t idx = 1; idx < sp.size(); ++idx) {
                        const uint8_t* pj = row + static_cast<size_t>(sp[idx].j) * plane_bytes;
                        if (sp[idx].c == 1u) gf8_xor_avx2(qmk, pj, plane_bytes);
                        else gf8_xor_scale_acc_avx2(qmk, pj, plane_bytes, sp[idx].c);
                    }
                }
            }
        }
        team_sync(bar);

        // 4. Combine Hasse polynomials in monomial space and evaluate main_hd[1..max_ord](beta)!
        for (int ord = 1 + static_cast<int>(tid); ord <= max_ord; ord += static_cast<int>(team_size)) {
            uint8_t* dst = main_hd[ord];
            std::memcpy(dst, q_mon[ord], 256u * plane_bytes);
            for (int m = 0; m < ord; ++m) {
                const uint32_t r = static_cast<uint32_t>(ord - m);
                for (uint32_t k = 0; k + r < 256u; ++k) {
                    if ((k & r) == 0u) {
                        gf8_xor_avx2(dst + static_cast<size_t>(k) * plane_bytes,
                                     q_mon[m] + static_cast<size_t>(k + r) * plane_bytes, plane_bytes);
                    }
                }
            }
            monomial_to_cantor_gf256_avx2(dst, plane_bytes, plane_bytes, 256u);
            gf8_lch_fft_slab(ctx_h256, dst, plane_bytes, plane_bytes, 0u, 256u, kopts);
        }
        team_sync(bar);

        // 5. Recover P_hat_top(beta) = phat_h1(beta) ^ main_hd[1](beta) -> monomial coeffs!
        if (tid == 0u) {
            for (uint32_t r = 0; r < 256u; ++r) {
                uint8_t* dst = phat_top_mon + static_cast<size_t>(r) * plane_bytes;
                std::memcpy(dst, phat_h1 + static_cast<size_t>(r) * plane_bytes, plane_bytes);
                gf8_xor_avx2(dst, main_hd[1] + static_cast<size_t>(r) * plane_bytes, plane_bytes);
            }
            gf8_lch_ifft_slab(ctx_h256, phat_top_mon, plane_bytes, plane_bytes, 0u, 256u, kopts);
            cantor_to_monomial_gf256_avx2(phat_top_mon, plane_bytes, plane_bytes, 256u);
        }
        team_sync(bar);

        // 6. Recover erased ORBIT shards (skipping ALL cosets without target outputs!)
        if (loc.need_orb_rec) {
            formal_deriv_block_coop(slabB, slabA, kFullM, plane_bytes, tid, team_size, bar);
            for (uint32_t k = tid; k < 256u; k += team_size) {
                gf8_xor_avx2(slabB + static_cast<size_t>(k) * full_row_stride,
                             phat_top_mon + static_cast<size_t>(k) * plane_bytes, plane_bytes);
            }
            team_sync(bar);

            const auto& coset_need = (mode == DecodeMode::RecoverAllErased)
                ? loc.coset_has_erased_all : loc.coset_has_erased_data;

            forward_block_coop(
                slabB, 0u, kFullM, plane_bytes, false,
                team_scratch, tid, team_size, bar,
                [&](uint32_t m) { return coset_need[m] != 0u; },
                [&](uint32_t pos, const uint8_t* lo, const uint8_t* hi) {
                    if (!loc.is_erased_orb[pos]) return;
                    const int32_t s = orbit_pos_to_shard[pos];
                    if (s < 0) return;
                    if (mode == DecodeMode::RecoverDataOnly && static_cast<uint32_t>(s) >= K) return;
                    const uint32_t j = pos & 127u;
                    const TowerTwiddle tw = make_rem_twiddle(loc.lam_orb_d_inv[pos], a0_tilde[j], y_tilde[j]);
                    const uint8_t tog = point_evaluated ? a0_tilde[j] : uint8_t{0u};
                    emit_reveal_orbit_gf16(shards[s] + byte_off, lo, hi, plane_bytes, tw, tog,
                                           vctx);
                },
                [](uint32_t, const uint8_t*) {});
        }

        // 7. Recover erased HASSE shards using exact H^[2] & H^[3]
        if (loc.need_hasse_rec) {
            if (tid == 0u) {
                std::memset(top_hd1, 0, 256u * plane_bytes);
                std::memset(top_hd2, 0, 256u * plane_bytes);
                for (uint32_t k = 0; k < 256u; ++k) {
                    if ((k & 1u) == 0u && k + 1u < 256u) {
                        std::memcpy(top_hd1 + static_cast<size_t>(k) * plane_bytes,
                                    phat_top_mon + static_cast<size_t>(k + 1u) * plane_bytes, plane_bytes);
                    }
                    if ((k & 2u) == 0u && k + 2u < 256u) {
                        std::memcpy(top_hd2 + static_cast<size_t>(k) * plane_bytes,
                                    phat_top_mon + static_cast<size_t>(k + 2u) * plane_bytes, plane_bytes);
                    }
                }
                monomial_to_cantor_gf256_avx2(top_hd1, plane_bytes, plane_bytes, 256u);
                gf8_lch_fft_slab(ctx_h256, top_hd1, plane_bytes, plane_bytes, 0u, 256u, kopts);
                monomial_to_cantor_gf256_avx2(top_hd2, plane_bytes, plane_bytes, 256u);
                gf8_lch_fft_slab(ctx_h256, top_hd2, plane_bytes, plane_bytes, 0u, 256u, kopts);
            }
            team_sync(bar);

            for (uint32_t r = tid; r < 256u; r += team_size) {
                if (!loc.is_erased_hasse[r]) continue;
                const int32_t s = hasse_r_to_shard[r];
                if (s < 0) continue;
                if (mode == DecodeMode::RecoverDataOnly && static_cast<uint32_t>(s) >= K) continue;
                std::memcpy(my_tmp_lo, main_hd[2] + static_cast<size_t>(r) * plane_bytes, plane_bytes);
                gf8_xor_avx2(my_tmp_lo, top_hd1 + static_cast<size_t>(r) * plane_bytes, plane_bytes);
                std::memcpy(my_tmp_hi, main_hd[3] + static_cast<size_t>(r) * plane_bytes, plane_bytes);
                gf8_xor_avx2(my_tmp_hi, top_hd2 + static_cast<size_t>(r) * plane_bytes, plane_bytes);
                gf8_scale_avx2(my_tmp_lo, my_tmp_lo, plane_bytes, loc.lam_h2_inv[r]);
                gf8_xor_scale_acc_avx2(my_tmp_hi, my_tmp_lo, plane_bytes, loc.lam_h3[r]);
                gf8_scale_avx2(my_tmp_hi, my_tmp_hi, plane_bytes, loc.lam_h2_inv[r]);
                emit_shard_gf16(shards[s] + byte_off, my_tmp_lo, my_tmp_hi, plane_bytes, vctx);
            }
            team_sync(bar);
        }
    }

    size_t encode_fallback_ws_bytes() const noexcept {
        return align64_sz(static_cast<size_t>(N) * sizeof(uint8_t*)) +
               align64_sz(static_cast<size_t>(N));
    }

    size_t locator_ws_bytes() const noexcept {
        if (!hasse_mode) {
            return align64_sz(static_cast<size_t>(n_par_orbits) * sizeof(uint16_t)) * 2u +
                   align64_sz(static_cast<size_t>(n_par_orbits)) * 2u +
                   align64_sz(65536u * sizeof(uint16_t)) * 2u +
                   align64_sz(65536u * sizeof(uint32_t));
        }
        return align64_sz(32768u * sizeof(uint16_t)) * 2u +
               align64_sz(32768u) +
               align64_sz(65792u * sizeof(uint16_t)) +
               align64_sz(65536u * sizeof(uint16_t));
    }

    uint32_t enc_work_M() const noexcept {
        return hasse_mode ? (hasse_direct_high ? blk_M : 256u) : blk_M;
    }

    uint32_t dec_work_M() const noexcept {
        return hasse_mode ? 256u : blk_M;
    }

    size_t slot_ws_bytes_for(uint32_t work_M, size_t plane_bytes, uint32_t team_sz) const noexcept {
        size_t row_raw = 0u, row_stride = 0u, slab_raw = 0u, slab_sz = 0u, two_slabs = 0u;
        if (!checked_mul_sz(static_cast<size_t>(work_M), plane_bytes, row_raw)) {
            return kWorkspaceOverflow;
        }
        if (row_raw >= 1024u && (row_raw & 1023u) == 0u) {
            if (!checked_add_sz(row_raw, size_t{64u}, row_stride)) return kWorkspaceOverflow;
        } else {
            row_stride = row_raw;
        }
        if (!checked_mul_sz(size_t{256u}, row_stride, slab_raw) ||
            !checked_align64_sz(slab_raw, slab_sz) ||
            !checked_mul_sz(size_t{2u}, slab_sz, two_slabs)) {
            return kWorkspaceOverflow;
        }
        size_t t_rows = 0u, t_bytes = 0u, team_sc = 0u;
        if (!checked_mul_sz(static_cast<size_t>(team_sz), kThreadScratchRows, t_rows) ||
            !checked_mul_sz(t_rows, plane_bytes, t_bytes) ||
            !checked_align64_sz(t_bytes, team_sc)) {
            return kWorkspaceOverflow;
        }
        size_t extra = 0u;
        if (hasse_mode) {
            const size_t e_cnt = std::max<size_t>(static_cast<size_t>(team_sz), 11u);
            size_t e_rows = 0u, e_bytes = 0u;
            if (!checked_mul_sz(e_cnt, size_t{256u}, e_rows) ||
                !checked_mul_sz(e_rows, plane_bytes, e_bytes) ||
                !checked_align64_sz(e_bytes, extra)) {
                return kWorkspaceOverflow;
            }
        }
        size_t s1 = 0u, total = 0u;
        if (!checked_add_sz(two_slabs, team_sc, s1) || !checked_add_sz(s1, extra, total)) {
            return kWorkspaceOverflow;
        }
        return total;
    }

    size_t slot_ws_bytes(size_t plane_bytes, uint32_t team_sz) const noexcept {
        return slot_ws_bytes_for(dec_work_M(), plane_bytes, team_sz);
    }

    size_t choose_plane_tile_for(uint32_t work_M, size_t shard_bytes,
                                 ParallelStrategy strat, uint32_t num_slots) const noexcept {
        const size_t total_plane = shard_bytes / 2u;
        if (total_plane == 0u) return 32u;
        size_t req_plane = std::max<size_t>(32u, align64_sz(max_plane_tile * 2u) / 2u);
        req_plane = (req_plane / 32u) * 32u;
        if (req_plane < 32u) req_plane = 32u;
        size_t cap = 2048u;
        if (strat == ParallelStrategy::ShardChunkParallel && num_slots > 1u) {
            if (work_M >= 128u) cap = 32u;
            else if (work_M >= 32u) cap = 64u;
            else if (work_M >= 8u) cap = 256u;
            else cap = 512u;
        } else {
            // Keep 2 * slab <= 16 MiB (fits in 32 MiB CCD L3!) while maximizing HW stream length
            if (work_M >= 128u) cap = 128u;
            else if (work_M >= 32u) cap = 512u;
            else cap = 1024u;
        }
        return std::min({total_plane, req_plane, cap});
    }

    // Shared direct-encode dispatch (supports optional parity_write_mask for const-safe decode fastpath)
    CodecStatus dispatch_direct_encode(V3bPtrSlice data_shards,
                                       uint8_t* const* parity_shards,
                                       const void* const* verify_rec_shards,
                                       size_t shard_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool,
                                       ParallelStrategy strat,
                                       const uint8_t* parity_write_mask,
                                       size_t base_byte_off = 0u,
                                       const V3bVerifyCtx* vctx = nullptr) const noexcept {
        const uint32_t wm = enc_work_M();
        const size_t base_off = encode_fallback_ws_bytes() + align64_sz(locator_ws_bytes());
        uint8_t* base_ws = workspace.data() + base_off;
        const size_t avail_ws = workspace.capacity_bytes() - base_off;

        const bool use_pool = (pool != nullptr && pool->num_threads() > 1u &&
                               strat != ParallelStrategy::SingleThread);
        const size_t num_stripes = shard_bytes / 64u;
        const bool do_sfence = (use_nt_stores && vctx == nullptr);

        auto run_single = [&]() noexcept {
            size_t p_tile = choose_plane_tile_for(wm, shard_bytes, ParallelStrategy::SingleThread, 1u);
            while (p_tile > 32u && !v3b_slot_fits_one(slot_ws_bytes_for(wm, p_tile, 1u), avail_ws)) {
                p_tile = shrink_plane_tile_32(p_tile);
            }
            const size_t tile_b = 2u * p_tile;
            for (size_t off = 0; off < shard_bytes; ) {
                if (vctx && vctx->mismatch->load(std::memory_order_relaxed) != 0u) return;
                const size_t cur_b = std::min(tile_b, shard_bytes - off);
                encode_tile_coop(data_shards, parity_shards, verify_rec_shards, base_byte_off + off,
                                 cur_b / 2u, base_ws, 0u, 1u, nullptr, parity_write_mask, vctx);
                off += cur_b;
            }
            if (do_sfence) sfence();
        };

        if (!use_pool) {
            run_single();
            return CodecStatus::Ok;
        }

        if (strat == ParallelStrategy::ShardChunkParallel && num_stripes >= 2u) {
            const uint32_t req_slots = static_cast<uint32_t>(std::min<size_t>(pool->num_threads(), num_stripes));
            size_t p_tile = choose_plane_tile_for(wm, shard_bytes, strat, req_slots);
            size_t s_sz = 0u;
            bool s_ok = v3b_slot_aligned(slot_ws_bytes_for(wm, p_tile, 1u), s_sz);
            while (p_tile > 32u && (!s_ok || !v3b_slots_fit(req_slots, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v3b_slot_aligned(slot_ws_bytes_for(wm, p_tile, 1u), s_sz);
            }
            const uint32_t max_fit = (s_ok && s_sz > 0u)
                ? static_cast<uint32_t>(std::min<size_t>(avail_ws / s_sz, std::numeric_limits<uint32_t>::max()))
                : 0u;
            const uint32_t active_slots = static_cast<uint32_t>(
                std::min<size_t>({static_cast<size_t>(pool->num_threads()), num_stripes, static_cast<size_t>(max_fit)}));
            if (active_slots >= 2u) {
                pool->dispatch_shard_chunk_parallel(active_slots, [&](const ThreadContext& ctx,
                                                                      size_t cb, size_t ce) {
                    uint8_t* my_ws = base_ws + static_cast<size_t>(ctx.global_tid) * s_sz;
                    const size_t s_beg = v3b_mul_div_u32(num_stripes, cb, active_slots);
                    const size_t s_end = v3b_mul_div_u32(num_stripes, ce, active_slots);
                    const size_t sb = s_beg * 64u;
                    const size_t se = std::min(shard_bytes, s_end * 64u);
                    const size_t tile_b = 2u * p_tile;
                    for (size_t off = sb; off < se; ) {
                        if (vctx && vctx->mismatch->load(std::memory_order_relaxed) != 0u) return;
                        const size_t cur_b = std::min(tile_b, se - off);
                        encode_tile_coop(data_shards, parity_shards, verify_rec_shards,
                                         base_byte_off + off, cur_b / 2u, my_ws, 0u, 1u, nullptr,
                                         parity_write_mask, vctx);
                        off += cur_b;
                    }
                    if (do_sfence) sfence();
                });
                return CodecStatus::Ok;
            }
        }

        if (strat == ParallelStrategy::Hybrid2DCCD || strat == ParallelStrategy::ShardChunkParallel) {
            const uint32_t n_ccds = pool->num_active_ccds();
            const uint32_t max_team = max_pool_ccd_team(*pool);
            size_t p_tile = choose_plane_tile_for(wm, shard_bytes, ParallelStrategy::Hybrid2DCCD, n_ccds);
            size_t s_sz = 0u;
            bool s_ok = v3b_slot_aligned(slot_ws_bytes_for(wm, p_tile, max_team), s_sz);
            while (p_tile > 32u && (!s_ok || !v3b_slots_fit(n_ccds, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v3b_slot_aligned(slot_ws_bytes_for(wm, p_tile, max_team), s_sz);
            }
            if (s_ok && v3b_slots_fit(n_ccds, s_sz, avail_ws)) {
                pool->dispatch_2d_ccd_hybrid(num_stripes, [&](const ThreadContext& ctx,
                                                              size_t sb_str, size_t se_str) {
                    uint8_t* ccd_ws = base_ws + static_cast<size_t>(ctx.ccd_index) * s_sz;
                    const size_t sb = sb_str * 64u;
                    const size_t se = se_str * 64u;
                    const size_t tile_b = 2u * p_tile;
                    for (size_t off = sb; off < se; ) {
                        const size_t cur_b = std::min(tile_b, se - off);
                        encode_tile_coop(data_shards, parity_shards, verify_rec_shards,
                                         base_byte_off + off, cur_b / 2u, ccd_ws, ctx.local_tid,
                                         ctx.ccd_team_size, ctx.ccd_barrier, parity_write_mask,
                                         vctx);
                        off += cur_b;
                    }
                    if (do_sfence) sfence();
                });
                return CodecStatus::Ok;
            }
        }

        // ButterflyParallel
        {
            const uint32_t team_sz = pool->num_threads();
            size_t p_tile = choose_plane_tile_for(wm, shard_bytes, ParallelStrategy::ButterflyParallel, 1u);
            while (p_tile > 32u && !v3b_slot_fits_one(slot_ws_bytes_for(wm, p_tile, team_sz), avail_ws)) {
                p_tile = shrink_plane_tile_32(p_tile);
            }
            if (!v3b_slot_fits_one(slot_ws_bytes_for(wm, p_tile, team_sz), avail_ws)) {
                run_single();
                return CodecStatus::Ok;
            }
            const size_t tile_b = 2u * p_tile;
            pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
                for (size_t off = 0; off < shard_bytes; ) {
                    const size_t cur_b = std::min(tile_b, shard_bytes - off);
                    encode_tile_coop(data_shards, parity_shards, verify_rec_shards,
                                     base_byte_off + off, cur_b / 2u, base_ws, ctx.global_tid,
                                     ctx.num_threads, ctx.global_barrier, parity_write_mask, vctx);
                    off += cur_b;
                }
                if (do_sfence) sfence();
            });
        }
        return CodecStatus::Ok;
    }

    inline CodecStatus dispatch_direct_encode(const uint8_t* const* data_shards,
                                              uint8_t* const* parity_shards,
                                              size_t shard_bytes,
                                              CodecWorkspace& workspace,
                                              PinnedThreadPool* pool,
                                              ParallelStrategy strat,
                                              const uint8_t* parity_write_mask) const noexcept {
        return dispatch_direct_encode(V3bPtrSlice{data_shards, nullptr}, parity_shards, nullptr,
                                      shard_bytes, workspace, pool, strat, parity_write_mask);
    }

    // Shared decode tile dispatch using pre-populated ModeALocator / ModeBLocator
    CodecStatus dispatch_decode(uint8_t* const* shards,
                                const uint8_t* erased_mask,
                                const ModeALocator& locA,
                                const ModeBLocator& locB,
                                size_t shard_bytes,
                                CodecWorkspace& workspace,
                                PinnedThreadPool* pool,
                                ParallelStrategy strat,
                                DecodeMode mode,
                                size_t base_byte_off = 0u,
                                const V3bVerifyCtx* vctx = nullptr) const noexcept {
        const uint32_t wm = dec_work_M();
        const size_t fb_off = encode_fallback_ws_bytes();
        const size_t base_off = fb_off + align64_sz(locator_ws_bytes());
        uint8_t* base_ws = workspace.data() + base_off;
        const size_t avail_ws = workspace.capacity_bytes() - base_off;
        const bool do_sfence = (use_nt_stores && vctx == nullptr);

        auto run_tile = [&](size_t byte_off, size_t plane_bytes, uint8_t* slot_ws,
                            uint32_t tid, uint32_t team_sz, SpinBarrier* bar) {
            if (!hasse_mode) {
                decode_modeA_tile_coop(shards, erased_mask, locA, mode, byte_off, plane_bytes,
                                       slot_ws, tid, team_sz, bar, vctx);
            } else {
                decode_modeB_tile_coop(shards, locB, mode, byte_off, plane_bytes,
                                       slot_ws, tid, team_sz, bar, vctx);
            }
        };

        auto run_single = [&]() noexcept {
            size_t p_tile = choose_plane_tile_for(wm, shard_bytes, ParallelStrategy::SingleThread, 1u);
            while (p_tile > 32u && !v3b_slot_fits_one(slot_ws_bytes_for(wm, p_tile, 1u), avail_ws)) {
                p_tile = shrink_plane_tile_32(p_tile);
            }
            const size_t tile_b = 2u * p_tile;
            for (size_t off = 0; off < shard_bytes; ) {
                if (vctx && vctx->mismatch->load(std::memory_order_relaxed) != 0u) return;
                const size_t cur_b = std::min(tile_b, shard_bytes - off);
                run_tile(base_byte_off + off, cur_b / 2u, base_ws, 0u, 1u, nullptr);
                off += cur_b;
            }
            if (do_sfence) sfence();
        };

        const bool use_pool = (pool != nullptr && pool->num_threads() > 1u &&
                               strat != ParallelStrategy::SingleThread);
        const size_t num_stripes = shard_bytes / 64u;

        if (!use_pool) {
            run_single();
            return CodecStatus::Ok;
        }

        if (strat == ParallelStrategy::ShardChunkParallel && num_stripes >= 2u) {
            const uint32_t req_slots = static_cast<uint32_t>(std::min<size_t>(pool->num_threads(), num_stripes));
            size_t p_tile = choose_plane_tile_for(wm, shard_bytes, strat, req_slots);
            size_t s_sz = 0u;
            bool s_ok = v3b_slot_aligned(slot_ws_bytes_for(wm, p_tile, 1u), s_sz);
            while (p_tile > 32u && (!s_ok || !v3b_slots_fit(req_slots, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v3b_slot_aligned(slot_ws_bytes_for(wm, p_tile, 1u), s_sz);
            }
            const uint32_t max_fit = (s_ok && s_sz > 0u)
                ? static_cast<uint32_t>(std::min<size_t>(avail_ws / s_sz, std::numeric_limits<uint32_t>::max()))
                : 0u;
            const uint32_t active_slots = static_cast<uint32_t>(
                std::min<size_t>({static_cast<size_t>(pool->num_threads()), num_stripes, static_cast<size_t>(max_fit)}));
            if (active_slots >= 2u) {
                pool->dispatch_shard_chunk_parallel(active_slots, [&](const ThreadContext& ctx,
                                                                      size_t cb, size_t ce) {
                    uint8_t* my_ws = base_ws + static_cast<size_t>(ctx.global_tid) * s_sz;
                    const size_t s_beg = v3b_mul_div_u32(num_stripes, cb, active_slots);
                    const size_t s_end = v3b_mul_div_u32(num_stripes, ce, active_slots);
                    const size_t sb = s_beg * 64u;
                    const size_t se = std::min(shard_bytes, s_end * 64u);
                    const size_t tile_b = 2u * p_tile;
                    for (size_t off = sb; off < se; ) {
                        if (vctx && vctx->mismatch->load(std::memory_order_relaxed) != 0u) return;
                        const size_t cur_b = std::min(tile_b, se - off);
                        run_tile(base_byte_off + off, cur_b / 2u, my_ws, 0u, 1u, nullptr);
                        off += cur_b;
                    }
                    if (do_sfence) sfence();
                });
                return CodecStatus::Ok;
            }
        }

        if (strat == ParallelStrategy::Hybrid2DCCD || strat == ParallelStrategy::ShardChunkParallel) {
            const uint32_t n_ccds = pool->num_active_ccds();
            const uint32_t max_team = max_pool_ccd_team(*pool);
            size_t p_tile = choose_plane_tile_for(wm, shard_bytes, ParallelStrategy::Hybrid2DCCD, n_ccds);
            size_t s_sz = 0u;
            bool s_ok = v3b_slot_aligned(slot_ws_bytes_for(wm, p_tile, max_team), s_sz);
            while (p_tile > 32u && (!s_ok || !v3b_slots_fit(n_ccds, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v3b_slot_aligned(slot_ws_bytes_for(wm, p_tile, max_team), s_sz);
            }
            if (s_ok && v3b_slots_fit(n_ccds, s_sz, avail_ws)) {
                pool->dispatch_2d_ccd_hybrid(num_stripes, [&](const ThreadContext& ctx,
                                                              size_t sb_str, size_t se_str) {
                    uint8_t* ccd_ws = base_ws + static_cast<size_t>(ctx.ccd_index) * s_sz;
                    const size_t sb = sb_str * 64u;
                    const size_t se = se_str * 64u;
                    const size_t tile_b = 2u * p_tile;
                    for (size_t off = sb; off < se; ) {
                        const size_t cur_b = std::min(tile_b, se - off);
                        run_tile(base_byte_off + off, cur_b / 2u, ccd_ws,
                                 ctx.local_tid, ctx.ccd_team_size, ctx.ccd_barrier);
                        off += cur_b;
                    }
                    if (do_sfence) sfence();
                });
                return CodecStatus::Ok;
            }
        }

        // ButterflyParallel
        {
            const uint32_t team_sz = pool->num_threads();
            size_t p_tile = choose_plane_tile_for(wm, shard_bytes, ParallelStrategy::ButterflyParallel, 1u);
            while (p_tile > 32u && !v3b_slot_fits_one(slot_ws_bytes_for(wm, p_tile, team_sz), avail_ws)) {
                p_tile = shrink_plane_tile_32(p_tile);
            }
            if (!v3b_slot_fits_one(slot_ws_bytes_for(wm, p_tile, team_sz), avail_ws)) {
                run_single();
                return CodecStatus::Ok;
            }
            const size_t tile_b = 2u * p_tile;
            pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
                for (size_t off = 0; off < shard_bytes; ) {
                    const size_t cur_b = std::min(tile_b, shard_bytes - off);
                    run_tile(base_byte_off + off, cur_b / 2u, base_ws,
                             ctx.global_tid, ctx.num_threads, ctx.global_barrier);
                    off += cur_b;
                }
                if (do_sfence) sfence();
            });
        }
        return CodecStatus::Ok;
    }
};

// ============================================================================
// Regime2AVariant3BCodec Public Methods
// ============================================================================

Regime2AVariant3BCodec::Regime2AVariant3BCodec(const ScheduleConfig& sc,
                                               bool point_evaluated,
                                               Regime2AOptions opts)
    : cfg_(sc), impl_(std::make_unique<Impl>()) {
    if (sc.N < 2u || sc.N > 32896u || sc.K < 1u || sc.K >= sc.N) {
        throw std::invalid_argument("Regime2AVariant3BCodec: require 2 <= N <= 32896 and 1 <= K < N");
    }
    cfg_.M = sc.N - sc.K;
    cfg_.family = CodecFamily::Regime2A_FrobeniusARS;
    cfg_.symbol_bits = 16;

    auto& d = *impl_;
    d.kt = (opts.kernels != nullptr) ? opts.kernels : &r2a_default_kernels();
    d.N = cfg_.N;
    d.K = cfg_.K;
    d.M = cfg_.M;
    d.point_evaluated = point_evaluated;
    d.wire_is_planar = sc.use_planar_layout;
    d.use_nt_stores = opts.use_nt_stores;
    d.kopts = make_kernel_opts(cfg_, opts.fusion_depth, opts.use_nt_stores);
    d.alpha = gf65536_is_valid_alpha(sc.basis.tower_alpha) ? sc.basis.tower_alpha : kDefaultTowerAlpha;
    d.max_plane_tile = std::max<size_t>(32u, (sc.chunk_bytes / 64u) * 32u);

    // 1. Lower 7-dim Cantor basis on H_0 + completion to 8-dim Cantor basis on GF(2^8)
    std::array<uint8_t, 7> h0_vec{};
    if (is_valid_h0_cantor_basis(sc.basis.basis_vectors)) {
        for (int j = 0; j < 7; ++j) h0_vec[static_cast<size_t>(j)] = static_cast<uint8_t>(sc.basis.basis_vectors[static_cast<size_t>(j)]);
    } else {
        for (int j = 0; j < 7; ++j) h0_vec[static_cast<size_t>(j)] = kCanonicalCantorBasis8[static_cast<size_t>(j)];
    }
    for (int j = 0; j < 7; ++j) d.h256_basis[static_cast<size_t>(j)] = h0_vec[static_cast<size_t>(j)];
    uint8_t v7_0 = 0, v7_1 = 0;
    const bool ok_v7 = gf256_solve_artin_schreier(h0_vec[6], v7_0, v7_1);
    assert(ok_v7);
    (void)ok_v7;
    d.h256_basis[7] = (gf256_trace(v7_0) == 1u) ? v7_0 : v7_1;

    d.ctx_low128.init(h0_vec.data(), 7, d.alpha);
    d.ctx_h256.init(d.h256_basis.data(), 8, 0u);
    for (uint32_t j = 0; j < 128u; ++j) {
        d.y_tilde[j] = d.ctx_low128.points[j];
        uint8_t r0 = 0, r1 = 0;
        const bool ok = gf256_solve_artin_schreier(static_cast<uint8_t>(d.y_tilde[j] ^ d.alpha), r0, r1);
        assert(ok);
        (void)ok;
        d.a0_tilde[j] = r0;
    }
    for (uint32_t r = 0; r < 256u; ++r) {
        d.beta_256[r] = d.ctx_h256.points[r];
        d.beta2_256[r] = gf256_square(d.beta_256[r]);
    }

    // 2. Determine Hasse count + [OPT-1a] Auto-Hasse High-Rate Promotion for Rem mode
    const bool has_custom_upper = (sc.basis.dim > 7u && sc.basis.basis_vectors[7] != 0u);
    const uint16_t min_hasse = (d.N > 32640u) ? static_cast<uint16_t>(d.N - 32640u) : uint16_t{0u};
    d.num_hasse = std::max<uint16_t>(min_hasse, std::min<uint16_t>(sc.basis.num_hasse_points, 256u));
    if (!d.point_evaluated &&
        d.num_hasse == 0u &&
        sc.basis.num_hasse_points == 0u &&
        !has_custom_upper &&
        (opts.profile == Regime2ARateProfile::Auto || opts.profile == Regime2ARateProfile::HighRate) &&
        d.M <= d.K) {
        const uint32_t bm = next_pow2_u32((d.M + 127u) / 128u);
        const uint32_t bm_z0 = (d.M > 128u * (bm - 1u)) ? (2u * bm) : bm;
        const bool modeA_z0_ok = (next_pow2_u32(bm_z0 + (d.K + 127u) / 128u) <= 256u);
        const bool modeA_z255_ok =
            (next_pow2_u32(bm + (d.K + 127u) / 128u) <= 256u) &&
            (128u * bm + d.K <= 32640u);
        if (!modeA_z0_ok && !modeA_z255_ok &&
            bm < 256u &&
            d.M > 128u * (bm - 1u) &&
            d.M <= 128u * (bm - 1u) + 256u &&
            d.K <= 128u * (256u - bm)) {
            d.num_hasse = static_cast<uint16_t>(d.M - 128u * (bm - 1u));
        }
    }
    if (d.num_hasse > d.N) d.num_hasse = static_cast<uint16_t>(d.N);
    d.hasse_mode = (d.num_hasse > 0u);
    cfg_.basis.num_hasse_points = d.num_hasse;

    // 3. Upper 8-dim basis & affine shift gamma
    if (has_custom_upper) {
        const int r_in = std::min<int>(static_cast<int>(sc.basis.dim) - 7, 8);
        std::array<uint8_t, 8> partial{};
        for (int j = 0; j < r_in; ++j) {
            partial[static_cast<size_t>(j)] = static_cast<uint8_t>(sc.basis.basis_vectors[static_cast<size_t>(7 + j)] & 0xFFu);
        }
        d.up_gamma = static_cast<uint8_t>(sc.basis.affine_shift & 0xFFu);
        d.up_basis = complete_basis8_tail_zero(partial.data(), r_in, d.up_gamma);
    } else {
        d.up_basis = kCanonicalCantorBasis8;
        uint8_t xsum = 0u;
        for (uint8_t v : d.up_basis) xsum ^= v;
        if (d.hasse_mode) {
            d.up_gamma = 0u;
        } else if (d.M <= d.K && opts.profile != Regime2ARateProfile::LowRate) {
            // Prefer zero_coset = 255 (up_gamma = xsum) whenever HighRate fits without
            // doubling blk_M / n_par_M (e.g. 1280, 4096, 16384 -> 1.5x less work + single-block coset recovery!).
            const uint32_t bm255 = next_pow2_u32((d.M + 127u) / 128u);
            const bool z255_fits_hi = (next_pow2_u32(bm255 + (d.K + 127u) / 128u) <= 256u) &&
                                      (128u * bm255 + d.K <= 32640u);
            if (z255_fits_hi) {
                d.up_gamma = xsum;
            } else {
                uint32_t bm0 = bm255;
                if (d.M > 128u * (bm0 - 1u)) bm0 *= 2u;
                const uint32_t np0 = next_pow2_u32(bm0 + (d.K + 127u) / 128u);
                d.up_gamma = (np0 <= 256u) ? uint8_t{0u} : xsum;
            }
        } else {
            d.up_gamma = xsum;
        }
    }
    d.ctx_up.init(d.up_basis.data(), 8, d.up_gamma);
    for (int m = 0; m < 256; ++m) {
        if (d.ctx_up.points[static_cast<size_t>(m)] == 0u) {
            d.zero_coset = m;
            break;
        }
    }
    assert(d.zero_coset >= 0 && d.zero_coset < 256);

    for (uint32_t j = 0; j < 256u; ++j) {
        for (int m = 0; m < 4; ++m) {
            const uint8_t c = d.ctx_up.top_taylor[j][static_cast<size_t>(m)];
            if (c != 0u) {
                d.up_top_taylor_sparse[static_cast<size_t>(m)].push_back(
                    {static_cast<uint16_t>(j), c});
            }
        }
    }

    // 4. Precompute a_1^k and a_1^{-k} scaling tables
    for (uint32_t a1 = 1u; a1 < 256u; ++a1) {
        const uint8_t inv_a1 = gf256_inv(static_cast<uint8_t>(a1));
        uint8_t p = 1u, ip = 1u;
        for (uint32_t k = 0u; k < 256u; ++k) {
            d.pow_tab[a1][k] = p;
            d.inv_pow_tab[a1][k] = ip;
            p = gf256_mul(p, static_cast<uint8_t>(a1));
            ip = gf256_mul(ip, inv_a1);
        }
    }

    // 5. Rate-profile & slot assignment
    d.hasse_r_to_shard.fill(-1);
    d.code_slot_is_hasse.assign(d.N, 0u);
    d.code_slot_idx.assign(d.N, 0u);
    d.eval_points.assign(d.N, 0u);

    if (!d.hasse_mode) {
        auto try_high = [&](uint32_t& out_bm, uint32_t& out_np) -> bool {
            uint32_t bm = next_pow2_u32((d.M + 127u) / 128u);
            if (d.zero_coset < static_cast<int>(bm) && d.M > 128u * (bm - 1u)) bm *= 2u;
            const uint32_t bo = 128u * bm;
            const uint32_t np = next_pow2_u32(bm + (d.K + 127u) / 128u);
            if (np > 256u) return false;
            const uint32_t zpos = static_cast<uint32_t>(d.zero_coset) * 128u;
            if (bo <= zpos && zpos < bo + d.K) return false;
            out_bm = bm; out_np = np;
            return true;
        };
        auto try_low = [&](uint32_t& out_bm, uint32_t& out_np) -> bool {
            const uint32_t bm = next_pow2_u32((d.K + 127u) / 128u);
            if (static_cast<uint32_t>(d.zero_coset) * 128u < d.K) return false;
            uint32_t np = next_pow2_u32(bm + (d.M + 127u) / 128u);
            if (static_cast<int>(bm) <= d.zero_coset && d.zero_coset < static_cast<int>(np) &&
                d.M > 128u * (np - bm - 1u)) {
                np *= 2u;
            }
            if (np > 256u) return false;
            out_bm = bm; out_np = np;
            return true;
        };
        auto try_mid = [&](uint32_t& out_bm, uint32_t& out_np) -> bool {
            uint32_t np = next_pow2_u32((d.N + 127u) / 128u);
            if (d.zero_coset < static_cast<int>(np) && d.N > 128u * (np - 1u)) np *= 2u;
            if (np > 256u) return false;
            out_bm = np; out_np = np;
            return true;
        };

        uint32_t hi_bm = 0, hi_np = 0, lo_bm = 0, lo_np = 0, md_bm = 0, md_np = 0;
        const bool hi_ok = try_high(hi_bm, hi_np);
        const bool lo_ok = try_low(lo_bm, lo_np);
        const bool md_ok = try_mid(md_bm, md_np);

        if (opts.profile == Regime2ARateProfile::HighRate && hi_ok) {
            d.profile = Regime2ARateProfile::HighRate; d.blk_M = hi_bm; d.n_par_M = hi_np;
        } else if (opts.profile == Regime2ARateProfile::LowRate && lo_ok) {
            d.profile = Regime2ARateProfile::LowRate; d.blk_M = lo_bm; d.n_par_M = lo_np;
        } else if (opts.profile == Regime2ARateProfile::MidRateFull && md_ok) {
            d.profile = Regime2ARateProfile::MidRateFull; d.blk_M = md_bm; d.n_par_M = md_np;
        } else {
            if (d.M <= d.K && hi_ok) {
                d.profile = Regime2ARateProfile::HighRate; d.blk_M = hi_bm; d.n_par_M = hi_np;
            } else if (d.K < d.M && lo_ok) {
                d.profile = Regime2ARateProfile::LowRate; d.blk_M = lo_bm; d.n_par_M = lo_np;
            } else if (hi_ok) {
                d.profile = Regime2ARateProfile::HighRate; d.blk_M = hi_bm; d.n_par_M = hi_np;
            } else if (lo_ok) {
                d.profile = Regime2ARateProfile::LowRate; d.blk_M = lo_bm; d.n_par_M = lo_np;
            } else {
                assert(md_ok);
                d.profile = Regime2ARateProfile::MidRateFull; d.blk_M = md_bm; d.n_par_M = md_np;
            }
        }

        d.blk_orbits = 128u * d.blk_M;
        d.n_par_orbits = 128u * d.n_par_M;
        d.num_blocks = d.n_par_M / d.blk_M;
        d.blk_dim_M = static_cast<int>(std::countr_zero(d.blk_M));
        d.n_dim_M = static_cast<int>(std::countr_zero(d.n_par_M));
        d.orbit_pos_to_shard.assign(d.n_par_orbits, -1);

        if (d.profile == Regime2ARateProfile::LowRate) {
            for (uint32_t j = 0; j < d.K; ++j) {
                d.code_slot_idx[j] = j;
                d.orbit_pos_to_shard[j] = static_cast<int32_t>(j);
            }
            uint32_t p_cnt = 0;
            for (uint32_t pos = d.blk_orbits; pos < d.n_par_orbits && p_cnt < d.M; ++pos) {
                if (static_cast<int>(pos >> 7) == d.zero_coset) continue;
                d.code_slot_idx[d.K + p_cnt] = pos;
                d.orbit_pos_to_shard[pos] = static_cast<int32_t>(d.K + p_cnt);
                ++p_cnt;
            }
            d.has_punctured_zero_coset = (static_cast<int>(d.blk_M) <= d.zero_coset &&
                                          d.zero_coset < static_cast<int>(d.n_par_M));
        } else if (d.profile == Regime2ARateProfile::HighRate) {
            uint32_t p_cnt = 0;
            for (uint32_t pos = 0; pos < d.blk_orbits && p_cnt < d.M; ++pos) {
                if (static_cast<int>(pos >> 7) == d.zero_coset) continue;
                d.code_slot_idx[d.K + p_cnt] = pos;
                d.orbit_pos_to_shard[pos] = static_cast<int32_t>(d.K + p_cnt);
                ++p_cnt;
            }
            for (uint32_t j = 0; j < d.K; ++j) {
                const uint32_t pos = d.blk_orbits + j;
                d.code_slot_idx[j] = pos;
                d.orbit_pos_to_shard[pos] = static_cast<int32_t>(j);
            }
            d.has_punctured_zero_coset = (d.zero_coset < static_cast<int>(d.blk_M));
        } else {
            uint32_t cnt = 0;
            for (uint32_t pos = 0; pos < d.n_par_orbits && cnt < d.N; ++pos) {
                if (static_cast<int>(pos >> 7) == d.zero_coset) continue;
                d.code_slot_idx[cnt] = pos;
                d.orbit_pos_to_shard[pos] = static_cast<int32_t>(cnt);
                ++cnt;
            }
            d.has_punctured_zero_coset = (d.zero_coset < static_cast<int>(d.n_par_M));
        }
    } else {
        d.n_par_M = 256u;
        d.n_par_orbits = 32768u;
        d.n_dim_M = 8;
        d.orbit_pos_to_shard.assign(32768u, -1);

        d.hasse_direct_high = false;
        if (d.M >= d.num_hasse && opts.profile != Regime2ARateProfile::MidRateFull) {
            const uint32_t par_orbs = d.M - d.num_hasse;
            uint32_t bm = next_pow2_u32(((par_orbs + 127u) / 128u) + 1u);
            while (bm < 256u && d.zero_coset >= static_cast<int>(bm)) bm *= 2u;
            if (bm < 256u && d.K <= 128u * (256u - bm)) {
                d.hasse_direct_high = true;
                d.profile = Regime2ARateProfile::HighRate;
                d.blk_M = bm;
                d.blk_orbits = 128u * bm;
                d.num_blocks = 256u / bm;
                d.blk_dim_M = static_cast<int>(std::countr_zero(bm));

                for (uint32_t j = 0; j < d.K; ++j) {
                    const uint32_t pos = d.blk_orbits + j;
                    d.code_slot_is_hasse[j] = 0u;
                    d.code_slot_idx[j] = pos;
                    d.orbit_pos_to_shard[pos] = static_cast<int32_t>(j);
                }
                uint32_t p_cnt = 0;
                for (uint32_t pos = 0; pos < d.blk_orbits && p_cnt < par_orbs; ++pos) {
                    if (static_cast<int>(pos >> 7) == d.zero_coset) continue;
                    d.code_slot_is_hasse[d.K + p_cnt] = 0u;
                    d.code_slot_idx[d.K + p_cnt] = pos;
                    d.orbit_pos_to_shard[pos] = static_cast<int32_t>(d.K + p_cnt);
                    ++p_cnt;
                }
                for (uint32_t h = 0; h < d.num_hasse; ++h) {
                    const uint32_t s = d.K + par_orbs + h;
                    d.code_slot_is_hasse[s] = 1u;
                    d.code_slot_idx[s] = h;
                    d.hasse_r_to_shard[h] = static_cast<int32_t>(s);
                }
            }
        }

        if (!d.hasse_direct_high) {
            d.profile = Regime2ARateProfile::MidRateFull;
            d.blk_M = 256u;
            d.blk_orbits = 32768u;
            d.num_blocks = 1u;
            d.blk_dim_M = 8;

            const uint32_t num_orbs = d.N - d.num_hasse;
            uint32_t cnt = 0;
            for (uint32_t pos = 0; pos < 32768u && cnt < num_orbs; ++pos) {
                if (static_cast<int>(pos >> 7) == d.zero_coset) continue;
                d.code_slot_is_hasse[cnt] = 0u;
                d.code_slot_idx[cnt] = pos;
                d.orbit_pos_to_shard[pos] = static_cast<int32_t>(cnt);
                ++cnt;
            }
            for (uint32_t h = 0; h < d.num_hasse; ++h) {
                const uint32_t s = num_orbs + h;
                d.code_slot_is_hasse[s] = 1u;
                d.code_slot_idx[s] = h;
                d.hasse_r_to_shard[h] = static_cast<int32_t>(s);
            }
        }
    }

    // 6. Populate parent_orbit_pts, planar GFNI locator tables, and eval_points
    d.parent_orbit_pts.assign(d.n_par_orbits, 0u);
    d.orb_xlo.assign(d.n_par_orbits, 0u);
    d.orb_xhi.assign(d.n_par_orbits, 0u);
    d.orb_x2lo.assign(d.n_par_orbits, 0u);
    d.orb_x2hi.assign(d.n_par_orbits, 0u);
    d.orb_a1.assign(d.n_par_orbits, 0u);
    d.orb_norm.assign(d.n_par_orbits, 0u);

    for (uint32_t pos = 0; pos < d.n_par_orbits; ++pos) {
        const uint8_t a1 = d.ctx_up.points[pos >> 7];
        d.orb_a1[pos] = a1;
        if (a1 != 0u) {
            const uint16_t xi = d.orbit_point(pos >> 7, pos & 127u);
            const uint16_t x2 = tower_square(xi, d.alpha);
            d.parent_orbit_pts[pos] = xi;
            d.orb_xlo[pos] = tower_lo(xi);
            d.orb_xhi[pos] = tower_hi(xi);
            d.orb_x2lo[pos] = tower_lo(x2);
            d.orb_x2hi[pos] = tower_hi(x2);
            d.orb_norm[pos] = tower_norm(xi, d.alpha);
        }
    }
    for (uint32_t s = 0; s < d.N; ++s) {
        if (d.code_slot_is_hasse[s]) {
            d.eval_points[s] = static_cast<uint16_t>(d.beta_256[d.code_slot_idx[s]]);
        } else {
            d.eval_points[s] = d.parent_orbit_pts[d.code_slot_idx[s]];
        }
    }

    d.fwht_tab = get_fwht_gf16_table(d.alpha);
    d.max_team_threads = std::max<uint32_t>(1u, cfg_.num_threads);
    d.hw_num_ccds = (d.max_team_threads > 1u)
        ? static_cast<uint32_t>(std::max(1, discover_topology().num_ccds))
        : 1u;
    d.max_parallel_slots = (cfg_.parallel_strategy == ParallelStrategy::ShardChunkParallel)
        ? d.max_team_threads
        : (cfg_.parallel_strategy == ParallelStrategy::Hybrid2DCCD ? std::min<uint32_t>(d.max_team_threads, 16u) : 1u);

    // 7. Pre-cache fallback encode plan (MidRateFull or non-direct Mode B) so encode() pays 0 locator cost!
    if ((!d.hasse_mode && d.profile == Regime2ARateProfile::MidRateFull) ||
        (d.hasse_mode && !d.hasse_direct_high)) {
        std::vector<uint8_t> enc_mask(d.N, 0u);
        for (uint32_t i = d.K; i < d.N; ++i) enc_mask[i] = 1u;
        d.cached_enc_plan = create_decode_plan(enc_mask.data());
    }
}

Regime2AVariant3BCodec::~Regime2AVariant3BCodec() = default;

const char* Regime2AVariant3BCodec::name() const noexcept {
    return impl_->point_evaluated ? "Regime2A_Variant3B_PureGF8_Eval"
                                  : "Regime2A_Variant3B_PureGF8_Rem";
}

bool Regime2AVariant3BCodec::is_point_evaluated() const noexcept { return impl_->point_evaluated; }
uint8_t Regime2AVariant3BCodec::alpha() const noexcept { return impl_->alpha; }
uint16_t Regime2AVariant3BCodec::num_hasse_points() const noexcept { return impl_->num_hasse; }
int Regime2AVariant3BCodec::zero_coset() const noexcept { return impl_->zero_coset; }
Regime2ARateProfile Regime2AVariant3BCodec::active_profile() const noexcept { return impl_->profile; }
const std::vector<uint16_t>& Regime2AVariant3BCodec::eval_points() const noexcept { return impl_->eval_points; }

size_t Regime2AVariant3BCodec::workspace_bytes(size_t shard_bytes) const noexcept {
    const auto& d = *impl_;
    const size_t fb_sz = d.encode_fallback_ws_bytes();
    const size_t loc_sz = align64_sz(d.locator_ws_bytes());
    const size_t prefix_sz = fb_sz + loc_sz;
    if (shard_bytes == 0u) return 0u;
    const ParallelStrategy strat = cfg_.parallel_strategy;
    uint32_t num_slots = 1u;
    uint32_t team_sz = 1u;
    if (strat == ParallelStrategy::ShardChunkParallel) {
        const size_t num_stripes = std::max<size_t>(1u, shard_bytes / 64u);
        num_slots = static_cast<uint32_t>(std::min<size_t>(d.max_team_threads, num_stripes));
        team_sz = 1u;
    } else if (strat == ParallelStrategy::ButterflyParallel) {
        num_slots = 1u;
        team_sz = d.max_team_threads;
    } else if (strat == ParallelStrategy::Hybrid2DCCD) {
        const uint32_t hw_ccds = d.hw_num_ccds;
        num_slots = std::max<uint32_t>(1u, std::min<uint32_t>(d.max_team_threads, hw_ccds));
        team_sz = std::max<uint32_t>(1u, static_cast<uint32_t>(ceil_div_sz(d.max_team_threads, num_slots)));
    }
    const uint32_t dec_wm = d.dec_work_M();
    const uint32_t enc_wm = d.enc_work_M();
    const size_t p_tile_dec = d.choose_plane_tile_for(dec_wm, shard_bytes, strat, num_slots);
    const size_t p_tile_enc = d.choose_plane_tile_for(enc_wm, shard_bytes, strat, num_slots);
    const size_t min_single_raw = d.slot_ws_bytes_for(dec_wm, 32u, 1u);
    const size_t dec_raw = d.slot_ws_bytes_for(dec_wm, p_tile_dec, team_sz);
    const size_t enc_raw = d.slot_ws_bytes_for(enc_wm, p_tile_enc, team_sz);
    size_t min_single = 0u, dec_slot = 0u, enc_slot = 0u, strat_dec = 0u, strat_enc = 0u, total = 0u;
    if (min_single_raw == kWorkspaceOverflow || dec_raw == kWorkspaceOverflow ||
        enc_raw == kWorkspaceOverflow ||
        !checked_align64_sz(min_single_raw, min_single) ||
        !checked_align64_sz(dec_raw, dec_slot) ||
        !checked_align64_sz(enc_raw, enc_slot) ||
        !checked_mul_sz(static_cast<size_t>(num_slots), dec_slot, strat_dec) ||
        !checked_mul_sz(static_cast<size_t>(num_slots), enc_slot, strat_enc) ||
        !checked_add_sz(prefix_sz, std::max({min_single, strat_dec, strat_enc}), total)) {
        return kWorkspaceOverflow;
    }
    return total;
}

Regime2AVariant3BCodec::DecodePlan Regime2AVariant3BCodec::create_decode_plan(const uint8_t* erased_mask) const {
    const auto& d = *impl_;
    if (erased_mask == nullptr) return DecodePlan{};

    uint32_t erased_cnt = 0u;
    uint32_t erased_data_cnt = 0u;
    for (uint32_t i = 0; i < d.N; ++i) {
        if (erased_mask[i] != 0u) {
            ++erased_cnt;
            if (i < d.K) ++erased_data_cnt;
        }
    }
    if (erased_cnt > d.M) return DecodePlan{};

    auto p = std::make_shared<DecodePlan::Data>();
    p->owner = &d;
    p->mask.assign(erased_mask, erased_mask + d.N);
    p->erased_cnt = erased_cnt;
    p->erased_data_cnt = erased_data_cnt;
    p->is_modeB = d.hasse_mode;

    if (erased_cnt == 0u) {
        return DecodePlan{std::move(p)};
    }

    // Pure-parity fastpath OR single-data-block coset recovery needs no locator!
    const bool has_direct_enc = ((!d.hasse_mode && d.profile != Regime2ARateProfile::MidRateFull) ||
                                 (d.hasse_mode && d.hasse_direct_high));
    if ((erased_data_cnt == 0u && has_direct_enc) ||
        d.detect_single_data_block_erasure(erased_mask, erased_cnt, erased_data_cnt) != 0u) {
        return DecodePlan{std::move(p)};
    }

    std::vector<uint8_t> loc_ws(align64_sz(d.locator_ws_bytes()) + 64u, 0u);
    uint8_t* aligned_ws = reinterpret_cast<uint8_t*>(
        (reinterpret_cast<uintptr_t>(loc_ws.data()) + 63u) & ~uintptr_t(63u));

    if (!d.hasse_mode) {
        Impl::ModeALocator locA{};
        d.prepare_modeA_locator(erased_mask, DecodeMode::RecoverAllErased, aligned_ws, locA);
        p->a_lam.assign(locA.lam, locA.lam + d.n_par_orbits);
        p->a_lam_d_inv.assign(locA.lam_d_inv, locA.lam_d_inv + d.n_par_orbits);
        p->a_is_erased.assign(locA.is_erased, locA.is_erased + d.n_par_orbits);
        p->a_is_virt.assign(locA.is_virt, locA.is_virt + d.n_par_orbits);
        p->a_coset_has_erased_all = locA.coset_has_erased_all;
        p->a_coset_has_erased_data = locA.coset_has_erased_data;
        p->a_coset_has_surv_virt = locA.coset_has_surv_virt;
    } else {
        Impl::ModeBLocator locB{};
        d.prepare_modeB_locator(erased_mask, DecodeMode::RecoverAllErased, aligned_ws, locB,
                                &p->b_need_orb_all, &p->b_need_orb_data,
                                &p->b_need_hasse_all, &p->b_need_hasse_data);
        p->b_lam_orb_surv.assign(locB.lam_orb_surv, locB.lam_orb_surv + 32768u);
        p->b_lam_orb_d_inv.assign(locB.lam_orb_d_inv, locB.lam_orb_d_inv + 32768u);
        p->b_is_erased_orb.assign(locB.is_erased_orb, locB.is_erased_orb + 32768u);
        p->b_coset_has_erased_all = locB.coset_has_erased_all;
        p->b_coset_has_erased_data = locB.coset_has_erased_data;
        std::memcpy(p->b_lam_h0, locB.lam_h0, 256u);
        std::memcpy(p->b_lam_h1, locB.lam_h1, 256u);
        std::memcpy(p->b_lam_h2_inv, locB.lam_h2_inv, 256u);
        std::memcpy(p->b_lam_h3, locB.lam_h3, 256u);
        std::memcpy(p->b_is_erased_hasse, locB.is_erased_hasse, 256u);
    }

    return DecodePlan{std::move(p)};
}

CodecStatus Regime2AVariant3BCodec::encode(const uint8_t* const* data_shards,
                                           uint8_t* const* parity_shards,
                                           size_t shard_bytes,
                                           CodecWorkspace& workspace,
                                           PinnedThreadPool* pool) const {
    const auto& d = *impl_;
    if (data_shards == nullptr || parity_shards == nullptr) return CodecStatus::InvalidArguments;
    if ((shard_bytes & 63u) != 0u) return CodecStatus::InvalidArguments;
    if (shard_bytes == 0u) return CodecStatus::Ok;
    for (uint32_t i = 0; i < d.K; ++i) {
        if (data_shards[i] == nullptr) return CodecStatus::InvalidArguments;
        if (!is_aligned64(data_shards[i])) return CodecStatus::UnalignedBuffer;
    }
    for (uint32_t i = 0; i < d.M; ++i) {
        if (parity_shards[i] == nullptr) return CodecStatus::InvalidArguments;
        if (!is_aligned64(parity_shards[i])) return CodecStatus::UnalignedBuffer;
    }
    const size_t req_ws = workspace_bytes(shard_bytes);
    if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (req_ws > 0u && (!workspace.data() || !is_aligned64(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
    }

    // Fallback encode (MidRateFull or non-direct Mode B) uses pre-cached DecodePlan (0 locator cost!)
    if ((!d.hasse_mode && d.profile == Regime2ARateProfile::MidRateFull) ||
        (d.hasse_mode && !d.hasse_direct_high)) {
        auto** all_shards = reinterpret_cast<uint8_t**>(workspace.data());
        uint8_t* mask = workspace.data() + align64_sz(static_cast<size_t>(d.N) * sizeof(uint8_t*));
        std::memset(mask, 0, d.N);
        for (uint32_t i = 0; i < d.K; ++i) all_shards[i] = const_cast<uint8_t*>(data_shards[i]);
        for (uint32_t i = 0; i < d.M; ++i) {
            all_shards[d.K + i] = parity_shards[i];
            mask[d.K + i] = 1u;
        }
        return decode_with_plan(d.cached_enc_plan, all_shards, mask, shard_bytes, workspace, pool,
                                DecodeMode::RecoverAllErased);
    }

    return d.dispatch_direct_encode(data_shards, parity_shards, shard_bytes, workspace, pool,
                                    cfg_.parallel_strategy, nullptr);
}

ShardECWireDescriptor Regime2AVariant3BCodec::describe_shard_ec() const noexcept {
    const auto& d = *impl_;
    ShardECWireDescriptor desc{};
    desc.family = ShardECFamily::FafftVerifyOnly;
    desc.supports_verify = (d.M > 0u);
    desc.supports_correct = false;
    desc.field_bits = 16u;
    desc.sym_bytes = 2u;
    desc.packet_bytes = 64u;
    desc.planar_altmap = d.wire_is_planar;
    desc.tower_alpha = d.alpha;
    desc.K = d.K;
    desc.R = d.M;
    desc.N = d.N;
    desc.max_threads = d.max_team_threads;
    desc.hw_ccds = d.hw_num_ccds;
    return desc;
}

CodecStatus Regime2AVariant3BCodec::verify_fused(const void* const* original_data,
                                                 const void* const* recovery_data,
                                                 size_t shard_bytes,
                                                 CodecWorkspace& workspace,
                                                 bool& out_match,
                                                 PinnedThreadPool* pool,
                                                 bool prevalidated) const {
    const auto& d = *impl_;
    out_match = false;
    if ((shard_bytes & 63u) != 0u || !original_data || !recovery_data) {
        return CodecStatus::InvalidArguments;
    }
    if (d.M == 0u) return CodecStatus::UnsupportedConfig;
    if (shard_bytes == 0u) {
        out_match = true;
        return CodecStatus::Ok;
    }
    if (!prevalidated) {
        for (uint32_t j = 0u; j < d.K; ++j) {
            if (!original_data[j]) return CodecStatus::InvalidArguments;
            if (!is_aligned64(original_data[j])) return CodecStatus::UnalignedBuffer;
        }
        for (uint32_t r = 0u; r < d.M; ++r) {
            if (!recovery_data[r]) return CodecStatus::InvalidArguments;
            if (!is_aligned64(recovery_data[r])) return CodecStatus::UnalignedBuffer;
        }
    }
    const size_t req_ws = verify_workspace_bytes(shard_bytes);
    if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (req_ws > 0u && (!workspace.data() || !is_aligned64(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
    }

    const uint32_t isa_tier = sec_isa_tier_from_r2a_name_3b(d.kt ? d.kt->isa_name : nullptr);
    const auto& sec = shard_ec::get_shard_ec_kernels(isa_tier);
    std::atomic<uint32_t> mismatch{0u};
    const V3bVerifyCtx vctx{&sec, &mismatch};

    const size_t v_tile_cap = compute_verify_tile_cap(
        static_cast<size_t>(d.M), size_t{64u}, static_cast<size_t>(d.M));

    if ((!d.hasse_mode && d.profile == Regime2ARateProfile::MidRateFull) ||
        (d.hasse_mode && !d.hasse_direct_high)) {
        auto** all_shards = reinterpret_cast<uint8_t**>(workspace.data());
        uint8_t* mask = workspace.data() + align64_sz(static_cast<size_t>(d.N) * sizeof(uint8_t*));
        std::memset(mask, 0, d.N);
        for (uint32_t i = 0u; i < d.K; ++i) {
            all_shards[i] = const_cast<uint8_t*>(static_cast<const uint8_t*>(original_data[i]));
        }
        for (uint32_t i = 0u; i < d.M; ++i) {
            all_shards[d.K + i] =
                const_cast<uint8_t*>(static_cast<const uint8_t*>(recovery_data[i]));
            mask[d.K + i] = 1u;
        }
        const auto& p = *d.cached_enc_plan.data;
        Impl::ModeALocator locA{};
        Impl::ModeBLocator locB{};
        if (!d.hasse_mode) {
            locA.lam = p.a_lam.data();
            locA.lam_d_inv = p.a_lam_d_inv.data();
            locA.is_erased = p.a_is_erased.data();
            locA.is_virt = p.a_is_virt.data();
            locA.coset_has_erased_all = p.a_coset_has_erased_all;
            locA.coset_has_erased_data = p.a_coset_has_erased_data;
            locA.coset_has_surv_virt = p.a_coset_has_surv_virt;
            locA.has_erased_data = false;
            locA.need_parity_reencode = true;
        } else {
            locB.lam_orb_surv = p.b_lam_orb_surv.data();
            locB.lam_orb_d_inv = p.b_lam_orb_d_inv.data();
            locB.is_erased_orb = p.b_is_erased_orb.data();
            locB.coset_has_erased_all = p.b_coset_has_erased_all;
            locB.coset_has_erased_data = p.b_coset_has_erased_data;
            std::memcpy(locB.lam_h0, p.b_lam_h0, 256u);
            std::memcpy(locB.lam_h1, p.b_lam_h1, 256u);
            std::memcpy(locB.lam_h2_inv, p.b_lam_h2_inv, 256u);
            std::memcpy(locB.lam_h3, p.b_lam_h3, 256u);
            std::memcpy(locB.is_erased_hasse, p.b_is_erased_hasse, 256u);
            locB.need_orb_rec = p.b_need_orb_all;
            locB.need_hasse_rec = p.b_need_hasse_all;
        }
        for (size_t base = 0u; base < shard_bytes; ) {
            if (mismatch.load(std::memory_order_acquire) != 0u) break;
            const size_t cur_slice = std::min(v_tile_cap, shard_bytes - base);
            const CodecStatus st = d.dispatch_decode(
                all_shards, mask, locA, locB, cur_slice, workspace, pool, cfg_.parallel_strategy,
                DecodeMode::RecoverAllErased, base, &vctx);
            if (st != CodecStatus::Ok) {
                out_match = false;
                return st;
            }
            base += cur_slice;
        }
        out_match = (mismatch.load(std::memory_order_acquire) == 0u);
        return CodecStatus::Ok;
    }

    for (size_t base = 0u; base < shard_bytes; ) {
        if (mismatch.load(std::memory_order_acquire) != 0u) break;
        const size_t cur_slice = std::min(v_tile_cap, shard_bytes - base);
        const CodecStatus st = d.dispatch_direct_encode(
            V3bPtrSlice{nullptr, original_data}, nullptr, recovery_data, cur_slice, workspace, pool,
            cfg_.parallel_strategy, nullptr, base, &vctx);
        if (st != CodecStatus::Ok) {
            out_match = false;
            return st;
        }
        base += cur_slice;
    }
    out_match = (mismatch.load(std::memory_order_acquire) == 0u);
    return CodecStatus::Ok;
}

CodecStatus Regime2AVariant3BCodec::decode_with_plan(const DecodePlan& plan,
                                                     uint8_t* const* shards,
                                                     const uint8_t* erased_mask,
                                                     size_t shard_bytes,
                                                     CodecWorkspace& workspace,
                                                     PinnedThreadPool* pool,
                                                     DecodeMode mode) const {
    const auto& d = *impl_;
    if (shards == nullptr || erased_mask == nullptr) return CodecStatus::InvalidArguments;
    if ((shard_bytes & 63u) != 0u) return CodecStatus::InvalidArguments;
    if (mode != DecodeMode::RecoverAllErased && mode != DecodeMode::RecoverDataOnly) {
        return CodecStatus::InvalidArguments;
    }

    uint32_t erased_cnt = 0;
    uint32_t erased_data_cnt = 0;
    for (uint32_t i = 0; i < d.N; ++i) {
        const bool is_er = (erased_mask[i] != 0u);
        if (is_er) {
            ++erased_cnt;
            if (i < d.K) ++erased_data_cnt;
        }
        const bool need_ptr = (!is_er) || (mode == DecodeMode::RecoverAllErased) || (i < d.K);
        if (need_ptr) {
            if (shards[i] == nullptr) return CodecStatus::InvalidArguments;
            if (shard_bytes > 0u && !is_aligned64(shards[i])) return CodecStatus::UnalignedBuffer;
        }
    }
    if (erased_cnt > d.M) return CodecStatus::TooManyErasures;
    if (!plan.data || plan.data->owner != &d || plan.data->mask.size() != d.N) {
        return CodecStatus::InvalidArguments;
    }
    for (uint32_t i = 0; i < d.N; ++i) {
        if ((plan.data->mask[i] != 0u) != (erased_mask[i] != 0u)) {
            return CodecStatus::InvalidArguments;
        }
    }
    if (erased_cnt == 0u || shard_bytes == 0u) return CodecStatus::Ok;
    if (mode == DecodeMode::RecoverDataOnly && erased_data_cnt == 0u) return CodecStatus::Ok;
    const size_t req_ws = workspace_bytes(shard_bytes);
    if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (req_ws > 0u && (!workspace.data() || !is_aligned64(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
    }

    // Const-safe pure-parity fastpath: ONLY writes erased parity shards!
    if (erased_data_cnt == 0u &&
        ((!d.hasse_mode && d.profile != Regime2ARateProfile::MidRateFull) ||
         (d.hasse_mode && d.hasse_direct_high))) {
        return d.dispatch_direct_encode(const_cast<const uint8_t* const*>(shards), shards + d.K,
                                        shard_bytes, workspace, pool, cfg_.parallel_strategy,
                                        erased_mask + d.K);
    }

    // Exact single-block coset recovery (0 FWHT, 0 GF(2^16) muls, 100% encode speed!)
    if (const uint32_t target_blk = d.detect_single_data_block_erasure(erased_mask, erased_cnt, erased_data_cnt);
        target_blk != 0u) {
        return d.dispatch_single_blk_recover(shards, erased_mask, target_blk, shard_bytes,
                                             workspace, pool, cfg_.parallel_strategy);
    }

    const auto& p = *plan.data;
    Impl::ModeALocator locA{};
    Impl::ModeBLocator locB{};
    if (!d.hasse_mode) {
        locA.lam = p.a_lam.data();
        locA.lam_d_inv = p.a_lam_d_inv.data();
        locA.is_erased = p.a_is_erased.data();
        locA.is_virt = p.a_is_virt.data();
        locA.coset_has_erased_all = p.a_coset_has_erased_all;
        locA.coset_has_erased_data = p.a_coset_has_erased_data;
        locA.coset_has_surv_virt = p.a_coset_has_surv_virt;
        locA.has_erased_data = (erased_data_cnt > 0u);
        locA.need_parity_reencode = (mode == DecodeMode::RecoverAllErased) && (erased_cnt > erased_data_cnt);
    } else {
        locB.lam_orb_surv = p.b_lam_orb_surv.data();
        locB.lam_orb_d_inv = p.b_lam_orb_d_inv.data();
        locB.is_erased_orb = p.b_is_erased_orb.data();
        locB.coset_has_erased_all = p.b_coset_has_erased_all;
        locB.coset_has_erased_data = p.b_coset_has_erased_data;
        std::memcpy(locB.lam_h0, p.b_lam_h0, 256u);
        std::memcpy(locB.lam_h1, p.b_lam_h1, 256u);
        std::memcpy(locB.lam_h2_inv, p.b_lam_h2_inv, 256u);
        std::memcpy(locB.lam_h3, p.b_lam_h3, 256u);
        std::memcpy(locB.is_erased_hasse, p.b_is_erased_hasse, 256u);
        locB.need_orb_rec = (mode == DecodeMode::RecoverAllErased) ? p.b_need_orb_all : p.b_need_orb_data;
        locB.need_hasse_rec = (mode == DecodeMode::RecoverAllErased) ? p.b_need_hasse_all : p.b_need_hasse_data;
    }

    return d.dispatch_decode(shards, erased_mask, locA, locB, shard_bytes, workspace, pool,
                             cfg_.parallel_strategy, mode);
}

CodecStatus Regime2AVariant3BCodec::decode(uint8_t* const* shards,
                                           const uint8_t* erased_mask,
                                           size_t shard_bytes,
                                           CodecWorkspace& workspace,
                                           PinnedThreadPool* pool,
                                           DecodeMode mode) const {
    const auto& d = *impl_;
    if (shards == nullptr || erased_mask == nullptr) return CodecStatus::InvalidArguments;
    if ((shard_bytes & 63u) != 0u) return CodecStatus::InvalidArguments;
    if (mode != DecodeMode::RecoverAllErased && mode != DecodeMode::RecoverDataOnly) {
        return CodecStatus::InvalidArguments;
    }

    uint32_t erased_cnt = 0;
    uint32_t erased_data_cnt = 0;
    for (uint32_t i = 0; i < d.N; ++i) {
        const bool is_er = (erased_mask[i] != 0u);
        if (is_er) {
            ++erased_cnt;
            if (i < d.K) ++erased_data_cnt;
        }
        const bool need_ptr = (!is_er) || (mode == DecodeMode::RecoverAllErased) || (i < d.K);
        if (need_ptr) {
            if (shards[i] == nullptr) return CodecStatus::InvalidArguments;
            if (shard_bytes > 0u && !is_aligned64(shards[i])) return CodecStatus::UnalignedBuffer;
        }
    }
    if (erased_cnt > d.M) return CodecStatus::TooManyErasures;
    if (erased_cnt == 0u || shard_bytes == 0u) return CodecStatus::Ok;
    if (mode == DecodeMode::RecoverDataOnly && erased_data_cnt == 0u) return CodecStatus::Ok;
    const size_t req_ws = workspace_bytes(shard_bytes);
    if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (req_ws > 0u && (!workspace.data() || !is_aligned64(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
    }

    // Const-safe pure-parity fastpath: ONLY writes erased parity shards!
    if (erased_data_cnt == 0u &&
        ((!d.hasse_mode && d.profile != Regime2ARateProfile::MidRateFull) ||
         (d.hasse_mode && d.hasse_direct_high))) {
        return d.dispatch_direct_encode(const_cast<const uint8_t* const*>(shards), shards + d.K,
                                        shard_bytes, workspace, pool, cfg_.parallel_strategy,
                                        erased_mask + d.K);
    }

    // Exact single-block coset recovery (0 FWHT, 0 GF(2^16) muls, 100% encode speed!)
    if (const uint32_t target_blk = d.detect_single_data_block_erasure(erased_mask, erased_cnt, erased_data_cnt);
        target_blk != 0u) {
        return d.dispatch_single_blk_recover(shards, erased_mask, target_blk, shard_bytes,
                                             workspace, pool, cfg_.parallel_strategy);
    }

    const size_t fb_off = d.encode_fallback_ws_bytes();
    uint8_t* loc_ws = workspace.data() + fb_off;

    Impl::ModeALocator locA{};
    Impl::ModeBLocator locB{};
    if (!d.hasse_mode) d.prepare_modeA_locator(erased_mask, mode, loc_ws, locA);
    else d.prepare_modeB_locator(erased_mask, mode, loc_ws, locB);

    return d.dispatch_decode(shards, erased_mask, locA, locB, shard_bytes, workspace, pool,
                             cfg_.parallel_strategy, mode);
}

}  // namespace fafft
