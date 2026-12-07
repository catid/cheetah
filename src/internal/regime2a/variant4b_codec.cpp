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

struct V4bPtrSlice {
    const uint8_t* const* u8 = nullptr;
    const void* const* vp = nullptr;

    inline const uint8_t* get(uint32_t idx) const noexcept {
        return u8 ? u8[idx] : static_cast<const uint8_t*>(vp[idx]);
    }
};

struct V4bVerifyCtx {
    const shard_ec::ShardECKernelTable* sec = nullptr;
    std::atomic<uint32_t>* mismatch = nullptr;
};

inline uint32_t sec_isa_tier_from_r2a_name_4b(const char* name) noexcept {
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

bool is_valid_h0_cantor(const std::array<uint32_t, 32>& bv) noexcept {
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

inline uint16_t fast_tower_inv(const FwhtGF16Table& tab, uint16_t x) noexcept {
    return (x == 0u) ? uint16_t{0u} : tab.exp_val[65535u - tab.log_val[x]];
}

inline uint32_t fast_gf32_inv(const FwhtGF16Table& tab, uint32_t a,
                              uint8_t alpha, uint16_t beta) noexcept {
    if (a == 0u) return 0u;
    const uint16_t n = gf32_norm16(a, alpha, beta);
    const uint16_t inv_n = fast_tower_inv(tab, n);
    const uint16_t a0 = gf32_lo(a);
    const uint16_t a1 = gf32_hi(a);
    return gf32_pack(tower_mul(static_cast<uint16_t>(a0 ^ a1), inv_n, alpha),
                     tower_mul(a1, inv_n, alpha));
}

// +64B skewed row stride for inner_v3b (breaks 256-way L1d set & Zen 5 4K aliasing!)
constexpr size_t v4b_row_stride(uint32_t M1_cnt, size_t plane_bytes) noexcept {
    const size_t raw = static_cast<size_t>(M1_cnt) * plane_bytes;
    return (raw >= 1024u && (raw & 1023u) == 0u) ? (raw + 64u) : raw;
}

constexpr size_t v4b_slab_bytes(uint32_t M1_cnt, size_t plane_bytes) noexcept {
    return align64_sz(static_cast<size_t>(256u) * v4b_row_stride(M1_cnt, plane_bytes));
}

// Skewed coset stride (holds 65536*p OR 2*v4b_slab_bytes(128, p), avoids 4K aliasing across poly_slabs[0..3]!)
constexpr size_t v4b_coset_bytes(size_t plane_bytes) noexcept {
    const size_t raw = std::max(align64_sz(static_cast<size_t>(65536u) * plane_bytes),
                                2u * v4b_slab_bytes(128u, plane_bytes));
    return ((raw & 1023u) == 0u) ? (raw + 64u) : raw;
}

// Thread scratch: 256 rows for in-place strided c_buf + 6 auxiliary tmp rows.
constexpr size_t kV4BThreadScratchRows = 262u;

inline constexpr size_t v4b_mul_div_u32(size_t n, size_t b, uint32_t d) noexcept {
    if (d == 0u) return 0u;
    const size_t q = n / d;
    const size_t r = n % d;
    return q * b + static_cast<size_t>((static_cast<uint64_t>(r) * static_cast<uint64_t>(b)) / d);
}

inline constexpr size_t v4b_stripe_byte_end(size_t stripe_idx, size_t shard_bytes) noexcept {
    return (stripe_idx > shard_bytes / 128u) ? shard_bytes : (stripe_idx * 128u);
}

inline constexpr bool v4b_slot_fits_one(size_t raw, size_t avail) noexcept {
    return raw != kWorkspaceOverflow && raw <= avail;
}

inline constexpr bool v4b_slot_aligned(size_t raw, size_t& out) noexcept {
    return raw != kWorkspaceOverflow && checked_align64_sz(raw, out);
}

inline constexpr bool v4b_slots_fit(uint32_t count, size_t s_sz, size_t avail) noexcept {
    size_t prod = 0u;
    return s_sz > 0u && checked_mul_sz(static_cast<size_t>(count), s_sz, prod) && prod <= avail;
}

}  // namespace

struct Regime2AVariant4BCodec::DecodePlan::Data {
    const Regime2AVariant4BCodec::Impl* owner = nullptr;
    std::vector<uint8_t> mask;
    uint32_t erased_cnt = 0;
    uint32_t erased_data_cnt = 0;
    bool is_m2 = false;

    // M2 == 1 locator storage
    std::vector<uint16_t> m1_lam;
    std::vector<uint16_t> m1_lam_d_inv;
    std::vector<uint8_t> m1_is_erased;
    std::vector<uint8_t> m1_is_virt;
    std::array<uint8_t, 128> m1_coset_erased_all{};
    std::array<uint8_t, 128> m1_coset_erased_data{};
    std::array<uint8_t, 128> m1_coset_surv_virt{};

    // M2 > 1 locator storage
    std::vector<uint32_t> m2_lam;
    std::vector<uint32_t> m2_lam_d_inv;
    std::vector<uint8_t> m2_is_erased;
    bool m2_coset_req_all[4]{};
    bool m2_coset_req_data[4]{};
    bool m2_coset_has_surv[4]{};
    std::array<std::array<uint8_t, 128>, 4> m2_inner_req_all{};
    std::array<std::array<uint8_t, 128>, 4> m2_inner_req_data{};
};

struct Regime2AVariant4BCodec::Impl : R2ADispatch {
    // Fast 1-byte Taylor & Monomial <-> Cantor helpers (used ONLY in Deg-4 locator setup!)
    void taylor_expand_scalar(uint8_t* a, size_t n, size_t shift_deg) const noexcept {
        if (n <= shift_deg) return;
        const size_t half = n >> 1;
        const size_t step = half / shift_deg;
        if (step >= 32u) {
            for (size_t w_end = n; w_end > half; w_end -= step) {
                const size_t w_beg = (w_end > half + step) ? (w_end - step) : half;
                const size_t w_len = w_end - w_beg;
                const size_t vec_len = w_len & ~size_t(31u);
                if (vec_len > 0u) {
                    gf8_xor_avx2(a + (w_beg - half + step), a + w_beg, vec_len);
                }
                for (size_t i = vec_len; i < w_len; ++i) {
                    const size_t idx = w_beg + i;
                    a[idx - half + step] = static_cast<uint8_t>(a[idx - half + step] ^ a[idx]);
                }
            }
        } else {
            for (size_t k = n; k > half; --k) {
                const size_t idx = k - 1u;
                a[idx - half + step] = static_cast<uint8_t>(a[idx - half + step] ^ a[idx]);
            }
        }
        taylor_expand_scalar(a, half, shift_deg);
        taylor_expand_scalar(a + half, half, shift_deg);
    }

    void taylor_unexpand_scalar(uint8_t* a, size_t n, size_t shift_deg) const noexcept {
        if (n <= shift_deg) return;
        const size_t half = n >> 1;
        const size_t step = half / shift_deg;
        taylor_unexpand_scalar(a, half, shift_deg);
        taylor_unexpand_scalar(a + half, half, shift_deg);
        if (step >= 32u) {
            for (size_t w_beg = half; w_beg < n; w_beg += step) {
                const size_t w_end = std::min(n, w_beg + step);
                const size_t w_len = w_end - w_beg;
                const size_t vec_len = w_len & ~size_t(31u);
                if (vec_len > 0u) {
                    gf8_xor_avx2(a + (w_beg - half + step), a + w_beg, vec_len);
                }
                for (size_t i = vec_len; i < w_len; ++i) {
                    const size_t idx = w_beg + i;
                    a[idx - half + step] = static_cast<uint8_t>(a[idx - half + step] ^ a[idx]);
                }
            }
        } else {
            for (size_t k = half; k < n; ++k) {
                a[k - half + step] = static_cast<uint8_t>(a[k - half + step] ^ a[k]);
            }
        }
    }

    void m2c_scalar(uint8_t* a, size_t n) const noexcept {
        if (n <= 2u) return;
        if (n == 4u) { taylor_expand_scalar(a, 4u, 2u); return; }
        if (n == 8u) {
            taylor_expand_scalar(a, 8u, 4u);
            m2c_scalar(a, 4u);
            m2c_scalar(a + 4u, 4u);
            return;
        }
        if (n == 16u) {
            taylor_expand_scalar(a, 16u, 4u);
            for (size_t j = 0; j < 4u; ++j) m2c_scalar(a + 4u * j, 4u);
            for (size_t k = 0; k < 4u; ++k) {
                uint8_t col[4] = { a[k], a[4u + k], a[8u + k], a[12u + k] };
                m2c_scalar(col, 4u);
                a[k] = col[0]; a[4u + k] = col[1]; a[8u + k] = col[2]; a[12u + k] = col[3];
            }
            return;
        }
        const size_t M = n / 16u;
        if (M > 16u) return;
        taylor_expand_scalar(a, n, 16u);
        for (size_t j = 0; j < M; ++j) m2c_scalar(a + 16u * j, 16u);
        uint8_t col[16];
        for (size_t k = 0; k < 16u; ++k) {
            for (size_t j = 0; j < M; ++j) col[j] = a[16u * j + k];
            m2c_scalar(col, M);
            for (size_t j = 0; j < M; ++j) a[16u * j + k] = col[j];
        }
    }

    void c2m_scalar(uint8_t* a, size_t n) const noexcept {
        if (n <= 2u) return;
        if (n == 4u) { taylor_unexpand_scalar(a, 4u, 2u); return; }
        if (n == 8u) {
            c2m_scalar(a, 4u);
            c2m_scalar(a + 4u, 4u);
            taylor_unexpand_scalar(a, 8u, 4u);
            return;
        }
        if (n == 16u) {
            for (size_t k = 0; k < 4u; ++k) {
                uint8_t col[4] = { a[k], a[4u + k], a[8u + k], a[12u + k] };
                c2m_scalar(col, 4u);
                a[k] = col[0]; a[4u + k] = col[1]; a[8u + k] = col[2]; a[12u + k] = col[3];
            }
            for (size_t j = 0; j < 4u; ++j) c2m_scalar(a + 4u * j, 4u);
            taylor_unexpand_scalar(a, 16u, 4u);
            return;
        }
        const size_t M = n / 16u;
        if (M > 16u) return;
        uint8_t col[16];
        for (size_t k = 0; k < 16u; ++k) {
            for (size_t j = 0; j < M; ++j) col[j] = a[16u * j + k];
            c2m_scalar(col, M);
            for (size_t j = 0; j < M; ++j) a[16u * j + k] = col[j];
        }
        for (size_t j = 0; j < M; ++j) c2m_scalar(a + 16u * j, 16u);
        taylor_unexpand_scalar(a, n, 16u);
    }

    void lch_fft_scalar(const LchGF8Context& ctx, uint8_t* a, uint32_t shift, uint32_t size) const noexcept {
        if (size <= 1u) return;
        const int log_n = static_cast<int>(std::countr_zero(size));
        for (int stage = log_n - 1; stage >= 0; --stage) {
            const uint32_t half = 1u << stage;
            const uint32_t step = half << 1;
            if (half >= 32u) {
                for (uint32_t blk = 0; blk < size; blk += step) {
                    const uint8_t tw = ctx.tw[static_cast<size_t>(stage)][(shift + blk) >> (stage + 1)];
                    gf8_r2_fwd_loop(a + blk, a + blk + half, half, tw, 1u, 0u, false);
                }
            } else {
                for (uint32_t blk = 0; blk < size; blk += step) {
                    const uint8_t tw = ctx.tw[static_cast<size_t>(stage)][(shift + blk) >> (stage + 1)];
                    if (tw == 0u) {
                        for (uint32_t i = 0; i < half; ++i) {
                            a[blk + half + i] = static_cast<uint8_t>(a[blk + i] ^ a[blk + half + i]);
                        }
                    } else if (tw == 1u) {
                        for (uint32_t i = 0; i < half; ++i) {
                            const uint8_t lo = static_cast<uint8_t>(a[blk + i] ^ a[blk + half + i]);
                            a[blk + half + i] = a[blk + i];
                            a[blk + i] = lo;
                        }
                    } else {
                        for (uint32_t i = 0; i < half; ++i) {
                            const uint8_t x = a[blk + i];
                            const uint8_t y = a[blk + half + i];
                            const uint8_t lo = static_cast<uint8_t>(x ^ gf256_mul(y, tw));
                            a[blk + i] = lo;
                            a[blk + half + i] = static_cast<uint8_t>(lo ^ y);
                        }
                    }
                }
            }
        }
    }

    void lch_ifft_scalar(const LchGF8Context& ctx, uint8_t* a, uint32_t shift, uint32_t size) const noexcept {
        if (size <= 1u) return;
        const int log_n = static_cast<int>(std::countr_zero(size));
        for (int stage = 0; stage < log_n; ++stage) {
            const uint32_t half = 1u << stage;
            const uint32_t step = half << 1;
            if (half >= 32u) {
                for (uint32_t blk = 0; blk < size; blk += step) {
                    const uint8_t tw = ctx.tw[static_cast<size_t>(stage)][(shift + blk) >> (stage + 1)];
                    gf8_r2_inv_loop(a + blk, a + blk + half, half, tw, 1u, 0u, false);
                }
            } else {
                for (uint32_t blk = 0; blk < size; blk += step) {
                    const uint8_t tw = ctx.tw[static_cast<size_t>(stage)][(shift + blk) >> (stage + 1)];
                    if (tw == 0u) {
                        for (uint32_t i = 0; i < half; ++i) {
                            a[blk + half + i] = static_cast<uint8_t>(a[blk + i] ^ a[blk + half + i]);
                        }
                    } else if (tw == 1u) {
                        for (uint32_t i = 0; i < half; ++i) {
                            const uint8_t lo = a[blk + i];
                            const uint8_t hi = a[blk + half + i];
                            a[blk + half + i] = static_cast<uint8_t>(lo ^ hi);
                            a[blk + i] = hi;
                        }
                    } else {
                        for (uint32_t i = 0; i < half; ++i) {
                            const uint8_t lo = a[blk + i];
                            const uint8_t hi = a[blk + half + i];
                            const uint8_t y = static_cast<uint8_t>(lo ^ hi);
                            a[blk + half + i] = y;
                            a[blk + i] = static_cast<uint8_t>(lo ^ gf256_mul(y, tw));
                        }
                    }
                }
            }
        }
    }
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t M = 0;
    uint8_t alpha = kDefaultTowerAlpha;
    uint16_t beta = 0;
    uint8_t beta_lo = 0;
    bool point_evaluated = false;
    bool wire_is_planar = true;
    bool use_nt_stores = false;
    LchKernelOpts kopts{};

    // Lower 128-pt Cantor chain on H_1 = alpha + H_0
    std::array<uint8_t, 7> h0_basis{};
    LchGF8Context ctx_low128{};
    std::array<uint8_t, 128> y_low{};
    std::array<uint8_t, 128> y0_base{};

    // Inner t_1 in H_1 chain (7-dim, 128 cosets, ALL Tr(t_1) == 1 -> ZERO zero-coset!)
    std::array<uint8_t, 7> t1_basis{};
    uint8_t t1_gamma = 0;
    LchGF8Context ctx_t1{};
    std::array<uint8_t, 128> a1_tilde_by_m1{};

    // Precomputed per-(m1, j) leaf tables (16,384 entries)
    std::vector<uint8_t> y0_star;
    std::vector<uint16_t> y_star_16;
    std::vector<uint16_t> x_tilde_a01;
    std::vector<TowerTwiddle> tw_a01;

    // Precomputed GF(2^8) powers
    std::array<std::array<uint8_t, 256>, 256> pow_tab{};
    std::array<std::array<uint8_t, 256>, 256> inv_pow_tab{};

    // Outer a_2 chain (M_2 in {1, 2, 3, 4}, M_par in {1, 2, 4})
    uint32_t M2 = 1;
    uint32_t M_par = 1;
    int r2 = 0;
    std::array<uint8_t, 2> a2_basis{};
    uint8_t a2_gamma = 1;
    LchGF8Context ctx_a2{};
    std::array<uint8_t, 4> a2_vals{};
    int zero_a2_coset = -1;
    std::array<uint8_t, 4> lagrange_rel{};

    // Rate profile & geometry
    Regime2ARateProfile profile = Regime2ARateProfile::HighRate;

    uint32_t blk_M1 = 1;
    uint32_t n_par_M1 = 1;
    uint32_t blk_orbits1 = 128;
    uint32_t n_par_orbits1 = 128;
    uint32_t num_blocks1 = 1;
    int blk_dim_M1 = 0;
    int n_dim_M1 = 0;

    bool m2_direct_low = false;
    bool m2_direct_high = false;
    uint32_t blk_M2 = 1;
    uint32_t blk0_R = 0;
    uint32_t blk0_K = 0;
    uint32_t blk0_inner_M1 = 1;
    Regime2ARateProfile blk0_inner_profile = Regime2ARateProfile::HighRate;

    uint32_t total_parent_orbits = 128;
    std::vector<uint32_t> code_slot_pos;
    std::vector<int32_t> pos_to_shard;
    std::vector<uint32_t> eval_points_gf32;

    std::shared_ptr<const FwhtGF16Table> fwht_tab;
    DecodePlan cached_enc_plan{};

    uint32_t max_team_threads = 1;
    uint32_t hw_num_ccds = 1;
    size_t max_plane_tile = 32;

    uint32_t gf32_point(uint32_t a2_idx, uint32_t inner_pos) const noexcept {
        const uint8_t a2 = a2_vals[a2_idx];
        const uint16_t a01 = x_tilde_a01[inner_pos];
        const uint16_t lo16 = tower_pack(gf256_mul(a2, tower_lo(a01)), gf256_mul(a2, tower_hi(a01)));
        const uint16_t hi16 = static_cast<uint16_t>(a2);
        return gf32_pack(lo16, hi16);
    }

    // ------------------------------------------------------------------------
    // Inner Variant 3B Forward / Inverse Block on t_1 in H_1 (100% pure GF(2^8)!)
    //   Upgraded with +64B skewed row_stride, in-place strided c_buf (0 memcpys!),
    //   batched v3b_gather_scale / scatter_unscale, and per-coset skip!
    // ------------------------------------------------------------------------
    template <typename NeedCosetFn, typename EmitFn>
    void inner_v3b_forward_coop(uint8_t* coeffs_slab,
                                uint32_t m1_shift,
                                uint32_t M1_cnt,
                                size_t plane_bytes,
                                bool out_pt16,
                                uint8_t* team_scratch,
                                uint32_t tid,
                                uint32_t team_size,
                                SpinBarrier* bar,
                                NeedCosetFn&& need_coset,
                                EmitFn&& emit_fn) const noexcept {
        uint32_t last_needed_m = 0u;
        for (uint32_t m = 0u; m < M1_cnt; ++m) {
            if (need_coset(m)) last_needed_m = m + 1u;
        }
        if (last_needed_m == 0u) return;

        const size_t row_stride = v4b_row_stride(M1_cnt, plane_bytes);
        const uint32_t up_out_lim = (last_needed_m <= (M1_cnt >> 1))
            ? next_pow2_u32(last_needed_m) : 0u;

        if (M1_cnt > 1u) {
            for (uint32_t k = tid; k < 256u; k += team_size) {
                gf8_lch_fft_slab(ctx_t1, coeffs_slab + static_cast<size_t>(k) * row_stride,
                                 plane_bytes, plane_bytes, m1_shift, M1_cnt, kopts, 0u, up_out_lim);
            }
            team_sync(bar);
        }

        uint8_t* c_buf = team_scratch + static_cast<size_t>(tid) * kV4BThreadScratchRows * plane_bytes;

        for (uint32_t m = tid; m < last_needed_m; m += team_size) {
            if (!need_coset(m)) continue;
            const uint32_t m1 = m1_shift + m;
            const uint8_t t1 = ctx_t1.points[m1];
            v3b_gather_scale_256_avx2(c_buf, coeffs_slab + static_cast<size_t>(m) * plane_bytes,
                                      row_stride, plane_bytes, pow_tab[t1].data());
            monomial_to_cantor_gf256_avx2(c_buf, plane_bytes, plane_bytes, 256u);
            gf8_lch_fft_slab(ctx_low128, c_buf, 2u * plane_bytes, plane_bytes, 0u, 128u, kopts);
            gf8_lch_fft_slab(ctx_low128, c_buf + plane_bytes, 2u * plane_bytes, plane_bytes, 0u, 128u, kopts);

            const uint32_t global_base = 128u * m1;
            const uint32_t local_base = 128u * m;
            for (uint32_t j = 0; j < 128u; ++j) {
                uint8_t* aj = c_buf + static_cast<size_t>(2u * j) * plane_bytes;
                const uint8_t* bj = aj + plane_bytes;
                if (out_pt16) {
                    v3b_rem_point_toggle_avx2(aj, bj, plane_bytes, y0_star[global_base + j]);
                }
                emit_fn(local_base + j, aj, bj);
            }
        }
        team_sync(bar);
    }

    template <typename LoadFn>
    void inner_v3b_inverse_coop(uint8_t* coeffs_slab,
                                uint32_t m1_shift,
                                uint32_t M1_cnt,
                                size_t plane_bytes,
                                bool in_pt16,
                                uint8_t* team_scratch,
                                uint32_t tid,
                                uint32_t team_size,
                                SpinBarrier* bar,
                                LoadFn&& load_fn) const noexcept {
        const size_t row_stride = v4b_row_stride(M1_cnt, plane_bytes);
        uint8_t* c_buf = team_scratch + static_cast<size_t>(tid) * kV4BThreadScratchRows * plane_bytes;

        for (uint32_t m = tid; m < M1_cnt; m += team_size) {
            const uint32_t m1 = m1_shift + m;
            const uint8_t t1 = ctx_t1.points[m1];
            const uint32_t global_base = 128u * m1;
            const uint32_t local_base = 128u * m;
            uint32_t last_nz_j = 0u;
            for (uint32_t j = 0; j < 128u; ++j) {
                uint8_t* aj = c_buf + static_cast<size_t>(2u * j) * plane_bytes;
                uint8_t* bj = aj + plane_bytes;
                if (load_fn(local_base + j, aj, bj)) {
                    last_nz_j = j + 1u;
                    if (in_pt16) {
                        v3b_rem_point_toggle_avx2(aj, bj, plane_bytes, y0_star[global_base + j]);
                    }
                } else {
                    std::memset(aj, 0, 2u * plane_bytes);
                }
            }
            uint8_t* col_base = coeffs_slab + static_cast<size_t>(m) * plane_bytes;
            if (last_nz_j == 0u) {
                for (uint32_t k = 0; k < 256u; ++k) {
                    std::memset(col_base + static_cast<size_t>(k) * row_stride, 0, plane_bytes);
                }
                continue;
            }
            const uint32_t j_lim = (last_nz_j <= 64u) ? next_pow2_u32(last_nz_j) : 0u;
            gf8_lch_ifft_slab(ctx_low128, c_buf, 2u * plane_bytes, plane_bytes, 0u, 128u, kopts, j_lim);
            gf8_lch_ifft_slab(ctx_low128, c_buf + plane_bytes, 2u * plane_bytes, plane_bytes, 0u, 128u, kopts, j_lim);
            cantor_to_monomial_gf256_avx2(c_buf, plane_bytes, plane_bytes, 256u);
            v3b_scatter_unscale_256_avx2(col_base, c_buf, row_stride, plane_bytes, inv_pow_tab[t1].data());
        }
        team_sync(bar);

        if (M1_cnt > 1u) {
            for (uint32_t k = tid; k < 256u; k += team_size) {
                gf8_lch_ifft_slab(ctx_t1, coeffs_slab + static_cast<size_t>(k) * row_stride,
                                  plane_bytes, plane_bytes, m1_shift, M1_cnt, kopts);
            }
            team_sync(bar);
        }
    }

    // 1-pass register-accumulated formal derivative with fused extra_xor_src!
    void inner_v3b_formal_deriv_coop(uint8_t* __restrict dst_slab,
                                     const uint8_t* __restrict src_slab,
                                     uint32_t M1_cnt,
                                     size_t plane_bytes,
                                     uint32_t tid,
                                     uint32_t team_size,
                                     SpinBarrier* bar) const noexcept {
        const size_t row_stride = v4b_row_stride(M1_cnt, plane_bytes);
        for (uint32_t k = tid; k < 256u; k += team_size) {
            uint8_t* drow = dst_slab + static_cast<size_t>(k) * row_stride;
            const uint8_t* srow = src_slab + static_cast<size_t>(k) * row_stride;
            const uint8_t* extra = ((k & 1u) == 0u)
                ? (src_slab + static_cast<size_t>(k + 1u) * row_stride)
                : nullptr;
            gf8_lch_formal_deriv_slab(ctx_t1, drow, srow, plane_bytes, plane_bytes, M1_cnt, extra);
        }
        team_sync(bar);
    }

    // ------------------------------------------------------------------------
    // L2-Blocked Parallel Taylor Expand & Unexpand:
    //   Runs top levels in parallel ONLY while num_blks < team_size, then switches
    //   to depth-first L1d/L2-resident taylor_{expand,unexpand}_binomial_avx2!
    //   Eliminates 12-15 full-slab L3/DRAM sweeps and barriers per coset!
    // ------------------------------------------------------------------------
    void par_taylor_expand_coop(uint8_t* buf, size_t n_tot, size_t shift_deg,
                                size_t plane_bytes, uint32_t tid,
                                uint32_t team_size, SpinBarrier* bar) const noexcept {
        for (size_t sz = n_tot; sz > shift_deg; sz >>= 1) {
            const size_t num_blks = n_tot / sz;
            if (num_blks >= team_size) {
                for (size_t b = tid; b < num_blks; b += team_size) {
                    taylor_expand_binomial_avx2(buf + b * sz * plane_bytes,
                                                plane_bytes, plane_bytes, sz, shift_deg);
                }
                team_sync(bar);
                return;
            }
            const size_t half = sz >> 1;
            const size_t step = half / shift_deg;
            for (size_t b = 0; b < num_blks; ++b) {
                uint8_t* bp = buf + b * sz * plane_bytes;
                for (size_t w_end = sz; w_end > half; w_end -= step) {
                    const size_t w_beg = (w_end > half + step) ? (w_end - step) : half;
                    const size_t w_len = w_end - w_beg;
                    for (size_t i = tid; i < w_len; i += team_size) {
                        const size_t idx = w_beg + i;
                        gf8_xor_avx2(bp + (idx - half + step) * plane_bytes,
                                     bp + idx * plane_bytes, plane_bytes);
                    }
                    team_sync(bar);
                }
            }
        }
    }

    void par_taylor_unexpand_coop(uint8_t* buf, size_t n_tot, size_t shift_deg,
                                  size_t plane_bytes, uint32_t tid,
                                  uint32_t team_size, SpinBarrier* bar) const noexcept {
        // Largest power-of-2 leaf_sz <= n_tot such that n_tot / leaf_sz >= team_size
        size_t leaf_sz = n_tot;
        while (leaf_sz > shift_deg && (n_tot / leaf_sz) < team_size) {
            leaf_sz >>= 1;
        }
        size_t start_sz = shift_deg << 1;
        if (leaf_sz > shift_deg) {
            const size_t num_blks = n_tot / leaf_sz;
            for (size_t b = tid; b < num_blks; b += team_size) {
                taylor_unexpand_binomial_avx2(buf + b * leaf_sz * plane_bytes,
                                              plane_bytes, plane_bytes, leaf_sz, shift_deg);
            }
            team_sync(bar);
            start_sz = leaf_sz << 1;
        }
        for (size_t sz = start_sz; sz <= n_tot; sz <<= 1) {
            const size_t half = sz >> 1;
            const size_t step = half / shift_deg;
            const size_t num_blks = n_tot / sz;
            for (size_t b = 0; b < num_blks; ++b) {
                uint8_t* bp = buf + b * sz * plane_bytes;
                for (size_t w_beg = half; w_beg < sz; w_beg += step) {
                    const size_t w_end = std::min(sz, w_beg + step);
                    const size_t w_len = w_end - w_beg;
                    for (size_t i = tid; i < w_len; i += team_size) {
                        const size_t idx = w_beg + i;
                        gf8_xor_avx2(bp + (idx - half + step) * plane_bytes,
                                     bp + idx * plane_bytes, plane_bytes);
                    }
                    team_sync(bar);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Single-a_2 Block (16,384 orbits = 65,536 GF(2^8) degrees) Forward / Inverse!
    //   Upgraded with L2-blocked Taylor, cache-tiled +64B-skewed transpose,
    //   per-coset skip, and lazy v4b_rem_to_point (only on emitted positions!).
    // ------------------------------------------------------------------------
    template <typename NeedInnerCosetFn, typename Emit4Fn>
    void single_a2_forward_coop(uint8_t* q_mon,
                                uint8_t* ab_slab,
                                uint8_t a2,
                                size_t plane_bytes,
                                uint8_t* team_scratch,
                                uint32_t tid,
                                uint32_t team_size,
                                SpinBarrier* bar,
                                NeedInnerCosetFn&& need_inner_coset,
                                Emit4Fn&& emit4) const noexcept {
        if (a2 != 1u) {
            const auto& ptab = pow_tab[a2];
            for (uint32_t k = tid; k < 65536u; k += team_size) {
                const uint8_t sc = ptab[k % 255u];
                if (sc != 1u) {
                    uint8_t* row = q_mon + static_cast<size_t>(k) * plane_bytes;
                    gf8_scale_avx2(row, row, plane_bytes, sc);
                }
            }
            team_sync(bar);
        }

        // Step 3a: L2-blocked Taylor expand by y~ = x~^2 + x~
        par_taylor_expand_coop(q_mon, 65536u, 2u, plane_bytes, tid, team_size, bar);

        // Deinterleave even -> A_buf, odd -> B_buf
        uint8_t* A_buf = ab_slab;
        uint8_t* B_buf = ab_slab + static_cast<size_t>(32768u) * plane_bytes;
        for (uint32_t m = tid; m < 32768u; m += team_size) {
            std::memcpy(A_buf + static_cast<size_t>(m) * plane_bytes,
                        q_mon + static_cast<size_t>(2u * m) * plane_bytes, plane_bytes);
            std::memcpy(B_buf + static_cast<size_t>(m) * plane_bytes,
                        q_mon + static_cast<size_t>(2u * m + 1u) * plane_bytes, plane_bytes);
        }
        team_sync(bar);

        // Step 3b: L2-blocked Taylor expand A_buf and B_buf by t = y~^256 + y~
        par_taylor_expand_coop(A_buf, 32768u, 256u, plane_bytes, tid, team_size, bar);
        par_taylor_expand_coop(B_buf, 32768u, 256u, plane_bytes, tid, team_size, bar);

        // Step 3c: Cache-blocked +64B-skewed transpose [j][k] (128x256) -> [k][j] (256x128) + m2c(128)!
        const size_t row_stride = v4b_row_stride(128u, plane_bytes);
        const size_t slab128_sz = v4b_slab_bytes(128u, plane_bytes);
        uint8_t* A_v3b = q_mon;
        uint8_t* B_v3b = q_mon + slab128_sz;
        const uint32_t k_blk_sz = std::max<uint32_t>(1u, std::min<uint32_t>(16u, 256u / team_size));
        const uint32_t num_kblks = (256u + k_blk_sz - 1u) / k_blk_sz;
        for (uint32_t kb = tid; kb < num_kblks; kb += team_size) {
            const uint32_t k0 = kb * k_blk_sz;
            const uint32_t k1 = std::min<uint32_t>(256u, k0 + k_blk_sz);
            for (uint32_t j = 0u; j < 128u; ++j) {
                const uint8_t* ab_j = A_buf + static_cast<size_t>(256u * j) * plane_bytes;
                const uint8_t* bb_j = B_buf + static_cast<size_t>(256u * j) * plane_bytes;
                const size_t j_off = static_cast<size_t>(j) * plane_bytes;
                for (uint32_t k = k0; k < k1; ++k) {
                    std::memcpy(A_v3b + static_cast<size_t>(k) * row_stride + j_off,
                                ab_j + static_cast<size_t>(k) * plane_bytes, plane_bytes);
                    std::memcpy(B_v3b + static_cast<size_t>(k) * row_stride + j_off,
                                bb_j + static_cast<size_t>(k) * plane_bytes, plane_bytes);
                }
            }
            for (uint32_t k = k0; k < k1; ++k) {
                monomial_to_cantor_gf256_avx2(A_v3b + static_cast<size_t>(k) * row_stride,
                                              plane_bytes, plane_bytes, 128u);
                monomial_to_cantor_gf256_avx2(B_v3b + static_cast<size_t>(k) * row_stride,
                                              plane_bytes, plane_bytes, 128u);
            }
        }
        team_sync(bar);

        // Step 4: TWO 16,384-pt Variant 3B forwards (skipping unneeded m1 cosets!)
        // Always emits Remainder (p0, p1, p2, p3); caller runs v4b_rem_to_point ONLY on actually emitted positions!
        uint8_t* out_a0 = A_buf;
        uint8_t* out_a1 = A_buf + static_cast<size_t>(16384u) * plane_bytes;
        inner_v3b_forward_coop(
            A_v3b, 0u, 128u, plane_bytes, false, team_scratch, tid, team_size, bar,
            need_inner_coset,
            [&](uint32_t pos, const uint8_t* lo, const uint8_t* hi) {
                std::memcpy(out_a0 + static_cast<size_t>(pos) * plane_bytes, lo, plane_bytes);
                std::memcpy(out_a1 + static_cast<size_t>(pos) * plane_bytes, hi, plane_bytes);
            });

        inner_v3b_forward_coop(
            B_v3b, 0u, 128u, plane_bytes, false, team_scratch, tid, team_size, bar,
            need_inner_coset,
            [&](uint32_t pos, const uint8_t* b0, const uint8_t* b1) {
                uint8_t* p0 = out_a0 + static_cast<size_t>(pos) * plane_bytes;
                uint8_t* p1 = out_a1 + static_cast<size_t>(pos) * plane_bytes;
                uint8_t* p2 = const_cast<uint8_t*>(b0);
                uint8_t* p3 = const_cast<uint8_t*>(b1);
                emit4(pos, p0, p1, p2, p3);
            });
    }

    template <typename Load4Fn>
    void single_a2_inverse_coop(uint8_t* q_mon_out,
                                uint8_t* ab_slab,
                                uint8_t a2,
                                size_t plane_bytes,
                                bool in_point_gf32,
                                uint8_t* team_scratch,
                                uint32_t tid,
                                uint32_t team_size,
                                SpinBarrier* bar,
                                Load4Fn&& load4) const noexcept {
        uint8_t* in_a0 = ab_slab;
        uint8_t* in_a1 = in_a0 + static_cast<size_t>(16384u) * plane_bytes;
        uint8_t* in_b0 = in_a1 + static_cast<size_t>(16384u) * plane_bytes;
        uint8_t* in_b1 = in_b0 + static_cast<size_t>(16384u) * plane_bytes;

        for (uint32_t pos = tid; pos < 16384u; pos += team_size) {
            const size_t po = static_cast<size_t>(pos) * plane_bytes;
            if (load4(pos, in_a0 + po, in_a1 + po, in_b0 + po, in_b1 + po)) {
                if (in_point_gf32) {
                    v4b_point_to_rem_avx2(in_a0 + po, in_a1 + po, in_b0 + po, in_b1 + po,
                                          plane_bytes, y0_star[pos], tw_a01[pos]);
                }
            } else {
                std::memset(in_a0 + po, 0, plane_bytes);
                std::memset(in_a1 + po, 0, plane_bytes);
                std::memset(in_b0 + po, 0, plane_bytes);
                std::memset(in_b1 + po, 0, plane_bytes);
            }
        }
        team_sync(bar);

        // Step 4^-1: TWO 16,384-pt Variant 3B inverses into +64B-skewed A_v3b, B_v3b
        const size_t row_stride = v4b_row_stride(128u, plane_bytes);
        const size_t slab128_sz = v4b_slab_bytes(128u, plane_bytes);
        uint8_t* A_v3b = q_mon_out;
        uint8_t* B_v3b = q_mon_out + slab128_sz;
        inner_v3b_inverse_coop(
            A_v3b, 0u, 128u, plane_bytes, false, team_scratch, tid, team_size, bar,
            [&](uint32_t pos, uint8_t* lo, uint8_t* hi) -> bool {
                const size_t po = static_cast<size_t>(pos) * plane_bytes;
                std::memcpy(lo, in_a0 + po, plane_bytes);
                std::memcpy(hi, in_a1 + po, plane_bytes);
                return true;
            });
        inner_v3b_inverse_coop(
            B_v3b, 0u, 128u, plane_bytes, false, team_scratch, tid, team_size, bar,
            [&](uint32_t pos, uint8_t* lo, uint8_t* hi) -> bool {
                const size_t po = static_cast<size_t>(pos) * plane_bytes;
                std::memcpy(lo, in_b0 + po, plane_bytes);
                std::memcpy(hi, in_b1 + po, plane_bytes);
                return true;
            });

        // Step 3c^-1: c2m(128) + cache-blocked transpose [k][j] -> [j][k] into ab_slab
        uint8_t* A_buf = ab_slab;
        uint8_t* B_buf = ab_slab + static_cast<size_t>(32768u) * plane_bytes;
        const uint32_t k_blk_sz = std::max<uint32_t>(1u, std::min<uint32_t>(16u, 256u / team_size));
        const uint32_t num_kblks = (256u + k_blk_sz - 1u) / k_blk_sz;
        for (uint32_t kb = tid; kb < num_kblks; kb += team_size) {
            const uint32_t k0 = kb * k_blk_sz;
            const uint32_t k1 = std::min<uint32_t>(256u, k0 + k_blk_sz);
            for (uint32_t k = k0; k < k1; ++k) {
                cantor_to_monomial_gf256_avx2(A_v3b + static_cast<size_t>(k) * row_stride,
                                              plane_bytes, plane_bytes, 128u);
                cantor_to_monomial_gf256_avx2(B_v3b + static_cast<size_t>(k) * row_stride,
                                              plane_bytes, plane_bytes, 128u);
            }
            for (uint32_t j = 0u; j < 128u; ++j) {
                uint8_t* ab_j = A_buf + static_cast<size_t>(256u * j) * plane_bytes;
                uint8_t* bb_j = B_buf + static_cast<size_t>(256u * j) * plane_bytes;
                const size_t j_off = static_cast<size_t>(j) * plane_bytes;
                for (uint32_t k = k0; k < k1; ++k) {
                    std::memcpy(ab_j + static_cast<size_t>(k) * plane_bytes,
                                A_v3b + static_cast<size_t>(k) * row_stride + j_off, plane_bytes);
                    std::memcpy(bb_j + static_cast<size_t>(k) * plane_bytes,
                                B_v3b + static_cast<size_t>(k) * row_stride + j_off, plane_bytes);
                }
            }
        }
        team_sync(bar);

        // Step 3b^-1: L2-blocked unexpand A_buf, B_buf by t = y~^256 + y~
        par_taylor_unexpand_coop(A_buf, 32768u, 256u, plane_bytes, tid, team_size, bar);
        par_taylor_unexpand_coop(B_buf, 32768u, 256u, plane_bytes, tid, team_size, bar);

        // Interleave A_buf, B_buf -> q_mon_out[0..65535]
        for (uint32_t m = tid; m < 32768u; m += team_size) {
            std::memcpy(q_mon_out + static_cast<size_t>(2u * m) * plane_bytes,
                        A_buf + static_cast<size_t>(m) * plane_bytes, plane_bytes);
            std::memcpy(q_mon_out + static_cast<size_t>(2u * m + 1u) * plane_bytes,
                        B_buf + static_cast<size_t>(m) * plane_bytes, plane_bytes);
        }
        team_sync(bar);

        // Step 3a^-1: L2-blocked unexpand q_mon_out by y~ = x~^2 + x~
        par_taylor_unexpand_coop(q_mon_out, 65536u, 2u, plane_bytes, tid, team_size, bar);

        // Step 2^-1: Unscale by a2^{-k % 255}
        if (a2 != 1u) {
            const auto& iptab = inv_pow_tab[a2];
            for (uint32_t k = tid; k < 65536u; k += team_size) {
                const uint8_t sc = iptab[k % 255u];
                if (sc != 1u) {
                    uint8_t* row = q_mon_out + static_cast<size_t>(k) * plane_bytes;
                    gf8_scale_avx2(row, row, plane_bytes, sc);
                }
            }
            team_sync(bar);
        }
    }

    // ------------------------------------------------------------------------
    // Fast 1-Byte Single-Coset Variant 4B Forward / Inverse (for M_2 > 1 Locator)
    // ------------------------------------------------------------------------
    CHEETAH_NOINLINE_NOVEC
    void scalar_a2_inverse_from_gf16(const uint16_t* vals16, uint8_t a2,
                                     uint8_t* poly_out_65536, uint8_t* sc_32768) const noexcept {
        uint8_t* A_v3b = sc_32768;
        uint8_t a_ev[128], b_ev[128], c[256];
        for (uint32_t m1 = 0; m1 < 128u; ++m1) {
            const uint8_t t1 = ctx_t1.points[m1];
            const uint32_t base = 128u * m1;
            for (uint32_t j = 0; j < 128u; ++j) {
                const uint16_t v = vals16[base + j];
                const uint8_t hi = tower_hi(v);
                const uint8_t lo = static_cast<uint8_t>(tower_lo(v) ^ gf256_mul(y0_star[base + j], hi));
                a_ev[j] = lo;
                b_ev[j] = hi;
            }
            lch_ifft_scalar(ctx_low128, a_ev, 0u, 128u);
            lch_ifft_scalar(ctx_low128, b_ev, 0u, 128u);
            for (uint32_t j = 0; j < 128u; ++j) {
                c[2u * j] = a_ev[j];
                c[2u * j + 1u] = b_ev[j];
            }
            c2m_scalar(c, 256u);
            const auto& iptab = inv_pow_tab[t1];
            for (uint32_t k = 0; k < 256u; ++k) {
                A_v3b[k * 128u + m1] = gf256_mul(c[k], iptab[k]);
            }
        }
        for (uint32_t k = 0; k < 256u; ++k) {
            uint8_t* row = A_v3b + k * 128u;
            lch_ifft_scalar(ctx_t1, row, 0u, 128u);
            c2m_scalar(row, 128u);
        }
        uint8_t* A_mon = poly_out_65536 + 32768u;
        for (uint32_t j = 0; j < 128u; ++j) {
            for (uint32_t k = 0; k < 256u; ++k) {
                A_mon[256u * j + k] = A_v3b[k * 128u + j];
            }
        }
        taylor_unexpand_scalar(A_mon, 32768u, 256u);
        std::memcpy(sc_32768, A_mon, 32768u);
        for (uint32_t m = 0; m < 32768u; ++m) {
            poly_out_65536[2u * m] = sc_32768[m];
            poly_out_65536[2u * m + 1u] = 0u;
        }
        taylor_unexpand_scalar(poly_out_65536, 65536u, 2u);
        if (a2 != 1u) {
            const auto& iptab = inv_pow_tab[a2];
            for (uint32_t k = 0; k < 65536u; ++k) {
                poly_out_65536[k] = gf256_mul(poly_out_65536[k], iptab[k % 255u]);
            }
        }
    }

    CHEETAH_NOINLINE_NOVEC
    void scalar_a2_forward_to_gf32(const uint8_t* poly_65536, uint8_t a2,
                                   uint32_t* out_gf32_16384, uint8_t* sc_131072) const noexcept {
        uint8_t* q = sc_131072;
        uint8_t* A_buf = sc_131072 + 65536u;
        uint8_t* B_buf = A_buf + 32768u;
        if (a2 == 1u) {
            std::memcpy(q, poly_65536, 65536u);
        } else {
            const auto& ptab = pow_tab[a2];
            for (uint32_t k = 0; k < 65536u; ++k) {
                q[k] = gf256_mul(poly_65536[k], ptab[k % 255u]);
            }
        }
        taylor_expand_scalar(q, 65536u, 2u);
        for (uint32_t m = 0; m < 32768u; ++m) {
            A_buf[m] = q[2u * m];
            B_buf[m] = q[2u * m + 1u];
        }
        taylor_expand_scalar(A_buf, 32768u, 256u);
        taylor_expand_scalar(B_buf, 32768u, 256u);
        uint8_t* A_v3b = q;
        uint8_t* B_v3b = q + 32768u;
        for (uint32_t k = 0; k < 256u; ++k) {
            uint8_t* ar = A_v3b + k * 128u;
            uint8_t* br = B_v3b + k * 128u;
            for (uint32_t j = 0; j < 128u; ++j) {
                ar[j] = A_buf[256u * j + k];
                br[j] = B_buf[256u * j + k];
            }
            m2c_scalar(ar, 128u);
            m2c_scalar(br, 128u);
            lch_fft_scalar(ctx_t1, ar, 0u, 128u);
            lch_fft_scalar(ctx_t1, br, 0u, 128u);
        }
        uint8_t ca[256], cb[256], a0[128], a1[128], b0[128], b1[128];
        for (uint32_t m1 = 0; m1 < 128u; ++m1) {
            const uint8_t t1 = ctx_t1.points[m1];
            const auto& ptab = pow_tab[t1];
            for (uint32_t k = 0; k < 256u; ++k) {
                ca[k] = gf256_mul(A_v3b[k * 128u + m1], ptab[k]);
                cb[k] = gf256_mul(B_v3b[k * 128u + m1], ptab[k]);
            }
            m2c_scalar(ca, 256u);
            m2c_scalar(cb, 256u);
            for (uint32_t j = 0; j < 128u; ++j) {
                a0[j] = ca[2u * j]; a1[j] = ca[2u * j + 1u];
                b0[j] = cb[2u * j]; b1[j] = cb[2u * j + 1u];
            }
            lch_fft_scalar(ctx_low128, a0, 0u, 128u);
            lch_fft_scalar(ctx_low128, a1, 0u, 128u);
            lch_fft_scalar(ctx_low128, b0, 0u, 128u);
            lch_fft_scalar(ctx_low128, b1, 0u, 128u);
            const uint32_t base = 128u * m1;
            for (uint32_t j = 0; j < 128u; ++j) {
                const uint32_t pos = base + j;
                const uint8_t y0s = y0_star[pos];
                const uint16_t A_pt = tower_pack(static_cast<uint8_t>(a0[j] ^ gf256_mul(y0s, a1[j])), a1[j]);
                const uint16_t B_pt = tower_pack(static_cast<uint8_t>(b0[j] ^ gf256_mul(y0s, b1[j])), b1[j]);
                const uint16_t L0 = static_cast<uint16_t>(A_pt ^ tower_mul(x_tilde_a01[pos], B_pt, alpha));
                out_gf32_16384[pos] = gf32_pack(L0, B_pt);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Locator Views & Preparation (16-lane AVX2 FWHT + fast table tower/gf32 inv!)
    // ------------------------------------------------------------------------
    struct M1Locator {
        const uint16_t* lam = nullptr;
        const uint16_t* lam_d_inv = nullptr;
        const uint8_t* is_erased = nullptr;
        const uint8_t* is_virt = nullptr;
        std::array<uint8_t, 128> coset_erased_all{};
        std::array<uint8_t, 128> coset_erased_data{};
        std::array<uint8_t, 128> coset_surv_virt{};
        bool has_erased_data = false;
        bool need_parity_reencode = false;
    };

    struct M2Locator {
        const uint32_t* lam = nullptr;
        const uint32_t* lam_d_inv = nullptr;
        const uint8_t* is_erased = nullptr;
        bool coset_has_requested[4]{};
        bool coset_has_surviving[4]{};
        std::array<std::array<uint8_t, 128>, 4> inner_req{};
    };

    void prepare_m1_locator(const uint8_t* erased_mask, DecodeMode mode,
                            uint8_t* loc_ws, M1Locator& loc) const noexcept {
        uint8_t* ptr = loc_ws;
        uint16_t* lam_w = reinterpret_cast<uint16_t*>(ptr);
        ptr += align64_sz(static_cast<size_t>(n_par_orbits1) * sizeof(uint16_t));
        uint16_t* lam_d_inv_w = reinterpret_cast<uint16_t*>(ptr);
        ptr += align64_sz(static_cast<size_t>(n_par_orbits1) * sizeof(uint16_t));
        uint8_t* is_erased_w = ptr;
        ptr += align64_sz(static_cast<size_t>(n_par_orbits1));
        uint8_t* is_virt_w = ptr;
        ptr += align64_sz(static_cast<size_t>(n_par_orbits1));
        uint16_t* erased_y = reinterpret_cast<uint16_t*>(ptr);
        ptr += align64_sz(65536u * sizeof(uint16_t));
        uint32_t* fwht_sc = reinterpret_cast<uint32_t*>(ptr);
        ptr += align64_sz(65536u * sizeof(uint32_t));
        uint16_t* fwht_out = reinterpret_cast<uint16_t*>(ptr);

        loc.lam = lam_w;
        loc.lam_d_inv = lam_d_inv_w;
        loc.is_erased = is_erased_w;
        loc.is_virt = is_virt_w;

        std::memset(is_erased_w, 0, n_par_orbits1);
        loc.coset_erased_all.fill(0u);
        loc.coset_erased_data.fill(0u);
        loc.coset_surv_virt.fill(0u);
        loc.has_erased_data = false;
        loc.need_parity_reencode = false;

        for (uint32_t s = 0; s < N; ++s) {
            if (erased_mask[s] != 0u) {
                const uint32_t pos = code_slot_pos[s];
                is_erased_w[pos] = 1u;
                loc.coset_erased_all[pos >> 7] = 1u;
                if (s < K) {
                    loc.has_erased_data = true;
                    loc.coset_erased_data[pos >> 7] = 1u;
                } else if (mode == DecodeMode::RecoverAllErased) {
                    loc.need_parity_reencode = true;
                }
            }
        }
        if (profile == Regime2ARateProfile::LowRate) {
            for (uint32_t pos = blk_orbits1; pos < n_par_orbits1; ++pos) {
                if (pos_to_shard[pos] < 0) is_erased_w[pos] = 1u;
            }
        } else if (profile == Regime2ARateProfile::HighRate) {
            for (uint32_t pos = 0; pos < blk_orbits1; ++pos) {
                if (pos_to_shard[pos] < 0) is_erased_w[pos] = 1u;
            }
        } else {
            for (uint32_t pos = 0; pos < n_par_orbits1; ++pos) {
                if (pos_to_shard[pos] < 0) is_erased_w[pos] = 1u;
            }
        }

        std::memcpy(is_virt_w, is_erased_w, n_par_orbits1);
        const uint8_t* active = is_erased_w;
        if (profile == Regime2ARateProfile::HighRate) {
            uint32_t cnt = 0;
            for (uint32_t pos = 0; pos < n_par_orbits1; ++pos) cnt += is_virt_w[pos];
            for (uint32_t s = K; s < N && cnt < blk_orbits1; ++s) {
                if (!is_virt_w[code_slot_pos[s]]) { is_virt_w[code_slot_pos[s]] = 1u; ++cnt; }
            }
            for (uint32_t s = K; s > 0u && cnt < blk_orbits1; --s) {
                if (!is_virt_w[code_slot_pos[s - 1u]]) { is_virt_w[code_slot_pos[s - 1u]] = 1u; ++cnt; }
            }
            assert(cnt == blk_orbits1);
            active = is_virt_w;
            for (uint32_t m = 0u; m < blk_M1; ++m) {
                const uint32_t base = 128u * m;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    if (!is_virt_w[base + j]) { loc.coset_surv_virt[m] = 1u; break; }
                }
            }
        }

        size_t n_ey = 0;
        for (uint32_t pos = 0; pos < n_par_orbits1; ++pos) {
            if (active[pos]) {
                const uint16_t ys = y_star_16[pos];
                erased_y[n_ey++] = ys;
                erased_y[n_ey++] = tower_frobenius(ys);
            }
        }

        const FwhtGF16Table& tab = *fwht_tab;
        fwht_locator_all_values_gf16(tab, erased_y, n_ey, fwht_sc, fwht_out);
        for (uint32_t pos = 0; pos < n_par_orbits1; ++pos) {
            const uint16_t v = fwht_out[y_star_16[pos]];
            if (active[pos]) {
                lam_w[pos] = 0u;
                lam_d_inv_w[pos] = fast_tower_inv(tab, v);
            } else {
                lam_w[pos] = v;
                lam_d_inv_w[pos] = 0u;
            }
        }
    }

    void prepare_m2_locator(const uint8_t* erased_mask, DecodeMode mode,
                            uint8_t* loc_ws, M2Locator& loc,
                            bool* out_req_all = nullptr,
                            bool* out_req_data = nullptr,
                            std::array<std::array<uint8_t, 128>, 4>* out_inner_all = nullptr,
                            std::array<std::array<uint8_t, 128>, 4>* out_inner_data = nullptr) const noexcept {
        uint8_t* ptr = loc_ws;
        uint32_t* lam_w = reinterpret_cast<uint32_t*>(ptr);
        ptr += align64_sz(static_cast<size_t>(total_parent_orbits) * sizeof(uint32_t));
        uint32_t* lam_d_inv_w = reinterpret_cast<uint32_t*>(ptr);
        ptr += align64_sz(static_cast<size_t>(total_parent_orbits) * sizeof(uint32_t));
        uint8_t* is_erased_w = ptr;
        ptr += align64_sz(static_cast<size_t>(total_parent_orbits));
        uint16_t* erased_y = reinterpret_cast<uint16_t*>(ptr);
        ptr += align64_sz(32768u * sizeof(uint16_t));
        uint32_t* fwht_sc = reinterpret_cast<uint32_t*>(ptr);
        ptr += align64_sz(65536u * sizeof(uint32_t));
        uint16_t* fwht_out = reinterpret_cast<uint16_t*>(ptr);
        ptr += align64_sz(65536u * sizeof(uint16_t));
        uint16_t* vals16 = reinterpret_cast<uint16_t*>(ptr);
        ptr += align64_sz(16384u * sizeof(uint16_t));
        uint8_t* poly65536 = ptr;
        ptr += align64_sz(65536u);
        uint32_t* eval32_tmp = reinterpret_cast<uint32_t*>(ptr);
        ptr += align64_sz(16384u * sizeof(uint32_t));
        uint8_t* sc_131072 = ptr;

        loc.lam = lam_w;
        loc.lam_d_inv = lam_d_inv_w;
        loc.is_erased = is_erased_w;

        std::memset(is_erased_w, 0, total_parent_orbits);
        bool req_all[4] = {false, false, false, false};
        bool req_data[4] = {false, false, false, false};
        std::array<std::array<uint8_t, 128>, 4> in_all{};
        std::array<std::array<uint8_t, 128>, 4> in_data{};
        for (int c = 0; c < 4; ++c) {
            loc.coset_has_requested[c] = false;
            loc.coset_has_surviving[c] = false;
            loc.inner_req[static_cast<size_t>(c)].fill(0u);
        }

        for (uint32_t c = 0; c < M_par; ++c) {
            if (a2_vals[c] == 0u) continue;
            for (uint32_t j = 0; j < 16384u; ++j) {
                const uint32_t pos = (c << 14) | j;
                if (pos_to_shard[pos] >= 0) continue;
                bool is_punctured = true;
                if (m2_direct_low) is_punctured = (c >= blk_M2);
                else if (m2_direct_high) is_punctured = (c == 0u && j < 128u * blk0_inner_M1);
                if (is_punctured) is_erased_w[pos] = 1u;
            }
        }
        for (uint32_t s = 0; s < N; ++s) {
            if (erased_mask[s] != 0u) {
                const uint32_t pos = code_slot_pos[s];
                const uint32_t c = pos >> 14;
                const uint32_t m1 = (pos & 16383u) >> 7;
                is_erased_w[pos] = 1u;
                req_all[c] = true;
                in_all[c][m1] = 1u;
                if (s < K) {
                    req_data[c] = true;
                    in_data[c][m1] = 1u;
                }
            }
        }
        for (uint32_t c = 0; c < M_par; ++c) {
            if (a2_vals[c] == 0u) continue;
            for (uint32_t j = 0; j < 16384u; ++j) {
                const uint32_t pos = (c << 14) | j;
                if (!is_erased_w[pos] && pos_to_shard[pos] >= 0) {
                    loc.coset_has_surviving[c] = true;
                    break;
                }
            }
            loc.coset_has_requested[c] = (mode == DecodeMode::RecoverAllErased) ? req_all[c] : req_data[c];
            loc.inner_req[c] = (mode == DecodeMode::RecoverAllErased) ? in_all[c] : in_data[c];
        }
        if (out_req_all) { for (int c = 0; c < 4; ++c) out_req_all[c] = req_all[c]; }
        if (out_req_data) { for (int c = 0; c < 4; ++c) out_req_data[c] = req_data[c]; }
        if (out_inner_all) *out_inner_all = in_all;
        if (out_inner_data) *out_inner_data = in_data;

        const bool include_s16 = (zero_a2_coset >= 0);
        for (uint32_t c = 0; c < M_par; ++c) {
            const uint8_t a2 = a2_vals[c];
            const uint32_t init_v = (a2 == 0u) ? 0u : (include_s16 ? static_cast<uint32_t>(a2) : 1u);
            for (uint32_t j = 0; j < 16384u; ++j) {
                const uint32_t pos = (c << 14) | j;
                lam_w[pos] = init_v;
                lam_d_inv_w[pos] = init_v;
            }
        }

        const FwhtGF16Table& tab = *fwht_tab;
        for (uint32_t q = 0; q < M_par; ++q) {
            const uint8_t aq = a2_vals[q];
            if (aq == 0u) continue;
            size_t n_eq = 0;
            for (uint32_t j = 0; j < 16384u; ++j) {
                const uint32_t pos = (q << 14) | j;
                if (is_erased_w[pos]) {
                    const uint16_t ys = y_star_16[j];
                    erased_y[2u * n_eq] = ys;
                    erased_y[2u * n_eq + 1u] = tower_frobenius(ys);
                    ++n_eq;
                }
            }
            if (n_eq == 0u) continue;

            if (n_eq == 16384u) {
                for (uint32_t m = 0; m < M_par; ++m) {
                    if (m == q || a2_vals[m] == 0u) continue;
                    const uint8_t diff = static_cast<uint8_t>(a2_vals[m] ^ aq);
                    for (uint32_t j = 0; j < 16384u; ++j) {
                        const uint32_t pos = (m << 14) | j;
                        if (is_erased_w[pos]) lam_d_inv_w[pos] = gf32_mul(lam_d_inv_w[pos], diff, alpha, beta);
                        else lam_w[pos] = gf32_mul(lam_w[pos], diff, alpha, beta);
                    }
                }
                continue;
            }

            fwht_locator_all_values_gf16(tab, erased_y, 2u * n_eq, fwht_sc, fwht_out);
            const uint8_t scale_val = pow_tab[aq][(4u * n_eq) % 255u];
            const uint8_t scale_der = pow_tab[aq][(4u * n_eq - 1u) % 255u];
            for (uint32_t j = 0; j < 16384u; ++j) {
                const uint32_t pos = (q << 14) | j;
                const uint16_t fv = fwht_out[y_star_16[j]];
                if (is_erased_w[pos]) {
                    vals16[j] = 0u;
                    const uint16_t der_q = tower_mul(fv, scale_der, alpha);
                    lam_d_inv_w[pos] = gf32_mul(lam_d_inv_w[pos], der_q, alpha, beta);
                } else {
                    const uint16_t val_q = tower_mul(fv, scale_val, alpha);
                    vals16[j] = val_q;
                    lam_w[pos] = gf32_mul(lam_w[pos], val_q, alpha, beta);
                }
            }

            scalar_a2_inverse_from_gf16(vals16, aq, poly65536, sc_131072);
            for (uint32_t m = 0; m < M_par; ++m) {
                if (m == q || a2_vals[m] == 0u) continue;
                scalar_a2_forward_to_gf32(poly65536, a2_vals[m], eval32_tmp, sc_131072);
                for (uint32_t j = 0; j < 16384u; ++j) {
                    const uint32_t pos = (m << 14) | j;
                    if (is_erased_w[pos]) lam_d_inv_w[pos] = gf32_mul(lam_d_inv_w[pos], eval32_tmp[j], alpha, beta);
                    else lam_w[pos] = gf32_mul(lam_w[pos], eval32_tmp[j], alpha, beta);
                }
            }
        }

        for (uint32_t pos = 0; pos < total_parent_orbits; ++pos) {
            if (a2_vals[pos >> 14] == 0u) {
                lam_w[pos] = 0u;
                lam_d_inv_w[pos] = 0u;
            } else if (is_erased_w[pos]) {
                lam_w[pos] = 0u;
                lam_d_inv_w[pos] = fast_gf32_inv(tab, lam_d_inv_w[pos], alpha, beta);
            } else {
                lam_d_inv_w[pos] = 0u;
            }
        }
    }

    // ------------------------------------------------------------------------
    // M_2 == 1 (N <= 16,384) Per-Tile Encode & Decode
    // ------------------------------------------------------------------------
    // Unified Store-or-Verify Egress Helper (0 external R*v_tile buffer!)
    //   Supports 128B full packets + final 64B quarter-lane tail cleanly.
    // ------------------------------------------------------------------------
    inline void emit_shard_gf32(uint8_t* dst_or_rec,
                                const uint8_t* p0,
                                const uint8_t* p1,
                                const uint8_t* p2,
                                const uint8_t* p3,
                                size_t shard_slice_bytes,
                                const V4bVerifyCtx* vctx) const noexcept {
        if (!vctx) {
            store_shard_gf32_planar_avx2(dst_or_rec, p0, p1, p2, p3, shard_slice_bytes,
                                         wire_is_planar, use_nt_stores);
            return;
        }
        if (vctx->mismatch->load(std::memory_order_relaxed) != 0u) return;
        constexpr size_t kChunkWire = 4096u;
        alignas(64) uint8_t vbuf[kChunkWire];
        for (size_t off_w = 0u; off_w < shard_slice_bytes; off_w += kChunkWire) {
            const size_t cw = std::min(kChunkWire, shard_slice_bytes - off_w);
            const size_t off_p = off_w / 4u;
            store_shard_gf32_planar_avx2(vbuf, p0 + off_p, p1 + off_p, p2 + off_p, p3 + off_p,
                                         cw, wire_is_planar, false);
            if (vctx->sec->xor_cmp_or_reduce(vbuf, dst_or_rec + off_w, cw) != 0u) {
                vctx->mismatch->store(1u, std::memory_order_relaxed);
                return;
            }
        }
    }

    // ------------------------------------------------------------------------
    CHEETAH_NOINLINE void encode_m1_tile_coop(V4bPtrSlice data_shards,
                                               uint8_t* const* parity_shards,
                                               const void* const* verify_rec_shards,
                                               size_t byte_off,
                                               size_t shard_slice_bytes,
                                               size_t plane_bytes,
                                               uint8_t* slot_ws,
                                               uint32_t tid,
                                               uint32_t team_size,
                                               SpinBarrier* bar,
                                               const uint8_t* parity_write_mask = nullptr,
                                               const V4bVerifyCtx* vctx = nullptr) const noexcept {
        auto parity_ptr = [&](uint32_t p_idx) noexcept -> uint8_t* {
            return (vctx && verify_rec_shards)
                       ? const_cast<uint8_t*>(static_cast<const uint8_t*>(verify_rec_shards[p_idx]))
                       : parity_shards[p_idx];
        };
        const size_t row_stride = v4b_row_stride(blk_M1, plane_bytes);
        const size_t row_bytes = static_cast<size_t>(blk_M1) * plane_bytes;
        const size_t slab_sz = v4b_slab_bytes(blk_M1, plane_bytes);
        uint8_t* slab_A0 = slot_ws;
        uint8_t* slab_A1 = slab_A0 + slab_sz;
        uint8_t* slab_B0 = slab_A1 + slab_sz;
        uint8_t* slab_B1 = slab_B0 + slab_sz;
        uint8_t* io_buf = slab_B1 + slab_sz;
        uint8_t* team_scratch = io_buf + 2u * slab_sz;

        uint8_t* p_a0 = io_buf;
        uint8_t* p_a1 = p_a0 + static_cast<size_t>(blk_orbits1) * plane_bytes;
        uint8_t* p_b0 = p_a1 + static_cast<size_t>(blk_orbits1) * plane_bytes;
        uint8_t* p_b1 = p_b0 + static_cast<size_t>(blk_orbits1) * plane_bytes;

        auto should_write_parity = [&](uint32_t p_idx) noexcept -> bool {
            return (parity_write_mask == nullptr) || (parity_write_mask[p_idx] != 0u);
        };

        auto coset_has_target_parity = [&](uint32_t base_pos) noexcept -> bool {
            for (uint32_t j = 0u; j < 128u; ++j) {
                const int32_t s = pos_to_shard[base_pos + j];
                if (s >= static_cast<int32_t>(K) && should_write_parity(static_cast<uint32_t>(s) - K)) {
                    return true;
                }
            }
            return false;
        };

        auto load_blk_data = [&](uint32_t blk_base) {
            for (uint32_t lp = tid; lp < blk_orbits1; lp += team_size) {
                const uint32_t pos = blk_base + lp;
                const int32_t s = pos_to_shard[pos];
                const size_t o = static_cast<size_t>(lp) * plane_bytes;
                if (s >= 0 && static_cast<uint32_t>(s) < K) {
                    load_shard_gf32_planar_avx2(p_a0 + o, p_a1 + o, p_b0 + o, p_b1 + o,
                                                data_shards.get(static_cast<uint32_t>(s)) + byte_off,
                                                shard_slice_bytes, wire_is_planar);
                    if (point_evaluated) {
                        v4b_point_to_rem_avx2(p_a0 + o, p_a1 + o, p_b0 + o, p_b1 + o,
                                              plane_bytes, y0_star[pos], tw_a01[pos]);
                    }
                } else {
                    std::memset(p_a0 + o, 0, plane_bytes);
                    std::memset(p_a1 + o, 0, plane_bytes);
                    std::memset(p_b0 + o, 0, plane_bytes);
                    std::memset(p_b1 + o, 0, plane_bytes);
                }
            }
            team_sync(bar);
        };

        auto store_blk_parity = [&](uint32_t blk_base) {
            for (uint32_t lp = tid; lp < blk_orbits1; lp += team_size) {
                const uint32_t pos = blk_base + lp;
                const int32_t s = pos_to_shard[pos];
                if (s >= static_cast<int32_t>(K)) {
                    const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                    if (!should_write_parity(p_idx)) continue;
                    const size_t o = static_cast<size_t>(lp) * plane_bytes;
                    if (point_evaluated) {
                        v4b_rem_to_point_avx2(p_a0 + o, p_a1 + o, p_b0 + o, p_b1 + o,
                                              plane_bytes, y0_star[pos], tw_a01[pos]);
                    }
                    emit_shard_gf32(parity_ptr(p_idx) + byte_off,
                                    p_a0 + o, p_a1 + o, p_b0 + o, p_b1 + o,
                                    shard_slice_bytes, vctx);
                }
            }
            team_sync(bar);
        };

        if (profile == Regime2ARateProfile::LowRate) {
            load_blk_data(0u);
            inner_v3b_inverse_coop(
                slab_A0, 0u, blk_M1, plane_bytes, false, team_scratch, tid, team_size, bar,
                [&](uint32_t lp, uint8_t* lo, uint8_t* hi) {
                    const int32_t s = pos_to_shard[lp];
                    if (s < 0 || static_cast<uint32_t>(s) >= K) return false;
                    const size_t o = static_cast<size_t>(lp) * plane_bytes;
                    std::memcpy(lo, p_a0 + o, plane_bytes);
                    std::memcpy(hi, p_a1 + o, plane_bytes);
                    return true;
                });
            inner_v3b_inverse_coop(
                slab_B0, 0u, blk_M1, plane_bytes, false, team_scratch, tid, team_size, bar,
                [&](uint32_t lp, uint8_t* lo, uint8_t* hi) {
                    const int32_t s = pos_to_shard[lp];
                    if (s < 0 || static_cast<uint32_t>(s) >= K) return false;
                    const size_t o = static_cast<size_t>(lp) * plane_bytes;
                    std::memcpy(lo, p_b0 + o, plane_bytes);
                    std::memcpy(hi, p_b1 + o, plane_bytes);
                    return true;
                });

            for (uint32_t blk = 1u; blk < num_blocks1; ++blk) {
                const uint32_t blk_base = blk * blk_orbits1;
                bool blk_has_par = false;
                for (uint32_t m = 0u; m < blk_M1; ++m) {
                    if (coset_has_target_parity(blk_base + 128u * m)) { blk_has_par = true; break; }
                }
                if (!blk_has_par) continue;
                for (uint32_t k = tid; k < 256u; k += team_size) {
                    const size_t off = static_cast<size_t>(k) * row_stride;
                    std::memcpy(slab_A1 + off, slab_A0 + off, row_bytes);
                    std::memcpy(slab_B1 + off, slab_B0 + off, row_bytes);
                }
                team_sync(bar);
                inner_v3b_forward_coop(
                    slab_A1, blk * blk_M1, blk_M1, plane_bytes, false, team_scratch, tid, team_size, bar,
                    [&](uint32_t m) { return coset_has_target_parity(blk_base + 128u * m); },
                    [&](uint32_t lp, const uint8_t* lo, const uint8_t* hi) {
                        const size_t o = static_cast<size_t>(lp) * plane_bytes;
                        std::memcpy(p_a0 + o, lo, plane_bytes);
                        std::memcpy(p_a1 + o, hi, plane_bytes);
                    });
                inner_v3b_forward_coop(
                    slab_B1, blk * blk_M1, blk_M1, plane_bytes, false, team_scratch, tid, team_size, bar,
                    [&](uint32_t m) { return coset_has_target_parity(blk_base + 128u * m); },
                    [&](uint32_t lp, const uint8_t* lo, const uint8_t* hi) {
                        const size_t o = static_cast<size_t>(lp) * plane_bytes;
                        std::memcpy(p_b0 + o, lo, plane_bytes);
                        std::memcpy(p_b1 + o, hi, plane_bytes);
                    });
                store_blk_parity(blk_base);
            }
            return;
        }

        // HighRate Direct Encode (M_2 == 1)
        for (uint32_t k = tid; k < 256u; k += team_size) {
            const size_t off = static_cast<size_t>(k) * row_stride;
            std::memset(slab_A0 + off, 0, row_bytes);
            std::memset(slab_B0 + off, 0, row_bytes);
        }
        team_sync(bar);

        for (uint32_t blk = 1u; blk < num_blocks1; ++blk) {
            const uint32_t blk_base = blk * blk_orbits1;
            bool blk_has_data = false;
            for (uint32_t p = blk_base; p < blk_base + blk_orbits1; ++p) {
                const int32_t s = pos_to_shard[p];
                if (s >= 0 && static_cast<uint32_t>(s) < K) { blk_has_data = true; break; }
            }
            if (!blk_has_data) continue;
            load_blk_data(blk_base);
            inner_v3b_inverse_coop(
                slab_A1, blk * blk_M1, blk_M1, plane_bytes, false, team_scratch, tid, team_size, bar,
                [&](uint32_t lp, uint8_t* lo, uint8_t* hi) {
                    const int32_t s = pos_to_shard[blk_base + lp];
                    if (s < 0 || static_cast<uint32_t>(s) >= K) return false;
                    const size_t o = static_cast<size_t>(lp) * plane_bytes;
                    std::memcpy(lo, p_a0 + o, plane_bytes);
                    std::memcpy(hi, p_a1 + o, plane_bytes);
                    return true;
                });
            inner_v3b_inverse_coop(
                slab_B1, blk * blk_M1, blk_M1, plane_bytes, false, team_scratch, tid, team_size, bar,
                [&](uint32_t lp, uint8_t* lo, uint8_t* hi) {
                    const int32_t s = pos_to_shard[blk_base + lp];
                    if (s < 0 || static_cast<uint32_t>(s) >= K) return false;
                    const size_t o = static_cast<size_t>(lp) * plane_bytes;
                    std::memcpy(lo, p_b0 + o, plane_bytes);
                    std::memcpy(hi, p_b1 + o, plane_bytes);
                    return true;
                });
            for (uint32_t k = tid; k < 256u; k += team_size) {
                const size_t off = static_cast<size_t>(k) * row_stride;
                gf8_xor_avx2(slab_A0 + off, slab_A1 + off, row_bytes);
                gf8_xor_avx2(slab_B0 + off, slab_B1 + off, row_bytes);
            }
            team_sync(bar);
        }

        inner_v3b_forward_coop(
            slab_A0, 0u, blk_M1, plane_bytes, false, team_scratch, tid, team_size, bar,
            [&](uint32_t m) { return coset_has_target_parity(128u * m); },
            [&](uint32_t lp, const uint8_t* lo, const uint8_t* hi) {
                const size_t o = static_cast<size_t>(lp) * plane_bytes;
                std::memcpy(p_a0 + o, lo, plane_bytes);
                std::memcpy(p_a1 + o, hi, plane_bytes);
            });
        inner_v3b_forward_coop(
            slab_B0, 0u, blk_M1, plane_bytes, false, team_scratch, tid, team_size, bar,
            [&](uint32_t m) { return coset_has_target_parity(128u * m); },
            [&](uint32_t lp, const uint8_t* lo, const uint8_t* hi) {
                const size_t o = static_cast<size_t>(lp) * plane_bytes;
                std::memcpy(p_b0 + o, lo, plane_bytes);
                std::memcpy(p_b1 + o, hi, plane_bytes);
            });
        store_blk_parity(0u);
    }

    CHEETAH_NOINLINE void decode_m1_tile_coop(uint8_t* const* shards,
                                               const uint8_t* erased_mask,
                                               const M1Locator& loc,
                                               DecodeMode mode,
                                               size_t byte_off,
                                               size_t shard_slice_bytes,
                                               size_t plane_bytes,
                                               uint8_t* slot_ws,
                                               uint32_t tid,
                                               uint32_t team_size,
                                               SpinBarrier* bar,
                                               const V4bVerifyCtx* vctx = nullptr) const noexcept {
        const size_t row_stride = v4b_row_stride(blk_M1, plane_bytes);
        const size_t row_bytes = static_cast<size_t>(blk_M1) * plane_bytes;
        const size_t slab_sz = v4b_slab_bytes(blk_M1, plane_bytes);
        uint8_t* slab_A0 = slot_ws;
        uint8_t* slab_A1 = slab_A0 + slab_sz;
        uint8_t* slab_B0 = slab_A1 + slab_sz;
        uint8_t* slab_B1 = slab_B0 + slab_sz;
        uint8_t* io_buf = slab_B1 + slab_sz;
        uint8_t* team_scratch = io_buf + 2u * slab_sz;

        uint8_t* p_a0 = io_buf;
        uint8_t* p_a1 = p_a0 + static_cast<size_t>(blk_orbits1) * plane_bytes;
        uint8_t* p_b0 = p_a1 + static_cast<size_t>(blk_orbits1) * plane_bytes;
        uint8_t* p_b1 = p_b0 + static_cast<size_t>(blk_orbits1) * plane_bytes;

        uint8_t* my_buf = team_scratch + static_cast<size_t>(tid) * kV4BThreadScratchRows * plane_bytes;
        uint8_t* my_tmp = my_buf + 256u * plane_bytes;

        auto load_ab_pt = [&](uint32_t pos, uint8_t* a0, uint8_t* a1, uint8_t* b0, uint8_t* b1) -> bool {
            const int32_t s = pos_to_shard[pos];
            if (s < 0) return false;
            load_shard_gf32_planar_avx2(a0, a1, b0, b1, shards[s] + byte_off, shard_slice_bytes, wire_is_planar);
            if (point_evaluated) {
                const TowerTwiddle& tw = tw_a01[pos];
                tower_mul_planar_const_avx2(my_tmp, my_tmp + plane_bytes, b0, b1, plane_bytes, tw);
                gf8_xor_avx2(a0, my_tmp, plane_bytes);
                gf8_xor_avx2(a1, my_tmp + plane_bytes, plane_bytes);
            } else {
                v3b_rem_point_toggle_avx2(a0, a1, plane_bytes, y0_star[pos]);
                v3b_rem_point_toggle_avx2(b0, b1, plane_bytes, y0_star[pos]);
            }
            return true;
        };

        auto store_ab_pt = [&](uint32_t pos, uint32_t shard_s,
                               uint8_t* a0, uint8_t* a1, uint8_t* b0, uint8_t* b1) {
            if (point_evaluated) {
                const TowerTwiddle& tw = tw_a01[pos];
                tower_mul_planar_const_avx2(my_tmp, my_tmp + plane_bytes, b0, b1, plane_bytes, tw);
                gf8_xor_avx2(a0, my_tmp, plane_bytes);
                gf8_xor_avx2(a1, my_tmp + plane_bytes, plane_bytes);
            } else {
                v3b_rem_point_toggle_avx2(a0, a1, plane_bytes, y0_star[pos]);
                v3b_rem_point_toggle_avx2(b0, b1, plane_bytes, y0_star[pos]);
            }
            emit_shard_gf32(shards[shard_s] + byte_off, a0, a1, b0, b1,
                            shard_slice_bytes, vctx);
        };

        const auto& coset_need_out = (mode == DecodeMode::RecoverAllErased)
            ? loc.coset_erased_all : loc.coset_erased_data;

        if (profile == Regime2ARateProfile::MidRateFull) {
            for (uint32_t pos = tid; pos < n_par_orbits1; pos += team_size) {
                const size_t o = static_cast<size_t>(pos) * plane_bytes;
                if (!loc.is_erased[pos] && load_ab_pt(pos, p_a0 + o, p_a1 + o, p_b0 + o, p_b1 + o)) {
                    const TowerTwiddle tw = make_tower_twiddle(loc.lam[pos], alpha);
                    tower_mul_planar_const_avx2(p_a0 + o, p_a1 + o, p_a0 + o, p_a1 + o, plane_bytes, tw);
                    tower_mul_planar_const_avx2(p_b0 + o, p_b1 + o, p_b0 + o, p_b1 + o, plane_bytes, tw);
                } else {
                    std::memset(p_a0 + o, 0, plane_bytes); std::memset(p_a1 + o, 0, plane_bytes);
                    std::memset(p_b0 + o, 0, plane_bytes); std::memset(p_b1 + o, 0, plane_bytes);
                }
            }
            team_sync(bar);
            inner_v3b_inverse_coop(slab_A0, 0u, n_par_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                [&](uint32_t pos, uint8_t* lo, uint8_t* hi) {
                    if (loc.is_erased[pos] || pos_to_shard[pos] < 0) return false;
                    std::memcpy(lo, p_a0 + static_cast<size_t>(pos) * plane_bytes, plane_bytes);
                    std::memcpy(hi, p_a1 + static_cast<size_t>(pos) * plane_bytes, plane_bytes);
                    return true;
                });
            inner_v3b_inverse_coop(slab_B0, 0u, n_par_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                [&](uint32_t pos, uint8_t* lo, uint8_t* hi) {
                    if (loc.is_erased[pos] || pos_to_shard[pos] < 0) return false;
                    std::memcpy(lo, p_b0 + static_cast<size_t>(pos) * plane_bytes, plane_bytes);
                    std::memcpy(hi, p_b1 + static_cast<size_t>(pos) * plane_bytes, plane_bytes);
                    return true;
                });
            inner_v3b_formal_deriv_coop(slab_A1, slab_A0, n_par_M1, plane_bytes, tid, team_size, bar);
            inner_v3b_formal_deriv_coop(slab_B1, slab_B0, n_par_M1, plane_bytes, tid, team_size, bar);
            inner_v3b_forward_coop(slab_A1, 0u, n_par_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                [&](uint32_t m) { return coset_need_out[m] != 0u; },
                [&](uint32_t pos, const uint8_t* lo, const uint8_t* hi) {
                    const size_t o = static_cast<size_t>(pos) * plane_bytes;
                    std::memcpy(p_a0 + o, lo, plane_bytes);
                    std::memcpy(p_a1 + o, hi, plane_bytes);
                });
            inner_v3b_forward_coop(slab_B1, 0u, n_par_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                [&](uint32_t m) { return coset_need_out[m] != 0u; },
                [&](uint32_t pos, const uint8_t* lo, const uint8_t* hi) {
                    const size_t o = static_cast<size_t>(pos) * plane_bytes;
                    std::memcpy(p_b0 + o, lo, plane_bytes);
                    std::memcpy(p_b1 + o, hi, plane_bytes);
                });
            for (uint32_t pos = tid; pos < n_par_orbits1; pos += team_size) {
                if (!loc.is_erased[pos]) continue;
                const int32_t s = pos_to_shard[pos];
                if (s < 0) continue;
                if (mode == DecodeMode::RecoverDataOnly && static_cast<uint32_t>(s) >= K) continue;
                const size_t o = static_cast<size_t>(pos) * plane_bytes;
                const TowerTwiddle tw = make_tower_twiddle(loc.lam_d_inv[pos], alpha);
                tower_mul_planar_const_avx2(p_a0 + o, p_a1 + o, p_a0 + o, p_a1 + o, plane_bytes, tw);
                tower_mul_planar_const_avx2(p_b0 + o, p_b1 + o, p_b0 + o, p_b1 + o, plane_bytes, tw);
                store_ab_pt(pos, static_cast<uint32_t>(s), p_a0 + o, p_a1 + o, p_b0 + o, p_b1 + o);
            }
            team_sync(bar);
            return;
        }

        if (profile == Regime2ARateProfile::LowRate) {
            if (loc.has_erased_data) {
                auto load_weighted_blk = [&](uint32_t blk_base) {
                    for (uint32_t lp = tid; lp < blk_orbits1; lp += team_size) {
                        const uint32_t pos = blk_base + lp;
                        const size_t o = static_cast<size_t>(lp) * plane_bytes;
                        if (!loc.is_erased[pos] && load_ab_pt(pos, p_a0 + o, p_a1 + o, p_b0 + o, p_b1 + o)) {
                            const TowerTwiddle tw = make_tower_twiddle(loc.lam[pos], alpha);
                            tower_mul_planar_const_avx2(p_a0 + o, p_a1 + o, p_a0 + o, p_a1 + o, plane_bytes, tw);
                            tower_mul_planar_const_avx2(p_b0 + o, p_b1 + o, p_b0 + o, p_b1 + o, plane_bytes, tw);
                        } else {
                            std::memset(p_a0 + o, 0, plane_bytes); std::memset(p_a1 + o, 0, plane_bytes);
                            std::memset(p_b0 + o, 0, plane_bytes); std::memset(p_b1 + o, 0, plane_bytes);
                        }
                    }
                    team_sync(bar);
                };

                load_weighted_blk(0u);
                inner_v3b_inverse_coop(slab_A1, 0u, blk_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                    [&](uint32_t lp, uint8_t* lo, uint8_t* hi) {
                        if (loc.is_erased[lp] || pos_to_shard[lp] < 0) return false;
                        std::memcpy(lo, p_a0 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                        std::memcpy(hi, p_a1 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                        return true;
                    });
                inner_v3b_inverse_coop(slab_B1, 0u, blk_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                    [&](uint32_t lp, uint8_t* lo, uint8_t* hi) {
                        if (loc.is_erased[lp] || pos_to_shard[lp] < 0) return false;
                        std::memcpy(lo, p_b0 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                        std::memcpy(hi, p_b1 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                        return true;
                    });
                inner_v3b_formal_deriv_coop(slab_A0, slab_A1, blk_M1, plane_bytes, tid, team_size, bar);
                inner_v3b_formal_deriv_coop(slab_B0, slab_B1, blk_M1, plane_bytes, tid, team_size, bar);

                const uint8_t c_blk = ctx_t1.c[static_cast<size_t>(blk_dim_M1)];
                for (uint32_t blk = 1u; blk < num_blocks1; ++blk) {
                    const uint32_t blk_base = blk * blk_orbits1;
                    load_weighted_blk(blk_base);
                    inner_v3b_inverse_coop(slab_A1, blk * blk_M1, blk_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                        [&](uint32_t lp, uint8_t* lo, uint8_t* hi) {
                            const uint32_t pos = blk_base + lp;
                            if (loc.is_erased[pos] || pos_to_shard[pos] < 0) return false;
                            std::memcpy(lo, p_a0 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                            std::memcpy(hi, p_a1 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                            return true;
                        });
                    inner_v3b_inverse_coop(slab_B1, blk * blk_M1, blk_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                        [&](uint32_t lp, uint8_t* lo, uint8_t* hi) {
                            const uint32_t pos = blk_base + lp;
                            if (loc.is_erased[pos] || pos_to_shard[pos] < 0) return false;
                            std::memcpy(lo, p_b0 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                            std::memcpy(hi, p_b1 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                            return true;
                        });
                    const uint8_t s_shift = ctx_t1.eval_s(blk_dim_M1, ctx_t1.subsp_pts[blk * blk_M1]);
                    const uint8_t factor = gf256_div(c_blk, s_shift);
                    for (uint32_t k = tid; k < 256u; k += team_size) {
                        const size_t off = static_cast<size_t>(k) * row_stride;
                        gf8_xor_scale_acc_avx2(slab_A0 + off, slab_A1 + off, row_bytes, factor);
                        gf8_xor_scale_acc_avx2(slab_B0 + off, slab_B1 + off, row_bytes, factor);
                    }
                    team_sync(bar);
                }

                inner_v3b_forward_coop(slab_A0, 0u, blk_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                    [&](uint32_t m) { return loc.coset_erased_data[m] != 0u; },
                    [&](uint32_t lp, const uint8_t* lo, const uint8_t* hi) {
                        std::memcpy(p_a0 + static_cast<size_t>(lp) * plane_bytes, lo, plane_bytes);
                        std::memcpy(p_a1 + static_cast<size_t>(lp) * plane_bytes, hi, plane_bytes);
                    });
                inner_v3b_forward_coop(slab_B0, 0u, blk_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                    [&](uint32_t m) { return loc.coset_erased_data[m] != 0u; },
                    [&](uint32_t lp, const uint8_t* lo, const uint8_t* hi) {
                        std::memcpy(p_b0 + static_cast<size_t>(lp) * plane_bytes, lo, plane_bytes);
                        std::memcpy(p_b1 + static_cast<size_t>(lp) * plane_bytes, hi, plane_bytes);
                    });
                for (uint32_t pos = tid; pos < blk_orbits1; pos += team_size) {
                    if (!loc.is_erased[pos]) continue;
                    const int32_t s = pos_to_shard[pos];
                    if (s < 0 || static_cast<uint32_t>(s) >= K) continue;
                    const size_t o = static_cast<size_t>(pos) * plane_bytes;
                    const TowerTwiddle tw = make_tower_twiddle(loc.lam_d_inv[pos], alpha);
                    tower_mul_planar_const_avx2(p_a0 + o, p_a1 + o, p_a0 + o, p_a1 + o, plane_bytes, tw);
                    tower_mul_planar_const_avx2(p_b0 + o, p_b1 + o, p_b0 + o, p_b1 + o, plane_bytes, tw);
                    store_ab_pt(pos, static_cast<uint32_t>(s), p_a0 + o, p_a1 + o, p_b0 + o, p_b1 + o);
                }
                team_sync(bar);
            }
            if (loc.need_parity_reencode) {
                encode_m1_tile_coop(V4bPtrSlice{const_cast<const uint8_t* const*>(shards), nullptr},
                                    shards + K, nullptr, byte_off, shard_slice_bytes, plane_bytes,
                                    slot_ws, tid, team_size, bar, erased_mask + K, vctx);
            }
            return;
        }

        // HighRate Alg-5 Decoder (M_2 == 1)
        if (loc.has_erased_data) {
            for (uint32_t k = tid; k < 256u; k += team_size) {
                const size_t off = static_cast<size_t>(k) * row_stride;
                std::memset(slab_A0 + off, 0, row_bytes);
                std::memset(slab_B0 + off, 0, row_bytes);
            }
            team_sync(bar);

            for (uint32_t blk = 1u; blk < num_blocks1; ++blk) {
                const uint32_t blk_base = blk * blk_orbits1;
                for (uint32_t lp = tid; lp < blk_orbits1; lp += team_size) {
                    const uint32_t pos = blk_base + lp;
                    const size_t o = static_cast<size_t>(lp) * plane_bytes;
                    if (loc.is_virt[pos] || !load_ab_pt(pos, p_a0 + o, p_a1 + o, p_b0 + o, p_b1 + o)) {
                        std::memset(p_a0 + o, 0, plane_bytes); std::memset(p_a1 + o, 0, plane_bytes);
                        std::memset(p_b0 + o, 0, plane_bytes); std::memset(p_b1 + o, 0, plane_bytes);
                    }
                }
                team_sync(bar);
                inner_v3b_inverse_coop(slab_A1, blk * blk_M1, blk_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                    [&](uint32_t lp, uint8_t* lo, uint8_t* hi) {
                        const uint32_t pos = blk_base + lp;
                        if (loc.is_virt[pos] || pos_to_shard[pos] < 0) return false;
                        std::memcpy(lo, p_a0 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                        std::memcpy(hi, p_a1 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                        return true;
                    });
                inner_v3b_inverse_coop(slab_B1, blk * blk_M1, blk_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                    [&](uint32_t lp, uint8_t* lo, uint8_t* hi) {
                        const uint32_t pos = blk_base + lp;
                        if (loc.is_virt[pos] || pos_to_shard[pos] < 0) return false;
                        std::memcpy(lo, p_b0 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                        std::memcpy(hi, p_b1 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                        return true;
                    });
                for (uint32_t k = tid; k < 256u; k += team_size) {
                    const size_t off = static_cast<size_t>(k) * row_stride;
                    gf8_xor_avx2(slab_A0 + off, slab_A1 + off, row_bytes);
                    gf8_xor_avx2(slab_B0 + off, slab_B1 + off, row_bytes);
                }
                team_sync(bar);
            }

            inner_v3b_forward_coop(slab_A0, 0u, blk_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                [&](uint32_t m) { return loc.coset_surv_virt[m] != 0u; },
                [&](uint32_t lp, const uint8_t* lo, const uint8_t* hi) {
                    std::memcpy(p_a0 + static_cast<size_t>(lp) * plane_bytes, lo, plane_bytes);
                    std::memcpy(p_a1 + static_cast<size_t>(lp) * plane_bytes, hi, plane_bytes);
                });
            inner_v3b_forward_coop(slab_B0, 0u, blk_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                [&](uint32_t m) { return loc.coset_surv_virt[m] != 0u; },
                [&](uint32_t lp, const uint8_t* lo, const uint8_t* hi) {
                    std::memcpy(p_b0 + static_cast<size_t>(lp) * plane_bytes, lo, plane_bytes);
                    std::memcpy(p_b1 + static_cast<size_t>(lp) * plane_bytes, hi, plane_bytes);
                });

            // Note: my_buf[0..3] is disjoint from my_tmp (= my_buf + 256*p) used inside load_ab_pt!
            for (uint32_t pos = tid; pos < blk_orbits1; pos += team_size) {
                const size_t o = static_cast<size_t>(pos) * plane_bytes;
                if (loc.is_virt[pos]) {
                    std::memset(p_a0 + o, 0, plane_bytes); std::memset(p_a1 + o, 0, plane_bytes);
                    std::memset(p_b0 + o, 0, plane_bytes); std::memset(p_b1 + o, 0, plane_bytes);
                    continue;
                }
                if (load_ab_pt(pos, my_buf, my_buf + plane_bytes, my_buf + 2u * plane_bytes, my_buf + 3u * plane_bytes)) {
                    gf8_xor_avx2(p_a0 + o, my_buf, plane_bytes);
                    gf8_xor_avx2(p_a1 + o, my_buf + plane_bytes, plane_bytes);
                    gf8_xor_avx2(p_b0 + o, my_buf + 2u * plane_bytes, plane_bytes);
                    gf8_xor_avx2(p_b1 + o, my_buf + 3u * plane_bytes, plane_bytes);
                }
                const TowerTwiddle tw = make_tower_twiddle(loc.lam[pos], alpha);
                tower_mul_planar_const_avx2(p_a0 + o, p_a1 + o, p_a0 + o, p_a1 + o, plane_bytes, tw);
                tower_mul_planar_const_avx2(p_b0 + o, p_b1 + o, p_b0 + o, p_b1 + o, plane_bytes, tw);
            }
            team_sync(bar);

            inner_v3b_inverse_coop(slab_A0, 0u, blk_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                [&](uint32_t lp, uint8_t* lo, uint8_t* hi) {
                    if (loc.is_virt[lp]) return false;
                    std::memcpy(lo, p_a0 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                    std::memcpy(hi, p_a1 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                    return true;
                });
            inner_v3b_inverse_coop(slab_B0, 0u, blk_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                [&](uint32_t lp, uint8_t* lo, uint8_t* hi) {
                    if (loc.is_virt[lp]) return false;
                    std::memcpy(lo, p_b0 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                    std::memcpy(hi, p_b1 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                    return true;
                });

            const uint8_t c_n = ctx_t1.c[static_cast<size_t>(n_dim_M1)];
            const uint8_t p_nt = ctx_t1.normalizer_p(n_par_M1 - blk_M1);
            for (uint32_t blk = 1u; blk < num_blocks1; ++blk) {
                const uint32_t blk_coset = blk * blk_M1;
                bool has_missing = false;
                for (uint32_t m = 0u; m < blk_M1; ++m) {
                    if (loc.coset_erased_data[blk_coset + m]) { has_missing = true; break; }
                }
                if (!has_missing) continue;
                for (uint32_t k = tid; k < 256u; k += team_size) {
                    const size_t off = static_cast<size_t>(k) * row_stride;
                    std::memcpy(slab_A1 + off, slab_A0 + off, row_bytes);
                    std::memcpy(slab_B1 + off, slab_B0 + off, row_bytes);
                }
                team_sync(bar);
                const uint32_t blk_base = blk * blk_orbits1;
                inner_v3b_forward_coop(slab_A1, blk_coset, blk_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                    [&](uint32_t m) { return loc.coset_erased_data[blk_coset + m] != 0u; },
                    [&](uint32_t lp, const uint8_t* lo, const uint8_t* hi) {
                        std::memcpy(p_a0 + static_cast<size_t>(lp) * plane_bytes, lo, plane_bytes);
                        std::memcpy(p_a1 + static_cast<size_t>(lp) * plane_bytes, hi, plane_bytes);
                    });
                inner_v3b_forward_coop(slab_B1, blk_coset, blk_M1, plane_bytes, true, team_scratch, tid, team_size, bar,
                    [&](uint32_t m) { return loc.coset_erased_data[blk_coset + m] != 0u; },
                    [&](uint32_t lp, const uint8_t* lo, const uint8_t* hi) {
                        std::memcpy(p_b0 + static_cast<size_t>(lp) * plane_bytes, lo, plane_bytes);
                        std::memcpy(p_b1 + static_cast<size_t>(lp) * plane_bytes, hi, plane_bytes);
                    });
                const uint8_t s_blk = ctx_t1.eval_s(blk_dim_M1, ctx_t1.subsp_pts[blk_coset]);
                const uint8_t blk_factor = gf256_div(c_n, gf256_mul(p_nt, s_blk));
                for (uint32_t lp = tid; lp < blk_orbits1; lp += team_size) {
                    const uint32_t pos = blk_base + lp;
                    if (!loc.is_erased[pos]) continue;
                    const int32_t s = pos_to_shard[pos];
                    if (s < 0 || static_cast<uint32_t>(s) >= K) continue;
                    const size_t o = static_cast<size_t>(lp) * plane_bytes;
                    const uint16_t reveal = tower_mul(blk_factor, loc.lam_d_inv[pos], alpha);
                    const TowerTwiddle tw = make_tower_twiddle(reveal, alpha);
                    tower_mul_planar_const_avx2(p_a0 + o, p_a1 + o, p_a0 + o, p_a1 + o, plane_bytes, tw);
                    tower_mul_planar_const_avx2(p_b0 + o, p_b1 + o, p_b0 + o, p_b1 + o, plane_bytes, tw);
                    store_ab_pt(pos, static_cast<uint32_t>(s), p_a0 + o, p_a1 + o, p_b0 + o, p_b1 + o);
                }
                team_sync(bar);
            }
        }
        if (loc.need_parity_reencode) {
            encode_m1_tile_coop(V4bPtrSlice{const_cast<const uint8_t* const*>(shards), nullptr},
                                shards + K, nullptr, byte_off, shard_slice_bytes, plane_bytes,
                                slot_ws, tid, team_size, bar, erased_mask + K, vctx);
        }
    }

    // ------------------------------------------------------------------------
    // M_2 in {2, 3, 4} (N in (16384, 65536]) Per-Tile Encode & Decode!
    // ------------------------------------------------------------------------
    CHEETAH_NOINLINE void encode_m2_tile_coop(V4bPtrSlice data_shards,
                                               uint8_t* const* parity_shards,
                                               const void* const* verify_rec_shards,
                                               size_t byte_off,
                                               size_t shard_slice_bytes,
                                               size_t plane_bytes,
                                               uint8_t* slot_ws,
                                               uint32_t tid,
                                               uint32_t team_size,
                                               SpinBarrier* bar,
                                               const uint8_t* parity_write_mask = nullptr,
                                               const V4bVerifyCtx* vctx = nullptr) const noexcept {
        auto parity_ptr = [&](uint32_t p_idx) noexcept -> uint8_t* {
            return (vctx && verify_rec_shards)
                       ? const_cast<uint8_t*>(static_cast<const uint8_t*>(verify_rec_shards[p_idx]))
                       : parity_shards[p_idx];
        };
        const size_t coset_sz = v4b_coset_bytes(plane_bytes);
        uint8_t* poly_slabs = slot_ws;
        uint8_t* ab_slab = poly_slabs + static_cast<size_t>(M_par) * coset_sz;
        uint8_t* aux_slab = ab_slab + coset_sz;
        uint8_t* team_scratch = aux_slab + coset_sz;

        auto should_write_parity = [&](uint32_t p_idx) noexcept -> bool {
            return (parity_write_mask == nullptr) || (parity_write_mask[p_idx] != 0u);
        };

        auto inner_coset_has_target_parity = [&](uint32_t c, uint32_t m1) noexcept -> bool {
            const uint32_t base = (c << 14) | (m1 << 7);
            for (uint32_t j = 0u; j < 128u; ++j) {
                const int32_t s = pos_to_shard[base + j];
                if (s >= static_cast<int32_t>(K) && should_write_parity(static_cast<uint32_t>(s) - K)) {
                    return true;
                }
            }
            return false;
        };

        if (m2_direct_low) {
            for (uint32_t c = 0; c < blk_M2; ++c) {
                uint8_t* q_dst = poly_slabs + static_cast<size_t>(c) * coset_sz;
                single_a2_inverse_coop(
                    q_dst, ab_slab, a2_vals[c], plane_bytes, point_evaluated,
                    team_scratch, tid, team_size, bar,
                    [&](uint32_t j, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                        const int32_t s = pos_to_shard[(c << 14) | j];
                        if (s < 0 || static_cast<uint32_t>(s) >= K) return false;
                        load_shard_gf32_planar_avx2(p0, p1, p2, p3,
                                                    data_shards.get(static_cast<uint32_t>(s)) + byte_off,
                                                    shard_slice_bytes, wire_is_planar);
                        return true;
                    });
            }
            if (blk_M2 == 2u) {
                const uint8_t tw0 = ctx_a2.tw[0][0];
                for (uint32_t k = tid; k < 65536u; k += team_size) {
                    gf8_r2_inv_loop(poly_slabs + static_cast<size_t>(k) * plane_bytes,
                                    poly_slabs + coset_sz + static_cast<size_t>(k) * plane_bytes,
                                    plane_bytes, tw0, kopts.unroll_factor, 0u, false);
                }
                team_sync(bar);
            }
            const uint32_t n_outer_blks = M_par / blk_M2;
            for (uint32_t oblk = 1u; oblk < n_outer_blks; ++oblk) {
                const uint32_t c_base = oblk * blk_M2;
                if (blk_M2 == 1u) {
                    const uint32_t c = c_base;
                    if (a2_vals[c] == 0u) continue;
                    bool coset_need = false;
                    for (uint32_t m1 = 0u; m1 < 128u; ++m1) {
                        if (inner_coset_has_target_parity(c, m1)) { coset_need = true; break; }
                    }
                    if (!coset_need) continue;
                    for (uint32_t k = tid; k < 65536u; k += team_size) {
                        std::memcpy(aux_slab + static_cast<size_t>(k) * plane_bytes,
                                    poly_slabs + static_cast<size_t>(k) * plane_bytes, plane_bytes);
                    }
                    team_sync(bar);
                    single_a2_forward_coop(
                        aux_slab, ab_slab, a2_vals[c], plane_bytes,
                        team_scratch, tid, team_size, bar,
                        [&](uint32_t m1) { return inner_coset_has_target_parity(c, m1); },
                        [&](uint32_t j, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                            const int32_t s = pos_to_shard[(c << 14) | j];
                            if (s >= static_cast<int32_t>(K)) {
                                const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                                if (!should_write_parity(p_idx)) return;
                                if (point_evaluated) {
                                    v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[j], tw_a01[j]);
                                }
                                emit_shard_gf32(parity_ptr(p_idx) + byte_off, p0, p1, p2, p3,
                                                shard_slice_bytes, vctx);
                            }
                        });
                } else {
                    const uint8_t tw1 = ctx_a2.tw[0][1];
                    for (uint32_t k = tid; k < 65536u; k += team_size) {
                        const size_t ko = static_cast<size_t>(k) * plane_bytes;
                        uint8_t* d0 = poly_slabs + 2u * coset_sz + ko;
                        uint8_t* d1 = poly_slabs + 3u * coset_sz + ko;
                        std::memcpy(d0, poly_slabs + ko, plane_bytes);
                        std::memcpy(d1, poly_slabs + coset_sz + ko, plane_bytes);
                        gf8_r2_fwd_loop(d0, d1, plane_bytes, tw1, kopts.unroll_factor, 0u, false);
                    }
                    team_sync(bar);
                    for (uint32_t sub = 0; sub < 2u; ++sub) {
                        const uint32_t c = c_base + sub;
                        if (a2_vals[c] == 0u) continue;
                        bool coset_need = false;
                        for (uint32_t m1 = 0u; m1 < 128u; ++m1) {
                            if (inner_coset_has_target_parity(c, m1)) { coset_need = true; break; }
                        }
                        if (!coset_need) continue;
                        single_a2_forward_coop(
                            poly_slabs + static_cast<size_t>(c) * coset_sz, ab_slab, a2_vals[c],
                            plane_bytes, team_scratch, tid, team_size, bar,
                            [&](uint32_t m1) { return inner_coset_has_target_parity(c, m1); },
                            [&](uint32_t j, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                                const int32_t s = pos_to_shard[(c << 14) | j];
                                if (s >= static_cast<int32_t>(K)) {
                                    const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                                    if (!should_write_parity(p_idx)) return;
                                    if (point_evaluated) {
                                        v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[j], tw_a01[j]);
                                    }
                                    emit_shard_gf32(parity_ptr(p_idx) + byte_off, p0, p1, p2, p3,
                                                    shard_slice_bytes, vctx);
                                }
                            });
                    }
                }
            }
            return;
        }

        // High-Rate Direct Encode for M_2 in {2, 3, 4} (M <= 16,384, ALL parity in Block 0!)
        for (uint32_t c = 1u; c < M2; ++c) {
            single_a2_inverse_coop(
                aux_slab, ab_slab, a2_vals[c], plane_bytes, point_evaluated,
                team_scratch, tid, team_size, bar,
                [&](uint32_t j, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                    const int32_t s = pos_to_shard[(c << 14) | j];
                    if (s < 0 || static_cast<uint32_t>(s) >= K) return false;
                    load_shard_gf32_planar_avx2(p0, p1, p2, p3,
                                                data_shards.get(static_cast<uint32_t>(s)) + byte_off,
                                                shard_slice_bytes, wire_is_planar);
                    return true;
                });
            const uint8_t lam = lagrange_rel[c];
            if (c == 1u) {
                for (uint32_t k = tid; k < 65536u; k += team_size) {
                    const size_t ko = static_cast<size_t>(k) * plane_bytes;
                    if (lam == 1u) std::memcpy(poly_slabs + ko, aux_slab + ko, plane_bytes);
                    else gf8_scale_avx2(poly_slabs + ko, aux_slab + ko, plane_bytes, lam);
                }
            } else {
                for (uint32_t k = tid; k < 65536u; k += team_size) {
                    const size_t ko = static_cast<size_t>(k) * plane_bytes;
                    if (lam == 1u) gf8_xor_avx2(poly_slabs + ko, aux_slab + ko, plane_bytes);
                    else gf8_xor_scale_acc_avx2(poly_slabs + ko, aux_slab + ko, plane_bytes, lam);
                }
            }
            team_sync(bar);
        }

        // Evaluate H(x) on Block 0 in Remainder space into H_blk0 (= poly_slabs[1])
        uint8_t* H_a0 = poly_slabs + coset_sz;
        uint8_t* H_a1 = H_a0 + static_cast<size_t>(16384u) * plane_bytes;
        uint8_t* H_b0 = H_a1 + static_cast<size_t>(16384u) * plane_bytes;
        uint8_t* H_b1 = H_b0 + static_cast<size_t>(16384u) * plane_bytes;
        single_a2_forward_coop(
            poly_slabs, ab_slab, a2_vals[0], plane_bytes,
            team_scratch, tid, team_size, bar,
            [&](uint32_t m1) { return (blk0_K > 0u) ? true : inner_coset_has_target_parity(0u, m1); },
            [&](uint32_t j, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                const size_t o = static_cast<size_t>(j) * plane_bytes;
                std::memcpy(H_a0 + o, p0, plane_bytes);
                std::memcpy(H_a1 + o, p1, plane_bytes);
                std::memcpy(H_b0 + o, p2, plane_bytes);
                std::memcpy(H_b1 + o, p3, plane_bytes);
            });

        if (blk0_K == 0u) {
            for (uint32_t j = tid; j < 16384u; j += team_size) {
                const int32_t s = pos_to_shard[j];
                if (s >= static_cast<int32_t>(K)) {
                    const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                    if (!should_write_parity(p_idx)) continue;
                    const size_t o = static_cast<size_t>(j) * plane_bytes;
                    if (point_evaluated) {
                        v4b_rem_to_point_avx2(H_a0 + o, H_a1 + o, H_b0 + o, H_b1 + o,
                                              plane_bytes, y0_star[j], tw_a01[j]);
                    }
                    emit_shard_gf32(parity_ptr(p_idx) + byte_off,
                                    H_a0 + o, H_a1 + o, H_b0 + o, H_b1 + o,
                                    shard_slice_bytes, vctx);
                }
            }
            team_sync(bar);
            return;
        }

        // blk0_K > 0: inner High-Rate block encode on diff = data_blk0 ^ H_blk0!
        const uint32_t bm1 = blk0_inner_M1;
        const uint32_t bo1 = 128u * bm1;
        const uint32_t nb1 = 128u / bm1;
        const size_t bm1_row_stride = v4b_row_stride(bm1, plane_bytes);
        const size_t bm1_row_bytes = static_cast<size_t>(bm1) * plane_bytes;
        const size_t bm1_slab_sz = v4b_slab_bytes(bm1, plane_bytes);
        uint8_t* accA = poly_slabs;
        uint8_t* accB = accA + bm1_slab_sz;
        uint8_t* tmpA = aux_slab;
        uint8_t* tmpB = tmpA + bm1_slab_sz;

        for (uint32_t k = tid; k < 256u; k += team_size) {
            const size_t off = static_cast<size_t>(k) * bm1_row_stride;
            std::memset(accA + off, 0, bm1_row_bytes);
            std::memset(accB + off, 0, bm1_row_bytes);
        }
        team_sync(bar);

        uint8_t* d_a0 = ab_slab;
        uint8_t* d_a1 = d_a0 + static_cast<size_t>(bo1) * plane_bytes;
        uint8_t* d_b0 = d_a1 + static_cast<size_t>(bo1) * plane_bytes;
        uint8_t* d_b1 = d_b0 + static_cast<size_t>(bo1) * plane_bytes;

        for (uint32_t b = 1u; b < nb1; ++b) {
            const uint32_t b_base = b * bo1;
            for (uint32_t lp = tid; lp < bo1; lp += team_size) {
                const uint32_t j = b_base + lp;
                const size_t lo = static_cast<size_t>(lp) * plane_bytes;
                const size_t go = static_cast<size_t>(j) * plane_bytes;
                const int32_t s = pos_to_shard[j];
                if (s >= 0 && static_cast<uint32_t>(s) < K) {
                    load_shard_gf32_planar_avx2(d_a0 + lo, d_a1 + lo, d_b0 + lo, d_b1 + lo,
                                                data_shards.get(static_cast<uint32_t>(s)) + byte_off,
                                                shard_slice_bytes, wire_is_planar);
                    if (point_evaluated) {
                        v4b_point_to_rem_avx2(d_a0 + lo, d_a1 + lo, d_b0 + lo, d_b1 + lo,
                                              plane_bytes, y0_star[j], tw_a01[j]);
                    }
                    gf8_xor_avx2(d_a0 + lo, H_a0 + go, plane_bytes);
                    gf8_xor_avx2(d_a1 + lo, H_a1 + go, plane_bytes);
                    gf8_xor_avx2(d_b0 + lo, H_b0 + go, plane_bytes);
                    gf8_xor_avx2(d_b1 + lo, H_b1 + go, plane_bytes);
                } else {
                    std::memset(d_a0 + lo, 0, plane_bytes); std::memset(d_a1 + lo, 0, plane_bytes);
                    std::memset(d_b0 + lo, 0, plane_bytes); std::memset(d_b1 + lo, 0, plane_bytes);
                }
            }
            team_sync(bar);
            inner_v3b_inverse_coop(tmpA, b * bm1, bm1, plane_bytes, false, team_scratch, tid, team_size, bar,
                [&](uint32_t lp, uint8_t* lo, uint8_t* hi) {
                    const int32_t s = pos_to_shard[b_base + lp];
                    if (s < 0 || static_cast<uint32_t>(s) >= K) return false;
                    std::memcpy(lo, d_a0 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                    std::memcpy(hi, d_a1 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                    return true;
                });
            inner_v3b_inverse_coop(tmpB, b * bm1, bm1, plane_bytes, false, team_scratch, tid, team_size, bar,
                [&](uint32_t lp, uint8_t* lo, uint8_t* hi) {
                    const int32_t s = pos_to_shard[b_base + lp];
                    if (s < 0 || static_cast<uint32_t>(s) >= K) return false;
                    std::memcpy(lo, d_b0 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                    std::memcpy(hi, d_b1 + static_cast<size_t>(lp) * plane_bytes, plane_bytes);
                    return true;
                });
            for (uint32_t k = tid; k < 256u; k += team_size) {
                const size_t off = static_cast<size_t>(k) * bm1_row_stride;
                gf8_xor_avx2(accA + off, tmpA + off, bm1_row_bytes);
                gf8_xor_avx2(accB + off, tmpB + off, bm1_row_bytes);
            }
            team_sync(bar);
        }

        inner_v3b_forward_coop(accA, 0u, bm1, plane_bytes, false, team_scratch, tid, team_size, bar,
            [&](uint32_t m) { return inner_coset_has_target_parity(0u, m); },
            [&](uint32_t lp, const uint8_t* lo, const uint8_t* hi) {
                const size_t o = static_cast<size_t>(lp) * plane_bytes;
                gf8_xor_avx2(H_a0 + o, lo, plane_bytes);
                gf8_xor_avx2(H_a1 + o, hi, plane_bytes);
            });
        inner_v3b_forward_coop(accB, 0u, bm1, plane_bytes, false, team_scratch, tid, team_size, bar,
            [&](uint32_t m) { return inner_coset_has_target_parity(0u, m); },
            [&](uint32_t lp, const uint8_t* lo, const uint8_t* hi) {
                const size_t o = static_cast<size_t>(lp) * plane_bytes;
                gf8_xor_avx2(H_b0 + o, lo, plane_bytes);
                gf8_xor_avx2(H_b1 + o, hi, plane_bytes);
            });

        for (uint32_t j = tid; j < bo1; j += team_size) {
            const int32_t s = pos_to_shard[j];
            if (s >= static_cast<int32_t>(K)) {
                const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                if (!should_write_parity(p_idx)) continue;
                const size_t o = static_cast<size_t>(j) * plane_bytes;
                if (point_evaluated) {
                    v4b_rem_to_point_avx2(H_a0 + o, H_a1 + o, H_b0 + o, H_b1 + o,
                                          plane_bytes, y0_star[j], tw_a01[j]);
                }
                emit_shard_gf32(parity_ptr(p_idx) + byte_off,
                                H_a0 + o, H_a1 + o, H_b0 + o, H_b1 + o,
                                shard_slice_bytes, vctx);
            }
        }
        team_sync(bar);
    }

    // Detect single-block data-only erasure with zero punctured parity slots:
    //   - M2 == 1: HighRate && M == blk_orbits1 -> returns target_blk in [1 .. num_blocks1 - 1]
    //   - M2 > 1 : m2_direct_high && blk0_K == 0 && M == 16384 -> returns target_c in [1 .. M2 - 1]
    uint32_t detect_single_block_erasure(const uint8_t* erased_mask,
                                         uint32_t erased_cnt,
                                         uint32_t erased_data_cnt) const noexcept {
        if (erased_data_cnt == 0u || erased_cnt != erased_data_cnt) return 0u;
        if (M2 == 1u) {
            if (profile != Regime2ARateProfile::HighRate || M != blk_orbits1) return 0u;
            uint32_t target_blk = 0u;
            for (uint32_t s = 0u; s < K; ++s) {
                if (erased_mask[s] != 0u) {
                    const uint32_t blk = code_slot_pos[s] / blk_orbits1;
                    if (blk == 0u) return 0u;
                    if (target_blk == 0u) target_blk = blk;
                    else if (target_blk != blk) return 0u;
                }
            }
            return target_blk;
        }
        if (!m2_direct_high || blk0_K != 0u || M != 16384u) return 0u;
        uint32_t target_c = 0u;
        for (uint32_t s = 0u; s < K; ++s) {
            if (erased_mask[s] != 0u) {
                const uint32_t c = code_slot_pos[s] >> 14;
                if (c == 0u || c >= M2) return 0u;
                if (target_c == 0u) target_c = c;
                else if (target_c != c) return 0u;
            }
        }
        return target_c;
    }

    // Exact Single-Block Coset Recovery for M2 == 1 HighRate (0 FWHT, 0 GF(2^16) muls!)
    CHEETAH_NOINLINE void recover_single_blk_m1_tile_coop(uint8_t* const* shards,
                                                           const uint8_t* erased_mask,
                                                           uint32_t target_blk,
                                                           size_t byte_off,
                                                           size_t shard_slice_bytes,
                                                           size_t plane_bytes,
                                                           uint8_t* slot_ws,
                                                           uint32_t tid,
                                                           uint32_t team_size,
                                                           SpinBarrier* bar) const noexcept {
        const size_t row_stride = v4b_row_stride(blk_M1, plane_bytes);
        const size_t row_bytes = static_cast<size_t>(blk_M1) * plane_bytes;
        const size_t slab_sz = v4b_slab_bytes(blk_M1, plane_bytes);
        uint8_t* slab_A0 = slot_ws;
        uint8_t* slab_A1 = slab_A0 + slab_sz;
        uint8_t* slab_B0 = slab_A1 + slab_sz;
        uint8_t* slab_B1 = slab_B0 + slab_sz;
        uint8_t* io_buf = slab_B1 + slab_sz;
        uint8_t* team_scratch = io_buf + 2u * slab_sz;

        uint8_t* p_a0 = io_buf;
        uint8_t* p_a1 = p_a0 + static_cast<size_t>(blk_orbits1) * plane_bytes;
        uint8_t* p_b0 = p_a1 + static_cast<size_t>(blk_orbits1) * plane_bytes;
        uint8_t* p_b1 = p_b0 + static_cast<size_t>(blk_orbits1) * plane_bytes;

        for (uint32_t k = tid; k < 256u; k += team_size) {
            const size_t off = static_cast<size_t>(k) * row_stride;
            std::memset(slab_A0 + off, 0, row_bytes);
            std::memset(slab_B0 + off, 0, row_bytes);
        }
        team_sync(bar);

        for (uint32_t blk = 0u; blk < num_blocks1; ++blk) {
            if (blk == target_blk) continue;
            const uint32_t blk_base = blk * blk_orbits1;
            bool blk_has_shard = false;
            for (uint32_t p = blk_base; p < blk_base + blk_orbits1; ++p) {
                if (pos_to_shard[p] >= 0) { blk_has_shard = true; break; }
            }
            if (!blk_has_shard) continue;
            for (uint32_t lp = tid; lp < blk_orbits1; lp += team_size) {
                const uint32_t pos = blk_base + lp;
                const int32_t s = pos_to_shard[pos];
                const size_t o = static_cast<size_t>(lp) * plane_bytes;
                if (s >= 0) {
                    load_shard_gf32_planar_avx2(p_a0 + o, p_a1 + o, p_b0 + o, p_b1 + o,
                                                shards[s] + byte_off, shard_slice_bytes, wire_is_planar);
                    if (point_evaluated) {
                        v4b_point_to_rem_avx2(p_a0 + o, p_a1 + o, p_b0 + o, p_b1 + o,
                                              plane_bytes, y0_star[pos], tw_a01[pos]);
                    }
                } else {
                    std::memset(p_a0 + o, 0, plane_bytes); std::memset(p_a1 + o, 0, plane_bytes);
                    std::memset(p_b0 + o, 0, plane_bytes); std::memset(p_b1 + o, 0, plane_bytes);
                }
            }
            team_sync(bar);
            inner_v3b_inverse_coop(
                slab_A1, blk * blk_M1, blk_M1, plane_bytes, false, team_scratch, tid, team_size, bar,
                [&](uint32_t lp, uint8_t* lo, uint8_t* hi) {
                    if (pos_to_shard[blk_base + lp] < 0) return false;
                    const size_t o = static_cast<size_t>(lp) * plane_bytes;
                    std::memcpy(lo, p_a0 + o, plane_bytes);
                    std::memcpy(hi, p_a1 + o, plane_bytes);
                    return true;
                });
            inner_v3b_inverse_coop(
                slab_B1, blk * blk_M1, blk_M1, plane_bytes, false, team_scratch, tid, team_size, bar,
                [&](uint32_t lp, uint8_t* lo, uint8_t* hi) {
                    if (pos_to_shard[blk_base + lp] < 0) return false;
                    const size_t o = static_cast<size_t>(lp) * plane_bytes;
                    std::memcpy(lo, p_b0 + o, plane_bytes);
                    std::memcpy(hi, p_b1 + o, plane_bytes);
                    return true;
                });
            for (uint32_t k = tid; k < 256u; k += team_size) {
                const size_t off = static_cast<size_t>(k) * row_stride;
                gf8_xor_avx2(slab_A0 + off, slab_A1 + off, row_bytes);
                gf8_xor_avx2(slab_B0 + off, slab_B1 + off, row_bytes);
            }
            team_sync(bar);
        }

        const uint32_t tgt_base = target_blk * blk_orbits1;
        auto coset_has_erased = [&](uint32_t m) noexcept -> bool {
            const uint32_t base = tgt_base + 128u * m;
            for (uint32_t j = 0u; j < 128u; ++j) {
                const int32_t s = pos_to_shard[base + j];
                if (s >= 0 && erased_mask[s] != 0u) return true;
            }
            return false;
        };

        inner_v3b_forward_coop(
            slab_A0, target_blk * blk_M1, blk_M1, plane_bytes, false, team_scratch, tid, team_size, bar,
            coset_has_erased,
            [&](uint32_t lp, const uint8_t* lo, const uint8_t* hi) {
                const size_t o = static_cast<size_t>(lp) * plane_bytes;
                std::memcpy(p_a0 + o, lo, plane_bytes);
                std::memcpy(p_a1 + o, hi, plane_bytes);
            });
        inner_v3b_forward_coop(
            slab_B0, target_blk * blk_M1, blk_M1, plane_bytes, false, team_scratch, tid, team_size, bar,
            coset_has_erased,
            [&](uint32_t lp, const uint8_t* lo, const uint8_t* hi) {
                const size_t o = static_cast<size_t>(lp) * plane_bytes;
                std::memcpy(p_b0 + o, lo, plane_bytes);
                std::memcpy(p_b1 + o, hi, plane_bytes);
            });
        for (uint32_t lp = tid; lp < blk_orbits1; lp += team_size) {
            const uint32_t pos = tgt_base + lp;
            const int32_t s = pos_to_shard[pos];
            if (s >= 0 && erased_mask[s] != 0u) {
                const size_t o = static_cast<size_t>(lp) * plane_bytes;
                if (point_evaluated) {
                    v4b_rem_to_point_avx2(p_a0 + o, p_a1 + o, p_b0 + o, p_b1 + o,
                                          plane_bytes, y0_star[pos], tw_a01[pos]);
                }
                store_shard_gf32_planar_avx2(shards[s] + byte_off,
                                             p_a0 + o, p_a1 + o, p_b0 + o, p_b1 + o,
                                             shard_slice_bytes, wire_is_planar, use_nt_stores);
            }
        }
        team_sync(bar);
    }

    // Exact Single-Block Coset Recovery for M2 > 1 HighRate (0 M2 locator, 0 GF(2^32) muls, 100% encode speed!):
    //   Q_{target_c} = XOR_{c != target_c} (lagrange_rel[c] / lagrange_rel[target_c]) * Q_c
    CHEETAH_NOINLINE void recover_single_blk_m2_tile_coop(uint8_t* const* shards,
                                                           const uint8_t* erased_mask,
                                                           uint32_t target_c,
                                                           size_t byte_off,
                                                           size_t shard_slice_bytes,
                                                           size_t plane_bytes,
                                                           uint8_t* slot_ws,
                                                           uint32_t tid,
                                                           uint32_t team_size,
                                                           SpinBarrier* bar) const noexcept {
        const size_t coset_sz = v4b_coset_bytes(plane_bytes);
        uint8_t* poly_slabs = slot_ws;
        uint8_t* ab_slab = poly_slabs + static_cast<size_t>(M_par) * coset_sz;
        uint8_t* aux_slab = ab_slab + coset_sz;
        uint8_t* team_scratch = aux_slab + coset_sz;

        const uint8_t inv_tgt_lag = gf256_inv(lagrange_rel[target_c]);
        bool first_acc = true;
        for (uint32_t c = 0u; c < M2; ++c) {
            if (c == target_c) continue;
            single_a2_inverse_coop(
                aux_slab, ab_slab, a2_vals[c], plane_bytes, point_evaluated,
                team_scratch, tid, team_size, bar,
                [&](uint32_t j, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                    const int32_t s = pos_to_shard[(c << 14) | j];
                    if (s < 0) return false;
                    load_shard_gf32_planar_avx2(p0, p1, p2, p3, shards[s] + byte_off,
                                                shard_slice_bytes, wire_is_planar);
                    return true;
                });
            const uint8_t coeff = gf256_mul(lagrange_rel[c], inv_tgt_lag);
            if (first_acc) {
                for (uint32_t k = tid; k < 65536u; k += team_size) {
                    const size_t ko = static_cast<size_t>(k) * plane_bytes;
                    if (coeff == 1u) std::memcpy(poly_slabs + ko, aux_slab + ko, plane_bytes);
                    else gf8_scale_avx2(poly_slabs + ko, aux_slab + ko, plane_bytes, coeff);
                }
                first_acc = false;
            } else {
                for (uint32_t k = tid; k < 65536u; k += team_size) {
                    const size_t ko = static_cast<size_t>(k) * plane_bytes;
                    if (coeff == 1u) gf8_xor_avx2(poly_slabs + ko, aux_slab + ko, plane_bytes);
                    else gf8_xor_scale_acc_avx2(poly_slabs + ko, aux_slab + ko, plane_bytes, coeff);
                }
            }
            team_sync(bar);
        }

        single_a2_forward_coop(
            poly_slabs, ab_slab, a2_vals[target_c], plane_bytes,
            team_scratch, tid, team_size, bar,
            [&](uint32_t m1) -> bool {
                const uint32_t base = (target_c << 14) | (m1 << 7);
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const int32_t s = pos_to_shard[base + j];
                    if (s >= 0 && erased_mask[s] != 0u) return true;
                }
                return false;
            },
            [&](uint32_t j, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                const int32_t s = pos_to_shard[(target_c << 14) | j];
                if (s >= 0 && erased_mask[s] != 0u) {
                    if (point_evaluated) {
                        v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[j], tw_a01[j]);
                    }
                    store_shard_gf32_planar_avx2(
                        shards[s] + byte_off, p0, p1, p2, p3,
                        shard_slice_bytes, wire_is_planar, use_nt_stores);
                }
            });
    }

    CHEETAH_NOINLINE_NOVEC
    CodecStatus dispatch_single_blk_recover(uint8_t* const* shards,
                                            const uint8_t* erased_mask,
                                            uint32_t target_blk,
                                            size_t shard_bytes,
                                            CodecWorkspace& workspace,
                                            PinnedThreadPool* pool,
                                            ParallelStrategy strat) const noexcept {
        const size_t base_off = encode_fallback_ws_bytes() + align64_sz(locator_ws_bytes());
        uint8_t* base_ws = workspace.data() + base_off;
        const size_t avail_ws = workspace.capacity_bytes() - base_off;

        auto run_tile = [&](size_t byte_off, size_t slice_b, uint8_t* slot_ws,
                            uint32_t tid, uint32_t team_sz, SpinBarrier* bar) {
            const size_t p_bytes = ((slice_b + 127u) / 128u) * 32u;
            if (M2 == 1u) {
                recover_single_blk_m1_tile_coop(shards, erased_mask, target_blk, byte_off, slice_b,
                                                p_bytes, slot_ws, tid, team_sz, bar);
            } else {
                recover_single_blk_m2_tile_coop(shards, erased_mask, target_blk, byte_off, slice_b,
                                                p_bytes, slot_ws, tid, team_sz, bar);
            }
        };

        auto run_single = [&]() noexcept {
            size_t p_tile = choose_plane_tile(shard_bytes, ParallelStrategy::SingleThread, 1u);
            while (p_tile > 32u && !v4b_slot_fits_one(slot_ws_bytes(p_tile, 1u), avail_ws)) p_tile = shrink_plane_tile_32(p_tile);
            const size_t tile_b = 4u * p_tile;
            for (size_t off = 0; off < shard_bytes; ) {
                const size_t cur_b = std::min(tile_b, shard_bytes - off);
                run_tile(off, cur_b, base_ws, 0u, 1u, nullptr);
                off += cur_b;
            }
            if (use_nt_stores) sfence();
        };

        const bool use_pool = (pool != nullptr && pool->num_threads() > 1u &&
                               strat != ParallelStrategy::SingleThread);
        const size_t num_128_stripes = ceil_div_sz(shard_bytes, 128u);

        if (!use_pool) {
            run_single();
            return CodecStatus::Ok;
        }

        if (strat == ParallelStrategy::ShardChunkParallel && M2 == 1u && num_128_stripes >= 2u) {
            const uint32_t req_slots = static_cast<uint32_t>(std::min<size_t>(pool->num_threads(), num_128_stripes));
            size_t p_tile = choose_plane_tile(shard_bytes, strat, req_slots);
            size_t s_sz = 0u;
            bool s_ok = v4b_slot_aligned(slot_ws_bytes(p_tile, 1u), s_sz);
            while (p_tile > 32u && (!s_ok || !v4b_slots_fit(req_slots, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v4b_slot_aligned(slot_ws_bytes(p_tile, 1u), s_sz);
            }
            const uint32_t max_fit = (s_ok && s_sz > 0u)
                ? static_cast<uint32_t>(std::min<size_t>(avail_ws / s_sz, std::numeric_limits<uint32_t>::max()))
                : 0u;
            const uint32_t active_slots = static_cast<uint32_t>(
                std::min<size_t>({static_cast<size_t>(pool->num_threads()), num_128_stripes, static_cast<size_t>(max_fit)}));
            if (active_slots >= 2u) {
                pool->dispatch_shard_chunk_parallel(active_slots, [&](const ThreadContext& ctx,
                                                                      size_t cb, size_t ce) {
                    uint8_t* my_ws = base_ws + static_cast<size_t>(ctx.global_tid) * s_sz;
                    const size_t s_beg = v4b_mul_div_u32(num_128_stripes, cb, active_slots);
                    const size_t s_end = v4b_mul_div_u32(num_128_stripes, ce, active_slots);
                    const size_t sb = v4b_stripe_byte_end(s_beg, shard_bytes);
                    const size_t se = v4b_stripe_byte_end(s_end, shard_bytes);
                    const size_t tile_b = 4u * p_tile;
                    for (size_t off = sb; off < se; ) {
                        const size_t cur_b = std::min(tile_b, se - off);
                        run_tile(off, cur_b, my_ws, 0u, 1u, nullptr);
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
            size_t p_tile = choose_plane_tile(shard_bytes, ParallelStrategy::Hybrid2DCCD, n_ccds);
            size_t s_sz = 0u;
            bool s_ok = v4b_slot_aligned(slot_ws_bytes(p_tile, max_team), s_sz);
            while (p_tile > 32u && (!s_ok || !v4b_slots_fit(n_ccds, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v4b_slot_aligned(slot_ws_bytes(p_tile, max_team), s_sz);
            }
            if (s_ok && v4b_slots_fit(n_ccds, s_sz, avail_ws)) {
                pool->dispatch_2d_ccd_hybrid(num_128_stripes, [&](const ThreadContext& ctx,
                                                                  size_t sb_str, size_t se_str) {
                    uint8_t* ccd_ws = base_ws + static_cast<size_t>(ctx.ccd_index) * s_sz;
                    const size_t sb = v4b_stripe_byte_end(sb_str, shard_bytes);
                    const size_t se = v4b_stripe_byte_end(se_str, shard_bytes);
                    const size_t tile_b = 4u * p_tile;
                    for (size_t off = sb; off < se; ) {
                        const size_t cur_b = std::min(tile_b, se - off);
                        run_tile(off, cur_b, ccd_ws,
                                 ctx.local_tid, ctx.ccd_team_size, ctx.ccd_barrier);
                        off += cur_b;
                    }
                    if (use_nt_stores) sfence();
                });
                return CodecStatus::Ok;
            }
        }

        {
            const uint32_t team_sz = pool->num_threads();
            size_t p_tile = choose_plane_tile(shard_bytes, ParallelStrategy::ButterflyParallel, 1u);
            while (p_tile > 32u && !v4b_slot_fits_one(slot_ws_bytes(p_tile, team_sz), avail_ws)) p_tile = shrink_plane_tile_32(p_tile);
            if (!v4b_slot_fits_one(slot_ws_bytes(p_tile, team_sz), avail_ws)) {
                run_single();
                return CodecStatus::Ok;
            }
            const size_t tile_b = 4u * p_tile;
            pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
                for (size_t off = 0; off < shard_bytes; ) {
                    const size_t cur_b = std::min(tile_b, shard_bytes - off);
                    run_tile(off, cur_b, base_ws,
                             ctx.global_tid, ctx.num_threads, ctx.global_barrier);
                    off += cur_b;
                }
                if (use_nt_stores) sfence();
            });
        }
        return CodecStatus::Ok;
    }

    CHEETAH_NOINLINE void decode_m2_tile_coop(uint8_t* const* shards,
                                               const M2Locator& loc,
                                               DecodeMode mode,
                                               size_t byte_off,
                                               size_t shard_slice_bytes,
                                               size_t plane_bytes,
                                               uint8_t* slot_ws,
                                               uint32_t tid,
                                               uint32_t team_size,
                                               SpinBarrier* bar,
                                               const V4bVerifyCtx* vctx = nullptr) const noexcept {
        const size_t coset_sz = v4b_coset_bytes(plane_bytes);
        uint8_t* poly_slabs = slot_ws;
        uint8_t* ab_slab = poly_slabs + static_cast<size_t>(M_par) * coset_sz;
        uint8_t* aux_slab = ab_slab + coset_sz;
        uint8_t* team_scratch = aux_slab + coset_sz;

        // 1. Invert weighted P_hat(x) on each outer coset c (SKIP fully erased cosets!)
        for (uint32_t c = 0; c < M_par; ++c) {
            uint8_t* q_dst = poly_slabs + static_cast<size_t>(c) * coset_sz;
            if (a2_vals[c] == 0u || !loc.coset_has_surviving[c]) {
                for (uint32_t k = tid; k < 65536u; k += team_size) {
                    std::memset(q_dst + static_cast<size_t>(k) * plane_bytes, 0, plane_bytes);
                }
                team_sync(bar);
                continue;
            }
            single_a2_inverse_coop(
                q_dst, ab_slab, a2_vals[c], plane_bytes, true,
                team_scratch, tid, team_size, bar,
                [&](uint32_t j, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                    const uint32_t pos = (c << 14) | j;
                    if (loc.is_erased[pos]) return false;
                    const int32_t s = pos_to_shard[pos];
                    if (s < 0) return false;
                    load_shard_gf32_planar_avx2(p0, p1, p2, p3, shards[s] + byte_off,
                                                shard_slice_bytes, wire_is_planar);
                    if (!point_evaluated) {
                        v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[j], tw_a01[j]);
                    }
                    gf32_mul_planar_const_avx2(p0, p1, p2, p3, p0, p1, p2, p3,
                                               plane_bytes, loc.lam[pos], alpha, beta);
                    return true;
                });
        }

        // 2. FUSED 1-pass Outer M_par-point IFFT + Formal Derivative + Outer M_par-point FFT
        //    on (2*m, 2*m + 1) pairs (keeps all M_par rows hot in L1d, 0 intermediate L3 sweeps!)
        const uint8_t cb0 = ctx_a2.c_bar[0];
        const uint8_t cb1 = (M_par == 4u) ? ctx_a2.c_bar[1] : 0u;
        const uint8_t tw0_0 = ctx_a2.tw[0][0];
        const uint8_t tw0_1 = (M_par == 4u) ? ctx_a2.tw[0][1] : 0u;
        const uint8_t tw1_0 = (M_par == 4u) ? ctx_a2.tw[1][0] : 0u;

        uint8_t* my_t = team_scratch + static_cast<size_t>(tid) * kV4BThreadScratchRows * plane_bytes;
        for (uint32_t m = tid; m < 32768u; m += team_size) {
            const size_t ke = static_cast<size_t>(2u * m) * plane_bytes;
            const size_t ko = static_cast<size_t>(2u * m + 1u) * plane_bytes;
            if (M_par == 2u) {
                uint8_t* e0 = poly_slabs + ke;
                uint8_t* e1 = e0 + coset_sz;
                uint8_t* o0 = poly_slabs + ko;
                uint8_t* o1 = o0 + coset_sz;
                gf8_r2_inv_loop(e0, e1, plane_bytes, tw0_0, kopts.unroll_factor, 0u, false);
                gf8_r2_inv_loop(o0, o1, plane_bytes, tw0_0, kopts.unroll_factor, 0u, false);
                gf8_scale_avx2(e0, e1, plane_bytes, cb0);
                gf8_xor_avx2(e0, o0, plane_bytes);
                std::memcpy(e1, o1, plane_bytes);
                gf8_scale_avx2(o0, o1, plane_bytes, cb0);
                std::memset(o1, 0, plane_bytes);
                gf8_r2_fwd_loop(e0, e1, plane_bytes, tw0_0, kopts.unroll_factor, 0u, false);
                gf8_r2_fwd_loop(o0, o1, plane_bytes, tw0_0, kopts.unroll_factor, 0u, false);
            } else {
                uint8_t* const e0 = poly_slabs + ke;
                uint8_t* const e1 = e0 + coset_sz;
                uint8_t* const e2 = e1 + coset_sz;
                uint8_t* const e3 = e2 + coset_sz;
                uint8_t* const o0 = poly_slabs + ko;
                uint8_t* const o1 = o0 + coset_sz;
                uint8_t* const o2 = o1 + coset_sz;
                uint8_t* const o3 = o2 + coset_sz;

                // Outer 4-pt IFFT on even and odd rows
                gf8_r2_inv_loop(e0, e1, plane_bytes, tw0_0, kopts.unroll_factor, 0u, false);
                gf8_r2_inv_loop(e2, e3, plane_bytes, tw0_1, kopts.unroll_factor, 0u, false);
                gf8_r2_inv_loop(e0, e2, plane_bytes, tw1_0, kopts.unroll_factor, 0u, false);
                gf8_r2_inv_loop(e1, e3, plane_bytes, tw1_0, kopts.unroll_factor, 0u, false);

                gf8_r2_inv_loop(o0, o1, plane_bytes, tw0_0, kopts.unroll_factor, 0u, false);
                gf8_r2_inv_loop(o2, o3, plane_bytes, tw0_1, kopts.unroll_factor, 0u, false);
                gf8_r2_inv_loop(o0, o2, plane_bytes, tw1_0, kopts.unroll_factor, 0u, false);
                gf8_r2_inv_loop(o1, o3, plane_bytes, tw1_0, kopts.unroll_factor, 0u, false);

                uint8_t* const de0 = my_t;
                uint8_t* const de1 = de0 + plane_bytes;
                uint8_t* const de2 = de1 + plane_bytes;
                uint8_t* const do0 = de2 + plane_bytes;
                uint8_t* const do1 = do0 + plane_bytes;
                uint8_t* const do2 = do1 + plane_bytes;

                gf8_scale_avx2(de0, e1, plane_bytes, cb0);
                gf8_xor_scale_acc_avx2(de0, e2, plane_bytes, cb1);
                gf8_xor_avx2(de0, o0, plane_bytes);
                gf8_scale_avx2(de1, e3, plane_bytes, cb1);
                gf8_xor_avx2(de1, o1, plane_bytes);
                gf8_scale_avx2(de2, e3, plane_bytes, cb0);
                gf8_xor_avx2(de2, o2, plane_bytes);

                gf8_scale_avx2(do0, o1, plane_bytes, cb0);
                gf8_xor_scale_acc_avx2(do0, o2, plane_bytes, cb1);
                gf8_scale_avx2(do1, o3, plane_bytes, cb1);
                gf8_scale_avx2(do2, o3, plane_bytes, cb0);

                std::memcpy(e0, de0, plane_bytes);
                std::memcpy(e1, de1, plane_bytes);
                std::memcpy(e2, de2, plane_bytes);
                std::memcpy(e3, o3, plane_bytes);
                std::memcpy(o0, do0, plane_bytes);
                std::memcpy(o1, do1, plane_bytes);
                std::memcpy(o2, do2, plane_bytes);
                std::memset(o3, 0, plane_bytes);

                gf8_r2_fwd_loop(e0, e2, plane_bytes, tw1_0, kopts.unroll_factor, 0u, false);
                gf8_r2_fwd_loop(e1, e3, plane_bytes, tw1_0, kopts.unroll_factor, 0u, false);
                gf8_r2_fwd_loop(e0, e1, plane_bytes, tw0_0, kopts.unroll_factor, 0u, false);
                gf8_r2_fwd_loop(e2, e3, plane_bytes, tw0_1, kopts.unroll_factor, 0u, false);

                gf8_r2_fwd_loop(o0, o2, plane_bytes, tw1_0, kopts.unroll_factor, 0u, false);
                gf8_r2_fwd_loop(o1, o3, plane_bytes, tw1_0, kopts.unroll_factor, 0u, false);
                gf8_r2_fwd_loop(o0, o1, plane_bytes, tw0_0, kopts.unroll_factor, 0u, false);
                gf8_r2_fwd_loop(o2, o3, plane_bytes, tw0_1, kopts.unroll_factor, 0u, false);
            }
        }
        team_sync(bar);

        // 3. Forward ONLY on outer cosets & inner m1 cosets with requested erased shards!
        for (uint32_t c = 0; c < M_par; ++c) {
            if (a2_vals[c] == 0u || !loc.coset_has_requested[c]) continue;
            single_a2_forward_coop(
                poly_slabs + static_cast<size_t>(c) * coset_sz, ab_slab, a2_vals[c],
                plane_bytes, team_scratch, tid, team_size, bar,
                [&](uint32_t m1) { return loc.inner_req[c][m1] != 0u; },
                [&](uint32_t j, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                    const uint32_t pos = (c << 14) | j;
                    if (!loc.is_erased[pos]) return;
                    const int32_t s = pos_to_shard[pos];
                    if (s < 0) return;
                    if (mode == DecodeMode::RecoverDataOnly && static_cast<uint32_t>(s) >= K) return;
                    // Lazy Rem -> Point ONLY on recovered shards!
                    v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[j], tw_a01[j]);
                    gf32_mul_planar_const_avx2(p0, p1, p2, p3, p0, p1, p2, p3,
                                               plane_bytes, loc.lam_d_inv[pos], alpha, beta);
                    if (!point_evaluated) {
                        v4b_point_to_rem_avx2(p0, p1, p2, p3, plane_bytes, y0_star[j], tw_a01[j]);
                    }
                    emit_shard_gf32(shards[s] + byte_off, p0, p1, p2, p3,
                                    shard_slice_bytes, vctx);
                });
        }
    }

    bool has_direct_encode() const noexcept {
        return (M2 == 1u) ? (profile != Regime2ARateProfile::MidRateFull)
                          : (m2_direct_high || m2_direct_low);
    }

    size_t encode_fallback_ws_bytes() const noexcept {
        return align64_sz(static_cast<size_t>(N) * sizeof(uint8_t*)) +
               align64_sz(static_cast<size_t>(N));
    }

    size_t locator_ws_bytes() const noexcept {
        if (M2 == 1u) {
            return align64_sz(static_cast<size_t>(n_par_orbits1) * sizeof(uint16_t)) * 2u +
                   align64_sz(static_cast<size_t>(n_par_orbits1)) * 2u +
                   align64_sz(65536u * sizeof(uint16_t)) * 2u +
                   align64_sz(65536u * sizeof(uint32_t));
        }
        return align64_sz(static_cast<size_t>(total_parent_orbits) * sizeof(uint32_t)) * 2u +
               align64_sz(static_cast<size_t>(total_parent_orbits)) +
               align64_sz(32768u * sizeof(uint16_t)) +
               align64_sz(65536u * sizeof(uint32_t)) +
               align64_sz(65536u * sizeof(uint16_t)) +
               align64_sz(16384u * sizeof(uint16_t)) +
               align64_sz(65536u) +
               align64_sz(16384u * sizeof(uint32_t)) +
               align64_sz(131072u);
    }

    size_t slot_ws_bytes(size_t plane_bytes, uint32_t team_sz) const noexcept {
        size_t t_rows = 0u, t_bytes = 0u, team_sc = 0u;
        if (!checked_mul_sz(static_cast<size_t>(team_sz), kV4BThreadScratchRows, t_rows) ||
            !checked_mul_sz(t_rows, plane_bytes, t_bytes) ||
            !checked_align64_sz(t_bytes, team_sc)) {
            return kWorkspaceOverflow;
        }
        auto checked_slab = [](uint32_t M1_cnt, size_t pb, size_t& out) noexcept -> bool {
            size_t rr = 0u, rs = 0u, sr = 0u;
            if (!checked_mul_sz(static_cast<size_t>(M1_cnt), pb, rr)) return false;
            if (rr >= 1024u && (rr & 1023u) == 0u) {
                if (!checked_add_sz(rr, size_t{64u}, rs)) return false;
            } else {
                rs = rr;
            }
            return checked_mul_sz(size_t{256u}, rs, sr) && checked_align64_sz(sr, out);
        };
        if (M2 == 1u) {
            size_t slab_sz = 0u, six_slabs = 0u, total = 0u;
            if (!checked_slab(blk_M1, plane_bytes, slab_sz) ||
                !checked_mul_sz(size_t{6u}, slab_sz, six_slabs) ||
                !checked_add_sz(six_slabs, team_sc, total)) {
                return kWorkspaceOverflow;
            }
            return total;
        }
        size_t a_raw = 0u, a_al = 0u, b_slab = 0u, b_two = 0u, coset_sz = 0u;
        if (!checked_mul_sz(size_t{65536u}, plane_bytes, a_raw) ||
            !checked_align64_sz(a_raw, a_al) ||
            !checked_slab(128u, plane_bytes, b_slab) ||
            !checked_mul_sz(size_t{2u}, b_slab, b_two)) {
            return kWorkspaceOverflow;
        }
        const size_t c_raw = std::max(a_al, b_two);
        if ((c_raw & 1023u) == 0u) {
            if (!checked_add_sz(c_raw, size_t{64u}, coset_sz)) return kWorkspaceOverflow;
        } else {
            coset_sz = c_raw;
        }
        size_t c_tot = 0u, total = 0u;
        if (!checked_mul_sz(static_cast<size_t>(M_par) + 2u, coset_sz, c_tot) ||
            !checked_add_sz(c_tot, team_sc, total)) {
            return kWorkspaceOverflow;
        }
        return total;
    }

    size_t choose_plane_tile(size_t shard_bytes, ParallelStrategy strat, uint32_t num_slots) const noexcept {
        const size_t full_planes = ceil_div_sz(shard_bytes, 128u);
        const size_t total_plane = std::max<size_t>(1u, full_planes) * 32u;
        size_t req_plane = std::max<size_t>(32u, (max_plane_tile / 32u) * 32u);
        size_t cap = 512u;
        if (M2 > 1u) {
            cap = (strat == ParallelStrategy::ShardChunkParallel && num_slots > 1u) ? 32u : 64u;
        } else {
            if (strat == ParallelStrategy::ShardChunkParallel && num_slots > 1u) {
                if (blk_M1 >= 64u) cap = 32u;
                else if (blk_M1 >= 16u) cap = 128u;
                else cap = 256u;
            } else {
                if (blk_M1 >= 64u) cap = 128u;
                else if (blk_M1 >= 16u) cap = 512u;
                else cap = 1024u;
            }
        }
        return std::min({total_plane, req_plane, cap});
    }

    CHEETAH_NOINLINE_NOVEC
    CodecStatus dispatch_direct_encode(V4bPtrSlice data_shards,
                                       uint8_t* const* parity_shards,
                                       const void* const* verify_rec_shards,
                                       size_t shard_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool,
                                       ParallelStrategy strat,
                                       const uint8_t* parity_write_mask,
                                       size_t base_byte_off = 0u,
                                       const V4bVerifyCtx* vctx = nullptr) const noexcept {
        const size_t base_off = encode_fallback_ws_bytes() + align64_sz(locator_ws_bytes());
        uint8_t* base_ws = workspace.data() + base_off;
        const size_t avail_ws = workspace.capacity_bytes() - base_off;
        const bool do_sfence = (use_nt_stores && vctx == nullptr);

        auto run_tile = [&](size_t byte_off, size_t slice_b, uint8_t* slot_ws,
                            uint32_t tid, uint32_t team_sz, SpinBarrier* bar) {
            const size_t p_bytes = ((slice_b + 127u) / 128u) * 32u;
            if (M2 == 1u) {
                encode_m1_tile_coop(data_shards, parity_shards, verify_rec_shards,
                                    base_byte_off + byte_off, slice_b, p_bytes, slot_ws, tid,
                                    team_sz, bar, parity_write_mask, vctx);
            } else {
                encode_m2_tile_coop(data_shards, parity_shards, verify_rec_shards,
                                    base_byte_off + byte_off, slice_b, p_bytes, slot_ws, tid,
                                    team_sz, bar, parity_write_mask, vctx);
            }
        };

        auto run_single = [&]() noexcept {
            size_t p_tile = choose_plane_tile(shard_bytes, ParallelStrategy::SingleThread, 1u);
            while (p_tile > 32u && !v4b_slot_fits_one(slot_ws_bytes(p_tile, 1u), avail_ws)) p_tile = shrink_plane_tile_32(p_tile);
            const size_t tile_b = 4u * p_tile;
            for (size_t off = 0; off < shard_bytes; ) {
                if (vctx && vctx->mismatch->load(std::memory_order_relaxed) != 0u) return;
                const size_t cur_b = std::min(tile_b, shard_bytes - off);
                run_tile(off, cur_b, base_ws, 0u, 1u, nullptr);
                off += cur_b;
            }
            if (do_sfence) sfence();
        };

        const bool use_pool = (pool != nullptr && pool->num_threads() > 1u &&
                               strat != ParallelStrategy::SingleThread);
        const size_t num_128_stripes = ceil_div_sz(shard_bytes, 128u);

        if (!use_pool) {
            run_single();
            return CodecStatus::Ok;
        }

        if (strat == ParallelStrategy::ShardChunkParallel && M2 == 1u && num_128_stripes >= 2u) {
            const uint32_t req_slots = static_cast<uint32_t>(std::min<size_t>(pool->num_threads(), num_128_stripes));
            size_t p_tile = choose_plane_tile(shard_bytes, strat, req_slots);
            size_t s_sz = 0u;
            bool s_ok = v4b_slot_aligned(slot_ws_bytes(p_tile, 1u), s_sz);
            while (p_tile > 32u && (!s_ok || !v4b_slots_fit(req_slots, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v4b_slot_aligned(slot_ws_bytes(p_tile, 1u), s_sz);
            }
            const uint32_t max_fit = (s_ok && s_sz > 0u)
                ? static_cast<uint32_t>(std::min<size_t>(avail_ws / s_sz, std::numeric_limits<uint32_t>::max()))
                : 0u;
            const uint32_t active_slots = static_cast<uint32_t>(
                std::min<size_t>({static_cast<size_t>(pool->num_threads()), num_128_stripes, static_cast<size_t>(max_fit)}));
            if (active_slots >= 2u) {
                pool->dispatch_shard_chunk_parallel(active_slots, [&](const ThreadContext& ctx,
                                                                      size_t cb, size_t ce) {
                    uint8_t* my_ws = base_ws + static_cast<size_t>(ctx.global_tid) * s_sz;
                    const size_t s_beg = v4b_mul_div_u32(num_128_stripes, cb, active_slots);
                    const size_t s_end = v4b_mul_div_u32(num_128_stripes, ce, active_slots);
                    const size_t sb = v4b_stripe_byte_end(s_beg, shard_bytes);
                    const size_t se = v4b_stripe_byte_end(s_end, shard_bytes);
                    const size_t tile_b = 4u * p_tile;
                    for (size_t off = sb; off < se; ) {
                        if (vctx && vctx->mismatch->load(std::memory_order_relaxed) != 0u) return;
                        const size_t cur_b = std::min(tile_b, se - off);
                        run_tile(off, cur_b, my_ws, 0u, 1u, nullptr);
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
            size_t p_tile = choose_plane_tile(shard_bytes, ParallelStrategy::Hybrid2DCCD, n_ccds);
            size_t s_sz = 0u;
            bool s_ok = v4b_slot_aligned(slot_ws_bytes(p_tile, max_team), s_sz);
            while (p_tile > 32u && (!s_ok || !v4b_slots_fit(n_ccds, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v4b_slot_aligned(slot_ws_bytes(p_tile, max_team), s_sz);
            }
            if (s_ok && v4b_slots_fit(n_ccds, s_sz, avail_ws)) {
                pool->dispatch_2d_ccd_hybrid(num_128_stripes, [&](const ThreadContext& ctx,
                                                                  size_t sb_str, size_t se_str) {
                    uint8_t* ccd_ws = base_ws + static_cast<size_t>(ctx.ccd_index) * s_sz;
                    const size_t sb = v4b_stripe_byte_end(sb_str, shard_bytes);
                    const size_t se = v4b_stripe_byte_end(se_str, shard_bytes);
                    const size_t tile_b = 4u * p_tile;
                    for (size_t off = sb; off < se; ) {
                        const size_t cur_b = std::min(tile_b, se - off);
                        run_tile(off, cur_b, ccd_ws,
                                 ctx.local_tid, ctx.ccd_team_size, ctx.ccd_barrier);
                        off += cur_b;
                    }
                    if (do_sfence) sfence();
                });
                return CodecStatus::Ok;
            }
        }

        {
            const uint32_t team_sz = pool->num_threads();
            size_t p_tile = choose_plane_tile(shard_bytes, ParallelStrategy::ButterflyParallel, 1u);
            while (p_tile > 32u && !v4b_slot_fits_one(slot_ws_bytes(p_tile, team_sz), avail_ws)) p_tile = shrink_plane_tile_32(p_tile);
            if (!v4b_slot_fits_one(slot_ws_bytes(p_tile, team_sz), avail_ws)) {
                run_single();
                return CodecStatus::Ok;
            }
            const size_t tile_b = 4u * p_tile;
            pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
                for (size_t off = 0; off < shard_bytes; ) {
                    const size_t cur_b = std::min(tile_b, shard_bytes - off);
                    run_tile(off, cur_b, base_ws,
                             ctx.global_tid, ctx.num_threads, ctx.global_barrier);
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
        return dispatch_direct_encode(V4bPtrSlice{data_shards, nullptr}, parity_shards, nullptr,
                                      shard_bytes, workspace, pool, strat, parity_write_mask);
    }

    CHEETAH_NOINLINE_NOVEC
    CodecStatus dispatch_decode(uint8_t* const* shards,
                                const uint8_t* erased_mask,
                                const M1Locator& loc1,
                                const M2Locator& loc2,
                                size_t shard_bytes,
                                CodecWorkspace& workspace,
                                PinnedThreadPool* pool,
                                ParallelStrategy strat,
                                DecodeMode mode,
                                size_t base_byte_off = 0u,
                                const V4bVerifyCtx* vctx = nullptr) const noexcept {
        const size_t fb_off = encode_fallback_ws_bytes();
        const size_t base_off = fb_off + align64_sz(locator_ws_bytes());
        uint8_t* base_ws = workspace.data() + base_off;
        const size_t avail_ws = workspace.capacity_bytes() - base_off;
        const bool do_sfence = (use_nt_stores && vctx == nullptr);

        auto run_tile = [&](size_t byte_off, size_t slice_b, uint8_t* slot_ws,
                            uint32_t tid, uint32_t team_sz, SpinBarrier* bar) {
            const size_t p_bytes = ((slice_b + 127u) / 128u) * 32u;
            if (M2 == 1u) {
                decode_m1_tile_coop(shards, erased_mask, loc1, mode, base_byte_off + byte_off,
                                    slice_b, p_bytes, slot_ws, tid, team_sz, bar, vctx);
            } else {
                decode_m2_tile_coop(shards, loc2, mode, base_byte_off + byte_off, slice_b,
                                    p_bytes, slot_ws, tid, team_sz, bar, vctx);
            }
        };

        auto run_single = [&]() noexcept {
            size_t p_tile = choose_plane_tile(shard_bytes, ParallelStrategy::SingleThread, 1u);
            while (p_tile > 32u && !v4b_slot_fits_one(slot_ws_bytes(p_tile, 1u), avail_ws)) p_tile = shrink_plane_tile_32(p_tile);
            const size_t tile_b = 4u * p_tile;
            for (size_t off = 0; off < shard_bytes; ) {
                if (vctx && vctx->mismatch->load(std::memory_order_relaxed) != 0u) return;
                const size_t cur_b = std::min(tile_b, shard_bytes - off);
                run_tile(off, cur_b, base_ws, 0u, 1u, nullptr);
                off += cur_b;
            }
            if (do_sfence) sfence();
        };

        const bool use_pool = (pool != nullptr && pool->num_threads() > 1u &&
                               strat != ParallelStrategy::SingleThread);
        const size_t num_128_stripes = ceil_div_sz(shard_bytes, 128u);

        if (!use_pool) {
            run_single();
            return CodecStatus::Ok;
        }

        if (strat == ParallelStrategy::ShardChunkParallel && M2 == 1u && num_128_stripes >= 2u) {
            const uint32_t req_slots = static_cast<uint32_t>(std::min<size_t>(pool->num_threads(), num_128_stripes));
            size_t p_tile = choose_plane_tile(shard_bytes, strat, req_slots);
            size_t s_sz = 0u;
            bool s_ok = v4b_slot_aligned(slot_ws_bytes(p_tile, 1u), s_sz);
            while (p_tile > 32u && (!s_ok || !v4b_slots_fit(req_slots, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v4b_slot_aligned(slot_ws_bytes(p_tile, 1u), s_sz);
            }
            const uint32_t max_fit = (s_ok && s_sz > 0u)
                ? static_cast<uint32_t>(std::min<size_t>(avail_ws / s_sz, std::numeric_limits<uint32_t>::max()))
                : 0u;
            const uint32_t active_slots = static_cast<uint32_t>(
                std::min<size_t>({static_cast<size_t>(pool->num_threads()), num_128_stripes, static_cast<size_t>(max_fit)}));
            if (active_slots >= 2u) {
                pool->dispatch_shard_chunk_parallel(active_slots, [&](const ThreadContext& ctx,
                                                                      size_t cb, size_t ce) {
                    uint8_t* my_ws = base_ws + static_cast<size_t>(ctx.global_tid) * s_sz;
                    const size_t s_beg = v4b_mul_div_u32(num_128_stripes, cb, active_slots);
                    const size_t s_end = v4b_mul_div_u32(num_128_stripes, ce, active_slots);
                    const size_t sb = v4b_stripe_byte_end(s_beg, shard_bytes);
                    const size_t se = v4b_stripe_byte_end(s_end, shard_bytes);
                    const size_t tile_b = 4u * p_tile;
                    for (size_t off = sb; off < se; ) {
                        if (vctx && vctx->mismatch->load(std::memory_order_relaxed) != 0u) return;
                        const size_t cur_b = std::min(tile_b, se - off);
                        run_tile(off, cur_b, my_ws, 0u, 1u, nullptr);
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
            size_t p_tile = choose_plane_tile(shard_bytes, ParallelStrategy::Hybrid2DCCD, n_ccds);
            size_t s_sz = 0u;
            bool s_ok = v4b_slot_aligned(slot_ws_bytes(p_tile, max_team), s_sz);
            while (p_tile > 32u && (!s_ok || !v4b_slots_fit(n_ccds, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v4b_slot_aligned(slot_ws_bytes(p_tile, max_team), s_sz);
            }
            if (s_ok && v4b_slots_fit(n_ccds, s_sz, avail_ws)) {
                pool->dispatch_2d_ccd_hybrid(num_128_stripes, [&](const ThreadContext& ctx,
                                                                  size_t sb_str, size_t se_str) {
                    uint8_t* ccd_ws = base_ws + static_cast<size_t>(ctx.ccd_index) * s_sz;
                    const size_t sb = v4b_stripe_byte_end(sb_str, shard_bytes);
                    const size_t se = v4b_stripe_byte_end(se_str, shard_bytes);
                    const size_t tile_b = 4u * p_tile;
                    for (size_t off = sb; off < se; ) {
                        const size_t cur_b = std::min(tile_b, se - off);
                        run_tile(off, cur_b, ccd_ws,
                                 ctx.local_tid, ctx.ccd_team_size, ctx.ccd_barrier);
                        off += cur_b;
                    }
                    if (do_sfence) sfence();
                });
                return CodecStatus::Ok;
            }
        }

        {
            const uint32_t team_sz = pool->num_threads();
            size_t p_tile = choose_plane_tile(shard_bytes, ParallelStrategy::ButterflyParallel, 1u);
            while (p_tile > 32u && !v4b_slot_fits_one(slot_ws_bytes(p_tile, team_sz), avail_ws)) p_tile = shrink_plane_tile_32(p_tile);
            if (!v4b_slot_fits_one(slot_ws_bytes(p_tile, team_sz), avail_ws)) {
                run_single();
                return CodecStatus::Ok;
            }
            const size_t tile_b = 4u * p_tile;
            pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
                for (size_t off = 0; off < shard_bytes; ) {
                    const size_t cur_b = std::min(tile_b, shard_bytes - off);
                    run_tile(off, cur_b, base_ws,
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
// Regime2AVariant4BCodec Public Methods
// ============================================================================

Regime2AVariant4BCodec::Regime2AVariant4BCodec(const ScheduleConfig& sc,
                                               bool point_evaluated,
                                               Regime2AOptions opts)
    : cfg_(sc), impl_(std::make_unique<Impl>()) {
    if (sc.N < 2u || sc.N > 65536u || sc.K < 1u || sc.K >= sc.N) {
        throw std::invalid_argument("Regime2AVariant4BCodec: require 2 <= N <= 65536 and 1 <= K < N");
    }
    cfg_.M = sc.N - sc.K;
    cfg_.family = CodecFamily::Regime2A_FrobeniusDeg4;
    cfg_.symbol_bits = 32;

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
    const uint16_t req_beta = static_cast<uint16_t>(sc.basis.deg4_extension_poly & 0xFFFFu);
    if (sc.basis.deg4_repr == Deg4Representation::IteratedQuadraticTower &&
        gf32_beta_delta(d.alpha, req_beta) == 0x0100u) {
        d.beta = req_beta;
    } else {
        d.beta = gf32_canonical_beta(d.alpha);
    }
    d.beta_lo = tower_lo(d.beta);
    d.max_plane_tile = std::max<size_t>(32u, (sc.chunk_bytes / 128u) * 32u);

    for (uint32_t a = 1u; a < 256u; ++a) {
        const uint8_t inv_a = gf256_inv(static_cast<uint8_t>(a));
        uint8_t p = 1u, ip = 1u;
        for (uint32_t k = 0; k < 256u; ++k) {
            d.pow_tab[a][k] = p;
            d.inv_pow_tab[a][k] = ip;
            p = gf256_mul(p, static_cast<uint8_t>(a));
            ip = gf256_mul(ip, inv_a);
        }
    }

    if (is_valid_h0_cantor(sc.basis.basis_vectors)) {
        for (int j = 0; j < 7; ++j) d.h0_basis[static_cast<size_t>(j)] = static_cast<uint8_t>(sc.basis.basis_vectors[static_cast<size_t>(j)]);
    } else {
        for (int j = 0; j < 7; ++j) d.h0_basis[static_cast<size_t>(j)] = kCanonicalCantorBasis8[static_cast<size_t>(j)];
    }
    d.ctx_low128.init(d.h0_basis.data(), 7, d.alpha);
    for (uint32_t j = 0; j < 128u; ++j) {
        d.y_low[j] = d.ctx_low128.points[j];
        uint8_t r0 = 0, r1 = 0;
        const bool ok = gf256_solve_artin_schreier(static_cast<uint8_t>(d.y_low[j] ^ d.alpha), r0, r1);
        assert(ok);
        (void)ok;
        d.y0_base[j] = r0;
    }

    d.M2 = (d.N + 16383u) / 16384u;
    d.M_par = next_pow2_u32(d.M2);
    d.r2 = static_cast<int>(std::countr_zero(d.M_par));

    if (d.M2 == 1u) {
        d.a2_gamma = 1u;
        d.a2_vals = {1u, 0u, 0u, 0u};
        d.zero_a2_coset = -1;
        const uint8_t req_t1g = static_cast<uint8_t>(sc.basis.affine_shift & 0xFFu);
        d.t1_gamma = (gf256_trace(req_t1g) == 1u) ? req_t1g : d.alpha;
        const int r1_in = (sc.basis.dim > 7u) ? std::min<int>(static_cast<int>(sc.basis.dim) - 7, 7) : 0;
        std::array<uint8_t, 7> partial_t1{};
        for (int j = 0; j < r1_in; ++j) {
            partial_t1[static_cast<size_t>(j)] = static_cast<uint8_t>(sc.basis.basis_vectors[static_cast<size_t>(7 + j)] & 0xFFu);
        }
        d.t1_basis = (r1_in > 0 && partial_t1[0] != 0u)
            ? complete_h0_basis7(partial_t1.data(), r1_in) : d.h0_basis;
    } else {
        d.t1_basis = d.h0_basis;
        d.t1_gamma = d.alpha;

        bool custom_a2_ok = false;
        if (sc.basis.dim >= static_cast<uint8_t>(14 + d.r2)) {
            const uint8_t g = static_cast<uint8_t>((sc.basis.affine_shift >> 8) & 0xFFu);
            std::array<uint8_t, 2> b{};
            for (int j = 0; j < d.r2; ++j) {
                b[static_cast<size_t>(j)] = static_cast<uint8_t>(sc.basis.basis_vectors[static_cast<size_t>(14 + j)] & 0xFFu);
            }
            if (f2_rank_u8(b.data(), d.r2) == d.r2) {
                std::array<uint8_t, 4> cand{};
                cand[0] = g;
                cand[1] = static_cast<uint8_t>(g ^ b[0]);
                cand[2] = static_cast<uint8_t>(g ^ b[1]);
                cand[3] = static_cast<uint8_t>(cand[1] ^ b[1]);
                bool nz_ok = true;
                for (uint32_t i = 0; i < d.M2; ++i) {
                    if (cand[i] == 0u) nz_ok = false;
                }
                if (nz_ok) {
                    d.a2_gamma = g;
                    d.a2_basis = b;
                    d.a2_vals = cand;
                    custom_a2_ok = true;
                }
            }
        }
        if (!custom_a2_ok) {
            if (d.M2 == 2u) {
                d.a2_gamma = 1u;
                d.a2_basis = { kF4_W, 0u };
                d.a2_vals = { 1u, kF4_W2, 0u, 0u };
            } else if (d.M2 == 3u) {
                d.a2_gamma = 1u;
                d.a2_basis = { kF4_W, kF4_W2 };
                d.a2_vals = { 1u, kF4_W2, kF4_W, 0u };
            } else {
                d.a2_gamma = 1u;
                d.a2_basis = { kF4_W, 0x02u };
                d.a2_vals = { 1u, kF4_W2, 0x03u, static_cast<uint8_t>(kF4_W2 ^ 0x02u) };
            }
        }
        d.ctx_a2.init(d.a2_basis.data(), d.r2, d.a2_gamma);
        d.zero_a2_coset = -1;
        for (uint32_t c = 0; c < d.M_par; ++c) {
            d.a2_vals[c] = d.ctx_a2.points[c];
            if (d.a2_vals[c] == 0u) d.zero_a2_coset = static_cast<int>(c);
        }
        std::array<uint8_t, 4> lag_w{};
        for (uint32_t i = 0; i < d.M2; ++i) {
            uint8_t prod = 1u;
            for (uint32_t j = 0; j < d.M2; ++j) {
                if (i != j) prod = gf256_mul(prod, static_cast<uint8_t>(d.a2_vals[i] ^ d.a2_vals[j]));
            }
            lag_w[i] = gf256_inv(prod);
        }
        for (uint32_t i = 0; i < d.M2; ++i) {
            d.lagrange_rel[i] = gf256_div(lag_w[i], lag_w[0]);
        }
    }

    d.ctx_t1.init(d.t1_basis.data(), 7, d.t1_gamma);

    d.y0_star.resize(16384u);
    d.y_star_16.resize(16384u);
    d.x_tilde_a01.resize(16384u);
    d.tw_a01.resize(16384u);
    for (uint32_t m1 = 0; m1 < 128u; ++m1) {
        const uint8_t t1 = d.ctx_t1.points[m1];
        assert(gf256_trace(t1) == 1u);
        uint8_t a1_0 = 0, a1_1 = 0;
        const bool ok1 = gf256_solve_artin_schreier(static_cast<uint8_t>(t1 ^ d.alpha), a1_0, a1_1);
        assert(ok1);
        (void)ok1;
        d.a1_tilde_by_m1[m1] = a1_0;
        const uint8_t shift_rhs = static_cast<uint8_t>(gf256_mul(d.alpha, gf256_square(a1_0)) ^ d.beta_lo);

        for (uint32_t j = 0; j < 128u; ++j) {
            const uint32_t pos = (m1 << 7) | j;
            const uint8_t t0_base = gf256_mul(t1, d.y0_base[j]);
            const uint8_t tau0 = gf256_trace(static_cast<uint8_t>(t0_base ^ shift_rhs));
            const uint8_t y0s = static_cast<uint8_t>(d.y0_base[j] ^ tau0);
            const uint8_t t0 = gf256_mul(t1, y0s);
            uint8_t a0_0 = 0, a0_1 = 0;
            const bool ok0 = gf256_solve_artin_schreier(static_cast<uint8_t>(t0 ^ shift_rhs), a0_0, a0_1);
            assert(ok0);
            (void)ok0;

            d.y0_star[pos] = y0s;
            d.y_star_16[pos] = tower_pack(t0, t1);
            d.x_tilde_a01[pos] = tower_pack(a0_0, a1_0);
            d.tw_a01[pos] = make_tower_twiddle(d.x_tilde_a01[pos], d.alpha);

            const uint32_t xt = gf32_pack(d.x_tilde_a01[pos], 1u);
            const uint32_t ycheck = gf32_square(xt, d.alpha, d.beta) ^ xt;
            assert(gf32_hi(ycheck) == 0u && gf32_lo(ycheck) == d.y_star_16[pos]);
            (void)ycheck;
        }
    }

    d.code_slot_pos.assign(d.N, 0u);
    d.eval_points_gf32.assign(d.N, 0u);

    if (d.M2 == 1u) {
        const uint32_t hi_bm = next_pow2_u32((d.M + 127u) / 128u);
        const uint32_t hi_np = next_pow2_u32(hi_bm + (d.K + 127u) / 128u);
        const uint32_t lo_bm = next_pow2_u32((d.K + 127u) / 128u);
        const uint32_t lo_np = next_pow2_u32(lo_bm + (d.M + 127u) / 128u);
        const bool hi_ok = (hi_np <= 128u);
        const bool lo_ok = (lo_np <= 128u);

        if (opts.profile == Regime2ARateProfile::HighRate && hi_ok) {
            d.profile = Regime2ARateProfile::HighRate; d.blk_M1 = hi_bm; d.n_par_M1 = hi_np;
        } else if (opts.profile == Regime2ARateProfile::LowRate && lo_ok) {
            d.profile = Regime2ARateProfile::LowRate; d.blk_M1 = lo_bm; d.n_par_M1 = lo_np;
        } else if (opts.profile == Regime2ARateProfile::MidRateFull) {
            d.profile = Regime2ARateProfile::MidRateFull; d.n_par_M1 = next_pow2_u32((d.N + 127u) / 128u); d.blk_M1 = d.n_par_M1;
        } else if (d.M <= d.K && hi_ok) {
            d.profile = Regime2ARateProfile::HighRate; d.blk_M1 = hi_bm; d.n_par_M1 = hi_np;
        } else if (d.K < d.M && lo_ok) {
            d.profile = Regime2ARateProfile::LowRate; d.blk_M1 = lo_bm; d.n_par_M1 = lo_np;
        } else if (hi_ok) {
            d.profile = Regime2ARateProfile::HighRate; d.blk_M1 = hi_bm; d.n_par_M1 = hi_np;
        } else if (lo_ok) {
            d.profile = Regime2ARateProfile::LowRate; d.blk_M1 = lo_bm; d.n_par_M1 = lo_np;
        } else {
            d.profile = Regime2ARateProfile::MidRateFull; d.n_par_M1 = next_pow2_u32((d.N + 127u) / 128u); d.blk_M1 = d.n_par_M1;
        }

        d.blk_orbits1 = 128u * d.blk_M1;
        d.n_par_orbits1 = 128u * d.n_par_M1;
        d.num_blocks1 = d.n_par_M1 / d.blk_M1;
        d.blk_dim_M1 = static_cast<int>(std::countr_zero(d.blk_M1));
        d.n_dim_M1 = static_cast<int>(std::countr_zero(d.n_par_M1));
        d.total_parent_orbits = d.n_par_orbits1;
        d.pos_to_shard.assign(d.total_parent_orbits, -1);

        if (d.profile == Regime2ARateProfile::LowRate) {
            for (uint32_t j = 0; j < d.K; ++j) {
                d.code_slot_pos[j] = j;
                d.pos_to_shard[j] = static_cast<int32_t>(j);
            }
            for (uint32_t j = 0; j < d.M; ++j) {
                d.code_slot_pos[d.K + j] = d.blk_orbits1 + j;
                d.pos_to_shard[d.blk_orbits1 + j] = static_cast<int32_t>(d.K + j);
            }
        } else if (d.profile == Regime2ARateProfile::HighRate) {
            for (uint32_t j = 0; j < d.M; ++j) {
                d.code_slot_pos[d.K + j] = j;
                d.pos_to_shard[j] = static_cast<int32_t>(d.K + j);
            }
            for (uint32_t j = 0; j < d.K; ++j) {
                d.code_slot_pos[j] = d.blk_orbits1 + j;
                d.pos_to_shard[d.blk_orbits1 + j] = static_cast<int32_t>(j);
            }
        } else {
            for (uint32_t j = 0; j < d.N; ++j) {
                d.code_slot_pos[j] = j;
                d.pos_to_shard[j] = static_cast<int32_t>(j);
            }
        }
    } else {
        d.total_parent_orbits = d.M_par * 16384u;
        d.pos_to_shard.assign(d.total_parent_orbits, -1);

        d.m2_direct_high = false;
        d.m2_direct_low = false;

        const uint32_t cap_later = (d.M2 - 1u) * 16384u;
        const uint32_t req_blk0_K = (d.K > cap_later) ? (d.K - cap_later) : 0u;
        const uint32_t hi_bm1 = next_pow2_u32((d.M + 127u) / 128u);
        const bool can_high = (d.M <= 16384u) &&
            (req_blk0_K == 0u || (128u * hi_bm1 + req_blk0_K == 16384u && hi_bm1 < 128u));

        const uint32_t lo_bm2 = next_pow2_u32((d.K + 16383u) / 16384u);
        const bool can_low = (lo_bm2 < d.M_par) && (d.M <= (d.M2 - lo_bm2) * 16384u);

        if (opts.profile == Regime2ARateProfile::HighRate && can_high) {
            d.m2_direct_high = true;
        } else if (opts.profile == Regime2ARateProfile::LowRate && can_low) {
            d.m2_direct_low = true;
        } else if (opts.profile != Regime2ARateProfile::MidRateFull) {
            if (d.M <= d.K && can_high) d.m2_direct_high = true;
            else if (can_low) d.m2_direct_low = true;
            else if (can_high) d.m2_direct_high = true;
        }

        if (d.m2_direct_high) {
            d.profile = Regime2ARateProfile::HighRate;
            d.blk0_R = d.M;
            d.blk0_K = req_blk0_K;
            d.blk0_inner_M1 = (req_blk0_K == 0u) ? 128u : hi_bm1;
            uint32_t d_cnt = 0;
            for (uint32_t c = 1u; c < d.M2 && d_cnt < d.K; ++c) {
                for (uint32_t j = 0; j < 16384u && d_cnt < d.K; ++j) {
                    const uint32_t pos = (c << 14) | j;
                    d.code_slot_pos[d_cnt] = pos;
                    d.pos_to_shard[pos] = static_cast<int32_t>(d_cnt);
                    ++d_cnt;
                }
            }
            const uint32_t b0_data_start = 128u * d.blk0_inner_M1;
            for (uint32_t i = 0; i < d.blk0_K; ++i) {
                const uint32_t pos = b0_data_start + i;
                d.code_slot_pos[d_cnt] = pos;
                d.pos_to_shard[pos] = static_cast<int32_t>(d_cnt);
                ++d_cnt;
            }
            assert(d_cnt == d.K);
            for (uint32_t j = 0; j < d.M; ++j) {
                d.code_slot_pos[d.K + j] = j;
                d.pos_to_shard[j] = static_cast<int32_t>(d.K + j);
            }
        } else if (d.m2_direct_low) {
            d.profile = Regime2ARateProfile::LowRate;
            d.blk_M2 = lo_bm2;
            uint32_t d_cnt = 0;
            for (uint32_t c = 0; c < d.blk_M2 && d_cnt < d.K; ++c) {
                for (uint32_t j = 0; j < 16384u && d_cnt < d.K; ++j) {
                    const uint32_t pos = (c << 14) | j;
                    d.code_slot_pos[d_cnt] = pos;
                    d.pos_to_shard[pos] = static_cast<int32_t>(d_cnt);
                    ++d_cnt;
                }
            }
            uint32_t p_cnt = 0;
            for (uint32_t c = d.blk_M2; c < d.M2 && p_cnt < d.M; ++c) {
                for (uint32_t j = 0; j < 16384u && p_cnt < d.M; ++j) {
                    const uint32_t pos = (c << 14) | j;
                    d.code_slot_pos[d.K + p_cnt] = pos;
                    d.pos_to_shard[pos] = static_cast<int32_t>(d.K + p_cnt);
                    ++p_cnt;
                }
            }
            assert(d_cnt == d.K && p_cnt == d.M);
        } else {
            d.profile = Regime2ARateProfile::MidRateFull;
            uint32_t cnt = 0;
            for (uint32_t c = 0; c < d.M_par && cnt < d.N; ++c) {
                if (d.a2_vals[c] == 0u) continue;
                for (uint32_t j = 0; j < 16384u && cnt < d.N; ++j) {
                    const uint32_t pos = (c << 14) | j;
                    d.code_slot_pos[cnt] = pos;
                    d.pos_to_shard[pos] = static_cast<int32_t>(cnt);
                    ++cnt;
                }
            }
            assert(cnt == d.N);
        }
    }

    for (uint32_t s = 0; s < d.N; ++s) {
        const uint32_t pos = d.code_slot_pos[s];
        d.eval_points_gf32[s] = d.gf32_point(pos >> 14, pos & 16383u);
    }

    d.fwht_tab = get_fwht_gf16_table(d.alpha);
    d.max_team_threads = std::max<uint32_t>(1u, cfg_.num_threads);
    d.hw_num_ccds = (d.max_team_threads > 1u)
        ? static_cast<uint32_t>(std::max(1, discover_topology().num_ccds))
        : 1u;

    // Pre-cache fallback encode plan so MidRateFull encode pays 0 locator cost!
    if (!d.has_direct_encode()) {
        std::vector<uint8_t> enc_mask(d.N, 0u);
        for (uint32_t i = d.K; i < d.N; ++i) enc_mask[i] = 1u;
        d.cached_enc_plan = create_decode_plan(enc_mask.data());
    }
}

Regime2AVariant4BCodec::~Regime2AVariant4BCodec() = default;

const char* Regime2AVariant4BCodec::name() const noexcept {
    return impl_->point_evaluated ? "Regime2A_Variant4B_Deg4_Eval"
                                  : "Regime2A_Variant4B_Deg4_Rem";
}

bool Regime2AVariant4BCodec::is_point_evaluated() const noexcept { return impl_->point_evaluated; }
uint8_t Regime2AVariant4BCodec::alpha() const noexcept { return impl_->alpha; }
uint16_t Regime2AVariant4BCodec::beta() const noexcept { return impl_->beta; }
uint32_t Regime2AVariant4BCodec::num_a2_blocks() const noexcept { return impl_->M2; }
Regime2ARateProfile Regime2AVariant4BCodec::active_profile() const noexcept { return impl_->profile; }
const std::vector<uint32_t>& Regime2AVariant4BCodec::eval_points_gf32() const noexcept { return impl_->eval_points_gf32; }

size_t Regime2AVariant4BCodec::workspace_bytes(size_t shard_bytes) const noexcept {
    const auto& d = *impl_;
    const size_t fb_sz = d.encode_fallback_ws_bytes();
    const size_t loc_sz = align64_sz(d.locator_ws_bytes());
    const size_t prefix_sz = fb_sz + loc_sz;
    if (shard_bytes == 0u) return 0u;
    const ParallelStrategy strat = cfg_.parallel_strategy;
    const size_t num_128_stripes = std::max<size_t>(1u, ceil_div_sz(shard_bytes, 128u));
    const uint32_t hw_ccds = d.hw_num_ccds;
    uint32_t num_slots = 1u;
    uint32_t team_sz = 1u;
    if (strat == ParallelStrategy::ShardChunkParallel) {
        if (d.M2 > 1u) {
            num_slots = std::max<uint32_t>(1u, std::min<uint32_t>(d.max_team_threads, hw_ccds));
            team_sz = std::max<uint32_t>(1u, static_cast<uint32_t>(ceil_div_sz(d.max_team_threads, num_slots)));
        } else {
            num_slots = static_cast<uint32_t>(std::min<size_t>(d.max_team_threads, num_128_stripes));
            team_sz = 1u;
        }
    } else if (strat == ParallelStrategy::ButterflyParallel) {
        num_slots = 1u;
        team_sz = d.max_team_threads;
    } else if (strat == ParallelStrategy::Hybrid2DCCD) {
        num_slots = std::max<uint32_t>(1u, std::min<uint32_t>(d.max_team_threads, hw_ccds));
        team_sz = std::max<uint32_t>(1u, static_cast<uint32_t>(ceil_div_sz(d.max_team_threads, num_slots)));
    }
    const size_t p_tile = d.choose_plane_tile(shard_bytes, strat, num_slots);
    const size_t min_single_raw = d.slot_ws_bytes(32u, 1u);
    const size_t slot_raw = d.slot_ws_bytes(p_tile, team_sz);
    size_t min_single = 0u, slot_aligned = 0u, strat_bytes = 0u, total = 0u;
    if (min_single_raw == kWorkspaceOverflow || slot_raw == kWorkspaceOverflow ||
        !checked_align64_sz(min_single_raw, min_single) ||
        !checked_align64_sz(slot_raw, slot_aligned) ||
        !checked_mul_sz(static_cast<size_t>(num_slots), slot_aligned, strat_bytes) ||
        !checked_add_sz(prefix_sz, std::max(min_single, strat_bytes), total)) {
        return kWorkspaceOverflow;
    }
    return total;
}

Regime2AVariant4BCodec::DecodePlan Regime2AVariant4BCodec::create_decode_plan(const uint8_t* erased_mask) const {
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
    p->is_m2 = (d.M2 > 1u);

    if (erased_cnt == 0u ||
        (erased_data_cnt == 0u && d.has_direct_encode()) ||
        d.detect_single_block_erasure(erased_mask, erased_cnt, erased_data_cnt) != 0u) {
        return DecodePlan{std::move(p)};
    }

    std::vector<uint8_t> loc_ws(align64_sz(d.locator_ws_bytes()) + 64u, 0u);
    uint8_t* aligned_ws = reinterpret_cast<uint8_t*>(
        (reinterpret_cast<uintptr_t>(loc_ws.data()) + 63u) & ~uintptr_t(63u));

    if (d.M2 == 1u) {
        Impl::M1Locator loc1{};
        d.prepare_m1_locator(erased_mask, DecodeMode::RecoverAllErased, aligned_ws, loc1);
        p->m1_lam.assign(loc1.lam, loc1.lam + d.n_par_orbits1);
        p->m1_lam_d_inv.assign(loc1.lam_d_inv, loc1.lam_d_inv + d.n_par_orbits1);
        p->m1_is_erased.assign(loc1.is_erased, loc1.is_erased + d.n_par_orbits1);
        p->m1_is_virt.assign(loc1.is_virt, loc1.is_virt + d.n_par_orbits1);
        p->m1_coset_erased_all = loc1.coset_erased_all;
        p->m1_coset_erased_data = loc1.coset_erased_data;
        p->m1_coset_surv_virt = loc1.coset_surv_virt;
    } else {
        Impl::M2Locator loc2{};
        d.prepare_m2_locator(erased_mask, DecodeMode::RecoverAllErased, aligned_ws, loc2,
                             p->m2_coset_req_all, p->m2_coset_req_data,
                             &p->m2_inner_req_all, &p->m2_inner_req_data);
        p->m2_lam.assign(loc2.lam, loc2.lam + d.total_parent_orbits);
        p->m2_lam_d_inv.assign(loc2.lam_d_inv, loc2.lam_d_inv + d.total_parent_orbits);
        p->m2_is_erased.assign(loc2.is_erased, loc2.is_erased + d.total_parent_orbits);
        for (int c = 0; c < 4; ++c) p->m2_coset_has_surv[c] = loc2.coset_has_surviving[c];
    }

    return DecodePlan{std::move(p)};
}

CodecStatus Regime2AVariant4BCodec::encode(const uint8_t* const* data_shards,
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

    if (!d.has_direct_encode()) {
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

ShardECWireDescriptor Regime2AVariant4BCodec::describe_shard_ec() const noexcept {
    const auto& d = *impl_;
    ShardECWireDescriptor desc{};
    desc.family = ShardECFamily::FafftVerifyOnly;
    desc.supports_verify = (d.M > 0u);
    desc.supports_correct = false;
    desc.field_bits = 32u;
    desc.sym_bytes = 4u;
    desc.packet_bytes = 128u;
    desc.planar_altmap = d.wire_is_planar;
    desc.tower_alpha = d.alpha;
    desc.tower_beta = d.beta;
    desc.K = d.K;
    desc.R = d.M;
    desc.N = d.N;
    desc.max_threads = d.max_team_threads;
    desc.hw_ccds = d.hw_num_ccds;
    return desc;
}

CodecStatus Regime2AVariant4BCodec::verify_fused(const void* const* original_data,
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

    const uint32_t isa_tier = sec_isa_tier_from_r2a_name_4b(d.kt ? d.kt->isa_name : nullptr);
    const auto& sec = shard_ec::get_shard_ec_kernels(isa_tier);
    std::atomic<uint32_t> mismatch{0u};
    const V4bVerifyCtx vctx{&sec, &mismatch};

    const size_t v_tile_cap = compute_verify_tile_cap(
        static_cast<size_t>(d.M), size_t{128u}, static_cast<size_t>(d.M));

    if (!d.has_direct_encode()) {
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
        Impl::M1Locator loc1{};
        Impl::M2Locator loc2{};
        if (d.M2 == 1u) {
            loc1.lam = p.m1_lam.data();
            loc1.lam_d_inv = p.m1_lam_d_inv.data();
            loc1.is_erased = p.m1_is_erased.data();
            loc1.is_virt = p.m1_is_virt.data();
            loc1.coset_erased_all = p.m1_coset_erased_all;
            loc1.coset_erased_data = p.m1_coset_erased_data;
            loc1.coset_surv_virt = p.m1_coset_surv_virt;
            loc1.has_erased_data = false;
            loc1.need_parity_reencode = true;
        } else {
            loc2.lam = p.m2_lam.data();
            loc2.lam_d_inv = p.m2_lam_d_inv.data();
            loc2.is_erased = p.m2_is_erased.data();
            for (int c = 0; c < 4; ++c) {
                loc2.coset_has_surviving[c] = p.m2_coset_has_surv[c];
                loc2.coset_has_requested[c] = p.m2_coset_req_all[c];
            }
            loc2.inner_req = p.m2_inner_req_all;
        }
        for (size_t base = 0u; base < shard_bytes; ) {
            if (mismatch.load(std::memory_order_acquire) != 0u) break;
            const size_t cur_slice = std::min(v_tile_cap, shard_bytes - base);
            const CodecStatus st = d.dispatch_decode(
                all_shards, mask, loc1, loc2, cur_slice, workspace, pool, cfg_.parallel_strategy,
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
            V4bPtrSlice{nullptr, original_data}, nullptr, recovery_data, cur_slice, workspace, pool,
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

CodecStatus Regime2AVariant4BCodec::decode_with_plan(const DecodePlan& plan,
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

    if (erased_data_cnt == 0u && d.has_direct_encode()) {
        return d.dispatch_direct_encode(const_cast<const uint8_t* const*>(shards), shards + d.K,
                                        shard_bytes, workspace, pool, cfg_.parallel_strategy,
                                        erased_mask + d.K);
    }

    if (const uint32_t target_blk = d.detect_single_block_erasure(erased_mask, erased_cnt, erased_data_cnt);
        target_blk != 0u) {
        return d.dispatch_single_blk_recover(shards, erased_mask, target_blk, shard_bytes,
                                             workspace, pool, cfg_.parallel_strategy);
    }

    const auto& p = *plan.data;
    Impl::M1Locator loc1{};
    Impl::M2Locator loc2{};
    if (d.M2 == 1u) {
        loc1.lam = p.m1_lam.data();
        loc1.lam_d_inv = p.m1_lam_d_inv.data();
        loc1.is_erased = p.m1_is_erased.data();
        loc1.is_virt = p.m1_is_virt.data();
        loc1.coset_erased_all = p.m1_coset_erased_all;
        loc1.coset_erased_data = p.m1_coset_erased_data;
        loc1.coset_surv_virt = p.m1_coset_surv_virt;
        loc1.has_erased_data = (erased_data_cnt > 0u);
        loc1.need_parity_reencode = (mode == DecodeMode::RecoverAllErased) && (erased_cnt > erased_data_cnt);
    } else {
        loc2.lam = p.m2_lam.data();
        loc2.lam_d_inv = p.m2_lam_d_inv.data();
        loc2.is_erased = p.m2_is_erased.data();
        for (int c = 0; c < 4; ++c) {
            loc2.coset_has_surviving[c] = p.m2_coset_has_surv[c];
            loc2.coset_has_requested[c] = (mode == DecodeMode::RecoverAllErased)
                ? p.m2_coset_req_all[c] : p.m2_coset_req_data[c];
            loc2.inner_req[static_cast<size_t>(c)] = (mode == DecodeMode::RecoverAllErased)
                ? p.m2_inner_req_all[static_cast<size_t>(c)] : p.m2_inner_req_data[static_cast<size_t>(c)];
        }
    }

    return d.dispatch_decode(shards, erased_mask, loc1, loc2, shard_bytes, workspace, pool,
                             cfg_.parallel_strategy, mode);
}

CodecStatus Regime2AVariant4BCodec::decode(uint8_t* const* shards,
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

    if (erased_data_cnt == 0u && d.has_direct_encode()) {
        return d.dispatch_direct_encode(const_cast<const uint8_t* const*>(shards), shards + d.K,
                                        shard_bytes, workspace, pool, cfg_.parallel_strategy,
                                        erased_mask + d.K);
    }

    if (const uint32_t target_blk = d.detect_single_block_erasure(erased_mask, erased_cnt, erased_data_cnt);
        target_blk != 0u) {
        return d.dispatch_single_blk_recover(shards, erased_mask, target_blk, shard_bytes,
                                             workspace, pool, cfg_.parallel_strategy);
    }

    const size_t fb_off = d.encode_fallback_ws_bytes();
    uint8_t* loc_ws = workspace.data() + fb_off;

    Impl::M1Locator loc1{};
    Impl::M2Locator loc2{};
    if (d.M2 == 1u) d.prepare_m1_locator(erased_mask, mode, loc_ws, loc1);
    else d.prepare_m2_locator(erased_mask, mode, loc_ws, loc2);

    return d.dispatch_decode(shards, erased_mask, loc1, loc2, shard_bytes, workspace, pool,
                             cfg_.parallel_strategy, mode);
}

}  // namespace fafft
