#pragma once

// CHEETAH_1.1 Pillar 2: Exact Generator Column Evaluation G[0..R, i] Across All 7 Engine Families
//   - Zero <bit> includes (zero -O0 weak COMDAT symbols) and zero BMI1 tzcnt emission.
//   - Plan-cached g_col_major for all GF(2^8) plans (K * R <= 16,384 B, 0 ns per-call setup)
//     and small Direct Cauchy GF(2^16) (2 * K * R <= 65,536 B).
//   - Rolling dyadic-coset suffix-product stepper (O(t_tree^2 + R), <= 2 amortized muls/row)
//     paired with 64-way Montgomery batch_inv for PhiLCH16 & PhiLCH32 up to N = 16,777,216.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "core/codec_api.hpp"
#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"

namespace cheetah_core::parity_update {

namespace detail_gen {

inline constexpr std::array<uint8_t, 32> kPuDeBruijn32 = []() constexpr {
    std::array<uint8_t, 32> t{};
    for (uint32_t k = 0u; k < 32u; ++k) {
        t[((uint32_t{1u} << k) * 0x077CB531u) >> 27u] = static_cast<uint8_t>(k);
    }
    return t;
}();

// Pure-GPR trailing-zero count for nonzero x (immune to Clang InstCombine -> tzcnt in SSE2 TUs).
inline uint32_t pu_ctz32(uint32_t x) noexcept {
    uint32_t lsb = x & (0u - x);
#if defined(__clang__)
    __asm__("" : "+r"(lsb));
#endif
    return kPuDeBruijn32[(lsb * 0x077CB531u) >> 27u];
}

inline constexpr uint32_t pu_log2_pow2(uint32_t v) noexcept {
    uint32_t r = 0u;
    while ((v >> (r + 1u)) != 0u) {
        ++r;
    }
    return r;
}

struct PuGF8Tables {
    std::array<uint8_t, 256> cb8_fwd{};
    std::array<uint8_t, 256> exp_g{};

    constexpr PuGF8Tables() noexcept {
        for (uint32_t idx = 0u; idx < 256u; ++idx) {
            uint8_t v = 0u;
            for (uint32_t b = 0u; b < 8u; ++b) {
                if ((idx >> b) & 1u) v ^= kCantor8[b];
            }
            cb8_fwd[idx] = v;
        }
        uint8_t cur = 1u;
        for (uint32_t j = 0u; j < 255u; ++j) {
            exp_g[j] = cur;
            cur = gf256_mul(cur, kGF256Generator);
        }
        exp_g[255] = 1u;
    }
};

inline constexpr PuGF8Tables kPuGF8{};

inline uint32_t pu_cantor_point(uint8_t bits, uint32_t idx) noexcept {
    uint32_t p = kPuGF8.cb8_fwd[idx & 0xFFu];
    if (bits >= 16u) {
        p |= static_cast<uint32_t>(kPuGF8.cb8_fwd[(idx >> 8u) & 0xFFu]) << 8u;
    }
    if (bits >= 32u) {
        p |= static_cast<uint32_t>(kPuGF8.cb8_fwd[(idx >> 16u) & 0xFFu]) << 16u;
    }
    return p;
}

struct PuFieldOps {
    uint8_t  bits = 8u;
    uint8_t  alpha = kDefaultTowerAlpha;
    uint16_t beta = 0x2000u;

    static constexpr PuFieldOps make(uint8_t field_bits,
                                     uint8_t tower_alpha,
                                     uint16_t tower_beta) noexcept {
        return PuFieldOps{field_bits, tower_alpha, tower_beta};
    }

    inline uint32_t mul(uint32_t a, uint32_t b) const noexcept {
        if (a == 0u || b == 0u) return 0u;
        if (a == 1u) return b;
        if (b == 1u) return a;
        if (bits == 8u) return gf256_mul(static_cast<uint8_t>(a), static_cast<uint8_t>(b));
        if (bits == 16u) return tower_mul(static_cast<uint16_t>(a), static_cast<uint16_t>(b), alpha);
        return tower32_mul(a, b, alpha, beta);
    }

    inline uint32_t sq(uint32_t a) const noexcept {
        if (a <= 1u) return a;
        if (bits == 8u) return gf256_square(static_cast<uint8_t>(a));
        if (bits == 16u) return tower_square(static_cast<uint16_t>(a), alpha);
        return tower32_square(a, alpha, beta);
    }

    inline uint32_t inv(uint32_t a) const noexcept {
        if (a <= 1u) return a;
        if (bits == 8u) return gf256_inv(static_cast<uint8_t>(a));
        if (bits == 16u) return tower_inv(static_cast<uint16_t>(a), alpha);
        return tower32_inv(a, alpha, beta);
    }

    inline uint32_t div(uint32_t a, uint32_t b) const noexcept {
        if (a == 0u || b == 0u) return 0u;
        if (b == 1u) return a;
        return mul(a, inv(b));
    }

    // 64-way Montgomery batch inversion (1 field inversion + 3*n multiplies, 0 heap allocs).
    void batch_inv(const uint32_t* vals,
                   uint32_t* out,
                   uint32_t* scratch,
                   uint32_t n) const noexcept {
        if (n == 0u) return;
        if (bits == 8u) {
            for (uint32_t i = 0u; i < n; ++i) {
                out[i] = gf256_inv(static_cast<uint8_t>(vals[i]));
            }
            return;
        }
        if (bits == 16u) {
            uint16_t acc = 1u;
            for (uint32_t i = 0u; i < n; ++i) {
                scratch[i] = acc;
                const uint16_t v = static_cast<uint16_t>(vals[i]);
                if (v != 0u) acc = tower_mul(acc, v, alpha);
            }
            uint16_t inv_acc = tower_inv(acc, alpha);
            for (uint32_t i = n; i > 0u; --i) {
                const uint32_t idx = i - 1u;
                const uint16_t v = static_cast<uint16_t>(vals[idx]);
                if (v == 0u) {
                    out[idx] = 0u;
                } else {
                    out[idx] = tower_mul(inv_acc, static_cast<uint16_t>(scratch[idx]), alpha);
                    inv_acc = tower_mul(inv_acc, v, alpha);
                }
            }
            return;
        }
        uint32_t acc = 1u;
        for (uint32_t i = 0u; i < n; ++i) {
            scratch[i] = acc;
            const uint32_t v = vals[i];
            if (v != 0u) acc = tower32_mul(acc, v, alpha, beta);
        }
        uint32_t inv_acc = tower32_inv(acc, alpha, beta);
        for (uint32_t i = n; i > 0u; --i) {
            const uint32_t idx = i - 1u;
            const uint32_t v = vals[idx];
            if (v == 0u) {
                out[idx] = 0u;
            } else {
                out[idx] = tower32_mul(inv_acc, scratch[idx], alpha, beta);
                inv_acc = tower32_mul(inv_acc, v, alpha, beta);
            }
        }
    }
};

inline uint32_t pu_eval_cantor_s_k(const PuFieldOps& f, uint32_t k, uint32_t x) noexcept {
    uint32_t y = x;
    for (uint32_t j = 0u; j < k; ++j) {
        y = f.sq(y) ^ y;
    }
    return y;
}

struct PuDyadicCoset {
    uint32_t base = 0u;
    uint8_t  k = 0u;
};

// Decomposes [lo, T) (where T <= 2^24 is a power of 2) into <= 24 aligned dyadic cosets
// ordered by strictly ascending k (k_0 < k_1 < ... < k_{count-1}).
struct PuDyadicInterval {
    std::array<PuDyadicCoset, 26> cosets{};
    uint32_t count = 0u;

    static PuDyadicInterval decompose_to_pow2(uint32_t lo, uint32_t hi_pow2) noexcept {
        PuDyadicInterval di{};
        uint32_t cur = lo;
        while (cur < hi_pow2 && di.count < di.cosets.size()) {
            const uint32_t rem = hi_pow2 - cur;
            uint8_t k = 0u;
            while (k < 24u) {
                const uint32_t next_sz = uint32_t{1u} << (k + 1u);
                if (next_sz > rem || (cur & (next_sz - 1u)) != 0u) break;
                ++k;
            }
            di.cosets[di.count++] = PuDyadicCoset{cur, k};
            cur += (uint32_t{1u} << k);
        }
        for (uint32_t i = 1u; i < di.count; ++i) {
            const PuDyadicCoset key = di.cosets[i];
            uint32_t j = i;
            while (j > 0u && di.cosets[j - 1u].k > key.k) {
                di.cosets[j] = di.cosets[j - 1u];
                --j;
            }
            di.cosets[j] = key;
        }
        return di;
    }

    uint32_t eval_cantor(const PuFieldOps& f, uint32_t x_coord, bool deriv_at_root) const noexcept {
        const uint32_t x_pt = pu_cantor_point(f.bits, x_coord);
        uint32_t acc = 1u;
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t base = cosets[i].base;
            const uint32_t k = cosets[i].k;
            const uint32_t sz = uint32_t{1u} << k;
            if (deriv_at_root && x_coord >= base && x_coord < base + sz) {
                continue;
            }
            const uint32_t diff = x_pt ^ pu_cantor_point(f.bits, base);
            acc = f.mul(acc, pu_eval_cantor_s_k(f, k, diff));
        }
        return acc;
    }
};

// Rolling dyadic-coset evaluator in O(t_tree^2 + R) (<= 2 amortized XORs + <= 2 muls/row!).
struct PuRollingDyadicStepper {
    PuDyadicInterval di{};
    uint32_t dim_bits = 0u;
    uint32_t cur_x = 0u;
    bool     initialized = false;
    bool     suffix_valid = false;
    uint32_t step_xor[26][24]{};
    uint32_t cur_val[26]{};
    uint32_t suffix_prod[27]{};

    void init_tables(const PuFieldOps& f,
                     const PuDyadicInterval& interval,
                     uint32_t max_coord_bits) noexcept {
        di = interval;
        dim_bits = (max_coord_bits <= 24u) ? max_coord_bits : 24u;
        initialized = false;
        suffix_valid = false;

        uint32_t sk_basis[25][24]{};
        for (uint32_t b = 0u; b < dim_bits; ++b) {
            uint32_t y = pu_cantor_point(f.bits, uint32_t{1u} << b);
            sk_basis[0][b] = y;
            for (uint32_t k = 1u; k <= b; ++k) {
                y = f.sq(y) ^ y;
                sk_basis[k][b] = y;
            }
        }

        for (uint32_t a = 0u; a < di.count; ++a) {
            const uint32_t k = di.cosets[a].k;
            uint32_t pref = 0u;
            for (uint32_t b = 0u; b < dim_bits; ++b) {
                if (b >= k) {
                    pref ^= sk_basis[k][b];
                    step_xor[a][b] = pref;
                } else {
                    step_xor[a][b] = 0u;
                }
            }
        }
    }

    void seek_vals(const PuFieldOps& f, uint32_t x) noexcept {
        if (!initialized) {
            const uint32_t x_pt = pu_cantor_point(f.bits, x);
            for (uint32_t a = 0u; a < di.count; ++a) {
                const uint32_t diff = x_pt ^ pu_cantor_point(f.bits, di.cosets[a].base);
                cur_val[a] = pu_eval_cantor_s_k(f, di.cosets[a].k, diff);
            }
            cur_x = x;
            initialized = true;
            suffix_valid = false;
            return;
        }
        uint32_t diff = x ^ cur_x;
        if (diff == 0u) return;
        if (x == cur_x + 1u && x != 0u) {
            const uint32_t t = pu_ctz32(x);
            if (t < dim_bits) {
                uint32_t changed_cnt = 0u;
                for (uint32_t a = 0u; a < di.count; ++a) {
                    if (di.cosets[a].k > t) break;
                    cur_val[a] ^= step_xor[a][t];
                    changed_cnt = a + 1u;
                }
                cur_x = x;
                if (suffix_valid) {
                    for (uint32_t idx = changed_cnt; idx > 0u; --idx) {
                        const uint32_t a = idx - 1u;
                        suffix_prod[a] = f.mul(cur_val[a], suffix_prod[a + 1u]);
                    }
                }
                return;
            }
        }
        uint32_t max_changed = 0u;
        while (diff != 0u) {
            const uint32_t b = pu_ctz32(diff);
            diff &= (diff - 1u);
            if (b < dim_bits) {
                for (uint32_t a = 0u; a < di.count; ++a) {
                    const uint32_t k = di.cosets[a].k;
                    if (k > b) break;
                    const uint32_t d_ab = step_xor[a][b] ^ ((b > k) ? step_xor[a][b - 1u] : 0u);
                    cur_val[a] ^= d_ab;
                    if (a + 1u > max_changed) max_changed = a + 1u;
                }
            }
        }
        cur_x = x;
        if (suffix_valid) {
            for (uint32_t idx = max_changed; idx > 0u; --idx) {
                const uint32_t a = idx - 1u;
                suffix_prod[a] = f.mul(cur_val[a], suffix_prod[a + 1u]);
            }
        }
    }

    uint32_t eval_at(const PuFieldOps& f, uint32_t x) noexcept {
        if (di.count == 0u) return 1u;
        seek_vals(f, x);
        if (!suffix_valid) {
            suffix_prod[di.count] = 1u;
            for (uint32_t idx = di.count; idx > 0u; --idx) {
                const uint32_t a = idx - 1u;
                suffix_prod[a] = f.mul(cur_val[a], suffix_prod[a + 1u]);
            }
            suffix_valid = true;
        }
        return suffix_prod[0];
    }

    uint32_t eval_deriv_at(const PuFieldOps& f, uint32_t x) noexcept {
        if (di.count == 0u) return 1u;
        seek_vals(f, x);
        suffix_valid = false;
        uint32_t acc = 1u;
        for (uint32_t a = 0u; a < di.count; ++a) {
            const uint32_t base = di.cosets[a].base;
            const uint32_t sz = uint32_t{1u} << di.cosets[a].k;
            if (x >= base && x < base + sz) continue;
            acc = f.mul(acc, cur_val[a]);
        }
        return acc;
    }
};

struct PuGeneratorModel {
    ShardECWireDescriptor desc{};
    PuFieldOps f{};
    uint32_t K = 0u;
    uint32_t R = 0u;
    uint32_t T = 1u;
    uint32_t t_dim = 0u;
    uint32_t n_par = 1u;
    uint32_t n_dim = 0u;
    bool     is_direct = false;

    void init(const ShardECWireDescriptor& d) noexcept {
        desc = d;
        f = PuFieldOps::make(d.field_bits, d.tower_alpha, d.tower_beta);
        K = d.K;
        R = d.R;
        is_direct = (d.family == ShardECFamily::DirectGF8 || d.family == ShardECFamily::DirectGF16);
        if (is_direct) {
            T = 1u;
            t_dim = 0u;
            n_par = (d.N > 0u) ? d.N : 1u;
            n_dim = 0u;
        } else {
            T = (d.T > 0u) ? d.T : 1u;
            t_dim = pu_log2_pow2(T);
            n_par = (d.n_par >= T) ? d.n_par : T;
            n_dim = pu_log2_pow2(n_par);
        }
    }

    inline uint32_t data_coord(uint32_t j) const noexcept {
        if (!desc.is_highrate) return j;
        if (!desc.has_spillover || j < desc.bulk_k) return T + j;
        return R + (j - desc.bulk_k);
    }

    inline uint32_t parity_coord(uint32_t r) const noexcept {
        if (desc.is_highrate) return r;
        if (!desc.has_spillover || r < desc.bulk_r) return T + r;
        return K + (r - desc.bulk_r);
    }

    inline uint32_t alpha_data(uint32_t j) const noexcept {
        return pu_cantor_point(f.bits, data_coord(j));
    }

    inline uint32_t alpha_parity(uint32_t r) const noexcept {
        return pu_cantor_point(f.bits, parity_coord(r));
    }

    inline bool has_plan_mini_tables() const noexcept {
        if (!desc.use_minilch) return false;
        if (f.bits == 8u) return desc.spill_mini_lam_surv_8 && desc.spill_mini_inv_lam_d_8;
        if (f.bits == 16u) {
            return (desc.spill_mini_lam_surv_16 && desc.spill_mini_inv_lam_d_16) ||
                   (desc.spill_mini_lam_surv_16_tw && desc.spill_mini_inv_lam_d_16_tw);
        }
        return desc.spill_mini_lam_surv_32 && desc.spill_mini_inv_lam_d_32;
    }

    inline uint32_t mini_inv_lam_d_at(uint32_t idx) const noexcept {
        if (f.bits == 8u && desc.spill_mini_inv_lam_d_8) {
            return desc.spill_mini_inv_lam_d_8[idx];
        }
        if (f.bits == 16u) {
            if (desc.spill_mini_inv_lam_d_16) return desc.spill_mini_inv_lam_d_16[idx];
            if (desc.spill_mini_inv_lam_d_16_tw) {
                const TowerTwiddle& tw = desc.spill_mini_inv_lam_d_16_tw[idx];
                return tower_pack(tw.k0, static_cast<uint8_t>(tw.k0 ^ tw.k2));
            }
        }
        if (f.bits == 32u && desc.spill_mini_inv_lam_d_32) {
            return desc.spill_mini_inv_lam_d_32[idx];
        }
        return 0u;
    }

    inline uint32_t mini_lam_surv_at(uint32_t idx) const noexcept {
        if (f.bits == 8u && desc.spill_mini_lam_surv_8) {
            return desc.spill_mini_lam_surv_8[idx];
        }
        if (f.bits == 16u) {
            if (desc.spill_mini_lam_surv_16) return desc.spill_mini_lam_surv_16[idx];
            if (desc.spill_mini_lam_surv_16_tw) {
                const TowerTwiddle& tw = desc.spill_mini_lam_surv_16_tw[idx];
                return tower_pack(tw.k0, static_cast<uint8_t>(tw.k0 ^ tw.k2));
            }
        }
        if (f.bits == 32u && desc.spill_mini_lam_surv_32) {
            return desc.spill_mini_lam_surv_32[idx];
        }
        return 0u;
    }

    inline uint32_t direct_entry(uint32_t r, uint32_t d) const noexcept {
        if (desc.is_raid5) return 1u;
        if (desc.is_raid6) {
            if (r == 0u) return 1u;
            return desc.raid6_q_coefs_8 ? desc.raid6_q_coefs_8[d] : kPuGF8.exp_g[d];
        }
        if (f.bits == 8u && desc.direct_parity_mat_8) {
            return desc.direct_parity_mat_8[static_cast<size_t>(r) * K + d];
        }
        if (f.bits == 16u && desc.direct_parity_mat_16) {
            return desc.direct_parity_mat_16[static_cast<size_t>(r) * K + d];
        }
        const uint32_t xr = K + r;
        const uint32_t num = f.mul(f.div(xr, K), K ^ d);
        return f.div(num, xr ^ d);
    }

    void prepare_lch_targets(const PuDyadicInterval& qd_di,
                             const uint32_t* u_indices,
                             uint32_t u_cnt,
                             uint32_t* out_ad,
                             uint32_t* out_tf) const noexcept {
        const bool have_mini = has_plan_mini_tables();
        for (uint32_t u = 0u; u < u_cnt; ++u) {
            const uint32_t d = u_indices[u];
            const uint32_t ad = alpha_data(d);
            out_ad[u] = ad;
            if (!desc.has_spillover) {
                if (desc.is_highrate) {
                    const uint32_t blk = data_coord(d) >> t_dim;
                    out_tf[u] = pu_eval_cantor_s_k(
                        f, t_dim, pu_cantor_point(f.bits, blk << t_dim));
                } else {
                    out_tf[u] = 1u;
                }
            } else if (desc.is_highrate) {
                const uint32_t cd = data_coord(d);
                if (cd < T) {
                    out_tf[u] = have_mini ? mini_lam_surv_at(cd - R)
                                          : f.inv(qd_di.eval_cantor(f, cd, true));
                } else {
                    const uint32_t qd_d = qd_di.eval_cantor(f, cd, false);
                    out_tf[u] = f.div(pu_eval_cantor_s_k(f, t_dim, ad), qd_d);
                }
            } else {
                out_tf[u] = have_mini ? mini_lam_surv_at(d)
                                      : qd_di.eval_cantor(f, d, false);
            }
        }
    }
};

// Scratch state for streaming B-row panels across r in [0, R) (sizeof <= 6,400 B <= 8,192 B).
struct PuPanelStepperState {
    PuRollingDyadicStepper stepper{};
    uint32_t target_ad[32]{};
    uint32_t target_tf[32]{};
    uint32_t orig_indices[32]{};
    uint32_t u_cnt = 0u;
    uint32_t cached_blk = 0xFFFFFFFFu;
    uint32_t cached_st_val = 1u;
    uint32_t inv_K = 1u;

    CHEETAH_NOINLINE void prepare(const PuGeneratorModel& m,
                 const uint32_t* indices,
                 uint32_t cnt) noexcept {
        u_cnt = cnt;
        for (uint32_t u = 0u; u < cnt; ++u) orig_indices[u] = indices[u];
        cached_blk = 0xFFFFFFFFu;
        cached_st_val = 1u;
        if (m.is_direct) {
            if (!m.desc.is_raid5 && !m.desc.is_raid6 &&
                !(m.f.bits == 8u && m.desc.direct_parity_mat_8) &&
                !(m.f.bits == 16u && m.desc.direct_parity_mat_16)) {
                inv_K = m.f.inv(m.K);
            }
            return;
        }
        PuDyadicInterval qd_di{};
        if (m.desc.has_spillover) {
            const uint32_t qd_lo = m.desc.is_highrate ? m.R : m.K;
            qd_di = PuDyadicInterval::decompose_to_pow2(qd_lo, m.T);
            if (!m.desc.is_highrate || !m.has_plan_mini_tables()) {
                stepper.init_tables(m.f, qd_di, (m.n_dim > 0u) ? m.n_dim : 24u);
            }
        }
        m.prepare_lch_targets(qd_di, indices, cnt, target_ad, target_tf);
    }

    // Fills row-major out_panel[r_local * u_cnt + u] for r in [r_lo, r_lo + row_cnt).
    CHEETAH_NOINLINE void fill_panel(const PuGeneratorModel& m,
                    uint32_t r_lo,
                    uint32_t row_cnt,
                    const uint8_t* col_cache,
                    size_t col_cache_bytes,
                    uint32_t* out_panel) noexcept {
        if (row_cnt == 0u || u_cnt == 0u) return;

        if (m.desc.is_raid5) {
            const size_t total = static_cast<size_t>(row_cnt) * u_cnt;
            for (size_t i = 0u; i < total; ++i) out_panel[i] = 1u;
            return;
        }

        if (m.f.bits == 8u && col_cache != nullptr &&
            col_cache_bytes == static_cast<size_t>(m.K) * m.R) {
            for (uint32_t u = 0u; u < u_cnt; ++u) {
                const uint8_t* col =
                    col_cache + static_cast<size_t>(orig_indices[u]) * m.R + r_lo;
                for (uint32_t rl = 0u; rl < row_cnt; ++rl) {
                    out_panel[static_cast<size_t>(rl) * u_cnt + u] = col[rl];
                }
            }
            return;
        }

        if (m.f.bits == 16u && col_cache != nullptr &&
            col_cache_bytes == size_t{2u} * m.K * m.R) {
            for (uint32_t u = 0u; u < u_cnt; ++u) {
                const uint8_t* col =
                    col_cache + (static_cast<size_t>(orig_indices[u]) * m.R + r_lo) * 2u;
                for (uint32_t rl = 0u; rl < row_cnt; ++rl) {
                    uint16_t v = 0u;
                    std::memcpy(&v, col + static_cast<size_t>(rl) * 2u, 2u);
                    out_panel[static_cast<size_t>(rl) * u_cnt + u] = v;
                }
            }
            return;
        }

        if (m.is_direct) {
            if (m.desc.is_raid6 || (m.f.bits == 8u && m.desc.direct_parity_mat_8) ||
                (m.f.bits == 16u && m.desc.direct_parity_mat_16)) {
                for (uint32_t rl = 0u; rl < row_cnt; ++rl) {
                    const uint32_t r = r_lo + rl;
                    uint32_t* row_out = out_panel + static_cast<size_t>(rl) * u_cnt;
                    for (uint32_t u = 0u; u < u_cnt; ++u) {
                        row_out[u] = m.direct_entry(r, orig_indices[u]);
                    }
                }
                return;
            }
            uint32_t diffs[64];
            uint32_t invs[64];
            uint32_t base_invs[64];
            uint32_t scr[64];
            uint32_t xr_over_k[64];
            for (uint32_t b0 = 0u; b0 < row_cnt; b0 += 64u) {
                const uint32_t cnt = (row_cnt - b0 < 64u) ? (row_cnt - b0) : 64u;
                const uint32_t r_base = m.K + r_lo + b0;
                const bool aligned64 = (cnt == 64u) && ((r_base & 63u) == 0u);
                uint32_t prev_d_base = 0xFFFFFFFFu;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    xr_over_k[i] = m.f.mul(r_base + i, inv_K);
                }
                for (uint32_t u = 0u; u < u_cnt; ++u) {
                    const uint32_t d = orig_indices[u];
                    const uint32_t kd = m.K ^ d;
                    if (aligned64) {
                        const uint32_t d_base = d & ~uint32_t{63u};
                        const uint32_t low6 = d & 63u;
                        if (d_base != prev_d_base) {
                            for (uint32_t i = 0u; i < 64u; ++i) {
                                diffs[i] = (r_base + i) ^ d_base;
                            }
                            m.f.batch_inv(diffs, base_invs, scr, 64u);
                            prev_d_base = d_base;
                        }
                        for (uint32_t i = 0u; i < 64u; ++i) {
                            out_panel[static_cast<size_t>(b0 + i) * u_cnt + u] =
                                m.f.mul(m.f.mul(xr_over_k[i], kd), base_invs[i ^ low6]);
                        }
                    } else {
                        for (uint32_t i = 0u; i < cnt; ++i) {
                            diffs[i] = (r_base + i) ^ d;
                        }
                        m.f.batch_inv(diffs, invs, scr, cnt);
                        for (uint32_t i = 0u; i < cnt; ++i) {
                            out_panel[static_cast<size_t>(b0 + i) * u_cnt + u] =
                                m.f.mul(m.f.mul(xr_over_k[i], kd), invs[i]);
                        }
                    }
                }
            }
            return;
        }

        const bool have_mini = m.has_plan_mini_tables();
        uint32_t ar[64];
        uint32_t rf[64];
        uint32_t qd_den[64];
        uint32_t qd_inv[64];
        uint32_t diffs[64];
        uint32_t invs[64];
        uint32_t scr[64];

        for (uint32_t b0 = 0u; b0 < row_cnt; b0 += 64u) {
            const uint32_t cnt = (row_cnt - b0 < 64u) ? (row_cnt - b0) : 64u;
            bool need_qd_batch_inv = false;

            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t r = r_lo + b0 + i;
                const uint32_t cr = m.parity_coord(r);
                ar[i] = pu_cantor_point(m.f.bits, cr);

                if (!m.desc.has_spillover) {
                    if (m.desc.is_highrate) {
                        rf[i] = 1u;
                    } else {
                        const uint32_t blk = cr >> m.t_dim;
                        if (blk != cached_blk) {
                            cached_blk = blk;
                            cached_st_val = pu_eval_cantor_s_k(
                                m.f, m.t_dim, pu_cantor_point(m.f.bits, blk << m.t_dim));
                        }
                        rf[i] = cached_st_val;
                    }
                } else if (m.desc.is_highrate) {
                    rf[i] = have_mini ? m.mini_inv_lam_d_at(r) : stepper.eval_at(m.f, r);
                } else {
                    if (cr < m.T) {
                        if (have_mini) {
                            rf[i] = m.mini_inv_lam_d_at(cr - m.K);
                            qd_den[i] = 1u;
                        } else {
                            rf[i] = 1u;
                            qd_den[i] = stepper.eval_deriv_at(m.f, cr);
                            need_qd_batch_inv = true;
                        }
                    } else {
                        const uint32_t blk = cr >> m.t_dim;
                        if (blk != cached_blk) {
                            cached_blk = blk;
                            cached_st_val = pu_eval_cantor_s_k(
                                m.f, m.t_dim, pu_cantor_point(m.f.bits, blk << m.t_dim));
                        }
                        rf[i] = cached_st_val;
                        qd_den[i] = stepper.eval_at(m.f, cr);
                        need_qd_batch_inv = true;
                    }
                }
            }

            if (need_qd_batch_inv) {
                m.f.batch_inv(qd_den, qd_inv, scr, cnt);
                for (uint32_t i = 0u; i < cnt; ++i) {
                    if (qd_den[i] != 1u) {
                        rf[i] = m.f.mul(rf[i], qd_inv[i]);
                    }
                }
            }

            const bool unit_rf = (!m.desc.has_spillover && m.desc.is_highrate);
            bool is_coset64 = (cnt == 64u);
            if (is_coset64) {
                const uint32_t ar0 = ar[0];
                for (uint32_t i = 1u; i < 64u; ++i) {
                    if (ar[i] != (ar0 ^ pu_cantor_point(m.f.bits, i))) {
                        is_coset64 = false;
                        break;
                    }
                }
            }
            uint32_t base_invs[64];
            uint32_t prev_ad_base = 0xFFFFFFFFu;
            for (uint32_t u = 0u; u < u_cnt; ++u) {
                const uint32_t ad = target_ad[u];
                const uint32_t tf = target_tf[u];
                if (is_coset64) {
                    const uint32_t low6 = m.data_coord(orig_indices[u]) & 63u;
                    const uint32_t ad_base = ad ^ pu_cantor_point(m.f.bits, low6);
                    if (ad_base != prev_ad_base) {
                        for (uint32_t i = 0u; i < 64u; ++i) {
                            diffs[i] = ar[i] ^ ad_base;
                        }
                        m.f.batch_inv(diffs, base_invs, scr, 64u);
                        prev_ad_base = ad_base;
                    }
                    if (unit_rf) {
                        for (uint32_t i = 0u; i < 64u; ++i) {
                            out_panel[static_cast<size_t>(b0 + i) * u_cnt + u] =
                                m.f.mul(tf, base_invs[i ^ low6]);
                        }
                    } else {
                        for (uint32_t i = 0u; i < 64u; ++i) {
                            out_panel[static_cast<size_t>(b0 + i) * u_cnt + u] =
                                m.f.mul(m.f.mul(tf, rf[i]), base_invs[i ^ low6]);
                        }
                    }
                } else {
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        diffs[i] = ar[i] ^ ad;
                    }
                    m.f.batch_inv(diffs, invs, scr, cnt);
                    if (unit_rf) {
                        for (uint32_t i = 0u; i < cnt; ++i) {
                            out_panel[static_cast<size_t>(b0 + i) * u_cnt + u] =
                                m.f.mul(tf, invs[i]);
                        }
                    } else {
                        for (uint32_t i = 0u; i < cnt; ++i) {
                            out_panel[static_cast<size_t>(b0 + i) * u_cnt + u] =
                                m.f.mul(m.f.mul(tf, rf[i]), invs[i]);
                        }
                    }
                }
            }
        }
    }
};

static_assert(sizeof(PuPanelStepperState) <= 8192u,
              "PuPanelStepperState must fit inside 8 KiB coset_scratch");

}  // namespace detail_gen

inline void populate_plan_col_cache(const IErasureCodec* codec,
                                    uint32_t K,
                                    uint32_t R,
                                    uint8_t granularity,
                                    std::vector<uint8_t>& out_cache) {
    out_cache.clear();
    if (!codec || K == 0u || R <= 1u) return;

    const ShardECWireDescriptor desc = detail_pu_leaf::pu_codec_describe(codec);
    if (desc.family == ShardECFamily::Unsupported || desc.is_midrate_full ||
        desc.has_gl8_conj || !desc.use_standard_cantor) {
        return;
    }

    detail_gen::PuGeneratorModel m{};
    m.init(desc);

    if (granularity == 1u && m.f.bits == 8u && (static_cast<uint64_t>(K) + R) <= 256u) {
        out_cache.resize(static_cast<size_t>(K) * R);
        if (m.is_direct) {
            for (uint32_t d = 0u; d < K; ++d) {
                uint8_t* col = out_cache.data() + static_cast<size_t>(d) * R;
                for (uint32_t r = 0u; r < R; ++r) {
                    col[r] = static_cast<uint8_t>(m.direct_entry(r, d));
                }
            }
            return;
        }
        detail_gen::PuDyadicInterval qd_di{};
        if (desc.has_spillover) {
            qd_di = detail_gen::PuDyadicInterval::decompose_to_pow2(
                desc.is_highrate ? R : K, m.T);
        }
        const bool have_mini = m.has_plan_mini_tables();
        uint8_t ar[256]{};
        uint8_t rf[256]{};
        for (uint32_t r = 0u; r < R; ++r) {
            const uint32_t cr = m.parity_coord(r);
            ar[r] = static_cast<uint8_t>(detail_gen::pu_cantor_point(8u, cr));
            if (!desc.has_spillover) {
                if (desc.is_highrate) {
                    rf[r] = 1u;
                } else {
                    const uint32_t blk = cr >> m.t_dim;
                    rf[r] = static_cast<uint8_t>(detail_gen::pu_eval_cantor_s_k(
                        m.f, m.t_dim, detail_gen::pu_cantor_point(8u, blk << m.t_dim)));
                }
            } else if (desc.is_highrate) {
                rf[r] = static_cast<uint8_t>(
                    have_mini ? m.mini_inv_lam_d_at(r) : qd_di.eval_cantor(m.f, r, false));
            } else if (cr < m.T) {
                rf[r] = static_cast<uint8_t>(
                    have_mini ? m.mini_inv_lam_d_at(cr - K)
                              : m.f.inv(qd_di.eval_cantor(m.f, cr, true)));
            } else {
                const uint32_t qd_r = qd_di.eval_cantor(m.f, cr, false);
                rf[r] = static_cast<uint8_t>(m.f.div(
                    detail_gen::pu_eval_cantor_s_k(m.f, m.t_dim, ar[r]), qd_r));
            }
        }

        uint32_t idx_buf[256]{};
        uint32_t ad_buf[256]{};
        uint32_t tf_buf[256]{};
        for (uint32_t d = 0u; d < K; ++d) idx_buf[d] = d;
        m.prepare_lch_targets(qd_di, idx_buf, K, ad_buf, tf_buf);

        for (uint32_t d = 0u; d < K; ++d) {
            uint8_t* col = out_cache.data() + static_cast<size_t>(d) * R;
            const uint8_t ad = static_cast<uint8_t>(ad_buf[d]);
            const uint8_t tf = static_cast<uint8_t>(tf_buf[d]);
            for (uint32_t r = 0u; r < R; ++r) {
                const uint8_t inv_diff = gf256_inv(static_cast<uint8_t>(ar[r] ^ ad));
                col[r] = gf256_mul(gf256_mul(tf, rf[r]), inv_diff);
            }
        }
        return;
    }

    if (granularity == 2u && desc.family == ShardECFamily::DirectGF16 &&
        (size_t{2u} * static_cast<size_t>(K) * R) <= size_t{65536u}) {
        out_cache.resize(size_t{2u} * static_cast<size_t>(K) * R);
        for (uint32_t d = 0u; d < K; ++d) {
            uint8_t* col = out_cache.data() + static_cast<size_t>(d) * R * 2u;
            for (uint32_t r = 0u; r < R; ++r) {
                const uint16_t v = static_cast<uint16_t>(m.direct_entry(r, d));
                std::memcpy(col + static_cast<size_t>(r) * 2u, &v, 2u);
            }
        }
    }
}

}  // namespace cheetah_core::parity_update
