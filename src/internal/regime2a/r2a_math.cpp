// Baseline-ISA mathematical setup and FWHT table cache for Regime 2A.
// Compiles with ZERO non-baseline SIMD flags on every CPU architecture.

#include "gf8_lch_kernels.hpp"
#include "portable/portable_kernels.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <mutex>
#include <vector>

namespace fafft::r2a {

bool gf256_solve_artin_schreier(uint8_t rhs, uint8_t& r0, uint8_t& r1) noexcept {
    if (gf256_trace(rhs) != 0u) return false;
    for (uint16_t x = 0; x < 256; x += 2) {
        const uint8_t a = static_cast<uint8_t>(x);
        if (static_cast<uint8_t>(gf256_square(a) ^ a) == rhs) {
            r0 = a;
            r1 = static_cast<uint8_t>(a ^ 1u);
            return true;
        }
    }
    return false;
}

std::array<uint8_t, 8> make_cantor_basis8(uint8_t root_bits) noexcept {
    std::array<uint8_t, 8> v{};
    v[0] = 0x01u;
    for (int k = 1; k < 8; ++k) {
        uint8_t r0 = 0, r1 = 0;
        const bool ok = gf256_solve_artin_schreier(v[static_cast<size_t>(k - 1)], r0, r1);
        assert(ok);
        (void)ok;
        v[static_cast<size_t>(k)] = ((root_bits >> (k - 1)) & 1u) ? r1 : r0;
    }
    return v;
}

int f2_rank_u8(const uint8_t* vecs, int n) noexcept {
    uint8_t basis[8]{};
    int rank = 0;
    for (int i = 0; i < n; ++i) {
        uint8_t x = vecs[i];
        for (int b = 7; b >= 0; --b) {
            if (((x >> b) & 1u) == 0u) continue;
            if (basis[b] == 0u) {
                basis[b] = x;
                ++rank;
                break;
            }
            x = static_cast<uint8_t>(x ^ basis[b]);
        }
    }
    return rank;
}

std::array<uint8_t, 8> complete_basis8(const uint8_t* partial, int r) noexcept {
    std::array<uint8_t, 8> out{};
    int cnt = 0;
    for (int i = 0; i < r && cnt < 8; ++i) {
        if (partial[i] == 0u) continue;
        out[static_cast<size_t>(cnt)] = partial[i];
        if (f2_rank_u8(out.data(), cnt + 1) == cnt + 1) {
            ++cnt;
        }
    }
    for (uint8_t cand : kCanonicalCantorBasis8) {
        if (cnt >= 8) break;
        out[static_cast<size_t>(cnt)] = cand;
        if (f2_rank_u8(out.data(), cnt + 1) == cnt + 1) {
            ++cnt;
        }
    }
    for (uint16_t cand = 1; cand < 256 && cnt < 8; ++cand) {
        out[static_cast<size_t>(cnt)] = static_cast<uint8_t>(cand);
        if (f2_rank_u8(out.data(), cnt + 1) == cnt + 1) {
            ++cnt;
        }
    }
    assert(cnt == 8);
    return out;
}

std::array<uint8_t, 8> complete_basis8_tail_zero(const uint8_t* partial, int r, uint8_t gamma) noexcept {
    std::array<uint8_t, 8> out{};
    int cnt = 0;
    for (int i = 0; i < r && cnt < 8; ++i) {
        if (partial[i] == 0u) continue;
        out[static_cast<size_t>(cnt)] = partial[i];
        if (f2_rank_u8(out.data(), cnt + 1) == cnt + 1) {
            ++cnt;
        }
    }
    if (cnt >= 8 || gamma == 0u) {
        return complete_basis8(partial, r);
    }
    std::array<uint8_t, 9> check{};
    for (int i = 0; i < cnt; ++i) check[static_cast<size_t>(i)] = out[static_cast<size_t>(i)];
    check[static_cast<size_t>(cnt)] = gamma;
    if (f2_rank_u8(check.data(), cnt + 1) == cnt) {
        return complete_basis8(partial, r);
    }
    auto try_add = [&](uint8_t cand) {
        if (cnt >= 7 || cand == 0u) return;
        check[static_cast<size_t>(cnt)] = gamma;
        check[static_cast<size_t>(cnt + 1)] = cand;
        if (f2_rank_u8(check.data(), cnt + 2) == cnt + 2) {
            out[static_cast<size_t>(cnt)] = cand;
            check[static_cast<size_t>(cnt)] = cand;
            ++cnt;
        }
    };
    for (uint8_t cand : kCanonicalCantorBasis8) try_add(cand);
    for (uint16_t cand = 1; cand < 256 && cnt < 7; ++cand) try_add(static_cast<uint8_t>(cand));
    assert(cnt == 7);
    uint8_t xsum = gamma;
    for (int j = 0; j < 7; ++j) xsum = static_cast<uint8_t>(xsum ^ out[static_cast<size_t>(j)]);
    out[7] = xsum;
    assert(f2_rank_u8(out.data(), 8) == 8);
    return out;
}

std::array<uint8_t, 7> complete_h0_basis7(const uint8_t* partial, int r) noexcept {
    std::array<uint8_t, 7> out{};
    int cnt = 0;
    for (int i = 0; i < r && cnt < 7; ++i) {
        if (partial[i] == 0u || gf256_trace(partial[i]) != 0u) continue;
        out[static_cast<size_t>(cnt)] = partial[i];
        if (f2_rank_u8(out.data(), cnt + 1) == cnt + 1) {
            ++cnt;
        }
    }
    for (int j = 0; j < 7 && cnt < 7; ++j) {
        out[static_cast<size_t>(cnt)] = kCanonicalCantorBasis8[static_cast<size_t>(j)];
        if (f2_rank_u8(out.data(), cnt + 1) == cnt + 1) {
            ++cnt;
        }
    }
    for (uint16_t cand = 1; cand < 256 && cnt < 7; ++cand) {
        if (gf256_trace(static_cast<uint8_t>(cand)) != 0u) continue;
        out[static_cast<size_t>(cnt)] = static_cast<uint8_t>(cand);
        if (f2_rank_u8(out.data(), cnt + 1) == cnt + 1) {
            ++cnt;
        }
    }
    assert(cnt == 7);
    return out;
}

void LchGF8Context::init(const uint8_t* v, int d_in, uint8_t g) noexcept {
    assert(d_in >= 0 && d_in <= 8);
    const int d = std::clamp(d_in, 0, 8);
    dim = d;
    gamma = g;
    std::memset(basis, 0, sizeof(basis));
    std::memset(b, 1, sizeof(b));
    std::memset(b_inv, 1, sizeof(b_inv));
    std::memset(c, 1, sizeof(c));
    std::memset(c_bar, 1, sizeof(c_bar));
    std::memset(s_t1, 0, sizeof(s_t1));
    std::memset(s_t2, 0, sizeof(s_t2));
    std::memset(f4_omega, 0, sizeof(f4_omega));
    std::memset(sbar_gamma, 0, sizeof(sbar_gamma));
    std::memset(sbar_basis, 0, sizeof(sbar_basis));
    std::memset(tw, 0, sizeof(tw));
    std::memset(points, 0, sizeof(points));
    std::memset(subsp_pts, 0, sizeof(subsp_pts));

    for (int j = 0; j < d; ++j) basis[j] = v[j];

    const uint32_t n_pts = 1u << d;
    subsp_pts[0] = 0u;
    points[0] = g;
    for (int bit = 0; bit < d; ++bit) {
        const uint32_t stride = 1u << bit;
        const uint8_t bv = basis[bit];
        for (uint32_t j = 0; j < stride; ++j) {
            subsp_pts[stride + j] = static_cast<uint8_t>(subsp_pts[j] ^ bv);
            points[stride + j] = static_cast<uint8_t>(points[j] ^ bv);
        }
    }

    uint8_t cur_v[8];
    std::memcpy(cur_v, basis, sizeof(cur_v));
    uint8_t cur_g = g;
    uint8_t a_cur = 1u;
    uint8_t d_cur = 0u;
    is_cantor = true;

    for (int stage = 0; stage < d; ++stage) {
        const uint8_t bj = cur_v[stage];
        assert(bj != 0u);
        const uint8_t bj_inv = gf256_inv(bj);
        b[stage] = bj;
        b_inv[stage] = bj_inv;
        c[stage] = a_cur;
        c_bar[stage] = gf256_mul(a_cur, bj_inv);
        s_t1[stage] = gf256_mul(a_cur, bj_inv);
        s_t2[stage] = gf256_mul(d_cur, bj_inv);
        if (bj != 1u || a_cur != 1u) is_cantor = false;

        sbar_gamma[stage] = gf256_mul(cur_g, bj_inv);
        for (int k = 0; k < d; ++k) {
            sbar_basis[stage][k] = gf256_mul(cur_v[k], bj_inv);
        }

        tw[stage][0] = sbar_gamma[stage];
        for (int k = stage + 1; k < d; ++k) {
            const uint32_t bit_pos = static_cast<uint32_t>(k - stage - 1);
            const uint32_t stride = 1u << bit_pos;
            const uint8_t diff = sbar_basis[stage][k];
            for (uint32_t j = 0; j < stride; ++j) {
                tw[stage][stride + j] = static_cast<uint8_t>(tw[stage][j] ^ diff);
            }
        }

        const uint8_t a_next = gf256_mul(bj, a_cur);
        const uint8_t d_next = static_cast<uint8_t>(gf256_square(a_cur) ^ gf256_mul(bj, d_cur));
        a_cur = a_next;
        d_cur = d_next;
        for (int k = 0; k < d; ++k) {
            const uint8_t x = cur_v[k];
            cur_v[k] = static_cast<uint8_t>(gf256_square(x) ^ gf256_mul(bj, x));
        }
        cur_g = static_cast<uint8_t>(gf256_square(cur_g) ^ gf256_mul(bj, cur_g));
    }
    c[d] = a_cur;

    for (int stage = 0; stage + 1 < d; ++stage) {
        const uint8_t om = sbar_basis[stage][stage + 1];
        if (gf256_is_f4_primitive(om)) {
            f4_omega[stage] = om;
        }
    }

    std::memset(top_taylor, 0, sizeof(top_taylor));
    for (uint32_t q = 0; q < n_pts; ++q) {
        uint8_t poly[4] = {1u, 0u, 0u, 0u};
        for (int k = 0; k < d; ++k) {
            if (((q >> k) & 1u) == 0u) continue;
            const uint8_t l1 = s_t1[k];
            const uint8_t l2 = s_t2[k];
            const uint8_t p0 = poly[0], p1 = poly[1], p2 = poly[2];
            poly[0] = 0u;
            poly[1] = gf256_mul(l1, p0);
            poly[2] = static_cast<uint8_t>(gf256_mul(l1, p1) ^ gf256_mul(l2, p0));
            poly[3] = static_cast<uint8_t>(gf256_mul(l1, p2) ^ gf256_mul(l2, p1));
        }
        top_taylor[q][0] = poly[0];
        top_taylor[q][1] = poly[1];
        top_taylor[q][2] = poly[2];
        top_taylor[q][3] = poly[3];
    }
}

uint8_t LchGF8Context::eval_s(int stage, uint8_t x) const noexcept {
    uint8_t val = x;
    for (int j = 0; j < stage; ++j) {
        val = static_cast<uint8_t>(gf256_square(val) ^ gf256_mul(b[j], val));
    }
    return val;
}

uint8_t LchGF8Context::eval_s_bar(int stage, uint8_t x) const noexcept {
    return gf256_mul(eval_s(stage, x), b_inv[stage]);
}

uint8_t LchGF8Context::normalizer_p(uint32_t idx) const noexcept {
    uint8_t res = 1u;
    for (int j = 0; j < dim; ++j) {
        if ((idx >> j) & 1u) {
            res = gf256_mul(res, b[j]);
        }
    }
    return res;
}

LchKernelOpts make_kernel_opts(const ScheduleConfig& sc, uint8_t fusion_depth,
                               bool use_nt_stores) noexcept {
    LchKernelOpts opts{};
    opts.num_stage_radices = static_cast<uint8_t>(std::min<uint8_t>(sc.num_stages, 16u));
    for (uint8_t i = 0; i < opts.num_stage_radices; ++i) {
        opts.stage_radices[i] = static_cast<uint8_t>(sc.stage_radices[i]);
    }
    opts.unroll_factor = (sc.unroll_factor == 1u || sc.unroll_factor == 4u) ? sc.unroll_factor : 2u;
    opts.prefetch_distance = sc.prefetch_distance;
    opts.fusion_depth = std::clamp<uint8_t>(fusion_depth, 1u, 8u);
    opts.use_nt_stores = use_nt_stores;
    return opts;
}

void fwht_mod65535_scalar(uint32_t* arr, uint32_t n) noexcept {
    constexpr uint32_t kMod = 65535u;
    for (uint32_t h = 1u; h < n; h <<= 1) {
        const uint32_t step = h << 1;
        for (uint32_t i = 0u; i < n; i += step) {
            for (uint32_t j = i; j < i + h; ++j) {
                const uint32_t a = arr[j];
                const uint32_t b = arr[j + h];
                uint32_t s = a + b;
                if (s >= kMod) s -= kMod;
                const uint32_t d = (a >= b) ? (a - b) : (a + kMod - b);
                arr[j] = s;
                arr[j + h] = d;
            }
        }
    }
}

std::shared_ptr<const FwhtGF16Table> get_fwht_gf16_table(uint8_t alpha) {
    assert(gf65536_is_valid_alpha(alpha));
    static std::mutex cache_mu;
    static std::array<std::shared_ptr<const FwhtGF16Table>, 256> cache{};
    std::lock_guard<std::mutex> lock(cache_mu);
    if (cache[alpha]) return cache[alpha];

    auto tab = std::make_shared<FwhtGF16Table>();
    tab->alpha = alpha;

    uint16_t gen = 0;
    for (uint32_t cand = 256u; cand < 65536u; ++cand) {
        const uint16_t g = static_cast<uint16_t>(cand);
        if (tower_pow(g, 65535u / 3u, alpha) != 1u &&
            tower_pow(g, 65535u / 5u, alpha) != 1u &&
            tower_pow(g, 65535u / 17u, alpha) != 1u &&
            tower_pow(g, 65535u / 257u, alpha) != 1u) {
            gen = g;
            break;
        }
    }
    assert(gen != 0u);

    uint16_t cur = 1u;
    for (uint32_t i = 0u; i < 65535u; ++i) {
        tab->exp_val[i] = cur;
        tab->log_val[cur] = static_cast<uint16_t>(i);
        cur = tower_mul(cur, gen, alpha);
    }
    tab->exp_val[65535u] = tab->exp_val[0];
    tab->log_val[0] = 0u;

    std::vector<uint32_t> ker(65536u);
    for (uint32_t i = 0u; i < 65536u; ++i) ker[i] = tab->log_val[i];
    fwht_mod65535_scalar(ker.data(), 65536u);
    for (uint32_t i = 0u; i < 65536u; ++i) tab->fwht_kernel[i] = static_cast<uint16_t>(ker[i]);

    cache[alpha] = tab;
    return tab;
}

const R2AKernelTable& r2a_default_kernels() noexcept {
    return *fafft::portable::get_portable_kernels_scalar().r2a;
}

}  // namespace fafft::r2a
