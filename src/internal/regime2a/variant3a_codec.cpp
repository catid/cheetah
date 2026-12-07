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

struct V3aPtrSlice {
    const uint8_t* const* u8 = nullptr;
    const void* const* vp = nullptr;

    inline const uint8_t* get(uint32_t idx) const noexcept {
        return u8 ? u8[idx] : static_cast<const uint8_t*>(vp[idx]);
    }
};

struct V3aVerifyCtx {
    const shard_ec::ShardECKernelTable* sec = nullptr;
    std::atomic<uint32_t>* mismatch = nullptr;
};

inline uint32_t sec_isa_tier_from_r2a_name_3a(const char* name) noexcept {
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

bool extract_fullrank_e8(const std::array<uint32_t, 32>& bv,
                         std::array<uint8_t, 8>& out_e8) noexcept {
    for (int k = 0; k < 8; ++k) {
        if (bv[static_cast<size_t>(k)] == 0u || bv[static_cast<size_t>(k)] > 255u) return false;
        out_e8[static_cast<size_t>(k)] = static_cast<uint8_t>(bv[static_cast<size_t>(k)]);
    }
    return f2_rank_u8(out_e8.data(), 8) == 8;
}

inline uint32_t faf_conjugate_idx(uint32_t idx) noexcept {
    return idx ^ (idx >> 8);
}

inline bool faf_is_cross_section(uint32_t idx) noexcept {
    const uint32_t q = idx >> 8;
    if (q == 0u) return false;
    const uint32_t b = 31u - static_cast<uint32_t>(std::countl_zero(q));
    return ((idx >> b) & 1u) == 0u;
}

inline uint16_t fast_tower_inv(const FwhtGF16Table& tab, uint16_t x) noexcept {
    return (x == 0u) ? uint16_t{0u} : tab.exp_val[65535u - tab.log_val[x]];
}

// Skew slice stride by +64B whenever 256 * plane_bytes is a multiple of 1024B
// to eliminate catastrophic 256-way L1d set aliasing and Zen 5 4K-aliasing on upper stages!
constexpr size_t v3a_slice_stride(size_t plane_bytes) noexcept {
    const size_t raw = 256u * plane_bytes;
    return (raw >= 1024u && (raw & 1023u) == 0u) ? (raw + 64u) : raw;
}

constexpr size_t v3a_slab_bytes(size_t num_pts, size_t plane_bytes) noexcept {
    const size_t num_slices = (num_pts + 255u) >> 8;
    return align64_sz(num_slices * v3a_slice_stride(plane_bytes));
}

// Thread scratch: 128 lo + 128 hi + 6 auxiliary tmp rows (eliminates 256-row w8 copy!)
constexpr size_t kV3AThreadScratchRows = 262u;

inline constexpr size_t v3a_mul_div_u32(size_t n, size_t b, uint32_t d) noexcept {
    if (d == 0u) return 0u;
    const size_t q = n / d;
    const size_t r = n % d;
    return q * b + static_cast<size_t>((static_cast<uint64_t>(r) * static_cast<uint64_t>(b)) / d);
}

inline constexpr bool v3a_slot_fits_one(size_t raw, size_t avail) noexcept {
    return raw != kWorkspaceOverflow && raw <= avail;
}

inline constexpr bool v3a_slot_aligned(size_t raw, size_t& out) noexcept {
    return raw != kWorkspaceOverflow && checked_align64_sz(raw, out);
}

inline constexpr bool v3a_slots_fit(uint32_t count, size_t s_sz, size_t avail) noexcept {
    size_t prod = 0u;
    return s_sz > 0u && checked_mul_sz(static_cast<size_t>(count), s_sz, prod) && prod <= avail;
}

}  // namespace

struct Regime2AVariant3ACodec::DecodePlan::Data {
    const Regime2AVariant3ACodec::Impl* owner = nullptr;
    std::vector<uint8_t> mask;
    uint32_t erased_cnt = 0;
    uint32_t erased_data_cnt = 0;
    bool is_hybrid = false;

    // Pure-Orbit locator storage
    std::vector<uint16_t> p_lam;
    std::vector<uint16_t> p_lam_d_inv;
    std::vector<uint8_t> p_is_erased;
    std::vector<uint8_t> p_is_virt;
    std::array<uint8_t, 256> p_slice_has_erased_all{};
    std::array<uint8_t, 256> p_slice_has_erased_data{};
    std::array<uint8_t, 256> p_slice_has_surv_virt{};

    // Hybrid locator storage
    std::vector<uint16_t> h_lam_orb_surv;
    std::vector<uint16_t> h_lam_orb_d_inv;
    std::vector<uint8_t> h_is_erased_orb;
    std::array<uint8_t, 256> h_slice_has_erased_all{};
    std::array<uint8_t, 256> h_slice_has_erased_data{};
    uint8_t h_lam_h0[256]{};
    uint8_t h_lam_h1[256]{};
    uint8_t h_lam_h2_inv[256]{};
    uint8_t h_lam_h3[256]{};
    uint8_t h_is_erased_hasse[256]{};
    uint32_t h_total_erased = 0;
    uint32_t h_alg5_S = 0;
    bool h_use_alg5 = false;
    bool h_need_orb_all = false;
    bool h_need_orb_data = false;
    bool h_need_hasse_all = false;
    bool h_need_hasse_data = false;
};

struct Regime2AVariant3ACodec::Impl : R2ADispatch {
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t M = 0;
    uint8_t alpha = kDefaultTowerAlpha;
    bool wire_is_planar = true;
    bool use_nt_stores = false;
    LchKernelOpts kopts{};
    LchKernelOpts top_kopts{};

    // Unified phi_8-invariant 16-dim basis
    std::array<uint8_t, 8> e8{};
    std::array<uint16_t, 16> basis16{};
    std::array<uint16_t, 16> c16{};
    LchGF8Context ctx8{};
    std::array<std::array<uint16_t, 16>, 16> sbar_basis16{};
    std::array<std::array<uint16_t, 256>, 8> q_base_tw16{};  // twiddle16(stage, q << 8) for O(1) slice twiddles!
    std::array<uint8_t, 256> beta_256{};
    std::array<uint8_t, 256> beta2_256{};
    std::vector<uint16_t> pts16;  // 65536 points omega_idx
    std::array<uint8_t, 17> sn_kappa{};

    // Sparse top-Taylor table for ctx8 (fast eval_main_hasse_on_gf8_vec)
    struct SparseCoeff { uint16_t q; uint8_t c; };
    std::array<std::vector<SparseCoeff>, 4> top_taylor_sparse;

    // Active-parent FWHT lookup tables
    std::shared_ptr<const FwhtGF16Table> fwht_tab;
    std::vector<uint16_t> log16_by_idx;
    std::vector<uint16_t> fwht_ker_scaled;
    DecodePlan cached_enc_plan{};

    // Operating mode & geometry
    bool hybrid_mode = false;
    uint16_t num_hasse = 0;
    Regime2ARateProfile profile = Regime2ARateProfile::HighRate;

    int n_dim = 10;
    int blk_dim = 9;
    uint32_t base_shift = 0;
    uint32_t parent_pts = 1024;
    uint32_t block_pts = 512;
    uint32_t num_blocks = 2;
    bool hybrid_direct_low = false;
    bool hybrid_direct_high = false;

    // Slot mapping
    std::vector<uint8_t> slot_is_hasse;
    std::vector<uint32_t> slot_coord;
    std::vector<int32_t> coord_to_shard;
    std::array<int32_t, 256> hasse_to_shard{};
    std::vector<uint16_t> eval_points;
    std::vector<uint32_t> parent_orbits;

    // Parallel sizing
    uint32_t max_team_threads = 1;
    uint32_t hw_num_ccds = 1;
    size_t max_plane_tile = 32;

    uint16_t twiddle16_slow(int stage, uint32_t idx) const noexcept {
        uint16_t res = 0u;
        uint32_t tmp = idx >> (stage + 1);
        int k = stage + 1;
        while (tmp != 0u) {
            if (tmp & 1u) res = static_cast<uint16_t>(res ^ sbar_basis16[static_cast<size_t>(stage)][static_cast<size_t>(k)]);
            tmp >>= 1;
            ++k;
        }
        return res;
    }

    // O(1) exact 16-bit twiddle for fixed slice q = shift >> 8 and offset < 256!
    inline uint16_t slice_tw16(int stage, uint32_t q, uint32_t offset) const noexcept {
        return static_cast<uint16_t>(
            q_base_tw16[static_cast<size_t>(stage)][q] ^
            static_cast<uint16_t>(ctx8.tw[static_cast<size_t>(stage)][offset >> (stage + 1)]));
    }

    uint16_t eval_s16(int stage, uint16_t x) const noexcept {
        uint16_t val = x;
        for (int j = 0; j < stage; ++j) {
            const uint16_t sq = tower_square(val, alpha);
            const uint16_t lin = tower_mul(c16[static_cast<size_t>(j)], val, alpha);
            val = static_cast<uint16_t>(sq ^ lin);
        }
        return val;
    }

    // ------------------------------------------------------------------------
    // Exact Fixed-q Slice Folded Forward / Inverse (size == 256, in-place on work8!)
    //   - O(1) additive slice twiddles (0 bit loops!)
    //   - Fused 2-stage planar GF(2^16) Tower Radix-4 (50% less L1d traffic!)
    // ------------------------------------------------------------------------
    void faf_slice_forward(uint8_t* work8,
                           uint8_t* out_lo,
                           uint8_t* out_hi,
                           uint32_t shift,
                           uint32_t size,
                           size_t plane_bytes) const noexcept {
        const uint32_t q = shift >> 8;
        if (q == 0u) {
            gf8_lch_fft_slab(ctx8, work8, plane_bytes, plane_bytes, shift, size, kopts);
            return;
        }
        const int L0 = static_cast<int>(std::countr_zero(size));
        const int b = 31 - static_cast<int>(std::countl_zero(q));
        assert(b < L0);

        // 1. Stages L0 - 1 down to b + 1: PURE GF(2^8) butterflies (O(1) twiddles!)
        int s = L0 - 1;
        while (s > b) {
            const int rem = s - b;
            const StageRadix rad = desired_radix_for_stage(kopts, s, rem);
            if (rad == StageRadix::Radix8 && rem >= 3) {
                const int s0 = s - 2;
                const uint32_t sub = 1u << s0;
                const uint32_t step = sub << 3;
                const size_t sub_stride = static_cast<size_t>(sub) * plane_bytes;
                for (uint32_t blk = 0; blk < size; blk += step) {
                    const uint8_t w2 = tower_lo(slice_tw16(s0 + 2, q, blk));
                    const uint8_t w1_0 = tower_lo(slice_tw16(s0 + 1, q, blk));
                    const uint8_t w1_1 = tower_lo(slice_tw16(s0 + 1, q, blk + (4u << s0)));
                    const uint8_t w0_0 = tower_lo(slice_tw16(s0, q, blk));
                    const uint8_t w0_1 = tower_lo(slice_tw16(s0, q, blk + (2u << s0)));
                    const uint8_t w0_2 = tower_lo(slice_tw16(s0, q, blk + (4u << s0)));
                    const uint8_t w0_3 = tower_lo(slice_tw16(s0, q, blk + (6u << s0)));
                    for (uint32_t i = 0; i < sub; ++i) {
                        gf8_r8_fwd_loop(work8 + static_cast<size_t>(blk + i) * plane_bytes,
                                        sub_stride, plane_bytes, w2, w1_0, w1_1, w0_0, w0_1, w0_2, w0_3);
                    }
                }
                s -= 3;
            } else if ((rad == StageRadix::Radix4_Cantor || rad == StageRadix::Radix4_DecoupledF4) &&
                       rem >= 2 && !should_peel_r2_for_f4(ctx8, rad, s, b + 1)) {
                const int s0 = s - 1;
                const uint32_t sub = 1u << s0;
                const uint32_t step = sub << 2;
                const size_t sub_stride = static_cast<size_t>(sub) * plane_bytes;
                const uint8_t om = ctx8.f4_omega[static_cast<size_t>(s0)];
                for (uint32_t blk = 0; blk < size; blk += step) {
                    const uint8_t w_hi = tower_lo(slice_tw16(s0 + 1, q, blk));
                    const uint8_t w0 = tower_lo(slice_tw16(s0, q, blk));
                    const uint8_t w1 = tower_lo(slice_tw16(s0, q, blk + (2u << s0)));
                    for (uint32_t i = 0; i < sub; ++i) {
                        if (rad == StageRadix::Radix4_DecoupledF4 && om != 0u) {
                            gf8_r4_decoupled_f4_fwd_loop(work8 + static_cast<size_t>(blk + i) * plane_bytes,
                                                         sub_stride, plane_bytes, w0, om, 0u);
                        } else {
                            gf8_r4_cantor_fwd_loop(work8 + static_cast<size_t>(blk + i) * plane_bytes,
                                                   sub_stride, plane_bytes, w_hi, w0, w1, 0u);
                        }
                    }
                }
                s -= 2;
            } else {
                const uint32_t half = 1u << s;
                const uint32_t step = half << 1;
                for (uint32_t blk = 0; blk < size; blk += step) {
                    const uint16_t m16 = slice_tw16(s, q, blk);
                    assert(tower_hi(m16) == 0u);
                    const uint8_t m8 = tower_lo(m16);
                    for (uint32_t i = 0; i < half; ++i) {
                        gf8_r2_fwd_loop(work8 + static_cast<size_t>(blk + i) * plane_bytes,
                                        work8 + static_cast<size_t>(blk + half + i) * plane_bytes,
                                        plane_bytes, m8, kopts.unroll_factor, 0u, false);
                    }
                }
                s -= 1;
            }
        }

        // 2. Stage b: 1-mul Frobenius fold (size GF(2^8) -> size/2 planar GF(2^16)!)
        const uint32_t half_b = 1u << b;
        const uint32_t step_b = half_b << 1;
        uint32_t out_p = 0;
        for (uint32_t blk = 0; blk < size; blk += step_b) {
            const uint16_t m16 = slice_tw16(b, q, blk);
            assert(tower_hi(m16) == 1u);
            const uint8_t m0 = tower_lo(m16);
            for (uint32_t i = 0; i < half_b; ++i) {
                frob_fold_1mul_avx2(out_lo + static_cast<size_t>(out_p) * plane_bytes,
                                    out_hi + static_cast<size_t>(out_p) * plane_bytes,
                                    work8 + static_cast<size_t>(blk + i) * plane_bytes,
                                    work8 + static_cast<size_t>(blk + half_b + i) * plane_bytes,
                                    plane_bytes, m0);
                ++out_p;
            }
        }

        // 3. Stages b - 1 down to 0: Fused 2-stage Planar GF(2^16) Tower Radix-4!
        const uint32_t num_groups = size / step_b;
        int stage = b - 1;
        while (stage >= 1) {
            const int s_lo = stage - 1;
            const uint32_t half = 1u << s_lo;
            const uint32_t step = half << 2;
            for (uint32_t grp = 0; grp < num_groups; ++grp) {
                const uint32_t orig_g = grp * step_b;
                const uint32_t w_g = grp * half_b;
                for (uint32_t blk = 0; blk < half_b; blk += step) {
                    const TowerTwiddle tw_hi = make_tower_twiddle(slice_tw16(s_lo + 1, q, orig_g + blk), alpha);
                    const TowerTwiddle tw_0  = make_tower_twiddle(slice_tw16(s_lo, q, orig_g + blk), alpha);
                    const TowerTwiddle tw_1  = make_tower_twiddle(slice_tw16(s_lo, q, orig_g + blk + 2u * half), alpha);
                    for (uint32_t i = 0; i < half; ++i) {
                        const size_t o0 = static_cast<size_t>(w_g + blk + i) * plane_bytes;
                        const size_t o1 = static_cast<size_t>(w_g + blk + half + i) * plane_bytes;
                        const size_t o2 = static_cast<size_t>(w_g + blk + 2u * half + i) * plane_bytes;
                        const size_t o3 = static_cast<size_t>(w_g + blk + 3u * half + i) * plane_bytes;
                        tower_r4_fwd_planar_avx2(out_lo + o0, out_hi + o0,
                                                 out_lo + o1, out_hi + o1,
                                                 out_lo + o2, out_hi + o2,
                                                 out_lo + o3, out_hi + o3,
                                                 plane_bytes, tw_hi, tw_0, tw_1);
                    }
                }
            }
            stage -= 2;
        }
        if (stage == 0) {
            for (uint32_t grp = 0; grp < num_groups; ++grp) {
                const uint32_t orig_g = grp * step_b;
                const uint32_t w_g = grp * half_b;
                for (uint32_t blk = 0; blk < half_b; blk += 2u) {
                    const TowerTwiddle tw = make_tower_twiddle(slice_tw16(0, q, orig_g + blk), alpha);
                    const size_t o0 = static_cast<size_t>(w_g + blk) * plane_bytes;
                    const size_t o1 = static_cast<size_t>(w_g + blk + 1u) * plane_bytes;
                    tower_butterfly_fwd_planar_avx2(out_lo + o0, out_hi + o0,
                                                    out_lo + o1, out_hi + o1, plane_bytes, tw);
                }
            }
        }
    }

    void faf_slice_inverse(uint8_t* in_lo,
                           uint8_t* in_hi,
                           uint8_t* out_work8,
                           uint32_t shift,
                           uint32_t size,
                           size_t plane_bytes) const noexcept {
        const uint32_t q = shift >> 8;
        if (q == 0u) {
            gf8_lch_ifft_slab(ctx8, out_work8, plane_bytes, plane_bytes, shift, size, kopts);
            return;
        }
        const int L0 = static_cast<int>(std::countr_zero(size));
        const int b = 31 - static_cast<int>(std::countl_zero(q));
        const uint32_t half_b = 1u << b;
        const uint32_t step_b = half_b << 1;
        const uint32_t num_groups = size / step_b;

        // 1. Inverse stages 0 .. b - 1: Fused 2-stage Planar GF(2^16) Tower Radix-4!
        int stage = 0;
        if ((b & 1) != 0) {
            for (uint32_t grp = 0; grp < num_groups; ++grp) {
                const uint32_t orig_g = grp * step_b;
                const uint32_t w_g = grp * half_b;
                for (uint32_t blk = 0; blk < half_b; blk += 2u) {
                    const TowerTwiddle tw = make_tower_twiddle(slice_tw16(0, q, orig_g + blk), alpha);
                    const size_t o0 = static_cast<size_t>(w_g + blk) * plane_bytes;
                    const size_t o1 = static_cast<size_t>(w_g + blk + 1u) * plane_bytes;
                    tower_butterfly_inv_planar_avx2(in_lo + o0, in_hi + o0,
                                                    in_lo + o1, in_hi + o1, plane_bytes, tw);
                }
            }
            stage = 1;
        }
        for (; stage + 1 < b; stage += 2) {
            const int s_lo = stage;
            const uint32_t half = 1u << s_lo;
            const uint32_t step = half << 2;
            for (uint32_t grp = 0; grp < num_groups; ++grp) {
                const uint32_t orig_g = grp * step_b;
                const uint32_t w_g = grp * half_b;
                for (uint32_t blk = 0; blk < half_b; blk += step) {
                    const TowerTwiddle tw_hi = make_tower_twiddle(slice_tw16(s_lo + 1, q, orig_g + blk), alpha);
                    const TowerTwiddle tw_0  = make_tower_twiddle(slice_tw16(s_lo, q, orig_g + blk), alpha);
                    const TowerTwiddle tw_1  = make_tower_twiddle(slice_tw16(s_lo, q, orig_g + blk + 2u * half), alpha);
                    for (uint32_t i = 0; i < half; ++i) {
                        const size_t o0 = static_cast<size_t>(w_g + blk + i) * plane_bytes;
                        const size_t o1 = static_cast<size_t>(w_g + blk + half + i) * plane_bytes;
                        const size_t o2 = static_cast<size_t>(w_g + blk + 2u * half + i) * plane_bytes;
                        const size_t o3 = static_cast<size_t>(w_g + blk + 3u * half + i) * plane_bytes;
                        tower_r4_inv_planar_avx2(in_lo + o0, in_hi + o0,
                                                 in_lo + o1, in_hi + o1,
                                                 in_lo + o2, in_hi + o2,
                                                 in_lo + o3, in_hi + o3,
                                                 plane_bytes, tw_hi, tw_0, tw_1);
                    }
                }
            }
        }

        // 2. Inverse stage b: 1-mul Frobenius unfold (size/2 GF(2^16) -> size GF(2^8)!)
        uint32_t in_p = 0;
        for (uint32_t blk = 0; blk < size; blk += step_b) {
            const uint16_t m16 = slice_tw16(b, q, blk);
            assert(tower_hi(m16) == 1u);
            const uint8_t m0 = tower_lo(m16);
            for (uint32_t i = 0; i < half_b; ++i) {
                frob_unfold_1mul_avx2(out_work8 + static_cast<size_t>(blk + i) * plane_bytes,
                                      out_work8 + static_cast<size_t>(blk + half_b + i) * plane_bytes,
                                      in_lo + static_cast<size_t>(in_p) * plane_bytes,
                                      in_hi + static_cast<size_t>(in_p) * plane_bytes,
                                      plane_bytes, m0);
                ++in_p;
            }
        }

        // 3. Inverse stages b + 1 .. L0 - 1: PURE GF(2^8) butterflies (O(1) twiddles!)
        struct SliceGroup { int s0; int width; StageRadix rad; };
        SliceGroup groups[8];
        int ng = 0;
        int s = L0 - 1;
        while (s > b) {
            const int rem = s - b;
            const StageRadix rad = desired_radix_for_stage(kopts, s, rem);
            if (rad == StageRadix::Radix8 && rem >= 3) {
                groups[ng++] = {s - 2, 3, StageRadix::Radix8};
                s -= 3;
            } else if ((rad == StageRadix::Radix4_Cantor || rad == StageRadix::Radix4_DecoupledF4) &&
                       rem >= 2 && !should_peel_r2_for_f4(ctx8, rad, s, b + 1)) {
                groups[ng++] = {s - 1, 2, rad};
                s -= 2;
            } else {
                groups[ng++] = {s, 1, StageRadix::Radix2};
                s -= 1;
            }
        }
        for (int g = ng - 1; g >= 0; --g) {
            const int s0 = groups[g].s0;
            const StageRadix rad = groups[g].rad;
            if (groups[g].width == 3) {
                const uint32_t sub = 1u << s0;
                const uint32_t step = sub << 3;
                const size_t sub_stride = static_cast<size_t>(sub) * plane_bytes;
                for (uint32_t blk = 0; blk < size; blk += step) {
                    const uint8_t w2 = tower_lo(slice_tw16(s0 + 2, q, blk));
                    const uint8_t w1_0 = tower_lo(slice_tw16(s0 + 1, q, blk));
                    const uint8_t w1_1 = tower_lo(slice_tw16(s0 + 1, q, blk + (4u << s0)));
                    const uint8_t w0_0 = tower_lo(slice_tw16(s0, q, blk));
                    const uint8_t w0_1 = tower_lo(slice_tw16(s0, q, blk + (2u << s0)));
                    const uint8_t w0_2 = tower_lo(slice_tw16(s0, q, blk + (4u << s0)));
                    const uint8_t w0_3 = tower_lo(slice_tw16(s0, q, blk + (6u << s0)));
                    for (uint32_t i = 0; i < sub; ++i) {
                        gf8_r8_inv_loop(out_work8 + static_cast<size_t>(blk + i) * plane_bytes,
                                        sub_stride, plane_bytes, w2, w1_0, w1_1, w0_0, w0_1, w0_2, w0_3);
                    }
                }
            } else if (groups[g].width == 2) {
                const uint32_t sub = 1u << s0;
                const uint32_t step = sub << 2;
                const size_t sub_stride = static_cast<size_t>(sub) * plane_bytes;
                const uint8_t om = ctx8.f4_omega[static_cast<size_t>(s0)];
                for (uint32_t blk = 0; blk < size; blk += step) {
                    const uint8_t w_hi = tower_lo(slice_tw16(s0 + 1, q, blk));
                    const uint8_t w0 = tower_lo(slice_tw16(s0, q, blk));
                    const uint8_t w1 = tower_lo(slice_tw16(s0, q, blk + (2u << s0)));
                    for (uint32_t i = 0; i < sub; ++i) {
                        if (rad == StageRadix::Radix4_DecoupledF4 && om != 0u) {
                            gf8_r4_decoupled_f4_inv_loop(out_work8 + static_cast<size_t>(blk + i) * plane_bytes,
                                                         sub_stride, plane_bytes, w0, om, 0u);
                        } else {
                            gf8_r4_cantor_inv_loop(out_work8 + static_cast<size_t>(blk + i) * plane_bytes,
                                                   sub_stride, plane_bytes, w_hi, w0, w1, 0u);
                        }
                    }
                }
            } else {
                const uint32_t half = 1u << s0;
                const uint32_t step = half << 1;
                for (uint32_t blk = 0; blk < size; blk += step) {
                    const uint16_t m16 = slice_tw16(s0, q, blk);
                    assert(tower_hi(m16) == 0u);
                    const uint8_t m8 = tower_lo(m16);
                    for (uint32_t i = 0; i < half; ++i) {
                        gf8_r2_inv_loop(out_work8 + static_cast<size_t>(blk + i) * plane_bytes,
                                        out_work8 + static_cast<size_t>(blk + half + i) * plane_bytes,
                                        plane_bytes, m8, kopts.unroll_factor, 0u, false);
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Cooperative Multi-Slice Forward / Inverse FAFFT on [shift .. shift + size)
    //   Uses +64B skewed sl_stride (eliminates L1d set aliasing!), in-place slice
    //   forward (0 w8 memcpys!), output-pruned upper FFT, and per-slice skipping!
    // ------------------------------------------------------------------------
    template <typename NeedSliceFn, typename EmitOrbitFn, typename EmitHasseFn>
    void faf_forward_coop(uint8_t* coeffs_slab,
                          uint32_t shift,
                          uint32_t size,
                          size_t plane_bytes,
                          uint8_t* team_scratch,
                          uint32_t tid,
                          uint32_t team_size,
                          SpinBarrier* bar,
                          NeedSliceFn&& need_slice,
                          EmitOrbitFn&& emit_orbit,
                          EmitHasseFn&& emit_hasse,
                          uint8_t* per_thread_deriv_acc = nullptr,
                          uint8_t* out_slice0 = nullptr) const noexcept {
        assert(size >= 256u);
        const int L = static_cast<int>(std::countr_zero(size));
        const uint32_t num_slices = size >> 8;
        const size_t sl_stride = v3a_slice_stride(plane_bytes);

        uint32_t last_needed_sl = 0u;
        for (uint32_t sl = 0u; sl < num_slices; ++sl) {
            const uint32_t q = (shift >> 8) + sl;
            const bool want = (per_thread_deriv_acc != nullptr) ||
                              (q == 0u && out_slice0 != nullptr) ||
                              static_cast<bool>(need_slice(sl));
            if (want) last_needed_sl = sl + 1u;
        }
        if (last_needed_sl == 0u) return;

        // Top stages L - 1 down to 8: 100% PURE GF(2^8) with +64B skewed sl_stride!
        if (L > 8) {
            const uint32_t up_out_lim = (last_needed_sl <= (num_slices >> 1))
                ? next_pow2_u32(last_needed_sl) : 0u;
            for (uint32_t r = tid; r < 256u; r += team_size) {
                gf8_lch_fft_slab(ctx8, coeffs_slab + static_cast<size_t>(r) * plane_bytes,
                                 sl_stride, plane_bytes, shift >> 8, num_slices, top_kopts,
                                 0u, up_out_lim);
            }
            team_sync(bar);
        }

        uint8_t* my_buf = team_scratch + static_cast<size_t>(tid) * kV3AThreadScratchRows * plane_bytes;
        uint8_t* lo_buf = my_buf;
        uint8_t* hi_buf = my_buf + 128u * plane_bytes;
        uint8_t* my_dacc = (per_thread_deriv_acc != nullptr)
            ? (per_thread_deriv_acc + static_cast<size_t>(tid) * 256u * plane_bytes) : nullptr;

        for (uint32_t sl = tid; sl < last_needed_sl; sl += team_size) {
            const uint32_t sl_shift = shift + (sl << 8);
            const uint32_t q = sl_shift >> 8;
            uint8_t* sl_ptr = coeffs_slab + static_cast<size_t>(sl) * sl_stride;
            if (q == 0u) {
                if (out_slice0 != nullptr) {
                    std::memcpy(out_slice0, sl_ptr, 256u * plane_bytes);
                }
                if (!need_slice(sl)) continue;
                faf_slice_forward(sl_ptr, lo_buf, hi_buf, sl_shift, 256u, plane_bytes);
                for (uint32_t r = 0; r < 256u; ++r) {
                    emit_hasse(r, sl_ptr + static_cast<size_t>(r) * plane_bytes);
                }
            } else {
                if (my_dacc != nullptr) {
                    const uint8_t a1_inv = gf256_inv(ctx8.points[q]);
                    gf8_xor_scale_acc_avx2(my_dacc, sl_ptr, 256u * plane_bytes, a1_inv);
                }
                if (!need_slice(sl)) continue;
                faf_slice_forward(sl_ptr, lo_buf, hi_buf, sl_shift, 256u, plane_bytes);
                const uint32_t b = 31u - static_cast<uint32_t>(std::countl_zero(q));
                const uint32_t half_b = 1u << b;
                const uint32_t step_b = half_b << 1;
                uint32_t pos = 0;
                for (uint32_t r_blk = 0; r_blk < 256u; r_blk += step_b) {
                    for (uint32_t i = 0; i < half_b; ++i) {
                        const uint32_t coord = sl_shift + r_blk + i;
                        emit_orbit(coord,
                                   lo_buf + static_cast<size_t>(pos) * plane_bytes,
                                   hi_buf + static_cast<size_t>(pos) * plane_bytes);
                        ++pos;
                    }
                }
            }
        }
        team_sync(bar);
    }

    template <typename LoadOrbitFn, typename LoadHasseFn>
    void faf_inverse_coop(uint8_t* coeffs_slab,
                          uint32_t shift,
                          uint32_t size,
                          size_t plane_bytes,
                          uint8_t* team_scratch,
                          uint32_t tid,
                          uint32_t team_size,
                          SpinBarrier* bar,
                          LoadOrbitFn&& load_orbit,
                          LoadHasseFn&& load_hasse,
                          uint8_t* per_thread_deriv_acc = nullptr,
                          uint8_t* out_slice0 = nullptr) const noexcept {
        assert(size >= 256u);
        const int L = static_cast<int>(std::countr_zero(size));
        const uint32_t num_slices = size >> 8;
        const size_t sl_stride = v3a_slice_stride(plane_bytes);

        uint8_t* my_buf = team_scratch + static_cast<size_t>(tid) * kV3AThreadScratchRows * plane_bytes;
        uint8_t* lo_buf = my_buf;
        uint8_t* hi_buf = my_buf + 128u * plane_bytes;
        uint8_t* my_dacc = (per_thread_deriv_acc != nullptr)
            ? (per_thread_deriv_acc + static_cast<size_t>(tid) * 256u * plane_bytes) : nullptr;

        for (uint32_t sl = tid; sl < num_slices; sl += team_size) {
            const uint32_t sl_shift = shift + (sl << 8);
            const uint32_t q = sl_shift >> 8;
            uint8_t* sl_ptr = coeffs_slab + static_cast<size_t>(sl) * sl_stride;
            if (q == 0u) {
                for (uint32_t r = 0; r < 256u; ++r) {
                    load_hasse(r, sl_ptr + static_cast<size_t>(r) * plane_bytes);
                }
                faf_slice_inverse(lo_buf, hi_buf, sl_ptr, sl_shift, 256u, plane_bytes);
                if (out_slice0 != nullptr) {
                    std::memcpy(out_slice0, sl_ptr, 256u * plane_bytes);
                }
            } else {
                const uint32_t b = 31u - static_cast<uint32_t>(std::countl_zero(q));
                const uint32_t half_b = 1u << b;
                const uint32_t step_b = half_b << 1;
                uint32_t pos = 0;
                bool any_nz = false;
                for (uint32_t r_blk = 0; r_blk < 256u; r_blk += step_b) {
                    for (uint32_t i = 0; i < half_b; ++i) {
                        const uint32_t coord = sl_shift + r_blk + i;
                        uint8_t* lp = lo_buf + static_cast<size_t>(pos) * plane_bytes;
                        uint8_t* hp = hi_buf + static_cast<size_t>(pos) * plane_bytes;
                        if (load_orbit(coord, lp, hp)) {
                            any_nz = true;
                        } else {
                            std::memset(lp, 0, plane_bytes);
                            std::memset(hp, 0, plane_bytes);
                        }
                        ++pos;
                    }
                }
                if (!any_nz) {
                    std::memset(sl_ptr, 0, 256u * plane_bytes);
                } else {
                    faf_slice_inverse(lo_buf, hi_buf, sl_ptr, sl_shift, 256u, plane_bytes);
                    if (my_dacc != nullptr) {
                        const uint8_t a1_inv = gf256_inv(ctx8.points[q]);
                        gf8_xor_scale_acc_avx2(my_dacc, sl_ptr, 256u * plane_bytes, a1_inv);
                    }
                }
            }
        }
        team_sync(bar);

        // Inverse top stages 8 .. L - 1: 100% PURE GF(2^8) with +64B skewed sl_stride!
        if (L > 8) {
            for (uint32_t r = tid; r < 256u; r += team_size) {
                gf8_lch_ifft_slab(ctx8, coeffs_slab + static_cast<size_t>(r) * plane_bytes,
                                  sl_stride, plane_bytes, shift >> 8, num_slices, top_kopts);
            }
            team_sync(bar);
        }
    }

    // Fast 1-pass slice-structured LCH formal derivative on `size` coeffs (skewed sl_stride!)
    void cantor_formal_deriv_coop(uint8_t* __restrict dst,
                                  const uint8_t* __restrict src,
                                  uint32_t size,
                                  size_t plane_bytes,
                                  uint32_t tid,
                                  uint32_t team_size,
                                  SpinBarrier* bar) const noexcept {
        const uint32_t num_slices = size >> 8;
        const int log_sl = static_cast<int>(std::countr_zero(num_slices));
        const size_t sl_stride = v3a_slice_stride(plane_bytes);
        const size_t sz256 = 256u * plane_bytes;
        for (uint32_t sl = tid; sl < num_slices; sl += team_size) {
            uint8_t* d_sl = dst + static_cast<size_t>(sl) * sl_stride;
            const uint8_t* s_sl = src + static_cast<size_t>(sl) * sl_stride;
            // Lower 8 bits (j = 0..7): 1-pass register-accumulated LCH formal deriv inside L1d!
            gf8_lch_formal_deriv_slab(ctx8, d_sl, s_sl, plane_bytes, plane_bytes, 256u);
            // Upper bits (j = 8..8+log_sl-1): contiguous 256*plane_bytes slice XOR/MAC!
            for (int m = 0; m < log_sl; ++m) {
                const uint32_t bit = 1u << m;
                if ((sl & bit) == 0u) {
                    const uint8_t cb = ctx8.c_bar[static_cast<size_t>(m)];
                    const uint8_t* peer = src + static_cast<size_t>(sl | bit) * sl_stride;
                    if (cb == 1u) gf8_xor_avx2(d_sl, peer, sz256);
                    else if (cb != 0u) gf8_xor_scale_acc_avx2(d_sl, peer, sz256, cb);
                }
            }
        }
        team_sync(bar);
    }

    // Exact Hasse derivatives H^[0..3] on a single 256-entry GF(2^8) Cantor LCH poly
    void hasse_derivs_256_vec(const uint8_t* in256,
                              uint8_t* h0, uint8_t* h1, uint8_t* h2, uint8_t* h3,
                              size_t plane_bytes) const noexcept {
        const size_t sz = 256u * plane_bytes;
        std::memcpy(h0, in256, sz);
        std::memset(h1, 0, sz);
        std::memset(h2, 0, sz);
        std::memset(h3, 0, sz);
        for (int j = 0; j < 8; ++j) {
            const uint32_t bit = 1u << j;
            const uint8_t l1 = ctx8.s_t1[static_cast<size_t>(j)];
            const uint8_t l2 = ctx8.s_t2[static_cast<size_t>(j)];
            for (uint32_t i = 0; i < 256u; ++i) {
                if ((i & bit) == 0u) continue;
                const uint32_t ip = i ^ bit;
                const size_t oi = static_cast<size_t>(i) * plane_bytes;
                const size_t oip = static_cast<size_t>(ip) * plane_bytes;
                gf8_xor_scale_acc_avx2(h1 + oip, h0 + oi, plane_bytes, l1);
                if (l2 != 0u) gf8_xor_scale_acc_avx2(h2 + oip, h0 + oi, plane_bytes, l2);
                gf8_xor_scale_acc_avx2(h2 + oip, h1 + oi, plane_bytes, l1);
                if (l2 != 0u) gf8_xor_scale_acc_avx2(h3 + oip, h1 + oi, plane_bytes, l2);
                gf8_xor_scale_acc_avx2(h3 + oip, h2 + oi, plane_bytes, l1);
            }
        }
    }

    // Evaluate F^[0..max_ord](beta) on GF(2^8) from `size = 2^n` LCH coeffs (skewed sl_stride!)
    void eval_main_hasse_on_gf8_vec(const uint8_t* main_coeffs,
                                    uint32_t size,
                                    int max_ord,
                                    size_t plane_bytes,
                                    uint8_t* out_hd[4],
                                    uint8_t* scratch_8x256) const noexcept {
        const uint32_t num_q = size >> 8;
        const size_t sl_stride = v3a_slice_stride(plane_bytes);
        const size_t sz = 256u * plane_bytes;
        uint8_t* A[4] = {
            scratch_8x256 + 0u * sz, scratch_8x256 + 1u * sz,
            scratch_8x256 + 2u * sz, scratch_8x256 + 3u * sz
        };
        uint8_t* hd[4] = {
            scratch_8x256 + 4u * sz, scratch_8x256 + 5u * sz,
            scratch_8x256 + 6u * sz, scratch_8x256 + 7u * sz
        };
        for (int m = 0; m <= max_ord; ++m) {
            std::memset(out_hd[m], 0, sz);
            const auto& sp = top_taylor_sparse[static_cast<size_t>(m)];
            bool first_written = false;
            for (const auto& sc : sp) {
                if (sc.q >= num_q) break;
                const uint8_t* qptr = main_coeffs + static_cast<size_t>(sc.q) * sl_stride;
                if (!first_written) {
                    if (sc.c == 1u) std::memcpy(A[m], qptr, sz);
                    else gf8_scale_avx2(A[m], qptr, sz, sc.c);
                    first_written = true;
                } else {
                    if (sc.c == 1u) gf8_xor_avx2(A[m], qptr, sz);
                    else gf8_xor_scale_acc_avx2(A[m], qptr, sz, sc.c);
                }
            }
            if (!first_written) std::memset(A[m], 0, sz);
        }
        for (int m = 0; m <= max_ord; ++m) {
            hasse_derivs_256_vec(A[m], hd[0], hd[1], hd[2], hd[3], plane_bytes);
            for (int k = m; k <= max_ord; ++k) {
                gf8_xor_avx2(out_hd[k], hd[k - m], sz);
            }
        }
        for (int k = 0; k <= max_ord; ++k) {
            gf8_lch_fft_slab(ctx8, out_hd[k], plane_bytes, plane_bytes, 0u, 256u, kopts);
        }
    }

    // ------------------------------------------------------------------------
    // Locator Views & Preparation (Zero Heap Allocations!)
    // ------------------------------------------------------------------------
    struct PureLocator {
        const uint16_t* lam = nullptr;
        const uint16_t* lam_d_inv = nullptr;
        const uint8_t* is_erased = nullptr;
        const uint8_t* is_virt = nullptr;
        std::array<uint8_t, 256> slice_has_erased_all{};
        std::array<uint8_t, 256> slice_has_erased_data{};
        std::array<uint8_t, 256> slice_has_surv_virt{};
        bool has_erased_data = false;
        bool need_parity_reencode = false;
    };

    struct HybridLocator {
        const uint16_t* lam_orb_surv = nullptr;
        const uint16_t* lam_orb_d_inv = nullptr;
        const uint8_t* is_erased_orb = nullptr;
        std::array<uint8_t, 256> slice_has_erased_all{};
        std::array<uint8_t, 256> slice_has_erased_data{};
        uint8_t lam_h0[256]{};
        uint8_t lam_h1[256]{};
        uint8_t lam_h2_inv[256]{};
        uint8_t lam_h3[256]{};
        uint8_t is_erased_hasse[256]{};
        uint32_t total_erased = 0;
        uint32_t alg5_S = 0;
        bool use_alg5 = false;
        bool need_orb_rec = false;
        bool need_hasse_rec = false;
    };

    void prepare_pure_locator(const uint8_t* erased_mask, DecodeMode mode,
                              uint8_t* loc_ws, PureLocator& loc) const noexcept {
        uint8_t* ptr = loc_ws;
        uint16_t* lam_w = reinterpret_cast<uint16_t*>(ptr);
        ptr += align64_sz(static_cast<size_t>(parent_pts) * sizeof(uint16_t));
        uint16_t* lam_d_inv_w = reinterpret_cast<uint16_t*>(ptr);
        ptr += align64_sz(static_cast<size_t>(parent_pts) * sizeof(uint16_t));
        uint8_t* is_erased_w = ptr;
        ptr += align64_sz(static_cast<size_t>(parent_pts));
        uint8_t* is_virt_w = ptr;
        ptr += align64_sz(static_cast<size_t>(parent_pts));
        uint32_t* erased_idx = reinterpret_cast<uint32_t*>(ptr);
        ptr += align64_sz(static_cast<size_t>(parent_pts) * sizeof(uint32_t));
        uint32_t* fwht_scratch = reinterpret_cast<uint32_t*>(ptr);
        ptr += align64_sz(static_cast<size_t>(parent_pts) * sizeof(uint32_t));
        uint16_t* fwht_out = reinterpret_cast<uint16_t*>(ptr);

        loc.lam = lam_w;
        loc.lam_d_inv = lam_d_inv_w;
        loc.is_erased = is_erased_w;
        loc.is_virt = is_virt_w;

        std::memset(is_erased_w, 0, parent_pts);
        std::memset(is_virt_w, 0, parent_pts);
        loc.slice_has_erased_all.fill(0u);
        loc.slice_has_erased_data.fill(0u);
        loc.slice_has_surv_virt.fill(0u);
        loc.has_erased_data = false;
        loc.need_parity_reencode = false;

        for (uint32_t s = 0; s < N; ++s) {
            if (erased_mask[s] != 0u) {
                const uint32_t rel = slot_coord[s] - base_shift;
                is_erased_w[rel] = 1u;
                loc.slice_has_erased_all[rel >> 8] = 1u;
                if (s < K) {
                    loc.has_erased_data = true;
                    loc.slice_has_erased_data[rel >> 8] = 1u;
                } else if (mode == DecodeMode::RecoverAllErased) {
                    loc.need_parity_reencode = true;
                }
            }
        }
        if (profile == Regime2ARateProfile::LowRate) {
            for (uint32_t coord : parent_orbits) {
                const uint32_t rel = coord - base_shift;
                if (rel >= block_pts && coord_to_shard[rel] < 0) is_erased_w[rel] = 1u;
            }
        } else if (profile == Regime2ARateProfile::HighRate) {
            for (uint32_t coord : parent_orbits) {
                const uint32_t rel = coord - base_shift;
                if (rel < block_pts && coord_to_shard[rel] < 0) is_erased_w[rel] = 1u;
            }
        } else {
            for (uint32_t coord : parent_orbits) {
                const uint32_t rel = coord - base_shift;
                if (coord_to_shard[rel] < 0) is_erased_w[rel] = 1u;
            }
        }

        std::memcpy(is_virt_w, is_erased_w, parent_pts);
        const uint8_t* active = is_erased_w;
        if (profile == Regime2ARateProfile::HighRate) {
            uint32_t cnt = 0;
            for (uint32_t coord : parent_orbits) cnt += is_virt_w[coord - base_shift];
            const uint32_t target = block_pts >> 1;
            for (uint32_t s = K; s < N && cnt < target; ++s) {
                const uint32_t rel = slot_coord[s] - base_shift;
                if (!is_virt_w[rel]) { is_virt_w[rel] = 1u; ++cnt; }
            }
            for (uint32_t s = K; s > 0u && cnt < target; --s) {
                const uint32_t rel = slot_coord[s - 1u] - base_shift;
                if (!is_virt_w[rel]) { is_virt_w[rel] = 1u; ++cnt; }
            }
            assert(cnt == target);
            active = is_virt_w;
            for (uint32_t coord : parent_orbits) {
                const uint32_t rel = coord - base_shift;
                if (rel < block_pts && !is_virt_w[rel]) {
                    loc.slice_has_surv_virt[rel >> 8] = 1u;
                }
            }
        }

        size_t n_e = 0;
        for (uint32_t coord : parent_orbits) {
            const uint32_t rel = coord - base_shift;
            if (active[rel]) {
                erased_idx[n_e++] = rel;
                erased_idx[n_e++] = faf_conjugate_idx(coord) - base_shift;
            }
        }

        const FwhtGF16Table& tab = *fwht_tab;
        fwht_locator_active_parent_gf16(tab, log16_by_idx.data(), fwht_ker_scaled.data(),
                                        parent_pts, erased_idx, n_e, fwht_scratch, fwht_out);
        for (uint32_t coord : parent_orbits) {
            const uint32_t rel = coord - base_shift;
            const uint16_t v = fwht_out[rel];
            if (active[rel]) {
                lam_w[rel] = 0u;
                lam_d_inv_w[rel] = fast_tower_inv(tab, v);
            } else {
                lam_w[rel] = v;
                lam_d_inv_w[rel] = 0u;
            }
        }
    }

    void prepare_hybrid_locator(const uint8_t* erased_mask, DecodeMode mode,
                                uint8_t* loc_ws, HybridLocator& loc,
                                bool* out_need_orb_all = nullptr,
                                bool* out_need_orb_data = nullptr,
                                bool* out_need_hasse_all = nullptr,
                                bool* out_need_hasse_data = nullptr) const noexcept {
        uint8_t* ptr = loc_ws;
        uint16_t* lam_orb_surv_w = reinterpret_cast<uint16_t*>(ptr);
        ptr += align64_sz(static_cast<size_t>(parent_pts) * sizeof(uint16_t));
        uint16_t* lam_orb_d_inv_w = reinterpret_cast<uint16_t*>(ptr);
        ptr += align64_sz(static_cast<size_t>(parent_pts) * sizeof(uint16_t));
        uint8_t* is_erased_orb_w = ptr;
        ptr += align64_sz(static_cast<size_t>(parent_pts));
        uint32_t* erased_orb_idx = reinterpret_cast<uint32_t*>(ptr);
        ptr += align64_sz(static_cast<size_t>(parent_pts) * sizeof(uint32_t));
        uint32_t* erased_h_idx = reinterpret_cast<uint32_t*>(ptr);
        ptr += align64_sz(256u * sizeof(uint32_t));
        uint32_t* fwht_scratch = reinterpret_cast<uint32_t*>(ptr);
        ptr += align64_sz(static_cast<size_t>(parent_pts) * sizeof(uint32_t));
        uint16_t* lo_all = reinterpret_cast<uint16_t*>(ptr);
        ptr += align64_sz(static_cast<size_t>(parent_pts) * sizeof(uint16_t));
        uint16_t* lh_all = reinterpret_cast<uint16_t*>(ptr);

        loc.lam_orb_surv = lam_orb_surv_w;
        loc.lam_orb_d_inv = lam_orb_d_inv_w;
        loc.is_erased_orb = is_erased_orb_w;
        loc.slice_has_erased_all.fill(0u);
        loc.slice_has_erased_data.fill(0u);

        std::memset(is_erased_orb_w, 0, parent_pts);
        std::memset(loc.is_erased_hasse, 0, 256u);
        bool need_orb_all = false, need_orb_data = false;
        bool need_hasse_all = false, need_hasse_data = false;

        for (uint32_t coord : parent_orbits) {
            if (coord_to_shard[coord] >= 0) continue;
            bool is_punctured = true;
            if (hybrid_direct_high) is_punctured = (coord < block_pts);
            else if (hybrid_direct_low) is_punctured = (coord < (parent_pts >> 1));
            if (is_punctured) is_erased_orb_w[coord] = 1u;
        }
        for (uint32_t r = 0; r < 256u; ++r) {
            if (hasse_to_shard[r] < 0) loc.is_erased_hasse[r] = 1u;
        }
        for (uint32_t s = 0; s < N; ++s) {
            if (erased_mask[s] != 0u) {
                if (slot_is_hasse[s]) {
                    loc.is_erased_hasse[slot_coord[s]] = 1u;
                    need_hasse_all = true;
                    if (s < K) need_hasse_data = true;
                } else {
                    const uint32_t coord = slot_coord[s];
                    is_erased_orb_w[coord] = 1u;
                    need_orb_all = true;
                    loc.slice_has_erased_all[coord >> 8] = 1u;
                    if (s < K) {
                        need_orb_data = true;
                        loc.slice_has_erased_data[coord >> 8] = 1u;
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

        size_t n_e_orb_both = 0;
        for (uint32_t coord : parent_orbits) {
            if (is_erased_orb_w[coord]) {
                erased_orb_idx[n_e_orb_both++] = coord;
                erased_orb_idx[n_e_orb_both++] = faf_conjugate_idx(coord);
            }
        }
        size_t n_e_h = 0;
        for (uint32_t r = 0; r < 256u; ++r) {
            if (loc.is_erased_hasse[r]) erased_h_idx[n_e_h++] = r;
        }
        loc.total_erased = static_cast<uint32_t>((n_e_orb_both / 2u) + n_e_h);
        loc.alg5_S = std::max<uint32_t>(next_pow2_u32(2u * loc.total_erased), 256u);
        loc.use_alg5 = (loc.alg5_S < parent_pts);

        const FwhtGF16Table& tab = *fwht_tab;
        fwht_locator_active_parent_gf16(tab, log16_by_idx.data(), fwht_ker_scaled.data(),
                                        parent_pts, erased_orb_idx, n_e_orb_both, fwht_scratch, lo_all);
        fwht_locator_active_parent_gf16(tab, log16_by_idx.data(), fwht_ker_scaled.data(),
                                        parent_pts, erased_h_idx, n_e_h, fwht_scratch, lh_all);

        for (uint32_t coord : parent_orbits) {
            const uint16_t lh = lh_all[coord];
            const uint16_t val = tower_mul(lo_all[coord], tower_square(lh, alpha), alpha);
            if (is_erased_orb_w[coord]) {
                lam_orb_surv_w[coord] = 0u;
                lam_orb_d_inv_w[coord] = fast_tower_inv(tab, val);
            } else {
                lam_orb_surv_w[coord] = val;
                lam_orb_d_inv_w[coord] = 0u;
            }
        }

        // 32-lane VEX GFNI Hasse log-derivative (replaces 256 x n_e_orb scalar gf256_div!)
        // Reuse erased_orb_idx (4 * parent_pts bytes >= 2 * (parent_pts / 2) bytes!) for t_e and n_e!
        const size_t n_e_orb = n_e_orb_both / 2u;
        uint8_t* t_e = reinterpret_cast<uint8_t*>(fwht_scratch);
        uint8_t* n_e = t_e + (parent_pts >> 1);
        for (size_t i = 0; i < n_e_orb; ++i) {
            const uint16_t xi = pts16[erased_orb_idx[2u * i]];
            t_e[i] = tower_hi(xi);
            n_e[i] = tower_norm(xi, alpha);
        }
        alignas(32) uint8_t log_der[256];
        hasse_log_deriv_gfni(beta_256.data(), beta2_256.data(), t_e, n_e, n_e_orb, log_der);

        for (uint32_t r = 0; r < 256u; ++r) {
            const uint8_t lo_val = tower_lo(lo_all[r]);
            const uint8_t lo_der = gf256_mul(lo_val, log_der[r]);
            const uint8_t lh_r = tower_lo(lh_all[r]);
            const uint8_t lh_r2 = gf256_square(lh_r);
            if (loc.is_erased_hasse[r]) {
                loc.lam_h0[r] = 0u;
                loc.lam_h1[r] = 0u;
                loc.lam_h2_inv[r] = gf256_inv(gf256_mul(lo_val, lh_r2));
                loc.lam_h3[r] = gf256_mul(lo_der, lh_r2);
            } else {
                loc.lam_h0[r] = gf256_mul(lo_val, lh_r2);
                loc.lam_h1[r] = gf256_mul(lo_der, lh_r2);
                loc.lam_h2_inv[r] = 0u;
                loc.lam_h3[r] = 0u;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Unified Store-or-Verify Egress Helpers (0 external R*v_tile buffer!)
    // ------------------------------------------------------------------------
    inline void emit_shard_gf16(uint8_t* dst_or_rec,
                                const uint8_t* lo,
                                const uint8_t* hi,
                                size_t plane_bytes,
                                const V3aVerifyCtx* vctx) const noexcept {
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

    inline void emit_reveal_orbit_gf16(uint8_t* dst_or_rec,
                                       const uint8_t* lo,
                                       const uint8_t* hi,
                                       size_t plane_bytes,
                                       const TowerTwiddle& tw,
                                       const V3aVerifyCtx* vctx) const noexcept {
        if (!vctx) {
            v3b_reveal_store_orbit_gf16_avx2(dst_or_rec, lo, hi, plane_bytes, wire_is_planar, tw,
                                             0u, use_nt_stores);
            return;
        }
        if (vctx->mismatch->load(std::memory_order_relaxed) != 0u) return;
        constexpr size_t kChunkPlane = 2048u;
        alignas(64) uint8_t vbuf[2u * kChunkPlane];
        for (size_t off_p = 0u; off_p < plane_bytes; off_p += kChunkPlane) {
            const size_t cp = std::min(kChunkPlane, plane_bytes - off_p);
            v3b_reveal_store_orbit_gf16_avx2(vbuf, lo + off_p, hi + off_p, cp, wire_is_planar, tw,
                                             0u, false);
            if (vctx->sec->xor_cmp_or_reduce(vbuf, dst_or_rec + 2u * off_p, 2u * cp) != 0u) {
                vctx->mismatch->store(1u, std::memory_order_relaxed);
                return;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Per-Tile Encode (Direct Low/High for both Pure-Orbit & Hybrid Mode!)
    //   parity_write_mask: optional length-M mask for strict const-safety!
    // ------------------------------------------------------------------------
    CHEETAH_NOINLINE void encode_tile_coop(V3aPtrSlice data_shards,
                                            uint8_t* const* parity_shards,
                                            const void* const* verify_rec_shards,
                                            size_t byte_off,
                                            size_t plane_bytes,
                                            uint8_t* slot_ws,
                                            uint32_t tid,
                                            uint32_t team_size,
                                            SpinBarrier* bar,
                                            const uint8_t* parity_write_mask = nullptr,
                                            const V3aVerifyCtx* vctx = nullptr) const noexcept {
        auto parity_ptr = [&](uint32_t p_idx) noexcept -> uint8_t* {
            return (vctx && verify_rec_shards)
                       ? const_cast<uint8_t*>(static_cast<const uint8_t*>(verify_rec_shards[p_idx]))
                       : parity_shards[p_idx];
        };
        const size_t work_pts = hybrid_mode ? (hybrid_direct_high ? block_pts : (parent_pts >> 1)) : block_pts;
        const size_t slab_sz = v3a_slab_bytes(work_pts, plane_bytes);
        uint8_t* slabA = slot_ws;
        uint8_t* slabB = slabA + slab_sz;
        uint8_t* team_scratch = slabB + slab_sz;
        uint8_t* aux_ws = team_scratch + align64_sz(static_cast<size_t>(team_size) * kV3AThreadScratchRows * plane_bytes);

        auto should_write_parity = [&](uint32_t p_idx) noexcept -> bool {
            return (parity_write_mask == nullptr) || (parity_write_mask[p_idx] != 0u);
        };

        auto slice_has_target_parity = [&](uint32_t sl_shift) noexcept -> bool {
            const uint32_t rel0 = sl_shift - base_shift;
            for (uint32_t r = 0u; r < 256u; ++r) {
                const int32_t s = coord_to_shard[rel0 + r];
                if (s >= static_cast<int32_t>(K) && should_write_parity(static_cast<uint32_t>(s) - K)) {
                    return true;
                }
            }
            return false;
        };

        auto any_target_hasse = [&]() noexcept -> bool {
            if (num_hasse == 0u) return false;
            for (uint32_t r = 0u; r < 256u; ++r) {
                const int32_t s = hasse_to_shard[r];
                if (s >= static_cast<int32_t>(K) && should_write_parity(static_cast<uint32_t>(s) - K)) {
                    return true;
                }
            }
            return false;
        };

        auto load_data = [&](uint32_t coord, uint8_t* lo, uint8_t* hi) -> bool {
            const int32_t s = coord_to_shard[coord - base_shift];
            if (s < 0 || static_cast<uint32_t>(s) >= K) return false;
            load_shard_gf16_planar_avx2(lo, hi, data_shards.get(static_cast<uint32_t>(s)) + byte_off,
                                         plane_bytes, wire_is_planar);
            return true;
        };

        const size_t vecs = slab_sz / 32u;
        const size_t b0 = (tid * (vecs / team_size) + std::min<size_t>(tid, vecs % team_size)) * 32u;
        const size_t cnt = ((vecs / team_size) + (tid < (vecs % team_size) ? 1u : 0u)) * 32u;

        if (hybrid_mode && hybrid_direct_low) {
            const uint32_t half_pts = parent_pts >> 1;
            const bool need_hasse = any_target_hasse();
            faf_inverse_coop(slabA, half_pts, half_pts, plane_bytes, team_scratch, tid, team_size, bar,
                             load_data, [](uint32_t, uint8_t*) {});
            if (need_hasse) {
                if (cnt > 0u) std::memcpy(slabB + b0, slabA + b0, cnt);
                team_sync(bar);
            }
            uint8_t* fwd_slab = need_hasse ? slabB : slabA;

            uint8_t* h0_ev = aux_ws;
            uint8_t* h1_ev = aux_ws + 256u * plane_bytes;
            uint8_t* hd_sc = aux_ws + 4u * 256u * plane_bytes;
            faf_forward_coop(
                fwd_slab, 0u, half_pts, plane_bytes, team_scratch, tid, team_size, bar,
                [&](uint32_t sl) { return (sl == 0u) ? need_hasse : slice_has_target_parity(sl << 8); },
                [&](uint32_t coord, const uint8_t* lo, const uint8_t* hi) {
                    const int32_t s = coord_to_shard[coord];
                    if (s >= static_cast<int32_t>(K)) {
                        const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                        if (should_write_parity(p_idx)) {
                            emit_shard_gf16(parity_ptr(p_idx) + byte_off, lo, hi, plane_bytes, vctx);
                        }
                    }
                },
                [&](uint32_t r, const uint8_t* lo) {
                    std::memcpy(h0_ev + static_cast<size_t>(r) * plane_bytes, lo, plane_bytes);
                });

            if (need_hasse && tid == 0u) {
                uint8_t* out_hd[4] = {
                    aux_ws + 2u * 256u * plane_bytes, h1_ev, nullptr, nullptr
                };
                eval_main_hasse_on_gf8_vec(slabA, half_pts, 1, plane_bytes, out_hd, hd_sc);
                for (uint32_t r = 0; r < 256u; ++r) {
                    const int32_t s = hasse_to_shard[r];
                    if (s >= static_cast<int32_t>(K)) {
                        const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                        if (should_write_parity(p_idx)) {
                            emit_shard_gf16(parity_ptr(p_idx) + byte_off,
                                            h0_ev + static_cast<size_t>(r) * plane_bytes,
                                            h1_ev + static_cast<size_t>(r) * plane_bytes,
                                            plane_bytes, vctx);
                        }
                    }
                }
            }
            team_sync(bar);
            return;
        }

        if (hybrid_mode && hybrid_direct_high) {
            const bool need_hasse = any_target_hasse();
            if (cnt > 0u) std::memset(slabA + b0, 0, cnt);
            uint8_t* dacc_arr = aux_ws;
            uint8_t* h0_ev = dacc_arr + align64_sz(static_cast<size_t>(team_size) * 256u * plane_bytes);
            uint8_t* slice0 = h0_ev + 256u * plane_bytes;
            uint8_t* hd_tmp = slice0 + 256u * plane_bytes;
            if (need_hasse) {
                std::memset(dacc_arr + static_cast<size_t>(tid) * 256u * plane_bytes, 0, 256u * plane_bytes);
            }
            team_sync(bar);

            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                faf_inverse_coop(slabB, blk * block_pts, block_pts, plane_bytes,
                                 team_scratch, tid, team_size, bar,
                                 load_data, [](uint32_t, uint8_t*) {},
                                 need_hasse ? dacc_arr : nullptr, nullptr);
                if (cnt > 0u) gf8_xor_avx2(slabA + b0, slabB + b0, cnt);
                team_sync(bar);
            }

            faf_forward_coop(
                slabA, 0u, block_pts, plane_bytes, team_scratch, tid, team_size, bar,
                [&](uint32_t sl) { return (sl == 0u) ? need_hasse : slice_has_target_parity(sl << 8); },
                [&](uint32_t coord, const uint8_t* lo, const uint8_t* hi) {
                    const int32_t s = coord_to_shard[coord];
                    if (s >= static_cast<int32_t>(K)) {
                        const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                        if (should_write_parity(p_idx)) {
                            emit_shard_gf16(parity_ptr(p_idx) + byte_off, lo, hi, plane_bytes, vctx);
                        }
                    }
                },
                [&](uint32_t r, const uint8_t* lo) {
                    if (need_hasse) {
                        std::memcpy(h0_ev + static_cast<size_t>(r) * plane_bytes, lo, plane_bytes);
                    }
                },
                need_hasse ? dacc_arr : nullptr,
                need_hasse ? slice0 : nullptr);

            if (need_hasse && tid == 0u) {
                const size_t sz = 256u * plane_bytes;
                for (uint32_t t = 1u; t < team_size; ++t) {
                    gf8_xor_avx2(dacc_arr, dacc_arr + static_cast<size_t>(t) * sz, sz);
                }
                hasse_derivs_256_vec(slice0, hd_tmp, hd_tmp + sz, hd_tmp + 2u * sz, hd_tmp + 3u * sz, plane_bytes);
                gf8_xor_avx2(dacc_arr, hd_tmp + sz, sz);
                if (sn_kappa[static_cast<size_t>(n_dim)] != 0u) {
                    gf8_xor_scale_acc_avx2(dacc_arr, slice0, sz, sn_kappa[static_cast<size_t>(n_dim)]);
                }
                gf8_lch_fft_slab(ctx8, dacc_arr, plane_bytes, plane_bytes, 0u, 256u, kopts);
                for (uint32_t r = 0; r < 256u; ++r) {
                    const int32_t s = hasse_to_shard[r];
                    if (s >= static_cast<int32_t>(K)) {
                        const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                        if (should_write_parity(p_idx)) {
                            emit_shard_gf16(parity_ptr(p_idx) + byte_off,
                                            h0_ev + static_cast<size_t>(r) * plane_bytes,
                                            dacc_arr + static_cast<size_t>(r) * plane_bytes,
                                            plane_bytes, vctx);
                        }
                    }
                }
            }
            team_sync(bar);
            return;
        }

        // Pure-Orbit Sigma_{p+1} Mode (LowRate / HighRate)
        if (profile == Regime2ARateProfile::LowRate) {
            faf_inverse_coop(slabA, base_shift, block_pts, plane_bytes,
                             team_scratch, tid, team_size, bar,
                             load_data, [](uint32_t, uint8_t*) {});
            const uint32_t blk_slices = block_pts >> 8;
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t blk_shift = base_shift + blk * block_pts;
                bool blk_has_par = false;
                for (uint32_t sl = 0u; sl < blk_slices; ++sl) {
                    if (slice_has_target_parity(blk_shift + (sl << 8))) { blk_has_par = true; break; }
                }
                if (!blk_has_par) continue;
                if (cnt > 0u) std::memcpy(slabB + b0, slabA + b0, cnt);
                team_sync(bar);
                faf_forward_coop(
                    slabB, blk_shift, block_pts, plane_bytes,
                    team_scratch, tid, team_size, bar,
                    [&](uint32_t sl) { return slice_has_target_parity(blk_shift + (sl << 8)); },
                    [&](uint32_t coord, const uint8_t* lo, const uint8_t* hi) {
                        const int32_t s = coord_to_shard[coord - base_shift];
                        if (s >= static_cast<int32_t>(K)) {
                            const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                            if (should_write_parity(p_idx)) {
                                emit_shard_gf16(parity_ptr(p_idx) + byte_off, lo, hi, plane_bytes,
                                                vctx);
                            }
                        }
                    },
                    [](uint32_t, const uint8_t*) {});
            }
            return;
        }

        // Pure-Orbit HighRate
        if (cnt > 0u) std::memset(slabA + b0, 0, cnt);
        team_sync(bar);
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            faf_inverse_coop(slabB, base_shift + blk * block_pts, block_pts, plane_bytes,
                             team_scratch, tid, team_size, bar,
                             load_data, [](uint32_t, uint8_t*) {});
            if (cnt > 0u) gf8_xor_avx2(slabA + b0, slabB + b0, cnt);
            team_sync(bar);
        }
        faf_forward_coop(
            slabA, base_shift, block_pts, plane_bytes, team_scratch, tid, team_size, bar,
            [&](uint32_t sl) { return slice_has_target_parity(base_shift + (sl << 8)); },
            [&](uint32_t coord, const uint8_t* lo, const uint8_t* hi) {
                const int32_t s = coord_to_shard[coord - base_shift];
                if (s >= static_cast<int32_t>(K)) {
                    const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                    if (should_write_parity(p_idx)) {
                        emit_shard_gf16(parity_ptr(p_idx) + byte_off, lo, hi, plane_bytes, vctx);
                    }
                }
            },
            [](uint32_t, const uint8_t*) {});
    }

    uint32_t detect_single_data_block_erasure(const uint8_t* erased_mask,
                                              uint32_t erased_cnt,
                                              uint32_t erased_data_cnt) const noexcept {
        if (hybrid_mode || profile != Regime2ARateProfile::HighRate || M != (block_pts >> 1)) {
            return 0u;
        }
        if (erased_data_cnt == 0u || erased_cnt != erased_data_cnt) return 0u;
        uint32_t target_blk = 0u;
        for (uint32_t s = 0u; s < K; ++s) {
            if (erased_mask[s] != 0u) {
                const uint32_t blk = (slot_coord[s] - base_shift) / block_pts;
                if (blk == 0u) return 0u;
                if (target_blk == 0u) target_blk = blk;
                else if (target_blk != blk) return 0u;
            }
        }
        return target_blk;
    }

    // Exact Single-Block Coset Recovery for Pure HighRate (0 FWHT, 0 GF(2^16) muls, 100% encode speed!):
    //   Q_{target_blk} = Q_0 ^ XOR_{b != 0, b != target_blk} Q_b
    CHEETAH_NOINLINE void recover_single_blk_tile_coop(uint8_t* const* shards,
                                                        const uint8_t* erased_mask,
                                                        uint32_t target_blk,
                                                        size_t byte_off,
                                                        size_t plane_bytes,
                                                        uint8_t* slot_ws,
                                                        uint32_t tid,
                                                        uint32_t team_size,
                                                        SpinBarrier* bar) const noexcept {
        const size_t slab_sz = v3a_slab_bytes(block_pts, plane_bytes);
        uint8_t* slabA = slot_ws;
        uint8_t* slabB = slabA + slab_sz;
        uint8_t* team_scratch = slabB + slab_sz;

        const size_t vecs = slab_sz / 32u;
        const size_t b0 = (tid * (vecs / team_size) + std::min<size_t>(tid, vecs % team_size)) * 32u;
        const size_t cnt = ((vecs / team_size) + (tid < (vecs % team_size) ? 1u : 0u)) * 32u;

        if (cnt > 0u) std::memset(slabA + b0, 0, cnt);
        team_sync(bar);

        auto load_surviving = [&](uint32_t coord, uint8_t* lo, uint8_t* hi) -> bool {
            const int32_t s = coord_to_shard[coord - base_shift];
            if (s < 0) return false;
            load_shard_gf16_planar_avx2(lo, hi, shards[s] + byte_off, plane_bytes, wire_is_planar);
            return true;
        };

        for (uint32_t blk = 0u; blk < num_blocks; ++blk) {
            if (blk == target_blk) continue;
            const uint32_t blk_rel = blk * block_pts;
            bool blk_has_shard = false;
            for (uint32_t r = 0u; r < block_pts; ++r) {
                if (coord_to_shard[blk_rel + r] >= 0) { blk_has_shard = true; break; }
            }
            if (!blk_has_shard) continue;
            faf_inverse_coop(slabB, base_shift + blk_rel, block_pts, plane_bytes,
                             team_scratch, tid, team_size, bar,
                             load_surviving, [](uint32_t, uint8_t*) {});
            if (cnt > 0u) gf8_xor_avx2(slabA + b0, slabB + b0, cnt);
            team_sync(bar);
        }

        const uint32_t tgt_shift = base_shift + target_blk * block_pts;
        faf_forward_coop(
            slabA, tgt_shift, block_pts, plane_bytes, team_scratch, tid, team_size, bar,
            [&](uint32_t sl) -> bool {
                const uint32_t rel0 = (tgt_shift - base_shift) + (sl << 8);
                for (uint32_t r = 0u; r < 256u; ++r) {
                    const int32_t s = coord_to_shard[rel0 + r];
                    if (s >= 0 && erased_mask[s] != 0u) return true;
                }
                return false;
            },
            [&](uint32_t coord, const uint8_t* lo, const uint8_t* hi) {
                const int32_t s = coord_to_shard[coord - base_shift];
                if (s >= 0 && erased_mask[s] != 0u) {
                    store_shard_gf16_planar_avx2(
                        shards[s] + byte_off, lo, hi, plane_bytes, wire_is_planar, use_nt_stores);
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
        const size_t wp = block_pts;
        const size_t base_off = encode_fallback_ws_bytes() + align64_sz(locator_ws_bytes());
        uint8_t* base_ws = workspace.data() + base_off;
        const size_t avail_ws = workspace.capacity_bytes() - base_off;
        const bool use_pool = (pool != nullptr && pool->num_threads() > 1u &&
                               strat != ParallelStrategy::SingleThread);
        const size_t num_stripes = shard_bytes / 64u;

        auto run_single = [&]() noexcept {
            size_t p_tile = choose_plane_tile_for(wp, shard_bytes, ParallelStrategy::SingleThread, 1u);
            while (p_tile > 32u && !v3a_slot_fits_one(slot_ws_bytes_for(wp, p_tile, 1u), avail_ws)) {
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

        if (!use_pool) {
            run_single();
            return CodecStatus::Ok;
        }

        if (strat == ParallelStrategy::ShardChunkParallel && num_stripes >= 2u) {
            const uint32_t req_slots = static_cast<uint32_t>(std::min<size_t>(pool->num_threads(), num_stripes));
            size_t p_tile = choose_plane_tile_for(wp, shard_bytes, strat, req_slots);
            size_t s_sz = 0u;
            bool s_ok = v3a_slot_aligned(slot_ws_bytes_for(wp, p_tile, 1u), s_sz);
            while (p_tile > 32u && (!s_ok || !v3a_slots_fit(req_slots, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v3a_slot_aligned(slot_ws_bytes_for(wp, p_tile, 1u), s_sz);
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
                    const size_t s_beg = v3a_mul_div_u32(num_stripes, cb, active_slots);
                    const size_t s_end = v3a_mul_div_u32(num_stripes, ce, active_slots);
                    const size_t sb = s_beg * 64u;
                    const size_t se = std::min(shard_bytes, s_end * 64u);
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
            size_t p_tile = choose_plane_tile_for(wp, shard_bytes, ParallelStrategy::Hybrid2DCCD, n_ccds);
            size_t s_sz = 0u;
            bool s_ok = v3a_slot_aligned(slot_ws_bytes_for(wp, p_tile, max_team), s_sz);
            while (p_tile > 32u && (!s_ok || !v3a_slots_fit(n_ccds, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v3a_slot_aligned(slot_ws_bytes_for(wp, p_tile, max_team), s_sz);
            }
            if (s_ok && v3a_slots_fit(n_ccds, s_sz, avail_ws)) {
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
            size_t p_tile = choose_plane_tile_for(wp, shard_bytes, ParallelStrategy::ButterflyParallel, 1u);
            while (p_tile > 32u && !v3a_slot_fits_one(slot_ws_bytes_for(wp, p_tile, team_sz), avail_ws)) {
                p_tile = shrink_plane_tile_32(p_tile);
            }
            if (!v3a_slot_fits_one(slot_ws_bytes_for(wp, p_tile, team_sz), avail_ws)) {
                run_single();
                return CodecStatus::Ok;
            }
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
    // Per-Tile Decode — Pure-Orbit Sigma_{p+1} Mode (Alg-4, Alg-5, MidRateFull)
    // ------------------------------------------------------------------------
    CHEETAH_NOINLINE void decode_pure_tile_coop(uint8_t* const* shards,
                                                 const uint8_t* erased_mask,
                                                 const PureLocator& loc,
                                                 DecodeMode mode,
                                                 size_t byte_off,
                                                 size_t plane_bytes,
                                                 uint8_t* slot_ws,
                                                 uint32_t tid,
                                                 uint32_t team_size,
                                                 SpinBarrier* bar,
                                                 const V3aVerifyCtx* vctx = nullptr) const noexcept {
        const size_t slab_sz = v3a_slab_bytes(block_pts, plane_bytes);
        uint8_t* slabA = slot_ws;
        uint8_t* slabB = slabA + slab_sz;
        uint8_t* team_scratch = slabB + slab_sz;

        const size_t vecs = slab_sz / 32u;
        const size_t b0 = (tid * (vecs / team_size) + std::min<size_t>(tid, vecs % team_size)) * 32u;
        const size_t cnt = ((vecs / team_size) + (tid < (vecs % team_size) ? 1u : 0u)) * 32u;

        const auto& sl_need_out = (mode == DecodeMode::RecoverAllErased)
            ? loc.slice_has_erased_all : loc.slice_has_erased_data;

        if (profile == Regime2ARateProfile::MidRateFull) {
            faf_inverse_coop(
                slabA, base_shift, parent_pts, plane_bytes, team_scratch, tid, team_size, bar,
                [&](uint32_t coord, uint8_t* lo, uint8_t* hi) -> bool {
                    const uint32_t rel = coord - base_shift;
                    if (loc.is_erased[rel]) return false;
                    const int32_t s = coord_to_shard[rel];
                    if (s < 0) return false;
                    const TowerTwiddle tw = make_tower_twiddle(loc.lam[rel], alpha);
                    v3b_load_orbit_weighted_gf16_avx2(lo, hi, shards[s] + byte_off, plane_bytes,
                                                      wire_is_planar, 0u, tw);
                    return true;
                },
                [](uint32_t, uint8_t*) {});
            cantor_formal_deriv_coop(slabB, slabA, parent_pts, plane_bytes, tid, team_size, bar);
            faf_forward_coop(
                slabB, base_shift, parent_pts, plane_bytes, team_scratch, tid, team_size, bar,
                [&](uint32_t sl) { return sl_need_out[sl] != 0u; },
                [&](uint32_t coord, const uint8_t* lo, const uint8_t* hi) {
                    const uint32_t rel = coord - base_shift;
                    if (!loc.is_erased[rel]) return;
                    const int32_t s = coord_to_shard[rel];
                    if (s < 0) return;
                    if (mode == DecodeMode::RecoverDataOnly && static_cast<uint32_t>(s) >= K) return;
                    const TowerTwiddle tw = make_tower_twiddle(loc.lam_d_inv[rel], alpha);
                    emit_reveal_orbit_gf16(shards[s] + byte_off, lo, hi, plane_bytes, tw, vctx);
                },
                [](uint32_t, const uint8_t*) {});
            return;
        }

        if (profile == Regime2ARateProfile::LowRate) {
            if (loc.has_erased_data) {
                faf_inverse_coop(
                    slabB, base_shift, block_pts, plane_bytes, team_scratch, tid, team_size, bar,
                    [&](uint32_t coord, uint8_t* lo, uint8_t* hi) -> bool {
                        const uint32_t rel = coord - base_shift;
                        if (loc.is_erased[rel]) return false;
                        const int32_t s = coord_to_shard[rel];
                        if (s < 0) return false;
                        const TowerTwiddle tw = make_tower_twiddle(loc.lam[rel], alpha);
                        v3b_load_orbit_weighted_gf16_avx2(lo, hi, shards[s] + byte_off, plane_bytes,
                                                          wire_is_planar, 0u, tw);
                        return true;
                    },
                    [](uint32_t, uint8_t*) {});
                cantor_formal_deriv_coop(slabA, slabB, block_pts, plane_bytes, tid, team_size, bar);

                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    faf_inverse_coop(
                        slabB, base_shift + blk * block_pts, block_pts, plane_bytes,
                        team_scratch, tid, team_size, bar,
                        [&](uint32_t coord, uint8_t* lo, uint8_t* hi) -> bool {
                            const uint32_t rel = coord - base_shift;
                            if (loc.is_erased[rel]) return false;
                            const int32_t s = coord_to_shard[rel];
                            if (s < 0) return false;
                            const TowerTwiddle tw = make_tower_twiddle(loc.lam[rel], alpha);
                            v3b_load_orbit_weighted_gf16_avx2(lo, hi, shards[s] + byte_off, plane_bytes,
                                                              wire_is_planar, 0u, tw);
                            return true;
                        },
                        [](uint32_t, uint8_t*) {});
                    const uint16_t s_sh = eval_s16(blk_dim, pts16[blk * block_pts]);
                    assert(tower_hi(s_sh) == 0u);
                    const uint8_t factor = gf256_div(ctx8.c[static_cast<size_t>(blk_dim - 8)], tower_lo(s_sh));
                    if (cnt > 0u) gf8_xor_scale_acc_avx2(slabA + b0, slabB + b0, cnt, factor);
                    team_sync(bar);
                }

                faf_forward_coop(
                    slabA, base_shift, block_pts, plane_bytes, team_scratch, tid, team_size, bar,
                    [&](uint32_t sl) { return loc.slice_has_erased_data[sl] != 0u; },
                    [&](uint32_t coord, const uint8_t* lo, const uint8_t* hi) {
                        const uint32_t rel = coord - base_shift;
                        if (!loc.is_erased[rel]) return;
                        const int32_t s = coord_to_shard[rel];
                        if (s < 0 || static_cast<uint32_t>(s) >= K) return;
                        const TowerTwiddle tw = make_tower_twiddle(loc.lam_d_inv[rel], alpha);
                        emit_reveal_orbit_gf16(shards[s] + byte_off, lo, hi, plane_bytes, tw, vctx);
                    },
                    [](uint32_t, const uint8_t*) {});
            }
            if (loc.need_parity_reencode) {
                encode_tile_coop(V3aPtrSlice{const_cast<const uint8_t* const*>(shards), nullptr},
                                 shards + K, nullptr, byte_off, plane_bytes, slot_ws, tid,
                                 team_size, bar, erased_mask + K, vctx);
            }
            return;
        }

        // Pure-Orbit Alg-5 High-Rate Decoder
        if (loc.has_erased_data) {
            if (cnt > 0u) std::memset(slabA + b0, 0, cnt);
            team_sync(bar);
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                faf_inverse_coop(
                    slabB, base_shift + blk * block_pts, block_pts, plane_bytes,
                    team_scratch, tid, team_size, bar,
                    [&](uint32_t coord, uint8_t* lo, uint8_t* hi) -> bool {
                        const uint32_t rel = coord - base_shift;
                        if (loc.is_virt[rel]) return false;
                        const int32_t s = coord_to_shard[rel];
                        if (s < 0) return false;
                        load_shard_gf16_planar_avx2(lo, hi, shards[s] + byte_off, plane_bytes, wire_is_planar);
                        return true;
                    },
                    [](uint32_t, uint8_t*) {});
                if (cnt > 0u) gf8_xor_avx2(slabA + b0, slabB + b0, cnt);
                team_sync(bar);
            }

            auto compact_blk0_rank = [&](uint32_t rel) noexcept -> uint32_t {
                const uint32_t b = static_cast<uint32_t>(n_dim - 8);
                const uint32_t lo_mask = (1u << b) - 1u;
                const uint32_t r = rel & 255u;
                const uint32_t cr = ((r >> (b + 1u)) << b) | (r & lo_mask);
                return ((rel >> 8) << 7) | cr;
            };
            uint8_t* z0_lo = slabB;
            uint8_t* z0_hi = slabB + (block_pts >> 1) * plane_bytes;

            faf_forward_coop(
                slabA, base_shift, block_pts, plane_bytes, team_scratch, tid, team_size, bar,
                [&](uint32_t sl) { return loc.slice_has_surv_virt[sl] != 0u; },
                [&](uint32_t coord, const uint8_t* h_lo, const uint8_t* h_hi) {
                    const uint32_t rel = coord - base_shift;
                    if (loc.is_virt[rel]) return;
                    const uint32_t rank = compact_blk0_rank(rel);
                    uint8_t* zlo = z0_lo + static_cast<size_t>(rank) * plane_bytes;
                    uint8_t* zhi = z0_hi + static_cast<size_t>(rank) * plane_bytes;
                    const int32_t s = coord_to_shard[rel];
                    if (s >= 0) {
                        load_shard_gf16_planar_avx2(zlo, zhi, shards[s] + byte_off, plane_bytes, wire_is_planar);
                        gf8_xor_avx2(zlo, h_lo, plane_bytes);
                        gf8_xor_avx2(zhi, h_hi, plane_bytes);
                    } else {
                        std::memcpy(zlo, h_lo, plane_bytes);
                        std::memcpy(zhi, h_hi, plane_bytes);
                    }
                    const TowerTwiddle tw = make_tower_twiddle(loc.lam[rel], alpha);
                    tower_mul_planar_const_avx2(zlo, zhi, zlo, zhi, plane_bytes, tw);
                },
                [](uint32_t, const uint8_t*) {});

            faf_inverse_coop(
                slabA, base_shift, block_pts, plane_bytes, team_scratch, tid, team_size, bar,
                [&](uint32_t coord, uint8_t* lo, uint8_t* hi) -> bool {
                    const uint32_t rel = coord - base_shift;
                    if (loc.is_virt[rel]) return false;
                    const uint32_t rank = compact_blk0_rank(rel);
                    std::memcpy(lo, z0_lo + static_cast<size_t>(rank) * plane_bytes, plane_bytes);
                    std::memcpy(hi, z0_hi + static_cast<size_t>(rank) * plane_bytes, plane_bytes);
                    return true;
                },
                [](uint32_t, uint8_t*) {});

            const uint32_t blk_slices = block_pts >> 8;
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t blk_rel = blk * block_pts;
                const uint32_t blk_sl0 = blk * blk_slices;
                bool has_missing = false;
                for (uint32_t sl = 0u; sl < blk_slices; ++sl) {
                    if (loc.slice_has_erased_data[blk_sl0 + sl]) { has_missing = true; break; }
                }
                if (!has_missing) continue;
                if (cnt > 0u) std::memcpy(slabB + b0, slabA + b0, cnt);
                team_sync(bar);
                const uint16_t s_blk = eval_s16(blk_dim, pts16[blk * block_pts]);
                assert(tower_hi(s_blk) == 0u);
                const uint8_t blk_factor = gf256_div(ctx8.c[static_cast<size_t>(blk_dim - 8)], tower_lo(s_blk));
                faf_forward_coop(
                    slabB, base_shift + blk_rel, block_pts, plane_bytes,
                    team_scratch, tid, team_size, bar,
                    [&](uint32_t sl) { return loc.slice_has_erased_data[blk_sl0 + sl] != 0u; },
                    [&](uint32_t coord, const uint8_t* lo, const uint8_t* hi) {
                        const uint32_t rel = coord - base_shift;
                        if (!loc.is_erased[rel]) return;
                        const int32_t s = coord_to_shard[rel];
                        if (s < 0 || static_cast<uint32_t>(s) >= K) return;
                        const uint16_t reveal = tower_mul(blk_factor, loc.lam_d_inv[rel], alpha);
                        const TowerTwiddle tw = make_tower_twiddle(reveal, alpha);
                        emit_reveal_orbit_gf16(shards[s] + byte_off, lo, hi, plane_bytes, tw, vctx);
                    },
                    [](uint32_t, const uint8_t*) {});
            }
        }
        if (loc.need_parity_reencode) {
            encode_tile_coop(V3aPtrSlice{const_cast<const uint8_t* const*>(shards), nullptr},
                             shards + K, nullptr, byte_off, plane_bytes, slot_ws, tid, team_size,
                             bar, erased_mask + K, vctx);
        }
    }

    // ------------------------------------------------------------------------
    // Per-Tile Decode — Hybrid Orbit + Multiplicity-2 Hasse Mode!
    // ------------------------------------------------------------------------
    CHEETAH_NOINLINE void decode_hybrid_tile_coop(uint8_t* const* shards,
                                                   const HybridLocator& loc,
                                                   DecodeMode mode,
                                                   size_t byte_off,
                                                   size_t plane_bytes,
                                                   uint8_t* slot_ws,
                                                   uint32_t tid,
                                                   uint32_t team_size,
                                                   SpinBarrier* bar,
                                                   const V3aVerifyCtx* vctx = nullptr) const noexcept {
        const size_t sz256 = 256u * plane_bytes;
        const size_t slab_sz = v3a_slab_bytes(parent_pts, plane_bytes);
        uint8_t* slabA = slot_ws;
        uint8_t* slabB = slabA + slab_sz;
        uint8_t* team_scratch = slabB + slab_sz;
        uint8_t* aux_ws = team_scratch + align64_sz(static_cast<size_t>(team_size) * kV3AThreadScratchRows * plane_bytes);
        uint8_t* dacc_arr = aux_ws;
        uint8_t* hws = dacc_arr + align64_sz(static_cast<size_t>(team_size) * sz256);

        uint8_t* my_tmp = team_scratch + (static_cast<size_t>(tid) * kV3AThreadScratchRows + 256u) * plane_bytes;

        const auto& sl_need_out = (mode == DecodeMode::RecoverAllErased)
            ? loc.slice_has_erased_all : loc.slice_has_erased_data;

        if (loc.use_alg5) {
            const uint32_t S = loc.alg5_S;
            const int s_dim = (S > 0u) ? static_cast<int>(std::countr_zero(S)) : 0;
            if (S == 0u || s_dim > 16) return;
            const uint8_t kappa_s = sn_kappa[static_cast<size_t>(s_dim)];
            const uint8_t kappa_n = sn_kappa[static_cast<size_t>(n_dim)];
            const uint32_t n_blks = parent_pts / S;
            const uint32_t s_slices = S >> 8;

            const size_t slab_S = v3a_slab_bytes(S, plane_bytes);
            const size_t vecs_S = slab_S / 32u;
            const size_t b0 = (tid * (vecs_S / team_size) + std::min<size_t>(tid, vecs_S % team_size)) * 32u;
            const size_t cnt = ((vecs_S / team_size) + (tid < (vecs_S % team_size) ? 1u : 0u)) * 32u;

            uint8_t* f_slice0 = hws + 0u * sz256;
            uint8_t* ptilde_top_ev = hws + 1u * sz256;
            uint8_t* h_ev_gf8 = hws + 2u * sz256;
            uint8_t* h_d1_gf8 = hws + 3u * sz256;
            uint8_t* z_d1_gf8 = hws + 4u * sz256;
            uint8_t* z_main_hd[4] = { hws + 5u * sz256, hws + 6u * sz256, hws + 7u * sz256, hws + 8u * sz256 };
            uint8_t* z_top_coeffs = hws + 9u * sz256;
            uint8_t* z_top_ev = hws + 10u * sz256;
            uint8_t* zt_hd[4] = { hws + 11u * sz256, hws + 12u * sz256, hws + 13u * sz256, hws + 14u * sz256 };
            uint8_t* sc8 = hws + 15u * sz256;

            uint8_t* h_main = slabA;
            uint8_t* z_main = slabA + slab_S;
            uint8_t* tmp_inv = slabB;
            uint8_t* h_eval_vs_lo = slabB + slab_S;
            uint8_t* h_eval_vs_hi = h_eval_vs_lo + (S >> 1) * plane_bytes;

            if (cnt > 0u) std::memset(h_main + b0, 0, cnt);
            std::memset(dacc_arr + static_cast<size_t>(tid) * sz256, 0, sz256);
            team_sync(bar);

            for (uint32_t blk = 0u; blk < n_blks; ++blk) {
                faf_inverse_coop(
                    tmp_inv, blk * S, S, plane_bytes, team_scratch, tid, team_size, bar,
                    [&](uint32_t coord, uint8_t* lo, uint8_t* hi) -> bool {
                        if (loc.is_erased_orb[coord]) return false;
                        const int32_t s = coord_to_shard[coord];
                        if (s < 0) return false;
                        load_shard_gf16_planar_avx2(lo, hi, shards[s] + byte_off, plane_bytes, wire_is_planar);
                        return true;
                    },
                    [&](uint32_t r, uint8_t* lo) {
                        if (loc.is_erased_hasse[r]) {
                            std::memset(lo, 0, plane_bytes);
                            return;
                        }
                        const int32_t s = hasse_to_shard[r];
                        assert(s >= 0);
                        load_shard_gf16_planar_avx2(lo, my_tmp, shards[s] + byte_off, plane_bytes, wire_is_planar);
                    },
                    dacc_arr, (blk == 0u) ? f_slice0 : nullptr);
                if (cnt > 0u) gf8_xor_avx2(h_main + b0, tmp_inv + b0, cnt);
                team_sync(bar);
            }

            if (tid == 0u) {
                for (uint32_t t = 1u; t < team_size; ++t) {
                    gf8_xor_avx2(dacc_arr, dacc_arr + static_cast<size_t>(t) * sz256, sz256);
                }
                hasse_derivs_256_vec(f_slice0, zt_hd[0], zt_hd[1], zt_hd[2], zt_hd[3], plane_bytes);
                gf8_xor_avx2(dacc_arr, zt_hd[1], sz256);
                if (kappa_n != 0u) gf8_xor_scale_acc_avx2(dacc_arr, f_slice0, sz256, kappa_n);
                gf8_lch_fft_slab(ctx8, dacc_arr, plane_bytes, plane_bytes, 0u, 256u, kopts);

                for (uint32_t r = 0; r < 256u; ++r) {
                    uint8_t* dst = ptilde_top_ev + static_cast<size_t>(r) * plane_bytes;
                    if (loc.is_erased_hasse[r]) {
                        std::memcpy(dst, dacc_arr + static_cast<size_t>(r) * plane_bytes, plane_bytes);
                    } else {
                        const int32_t s = hasse_to_shard[r];
                        load_shard_gf16_planar_avx2(my_tmp, dst, shards[s] + byte_off, plane_bytes, wire_is_planar);
                        gf8_xor_avx2(dst, dacc_arr + static_cast<size_t>(r) * plane_bytes, plane_bytes);
                    }
                }
                uint8_t* h_hd_out[4] = { h_ev_gf8, h_d1_gf8, nullptr, nullptr };
                eval_main_hasse_on_gf8_vec(h_main, S, 1, plane_bytes, h_hd_out, sc8);
            }
            team_sync(bar);

            auto compact_vs_idx = [](uint32_t coord) noexcept -> uint32_t {
                const uint32_t q = coord >> 8;
                const uint32_t r = coord & 255u;
                const uint32_t b = 31u - static_cast<uint32_t>(std::countl_zero(q));
                const uint32_t lo_mask = (1u << b) - 1u;
                const uint32_t cr = ((r >> (b + 1u)) << b) | (r & lo_mask);
                return (q << 7) | cr;
            };

            if (cnt > 0u) std::memcpy(tmp_inv + b0, h_main + b0, cnt);
            team_sync(bar);
            faf_forward_coop(
                tmp_inv, 0u, S, plane_bytes, team_scratch, tid, team_size, bar,
                [](uint32_t) { return true; },
                [&](uint32_t coord, const uint8_t* lo, const uint8_t* hi) {
                    const uint32_t ci = compact_vs_idx(coord);
                    std::memcpy(h_eval_vs_lo + static_cast<size_t>(ci) * plane_bytes, lo, plane_bytes);
                    std::memcpy(h_eval_vs_hi + static_cast<size_t>(ci) * plane_bytes, hi, plane_bytes);
                },
                [&](uint32_t r, const uint8_t* lo) {
                    std::memcpy(h_ev_gf8 + static_cast<size_t>(r) * plane_bytes, lo, plane_bytes);
                });

            for (uint32_t r = tid; r < 256u; r += team_size) {
                uint8_t* zd = z_d1_gf8 + static_cast<size_t>(r) * plane_bytes;
                if (loc.is_erased_hasse[r]) {
                    std::memset(zd, 0, plane_bytes);
                } else {
                    const size_t ro = static_cast<size_t>(r) * plane_bytes;
                    std::memcpy(zd, h_d1_gf8 + ro, plane_bytes);
                    gf8_xor_avx2(zd, ptilde_top_ev + ro, plane_bytes);
                    gf8_scale_avx2(zd, zd, plane_bytes, loc.lam_h0[r]);
                    gf8_xor_scale_acc_avx2(zd, h_ev_gf8 + ro, plane_bytes, loc.lam_h1[r]);
                }
            }
            team_sync(bar);

            faf_inverse_coop(
                z_main, 0u, S, plane_bytes, team_scratch, tid, team_size, bar,
                [&](uint32_t coord, uint8_t* lo, uint8_t* hi) -> bool {
                    if (loc.is_erased_orb[coord]) return false;
                    const uint32_t ci = compact_vs_idx(coord);
                    const TowerTwiddle tw = make_tower_twiddle(loc.lam_orb_surv[coord], alpha);
                    tower_mul_planar_const_avx2(lo, hi,
                                                h_eval_vs_lo + static_cast<size_t>(ci) * plane_bytes,
                                                h_eval_vs_hi + static_cast<size_t>(ci) * plane_bytes,
                                                plane_bytes, tw);
                    return true;
                },
                [&](uint32_t r, uint8_t* lo) {
                    if (loc.is_erased_hasse[r]) {
                        std::memset(lo, 0, plane_bytes);
                    } else {
                        gf8_scale_avx2(lo, h_ev_gf8 + static_cast<size_t>(r) * plane_bytes,
                                       plane_bytes, loc.lam_h0[r]);
                    }
                });

            if (tid == 0u) {
                const int max_ord = loc.need_hasse_rec ? 3 : 1;
                eval_main_hasse_on_gf8_vec(z_main, S, max_ord, plane_bytes, z_main_hd, sc8);
                std::memcpy(z_top_ev, z_d1_gf8, sz256);
                gf8_xor_avx2(z_top_ev, z_main_hd[1], sz256);
                std::memcpy(z_top_coeffs, z_top_ev, sz256);
                gf8_lch_ifft_slab(ctx8, z_top_coeffs, plane_bytes, plane_bytes, 0u, 256u, kopts);
                if (loc.need_hasse_rec) {
                    hasse_derivs_256_vec(z_top_coeffs, zt_hd[0], zt_hd[1], zt_hd[2], zt_hd[3], plane_bytes);
                    gf8_lch_fft_slab(ctx8, zt_hd[1], plane_bytes, plane_bytes, 0u, 256u, kopts);
                    gf8_lch_fft_slab(ctx8, zt_hd[2], plane_bytes, plane_bytes, 0u, 256u, kopts);
                }
            }
            team_sync(bar);

            for (uint32_t blk = 1u; blk < n_blks; ++blk) {
                const uint32_t blk_shift = blk * S;
                const uint32_t blk_sl0 = blk * s_slices;
                bool has_req = false;
                for (uint32_t sl = 0u; sl < s_slices; ++sl) {
                    if (sl_need_out[blk_sl0 + sl]) { has_req = true; break; }
                }
                if (!has_req) continue;
                const uint16_t s_blk = eval_s16(s_dim, pts16[blk_shift]);
                assert(tower_hi(s_blk) == 0u);
                const uint8_t s_blk_inv = gf256_div(ctx8.c[static_cast<size_t>(s_dim - 8)], tower_lo(s_blk));
                if (cnt > 0u) gf8_scale_avx2(tmp_inv + b0, z_main + b0, cnt, s_blk_inv);
                team_sync(bar);
                for (uint32_t r = tid; r < 256u; r += team_size) {
                    gf8_xor_avx2(tmp_inv + static_cast<size_t>(r) * plane_bytes,
                                 z_top_coeffs + static_cast<size_t>(r) * plane_bytes, plane_bytes);
                }
                team_sync(bar);
                faf_forward_coop(
                    tmp_inv, blk_shift, S, plane_bytes, team_scratch, tid, team_size, bar,
                    [&](uint32_t sl) { return sl_need_out[blk_sl0 + sl] != 0u; },
                    [&](uint32_t coord, const uint8_t* lo, const uint8_t* hi) {
                        if (!loc.is_erased_orb[coord]) return;
                        const int32_t s = coord_to_shard[coord];
                        if (s < 0) return;
                        if (mode == DecodeMode::RecoverDataOnly && static_cast<uint32_t>(s) >= K) return;
                        const TowerTwiddle tw = make_tower_twiddle(loc.lam_orb_d_inv[coord], alpha);
                        emit_reveal_orbit_gf16(shards[s] + byte_off, lo, hi, plane_bytes, tw, vctx);
                    },
                    [](uint32_t, const uint8_t*) {});
            }

            bool blk0_req = false;
            for (uint32_t sl = 1u; sl < s_slices; ++sl) {
                if (sl_need_out[sl]) { blk0_req = true; break; }
            }
            if (blk0_req) {
                cantor_formal_deriv_coop(tmp_inv, z_main, S, plane_bytes, tid, team_size, bar);
                for (uint32_t r = tid; r < 256u; r += team_size) {
                    gf8_xor_avx2(tmp_inv + static_cast<size_t>(r) * plane_bytes,
                                 z_top_coeffs + static_cast<size_t>(r) * plane_bytes, plane_bytes);
                }
                team_sync(bar);
                faf_forward_coop(
                    tmp_inv, 0u, S, plane_bytes, team_scratch, tid, team_size, bar,
                    [&](uint32_t sl) { return sl > 0u && sl_need_out[sl] != 0u; },
                    [&](uint32_t coord, const uint8_t* lo, const uint8_t* hi) {
                        if (!loc.is_erased_orb[coord]) return;
                        const int32_t s = coord_to_shard[coord];
                        if (s < 0) return;
                        if (mode == DecodeMode::RecoverDataOnly && static_cast<uint32_t>(s) >= K) return;
                        uint8_t* mlo = const_cast<uint8_t*>(lo);
                        uint8_t* mhi = const_cast<uint8_t*>(hi);
                        const TowerTwiddle tw = make_tower_twiddle(loc.lam_orb_d_inv[coord], alpha);
                        tower_mul_planar_const_avx2(mlo, mhi, mlo, mhi, plane_bytes, tw);
                        const uint32_t ci = compact_vs_idx(coord);
                        gf8_xor_avx2(mlo, h_eval_vs_lo + static_cast<size_t>(ci) * plane_bytes, plane_bytes);
                        gf8_xor_avx2(mhi, h_eval_vs_hi + static_cast<size_t>(ci) * plane_bytes, plane_bytes);
                        emit_shard_gf16(shards[s] + byte_off, mlo, mhi, plane_bytes, vctx);
                    },
                    [](uint32_t, const uint8_t*) {});
            }

            if (loc.need_hasse_rec) {
                uint8_t* q0 = my_tmp;
                uint8_t* q1 = my_tmp + plane_bytes;
                uint8_t* p0 = my_tmp + 2u * plane_bytes;
                uint8_t* p1 = my_tmp + 3u * plane_bytes;
                uint8_t* tmp = my_tmp + 4u * plane_bytes;
                for (uint32_t r = tid; r < 256u; r += team_size) {
                    if (!loc.is_erased_hasse[r]) continue;
                    const int32_t s = hasse_to_shard[r];
                    if (s < 0) continue;
                    if (mode == DecodeMode::RecoverDataOnly && static_cast<uint32_t>(s) >= K) continue;
                    const size_t ro = static_cast<size_t>(r) * plane_bytes;
                    const uint8_t inv_l2 = loc.lam_h2_inv[r];
                    const uint8_t l2 = gf256_inv(inv_l2);
                    const uint8_t l3 = loc.lam_h3[r];
                    std::memcpy(q0, z_main_hd[2] + ro, plane_bytes);
                    gf8_xor_avx2(q0, zt_hd[1] + ro, plane_bytes);
                    if (kappa_s != 0u) gf8_xor_scale_acc_avx2(q0, z_top_ev + ro, plane_bytes, kappa_s);
                    std::memcpy(q1, z_main_hd[3] + ro, plane_bytes);
                    gf8_xor_avx2(q1, zt_hd[2] + ro, plane_bytes);
                    if (kappa_s != 0u) gf8_xor_scale_acc_avx2(q1, zt_hd[1] + ro, plane_bytes, kappa_s);
                    gf8_xor_scale_acc_avx2(q0, h_ev_gf8 + ro, plane_bytes, l2);
                    if (kappa_s != 0u) gf8_xor_scale_acc_avx2(q1, q0, plane_bytes, kappa_s);
                    gf8_xor_scale_acc_avx2(q1, h_ev_gf8 + ro, plane_bytes, l3);
                    std::memcpy(tmp, h_d1_gf8 + ro, plane_bytes);
                    gf8_xor_avx2(tmp, ptilde_top_ev + ro, plane_bytes);
                    gf8_xor_scale_acc_avx2(q1, tmp, plane_bytes, l2);
                    gf8_scale_avx2(p0, q0, plane_bytes, inv_l2);
                    std::memcpy(p1, q1, plane_bytes);
                    if (kappa_n != 0u) gf8_xor_scale_acc_avx2(p1, q0, plane_bytes, kappa_n);
                    gf8_xor_scale_acc_avx2(p1, p0, plane_bytes, l3);
                    gf8_scale_avx2(p1, p1, plane_bytes, inv_l2);
                    emit_shard_gf16(shards[s] + byte_off, p0, p1, plane_bytes, vctx);
                }
                team_sync(bar);
            }
            return;
        }

        // Method A: Full-Parent Hybrid Formal+Hasse Decoder
        const uint8_t kappa_n = sn_kappa[static_cast<size_t>(n_dim)];
        uint8_t* phat_h1 = hws + 0u * sz256;
        uint8_t* main_hd[4] = { hws + 1u * sz256, hws + 2u * sz256, hws + 3u * sz256, hws + 4u * sz256 };
        uint8_t* phat_top_ev = hws + 5u * sz256;
        uint8_t* phat_top_c = hws + 6u * sz256;
        uint8_t* top_hd[4] = { hws + 7u * sz256, hws + 8u * sz256, hws + 9u * sz256, hws + 10u * sz256 };
        uint8_t* sc8 = hws + 11u * sz256;

        for (uint32_t r = tid; r < 256u; r += team_size) {
            uint8_t* dst = phat_h1 + static_cast<size_t>(r) * plane_bytes;
            if (loc.is_erased_hasse[r]) {
                std::memset(dst, 0, plane_bytes);
            } else {
                const int32_t s = hasse_to_shard[r];
                assert(s >= 0);
                load_shard_gf16_planar_avx2(my_tmp, my_tmp + plane_bytes, shards[s] + byte_off,
                                            plane_bytes, wire_is_planar);
                gf8_scale_avx2(dst, my_tmp + plane_bytes, plane_bytes, loc.lam_h0[r]);
                gf8_xor_scale_acc_avx2(dst, my_tmp, plane_bytes, loc.lam_h1[r]);
            }
        }
        team_sync(bar);

        faf_inverse_coop(
            slabA, 0u, parent_pts, plane_bytes, team_scratch, tid, team_size, bar,
            [&](uint32_t coord, uint8_t* lo, uint8_t* hi) -> bool {
                if (loc.is_erased_orb[coord]) return false;
                const int32_t s = coord_to_shard[coord];
                if (s < 0) return false;
                const TowerTwiddle tw = make_tower_twiddle(loc.lam_orb_surv[coord], alpha);
                v3b_load_orbit_weighted_gf16_avx2(lo, hi, shards[s] + byte_off, plane_bytes,
                                                  wire_is_planar, 0u, tw);
                return true;
            },
            [&](uint32_t r, uint8_t* lo) {
                if (loc.is_erased_hasse[r]) {
                    std::memset(lo, 0, plane_bytes);
                    return;
                }
                const int32_t s = hasse_to_shard[r];
                assert(s >= 0);
                load_shard_gf16_planar_avx2(lo, my_tmp, shards[s] + byte_off, plane_bytes, wire_is_planar);
                gf8_scale_avx2(lo, lo, plane_bytes, loc.lam_h0[r]);
            });

        if (tid == 0u) {
            const int max_ord = loc.need_hasse_rec ? 3 : 1;
            eval_main_hasse_on_gf8_vec(slabA, parent_pts, max_ord, plane_bytes, main_hd, sc8);
            std::memcpy(phat_top_ev, phat_h1, sz256);
            gf8_xor_avx2(phat_top_ev, main_hd[1], sz256);
            std::memcpy(phat_top_c, phat_top_ev, sz256);
            gf8_lch_ifft_slab(ctx8, phat_top_c, plane_bytes, plane_bytes, 0u, 256u, kopts);
            if (loc.need_hasse_rec) {
                hasse_derivs_256_vec(phat_top_c, top_hd[0], top_hd[1], top_hd[2], top_hd[3], plane_bytes);
                gf8_lch_fft_slab(ctx8, top_hd[1], plane_bytes, plane_bytes, 0u, 256u, kopts);
                gf8_lch_fft_slab(ctx8, top_hd[2], plane_bytes, plane_bytes, 0u, 256u, kopts);
            }
        }
        team_sync(bar);

        if (loc.need_orb_rec) {
            cantor_formal_deriv_coop(slabB, slabA, parent_pts, plane_bytes, tid, team_size, bar);
            for (uint32_t r = tid; r < 256u; r += team_size) {
                gf8_xor_avx2(slabB + static_cast<size_t>(r) * plane_bytes,
                             phat_top_c + static_cast<size_t>(r) * plane_bytes, plane_bytes);
            }
            team_sync(bar);
            faf_forward_coop(
                slabB, 0u, parent_pts, plane_bytes, team_scratch, tid, team_size, bar,
                [&](uint32_t sl) { return sl > 0u && sl_need_out[sl] != 0u; },
                [&](uint32_t coord, const uint8_t* lo, const uint8_t* hi) {
                    if (!loc.is_erased_orb[coord]) return;
                    const int32_t s = coord_to_shard[coord];
                    if (s < 0) return;
                    if (mode == DecodeMode::RecoverDataOnly && static_cast<uint32_t>(s) >= K) return;
                    const TowerTwiddle tw = make_tower_twiddle(loc.lam_orb_d_inv[coord], alpha);
                    emit_reveal_orbit_gf16(shards[s] + byte_off, lo, hi, plane_bytes, tw, vctx);
                },
                [](uint32_t, const uint8_t*) {});
        }

        if (loc.need_hasse_rec) {
            uint8_t* ph2 = my_tmp;
            uint8_t* ph3 = my_tmp + plane_bytes;
            for (uint32_t r = tid; r < 256u; r += team_size) {
                if (!loc.is_erased_hasse[r]) continue;
                const int32_t s = hasse_to_shard[r];
                if (s < 0) continue;
                if (mode == DecodeMode::RecoverDataOnly && static_cast<uint32_t>(s) >= K) continue;
                const size_t ro = static_cast<size_t>(r) * plane_bytes;
                std::memcpy(ph2, main_hd[2] + ro, plane_bytes);
                gf8_xor_avx2(ph2, top_hd[1] + ro, plane_bytes);
                if (kappa_n != 0u) gf8_xor_scale_acc_avx2(ph2, phat_top_ev + ro, plane_bytes, kappa_n);
                std::memcpy(ph3, main_hd[3] + ro, plane_bytes);
                gf8_xor_avx2(ph3, top_hd[2] + ro, plane_bytes);
                if (kappa_n != 0u) gf8_xor_scale_acc_avx2(ph3, top_hd[1] + ro, plane_bytes, kappa_n);
                gf8_scale_avx2(ph2, ph2, plane_bytes, loc.lam_h2_inv[r]);
                gf8_xor_scale_acc_avx2(ph3, ph2, plane_bytes, loc.lam_h3[r]);
                gf8_scale_avx2(ph3, ph3, plane_bytes, loc.lam_h2_inv[r]);
                emit_shard_gf16(shards[s] + byte_off, ph2, ph3, plane_bytes, vctx);
            }
            team_sync(bar);
        }
    }

    bool has_direct_encode() const noexcept {
        return (!hybrid_mode && profile != Regime2ARateProfile::MidRateFull) ||
               (hybrid_mode && (hybrid_direct_low || hybrid_direct_high));
    }

    size_t encode_fallback_ws_bytes() const noexcept {
        return align64_sz(static_cast<size_t>(N) * sizeof(uint8_t*)) +
               align64_sz(static_cast<size_t>(N));
    }

    size_t locator_ws_bytes() const noexcept {
        if (!hybrid_mode) {
            return align64_sz(static_cast<size_t>(parent_pts) * sizeof(uint16_t)) * 3u +
                   align64_sz(static_cast<size_t>(parent_pts)) * 2u +
                   align64_sz(static_cast<size_t>(parent_pts) * sizeof(uint32_t)) * 2u;
        }
        return align64_sz(static_cast<size_t>(parent_pts) * sizeof(uint16_t)) * 4u +
               align64_sz(static_cast<size_t>(parent_pts)) +
               align64_sz(static_cast<size_t>(parent_pts) * sizeof(uint32_t)) * 2u +
               align64_sz(256u * sizeof(uint32_t));
    }

    size_t enc_work_pts() const noexcept {
        return hybrid_mode ? (hybrid_direct_high ? block_pts : (parent_pts >> 1)) : block_pts;
    }

    size_t dec_work_pts() const noexcept {
        return hybrid_mode ? parent_pts : block_pts;
    }

    size_t slot_ws_bytes_for(size_t work_pts, size_t plane_bytes, uint32_t team_sz) const noexcept {
        const size_t num_slices = (work_pts + 255u) >> 8;
        size_t slice_raw = 0u, slice_stride = 0u, slab_raw = 0u, slab_sz = 0u, two_slabs = 0u;
        if (!checked_mul_sz(size_t{256u}, plane_bytes, slice_raw)) return kWorkspaceOverflow;
        if (slice_raw >= 1024u && (slice_raw & 1023u) == 0u) {
            if (!checked_add_sz(slice_raw, size_t{64u}, slice_stride)) return kWorkspaceOverflow;
        } else {
            slice_stride = slice_raw;
        }
        if (!checked_mul_sz(num_slices, slice_stride, slab_raw) ||
            !checked_align64_sz(slab_raw, slab_sz) ||
            !checked_mul_sz(size_t{2u}, slab_sz, two_slabs)) {
            return kWorkspaceOverflow;
        }
        size_t t_rows = 0u, t_bytes = 0u, team_sc = 0u;
        if (!checked_mul_sz(static_cast<size_t>(team_sz), kV3AThreadScratchRows, t_rows) ||
            !checked_mul_sz(t_rows, plane_bytes, t_bytes) ||
            !checked_align64_sz(t_bytes, team_sc)) {
            return kWorkspaceOverflow;
        }
        size_t aux = 0u;
        if (hybrid_mode) {
            size_t a1_rows = 0u, a1_bytes = 0u, a1 = 0u, a2_bytes = 0u, a2 = 0u;
            if (!checked_mul_sz(static_cast<size_t>(team_sz), size_t{256u}, a1_rows) ||
                !checked_mul_sz(a1_rows, plane_bytes, a1_bytes) ||
                !checked_align64_sz(a1_bytes, a1) ||
                !checked_mul_sz(size_t{24u * 256u}, plane_bytes, a2_bytes) ||
                !checked_align64_sz(a2_bytes, a2) ||
                !checked_add_sz(a1, a2, aux)) {
                return kWorkspaceOverflow;
            }
        }
        size_t s1 = 0u, total = 0u;
        if (!checked_add_sz(two_slabs, team_sc, s1) || !checked_add_sz(s1, aux, total)) {
            return kWorkspaceOverflow;
        }
        return total;
    }

    size_t choose_plane_tile_for(size_t work_pts, size_t shard_bytes,
                                 ParallelStrategy strat, uint32_t num_slots) const noexcept {
        const size_t total_plane = shard_bytes / 2u;
        if (total_plane == 0u) return 32u;
        size_t req_plane = std::max<size_t>(32u, (max_plane_tile / 32u) * 32u);
        size_t cap = 2048u;
        if (strat == ParallelStrategy::ShardChunkParallel && num_slots > 1u) {
            if (work_pts >= 32768u) cap = 32u;
            else if (work_pts >= 8192u) cap = 64u;
            else if (work_pts >= 2048u) cap = 256u;
            else cap = 512u;
        } else {
            if (work_pts >= 32768u) cap = 128u;
            else if (work_pts >= 8192u) cap = 512u;
            else cap = 1024u;
        }
        return std::min({total_plane, req_plane, cap});
    }

    CodecStatus dispatch_direct_encode(V3aPtrSlice data_shards,
                                       uint8_t* const* parity_shards,
                                       const void* const* verify_rec_shards,
                                       size_t shard_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool,
                                       ParallelStrategy strat,
                                       const uint8_t* parity_write_mask,
                                       size_t base_byte_off = 0u,
                                       const V3aVerifyCtx* vctx = nullptr) const noexcept {
        const size_t wp = enc_work_pts();
        const size_t base_off = encode_fallback_ws_bytes() + align64_sz(locator_ws_bytes());
        uint8_t* base_ws = workspace.data() + base_off;
        const size_t avail_ws = workspace.capacity_bytes() - base_off;
        const bool use_pool = (pool != nullptr && pool->num_threads() > 1u &&
                               strat != ParallelStrategy::SingleThread);
        const size_t num_stripes = shard_bytes / 64u;
        const bool do_sfence = (use_nt_stores && vctx == nullptr);

        auto run_single = [&]() noexcept {
            size_t p_tile = choose_plane_tile_for(wp, shard_bytes, ParallelStrategy::SingleThread, 1u);
            while (p_tile > 32u && !v3a_slot_fits_one(slot_ws_bytes_for(wp, p_tile, 1u), avail_ws)) {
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
            size_t p_tile = choose_plane_tile_for(wp, shard_bytes, strat, req_slots);
            size_t s_sz = 0u;
            bool s_ok = v3a_slot_aligned(slot_ws_bytes_for(wp, p_tile, 1u), s_sz);
            while (p_tile > 32u && (!s_ok || !v3a_slots_fit(req_slots, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v3a_slot_aligned(slot_ws_bytes_for(wp, p_tile, 1u), s_sz);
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
                    const size_t s_beg = v3a_mul_div_u32(num_stripes, cb, active_slots);
                    const size_t s_end = v3a_mul_div_u32(num_stripes, ce, active_slots);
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
            size_t p_tile = choose_plane_tile_for(wp, shard_bytes, ParallelStrategy::Hybrid2DCCD, n_ccds);
            size_t s_sz = 0u;
            bool s_ok = v3a_slot_aligned(slot_ws_bytes_for(wp, p_tile, max_team), s_sz);
            while (p_tile > 32u && (!s_ok || !v3a_slots_fit(n_ccds, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v3a_slot_aligned(slot_ws_bytes_for(wp, p_tile, max_team), s_sz);
            }
            if (s_ok && v3a_slots_fit(n_ccds, s_sz, avail_ws)) {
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

        {
            const uint32_t team_sz = pool->num_threads();
            size_t p_tile = choose_plane_tile_for(wp, shard_bytes, ParallelStrategy::ButterflyParallel, 1u);
            while (p_tile > 32u && !v3a_slot_fits_one(slot_ws_bytes_for(wp, p_tile, team_sz), avail_ws)) {
                p_tile = shrink_plane_tile_32(p_tile);
            }
            if (!v3a_slot_fits_one(slot_ws_bytes_for(wp, p_tile, team_sz), avail_ws)) {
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
        return dispatch_direct_encode(V3aPtrSlice{data_shards, nullptr}, parity_shards, nullptr,
                                      shard_bytes, workspace, pool, strat, parity_write_mask);
    }

    CodecStatus dispatch_decode(uint8_t* const* shards,
                                const uint8_t* erased_mask,
                                const PureLocator& locP,
                                const HybridLocator& locH,
                                size_t shard_bytes,
                                CodecWorkspace& workspace,
                                PinnedThreadPool* pool,
                                ParallelStrategy strat,
                                DecodeMode mode,
                                size_t base_byte_off = 0u,
                                const V3aVerifyCtx* vctx = nullptr) const noexcept {
        const size_t wp = dec_work_pts();
        const size_t fb_off = encode_fallback_ws_bytes();
        const size_t base_off = fb_off + align64_sz(locator_ws_bytes());
        uint8_t* base_ws = workspace.data() + base_off;
        const size_t avail_ws = workspace.capacity_bytes() - base_off;
        const bool do_sfence = (use_nt_stores && vctx == nullptr);

        auto run_tile = [&](size_t byte_off, size_t plane_bytes, uint8_t* slot_ws,
                            uint32_t tid, uint32_t team_sz, SpinBarrier* bar) {
            if (!hybrid_mode) {
                decode_pure_tile_coop(shards, erased_mask, locP, mode, byte_off, plane_bytes,
                                      slot_ws, tid, team_sz, bar, vctx);
            } else {
                decode_hybrid_tile_coop(shards, locH, mode, byte_off, plane_bytes,
                                        slot_ws, tid, team_sz, bar, vctx);
            }
        };

        auto run_single = [&]() noexcept {
            size_t p_tile = choose_plane_tile_for(wp, shard_bytes, ParallelStrategy::SingleThread, 1u);
            while (p_tile > 32u && !v3a_slot_fits_one(slot_ws_bytes_for(wp, p_tile, 1u), avail_ws)) {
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
            size_t p_tile = choose_plane_tile_for(wp, shard_bytes, strat, req_slots);
            size_t s_sz = 0u;
            bool s_ok = v3a_slot_aligned(slot_ws_bytes_for(wp, p_tile, 1u), s_sz);
            while (p_tile > 32u && (!s_ok || !v3a_slots_fit(req_slots, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v3a_slot_aligned(slot_ws_bytes_for(wp, p_tile, 1u), s_sz);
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
                    const size_t s_beg = v3a_mul_div_u32(num_stripes, cb, active_slots);
                    const size_t s_end = v3a_mul_div_u32(num_stripes, ce, active_slots);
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
            size_t p_tile = choose_plane_tile_for(wp, shard_bytes, ParallelStrategy::Hybrid2DCCD, n_ccds);
            size_t s_sz = 0u;
            bool s_ok = v3a_slot_aligned(slot_ws_bytes_for(wp, p_tile, max_team), s_sz);
            while (p_tile > 32u && (!s_ok || !v3a_slots_fit(n_ccds, s_sz, avail_ws))) {
                p_tile = shrink_plane_tile_32(p_tile);
                s_ok = v3a_slot_aligned(slot_ws_bytes_for(wp, p_tile, max_team), s_sz);
            }
            if (s_ok && v3a_slots_fit(n_ccds, s_sz, avail_ws)) {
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

        {
            const uint32_t team_sz = pool->num_threads();
            size_t p_tile = choose_plane_tile_for(wp, shard_bytes, ParallelStrategy::ButterflyParallel, 1u);
            while (p_tile > 32u && !v3a_slot_fits_one(slot_ws_bytes_for(wp, p_tile, team_sz), avail_ws)) {
                p_tile = shrink_plane_tile_32(p_tile);
            }
            if (!v3a_slot_fits_one(slot_ws_bytes_for(wp, p_tile, team_sz), avail_ws)) {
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
// Regime2AVariant3ACodec Public Methods
// ============================================================================

Regime2AVariant3ACodec::Regime2AVariant3ACodec(const ScheduleConfig& sc, Regime2AOptions opts)
    : cfg_(sc), impl_(std::make_unique<Impl>()) {
    if (sc.N < 2u || sc.N > 32896u || sc.K < 1u || sc.K >= sc.N) {
        throw std::invalid_argument("Regime2AVariant3ACodec: require 2 <= N <= 32896 and 1 <= K < N");
    }
    cfg_.M = sc.N - sc.K;
    cfg_.family = CodecFamily::Regime2A_FrobeniusARS;
    cfg_.symbol_bits = 16;

    auto& d = *impl_;
    d.kt = (opts.kernels != nullptr) ? opts.kernels : &r2a_default_kernels();
    d.N = cfg_.N;
    d.K = cfg_.K;
    d.M = cfg_.M;
    d.wire_is_planar = sc.use_planar_layout;
    d.use_nt_stores = opts.use_nt_stores;
    d.kopts = make_kernel_opts(cfg_, opts.fusion_depth, opts.use_nt_stores);
    d.top_kopts = d.kopts;
    d.top_kopts.use_nt_stores = false;
    if (d.kopts.num_stage_radices > 8u) {
        const uint8_t top_n = static_cast<uint8_t>(d.kopts.num_stage_radices - 8u);
        d.top_kopts.num_stage_radices = top_n;
        for (uint8_t i = 0; i < top_n; ++i) {
            d.top_kopts.stage_radices[i] = d.kopts.stage_radices[static_cast<size_t>(8u + i)];
        }
    }
    d.alpha = gf65536_is_valid_alpha(sc.basis.tower_alpha) ? sc.basis.tower_alpha : kDefaultTowerAlpha;
    d.max_plane_tile = std::max<size_t>(32u, (sc.chunk_bytes / 64u) * 32u);

    // 1. Unified phi_8-invariant 16-dim basis
    std::array<uint8_t, 8> d_real{};
    if (extract_fullrank_e8(sc.basis.basis_vectors, d.e8)) {
        for (int j = 0; j < 8; ++j) {
            if (8 + j < static_cast<int>(sc.basis.dim)) {
                const uint16_t vj = static_cast<uint16_t>(sc.basis.basis_vectors[static_cast<size_t>(8 + j)] & 0xFFFFu);
                if (tower_hi(vj) == d.e8[static_cast<size_t>(j)]) {
                    d_real[static_cast<size_t>(j)] = tower_lo(vj);
                }
            } else if (8 + j == static_cast<int>(sc.basis.dim)) {
                const uint16_t gs = static_cast<uint16_t>(sc.basis.affine_shift & 0xFFFFu);
                if (tower_hi(gs) == d.e8[static_cast<size_t>(j)]) {
                    d_real[static_cast<size_t>(j)] = tower_lo(gs);
                }
            }
        }
    } else {
        d.e8 = kCanonicalCantorBasis8;
    }
    d.ctx8.init(d.e8.data(), 8, 0u);
    for (uint32_t r = 0; r < 256u; ++r) {
        d.beta_256[r] = d.ctx8.points[r];
        d.beta2_256[r] = gf256_square(d.beta_256[r]);
    }
    for (uint32_t q = 0; q < 256u; ++q) {
        for (int m = 0; m < 4; ++m) {
            const uint8_t c = d.ctx8.top_taylor[q][static_cast<size_t>(m)];
            if (c != 0u) d.top_taylor_sparse[static_cast<size_t>(m)].push_back({static_cast<uint16_t>(q), c});
        }
    }
    for (int j = 0; j < 8; ++j) {
        d.basis16[static_cast<size_t>(j)] = d.e8[static_cast<size_t>(j)];
        d.basis16[static_cast<size_t>(8 + j)] = tower_pack(d_real[static_cast<size_t>(j)], d.e8[static_cast<size_t>(j)]);
    }
    d.sn_kappa.fill(0u);
    for (int m = 1; m < 8; ++m) {
        d.sn_kappa[static_cast<size_t>(8 + m)] =
            gf256_div(d.ctx8.s_t2[static_cast<size_t>(m)], d.ctx8.s_t1[static_cast<size_t>(m)]);
    }

    // Precompute c16, sbar_basis16, q_base_tw16 (O(1) slice twiddles!), and pts16
    std::array<uint16_t, 16> cur = d.basis16;
    for (int stage = 0; stage < 16; ++stage) {
        const uint16_t piv = cur[static_cast<size_t>(stage)];
        assert(piv != 0u);
        d.c16[static_cast<size_t>(stage)] = piv;
        const uint16_t inv_piv = tower_inv(piv, d.alpha);
        for (int k = 0; k < 16; ++k) {
            d.sbar_basis16[static_cast<size_t>(stage)][static_cast<size_t>(k)] =
                tower_mul(cur[static_cast<size_t>(k)], inv_piv, d.alpha);
        }
        for (int k = 0; k < 16; ++k) {
            const uint16_t sq = tower_square(cur[static_cast<size_t>(k)], d.alpha);
            const uint16_t lin = tower_mul(piv, cur[static_cast<size_t>(k)], d.alpha);
            cur[static_cast<size_t>(k)] = static_cast<uint16_t>(sq ^ lin);
        }
    }
    for (int stage = 0; stage < 8; ++stage) {
        for (uint32_t q = 0; q < 256u; ++q) {
            d.q_base_tw16[static_cast<size_t>(stage)][q] = d.twiddle16_slow(stage, q << 8);
        }
    }
    d.pts16.assign(65536u, 0u);
    for (int bit = 0; bit < 16; ++bit) {
        const uint32_t stride = 1u << bit;
        const uint16_t v = d.basis16[static_cast<size_t>(bit)];
        for (uint32_t j = 0; j < stride; ++j) d.pts16[stride + j] = static_cast<uint16_t>(d.pts16[j] ^ v);
    }

    // 2. Determine Hasse points & Pure-Orbit vs Hybrid Mode
    const uint16_t min_hasse = (d.N > 32640u) ? static_cast<uint16_t>(d.N - 32640u) : uint16_t{0u};
    d.num_hasse = std::max<uint16_t>(min_hasse, std::min<uint16_t>(sc.basis.num_hasse_points, 256u));
    if (d.num_hasse > d.N) d.num_hasse = static_cast<uint16_t>(d.N);
    cfg_.basis.num_hasse_points = d.num_hasse;

    d.hybrid_mode = (d.num_hasse > 0u) || (d.N > 16384u);
    d.hasse_to_shard.fill(-1);
    d.slot_is_hasse.assign(d.N, 0u);
    d.slot_coord.assign(d.N, 0u);
    d.eval_points.assign(d.N, 0u);

    if (!d.hybrid_mode) {
        const uint32_t blk_hi = std::max<uint32_t>(next_pow2_u32(d.M), 128u);
        const uint32_t np_hi = next_pow2_u32(blk_hi + d.K);
        const uint32_t blk_lo = std::max<uint32_t>(next_pow2_u32(d.K), 128u);
        const uint32_t np_lo = next_pow2_u32(blk_lo + d.M);
        const bool hi_ok = (np_hi <= 16384u);
        const bool lo_ok = (np_lo <= 16384u);

        uint32_t blk_orb = 0, np_orb = 0;
        if (opts.profile == Regime2ARateProfile::HighRate && hi_ok) {
            d.profile = Regime2ARateProfile::HighRate; blk_orb = blk_hi; np_orb = np_hi;
        } else if (opts.profile == Regime2ARateProfile::LowRate && lo_ok) {
            d.profile = Regime2ARateProfile::LowRate; blk_orb = blk_lo; np_orb = np_lo;
        } else if (opts.profile == Regime2ARateProfile::MidRateFull) {
            d.profile = Regime2ARateProfile::MidRateFull; np_orb = std::max<uint32_t>(next_pow2_u32(d.N), 128u); blk_orb = np_orb;
        } else if (d.M <= d.K && hi_ok) {
            d.profile = Regime2ARateProfile::HighRate; blk_orb = blk_hi; np_orb = np_hi;
        } else if (d.K < d.M && lo_ok) {
            d.profile = Regime2ARateProfile::LowRate; blk_orb = blk_lo; np_orb = np_lo;
        } else if (hi_ok) {
            d.profile = Regime2ARateProfile::HighRate; blk_orb = blk_hi; np_orb = np_hi;
        } else if (lo_ok) {
            d.profile = Regime2ARateProfile::LowRate; blk_orb = blk_lo; np_orb = np_lo;
        } else {
            d.profile = Regime2ARateProfile::MidRateFull; np_orb = std::max<uint32_t>(next_pow2_u32(d.N), 128u); blk_orb = np_orb;
        }

        d.parent_pts = 2u * np_orb;
        d.base_shift = d.parent_pts;
        d.block_pts = 2u * blk_orb;
        d.num_blocks = d.parent_pts / d.block_pts;
        d.n_dim = static_cast<int>(std::countr_zero(d.parent_pts));
        d.blk_dim = static_cast<int>(std::countr_zero(d.block_pts));
        d.coord_to_shard.assign(d.parent_pts, -1);

        d.parent_orbits.reserve(np_orb);
        for (uint32_t c = d.base_shift; c < d.base_shift + d.parent_pts; ++c) {
            if (faf_is_cross_section(c)) d.parent_orbits.push_back(c);
        }
        assert(d.parent_orbits.size() == np_orb);

        if (d.profile == Regime2ARateProfile::LowRate) {
            for (uint32_t j = 0; j < d.K; ++j) {
                d.slot_coord[j] = d.parent_orbits[j];
                d.coord_to_shard[d.slot_coord[j] - d.base_shift] = static_cast<int32_t>(j);
            }
            for (uint32_t j = 0; j < d.M; ++j) {
                d.slot_coord[d.K + j] = d.parent_orbits[blk_orb + j];
                d.coord_to_shard[d.slot_coord[d.K + j] - d.base_shift] = static_cast<int32_t>(d.K + j);
            }
        } else if (d.profile == Regime2ARateProfile::HighRate) {
            for (uint32_t j = 0; j < d.M; ++j) {
                d.slot_coord[d.K + j] = d.parent_orbits[j];
                d.coord_to_shard[d.slot_coord[d.K + j] - d.base_shift] = static_cast<int32_t>(d.K + j);
            }
            for (uint32_t j = 0; j < d.K; ++j) {
                d.slot_coord[j] = d.parent_orbits[blk_orb + j];
                d.coord_to_shard[d.slot_coord[j] - d.base_shift] = static_cast<int32_t>(j);
            }
        } else {
            for (uint32_t j = 0; j < d.N; ++j) {
                d.slot_coord[j] = d.parent_orbits[j];
                d.coord_to_shard[d.slot_coord[j] - d.base_shift] = static_cast<int32_t>(j);
            }
        }
    } else {
        d.base_shift = 0u;
        const uint32_t req_orbs = d.N - d.num_hasse;
        d.n_dim = 9;
        while (d.n_dim < 16 && ((1u << (d.n_dim - 1)) - 128u) < req_orbs) ++d.n_dim;
        d.parent_pts = 1u << d.n_dim;
        d.coord_to_shard.assign(d.parent_pts, -1);

        d.parent_orbits.reserve((d.parent_pts >> 1) - 128u);
        for (uint32_t c = 256u; c < d.parent_pts; ++c) {
            if (faf_is_cross_section(c)) d.parent_orbits.push_back(c);
        }

        d.hybrid_direct_high = false;
        d.hybrid_direct_low = false;

        if (d.M >= d.num_hasse && opts.profile != Regime2ARateProfile::MidRateFull) {
            const uint32_t par_orbs = d.M - d.num_hasse;
            uint32_t bp = std::max<uint32_t>(next_pow2_u32(2u * (par_orbs + 128u)), 256u);
            if (opts.profile != Regime2ARateProfile::LowRate &&
                bp < d.parent_pts && d.K <= ((d.parent_pts - bp) >> 1)) {
                d.hybrid_direct_high = true;
                d.profile = Regime2ARateProfile::HighRate;
                d.block_pts = bp;
                d.blk_dim = static_cast<int>(std::countr_zero(bp));
                d.num_blocks = d.parent_pts / bp;

                uint32_t d_cnt = 0, p_cnt = 0;
                for (uint32_t c : d.parent_orbits) {
                    if (c >= bp && d_cnt < d.K) {
                        d.slot_is_hasse[d_cnt] = 0u;
                        d.slot_coord[d_cnt] = c;
                        d.coord_to_shard[c] = static_cast<int32_t>(d_cnt);
                        ++d_cnt;
                    } else if (c < bp && p_cnt < par_orbs) {
                        d.slot_is_hasse[d.K + p_cnt] = 0u;
                        d.slot_coord[d.K + p_cnt] = c;
                        d.coord_to_shard[c] = static_cast<int32_t>(d.K + p_cnt);
                        ++p_cnt;
                    }
                }
                assert(d_cnt == d.K && p_cnt == par_orbs);
                for (uint32_t h = 0; h < d.num_hasse; ++h) {
                    const uint32_t s = d.K + par_orbs + h;
                    d.slot_is_hasse[s] = 1u;
                    d.slot_coord[s] = h;
                    d.hasse_to_shard[h] = static_cast<int32_t>(s);
                }
            } else if (d.K <= (d.parent_pts >> 2) && par_orbs <= ((d.parent_pts >> 2) - 128u)) {
                d.hybrid_direct_low = true;
                d.profile = Regime2ARateProfile::LowRate;
                d.block_pts = d.parent_pts >> 1;
                d.blk_dim = d.n_dim - 1;
                d.num_blocks = 2u;

                const uint32_t half_pts = d.parent_pts >> 1;
                uint32_t d_cnt = 0, p_cnt = 0;
                for (uint32_t c : d.parent_orbits) {
                    if (c >= half_pts && d_cnt < d.K) {
                        d.slot_is_hasse[d_cnt] = 0u;
                        d.slot_coord[d_cnt] = c;
                        d.coord_to_shard[c] = static_cast<int32_t>(d_cnt);
                        ++d_cnt;
                    } else if (c < half_pts && p_cnt < par_orbs) {
                        d.slot_is_hasse[d.K + p_cnt] = 0u;
                        d.slot_coord[d.K + p_cnt] = c;
                        d.coord_to_shard[c] = static_cast<int32_t>(d.K + p_cnt);
                        ++p_cnt;
                    }
                }
                assert(d_cnt == d.K && p_cnt == par_orbs);
                for (uint32_t h = 0; h < d.num_hasse; ++h) {
                    const uint32_t s = d.K + par_orbs + h;
                    d.slot_is_hasse[s] = 1u;
                    d.slot_coord[s] = h;
                    d.hasse_to_shard[h] = static_cast<int32_t>(s);
                }
            }
        }

        if (!d.hybrid_direct_high && !d.hybrid_direct_low) {
            d.profile = Regime2ARateProfile::MidRateFull;
            d.block_pts = d.parent_pts;
            d.blk_dim = d.n_dim;
            d.num_blocks = 1u;

            for (uint32_t i = 0; i < req_orbs; ++i) {
                const uint32_t c = d.parent_orbits[i];
                d.slot_is_hasse[i] = 0u;
                d.slot_coord[i] = c;
                d.coord_to_shard[c] = static_cast<int32_t>(i);
            }
            for (uint32_t h = 0; h < d.num_hasse; ++h) {
                const uint32_t s = req_orbs + h;
                d.slot_is_hasse[s] = 1u;
                d.slot_coord[s] = h;
                d.hasse_to_shard[h] = static_cast<int32_t>(s);
            }
        }
    }

    // 3. Populate eval_points and active-parent FWHT kernel!
    for (uint32_t s = 0; s < d.N; ++s) {
        if (d.slot_is_hasse[s]) {
            d.eval_points[s] = static_cast<uint16_t>(d.beta_256[d.slot_coord[s]]);
        } else {
            d.eval_points[s] = d.pts16[d.slot_coord[s]];
        }
    }

    d.fwht_tab = get_fwht_gf16_table(d.alpha);
    d.log16_by_idx.resize(d.parent_pts);
    std::vector<uint32_t> ker(d.parent_pts);
    std::vector<uint16_t> ker_tmp(d.parent_pts);
    for (uint32_t i = 0; i < d.parent_pts; ++i) {
        const uint16_t lg = (i == 0u) ? uint16_t{0u} : d.fwht_tab->log_val[d.pts16[i]];
        d.log16_by_idx[i] = lg;
        ker[i] = lg;
    }
    d.fwht_mod65535(ker.data(), d.parent_pts, ker_tmp.data());
    const uint32_t inv_n = 65536u / d.parent_pts;
    d.fwht_ker_scaled.resize(d.parent_pts);
    for (uint32_t i = 0; i < d.parent_pts; ++i) {
        d.fwht_ker_scaled[i] = static_cast<uint16_t>((static_cast<uint64_t>(ker[i]) * inv_n) % 65535ULL);
    }

    d.max_team_threads = std::max<uint32_t>(1u, cfg_.num_threads);
    d.hw_num_ccds = (d.max_team_threads > 1u)
        ? static_cast<uint32_t>(std::max(1, discover_topology().num_ccds))
        : 1u;

    // 4. Pre-cache fallback encode plan so non-direct encode pays 0 locator cost!
    if (!d.has_direct_encode()) {
        std::vector<uint8_t> enc_mask(d.N, 0u);
        for (uint32_t i = d.K; i < d.N; ++i) enc_mask[i] = 1u;
        d.cached_enc_plan = create_decode_plan(enc_mask.data());
    }
}

Regime2AVariant3ACodec::~Regime2AVariant3ACodec() = default;

uint8_t Regime2AVariant3ACodec::alpha() const noexcept { return impl_->alpha; }
uint16_t Regime2AVariant3ACodec::num_hasse_points() const noexcept { return impl_->num_hasse; }
Regime2ARateProfile Regime2AVariant3ACodec::active_profile() const noexcept { return impl_->profile; }
const std::vector<uint16_t>& Regime2AVariant3ACodec::eval_points() const noexcept { return impl_->eval_points; }

size_t Regime2AVariant3ACodec::workspace_bytes(size_t shard_bytes) const noexcept {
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
    const size_t dec_wp = d.dec_work_pts();
    const size_t enc_wp = d.enc_work_pts();
    const size_t p_tile_dec = d.choose_plane_tile_for(dec_wp, shard_bytes, strat, num_slots);
    const size_t p_tile_enc = d.choose_plane_tile_for(enc_wp, shard_bytes, strat, num_slots);
    const size_t min_single_raw = d.slot_ws_bytes_for(dec_wp, 32u, 1u);
    const size_t dec_raw = d.slot_ws_bytes_for(dec_wp, p_tile_dec, team_sz);
    const size_t enc_raw = d.slot_ws_bytes_for(enc_wp, p_tile_enc, team_sz);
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

Regime2AVariant3ACodec::DecodePlan Regime2AVariant3ACodec::create_decode_plan(const uint8_t* erased_mask) const {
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
    p->is_hybrid = d.hybrid_mode;

    if (erased_cnt == 0u ||
        (erased_data_cnt == 0u && d.has_direct_encode()) ||
        d.detect_single_data_block_erasure(erased_mask, erased_cnt, erased_data_cnt) != 0u) {
        return DecodePlan{std::move(p)};
    }

    std::vector<uint8_t> loc_ws(align64_sz(d.locator_ws_bytes()) + 64u, 0u);
    uint8_t* aligned_ws = reinterpret_cast<uint8_t*>(
        (reinterpret_cast<uintptr_t>(loc_ws.data()) + 63u) & ~uintptr_t(63u));

    if (!d.hybrid_mode) {
        Impl::PureLocator locP{};
        d.prepare_pure_locator(erased_mask, DecodeMode::RecoverAllErased, aligned_ws, locP);
        p->p_lam.assign(locP.lam, locP.lam + d.parent_pts);
        p->p_lam_d_inv.assign(locP.lam_d_inv, locP.lam_d_inv + d.parent_pts);
        p->p_is_erased.assign(locP.is_erased, locP.is_erased + d.parent_pts);
        p->p_is_virt.assign(locP.is_virt, locP.is_virt + d.parent_pts);
        p->p_slice_has_erased_all = locP.slice_has_erased_all;
        p->p_slice_has_erased_data = locP.slice_has_erased_data;
        p->p_slice_has_surv_virt = locP.slice_has_surv_virt;
    } else {
        Impl::HybridLocator locH{};
        d.prepare_hybrid_locator(erased_mask, DecodeMode::RecoverAllErased, aligned_ws, locH,
                                 &p->h_need_orb_all, &p->h_need_orb_data,
                                 &p->h_need_hasse_all, &p->h_need_hasse_data);
        p->h_lam_orb_surv.assign(locH.lam_orb_surv, locH.lam_orb_surv + d.parent_pts);
        p->h_lam_orb_d_inv.assign(locH.lam_orb_d_inv, locH.lam_orb_d_inv + d.parent_pts);
        p->h_is_erased_orb.assign(locH.is_erased_orb, locH.is_erased_orb + d.parent_pts);
        p->h_slice_has_erased_all = locH.slice_has_erased_all;
        p->h_slice_has_erased_data = locH.slice_has_erased_data;
        std::memcpy(p->h_lam_h0, locH.lam_h0, 256u);
        std::memcpy(p->h_lam_h1, locH.lam_h1, 256u);
        std::memcpy(p->h_lam_h2_inv, locH.lam_h2_inv, 256u);
        std::memcpy(p->h_lam_h3, locH.lam_h3, 256u);
        std::memcpy(p->h_is_erased_hasse, locH.is_erased_hasse, 256u);
        p->h_total_erased = locH.total_erased;
        p->h_alg5_S = locH.alg5_S;
        p->h_use_alg5 = locH.use_alg5;
    }

    return DecodePlan{std::move(p)};
}

CodecStatus Regime2AVariant3ACodec::encode(const uint8_t* const* data_shards,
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

ShardECWireDescriptor Regime2AVariant3ACodec::describe_shard_ec() const noexcept {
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

CodecStatus Regime2AVariant3ACodec::verify_fused(const void* const* original_data,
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

    const uint32_t isa_tier = sec_isa_tier_from_r2a_name_3a(d.kt ? d.kt->isa_name : nullptr);
    const auto& sec = shard_ec::get_shard_ec_kernels(isa_tier);
    std::atomic<uint32_t> mismatch{0u};
    const V3aVerifyCtx vctx{&sec, &mismatch};

    const size_t v_tile_cap = compute_verify_tile_cap(
        static_cast<size_t>(d.M), size_t{64u}, static_cast<size_t>(d.M));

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
        Impl::PureLocator locP{};
        Impl::HybridLocator locH{};
        if (!d.hybrid_mode) {
            locP.lam = p.p_lam.data();
            locP.lam_d_inv = p.p_lam_d_inv.data();
            locP.is_erased = p.p_is_erased.data();
            locP.is_virt = p.p_is_virt.data();
            locP.slice_has_erased_all = p.p_slice_has_erased_all;
            locP.slice_has_erased_data = p.p_slice_has_erased_data;
            locP.slice_has_surv_virt = p.p_slice_has_surv_virt;
            locP.has_erased_data = false;
            locP.need_parity_reencode = true;
        } else {
            locH.lam_orb_surv = p.h_lam_orb_surv.data();
            locH.lam_orb_d_inv = p.h_lam_orb_d_inv.data();
            locH.is_erased_orb = p.h_is_erased_orb.data();
            locH.slice_has_erased_all = p.h_slice_has_erased_all;
            locH.slice_has_erased_data = p.h_slice_has_erased_data;
            std::memcpy(locH.lam_h0, p.h_lam_h0, 256u);
            std::memcpy(locH.lam_h1, p.h_lam_h1, 256u);
            std::memcpy(locH.lam_h2_inv, p.h_lam_h2_inv, 256u);
            std::memcpy(locH.lam_h3, p.h_lam_h3, 256u);
            std::memcpy(locH.is_erased_hasse, p.h_is_erased_hasse, 256u);
            locH.total_erased = p.h_total_erased;
            locH.alg5_S = p.h_alg5_S;
            locH.use_alg5 = p.h_use_alg5;
            locH.need_orb_rec = p.h_need_orb_all;
            locH.need_hasse_rec = p.h_need_hasse_all;
        }
        for (size_t base = 0u; base < shard_bytes; ) {
            if (mismatch.load(std::memory_order_acquire) != 0u) break;
            const size_t cur_slice = std::min(v_tile_cap, shard_bytes - base);
            const CodecStatus st = d.dispatch_decode(
                all_shards, mask, locP, locH, cur_slice, workspace, pool, cfg_.parallel_strategy,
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
            V3aPtrSlice{nullptr, original_data}, nullptr, recovery_data, cur_slice, workspace, pool,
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

CodecStatus Regime2AVariant3ACodec::decode_with_plan(const DecodePlan& plan,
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

    if (const uint32_t target_blk = d.detect_single_data_block_erasure(erased_mask, erased_cnt, erased_data_cnt);
        target_blk != 0u) {
        return d.dispatch_single_blk_recover(shards, erased_mask, target_blk, shard_bytes,
                                             workspace, pool, cfg_.parallel_strategy);
    }

    const auto& p = *plan.data;
    Impl::PureLocator locP{};
    Impl::HybridLocator locH{};
    if (!d.hybrid_mode) {
        locP.lam = p.p_lam.data();
        locP.lam_d_inv = p.p_lam_d_inv.data();
        locP.is_erased = p.p_is_erased.data();
        locP.is_virt = p.p_is_virt.data();
        locP.slice_has_erased_all = p.p_slice_has_erased_all;
        locP.slice_has_erased_data = p.p_slice_has_erased_data;
        locP.slice_has_surv_virt = p.p_slice_has_surv_virt;
        locP.has_erased_data = (erased_data_cnt > 0u);
        locP.need_parity_reencode = (mode == DecodeMode::RecoverAllErased) && (erased_cnt > erased_data_cnt);
    } else {
        locH.lam_orb_surv = p.h_lam_orb_surv.data();
        locH.lam_orb_d_inv = p.h_lam_orb_d_inv.data();
        locH.is_erased_orb = p.h_is_erased_orb.data();
        locH.slice_has_erased_all = p.h_slice_has_erased_all;
        locH.slice_has_erased_data = p.h_slice_has_erased_data;
        std::memcpy(locH.lam_h0, p.h_lam_h0, 256u);
        std::memcpy(locH.lam_h1, p.h_lam_h1, 256u);
        std::memcpy(locH.lam_h2_inv, p.h_lam_h2_inv, 256u);
        std::memcpy(locH.lam_h3, p.h_lam_h3, 256u);
        std::memcpy(locH.is_erased_hasse, p.h_is_erased_hasse, 256u);
        locH.total_erased = p.h_total_erased;
        locH.alg5_S = p.h_alg5_S;
        locH.use_alg5 = p.h_use_alg5;
        locH.need_orb_rec = (mode == DecodeMode::RecoverAllErased) ? p.h_need_orb_all : p.h_need_orb_data;
        locH.need_hasse_rec = (mode == DecodeMode::RecoverAllErased) ? p.h_need_hasse_all : p.h_need_hasse_data;
    }

    return d.dispatch_decode(shards, erased_mask, locP, locH, shard_bytes, workspace, pool,
                             cfg_.parallel_strategy, mode);
}

CodecStatus Regime2AVariant3ACodec::decode(uint8_t* const* shards,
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

    if (const uint32_t target_blk = d.detect_single_data_block_erasure(erased_mask, erased_cnt, erased_data_cnt);
        target_blk != 0u) {
        return d.dispatch_single_blk_recover(shards, erased_mask, target_blk, shard_bytes,
                                             workspace, pool, cfg_.parallel_strategy);
    }

    const size_t fb_off = d.encode_fallback_ws_bytes();
    uint8_t* loc_ws = workspace.data() + fb_off;

    Impl::PureLocator locP{};
    Impl::HybridLocator locH{};
    if (!d.hybrid_mode) d.prepare_pure_locator(erased_mask, mode, loc_ws, locP);
    else d.prepare_hybrid_locator(erased_mask, mode, loc_ws, locH);

    return d.dispatch_decode(shards, erased_mask, locP, locH, shard_bytes, workspace, pool,
                             cfg_.parallel_strategy, mode);
}

}  // namespace fafft
