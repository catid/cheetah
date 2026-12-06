// Variant 4C: Extended Degree-4 GF(2^32)/GF(2^8) Pure-GF(2^8) FAFFT Codec
// up to N = 4,194,304 (2^22) shards, 4-byte symbols (64B granularity).
//
// Strictly baseline-ISA C++20 orchestrator (ZERO SIMD intrinsics in this TU);
// all vector kernels dispatch through R2ADispatch -> 100% bit-exact wire format
// across AVX2+GFNI, AVX2, SSSE3, ARM NEON, and Scalar!
//
// Bit-for-bit algebraic implementation of /home/catid/fafft/prototypes/frobenius_deg4_4m.py:
//   - Default Remainder wire format (kRegime2AVariant4C_Rem = 6, 0 leaf muls on encode
//     & unweighted Alg-5 / hasse_hr Step-1 inverses) AND Point-Evaluated (7).
//   - 255 nonzero-a_2 cosets (N <= 4,177,920):
//       * M_par <= 128 (N <= 2,097,152): a_2 in H_1 (ZERO zero-coset).
//       * M_par == 256: HighRate (gamma = 0, a2_vals[0] == 0 in parity Block 0),
//         LowRate (gamma = 0x84, a2_vals[0..127] in H_1, a2_vals[128] == 0 in parity),
//         auto-routed shortened hasse_hr when MidRateFull would trigger at M_par == 256
//         and B_hasse <= 32, or MidRateFull fallback.
//   - Multiplicity-2 Hasse Extension on a_2 = 0 (N <= 4,194,304, up to 16,384 Hasse shards):
//       * All (4,194,304 - N) unused Hasse & orbit slots are SHORTENED to known zero (0/(0,0)),
//         preserving total_e == E <= M everywhere (B_cos == 1 for E <= 8,192, 0 Lambda_H work
//         when 0 active Hasse shards are lost!).
//       * Fast O(N log R) High-Rate Hybrid Alg-5 + Hasse AND Full-Parent Hybrid Hasse decode.
//   - Pruned Coset-Factored Pure-GF(2^8) Binary Subproduct-Tree Locator + Montgomery batch_inv2/4,
//     carved 100% from caller-owned CheckedWorkspaceLayout (ZERO hot-path heap allocations!).

#include "fafft/regime2a_frobenius_ars.hpp"
#include "gf8_lch_kernels.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace fafft {

using namespace r2a;

namespace {

inline void team_sync(SpinBarrier* bar) noexcept {
    if (bar != nullptr) {
        bar->arrive_and_wait();
    }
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

// Montgomery batch inversion in-place over GF(2^16) (1 table inv + 3*(n-1) muls).
void batch_inv2_inplace(const FwhtGF16Table& tab, uint16_t* vals, uint16_t* prefix,
                        size_t n, uint8_t alpha) noexcept {
    if (n == 0u) return;
    if (n == 1u) {
        vals[0] = fast_tower_inv(tab, vals[0]);
        return;
    }
    prefix[0] = vals[0];
    for (size_t i = 1u; i < n; ++i) {
        prefix[i] = tower_mul(prefix[i - 1u], vals[i], alpha);
    }
    uint16_t inv_acc = fast_tower_inv(tab, prefix[n - 1u]);
    for (size_t i = n - 1u; i > 0u; --i) {
        const uint16_t vi = vals[i];
        vals[i] = tower_mul(inv_acc, prefix[i - 1u], alpha);
        inv_acc = tower_mul(inv_acc, vi, alpha);
    }
    vals[0] = inv_acc;
}

// Montgomery batch inversion in-place over GF(2^32) (1 norm+table inv + 3*(n-1) muls).
void batch_inv4_inplace(const FwhtGF16Table& tab, uint32_t* vals, uint32_t* prefix,
                        size_t n, uint8_t alpha, uint16_t beta) noexcept {
    if (n == 0u) return;
    if (n == 1u) {
        vals[0] = fast_gf32_inv(tab, vals[0], alpha, beta);
        return;
    }
    prefix[0] = vals[0];
    for (size_t i = 1u; i < n; ++i) {
        prefix[i] = gf32_mul(prefix[i - 1u], vals[i], alpha, beta);
    }
    uint32_t inv_acc = fast_gf32_inv(tab, prefix[n - 1u], alpha, beta);
    for (size_t i = n - 1u; i > 0u; --i) {
        const uint32_t vi = vals[i];
        vals[i] = gf32_mul(inv_acc, prefix[i - 1u], alpha, beta);
        inv_acc = gf32_mul(inv_acc, vi, alpha, beta);
    }
    vals[0] = inv_acc;
}

// +64B skewed row stride for inner_v3b (breaks 256-way L1d set & 4K aliasing)
constexpr size_t v4c_row_stride(uint32_t M1_cnt, size_t plane_bytes) noexcept {
    const size_t raw = static_cast<size_t>(M1_cnt) * plane_bytes;
    return (raw >= 1024u && (raw & 1023u) == 0u) ? (raw + 64u) : raw;
}

constexpr size_t v4c_slab_bytes(uint32_t M1_cnt, size_t plane_bytes) noexcept {
    return align64_sz(static_cast<size_t>(256u) * v4c_row_stride(M1_cnt, plane_bytes));
}

// Skewed coset stride (holds 65536*p OR 2*v4c_slab_bytes(128, p))
constexpr size_t v4c_coset_bytes(size_t plane_bytes) noexcept {
    const size_t raw = std::max(align64_sz(static_cast<size_t>(65536u) * plane_bytes),
                                2u * v4c_slab_bytes(128u, plane_bytes));
    return ((raw & 1023u) == 0u) ? (raw + 64u) : raw;
}

// Per-thread scratch rows: 256 rows for c_buf + 256 rows for outer_buf + 8 tmp rows.
constexpr size_t kV4CThreadScratchRows = 520u;

constexpr uint32_t kCosetOrbits = 16384u;
constexpr uint32_t kCosetPts = 65536u;
constexpr uint32_t kMaxOrbOnly = 255u * kCosetOrbits;  // 4,177,920
constexpr uint32_t kMaxTotal = 256u * kCosetOrbits;    // 4,194,304
constexpr uint32_t kEvalBatchCosets = 16u;             // Batch size for ev_lp/ev_dlp evaluation

inline bool bitset_get(const uint8_t* bs, uint32_t idx) noexcept {
    return ((bs[idx >> 3] >> (idx & 7u)) & 1u) != 0u;
}

inline void bitset_set(uint8_t* bs, uint32_t idx) noexcept {
    bs[idx >> 3] = static_cast<uint8_t>(bs[idx >> 3] | static_cast<uint8_t>(1u << (idx & 7u)));
}

// Pure-F_2 Cantor formal derivative for 1-byte scalar polynomial q[0..len-1] (len <= 256)
inline void cantor_formal_deriv_scalar(const uint8_t* src, uint8_t* dst, uint32_t len) noexcept {
    std::memset(dst, 0, len);
    if (len <= 1u) return;
    const uint32_t bits = static_cast<uint32_t>(std::bit_width(len - 1u));
    for (uint32_t j = 0u; j < bits; ++j) {
        const uint32_t bit = 1u << j;
        for (uint32_t i = 0u; i < len; ++i) {
            if ((i & bit) != 0u) {
                dst[i ^ bit] = static_cast<uint8_t>(dst[i ^ bit] ^ src[i]);
            }
        }
    }
}

// Pure-F_2 outer-Cantor Hasse extraction Q^[0..1](0) for scalar length <= 256
inline void outer_cantor_hasse01_scalar(const uint8_t* q, uint32_t len,
                                        uint8_t& h0, uint8_t& h1) noexcept {
    h0 = (len > 0u) ? q[0] : 0u;
    h1 = 0u;
    if (len <= 1u) return;
    const uint32_t log_m = static_cast<uint32_t>(std::bit_width(len - 1u));
    for (uint32_t j = 0u; j < log_m; ++j) {
        const uint32_t idx = 1u << j;
        if (idx < len) h1 = static_cast<uint8_t>(h1 ^ q[idx]);
    }
}

// Bitset of indices contributing to Q^[d](0) in Cantor basis for log_m <= 8 (popcnt <= 3)
struct CantorHasseMasks {
    uint32_t n1 = 0u, n2 = 0u, n3 = 0u;
    uint8_t idx1[8]{};
    uint8_t idx2[32]{};
    uint8_t idx3[72]{};

    void init(uint32_t m_len) noexcept {
        n1 = n2 = n3 = 0u;
        if (m_len <= 1u) return;
        const uint32_t log_m = static_cast<uint32_t>(std::bit_width(m_len - 1u));
        for (uint32_t j = 0u; j < log_m; ++j) {
            if ((1u << j) < m_len) idx1[n1++] = static_cast<uint8_t>(1u << j);
        }
        for (uint32_t j = 1u; j < log_m; j += 2u) {
            if ((1u << j) < m_len) idx2[n2++] = static_cast<uint8_t>(1u << j);
        }
        for (uint32_t a = 0u; a < log_m; ++a) {
            for (uint32_t b = a + 1u; b < log_m; ++b) {
                const uint32_t ab = (1u << a) | (1u << b);
                if (ab < m_len) {
                    idx2[n2++] = static_cast<uint8_t>(ab);
                    if (((a + b) & 1u) != 0u) idx3[n3++] = static_cast<uint8_t>(ab);
                }
                for (uint32_t c = b + 1u; c < log_m; ++c) {
                    const uint32_t abc = ab | (1u << c);
                    if (abc < m_len) idx3[n3++] = static_cast<uint8_t>(abc);
                }
            }
        }
    }
};

}  // namespace

// ============================================================================
// DecodePlan Storage (compact pruned locator)
// ============================================================================
struct Regime2AVariant4CCodec::DecodePlan::Data {
    const Regime2AVariant4CCodec::Impl* owner = nullptr;
    std::vector<uint8_t> mask;
    uint32_t erased_cnt = 0u;
    uint32_t erased_data_cnt = 0u;
    uint32_t B_hasse = 1u;
    bool run_full_parent_hasse = false;

    // Compact bitset of erased orbits (after virtual padding in Zero-Hasse HighRate)
    std::vector<uint8_t> erased_orb_bits;
    std::vector<uint8_t> erased_hasse_flag;  // len 16384 if use_hasse

    // Surviving locator ONLY for cosets in need_surv_cosets:
    // surv_coset_slot[c] >= 0 gives index into lam_surv_blocks (each 16384 uint32_t)
    std::array<int16_t, 256> surv_coset_slot{};
    std::vector<uint32_t> lam_surv_blocks;

    // Inverted derivative locator ONLY for requested erased orbits (CSR per coset!)
    // Store all requested erased orbits for RecoverAllErased (superset of RecoverDataOnly!)
    std::array<uint32_t, 257> dirty_coset_off{};
    std::vector<uint16_t> dirty_orb_pos;
    std::vector<uint32_t> dirty_orb_shard;
    std::vector<uint32_t> dirty_orb_inv_der;

    // Hasse locator arrays (only populated if use_hasse)
    std::vector<uint16_t> lam_h0;
    std::vector<uint16_t> lam_h1;
    std::vector<uint16_t> lam_h2;
    std::vector<uint16_t> lam_h3;
    std::vector<uint16_t> dirty_hasse_pos;
    std::vector<uint32_t> dirty_hasse_shard;
    std::vector<uint16_t> dirty_hasse_inv_l2;
};

// ============================================================================
// Variant 4C Implementation (Baseline ISA + R2ADispatch)
// ============================================================================
struct Regime2AVariant4CCodec::Impl : R2ADispatch {
    uint32_t N = 0u;
    uint32_t K = 0u;
    uint32_t M = 0u;
    uint8_t alpha = kDefaultTowerAlpha;
    uint16_t beta = 0u;
    uint8_t beta_lo = 0u;
    bool point_evaluated = false;
    bool wire_is_planar = true;
    bool use_nt_stores = false;
    LchKernelOpts kopts{};

    // Pure-GF(2^8) contexts & fixed 16,384-orbit inner leaf tables (< 500 KiB total!)
    std::array<uint8_t, 7> h0_basis{};
    LchGF8Context ctx_q{};
    LchGF8Context ctx_low128{};
    LchGF8Context ctx_t1{};
    std::array<uint8_t, 128> y0_base{};
    std::array<uint8_t, 128> a1_tilde{};

    std::vector<uint8_t> y0_hasse_tab;  // 16384: y0_base[pos & 127]
    std::vector<uint16_t> z_hasse_pt;   // 16384: z_h in H_pts (a_2 = 0, a_1 in H_1)
    std::vector<uint8_t> y0_star;       // 16384: y0_tilde_s1[pos]
    std::vector<uint16_t> y_star_16;    // 16384: y* = x_tilde^2 + x_tilde
    std::vector<uint16_t> x_tilde_a01;  // 16384: a0_tilde + a1_tilde*u
    std::vector<TowerTwiddle> tw_a01;   // 16384: pre-folded GF(2^16) twiddle for x_tilde_a01

    std::array<std::array<uint8_t, 256>, 256> pow_tab{};
    std::array<std::array<uint8_t, 256>, 256> inv_pow_tab{};
    std::array<uint16_t, 256> s_u_a2v{};

    // Outer a_2 domain & profile geometry
    bool use_hasse = false;
    bool include_s16_puncture = false;
    Regime2ARateProfile profile = Regime2ARateProfile::HighRate;
    uint32_t M_par = 2u;        // power of 2 in {2, 4, 8, 16, 32, 64, 128, 256}
    uint32_t blk_M2 = 1u;       // outer block size in cosets (HighRate / LowRate)
    uint32_t B_hasse_max = 1u;  // worst-case B_cos for use_hasse when E == M
    LchGF8Context ctx_a2{};
    std::array<uint8_t, 256> a2_vals{};
    std::array<uint8_t, 256> par_nz_rank{};  // For LowRate M_par==256 skipping a2==0 at c=128
    uint32_t par_start_c = 0u;               // For HighRate/MidRateFull (1 if a2_vals[0]==0 else 0)

    // Hasse slot counts (only when use_hasse == true)
    uint32_t hasse_in_parity = 0u;
    uint32_t hasse_in_data = 0u;
    uint32_t orb_par = 0u;
    uint32_t orb_dat = 0u;

    // Worst-case locator sizing bounds (computed at plan time!)
    uint32_t max_part_cosets = 2u;
    uint32_t tree_cap = 2u;
    uint32_t max_surv_cosets_stored = 2u;

    std::shared_ptr<const FwhtGF16Table> fwht_tab;
    DecodePlan cached_enc_plan;
    uint32_t max_team_threads = 1u;
    size_t max_plane_tile = 32u;

    // ------------------------------------------------------------------------
    // O(1) Bidirectional Slot <-> (kind, coset, pos) Mapping (0 heap memory!)
    //   Returns >= 0: active shard index in [0..N-1]
    //   Returns -1:   SHORTENED known-zero slot (NOT erased!)
    //   Returns -2:   PUNCTURED slot (erased!)
    // ------------------------------------------------------------------------
    inline int32_t orb_to_shard(uint32_t c, uint32_t pos) const noexcept {
        if (a2_vals[c] == 0u) return -2;
        if (use_hasse) {
            const uint32_t lin = ((c - 1u) << 14) | pos;
            if (lin < orb_par) return static_cast<int32_t>(K + hasse_in_parity + lin);
            if (lin < orb_par + orb_dat) return static_cast<int32_t>(hasse_in_data + (lin - orb_par));
            return -1;  // Shortened known zero!
        }
        if (profile == Regime2ARateProfile::HighRate) {
            if (c < blk_M2) {
                const uint32_t lin = ((c - par_start_c) << 14) | pos;
                return (lin < M) ? static_cast<int32_t>(K + lin) : -2;
            }
            const uint32_t lin = ((c - blk_M2) << 14) | pos;
            return (lin < K) ? static_cast<int32_t>(lin) : -1;
        }
        if (profile == Regime2ARateProfile::LowRate) {
            if (c < blk_M2) {
                const uint32_t lin = (c << 14) | pos;
                return (lin < K) ? static_cast<int32_t>(lin) : -1;
            }
            const uint32_t lin = (static_cast<uint32_t>(par_nz_rank[c]) << 14) | pos;
            return (lin < M) ? static_cast<int32_t>(K + lin) : -2;
        }
        // MidRateFull
        const uint32_t lin = ((c - par_start_c) << 14) | pos;
        return (lin < N) ? static_cast<int32_t>(lin) : -2;
    }

    inline int32_t hasse_to_shard(uint32_t pos) const noexcept {
        if (!use_hasse) return -2;
        if (pos < hasse_in_parity) return static_cast<int32_t>(K + pos);
        if (pos < hasse_in_parity + hasse_in_data) return static_cast<int32_t>(pos - hasse_in_parity);
        return -1;  // Shortened known zero!
    }

    // Returns true if shard `s` is an orbit slot (writing c, pos), false if Hasse (writing pos).
    inline bool shard_to_loc(uint32_t s, uint32_t& c_out, uint32_t& pos_out) const noexcept {
        if (use_hasse) {
            if (s < K) {
                if (s < hasse_in_data) {
                    c_out = 0u;
                    pos_out = hasse_in_parity + s;
                    return false;
                }
                const uint32_t lin = orb_par + (s - hasse_in_data);
                c_out = 1u + (lin >> 14);
                pos_out = lin & 16383u;
                return true;
            }
            const uint32_t j = s - K;
            if (j < hasse_in_parity) {
                c_out = 0u;
                pos_out = j;
                return false;
            }
            const uint32_t lin = j - hasse_in_parity;
            c_out = 1u + (lin >> 14);
            pos_out = lin & 16383u;
            return true;
        }
        if (profile == Regime2ARateProfile::HighRate) {
            if (s < K) {
                c_out = blk_M2 + (s >> 14);
                pos_out = s & 16383u;
                return true;
            }
            const uint32_t j = s - K;
            c_out = par_start_c + (j >> 14);
            pos_out = j & 16383u;
            return true;
        }
        if (profile == Regime2ARateProfile::LowRate) {
            if (s < K) {
                c_out = s >> 14;
                pos_out = s & 16383u;
                return true;
            }
            const uint32_t j = s - K;
            const uint32_t r_rank = j >> 14;
            uint32_t c = blk_M2 + r_rank;
            if (include_s16_puncture && c >= 128u) ++c;  // skip a2_vals[128] == 0!
            c_out = c;
            pos_out = j & 16383u;
            return true;
        }
        // MidRateFull
        c_out = par_start_c + (s >> 14);
        pos_out = s & 16383u;
        return true;
    }

    inline bool has_direct_encode() const noexcept {
        return (!use_hasse) && (profile == Regime2ARateProfile::HighRate ||
                                profile == Regime2ARateProfile::LowRate);
    }

    inline uint16_t eval_s_u_orbit(uint8_t a2, uint32_t pos) const noexcept {
        const uint8_t a1 = gf256_mul(a2, a1_tilde[pos >> 7]);
        return static_cast<uint16_t>(gf256_trace(a1) ^ s_u_a2v[a2]);
    }

    // ------------------------------------------------------------------------
    // Scalar 1-Byte GF(2^8) Transforms (Used ONLY in Locator Setup)
    // ------------------------------------------------------------------------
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
            for (size_t j = 0u; j < 4u; ++j) m2c_scalar(a + 4u * j, 4u);
            for (size_t k = 0u; k < 4u; ++k) {
                uint8_t col[4] = { a[k], a[4u + k], a[8u + k], a[12u + k] };
                m2c_scalar(col, 4u);
                a[k] = col[0]; a[4u + k] = col[1]; a[8u + k] = col[2]; a[12u + k] = col[3];
            }
            return;
        }
        const size_t Mc = n / 16u;
        if (Mc > 16u) return;
        taylor_expand_scalar(a, n, 16u);
        for (size_t j = 0u; j < Mc; ++j) m2c_scalar(a + 16u * j, 16u);
        uint8_t col[16];
        for (size_t k = 0u; k < 16u; ++k) {
            for (size_t j = 0u; j < Mc; ++j) col[j] = a[16u * j + k];
            m2c_scalar(col, Mc);
            for (size_t j = 0u; j < Mc; ++j) a[16u * j + k] = col[j];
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
            for (size_t k = 0u; k < 4u; ++k) {
                uint8_t col[4] = { a[k], a[4u + k], a[8u + k], a[12u + k] };
                c2m_scalar(col, 4u);
                a[k] = col[0]; a[4u + k] = col[1]; a[8u + k] = col[2]; a[12u + k] = col[3];
            }
            for (size_t j = 0u; j < 4u; ++j) c2m_scalar(a + 4u * j, 4u);
            taylor_unexpand_scalar(a, 16u, 4u);
            return;
        }
        const size_t Mc = n / 16u;
        if (Mc > 16u) return;
        uint8_t col[16];
        for (size_t k = 0u; k < 16u; ++k) {
            for (size_t j = 0u; j < Mc; ++j) col[j] = a[16u * j + k];
            c2m_scalar(col, Mc);
            for (size_t j = 0u; j < Mc; ++j) a[16u * j + k] = col[j];
        }
        for (size_t j = 0u; j < Mc; ++j) c2m_scalar(a + 16u * j, 16u);
        taylor_unexpand_scalar(a, n, 16u);
    }

    void lch_fft_scalar(const LchGF8Context& ctx, uint8_t* a, uint32_t shift, uint32_t size) const noexcept {
        if (size <= 1u) return;
        const int log_n = static_cast<int>(std::countr_zero(size));
        for (int stage = log_n - 1; stage >= 0; --stage) {
            const uint32_t half = 1u << stage;
            const uint32_t step = half << 1;
            if (half >= 32u) {
                for (uint32_t blk = 0u; blk < size; blk += step) {
                    const uint8_t tw = ctx.tw[static_cast<size_t>(stage)][(shift + blk) >> (stage + 1)];
                    gf8_r2_fwd_loop(a + blk, a + blk + half, half, tw, 1u, 0u, false);
                }
            } else {
                for (uint32_t blk = 0u; blk < size; blk += step) {
                    const uint8_t tw = ctx.tw[static_cast<size_t>(stage)][(shift + blk) >> (stage + 1)];
                    if (tw == 0u) {
                        for (uint32_t i = 0u; i < half; ++i) {
                            a[blk + half + i] = static_cast<uint8_t>(a[blk + i] ^ a[blk + half + i]);
                        }
                    } else if (tw == 1u) {
                        for (uint32_t i = 0u; i < half; ++i) {
                            const uint8_t lo = static_cast<uint8_t>(a[blk + i] ^ a[blk + half + i]);
                            a[blk + half + i] = a[blk + i];
                            a[blk + i] = lo;
                        }
                    } else {
                        for (uint32_t i = 0u; i < half; ++i) {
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
                for (uint32_t blk = 0u; blk < size; blk += step) {
                    const uint8_t tw = ctx.tw[static_cast<size_t>(stage)][(shift + blk) >> (stage + 1)];
                    gf8_r2_inv_loop(a + blk, a + blk + half, half, tw, 1u, 0u, false);
                }
            } else {
                for (uint32_t blk = 0u; blk < size; blk += step) {
                    const uint8_t tw = ctx.tw[static_cast<size_t>(stage)][(shift + blk) >> (stage + 1)];
                    if (tw == 0u) {
                        for (uint32_t i = 0u; i < half; ++i) {
                            a[blk + half + i] = static_cast<uint8_t>(a[blk + i] ^ a[blk + half + i]);
                        }
                    } else if (tw == 1u) {
                        for (uint32_t i = 0u; i < half; ++i) {
                            const uint8_t lo = a[blk + i];
                            const uint8_t hi = a[blk + half + i];
                            a[blk + half + i] = static_cast<uint8_t>(lo ^ hi);
                            a[blk + i] = hi;
                        }
                    } else {
                        for (uint32_t i = 0u; i < half; ++i) {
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

    // 1-byte scalar single_a2 inverse from GF(2^16) (when B_ev == 0, e.g. leaf coset locator)
    CHEETAH_NOINLINE_NOVEC
    void scalar_a2_inverse_from_gf16(const uint16_t* vals16, uint8_t a2,
                                     uint8_t* poly_out_65536, uint8_t* sc_32768) const noexcept {
        uint8_t* A_v3b = sc_32768;
        uint8_t a_ev[128], b_ev[128], c[256];
        for (uint32_t m1 = 0u; m1 < 128u; ++m1) {
            const uint8_t t1 = ctx_t1.points[m1];
            const uint32_t base = 128u * m1;
            for (uint32_t j = 0u; j < 128u; ++j) {
                const uint16_t v = vals16[base + j];
                const uint8_t hi = tower_hi(v);
                a_ev[j] = static_cast<uint8_t>(tower_lo(v) ^ gf256_mul(y0_star[base + j], hi));
                b_ev[j] = hi;
            }
            lch_ifft_scalar(ctx_low128, a_ev, 0u, 128u);
            lch_ifft_scalar(ctx_low128, b_ev, 0u, 128u);
            for (uint32_t j = 0u; j < 128u; ++j) {
                c[2u * j] = a_ev[j];
                c[2u * j + 1u] = b_ev[j];
            }
            c2m_scalar(c, 256u);
            const auto& iptab = inv_pow_tab[t1];
            for (uint32_t k = 0u; k < 256u; ++k) {
                A_v3b[k * 128u + m1] = gf256_mul(c[k], iptab[k]);
            }
        }
        for (uint32_t k = 0u; k < 256u; ++k) {
            uint8_t* row = A_v3b + k * 128u;
            lch_ifft_scalar(ctx_t1, row, 0u, 128u);
            c2m_scalar(row, 128u);
        }
        uint8_t* A_mon = poly_out_65536 + 32768u;
        for (uint32_t j = 0u; j < 128u; ++j) {
            for (uint32_t k = 0u; k < 256u; ++k) {
                A_mon[256u * j + k] = A_v3b[k * 128u + j];
            }
        }
        taylor_unexpand_scalar(A_mon, 32768u, 256u);
        std::memcpy(sc_32768, A_mon, 32768u);
        for (uint32_t m = 0u; m < 32768u; ++m) {
            poly_out_65536[2u * m] = sc_32768[m];
            poly_out_65536[2u * m + 1u] = 0u;
        }
        taylor_unexpand_scalar(poly_out_65536, 65536u, 2u);
        if (a2 != 1u) {
            const auto& iptab = inv_pow_tab[a2];
            for (uint32_t k = 0u; k < 65536u; ++k) {
                poly_out_65536[k] = gf256_mul(poly_out_65536[k], iptab[k % 255u]);
            }
        }
    }

    // 1-byte scalar single_a2 forward -> exact GF(2^32) point evaluations (sc_131072 = 128 KiB)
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
            for (uint32_t k = 0u; k < 65536u; ++k) {
                q[k] = gf256_mul(poly_65536[k], ptab[k % 255u]);
            }
        }
        taylor_expand_scalar(q, 65536u, 2u);
        for (uint32_t m = 0u; m < 32768u; ++m) {
            A_buf[m] = q[2u * m];
            B_buf[m] = q[2u * m + 1u];
        }
        taylor_expand_scalar(A_buf, 32768u, 256u);
        taylor_expand_scalar(B_buf, 32768u, 256u);
        uint8_t* A_v3b = q;
        uint8_t* B_v3b = q + 32768u;
        for (uint32_t k = 0u; k < 256u; ++k) {
            uint8_t* ar = A_v3b + k * 128u;
            uint8_t* br = B_v3b + k * 128u;
            for (uint32_t j = 0u; j < 128u; ++j) {
                ar[j] = A_buf[256u * j + k];
                br[j] = B_buf[256u * j + k];
            }
            m2c_scalar(ar, 128u);
            m2c_scalar(br, 128u);
            lch_fft_scalar(ctx_t1, ar, 0u, 128u);
            lch_fft_scalar(ctx_t1, br, 0u, 128u);
        }
        uint8_t ca[256], cb[256], a0[128], a1[128], b0[128], b1[128];
        for (uint32_t m1 = 0u; m1 < 128u; ++m1) {
            const uint8_t t1 = ctx_t1.points[m1];
            const auto& ptab = pow_tab[t1];
            for (uint32_t k = 0u; k < 256u; ++k) {
                ca[k] = gf256_mul(A_v3b[k * 128u + m1], ptab[k]);
                cb[k] = gf256_mul(B_v3b[k * 128u + m1], ptab[k]);
            }
            m2c_scalar(ca, 256u);
            m2c_scalar(cb, 256u);
            for (uint32_t j = 0u; j < 128u; ++j) {
                a0[j] = ca[2u * j]; a1[j] = ca[2u * j + 1u];
                b0[j] = cb[2u * j]; b1[j] = cb[2u * j + 1u];
            }
            lch_fft_scalar(ctx_low128, a0, 0u, 128u);
            lch_fft_scalar(ctx_low128, a1, 0u, 128u);
            lch_fft_scalar(ctx_low128, b0, 0u, 128u);
            lch_fft_scalar(ctx_low128, b1, 0u, 128u);
            const uint32_t base = 128u * m1;
            for (uint32_t j = 0u; j < 128u; ++j) {
                const uint32_t pos = base + j;
                const uint8_t y0s = y0_star[pos];
                const uint16_t A_pt = tower_pack(static_cast<uint8_t>(a0[j] ^ gf256_mul(y0s, a1[j])), a1[j]);
                const uint16_t B_pt = tower_pack(static_cast<uint8_t>(b0[j] ^ gf256_mul(y0s, b1[j])), b1[j]);
                const uint16_t L0 = static_cast<uint16_t>(A_pt ^ tower_mul(x_tilde_a01[pos], B_pt, alpha));
                out_gf32_16384[pos] = gf32_pack(L0, B_pt);
            }
        }
    }

    // 1-byte scalar single_a2 inverse from general GF(2^32) evaluations (for subproduct tree merge)
    CHEETAH_NOINLINE_NOVEC
    void scalar_a2_inverse_from_gf32(const uint32_t* vals32, uint8_t a2,
                                     uint8_t* poly_out_65536, uint8_t* sc_131072) const noexcept {
        uint8_t* A_v3b = sc_131072;
        uint8_t* B_v3b = sc_131072 + 32768u;
        uint8_t* A_buf = sc_131072 + 65536u;
        uint8_t* B_buf = A_buf + 32768u;
        uint8_t a0[128], a1[128], b0[128], b1[128], ca[256], cb[256];
        for (uint32_t m1 = 0u; m1 < 128u; ++m1) {
            const uint8_t t1 = ctx_t1.points[m1];
            const uint32_t base = 128u * m1;
            for (uint32_t j = 0u; j < 128u; ++j) {
                const uint32_t pos = base + j;
                const uint32_t v = vals32[pos];
                const uint16_t B_pt = gf32_hi(v);
                const uint16_t A_pt = static_cast<uint16_t>(gf32_lo(v) ^ tower_mul(x_tilde_a01[pos], B_pt, alpha));
                const uint8_t y0s = y0_star[pos];
                const uint8_t ah = tower_hi(A_pt);
                const uint8_t bh = tower_hi(B_pt);
                a0[j] = static_cast<uint8_t>(tower_lo(A_pt) ^ gf256_mul(y0s, ah));
                a1[j] = ah;
                b0[j] = static_cast<uint8_t>(tower_lo(B_pt) ^ gf256_mul(y0s, bh));
                b1[j] = bh;
            }
            lch_ifft_scalar(ctx_low128, a0, 0u, 128u);
            lch_ifft_scalar(ctx_low128, a1, 0u, 128u);
            lch_ifft_scalar(ctx_low128, b0, 0u, 128u);
            lch_ifft_scalar(ctx_low128, b1, 0u, 128u);
            for (uint32_t j = 0u; j < 128u; ++j) {
                ca[2u * j] = a0[j]; ca[2u * j + 1u] = a1[j];
                cb[2u * j] = b0[j]; cb[2u * j + 1u] = b1[j];
            }
            c2m_scalar(ca, 256u);
            c2m_scalar(cb, 256u);
            const auto& iptab = inv_pow_tab[t1];
            for (uint32_t k = 0u; k < 256u; ++k) {
                A_v3b[k * 128u + m1] = gf256_mul(ca[k], iptab[k]);
                B_v3b[k * 128u + m1] = gf256_mul(cb[k], iptab[k]);
            }
        }
        for (uint32_t k = 0u; k < 256u; ++k) {
            uint8_t* ar = A_v3b + k * 128u;
            uint8_t* br = B_v3b + k * 128u;
            lch_ifft_scalar(ctx_t1, ar, 0u, 128u);
            lch_ifft_scalar(ctx_t1, br, 0u, 128u);
            c2m_scalar(ar, 128u);
            c2m_scalar(br, 128u);
            for (uint32_t j = 0u; j < 128u; ++j) {
                A_buf[256u * j + k] = ar[j];
                B_buf[256u * j + k] = br[j];
            }
        }
        taylor_unexpand_scalar(A_buf, 32768u, 256u);
        taylor_unexpand_scalar(B_buf, 32768u, 256u);
        for (uint32_t m = 0u; m < 32768u; ++m) {
            poly_out_65536[2u * m] = A_buf[m];
            poly_out_65536[2u * m + 1u] = B_buf[m];
        }
        taylor_unexpand_scalar(poly_out_65536, 65536u, 2u);
        if (a2 != 1u) {
            const auto& iptab = inv_pow_tab[a2];
            for (uint32_t k = 0u; k < 65536u; ++k) {
                poly_out_65536[k] = gf256_mul(poly_out_65536[k], iptab[k % 255u]);
            }
        }
    }

    // 1-byte scalar full GF(2^16) forward on ALL 65,536 points (for a_2 = 0 top merge!)
    CHEETAH_NOINLINE_NOVEC
    void scalar_full_fq2_forward_all(const uint8_t* poly_65536, uint16_t* out_65536,
                                     uint8_t* sc_131072) const noexcept {
        uint8_t* buf = sc_131072;
        uint8_t* eval_t = sc_131072 + 65536u;  // [k * 256 + m1]
        std::memcpy(buf, poly_65536, 65536u);
        taylor_expand_scalar(buf, 65536u, 256u);
        for (uint32_t k = 0u; k < 256u; ++k) {
            uint8_t* col = eval_t + k * 256u;
            for (uint32_t m = 0u; m < 256u; ++m) col[m] = buf[256u * m + k];
            m2c_scalar(col, 256u);
            lch_fft_scalar(ctx_q, col, 0u, 256u);
        }
        uint8_t c[256], ev0[128], ev1[128];
        for (uint32_t m1 = 0u; m1 < 256u; ++m1) {
            const uint8_t a1 = ctx_q.points[m1];
            if (a1 == 0u) {
                for (uint32_t k = 0u; k < 256u; ++k) c[k] = eval_t[k * 256u + m1];
                m2c_scalar(c, 256u);
                lch_fft_scalar(ctx_q, c, 0u, 256u);
                for (uint32_t j = 0u; j < 256u; ++j) {
                    out_65536[tower_pack(ctx_q.points[j], 0u)] = static_cast<uint16_t>(c[j]);
                }
            } else {
                const auto& ptab = pow_tab[a1];
                for (uint32_t k = 0u; k < 256u; ++k) c[k] = gf256_mul(eval_t[k * 256u + m1], ptab[k]);
                m2c_scalar(c, 256u);
                for (uint32_t j = 0u; j < 128u; ++j) {
                    ev0[j] = c[2u * j];
                    ev1[j] = c[2u * j + 1u];
                }
                lch_fft_scalar(ctx_low128, ev0, 0u, 128u);
                lch_fft_scalar(ctx_low128, ev1, 0u, 128u);
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const uint8_t yt = y0_base[j];
                    const uint8_t y0 = gf256_mul(a1, yt);
                    const uint16_t v = tower_pack(static_cast<uint8_t>(ev0[j] ^ gf256_mul(yt, ev1[j])), ev1[j]);
                    out_65536[tower_pack(y0, a1)] = v;
                    out_65536[tower_pack(static_cast<uint8_t>(y0 ^ a1), a1)] = tower_frobenius(v);
                }
            }
        }
    }

    // 1-byte scalar full GF(2^16) inverse from ALL 65,536 points (for a_2 = 0 top merge & Lambda_H!)
    CHEETAH_NOINLINE_NOVEC
    void scalar_full_fq2_inverse_all(const uint16_t* vals_65536, uint8_t* poly_out_65536,
                                     uint8_t* sc_131072) const noexcept {
        uint8_t* eval_t = sc_131072;  // [k * 256 + m1]
        uint8_t c[256], ev0[128], ev1[128];
        for (uint32_t m1 = 0u; m1 < 256u; ++m1) {
            const uint8_t a1 = ctx_q.points[m1];
            if (a1 == 0u) {
                for (uint32_t j = 0u; j < 256u; ++j) {
                    c[j] = static_cast<uint8_t>(vals_65536[tower_pack(ctx_q.points[j], 0u)] & 0xFFu);
                }
                lch_ifft_scalar(ctx_q, c, 0u, 256u);
                c2m_scalar(c, 256u);
                for (uint32_t k = 0u; k < 256u; ++k) eval_t[k * 256u + m1] = c[k];
            } else {
                const auto& iptab = inv_pow_tab[a1];
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const uint8_t yt = y0_base[j];
                    const uint8_t y0 = gf256_mul(a1, yt);
                    const uint16_t v = vals_65536[tower_pack(y0, a1)];
                    const uint8_t vh = tower_hi(v);
                    ev0[j] = static_cast<uint8_t>(tower_lo(v) ^ gf256_mul(yt, vh));
                    ev1[j] = vh;
                }
                lch_ifft_scalar(ctx_low128, ev0, 0u, 128u);
                lch_ifft_scalar(ctx_low128, ev1, 0u, 128u);
                for (uint32_t j = 0u; j < 128u; ++j) {
                    c[2u * j] = ev0[j];
                    c[2u * j + 1u] = ev1[j];
                }
                c2m_scalar(c, 256u);
                for (uint32_t k = 0u; k < 256u; ++k) {
                    eval_t[k * 256u + m1] = gf256_mul(c[k], iptab[k]);
                }
            }
        }
        for (uint32_t k = 0u; k < 256u; ++k) {
            uint8_t* col = eval_t + k * 256u;
            lch_ifft_scalar(ctx_q, col, 0u, 256u);
            c2m_scalar(col, 256u);
            for (uint32_t m = 0u; m < 256u; ++m) poly_out_65536[256u * m + k] = col[m];
        }
        taylor_unexpand_scalar(poly_out_65536, 65536u, 256u);
    }

    // 1-byte scalar Hasse polynomial evaluation on all 16,384 Hasse orbits H_pts
    CHEETAH_NOINLINE_NOVEC
    void scalar_hasse_eval_poly(const uint8_t* poly_65536, uint16_t* out_16384,
                                uint8_t* sc_131072) const noexcept {
        uint8_t* buf = sc_131072;
        uint8_t* v3b = sc_131072 + 65536u;  // [k * 128 + m1]
        std::memcpy(buf, poly_65536, 65536u);
        taylor_expand_scalar(buf, 65536u, 256u);
        uint8_t col[256];
        for (uint32_t k = 0u; k < 256u; ++k) {
            for (uint32_t m = 0u; m < 256u; ++m) col[m] = buf[256u * m + k];
            m2c_scalar(col, 256u);
            uint8_t* row = v3b + k * 128u;
            for (uint32_t m = 0u; m < 128u; ++m) row[m] = static_cast<uint8_t>(col[m] ^ col[m + 128u]);
            lch_fft_scalar(ctx_t1, row, 0u, 128u);
        }
        uint8_t c[256], ev0[128], ev1[128];
        for (uint32_t m1 = 0u; m1 < 128u; ++m1) {
            const uint8_t t1 = ctx_t1.points[m1];
            const auto& ptab = pow_tab[t1];
            for (uint32_t k = 0u; k < 256u; ++k) c[k] = gf256_mul(v3b[k * 128u + m1], ptab[k]);
            m2c_scalar(c, 256u);
            for (uint32_t j = 0u; j < 128u; ++j) {
                ev0[j] = c[2u * j];
                ev1[j] = c[2u * j + 1u];
            }
            lch_fft_scalar(ctx_low128, ev0, 0u, 128u);
            lch_fft_scalar(ctx_low128, ev1, 0u, 128u);
            const uint32_t base = 128u * m1;
            for (uint32_t j = 0u; j < 128u; ++j) {
                const uint8_t a0 = static_cast<uint8_t>(ev0[j] ^ gf256_mul(y0_base[j], ev1[j]));
                out_16384[base + j] = tower_pack(a0, ev1[j]);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Pruned Coset-Factored Pure-GF(2^8) Subproduct-Tree Locator (0 Mallocs!)
    // ------------------------------------------------------------------------
    struct LocatorView {
        const uint8_t* erased_orb_bits = nullptr;
        const uint8_t* erased_hasse_flag = nullptr;
        std::array<int16_t, 256> surv_coset_slot{};
        const uint32_t* lam_surv_blocks = nullptr;

        // Requested erased orbits (CSR per coset) + Montgomery batch-inverted Lambda'(x_e)^-1
        std::array<uint32_t, 257> dirty_coset_off{};
        const uint16_t* dirty_orb_pos = nullptr;
        const uint32_t* dirty_orb_shard = nullptr;
        const uint32_t* dirty_orb_inv_der = nullptr;
        uint32_t num_dirty_orbs = 0u;

        // Hasse locator (valid when use_hasse == true)
        const uint16_t* lam_h0 = nullptr;
        const uint16_t* lam_h1 = nullptr;
        const uint16_t* lam_h2 = nullptr;
        const uint16_t* lam_h3 = nullptr;
        const uint16_t* dirty_hasse_pos = nullptr;
        const uint32_t* dirty_hasse_shard = nullptr;
        const uint16_t* dirty_hasse_inv_l2 = nullptr;
        uint32_t num_dirty_hasse = 0u;
        uint32_t B_hasse = 1u;
        bool run_full_parent_hasse = false;
    };

    struct LocatorScratch {
        uint8_t* erased_orb_bits = nullptr;
        uint8_t* erased_hasse_flag = nullptr;
        uint32_t* lam_surv_blocks = nullptr;
        uint16_t* dirty_orb_pos = nullptr;
        uint32_t* dirty_orb_shard = nullptr;
        uint32_t* dirty_orb_inv_der = nullptr;
        uint32_t* batch_inv4_prefix = nullptr;
        uint16_t* lam_h0 = nullptr;
        uint16_t* lam_h1 = nullptr;
        uint16_t* lam_h2 = nullptr;
        uint16_t* lam_h3 = nullptr;
        uint16_t* dirty_hasse_pos = nullptr;
        uint32_t* dirty_hasse_shard = nullptr;
        uint16_t* dirty_hasse_inv_l2 = nullptr;
        uint16_t* batch_inv2_prefix = nullptr;
        uint16_t* lh_on_fq2 = nullptr;
        uint8_t* lh_mon = nullptr;
        uint8_t* tree_a = nullptr;
        uint8_t* tree_b = nullptr;
        uint8_t* mul_a = nullptr;
        uint8_t* mul_b = nullptr;
        uint16_t* fwht_roots = nullptr;
        uint32_t* fwht_sc = nullptr;
        uint16_t* fwht_out = nullptr;
        uint16_t* vals16_tmp = nullptr;
        uint16_t* vals16_tmp2 = nullptr;
        uint32_t* eval32_a = nullptr;
        uint32_t* eval32_b = nullptr;
        uint32_t* eval32_c = nullptr;
        uint8_t* scalar_sc = nullptr;
    };

    LocatorScratch layout_locator_ws(CheckedWorkspaceLayout& lay) const noexcept {
        LocatorScratch s{};
        s.erased_orb_bits = lay.alloc_bytes(static_cast<size_t>(M_par) * (kCosetOrbits / 8u));
        if (use_hasse) {
            s.erased_hasse_flag = lay.alloc_bytes(kCosetOrbits);
        }
        if (max_surv_cosets_stored > 0u) {
            s.lam_surv_blocks = lay.alloc_matrix<uint32_t>(max_surv_cosets_stored, kCosetOrbits);
        }
        const size_t max_dirty = std::max<size_t>(1u, M);
        s.dirty_orb_pos = lay.alloc_array<uint16_t>(max_dirty);
        s.dirty_orb_shard = lay.alloc_array<uint32_t>(max_dirty);
        s.dirty_orb_inv_der = lay.alloc_array<uint32_t>(max_dirty);
        s.batch_inv4_prefix = lay.alloc_array<uint32_t>(max_dirty);
        if (use_hasse) {
            s.lam_h0 = lay.alloc_array<uint16_t>(kCosetOrbits);
            s.lam_h1 = lay.alloc_array<uint16_t>(kCosetOrbits);
            s.lam_h2 = lay.alloc_array<uint16_t>(kCosetOrbits);
            s.lam_h3 = lay.alloc_array<uint16_t>(kCosetOrbits);
            const size_t max_dh = std::max<size_t>(1u, hasse_in_parity + hasse_in_data);
            s.dirty_hasse_pos = lay.alloc_array<uint16_t>(max_dh);
            s.dirty_hasse_shard = lay.alloc_array<uint32_t>(max_dh);
            s.dirty_hasse_inv_l2 = lay.alloc_array<uint16_t>(max_dh);
            s.batch_inv2_prefix = lay.alloc_array<uint16_t>(max_dh);
            s.lh_on_fq2 = lay.alloc_array<uint16_t>(kCosetPts);
            s.lh_mon = lay.alloc_bytes(kCosetPts);
        }
        s.tree_a = lay.alloc_matrix<uint8_t>(tree_cap, kCosetPts);
        s.tree_b = lay.alloc_matrix<uint8_t>(tree_cap, kCosetPts);
        s.mul_a = lay.alloc_matrix<uint8_t>(tree_cap, kCosetPts);
        s.mul_b = lay.alloc_matrix<uint8_t>(tree_cap, kCosetPts);
        s.fwht_roots = lay.alloc_array<uint16_t>(32768u);
        s.fwht_sc = lay.alloc_array<uint32_t>(kCosetPts);
        s.fwht_out = lay.alloc_array<uint16_t>(kCosetPts);
        s.vals16_tmp = lay.alloc_array<uint16_t>(kCosetPts);
        s.vals16_tmp2 = lay.alloc_array<uint16_t>(kCosetPts);
        s.eval32_a = lay.alloc_array<uint32_t>(kCosetOrbits);
        s.eval32_b = lay.alloc_array<uint32_t>(kCosetOrbits);
        s.eval32_c = lay.alloc_array<uint32_t>(kCosetOrbits);
        s.scalar_sc = lay.alloc_bytes(131072u);
        return s;
    }

    size_t locator_ws_bytes() const noexcept {
        CheckedWorkspaceLayout lay{};
        (void)layout_locator_ws(lay);
        return lay.total_bytes();
    }

    size_t encode_fallback_ws_bytes() const noexcept {
        if (has_direct_encode()) return 0u;
        CheckedWorkspaceLayout lay{};
        (void)lay.alloc_array<uint8_t*>(N);
        (void)lay.alloc_bytes(N);
        return lay.total_bytes();
    }

    // Multiply two W_24 outer-Cantor polynomials stored in [m * 65536 + k] layout!
    void w24_mul_polys_scalar(const uint8_t* poly_a, uint32_t la,
                              const uint8_t* poly_b, uint32_t lb,
                              uint8_t* out_prod, uint32_t actual_len,
                              uint32_t need, LocatorScratch& sc) const noexcept {
        LchGF8Context sub_ctx{};
        if (need <= 128u) {
            const int d_sub = static_cast<int>(std::countr_zero(need));
            sub_ctx.init(h0_basis.data(), d_sub, alpha);
        } else {
            sub_ctx = ctx_q;
        }
        // Forward outer LCH FFT along a_2 for each k = 0..65535 into sc.mul_a[c][k] & sc.mul_b[c][k]
        uint8_t row_a[256], row_b[256];
        for (uint32_t k = 0u; k < kCosetPts; ++k) {
            for (uint32_t m = 0u; m < la; ++m) row_a[m] = poly_a[static_cast<size_t>(m) * kCosetPts + k];
            std::memset(row_a + la, 0, need - la);
            lch_fft_scalar(sub_ctx, row_a, 0u, need);
            for (uint32_t c = 0u; c < need; ++c) sc.mul_a[static_cast<size_t>(c) * kCosetPts + k] = row_a[c];

            for (uint32_t m = 0u; m < lb; ++m) row_b[m] = poly_b[static_cast<size_t>(m) * kCosetPts + k];
            std::memset(row_b + lb, 0, need - lb);
            lch_fft_scalar(sub_ctx, row_b, 0u, need);
            for (uint32_t c = 0u; c < need; ++c) sc.mul_b[static_cast<size_t>(c) * kCosetPts + k] = row_b[c];
        }

        // Per-coset pointwise multiply & inverse -> overwrite sc.mul_a[c][0..65535]
        for (uint32_t c = 0u; c < need; ++c) {
            const uint8_t a2 = sub_ctx.points[c];
            uint8_t* pa = sc.mul_a + static_cast<size_t>(c) * kCosetPts;
            const uint8_t* pb = sc.mul_b + static_cast<size_t>(c) * kCosetPts;
            if (a2 == 0u) {
                scalar_full_fq2_forward_all(pa, sc.vals16_tmp, sc.scalar_sc);
                scalar_full_fq2_forward_all(pb, sc.vals16_tmp2, sc.scalar_sc);
                for (uint32_t i = 0u; i < kCosetPts; ++i) {
                    sc.vals16_tmp[i] = tower_mul(sc.vals16_tmp[i], sc.vals16_tmp2[i], alpha);
                }
                scalar_full_fq2_inverse_all(sc.vals16_tmp, pa, sc.scalar_sc);
            } else {
                scalar_a2_forward_to_gf32(pa, a2, sc.eval32_a, sc.scalar_sc);
                scalar_a2_forward_to_gf32(pb, a2, sc.eval32_b, sc.scalar_sc);
                for (uint32_t i = 0u; i < kCosetOrbits; ++i) {
                    sc.eval32_c[i] = gf32_mul(sc.eval32_a[i], sc.eval32_b[i], alpha, beta);
                }
                scalar_a2_inverse_from_gf32(sc.eval32_c, a2, pa, sc.scalar_sc);
            }
        }

        // Inverse outer LCH IFFT along a_2 for each k = 0..65535 -> out_prod[0..actual_len-1][k]
        for (uint32_t k = 0u; k < kCosetPts; ++k) {
            for (uint32_t c = 0u; c < need; ++c) row_a[c] = sc.mul_a[static_cast<size_t>(c) * kCosetPts + k];
            lch_ifft_scalar(sub_ctx, row_a, 0u, need);
            for (uint32_t m = 0u; m < actual_len; ++m) {
                out_prod[static_cast<size_t>(m) * kCosetPts + k] = row_a[m];
            }
        }
    }

    CHEETAH_NOINLINE_NOVEC
    void prepare_locator(const uint8_t* erased_mask, DecodeMode mode,
                         uint8_t* loc_ws, size_t loc_ws_cap,
                         LocatorView& loc) const noexcept {
        CheckedWorkspaceLayout lay(loc_ws, loc_ws_cap);
        LocatorScratch sc = layout_locator_ws(lay);
        assert(!lay.overflow);

        const size_t bits_bytes = static_cast<size_t>(M_par) * (kCosetOrbits / 8u);
        std::memset(sc.erased_orb_bits, 0, bits_bytes);
        if (use_hasse) {
            std::memset(sc.erased_hasse_flag, 0, kCosetOrbits);
        }

        std::array<uint32_t, 256> coset_e_cnt{};
        std::array<uint32_t, 256> coset_dirty_cnt{};
        uint32_t total_erased_hasse = 0u;
        uint32_t num_dirty_hasse = 0u;

        // 1. Mark active erased code shards + count requested dirty outputs per coset
        for (uint32_t s = 0u; s < N; ++s) {
            if (erased_mask[s] == 0u) continue;
            uint32_t c = 0u, pos = 0u;
            const bool is_orb = shard_to_loc(s, c, pos);
            const bool req_out = (mode == DecodeMode::RecoverAllErased) || (s < K);
            if (is_orb) {
                bitset_set(sc.erased_orb_bits, (c << 14) | pos);
                ++coset_e_cnt[c];
                // For Zero-Hasse HighRate / LowRate, erased parity is re-encoded; only data needs Lambda'^-1!
                const bool need_der = use_hasse ? req_out
                    : (profile == Regime2ARateProfile::MidRateFull ? req_out : (s < K));
                if (need_der) ++coset_dirty_cnt[c];
            } else {
                sc.erased_hasse_flag[pos] = 1u;
                ++total_erased_hasse;
                if (req_out) {
                    sc.dirty_hasse_pos[num_dirty_hasse] = static_cast<uint16_t>(pos);
                    sc.dirty_hasse_shard[num_dirty_hasse] = s;
                    ++num_dirty_hasse;
                }
            }
        }

        // Build CSR dirty orbit list per coset (ONLY real erased slots needing Lambda'(x_e)^-1!)
        loc.dirty_coset_off[0] = 0u;
        for (uint32_t c = 0u; c < 256u; ++c) {
            loc.dirty_coset_off[c + 1u] = loc.dirty_coset_off[c] + coset_dirty_cnt[c];
        }
        loc.num_dirty_orbs = loc.dirty_coset_off[256];
        std::array<uint32_t, 256> write_cur{};
        for (uint32_t c = 0u; c < 256u; ++c) write_cur[c] = loc.dirty_coset_off[c];
        for (uint32_t s = 0u; s < N; ++s) {
            if (erased_mask[s] == 0u) continue;
            uint32_t c = 0u, pos = 0u;
            if (!shard_to_loc(s, c, pos)) continue;
            const bool req_out = (mode == DecodeMode::RecoverAllErased) || (s < K);
            const bool need_der = use_hasse ? req_out
                : (profile == Regime2ARateProfile::MidRateFull ? req_out : (s < K));
            if (need_der) {
                const uint32_t wi = write_cur[c]++;
                sc.dirty_orb_pos[wi] = static_cast<uint16_t>(pos);
                sc.dirty_orb_shard[wi] = s;
            }
        }
        // Guarantee strictly ascending pos order per coset for O(log E_c) lookup during reveal!
        for (uint32_t c = 0u; c < 256u; ++c) {
            const uint32_t d_beg = loc.dirty_coset_off[c];
            const uint32_t d_end = loc.dirty_coset_off[c + 1u];
            const uint32_t len = d_end - d_beg;
            if (len <= 1u) continue;
            bool sorted = true;
            for (uint32_t i = d_beg + 1u; i < d_end; ++i) {
                if (sc.dirty_orb_pos[i] < sc.dirty_orb_pos[i - 1u]) { sorted = false; break; }
            }
            if (!sorted) {
                // Zero-allocation in-place heapsort over parallel arrays (pos, shard)
                auto sift_down = [&](uint32_t root, uint32_t end_rel) noexcept {
                    while (2u * root + 1u < end_rel) {
                        uint32_t child = 2u * root + 1u;
                        if (child + 1u < end_rel &&
                            sc.dirty_orb_pos[d_beg + child] < sc.dirty_orb_pos[d_beg + child + 1u]) {
                            ++child;
                        }
                        if (sc.dirty_orb_pos[d_beg + root] < sc.dirty_orb_pos[d_beg + child]) {
                            std::swap(sc.dirty_orb_pos[d_beg + root], sc.dirty_orb_pos[d_beg + child]);
                            std::swap(sc.dirty_orb_shard[d_beg + root], sc.dirty_orb_shard[d_beg + child]);
                            root = child;
                        } else {
                            break;
                        }
                    }
                };
                for (uint32_t st = len / 2u; st > 0u; --st) sift_down(st - 1u, len);
                for (uint32_t end_rel = len; end_rel > 1u; --end_rel) {
                    std::swap(sc.dirty_orb_pos[d_beg], sc.dirty_orb_pos[d_beg + end_rel - 1u]);
                    std::swap(sc.dirty_orb_shard[d_beg], sc.dirty_orb_shard[d_beg + end_rel - 1u]);
                    sift_down(0u, end_rel - 1u);
                }
            }
        }

        // 2. Mark punctured slots as erased (Zero-Hasse ONLY; in use_hasse ALL unused slots are shortened!)
        if (!use_hasse) {
            if (profile == Regime2ARateProfile::HighRate) {
                // Punctured parity slots sit in [par_start_c .. blk_M2 - 1] with lin >= M
                for (uint32_t c = par_start_c; c < blk_M2; ++c) {
                    const uint32_t base_lin = (c - par_start_c) << 14;
                    if (base_lin >= M) {
                        std::memset(sc.erased_orb_bits + static_cast<size_t>(c) * (kCosetOrbits / 8u),
                                    0xFF, kCosetOrbits / 8u);
                        coset_e_cnt[c] = kCosetOrbits;
                    } else if (base_lin + kCosetOrbits > M) {
                        const uint32_t p_start = M - base_lin;
                        for (uint32_t p = p_start; p < kCosetOrbits; ++p) {
                            bitset_set(sc.erased_orb_bits, (c << 14) | p);
                        }
                        coset_e_cnt[c] += (kCosetOrbits - p_start);
                    }
                }
                // Pad to EXACTLY blk_M2 * 16384 virtual erasures (counting a2==0 as 16384!)
                uint32_t e_tot = include_s16_puncture ? kCosetOrbits : 0u;
                for (uint32_t c = 0u; c < M_par; ++c) {
                    if (a2_vals[c] != 0u) e_tot += coset_e_cnt[c];
                }
                const uint32_t target_e = blk_M2 * kCosetOrbits;
                assert(e_tot <= target_e);
                // Prefer parity slots first, then reversed data slots (exact match with Python!)
                for (uint32_t j = 0u; j < M && e_tot < target_e; ++j) {
                    uint32_t c = 0u, pos = 0u;
                    shard_to_loc(K + j, c, pos);
                    if (!bitset_get(sc.erased_orb_bits, (c << 14) | pos)) {
                        bitset_set(sc.erased_orb_bits, (c << 14) | pos);
                        ++coset_e_cnt[c];
                        ++e_tot;
                    }
                }
                for (uint32_t i = K; i > 0u && e_tot < target_e; --i) {
                    uint32_t c = 0u, pos = 0u;
                    shard_to_loc(i - 1u, c, pos);
                    if (!bitset_get(sc.erased_orb_bits, (c << 14) | pos)) {
                        bitset_set(sc.erased_orb_bits, (c << 14) | pos);
                        ++coset_e_cnt[c];
                        ++e_tot;
                    }
                }
                assert(e_tot == target_e);
            } else if (profile == Regime2ARateProfile::LowRate) {
                for (uint32_t c = blk_M2; c < M_par; ++c) {
                    if (a2_vals[c] == 0u) continue;
                    const uint32_t base_lin = static_cast<uint32_t>(par_nz_rank[c]) << 14;
                    if (base_lin >= M) {
                        std::memset(sc.erased_orb_bits + static_cast<size_t>(c) * (kCosetOrbits / 8u),
                                    0xFF, kCosetOrbits / 8u);
                        coset_e_cnt[c] = kCosetOrbits;
                    } else if (base_lin + kCosetOrbits > M) {
                        const uint32_t p_start = M - base_lin;
                        for (uint32_t p = p_start; p < kCosetOrbits; ++p) {
                            bitset_set(sc.erased_orb_bits, (c << 14) | p);
                        }
                        coset_e_cnt[c] += (kCosetOrbits - p_start);
                    }
                }
            } else {
                // MidRateFull
                for (uint32_t c = par_start_c; c < M_par; ++c) {
                    const uint32_t base_lin = (c - par_start_c) << 14;
                    if (base_lin >= N) {
                        std::memset(sc.erased_orb_bits + static_cast<size_t>(c) * (kCosetOrbits / 8u),
                                    0xFF, kCosetOrbits / 8u);
                        coset_e_cnt[c] = kCosetOrbits;
                    } else if (base_lin + kCosetOrbits > N) {
                        const uint32_t p_start = N - base_lin;
                        for (uint32_t p = p_start; p < kCosetOrbits; ++p) {
                            bitset_set(sc.erased_orb_bits, (c << 14) | p);
                        }
                        coset_e_cnt[c] += (kCosetOrbits - p_start);
                    }
                }
            }
        }

        // Determine runtime B_hasse for use_hasse (total_e == active E <= M!)
        loc.B_hasse = 1u;
        loc.run_full_parent_hasse = false;
        if (use_hasse) {
            uint32_t total_e = total_erased_hasse;
            for (uint32_t c = 1u; c < 256u; ++c) total_e += coset_e_cnt[c];
            const uint32_t min_b = (4u * total_e + 32768u + 65535u) / 65536u;
            const uint32_t B_dyn = next_pow2_u32(std::max<uint32_t>(1u, min_b));
            if (B_dyn >= 128u) {
                loc.run_full_parent_hasse = true;
                loc.B_hasse = 256u;
            } else {
                loc.run_full_parent_hasse = false;
                loc.B_hasse = B_dyn;
            }
        }

        // 3. Determine exact pruned need_surv_cosets & need_deriv_cosets!
        std::array<uint8_t, 256> need_surv{};
        std::array<uint8_t, 256> need_der{};
        loc.surv_coset_slot.fill(-1);
        int16_t next_surv_slot = 0;

        for (uint32_t c = 0u; c < M_par; ++c) {
            if (a2_vals[c] == 0u) continue;
            bool want_surv = false;
            if (use_hasse) {
                if (loc.run_full_parent_hasse) {
                    want_surv = (coset_e_cnt[c] < kCosetOrbits);
                } else {
                    want_surv = (c >= 1u && c < loc.B_hasse && coset_e_cnt[c] < kCosetOrbits);
                }
            } else if (profile == Regime2ARateProfile::HighRate) {
                want_surv = (c < blk_M2 && coset_e_cnt[c] < kCosetOrbits);
            } else {
                want_surv = (coset_e_cnt[c] < kCosetOrbits);
            }
            if (want_surv) {
                need_surv[c] = 1u;
                loc.surv_coset_slot[c] = next_surv_slot++;
            }
            if (coset_dirty_cnt[c] > 0u) {
                need_der[c] = 1u;
            }
        }
        assert(static_cast<uint32_t>(next_surv_slot) <= max_surv_cosets_stored);

        // 4. Partition nonzero cosets into empty / full / partial & build leaf polynomials
        const FwhtGF16Table& tab = *fwht_tab;
        std::array<uint8_t, 256> full_a2s{};
        std::array<uint8_t, 256> is_full_a2{};
        uint32_t n_full = 0u;
        uint32_t n_leaves = 0u;
        std::array<uint32_t, 256> node_off_a{};
        std::array<uint32_t, 256> node_len_a{};

        for (uint32_t c = 0u; c < M_par; ++c) {
            const uint8_t a2 = a2_vals[c];
            if (a2 == 0u || coset_e_cnt[c] == 0u) continue;
            if (coset_e_cnt[c] == kCosetOrbits) {
                full_a2s[n_full++] = a2;
                is_full_a2[a2] = 1u;
            } else {
                const uint32_t n_e = coset_e_cnt[c];
                size_t r_cnt = 0u;
                for (uint32_t p = 0u; p < kCosetOrbits; ++p) {
                    if (bitset_get(sc.erased_orb_bits, (c << 14) | p)) {
                        const uint16_t ys = y_star_16[p];
                        sc.fwht_roots[r_cnt++] = ys;
                        sc.fwht_roots[r_cnt++] = tower_frobenius(ys);
                    }
                }
                fwht_locator_all_values_gf16(tab, sc.fwht_roots, r_cnt, sc.fwht_sc, sc.fwht_out);
                const uint8_t sc_val = pow_tab[a2][(4u * n_e) % 255u];
                for (uint32_t p = 0u; p < kCosetOrbits; ++p) {
                    if (bitset_get(sc.erased_orb_bits, (c << 14) | p)) {
                        sc.vals16_tmp[p] = 0u;
                    } else {
                        sc.vals16_tmp[p] = tower_mul(sc.fwht_out[y_star_16[p]], sc_val, alpha);
                    }
                }
                assert(n_leaves < tree_cap);
                node_off_a[n_leaves] = n_leaves;
                node_len_a[n_leaves] = 1u;
                scalar_a2_inverse_from_gf16(sc.vals16_tmp, a2,
                                            sc.tree_a + static_cast<size_t>(n_leaves) * kCosetPts,
                                            sc.scalar_sc);
                ++n_leaves;
            }
        }

        // 5. Binary Subproduct Tree over partial leaves -> final lam_part in cur_buf[0..part_len-1]
        uint8_t* cur_buf = sc.tree_a;
        uint8_t* nxt_buf = sc.tree_b;
        uint32_t part_len = 1u;
        if (n_leaves == 0u) {
            std::memset(cur_buf, 0, kCosetPts);
            cur_buf[0] = 1u;
            part_len = 1u;
        } else {
            uint32_t cur_nodes = n_leaves;
            std::array<uint32_t, 256> node_off_b{};
            std::array<uint32_t, 256> node_len_b{};
            while (cur_nodes > 1u) {
                uint32_t nxt_nodes = 0u;
                uint32_t nxt_cursor = 0u;
                for (uint32_t i = 0u; i < cur_nodes; i += 2u) {
                    if (i + 1u == cur_nodes) {
                        const uint32_t la = node_len_a[i];
                        std::memcpy(nxt_buf + static_cast<size_t>(nxt_cursor) * kCosetPts,
                                    cur_buf + static_cast<size_t>(node_off_a[i]) * kCosetPts,
                                    static_cast<size_t>(la) * kCosetPts);
                        node_off_b[nxt_nodes] = nxt_cursor;
                        node_len_b[nxt_nodes] = la;
                        nxt_cursor += la;
                        ++nxt_nodes;
                    } else {
                        const uint32_t la = node_len_a[i];
                        const uint32_t lb = node_len_a[i + 1u];
                        const uint32_t need = next_pow2_u32(la + lb);
                        const uint32_t actual_len = std::min(need, la + lb);
                        assert(need <= tree_cap && nxt_cursor + actual_len <= tree_cap);
                        w24_mul_polys_scalar(cur_buf + static_cast<size_t>(node_off_a[i]) * kCosetPts, la,
                                             cur_buf + static_cast<size_t>(node_off_a[i + 1u]) * kCosetPts, lb,
                                             nxt_buf + static_cast<size_t>(nxt_cursor) * kCosetPts,
                                             actual_len, need, sc);
                        node_off_b[nxt_nodes] = nxt_cursor;
                        node_len_b[nxt_nodes] = actual_len;
                        nxt_cursor += actual_len;
                        ++nxt_nodes;
                    }
                }
                std::swap(cur_buf, nxt_buf);
                node_off_a = node_off_b;
                node_len_a = node_len_b;
                cur_nodes = nxt_nodes;
            }
            part_len = node_len_a[0];
        }
        // lam_part now lives in cur_buf[0 .. part_len - 1]; nxt_buf is free for dlam_part!

        auto eval_ffull_and_deriv = [&](uint8_t y2, uint8_t& val_out, uint8_t& der_out) noexcept {
            uint8_t v = 1u;
            for (uint32_t i = 0u; i < n_full; ++i) {
                v = gf256_mul(v, static_cast<uint8_t>(y2 ^ full_a2s[i]));
            }
            uint8_t d = 0u;
            for (uint32_t i = 0u; i < n_full; ++i) {
                uint8_t p = 1u;
                for (uint32_t j = 0u; j < n_full; ++j) {
                    if (j != i) p = gf256_mul(p, static_cast<uint8_t>(y2 ^ full_a2s[j]));
                }
                d = static_cast<uint8_t>(d ^ p);
            }
            val_out = v;
            der_out = d;
        };

        // 6. Compute Hasse factor Lambda_H(x) ONLY if use_hasse AND active Hasse shards erased!
        bool has_lh = false;
        bool has_lh_mon = false;
        uint32_t active_nz_coset_cnt = 0u;
        for (uint32_t c = 0u; c < M_par; ++c) {
            if (need_surv[c] || need_der[c]) ++active_nz_coset_cnt;
        }
        if (use_hasse && total_erased_hasse > 0u) {
            has_lh = true;
            size_t r_cnt = 0u;
            for (uint32_t p = 0u; p < kCosetOrbits; ++p) {
                if (sc.erased_hasse_flag[p]) {
                    const uint16_t zh = z_hasse_pt[p];
                    sc.fwht_roots[r_cnt++] = zh;
                    sc.fwht_roots[r_cnt++] = tower_frobenius(zh);
                }
            }
            fwht_locator_all_values_gf16(tab, sc.fwht_roots, r_cnt, sc.fwht_sc, sc.lh_on_fq2);
            if (active_nz_coset_cnt > 0u) {
                has_lh_mon = true;
                std::memcpy(sc.vals16_tmp, sc.lh_on_fq2, static_cast<size_t>(kCosetPts) * sizeof(uint16_t));
                for (uint32_t p = 0u; p < kCosetOrbits; ++p) {
                    if (sc.erased_hasse_flag[p]) {
                        const uint16_t zh = z_hasse_pt[p];
                        sc.vals16_tmp[zh] = 0u;
                        sc.vals16_tmp[tower_frobenius(zh)] = 0u;
                    }
                }
                scalar_full_fq2_inverse_all(sc.vals16_tmp, sc.lh_mon, sc.scalar_sc);
            }
        }

        // 7. Compute dlam_part in nxt_buf ONLY if any partial-erased coset needs Lambda'!
        uint32_t active_cosets[256];
        uint32_t n_dlp = 0u, n_act = 0u;
        for (uint32_t c = 0u; c < M_par; ++c) {
            if (!need_surv[c] && !need_der[c]) continue;
            active_cosets[n_act++] = c;
            const bool is_full = (is_full_a2[a2_vals[c]] != 0u);
            if (need_der[c] && !is_full) ++n_dlp;
        }

        if (n_dlp > 0u) {
            uint8_t row_in[256], row_d[256];
            for (uint32_t k = 0u; k < kCosetPts; ++k) {
                for (uint32_t m = 0u; m < part_len; ++m) {
                    row_in[m] = cur_buf[static_cast<size_t>(m) * kCosetPts + k];
                }
                cantor_formal_deriv_scalar(row_in, row_d, part_len);
                if ((k & 1u) == 0u) {
                    for (uint32_t m = 0u; m < part_len; ++m) {
                        row_d[m] = static_cast<uint8_t>(
                            row_d[m] ^ cur_buf[static_cast<size_t>(m) * kCosetPts + (k + 1u)]);
                    }
                }
                for (uint32_t m = 0u; m < part_len; ++m) {
                    nxt_buf[static_cast<size_t>(m) * kCosetPts + k] = row_d[m];
                }
            }
        }

        // Evaluate pruned active cosets in compact batches of <= min(kEvalBatchCosets, tree_cap)!
        const uint32_t batch_lim = std::min(kEvalBatchCosets, tree_cap);
        for (uint32_t b_start = 0u; b_start < n_act; b_start += batch_lim) {
            const uint32_t b_end = std::min(n_act, b_start + batch_lim);
            const uint32_t b_cnt = b_end - b_start;
            bool batch_needs_lp = false;
            bool batch_needs_dlp = false;
            for (uint32_t bi = 0u; bi < b_cnt; ++bi) {
                const uint32_t c = active_cosets[b_start + bi];
                const bool is_full = (is_full_a2[a2_vals[c]] != 0u);
                if (need_surv[c] || (need_der[c] && is_full)) batch_needs_lp = true;
                if (need_der[c] && !is_full) batch_needs_dlp = true;
            }
            uint8_t row[256];
            if (batch_needs_lp) {
                for (uint32_t k = 0u; k < kCosetPts; ++k) {
                    for (uint32_t m = 0u; m < part_len; ++m) row[m] = cur_buf[static_cast<size_t>(m) * kCosetPts + k];
                    std::memset(row + part_len, 0, M_par - part_len);
                    lch_fft_scalar(ctx_a2, row, 0u, M_par);
                    for (uint32_t bi = 0u; bi < b_cnt; ++bi) {
                        sc.mul_a[static_cast<size_t>(bi) * kCosetPts + k] = row[active_cosets[b_start + bi]];
                    }
                }
            }
            if (batch_needs_dlp) {
                for (uint32_t k = 0u; k < kCosetPts; ++k) {
                    for (uint32_t m = 0u; m < part_len; ++m) row[m] = nxt_buf[static_cast<size_t>(m) * kCosetPts + k];
                    std::memset(row + part_len, 0, M_par - part_len);
                    lch_fft_scalar(ctx_a2, row, 0u, M_par);
                    for (uint32_t bi = 0u; bi < b_cnt; ++bi) {
                        sc.mul_b[static_cast<size_t>(bi) * kCosetPts + k] = row[active_cosets[b_start + bi]];
                    }
                }
            }

            for (uint32_t bi = 0u; bi < b_cnt; ++bi) {
                const uint32_t c = active_cosets[b_start + bi];
                const uint8_t a2 = a2_vals[c];
                const bool want_surv = (need_surv[c] != 0u);
                const bool want_der = (need_der[c] != 0u);
                const bool is_full = (is_full_a2[a2] != 0u);

                if (want_surv || (want_der && is_full)) {
                    scalar_a2_forward_to_gf32(sc.mul_a + static_cast<size_t>(bi) * kCosetPts,
                                              a2, sc.eval32_a, sc.scalar_sc);
                }
                if (want_der && !is_full) {
                    scalar_a2_forward_to_gf32(sc.mul_b + static_cast<size_t>(bi) * kCosetPts,
                                              a2, sc.eval32_b, sc.scalar_sc);
                }
                if (has_lh_mon) {
                    scalar_a2_forward_to_gf32(sc.lh_mon, a2, sc.eval32_c, sc.scalar_sc);
                }

                uint8_t ff_val = 1u, ff_der = 0u;
                eval_ffull_and_deriv(a2, ff_val, ff_der);

                if (want_surv) {
                    uint32_t* dst_surv = sc.lam_surv_blocks
                        + static_cast<size_t>(loc.surv_coset_slot[c]) * kCosetOrbits;
                    for (uint32_t p = 0u; p < kCosetOrbits; ++p) {
                        if (bitset_get(sc.erased_orb_bits, (c << 14) | p)) {
                            dst_surv[p] = 0u;
                        } else {
                            uint32_t val = gf32_mul(sc.eval32_a[p], ff_val, alpha, beta);
                            const uint32_t extra = use_hasse
                                ? static_cast<uint32_t>(eval_s_u_orbit(a2, p))
                                : (include_s16_puncture ? static_cast<uint32_t>(a2) : 1u);
                            if (extra != 1u) val = gf32_mul(val, extra, alpha, beta);
                            if (has_lh_mon) {
                                const uint32_t lh2 = gf32_square(sc.eval32_c[p], alpha, beta);
                                val = gf32_mul(val, lh2, alpha, beta);
                            }
                            dst_surv[p] = val;
                        }
                    }
                }
                if (want_der) {
                    const uint32_t d_beg = loc.dirty_coset_off[c];
                    const uint32_t d_end = loc.dirty_coset_off[c + 1u];
                    for (uint32_t di = d_beg; di < d_end; ++di) {
                        const uint32_t p = sc.dirty_orb_pos[di];
                        uint32_t val = is_full
                            ? gf32_mul(sc.eval32_a[p], ff_der, alpha, beta)
                            : gf32_mul(sc.eval32_b[p], ff_val, alpha, beta);
                        const uint32_t extra = use_hasse
                            ? static_cast<uint32_t>(eval_s_u_orbit(a2, p))
                            : (include_s16_puncture ? static_cast<uint32_t>(a2) : 1u);
                        if (extra != 1u) val = gf32_mul(val, extra, alpha, beta);
                        if (has_lh_mon) {
                            const uint32_t lh2 = gf32_square(sc.eval32_c[p], alpha, beta);
                            val = gf32_mul(val, lh2, alpha, beta);
                        }
                        sc.dirty_orb_inv_der[di] = val;
                    }
                }
            }
        }

        // ONE Montgomery batch inversion over GF(2^32) for ALL dirty orbits!
        batch_inv4_inplace(tab, sc.dirty_orb_inv_der, sc.batch_inv4_prefix,
                           loc.num_dirty_orbs, alpha, beta);

        // 8. Hasse locator on H_pts (a_2 = 0, a_1 in H_1) if use_hasse!
        if (use_hasse) {
            uint8_t* a0_mon = sc.mul_a;
            uint8_t* d1_mon = sc.mul_b;
            uint8_t row_q[256];
            for (uint32_t k = 0u; k < kCosetPts; ++k) {
                for (uint32_t m = 0u; m < part_len; ++m) row_q[m] = cur_buf[static_cast<size_t>(m) * kCosetPts + k];
                uint8_t q0 = 0u, q1 = 0u;
                outer_cantor_hasse01_scalar(row_q, part_len, q0, q1);
                a0_mon[k] = q0;
                d1_mon[k] = q1;
            }
            for (uint32_t k = 1u; k < kCosetPts; k += 2u) {
                d1_mon[k - 1u] = static_cast<uint8_t>(d1_mon[k - 1u] ^ a0_mon[k]);
            }
            scalar_hasse_eval_poly(a0_mon, sc.vals16_tmp, sc.scalar_sc);   // lp_h
            scalar_hasse_eval_poly(d1_mon, sc.vals16_tmp2, sc.scalar_sc);  // dlp_h

            uint8_t ff0 = 1u, ff0_d = 0u;
            eval_ffull_and_deriv(0u, ff0, ff0_d);

            for (uint32_t p = 0u; p < kCosetOrbits; ++p) {
                const uint16_t lo_v = tower_mul(sc.vals16_tmp[p], ff0, alpha);
                const uint16_t lo_d = static_cast<uint16_t>(
                    tower_mul(sc.vals16_tmp2[p], ff0, alpha) ^ tower_mul(sc.vals16_tmp[p], ff0_d, alpha));
                const uint16_t g_v = lo_v;
                const uint16_t g_d = static_cast<uint16_t>(lo_d ^ lo_v);
                uint16_t lh_sq = 1u;
                if (has_lh) {
                    const uint16_t lh_v = sc.lh_on_fq2[z_hasse_pt[p]];
                    lh_sq = tower_square(lh_v, alpha);
                }
                if (sc.erased_hasse_flag[p]) {
                    sc.lam_h0[p] = 0u;
                    sc.lam_h1[p] = 0u;
                    sc.lam_h2[p] = tower_mul(g_v, lh_sq, alpha);
                    sc.lam_h3[p] = tower_mul(g_d, lh_sq, alpha);
                } else {
                    sc.lam_h0[p] = tower_mul(g_v, lh_sq, alpha);
                    sc.lam_h1[p] = tower_mul(g_d, lh_sq, alpha);
                    sc.lam_h2[p] = 0u;
                    sc.lam_h3[p] = 0u;
                }
            }
            for (uint32_t di = 0u; di < num_dirty_hasse; ++di) {
                sc.dirty_hasse_inv_l2[di] = sc.lam_h2[sc.dirty_hasse_pos[di]];
            }
            batch_inv2_inplace(tab, sc.dirty_hasse_inv_l2, sc.batch_inv2_prefix,
                               num_dirty_hasse, alpha);
        }

        loc.erased_orb_bits = sc.erased_orb_bits;
        loc.erased_hasse_flag = sc.erased_hasse_flag;
        loc.lam_surv_blocks = sc.lam_surv_blocks;
        loc.dirty_orb_pos = sc.dirty_orb_pos;
        loc.dirty_orb_shard = sc.dirty_orb_shard;
        loc.dirty_orb_inv_der = sc.dirty_orb_inv_der;
        loc.lam_h0 = sc.lam_h0;
        loc.lam_h1 = sc.lam_h1;
        loc.lam_h2 = sc.lam_h2;
        loc.lam_h3 = sc.lam_h3;
        loc.dirty_hasse_pos = sc.dirty_hasse_pos;
        loc.dirty_hasse_shard = sc.dirty_hasse_shard;
        loc.dirty_hasse_inv_l2 = sc.dirty_hasse_inv_l2;
        loc.num_dirty_hasse = num_dirty_hasse;
    }

    // ------------------------------------------------------------------------
    // Vector Data-Plane Cooperative Building Blocks (100% R2ADispatch!)
    // ------------------------------------------------------------------------
    template <typename NeedCosetFn, typename EmitFn>
    void inner_v3b_forward_coop(uint8_t* coeffs_slab,
                                size_t plane_bytes,
                                bool out_pt16,
                                const uint8_t* y0_tab,
                                uint8_t* team_scratch,
                                uint32_t tid,
                                uint32_t team_size,
                                SpinBarrier* bar,
                                NeedCosetFn&& need_coset,
                                EmitFn&& emit_fn) const noexcept {
        uint32_t last_needed_m = 0u;
        for (uint32_t m = 0u; m < 128u; ++m) {
            if (need_coset(m)) last_needed_m = m + 1u;
        }
        if (last_needed_m == 0u) return;

        const size_t row_stride = v4c_row_stride(128u, plane_bytes);
        const uint32_t up_out_lim = (last_needed_m <= 64u) ? next_pow2_u32(last_needed_m) : 0u;

        for (uint32_t k = tid; k < 256u; k += team_size) {
            gf8_lch_fft_slab(ctx_t1, coeffs_slab + static_cast<size_t>(k) * row_stride,
                             plane_bytes, plane_bytes, 0u, 128u, kopts, 0u, up_out_lim);
        }
        team_sync(bar);

        uint8_t* c_buf = team_scratch + static_cast<size_t>(tid) * kV4CThreadScratchRows * plane_bytes;
        for (uint32_t m = tid; m < last_needed_m; m += team_size) {
            if (!need_coset(m)) continue;
            const uint8_t t1 = ctx_t1.points[m];
            v3b_gather_scale_256_avx2(c_buf, coeffs_slab + static_cast<size_t>(m) * plane_bytes,
                                      row_stride, plane_bytes, pow_tab[t1].data());
            monomial_to_cantor_gf256_avx2(c_buf, plane_bytes, plane_bytes, 256u);
            gf8_lch_fft_slab(ctx_low128, c_buf, 2u * plane_bytes, plane_bytes, 0u, 128u, kopts);
            gf8_lch_fft_slab(ctx_low128, c_buf + plane_bytes, 2u * plane_bytes, plane_bytes, 0u, 128u, kopts);

            const uint32_t base = 128u * m;
            for (uint32_t j = 0u; j < 128u; ++j) {
                uint8_t* aj = c_buf + static_cast<size_t>(2u * j) * plane_bytes;
                const uint8_t* bj = aj + plane_bytes;
                if (out_pt16) {
                    v3b_rem_point_toggle_avx2(aj, bj, plane_bytes, y0_tab[base + j]);
                }
                emit_fn(base + j, aj, bj);
            }
        }
        team_sync(bar);
    }

    template <typename LoadFn>
    void inner_v3b_inverse_coop(uint8_t* coeffs_slab,
                                size_t plane_bytes,
                                bool in_pt16,
                                const uint8_t* y0_tab,
                                uint8_t* team_scratch,
                                uint32_t tid,
                                uint32_t team_size,
                                SpinBarrier* bar,
                                LoadFn&& load_fn) const noexcept {
        const size_t row_stride = v4c_row_stride(128u, plane_bytes);
        uint8_t* c_buf = team_scratch + static_cast<size_t>(tid) * kV4CThreadScratchRows * plane_bytes;

        for (uint32_t m = tid; m < 128u; m += team_size) {
            const uint8_t t1 = ctx_t1.points[m];
            const uint32_t base = 128u * m;
            uint32_t last_nz_j = 0u;
            for (uint32_t j = 0u; j < 128u; ++j) {
                uint8_t* aj = c_buf + static_cast<size_t>(2u * j) * plane_bytes;
                uint8_t* bj = aj + plane_bytes;
                if (load_fn(base + j, aj, bj)) {
                    last_nz_j = j + 1u;
                    if (in_pt16) {
                        v3b_rem_point_toggle_avx2(aj, bj, plane_bytes, y0_tab[base + j]);
                    }
                } else {
                    std::memset(aj, 0, 2u * plane_bytes);
                }
            }
            uint8_t* col_base = coeffs_slab + static_cast<size_t>(m) * plane_bytes;
            if (last_nz_j == 0u) {
                for (uint32_t k = 0u; k < 256u; ++k) {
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

        for (uint32_t k = tid; k < 256u; k += team_size) {
            gf8_lch_ifft_slab(ctx_t1, coeffs_slab + static_cast<size_t>(k) * row_stride,
                              plane_bytes, plane_bytes, 0u, 128u, kopts);
        }
        team_sync(bar);
    }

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
            for (size_t b = 0u; b < num_blks; ++b) {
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
            for (size_t b = 0u; b < num_blks; ++b) {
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

    // Single-a_2 Forward (clobbers q_mon; emits Remainder (p0,p1,p2,p3), caller toggles lazily!)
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

        par_taylor_expand_coop(q_mon, 65536u, 2u, plane_bytes, tid, team_size, bar);

        uint8_t* A_buf = ab_slab;
        uint8_t* B_buf = ab_slab + static_cast<size_t>(32768u) * plane_bytes;
        for (uint32_t m = tid; m < 32768u; m += team_size) {
            std::memcpy(A_buf + static_cast<size_t>(m) * plane_bytes,
                        q_mon + static_cast<size_t>(2u * m) * plane_bytes, plane_bytes);
            std::memcpy(B_buf + static_cast<size_t>(m) * plane_bytes,
                        q_mon + static_cast<size_t>(2u * m + 1u) * plane_bytes, plane_bytes);
        }
        team_sync(bar);

        par_taylor_expand_coop(A_buf, 32768u, 256u, plane_bytes, tid, team_size, bar);
        par_taylor_expand_coop(B_buf, 32768u, 256u, plane_bytes, tid, team_size, bar);

        const size_t row_stride = v4c_row_stride(128u, plane_bytes);
        const size_t slab128_sz = v4c_slab_bytes(128u, plane_bytes);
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

        uint8_t* out_a0 = A_buf;
        uint8_t* out_a1 = A_buf + static_cast<size_t>(16384u) * plane_bytes;
        inner_v3b_forward_coop(
            A_v3b, plane_bytes, false, y0_star.data(), team_scratch, tid, team_size, bar,
            need_inner_coset,
            [&](uint32_t pos, const uint8_t* lo, const uint8_t* hi) {
                std::memcpy(out_a0 + static_cast<size_t>(pos) * plane_bytes, lo, plane_bytes);
                std::memcpy(out_a1 + static_cast<size_t>(pos) * plane_bytes, hi, plane_bytes);
            });
        inner_v3b_forward_coop(
            B_v3b, plane_bytes, false, y0_star.data(), team_scratch, tid, team_size, bar,
            need_inner_coset,
            [&](uint32_t pos, const uint8_t* b0, const uint8_t* b1) {
                uint8_t* p0 = out_a0 + static_cast<size_t>(pos) * plane_bytes;
                uint8_t* p1 = out_a1 + static_cast<size_t>(pos) * plane_bytes;
                uint8_t* p2 = const_cast<uint8_t*>(b0);
                uint8_t* p3 = const_cast<uint8_t*>(b1);
                emit4(pos, p0, p1, p2, p3);
            });
    }

    // Single-a_2 Inverse (in_point_gf32=false for zero-leaf-mul Remainder ingest!)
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

        const size_t row_stride = v4c_row_stride(128u, plane_bytes);
        const size_t slab128_sz = v4c_slab_bytes(128u, plane_bytes);
        uint8_t* A_v3b = q_mon_out;
        uint8_t* B_v3b = q_mon_out + slab128_sz;
        inner_v3b_inverse_coop(
            A_v3b, plane_bytes, false, y0_star.data(), team_scratch, tid, team_size, bar,
            [&](uint32_t pos, uint8_t* lo, uint8_t* hi) -> bool {
                const size_t po = static_cast<size_t>(pos) * plane_bytes;
                std::memcpy(lo, in_a0 + po, plane_bytes);
                std::memcpy(hi, in_a1 + po, plane_bytes);
                return true;
            });
        inner_v3b_inverse_coop(
            B_v3b, plane_bytes, false, y0_star.data(), team_scratch, tid, team_size, bar,
            [&](uint32_t pos, uint8_t* lo, uint8_t* hi) -> bool {
                const size_t po = static_cast<size_t>(pos) * plane_bytes;
                std::memcpy(lo, in_b0 + po, plane_bytes);
                std::memcpy(hi, in_b1 + po, plane_bytes);
                return true;
            });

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

        par_taylor_unexpand_coop(A_buf, 32768u, 256u, plane_bytes, tid, team_size, bar);
        par_taylor_unexpand_coop(B_buf, 32768u, 256u, plane_bytes, tid, team_size, bar);

        for (uint32_t m = tid; m < 32768u; m += team_size) {
            std::memcpy(q_mon_out + static_cast<size_t>(2u * m) * plane_bytes,
                        A_buf + static_cast<size_t>(m) * plane_bytes, plane_bytes);
            std::memcpy(q_mon_out + static_cast<size_t>(2u * m + 1u) * plane_bytes,
                        B_buf + static_cast<size_t>(m) * plane_bytes, plane_bytes);
        }
        team_sync(bar);

        par_taylor_unexpand_coop(q_mon_out, 65536u, 2u, plane_bytes, tid, team_size, bar);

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

    // Vector Hasse Eval on H_pts: evaluates poly_in_65536 -> (out_lo, out_hi) [16384 * plane_bytes each]
    // Uses ab_slab (size >= v4c_coset_bytes) as temp without clobbering poly_in_65536!
    void hasse_eval_poly_coop(const uint8_t* poly_in_65536,
                              uint8_t* out_lo_16384,
                              uint8_t* out_hi_16384,
                              uint8_t* ab_slab,
                              uint8_t* v3b_tmp,
                              size_t plane_bytes,
                              uint8_t* team_scratch,
                              uint32_t tid,
                              uint32_t team_size,
                              SpinBarrier* bar) const noexcept {
        for (uint32_t k = tid; k < 65536u; k += team_size) {
            std::memcpy(ab_slab + static_cast<size_t>(k) * plane_bytes,
                        poly_in_65536 + static_cast<size_t>(k) * plane_bytes, plane_bytes);
        }
        team_sync(bar);
        par_taylor_expand_coop(ab_slab, 65536u, 256u, plane_bytes, tid, team_size, bar);

        const size_t row_stride = v4c_row_stride(128u, plane_bytes);
        uint8_t* c_buf = team_scratch + static_cast<size_t>(tid) * kV4CThreadScratchRows * plane_bytes;
        for (uint32_t k = tid; k < 256u; k += team_size) {
            for (uint32_t m = 0u; m < 256u; ++m) {
                std::memcpy(c_buf + static_cast<size_t>(m) * plane_bytes,
                            ab_slab + static_cast<size_t>(256u * m + k) * plane_bytes, plane_bytes);
            }
            monomial_to_cantor_gf256_avx2(c_buf, plane_bytes, plane_bytes, 256u);
            uint8_t* dst_row = v3b_tmp + static_cast<size_t>(k) * row_stride;
            for (uint32_t m = 0u; m < 128u; ++m) {
                uint8_t* d = dst_row + static_cast<size_t>(m) * plane_bytes;
                std::memcpy(d, c_buf + static_cast<size_t>(m) * plane_bytes, plane_bytes);
                gf8_xor_avx2(d, c_buf + static_cast<size_t>(m + 128u) * plane_bytes, plane_bytes);
            }
        }
        team_sync(bar);

        inner_v3b_forward_coop(
            v3b_tmp, plane_bytes, true, y0_hasse_tab.data(), team_scratch, tid, team_size, bar,
            [](uint32_t) noexcept { return true; },
            [&](uint32_t pos, const uint8_t* lo, const uint8_t* hi) {
                std::memcpy(out_lo_16384 + static_cast<size_t>(pos) * plane_bytes, lo, plane_bytes);
                std::memcpy(out_hi_16384 + static_cast<size_t>(pos) * plane_bytes, hi, plane_bytes);
            });
    }

    // Zero-Op s_15(x) Multiplication Hasse Inverse: (in_lo, in_hi) on H_pts -> poly_out_65536 (0 on V_15!)
    void hasse_zero_padded_inverse_coop(const uint8_t* in_lo_16384,
                                        const uint8_t* in_hi_16384,
                                        uint8_t* poly_out_65536,
                                        uint8_t* v3b_tmp,
                                        size_t plane_bytes,
                                        uint8_t* team_scratch,
                                        uint32_t tid,
                                        uint32_t team_size,
                                        SpinBarrier* bar) const noexcept {
        inner_v3b_inverse_coop(
            v3b_tmp, plane_bytes, true, y0_hasse_tab.data(), team_scratch, tid, team_size, bar,
            [&](uint32_t pos, uint8_t* lo, uint8_t* hi) -> bool {
                std::memcpy(lo, in_lo_16384 + static_cast<size_t>(pos) * plane_bytes, plane_bytes);
                std::memcpy(hi, in_hi_16384 + static_cast<size_t>(pos) * plane_bytes, plane_bytes);
                return true;
            });

        const size_t row_stride = v4c_row_stride(128u, plane_bytes);
        uint8_t* c_buf = team_scratch + static_cast<size_t>(tid) * kV4CThreadScratchRows * plane_bytes;
        for (uint32_t k = tid; k < 256u; k += team_size) {
            std::memset(c_buf, 0, static_cast<size_t>(128u) * plane_bytes);
            const uint8_t* src_row = v3b_tmp + static_cast<size_t>(k) * row_stride;
            std::memcpy(c_buf + static_cast<size_t>(128u) * plane_bytes,
                        src_row, static_cast<size_t>(128u) * plane_bytes);
            cantor_to_monomial_gf256_avx2(c_buf, plane_bytes, plane_bytes, 256u);
            for (uint32_t m = 0u; m < 256u; ++m) {
                std::memcpy(poly_out_65536 + static_cast<size_t>(256u * m + k) * plane_bytes,
                            c_buf + static_cast<size_t>(m) * plane_bytes, plane_bytes);
            }
        }
        team_sync(bar);
        par_taylor_unexpand_coop(poly_out_65536, 65536u, 256u, plane_bytes, tid, team_size, bar);
    }

    // Deg < 32768 Hasse Top Inverse: (in_lo, in_hi) on H_pts -> poly_out_32768
    void hasse_top_inverse_coop(const uint8_t* in_lo_16384,
                                const uint8_t* in_hi_16384,
                                uint8_t* poly_out_32768,
                                uint8_t* v3b_tmp,
                                size_t plane_bytes,
                                uint8_t* team_scratch,
                                uint32_t tid,
                                uint32_t team_size,
                                SpinBarrier* bar) const noexcept {
        inner_v3b_inverse_coop(
            v3b_tmp, plane_bytes, true, y0_hasse_tab.data(), team_scratch, tid, team_size, bar,
            [&](uint32_t pos, uint8_t* lo, uint8_t* hi) -> bool {
                std::memcpy(lo, in_lo_16384 + static_cast<size_t>(pos) * plane_bytes, plane_bytes);
                std::memcpy(hi, in_hi_16384 + static_cast<size_t>(pos) * plane_bytes, plane_bytes);
                return true;
            });

        const size_t row_stride = v4c_row_stride(128u, plane_bytes);
        for (uint32_t k = tid; k < 256u; k += team_size) {
            uint8_t* row = v3b_tmp + static_cast<size_t>(k) * row_stride;
            cantor_to_monomial_gf256_avx2(row, plane_bytes, plane_bytes, 128u);
            for (uint32_t m = 0u; m < 128u; ++m) {
                std::memcpy(poly_out_32768 + static_cast<size_t>(256u * m + k) * plane_bytes,
                            row + static_cast<size_t>(m) * plane_bytes, plane_bytes);
            }
        }
        team_sync(bar);
        par_taylor_unexpand_coop(poly_out_32768, 32768u, 256u, plane_bytes, tid, team_size, bar);
    }

    // Outer a_2 LCH FFT / IFFT across B coset slabs (each spaced by coset_stride bytes)
    // Uses L1d-resident per-thread outer_buf[B * plane_bytes] inside team_scratch!
    void outer_a2_fft_coop(uint8_t* coset_base, size_t coset_stride,
                           uint32_t shift, uint32_t B, size_t plane_bytes,
                           uint8_t* team_scratch, uint32_t tid,
                           uint32_t team_size, SpinBarrier* bar) const noexcept {
        if (B <= 1u) return;
        uint8_t* outer_buf = team_scratch
            + (static_cast<size_t>(tid) * kV4CThreadScratchRows + 256u) * plane_bytes;
        for (uint32_t k = tid; k < 65536u; k += team_size) {
            const size_t ko = static_cast<size_t>(k) * plane_bytes;
            for (uint32_t c = 0u; c < B; ++c) {
                std::memcpy(outer_buf + static_cast<size_t>(c) * plane_bytes,
                            coset_base + static_cast<size_t>(c) * coset_stride + ko, plane_bytes);
            }
            gf8_lch_fft_slab(ctx_a2, outer_buf, plane_bytes, plane_bytes, shift, B, kopts);
            for (uint32_t c = 0u; c < B; ++c) {
                std::memcpy(coset_base + static_cast<size_t>(c) * coset_stride + ko,
                            outer_buf + static_cast<size_t>(c) * plane_bytes, plane_bytes);
            }
        }
        team_sync(bar);
    }

    void outer_a2_ifft_coop(uint8_t* coset_base, size_t coset_stride,
                            uint32_t shift, uint32_t B, size_t plane_bytes,
                            uint8_t* team_scratch, uint32_t tid,
                            uint32_t team_size, SpinBarrier* bar) const noexcept {
        if (B <= 1u) return;
        uint8_t* outer_buf = team_scratch
            + (static_cast<size_t>(tid) * kV4CThreadScratchRows + 256u) * plane_bytes;
        for (uint32_t k = tid; k < 65536u; k += team_size) {
            const size_t ko = static_cast<size_t>(k) * plane_bytes;
            for (uint32_t c = 0u; c < B; ++c) {
                std::memcpy(outer_buf + static_cast<size_t>(c) * plane_bytes,
                            coset_base + static_cast<size_t>(c) * coset_stride + ko, plane_bytes);
            }
            gf8_lch_ifft_slab(ctx_a2, outer_buf, plane_bytes, plane_bytes, shift, B, kopts);
            for (uint32_t c = 0u; c < B; ++c) {
                std::memcpy(coset_base + static_cast<size_t>(c) * coset_stride + ko,
                            outer_buf + static_cast<size_t>(c) * plane_bytes, plane_bytes);
            }
        }
        team_sync(bar);
    }

    // In-place outer + monomial formal derivative across B coset slabs:
    //   dq[k] = d/dy_2(q[k]) ^ ((k even) ? q[k + 1] : 0) ^ ((k < 32768 && top_mon) ? top_mon[k] at m=0 : 0)
    // Safe in-place by processing even/odd pairs (2*p, 2*p+1) independently per thread!
    void outer_a2_formal_deriv_inplace_coop(uint8_t* coset_base, size_t coset_stride,
                                            uint32_t B, size_t plane_bytes,
                                            const uint8_t* opt_top_mon_32768,
                                            uint8_t* team_scratch, uint32_t tid,
                                            uint32_t team_size, SpinBarrier* bar) const noexcept {
        uint8_t* src_e = team_scratch + static_cast<size_t>(tid) * kV4CThreadScratchRows * plane_bytes;
        uint8_t* src_o = src_e + 256u * plane_bytes;
        uint8_t* dst_tmp = src_o + 256u * plane_bytes;  // wait: need B <= 256 rows -> use 2-pass?
        // Actually reuse src_e (256 rows) and src_o (256 rows) cleanly:
        //   1. Load odd row q[2p+1] -> src_o
        //   2. Compute dq[2p] directly into coset_base[..][2p] using src_e = q[2p] and extra = src_o!
        //   3. Compute dq[2p+1] directly into src_e (from src_o), then scatter src_e -> coset_base[..][2p+1]!
        (void)dst_tmp;
        for (uint32_t p = tid; p < 32768u; p += team_size) {
            const uint32_t ke = 2u * p;
            const uint32_t ko_idx = ke + 1u;
            const size_t of_e = static_cast<size_t>(ke) * plane_bytes;
            const size_t of_o = static_cast<size_t>(ko_idx) * plane_bytes;
            for (uint32_t c = 0u; c < B; ++c) {
                std::memcpy(src_e + static_cast<size_t>(c) * plane_bytes,
                            coset_base + static_cast<size_t>(c) * coset_stride + of_e, plane_bytes);
                std::memcpy(src_o + static_cast<size_t>(c) * plane_bytes,
                            coset_base + static_cast<size_t>(c) * coset_stride + of_o, plane_bytes);
            }
            // Write dq[ke] directly via cantor derivative into coset_base[c][ke]
            // (Use a 3rd buffer? No: compute dq[ke] in-place? gf8_lch_formal_deriv_slab requires dst != src!)
            // Wait: if we compute dq[ke] using pure-F_2 Cantor deriv into coset_base[c][ke] directly:
            //   1. Initialize coset_base[c][ke] = src_o[c] (the q[ke+1] term!)
            //   2. For j = 0..logB-1, for m with (m & (1<<j)): XOR src_e[m] into coset_base[m ^ (1<<j)][ke]!
            //   ZERO extra buffer needed, AND works for ALL B in {1, 2, 4, 8, 16, 32, 64, 128, 256}!!
            const uint32_t log_b = (B > 1u) ? static_cast<uint32_t>(std::countr_zero(B)) : 0u;
            for (uint32_t c = 0u; c < B; ++c) {
                std::memcpy(coset_base + static_cast<size_t>(c) * coset_stride + of_e,
                            src_o + static_cast<size_t>(c) * plane_bytes, plane_bytes);
            }
            for (uint32_t j = 0u; j < log_b; ++j) {
                const uint32_t bit = 1u << j;
                for (uint32_t m = 0u; m < B; ++m) {
                    if ((m & bit) != 0u) {
                        gf8_xor_avx2(coset_base + static_cast<size_t>(m ^ bit) * coset_stride + of_e,
                                     src_e + static_cast<size_t>(m) * plane_bytes, plane_bytes);
                    }
                }
            }
            if (opt_top_mon_32768 != nullptr && ke < 32768u) {
                gf8_xor_avx2(coset_base + of_e,
                             opt_top_mon_32768 + static_cast<size_t>(ke) * plane_bytes, plane_bytes);
            }

            // Now compute dq[ko_idx] = d/dy_2(src_o) into src_e, then scatter to coset_base[c][ko_idx]
            if (B > 1u) {
                gf8_lch_formal_deriv_slab(ctx_a2, src_e, src_o, plane_bytes, plane_bytes, B, nullptr);
            } else {
                std::memset(src_e, 0, plane_bytes);
            }
            if (opt_top_mon_32768 != nullptr && ko_idx < 32768u) {
                gf8_xor_avx2(src_e,
                             opt_top_mon_32768 + static_cast<size_t>(ko_idx) * plane_bytes, plane_bytes);
            }
            for (uint32_t c = 0u; c < B; ++c) {
                std::memcpy(coset_base + static_cast<size_t>(c) * coset_stride + of_o,
                            src_e + static_cast<size_t>(c) * plane_bytes, plane_bytes);
            }
        }
        team_sync(bar);
    }

    // Extract A_polys[0..max_ord] (each 65536 * plane_bytes) from coset_base[0..B-1] via pure F_2 XORs!
    void extract_outer_hasse_at_zero_coop(const uint8_t* coset_base, size_t coset_stride,
                                          uint32_t B, uint32_t max_ord, size_t plane_bytes,
                                          uint8_t* const* A_out,
                                          uint32_t tid, uint32_t team_size,
                                          SpinBarrier* bar) const noexcept {
        CantorHasseMasks masks{};
        masks.init(B);
        for (uint32_t k = tid; k < 65536u; k += team_size) {
            const size_t ko = static_cast<size_t>(k) * plane_bytes;
            std::memcpy(A_out[0] + ko, coset_base + ko, plane_bytes);
            if (max_ord >= 1u) {
                uint8_t* d1 = A_out[1] + ko;
                std::memset(d1, 0, plane_bytes);
                for (uint32_t i = 0u; i < masks.n1; ++i) {
                    gf8_xor_avx2(d1, coset_base + static_cast<size_t>(masks.idx1[i]) * coset_stride + ko, plane_bytes);
                }
            }
            if (max_ord >= 2u) {
                uint8_t* d2 = A_out[2] + ko;
                std::memset(d2, 0, plane_bytes);
                for (uint32_t i = 0u; i < masks.n2; ++i) {
                    gf8_xor_avx2(d2, coset_base + static_cast<size_t>(masks.idx2[i]) * coset_stride + ko, plane_bytes);
                }
            }
            if (max_ord >= 3u) {
                uint8_t* d3 = A_out[3] + ko;
                std::memset(d3, 0, plane_bytes);
                for (uint32_t i = 0u; i < masks.n3; ++i) {
                    gf8_xor_avx2(d3, coset_base + static_cast<size_t>(masks.idx3[i]) * coset_stride + ko, plane_bytes);
                }
            }
        }
        team_sync(bar);
    }

    // ------------------------------------------------------------------------
    // Cooperative Coset Memory Helpers & Dirty-Orbit Filtering
    // ------------------------------------------------------------------------
    void zero_coset_coop(uint8_t* dst, size_t plane_bytes,
                         uint32_t tid, uint32_t team_size, SpinBarrier* bar) const noexcept {
        for (uint32_t k = tid; k < 65536u; k += team_size) {
            std::memset(dst + static_cast<size_t>(k) * plane_bytes, 0, plane_bytes);
        }
        team_sync(bar);
    }

    void copy_coset_coop(uint8_t* dst, const uint8_t* src, size_t plane_bytes,
                         uint32_t tid, uint32_t team_size, SpinBarrier* bar) const noexcept {
        for (uint32_t k = tid; k < 65536u; k += team_size) {
            std::memcpy(dst + static_cast<size_t>(k) * plane_bytes,
                        src + static_cast<size_t>(k) * plane_bytes, plane_bytes);
        }
        team_sync(bar);
    }

    void xor_coset_coop(uint8_t* dst, const uint8_t* src, size_t plane_bytes,
                        uint32_t tid, uint32_t team_size, SpinBarrier* bar) const noexcept {
        for (uint32_t k = tid; k < 65536u; k += team_size) {
            gf8_xor_avx2(dst + static_cast<size_t>(k) * plane_bytes,
                         src + static_cast<size_t>(k) * plane_bytes, plane_bytes);
        }
        team_sync(bar);
    }

    bool coset_has_requested_dirty(const LocatorView& loc, uint32_t c, DecodeMode mode) const noexcept {
        const uint32_t d_beg = loc.dirty_coset_off[c];
        const uint32_t d_end = loc.dirty_coset_off[c + 1u];
        if (d_beg == d_end) return false;
        if (mode == DecodeMode::RecoverAllErased) return true;
        for (uint32_t di = d_beg; di < d_end; ++di) {
            if (loc.dirty_orb_shard[di] < K) return true;
        }
        return false;
    }

    bool has_requested_hasse(const LocatorView& loc, DecodeMode mode) const noexcept {
        if (loc.num_dirty_hasse == 0u) return false;
        if (mode == DecodeMode::RecoverAllErased) return true;
        for (uint32_t di = 0u; di < loc.num_dirty_hasse; ++di) {
            if (loc.dirty_hasse_shard[di] < K) return true;
        }
        return false;
    }

    bool build_coset_dirty_filter(const LocatorView& loc, uint32_t c, DecodeMode mode,
                                  uint8_t dirty_bits[2048], uint8_t inner_need[128]) const noexcept {
        std::memset(dirty_bits, 0, 2048u);
        std::memset(inner_need, 0, 128u);
        const uint32_t d_beg = loc.dirty_coset_off[c];
        const uint32_t d_end = loc.dirty_coset_off[c + 1u];
        bool any = false;
        for (uint32_t di = d_beg; di < d_end; ++di) {
            if (mode == DecodeMode::RecoverDataOnly && loc.dirty_orb_shard[di] >= K) continue;
            const uint32_t pos = loc.dirty_orb_pos[di];
            bitset_set(dirty_bits, pos);
            inner_need[pos >> 7] = 1u;
            any = true;
        }
        return any;
    }

    inline uint32_t find_dirty_idx(const LocatorView& loc, uint32_t c, uint32_t pos) const noexcept {
        const uint32_t d_beg = loc.dirty_coset_off[c];
        const uint32_t d_end = loc.dirty_coset_off[c + 1u];
        const uint16_t* it = std::lower_bound(loc.dirty_orb_pos + d_beg,
                                              loc.dirty_orb_pos + d_end,
                                              static_cast<uint16_t>(pos));
        assert(it != loc.dirty_orb_pos + d_end && *it == static_cast<uint16_t>(pos));
        return static_cast<uint32_t>(it - loc.dirty_orb_pos);
    }

    // ------------------------------------------------------------------------
    // Data-Plane Per-Slot Workspace Layout (CheckedWorkspaceLayout, 0 Mallocs!)
    // ------------------------------------------------------------------------
    struct DataSlotBuffers {
        size_t coset_sz = 0u;
        uint32_t pool_cosets = 0u;
        uint8_t* coset_pool = nullptr;
        uint8_t* ab_slab = nullptr;
        uint8_t* aux_a[4]{};
        uint8_t* v3b_tmp = nullptr;
        uint8_t* top_mon = nullptr;
        uint8_t* hb_lo[6]{};
        uint8_t* hb_hi[6]{};
        uint8_t* team_scratch = nullptr;
    };

    uint32_t slot_pool_coset_count() const noexcept {
        if (use_hasse) {
            return (B_hasse_max >= 128u) ? 257u : (3u * B_hasse_max);
        }
        if (profile == Regime2ARateProfile::HighRate || profile == Regime2ARateProfile::LowRate) {
            return 2u * blk_M2;
        }
        return M_par;
    }

    DataSlotBuffers layout_slot_ws(CheckedWorkspaceLayout& lay,
                                   size_t plane_bytes,
                                   uint32_t team_sz) const noexcept {
        DataSlotBuffers b{};
        const size_t raw_64k_cap = std::numeric_limits<size_t>::max() / 65536u;
        if (plane_bytes == 0u || plane_bytes > raw_64k_cap / 2u) {
            lay.overflow = true;
            return b;
        }
        b.coset_sz = v4c_coset_bytes(plane_bytes);
        b.pool_cosets = slot_pool_coset_count();

        size_t pool_bytes = 0u;
        if (!checked_mul_sz(static_cast<size_t>(b.pool_cosets), b.coset_sz, pool_bytes)) {
            lay.overflow = true;
            return b;
        }
        b.coset_pool = lay.alloc_bytes(pool_bytes);
        b.ab_slab = lay.alloc_bytes(b.coset_sz);

        if (use_hasse) {
            for (int r = 0; r < 4; ++r) {
                b.aux_a[r] = lay.alloc_bytes(b.coset_sz);
            }
            b.v3b_tmp = lay.alloc_bytes(v4c_slab_bytes(128u, plane_bytes));
            b.top_mon = lay.alloc_bytes(static_cast<size_t>(32768u) * plane_bytes);
            const size_t h_plane = static_cast<size_t>(kCosetOrbits) * plane_bytes;
            for (int i = 0; i < 6; ++i) {
                b.hb_lo[i] = lay.alloc_bytes(h_plane);
                b.hb_hi[i] = lay.alloc_bytes(h_plane);
            }
        }

        size_t ts_rows = 0u, ts_bytes = 0u;
        if (!checked_mul_sz(static_cast<size_t>(std::max<uint32_t>(1u, team_sz)),
                            kV4CThreadScratchRows, ts_rows) ||
            !checked_mul_sz(ts_rows, plane_bytes, ts_bytes)) {
            lay.overflow = true;
            return b;
        }
        b.team_scratch = lay.alloc_bytes(ts_bytes);
        return b;
    }

    size_t slot_ws_bytes(size_t plane_bytes, uint32_t team_sz) const noexcept {
        CheckedWorkspaceLayout lay{};
        (void)layout_slot_ws(lay, plane_bytes, team_sz);
        return lay.total_bytes();
    }

    size_t choose_plane_tile(size_t shard_bytes, uint32_t num_slots) const noexcept {
        const size_t num_128 = std::max<size_t>(1u, ceil_div_sz(shard_bytes, 128u));
        const size_t per_slot = std::max<size_t>(1u, ceil_div_sz(num_128, std::max<uint32_t>(1u, num_slots)));
        size_t p_tile = 32u;
        if (per_slot <= max_plane_tile / 32u) {
            p_tile = per_slot * 32u;
        } else {
            p_tile = max_plane_tile;
        }
        p_tile = std::max<size_t>(32u, p_tile & ~size_t(31u));
        constexpr size_t kTargetSlotCap = 32u << 20;  // 32 MiB per active L3 slot
        while (p_tile > 32u) {
            const size_t s_sz = slot_ws_bytes(p_tile, 1u);
            if (s_sz <= kTargetSlotCap) break;
            p_tile = shrink_plane_tile_32(p_tile);
        }
        return p_tile;
    }

    void choose_parallel_shape(size_t shard_bytes, ParallelStrategy strat,
                               uint32_t& num_slots_out, uint32_t& team_sz_out) const noexcept {
        const uint32_t hw_ccds = cached_hw_num_ccds();
        const size_t num_128 = std::max<size_t>(1u, ceil_div_sz(shard_bytes, 128u));
        const size_t single_32 = slot_ws_bytes(32u, max_team_threads);
        // Never duplicate >= 64 MiB working sets across multiple CCDs!
        if (strat == ParallelStrategy::SingleThread || max_team_threads <= 1u) {
            num_slots_out = 1u;
            team_sz_out = 1u;
            return;
        }
        if (strat == ParallelStrategy::ButterflyParallel ||
            single_32 >= (64u << 20) || num_128 < 2u) {
            num_slots_out = 1u;
            team_sz_out = max_team_threads;
            return;
        }
        // Hybrid2DCCD or ShardChunkParallel: bound slots strictly by active CCDs & stripe count!
        const uint32_t max_ccd_slots = static_cast<uint32_t>(
            std::min<size_t>({static_cast<size_t>(max_team_threads),
                              static_cast<size_t>(hw_ccds), num_128}));
        num_slots_out = std::max<uint32_t>(1u, max_ccd_slots);
        team_sz_out = std::max<uint32_t>(1u, (max_team_threads + num_slots_out - 1u) / num_slots_out);
    }

    // ------------------------------------------------------------------------
    // Tile Kernel 1: Zero-Hasse Direct Systematic Encode (HighRate & LowRate)
    //   - ZERO leaf muls in Remainder mode!
    //   - Optional parity_write_mask[0..M-1] writes ONLY requested parity shards!
    // ------------------------------------------------------------------------
    CHEETAH_NOINLINE_NOVEC
    void encode_direct_tile_coop(const uint8_t* const* data_shards,
                                 uint8_t* const* parity_shards,
                                 size_t byte_off,
                                 size_t shard_slice_bytes,
                                 size_t plane_bytes,
                                 uint8_t* slot_ws,
                                 size_t slot_cap,
                                 uint32_t tid,
                                 uint32_t team_size,
                                 SpinBarrier* bar,
                                 const uint8_t* parity_write_mask = nullptr) const noexcept {
        CheckedWorkspaceLayout lay(slot_ws, slot_cap);
        const DataSlotBuffers buf = layout_slot_ws(lay, plane_bytes, team_size);
        assert(!lay.overflow);

        const uint32_t B = blk_M2;
        const uint32_t num_blks = M_par / B;
        const size_t coset_sz = buf.coset_sz;
        uint8_t* acc_slabs = buf.coset_pool;
        uint8_t* work_slabs = buf.coset_pool + static_cast<size_t>(B) * coset_sz;

        auto should_write_par = [&](uint32_t p_idx) noexcept -> bool {
            return (parity_write_mask == nullptr) || (parity_write_mask[p_idx] != 0u);
        };

        auto coset_has_data = [&](uint32_t c) noexcept -> bool {
            if (a2_vals[c] == 0u) return false;
            const int32_t s0 = orb_to_shard(c, 0u);
            return (s0 >= 0 && static_cast<uint32_t>(s0) < K);
        };

        auto inner_coset_has_target_parity = [&](uint32_t c, uint32_t m1) noexcept -> bool {
            const uint32_t base = m1 << 7;
            for (uint32_t j = 0u; j < 128u; ++j) {
                const int32_t s = orb_to_shard(c, base + j);
                if (s >= static_cast<int32_t>(K) && should_write_par(static_cast<uint32_t>(s) - K)) {
                    return true;
                }
            }
            return false;
        };

        auto coset_has_target_parity = [&](uint32_t c) noexcept -> bool {
            if (a2_vals[c] == 0u) return false;
            for (uint32_t m1 = 0u; m1 < 128u; ++m1) {
                if (inner_coset_has_target_parity(c, m1)) return true;
            }
            return false;
        };

        if (profile == Regime2ARateProfile::HighRate) {
            for (uint32_t lc = 0u; lc < B; ++lc) {
                zero_coset_coop(acc_slabs + static_cast<size_t>(lc) * coset_sz,
                                plane_bytes, tid, team_size, bar);
            }
            for (uint32_t blk = 1u; blk < num_blks; ++blk) {
                bool blk_has_data = false;
                for (uint32_t lc = 0u; lc < B; ++lc) {
                    if (coset_has_data(blk * B + lc)) { blk_has_data = true; break; }
                }
                if (!blk_has_data) continue;

                for (uint32_t lc = 0u; lc < B; ++lc) {
                    const uint32_t c = blk * B + lc;
                    uint8_t* dst = work_slabs + static_cast<size_t>(lc) * coset_sz;
                    if (!coset_has_data(c)) {
                        zero_coset_coop(dst, plane_bytes, tid, team_size, bar);
                        continue;
                    }
                    single_a2_inverse_coop(
                        dst, buf.ab_slab, a2_vals[c], plane_bytes, point_evaluated,
                        buf.team_scratch, tid, team_size, bar,
                        [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                            const int32_t s = orb_to_shard(c, pos);
                            if (s < 0 || static_cast<uint32_t>(s) >= K) return false;
                            load_shard_gf32_planar_avx2(p0, p1, p2, p3, data_shards[s] + byte_off,
                                                        shard_slice_bytes, wire_is_planar);
                            return true;
                        });
                }
                outer_a2_ifft_coop(work_slabs, coset_sz, blk * B, B, plane_bytes,
                                   buf.team_scratch, tid, team_size, bar);
                for (uint32_t lc = 0u; lc < B; ++lc) {
                    xor_coset_coop(acc_slabs + static_cast<size_t>(lc) * coset_sz,
                                   work_slabs + static_cast<size_t>(lc) * coset_sz,
                                   plane_bytes, tid, team_size, bar);
                }
            }

            outer_a2_fft_coop(acc_slabs, coset_sz, 0u, B, plane_bytes,
                              buf.team_scratch, tid, team_size, bar);
            for (uint32_t lc = 0u; lc < B; ++lc) {
                if (!coset_has_target_parity(lc)) continue;
                single_a2_forward_coop(
                    acc_slabs + static_cast<size_t>(lc) * coset_sz, buf.ab_slab,
                    a2_vals[lc], plane_bytes, buf.team_scratch, tid, team_size, bar,
                    [&](uint32_t m1) { return inner_coset_has_target_parity(lc, m1); },
                    [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                        const int32_t s = orb_to_shard(lc, pos);
                        if (s < static_cast<int32_t>(K)) return;
                        const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                        if (!should_write_par(p_idx)) return;
                        if (point_evaluated) {
                            v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                        }
                        store_shard_gf32_planar_avx2(
                            parity_shards[p_idx] + byte_off, p0, p1, p2, p3,
                            shard_slice_bytes, wire_is_planar, use_nt_stores);
                    });
            }
            return;
        }

        // LowRate Direct Encode
        for (uint32_t c = 0u; c < B; ++c) {
            uint8_t* dst = acc_slabs + static_cast<size_t>(c) * coset_sz;
            if (!coset_has_data(c)) {
                zero_coset_coop(dst, plane_bytes, tid, team_size, bar);
                continue;
            }
            single_a2_inverse_coop(
                dst, buf.ab_slab, a2_vals[c], plane_bytes, point_evaluated,
                buf.team_scratch, tid, team_size, bar,
                [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                    const int32_t s = orb_to_shard(c, pos);
                    if (s < 0 || static_cast<uint32_t>(s) >= K) return false;
                    load_shard_gf32_planar_avx2(p0, p1, p2, p3, data_shards[s] + byte_off,
                                                shard_slice_bytes, wire_is_planar);
                    return true;
                });
        }
        outer_a2_ifft_coop(acc_slabs, coset_sz, 0u, B, plane_bytes,
                           buf.team_scratch, tid, team_size, bar);

        for (uint32_t blk = 1u; blk < num_blks; ++blk) {
            bool blk_need = false;
            for (uint32_t lc = 0u; lc < B; ++lc) {
                if (coset_has_target_parity(blk * B + lc)) { blk_need = true; break; }
            }
            if (!blk_need) continue;
            for (uint32_t lc = 0u; lc < B; ++lc) {
                copy_coset_coop(work_slabs + static_cast<size_t>(lc) * coset_sz,
                                acc_slabs + static_cast<size_t>(lc) * coset_sz,
                                plane_bytes, tid, team_size, bar);
            }
            outer_a2_fft_coop(work_slabs, coset_sz, blk * B, B, plane_bytes,
                              buf.team_scratch, tid, team_size, bar);
            for (uint32_t lc = 0u; lc < B; ++lc) {
                const uint32_t c = blk * B + lc;
                if (!coset_has_target_parity(c)) continue;
                single_a2_forward_coop(
                    work_slabs + static_cast<size_t>(lc) * coset_sz, buf.ab_slab,
                    a2_vals[c], plane_bytes, buf.team_scratch, tid, team_size, bar,
                    [&](uint32_t m1) { return inner_coset_has_target_parity(c, m1); },
                    [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                        const int32_t s = orb_to_shard(c, pos);
                        if (s < static_cast<int32_t>(K)) return;
                        const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                        if (!should_write_par(p_idx)) return;
                        if (point_evaluated) {
                            v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                        }
                        store_shard_gf32_planar_avx2(
                            parity_shards[p_idx] + byte_off, p0, p1, p2, p3,
                            shard_slice_bytes, wire_is_planar, use_nt_stores);
                    });
            }
        }
    }

    // ------------------------------------------------------------------------
    // Tile Kernel 2: Zero-Hasse HighRate Alg 5 Decoder
    // ------------------------------------------------------------------------
    CHEETAH_NOINLINE_NOVEC
    void decode_zero_hasse_high_tile_coop(uint8_t* const* shards,
                                          const uint8_t* erased_mask,
                                          const LocatorView& loc,
                                          DecodeMode mode,
                                          uint32_t erased_cnt,
                                          uint32_t erased_data_cnt,
                                          size_t byte_off,
                                          size_t shard_slice_bytes,
                                          size_t plane_bytes,
                                          uint8_t* slot_ws,
                                          size_t slot_cap,
                                          uint32_t tid,
                                          uint32_t team_size,
                                          SpinBarrier* bar) const noexcept {
        if (erased_data_cnt > 0u) {
            CheckedWorkspaceLayout lay(slot_ws, slot_cap);
            const DataSlotBuffers buf = layout_slot_ws(lay, plane_bytes, team_size);
            assert(!lay.overflow);

            const uint32_t B = blk_M2;
            const int b_dim = static_cast<int>(std::countr_zero(B));
            const uint32_t num_blks = M_par / B;
            const size_t coset_sz = buf.coset_sz;
            uint8_t* acc_slabs = buf.coset_pool;
            uint8_t* work_slabs = buf.coset_pool + static_cast<size_t>(B) * coset_sz;

            // Step 1: Sum shifted B-coset unweighted IFFTs of surviving data blocks (0 leaf toggles in Rem!)
            for (uint32_t lc = 0u; lc < B; ++lc) {
                zero_coset_coop(acc_slabs + static_cast<size_t>(lc) * coset_sz,
                                plane_bytes, tid, team_size, bar);
            }
            for (uint32_t blk = 1u; blk < num_blks; ++blk) {
                bool blk_has_surv = false;
                for (uint32_t lc = 0u; lc < B; ++lc) {
                    const uint32_t c = blk * B + lc;
                    if (a2_vals[c] != 0u && orb_to_shard(c, 0u) >= 0) {
                        blk_has_surv = true;
                        break;
                    }
                }
                if (!blk_has_surv) continue;

                for (uint32_t lc = 0u; lc < B; ++lc) {
                    const uint32_t c = blk * B + lc;
                    uint8_t* dst = work_slabs + static_cast<size_t>(lc) * coset_sz;
                    if (a2_vals[c] == 0u || orb_to_shard(c, 0u) < 0) {
                        zero_coset_coop(dst, plane_bytes, tid, team_size, bar);
                        continue;
                    }
                    single_a2_inverse_coop(
                        dst, buf.ab_slab, a2_vals[c], plane_bytes, point_evaluated,
                        buf.team_scratch, tid, team_size, bar,
                        [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                            if (bitset_get(loc.erased_orb_bits, (c << 14) | pos)) return false;
                            const int32_t s = orb_to_shard(c, pos);
                            if (s < 0) return false;
                            load_shard_gf32_planar_avx2(p0, p1, p2, p3, shards[s] + byte_off,
                                                        shard_slice_bytes, wire_is_planar);
                            return true;
                        });
                }
                outer_a2_ifft_coop(work_slabs, coset_sz, blk * B, B, plane_bytes,
                                   buf.team_scratch, tid, team_size, bar);
                for (uint32_t lc = 0u; lc < B; ++lc) {
                    xor_coset_coop(acc_slabs + static_cast<size_t>(lc) * coset_sz,
                                   work_slabs + static_cast<size_t>(lc) * coset_sz,
                                   plane_bytes, tid, team_size, bar);
                }
            }

            // Step 2: Evaluate h_later on Block 0, fuse (^ parity, rem->point, * lam_surv) into work_slabs[lc],
            //         then invert weighted Block-0 points back into acc_slabs[lc]!
            outer_a2_fft_coop(acc_slabs, coset_sz, 0u, B, plane_bytes,
                              buf.team_scratch, tid, team_size, bar);

            uint8_t* my_tmp = buf.team_scratch
                + (static_cast<size_t>(tid) * kV4CThreadScratchRows + 512u) * plane_bytes;
            for (uint32_t lc = 0u; lc < B; ++lc) {
                const uint8_t a2 = a2_vals[lc];
                const int16_t slot = loc.surv_coset_slot[lc];
                if (a2 == 0u || slot < 0) {
                    zero_coset_coop(acc_slabs + static_cast<size_t>(lc) * coset_sz,
                                    plane_bytes, tid, team_size, bar);
                    continue;
                }
                const uint32_t* lam_c = loc.lam_surv_blocks + static_cast<size_t>(slot) * kCosetOrbits;
                uint8_t* w_base = work_slabs + static_cast<size_t>(lc) * coset_sz;
                uint8_t* wa0 = w_base;
                uint8_t* wa1 = wa0 + static_cast<size_t>(kCosetOrbits) * plane_bytes;
                uint8_t* wb0 = wa1 + static_cast<size_t>(kCosetOrbits) * plane_bytes;
                uint8_t* wb1 = wb0 + static_cast<size_t>(kCosetOrbits) * plane_bytes;

                uint8_t surv_inner[128]{};
                for (uint32_t m1 = 0u; m1 < 128u; ++m1) {
                    const uint32_t base = (lc << 14) | (m1 << 7);
                    for (uint32_t j = 0u; j < 128u; ++j) {
                        if (!bitset_get(loc.erased_orb_bits, base + j)) {
                            surv_inner[m1] = 1u;
                            break;
                        }
                    }
                }

                single_a2_forward_coop(
                    acc_slabs + static_cast<size_t>(lc) * coset_sz, buf.ab_slab,
                    a2, plane_bytes, buf.team_scratch, tid, team_size, bar,
                    [&](uint32_t m1) { return surv_inner[m1] != 0u; },
                    [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                        if (bitset_get(loc.erased_orb_bits, (lc << 14) | pos)) return;
                        if (point_evaluated) {
                            v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                        }
                        const int32_t s = orb_to_shard(lc, pos);
                        if (s >= 0) {
                            uint8_t* t0 = my_tmp;
                            uint8_t* t1 = t0 + plane_bytes;
                            uint8_t* t2 = t1 + plane_bytes;
                            uint8_t* t3 = t2 + plane_bytes;
                            load_shard_gf32_planar_avx2(t0, t1, t2, t3, shards[s] + byte_off,
                                                        shard_slice_bytes, wire_is_planar);
                            gf8_xor_avx2(p0, t0, plane_bytes);
                            gf8_xor_avx2(p1, t1, plane_bytes);
                            gf8_xor_avx2(p2, t2, plane_bytes);
                            gf8_xor_avx2(p3, t3, plane_bytes);
                        }
                        if (!point_evaluated) {
                            v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                        }
                        const size_t po = static_cast<size_t>(pos) * plane_bytes;
                        gf32_mul_planar_const_avx2(wa0 + po, wa1 + po, wb0 + po, wb1 + po,
                                                   p0, p1, p2, p3, plane_bytes, lam_c[pos], alpha, beta);
                    });

                single_a2_inverse_coop(
                    acc_slabs + static_cast<size_t>(lc) * coset_sz, buf.ab_slab,
                    a2, plane_bytes, /*in_point_gf32=*/true, buf.team_scratch, tid, team_size, bar,
                    [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                        if (bitset_get(loc.erased_orb_bits, (lc << 14) | pos)) return false;
                        const size_t po = static_cast<size_t>(pos) * plane_bytes;
                        std::memcpy(p0, wa0 + po, plane_bytes);
                        std::memcpy(p1, wa1 + po, plane_bytes);
                        std::memcpy(p2, wb0 + po, plane_bytes);
                        std::memcpy(p3, wb1 + po, plane_bytes);
                        return true;
                    });
            }
            outer_a2_ifft_coop(acc_slabs, coset_sz, 0u, B, plane_bytes,
                               buf.team_scratch, tid, team_size, bar);

            // Step 3: Reveal erased data orbits on dirty blocks blk >= 1!
            const uint8_t a0 = a2_vals[0];
            uint8_t dirty_bits[2048];
            uint8_t inner_need[128];
            for (uint32_t blk = 1u; blk < num_blks; ++blk) {
                bool blk_dirty = false;
                for (uint32_t lc = 0u; lc < B; ++lc) {
                    if (coset_has_requested_dirty(loc, blk * B + lc, DecodeMode::RecoverDataOnly)) {
                        blk_dirty = true;
                        break;
                    }
                }
                if (!blk_dirty) continue;

                const uint8_t s_blk = ctx_a2.eval_s(b_dim, static_cast<uint8_t>(a2_vals[blk * B] ^ a0));
                const uint8_t blk_inv = gf256_inv(s_blk);
                for (uint32_t lc = 0u; lc < B; ++lc) {
                    copy_coset_coop(work_slabs + static_cast<size_t>(lc) * coset_sz,
                                    acc_slabs + static_cast<size_t>(lc) * coset_sz,
                                    plane_bytes, tid, team_size, bar);
                }
                outer_a2_fft_coop(work_slabs, coset_sz, blk * B, B, plane_bytes,
                                  buf.team_scratch, tid, team_size, bar);

                for (uint32_t lc = 0u; lc < B; ++lc) {
                    const uint32_t c = blk * B + lc;
                    if (!build_coset_dirty_filter(loc, c, DecodeMode::RecoverDataOnly, dirty_bits, inner_need)) {
                        continue;
                    }
                    single_a2_forward_coop(
                        work_slabs + static_cast<size_t>(lc) * coset_sz, buf.ab_slab,
                        a2_vals[c], plane_bytes, buf.team_scratch, tid, team_size, bar,
                        [&](uint32_t m1) { return inner_need[m1] != 0u; },
                        [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                            if (!bitset_get(dirty_bits, pos)) return;
                            const uint32_t di = find_dirty_idx(loc, c, pos);
                            const uint32_t s = loc.dirty_orb_shard[di];
                            const uint32_t reveal = gf32_mul(static_cast<uint32_t>(blk_inv),
                                                             loc.dirty_orb_inv_der[di], alpha, beta);
                            v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                            gf32_mul_planar_const_avx2(p0, p1, p2, p3, p0, p1, p2, p3,
                                                       plane_bytes, reveal, alpha, beta);
                            if (!point_evaluated) {
                                v4b_point_to_rem_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                            }
                            store_shard_gf32_planar_avx2(
                                shards[s] + byte_off, p0, p1, p2, p3,
                                shard_slice_bytes, wire_is_planar, use_nt_stores);
                        });
                }
            }
        }

        if (mode == DecodeMode::RecoverAllErased && erased_cnt > erased_data_cnt) {
            encode_direct_tile_coop(const_cast<const uint8_t* const*>(shards), shards + K,
                                    byte_off, shard_slice_bytes, plane_bytes,
                                    slot_ws, slot_cap, tid, team_size, bar, erased_mask + K);
        }
    }

    // ------------------------------------------------------------------------
    // Tile Kernel 3: Zero-Hasse LowRate Alg 4 Decoder
    // ------------------------------------------------------------------------
    CHEETAH_NOINLINE_NOVEC
    void decode_zero_hasse_low_tile_coop(uint8_t* const* shards,
                                         const uint8_t* erased_mask,
                                         const LocatorView& loc,
                                         DecodeMode mode,
                                         uint32_t erased_cnt,
                                         uint32_t erased_data_cnt,
                                         size_t byte_off,
                                         size_t shard_slice_bytes,
                                         size_t plane_bytes,
                                         uint8_t* slot_ws,
                                         size_t slot_cap,
                                         uint32_t tid,
                                         uint32_t team_size,
                                         SpinBarrier* bar) const noexcept {
        if (erased_data_cnt > 0u) {
            CheckedWorkspaceLayout lay(slot_ws, slot_cap);
            const DataSlotBuffers buf = layout_slot_ws(lay, plane_bytes, team_size);
            assert(!lay.overflow);

            const uint32_t B = blk_M2;
            const int b_dim = static_cast<int>(std::countr_zero(B));
            const uint32_t num_blks = M_par / B;
            const size_t coset_sz = buf.coset_sz;
            uint8_t* acc_slabs = buf.coset_pool;
            uint8_t* work_slabs = buf.coset_pool + static_cast<size_t>(B) * coset_sz;

            auto weighted_coset_inv = [&](uint32_t c, uint8_t* dst) {
                const uint8_t a2 = a2_vals[c];
                const int16_t slot = loc.surv_coset_slot[c];
                if (a2 == 0u || slot < 0) {
                    zero_coset_coop(dst, plane_bytes, tid, team_size, bar);
                    return;
                }
                const uint32_t* lam_c = loc.lam_surv_blocks + static_cast<size_t>(slot) * kCosetOrbits;
                single_a2_inverse_coop(
                    dst, buf.ab_slab, a2, plane_bytes, /*in_point_gf32=*/true,
                    buf.team_scratch, tid, team_size, bar,
                    [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                        if (bitset_get(loc.erased_orb_bits, (c << 14) | pos)) return false;
                        const int32_t s = orb_to_shard(c, pos);
                        if (s < 0) return false;
                        load_shard_gf32_planar_avx2(p0, p1, p2, p3, shards[s] + byte_off,
                                                    shard_slice_bytes, wire_is_planar);
                        if (!point_evaluated) {
                            v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                        }
                        gf32_mul_planar_const_avx2(p0, p1, p2, p3, p0, p1, p2, p3,
                                                   plane_bytes, lam_c[pos], alpha, beta);
                        return true;
                    });
            };

            // Block 0: weighted inverse + outer IFFT + in-place formal derivative -> g in acc_slabs
            for (uint32_t c = 0u; c < B; ++c) {
                weighted_coset_inv(c, acc_slabs + static_cast<size_t>(c) * coset_sz);
            }
            outer_a2_ifft_coop(acc_slabs, coset_sz, 0u, B, plane_bytes,
                               buf.team_scratch, tid, team_size, bar);
            outer_a2_formal_deriv_inplace_coop(acc_slabs, coset_sz, B, plane_bytes, nullptr,
                                               buf.team_scratch, tid, team_size, bar);

            // Later blocks blk >= 1: accumulate inv(s_b(a_{blk*B} ^ a_0)) * fhat_b into g
            const uint8_t a0 = a2_vals[0];
            for (uint32_t blk = 1u; blk < num_blks; ++blk) {
                bool blk_has_surv = false;
                for (uint32_t lc = 0u; lc < B; ++lc) {
                    const uint32_t c = blk * B + lc;
                    if (a2_vals[c] != 0u && loc.surv_coset_slot[c] >= 0) {
                        blk_has_surv = true;
                        break;
                    }
                }
                if (!blk_has_surv) continue;

                for (uint32_t lc = 0u; lc < B; ++lc) {
                    weighted_coset_inv(blk * B + lc, work_slabs + static_cast<size_t>(lc) * coset_sz);
                }
                outer_a2_ifft_coop(work_slabs, coset_sz, blk * B, B, plane_bytes,
                                   buf.team_scratch, tid, team_size, bar);

                const uint8_t s_shift = ctx_a2.eval_s(b_dim, static_cast<uint8_t>(a2_vals[blk * B] ^ a0));
                const uint8_t fac = gf256_inv(s_shift);
                for (uint32_t lc = 0u; lc < B; ++lc) {
                    uint8_t* dst = acc_slabs + static_cast<size_t>(lc) * coset_sz;
                    const uint8_t* src = work_slabs + static_cast<size_t>(lc) * coset_sz;
                    for (uint32_t k = tid; k < 65536u; k += team_size) {
                        const size_t ko = static_cast<size_t>(k) * plane_bytes;
                        if (fac == 1u) gf8_xor_avx2(dst + ko, src + ko, plane_bytes);
                        else gf8_xor_scale_acc_avx2(dst + ko, src + ko, plane_bytes, fac);
                    }
                }
                team_sync(bar);
            }

            // Evaluate g on Block 0 and reveal erased data shards!
            outer_a2_fft_coop(acc_slabs, coset_sz, 0u, B, plane_bytes,
                              buf.team_scratch, tid, team_size, bar);
            uint8_t dirty_bits[2048];
            uint8_t inner_need[128];
            for (uint32_t c = 0u; c < B; ++c) {
                if (!build_coset_dirty_filter(loc, c, DecodeMode::RecoverDataOnly, dirty_bits, inner_need)) {
                    continue;
                }
                single_a2_forward_coop(
                    acc_slabs + static_cast<size_t>(c) * coset_sz, buf.ab_slab,
                    a2_vals[c], plane_bytes, buf.team_scratch, tid, team_size, bar,
                    [&](uint32_t m1) { return inner_need[m1] != 0u; },
                    [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                        if (!bitset_get(dirty_bits, pos)) return;
                        const uint32_t di = find_dirty_idx(loc, c, pos);
                        const uint32_t s = loc.dirty_orb_shard[di];
                        v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                        gf32_mul_planar_const_avx2(p0, p1, p2, p3, p0, p1, p2, p3,
                                                   plane_bytes, loc.dirty_orb_inv_der[di], alpha, beta);
                        if (!point_evaluated) {
                            v4b_point_to_rem_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                        }
                        store_shard_gf32_planar_avx2(
                            shards[s] + byte_off, p0, p1, p2, p3,
                            shard_slice_bytes, wire_is_planar, use_nt_stores);
                    });
            }
        }

        if (mode == DecodeMode::RecoverAllErased && erased_cnt > erased_data_cnt) {
            encode_direct_tile_coop(const_cast<const uint8_t* const*>(shards), shards + K,
                                    byte_off, shard_slice_bytes, plane_bytes,
                                    slot_ws, slot_cap, tid, team_size, bar, erased_mask + K);
        }
    }

    // ------------------------------------------------------------------------
    // Tile Kernel 4: Zero-Hasse MidRateFull Decoder
    // ------------------------------------------------------------------------
    CHEETAH_NOINLINE_NOVEC
    void decode_zero_hasse_mid_tile_coop(uint8_t* const* shards,
                                         const LocatorView& loc,
                                         DecodeMode mode,
                                         size_t byte_off,
                                         size_t shard_slice_bytes,
                                         size_t plane_bytes,
                                         uint8_t* slot_ws,
                                         size_t slot_cap,
                                         uint32_t tid,
                                         uint32_t team_size,
                                         SpinBarrier* bar) const noexcept {
        CheckedWorkspaceLayout lay(slot_ws, slot_cap);
        const DataSlotBuffers buf = layout_slot_ws(lay, plane_bytes, team_size);
        assert(!lay.overflow);

        const size_t coset_sz = buf.coset_sz;
        uint8_t* q_coeffs = buf.coset_pool;

        for (uint32_t c = 0u; c < M_par; ++c) {
            uint8_t* dst = q_coeffs + static_cast<size_t>(c) * coset_sz;
            const uint8_t a2 = a2_vals[c];
            const int16_t slot = loc.surv_coset_slot[c];
            if (a2 == 0u || slot < 0) {
                zero_coset_coop(dst, plane_bytes, tid, team_size, bar);
                continue;
            }
            const uint32_t* lam_c = loc.lam_surv_blocks + static_cast<size_t>(slot) * kCosetOrbits;
            single_a2_inverse_coop(
                dst, buf.ab_slab, a2, plane_bytes, /*in_point_gf32=*/true,
                buf.team_scratch, tid, team_size, bar,
                [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                    if (bitset_get(loc.erased_orb_bits, (c << 14) | pos)) return false;
                    const int32_t s = orb_to_shard(c, pos);
                    if (s < 0) return false;
                    load_shard_gf32_planar_avx2(p0, p1, p2, p3, shards[s] + byte_off,
                                                shard_slice_bytes, wire_is_planar);
                    if (!point_evaluated) {
                        v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                    }
                    gf32_mul_planar_const_avx2(p0, p1, p2, p3, p0, p1, p2, p3,
                                               plane_bytes, lam_c[pos], alpha, beta);
                    return true;
                });
        }

        outer_a2_ifft_coop(q_coeffs, coset_sz, 0u, M_par, plane_bytes,
                           buf.team_scratch, tid, team_size, bar);
        outer_a2_formal_deriv_inplace_coop(q_coeffs, coset_sz, M_par, plane_bytes, nullptr,
                                           buf.team_scratch, tid, team_size, bar);
        outer_a2_fft_coop(q_coeffs, coset_sz, 0u, M_par, plane_bytes,
                          buf.team_scratch, tid, team_size, bar);

        uint8_t dirty_bits[2048];
        uint8_t inner_need[128];
        for (uint32_t c = 0u; c < M_par; ++c) {
            if (a2_vals[c] == 0u) continue;
            if (!build_coset_dirty_filter(loc, c, mode, dirty_bits, inner_need)) continue;
            single_a2_forward_coop(
                q_coeffs + static_cast<size_t>(c) * coset_sz, buf.ab_slab,
                a2_vals[c], plane_bytes, buf.team_scratch, tid, team_size, bar,
                [&](uint32_t m1) { return inner_need[m1] != 0u; },
                [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                    if (!bitset_get(dirty_bits, pos)) return;
                    const uint32_t di = find_dirty_idx(loc, c, pos);
                    const uint32_t s = loc.dirty_orb_shard[di];
                    v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                    gf32_mul_planar_const_avx2(p0, p1, p2, p3, p0, p1, p2, p3,
                                               plane_bytes, loc.dirty_orb_inv_der[di], alpha, beta);
                    if (!point_evaluated) {
                        v4b_point_to_rem_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                    }
                    store_shard_gf32_planar_avx2(
                        shards[s] + byte_off, p0, p1, p2, p3,
                        shard_slice_bytes, wire_is_planar, use_nt_stores);
                });
        }
    }

    // ------------------------------------------------------------------------
    // Tile Kernel 5: Multiplicity-2 Hasse High-Rate Hybrid Alg 5 + Hasse (B < 128)
    // ------------------------------------------------------------------------
    CHEETAH_NOINLINE_NOVEC
    void decode_hasse_hr_tile_coop(uint8_t* const* shards,
                                   const LocatorView& loc,
                                   DecodeMode mode,
                                   size_t byte_off,
                                   size_t shard_slice_bytes,
                                   size_t plane_bytes,
                                   uint8_t* slot_ws,
                                   size_t slot_cap,
                                   uint32_t tid,
                                   uint32_t team_size,
                                   SpinBarrier* bar) const noexcept {
        CheckedWorkspaceLayout lay(slot_ws, slot_cap);
        const DataSlotBuffers buf = layout_slot_ws(lay, plane_bytes, team_size);
        assert(!lay.overflow);

        const uint32_t B = loc.B_hasse;
        const int b_dim = static_cast<int>(std::countr_zero(B));
        const bool kappa_s = (b_dim & 1) != 0;
        const uint32_t num_blks = 256u / B;
        const size_t coset_sz = buf.coset_sz;

        uint8_t* h_main = buf.coset_pool;
        uint8_t* z_main = h_main + static_cast<size_t>(B) * coset_sz;
        uint8_t* work_coset = z_main + static_cast<size_t>(B) * coset_sz;
        uint8_t* deriv_mon_acc = buf.aux_a[0];

        // Load surviving active Hasse shards into hb0 (ftilde_h0) and hb1 (ftilde_h1)
        const uint32_t active_hasse_cnt = hasse_in_parity + hasse_in_data;
        bool has_surv_hasse = false;
        for (uint32_t pos = 0u; pos < active_hasse_cnt; ++pos) {
            if (loc.erased_hasse_flag[pos] == 0u) { has_surv_hasse = true; break; }
        }
        if (has_surv_hasse) {
            for (uint32_t pos = tid; pos < kCosetOrbits; pos += team_size) {
                const size_t po = static_cast<size_t>(pos) * plane_bytes;
                const int32_t s = hasse_to_shard(pos);
                if (s >= 0 && loc.erased_hasse_flag[pos] == 0u) {
                    load_shard_gf32_planar_avx2(buf.hb_lo[0] + po, buf.hb_hi[0] + po,
                                                buf.hb_lo[1] + po, buf.hb_hi[1] + po,
                                                shards[s] + byte_off, shard_slice_bytes, wire_is_planar);
                } else {
                    std::memset(buf.hb_lo[0] + po, 0, plane_bytes);
                    std::memset(buf.hb_hi[0] + po, 0, plane_bytes);
                    std::memset(buf.hb_lo[1] + po, 0, plane_bytes);
                    std::memset(buf.hb_hi[1] + po, 0, plane_bytes);
                }
            }
            team_sync(bar);
        }

        // Step 1: Accumulate shifted B-coset unweighted IFFTs into h_main AND F^(a2)/a2 into deriv_mon_acc!
        for (uint32_t lc = 0u; lc < B; ++lc) {
            zero_coset_coop(h_main + static_cast<size_t>(lc) * coset_sz, plane_bytes, tid, team_size, bar);
        }
        zero_coset_coop(deriv_mon_acc, plane_bytes, tid, team_size, bar);

        auto coset_has_active_surv_orb = [&](uint32_t c) noexcept -> bool {
            if (a2_vals[c] == 0u) return false;
            const uint32_t lin0 = (c - 1u) << 14;
            if (lin0 >= orb_par + orb_dat) return false;
            const uint32_t p_lim = std::min<uint32_t>(kCosetOrbits, (orb_par + orb_dat) - lin0);
            for (uint32_t p = 0u; p < p_lim; ++p) {
                if (!bitset_get(loc.erased_orb_bits, (c << 14) | p)) return true;
            }
            return false;
        };

        for (uint32_t blk = 0u; blk < num_blks; ++blk) {
            bool blk_nonzero = (blk == 0u && has_surv_hasse);
            for (uint32_t lc = 0u; lc < B && !blk_nonzero; ++lc) {
                const uint32_t c = blk * B + lc;
                if (c > 0u && coset_has_active_surv_orb(c)) blk_nonzero = true;
            }
            if (!blk_nonzero) continue;

            for (uint32_t lc = 0u; lc < B; ++lc) {
                const uint32_t c = blk * B + lc;
                uint8_t* dst = work_coset + static_cast<size_t>(lc) * coset_sz;
                if (c == 0u) {
                    if (has_surv_hasse) {
                        hasse_zero_padded_inverse_coop(buf.hb_lo[0], buf.hb_hi[0], dst, buf.v3b_tmp,
                                                       plane_bytes, buf.team_scratch, tid, team_size, bar);
                        // Fold (F^(0))'(x) directly into deriv_mon_acc before outer_a2_ifft clobbers dst!
                        for (uint32_t p = tid; p < 32768u; p += team_size) {
                            const size_t ke = static_cast<size_t>(2u * p) * plane_bytes;
                            gf8_xor_avx2(deriv_mon_acc + ke, dst + ke + plane_bytes, plane_bytes);
                        }
                        team_sync(bar);
                    } else {
                        zero_coset_coop(dst, plane_bytes, tid, team_size, bar);
                    }
                } else {
                    if (!coset_has_active_surv_orb(c)) {
                        zero_coset_coop(dst, plane_bytes, tid, team_size, bar);
                        continue;
                    }
                    const uint8_t a2 = a2_vals[c];
                    single_a2_inverse_coop(
                        dst, buf.ab_slab, a2, plane_bytes, point_evaluated,
                        buf.team_scratch, tid, team_size, bar,
                        [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                            if (bitset_get(loc.erased_orb_bits, (c << 14) | pos)) return false;
                            const int32_t s = orb_to_shard(c, pos);
                            if (s < 0) return false;
                            load_shard_gf32_planar_avx2(p0, p1, p2, p3, shards[s] + byte_off,
                                                        shard_slice_bytes, wire_is_planar);
                            return true;
                        });
                    const uint8_t a2_inv = gf256_inv(a2);
                    for (uint32_t k = tid; k < 65536u; k += team_size) {
                        const size_t ko = static_cast<size_t>(k) * plane_bytes;
                        if (a2_inv == 1u) gf8_xor_avx2(deriv_mon_acc + ko, dst + ko, plane_bytes);
                        else gf8_xor_scale_acc_avx2(deriv_mon_acc + ko, dst + ko, plane_bytes, a2_inv);
                    }
                    team_sync(bar);
                }
            }
            outer_a2_ifft_coop(work_coset, coset_sz, blk * B, B, plane_bytes,
                               buf.team_scratch, tid, team_size, bar);
            for (uint32_t lc = 0u; lc < B; ++lc) {
                xor_coset_coop(h_main + static_cast<size_t>(lc) * coset_sz,
                               work_coset + static_cast<size_t>(lc) * coset_sz,
                               plane_bytes, tid, team_size, bar);
            }
        }

        // ftilde_main_d1 -> hb5, ftilde_top_ev = ftilde_h1 ^ ftilde_main_d1 -> hb2!
        hasse_eval_poly_coop(deriv_mon_acc, buf.hb_lo[5], buf.hb_hi[5], buf.ab_slab, buf.v3b_tmp,
                             plane_bytes, buf.team_scratch, tid, team_size, bar);
        for (uint32_t pos = tid; pos < kCosetOrbits; pos += team_size) {
            const size_t po = static_cast<size_t>(pos) * plane_bytes;
            std::memcpy(buf.hb_lo[2] + po, buf.hb_lo[5] + po, plane_bytes);
            std::memcpy(buf.hb_hi[2] + po, buf.hb_hi[5] + po, plane_bytes);
            if (has_surv_hasse) {
                gf8_xor_avx2(buf.hb_lo[2] + po, buf.hb_lo[1] + po, plane_bytes);
                gf8_xor_avx2(buf.hb_hi[2] + po, buf.hb_hi[1] + po, plane_bytes);
            }
        }
        team_sync(bar);

        // Step 2: Evaluate h_main on Block 0 (Hasse h_eval_h0->hb3, h_eval_h1->hb4; orbits->h_main[1..B-1])
        uint8_t* hm_a_ptrs[2] = { buf.aux_a[0], buf.aux_a[1] };
        extract_outer_hasse_at_zero_coop(h_main, coset_sz, B, 1u, plane_bytes, hm_a_ptrs,
                                         tid, team_size, bar);
        hasse_eval_poly_coop(buf.aux_a[0], buf.hb_lo[3], buf.hb_hi[3], buf.ab_slab, buf.v3b_tmp,
                             plane_bytes, buf.team_scratch, tid, team_size, bar);
        // hm_d1 = hm_a0^[1] ^ hm_a1 into buf.aux_a[2]
        for (uint32_t k = tid; k < 65536u; k += team_size) {
            const size_t ko = static_cast<size_t>(k) * plane_bytes;
            uint8_t* dst = buf.aux_a[2] + ko;
            std::memcpy(dst, buf.aux_a[1] + ko, plane_bytes);
            if ((k & 1u) == 0u) {
                gf8_xor_avx2(dst, buf.aux_a[0] + ko + plane_bytes, plane_bytes);
            }
        }
        team_sync(bar);
        hasse_eval_poly_coop(buf.aux_a[2], buf.hb_lo[4], buf.hb_hi[4], buf.ab_slab, buf.v3b_tmp,
                             plane_bytes, buf.team_scratch, tid, team_size, bar);

        // If B > 1: copy h_main -> work_coset, run outer FFT on work_coset, emit GF(2^32) point-eval
        // h_eval_orb0[lc] directly into h_main[lc], and immediately invert weighted -> z_main[lc]!
        if (B > 1u) {
            for (uint32_t lc = 0u; lc < B; ++lc) {
                copy_coset_coop(work_coset + static_cast<size_t>(lc) * coset_sz,
                                h_main + static_cast<size_t>(lc) * coset_sz,
                                plane_bytes, tid, team_size, bar);
            }
            outer_a2_fft_coop(work_coset, coset_sz, 0u, B, plane_bytes,
                              buf.team_scratch, tid, team_size, bar);
            for (uint32_t lc = 1u; lc < B; ++lc) {
                uint8_t* hm_dst = h_main + static_cast<size_t>(lc) * coset_sz;
                uint8_t* ha0 = hm_dst;
                uint8_t* ha1 = ha0 + static_cast<size_t>(kCosetOrbits) * plane_bytes;
                uint8_t* hb0p = ha1 + static_cast<size_t>(kCosetOrbits) * plane_bytes;
                uint8_t* hb1p = hb0p + static_cast<size_t>(kCosetOrbits) * plane_bytes;
                single_a2_forward_coop(
                    work_coset + static_cast<size_t>(lc) * coset_sz, buf.ab_slab,
                    a2_vals[lc], plane_bytes, buf.team_scratch, tid, team_size, bar,
                    [](uint32_t) noexcept { return true; },
                    [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                        v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                        const size_t po = static_cast<size_t>(pos) * plane_bytes;
                        std::memcpy(ha0 + po, p0, plane_bytes);
                        std::memcpy(ha1 + po, p1, plane_bytes);
                        std::memcpy(hb0p + po, p2, plane_bytes);
                        std::memcpy(hb1p + po, p3, plane_bytes);
                    });

                const int16_t slot = loc.surv_coset_slot[lc];
                uint8_t* z_dst = z_main + static_cast<size_t>(lc) * coset_sz;
                if (slot < 0) {
                    zero_coset_coop(z_dst, plane_bytes, tid, team_size, bar);
                } else {
                    const uint32_t* lam_c = loc.lam_surv_blocks + static_cast<size_t>(slot) * kCosetOrbits;
                    single_a2_inverse_coop(
                        z_dst, buf.ab_slab, a2_vals[lc], plane_bytes, /*in_point_gf32=*/true,
                        buf.team_scratch, tid, team_size, bar,
                        [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                            if (bitset_get(loc.erased_orb_bits, (lc << 14) | pos)) return false;
                            const size_t po = static_cast<size_t>(pos) * plane_bytes;
                            gf32_mul_planar_const_avx2(p0, p1, p2, p3,
                                                       ha0 + po, ha1 + po, hb0p + po, hb1p + po,
                                                       plane_bytes, lam_c[pos], alpha, beta);
                            return true;
                        });
                }
            }
        }

        // Form z_h0 -> hb0, z_h1 -> hb1 on ALL non-erased Hasse positions (incl. shortened slots!)
        uint8_t* my_t = buf.team_scratch + static_cast<size_t>(tid) * kV4CThreadScratchRows * plane_bytes;
        uint8_t* t_lo = my_t;
        uint8_t* t_hi = t_lo + plane_bytes;
        uint8_t* s_lo = t_hi + plane_bytes;
        uint8_t* s_hi = s_lo + plane_bytes;
        for (uint32_t pos = tid; pos < kCosetOrbits; pos += team_size) {
            const size_t po = static_cast<size_t>(pos) * plane_bytes;
            if (loc.erased_hasse_flag[pos] != 0u) {
                std::memset(buf.hb_lo[0] + po, 0, plane_bytes);
                std::memset(buf.hb_hi[0] + po, 0, plane_bytes);
                std::memset(buf.hb_lo[1] + po, 0, plane_bytes);
                std::memset(buf.hb_hi[1] + po, 0, plane_bytes);
            } else {
                const TowerTwiddle tw0 = make_tower_twiddle(loc.lam_h0[pos], alpha);
                const TowerTwiddle tw1 = make_tower_twiddle(loc.lam_h1[pos], alpha);
                tower_mul_planar_const_avx2(buf.hb_lo[0] + po, buf.hb_hi[0] + po,
                                            buf.hb_lo[3] + po, buf.hb_hi[3] + po, plane_bytes, tw0);
                std::memcpy(s_lo, buf.hb_lo[4] + po, plane_bytes);
                std::memcpy(s_hi, buf.hb_hi[4] + po, plane_bytes);
                gf8_xor_avx2(s_lo, buf.hb_lo[2] + po, plane_bytes);
                gf8_xor_avx2(s_hi, buf.hb_hi[2] + po, plane_bytes);
                tower_mul_planar_const_avx2(buf.hb_lo[1] + po, buf.hb_hi[1] + po, s_lo, s_hi, plane_bytes, tw0);
                tower_mul_planar_const_avx2(t_lo, t_hi, buf.hb_lo[3] + po, buf.hb_hi[3] + po, plane_bytes, tw1);
                gf8_xor_avx2(buf.hb_lo[1] + po, t_lo, plane_bytes);
                gf8_xor_avx2(buf.hb_hi[1] + po, t_hi, plane_bytes);
            }
        }
        team_sync(bar);

        hasse_zero_padded_inverse_coop(buf.hb_lo[0], buf.hb_hi[0], z_main, buf.v3b_tmp,
                                       plane_bytes, buf.team_scratch, tid, team_size, bar);
        outer_a2_ifft_coop(z_main, coset_sz, 0u, B, plane_bytes,
                           buf.team_scratch, tid, team_size, bar);

        // Extract Z_A[0..max_ord] into buf.aux_a[0..max_ord] and compute z_top_mon!
        const bool need_hasse_rec = has_requested_hasse(loc, mode);
        const uint32_t max_ord = need_hasse_rec ? 3u : 1u;
        extract_outer_hasse_at_zero_coop(z_main, coset_sz, B, max_ord, plane_bytes, buf.aux_a,
                                         tid, team_size, bar);
        for (uint32_t k = tid; k < 65536u; k += team_size) {
            const size_t ko = static_cast<size_t>(k) * plane_bytes;
            uint8_t* dst = work_coset + ko;
            std::memcpy(dst, buf.aux_a[1] + ko, plane_bytes);
            if ((k & 1u) == 0u) {
                gf8_xor_avx2(dst, buf.aux_a[0] + ko + plane_bytes, plane_bytes);
            }
        }
        team_sync(bar);
        hasse_eval_poly_coop(work_coset, buf.hb_lo[5], buf.hb_hi[5], buf.ab_slab, buf.v3b_tmp,
                             plane_bytes, buf.team_scratch, tid, team_size, bar);
        for (uint32_t pos = tid; pos < kCosetOrbits; pos += team_size) {
            const size_t po = static_cast<size_t>(pos) * plane_bytes;
            gf8_xor_avx2(buf.hb_lo[5] + po, buf.hb_lo[1] + po, plane_bytes);
            gf8_xor_avx2(buf.hb_hi[5] + po, buf.hb_hi[1] + po, plane_bytes);
        }
        team_sync(bar);
        hasse_top_inverse_coop(buf.hb_lo[5], buf.hb_hi[5], buf.top_mon, buf.v3b_tmp,
                               plane_bytes, buf.team_scratch, tid, team_size, bar);

        // Step 3a: Erased orbits in blocks blk >= 1: P(x_e) = (Z_main(x_e)/s_b(shift) ^ Z_top(x_e)) / Lambda'(x_e)
        uint8_t dirty_bits[2048];
        uint8_t inner_need[128];
        for (uint32_t blk = 1u; blk < num_blks; ++blk) {
            bool blk_dirty = false;
            for (uint32_t lc = 0u; lc < B; ++lc) {
                if (coset_has_requested_dirty(loc, blk * B + lc, mode)) { blk_dirty = true; break; }
            }
            if (!blk_dirty) continue;

            const uint8_t s_blk = ctx_a2.eval_s(b_dim, a2_vals[blk * B]);  // a_0 == 0!
            const uint8_t inv_s = gf256_inv(s_blk);
            for (uint32_t lc = 0u; lc < B; ++lc) {
                uint8_t* dst = work_coset + static_cast<size_t>(lc) * coset_sz;
                const uint8_t* src = z_main + static_cast<size_t>(lc) * coset_sz;
                for (uint32_t k = tid; k < 65536u; k += team_size) {
                    const size_t ko = static_cast<size_t>(k) * plane_bytes;
                    if (inv_s == 1u) std::memcpy(dst + ko, src + ko, plane_bytes);
                    else gf8_scale_avx2(dst + ko, src + ko, plane_bytes, inv_s);
                    if (lc == 0u && k < 32768u) {
                        gf8_xor_avx2(dst + ko, buf.top_mon + ko, plane_bytes);
                    }
                }
            }
            team_sync(bar);
            outer_a2_fft_coop(work_coset, coset_sz, blk * B, B, plane_bytes,
                              buf.team_scratch, tid, team_size, bar);

            for (uint32_t lc = 0u; lc < B; ++lc) {
                const uint32_t c = blk * B + lc;
                if (!build_coset_dirty_filter(loc, c, mode, dirty_bits, inner_need)) continue;
                single_a2_forward_coop(
                    work_coset + static_cast<size_t>(lc) * coset_sz, buf.ab_slab,
                    a2_vals[c], plane_bytes, buf.team_scratch, tid, team_size, bar,
                    [&](uint32_t m1) { return inner_need[m1] != 0u; },
                    [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                        if (!bitset_get(dirty_bits, pos)) return;
                        const uint32_t di = find_dirty_idx(loc, c, pos);
                        const uint32_t s = loc.dirty_orb_shard[di];
                        v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                        gf32_mul_planar_const_avx2(p0, p1, p2, p3, p0, p1, p2, p3,
                                                   plane_bytes, loc.dirty_orb_inv_der[di], alpha, beta);
                        if (!point_evaluated) {
                            v4b_point_to_rem_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                        }
                        store_shard_gf32_planar_avx2(
                            shards[s] + byte_off, p0, p1, p2, p3,
                            shard_slice_bytes, wire_is_planar, use_nt_stores);
                    });
            }
        }

        // Step 3b: Erased orbits in Block 0 (cosets 1..B-1): P(x_e) = (Z_main'(x_e) ^ Z_top(x_e)) / Lambda'(x_e) ^ h_main(x_e)
        bool blk0_dirty = false;
        for (uint32_t lc = 1u; lc < B; ++lc) {
            if (coset_has_requested_dirty(loc, lc, mode)) { blk0_dirty = true; break; }
        }
        if (blk0_dirty) {
            outer_a2_formal_deriv_inplace_coop(z_main, coset_sz, B, plane_bytes, buf.top_mon,
                                               buf.team_scratch, tid, team_size, bar);
            outer_a2_fft_coop(z_main, coset_sz, 0u, B, plane_bytes,
                              buf.team_scratch, tid, team_size, bar);
            for (uint32_t lc = 1u; lc < B; ++lc) {
                if (!build_coset_dirty_filter(loc, lc, mode, dirty_bits, inner_need)) continue;
                const uint8_t* hm_src = h_main + static_cast<size_t>(lc) * coset_sz;
                const uint8_t* ha0 = hm_src;
                const uint8_t* ha1 = ha0 + static_cast<size_t>(kCosetOrbits) * plane_bytes;
                const uint8_t* hb0p = ha1 + static_cast<size_t>(kCosetOrbits) * plane_bytes;
                const uint8_t* hb1p = hb0p + static_cast<size_t>(kCosetOrbits) * plane_bytes;
                single_a2_forward_coop(
                    z_main + static_cast<size_t>(lc) * coset_sz, buf.ab_slab,
                    a2_vals[lc], plane_bytes, buf.team_scratch, tid, team_size, bar,
                    [&](uint32_t m1) { return inner_need[m1] != 0u; },
                    [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                        if (!bitset_get(dirty_bits, pos)) return;
                        const uint32_t di = find_dirty_idx(loc, lc, pos);
                        const uint32_t s = loc.dirty_orb_shard[di];
                        const size_t po = static_cast<size_t>(pos) * plane_bytes;
                        v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                        gf32_mul_planar_const_avx2(p0, p1, p2, p3, p0, p1, p2, p3,
                                                   plane_bytes, loc.dirty_orb_inv_der[di], alpha, beta);
                        gf8_xor_avx2(p0, ha0 + po, plane_bytes);
                        gf8_xor_avx2(p1, ha1 + po, plane_bytes);
                        gf8_xor_avx2(p2, hb0p + po, plane_bytes);
                        gf8_xor_avx2(p3, hb1p + po, plane_bytes);
                        if (!point_evaluated) {
                            v4b_point_to_rem_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                        }
                        store_shard_gf32_planar_avx2(
                            shards[s] + byte_off, p0, p1, p2, p3,
                            shard_slice_bytes, wire_is_planar, use_nt_stores);
                    });
            }
        }

        // Step 3c: Erased Hasse shards on H_pts (exact kappa_s = b_dim & 1, kappa_24 == 0!)
        if (need_hasse_rec) {
            // d2_mon = Z_A[0]^[2] ^ Z_A[1]^[1] ^ Z_A[2] ^ z_top^[1] ^ (kappa_s ? z_top : 0)
            for (uint32_t k = tid; k < 65536u; k += team_size) {
                const size_t ko = static_cast<size_t>(k) * plane_bytes;
                uint8_t* dst = work_coset + ko;
                std::memcpy(dst, buf.aux_a[2] + ko, plane_bytes);
                if ((k & 2u) == 0u) gf8_xor_avx2(dst, buf.aux_a[0] + ko + 2u * plane_bytes, plane_bytes);
                if ((k & 1u) == 0u) gf8_xor_avx2(dst, buf.aux_a[1] + ko + plane_bytes, plane_bytes);
                if (k < 32768u) {
                    if ((k & 1u) == 0u) gf8_xor_avx2(dst, buf.top_mon + ko + plane_bytes, plane_bytes);
                    if (kappa_s) gf8_xor_avx2(dst, buf.top_mon + ko, plane_bytes);
                }
            }
            team_sync(bar);
            hasse_eval_poly_coop(work_coset, buf.hb_lo[0], buf.hb_hi[0], buf.ab_slab, buf.v3b_tmp,
                                 plane_bytes, buf.team_scratch, tid, team_size, bar);

            // d3_mon = Z_A[0]^[3] ^ Z_A[1]^[2] ^ Z_A[2]^[1] ^ Z_A[3] ^ z_top^[2] ^ (kappa_s ? z_top^[1] : 0)
            for (uint32_t k = tid; k < 65536u; k += team_size) {
                const size_t ko = static_cast<size_t>(k) * plane_bytes;
                uint8_t* dst = work_coset + ko;
                std::memcpy(dst, buf.aux_a[3] + ko, plane_bytes);
                if ((k & 3u) == 0u) gf8_xor_avx2(dst, buf.aux_a[0] + ko + 3u * plane_bytes, plane_bytes);
                if ((k & 2u) == 0u) gf8_xor_avx2(dst, buf.aux_a[1] + ko + 2u * plane_bytes, plane_bytes);
                if ((k & 1u) == 0u) gf8_xor_avx2(dst, buf.aux_a[2] + ko + plane_bytes, plane_bytes);
                if (k < 32768u) {
                    if ((k & 2u) == 0u) gf8_xor_avx2(dst, buf.top_mon + ko + 2u * plane_bytes, plane_bytes);
                    if (kappa_s && (k & 1u) == 0u) gf8_xor_avx2(dst, buf.top_mon + ko + plane_bytes, plane_bytes);
                }
            }
            team_sync(bar);
            hasse_eval_poly_coop(work_coset, buf.hb_lo[1], buf.hb_hi[1], buf.ab_slab, buf.v3b_tmp,
                                 plane_bytes, buf.team_scratch, tid, team_size, bar);

            uint8_t* q1_lo = my_t;
            uint8_t* q1_hi = q1_lo + plane_bytes;
            uint8_t* q2_lo = q1_hi + plane_bytes;
            uint8_t* q2_hi = q2_lo + plane_bytes;
            uint8_t* w_lo = q2_hi + plane_bytes;
            uint8_t* w_hi = w_lo + plane_bytes;
            uint8_t* p0_lo = w_hi + plane_bytes;
            uint8_t* p0_hi = p0_lo + plane_bytes;

            for (uint32_t di = tid; di < loc.num_dirty_hasse; di += team_size) {
                const uint32_t s = loc.dirty_hasse_shard[di];
                if (mode == DecodeMode::RecoverDataOnly && s >= K) continue;
                const uint32_t pos = loc.dirty_hasse_pos[di];
                const size_t po = static_cast<size_t>(pos) * plane_bytes;
                const TowerTwiddle tw_l2 = make_tower_twiddle(loc.lam_h2[pos], alpha);
                const TowerTwiddle tw_l3 = make_tower_twiddle(loc.lam_h3[pos], alpha);
                const TowerTwiddle tw_inv = make_tower_twiddle(loc.dirty_hasse_inv_l2[di], alpha);

                // q1 = z2_ev ^ mul2(hb, l2)
                tower_mul_planar_const_avx2(q1_lo, q1_hi, buf.hb_lo[3] + po, buf.hb_hi[3] + po, plane_bytes, tw_l2);
                gf8_xor_avx2(q1_lo, buf.hb_lo[0] + po, plane_bytes);
                gf8_xor_avx2(q1_hi, buf.hb_hi[0] + po, plane_bytes);

                // q2_v = z3_ev ^ (kappa_s ? q1 : 0) ^ mul2(hb, l3) ^ mul2(hb_d ^ ftilde_top_ev, l2)
                std::memcpy(q2_lo, buf.hb_lo[1] + po, plane_bytes);
                std::memcpy(q2_hi, buf.hb_hi[1] + po, plane_bytes);
                if (kappa_s) {
                    gf8_xor_avx2(q2_lo, q1_lo, plane_bytes);
                    gf8_xor_avx2(q2_hi, q1_hi, plane_bytes);
                }
                tower_mul_planar_const_avx2(w_lo, w_hi, buf.hb_lo[3] + po, buf.hb_hi[3] + po, plane_bytes, tw_l3);
                gf8_xor_avx2(q2_lo, w_lo, plane_bytes);
                gf8_xor_avx2(q2_hi, w_hi, plane_bytes);

                std::memcpy(w_lo, buf.hb_lo[4] + po, plane_bytes);
                std::memcpy(w_hi, buf.hb_hi[4] + po, plane_bytes);
                gf8_xor_avx2(w_lo, buf.hb_lo[2] + po, plane_bytes);
                gf8_xor_avx2(w_hi, buf.hb_hi[2] + po, plane_bytes);
                tower_mul_planar_const_avx2(w_lo, w_hi, w_lo, w_hi, plane_bytes, tw_l2);
                gf8_xor_avx2(q2_lo, w_lo, plane_bytes);
                gf8_xor_avx2(q2_hi, w_hi, plane_bytes);

                // p0 = mul2(q1, inv_l2), p1 = mul2(q2_v ^ mul2(p0, l3), inv_l2)
                tower_mul_planar_const_avx2(p0_lo, p0_hi, q1_lo, q1_hi, plane_bytes, tw_inv);
                tower_mul_planar_const_avx2(w_lo, w_hi, p0_lo, p0_hi, plane_bytes, tw_l3);
                gf8_xor_avx2(q2_lo, w_lo, plane_bytes);
                gf8_xor_avx2(q2_hi, w_hi, plane_bytes);
                tower_mul_planar_const_avx2(w_lo, w_hi, q2_lo, q2_hi, plane_bytes, tw_inv);

                store_shard_gf32_planar_avx2(shards[s] + byte_off, p0_lo, p0_hi, w_lo, w_hi,
                                             shard_slice_bytes, wire_is_planar, use_nt_stores);
            }
            team_sync(bar);
        }
    }

    // ------------------------------------------------------------------------
    // Tile Kernel 6: Multiplicity-2 Hasse Full-Parent Hybrid Decoder (B >= 128)
    // ------------------------------------------------------------------------
    CHEETAH_NOINLINE_NOVEC
    void decode_hasse_full_tile_coop(uint8_t* const* shards,
                                     const LocatorView& loc,
                                     DecodeMode mode,
                                     size_t byte_off,
                                     size_t shard_slice_bytes,
                                     size_t plane_bytes,
                                     uint8_t* slot_ws,
                                     size_t slot_cap,
                                     uint32_t tid,
                                     uint32_t team_size,
                                     SpinBarrier* bar) const noexcept {
        CheckedWorkspaceLayout lay(slot_ws, slot_cap);
        const DataSlotBuffers buf = layout_slot_ws(lay, plane_bytes, team_size);
        assert(!lay.overflow);
        assert(buf.pool_cosets >= 257u);

        const size_t coset_sz = buf.coset_sz;
        uint8_t* q_coeffs = buf.coset_pool;
        uint8_t* work_coset = buf.coset_pool + static_cast<size_t>(256u) * coset_sz;

        // Step 1a: Coset 0 weighted Hasse -> hb0 (phat_h0), hb1 (phat_h1)
        const uint32_t active_hasse_cnt = hasse_in_parity + hasse_in_data;
        bool has_surv_hasse = false;
        for (uint32_t pos = 0u; pos < active_hasse_cnt; ++pos) {
            if (loc.erased_hasse_flag[pos] == 0u) { has_surv_hasse = true; break; }
        }
        uint8_t* my_t = buf.team_scratch + static_cast<size_t>(tid) * kV4CThreadScratchRows * plane_bytes;
        uint8_t* t0 = my_t;
        uint8_t* t1 = t0 + plane_bytes;
        uint8_t* t2 = t1 + plane_bytes;
        uint8_t* t3 = t2 + plane_bytes;
        uint8_t* w0 = t3 + plane_bytes;
        uint8_t* w1 = w0 + plane_bytes;

        if (has_surv_hasse) {
            for (uint32_t pos = tid; pos < kCosetOrbits; pos += team_size) {
                const size_t po = static_cast<size_t>(pos) * plane_bytes;
                const int32_t s = hasse_to_shard(pos);
                if (s >= 0 && loc.erased_hasse_flag[pos] == 0u) {
                    load_shard_gf32_planar_avx2(t0, t1, t2, t3, shards[s] + byte_off,
                                                shard_slice_bytes, wire_is_planar);
                    const TowerTwiddle tw0 = make_tower_twiddle(loc.lam_h0[pos], alpha);
                    const TowerTwiddle tw1 = make_tower_twiddle(loc.lam_h1[pos], alpha);
                    tower_mul_planar_const_avx2(buf.hb_lo[0] + po, buf.hb_hi[0] + po, t0, t1, plane_bytes, tw0);
                    tower_mul_planar_const_avx2(buf.hb_lo[1] + po, buf.hb_hi[1] + po, t2, t3, plane_bytes, tw0);
                    tower_mul_planar_const_avx2(w0, w1, t0, t1, plane_bytes, tw1);
                    gf8_xor_avx2(buf.hb_lo[1] + po, w0, plane_bytes);
                    gf8_xor_avx2(buf.hb_hi[1] + po, w1, plane_bytes);
                } else {
                    std::memset(buf.hb_lo[0] + po, 0, plane_bytes);
                    std::memset(buf.hb_hi[0] + po, 0, plane_bytes);
                    std::memset(buf.hb_lo[1] + po, 0, plane_bytes);
                    std::memset(buf.hb_hi[1] + po, 0, plane_bytes);
                }
            }
            team_sync(bar);
            hasse_zero_padded_inverse_coop(buf.hb_lo[0], buf.hb_hi[0], q_coeffs, buf.v3b_tmp,
                                           plane_bytes, buf.team_scratch, tid, team_size, bar);
        } else {
            zero_coset_coop(q_coeffs, plane_bytes, tid, team_size, bar);
        }

        // Step 1b: Nonzero cosets c = 1..255 weighted inverse
        for (uint32_t c = 1u; c < 256u; ++c) {
            uint8_t* dst = q_coeffs + static_cast<size_t>(c) * coset_sz;
            const int16_t slot = loc.surv_coset_slot[c];
            const uint32_t lin0 = (c - 1u) << 14;
            bool has_active_surv = (slot >= 0 && lin0 < orb_par + orb_dat);
            if (has_active_surv) {
                has_active_surv = false;
                const uint32_t p_lim = std::min<uint32_t>(kCosetOrbits, (orb_par + orb_dat) - lin0);
                for (uint32_t p = 0u; p < p_lim; ++p) {
                    if (!bitset_get(loc.erased_orb_bits, (c << 14) | p)) { has_active_surv = true; break; }
                }
            }
            if (!has_active_surv) {
                zero_coset_coop(dst, plane_bytes, tid, team_size, bar);
                continue;
            }
            const uint32_t* lam_c = loc.lam_surv_blocks + static_cast<size_t>(slot) * kCosetOrbits;
            single_a2_inverse_coop(
                dst, buf.ab_slab, a2_vals[c], plane_bytes, /*in_point_gf32=*/true,
                buf.team_scratch, tid, team_size, bar,
                [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                    if (bitset_get(loc.erased_orb_bits, (c << 14) | pos)) return false;
                    const int32_t s = orb_to_shard(c, pos);
                    if (s < 0) return false;
                    load_shard_gf32_planar_avx2(p0, p1, p2, p3, shards[s] + byte_off,
                                                shard_slice_bytes, wire_is_planar);
                    if (!point_evaluated) {
                        v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                    }
                    gf32_mul_planar_const_avx2(p0, p1, p2, p3, p0, p1, p2, p3,
                                               plane_bytes, lam_c[pos], alpha, beta);
                    return true;
                });
        }
        outer_a2_ifft_coop(q_coeffs, coset_sz, 0u, 256u, plane_bytes,
                           buf.team_scratch, tid, team_size, bar);

        // Step 2: Extract Q_k^[0..max_ord](0) -> aux_a[0..max_ord] & evaluate P_hat_main'(z)
        const bool need_hasse_rec = has_requested_hasse(loc, mode);
        const uint32_t max_ord = need_hasse_rec ? 3u : 1u;
        extract_outer_hasse_at_zero_coop(q_coeffs, coset_sz, 256u, max_ord, plane_bytes, buf.aux_a,
                                         tid, team_size, bar);
        for (uint32_t k = tid; k < 65536u; k += team_size) {
            const size_t ko = static_cast<size_t>(k) * plane_bytes;
            uint8_t* dst = work_coset + ko;
            std::memcpy(dst, buf.aux_a[1] + ko, plane_bytes);
            if ((k & 1u) == 0u) gf8_xor_avx2(dst, buf.aux_a[0] + ko + plane_bytes, plane_bytes);
        }
        team_sync(bar);
        hasse_eval_poly_coop(work_coset, buf.hb_lo[5], buf.hb_hi[5], buf.ab_slab, buf.v3b_tmp,
                             plane_bytes, buf.team_scratch, tid, team_size, bar);

        // Step 3: P_hat_top(z) = phat_h1 ^ main_h1_ev -> buf.top_mon (deg < 32768)
        for (uint32_t pos = tid; pos < kCosetOrbits; pos += team_size) {
            const size_t po = static_cast<size_t>(pos) * plane_bytes;
            if (has_surv_hasse) {
                gf8_xor_avx2(buf.hb_lo[5] + po, buf.hb_lo[1] + po, plane_bytes);
                gf8_xor_avx2(buf.hb_hi[5] + po, buf.hb_hi[1] + po, plane_bytes);
            }
        }
        team_sync(bar);
        hasse_top_inverse_coop(buf.hb_lo[5], buf.hb_hi[5], buf.top_mon, buf.v3b_tmp,
                               plane_bytes, buf.team_scratch, tid, team_size, bar);

        // Step 4: Recover erased ORBIT shards (in-place formal deriv + top_mon + outer FFT!)
        bool any_dirty_orb = false;
        for (uint32_t c = 1u; c < 256u; ++c) {
            if (coset_has_requested_dirty(loc, c, mode)) { any_dirty_orb = true; break; }
        }
        if (any_dirty_orb) {
            outer_a2_formal_deriv_inplace_coop(q_coeffs, coset_sz, 256u, plane_bytes, buf.top_mon,
                                               buf.team_scratch, tid, team_size, bar);
            outer_a2_fft_coop(q_coeffs, coset_sz, 0u, 256u, plane_bytes,
                              buf.team_scratch, tid, team_size, bar);
            uint8_t dirty_bits[2048];
            uint8_t inner_need[128];
            for (uint32_t c = 1u; c < 256u; ++c) {
                if (!build_coset_dirty_filter(loc, c, mode, dirty_bits, inner_need)) continue;
                single_a2_forward_coop(
                    q_coeffs + static_cast<size_t>(c) * coset_sz, buf.ab_slab,
                    a2_vals[c], plane_bytes, buf.team_scratch, tid, team_size, bar,
                    [&](uint32_t m1) { return inner_need[m1] != 0u; },
                    [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                        if (!bitset_get(dirty_bits, pos)) return;
                        const uint32_t di = find_dirty_idx(loc, c, pos);
                        const uint32_t s = loc.dirty_orb_shard[di];
                        v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                        gf32_mul_planar_const_avx2(p0, p1, p2, p3, p0, p1, p2, p3,
                                                   plane_bytes, loc.dirty_orb_inv_der[di], alpha, beta);
                        if (!point_evaluated) {
                            v4b_point_to_rem_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                        }
                        store_shard_gf32_planar_avx2(
                            shards[s] + byte_off, p0, p1, p2, p3,
                            shard_slice_bytes, wire_is_planar, use_nt_stores);
                    });
            }
        }

        // Step 5: Recover erased HASSE shards (exact 2nd & 3rd Hasse derivatives, kappa_24 == 0!)
        if (need_hasse_rec) {
            for (uint32_t k = tid; k < 65536u; k += team_size) {
                const size_t ko = static_cast<size_t>(k) * plane_bytes;
                uint8_t* dst = work_coset + ko;
                std::memcpy(dst, buf.aux_a[2] + ko, plane_bytes);
                if ((k & 2u) == 0u) gf8_xor_avx2(dst, buf.aux_a[0] + ko + 2u * plane_bytes, plane_bytes);
                if ((k & 1u) == 0u) gf8_xor_avx2(dst, buf.aux_a[1] + ko + plane_bytes, plane_bytes);
                if (k < 32768u && (k & 1u) == 0u) {
                    gf8_xor_avx2(dst, buf.top_mon + ko + plane_bytes, plane_bytes);
                }
            }
            team_sync(bar);
            hasse_eval_poly_coop(work_coset, buf.hb_lo[0], buf.hb_hi[0], buf.ab_slab, buf.v3b_tmp,
                                 plane_bytes, buf.team_scratch, tid, team_size, bar);

            for (uint32_t k = tid; k < 65536u; k += team_size) {
                const size_t ko = static_cast<size_t>(k) * plane_bytes;
                uint8_t* dst = work_coset + ko;
                std::memcpy(dst, buf.aux_a[3] + ko, plane_bytes);
                if ((k & 3u) == 0u) gf8_xor_avx2(dst, buf.aux_a[0] + ko + 3u * plane_bytes, plane_bytes);
                if ((k & 2u) == 0u) gf8_xor_avx2(dst, buf.aux_a[1] + ko + 2u * plane_bytes, plane_bytes);
                if ((k & 1u) == 0u) gf8_xor_avx2(dst, buf.aux_a[2] + ko + plane_bytes, plane_bytes);
                if (k < 32768u && (k & 2u) == 0u) {
                    gf8_xor_avx2(dst, buf.top_mon + ko + 2u * plane_bytes, plane_bytes);
                }
            }
            team_sync(bar);
            hasse_eval_poly_coop(work_coset, buf.hb_lo[1], buf.hb_hi[1], buf.ab_slab, buf.v3b_tmp,
                                 plane_bytes, buf.team_scratch, tid, team_size, bar);

            for (uint32_t di = tid; di < loc.num_dirty_hasse; di += team_size) {
                const uint32_t s = loc.dirty_hasse_shard[di];
                if (mode == DecodeMode::RecoverDataOnly && s >= K) continue;
                const uint32_t pos = loc.dirty_hasse_pos[di];
                const size_t po = static_cast<size_t>(pos) * plane_bytes;
                const TowerTwiddle tw_inv = make_tower_twiddle(loc.dirty_hasse_inv_l2[di], alpha);
                const TowerTwiddle tw_l3 = make_tower_twiddle(loc.lam_h3[pos], alpha);

                tower_mul_planar_const_avx2(t0, t1, buf.hb_lo[0] + po, buf.hb_hi[0] + po, plane_bytes, tw_inv);
                tower_mul_planar_const_avx2(w0, w1, t0, t1, plane_bytes, tw_l3);
                gf8_xor_avx2(w0, buf.hb_lo[1] + po, plane_bytes);
                gf8_xor_avx2(w1, buf.hb_hi[1] + po, plane_bytes);
                tower_mul_planar_const_avx2(t2, t3, w0, w1, plane_bytes, tw_inv);
                store_shard_gf32_planar_avx2(shards[s] + byte_off, t0, t1, t2, t3,
                                             shard_slice_bytes, wire_is_planar, use_nt_stores);
            }
            team_sync(bar);
        }
    }

    // ------------------------------------------------------------------------
    // Multi-Threaded Tile Dispatchers (SingleThread / Hybrid2DCCD / Butterfly)
    // ------------------------------------------------------------------------
    template <typename RunTileFn>
    CodecStatus dispatch_tiles(size_t shard_bytes,
                               CodecWorkspace& workspace,
                               PinnedThreadPool* pool,
                               ParallelStrategy strat,
                               RunTileFn&& run_tile) const noexcept {
        const size_t fb_off = encode_fallback_ws_bytes();
        const size_t loc_sz = align64_sz(locator_ws_bytes());
        const size_t base_off = fb_off + loc_sz;
        uint8_t* base_ws = workspace.data() + base_off;
        const size_t avail_ws = workspace.capacity_bytes() - base_off;

        auto run_single = [&]() noexcept {
            size_t p_tile = choose_plane_tile(shard_bytes, 1u);
            while (p_tile > 32u && slot_ws_bytes(p_tile, 1u) > avail_ws) {
                p_tile = shrink_plane_tile_32(p_tile);
            }
            const size_t s_cap = slot_ws_bytes(p_tile, 1u);
            const size_t tile_b = 4u * p_tile;
            for (size_t off = 0u; off < shard_bytes; off += tile_b) {
                const size_t sl = std::min(tile_b, shard_bytes - off);
                const size_t pb = ((sl + 127u) / 128u) * 32u;
                run_tile(off, sl, pb, base_ws, s_cap, 0u, 1u, nullptr);
            }
            if (use_nt_stores) sfence();
        };

        const bool use_pool = (pool != nullptr && pool->num_threads() > 1u &&
                               strat != ParallelStrategy::SingleThread);
        if (!use_pool) {
            run_single();
            return CodecStatus::Ok;
        }

        const size_t num_128_stripes = ceil_div_sz(shard_bytes, 128u);
        if ((strat == ParallelStrategy::Hybrid2DCCD || strat == ParallelStrategy::ShardChunkParallel) &&
            num_128_stripes >= 2u) {
            const uint32_t n_ccds = pool->num_active_ccds();
            const uint32_t max_team = max_pool_ccd_team(*pool);
            if (n_ccds >= 2u) {
                size_t p_tile = choose_plane_tile(shard_bytes, n_ccds);
                size_t s_sz = align64_sz(slot_ws_bytes(p_tile, max_team));
                while (p_tile > 32u) {
                    size_t tot = 0u;
                    if (checked_mul_sz(static_cast<size_t>(n_ccds), s_sz, tot) && tot <= avail_ws) break;
                    p_tile = shrink_plane_tile_32(p_tile);
                    s_sz = align64_sz(slot_ws_bytes(p_tile, max_team));
                }
                size_t tot = 0u;
                if (checked_mul_sz(static_cast<size_t>(n_ccds), s_sz, tot) && tot <= avail_ws) {
                    const size_t tile_b = 4u * p_tile;
                    pool->dispatch_2d_ccd_hybrid(num_128_stripes, [&](const ThreadContext& ctx,
                                                                      size_t sb_str, size_t se_str) {
                        uint8_t* ccd_ws = base_ws + static_cast<size_t>(ctx.ccd_index) * s_sz;
                        const size_t sb = sb_str * 128u;
                        const size_t se = std::min(shard_bytes, se_str * 128u);
                        for (size_t off = sb; off < se; off += tile_b) {
                            const size_t sl = std::min(tile_b, se - off);
                            const size_t pb = ((sl + 127u) / 128u) * 32u;
                            run_tile(off, sl, pb, ccd_ws, s_sz,
                                     ctx.local_tid, ctx.ccd_team_size, ctx.ccd_barrier);
                        }
                        if (use_nt_stores) sfence();
                    });
                    return CodecStatus::Ok;
                }
            }
        }

        // ButterflyParallel cooperative fallback (1 shared slot across all threads!)
        {
            const uint32_t team_sz = pool->num_threads();
            size_t p_tile = choose_plane_tile(shard_bytes, 1u);
            while (p_tile > 32u && slot_ws_bytes(p_tile, team_sz) > avail_ws) {
                p_tile = shrink_plane_tile_32(p_tile);
            }
            const size_t s_cap = slot_ws_bytes(p_tile, team_sz);
            if (s_cap > avail_ws) {
                run_single();
                return CodecStatus::Ok;
            }
            const size_t tile_b = 4u * p_tile;
            pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
                for (size_t off = 0u; off < shard_bytes; off += tile_b) {
                    const size_t sl = std::min(tile_b, shard_bytes - off);
                    const size_t pb = ((sl + 127u) / 128u) * 32u;
                    run_tile(off, sl, pb, base_ws, s_cap,
                             ctx.global_tid, ctx.num_threads, ctx.global_barrier);
                }
                if (use_nt_stores) sfence();
            });
        }
        return CodecStatus::Ok;
    }

    CHEETAH_NOINLINE_NOVEC
    CodecStatus dispatch_direct_encode(const uint8_t* const* data_shards,
                                       uint8_t* const* parity_shards,
                                       size_t shard_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool,
                                       ParallelStrategy strat,
                                       const uint8_t* parity_write_mask) const noexcept {
        return dispatch_tiles(shard_bytes, workspace, pool, strat,
                              [&](size_t byte_off, size_t slice_b, size_t pb,
                                  uint8_t* slot_ws, size_t slot_cap,
                                  uint32_t tid, uint32_t team_sz, SpinBarrier* bar) {
                                  encode_direct_tile_coop(data_shards, parity_shards, byte_off, slice_b, pb,
                                                          slot_ws, slot_cap, tid, team_sz, bar,
                                                          parity_write_mask);
                              });
    }

    CHEETAH_NOINLINE_NOVEC
    CodecStatus dispatch_decode(uint8_t* const* shards,
                                const uint8_t* erased_mask,
                                const LocatorView& loc,
                                DecodeMode mode,
                                uint32_t erased_cnt,
                                uint32_t erased_data_cnt,
                                size_t shard_bytes,
                                CodecWorkspace& workspace,
                                PinnedThreadPool* pool,
                                ParallelStrategy strat) const noexcept {
        return dispatch_tiles(shard_bytes, workspace, pool, strat,
                              [&](size_t byte_off, size_t slice_b, size_t pb,
                                  uint8_t* slot_ws, size_t slot_cap,
                                  uint32_t tid, uint32_t team_sz, SpinBarrier* bar) {
                                  if (use_hasse) {
                                      if (loc.run_full_parent_hasse) {
                                          decode_hasse_full_tile_coop(shards, loc, mode, byte_off, slice_b, pb,
                                                                      slot_ws, slot_cap, tid, team_sz, bar);
                                      } else {
                                          decode_hasse_hr_tile_coop(shards, loc, mode, byte_off, slice_b, pb,
                                                                    slot_ws, slot_cap, tid, team_sz, bar);
                                      }
                                  } else if (profile == Regime2ARateProfile::HighRate) {
                                      decode_zero_hasse_high_tile_coop(shards, erased_mask, loc, mode,
                                                                       erased_cnt, erased_data_cnt,
                                                                       byte_off, slice_b, pb,
                                                                       slot_ws, slot_cap, tid, team_sz, bar);
                                  } else if (profile == Regime2ARateProfile::LowRate) {
                                      decode_zero_hasse_low_tile_coop(shards, erased_mask, loc, mode,
                                                                      erased_cnt, erased_data_cnt,
                                                                      byte_off, slice_b, pb,
                                                                      slot_ws, slot_cap, tid, team_sz, bar);
                                  } else {
                                      decode_zero_hasse_mid_tile_coop(shards, loc, mode, byte_off, slice_b, pb,
                                                                      slot_ws, slot_cap, tid, team_sz, bar);
                                  }
                              });
    }
};

// ============================================================================
// Regime2AVariant4CCodec Public Methods
// ============================================================================

Regime2AVariant4CCodec::Regime2AVariant4CCodec(const ScheduleConfig& sc,
                                               bool point_evaluated,
                                               Regime2AOptions opts)
    : cfg_(sc), impl_(std::make_unique<Impl>()) {
    if (sc.N < 2u || sc.N > kMaxTotal || sc.K < 1u || sc.K >= sc.N) {
        throw std::invalid_argument("Regime2AVariant4CCodec: require 2 <= N <= 4194304 and 1 <= K < N");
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

    // 1. Precompute pure-GF(2^8) power tables & s_15(a2 * v) table
    for (uint32_t a = 1u; a < 256u; ++a) {
        const uint8_t inv_a = gf256_inv(static_cast<uint8_t>(a));
        uint8_t p = 1u, ip = 1u;
        for (uint32_t k = 0u; k < 256u; ++k) {
            d.pow_tab[a][k] = p;
            d.inv_pow_tab[a][k] = ip;
            p = gf256_mul(p, static_cast<uint8_t>(a));
            ip = gf256_mul(ip, inv_a);
        }
    }
    for (uint32_t a2 = 0u; a2 < 256u; ++a2) {
        uint16_t acc = 0u;
        uint16_t cur = tower_pack(0u, static_cast<uint8_t>(a2));
        for (int r = 0; r < 8; ++r) {
            acc = static_cast<uint16_t>(acc ^ cur);
            cur = tower_square(cur, d.alpha);
        }
        d.s_u_a2v[a2] = acc;
        assert(static_cast<uint16_t>(tower_square(acc, d.alpha) ^ acc) == static_cast<uint16_t>(a2));
    }

    // 2. Canonical Cantor basis & inner pure-GF(2^8) LCH contexts (exact match with frobenius_deg4_4m.py!)
    for (int j = 0; j < 7; ++j) {
        d.h0_basis[static_cast<size_t>(j)] = kCanonicalCantorBasis8[static_cast<size_t>(j)];
    }
    d.ctx_q.init(kCanonicalCantorBasis8.data(), 8, 0u);
    d.ctx_low128.init(d.h0_basis.data(), 7, d.alpha);
    d.ctx_t1.init(d.h0_basis.data(), 7, d.alpha);

    for (uint32_t j = 0u; j < 128u; ++j) {
        uint8_t r0 = 0u, r1 = 0u;
        const bool ok_y = gf256_solve_artin_schreier(
            static_cast<uint8_t>(d.ctx_low128.points[j] ^ d.alpha), r0, r1);
        assert(ok_y);
        (void)ok_y;
        d.y0_base[j] = r0;

        const bool ok_a = gf256_solve_artin_schreier(
            static_cast<uint8_t>(d.ctx_t1.points[j] ^ d.alpha), r0, r1);
        assert(ok_a);
        (void)ok_a;
        d.a1_tilde[j] = r0;
    }

    // 3. Precompute fixed 16,384-orbit inner leaf tables (exact match with Variant4CTower(r=8)!)
    d.y0_hasse_tab.resize(kCosetOrbits);
    d.z_hasse_pt.resize(kCosetOrbits);
    d.y0_star.resize(kCosetOrbits);
    d.y_star_16.resize(kCosetOrbits);
    d.x_tilde_a01.resize(kCosetOrbits);
    d.tw_a01.resize(kCosetOrbits);

    for (uint32_t m1 = 0u; m1 < 128u; ++m1) {
        const uint8_t t1 = d.ctx_t1.points[m1];
        const uint8_t a1t = d.a1_tilde[m1];
        const uint8_t shift_rhs = static_cast<uint8_t>(gf256_mul(d.alpha, gf256_square(a1t)) ^ d.beta_lo);
        const uint8_t need_tr = gf256_trace(shift_rhs);

        for (uint32_t j = 0u; j < 128u; ++j) {
            const uint32_t pos = (m1 << 7) | j;
            const uint8_t yt_base = d.y0_base[j];
            const uint8_t y0_h = gf256_mul(t1, yt_base);
            d.y0_hasse_tab[pos] = yt_base;
            d.z_hasse_pt[pos] = tower_pack(y0_h, t1);

            const uint8_t yts = (gf256_trace(y0_h) == need_tr) ? yt_base : static_cast<uint8_t>(yt_base ^ 1u);
            const uint8_t y0s = gf256_mul(t1, yts);
            uint8_t a0t = 0u, a0t_alt = 0u;
            const bool ok0 = gf256_solve_artin_schreier(static_cast<uint8_t>(y0s ^ shift_rhs), a0t, a0t_alt);
            assert(ok0);
            (void)ok0;

            d.y0_star[pos] = yts;
            d.y_star_16[pos] = tower_pack(y0s, t1);
            d.x_tilde_a01[pos] = tower_pack(a0t, a1t);
            d.tw_a01[pos] = make_tower_twiddle(d.x_tilde_a01[pos], d.alpha);

            const uint32_t xt = gf32_pack(d.x_tilde_a01[pos], 1u);
            const uint32_t yc = gf32_square(xt, d.alpha, d.beta) ^ xt;
            assert(gf32_hi(yc) == 0u && gf32_lo(yc) == d.y_star_16[pos]);
            (void)yc;
        }
    }

    // 4. Select Variant 4C geometry & profile (exact match with Variant4CCodec.__init__!)
    const uint32_t req_hasse_pts = (sc.basis.num_hasse_points <= kCosetOrbits &&
                                    sc.basis.num_hasse_points <= d.N)
        ? static_cast<uint32_t>(sc.basis.num_hasse_points) : 0u;
    d.use_hasse = (d.N > kMaxOrbOnly) || (req_hasse_pts > 0u);

    bool found_cfg = false;
    uint32_t chosen_m_par = 2u;
    bool chosen_s16 = false;
    Regime2ARateProfile chosen_prof = Regime2ARateProfile::MidRateFull;
    uint32_t chosen_blk = 2u;

    if (!d.use_hasse) {
        const uint32_t m2_need = (d.N + kCosetOrbits - 1u) / kCosetOrbits;
        const uint32_t k_cos = (d.K + kCosetOrbits - 1u) / kCosetOrbits;
        const uint32_t r_cos = (d.M + kCosetOrbits - 1u) / kCosetOrbits;
        const uint32_t m_par_min = next_pow2_u32(std::max<uint32_t>(2u, m2_need));

        if (opts.profile == Regime2ARateProfile::MidRateFull) {
            found_cfg = true;
            chosen_m_par = m_par_min;
            chosen_s16 = (m_par_min == 256u);
            chosen_prof = Regime2ARateProfile::MidRateFull;
            chosen_blk = m_par_min;
        } else {
            for (uint32_t cand_m = m_par_min; cand_m <= 256u && !found_cfg; cand_m <<= 1) {
                const bool has_z = (cand_m == 256u);
                const uint32_t blk_hi = has_z
                    ? next_pow2_u32(std::max<uint32_t>(2u, 1u + r_cos))
                    : next_pow2_u32(std::max<uint32_t>(1u, r_cos));
                const uint32_t blk_lo = next_pow2_u32(std::max<uint32_t>(1u, k_cos));
                const bool hi_ok = (blk_hi + k_cos <= cand_m);
                const bool lo_ok = has_z
                    ? (blk_lo <= 128u && blk_lo + 1u + r_cos <= cand_m)
                    : (blk_lo + r_cos <= cand_m);

                if (opts.profile == Regime2ARateProfile::HighRate) {
                    if (hi_ok) {
                        found_cfg = true; chosen_m_par = cand_m; chosen_s16 = has_z;
                        chosen_prof = Regime2ARateProfile::HighRate; chosen_blk = blk_hi;
                    }
                } else if (opts.profile == Regime2ARateProfile::LowRate) {
                    if (lo_ok) {
                        found_cfg = true; chosen_m_par = cand_m; chosen_s16 = has_z;
                        chosen_prof = Regime2ARateProfile::LowRate; chosen_blk = blk_lo;
                    }
                } else {
                    if (d.M <= d.K && hi_ok) {
                        found_cfg = true; chosen_m_par = cand_m; chosen_s16 = has_z;
                        chosen_prof = Regime2ARateProfile::HighRate; chosen_blk = blk_hi;
                    } else if (d.K < d.M && lo_ok) {
                        found_cfg = true; chosen_m_par = cand_m; chosen_s16 = has_z;
                        chosen_prof = Regime2ARateProfile::LowRate; chosen_blk = blk_lo;
                    } else if (hi_ok) {
                        found_cfg = true; chosen_m_par = cand_m; chosen_s16 = has_z;
                        chosen_prof = Regime2ARateProfile::HighRate; chosen_blk = blk_hi;
                    } else if (lo_ok) {
                        found_cfg = true; chosen_m_par = cand_m; chosen_s16 = has_z;
                        chosen_prof = Regime2ARateProfile::LowRate; chosen_blk = blk_lo;
                    }
                }
            }

            // Auto-route shortened hasse_hr when Zero-Hasse would fall back to MidRateFull at M_par == 256!
            if (!found_cfg && m_par_min == 256u) {
                const uint32_t min_b_h = (4u * d.M + 32768u + 65535u) / 65536u;
                const uint32_t b_hasse = next_pow2_u32(std::max<uint32_t>(1u, min_b_h));
                if (b_hasse <= 32u) {
                    d.use_hasse = true;
                }
            }
        }
    }

    if (d.use_hasse) {
        d.M_par = 256u;
        d.ctx_a2 = d.ctx_q;
        d.include_s16_puncture = false;
        d.blk_M2 = 256u;
        d.par_start_c = 1u;
        for (uint32_t c = 0u; c < 256u; ++c) d.a2_vals[c] = d.ctx_a2.points[c];
        assert(d.a2_vals[0] == 0u);

        const uint32_t min_hasse = std::max<uint32_t>(
            (d.N > kMaxOrbOnly) ? (d.N - kMaxOrbOnly) : 0u, req_hasse_pts);
        d.hasse_in_parity = std::min(min_hasse, d.M);
        d.hasse_in_data = min_hasse - d.hasse_in_parity;
        assert(d.hasse_in_data <= d.K && d.hasse_in_parity <= d.M);
        assert(d.hasse_in_data + d.hasse_in_parity <= kCosetOrbits);
        d.orb_par = d.M - d.hasse_in_parity;
        d.orb_dat = d.K - d.hasse_in_data;
        assert(d.orb_par + d.orb_dat <= kMaxOrbOnly);

        const uint32_t min_b_max = (4u * d.M + 32768u + 65535u) / 65536u;
        d.B_hasse_max = next_pow2_u32(std::max<uint32_t>(1u, min_b_max));
        d.profile = (d.B_hasse_max >= 128u) ? Regime2ARateProfile::MidRateFull
                                            : Regime2ARateProfile::HighRate;

        d.max_part_cosets = std::min<uint32_t>(d.M, 255u);
        d.tree_cap = next_pow2_u32(std::max<uint32_t>(2u, d.max_part_cosets));
        d.max_surv_cosets_stored = (d.B_hasse_max >= 128u) ? 255u : (d.B_hasse_max - 1u);
    } else {
        if (found_cfg) {
            d.M_par = chosen_m_par;
            d.include_s16_puncture = chosen_s16;
            d.profile = chosen_prof;
            d.blk_M2 = chosen_blk;
        } else {
            const uint32_t m2_need = (d.N + kCosetOrbits - 1u) / kCosetOrbits;
            d.M_par = next_pow2_u32(std::max<uint32_t>(2u, m2_need));
            d.include_s16_puncture = (d.M_par == 256u);
            d.profile = Regime2ARateProfile::MidRateFull;
            d.blk_M2 = d.M_par;
        }

        if (!d.include_s16_puncture) {
            const int dim_a2 = static_cast<int>(std::countr_zero(d.M_par));
            d.ctx_a2.init(d.h0_basis.data(), dim_a2, d.alpha);
            d.par_start_c = 0u;
        } else if (d.profile == Regime2ARateProfile::LowRate) {
            d.ctx_a2.init(kCanonicalCantorBasis8.data(), 8, kCanonicalCantorBasis8[7]);
            assert(d.ctx_a2.points[128] == 0u);
            d.par_start_c = 0u;
        } else {
            d.ctx_a2 = d.ctx_q;
            assert(d.ctx_a2.points[0] == 0u);
            d.par_start_c = 1u;
        }
        for (uint32_t c = 0u; c < d.M_par; ++c) d.a2_vals[c] = d.ctx_a2.points[c];

        if (d.profile == Regime2ARateProfile::LowRate) {
            uint8_t rk = 0u;
            for (uint32_t c = d.blk_M2; c < d.M_par; ++c) {
                if (d.a2_vals[c] != 0u) d.par_nz_rank[c] = rk++;
            }
        }

        const uint32_t nz_cosets = d.M_par - (d.include_s16_puncture ? 1u : 0u);
        d.max_part_cosets = nz_cosets;
        d.tree_cap = next_pow2_u32(std::max<uint32_t>(2u, d.max_part_cosets));
        d.max_surv_cosets_stored = (d.profile == Regime2ARateProfile::HighRate)
            ? (d.blk_M2 - (d.include_s16_puncture ? 1u : 0u))
            : nz_cosets;
    }

    d.fwht_tab = get_fwht_gf16_table(d.alpha);
    d.max_team_threads = std::max<uint32_t>(1u, cfg_.num_threads);

    // Pre-cache fallback encode plan so Hasse & MidRateFull encode pay ZERO locator setup cost!
    if (!d.has_direct_encode()) {
        std::vector<uint8_t> enc_mask(d.N, 0u);
        for (uint32_t i = d.K; i < d.N; ++i) enc_mask[i] = 1u;
        d.cached_enc_plan = create_decode_plan(enc_mask.data());
    }
}

Regime2AVariant4CCodec::~Regime2AVariant4CCodec() = default;

const char* Regime2AVariant4CCodec::name() const noexcept {
    return impl_->point_evaluated ? "Regime2A_Variant4C_Deg4_4M_Eval"
                                  : "Regime2A_Variant4C_Deg4_4M_Rem";
}

bool Regime2AVariant4CCodec::is_point_evaluated() const noexcept { return impl_->point_evaluated; }
uint8_t Regime2AVariant4CCodec::alpha() const noexcept { return impl_->alpha; }
uint16_t Regime2AVariant4CCodec::beta() const noexcept { return impl_->beta; }

uint32_t Regime2AVariant4CCodec::num_a2_blocks() const noexcept {
    const auto& d = *impl_;
    return d.use_hasse ? ((d.orb_par + d.orb_dat + kCosetOrbits - 1u) / kCosetOrbits)
                       : ((d.N + kCosetOrbits - 1u) / kCosetOrbits);
}

uint32_t Regime2AVariant4CCodec::num_hasse_points() const noexcept {
    return impl_->hasse_in_parity + impl_->hasse_in_data;
}

Regime2ARateProfile Regime2AVariant4CCodec::active_profile() const noexcept {
    return impl_->profile;
}

size_t Regime2AVariant4CCodec::workspace_bytes(size_t shard_bytes) const noexcept {
    const auto& d = *impl_;
    const size_t fb_sz = d.encode_fallback_ws_bytes();
    const size_t loc_raw = d.locator_ws_bytes();
    size_t loc_sz = 0u, prefix_sz = 0u;
    if (fb_sz == kWorkspaceOverflow || loc_raw == kWorkspaceOverflow ||
        !checked_align64_sz(loc_raw, loc_sz) ||
        !checked_add_sz(fb_sz, loc_sz, prefix_sz)) {
        return kWorkspaceOverflow;
    }
    if (shard_bytes == 0u) return prefix_sz;

    uint32_t num_slots = 1u, team_sz = 1u;
    d.choose_parallel_shape(shard_bytes, cfg_.parallel_strategy, num_slots, team_sz);
    const size_t p_tile = d.choose_plane_tile(shard_bytes, num_slots);
    const size_t min_single_raw = d.slot_ws_bytes(32u, 1u);
    const size_t strat_slot_raw = d.slot_ws_bytes(p_tile, team_sz);
    size_t min_single = 0u, slot_aligned = 0u, strat_bytes = 0u, total = 0u;
    if (min_single_raw == kWorkspaceOverflow || strat_slot_raw == kWorkspaceOverflow ||
        !checked_align64_sz(min_single_raw, min_single) ||
        !checked_align64_sz(strat_slot_raw, slot_aligned) ||
        !checked_mul_sz(static_cast<size_t>(num_slots), slot_aligned, strat_bytes) ||
        !checked_add_sz(prefix_sz, std::max(min_single, strat_bytes), total)) {
        return kWorkspaceOverflow;
    }
    return total;
}

Regime2AVariant4CCodec::DecodePlan Regime2AVariant4CCodec::create_decode_plan(const uint8_t* erased_mask) const {
    const auto& d = *impl_;
    if (erased_mask == nullptr) return DecodePlan{};

    uint32_t erased_cnt = 0u;
    uint32_t erased_data_cnt = 0u;
    for (uint32_t i = 0u; i < d.N; ++i) {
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
    p->surv_coset_slot.fill(-1);

    if (erased_cnt == 0u || (erased_data_cnt == 0u && d.has_direct_encode())) {
        return DecodePlan{std::move(p)};
    }

    const size_t loc_cap = align64_sz(d.locator_ws_bytes());
    std::vector<uint8_t> loc_ws(loc_cap + 64u, 0u);
    uint8_t* aligned_ws = reinterpret_cast<uint8_t*>(
        (reinterpret_cast<uintptr_t>(loc_ws.data()) + 63u) & ~uintptr_t(63u));

    Impl::LocatorView loc{};
    d.prepare_locator(erased_mask, DecodeMode::RecoverAllErased, aligned_ws, loc_cap, loc);

    p->B_hasse = loc.B_hasse;
    p->run_full_parent_hasse = loc.run_full_parent_hasse;
    const size_t bits_bytes = static_cast<size_t>(d.M_par) * (kCosetOrbits / 8u);
    p->erased_orb_bits.assign(loc.erased_orb_bits, loc.erased_orb_bits + bits_bytes);
    if (d.use_hasse) {
        p->erased_hasse_flag.assign(loc.erased_hasse_flag, loc.erased_hasse_flag + kCosetOrbits);
    }

    p->surv_coset_slot = loc.surv_coset_slot;
    uint32_t used_surv_slots = 0u;
    for (uint32_t c = 0u; c < 256u; ++c) {
        if (p->surv_coset_slot[c] >= 0) {
            used_surv_slots = std::max<uint32_t>(used_surv_slots, static_cast<uint32_t>(p->surv_coset_slot[c]) + 1u);
        }
    }
    if (used_surv_slots > 0u) {
        p->lam_surv_blocks.assign(loc.lam_surv_blocks,
                                  loc.lam_surv_blocks + static_cast<size_t>(used_surv_slots) * kCosetOrbits);
    }

    p->dirty_coset_off = loc.dirty_coset_off;
    p->dirty_orb_pos.assign(loc.dirty_orb_pos, loc.dirty_orb_pos + loc.num_dirty_orbs);
    p->dirty_orb_shard.assign(loc.dirty_orb_shard, loc.dirty_orb_shard + loc.num_dirty_orbs);
    p->dirty_orb_inv_der.assign(loc.dirty_orb_inv_der, loc.dirty_orb_inv_der + loc.num_dirty_orbs);

    if (d.use_hasse) {
        p->lam_h0.assign(loc.lam_h0, loc.lam_h0 + kCosetOrbits);
        p->lam_h1.assign(loc.lam_h1, loc.lam_h1 + kCosetOrbits);
        p->lam_h2.assign(loc.lam_h2, loc.lam_h2 + kCosetOrbits);
        p->lam_h3.assign(loc.lam_h3, loc.lam_h3 + kCosetOrbits);
        p->dirty_hasse_pos.assign(loc.dirty_hasse_pos, loc.dirty_hasse_pos + loc.num_dirty_hasse);
        p->dirty_hasse_shard.assign(loc.dirty_hasse_shard, loc.dirty_hasse_shard + loc.num_dirty_hasse);
        p->dirty_hasse_inv_l2.assign(loc.dirty_hasse_inv_l2, loc.dirty_hasse_inv_l2 + loc.num_dirty_hasse);
    }

    return DecodePlan{std::move(p)};
}

CodecStatus Regime2AVariant4CCodec::encode(const uint8_t* const* data_shards,
                                           uint8_t* const* parity_shards,
                                           size_t shard_bytes,
                                           CodecWorkspace& workspace,
                                           PinnedThreadPool* pool) const {
    const auto& d = *impl_;
    if (data_shards == nullptr || parity_shards == nullptr) return CodecStatus::InvalidArguments;
    if ((shard_bytes & 63u) != 0u) return CodecStatus::InvalidArguments;
    if (shard_bytes == 0u) return CodecStatus::Ok;
    for (uint32_t i = 0u; i < d.K; ++i) {
        if (data_shards[i] == nullptr) return CodecStatus::InvalidArguments;
        if (!is_aligned64(data_shards[i])) return CodecStatus::UnalignedBuffer;
    }
    for (uint32_t i = 0u; i < d.M; ++i) {
        if (parity_shards[i] == nullptr) return CodecStatus::InvalidArguments;
        if (!is_aligned64(parity_shards[i])) return CodecStatus::UnalignedBuffer;
    }
    const size_t req_ws = workspace_bytes(shard_bytes);
    if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
        return CodecStatus::WorkspaceTooSmall;
    }

    if (!d.has_direct_encode()) {
        CheckedWorkspaceLayout fb_lay(workspace.data(), d.encode_fallback_ws_bytes());
        auto** all_shards = fb_lay.alloc_array<uint8_t*>(d.N);
        uint8_t* mask = fb_lay.alloc_bytes(d.N);
        assert(!fb_lay.overflow);
        std::memset(mask, 0, d.N);
        for (uint32_t i = 0u; i < d.K; ++i) all_shards[i] = const_cast<uint8_t*>(data_shards[i]);
        for (uint32_t i = 0u; i < d.M; ++i) {
            all_shards[d.K + i] = parity_shards[i];
            mask[d.K + i] = 1u;
        }
        return decode_with_plan(d.cached_enc_plan, all_shards, mask, shard_bytes, workspace, pool,
                                DecodeMode::RecoverAllErased);
    }

    return d.dispatch_direct_encode(data_shards, parity_shards, shard_bytes, workspace, pool,
                                    cfg_.parallel_strategy, nullptr);
}

CodecStatus Regime2AVariant4CCodec::decode_with_plan(const DecodePlan& plan,
                                                     uint8_t* const* shards,
                                                     const uint8_t* erased_mask,
                                                     size_t shard_bytes,
                                                     CodecWorkspace& workspace,
                                                     PinnedThreadPool* pool,
                                                     DecodeMode mode) const {
    const auto& d = *impl_;
    if (shards == nullptr || erased_mask == nullptr) return CodecStatus::InvalidArguments;
    if ((shard_bytes & 63u) != 0u) return CodecStatus::InvalidArguments;

    uint32_t erased_cnt = 0u;
    uint32_t erased_data_cnt = 0u;
    for (uint32_t i = 0u; i < d.N; ++i) {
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
    for (uint32_t i = 0u; i < d.N; ++i) {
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

    if (erased_data_cnt == 0u && d.has_direct_encode()) {
        return d.dispatch_direct_encode(const_cast<const uint8_t* const*>(shards), shards + d.K,
                                        shard_bytes, workspace, pool, cfg_.parallel_strategy,
                                        erased_mask + d.K);
    }

    const auto& p = *plan.data;
    Impl::LocatorView loc{};
    loc.erased_orb_bits = p.erased_orb_bits.data();
    loc.erased_hasse_flag = p.erased_hasse_flag.empty() ? nullptr : p.erased_hasse_flag.data();
    loc.surv_coset_slot = p.surv_coset_slot;
    loc.lam_surv_blocks = p.lam_surv_blocks.empty() ? nullptr : p.lam_surv_blocks.data();
    loc.dirty_coset_off = p.dirty_coset_off;
    loc.dirty_orb_pos = p.dirty_orb_pos.empty() ? nullptr : p.dirty_orb_pos.data();
    loc.dirty_orb_shard = p.dirty_orb_shard.empty() ? nullptr : p.dirty_orb_shard.data();
    loc.dirty_orb_inv_der = p.dirty_orb_inv_der.empty() ? nullptr : p.dirty_orb_inv_der.data();
    loc.num_dirty_orbs = static_cast<uint32_t>(p.dirty_orb_pos.size());
    loc.lam_h0 = p.lam_h0.empty() ? nullptr : p.lam_h0.data();
    loc.lam_h1 = p.lam_h1.empty() ? nullptr : p.lam_h1.data();
    loc.lam_h2 = p.lam_h2.empty() ? nullptr : p.lam_h2.data();
    loc.lam_h3 = p.lam_h3.empty() ? nullptr : p.lam_h3.data();
    loc.dirty_hasse_pos = p.dirty_hasse_pos.empty() ? nullptr : p.dirty_hasse_pos.data();
    loc.dirty_hasse_shard = p.dirty_hasse_shard.empty() ? nullptr : p.dirty_hasse_shard.data();
    loc.dirty_hasse_inv_l2 = p.dirty_hasse_inv_l2.empty() ? nullptr : p.dirty_hasse_inv_l2.data();
    loc.num_dirty_hasse = static_cast<uint32_t>(p.dirty_hasse_pos.size());
    loc.B_hasse = p.B_hasse;
    loc.run_full_parent_hasse = p.run_full_parent_hasse;

    return d.dispatch_decode(shards, erased_mask, loc, mode, erased_cnt, erased_data_cnt,
                             shard_bytes, workspace, pool, cfg_.parallel_strategy);
}

CodecStatus Regime2AVariant4CCodec::decode(uint8_t* const* shards,
                                           const uint8_t* erased_mask,
                                           size_t shard_bytes,
                                           CodecWorkspace& workspace,
                                           PinnedThreadPool* pool,
                                           DecodeMode mode) const {
    const auto& d = *impl_;
    if (shards == nullptr || erased_mask == nullptr) return CodecStatus::InvalidArguments;
    if ((shard_bytes & 63u) != 0u) return CodecStatus::InvalidArguments;

    uint32_t erased_cnt = 0u;
    uint32_t erased_data_cnt = 0u;
    for (uint32_t i = 0u; i < d.N; ++i) {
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

    if (erased_data_cnt == 0u && d.has_direct_encode()) {
        return d.dispatch_direct_encode(const_cast<const uint8_t* const*>(shards), shards + d.K,
                                        shard_bytes, workspace, pool, cfg_.parallel_strategy,
                                        erased_mask + d.K);
    }

    const size_t fb_off = d.encode_fallback_ws_bytes();
    const size_t loc_cap = align64_sz(d.locator_ws_bytes());
    uint8_t* loc_ws = workspace.data() + fb_off;

    Impl::LocatorView loc{};
    d.prepare_locator(erased_mask, mode, loc_ws, loc_cap, loc);

    return d.dispatch_decode(shards, erased_mask, loc, mode, erased_cnt, erased_data_cnt,
                             shard_bytes, workspace, pool, cfg_.parallel_strategy);
}

}  // namespace fafft
