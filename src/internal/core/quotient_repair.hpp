#pragma once

// CH-ALG-R4-01: Erasure-Adaptive Quotient Decoding for HighRate Zero-Spillover LCH Codes
// (Regime 1 GF(2^8) LCH & Regime 2B / Portable PhiLCH16 GF(2^16) Tower LCH).
//
// Pure baseline C++20, zero hot-path heap allocations, < 1 KiB stack frame,
// zero POPCNT/TZCNT/LZCNT leaks (SWAR parity), O(n_par / g) Moore-recursion planner.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../cheetah_compiler.hpp"
#include "codec_api.hpp"
#include "gf256.hpp"
#include "gf65536_tower.hpp"

namespace cheetah_core::quotient_repair {

inline constexpr uint32_t kMaxQuotientTargets = 4u;
inline constexpr uint32_t kMaxQuotientFiberDim = 8u;   // g <= 256
inline constexpr uint32_t kMaxQuotientFiberSize = 256u;

static inline constexpr uint32_t parity16_swar(uint32_t v) noexcept {
    v ^= (v >> 8u);
    v ^= (v >> 4u);
    return (0x6996u >> (v & 0x0Fu)) & 1u;
}

static inline constexpr uint32_t ctz16_swar(uint32_t v) noexcept {
    uint32_t p = 0u;
    while (p < 16u && ((v >> p) & 1u) == 0u) {
        ++p;
    }
    return p;
}

// Select optimal fiber dimension d (g = 2^d):
//   - GF(2^8) (n_dim <= 8): g = 8 (d = 3) for M >= 32, K >= 96 (e.g. 96+32, 192+64).
//   - PhiLCH16 (9 <= n_dim <= 16):
//       * K < 256 or M < 64 -> g = 8 (d = 3, e.g. 300+40).
//       * n_dim <= 12 -> g = 16 (d = 4, e.g. 384+128 .. 3072+1024).
//       * n_dim == 13 (e.g. 4096+1024) -> g = 32 (d = 5, restoring n - d = 8 byte-only collapse!).
//       * n_dim >= 14 (e.g. 10000+1000 -> g = 64; 49152+16384 -> g = 256) whenever 4*g <= M
//         and e_target*(g - 1) <= K / 16.
static inline constexpr uint32_t choose_quotient_fiber_dim(uint32_t K,
                                                           uint32_t M,
                                                           uint32_t T,
                                                           uint32_t n_dim,
                                                           uint32_t e_target) noexcept {
    if (e_target == 0u || e_target > kMaxQuotientTargets || M < 32u || K < 96u || T < 32u) {
        return 0u;
    }
    if (n_dim <= 8u) {
        return ((4u << 3u) <= M) ? 3u : 0u;
    }
    if (K < 256u || M < 64u) {
        return ((4u << 3u) <= M) ? 3u : 0u;
    }
    const uint32_t d_byte = (n_dim > 8u) ? (n_dim - 8u) : 4u;
    uint32_t d = (d_byte > 4u) ? ((d_byte < kMaxQuotientFiberDim) ? d_byte : kMaxQuotientFiberDim) : 4u;
    while (d > 4u && ((4u << d) > M || e_target * ((1u << d) - 1u) > (K >> 4u))) {
        --d;
    }
    if ((4u << d) > M) {
        d = 3u;
    }
    return ((4u << d) <= M) ? d : 0u;
}

static inline constexpr uint32_t map_coord_to_fid(uint32_t c,
                                                  uint32_t low_bits,
                                                  uint32_t low_mask,
                                                  uint32_t m0,
                                                  uint32_t m1) noexcept {
    const uint32_t lo = c & low_mask;
    const uint32_t q = (parity16_swar(lo & m1) << 1u) | parity16_swar(lo & m0);
    return ((c >> low_bits) << 2u) | q;
}

static inline constexpr bool masks_separate_coords(const uint32_t* er_coords,
                                                   uint32_t e,
                                                   uint32_t low_bits,
                                                   uint32_t low_mask,
                                                   uint32_t m0,
                                                   uint32_t m1) noexcept {
    if (m0 == 0u || m1 == 0u || m0 == m1 || (m0 & ~low_mask) != 0u || (m1 & ~low_mask) != 0u) {
        return false;
    }
    uint32_t fids[kMaxQuotientTargets]{};
    for (uint32_t i = 0u; i < e; ++i) {
        const uint32_t fi = map_coord_to_fid(er_coords[i], low_bits, low_mask, m0, m1);
        for (uint32_t j = 0u; j < i; ++j) {
            if (fids[j] == fi) return false;
        }
        fids[i] = fi;
    }
    return true;
}

static inline constexpr bool solve_2bit_in_range(const uint32_t* er_coords,
                                                 uint32_t e,
                                                 uint32_t low_bits,
                                                 uint32_t low_mask,
                                                 uint32_t shift_lo,
                                                 uint32_t bit_cnt,
                                                 uint32_t& m0_out,
                                                 uint32_t& m1_out) noexcept {
    if (bit_cnt < 2u || shift_lo + bit_cnt != low_bits) return false;

    // 1. Always try canonical highest-2-bit projection first (yields W = V_d when shift_lo <= d!).
    const uint32_t can_m0 = 1u << (low_bits - 2u);
    const uint32_t can_m1 = 1u << (low_bits - 1u);
    if (masks_separate_coords(er_coords, e, low_bits, low_mask, can_m0, can_m1)) {
        m0_out = can_m0;
        m1_out = can_m1;
        return true;
    }

    // 2. Check if any same-superblock pair differs ONLY below shift_lo.
    for (uint32_t i = 0u; i < e; ++i) {
        for (uint32_t j = i + 1u; j < e; ++j) {
            if (((er_coords[i] ^ er_coords[j]) & ~low_mask) == 0u) {
                const uint32_t diff_shifted = ((er_coords[i] ^ er_coords[j]) & low_mask) >> shift_lo;
                if (diff_shifted == 0u) return false;
            }
        }
    }

    // 3. Collect distinct shifted patterns z_0 .. z_{k-1} in F_2^{bit_cnt}.
    uint32_t z[kMaxQuotientTargets]{};
    uint32_t k = 0u;
    for (uint32_t i = 0u; i < e; ++i) {
        const uint32_t zi = (er_coords[i] & low_mask) >> shift_lo;
        bool dup = false;
        for (uint32_t u = 0u; u < k; ++u) {
            if (z[u] == zi) {
                dup = true;
                break;
            }
        }
        if (!dup) z[k++] = zi;
    }

    if (k <= 1u) {
        m0_out = can_m0;
        m1_out = can_m1;
        return masks_separate_coords(er_coords, e, low_bits, low_mask, m0_out, m1_out);
    }

    // 4. RREF on d_r = z_r ^ z_0 (1 <= r < k <= 4).
    uint32_t diffs[3]{};
    for (uint32_t r = 1u; r < k; ++r) diffs[r - 1u] = z[r] ^ z[0];

    uint32_t basis[3]{};
    uint32_t piv[3]{};
    uint32_t rank = 0u;
    for (uint32_t r = 0u; r < k - 1u; ++r) {
        uint32_t v = diffs[r];
        for (uint32_t b = 0u; b < rank; ++b) {
            if ((v >> piv[b]) & 1u) v ^= basis[b];
        }
        if (v != 0u) {
            const uint32_t p = ctz16_swar(v);
            for (uint32_t b = 0u; b < rank; ++b) {
                if ((basis[b] >> p) & 1u) basis[b] ^= v;
            }
            basis[rank] = v;
            piv[rank] = p;
            ++rank;
        }
    }

    uint32_t m0_sub = 0u;
    uint32_t m1_sub = 0u;
    if (rank == 1u) {
        m0_sub = 1u << piv[0];
        const uint32_t q = (piv[0] == 0u) ? 1u : 0u;
        m1_sub = 1u << q;
    } else if (rank == 2u) {
        m0_sub = 1u << piv[0];
        m1_sub = 1u << piv[1];
    } else {
        // rank == 3: project diffs[0..2] onto the 3 pivot coordinates -> 3 independent 3-bit vectors.
        uint32_t c3[3]{};
        for (uint32_t r = 0u; r < 3u; ++r) {
            c3[r] = ((diffs[r] >> piv[0]) & 1u) |
                    (((diffs[r] >> piv[1]) & 1u) << 1u) |
                    (((diffs[r] >> piv[2]) & 1u) << 2u);
        }
        for (uint32_t u0 = 1u; u0 < 8u && m0_sub == 0u; ++u0) {
            for (uint32_t u1 = u0 + 1u; u1 < 8u; ++u1) {
                const uint32_t l0 = (parity16_swar(c3[0] & u1) << 1u) | parity16_swar(c3[0] & u0);
                const uint32_t l1 = (parity16_swar(c3[1] & u1) << 1u) | parity16_swar(c3[1] & u0);
                const uint32_t l2 = (parity16_swar(c3[2] & u1) << 1u) | parity16_swar(c3[2] & u0);
                if (l0 != 0u && l1 != 0u && l2 != 0u && l0 != l1 && l0 != l2 && l1 != l2) {
                    m0_sub = ((u0 & 1u) << piv[0]) | (((u0 >> 1u) & 1u) << piv[1]) |
                             (((u0 >> 2u) & 1u) << piv[2]);
                    m1_sub = ((u1 & 1u) << piv[0]) | (((u1 >> 1u) & 1u) << piv[1]) |
                             (((u1 >> 2u) & 1u) << piv[2]);
                    break;
                }
            }
        }
    }

    const uint32_t cand0 = m0_sub << shift_lo;
    const uint32_t cand1 = m1_sub << shift_lo;
    if (!masks_separate_coords(er_coords, e, low_bits, low_mask, cand0, cand1)) {
        return false;
    }
    m0_out = cand0;
    m1_out = cand1;
    return true;
}

// Construct Theorem 1 separating masks (m0, m1) + d-vector kernel basis beta_out[0..d-1]
// + 2 coset representatives tau0_out (f = 01_2), tau1_out (f = 10_2) in O(d) time.
static inline bool build_separating_subspace(const uint32_t* er_coords,
                                             uint32_t e,
                                             uint32_t d,
                                             uint32_t n_dim,
                                             uint32_t& m0_out,
                                             uint32_t& m1_out,
                                             uint32_t beta_out[kMaxQuotientFiberDim],
                                             uint32_t& tau0_out,
                                             uint32_t& tau1_out) noexcept {
    if (e == 0u || e > kMaxQuotientTargets || d < 3u || d > kMaxQuotientFiberDim) return false;
    const uint32_t low_bits = d + 2u;
    const uint32_t low_mask = (1u << low_bits) - 1u;

    bool ok = false;
    // §2.3 Byte-only priority: keep V_{n_dim - 8} <= U_idx whenever possible!
    if (n_dim > 8u && (n_dim - 8u) <= d) {
        const uint32_t r0 = n_dim - 8u;
        ok = solve_2bit_in_range(er_coords, e, low_bits, low_mask, r0, low_bits - r0, m0_out, m1_out);
    }
    if (!ok) {
        ok = solve_2bit_in_range(er_coords, e, low_bits, low_mask, 0u, low_bits, m0_out, m1_out);
    }
    if (!ok) return false;

    // 2-row RREF on [m0_out; m1_out] to extract d kernel basis vectors and (tau0, tau1) in O(d).
    uint32_t r0 = m0_out;
    uint32_t r1 = m1_out;
    uint32_t p0 = ctz16_swar(r0);
    if ((r1 >> p0) & 1u) r1 ^= r0;
    if (r1 == 0u) return false;
    uint32_t p1 = ctz16_swar(r1);
    if ((r0 >> p1) & 1u) r0 ^= r1;

    uint32_t b_cnt = 0u;
    for (uint32_t q = 0u; q < low_bits; ++q) {
        if (q == p0 || q == p1) continue;
        uint32_t v = (1u << q);
        if ((r0 >> q) & 1u) v ^= (1u << p0);
        if ((r1 >> q) & 1u) v ^= (1u << p1);
        beta_out[b_cnt++] = v;
    }
    if (b_cnt != d) return false;

    tau0_out = 0u;
    tau1_out = 0u;
    const uint32_t cands[3] = {1u << p0, 1u << p1, (1u << p0) ^ (1u << p1)};
    for (uint32_t c : cands) {
        const uint32_t fv = (parity16_swar(c & m1_out) << 1u) | parity16_swar(c & m0_out);
        if (fv == 1u) tau0_out = c;
        else if (fv == 2u) tau1_out = c;
    }
    return (tau0_out != 0u && tau1_out != 0u);
}

// Pure-POD view over a constructed Quotient Repair schedule (zero-owning pointers:
// backed either by CodecWorkspace on one-shot decode or std::vector in PreparedRepairPlan!).
struct QuotientScheduleView {
    uint32_t e_target = 0u;
    uint32_t target_slots[kMaxQuotientTargets]{};
    bool all_byte = true;
    bool needs_parity_reencode = false;

    uint16_t dirty_off[kMaxQuotientTargets]{};
    uint16_t dirty_cnt[kMaxQuotientTargets]{};
    const uint32_t* dirty_slots = nullptr;

    uint32_t num_batches = 0u;
    const uint32_t* clean_slots = nullptr;
    const uint32_t* batch_off = nullptr;
    const uint8_t* batch_cnt = nullptr;
    const uint8_t* q_byte_col4 = nullptr;      // [num_batches * 4]
    const TowerTwiddle* q_tw_col4 = nullptr;   // [num_batches * 4] (nullptr for GF8 or if all_byte_only)
};

// Scratch buffer pointers into caller workspace or DecodePlanHandle vectors.
struct QuotientScratchBuffers {
    uint32_t* dirty_slots = nullptr;
    uint32_t max_dirty_slots = 0u;
    uint32_t* clean_slots = nullptr;
    uint32_t max_clean_slots = 0u;
    uint32_t* batch_off = nullptr;
    uint8_t* batch_cnt = nullptr;
    uint8_t* q_byte_col4 = nullptr;
    TowerTwiddle* q_tw_col4 = nullptr;  // optional for GF8
    uint32_t max_batches = 0u;
};

static inline bool carve_quotient_workspace(uint8_t* ws_data,
                                            size_t ws_cap,
                                            uint32_t K,
                                            uint32_t max_g,
                                            bool need_tw16,
                                            QuotientScratchBuffers& out) noexcept {
    if (!ws_data || ws_cap < 256u || K == 0u || max_g < 8u) return false;
    CheckedWorkspaceLayout lay(ws_data, ws_cap);
    const uint32_t max_dirty = kMaxQuotientTargets * (max_g - 1u);
    // Each clean fiber of size g splits into ceil(g / min_batch) <= g / 8 batches; total clean shards <= K + 4*max_g.
    // Worst-case batches when g = 8 (each non-empty fiber has >= 1 shard, at most ceil(K/8) + 5):
    const uint32_t max_clean = K + kMaxQuotientTargets * max_g;
    const uint32_t max_batches =
        (max_g <= 8u)
            ? ((K / 8u) + 16u)
            : ((((K + max_g - 1u) / max_g) + 8u) * ((max_g + 15u) / 16u));

    out.dirty_slots = lay.alloc_array<uint32_t>(max_dirty);
    out.max_dirty_slots = max_dirty;
    out.clean_slots = lay.alloc_array<uint32_t>(max_clean);
    out.max_clean_slots = max_clean;
    out.batch_off = lay.alloc_array<uint32_t>(max_batches);
    out.batch_cnt = lay.alloc_array<uint8_t>(max_batches);
    out.q_byte_col4 = lay.alloc_array<uint8_t>(static_cast<size_t>(max_batches) * 4u);
    out.q_tw_col4 = need_tw16
                        ? lay.alloc_array<TowerTwiddle>(static_cast<size_t>(max_batches) * 4u)
                        : nullptr;
    out.max_batches = max_batches;
    return !lay.overflow;
}

static inline uint16_t mod65535_add(uint32_t a, uint32_t b) noexcept {
    const uint32_t ca = (a == 65535u) ? 0u : a;
    const uint32_t cb = (b == 65535u) ? 0u : b;
    const uint32_t s = ca + cb;
    return static_cast<uint16_t>((s >= 65535u) ? (s - 65535u) : s);
}

static inline uint16_t mod65535_sub(uint32_t a, uint32_t b) noexcept {
    const uint32_t ca = (a == 65535u) ? 0u : a;
    const uint32_t cb = (b == 65535u) ? 0u : b;
    return static_cast<uint16_t>((ca >= cb) ? (ca - cb) : (ca + 65535u - cb));
}

// Core GF(2^16) PhiLCH16 Quotient Schedule Builder (< 1 KiB stack, 0 heap allocs!).
static inline CHEETAH_NOINLINE_NOVEC bool build_quotient_schedule_gf16_fixed_e(
    uint32_t K,
    uint32_t M,
    uint32_t T,
    uint32_t n_par,
    uint32_t n_dim,
    uint32_t block_dim,
    const uint8_t* erased_mask,
    const uint32_t* target_slots,
    const uint32_t* target_coords,
    uint32_t e_target,
    uint32_t e_data_target,
    uint32_t max_batch_ptrs,
    const uint16_t* subspace_pt,
    const uint16_t* log_tbl,
    const uint16_t* exp_tbl,
    uint8_t alpha,
    const QuotientScratchBuffers& buf,
    QuotientScheduleView& out) noexcept {
    (void)n_par;
    const uint32_t d = choose_quotient_fiber_dim(K, M, T, n_dim, e_target);
    if (d < 3u || d + 2u > block_dim || n_dim > 16u || max_batch_ptrs < 8u) return false;
    const uint32_t g = 1u << d;
    const uint32_t low_bits = d + 2u;
    const uint32_t low_mask = (1u << low_bits) - 1u;

    uint32_t m0 = 0u, m1 = 0u, tau0 = 0u, tau1 = 0u;
    uint32_t beta[kMaxQuotientFiberDim]{};
    if (!build_separating_subspace(target_coords, e_target, d, n_dim, m0, m1, beta, tau0, tau1)) {
        return false;
    }

    // Enumerate u_list[0..g-1] in U_idx via prefix XOR (g <= 256 -> 512 B on stack).
    uint16_t u_list[kMaxQuotientFiberSize]{};
    u_list[0] = 0u;
    for (uint32_t bit = 0u; bit < d; ++bit) {
        const uint32_t w = 1u << bit;
        const uint16_t bv = static_cast<uint16_t>(beta[bit]);
        for (uint32_t i = 0u; i < w; ++i) {
            u_list[i + w] = static_cast<uint16_t>(u_list[i] ^ bv);
        }
    }
    const uint32_t rep4[4] = {0u, tau0, tau1, tau0 ^ tau1};

    // Identify target fiber IDs and verify each target fiber has 0 punctures & NO other erased shards!
    uint32_t dirty_fid[kMaxQuotientTargets]{};
    uint32_t dirty_total = 0u;
    for (uint32_t i = 0u; i < e_target; ++i) {
        const uint32_t fi = map_coord_to_fid(target_coords[i], low_bits, low_mask, m0, m1);
        dirty_fid[i] = fi;
        const uint32_t base_c = ((fi >> 2u) << low_bits) ^ rep4[fi & 3u];
        out.dirty_off[i] = static_cast<uint16_t>(dirty_total);
        uint16_t scnt = 0u;
        for (uint32_t k = 0u; k < g; ++k) {
            const uint32_t c = base_c ^ u_list[k];
            if (c == target_coords[i]) continue;
            if (c < M) {
                const uint32_t slot = K + c;
                if (erased_mask[slot] != 0u) return false;
                if (dirty_total >= buf.max_dirty_slots) return false;
                buf.dirty_slots[dirty_total++] = slot;
                ++scnt;
            } else if (c < T) {
                // Punctured Block-0 coordinate inside target parity fiber -> cannot use this fiber!
                return false;
            } else if (c < T + K) {
                const uint32_t slot = c - T;
                if (erased_mask[slot] != 0u) return false;
                if (dirty_total >= buf.max_dirty_slots) return false;
                buf.dirty_slots[dirty_total++] = slot;
                ++scnt;
            }
            // c >= T + K: shortened zero, contributes 0!
        }
        out.dirty_cnt[i] = scnt;
    }

    // Select exactly e_data_target clean, puncture-free Block-0 parity fibers!
    if (n_dim < d || block_dim < d || n_dim < block_dim) return false;
    const uint32_t q_dim = n_dim - d;
    const uint32_t t_q_dim = block_dim - d;
    if (q_dim > 13u || (q_dim - t_q_dim) > 11u) return false;
    const uint32_t q_T = 1u << t_q_dim;
    const uint32_t n_F = 1u << q_dim;

    uint32_t kept_par_fid[kMaxQuotientTargets]{};
    uint32_t kept_par_cnt = 0u;
    for (uint32_t fid = 0u; fid < q_T && kept_par_cnt < e_data_target; ++fid) {
        bool is_target = false;
        for (uint32_t i = 0u; i < e_target; ++i) {
            if (dirty_fid[i] == fid) {
                is_target = true;
                break;
            }
        }
        if (is_target) continue;
        const uint32_t base_c = ((fid >> 2u) << low_bits) ^ rep4[fid & 3u];
        bool clean_par = true;
        for (uint32_t k = 0u; k < g; ++k) {
            const uint32_t c = base_c ^ u_list[k];
            if (c >= M || erased_mask[K + c] != 0u) {
                clean_par = false;
                break;
            }
        }
        if (clean_par) {
            kept_par_fid[kept_par_cnt++] = fid;
        }
    }
    if (kept_par_cnt != e_data_target) return false;

    // Moore recursion for L_W on the q_dim quotient basis vectors (< 80 scalar multiplies!).
    uint32_t q_idx[16]{};
    q_idx[0] = tau0;
    q_idx[1] = tau1;
    for (uint32_t m = 0u; m + 2u < q_dim; ++m) {
        q_idx[2u + m] = 1u << (low_bits + m);
    }
    uint16_t bw[kMaxQuotientFiberDim]{};
    for (uint32_t k = 0u; k < d; ++k) bw[k] = subspace_pt[beta[k]];
    uint16_t qy[16]{};
    for (uint32_t j = 0u; j < q_dim; ++j) qy[j] = subspace_pt[q_idx[j]];

    for (uint32_t k = 0u; k < d; ++k) {
        const uint16_t mu = bw[k];
        for (uint32_t r = k + 1u; r < d; ++r) {
            bw[r] = tower_mul(bw[r], static_cast<uint16_t>(bw[r] ^ mu), alpha);
        }
        for (uint32_t j = 0u; j < q_dim; ++j) {
            qy[j] = tower_mul(qy[j], static_cast<uint16_t>(qy[j] ^ mu), alpha);
        }
    }

    // Build compact 4-bit nibble XOR tables for fiber_y(fid) (128 B on stack, O(1) lookup!).
    uint16_t qy_lo[16]{}, qy_mid[16]{}, qy_hi[32]{};
    for (uint32_t m = 0u; m < 16u; ++m) {
        uint16_t v0 = 0u, v1 = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            if ((m >> b) & 1u) {
                if (b < q_dim) v0 ^= qy[b];
                if (b + 4u < q_dim) v1 ^= qy[b + 4u];
            }
        }
        qy_lo[m] = v0;
        qy_mid[m] = v1;
    }
    for (uint32_t m = 0u; m < 32u; ++m) {
        uint16_t v2 = 0u;
        for (uint32_t b = 0u; b < 5u; ++b) {
            if (((m >> b) & 1u) && (b + 8u < q_dim)) v2 ^= qy[b + 8u];
        }
        qy_hi[m] = v2;
    }
    auto eval_fiber_y = [&](uint32_t fid) noexcept -> uint16_t {
        return static_cast<uint16_t>(qy_lo[fid & 15u] ^ qy_mid[(fid >> 4u) & 15u] ^
                                     qy_hi[(fid >> 8u) & 31u]);
    };

    // Moore recursion for L_A on A = phi(V_t) (dim = t_q_dim) and block basis (dim = q_dim - t_q_dim).
    const uint32_t blk_dim = q_dim - t_q_dim;
    uint16_t ay[16]{}, by[16]{};
    for (uint32_t j = 0u; j < t_q_dim; ++j) ay[j] = qy[j];
    for (uint32_t b = 0u; b < blk_dim; ++b) by[b] = qy[t_q_dim + b];

    uint16_t log_kappa_A = 0u;
    for (uint32_t k = 0u; k < t_q_dim; ++k) {
        const uint16_t nu = ay[k];
        log_kappa_A = mod65535_add(log_kappa_A, log_tbl[nu]);
        for (uint32_t r = k + 1u; r < t_q_dim; ++r) {
            ay[r] = tower_mul(ay[r], static_cast<uint16_t>(ay[r] ^ nu), alpha);
        }
        for (uint32_t b = 0u; b < blk_dim; ++b) {
            by[b] = tower_mul(by[b], static_cast<uint16_t>(by[b] ^ nu), alpha);
        }
    }

    uint16_t by_lo[16]{}, by_mid[16]{}, by_hi[8]{};
    for (uint32_t m = 0u; m < 16u; ++m) {
        uint16_t v0 = 0u, v1 = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            if ((m >> b) & 1u) {
                if (b < blk_dim) v0 ^= by[b];
                if (b + 4u < blk_dim) v1 ^= by[b + 4u];
            }
        }
        by_lo[m] = v0;
        by_mid[m] = v1;
    }
    for (uint32_t m = 0u; m < 8u; ++m) {
        uint16_t v2 = 0u;
        for (uint32_t b = 0u; b < 3u; ++b) {
            if (((m >> b) & 1u) && (b + 8u < blk_dim)) v2 ^= by[b + 8u];
        }
        by_hi[m] = v2;
    }
    auto eval_blk_LA = [&](uint32_t blk) noexcept -> uint16_t {
        return static_cast<uint16_t>(by_lo[blk & 15u] ^ by_mid[(blk >> 4u) & 15u] ^
                                     by_hi[(blk >> 8u) & 7u]);
    };

    // Retained Block-0 parity label set P has size e_target (= e_par_target + e_data_target).
    uint16_t P_labels[kMaxQuotientTargets]{};
    uint32_t P_cnt = 0u;
    for (uint32_t i = 0u; i < e_target; ++i) {
        if (dirty_fid[i] < q_T) P_labels[P_cnt++] = eval_fiber_y(dirty_fid[i]);
    }
    for (uint32_t i = 0u; i < kept_par_cnt; ++i) {
        P_labels[P_cnt++] = eval_fiber_y(kept_par_fid[i]);
    }
    if (P_cnt != e_target) return false;

    auto eval_log_U = [&](uint32_t fid, uint16_t y) noexcept -> uint16_t {
        uint16_t acc = (fid < q_T) ? log_kappa_A : log_tbl[eval_blk_LA(fid >> t_q_dim)];
        for (uint32_t u = 0u; u < P_cnt; ++u) {
            const uint16_t diff = static_cast<uint16_t>(y ^ P_labels[u]);
            if (diff != 0u) {
                acc = mod65535_sub(acc, log_tbl[diff]);
            }
        }
        return acc;
    };

    uint16_t y_dirty[kMaxQuotientTargets]{};
    uint16_t log_D[kMaxQuotientTargets]{};
    for (uint32_t i = 0u; i < e_target; ++i) {
        y_dirty[i] = eval_fiber_y(dirty_fid[i]);
    }
    for (uint32_t i = 0u; i < e_target; ++i) {
        uint16_t ld = eval_log_U(dirty_fid[i], y_dirty[i]);
        for (uint32_t j = 0u; j < e_target; ++j) {
            if (j != i) ld = mod65535_add(ld, log_tbl[y_dirty[i] ^ y_dirty[j]]);
        }
        log_D[i] = ld;
    }

    uint32_t clean_total = 0u;
    uint32_t batch_total = 0u;
    bool all_byte = true;

    auto emit_clean_fiber = [&](uint32_t fid, bool is_blk0) noexcept -> bool {
        const uint32_t base_c = ((fid >> 2u) << low_bits) ^ rep4[fid & 3u];
        const uint32_t start_clean = clean_total;
        uint32_t f_cnt = 0u;
        if (is_blk0) {
            if (start_clean + g > buf.max_clean_slots) return false;
            for (uint32_t k = 0u; k < g; ++k) {
                buf.clean_slots[start_clean + f_cnt++] = K + (base_c ^ u_list[k]);
            }
        } else {
            // Skip entire shortened blocks in O(1) when base_c's block start >= T + K!
            if (((fid >> t_q_dim) << block_dim) >= T + K) return true;
            for (uint32_t k = 0u; k < g; ++k) {
                const uint32_t c = base_c ^ u_list[k];
                if (c < T + K) {
                    if (start_clean + f_cnt >= buf.max_clean_slots) return false;
                    buf.clean_slots[start_clean + f_cnt++] = c - T;
                }
            }
            if (f_cnt == 0u) return true;
        }
        clean_total = start_clean + f_cnt;

        const uint16_t y = eval_fiber_y(fid);
        uint16_t S_log = eval_log_U(fid, y);
        for (uint32_t j = 0u; j < e_target; ++j) {
            S_log = mod65535_add(S_log, log_tbl[y ^ y_dirty[j]]);
        }

        uint8_t qb[4]{};
        TowerTwiddle qtw[4]{};
        for (uint32_t i = 0u; i < e_target; ++i) {
            const uint16_t lg =
                mod65535_sub(mod65535_sub(S_log, log_D[i]), log_tbl[y ^ y_dirty[i]]);
            const uint16_t qv = exp_tbl[lg];
            const uint8_t w0 = static_cast<uint8_t>(qv & 0xFFu);
            const uint8_t w1 = static_cast<uint8_t>(qv >> 8u);
            if (w1 != 0u) all_byte = false;
            qb[i] = w0;
            const uint8_t k1 = gf256_mul(w1, alpha);
            const uint8_t k2 = static_cast<uint8_t>(w0 ^ w1);
            qtw[i] = TowerTwiddle{w0, k1, k2, classify_tower_twiddle(w0, w1, k1)};
        }

        // Split [start_clean .. start_clean + f_cnt) into L1-DTLB sub-batches of <= max_batch_ptrs!
        for (uint32_t p = 0u; p < f_cnt; p += max_batch_ptrs) {
            const uint32_t bc = ((f_cnt - p) < max_batch_ptrs) ? (f_cnt - p) : max_batch_ptrs;
            if (batch_total >= buf.max_batches) {
                return false;
            }
            buf.batch_off[batch_total] = start_clean + p;
            buf.batch_cnt[batch_total] = static_cast<uint8_t>(bc);
            uint8_t* dst_qb = buf.q_byte_col4 + static_cast<size_t>(batch_total) * 4u;
            for (uint32_t i = 0u; i < 4u; ++i) dst_qb[i] = qb[i];
            if (buf.q_tw_col4) {
                TowerTwiddle* dst_tw = buf.q_tw_col4 + static_cast<size_t>(batch_total) * 4u;
                for (uint32_t i = 0u; i < 4u; ++i) dst_tw[i] = qtw[i];
            }
            ++batch_total;
        }
        return true;
    };

    for (uint32_t i = 0u; i < kept_par_cnt; ++i) {
        if (!emit_clean_fiber(kept_par_fid[i], true)) return false;
    }
    const uint32_t active_data_blocks = ((T + K + T - 1u) >> block_dim);
    const uint32_t max_active_fid =
        (active_data_blocks << t_q_dim) < n_F ? (active_data_blocks << t_q_dim) : n_F;
    for (uint32_t fid = q_T; fid < max_active_fid; ++fid) {
        bool is_target = false;
        for (uint32_t i = 0u; i < e_target; ++i) {
            if (dirty_fid[i] == fid) {
                is_target = true;
                break;
            }
        }
        if (is_target) continue;
        if (!emit_clean_fiber(fid, false)) return false;
    }

    if (!all_byte && !buf.q_tw_col4) return false;

    out.e_target = e_target;
    for (uint32_t i = 0u; i < e_target; ++i) out.target_slots[i] = target_slots[i];
    out.all_byte = all_byte;
    out.dirty_slots = buf.dirty_slots;
    out.num_batches = batch_total;
    out.clean_slots = buf.clean_slots;
    out.batch_off = buf.batch_off;
    out.batch_cnt = buf.batch_cnt;
    out.q_byte_col4 = buf.q_byte_col4;
    out.q_tw_col4 = buf.q_tw_col4;
    return true;
}

static inline bool build_quotient_schedule_gf16(uint32_t K,
                                                uint32_t M,
                                                uint32_t T,
                                                uint32_t n_par,
                                                uint32_t n_dim,
                                                uint32_t block_dim,
                                                const uint8_t* erased_mask,
                                                uint32_t e_d,
                                                uint32_t e_p,
                                                bool recover_all_erased,
                                                uint32_t max_batch_ptrs,
                                                const uint16_t* subspace_pt,
                                                const uint16_t* log_tbl,
                                                const uint16_t* exp_tbl,
                                                uint8_t alpha,
                                                const QuotientScratchBuffers& buf,
                                                QuotientScheduleView& out) noexcept {
    if (e_d == 0u || e_d > kMaxQuotientTargets || e_d + e_p > M) return false;

    uint32_t d_slots[kMaxQuotientTargets]{};
    uint32_t d_coords[kMaxQuotientTargets]{};
    uint32_t di = 0u;
    for (uint32_t j = 0u; j < K && di < e_d; ++j) {
        if (erased_mask[j] != 0u) {
            d_slots[di] = j;
            d_coords[di] = T + j;
            ++di;
        }
    }
    if (di != e_d) return false;

    // 1. Try 1-pass mixed data+parity recovery when RecoverAllErased and e_d + e_p <= 4!
    if (recover_all_erased && e_p > 0u && (e_d + e_p) <= kMaxQuotientTargets) {
        uint32_t m_slots[kMaxQuotientTargets]{};
        uint32_t m_coords[kMaxQuotientTargets]{};
        for (uint32_t i = 0u; i < e_d; ++i) {
            m_slots[i] = d_slots[i];
            m_coords[i] = d_coords[i];
        }
        uint32_t pi = 0u;
        for (uint32_t r = 0u; r < M && pi < e_p; ++r) {
            if (erased_mask[K + r] != 0u) {
                m_slots[e_d + pi] = K + r;
                m_coords[e_d + pi] = r;
                ++pi;
            }
        }
        if (pi == e_p &&
            build_quotient_schedule_gf16_fixed_e(
                K, M, T, n_par, n_dim, block_dim, erased_mask, m_slots, m_coords, e_d + e_p, e_d,
                max_batch_ptrs, subspace_pt, log_tbl, exp_tbl, alpha, buf, out)) {
            out.needs_parity_reencode = false;
            return true;
        }
    }

    // 2. Data-only Quotient Pass 1 (+ optional parity re-encode if recover_all_erased && e_p > 0).
    if (build_quotient_schedule_gf16_fixed_e(K, M, T, n_par, n_dim, block_dim, erased_mask,
                                             d_slots, d_coords, e_d, e_d, max_batch_ptrs,
                                             subspace_pt, log_tbl, exp_tbl, alpha, buf, out)) {
        out.needs_parity_reencode = (e_p > 0u);
        return true;
    }
    return false;
}

static inline uint8_t mod255_add(uint32_t a, uint32_t b) noexcept {
    const uint32_t ca = (a == 255u) ? 0u : a;
    const uint32_t cb = (b == 255u) ? 0u : b;
    const uint32_t s = ca + cb;
    return static_cast<uint8_t>((s >= 255u) ? (s - 255u) : s);
}

static inline uint8_t mod255_sub(uint32_t a, uint32_t b) noexcept {
    const uint32_t ca = (a == 255u) ? 0u : a;
    const uint32_t cb = (b == 255u) ? 0u : b;
    return static_cast<uint8_t>((ca >= cb) ? (ca - cb) : (ca + 255u - cb));
}

// Core GF(2^8) Regime 1 / PortableLCHGF256 Quotient Schedule Builder (n_dim <= 8, g = 8).
static inline CHEETAH_NOINLINE_NOVEC bool build_quotient_schedule_gf8_fixed_e(
    uint32_t K,
    uint32_t M,
    uint32_t T,
    uint32_t n_par,
    uint32_t n_dim,
    uint32_t block_dim,
    const uint8_t* erased_mask,
    const uint32_t* target_slots,
    const uint32_t* target_coords,
    uint32_t e_target,
    uint32_t e_data_target,
    const uint8_t* subspace_pt,
    const QuotientScratchBuffers& buf,
    QuotientScheduleView& out) noexcept {
    const uint32_t d = choose_quotient_fiber_dim(K, M, T, n_dim, e_target);
    if (d != 3u || d + 2u > block_dim || n_dim > 8u) return false;
    constexpr uint32_t g = 8u;
    constexpr uint32_t low_bits = 5u;
    constexpr uint32_t low_mask = 31u;

    uint32_t m0 = 0u, m1 = 0u, tau0 = 0u, tau1 = 0u;
    uint32_t beta[kMaxQuotientFiberDim]{};
    if (!build_separating_subspace(target_coords, e_target, d, n_dim, m0, m1, beta, tau0, tau1)) {
        return false;
    }

    uint8_t u_list[8] = {
        0u,
        static_cast<uint8_t>(beta[0]),
        static_cast<uint8_t>(beta[1]),
        static_cast<uint8_t>(beta[0] ^ beta[1]),
        static_cast<uint8_t>(beta[2]),
        static_cast<uint8_t>(beta[0] ^ beta[2]),
        static_cast<uint8_t>(beta[1] ^ beta[2]),
        static_cast<uint8_t>(beta[0] ^ beta[1] ^ beta[2]),
    };
    const uint32_t rep4[4] = {0u, tau0, tau1, tau0 ^ tau1};

    uint32_t dirty_fid[kMaxQuotientTargets]{};
    uint32_t dirty_total = 0u;
    for (uint32_t i = 0u; i < e_target; ++i) {
        const uint32_t fi = map_coord_to_fid(target_coords[i], low_bits, low_mask, m0, m1);
        dirty_fid[i] = fi;
        const uint32_t base_c = ((fi >> 2u) << low_bits) ^ rep4[fi & 3u];
        out.dirty_off[i] = static_cast<uint16_t>(dirty_total);
        uint16_t scnt = 0u;
        for (uint32_t k = 0u; k < g; ++k) {
            const uint32_t c = base_c ^ u_list[k];
            if (c == target_coords[i]) continue;
            if (c < M) {
                const uint32_t slot = K + c;
                if (erased_mask[slot] != 0u || dirty_total >= buf.max_dirty_slots) return false;
                buf.dirty_slots[dirty_total++] = slot;
                ++scnt;
            } else if (c < T) {
                return false;
            } else if (c < T + K) {
                const uint32_t slot = c - T;
                if (erased_mask[slot] != 0u || dirty_total >= buf.max_dirty_slots) return false;
                buf.dirty_slots[dirty_total++] = slot;
                ++scnt;
            }
        }
        out.dirty_cnt[i] = scnt;
    }

    if (n_dim < d || block_dim < d || n_dim < block_dim) return false;
    const uint32_t q_dim = n_dim - d;      // <= 5 (n_F <= 32)
    const uint32_t t_q_dim = block_dim - d;
    if (q_dim > 5u || (q_dim - t_q_dim) > 3u) return false;
    const uint32_t q_T = 1u << t_q_dim;
    const uint32_t n_F = 1u << q_dim;

    uint32_t kept_par_fid[kMaxQuotientTargets]{};
    uint32_t kept_par_cnt = 0u;
    for (uint32_t fid = 0u; fid < q_T && kept_par_cnt < e_data_target; ++fid) {
        bool is_target = false;
        for (uint32_t i = 0u; i < e_target; ++i) if (dirty_fid[i] == fid) is_target = true;
        if (is_target) continue;
        const uint32_t base_c = ((fid >> 2u) << low_bits) ^ rep4[fid & 3u];
        bool clean_par = true;
        for (uint32_t k = 0u; k < g; ++k) {
            const uint32_t c = base_c ^ u_list[k];
            if (c >= M || erased_mask[K + c] != 0u) {
                clean_par = false;
                break;
            }
        }
        if (clean_par) kept_par_fid[kept_par_cnt++] = fid;
    }
    if (kept_par_cnt != e_data_target) return false;

    uint32_t q_idx[8]{};
    q_idx[0] = tau0;
    q_idx[1] = tau1;
    for (uint32_t m = 0u; m + 2u < q_dim; ++m) q_idx[2u + m] = 1u << (low_bits + m);

    uint8_t bw[3] = {subspace_pt[beta[0]], subspace_pt[beta[1]], subspace_pt[beta[2]]};
    uint8_t qy[8]{};
    for (uint32_t j = 0u; j < q_dim; ++j) qy[j] = subspace_pt[q_idx[j]];

    for (uint32_t k = 0u; k < 3u; ++k) {
        const uint8_t mu = bw[k];
        for (uint32_t r = k + 1u; r < 3u; ++r) bw[r] = gf256_mul(bw[r], static_cast<uint8_t>(bw[r] ^ mu));
        for (uint32_t j = 0u; j < q_dim; ++j) qy[j] = gf256_mul(qy[j], static_cast<uint8_t>(qy[j] ^ mu));
    }

    uint8_t fiber_y[32]{};
    for (uint32_t bit = 0u; bit < q_dim; ++bit) {
        const uint32_t w = 1u << bit;
        for (uint32_t i = 0u; i < w; ++i) fiber_y[i + w] = static_cast<uint8_t>(fiber_y[i] ^ qy[bit]);
    }

    const uint32_t blk_dim = q_dim - t_q_dim;
    uint8_t ay[8]{}, by[8]{};
    for (uint32_t j = 0u; j < t_q_dim; ++j) ay[j] = qy[j];
    for (uint32_t b = 0u; b < blk_dim; ++b) by[b] = qy[t_q_dim + b];

    uint8_t log_kappa_A = 0u;
    for (uint32_t k = 0u; k < t_q_dim; ++k) {
        const uint8_t nu = ay[k];
        log_kappa_A = mod255_add(log_kappa_A, kGF256Tables.log_table[nu]);
        for (uint32_t r = k + 1u; r < t_q_dim; ++r) ay[r] = gf256_mul(ay[r], static_cast<uint8_t>(ay[r] ^ nu));
        for (uint32_t b = 0u; b < blk_dim; ++b) by[b] = gf256_mul(by[b], static_cast<uint8_t>(by[b] ^ nu));
    }
    uint8_t blk_LA[16]{};
    for (uint32_t bit = 0u; bit < blk_dim; ++bit) {
        const uint32_t w = 1u << bit;
        for (uint32_t i = 0u; i < w; ++i) blk_LA[i + w] = static_cast<uint8_t>(blk_LA[i] ^ by[bit]);
    }

    uint8_t P_labels[kMaxQuotientTargets]{};
    uint32_t P_cnt = 0u;
    for (uint32_t i = 0u; i < e_target; ++i) {
        if (dirty_fid[i] < q_T) P_labels[P_cnt++] = fiber_y[dirty_fid[i]];
    }
    for (uint32_t i = 0u; i < kept_par_cnt; ++i) P_labels[P_cnt++] = fiber_y[kept_par_fid[i]];
    if (P_cnt != e_target) return false;

    auto eval_log_U = [&](uint32_t fid, uint8_t y) noexcept -> uint8_t {
        uint8_t acc = (fid < q_T) ? log_kappa_A : kGF256Tables.log_table[blk_LA[fid >> t_q_dim]];
        for (uint32_t u = 0u; u < P_cnt; ++u) {
            const uint8_t diff = static_cast<uint8_t>(y ^ P_labels[u]);
            if (diff != 0u) acc = mod255_sub(acc, kGF256Tables.log_table[diff]);
        }
        return acc;
    };

    uint8_t y_dirty[kMaxQuotientTargets]{};
    uint8_t log_D[kMaxQuotientTargets]{};
    for (uint32_t i = 0u; i < e_target; ++i) y_dirty[i] = fiber_y[dirty_fid[i]];
    for (uint32_t i = 0u; i < e_target; ++i) {
        uint8_t ld = eval_log_U(dirty_fid[i], y_dirty[i]);
        for (uint32_t j = 0u; j < e_target; ++j) {
            if (j != i) ld = mod255_add(ld, kGF256Tables.log_table[y_dirty[i] ^ y_dirty[j]]);
        }
        log_D[i] = ld;
    }

    uint32_t clean_total = 0u;
    uint32_t batch_total = 0u;
    auto emit_clean_fiber = [&](uint32_t fid, bool is_blk0) noexcept -> bool {
        const uint32_t base_c = ((fid >> 2u) << low_bits) ^ rep4[fid & 3u];
        uint32_t f_slots[8];
        uint32_t f_cnt = 0u;
        if (is_blk0) {
            for (uint32_t k = 0u; k < g; ++k) f_slots[f_cnt++] = K + (base_c ^ u_list[k]);
        } else {
            for (uint32_t k = 0u; k < g; ++k) {
                const uint32_t c = base_c ^ u_list[k];
                if (c < T + K) f_slots[f_cnt++] = c - T;
            }
            if (f_cnt == 0u) return true;
        }
        if (batch_total >= buf.max_batches || clean_total + f_cnt > buf.max_clean_slots) return false;

        const uint8_t y = fiber_y[fid];
        uint8_t S_log = eval_log_U(fid, y);
        for (uint32_t j = 0u; j < e_target; ++j) {
            S_log = mod255_add(S_log, kGF256Tables.log_table[y ^ y_dirty[j]]);
        }
        buf.batch_off[batch_total] = clean_total;
        buf.batch_cnt[batch_total] = static_cast<uint8_t>(f_cnt);
        for (uint32_t u = 0u; u < f_cnt; ++u) buf.clean_slots[clean_total++] = f_slots[u];
        uint8_t* dst_qb = buf.q_byte_col4 + static_cast<size_t>(batch_total) * 4u;
        for (uint32_t i = 0u; i < e_target; ++i) {
            const uint8_t lg =
                mod255_sub(mod255_sub(S_log, log_D[i]), kGF256Tables.log_table[y ^ y_dirty[i]]);
            dst_qb[i] = kGF256Tables.exp_table[lg];
        }
        for (uint32_t i = e_target; i < 4u; ++i) dst_qb[i] = 0u;
        ++batch_total;
        return true;
    };

    for (uint32_t i = 0u; i < kept_par_cnt; ++i) {
        if (!emit_clean_fiber(kept_par_fid[i], true)) return false;
    }
    for (uint32_t fid = q_T; fid < n_F; ++fid) {
        bool is_target = false;
        for (uint32_t i = 0u; i < e_target; ++i) if (dirty_fid[i] == fid) is_target = true;
        if (is_target) continue;
        if (!emit_clean_fiber(fid, false)) return false;
    }
    (void)n_par;

    out.e_target = e_target;
    for (uint32_t i = 0u; i < e_target; ++i) out.target_slots[i] = target_slots[i];
    out.all_byte = true;
    out.dirty_slots = buf.dirty_slots;
    out.num_batches = batch_total;
    out.clean_slots = buf.clean_slots;
    out.batch_off = buf.batch_off;
    out.batch_cnt = buf.batch_cnt;
    out.q_byte_col4 = buf.q_byte_col4;
    out.q_tw_col4 = nullptr;
    return true;
}

static inline bool build_quotient_schedule_gf8(uint32_t K,
                                               uint32_t M,
                                               uint32_t T,
                                               uint32_t n_par,
                                               uint32_t n_dim,
                                               uint32_t block_dim,
                                               const uint8_t* erased_mask,
                                               uint32_t e_d,
                                               uint32_t e_p,
                                               bool recover_all_erased,
                                               const uint8_t* subspace_pt,
                                               const QuotientScratchBuffers& buf,
                                               QuotientScheduleView& out) noexcept {
    if (e_d == 0u || e_d > kMaxQuotientTargets || e_d + e_p > M) return false;
    uint32_t d_slots[kMaxQuotientTargets]{};
    uint32_t d_coords[kMaxQuotientTargets]{};
    uint32_t di = 0u;
    for (uint32_t j = 0u; j < K && di < e_d; ++j) {
        if (erased_mask[j] != 0u) {
            d_slots[di] = j;
            d_coords[di] = T + j;
            ++di;
        }
    }
    if (di != e_d) return false;

    if (recover_all_erased && e_p > 0u && (e_d + e_p) <= kMaxQuotientTargets) {
        uint32_t m_slots[kMaxQuotientTargets]{};
        uint32_t m_coords[kMaxQuotientTargets]{};
        for (uint32_t i = 0u; i < e_d; ++i) {
            m_slots[i] = d_slots[i];
            m_coords[i] = d_coords[i];
        }
        uint32_t pi = 0u;
        for (uint32_t r = 0u; r < M && pi < e_p; ++r) {
            if (erased_mask[K + r] != 0u) {
                m_slots[e_d + pi] = K + r;
                m_coords[e_d + pi] = r;
                ++pi;
            }
        }
        if (pi == e_p &&
            build_quotient_schedule_gf8_fixed_e(K, M, T, n_par, n_dim, block_dim, erased_mask,
                                                m_slots, m_coords, e_d + e_p, e_d, subspace_pt,
                                                buf, out)) {
            out.needs_parity_reencode = false;
            return true;
        }
    }

    if (build_quotient_schedule_gf8_fixed_e(K, M, T, n_par, n_dim, block_dim, erased_mask, d_slots,
                                            d_coords, e_d, e_d, subspace_pt, buf, out)) {
        out.needs_parity_reencode = (e_p > 0u);
        return true;
    }
    return false;
}

}  // namespace cheetah_core::quotient_repair
