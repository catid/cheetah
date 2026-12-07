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
#include <atomic>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "shard_ec/shard_ec_kernels.hpp"

namespace fafft {

using namespace r2a;

namespace {

struct V4cPtrSlice {
    const uint8_t* const* u8 = nullptr;
    const void* const* vp = nullptr;

    inline const uint8_t* get(uint32_t idx) const noexcept {
        return u8 ? u8[idx] : static_cast<const uint8_t*>(vp[idx]);
    }
};

struct V4cVerifyCtx {
    const shard_ec::ShardECKernelTable* sec = nullptr;
    std::atomic<uint32_t>* mismatch = nullptr;
};

inline uint32_t sec_isa_tier_from_r2a_name_4c(const char* name) noexcept {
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

// Contiguous row-range partitioning aligned to 64B cache lines (0 false sharing at p=32B!)
inline void split_range_aligned(size_t n_rows, size_t row_bytes,
                                uint32_t tid, uint32_t team_size,
                                size_t& beg, size_t& end) noexcept {
    if (team_size <= 1u) {
        beg = 0u;
        end = n_rows;
        return;
    }
    const size_t gran = (row_bytes < 64u && (n_rows & 1u) == 0u) ? 2u : 1u;
    const size_t units = n_rows / gran;
    beg = ((units * static_cast<size_t>(tid)) / static_cast<size_t>(team_size)) * gran;
    end = ((units * static_cast<size_t>(tid + 1u)) / static_cast<size_t>(team_size)) * gran;
}

struct alignas(16) V16 { uint64_t a, b; };
inline V16 v16_load(const uint8_t* p) noexcept { V16 v; std::memcpy(&v, p, 16u); return v; }
inline void v16_store(uint8_t* p, V16 v) noexcept { std::memcpy(p, &v, 16u); }
inline V16 v16_xor(V16 u, V16 v) noexcept { return {u.a ^ v.a, u.b ^ v.b}; }

// Register-resident 16-row Taylor-expand (shift_deg=2) fused with even/odd A/B split.
// 100% baseline-ISA C++20 (0 intrinsics); peak 12 live 128b regs (0 XMM spills!), 1 memory pass!
inline void taylor_expand_s2_leaf16_split(const uint8_t* __restrict src,
                                          uint8_t* __restrict dstA,
                                          uint8_t* __restrict dstB,
                                          size_t p) noexcept {
    for (size_t off = 0u; off + 16u <= p; off += 16u) {
        const uint8_t* s = src + off;
        uint8_t* a = dstA + off;
        uint8_t* b = dstB + off;
        V16 r4  = v16_load(s + 4u  * p), r5  = v16_load(s + 5u  * p);
        V16 r6  = v16_load(s + 6u  * p), r7  = v16_load(s + 7u  * p);
        V16 r8  = v16_load(s + 8u  * p), r9  = v16_load(s + 9u  * p);
        V16 r10 = v16_load(s + 10u * p), r11 = v16_load(s + 11u * p);
        V16 r12 = v16_load(s + 12u * p), r13 = v16_load(s + 13u * p);
        V16 r14 = v16_load(s + 14u * p), r15 = v16_load(s + 15u * p);
        // Level sz=16 (half=8, step=4)
        r8  = v16_xor(r8,  r12); r9  = v16_xor(r9,  r13);
        r10 = v16_xor(r10, r14); r11 = v16_xor(r11, r15);
        r4  = v16_xor(r4,  r8);  r5  = v16_xor(r5,  r9);
        r6  = v16_xor(r6,  r10); r7  = v16_xor(r7,  r11);
        // Finish upper half [8..15] immediately (frees 8 regs!)
        r12 = v16_xor(r12, r14); r13 = v16_xor(r13, r15);
        r10 = v16_xor(r10, r12); r11 = v16_xor(r11, r13);
        r10 = v16_xor(r10, r11); r9  = v16_xor(r9,  r10);
        r14 = v16_xor(r14, r15); r13 = v16_xor(r13, r14);
        v16_store(a + 4u * p, r8);  v16_store(a + 5u * p, r10);
        v16_store(a + 6u * p, r12); v16_store(a + 7u * p, r14);
        v16_store(b + 4u * p, r9);  v16_store(b + 5u * p, r11);
        v16_store(b + 6u * p, r13); v16_store(b + 7u * p, r15);
        // Load & finish lower half [0..7] (only 8 regs live!)
        const V16 r0 = v16_load(s + 0u * p);
        V16 r1 = v16_load(s + 1u * p), r2 = v16_load(s + 2u * p), r3 = v16_load(s + 3u * p);
        r4 = v16_xor(r4, r6); r5 = v16_xor(r5, r7);
        r2 = v16_xor(r2, r4); r3 = v16_xor(r3, r5);
        r2 = v16_xor(r2, r3); r1 = v16_xor(r1, r2);
        r6 = v16_xor(r6, r7); r5 = v16_xor(r5, r6);
        v16_store(a + 0u * p, r0); v16_store(a + 1u * p, r2);
        v16_store(a + 2u * p, r4); v16_store(a + 3u * p, r6);
        v16_store(b + 0u * p, r1); v16_store(b + 1u * p, r3);
        v16_store(b + 2u * p, r5); v16_store(b + 3u * p, r7);
    }
}

// Register-resident 16-row even/odd A/B merge fused with Taylor-unexpand (shift_deg=2).
// Peak 12 live 128b regs (0 XMM spills!), 1 memory pass!
inline void taylor_unexpand_s2_leaf16_merge(uint8_t* __restrict dst,
                                            const uint8_t* __restrict srcA,
                                            const uint8_t* __restrict srcB,
                                            size_t p) noexcept {
    for (size_t off = 0u; off + 16u <= p; off += 16u) {
        uint8_t* d = dst + off;
        const uint8_t* a = srcA + off;
        const uint8_t* b = srcB + off;
        const V16 r0 = v16_load(a + 0u * p);
        V16 r1 = v16_load(b + 0u * p), r2 = v16_load(a + 1u * p), r3 = v16_load(b + 1u * p);
        V16 r4 = v16_load(a + 2u * p), r5 = v16_load(b + 2u * p);
        V16 r6 = v16_load(a + 3u * p), r7 = v16_load(b + 3u * p);
        // Lower half [0..7] sz=4 & sz=8 reverse; d0..d3 are final immediately!
        r1 = v16_xor(r1, r2); r2 = v16_xor(r2, r3);
        r5 = v16_xor(r5, r6); r6 = v16_xor(r6, r7);
        r2 = v16_xor(r2, r4); r3 = v16_xor(r3, r5);
        r4 = v16_xor(r4, r6); r5 = v16_xor(r5, r7);
        v16_store(d + 0u * p, r0); v16_store(d + 1u * p, r1);
        v16_store(d + 2u * p, r2); v16_store(d + 3u * p, r3);
        // Load upper half [8..15] (total 12 regs live!)
        V16 r8  = v16_load(a + 4u * p), r9  = v16_load(b + 4u * p);
        V16 r10 = v16_load(a + 5u * p), r11 = v16_load(b + 5u * p);
        V16 r12 = v16_load(a + 6u * p), r13 = v16_load(b + 6u * p);
        V16 r14 = v16_load(a + 7u * p), r15 = v16_load(b + 7u * p);
        r9  = v16_xor(r9,  r10); r10 = v16_xor(r10, r11);
        r13 = v16_xor(r13, r14); r14 = v16_xor(r14, r15);
        r10 = v16_xor(r10, r12); r11 = v16_xor(r11, r13);
        r12 = v16_xor(r12, r14); r13 = v16_xor(r13, r15);
        // Level sz=16 reverse
        r4  = v16_xor(r4,  r8);  r5  = v16_xor(r5,  r9);
        r6  = v16_xor(r6,  r10); r7  = v16_xor(r7,  r11);
        r8  = v16_xor(r8,  r12); r9  = v16_xor(r9,  r13);
        r10 = v16_xor(r10, r14); r11 = v16_xor(r11, r15);
        v16_store(d + 4u  * p, r4);  v16_store(d + 5u  * p, r5);
        v16_store(d + 6u  * p, r6);  v16_store(d + 7u  * p, r7);
        v16_store(d + 8u  * p, r8);  v16_store(d + 9u  * p, r9);
        v16_store(d + 10u * p, r10); v16_store(d + 11u * p, r11);
        v16_store(d + 12u * p, r12); v16_store(d + 13u * p, r13);
        v16_store(d + 14u * p, r14); v16_store(d + 15u * p, r15);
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

inline bool bitset_get(const uint8_t* bs, uint32_t idx) noexcept {
    return ((bs[idx >> 3] >> (idx & 7u)) & 1u) != 0u;
}

inline void bitset_set(uint8_t* bs, uint32_t idx) noexcept {
    bs[idx >> 3] = static_cast<uint8_t>(bs[idx >> 3] | static_cast<uint8_t>(1u << (idx & 7u)));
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
    uint32_t hw_num_ccds = 1u;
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
    // Row-Major SIMD-Accelerated Locator Transforms (100% R2ADispatch!)
    // ------------------------------------------------------------------------
    void taylor_expand_scalar(uint8_t* a, size_t n, size_t shift_deg) const noexcept {
        if (n <= shift_deg) return;
        const size_t half = n >> 1;
        const size_t step = half / shift_deg;
        xor_bytes_safe(a + half, a + (n - step), step);
        xor_bytes_safe(a + step, a + half, half - step);
        taylor_expand_scalar(a, half, shift_deg);
        taylor_expand_scalar(a + half, half, shift_deg);
    }

    void taylor_unexpand_scalar(uint8_t* a, size_t n, size_t shift_deg) const noexcept {
        if (n <= shift_deg) return;
        const size_t half = n >> 1;
        const size_t step = half / shift_deg;
        taylor_unexpand_scalar(a, half, shift_deg);
        taylor_unexpand_scalar(a + half, half, shift_deg);
        xor_bytes_safe(a + step, a + half, half - step);
        xor_bytes_safe(a + half, a + (n - step), step);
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

    // Row-major SIMD single_a2 inverse from GF(2^16) (when B_ev == 0, leaf coset locator; sc_131072 >= 64 KiB)
    CHEETAH_NOINLINE_NOVEC
    void scalar_a2_inverse_from_gf16(const uint16_t* vals16, uint8_t a2,
                                     uint8_t* poly_out_65536, uint8_t* sc_131072) const noexcept {
        uint8_t* A_t = sc_131072;             // [k=0..255][m1=0..127]
        uint8_t* A_buf = sc_131072 + 32768u;  // [m1=0..127][k=0..255]
        for (uint32_t j = 0u; j < 128u; ++j) {
            uint8_t* r0 = A_t + static_cast<size_t>(2u * j) * 128u;
            uint8_t* r1 = r0 + 128u;
            for (uint32_t m1 = 0u; m1 < 128u; ++m1) {
                const uint32_t pos = (m1 << 7) | j;
                const uint16_t v = vals16[pos];
                const uint8_t hi = tower_hi(v);
                r0[m1] = static_cast<uint8_t>(tower_lo(v) ^ gf256_mul(y0_star[pos], hi));
                r1[m1] = hi;
            }
        }
        gf8_lch_ifft_slab(ctx_low128, A_t, 256u, 128u, 0u, 128u, kopts);
        gf8_lch_ifft_slab(ctx_low128, A_t + 128u, 256u, 128u, 0u, 128u, kopts);
        cantor_to_monomial_gf256_avx2(A_t, 128u, 128u, 256u);

        // Cache-blocked 16x16 transpose + unscale by inv_pow_tab[t1][k]: A_t[k][m1] -> A_buf[m1][k]
        for (uint32_t m0 = 0u; m0 < 128u; m0 += 16u) {
            for (uint32_t k0 = 0u; k0 < 256u; k0 += 16u) {
                for (uint32_t m1 = m0; m1 < m0 + 16u; ++m1) {
                    const uint8_t t1 = ctx_t1.points[m1];
                    const auto& iptab = inv_pow_tab[t1];
                    uint8_t* dst = A_buf + static_cast<size_t>(m1) * 256u + k0;
                    for (uint32_t dk = 0u; dk < 16u; ++dk) {
                        const uint32_t k = k0 + dk;
                        dst[dk] = gf256_mul(A_t[static_cast<size_t>(k) * 128u + m1], iptab[k]);
                    }
                }
            }
        }
        gf8_lch_ifft_slab(ctx_t1, A_buf, 256u, 256u, 0u, 128u, kopts);
        cantor_to_monomial_gf256_avx2(A_buf, 256u, 256u, 128u);
        taylor_unexpand_scalar(A_buf, 32768u, 256u);
        for (uint32_t m = 0u; m < 32768u; ++m) {
            poly_out_65536[2u * m] = A_buf[m];
            poly_out_65536[2u * m + 1u] = 0u;
        }
        taylor_unexpand_scalar(poly_out_65536, 65536u, 2u);
        if (a2 != 1u) {
            const auto& iptab = inv_pow_tab[a2];
            uint32_t rem = 0u;
            for (uint32_t k = 0u; k < 65536u; ++k) {
                poly_out_65536[k] = gf256_mul(poly_out_65536[k], iptab[rem]);
                if (++rem == 255u) rem = 0u;
            }
        }
    }

    // Row-major SIMD single_a2 forward -> exact GF(2^32) point evaluations (sc_131072 = 128 KiB)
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
            uint32_t rem = 0u;
            for (uint32_t k = 0u; k < 65536u; ++k) {
                q[k] = gf256_mul(poly_65536[k], ptab[rem]);
                if (++rem == 255u) rem = 0u;
            }
        }
        taylor_expand_scalar(q, 65536u, 2u);
        for (uint32_t m = 0u; m < 32768u; ++m) {
            A_buf[m] = q[2u * m];
            B_buf[m] = q[2u * m + 1u];
        }
        taylor_expand_scalar(A_buf, 32768u, 256u);
        taylor_expand_scalar(B_buf, 32768u, 256u);

        // In-place SIMD m2c(128) + LCH_FFT(ctx_t1, 128) across all 256 columns simultaneously!
        monomial_to_cantor_gf256_avx2(A_buf, 256u, 256u, 128u);
        monomial_to_cantor_gf256_avx2(B_buf, 256u, 256u, 128u);
        gf8_lch_fft_slab(ctx_t1, A_buf, 256u, 256u, 0u, 128u, kopts);
        gf8_lch_fft_slab(ctx_t1, B_buf, 256u, 256u, 0u, 128u, kopts);

        // Reuse dead q as A_t[256][128] + B_t[256][128]: 16x16 blocked transpose + scale by pow_tab[t1][k]
        uint8_t* A_t = q;
        uint8_t* B_t = q + 32768u;
        for (uint32_t m0 = 0u; m0 < 128u; m0 += 16u) {
            for (uint32_t k0 = 0u; k0 < 256u; k0 += 16u) {
                for (uint32_t m1 = m0; m1 < m0 + 16u; ++m1) {
                    const uint8_t t1 = ctx_t1.points[m1];
                    const auto& ptab = pow_tab[t1];
                    const uint8_t* sa = A_buf + static_cast<size_t>(m1) * 256u + k0;
                    const uint8_t* sb = B_buf + static_cast<size_t>(m1) * 256u + k0;
                    for (uint32_t dk = 0u; dk < 16u; ++dk) {
                        const uint32_t k = k0 + dk;
                        const uint8_t scv = ptab[k];
                        A_t[static_cast<size_t>(k) * 128u + m1] = gf256_mul(sa[dk], scv);
                        B_t[static_cast<size_t>(k) * 128u + m1] = gf256_mul(sb[dk], scv);
                    }
                }
            }
        }
        monomial_to_cantor_gf256_avx2(A_t, 128u, 128u, 256u);
        monomial_to_cantor_gf256_avx2(B_t, 128u, 128u, 256u);
        gf8_lch_fft_slab(ctx_low128, A_t, 256u, 128u, 0u, 128u, kopts);
        gf8_lch_fft_slab(ctx_low128, A_t + 128u, 256u, 128u, 0u, 128u, kopts);
        gf8_lch_fft_slab(ctx_low128, B_t, 256u, 128u, 0u, 128u, kopts);
        gf8_lch_fft_slab(ctx_low128, B_t + 128u, 256u, 128u, 0u, 128u, kopts);

        for (uint32_t j = 0u; j < 128u; ++j) {
            const uint8_t* ra0 = A_t + static_cast<size_t>(2u * j) * 128u;
            const uint8_t* ra1 = ra0 + 128u;
            const uint8_t* rb0 = B_t + static_cast<size_t>(2u * j) * 128u;
            const uint8_t* rb1 = rb0 + 128u;
            for (uint32_t m1 = 0u; m1 < 128u; ++m1) {
                const uint32_t pos = (m1 << 7) | j;
                const uint8_t y0s = y0_star[pos];
                const uint8_t a1v = ra1[m1];
                const uint8_t b1v = rb1[m1];
                const uint16_t A_pt = tower_pack(static_cast<uint8_t>(ra0[m1] ^ gf256_mul(y0s, a1v)), a1v);
                const uint16_t B_pt = tower_pack(static_cast<uint8_t>(rb0[m1] ^ gf256_mul(y0s, b1v)), b1v);
                const uint16_t L0 = static_cast<uint16_t>(A_pt ^ tower_mul(x_tilde_a01[pos], B_pt, alpha));
                out_gf32_16384[pos] = gf32_pack(L0, B_pt);
            }
        }
    }

    // Row-major SIMD single_a2 inverse from general GF(2^32) evaluations (sc_131072 = 128 KiB)
    CHEETAH_NOINLINE_NOVEC
    void scalar_a2_inverse_from_gf32(const uint32_t* vals32, uint8_t a2,
                                     uint8_t* poly_out_65536, uint8_t* sc_131072) const noexcept {
        uint8_t* A_t = sc_131072;
        uint8_t* B_t = sc_131072 + 32768u;
        uint8_t* A_buf = sc_131072 + 65536u;
        uint8_t* B_buf = A_buf + 32768u;
        for (uint32_t j = 0u; j < 128u; ++j) {
            uint8_t* ra0 = A_t + static_cast<size_t>(2u * j) * 128u;
            uint8_t* ra1 = ra0 + 128u;
            uint8_t* rb0 = B_t + static_cast<size_t>(2u * j) * 128u;
            uint8_t* rb1 = rb0 + 128u;
            for (uint32_t m1 = 0u; m1 < 128u; ++m1) {
                const uint32_t pos = (m1 << 7) | j;
                const uint32_t v = vals32[pos];
                const uint16_t B_pt = gf32_hi(v);
                const uint16_t A_pt = static_cast<uint16_t>(gf32_lo(v) ^ tower_mul(x_tilde_a01[pos], B_pt, alpha));
                const uint8_t y0s = y0_star[pos];
                const uint8_t ah = tower_hi(A_pt);
                const uint8_t bh = tower_hi(B_pt);
                ra0[m1] = static_cast<uint8_t>(tower_lo(A_pt) ^ gf256_mul(y0s, ah));
                ra1[m1] = ah;
                rb0[m1] = static_cast<uint8_t>(tower_lo(B_pt) ^ gf256_mul(y0s, bh));
                rb1[m1] = bh;
            }
        }
        gf8_lch_ifft_slab(ctx_low128, A_t, 256u, 128u, 0u, 128u, kopts);
        gf8_lch_ifft_slab(ctx_low128, A_t + 128u, 256u, 128u, 0u, 128u, kopts);
        gf8_lch_ifft_slab(ctx_low128, B_t, 256u, 128u, 0u, 128u, kopts);
        gf8_lch_ifft_slab(ctx_low128, B_t + 128u, 256u, 128u, 0u, 128u, kopts);
        cantor_to_monomial_gf256_avx2(A_t, 128u, 128u, 256u);
        cantor_to_monomial_gf256_avx2(B_t, 128u, 128u, 256u);

        for (uint32_t m0 = 0u; m0 < 128u; m0 += 16u) {
            for (uint32_t k0 = 0u; k0 < 256u; k0 += 16u) {
                for (uint32_t m1 = m0; m1 < m0 + 16u; ++m1) {
                    const uint8_t t1 = ctx_t1.points[m1];
                    const auto& iptab = inv_pow_tab[t1];
                    uint8_t* da = A_buf + static_cast<size_t>(m1) * 256u + k0;
                    uint8_t* db = B_buf + static_cast<size_t>(m1) * 256u + k0;
                    for (uint32_t dk = 0u; dk < 16u; ++dk) {
                        const uint32_t k = k0 + dk;
                        const uint8_t isc = iptab[k];
                        da[dk] = gf256_mul(A_t[static_cast<size_t>(k) * 128u + m1], isc);
                        db[dk] = gf256_mul(B_t[static_cast<size_t>(k) * 128u + m1], isc);
                    }
                }
            }
        }
        gf8_lch_ifft_slab(ctx_t1, A_buf, 256u, 256u, 0u, 128u, kopts);
        gf8_lch_ifft_slab(ctx_t1, B_buf, 256u, 256u, 0u, 128u, kopts);
        cantor_to_monomial_gf256_avx2(A_buf, 256u, 256u, 128u);
        cantor_to_monomial_gf256_avx2(B_buf, 256u, 256u, 128u);
        taylor_unexpand_scalar(A_buf, 32768u, 256u);
        taylor_unexpand_scalar(B_buf, 32768u, 256u);
        for (uint32_t m = 0u; m < 32768u; ++m) {
            poly_out_65536[2u * m] = A_buf[m];
            poly_out_65536[2u * m + 1u] = B_buf[m];
        }
        taylor_unexpand_scalar(poly_out_65536, 65536u, 2u);
        if (a2 != 1u) {
            const auto& iptab = inv_pow_tab[a2];
            uint32_t rem = 0u;
            for (uint32_t k = 0u; k < 65536u; ++k) {
                poly_out_65536[k] = gf256_mul(poly_out_65536[k], iptab[rem]);
                if (++rem == 255u) rem = 0u;
            }
        }
    }

    // Row-major SIMD full GF(2^16) forward on ALL 65,536 points (for a_2 = 0 top merge!)
    CHEETAH_NOINLINE_NOVEC
    void scalar_full_fq2_forward_all(const uint8_t* poly_65536, uint16_t* out_65536,
                                     uint8_t* sc_131072) const noexcept {
        uint8_t* buf = sc_131072;             // [m1=0..255][k=0..255]
        uint8_t* t_mat = sc_131072 + 65536u;  // [k=0..255][m1=0..255]
        std::memcpy(buf, poly_65536, 65536u);
        taylor_expand_scalar(buf, 65536u, 256u);
        monomial_to_cantor_gf256_avx2(buf, 256u, 256u, 256u);
        gf8_lch_fft_slab(ctx_q, buf, 256u, 256u, 0u, 256u, kopts);

        uint8_t c_zero[256];
        for (uint32_t m0 = 0u; m0 < 256u; m0 += 16u) {
            for (uint32_t k0 = 0u; k0 < 256u; k0 += 16u) {
                for (uint32_t m1 = m0; m1 < m0 + 16u; ++m1) {
                    const uint8_t a1 = ctx_q.points[m1];
                    const uint8_t* src = buf + static_cast<size_t>(m1) * 256u + k0;
                    if (a1 == 0u) {
                        for (uint32_t dk = 0u; dk < 16u; ++dk) {
                            c_zero[k0 + dk] = src[dk];
                            t_mat[static_cast<size_t>(k0 + dk) * 256u + m1] = 0u;
                        }
                    } else {
                        const auto& ptab = pow_tab[a1];
                        for (uint32_t dk = 0u; dk < 16u; ++dk) {
                            const uint32_t k = k0 + dk;
                            t_mat[static_cast<size_t>(k) * 256u + m1] = gf256_mul(src[dk], ptab[k]);
                        }
                    }
                }
            }
        }
        m2c_scalar(c_zero, 256u);
        lch_fft_scalar(ctx_q, c_zero, 0u, 256u);
        for (uint32_t j = 0u; j < 256u; ++j) {
            out_65536[tower_pack(ctx_q.points[j], 0u)] = static_cast<uint16_t>(c_zero[j]);
        }

        monomial_to_cantor_gf256_avx2(t_mat, 256u, 256u, 256u);
        gf8_lch_fft_slab(ctx_low128, t_mat, 512u, 256u, 0u, 128u, kopts);
        gf8_lch_fft_slab(ctx_low128, t_mat + 256u, 512u, 256u, 0u, 128u, kopts);
        for (uint32_t j = 0u; j < 128u; ++j) {
            const uint8_t yt = y0_base[j];
            const uint8_t* r0 = t_mat + static_cast<size_t>(2u * j) * 256u;
            const uint8_t* r1 = r0 + 256u;
            for (uint32_t m1 = 0u; m1 < 256u; ++m1) {
                const uint8_t a1 = ctx_q.points[m1];
                if (a1 == 0u) continue;
                const uint8_t y0 = gf256_mul(a1, yt);
                const uint8_t e1 = r1[m1];
                const uint16_t v = tower_pack(static_cast<uint8_t>(r0[m1] ^ gf256_mul(yt, e1)), e1);
                out_65536[tower_pack(y0, a1)] = v;
                out_65536[tower_pack(static_cast<uint8_t>(y0 ^ a1), a1)] = tower_frobenius(v);
            }
        }
    }

    // Row-major SIMD full GF(2^16) inverse from ALL 65,536 points (for a_2 = 0 top merge & Lambda_H!)
    CHEETAH_NOINLINE_NOVEC
    void scalar_full_fq2_inverse_all(const uint16_t* vals_65536, uint8_t* poly_out_65536,
                                     uint8_t* sc_131072) const noexcept {
        uint8_t* t_mat = sc_131072;  // [k=0..255][m1=0..255]
        uint32_t zero_m1 = 0u;
        for (uint32_t j = 0u; j < 128u; ++j) {
            const uint8_t yt = y0_base[j];
            uint8_t* r0 = t_mat + static_cast<size_t>(2u * j) * 256u;
            uint8_t* r1 = r0 + 256u;
            for (uint32_t m1 = 0u; m1 < 256u; ++m1) {
                const uint8_t a1 = ctx_q.points[m1];
                if (a1 == 0u) {
                    zero_m1 = m1;
                    r0[m1] = 0u;
                    r1[m1] = 0u;
                } else {
                    const uint8_t y0 = gf256_mul(a1, yt);
                    const uint16_t v = vals_65536[tower_pack(y0, a1)];
                    const uint8_t vh = tower_hi(v);
                    r0[m1] = static_cast<uint8_t>(tower_lo(v) ^ gf256_mul(yt, vh));
                    r1[m1] = vh;
                }
            }
        }
        gf8_lch_ifft_slab(ctx_low128, t_mat, 512u, 256u, 0u, 128u, kopts);
        gf8_lch_ifft_slab(ctx_low128, t_mat + 256u, 512u, 256u, 0u, 128u, kopts);
        cantor_to_monomial_gf256_avx2(t_mat, 256u, 256u, 256u);

        for (uint32_t m0 = 0u; m0 < 256u; m0 += 16u) {
            for (uint32_t k0 = 0u; k0 < 256u; k0 += 16u) {
                for (uint32_t m1 = m0; m1 < m0 + 16u; ++m1) {
                    const uint8_t a1 = ctx_q.points[m1];
                    if (a1 == 0u) continue;
                    const auto& iptab = inv_pow_tab[a1];
                    uint8_t* dst = poly_out_65536 + static_cast<size_t>(m1) * 256u + k0;
                    for (uint32_t dk = 0u; dk < 16u; ++dk) {
                        const uint32_t k = k0 + dk;
                        dst[dk] = gf256_mul(t_mat[static_cast<size_t>(k) * 256u + m1], iptab[k]);
                    }
                }
            }
        }
        uint8_t* row_zero = poly_out_65536 + static_cast<size_t>(zero_m1) * 256u;
        for (uint32_t j = 0u; j < 256u; ++j) {
            row_zero[j] = static_cast<uint8_t>(vals_65536[tower_pack(ctx_q.points[j], 0u)] & 0xFFu);
        }
        lch_ifft_scalar(ctx_q, row_zero, 0u, 256u);
        c2m_scalar(row_zero, 256u);

        gf8_lch_ifft_slab(ctx_q, poly_out_65536, 256u, 256u, 0u, 256u, kopts);
        cantor_to_monomial_gf256_avx2(poly_out_65536, 256u, 256u, 256u);
        taylor_unexpand_scalar(poly_out_65536, 65536u, 256u);
    }

    // Row-major SIMD Hasse polynomial evaluation on all 16,384 Hasse orbits H_pts
    CHEETAH_NOINLINE_NOVEC
    void scalar_hasse_eval_poly(const uint8_t* poly_65536, uint16_t* out_16384,
                                uint8_t* sc_131072) const noexcept {
        uint8_t* buf = sc_131072;            // [m=0..255][k=0..255]
        uint8_t* v3b_t = sc_131072 + 65536u; // [k=0..255][m1=0..127]
        std::memcpy(buf, poly_65536, 65536u);
        taylor_expand_scalar(buf, 65536u, 256u);
        monomial_to_cantor_gf256_avx2(buf, 256u, 256u, 256u);
        gf8_xor_avx2(buf, buf + 128u * 256u, 128u * 256u);
        gf8_lch_fft_slab(ctx_t1, buf, 256u, 256u, 0u, 128u, kopts);

        for (uint32_t m0 = 0u; m0 < 128u; m0 += 16u) {
            for (uint32_t k0 = 0u; k0 < 256u; k0 += 16u) {
                for (uint32_t m1 = m0; m1 < m0 + 16u; ++m1) {
                    const uint8_t t1 = ctx_t1.points[m1];
                    const auto& ptab = pow_tab[t1];
                    const uint8_t* src = buf + static_cast<size_t>(m1) * 256u + k0;
                    for (uint32_t dk = 0u; dk < 16u; ++dk) {
                        const uint32_t k = k0 + dk;
                        v3b_t[static_cast<size_t>(k) * 128u + m1] = gf256_mul(src[dk], ptab[k]);
                    }
                }
            }
        }
        monomial_to_cantor_gf256_avx2(v3b_t, 128u, 128u, 256u);
        gf8_lch_fft_slab(ctx_low128, v3b_t, 256u, 128u, 0u, 128u, kopts);
        gf8_lch_fft_slab(ctx_low128, v3b_t + 128u, 256u, 128u, 0u, 128u, kopts);
        for (uint32_t j = 0u; j < 128u; ++j) {
            const uint8_t yt = y0_base[j];
            const uint8_t* r0 = v3b_t + static_cast<size_t>(2u * j) * 128u;
            const uint8_t* r1 = r0 + 128u;
            for (uint32_t m1 = 0u; m1 < 128u; ++m1) {
                const uint8_t e1 = r1[m1];
                const uint8_t a0 = static_cast<uint8_t>(r0[m1] ^ gf256_mul(yt, e1));
                out_16384[(m1 << 7) | j] = tower_pack(a0, e1);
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

    struct LocWorkerBuf {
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

    static LocWorkerBuf layout_loc_worker(CheckedWorkspaceLayout& lay) noexcept {
        LocWorkerBuf w{};
        w.fwht_roots = lay.alloc_array<uint16_t>(32768u);
        w.fwht_sc = lay.alloc_array<uint32_t>(kCosetPts);
        w.fwht_out = lay.alloc_array<uint16_t>(kCosetPts);
        w.vals16_tmp = lay.alloc_array<uint16_t>(kCosetPts);
        w.vals16_tmp2 = lay.alloc_array<uint16_t>(kCosetPts);
        w.eval32_a = lay.alloc_array<uint32_t>(kCosetOrbits);
        w.eval32_b = lay.alloc_array<uint32_t>(kCosetOrbits);
        w.eval32_c = lay.alloc_array<uint32_t>(kCosetOrbits);
        w.scalar_sc = lay.alloc_bytes(131072u);
        return w;
    }

    static size_t loc_worker_stride_bytes() noexcept {
        CheckedWorkspaceLayout lay{};
        (void)layout_loc_worker(lay);
        return align64_sz(lay.total_bytes());
    }

    // L1d-tiled vectorized outer LCH FFT/IFFT on locator rows [row * 65536 + k], k in [k_beg, k_end).
    // Uses 16 KiB aligned stack tile -> 0 4K aliasing, 100% R2ADispatch AVX2+GFNI, 0 heap allocs!
    void outer_lch_xform_locator_slice(const LchGF8Context& ctx,
                                       const uint8_t* in_rows, uint32_t in_cnt,
                                       uint8_t* out_rows, uint32_t out_cnt,
                                       uint32_t shift, uint32_t size,
                                       bool inverse, uint32_t k_beg, uint32_t k_end) const noexcept {
        if (size <= 1u) {
            if (in_cnt > 0u && out_cnt > 0u && k_beg < k_end) {
                std::memcpy(out_rows + k_beg, in_rows + k_beg, k_end - k_beg);
            }
            return;
        }
        alignas(64) uint8_t tile[16384];
        const uint32_t k_chunk = std::min<uint32_t>(512u, 16384u / size);
        for (uint32_t k0 = k_beg; k0 < k_end; k0 += k_chunk) {
            const uint32_t kn = std::min(k_chunk, k_end - k0);
            for (uint32_t m = 0u; m < in_cnt; ++m) {
                std::memcpy(tile + static_cast<size_t>(m) * kn,
                            in_rows + static_cast<size_t>(m) * kCosetPts + k0, kn);
            }
            if (in_cnt < size) {
                std::memset(tile + static_cast<size_t>(in_cnt) * kn,
                            0, static_cast<size_t>(size - in_cnt) * kn);
            }
            if (inverse) {
                gf8_lch_ifft_slab(ctx, tile, kn, kn, shift, size, kopts);
            } else {
                gf8_lch_fft_slab(ctx, tile, kn, kn, shift, size, kopts);
            }
            for (uint32_t m = 0u; m < out_cnt; ++m) {
                std::memcpy(out_rows + static_cast<size_t>(m) * kCosetPts + k0,
                            tile + static_cast<size_t>(m) * kn, kn);
            }
        }
    }

    // Multiply two W_24 outer-Cantor polynomials stored in [m * 65536 + k] layout (SIMD + MT)!
    template <typename RunParFn>
    void w24_mul_polys_vec(const uint8_t* poly_a, uint32_t la,
                           const uint8_t* poly_b, uint32_t lb,
                           uint8_t* out_prod, uint32_t actual_len,
                           uint32_t need, LocatorScratch& sc,
                           RunParFn&& run_par) const noexcept {
        LchGF8Context sub_ctx{};
        if (need <= 128u) {
            const int d_sub = static_cast<int>(std::countr_zero(need));
            sub_ctx.init(h0_basis.data(), d_sub, alpha);
        } else {
            sub_ctx = ctx_q;
        }
        const uint32_t k_chunk = std::min<uint32_t>(512u, 16384u / need);
        const uint32_t num_strips = kCosetPts / k_chunk;

        // Forward outer LCH FFT along a_2 into sc.mul_a[0..need-1] & sc.mul_b[0..need-1]
        run_par((need >= 4u) ? num_strips : 1u, [&](uint32_t wi, uint32_t nw, LocWorkerBuf&) {
            const uint32_t s0 = (num_strips * wi) / nw;
            const uint32_t s1 = (num_strips * (wi + 1u)) / nw;
            if (s0 < s1) {
                outer_lch_xform_locator_slice(sub_ctx, poly_a, la, sc.mul_a, need,
                                              0u, need, /*inverse=*/false, s0 * k_chunk, s1 * k_chunk);
                outer_lch_xform_locator_slice(sub_ctx, poly_b, lb, sc.mul_b, need,
                                              0u, need, /*inverse=*/false, s0 * k_chunk, s1 * k_chunk);
            }
        });

        // Per-coset pointwise multiply & inverse -> overwrite sc.mul_a[c][0..65535]
        run_par(need, [&](uint32_t wi, uint32_t nw, LocWorkerBuf& wb) {
            for (uint32_t c = wi; c < need; c += nw) {
                const uint8_t a2 = sub_ctx.points[c];
                uint8_t* pa = sc.mul_a + static_cast<size_t>(c) * kCosetPts;
                const uint8_t* pb = sc.mul_b + static_cast<size_t>(c) * kCosetPts;
                if (a2 == 0u) {
                    scalar_full_fq2_forward_all(pa, wb.vals16_tmp, wb.scalar_sc);
                    scalar_full_fq2_forward_all(pb, wb.vals16_tmp2, wb.scalar_sc);
                    for (uint32_t i = 0u; i < kCosetPts; ++i) {
                        wb.vals16_tmp[i] = tower_mul(wb.vals16_tmp[i], wb.vals16_tmp2[i], alpha);
                    }
                    scalar_full_fq2_inverse_all(wb.vals16_tmp, pa, wb.scalar_sc);
                } else {
                    scalar_a2_forward_to_gf32(pa, a2, wb.eval32_a, wb.scalar_sc);
                    scalar_a2_forward_to_gf32(pb, a2, wb.eval32_b, wb.scalar_sc);
                    for (uint32_t i = 0u; i < kCosetOrbits; ++i) {
                        wb.eval32_c[i] = gf32_mul(wb.eval32_a[i], wb.eval32_b[i], alpha, beta);
                    }
                    scalar_a2_inverse_from_gf32(wb.eval32_c, a2, pa, wb.scalar_sc);
                }
            }
        });

        // Inverse outer LCH IFFT along a_2 -> out_prod[0..actual_len-1]
        run_par((need >= 4u) ? num_strips : 1u, [&](uint32_t wi, uint32_t nw, LocWorkerBuf&) {
            const uint32_t s0 = (num_strips * wi) / nw;
            const uint32_t s1 = (num_strips * (wi + 1u)) / nw;
            if (s0 < s1) {
                outer_lch_xform_locator_slice(sub_ctx, sc.mul_a, need, out_prod, actual_len,
                                              0u, need, /*inverse=*/true, s0 * k_chunk, s1 * k_chunk);
            }
        });
    }

    CHEETAH_NOINLINE_NOVEC
    void prepare_locator(const uint8_t* erased_mask, DecodeMode mode,
                         uint8_t* loc_ws, size_t loc_ws_cap,
                         LocatorView& loc,
                         PinnedThreadPool* pool = nullptr,
                         uint8_t* extra_ws = nullptr,
                         size_t extra_ws_cap = 0u) const noexcept {
        CheckedWorkspaceLayout lay(loc_ws, loc_ws_cap);
        LocatorScratch sc = layout_locator_ws(lay);
        assert(!lay.overflow);

        // Set up bounded per-worker scratch pool (worker 0 reuses sc; workers 1..W-1 use disjoint extra_ws!)
        std::array<LocWorkerBuf, 64> workers{};
        workers[0].fwht_roots = sc.fwht_roots;
        workers[0].fwht_sc = sc.fwht_sc;
        workers[0].fwht_out = sc.fwht_out;
        workers[0].vals16_tmp = sc.vals16_tmp;
        workers[0].vals16_tmp2 = sc.vals16_tmp2;
        workers[0].eval32_a = sc.eval32_a;
        workers[0].eval32_b = sc.eval32_b;
        workers[0].eval32_c = sc.eval32_c;
        workers[0].scalar_sc = sc.scalar_sc;

        uint32_t max_loc_workers = 1u;
        if (pool != nullptr && pool->num_threads() > 1u && extra_ws != nullptr && extra_ws_cap > 0u) {
            const size_t w_stride = loc_worker_stride_bytes();
            const uint32_t by_ws = 1u + static_cast<uint32_t>(extra_ws_cap / w_stride);
            max_loc_workers = std::min<uint32_t>({pool->num_threads(), 64u, by_ws});
            for (uint32_t w = 1u; w < max_loc_workers; ++w) {
                CheckedWorkspaceLayout wlay(extra_ws + static_cast<size_t>(w - 1u) * w_stride, w_stride);
                workers[w] = layout_loc_worker(wlay);
                assert(!wlay.overflow);
            }
        }

        auto run_par = [&](uint32_t work_items, auto&& fn) noexcept {
            if (pool == nullptr || max_loc_workers <= 1u || work_items <= 1u) {
                fn(0u, 1u, workers[0]);
                return;
            }
            const uint32_t active_w = std::min(max_loc_workers, work_items);
            pool->dispatch_all([&](const ThreadContext& ctx) {
                if (ctx.global_tid < active_w) {
                    fn(ctx.global_tid, active_w, workers[ctx.global_tid]);
                }
            });
        };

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
                uint32_t e_tot = include_s16_puncture ? kCosetOrbits : 0u;
                for (uint32_t c = 0u; c < M_par; ++c) {
                    if (a2_vals[c] != 0u) e_tot += coset_e_cnt[c];
                }
                const uint32_t target_e = blk_M2 * kCosetOrbits;
                assert(e_tot <= target_e);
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

        // 4. Partition nonzero cosets into empty / full / partial (AFTER puncturing & virtual padding!)
        const FwhtGF16Table& tab = *fwht_tab;
        std::array<uint8_t, 256> full_a2s{};
        std::array<uint8_t, 256> is_full_a2{};
        std::array<uint32_t, 256> partial_cosets{};
        uint32_t n_full = 0u;
        uint32_t n_partial = 0u;
        uint32_t e_partial_total = 0u;

        for (uint32_t c = 0u; c < M_par; ++c) {
            const uint8_t a2 = a2_vals[c];
            if (a2 == 0u || coset_e_cnt[c] == 0u) continue;
            if (coset_e_cnt[c] == kCosetOrbits) {
                full_a2s[n_full++] = a2;
                is_full_a2[a2] = 1u;
            } else {
                partial_cosets[n_partial++] = c;
                e_partial_total += coset_e_cnt[c];
            }
        }

        // 5. Build lam_part in cur_buf[0..part_len-1] (Sparse Quartic fastpath OR Degree-Aware SIMD+MT Tree!)
        uint8_t* cur_buf = sc.tree_a;
        uint8_t* nxt_buf = sc.tree_b;
        uint32_t part_len = 1u;
        uint32_t part_deg = 0u;

        if (e_partial_total == 0u) {
            std::memset(cur_buf, 0, kCosetPts);
            cur_buf[0] = 1u;
            part_len = 1u;
            part_deg = 0u;
        } else if (e_partial_total <= 16u) {
            // Exact Sparse Quartic Fastpath: Q(X) = X^4 + a^2(1+t)X^2 + a^3 t X + a^4 u, deg <= 64!
            uint8_t poly[68]{};
            poly[0] = 1u;
            uint32_t deg = 0u;
            for (uint32_t pi = 0u; pi < n_partial; ++pi) {
                const uint32_t c = partial_cosets[pi];
                const uint8_t a = a2_vals[c];
                const uint8_t a2_sq = gf256_mul(a, a);
                const uint8_t a3 = gf256_mul(a2_sq, a);
                const uint8_t a4 = gf256_mul(a3, a);
                const uint8_t* bits = sc.erased_orb_bits + static_cast<size_t>(c) * (kCosetOrbits / 8u);
                for (uint32_t bi = 0u; bi < (kCosetOrbits / 8u); ++bi) {
                    uint8_t byte_v = bits[bi];
                    while (byte_v != 0u) {
                        const uint32_t bit_i = static_cast<uint32_t>(std::countr_zero(byte_v));
                        byte_v = static_cast<uint8_t>(byte_v & static_cast<uint8_t>(byte_v - 1u));
                        const uint32_t p = (bi << 3) | bit_i;
                        const uint16_t y = y_star_16[p];
                        const uint8_t t = tower_hi(y);
                        const uint8_t u = tower_lo(tower_mul(y, tower_frobenius(y), alpha));
                        const uint8_t c2 = gf256_mul(a2_sq, static_cast<uint8_t>(1u ^ t));
                        const uint8_t c1 = gf256_mul(a3, t);
                        const uint8_t c0 = gf256_mul(a4, u);
                        uint8_t nxt[68]{};
                        for (uint32_t k = 0u; k <= deg; ++k) {
                            const uint8_t v = poly[k];
                            if (v == 0u) continue;
                            nxt[k + 4u] ^= v;
                            nxt[k + 2u] ^= gf256_mul(v, c2);
                            nxt[k + 1u] ^= gf256_mul(v, c1);
                            nxt[k]      ^= gf256_mul(v, c0);
                        }
                        deg += 4u;
                        std::memcpy(poly, nxt, deg + 1u);
                    }
                }
            }
            assert(deg == 4u * e_partial_total && deg <= 64u);
            std::memcpy(cur_buf, poly, deg + 1u);
            std::memset(cur_buf + deg + 1u, 0, kCosetPts - (deg + 1u));
            part_len = 1u;
            part_deg = deg;
        } else {
            // Sort partial cosets by ascending erasure count to maximize need==1 early merges!
            for (uint32_t i = 1u; i < n_partial; ++i) {
                const uint32_t key = partial_cosets[i];
                const uint32_t ke = coset_e_cnt[key];
                uint32_t j = i;
                while (j > 0u && coset_e_cnt[partial_cosets[j - 1u]] > ke) {
                    partial_cosets[j] = partial_cosets[j - 1u];
                    --j;
                }
                partial_cosets[j] = key;
            }
            const uint32_t n_leaves = n_partial;
            assert(n_leaves <= tree_cap);
            std::array<uint32_t, 256> node_off_a{};
            std::array<uint32_t, 256> node_len_a{};
            std::array<uint32_t, 256> node_deg_a{};
            for (uint32_t li = 0u; li < n_leaves; ++li) {
                node_off_a[li] = li;
                node_len_a[li] = 1u;
                node_deg_a[li] = 4u * coset_e_cnt[partial_cosets[li]];
            }

            // Build all partial leaves in parallel across workers!
            run_par(n_leaves, [&](uint32_t wi, uint32_t nw, LocWorkerBuf& wb) {
                for (uint32_t li = wi; li < n_leaves; li += nw) {
                    const uint32_t c = partial_cosets[li];
                    const uint8_t a2 = a2_vals[c];
                    const uint32_t n_e = coset_e_cnt[c];
                    size_t r_cnt = 0u;
                    const uint8_t* bits = sc.erased_orb_bits + static_cast<size_t>(c) * (kCosetOrbits / 8u);
                    for (uint32_t bi = 0u; bi < (kCosetOrbits / 8u); ++bi) {
                        uint8_t byte_v = bits[bi];
                        while (byte_v != 0u) {
                            const uint32_t bit_i = static_cast<uint32_t>(std::countr_zero(byte_v));
                            byte_v = static_cast<uint8_t>(byte_v & static_cast<uint8_t>(byte_v - 1u));
                            const uint32_t p = (bi << 3) | bit_i;
                            const uint16_t ys = y_star_16[p];
                            wb.fwht_roots[r_cnt++] = ys;
                            wb.fwht_roots[r_cnt++] = tower_frobenius(ys);
                        }
                    }
                    fwht_locator_all_values_gf16(tab, wb.fwht_roots, r_cnt, wb.fwht_sc, wb.fwht_out);
                    const uint8_t sc_val = pow_tab[a2][(4u * n_e) % 255u];
                    for (uint32_t p = 0u; p < kCosetOrbits; ++p) {
                        if (bitset_get(bits, p)) {
                            wb.vals16_tmp[p] = 0u;
                        } else {
                            wb.vals16_tmp[p] = tower_mul(wb.fwht_out[y_star_16[p]], sc_val, alpha);
                        }
                    }
                    scalar_a2_inverse_from_gf16(wb.vals16_tmp, a2,
                                                sc.tree_a + static_cast<size_t>(li) * kCosetPts,
                                                wb.scalar_sc);
                }
            });

            // Degree-Aware Binary Subproduct Tree over partial leaves
            uint32_t cur_nodes = n_leaves;
            std::array<uint32_t, 256> node_off_b{};
            std::array<uint32_t, 256> node_len_b{};
            std::array<uint32_t, 256> node_deg_b{};
            struct PairJob {
                uint32_t off_a, la, off_b, lb, dst_off, actual_len, need;
            };
            std::array<PairJob, 128> need1_jobs{};
            std::array<PairJob, 128> big_jobs{};

            while (cur_nodes > 1u) {
                uint32_t nxt_nodes = 0u;
                uint32_t nxt_cursor = 0u;
                uint32_t n_need1 = 0u;
                uint32_t n_big = 0u;

                for (uint32_t i = 0u; i < cur_nodes; i += 2u) {
                    if (i + 1u == cur_nodes) {
                        const uint32_t la = node_len_a[i];
                        std::memcpy(nxt_buf + static_cast<size_t>(nxt_cursor) * kCosetPts,
                                    cur_buf + static_cast<size_t>(node_off_a[i]) * kCosetPts,
                                    static_cast<size_t>(la) * kCosetPts);
                        node_off_b[nxt_nodes] = nxt_cursor;
                        node_len_b[nxt_nodes] = la;
                        node_deg_b[nxt_nodes] = node_deg_a[i];
                        nxt_cursor += la;
                        ++nxt_nodes;
                    } else {
                        const uint32_t la = node_len_a[i];
                        const uint32_t lb = node_len_a[i + 1u];
                        const uint32_t deg_c = node_deg_a[i] + node_deg_a[i + 1u];
                        const uint32_t actual_len = (deg_c >> 16) + 1u;
                        const uint32_t need = (actual_len <= 1u) ? 1u : next_pow2_u32(actual_len);
                        assert(need <= tree_cap && nxt_cursor + actual_len <= tree_cap);
                        const PairJob pj{node_off_a[i], la, node_off_a[i + 1u], lb, nxt_cursor, actual_len, need};
                        if (need == 1u) need1_jobs[n_need1++] = pj;
                        else big_jobs[n_big++] = pj;
                        node_off_b[nxt_nodes] = nxt_cursor;
                        node_len_b[nxt_nodes] = actual_len;
                        node_deg_b[nxt_nodes] = deg_c;
                        nxt_cursor += actual_len;
                        ++nxt_nodes;
                    }
                }

                // Batch-parallelize ALL deg < 65536 (need == 1) merges with 0 outer FFT & a2 = 1!
                if (n_need1 > 0u) {
                    run_par(n_need1, [&](uint32_t wi, uint32_t nw, LocWorkerBuf& wb) {
                        for (uint32_t ji = wi; ji < n_need1; ji += nw) {
                            const auto& pj = need1_jobs[ji];
                            const uint8_t* pa = cur_buf + static_cast<size_t>(pj.off_a) * kCosetPts;
                            const uint8_t* pb = cur_buf + static_cast<size_t>(pj.off_b) * kCosetPts;
                            uint8_t* dst = nxt_buf + static_cast<size_t>(pj.dst_off) * kCosetPts;
                            scalar_a2_forward_to_gf32(pa, 1u, wb.eval32_a, wb.scalar_sc);
                            scalar_a2_forward_to_gf32(pb, 1u, wb.eval32_b, wb.scalar_sc);
                            for (uint32_t p = 0u; p < kCosetOrbits; ++p) {
                                wb.eval32_c[p] = gf32_mul(wb.eval32_a[p], wb.eval32_b[p], alpha, beta);
                            }
                            scalar_a2_inverse_from_gf32(wb.eval32_c, 1u, dst, wb.scalar_sc);
                        }
                    });
                }

                // Run need >= 2 merges with SIMD outer LCH + parallel coset evaluation!
                for (uint32_t ji = 0u; ji < n_big; ++ji) {
                    const auto& pj = big_jobs[ji];
                    w24_mul_polys_vec(cur_buf + static_cast<size_t>(pj.off_a) * kCosetPts, pj.la,
                                      cur_buf + static_cast<size_t>(pj.off_b) * kCosetPts, pj.lb,
                                      nxt_buf + static_cast<size_t>(pj.dst_off) * kCosetPts,
                                      pj.actual_len, pj.need, sc, run_par);
                }

                std::swap(cur_buf, nxt_buf);
                node_off_a = node_off_b;
                node_len_a = node_len_b;
                node_deg_a = node_deg_b;
                cur_nodes = nxt_nodes;
            }
            part_len = node_len_a[0];
            part_deg = node_deg_a[0];
        }
        // lam_part now lives in cur_buf[0 .. part_len - 1] (NEVER overwritten so Hasse Step 8 can read it!);
        // nxt_buf is free for dlam_part!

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

        // 7. Compute length-aware vectorized dlam_part in nxt_buf ONLY if any partial coset needs Lambda'!
        uint32_t n_dlp = 0u;
        uint32_t n_act = 0u;
        std::array<uint32_t, 256> active_cosets{};
        for (uint32_t c = 0u; c < M_par; ++c) {
            if (!need_surv[c] && !need_der[c]) continue;
            active_cosets[n_act++] = c;
            const bool is_full = (is_full_a2[a2_vals[c]] != 0u);
            if (need_der[c] && !is_full) ++n_dlp;
        }

        if (n_dlp > 0u) {
            if (part_len == 1u) {
                const uint32_t lim = std::min<uint32_t>(kCosetPts, part_deg + 1u);
                std::memset(nxt_buf, 0, kCosetPts);
                for (uint32_t k = 0u; k + 1u < lim; k += 2u) {
                    nxt_buf[k] = cur_buf[k + 1u];
                }
            } else {
                const uint32_t bits = static_cast<uint32_t>(std::bit_width(part_len - 1u));
                run_par(part_len, [&](uint32_t wi, uint32_t nw, LocWorkerBuf&) {
                    for (uint32_t m = wi; m < part_len; m += nw) {
                        uint8_t* dst = nxt_buf + static_cast<size_t>(m) * kCosetPts;
                        bool first = true;
                        for (uint32_t j = 0u; j < bits; ++j) {
                            const uint32_t bit = 1u << j;
                            if ((m & bit) == 0u && (m | bit) < part_len) {
                                const uint8_t* src_hi = cur_buf + static_cast<size_t>(m | bit) * kCosetPts;
                                if (first) {
                                    std::memcpy(dst, src_hi, kCosetPts);
                                    first = false;
                                } else {
                                    gf8_xor_avx2(dst, src_hi, kCosetPts);
                                }
                            }
                        }
                        if (first) std::memset(dst, 0, kCosetPts);
                        const uint8_t* src_m = cur_buf + static_cast<size_t>(m) * kCosetPts;
                        for (uint32_t k = 0u; k < kCosetPts; k += 2u) {
                            dst[k] ^= src_m[k + 1u];
                        }
                    }
                });
            }
        }

        // Helper to evaluate a single active coset c given its outer-evaluated lp_poly & dlp_poly pointers
        const bool can_horner_sparse = (part_len == 1u && part_deg <= 64u && !has_lh_mon);
        auto eval_one_coset = [&](uint32_t c, const uint8_t* lp_poly, const uint8_t* dlp_poly,
                                  LocWorkerBuf& wb) noexcept {
            const uint8_t a2 = a2_vals[c];
            const bool want_surv = (need_surv[c] != 0u);
            const bool want_der = (need_der[c] != 0u);
            const bool is_full = (is_full_a2[a2] != 0u);
            const uint32_t d_beg = loc.dirty_coset_off[c];
            const uint32_t d_end = loc.dirty_coset_off[c + 1u];

            uint8_t ff_val = 1u, ff_der = 0u;
            eval_ffull_and_deriv(a2, ff_val, ff_der);

            // Fast Horner bypass for few-loss dirty-only cosets when part_deg <= 64!
            if (!want_surv && want_der && can_horner_sparse && (d_end - d_beg) <= 64u) {
                const uint8_t* poly = is_full ? lp_poly : dlp_poly;
                const uint8_t ff_c = is_full ? ff_der : ff_val;
                uint32_t deg_p = part_deg;
                while (deg_p > 0u && poly[deg_p] == 0u) --deg_p;
                for (uint32_t di = d_beg; di < d_end; ++di) {
                    const uint32_t p = sc.dirty_orb_pos[di];
                    const uint32_t x_e = gf32_mul(static_cast<uint32_t>(a2),
                                                  gf32_pack(x_tilde_a01[p], 1u), alpha, beta);
                    uint32_t ev = static_cast<uint32_t>(poly[deg_p]);
                    for (uint32_t k = deg_p; k > 0u; --k) {
                        ev = gf32_mul(ev, x_e, alpha, beta) ^ static_cast<uint32_t>(poly[k - 1u]);
                    }
                    uint32_t val = gf32_mul(ev, ff_c, alpha, beta);
                    const uint32_t extra = use_hasse
                        ? static_cast<uint32_t>(eval_s_u_orbit(a2, p))
                        : (include_s16_puncture ? static_cast<uint32_t>(a2) : 1u);
                    if (extra != 1u) val = gf32_mul(val, extra, alpha, beta);
                    sc.dirty_orb_inv_der[di] = val;
                }
                batch_inv4_inplace(tab, sc.dirty_orb_inv_der + d_beg, sc.batch_inv4_prefix + d_beg,
                                   d_end - d_beg, alpha, beta);
                return;
            }

            if (want_surv || (want_der && is_full)) {
                scalar_a2_forward_to_gf32(lp_poly, a2, wb.eval32_a, wb.scalar_sc);
            }
            if (want_der && !is_full) {
                scalar_a2_forward_to_gf32(dlp_poly, a2, wb.eval32_b, wb.scalar_sc);
            }
            if (has_lh_mon) {
                scalar_a2_forward_to_gf32(sc.lh_mon, a2, wb.eval32_c, wb.scalar_sc);
            }

            if (want_surv) {
                uint32_t* dst_surv = sc.lam_surv_blocks
                    + static_cast<size_t>(loc.surv_coset_slot[c]) * kCosetOrbits;
                const uint8_t* bits = sc.erased_orb_bits + static_cast<size_t>(c) * (kCosetOrbits / 8u);
                for (uint32_t p = 0u; p < kCosetOrbits; ++p) {
                    if (bitset_get(bits, p)) {
                        dst_surv[p] = 0u;
                    } else {
                        uint32_t val = gf32_mul(wb.eval32_a[p], ff_val, alpha, beta);
                        const uint32_t extra = use_hasse
                            ? static_cast<uint32_t>(eval_s_u_orbit(a2, p))
                            : (include_s16_puncture ? static_cast<uint32_t>(a2) : 1u);
                        if (extra != 1u) val = gf32_mul(val, extra, alpha, beta);
                        if (has_lh_mon) {
                            const uint32_t lh2 = gf32_square(wb.eval32_c[p], alpha, beta);
                            val = gf32_mul(val, lh2, alpha, beta);
                        }
                        dst_surv[p] = val;
                    }
                }
            }
            if (want_der) {
                for (uint32_t di = d_beg; di < d_end; ++di) {
                    const uint32_t p = sc.dirty_orb_pos[di];
                    uint32_t val = is_full
                        ? gf32_mul(wb.eval32_a[p], ff_der, alpha, beta)
                        : gf32_mul(wb.eval32_b[p], ff_val, alpha, beta);
                    const uint32_t extra = use_hasse
                        ? static_cast<uint32_t>(eval_s_u_orbit(a2, p))
                        : (include_s16_puncture ? static_cast<uint32_t>(a2) : 1u);
                    if (extra != 1u) val = gf32_mul(val, extra, alpha, beta);
                    if (has_lh_mon) {
                        const uint32_t lh2 = gf32_square(wb.eval32_c[p], alpha, beta);
                        val = gf32_mul(val, lh2, alpha, beta);
                    }
                    sc.dirty_orb_inv_der[di] = val;
                }
                batch_inv4_inplace(tab, sc.dirty_orb_inv_der + d_beg, sc.batch_inv4_prefix + d_beg,
                                   d_end - d_beg, alpha, beta);
            }
        };

        // Step 7 Outer Shifted-Group FFT + Parallel Coset Evaluation!
        // Respects tree_cap (can be 2 in Hasse while M_par == 256!) and preserves cur_buf!
        const uint32_t G = (part_len <= 1u) ? 1u : next_pow2_u32(part_len);
        assert(G <= tree_cap && G <= M_par);
        if (G == 1u) {
            run_par(n_act, [&](uint32_t wi, uint32_t nw, LocWorkerBuf& wb) {
                for (uint32_t ai = wi; ai < n_act; ai += nw) {
                    eval_one_coset(active_cosets[ai], cur_buf, nxt_buf, wb);
                }
            });
        } else {
            // Collect active aligned G-groups and batch up to (tree_cap / G) groups at once!
            struct ActiveGrp { uint32_t g_start; bool need_lp; bool need_dlp; };
            std::array<ActiveGrp, 128> agrps{};
            uint32_t n_agrps = 0u;
            for (uint32_t g_start = 0u; g_start < M_par; g_start += G) {
                bool glp = false, gdlp = false;
                for (uint32_t c = g_start; c < g_start + G; ++c) {
                    if (!need_surv[c] && !need_der[c]) continue;
                    const bool is_full = (is_full_a2[a2_vals[c]] != 0u);
                    if (need_surv[c] || (need_der[c] && is_full)) glp = true;
                    if (need_der[c] && !is_full) gdlp = true;
                }
                if (glp || gdlp) agrps[n_agrps++] = {g_start, glp, gdlp};
            }

            const uint32_t max_grps_per_batch = std::max<uint32_t>(1u, tree_cap / G);
            const uint32_t k_chunk = std::min<uint32_t>(512u, 16384u / G);
            const uint32_t num_strips = kCosetPts / k_chunk;

            for (uint32_t bg0 = 0u; bg0 < n_agrps; bg0 += max_grps_per_batch) {
                const uint32_t bg1 = std::min(n_agrps, bg0 + max_grps_per_batch);
                const uint32_t bg_cnt = bg1 - bg0;

                // Parallel shifted-group outer LCH FFTs for all active groups in this batch!
                run_par(bg_cnt * ((G >= 4u) ? num_strips : 1u), [&](uint32_t wi, uint32_t nw, LocWorkerBuf&) {
                    const uint32_t total_jobs = bg_cnt * num_strips;
                    const uint32_t j0 = (total_jobs * wi) / nw;
                    const uint32_t j1 = (total_jobs * (wi + 1u)) / nw;
                    uint32_t cur = j0;
                    while (cur < j1) {
                        const uint32_t bi = cur / num_strips;
                        const uint32_t s0 = cur - bi * num_strips;
                        const uint32_t s1 = std::min(num_strips, s0 + (j1 - cur));
                        const auto& ag = agrps[bg0 + bi];
                        const size_t row_off = static_cast<size_t>(bi) * G * kCosetPts;
                        if (ag.need_lp) {
                            outer_lch_xform_locator_slice(ctx_a2, cur_buf, part_len,
                                                          sc.mul_a + row_off, G, ag.g_start, G,
                                                          /*inverse=*/false, s0 * k_chunk, s1 * k_chunk);
                        }
                        if (ag.need_dlp) {
                            outer_lch_xform_locator_slice(ctx_a2, nxt_buf, part_len,
                                                          sc.mul_b + row_off, G, ag.g_start, G,
                                                          /*inverse=*/false, s0 * k_chunk, s1 * k_chunk);
                        }
                        cur += (s1 - s0);
                    }
                });

                // Gather all active cosets in this batch & evaluate in parallel!
                struct BatchCoset { uint32_t c; uint32_t slot_row; };
                std::array<BatchCoset, 256> bcosets{};
                uint32_t n_bc = 0u;
                for (uint32_t bi = 0u; bi < bg_cnt; ++bi) {
                    const uint32_t g_start = agrps[bg0 + bi].g_start;
                    for (uint32_t lc = 0u; lc < G; ++lc) {
                        const uint32_t c = g_start + lc;
                        if (need_surv[c] || need_der[c]) {
                            bcosets[n_bc++] = {c, bi * G + lc};
                        }
                    }
                }
                run_par(n_bc, [&](uint32_t wi, uint32_t nw, LocWorkerBuf& wb) {
                    for (uint32_t ci = wi; ci < n_bc; ci += nw) {
                        const auto& bc = bcosets[ci];
                        const size_t off = static_cast<size_t>(bc.slot_row) * kCosetPts;
                        eval_one_coset(bc.c, sc.mul_a + off, sc.mul_b + off, wb);
                    }
                });
            }
        }

        // 8. Hasse locator on H_pts (a_2 = 0, a_1 in H_1) if use_hasse! (cur_buf preserved!)
        if (use_hasse) {
            uint8_t* a0_mon = sc.mul_a;
            uint8_t* d1_mon = sc.mul_b;
            std::memcpy(a0_mon, cur_buf, kCosetPts);
            std::memset(d1_mon, 0, kCosetPts);
            for (uint32_t j = 0u; (1u << j) < part_len; ++j) {
                gf8_xor_avx2(d1_mon, cur_buf + static_cast<size_t>(1u << j) * kCosetPts, kCosetPts);
            }
            for (uint32_t k = 0u; k < kCosetPts; k += 2u) {
                d1_mon[k] ^= a0_mon[k + 1u];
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
            gf8_lch_fft_slab(ctx_low128, c_buf, 2u * plane_bytes, 2u * plane_bytes, 0u, 128u, kopts);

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
            gf8_lch_ifft_slab(ctx_low128, c_buf, 2u * plane_bytes, 2u * plane_bytes, 0u, 128u, kopts, j_lim);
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

    // Tail-safe byte XOR wrapper: gf8_xor_avx2 processes multiples of 32 bytes only!
    inline void xor_bytes_safe(uint8_t* __restrict dst, const uint8_t* __restrict src,
                               size_t nbytes) const noexcept {
        const size_t vec = nbytes & ~size_t(31u);
        if (vec != 0u) gf8_xor_avx2(dst, src, vec);
        for (size_t i = vec; i < nbytes; ++i) dst[i] ^= src[i];
    }

    // Cache-oblivious DFS contiguous Taylor expand/unexpand: 2 disjoint bulk XORs per level!
    void taylor_expand_contiguous_rec(uint8_t* bp, size_t sz, size_t shift_deg,
                                      size_t plane_bytes) const noexcept {
        if (sz <= shift_deg) return;
        const size_t half = sz >> 1;
        const size_t step = half / shift_deg;
        gf8_xor_avx2(bp + half * plane_bytes,
                     bp + (sz - step) * plane_bytes,
                     step * plane_bytes);
        gf8_xor_avx2(bp + step * plane_bytes,
                     bp + half * plane_bytes,
                     (half - step) * plane_bytes);
        taylor_expand_contiguous_rec(bp, half, shift_deg, plane_bytes);
        taylor_expand_contiguous_rec(bp + half * plane_bytes, half, shift_deg, plane_bytes);
    }

    void taylor_unexpand_contiguous_rec(uint8_t* bp, size_t sz, size_t shift_deg,
                                        size_t plane_bytes) const noexcept {
        if (sz <= shift_deg) return;
        const size_t half = sz >> 1;
        const size_t step = half / shift_deg;
        taylor_unexpand_contiguous_rec(bp, half, shift_deg, plane_bytes);
        taylor_unexpand_contiguous_rec(bp + half * plane_bytes, half, shift_deg, plane_bytes);
        gf8_xor_avx2(bp + step * plane_bytes,
                     bp + half * plane_bytes,
                     (half - step) * plane_bytes);
        gf8_xor_avx2(bp + half * plane_bytes,
                     bp + (sz - step) * plane_bytes,
                     step * plane_bytes);
    }

    void taylor_expand_s2_split_rec(uint8_t* bp, uint8_t* dstA, uint8_t* dstB,
                                    size_t sz, size_t plane_bytes) const noexcept {
        if (sz == 16u) {
            taylor_expand_s2_leaf16_split(bp, dstA, dstB, plane_bytes);
            return;
        }
        const size_t half = sz >> 1;
        const size_t step = half >> 1;
        gf8_xor_avx2(bp + half * plane_bytes,
                     bp + (half + step) * plane_bytes,
                     step * plane_bytes);
        gf8_xor_avx2(bp + step * plane_bytes,
                     bp + half * plane_bytes,
                     step * plane_bytes);
        const size_t half_ab = half >> 1;
        taylor_expand_s2_split_rec(bp, dstA, dstB, half, plane_bytes);
        taylor_expand_s2_split_rec(bp + half * plane_bytes,
                                   dstA + half_ab * plane_bytes,
                                   dstB + half_ab * plane_bytes,
                                   half, plane_bytes);
    }

    void taylor_unexpand_s2_merge_rec(uint8_t* bp, const uint8_t* srcA, const uint8_t* srcB,
                                      size_t sz, size_t plane_bytes) const noexcept {
        if (sz == 16u) {
            taylor_unexpand_s2_leaf16_merge(bp, srcA, srcB, plane_bytes);
            return;
        }
        const size_t half = sz >> 1;
        const size_t step = half >> 1;
        const size_t half_ab = half >> 1;
        taylor_unexpand_s2_merge_rec(bp, srcA, srcB, half, plane_bytes);
        taylor_unexpand_s2_merge_rec(bp + half * plane_bytes,
                                     srcA + half_ab * plane_bytes,
                                     srcB + half_ab * plane_bytes,
                                     half, plane_bytes);
        gf8_xor_avx2(bp + step * plane_bytes,
                     bp + half * plane_bytes,
                     step * plane_bytes);
        gf8_xor_avx2(bp + half * plane_bytes,
                     bp + (half + step) * plane_bytes,
                     step * plane_bytes);
    }

    // 1-barrier-per-level chain-ownership slice worker (0 intra-level races across all team_size!)
    void taylor_level_expand_slice(uint8_t* buf, size_t n_tot, size_t sz, size_t shift_deg,
                                   size_t plane_bytes, uint32_t tid,
                                   uint32_t team_size) const noexcept {
        const size_t num_blks = n_tot / sz;
        const size_t half = sz >> 1;
        const size_t step = half / shift_deg;
        const size_t q_per_blk = half - step;
        const size_t total_q = num_blks * q_per_blk;
        size_t g0 = 0u, g1 = 0u;
        split_range_aligned(total_q, plane_bytes, tid, team_size, g0, g1);
        size_t cur = g0;
        while (cur < g1) {
            const size_t b = cur / q_per_blk;
            const size_t q0 = cur - b * q_per_blk;
            const size_t q1 = std::min(q_per_blk, q0 + (g1 - cur));
            uint8_t* bp = buf + b * sz * plane_bytes;
            if (q0 < step) {
                const size_t a1 = std::min(q1, step);
                gf8_xor_avx2(bp + (half + q0) * plane_bytes,
                             bp + (sz - step + q0) * plane_bytes,
                             (a1 - q0) * plane_bytes);
            }
            gf8_xor_avx2(bp + (step + q0) * plane_bytes,
                         bp + (half + q0) * plane_bytes,
                         (q1 - q0) * plane_bytes);
            cur += (q1 - q0);
        }
    }

    void taylor_level_unexpand_slice(uint8_t* buf, size_t n_tot, size_t sz, size_t shift_deg,
                                     size_t plane_bytes, uint32_t tid,
                                     uint32_t team_size) const noexcept {
        const size_t num_blks = n_tot / sz;
        const size_t half = sz >> 1;
        const size_t step = half / shift_deg;
        const size_t q_per_blk = half - step;
        const size_t total_q = num_blks * q_per_blk;
        size_t g0 = 0u, g1 = 0u;
        split_range_aligned(total_q, plane_bytes, tid, team_size, g0, g1);
        size_t cur = g0;
        while (cur < g1) {
            const size_t b = cur / q_per_blk;
            const size_t q0 = cur - b * q_per_blk;
            const size_t q1 = std::min(q_per_blk, q0 + (g1 - cur));
            uint8_t* bp = buf + b * sz * plane_bytes;
            gf8_xor_avx2(bp + (step + q0) * plane_bytes,
                         bp + (half + q0) * plane_bytes,
                         (q1 - q0) * plane_bytes);
            if (q0 < step) {
                const size_t a1 = std::min(q1, step);
                gf8_xor_avx2(bp + (half + q0) * plane_bytes,
                             bp + (sz - step + q0) * plane_bytes,
                             (a1 - q0) * plane_bytes);
            }
            cur += (q1 - q0);
        }
    }

    void par_taylor_expand_coop(uint8_t* buf, size_t n_tot, size_t shift_deg,
                                size_t plane_bytes, uint32_t tid,
                                uint32_t team_size, SpinBarrier* bar) const noexcept {
        if (team_size <= 1u) {
            taylor_expand_contiguous_rec(buf, n_tot, shift_deg, plane_bytes);
            return;
        }
        for (size_t sz = n_tot; sz > shift_deg; sz >>= 1) {
            const size_t num_blks = n_tot / sz;
            if (num_blks >= team_size) {
                size_t b0 = 0u, b1 = 0u;
                split_range_aligned(num_blks, sz * plane_bytes, tid, team_size, b0, b1);
                for (size_t b = b0; b < b1; ++b) {
                    taylor_expand_contiguous_rec(buf + b * sz * plane_bytes, sz, shift_deg, plane_bytes);
                }
                team_sync(bar);
                return;
            }
            taylor_level_expand_slice(buf, n_tot, sz, shift_deg, plane_bytes, tid, team_size);
            team_sync(bar);
        }
    }

    void par_taylor_unexpand_coop(uint8_t* buf, size_t n_tot, size_t shift_deg,
                                  size_t plane_bytes, uint32_t tid,
                                  uint32_t team_size, SpinBarrier* bar) const noexcept {
        if (team_size <= 1u) {
            taylor_unexpand_contiguous_rec(buf, n_tot, shift_deg, plane_bytes);
            return;
        }
        size_t leaf_sz = n_tot;
        while (leaf_sz > shift_deg && (n_tot / leaf_sz) < team_size) {
            leaf_sz >>= 1;
        }
        size_t start_sz = shift_deg << 1;
        if (leaf_sz > shift_deg) {
            const size_t num_blks = n_tot / leaf_sz;
            size_t b0 = 0u, b1 = 0u;
            split_range_aligned(num_blks, leaf_sz * plane_bytes, tid, team_size, b0, b1);
            for (size_t b = b0; b < b1; ++b) {
                taylor_unexpand_contiguous_rec(buf + b * leaf_sz * plane_bytes,
                                               leaf_sz, shift_deg, plane_bytes);
            }
            team_sync(bar);
            start_sz = leaf_sz << 1;
        }
        for (size_t sz = start_sz; sz <= n_tot; sz <<= 1) {
            taylor_level_unexpand_slice(buf, n_tot, sz, shift_deg, plane_bytes, tid, team_size);
            team_sync(bar);
        }
    }

    // Shared-barrier cooperative Taylor pair on (bufA, bufB) (halves barriers + doubles leaf blocks!)
    void par_taylor_expand_pair_coop(uint8_t* bufA, uint8_t* bufB, size_t n_tot, size_t shift_deg,
                                     size_t plane_bytes, uint32_t tid,
                                     uint32_t team_size, SpinBarrier* bar) const noexcept {
        if (team_size <= 1u) {
            taylor_expand_contiguous_rec(bufA, n_tot, shift_deg, plane_bytes);
            taylor_expand_contiguous_rec(bufB, n_tot, shift_deg, plane_bytes);
            return;
        }
        for (size_t sz = n_tot; sz > shift_deg; sz >>= 1) {
            const size_t num_blks = n_tot / sz;
            const size_t total_blks = 2u * num_blks;
            if (total_blks >= team_size) {
                size_t t0 = 0u, t1 = 0u;
                split_range_aligned(total_blks, sz * plane_bytes, tid, team_size, t0, t1);
                for (size_t t = t0; t < t1; ++t) {
                    uint8_t* bp = (t < num_blks)
                        ? (bufA + t * sz * plane_bytes)
                        : (bufB + (t - num_blks) * sz * plane_bytes);
                    taylor_expand_contiguous_rec(bp, sz, shift_deg, plane_bytes);
                }
                team_sync(bar);
                return;
            }
            taylor_level_expand_slice(bufA, n_tot, sz, shift_deg, plane_bytes, tid, team_size);
            taylor_level_expand_slice(bufB, n_tot, sz, shift_deg, plane_bytes, tid, team_size);
            team_sync(bar);
        }
    }

    void par_taylor_unexpand_pair_coop(uint8_t* bufA, uint8_t* bufB, size_t n_tot, size_t shift_deg,
                                       size_t plane_bytes, uint32_t tid,
                                       uint32_t team_size, SpinBarrier* bar) const noexcept {
        if (team_size <= 1u) {
            taylor_unexpand_contiguous_rec(bufA, n_tot, shift_deg, plane_bytes);
            taylor_unexpand_contiguous_rec(bufB, n_tot, shift_deg, plane_bytes);
            return;
        }
        size_t leaf_sz = n_tot;
        while (leaf_sz > shift_deg && (2u * (n_tot / leaf_sz)) < team_size) {
            leaf_sz >>= 1;
        }
        size_t start_sz = shift_deg << 1;
        if (leaf_sz > shift_deg) {
            const size_t num_blks = n_tot / leaf_sz;
            const size_t total_blks = 2u * num_blks;
            size_t t0 = 0u, t1 = 0u;
            split_range_aligned(total_blks, leaf_sz * plane_bytes, tid, team_size, t0, t1);
            for (size_t t = t0; t < t1; ++t) {
                uint8_t* bp = (t < num_blks)
                    ? (bufA + t * leaf_sz * plane_bytes)
                    : (bufB + (t - num_blks) * leaf_sz * plane_bytes);
                taylor_unexpand_contiguous_rec(bp, leaf_sz, shift_deg, plane_bytes);
            }
            team_sync(bar);
            start_sz = leaf_sz << 1;
        }
        for (size_t sz = start_sz; sz <= n_tot; sz <<= 1) {
            taylor_level_unexpand_slice(bufA, n_tot, sz, shift_deg, plane_bytes, tid, team_size);
            taylor_level_unexpand_slice(bufB, n_tot, sz, shift_deg, plane_bytes, tid, team_size);
            team_sync(bar);
        }
    }

    void par_taylor_expand_s2_split_coop(uint8_t* q_mon, uint8_t* A_buf, uint8_t* B_buf,
                                         size_t n_tot, size_t plane_bytes, uint32_t tid,
                                         uint32_t team_size, SpinBarrier* bar) const noexcept {
        if (team_size <= 1u) {
            taylor_expand_s2_split_rec(q_mon, A_buf, B_buf, n_tot, plane_bytes);
            return;
        }
        for (size_t sz = n_tot; sz >= 16u; sz >>= 1) {
            const size_t num_blks = n_tot / sz;
            if (num_blks >= team_size || sz == 16u) {
                size_t b0 = 0u, b1 = 0u;
                split_range_aligned(num_blks, sz * plane_bytes, tid, team_size, b0, b1);
                for (size_t b = b0; b < b1; ++b) {
                    taylor_expand_s2_split_rec(q_mon + b * sz * plane_bytes,
                                               A_buf + b * (sz >> 1) * plane_bytes,
                                               B_buf + b * (sz >> 1) * plane_bytes,
                                               sz, plane_bytes);
                }
                team_sync(bar);
                return;
            }
            taylor_level_expand_slice(q_mon, n_tot, sz, 2u, plane_bytes, tid, team_size);
            team_sync(bar);
        }
    }

    void par_taylor_unexpand_s2_merge_coop(uint8_t* q_mon_out, const uint8_t* A_buf, const uint8_t* B_buf,
                                           size_t n_tot, size_t plane_bytes, uint32_t tid,
                                           uint32_t team_size, SpinBarrier* bar) const noexcept {
        if (team_size <= 1u) {
            taylor_unexpand_s2_merge_rec(q_mon_out, A_buf, B_buf, n_tot, plane_bytes);
            return;
        }
        size_t leaf_sz = n_tot;
        while (leaf_sz > 16u && (n_tot / leaf_sz) < team_size) {
            leaf_sz >>= 1;
        }
        const size_t num_blks = n_tot / leaf_sz;
        size_t b0 = 0u, b1 = 0u;
        split_range_aligned(num_blks, leaf_sz * plane_bytes, tid, team_size, b0, b1);
        for (size_t b = b0; b < b1; ++b) {
            taylor_unexpand_s2_merge_rec(q_mon_out + b * leaf_sz * plane_bytes,
                                         A_buf + b * (leaf_sz >> 1) * plane_bytes,
                                         B_buf + b * (leaf_sz >> 1) * plane_bytes,
                                         leaf_sz, plane_bytes);
        }
        team_sync(bar);
        for (size_t sz = leaf_sz << 1; sz <= n_tot; sz <<= 1) {
            taylor_level_unexpand_slice(q_mon_out, n_tot, sz, 2u, plane_bytes, tid, team_size);
            team_sync(bar);
        }
    }

    // Single-a_2 Forward (clobbers q_mon; emits Remainder (p0,p1,p2,p3), caller toggles lazily!)
    // Fused transpose + m2c(128) + ctx_t1 LCH + dual-buffer (c_buf_A, c_buf_B) egress (0 ab_slab copy!)
    // my_scratch is this thread's private kV4CThreadScratchRows * plane_bytes slice!
    template <typename NeedInnerCosetFn, typename Emit4Fn>
    void single_a2_forward_coop(uint8_t* q_mon,
                                uint8_t* ab_slab,
                                uint8_t a2,
                                size_t plane_bytes,
                                uint8_t* my_scratch,
                                uint32_t tid,
                                uint32_t team_size,
                                SpinBarrier* bar,
                                NeedInnerCosetFn&& need_inner_coset,
                                Emit4Fn&& emit4) const noexcept {
        uint32_t last_needed_m = 0u;
        for (uint32_t m = 0u; m < 128u; ++m) {
            if (need_inner_coset(m)) last_needed_m = m + 1u;
        }
        if (last_needed_m == 0u) return;

        if (a2 != 1u) {
            const auto& ptab = pow_tab[a2];
            size_t k0 = 0u, k1 = 0u;
            split_range_aligned(65536u, plane_bytes, tid, team_size, k0, k1);
            uint32_t rem = static_cast<uint32_t>(k0 % 255u);
            for (size_t k = k0; k < k1; ++k) {
                const uint8_t sc = ptab[rem];
                if (++rem == 255u) rem = 0u;
                if (sc != 1u) {
                    uint8_t* row = q_mon + k * plane_bytes;
                    gf8_scale_avx2(row, row, plane_bytes, sc);
                }
            }
            team_sync(bar);
        }

        uint8_t* A_buf = ab_slab;
        uint8_t* B_buf = ab_slab + static_cast<size_t>(32768u) * plane_bytes;
        par_taylor_expand_s2_split_coop(q_mon, A_buf, B_buf, 65536u, plane_bytes, tid, team_size, bar);
        par_taylor_expand_pair_coop(A_buf, B_buf, 32768u, 256u, plane_bytes, tid, team_size, bar);

        const size_t row_stride = v4c_row_stride(128u, plane_bytes);
        const size_t slab128_sz = v4c_slab_bytes(128u, plane_bytes);
        const uint32_t up_out_lim = (last_needed_m <= 64u) ? next_pow2_u32(last_needed_m) : 0u;
        uint8_t* A_v3b = q_mon;
        uint8_t* B_v3b = q_mon + slab128_sz;
        size_t kt0 = 0u, kt1 = 0u;
        split_range_aligned(256u, plane_bytes, tid, team_size, kt0, kt1);
        for (size_t k0 = kt0; k0 < kt1; k0 += 16u) {
            const size_t k1 = std::min(kt1, k0 + 16u);
            for (uint32_t j = 0u; j < 128u; ++j) {
                const uint8_t* ab_j = A_buf + static_cast<size_t>(256u * j) * plane_bytes;
                const uint8_t* bb_j = B_buf + static_cast<size_t>(256u * j) * plane_bytes;
                const size_t j_off = static_cast<size_t>(j) * plane_bytes;
                for (size_t k = k0; k < k1; ++k) {
                    std::memcpy(A_v3b + k * row_stride + j_off, ab_j + k * plane_bytes, plane_bytes);
                    std::memcpy(B_v3b + k * row_stride + j_off, bb_j + k * plane_bytes, plane_bytes);
                }
            }
            for (size_t k = k0; k < k1; ++k) {
                uint8_t* ar = A_v3b + k * row_stride;
                uint8_t* br = B_v3b + k * row_stride;
                monomial_to_cantor_gf256_avx2(ar, plane_bytes, plane_bytes, 128u);
                gf8_lch_fft_slab(ctx_t1, ar, plane_bytes, plane_bytes, 0u, 128u, kopts, 0u, up_out_lim);
                monomial_to_cantor_gf256_avx2(br, plane_bytes, plane_bytes, 128u);
                gf8_lch_fft_slab(ctx_t1, br, plane_bytes, plane_bytes, 0u, 128u, kopts, 0u, up_out_lim);
            }
        }
        team_sync(bar);

        // Fused A+B inner coset egress inside thread-private my_scratch (rows 0..255 = c_buf_A, 256..511 = c_buf_B;
        // rows 512..519 remain free for caller's emit4 callback!)
        uint8_t* c_buf_A = my_scratch;
        uint8_t* c_buf_B = c_buf_A + 256u * plane_bytes;
        for (uint32_t m = tid; m < last_needed_m; m += team_size) {
            if (!need_inner_coset(m)) continue;
            const uint8_t t1 = ctx_t1.points[m];
            const uint8_t* ptab = pow_tab[t1].data();
            v3b_gather_scale_256_avx2(c_buf_A, A_v3b + static_cast<size_t>(m) * plane_bytes,
                                      row_stride, plane_bytes, ptab);
            monomial_to_cantor_gf256_avx2(c_buf_A, plane_bytes, plane_bytes, 256u);
            gf8_lch_fft_slab(ctx_low128, c_buf_A, 2u * plane_bytes, 2u * plane_bytes, 0u, 128u, kopts);

            v3b_gather_scale_256_avx2(c_buf_B, B_v3b + static_cast<size_t>(m) * plane_bytes,
                                      row_stride, plane_bytes, ptab);
            monomial_to_cantor_gf256_avx2(c_buf_B, plane_bytes, plane_bytes, 256u);
            gf8_lch_fft_slab(ctx_low128, c_buf_B, 2u * plane_bytes, 2u * plane_bytes, 0u, 128u, kopts);

            const uint32_t base = 128u * m;
            for (uint32_t j = 0u; j < 128u; ++j) {
                uint8_t* p0 = c_buf_A + static_cast<size_t>(2u * j) * plane_bytes;
                uint8_t* p1 = p0 + plane_bytes;
                uint8_t* p2 = c_buf_B + static_cast<size_t>(2u * j) * plane_bytes;
                uint8_t* p3 = p2 + plane_bytes;
                emit4(base + j, p0, p1, p2, p3);
            }
        }
        team_sync(bar);
    }

    // Single-a_2 Inverse (in_point_gf32=false for zero-leaf-mul Remainder ingest!)
    // Fused A+B ingress (0 ab_slab copy + restored last_nz_j pruning!) + fused ctx_t1 IFFT/c2m(128)/transpose!
    // my_scratch is this thread's private kV4CThreadScratchRows * plane_bytes slice!
    template <typename Load4Fn>
    void single_a2_inverse_coop(uint8_t* q_mon_out,
                                uint8_t* ab_slab,
                                uint8_t a2,
                                size_t plane_bytes,
                                bool in_point_gf32,
                                uint8_t* my_scratch,
                                uint32_t tid,
                                uint32_t team_size,
                                SpinBarrier* bar,
                                Load4Fn&& load4) const noexcept {
        const size_t row_stride = v4c_row_stride(128u, plane_bytes);
        const size_t slab128_sz = v4c_slab_bytes(128u, plane_bytes);
        uint8_t* A_v3b = q_mon_out;
        uint8_t* B_v3b = q_mon_out + slab128_sz;
        uint8_t* c_buf_A = my_scratch;
        uint8_t* c_buf_B = c_buf_A + 256u * plane_bytes;

        size_t m0 = 0u, m1 = 0u;
        split_range_aligned(128u, plane_bytes, tid, team_size, m0, m1);
        for (size_t ms = m0; ms < m1; ++ms) {
            const uint32_t m = static_cast<uint32_t>(ms);
            const uint8_t t1 = ctx_t1.points[m];
            const uint32_t base = 128u * m;
            uint32_t last_nz_j = 0u;
            for (uint32_t j = 0u; j < 128u; ++j) {
                uint8_t* a0 = c_buf_A + static_cast<size_t>(2u * j) * plane_bytes;
                uint8_t* a1 = a0 + plane_bytes;
                uint8_t* b0 = c_buf_B + static_cast<size_t>(2u * j) * plane_bytes;
                uint8_t* b1 = b0 + plane_bytes;
                if (load4(base + j, a0, a1, b0, b1)) {
                    last_nz_j = j + 1u;
                    if (in_point_gf32) {
                        v4b_point_to_rem_avx2(a0, a1, b0, b1, plane_bytes, y0_star[base + j], tw_a01[base + j]);
                    }
                } else {
                    std::memset(a0, 0, 2u * plane_bytes);
                    std::memset(b0, 0, 2u * plane_bytes);
                }
            }
            uint8_t* col_A = A_v3b + ms * plane_bytes;
            uint8_t* col_B = B_v3b + ms * plane_bytes;
            if (last_nz_j == 0u) {
                for (uint32_t k = 0u; k < 256u; ++k) {
                    std::memset(col_A + static_cast<size_t>(k) * row_stride, 0, plane_bytes);
                    std::memset(col_B + static_cast<size_t>(k) * row_stride, 0, plane_bytes);
                }
                continue;
            }
            const uint32_t j_lim = (last_nz_j <= 64u) ? next_pow2_u32(last_nz_j) : 0u;
            const uint8_t* iptab = inv_pow_tab[t1].data();
            gf8_lch_ifft_slab(ctx_low128, c_buf_A, 2u * plane_bytes, 2u * plane_bytes, 0u, 128u, kopts, j_lim);
            cantor_to_monomial_gf256_avx2(c_buf_A, plane_bytes, plane_bytes, 256u);
            v3b_scatter_unscale_256_avx2(col_A, c_buf_A, row_stride, plane_bytes, iptab);

            gf8_lch_ifft_slab(ctx_low128, c_buf_B, 2u * plane_bytes, 2u * plane_bytes, 0u, 128u, kopts, j_lim);
            cantor_to_monomial_gf256_avx2(c_buf_B, plane_bytes, plane_bytes, 256u);
            v3b_scatter_unscale_256_avx2(col_B, c_buf_B, row_stride, plane_bytes, iptab);
        }
        team_sync(bar);

        uint8_t* A_buf = ab_slab;
        uint8_t* B_buf = ab_slab + static_cast<size_t>(32768u) * plane_bytes;
        size_t kt0 = 0u, kt1 = 0u;
        split_range_aligned(256u, plane_bytes, tid, team_size, kt0, kt1);
        for (size_t k0 = kt0; k0 < kt1; k0 += 16u) {
            const size_t k1 = std::min(kt1, k0 + 16u);
            for (size_t k = k0; k < k1; ++k) {
                uint8_t* ar = A_v3b + k * row_stride;
                uint8_t* br = B_v3b + k * row_stride;
                gf8_lch_ifft_slab(ctx_t1, ar, plane_bytes, plane_bytes, 0u, 128u, kopts);
                cantor_to_monomial_gf256_avx2(ar, plane_bytes, plane_bytes, 128u);
                gf8_lch_ifft_slab(ctx_t1, br, plane_bytes, plane_bytes, 0u, 128u, kopts);
                cantor_to_monomial_gf256_avx2(br, plane_bytes, plane_bytes, 128u);
            }
            for (uint32_t j = 0u; j < 128u; ++j) {
                uint8_t* ab_j = A_buf + static_cast<size_t>(256u * j) * plane_bytes;
                uint8_t* bb_j = B_buf + static_cast<size_t>(256u * j) * plane_bytes;
                const size_t j_off = static_cast<size_t>(j) * plane_bytes;
                for (size_t k = k0; k < k1; ++k) {
                    std::memcpy(ab_j + k * plane_bytes, A_v3b + k * row_stride + j_off, plane_bytes);
                    std::memcpy(bb_j + k * plane_bytes, B_v3b + k * row_stride + j_off, plane_bytes);
                }
            }
        }
        team_sync(bar);

        par_taylor_unexpand_pair_coop(A_buf, B_buf, 32768u, 256u, plane_bytes, tid, team_size, bar);
        par_taylor_unexpand_s2_merge_coop(q_mon_out, A_buf, B_buf, 65536u, plane_bytes, tid, team_size, bar);

        if (a2 != 1u) {
            const auto& iptab = inv_pow_tab[a2];
            size_t k0 = 0u, k1 = 0u;
            split_range_aligned(65536u, plane_bytes, tid, team_size, k0, k1);
            uint32_t rem = static_cast<uint32_t>(k0 % 255u);
            for (size_t k = k0; k < k1; ++k) {
                const uint8_t sc = iptab[rem];
                if (++rem == 255u) rem = 0u;
                if (sc != 1u) {
                    uint8_t* row = q_mon_out + k * plane_bytes;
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
        copy_coset_coop(ab_slab, poly_in_65536, plane_bytes, tid, team_size, bar);
        par_taylor_expand_coop(ab_slab, 65536u, 256u, plane_bytes, tid, team_size, bar);

        const size_t row_stride = v4c_row_stride(128u, plane_bytes);
        uint8_t* c_buf = team_scratch + static_cast<size_t>(tid) * kV4CThreadScratchRows * plane_bytes;
        size_t kt0 = 0u, kt1 = 0u;
        split_range_aligned(256u, plane_bytes, tid, team_size, kt0, kt1);
        for (size_t k = kt0; k < kt1; ++k) {
            for (uint32_t m = 0u; m < 256u; ++m) {
                std::memcpy(c_buf + static_cast<size_t>(m) * plane_bytes,
                            ab_slab + (static_cast<size_t>(256u * m) + k) * plane_bytes, plane_bytes);
            }
            monomial_to_cantor_gf256_avx2(c_buf, plane_bytes, plane_bytes, 256u);
            uint8_t* dst_row = v3b_tmp + k * row_stride;
            std::memcpy(dst_row, c_buf, static_cast<size_t>(128u) * plane_bytes);
            gf8_xor_avx2(dst_row, c_buf + static_cast<size_t>(128u) * plane_bytes,
                         static_cast<size_t>(128u) * plane_bytes);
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
        size_t kt0 = 0u, kt1 = 0u;
        split_range_aligned(256u, plane_bytes, tid, team_size, kt0, kt1);
        for (size_t k = kt0; k < kt1; ++k) {
            std::memset(c_buf, 0, static_cast<size_t>(128u) * plane_bytes);
            const uint8_t* src_row = v3b_tmp + k * row_stride;
            std::memcpy(c_buf + static_cast<size_t>(128u) * plane_bytes,
                        src_row, static_cast<size_t>(128u) * plane_bytes);
            cantor_to_monomial_gf256_avx2(c_buf, plane_bytes, plane_bytes, 256u);
            for (uint32_t m = 0u; m < 256u; ++m) {
                std::memcpy(poly_out_65536 + (static_cast<size_t>(256u * m) + k) * plane_bytes,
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
        size_t kt0 = 0u, kt1 = 0u;
        split_range_aligned(256u, plane_bytes, tid, team_size, kt0, kt1);
        for (size_t k = kt0; k < kt1; ++k) {
            uint8_t* row = v3b_tmp + k * row_stride;
            cantor_to_monomial_gf256_avx2(row, plane_bytes, plane_bytes, 128u);
            for (uint32_t m = 0u; m < 128u; ++m) {
                std::memcpy(poly_out_32768 + (static_cast<size_t>(256u * m) + k) * plane_bytes,
                            row + static_cast<size_t>(m) * plane_bytes, plane_bytes);
            }
        }
        team_sync(bar);
        par_taylor_unexpand_coop(poly_out_32768, 32768u, 256u, plane_bytes, tid, team_size, bar);
    }

    // In-place ascending Cantor + monomial formal derivative inside L1d outer_buf[0..B-1]
    // Each row has k_chunk (even, <= 16) sub-rows of plane_bytes starting at even row k0.
    // tmp_odd has >= (k_chunk / 2) * plane_bytes scratch (fits in spare rows 512..519 of team_scratch!).
    void outer_deriv_in_buf(uint8_t* outer_buf, uint32_t B, size_t k_chunk, size_t plane_bytes,
                            size_t k0, const uint8_t* opt_top_mon_32768,
                            uint8_t* tmp_odd) const noexcept {
        const size_t chunk_bytes = k_chunk * plane_bytes;
        const uint32_t log_b = (B > 1u) ? static_cast<uint32_t>(std::countr_zero(B)) : 0u;
        const size_t half_k = k_chunk >> 1;
        for (uint32_t m = 0u; m < B; ++m) {
            uint8_t* dst_m = outer_buf + static_cast<size_t>(m) * chunk_bytes;
            for (size_t h = 0u; h < half_k; ++h) {
                std::memcpy(tmp_odd + h * plane_bytes, dst_m + (2u * h + 1u) * plane_bytes, plane_bytes);
            }
            bool first = true;
            for (uint32_t j = 0u; j < log_b; ++j) {
                const uint32_t bit = 1u << j;
                if ((m & bit) == 0u) {
                    const uint8_t* src_hi = outer_buf + static_cast<size_t>(m | bit) * chunk_bytes;
                    if (first) {
                        std::memcpy(dst_m, src_hi, chunk_bytes);
                        first = false;
                    } else {
                        gf8_xor_avx2(dst_m, src_hi, chunk_bytes);
                    }
                }
            }
            if (first) {
                std::memset(dst_m, 0, chunk_bytes);
            }
            for (size_t h = 0u; h < half_k; ++h) {
                gf8_xor_avx2(dst_m + (2u * h) * plane_bytes, tmp_odd + h * plane_bytes, plane_bytes);
            }
            if (m == 0u && opt_top_mon_32768 != nullptr && k0 < 32768u) {
                const size_t top_n = std::min(k_chunk, static_cast<size_t>(32768u) - k0);
                gf8_xor_avx2(dst_m, opt_top_mon_32768 + k0 * plane_bytes, top_n * plane_bytes);
            }
        }
    }

    // Unified byte-budgeted strip-mined Outer a_2 LCH pipeline:
    //   Supports standalone FFT, standalone IFFT, standalone Deriv, IFFT+Deriv, Deriv+FFT, IFFT+Deriv+FFT,
    //   PLUS fused IFFT + optional pre-IFFT deriv_acc + direct XOR/XOR-scale accumulation into acc_xor_dst
    //   (eliminates 2 full DRAM passes over coset_base + 2 barriers per block!).
    void outer_a2_fused_coop(uint8_t* coset_base, size_t coset_stride,
                             uint32_t shift, uint32_t B, size_t plane_bytes,
                             bool do_ifft, bool do_deriv, bool do_fft,
                             const uint8_t* opt_top_mon_32768,
                             uint8_t* team_scratch, uint32_t tid,
                             uint32_t team_size, SpinBarrier* bar,
                             uint8_t* acc_xor_dst = nullptr,
                             uint8_t acc_xor_scale = 1u,
                             uint8_t* opt_deriv_acc = nullptr,
                             const uint8_t* opt_deriv_scales = nullptr) const noexcept {
        if (!do_deriv && B <= 1u) {
            if (acc_xor_dst != nullptr || opt_deriv_acc != nullptr) {
                size_t k0 = 0u, k1 = 0u;
                split_range_aligned(65536u, plane_bytes, tid, team_size, k0, k1);
                if (k0 < k1) {
                    const size_t off = k0 * plane_bytes;
                    const size_t nbytes = (k1 - k0) * plane_bytes;
                    if (opt_deriv_acc != nullptr && opt_deriv_scales != nullptr && opt_deriv_scales[0] != 0u) {
                        const uint8_t ds = opt_deriv_scales[0];
                        if (ds == 1u) gf8_xor_avx2(opt_deriv_acc + off, coset_base + off, nbytes);
                        else gf8_xor_scale_acc_avx2(opt_deriv_acc + off, coset_base + off, nbytes, ds);
                    }
                    if (acc_xor_dst != nullptr) {
                        if (acc_xor_scale == 1u) gf8_xor_avx2(acc_xor_dst + off, coset_base + off, nbytes);
                        else gf8_xor_scale_acc_avx2(acc_xor_dst + off, coset_base + off, nbytes, acc_xor_scale);
                    }
                }
                team_sync(bar);
            }
            return;
        }

        // Direct in-place fastpath for pure FFT/IFFT with B <= 8 (0 gather/scatter, <=8 TLB streams!)
        if (!do_deriv && B <= 8u) {
            size_t k_chunk = std::max<size_t>(2u, 16384u / (static_cast<size_t>(B) * plane_bytes));
            size_t kc_p2 = 1u;
            while ((kc_p2 << 1) <= k_chunk && (kc_p2 << 1) <= 256u) kc_p2 <<= 1;
            if (kc_p2 < 2u) kc_p2 = 2u;
            const size_t num_strips = 65536u / kc_p2;
            size_t s0 = 0u, s1 = 0u;
            split_range_aligned(num_strips, kc_p2 * plane_bytes, tid, team_size, s0, s1);
            const size_t chunk_bytes = kc_p2 * plane_bytes;
            for (size_t s = s0; s < s1; ++s) {
                const size_t ko = s * chunk_bytes;
                if (opt_deriv_acc != nullptr && opt_deriv_scales != nullptr) {
                    uint8_t* da = opt_deriv_acc + ko;
                    for (uint32_t c = 0u; c < B; ++c) {
                        const uint8_t ds = opt_deriv_scales[c];
                        if (ds == 0u) continue;
                        const uint8_t* src = coset_base + static_cast<size_t>(c) * coset_stride + ko;
                        if (ds == 1u) gf8_xor_avx2(da, src, chunk_bytes);
                        else gf8_xor_scale_acc_avx2(da, src, chunk_bytes, ds);
                    }
                }
                if (do_ifft) gf8_lch_ifft_slab(ctx_a2, coset_base + ko, coset_stride, chunk_bytes, shift, B, kopts);
                if (do_fft)  gf8_lch_fft_slab(ctx_a2, coset_base + ko, coset_stride, chunk_bytes, shift, B, kopts);
                if (acc_xor_dst != nullptr) {
                    for (uint32_t c = 0u; c < B; ++c) {
                        uint8_t* dst = acc_xor_dst + static_cast<size_t>(c) * coset_stride + ko;
                        const uint8_t* src = coset_base + static_cast<size_t>(c) * coset_stride + ko;
                        if (acc_xor_scale == 1u) gf8_xor_avx2(dst, src, chunk_bytes);
                        else gf8_xor_scale_acc_avx2(dst, src, chunk_bytes, acc_xor_scale);
                    }
                }
            }
            team_sync(bar);
            return;
        }

        // Strip-mined L1d-resident path (uses all 512 rows of team_scratch for outer_buf + rows 512..519 for tmp_odd)
        uint8_t* outer_buf = team_scratch + static_cast<size_t>(tid) * kV4CThreadScratchRows * plane_bytes;
        uint8_t* tmp_odd = outer_buf + 512u * plane_bytes;
        const size_t k_cap_buf = static_cast<size_t>(512u / B);
        const size_t k_cap_l1 = std::max<size_t>(1u, 24576u / (static_cast<size_t>(B) * plane_bytes));
        size_t k_lim = std::min(k_cap_buf, k_cap_l1);
        if (do_deriv) {
            k_lim = std::min<size_t>(k_lim, 16u);  // tmp_odd has 8 rows => k_chunk <= 16!
            if (k_lim < 2u) k_lim = 2u;            // Must be even for (2p, 2p+1) pairs; 512/B >= 2 always!
        } else if (plane_bytes == 32u && k_lim < 2u) {
            k_lim = 2u;                            // Always fetch >= 64B full cache line!
        }
        size_t k_chunk = 1u;
        while ((k_chunk << 1) <= k_lim) k_chunk <<= 1;
        if (do_deriv && k_chunk < 2u) k_chunk = 2u;

        const size_t num_strips = 65536u / k_chunk;
        size_t s0 = 0u, s1 = 0u;
        split_range_aligned(num_strips, k_chunk * plane_bytes, tid, team_size, s0, s1);
        const size_t chunk_bytes = k_chunk * plane_bytes;

        for (size_t s = s0; s < s1; ++s) {
            const size_t k0 = s * k_chunk;
            const size_t ko = k0 * plane_bytes;
            for (uint32_t c = 0u; c < B; ++c) {
                std::memcpy(outer_buf + static_cast<size_t>(c) * chunk_bytes,
                            coset_base + static_cast<size_t>(c) * coset_stride + ko, chunk_bytes);
            }
            if (opt_deriv_acc != nullptr && opt_deriv_scales != nullptr) {
                uint8_t* da = opt_deriv_acc + ko;
                for (uint32_t c = 0u; c < B; ++c) {
                    const uint8_t ds = opt_deriv_scales[c];
                    if (ds == 0u) continue;
                    const uint8_t* src = outer_buf + static_cast<size_t>(c) * chunk_bytes;
                    if (ds == 1u) gf8_xor_avx2(da, src, chunk_bytes);
                    else gf8_xor_scale_acc_avx2(da, src, chunk_bytes, ds);
                }
            }
            if (do_ifft && B > 1u) {
                gf8_lch_ifft_slab(ctx_a2, outer_buf, chunk_bytes, chunk_bytes, shift, B, kopts);
            }
            if (do_deriv) {
                outer_deriv_in_buf(outer_buf, B, k_chunk, plane_bytes, k0, opt_top_mon_32768, tmp_odd);
            }
            if (do_fft && B > 1u) {
                gf8_lch_fft_slab(ctx_a2, outer_buf, chunk_bytes, chunk_bytes, shift, B, kopts);
            }
            if (acc_xor_dst != nullptr) {
                for (uint32_t c = 0u; c < B; ++c) {
                    uint8_t* dst = acc_xor_dst + static_cast<size_t>(c) * coset_stride + ko;
                    const uint8_t* src = outer_buf + static_cast<size_t>(c) * chunk_bytes;
                    if (acc_xor_scale == 1u) gf8_xor_avx2(dst, src, chunk_bytes);
                    else gf8_xor_scale_acc_avx2(dst, src, chunk_bytes, acc_xor_scale);
                }
            } else {
                for (uint32_t c = 0u; c < B; ++c) {
                    std::memcpy(coset_base + static_cast<size_t>(c) * coset_stride + ko,
                                outer_buf + static_cast<size_t>(c) * chunk_bytes, chunk_bytes);
                }
            }
        }
        team_sync(bar);
    }

    void outer_a2_fft_coop(uint8_t* coset_base, size_t coset_stride,
                           uint32_t shift, uint32_t B, size_t plane_bytes,
                           uint8_t* team_scratch, uint32_t tid,
                           uint32_t team_size, SpinBarrier* bar) const noexcept {
        outer_a2_fused_coop(coset_base, coset_stride, shift, B, plane_bytes,
                            false, false, true, nullptr, team_scratch, tid, team_size, bar);
    }

    void outer_a2_ifft_coop(uint8_t* coset_base, size_t coset_stride,
                            uint32_t shift, uint32_t B, size_t plane_bytes,
                            uint8_t* team_scratch, uint32_t tid,
                            uint32_t team_size, SpinBarrier* bar) const noexcept {
        outer_a2_fused_coop(coset_base, coset_stride, shift, B, plane_bytes,
                            true, false, false, nullptr, team_scratch, tid, team_size, bar);
    }

    void outer_a2_ifft_xor_coop(uint8_t* acc_dst, uint8_t* work_src, size_t coset_stride,
                                uint32_t shift, uint32_t B, size_t plane_bytes,
                                uint8_t* team_scratch, uint32_t tid,
                                uint32_t team_size, SpinBarrier* bar,
                                uint8_t acc_scale = 1u,
                                uint8_t* opt_deriv_acc = nullptr,
                                const uint8_t* opt_deriv_scales = nullptr) const noexcept {
        outer_a2_fused_coop(work_src, coset_stride, shift, B, plane_bytes,
                            true, false, false, nullptr, team_scratch, tid, team_size, bar,
                            acc_dst, acc_scale, opt_deriv_acc, opt_deriv_scales);
    }

    // Extract A_polys[0..max_ord] (each 65536 * plane_bytes) from coset_base[0..B-1] via bulk L1d-tiled F_2 XORs!
    void extract_outer_hasse_at_zero_coop(const uint8_t* coset_base, size_t coset_stride,
                                          uint32_t B, uint32_t max_ord, size_t plane_bytes,
                                          uint8_t* const* A_out,
                                          uint32_t tid, uint32_t team_size,
                                          SpinBarrier* bar) const noexcept {
        CantorHasseMasks masks{};
        masks.init(B);
        size_t k_beg = 0u, k_end = 0u;
        split_range_aligned(65536u, plane_bytes, tid, team_size, k_beg, k_end);
        const size_t k_tile = std::max<size_t>(2u, 16384u / plane_bytes);
        for (size_t k0 = k_beg; k0 < k_end; k0 += k_tile) {
            const size_t kn = std::min(k_tile, k_end - k0);
            const size_t ko = k0 * plane_bytes;
            const size_t nbytes = kn * plane_bytes;
            std::memcpy(A_out[0] + ko, coset_base + ko, nbytes);
            if (max_ord >= 1u) {
                uint8_t* d1 = A_out[1] + ko;
                if (masks.n1 == 0u) {
                    std::memset(d1, 0, nbytes);
                } else {
                    std::memcpy(d1, coset_base + static_cast<size_t>(masks.idx1[0]) * coset_stride + ko, nbytes);
                    for (uint32_t i = 1u; i < masks.n1; ++i) {
                        gf8_xor_avx2(d1, coset_base + static_cast<size_t>(masks.idx1[i]) * coset_stride + ko, nbytes);
                    }
                }
            }
            if (max_ord >= 2u) {
                uint8_t* d2 = A_out[2] + ko;
                if (masks.n2 == 0u) {
                    std::memset(d2, 0, nbytes);
                } else {
                    std::memcpy(d2, coset_base + static_cast<size_t>(masks.idx2[0]) * coset_stride + ko, nbytes);
                    for (uint32_t i = 1u; i < masks.n2; ++i) {
                        gf8_xor_avx2(d2, coset_base + static_cast<size_t>(masks.idx2[i]) * coset_stride + ko, nbytes);
                    }
                }
            }
            if (max_ord >= 3u) {
                uint8_t* d3 = A_out[3] + ko;
                if (masks.n3 == 0u) {
                    std::memset(d3, 0, nbytes);
                } else {
                    std::memcpy(d3, coset_base + static_cast<size_t>(masks.idx3[0]) * coset_stride + ko, nbytes);
                    for (uint32_t i = 1u; i < masks.n3; ++i) {
                        gf8_xor_avx2(d3, coset_base + static_cast<size_t>(masks.idx3[i]) * coset_stride + ko, nbytes);
                    }
                }
            }
        }
        team_sync(bar);
    }

    // ------------------------------------------------------------------------
    // Cooperative Coset Memory Helpers (Bulk Contiguous Per-Thread Slices!)
    // ------------------------------------------------------------------------
    void zero_coset_coop(uint8_t* dst, size_t plane_bytes,
                         uint32_t tid, uint32_t team_size, SpinBarrier* bar) const noexcept {
        size_t k0 = 0u, k1 = 0u;
        split_range_aligned(65536u, plane_bytes, tid, team_size, k0, k1);
        if (k0 < k1) std::memset(dst + k0 * plane_bytes, 0, (k1 - k0) * plane_bytes);
        team_sync(bar);
    }

    void copy_coset_coop(uint8_t* dst, const uint8_t* src, size_t plane_bytes,
                         uint32_t tid, uint32_t team_size, SpinBarrier* bar) const noexcept {
        size_t k0 = 0u, k1 = 0u;
        split_range_aligned(65536u, plane_bytes, tid, team_size, k0, k1);
        if (k0 < k1) std::memcpy(dst + k0 * plane_bytes, src + k0 * plane_bytes, (k1 - k0) * plane_bytes);
        team_sync(bar);
    }

    void zero_cosets_coop(uint8_t* base, size_t coset_stride, uint32_t count, size_t plane_bytes,
                          uint32_t tid, uint32_t team_size, SpinBarrier* bar) const noexcept {
        size_t k0 = 0u, k1 = 0u;
        split_range_aligned(65536u, plane_bytes, tid, team_size, k0, k1);
        if (k0 < k1) {
            const size_t off = k0 * plane_bytes;
            const size_t nbytes = (k1 - k0) * plane_bytes;
            for (uint32_t lc = 0u; lc < count; ++lc) {
                std::memset(base + static_cast<size_t>(lc) * coset_stride + off, 0, nbytes);
            }
        }
        team_sync(bar);
    }

    void copy_cosets_coop(uint8_t* dst_base, const uint8_t* src_base, size_t coset_stride,
                          uint32_t count, size_t plane_bytes,
                          uint32_t tid, uint32_t team_size, SpinBarrier* bar) const noexcept {
        size_t k0 = 0u, k1 = 0u;
        split_range_aligned(65536u, plane_bytes, tid, team_size, k0, k1);
        if (k0 < k1) {
            const size_t off = k0 * plane_bytes;
            const size_t nbytes = (k1 - k0) * plane_bytes;
            for (uint32_t lc = 0u; lc < count; ++lc) {
                std::memcpy(dst_base + static_cast<size_t>(lc) * coset_stride + off,
                            src_base + static_cast<size_t>(lc) * coset_stride + off, nbytes);
            }
        }
        team_sync(bar);
    }

    void xor_cosets_coop(uint8_t* dst_base, const uint8_t* src_base, size_t coset_stride,
                         uint32_t count, size_t plane_bytes,
                         uint32_t tid, uint32_t team_size, SpinBarrier* bar) const noexcept {
        size_t k0 = 0u, k1 = 0u;
        split_range_aligned(65536u, plane_bytes, tid, team_size, k0, k1);
        if (k0 < k1) {
            const size_t off = k0 * plane_bytes;
            const size_t nbytes = (k1 - k0) * plane_bytes;
            for (uint32_t lc = 0u; lc < count; ++lc) {
                gf8_xor_avx2(dst_base + static_cast<size_t>(lc) * coset_stride + off,
                             src_base + static_cast<size_t>(lc) * coset_stride + off, nbytes);
            }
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

    // Few-coset Cantor-weight evaluation of outer polynomial src_slabs[0..B-1] at target_c
    // (scaled by outer_scale, optionally XORing opt_top_mon_32768 on k < 32768).
    // Avoids B-coset copy + full B-pt outer FFT when only 1..few cosets in a block are dirty!
    void eval_outer_single_coset_coop(uint8_t* dst_coset,
                                      const uint8_t* src_slabs, size_t coset_stride,
                                      uint32_t B, uint32_t target_c, uint8_t outer_scale,
                                      const uint8_t* opt_top_mon_32768,
                                      size_t plane_bytes,
                                      uint32_t tid, uint32_t team_size,
                                      SpinBarrier* bar) const noexcept {
        const uint32_t log_b = (B > 1u) ? static_cast<uint32_t>(std::countr_zero(B)) : 0u;
        uint8_t w[256];
        w[0] = outer_scale;
        for (uint32_t j = 0u; j < log_b; ++j) {
            const uint8_t sj = ctx_a2.eval_s_bar(static_cast<int>(j), a2_vals[target_c]);
            const uint32_t half = 1u << j;
            for (uint32_t m = 0u; m < half; ++m) {
                w[m | half] = gf256_mul(w[m], sj);
            }
        }
        size_t k_beg = 0u, k_end = 0u;
        split_range_aligned(65536u, plane_bytes, tid, team_size, k_beg, k_end);
        const size_t k_tile = std::max<size_t>(2u, 16384u / plane_bytes);
        for (size_t k0 = k_beg; k0 < k_end; k0 += k_tile) {
            const size_t kn = std::min(k_tile, k_end - k0);
            const size_t off = k0 * plane_bytes;
            const size_t nbytes = kn * plane_bytes;
            uint8_t* dst = dst_coset + off;
            bool first = true;
            for (uint32_t m = 0u; m < B; ++m) {
                const uint8_t wm = w[m];
                if (wm == 0u) continue;
                const uint8_t* src = src_slabs + static_cast<size_t>(m) * coset_stride + off;
                if (first) {
                    if (wm == 1u) std::memcpy(dst, src, nbytes);
                    else gf8_scale_avx2(dst, src, nbytes, wm);
                    first = false;
                } else {
                    if (wm == 1u) gf8_xor_avx2(dst, src, nbytes);
                    else gf8_xor_scale_acc_avx2(dst, src, nbytes, wm);
                }
            }
            if (first) std::memset(dst, 0, nbytes);
            if (opt_top_mon_32768 != nullptr && k0 < 32768u) {
                const size_t top_n = std::min(kn, static_cast<size_t>(32768u) - k0);
                gf8_xor_avx2(dst, opt_top_mon_32768 + off, top_n * plane_bytes);
            }
        }
        team_sync(bar);
    }

    // ------------------------------------------------------------------------
    // Data-Plane Per-Slot Workspace Layout (CheckedWorkspaceLayout, 0 Mallocs!)
    // ------------------------------------------------------------------------
    struct DataSlotBuffers {
        size_t coset_sz = 0u;
        uint32_t pool_cosets = 0u;
        uint32_t num_ab_slabs = 1u;
        uint8_t* coset_pool = nullptr;
        uint8_t* ab_slab = nullptr;   // num_ab_slabs contiguous coset slabs (stride coset_sz)!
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

    struct TeamInfo {
        uint32_t tid = 0u;
        uint32_t team_size = 1u;
        SpinBarrier* bar = nullptr;
        uint32_t group_id = 0u;
        uint32_t num_groups = 1u;
        uint32_t sub_tid = 0u;
        uint32_t sub_size = 1u;
        SpinBarrier* sub_bar = nullptr;
    };

    static bool should_use_ccd_par(uint32_t work_items, uint32_t par_g, uint32_t num_groups) noexcept {
        return (num_groups >= 2u && par_g >= 2u && work_items >= 2u &&
                std::min(work_items, par_g) * 2u >= num_groups);
    }

    static uint32_t compute_wave_cap(uint32_t num_groups, uint32_t num_ab_slabs, uint32_t B) noexcept {
        if (num_groups < 2u || num_ab_slabs < 2u || B >= num_groups) return 1u;
        const uint32_t w_need = (num_groups + B - 1u) / B;
        for (uint32_t w = w_need; w >= 2u; --w) {
            const uint32_t extra_dst = (w - 1u) * B;
            const uint32_t need_par = std::min(num_groups, w * B);
            if (extra_dst + need_par <= num_ab_slabs) return w;
        }
        return 1u;
    }

    uint32_t slot_ab_slab_count(uint32_t num_groups) const noexcept {
        // Single-CCD slots (Hybrid2DCCD, num_groups == 1): 1 ab_slab keeps the entire slot L3-resident
        // with 100% 8/8 core utilization via CCD-local cooperative single_a2!
        if (num_groups <= 1u) return 1u;
        // Strictly independent of plane_bytes so slot_ws_bytes(pb, team, g) is strictly monotonic in pb
        // (every tail tile pb <= p_tile is guaranteed to fit inside the slot sized for p_tile!).
        // Also bounded by actual parallel coset work so small codes (e.g. N=32) reserve only 1 slab.
        const uint32_t k_cosets = (K + kCosetOrbits - 1u) / kCosetOrbits;
        const uint32_t m_cosets = (M + kCosetOrbits - 1u) / kCosetOrbits;
        const uint32_t max_work = (use_hasse || profile == Regime2ARateProfile::MidRateFull)
            ? M_par
            : std::min<uint32_t>(M_par, std::max<uint32_t>(1u, std::max(k_cosets, m_cosets)));
        const uint32_t max_par_g = std::min<uint32_t>(num_groups, max_work);
        if (max_par_g <= 1u) return 1u;
        const uint32_t extra = use_hasse
            ? (max_par_g - 1u)
            : ((blk_M2 < max_par_g && max_work > blk_M2)
                   ? std::min<uint32_t>(max_par_g - blk_M2, max_work - blk_M2)
                   : 0u);
        return std::min<uint32_t>(max_par_g + extra, 2u * max_par_g - 1u);
    }

    DataSlotBuffers layout_slot_ws(CheckedWorkspaceLayout& lay,
                                   size_t plane_bytes,
                                   uint32_t team_sz,
                                   uint32_t num_groups = 1u) const noexcept {
        DataSlotBuffers b{};
        const size_t raw_64k_cap = std::numeric_limits<size_t>::max() / 65536u;
        if (plane_bytes == 0u || plane_bytes > raw_64k_cap / 2u) {
            lay.overflow = true;
            return b;
        }
        b.coset_sz = v4c_coset_bytes(plane_bytes);
        b.pool_cosets = slot_pool_coset_count();
        b.num_ab_slabs = slot_ab_slab_count(num_groups);

        size_t pool_bytes = 0u, ab_bytes = 0u;
        if (!checked_mul_sz(static_cast<size_t>(b.pool_cosets), b.coset_sz, pool_bytes) ||
            !checked_mul_sz(static_cast<size_t>(b.num_ab_slabs), b.coset_sz, ab_bytes)) {
            lay.overflow = true;
            return b;
        }
        b.coset_pool = lay.alloc_bytes(pool_bytes);
        b.ab_slab = lay.alloc_bytes(ab_bytes);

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

    size_t slot_ws_bytes(size_t plane_bytes, uint32_t team_sz, uint32_t num_groups = 1u) const noexcept {
        CheckedWorkspaceLayout lay{};
        (void)layout_slot_ws(lay, plane_bytes, team_sz, num_groups);
        return lay.total_bytes();
    }

    size_t choose_plane_tile(size_t shard_bytes, uint32_t num_slots,
                             uint32_t num_groups = 1u) const noexcept {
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
        if (p_tile > 32u && slot_ws_bytes(p_tile, 1u, num_groups) > kTargetSlotCap) {
            // Monotone plateau (Carbon #498 [BUG-2]): largest 32B-aligned p_tile fitting <= 32 MiB!
            size_t lo = 1u;
            size_t hi = p_tile / 32u;
            while (lo + 1u < hi) {
                const size_t mid = lo + (hi - lo) / 2u;
                if (slot_ws_bytes(mid * 32u, 1u, num_groups) <= kTargetSlotCap) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            p_tile = lo * 32u;
        }
        return p_tile;
    }

    void choose_parallel_shape(size_t shard_bytes, ParallelStrategy strat,
                               uint32_t& num_slots_out, uint32_t& team_sz_out,
                               uint32_t& num_groups_out) const noexcept {
        const uint32_t hw_ccds = hw_num_ccds;
        const size_t num_128 = std::max<size_t>(1u, ceil_div_sz(shard_bytes, 128u));
        const size_t single_32 = slot_ws_bytes(32u, 1u, 1u);
        if (strat == ParallelStrategy::SingleThread || max_team_threads <= 1u) {
            num_slots_out = 1u;
            team_sz_out = 1u;
            num_groups_out = 1u;
            return;
        }
        const uint32_t eff_ccds = std::max<uint32_t>(1u, std::min<uint32_t>(hw_ccds, max_team_threads));
        if (strat == ParallelStrategy::ButterflyParallel ||
            single_32 >= (64u << 20) || num_128 < 2u ||
            num_128 * 2u < static_cast<size_t>(eff_ccds)) {
            num_slots_out = 1u;
            team_sz_out = max_team_threads;
            num_groups_out = eff_ccds;
            return;
        }
        const uint32_t max_ccd_slots = static_cast<uint32_t>(
            std::min<size_t>({static_cast<size_t>(max_team_threads),
                              static_cast<size_t>(hw_ccds), num_128}));
        num_slots_out = std::max<uint32_t>(1u, max_ccd_slots);
        team_sz_out = std::max<uint32_t>(1u, (max_team_threads + num_slots_out - 1u) / num_slots_out);
        num_groups_out = (num_slots_out >= 2u) ? 1u : eff_ccds;
    }

    // ------------------------------------------------------------------------
    // Unified Store-or-Verify Egress Helper (0 external R*v_tile buffer!)
    //   Handles full 128B packets + final 64B quarter-lane tail cleanly.
    // ------------------------------------------------------------------------
    inline void emit_shard_gf32(uint8_t* dst_or_rec,
                                const uint8_t* p0,
                                const uint8_t* p1,
                                const uint8_t* p2,
                                const uint8_t* p3,
                                size_t shard_slice_bytes,
                                const V4cVerifyCtx* vctx) const noexcept {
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
    // Tile Kernel 1: Zero-Hasse Direct Systematic Encode (HighRate & LowRate)
    //   - ZERO leaf muls in Remainder mode!
    //   - Optional parity_write_mask[0..M-1] writes ONLY requested parity shards!
    // ------------------------------------------------------------------------
    CHEETAH_NOINLINE_NOVEC
    void encode_direct_tile_coop(V4cPtrSlice data_shards,
                                 uint8_t* const* parity_shards,
                                 const void* const* verify_rec_shards,
                                 size_t byte_off,
                                 size_t shard_slice_bytes,
                                 size_t plane_bytes,
                                 uint8_t* slot_ws,
                                 size_t slot_cap,
                                 const TeamInfo& ti,
                                 const uint8_t* parity_write_mask = nullptr,
                                 const V4cVerifyCtx* vctx = nullptr) const noexcept {
        auto parity_ptr = [&](uint32_t p_idx) noexcept -> uint8_t* {
            return (vctx && verify_rec_shards)
                       ? const_cast<uint8_t*>(static_cast<const uint8_t*>(verify_rec_shards[p_idx]))
                       : parity_shards[p_idx];
        };
        const uint32_t tid = ti.tid;
        const uint32_t team_size = ti.team_size;
        SpinBarrier* bar = ti.bar;
        CheckedWorkspaceLayout lay(slot_ws, slot_cap);
        const DataSlotBuffers buf = layout_slot_ws(lay, plane_bytes, team_size, ti.num_groups);
        assert(!lay.overflow);

        const uint32_t B = blk_M2;
        const uint32_t num_blks = M_par / B;
        const size_t coset_sz = buf.coset_sz;
        uint8_t* acc_slabs = buf.coset_pool;
        uint8_t* work_slabs = buf.coset_pool + static_cast<size_t>(B) * coset_sz;
        uint8_t* my_sc = buf.team_scratch + static_cast<size_t>(tid) * kV4CThreadScratchRows * plane_bytes;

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
            zero_cosets_coop(acc_slabs, coset_sz, B, plane_bytes, tid, team_size, bar);

            std::array<uint32_t, 256> active_blks{};
            uint32_t n_act_blks = 0u;
            for (uint32_t blk = 1u; blk < num_blks; ++blk) {
                for (uint32_t lc = 0u; lc < B; ++lc) {
                    if (coset_has_data(blk * B + lc)) { active_blks[n_act_blks++] = blk; break; }
                }
            }

            const uint32_t W_cap = compute_wave_cap(ti.num_groups, buf.num_ab_slabs, B);
            for (uint32_t bi = 0u; bi < n_act_blks; ) {
                const uint32_t wave_blks = std::min(W_cap, n_act_blks - bi);
                const uint32_t wave_cosets = wave_blks * B;
                const uint32_t extra_dst = (wave_blks - 1u) * B;
                const uint32_t par_g = (buf.num_ab_slabs > extra_dst)
                    ? std::min(ti.num_groups, buf.num_ab_slabs - extra_dst) : 1u;
                const bool use_ccd_par = should_use_ccd_par(wave_cosets, par_g, ti.num_groups);

                auto blk_dst_base = [&](uint32_t wb) noexcept -> uint8_t* {
                    return (wb == 0u) ? work_slabs
                        : (buf.ab_slab + static_cast<size_t>(par_g + (wb - 1u) * B) * coset_sz);
                };

                if (use_ccd_par) {
                    if (ti.group_id < par_g) {
                        uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                        for (uint32_t idx = ti.group_id; idx < wave_cosets; idx += par_g) {
                            const uint32_t wb = idx / B;
                            const uint32_t lc = idx - wb * B;
                            const uint32_t c = active_blks[bi + wb] * B + lc;
                            uint8_t* dst = blk_dst_base(wb) + static_cast<size_t>(lc) * coset_sz;
                            if (!coset_has_data(c)) {
                                zero_coset_coop(dst, plane_bytes, ti.sub_tid, ti.sub_size, ti.sub_bar);
                            } else {
                                single_a2_inverse_coop(
                                    dst, my_ab, a2_vals[c], plane_bytes, point_evaluated,
                                    my_sc, ti.sub_tid, ti.sub_size, ti.sub_bar,
                                    [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                                        const int32_t s = orb_to_shard(c, pos);
                                        if (s < 0 || static_cast<uint32_t>(s) >= K) return false;
                                        load_shard_gf32_planar_avx2(
                                            p0, p1, p2, p3,
                                            data_shards.get(static_cast<uint32_t>(s)) + byte_off,
                                            shard_slice_bytes, wire_is_planar);
                                        return true;
                                    });
                            }
                        }
                    }
                    team_sync(bar);
                    for (uint32_t wb = 0u; wb < wave_blks; ++wb) {
                        outer_a2_ifft_xor_coop(acc_slabs, blk_dst_base(wb), coset_sz,
                                               active_blks[bi + wb] * B, B, plane_bytes,
                                               buf.team_scratch, tid, team_size, bar);
                    }
                    bi += wave_blks;
                } else {
                    const uint32_t blk = active_blks[bi++];
                    for (uint32_t lc = 0u; lc < B; ++lc) {
                        const uint32_t c = blk * B + lc;
                        uint8_t* dst = work_slabs + static_cast<size_t>(lc) * coset_sz;
                        if (!coset_has_data(c)) {
                            zero_coset_coop(dst, plane_bytes, tid, team_size, bar);
                            continue;
                        }
                        single_a2_inverse_coop(
                            dst, buf.ab_slab, a2_vals[c], plane_bytes, point_evaluated,
                            my_sc, tid, team_size, bar,
                            [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                                const int32_t s = orb_to_shard(c, pos);
                                if (s < 0 || static_cast<uint32_t>(s) >= K) return false;
                                load_shard_gf32_planar_avx2(
                                    p0, p1, p2, p3,
                                    data_shards.get(static_cast<uint32_t>(s)) + byte_off,
                                    shard_slice_bytes, wire_is_planar);
                                return true;
                            });
                    }
                    outer_a2_ifft_xor_coop(acc_slabs, work_slabs, coset_sz, blk * B, B, plane_bytes,
                                           buf.team_scratch, tid, team_size, bar);
                }
            }

            std::array<uint32_t, 256> par_cosets{};
            uint32_t n_par = 0u;
            for (uint32_t lc = 0u; lc < B; ++lc) {
                if (coset_has_target_parity(lc)) par_cosets[n_par++] = lc;
            }
            if (n_par == 0u) return;

            outer_a2_fft_coop(acc_slabs, coset_sz, 0u, B, plane_bytes,
                              buf.team_scratch, tid, team_size, bar);
            const uint32_t par_g = std::min(ti.num_groups, buf.num_ab_slabs);
            if (should_use_ccd_par(n_par, par_g, ti.num_groups)) {
                if (ti.group_id < par_g) {
                    uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                    for (uint32_t pi = ti.group_id; pi < n_par; pi += par_g) {
                        const uint32_t lc = par_cosets[pi];
                        single_a2_forward_coop(
                            acc_slabs + static_cast<size_t>(lc) * coset_sz, my_ab,
                            a2_vals[lc], plane_bytes, my_sc, ti.sub_tid, ti.sub_size, ti.sub_bar,
                            [&](uint32_t m1) { return inner_coset_has_target_parity(lc, m1); },
                            [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                                const int32_t s = orb_to_shard(lc, pos);
                                if (s < static_cast<int32_t>(K)) return;
                                const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                                if (!should_write_par(p_idx)) return;
                                if (point_evaluated) {
                                    v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                                }
                                emit_shard_gf32(parity_ptr(p_idx) + byte_off, p0, p1, p2, p3,
                                                shard_slice_bytes, vctx);
                            });
                    }
                }
                team_sync(bar);
            } else {
                for (uint32_t pi = 0u; pi < n_par; ++pi) {
                    const uint32_t lc = par_cosets[pi];
                    single_a2_forward_coop(
                        acc_slabs + static_cast<size_t>(lc) * coset_sz, buf.ab_slab,
                        a2_vals[lc], plane_bytes, my_sc, tid, team_size, bar,
                        [&](uint32_t m1) { return inner_coset_has_target_parity(lc, m1); },
                        [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                            const int32_t s = orb_to_shard(lc, pos);
                            if (s < static_cast<int32_t>(K)) return;
                            const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                            if (!should_write_par(p_idx)) return;
                            if (point_evaluated) {
                                v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                            }
                            emit_shard_gf32(parity_ptr(p_idx) + byte_off, p0, p1, p2, p3,
                                            shard_slice_bytes, vctx);
                        });
                }
            }
            return;
        }

        // LowRate Direct Encode
        const uint32_t par_g_lo = std::min(ti.num_groups, buf.num_ab_slabs);
        if (should_use_ccd_par(B, par_g_lo, ti.num_groups)) {
            if (ti.group_id < par_g_lo) {
                uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                for (uint32_t c = ti.group_id; c < B; c += par_g_lo) {
                    uint8_t* dst = acc_slabs + static_cast<size_t>(c) * coset_sz;
                    if (!coset_has_data(c)) {
                        zero_coset_coop(dst, plane_bytes, ti.sub_tid, ti.sub_size, ti.sub_bar);
                        continue;
                    }
                    single_a2_inverse_coop(
                        dst, my_ab, a2_vals[c], plane_bytes, point_evaluated,
                        my_sc, ti.sub_tid, ti.sub_size, ti.sub_bar,
                        [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                            const int32_t s = orb_to_shard(c, pos);
                            if (s < 0 || static_cast<uint32_t>(s) >= K) return false;
                            load_shard_gf32_planar_avx2(
                                p0, p1, p2, p3,
                                data_shards.get(static_cast<uint32_t>(s)) + byte_off,
                                shard_slice_bytes, wire_is_planar);
                            return true;
                        });
                }
            }
            team_sync(bar);
        } else {
            for (uint32_t c = 0u; c < B; ++c) {
                uint8_t* dst = acc_slabs + static_cast<size_t>(c) * coset_sz;
                if (!coset_has_data(c)) {
                    zero_coset_coop(dst, plane_bytes, tid, team_size, bar);
                    continue;
                }
                single_a2_inverse_coop(
                    dst, buf.ab_slab, a2_vals[c], plane_bytes, point_evaluated,
                    my_sc, tid, team_size, bar,
                    [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                        const int32_t s = orb_to_shard(c, pos);
                        if (s < 0 || static_cast<uint32_t>(s) >= K) return false;
                        load_shard_gf32_planar_avx2(
                            p0, p1, p2, p3,
                            data_shards.get(static_cast<uint32_t>(s)) + byte_off,
                            shard_slice_bytes, wire_is_planar);
                        return true;
                    });
            }
        }
        outer_a2_ifft_coop(acc_slabs, coset_sz, 0u, B, plane_bytes,
                           buf.team_scratch, tid, team_size, bar);

        for (uint32_t blk = 1u; blk < num_blks; ++blk) {
            std::array<uint32_t, 256> need_lcs{};
            uint32_t n_need = 0u;
            for (uint32_t lc = 0u; lc < B; ++lc) {
                if (coset_has_target_parity(blk * B + lc)) need_lcs[n_need++] = lc;
            }
            if (n_need == 0u) continue;
            if (B >= 4u && n_need <= 3u && n_need * 4u <= B) {
                for (uint32_t ni = 0u; ni < n_need; ++ni) {
                    const uint32_t c = blk * B + need_lcs[ni];
                    eval_outer_single_coset_coop(work_slabs, acc_slabs, coset_sz, B, c, 1u, nullptr,
                                                 plane_bytes, tid, team_size, bar);
                    single_a2_forward_coop(
                        work_slabs, buf.ab_slab, a2_vals[c], plane_bytes,
                        my_sc, tid, team_size, bar,
                        [&](uint32_t m1) { return inner_coset_has_target_parity(c, m1); },
                        [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                            const int32_t s = orb_to_shard(c, pos);
                            if (s < static_cast<int32_t>(K)) return;
                            const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                            if (!should_write_par(p_idx)) return;
                            if (point_evaluated) {
                                v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                            }
                            emit_shard_gf32(parity_ptr(p_idx) + byte_off, p0, p1, p2, p3,
                                            shard_slice_bytes, vctx);
                        });
                }
                continue;
            }
            copy_cosets_coop(work_slabs, acc_slabs, coset_sz, B, plane_bytes, tid, team_size, bar);
            outer_a2_fft_coop(work_slabs, coset_sz, blk * B, B, plane_bytes,
                              buf.team_scratch, tid, team_size, bar);
            if (should_use_ccd_par(n_need, par_g_lo, ti.num_groups)) {
                if (ti.group_id < par_g_lo) {
                    uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                    for (uint32_t ni = ti.group_id; ni < n_need; ni += par_g_lo) {
                        const uint32_t lc = need_lcs[ni];
                        const uint32_t c = blk * B + lc;
                        single_a2_forward_coop(
                            work_slabs + static_cast<size_t>(lc) * coset_sz, my_ab,
                            a2_vals[c], plane_bytes, my_sc, ti.sub_tid, ti.sub_size, ti.sub_bar,
                            [&](uint32_t m1) { return inner_coset_has_target_parity(c, m1); },
                            [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                                const int32_t s = orb_to_shard(c, pos);
                                if (s < static_cast<int32_t>(K)) return;
                                const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                                if (!should_write_par(p_idx)) return;
                                if (point_evaluated) {
                                    v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                                }
                                emit_shard_gf32(parity_ptr(p_idx) + byte_off, p0, p1, p2, p3,
                                                shard_slice_bytes, vctx);
                            });
                    }
                }
                team_sync(bar);
            } else {
                for (uint32_t ni = 0u; ni < n_need; ++ni) {
                    const uint32_t lc = need_lcs[ni];
                    const uint32_t c = blk * B + lc;
                    single_a2_forward_coop(
                        work_slabs + static_cast<size_t>(lc) * coset_sz, buf.ab_slab,
                        a2_vals[c], plane_bytes, my_sc, tid, team_size, bar,
                        [&](uint32_t m1) { return inner_coset_has_target_parity(c, m1); },
                        [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                            const int32_t s = orb_to_shard(c, pos);
                            if (s < static_cast<int32_t>(K)) return;
                            const uint32_t p_idx = static_cast<uint32_t>(s) - K;
                            if (!should_write_par(p_idx)) return;
                            if (point_evaluated) {
                                v4b_rem_to_point_avx2(p0, p1, p2, p3, plane_bytes, y0_star[pos], tw_a01[pos]);
                            }
                            emit_shard_gf32(parity_ptr(p_idx) + byte_off, p0, p1, p2, p3,
                                            shard_slice_bytes, vctx);
                        });
                }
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
                                          const TeamInfo& ti,
                                          const V4cVerifyCtx* vctx = nullptr) const noexcept {
        const uint32_t tid = ti.tid;
        const uint32_t team_size = ti.team_size;
        SpinBarrier* bar = ti.bar;
        if (erased_data_cnt > 0u) {
            CheckedWorkspaceLayout lay(slot_ws, slot_cap);
            const DataSlotBuffers buf = layout_slot_ws(lay, plane_bytes, team_size, ti.num_groups);
            assert(!lay.overflow);

            const uint32_t B = blk_M2;
            const int b_dim = static_cast<int>(std::countr_zero(B));
            const uint32_t num_blks = M_par / B;
            const size_t coset_sz = buf.coset_sz;
            uint8_t* acc_slabs = buf.coset_pool;
            uint8_t* work_slabs = buf.coset_pool + static_cast<size_t>(B) * coset_sz;
            uint8_t* my_sc = buf.team_scratch + static_cast<size_t>(tid) * kV4CThreadScratchRows * plane_bytes;

            // Step 1: Sum shifted B-coset unweighted IFFTs of surviving data blocks (CCD-group wave + fused IFFT-XOR!)
            zero_cosets_coop(acc_slabs, coset_sz, B, plane_bytes, tid, team_size, bar);
            std::array<uint32_t, 256> active_blks{};
            uint32_t n_act_blks = 0u;
            for (uint32_t blk = 1u; blk < num_blks; ++blk) {
                for (uint32_t lc = 0u; lc < B; ++lc) {
                    const uint32_t c = blk * B + lc;
                    if (a2_vals[c] != 0u && orb_to_shard(c, 0u) >= 0) {
                        active_blks[n_act_blks++] = blk;
                        break;
                    }
                }
            }
            const uint32_t W_cap = compute_wave_cap(ti.num_groups, buf.num_ab_slabs, B);
            for (uint32_t bi = 0u; bi < n_act_blks; ) {
                const uint32_t wave_blks = std::min(W_cap, n_act_blks - bi);
                const uint32_t wave_cosets = wave_blks * B;
                const uint32_t extra_dst = (wave_blks - 1u) * B;
                const uint32_t par_g = (buf.num_ab_slabs > extra_dst)
                    ? std::min(ti.num_groups, buf.num_ab_slabs - extra_dst) : 1u;
                const bool use_ccd_par = should_use_ccd_par(wave_cosets, par_g, ti.num_groups);
                auto blk_dst_base = [&](uint32_t wb) noexcept -> uint8_t* {
                    return (wb == 0u) ? work_slabs
                        : (buf.ab_slab + static_cast<size_t>(par_g + (wb - 1u) * B) * coset_sz);
                };

                if (use_ccd_par) {
                    if (ti.group_id < par_g) {
                        uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                        for (uint32_t idx = ti.group_id; idx < wave_cosets; idx += par_g) {
                            const uint32_t wb = idx / B;
                            const uint32_t lc = idx - wb * B;
                            const uint32_t c = active_blks[bi + wb] * B + lc;
                            uint8_t* dst = blk_dst_base(wb) + static_cast<size_t>(lc) * coset_sz;
                            if (a2_vals[c] == 0u || orb_to_shard(c, 0u) < 0) {
                                zero_coset_coop(dst, plane_bytes, ti.sub_tid, ti.sub_size, ti.sub_bar);
                            } else {
                                single_a2_inverse_coop(
                                    dst, my_ab, a2_vals[c], plane_bytes, point_evaluated,
                                    my_sc, ti.sub_tid, ti.sub_size, ti.sub_bar,
                                    [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                                        if (bitset_get(loc.erased_orb_bits, (c << 14) | pos)) return false;
                                        const int32_t s = orb_to_shard(c, pos);
                                        if (s < 0) return false;
                                        load_shard_gf32_planar_avx2(p0, p1, p2, p3, shards[s] + byte_off,
                                                                    shard_slice_bytes, wire_is_planar);
                                        return true;
                                    });
                            }
                        }
                    }
                    team_sync(bar);
                    for (uint32_t wb = 0u; wb < wave_blks; ++wb) {
                        outer_a2_ifft_xor_coop(acc_slabs, blk_dst_base(wb), coset_sz,
                                               active_blks[bi + wb] * B, B, plane_bytes,
                                               buf.team_scratch, tid, team_size, bar);
                    }
                    bi += wave_blks;
                } else {
                    const uint32_t blk = active_blks[bi++];
                    for (uint32_t lc = 0u; lc < B; ++lc) {
                        const uint32_t c = blk * B + lc;
                        uint8_t* dst = work_slabs + static_cast<size_t>(lc) * coset_sz;
                        if (a2_vals[c] == 0u || orb_to_shard(c, 0u) < 0) {
                            zero_coset_coop(dst, plane_bytes, tid, team_size, bar);
                            continue;
                        }
                        single_a2_inverse_coop(
                            dst, buf.ab_slab, a2_vals[c], plane_bytes, point_evaluated,
                            my_sc, tid, team_size, bar,
                            [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                                if (bitset_get(loc.erased_orb_bits, (c << 14) | pos)) return false;
                                const int32_t s = orb_to_shard(c, pos);
                                if (s < 0) return false;
                                load_shard_gf32_planar_avx2(p0, p1, p2, p3, shards[s] + byte_off,
                                                            shard_slice_bytes, wire_is_planar);
                                return true;
                            });
                    }
                    outer_a2_ifft_xor_coop(acc_slabs, work_slabs, coset_sz, blk * B, B, plane_bytes,
                                           buf.team_scratch, tid, team_size, bar);
                }
            }

            // Step 2: Evaluate h_later on Block 0, fuse (^ parity, rem->point, * lam_surv) into work_slabs[lc],
            //         then invert weighted Block-0 points back into acc_slabs[lc]!
            outer_a2_fft_coop(acc_slabs, coset_sz, 0u, B, plane_bytes,
                              buf.team_scratch, tid, team_size, bar);

            uint8_t* my_tmp = my_sc + 512u * plane_bytes;
            auto run_blk0_lc = [&](uint32_t lc, uint8_t* ab_use,
                                   uint32_t stid, uint32_t steam, SpinBarrier* sbar) noexcept {
                const uint8_t a2 = a2_vals[lc];
                const int16_t slot = loc.surv_coset_slot[lc];
                if (a2 == 0u || slot < 0) {
                    zero_coset_coop(acc_slabs + static_cast<size_t>(lc) * coset_sz, plane_bytes, stid, steam, sbar);
                    return;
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
                    acc_slabs + static_cast<size_t>(lc) * coset_sz, ab_use,
                    a2, plane_bytes, my_sc, stid, steam, sbar,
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
                    acc_slabs + static_cast<size_t>(lc) * coset_sz, ab_use,
                    a2, plane_bytes, /*in_point_gf32=*/true, my_sc, stid, steam, sbar,
                    [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                        if (bitset_get(loc.erased_orb_bits, (lc << 14) | pos)) return false;
                        const size_t po = static_cast<size_t>(pos) * plane_bytes;
                        std::memcpy(p0, wa0 + po, plane_bytes);
                        std::memcpy(p1, wa1 + po, plane_bytes);
                        std::memcpy(p2, wb0 + po, plane_bytes);
                        std::memcpy(p3, wb1 + po, plane_bytes);
                        return true;
                    });
            };
            const uint32_t par_g2 = std::min(ti.num_groups, buf.num_ab_slabs);
            if (should_use_ccd_par(B, par_g2, ti.num_groups)) {
                if (ti.group_id < par_g2) {
                    uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                    for (uint32_t lc = ti.group_id; lc < B; lc += par_g2) {
                        run_blk0_lc(lc, my_ab, ti.sub_tid, ti.sub_size, ti.sub_bar);
                    }
                }
                team_sync(bar);
            } else {
                for (uint32_t lc = 0u; lc < B; ++lc) {
                    run_blk0_lc(lc, buf.ab_slab, tid, team_size, bar);
                }
            }
            outer_a2_ifft_coop(acc_slabs, coset_sz, 0u, B, plane_bytes,
                               buf.team_scratch, tid, team_size, bar);

            // Step 3: Reveal erased data orbits on dirty blocks blk >= 1 (Cantor-weight shortcut when sparse!)
            const uint8_t a0 = a2_vals[0];
            for (uint32_t blk = 1u; blk < num_blks; ++blk) {
                std::array<uint32_t, 256> dirty_lcs{};
                uint32_t n_dirty_lc = 0u;
                for (uint32_t lc = 0u; lc < B; ++lc) {
                    if (coset_has_requested_dirty(loc, blk * B + lc, DecodeMode::RecoverDataOnly)) {
                        dirty_lcs[n_dirty_lc++] = lc;
                    }
                }
                if (n_dirty_lc == 0u) continue;

                const uint8_t s_blk = ctx_a2.eval_s(b_dim, static_cast<uint8_t>(a2_vals[blk * B] ^ a0));
                const uint8_t blk_inv = gf256_inv(s_blk);

                auto emit_reveal_coset = [&](uint32_t c, uint8_t* c_slab, uint8_t* ab_use,
                                             uint32_t stid, uint32_t steam, SpinBarrier* sbar) noexcept {
                    uint8_t db_loc[2048];
                    uint8_t in_loc[128];
                    if (!build_coset_dirty_filter(loc, c, DecodeMode::RecoverDataOnly, db_loc, in_loc)) return;
                    single_a2_forward_coop(
                        c_slab, ab_use, a2_vals[c], plane_bytes, my_sc, stid, steam, sbar,
                        [&](uint32_t m1) { return in_loc[m1] != 0u; },
                        [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) {
                            if (!bitset_get(db_loc, pos)) return;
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
                            emit_shard_gf32(shards[s] + byte_off, p0, p1, p2, p3,
                                            shard_slice_bytes, vctx);
                        });
                };

                // Few-coset Cantor-weight reveal shortcut (skips B-coset copy + B-pt outer FFT!)
                if (B >= 4u && n_dirty_lc <= 3u && n_dirty_lc * 4u <= B) {
                    for (uint32_t di_lc = 0u; di_lc < n_dirty_lc; ++di_lc) {
                        const uint32_t c = blk * B + dirty_lcs[di_lc];
                        eval_outer_single_coset_coop(work_slabs, acc_slabs, coset_sz, B, c, 1u, nullptr,
                                                     plane_bytes, tid, team_size, bar);
                        emit_reveal_coset(c, work_slabs, buf.ab_slab, tid, team_size, bar);
                    }
                    continue;
                }

                copy_cosets_coop(work_slabs, acc_slabs, coset_sz, B, plane_bytes, tid, team_size, bar);
                outer_a2_fft_coop(work_slabs, coset_sz, blk * B, B, plane_bytes,
                                  buf.team_scratch, tid, team_size, bar);

                if (should_use_ccd_par(n_dirty_lc, par_g2, ti.num_groups)) {
                    if (ti.group_id < par_g2) {
                        uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                        for (uint32_t di_lc = ti.group_id; di_lc < n_dirty_lc; di_lc += par_g2) {
                            const uint32_t lc = dirty_lcs[di_lc];
                            emit_reveal_coset(blk * B + lc, work_slabs + static_cast<size_t>(lc) * coset_sz,
                                              my_ab, ti.sub_tid, ti.sub_size, ti.sub_bar);
                        }
                    }
                    team_sync(bar);
                } else {
                    for (uint32_t di_lc = 0u; di_lc < n_dirty_lc; ++di_lc) {
                        const uint32_t lc = dirty_lcs[di_lc];
                        emit_reveal_coset(blk * B + lc, work_slabs + static_cast<size_t>(lc) * coset_sz,
                                          buf.ab_slab, tid, team_size, bar);
                    }
                }
            }
            // [GUARD-2] Ensure all recovered data shards are visible across the team before RecoverAllErased!
            team_sync(bar);
        }

        if (mode == DecodeMode::RecoverAllErased && erased_cnt > erased_data_cnt) {
            encode_direct_tile_coop(V4cPtrSlice{const_cast<const uint8_t* const*>(shards), nullptr},
                                    shards + K, nullptr, byte_off, shard_slice_bytes, plane_bytes,
                                    slot_ws, slot_cap, ti, erased_mask + K, vctx);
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
                                         const TeamInfo& ti,
                                         const V4cVerifyCtx* vctx = nullptr) const noexcept {
        const uint32_t tid = ti.tid;
        const uint32_t team_size = ti.team_size;
        SpinBarrier* bar = ti.bar;
        if (erased_data_cnt > 0u) {
            CheckedWorkspaceLayout lay(slot_ws, slot_cap);
            const DataSlotBuffers buf = layout_slot_ws(lay, plane_bytes, team_size, ti.num_groups);
            assert(!lay.overflow);

            const uint32_t B = blk_M2;
            const int b_dim = static_cast<int>(std::countr_zero(B));
            const uint32_t num_blks = M_par / B;
            const size_t coset_sz = buf.coset_sz;
            uint8_t* acc_slabs = buf.coset_pool;
            uint8_t* work_slabs = buf.coset_pool + static_cast<size_t>(B) * coset_sz;
            uint8_t* my_sc = buf.team_scratch + static_cast<size_t>(tid) * kV4CThreadScratchRows * plane_bytes;

            auto weighted_coset_inv = [&](uint32_t c, uint8_t* dst, uint8_t* ab_use,
                                          uint32_t stid, uint32_t steam, SpinBarrier* sbar) noexcept {
                const uint8_t a2 = a2_vals[c];
                const int16_t slot = loc.surv_coset_slot[c];
                if (a2 == 0u || slot < 0) {
                    zero_coset_coop(dst, plane_bytes, stid, steam, sbar);
                    return;
                }
                const uint32_t* lam_c = loc.lam_surv_blocks + static_cast<size_t>(slot) * kCosetOrbits;
                single_a2_inverse_coop(
                    dst, ab_use, a2, plane_bytes, /*in_point_gf32=*/true,
                    my_sc, stid, steam, sbar,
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

            const uint32_t par_g = std::min(ti.num_groups, buf.num_ab_slabs);
            const bool par_b = should_use_ccd_par(B, par_g, ti.num_groups);

            // Block 0: weighted inverse + fused (outer IFFT + in-place formal derivative) -> g in acc_slabs
            if (par_b) {
                if (ti.group_id < par_g) {
                    uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                    for (uint32_t c = ti.group_id; c < B; c += par_g) {
                        weighted_coset_inv(c, acc_slabs + static_cast<size_t>(c) * coset_sz,
                                           my_ab, ti.sub_tid, ti.sub_size, ti.sub_bar);
                    }
                }
                team_sync(bar);
            } else {
                for (uint32_t c = 0u; c < B; ++c) {
                    weighted_coset_inv(c, acc_slabs + static_cast<size_t>(c) * coset_sz,
                                       buf.ab_slab, tid, team_size, bar);
                }
            }
            outer_a2_fused_coop(acc_slabs, coset_sz, 0u, B, plane_bytes,
                                /*do_ifft=*/true, /*do_deriv=*/true, /*do_fft=*/false, nullptr,
                                buf.team_scratch, tid, team_size, bar);

            // Later blocks blk >= 1: accumulate inv(s_b(a_{blk*B} ^ a_0)) * fhat_b into g (CCD-group wave + fused IFFT-XOR-scale!)
            const uint8_t a0 = a2_vals[0];
            std::array<uint32_t, 256> active_blks{};
            uint32_t n_act_blks = 0u;
            for (uint32_t blk = 1u; blk < num_blks; ++blk) {
                for (uint32_t lc = 0u; lc < B; ++lc) {
                    const uint32_t c = blk * B + lc;
                    if (a2_vals[c] != 0u && loc.surv_coset_slot[c] >= 0) {
                        active_blks[n_act_blks++] = blk;
                        break;
                    }
                }
            }
            const uint32_t W_cap = compute_wave_cap(ti.num_groups, buf.num_ab_slabs, B);
            for (uint32_t bi = 0u; bi < n_act_blks; ) {
                const uint32_t wave_blks = std::min(W_cap, n_act_blks - bi);
                const uint32_t wave_cosets = wave_blks * B;
                const uint32_t extra_dst = (wave_blks - 1u) * B;
                const uint32_t par_gv = (buf.num_ab_slabs > extra_dst)
                    ? std::min(ti.num_groups, buf.num_ab_slabs - extra_dst) : 1u;
                const bool use_ccd_par = should_use_ccd_par(wave_cosets, par_gv, ti.num_groups);
                auto blk_dst_base = [&](uint32_t wb) noexcept -> uint8_t* {
                    return (wb == 0u) ? work_slabs
                        : (buf.ab_slab + static_cast<size_t>(par_gv + (wb - 1u) * B) * coset_sz);
                };

                if (use_ccd_par) {
                    if (ti.group_id < par_gv) {
                        uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                        for (uint32_t idx = ti.group_id; idx < wave_cosets; idx += par_gv) {
                            const uint32_t wb = idx / B;
                            const uint32_t lc = idx - wb * B;
                            const uint32_t c = active_blks[bi + wb] * B + lc;
                            weighted_coset_inv(c, blk_dst_base(wb) + static_cast<size_t>(lc) * coset_sz,
                                               my_ab, ti.sub_tid, ti.sub_size, ti.sub_bar);
                        }
                    }
                    team_sync(bar);
                    for (uint32_t wb = 0u; wb < wave_blks; ++wb) {
                        const uint32_t blk = active_blks[bi + wb];
                        const uint8_t s_shift = ctx_a2.eval_s(b_dim, static_cast<uint8_t>(a2_vals[blk * B] ^ a0));
                        const uint8_t fac = gf256_inv(s_shift);
                        outer_a2_ifft_xor_coop(acc_slabs, blk_dst_base(wb), coset_sz, blk * B, B, plane_bytes,
                                               buf.team_scratch, tid, team_size, bar, fac);
                    }
                    bi += wave_blks;
                } else {
                    const uint32_t blk = active_blks[bi++];
                    for (uint32_t lc = 0u; lc < B; ++lc) {
                        weighted_coset_inv(blk * B + lc, work_slabs + static_cast<size_t>(lc) * coset_sz,
                                           buf.ab_slab, tid, team_size, bar);
                    }
                    const uint8_t s_shift = ctx_a2.eval_s(b_dim, static_cast<uint8_t>(a2_vals[blk * B] ^ a0));
                    const uint8_t fac = gf256_inv(s_shift);
                    outer_a2_ifft_xor_coop(acc_slabs, work_slabs, coset_sz, blk * B, B, plane_bytes,
                                           buf.team_scratch, tid, team_size, bar, fac);
                }
            }

            // Evaluate g on Block 0 and reveal erased data shards!
            outer_a2_fft_coop(acc_slabs, coset_sz, 0u, B, plane_bytes,
                              buf.team_scratch, tid, team_size, bar);
            std::array<uint32_t, 256> dirty_cs{};
            uint32_t n_dc = 0u;
            for (uint32_t c = 0u; c < B; ++c) {
                if (coset_has_requested_dirty(loc, c, DecodeMode::RecoverDataOnly)) dirty_cs[n_dc++] = c;
            }
            auto emit_low_c = [&](uint32_t c, uint8_t* ab_use,
                                  uint32_t stid, uint32_t steam, SpinBarrier* sbar) noexcept {
                uint8_t dirty_bits[2048];
                uint8_t inner_need[128];
                if (!build_coset_dirty_filter(loc, c, DecodeMode::RecoverDataOnly, dirty_bits, inner_need)) return;
                single_a2_forward_coop(
                    acc_slabs + static_cast<size_t>(c) * coset_sz, ab_use,
                    a2_vals[c], plane_bytes, my_sc, stid, steam, sbar,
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
                        emit_shard_gf32(shards[s] + byte_off, p0, p1, p2, p3,
                                        shard_slice_bytes, vctx);
                    });
            };
            if (should_use_ccd_par(n_dc, par_g, ti.num_groups)) {
                if (ti.group_id < par_g) {
                    uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                    for (uint32_t di_c = ti.group_id; di_c < n_dc; di_c += par_g) {
                        emit_low_c(dirty_cs[di_c], my_ab, ti.sub_tid, ti.sub_size, ti.sub_bar);
                    }
                }
                team_sync(bar);
            } else {
                for (uint32_t di_c = 0u; di_c < n_dc; ++di_c) {
                    emit_low_c(dirty_cs[di_c], buf.ab_slab, tid, team_size, bar);
                }
            }
            // [GUARD-2] Ensure all recovered data shards are published before RecoverAllErased!
            team_sync(bar);
        }

        if (mode == DecodeMode::RecoverAllErased && erased_cnt > erased_data_cnt) {
            encode_direct_tile_coop(V4cPtrSlice{const_cast<const uint8_t* const*>(shards), nullptr},
                                    shards + K, nullptr, byte_off, shard_slice_bytes, plane_bytes,
                                    slot_ws, slot_cap, ti, erased_mask + K, vctx);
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
                                         const TeamInfo& ti,
                                         const V4cVerifyCtx* vctx = nullptr) const noexcept {
        const uint32_t tid = ti.tid;
        const uint32_t team_size = ti.team_size;
        SpinBarrier* bar = ti.bar;
        CheckedWorkspaceLayout lay(slot_ws, slot_cap);
        const DataSlotBuffers buf = layout_slot_ws(lay, plane_bytes, team_size, ti.num_groups);
        assert(!lay.overflow);

        const size_t coset_sz = buf.coset_sz;
        uint8_t* q_coeffs = buf.coset_pool;
        uint8_t* my_sc = buf.team_scratch + static_cast<size_t>(tid) * kV4CThreadScratchRows * plane_bytes;
        const uint32_t par_g = std::min(ti.num_groups, buf.num_ab_slabs);

        auto run_mid_inv = [&](uint32_t c, uint8_t* ab_use,
                               uint32_t stid, uint32_t steam, SpinBarrier* sbar) noexcept {
            uint8_t* dst = q_coeffs + static_cast<size_t>(c) * coset_sz;
            const uint8_t a2 = a2_vals[c];
            const int16_t slot = loc.surv_coset_slot[c];
            if (a2 == 0u || slot < 0) {
                zero_coset_coop(dst, plane_bytes, stid, steam, sbar);
                return;
            }
            const uint32_t* lam_c = loc.lam_surv_blocks + static_cast<size_t>(slot) * kCosetOrbits;
            single_a2_inverse_coop(
                dst, ab_use, a2, plane_bytes, /*in_point_gf32=*/true,
                my_sc, stid, steam, sbar,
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

        if (should_use_ccd_par(M_par, par_g, ti.num_groups)) {
            if (ti.group_id < par_g) {
                uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                for (uint32_t c = ti.group_id; c < M_par; c += par_g) {
                    run_mid_inv(c, my_ab, ti.sub_tid, ti.sub_size, ti.sub_bar);
                }
            }
            team_sync(bar);
        } else {
            for (uint32_t c = 0u; c < M_par; ++c) {
                run_mid_inv(c, buf.ab_slab, tid, team_size, bar);
            }
        }

        outer_a2_fused_coop(q_coeffs, coset_sz, 0u, M_par, plane_bytes,
                            /*do_ifft=*/true, /*do_deriv=*/true, /*do_fft=*/true, nullptr,
                            buf.team_scratch, tid, team_size, bar);

        std::array<uint32_t, 256> dirty_cs{};
        uint32_t n_dc = 0u;
        for (uint32_t c = 0u; c < M_par; ++c) {
            if (a2_vals[c] != 0u && coset_has_requested_dirty(loc, c, mode)) dirty_cs[n_dc++] = c;
        }
        auto run_mid_fwd = [&](uint32_t c, uint8_t* ab_use,
                               uint32_t stid, uint32_t steam, SpinBarrier* sbar) noexcept {
            uint8_t dirty_bits[2048];
            uint8_t inner_need[128];
            if (!build_coset_dirty_filter(loc, c, mode, dirty_bits, inner_need)) return;
            single_a2_forward_coop(
                q_coeffs + static_cast<size_t>(c) * coset_sz, ab_use,
                a2_vals[c], plane_bytes, my_sc, stid, steam, sbar,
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
                    emit_shard_gf32(shards[s] + byte_off, p0, p1, p2, p3,
                                    shard_slice_bytes, vctx);
                });
        };
        if (should_use_ccd_par(n_dc, par_g, ti.num_groups)) {
            if (ti.group_id < par_g) {
                uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                for (uint32_t di_c = ti.group_id; di_c < n_dc; di_c += par_g) {
                    run_mid_fwd(dirty_cs[di_c], my_ab, ti.sub_tid, ti.sub_size, ti.sub_bar);
                }
            }
            team_sync(bar);
        } else {
            for (uint32_t di_c = 0u; di_c < n_dc; ++di_c) {
                run_mid_fwd(dirty_cs[di_c], buf.ab_slab, tid, team_size, bar);
            }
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
                                   const TeamInfo& ti,
                                   const V4cVerifyCtx* vctx = nullptr) const noexcept {
        const uint32_t tid = ti.tid;
        const uint32_t team_size = ti.team_size;
        SpinBarrier* bar = ti.bar;
        CheckedWorkspaceLayout lay(slot_ws, slot_cap);
        const DataSlotBuffers buf = layout_slot_ws(lay, plane_bytes, team_size, ti.num_groups);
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
        uint8_t* my_sc = buf.team_scratch + static_cast<size_t>(tid) * kV4CThreadScratchRows * plane_bytes;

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
        zero_cosets_coop(h_main, coset_sz, B, plane_bytes, tid, team_size, bar);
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

        std::array<uint32_t, 256> active_blks{};
        uint32_t n_act_blks = 0u;
        for (uint32_t blk = 0u; blk < num_blks; ++blk) {
            bool blk_nonzero = (blk == 0u && has_surv_hasse);
            for (uint32_t lc = 0u; lc < B && !blk_nonzero; ++lc) {
                const uint32_t c = blk * B + lc;
                if (c > 0u && coset_has_active_surv_orb(c)) blk_nonzero = true;
            }
            if (blk_nonzero) active_blks[n_act_blks++] = blk;
        }

        const uint32_t W_cap = compute_wave_cap(ti.num_groups, buf.num_ab_slabs, B);

        for (uint32_t bi = 0u; bi < n_act_blks; ) {
            const uint32_t wave_blks = std::min(W_cap, n_act_blks - bi);
            const uint32_t wave_cosets = wave_blks * B;
            const uint32_t active_wave_cosets = wave_cosets - ((active_blks[bi] == 0u) ? 1u : 0u);
            const uint32_t extra_dst = (wave_blks - 1u) * B;
            const uint32_t par_g = (buf.num_ab_slabs > extra_dst)
                ? std::min(ti.num_groups, buf.num_ab_slabs - extra_dst) : 1u;
            const bool use_ccd_par = should_use_ccd_par(active_wave_cosets, par_g, ti.num_groups);
            auto blk_dst_base = [&](uint32_t wb) noexcept -> uint8_t* {
                return (wb == 0u) ? work_coset
                    : (buf.ab_slab + static_cast<size_t>(par_g + (wb - 1u) * B) * coset_sz);
            };

            if (use_ccd_par) {
                if (active_blks[bi] == 0u) {
                    if (has_surv_hasse) {
                        hasse_zero_padded_inverse_coop(buf.hb_lo[0], buf.hb_hi[0], work_coset, buf.v3b_tmp,
                                                       plane_bytes, buf.team_scratch, tid, team_size, bar);
                        size_t p0_h = 0u, p1_h = 0u;
                        split_range_aligned(32768u, 2u * plane_bytes, tid, team_size, p0_h, p1_h);
                        for (size_t p = p0_h; p < p1_h; ++p) {
                            const size_t ke = (2u * p) * plane_bytes;
                            gf8_xor_avx2(deriv_mon_acc + ke, work_coset + ke + plane_bytes, plane_bytes);
                        }
                        team_sync(bar);
                    } else {
                        zero_coset_coop(work_coset, plane_bytes, tid, team_size, bar);
                    }
                }
                if (ti.group_id < par_g) {
                    uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                    for (uint32_t idx = ti.group_id; idx < wave_cosets; idx += par_g) {
                        const uint32_t wb = idx / B;
                        const uint32_t lc = idx - wb * B;
                        const uint32_t c = active_blks[bi + wb] * B + lc;
                        if (c == 0u) continue;
                        uint8_t* dst = blk_dst_base(wb) + static_cast<size_t>(lc) * coset_sz;
                        if (!coset_has_active_surv_orb(c)) {
                            zero_coset_coop(dst, plane_bytes, ti.sub_tid, ti.sub_size, ti.sub_bar);
                        } else {
                            single_a2_inverse_coop(
                                dst, my_ab, a2_vals[c], plane_bytes, point_evaluated,
                                my_sc, ti.sub_tid, ti.sub_size, ti.sub_bar,
                                [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                                    if (bitset_get(loc.erased_orb_bits, (c << 14) | pos)) return false;
                                    const int32_t s = orb_to_shard(c, pos);
                                    if (s < 0) return false;
                                    load_shard_gf32_planar_avx2(p0, p1, p2, p3, shards[s] + byte_off,
                                                                shard_slice_bytes, wire_is_planar);
                                    return true;
                                });
                        }
                    }
                }
                team_sync(bar);

                // Fused single-pass pre-IFFT deriv_mon_acc + outer IFFT + XOR into h_main (1 barrier/block!)
                if (B == 1u) {
                    size_t k0 = 0u, k1 = 0u;
                    split_range_aligned(65536u, plane_bytes, tid, team_size, k0, k1);
                    if (k0 < k1) {
                        const size_t off = k0 * plane_bytes;
                        const size_t nbytes = (k1 - k0) * plane_bytes;
                        for (uint32_t wb = 0u; wb < wave_blks; ++wb) {
                            const uint32_t c = active_blks[bi + wb];
                            const uint8_t* src = blk_dst_base(wb) + off;
                            gf8_xor_avx2(h_main + off, src, nbytes);
                            if (c > 0u && coset_has_active_surv_orb(c)) {
                                const uint8_t a2_inv = gf256_inv(a2_vals[c]);
                                if (a2_inv == 1u) gf8_xor_avx2(deriv_mon_acc + off, src, nbytes);
                                else gf8_xor_scale_acc_avx2(deriv_mon_acc + off, src, nbytes, a2_inv);
                            }
                        }
                    }
                    team_sync(bar);
                } else {
                    for (uint32_t wb = 0u; wb < wave_blks; ++wb) {
                        const uint32_t blk = active_blks[bi + wb];
                        uint8_t dscales[256]{};
                        for (uint32_t lc = 0u; lc < B; ++lc) {
                            const uint32_t c = blk * B + lc;
                            if (c > 0u && coset_has_active_surv_orb(c)) dscales[lc] = gf256_inv(a2_vals[c]);
                        }
                        outer_a2_ifft_xor_coop(h_main, blk_dst_base(wb), coset_sz, blk * B, B, plane_bytes,
                                               buf.team_scratch, tid, team_size, bar,
                                               1u, deriv_mon_acc, dscales);
                    }
                }
                bi += wave_blks;
            } else {
                const uint32_t blk = active_blks[bi++];
                uint8_t dscales[256]{};
                for (uint32_t lc = 0u; lc < B; ++lc) {
                    const uint32_t c = blk * B + lc;
                    uint8_t* dst = work_coset + static_cast<size_t>(lc) * coset_sz;
                    if (c == 0u) {
                        if (has_surv_hasse) {
                            hasse_zero_padded_inverse_coop(buf.hb_lo[0], buf.hb_hi[0], dst, buf.v3b_tmp,
                                                           plane_bytes, buf.team_scratch, tid, team_size, bar);
                            size_t p0_h = 0u, p1_h = 0u;
                            split_range_aligned(32768u, 2u * plane_bytes, tid, team_size, p0_h, p1_h);
                            for (size_t p = p0_h; p < p1_h; ++p) {
                                const size_t ke = (2u * p) * plane_bytes;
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
                            my_sc, tid, team_size, bar,
                            [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                                if (bitset_get(loc.erased_orb_bits, (c << 14) | pos)) return false;
                                const int32_t s = orb_to_shard(c, pos);
                                if (s < 0) return false;
                                load_shard_gf32_planar_avx2(p0, p1, p2, p3, shards[s] + byte_off,
                                                            shard_slice_bytes, wire_is_planar);
                                return true;
                            });
                        dscales[lc] = gf256_inv(a2);
                    }
                }
                outer_a2_ifft_xor_coop(h_main, work_coset, coset_sz, blk * B, B, plane_bytes,
                                       buf.team_scratch, tid, team_size, bar,
                                       1u, deriv_mon_acc, dscales);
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
        const uint32_t par_g_h = std::min(ti.num_groups, buf.num_ab_slabs);
        if (B > 1u) {
            copy_cosets_coop(work_coset, h_main, coset_sz, B, plane_bytes, tid, team_size, bar);
            outer_a2_fft_coop(work_coset, coset_sz, 0u, B, plane_bytes,
                              buf.team_scratch, tid, team_size, bar);
            auto run_hr_blk0 = [&](uint32_t lc, uint8_t* ab_use,
                                   uint32_t stid, uint32_t steam, SpinBarrier* sbar) noexcept {
                uint8_t* hm_dst = h_main + static_cast<size_t>(lc) * coset_sz;
                uint8_t* ha0 = hm_dst;
                uint8_t* ha1 = ha0 + static_cast<size_t>(kCosetOrbits) * plane_bytes;
                uint8_t* hb0p = ha1 + static_cast<size_t>(kCosetOrbits) * plane_bytes;
                uint8_t* hb1p = hb0p + static_cast<size_t>(kCosetOrbits) * plane_bytes;
                single_a2_forward_coop(
                    work_coset + static_cast<size_t>(lc) * coset_sz, ab_use,
                    a2_vals[lc], plane_bytes, my_sc, stid, steam, sbar,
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
                    zero_coset_coop(z_dst, plane_bytes, stid, steam, sbar);
                } else {
                    const uint32_t* lam_c = loc.lam_surv_blocks + static_cast<size_t>(slot) * kCosetOrbits;
                    single_a2_inverse_coop(
                        z_dst, ab_use, a2_vals[lc], plane_bytes, /*in_point_gf32=*/true,
                        my_sc, stid, steam, sbar,
                        [&](uint32_t pos, uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) -> bool {
                            if (bitset_get(loc.erased_orb_bits, (lc << 14) | pos)) return false;
                            const size_t po = static_cast<size_t>(pos) * plane_bytes;
                            gf32_mul_planar_const_avx2(p0, p1, p2, p3,
                                                       ha0 + po, ha1 + po, hb0p + po, hb1p + po,
                                                       plane_bytes, lam_c[pos], alpha, beta);
                            return true;
                        });
                }
            };
            const uint32_t n_b0 = B - 1u;
            if (should_use_ccd_par(n_b0, par_g_h, ti.num_groups)) {
                if (ti.group_id < par_g_h) {
                    uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                    for (uint32_t lc = 1u + ti.group_id; lc < B; lc += par_g_h) {
                        run_hr_blk0(lc, my_ab, ti.sub_tid, ti.sub_size, ti.sub_bar);
                    }
                }
                team_sync(bar);
            } else {
                for (uint32_t lc = 1u; lc < B; ++lc) {
                    run_hr_blk0(lc, buf.ab_slab, tid, team_size, bar);
                }
            }
        }

        // Form z_h0 -> hb0, z_h1 -> hb1 on ALL non-erased Hasse positions (incl. shortened slots!)
        uint8_t* my_t = my_sc;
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

        // Step 3a: Erased orbits in blocks blk >= 1 (Cantor-weight shortcut + CCD-group reveal!)
        for (uint32_t blk = 1u; blk < num_blks; ++blk) {
            std::array<uint32_t, 256> dirty_lcs{};
            uint32_t n_dirty_lc = 0u;
            for (uint32_t lc = 0u; lc < B; ++lc) {
                if (coset_has_requested_dirty(loc, blk * B + lc, mode)) dirty_lcs[n_dirty_lc++] = lc;
            }
            if (n_dirty_lc == 0u) continue;

            const uint8_t s_blk = ctx_a2.eval_s(b_dim, a2_vals[blk * B]);  // a_0 == 0!
            const uint8_t inv_s = gf256_inv(s_blk);

            auto emit_hr_coset = [&](uint32_t c, uint8_t* c_slab, uint8_t* ab_use,
                                     uint32_t stid, uint32_t steam, SpinBarrier* sbar) noexcept {
                uint8_t dirty_bits[2048];
                uint8_t inner_need[128];
                if (!build_coset_dirty_filter(loc, c, mode, dirty_bits, inner_need)) return;
                single_a2_forward_coop(
                    c_slab, ab_use, a2_vals[c], plane_bytes, my_sc, stid, steam, sbar,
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
                        emit_shard_gf32(shards[s] + byte_off, p0, p1, p2, p3,
                                        shard_slice_bytes, vctx);
                    });
            };

            if (B >= 4u && n_dirty_lc <= 3u && n_dirty_lc * 4u <= B) {
                for (uint32_t di_lc = 0u; di_lc < n_dirty_lc; ++di_lc) {
                    const uint32_t c = blk * B + dirty_lcs[di_lc];
                    eval_outer_single_coset_coop(work_coset, z_main, coset_sz, B, c, inv_s, buf.top_mon,
                                                 plane_bytes, tid, team_size, bar);
                    emit_hr_coset(c, work_coset, buf.ab_slab, tid, team_size, bar);
                }
                continue;
            }

            size_t k0 = 0u, k1 = 0u;
            split_range_aligned(65536u, plane_bytes, tid, team_size, k0, k1);
            if (k0 < k1) {
                const size_t off = k0 * plane_bytes;
                const size_t nbytes = (k1 - k0) * plane_bytes;
                for (uint32_t lc = 0u; lc < B; ++lc) {
                    uint8_t* dst = work_coset + static_cast<size_t>(lc) * coset_sz + off;
                    const uint8_t* src = z_main + static_cast<size_t>(lc) * coset_sz + off;
                    if (inv_s == 1u) std::memcpy(dst, src, nbytes);
                    else gf8_scale_avx2(dst, src, nbytes, inv_s);
                    if (lc == 0u && k0 < 32768u) {
                        const size_t top_n = std::min(k1, static_cast<size_t>(32768u)) - k0;
                        gf8_xor_avx2(dst, buf.top_mon + off, top_n * plane_bytes);
                    }
                }
            }
            team_sync(bar);
            outer_a2_fft_coop(work_coset, coset_sz, blk * B, B, plane_bytes,
                              buf.team_scratch, tid, team_size, bar);

            if (should_use_ccd_par(n_dirty_lc, par_g_h, ti.num_groups)) {
                if (ti.group_id < par_g_h) {
                    uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                    for (uint32_t di_lc = ti.group_id; di_lc < n_dirty_lc; di_lc += par_g_h) {
                        const uint32_t lc = dirty_lcs[di_lc];
                        emit_hr_coset(blk * B + lc, work_coset + static_cast<size_t>(lc) * coset_sz,
                                      my_ab, ti.sub_tid, ti.sub_size, ti.sub_bar);
                    }
                }
                team_sync(bar);
            } else {
                for (uint32_t di_lc = 0u; di_lc < n_dirty_lc; ++di_lc) {
                    const uint32_t lc = dirty_lcs[di_lc];
                    emit_hr_coset(blk * B + lc, work_coset + static_cast<size_t>(lc) * coset_sz,
                                  buf.ab_slab, tid, team_size, bar);
                }
            }
        }

        // Step 3b: Erased orbits in Block 0 (cosets 1..B-1): P(x_e) = (Z_main'(x_e) ^ Z_top(x_e)) / Lambda'(x_e) ^ h_main(x_e)
        std::array<uint32_t, 256> b0_dirty_lcs{};
        uint32_t n_b0_dirty = 0u;
        for (uint32_t lc = 1u; lc < B; ++lc) {
            if (coset_has_requested_dirty(loc, lc, mode)) b0_dirty_lcs[n_b0_dirty++] = lc;
        }
        if (n_b0_dirty > 0u) {
            outer_a2_fused_coop(z_main, coset_sz, 0u, B, plane_bytes,
                                /*do_ifft=*/false, /*do_deriv=*/true, /*do_fft=*/true, buf.top_mon,
                                buf.team_scratch, tid, team_size, bar);
            auto emit_b0_lc = [&](uint32_t lc, uint8_t* ab_use,
                                  uint32_t stid, uint32_t steam, SpinBarrier* sbar) noexcept {
                uint8_t dirty_bits[2048];
                uint8_t inner_need[128];
                if (!build_coset_dirty_filter(loc, lc, mode, dirty_bits, inner_need)) return;
                const uint8_t* hm_src = h_main + static_cast<size_t>(lc) * coset_sz;
                const uint8_t* ha0 = hm_src;
                const uint8_t* ha1 = ha0 + static_cast<size_t>(kCosetOrbits) * plane_bytes;
                const uint8_t* hb0p = ha1 + static_cast<size_t>(kCosetOrbits) * plane_bytes;
                const uint8_t* hb1p = hb0p + static_cast<size_t>(kCosetOrbits) * plane_bytes;
                single_a2_forward_coop(
                    z_main + static_cast<size_t>(lc) * coset_sz, ab_use,
                    a2_vals[lc], plane_bytes, my_sc, stid, steam, sbar,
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
                        emit_shard_gf32(shards[s] + byte_off, p0, p1, p2, p3,
                                        shard_slice_bytes, vctx);
                    });
            };
            if (should_use_ccd_par(n_b0_dirty, par_g_h, ti.num_groups)) {
                if (ti.group_id < par_g_h) {
                    uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                    for (uint32_t di_lc = ti.group_id; di_lc < n_b0_dirty; di_lc += par_g_h) {
                        emit_b0_lc(b0_dirty_lcs[di_lc], my_ab, ti.sub_tid, ti.sub_size, ti.sub_bar);
                    }
                }
                team_sync(bar);
            } else {
                for (uint32_t di_lc = 0u; di_lc < n_b0_dirty; ++di_lc) {
                    emit_b0_lc(b0_dirty_lcs[di_lc], buf.ab_slab, tid, team_size, bar);
                }
            }
        }

        // Step 3c: Erased Hasse shards on H_pts (exact kappa_s = b_dim & 1, kappa_24 == 0!)
        if (need_hasse_rec) {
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

                tower_mul_planar_const_avx2(q1_lo, q1_hi, buf.hb_lo[3] + po, buf.hb_hi[3] + po, plane_bytes, tw_l2);
                gf8_xor_avx2(q1_lo, buf.hb_lo[0] + po, plane_bytes);
                gf8_xor_avx2(q1_hi, buf.hb_hi[0] + po, plane_bytes);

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

                tower_mul_planar_const_avx2(p0_lo, p0_hi, q1_lo, q1_hi, plane_bytes, tw_inv);
                tower_mul_planar_const_avx2(w_lo, w_hi, p0_lo, p0_hi, plane_bytes, tw_l3);
                gf8_xor_avx2(q2_lo, w_lo, plane_bytes);
                gf8_xor_avx2(q2_hi, w_hi, plane_bytes);
                tower_mul_planar_const_avx2(w_lo, w_hi, q2_lo, q2_hi, plane_bytes, tw_inv);

                emit_shard_gf32(shards[s] + byte_off, p0_lo, p0_hi, w_lo, w_hi,
                                shard_slice_bytes, vctx);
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
                                     const TeamInfo& ti,
                                     const V4cVerifyCtx* vctx = nullptr) const noexcept {
        const uint32_t tid = ti.tid;
        const uint32_t team_size = ti.team_size;
        SpinBarrier* bar = ti.bar;
        CheckedWorkspaceLayout lay(slot_ws, slot_cap);
        const DataSlotBuffers buf = layout_slot_ws(lay, plane_bytes, team_size, ti.num_groups);
        assert(!lay.overflow);
        assert(buf.pool_cosets >= 257u);

        const size_t coset_sz = buf.coset_sz;
        uint8_t* q_coeffs = buf.coset_pool;
        uint8_t* work_coset = buf.coset_pool + static_cast<size_t>(256u) * coset_sz;
        uint8_t* my_sc = buf.team_scratch + static_cast<size_t>(tid) * kV4CThreadScratchRows * plane_bytes;

        // Step 1a: Coset 0 weighted Hasse -> hb0 (phat_h0), hb1 (phat_h1)
        const uint32_t active_hasse_cnt = hasse_in_parity + hasse_in_data;
        bool has_surv_hasse = false;
        for (uint32_t pos = 0u; pos < active_hasse_cnt; ++pos) {
            if (loc.erased_hasse_flag[pos] == 0u) { has_surv_hasse = true; break; }
        }
        uint8_t* my_t = my_sc;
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

        // Step 1b: Nonzero cosets c = 1..255 weighted inverse (CCD-group coset parallel!)
        const uint32_t par_g_f = std::min(ti.num_groups, buf.num_ab_slabs);
        auto run_full_inv = [&](uint32_t c, uint8_t* ab_use,
                                uint32_t stid, uint32_t steam, SpinBarrier* sbar) noexcept {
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
                zero_coset_coop(dst, plane_bytes, stid, steam, sbar);
                return;
            }
            const uint32_t* lam_c = loc.lam_surv_blocks + static_cast<size_t>(slot) * kCosetOrbits;
            single_a2_inverse_coop(
                dst, ab_use, a2_vals[c], plane_bytes, /*in_point_gf32=*/true,
                my_sc, stid, steam, sbar,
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
        if (should_use_ccd_par(255u, par_g_f, ti.num_groups)) {
            if (ti.group_id < par_g_f) {
                uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                for (uint32_t c = 1u + ti.group_id; c < 256u; c += par_g_f) {
                    run_full_inv(c, my_ab, ti.sub_tid, ti.sub_size, ti.sub_bar);
                }
            }
            team_sync(bar);
        } else {
            for (uint32_t c = 1u; c < 256u; ++c) {
                run_full_inv(c, buf.ab_slab, tid, team_size, bar);
            }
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

        // Step 4: Recover erased ORBIT shards (fused formal deriv + top_mon + outer FFT + CCD-group forward!)
        std::array<uint32_t, 256> full_dirty_cs{};
        uint32_t n_full_dirty = 0u;
        for (uint32_t c = 1u; c < 256u; ++c) {
            if (coset_has_requested_dirty(loc, c, mode)) full_dirty_cs[n_full_dirty++] = c;
        }
        if (n_full_dirty > 0u) {
            outer_a2_fused_coop(q_coeffs, coset_sz, 0u, 256u, plane_bytes,
                                /*do_ifft=*/false, /*do_deriv=*/true, /*do_fft=*/true, buf.top_mon,
                                buf.team_scratch, tid, team_size, bar);
            auto run_full_fwd = [&](uint32_t c, uint8_t* ab_use,
                                    uint32_t stid, uint32_t steam, SpinBarrier* sbar) noexcept {
                uint8_t dirty_bits[2048];
                uint8_t inner_need[128];
                if (!build_coset_dirty_filter(loc, c, mode, dirty_bits, inner_need)) return;
                single_a2_forward_coop(
                    q_coeffs + static_cast<size_t>(c) * coset_sz, ab_use,
                    a2_vals[c], plane_bytes, my_sc, stid, steam, sbar,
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
                        emit_shard_gf32(shards[s] + byte_off, p0, p1, p2, p3,
                                        shard_slice_bytes, vctx);
                    });
            };
            if (should_use_ccd_par(n_full_dirty, par_g_f, ti.num_groups)) {
                if (ti.group_id < par_g_f) {
                    uint8_t* my_ab = buf.ab_slab + static_cast<size_t>(ti.group_id) * coset_sz;
                    for (uint32_t di_c = ti.group_id; di_c < n_full_dirty; di_c += par_g_f) {
                        run_full_fwd(full_dirty_cs[di_c], my_ab, ti.sub_tid, ti.sub_size, ti.sub_bar);
                    }
                }
                team_sync(bar);
            } else {
                for (uint32_t di_c = 0u; di_c < n_full_dirty; ++di_c) {
                    run_full_fwd(full_dirty_cs[di_c], buf.ab_slab, tid, team_size, bar);
                }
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
                emit_shard_gf32(shards[s] + byte_off, t0, t1, t2, t3, shard_slice_bytes, vctx);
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
                               RunTileFn&& run_tile,
                               size_t base_byte_off = 0u,
                               const V4cVerifyCtx* vctx = nullptr) const noexcept {
        const size_t fb_off = encode_fallback_ws_bytes();
        const size_t loc_sz = align64_sz(locator_ws_bytes());
        const size_t base_off = fb_off + loc_sz;
        uint8_t* base_ws = workspace.data() + base_off;
        const size_t avail_ws = workspace.capacity_bytes() - base_off;
        const bool do_sfence = (use_nt_stores && vctx == nullptr);

        auto run_single = [&]() noexcept {
            size_t p_tile = choose_plane_tile(shard_bytes, 1u);
            while (p_tile > 32u && slot_ws_bytes(p_tile, 1u, 1u) > avail_ws) {
                p_tile = shrink_plane_tile_32(p_tile);
            }
            const size_t s_cap = slot_ws_bytes(p_tile, 1u, 1u);
            const size_t tile_b = 4u * p_tile;
            const TeamInfo ti_single{0u, 1u, nullptr, 0u, 1u, 0u, 1u, nullptr};
            for (size_t off = 0u; off < shard_bytes; off += tile_b) {
                if (vctx && vctx->mismatch->load(std::memory_order_relaxed) != 0u) return;
                const size_t sl = std::min(tile_b, shard_bytes - off);
                const size_t pb = ((sl + 127u) / 128u) * 32u;
                run_tile(base_byte_off + off, sl, pb, base_ws, s_cap, ti_single);
            }
            if (do_sfence) sfence();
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
            if (n_ccds >= 2u && n_ccds <= 256u) {
                const uint32_t total_t = pool->num_threads();
                std::array<uint32_t, 256> ccd_team{};
                for (uint32_t t = 0u; t < total_t; ++t) {
                    const auto& tc = pool->thread_context(t);
                    if (tc.ccd_index < n_ccds) ccd_team[tc.ccd_index] = tc.ccd_team_size;
                }
                std::array<uint32_t, 256> ccd_to_slot{};
                uint32_t active_slots = 0u;
                uint32_t active_threads = 0u;
                uint32_t prefix_t = 0u;
                for (uint32_t c = 0u; c < n_ccds; ++c) {
                    const size_t sb_s = mul_div_size(num_128_stripes, prefix_t, total_t);
                    const size_t se_s = mul_div_size(num_128_stripes, prefix_t + ccd_team[c], total_t);
                    if (sb_s < se_s) {
                        ccd_to_slot[c] = active_slots++;
                        active_threads += ccd_team[c];
                    }
                    prefix_t += ccd_team[c];
                }
                // Enter Hybrid2DCCD only when >= 50% of threads participate (matching #334);
                // otherwise fall through to CCD-hierarchical ButterflyParallel so S=192/256/384
                // never park >50% of CCDs on PhysicalSpreadAcrossCcds / 64T pools!
                if (active_slots >= 2u && active_threads * 2u >= total_t) {
                    size_t p_tile = choose_plane_tile(shard_bytes, active_slots);
                    size_t s_sz = align64_sz(slot_ws_bytes(p_tile, max_team, 1u));
                    while (p_tile > 32u) {
                        size_t tot = 0u;
                        if (checked_mul_sz(static_cast<size_t>(active_slots), s_sz, tot) && tot <= avail_ws) break;
                        p_tile = shrink_plane_tile_32(p_tile);
                        s_sz = align64_sz(slot_ws_bytes(p_tile, max_team, 1u));
                    }
                    size_t tot = 0u;
                    if (checked_mul_sz(static_cast<size_t>(active_slots), s_sz, tot) && tot <= avail_ws) {
                        const size_t tile_b = 4u * p_tile;
                        pool->dispatch_2d_ccd_hybrid(num_128_stripes, [&](const ThreadContext& ctx,
                                                                          size_t sb_str, size_t se_str) {
                            const uint32_t slot_idx = ccd_to_slot[ctx.ccd_index];
                            uint8_t* ccd_ws = base_ws + static_cast<size_t>(slot_idx) * s_sz;
                            const size_t sb = sb_str * 128u;
                            const size_t se = std::min(shard_bytes, se_str * 128u);
                            const TeamInfo ti_ccd{ctx.local_tid, ctx.ccd_team_size, ctx.ccd_barrier,
                                                  0u, 1u, ctx.local_tid, ctx.ccd_team_size, ctx.ccd_barrier};
                            for (size_t off = sb; off < se; off += tile_b) {
                                const size_t sl = std::min(tile_b, se - off);
                                const size_t pb = ((sl + 127u) / 128u) * 32u;
                                run_tile(base_byte_off + off, sl, pb, ccd_ws, s_sz, ti_ccd);
                            }
                            if (do_sfence) sfence();
                        });
                        return CodecStatus::Ok;
                    }
                }
            }
        }

        // ButterflyParallel cooperative path (1 shared slot across all threads, CCD-hierarchical groups!)
        {
            const uint32_t team_sz = pool->num_threads();
            uint32_t run_groups = std::max<uint32_t>(1u, pool->num_active_ccds());
            size_t p_tile = choose_plane_tile(shard_bytes, 1u, run_groups);
            while (p_tile > 32u && slot_ws_bytes(p_tile, team_sz, run_groups) > avail_ws) {
                p_tile = shrink_plane_tile_32(p_tile);
            }
            if (run_groups > 1u && slot_ws_bytes(p_tile, team_sz, run_groups) > avail_ws) {
                run_groups = 1u;
                p_tile = choose_plane_tile(shard_bytes, 1u, 1u);
                while (p_tile > 32u && slot_ws_bytes(p_tile, team_sz, 1u) > avail_ws) {
                    p_tile = shrink_plane_tile_32(p_tile);
                }
            }
            const size_t s_cap = slot_ws_bytes(p_tile, team_sz, run_groups);
            if (s_cap > avail_ws) {
                run_single();
                return CodecStatus::Ok;
            }
            const size_t tile_b = 4u * p_tile;
            pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
                const TeamInfo ti_bf = (run_groups > 1u)
                    ? TeamInfo{ctx.global_tid, ctx.num_threads, ctx.global_barrier,
                               ctx.ccd_index, run_groups, ctx.local_tid, ctx.ccd_team_size, ctx.ccd_barrier}
                    : TeamInfo{ctx.global_tid, ctx.num_threads, ctx.global_barrier,
                               0u, 1u, ctx.global_tid, ctx.num_threads, ctx.global_barrier};
                for (size_t off = 0u; off < shard_bytes; off += tile_b) {
                    const size_t sl = std::min(tile_b, shard_bytes - off);
                    const size_t pb = ((sl + 127u) / 128u) * 32u;
                    run_tile(base_byte_off + off, sl, pb, base_ws, s_cap, ti_bf);
                }
                if (do_sfence) sfence();
            });
        }
        return CodecStatus::Ok;
    }

    CHEETAH_NOINLINE_NOVEC
    CodecStatus dispatch_direct_encode(V4cPtrSlice data_shards,
                                       uint8_t* const* parity_shards,
                                       const void* const* verify_rec_shards,
                                       size_t shard_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool,
                                       ParallelStrategy strat,
                                       const uint8_t* parity_write_mask,
                                       size_t base_byte_off = 0u,
                                       const V4cVerifyCtx* vctx = nullptr) const noexcept {
        return dispatch_tiles(
            shard_bytes, workspace, pool, strat,
            [&](size_t byte_off, size_t slice_b, size_t pb, uint8_t* slot_ws, size_t slot_cap,
                const TeamInfo& ti) {
                encode_direct_tile_coop(data_shards, parity_shards, verify_rec_shards, byte_off,
                                        slice_b, pb, slot_ws, slot_cap, ti, parity_write_mask,
                                        vctx);
            },
            base_byte_off, vctx);
    }

    inline CodecStatus dispatch_direct_encode(const uint8_t* const* data_shards,
                                              uint8_t* const* parity_shards,
                                              size_t shard_bytes,
                                              CodecWorkspace& workspace,
                                              PinnedThreadPool* pool,
                                              ParallelStrategy strat,
                                              const uint8_t* parity_write_mask) const noexcept {
        return dispatch_direct_encode(V4cPtrSlice{data_shards, nullptr}, parity_shards, nullptr,
                                      shard_bytes, workspace, pool, strat, parity_write_mask);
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
                                ParallelStrategy strat,
                                size_t base_byte_off = 0u,
                                const V4cVerifyCtx* vctx = nullptr) const noexcept {
        return dispatch_tiles(
            shard_bytes, workspace, pool, strat,
            [&](size_t byte_off, size_t slice_b, size_t pb, uint8_t* slot_ws, size_t slot_cap,
                const TeamInfo& ti) {
                if (use_hasse) {
                    if (loc.run_full_parent_hasse) {
                        decode_hasse_full_tile_coop(shards, loc, mode, byte_off, slice_b, pb,
                                                    slot_ws, slot_cap, ti, vctx);
                    } else {
                        decode_hasse_hr_tile_coop(shards, loc, mode, byte_off, slice_b, pb,
                                                  slot_ws, slot_cap, ti, vctx);
                    }
                } else if (profile == Regime2ARateProfile::HighRate) {
                    decode_zero_hasse_high_tile_coop(shards, erased_mask, loc, mode, erased_cnt,
                                                     erased_data_cnt, byte_off, slice_b, pb,
                                                     slot_ws, slot_cap, ti, vctx);
                } else if (profile == Regime2ARateProfile::LowRate) {
                    decode_zero_hasse_low_tile_coop(shards, erased_mask, loc, mode, erased_cnt,
                                                    erased_data_cnt, byte_off, slice_b, pb,
                                                    slot_ws, slot_cap, ti, vctx);
                } else {
                    decode_zero_hasse_mid_tile_coop(shards, loc, mode, byte_off, slice_b, pb,
                                                    slot_ws, slot_cap, ti, vctx);
                }
            },
            base_byte_off, vctx);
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
    d.hw_num_ccds = (d.max_team_threads > 1u)
        ? static_cast<uint32_t>(std::max(1, discover_topology().num_ccds))
        : 1u;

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
    if (shard_bytes == 0u) return 0u;

    auto eval_ws = [&](size_t s) noexcept -> size_t {
        uint32_t num_slots = 1u, team_sz = 1u, num_groups = 1u;
        d.choose_parallel_shape(s, cfg_.parallel_strategy, num_slots, team_sz, num_groups);
        const size_t p_tile = d.choose_plane_tile(s, num_slots, num_groups);
        const size_t min_single_raw = d.slot_ws_bytes(32u, 1u, 1u);
        const size_t strat_slot_raw = d.slot_ws_bytes(p_tile, team_sz, num_groups);
        size_t min_single = 0u, slot_aligned = 0u, strat_bytes = 0u, total = 0u;
        if (min_single_raw == kWorkspaceOverflow || strat_slot_raw == kWorkspaceOverflow ||
            !checked_align64_sz(min_single_raw, min_single) ||
            !checked_align64_sz(strat_slot_raw, slot_aligned) ||
            !checked_mul_sz(static_cast<size_t>(num_slots), slot_aligned, strat_bytes) ||
            !checked_add_sz(prefix_sz, std::max(min_single, strat_bytes), total)) {
            return kWorkspaceOverflow;
        }
        return total;
    };

    size_t cur = eval_ws(shard_bytes);
    if (cur == kWorkspaceOverflow) return kWorkspaceOverflow;

    // Monotone high-water floor across ButterflyParallel -> Hybrid2DCCD transition (Carbon #498 [BUG-2]).
    if (cfg_.parallel_strategy != ParallelStrategy::SingleThread &&
        cfg_.parallel_strategy != ParallelStrategy::ButterflyParallel &&
        d.max_team_threads > 1u) {
        const uint32_t eff_ccds =
            std::max<uint32_t>(1u, std::min<uint32_t>(d.hw_num_ccds, d.max_team_threads));
        if (eff_ccds >= 2u) {
            const size_t trans_n128 =
                std::max<size_t>(1u, static_cast<size_t>((eff_ccds - 1u) / 2u));
            const size_t trans_s = trans_n128 * size_t{128u};
            if (shard_bytes > trans_s) {
                const size_t floor_ws = eval_ws(trans_s);
                if (floor_ws == kWorkspaceOverflow) return kWorkspaceOverflow;
                if (floor_ws > cur) cur = floor_ws;
            }
        }
    }
    return cur;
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
    if (req_ws > 0u && (!workspace.data() || !is_aligned64(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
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

ShardECWireDescriptor Regime2AVariant4CCodec::describe_shard_ec() const noexcept {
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

CodecStatus Regime2AVariant4CCodec::verify_fused(const void* const* original_data,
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

    const uint32_t isa_tier = sec_isa_tier_from_r2a_name_4c(d.kt ? d.kt->isa_name : nullptr);
    const auto& sec = shard_ec::get_shard_ec_kernels(isa_tier);
    std::atomic<uint32_t> mismatch{0u};
    const V4cVerifyCtx vctx{&sec, &mismatch};

    const size_t v_tile_cap = compute_verify_tile_cap(
        static_cast<size_t>(d.M), size_t{128u}, static_cast<size_t>(d.M));

    if (!d.has_direct_encode()) {
        CheckedWorkspaceLayout fb_lay(workspace.data(), d.encode_fallback_ws_bytes());
        auto** all_shards = fb_lay.alloc_array<uint8_t*>(d.N);
        uint8_t* mask = fb_lay.alloc_bytes(d.N);
        if (fb_lay.overflow || !all_shards || !mask) {
            out_match = false;
            return CodecStatus::WorkspaceTooSmall;
        }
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

        for (size_t base = 0u; base < shard_bytes; ) {
            if (mismatch.load(std::memory_order_acquire) != 0u) break;
            const size_t cur_slice = std::min(v_tile_cap, shard_bytes - base);
            const CodecStatus st = d.dispatch_decode(
                all_shards, mask, loc, DecodeMode::RecoverAllErased, d.M, 0u, cur_slice, workspace,
                pool, cfg_.parallel_strategy, base, &vctx);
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
            V4cPtrSlice{nullptr, original_data}, nullptr, recovery_data, cur_slice, workspace, pool,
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
    if (mode != DecodeMode::RecoverAllErased && mode != DecodeMode::RecoverDataOnly) {
        return CodecStatus::InvalidArguments;
    }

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
    if (req_ws > 0u && (!workspace.data() || !is_aligned64(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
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
    if (mode != DecodeMode::RecoverAllErased && mode != DecodeMode::RecoverDataOnly) {
        return CodecStatus::InvalidArguments;
    }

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
    if (req_ws > 0u && (!workspace.data() || !is_aligned64(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
    }

    if (erased_data_cnt == 0u && d.has_direct_encode()) {
        return d.dispatch_direct_encode(const_cast<const uint8_t* const*>(shards), shards + d.K,
                                        shard_bytes, workspace, pool, cfg_.parallel_strategy,
                                        erased_mask + d.K);
    }

    const size_t fb_off = d.encode_fallback_ws_bytes();
    const size_t loc_cap = align64_sz(d.locator_ws_bytes());
    uint8_t* loc_ws = workspace.data() + fb_off;
    const size_t extra_off = fb_off + loc_cap;
    const bool use_loc_pool = (pool != nullptr && pool->num_threads() > 1u &&
                               cfg_.parallel_strategy != ParallelStrategy::SingleThread);
    uint8_t* extra_ws = (use_loc_pool && workspace.capacity_bytes() > extra_off)
        ? (workspace.data() + extra_off) : nullptr;
    const size_t extra_cap = (extra_ws != nullptr) ? (workspace.capacity_bytes() - extra_off) : 0u;

    Impl::LocatorView loc{};
    d.prepare_locator(erased_mask, mode, loc_ws, loc_cap, loc,
                      use_loc_pool ? pool : nullptr, extra_ws, extra_cap);

    return d.dispatch_decode(shards, erased_mask, loc, mode, erased_cnt, erased_data_cnt,
                             shard_bytes, workspace, pool, cfg_.parallel_strategy);
}

}  // namespace fafft
