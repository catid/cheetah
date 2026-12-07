#if defined(__x86_64__) || defined(_M_X64)

#include "core/regime1_gf256_lch.hpp"
#include "regime1_kernels_gfni.hpp"
#include "shard_ec/shard_ec_kernels.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/topology.hpp"

namespace cheetah_core {
namespace {

using r1_gfni::GF256DecoupledF4Prepared;
using r1_gfni::bary_accum_1_gf8_gfni;
using r1_gfni::bary_accum_2_gf8_gfni;
using r1_gfni::bary_accum_3_gf8_gfni;
using r1_gfni::bary_accum_4_gf8_gfni;
using r1_gfni::copy_mem_avx2;
using r1_gfni::formal_deriv_cantor_range_avx2;
using r1_gfni::formal_deriv_cantor_row_avx2;
using r1_gfni::formal_deriv_general_row_gfni;
using r1_gfni::gf256_gl8_load_scale_gfni;
using r1_gfni::gf256_r2_fwd_gfni;
using r1_gfni::gf256_r2_fwd_lo_only_gfni;
using r1_gfni::gf256_r2_fwd_lo_only_oop_gfni;
using r1_gfni::gf256_r2_fwd_oop_gfni;
using r1_gfni::gf256_r2_fwd_to_ptrs_gfni;
using r1_gfni::gf256_r2_inv_from_ptrs_gfni;
using r1_gfni::gf256_r2_inv_from_ptrs_xor_acc_gfni;
using r1_gfni::gf256_r2_inv_gfni;
using r1_gfni::gf256_r2_inv_xor_acc_gfni;
using r1_gfni::gf256_r2_inv_zero_hi_gfni;
using r1_gfni::gf256_r2_inv_zero_hi_xor_acc_gfni;
using r1_gfni::gf256_r4_cantor_fwd_gfni;
using r1_gfni::gf256_r4_cantor_fwd_oop_gfni;
using r1_gfni::gf256_r4_cantor_fwd_to_ptrs_gfni;
using r1_gfni::gf256_r4_cantor_inv_from_ptrs_gfni;
using r1_gfni::gf256_r4_cantor_inv_from_ptrs_xor_acc_gfni;
using r1_gfni::gf256_r4_cantor_inv_gfni;
using r1_gfni::gf256_r4_cantor_inv_xor_acc_gfni;
using r1_gfni::gf256_r4_decoupled_f4_fwd_prepared;
using r1_gfni::gf256_r4_decoupled_f4_inv_prepared;
using r1_gfni::gf256_r8_fwd_gfni;
using r1_gfni::gf256_r8_fwd_oop_gfni;
using r1_gfni::gf256_r8_fwd_to_ptrs_gfni;
using r1_gfni::gf256_r8_inv_from_ptrs_gfni;
using r1_gfni::gf256_r8_inv_from_ptrs_xor_acc_gfni;
using r1_gfni::gf256_r8_inv_gfni;
using r1_gfni::gf256_r8_inv_xor_acc_gfni;
using r1_gfni::gf256_scale_gl8_store_gfni;
using r1_gfni::gf256_scale_mem_gfni;
using r1_gfni::gf256_scale_store_nt_gfni;
using r1_gfni::gf256_scale_xor_mem_gfni;
using r1_gfni::gf256_xor_scale_inplace_gfni;
using r1_gfni::raid5_xor_batch_avx2;
using r1_gfni::sfence_x86;
using r1_gfni::store_mem_nt_avx2;
using r1_gfni::xor_mem_avx2;

inline GF256DecoupledF4Prepared prepare_gf256_decoupled_f4(uint8_t mu0, uint8_t omega) noexcept {
    if (mu0 == 0) return GF256DecoupledF4Prepared{0, 0, 0, omega};
    const uint8_t k2 = static_cast<uint8_t>(gf256_square(mu0) ^ mu0);
    const uint8_t k3 = gf256_mul(mu0, k2);
    return GF256DecoupledF4Prepared{mu0, k2, k3, omega};
}

inline constexpr uint32_t kOrder8 = 256u;
inline constexpr uint32_t kModulus8 = 255u;
inline constexpr uint32_t kMaxBaryE = 12u;
inline constexpr uint32_t kSpilloverCauchyMaxD = 32u;
inline constexpr uint64_t kSpilloverCauchyMaxEntries = 131072ull;

enum class SpilloverMode : uint8_t {
    None = 0,
    Cauchy = 1,
    MiniLCH = 2
};

// Canonical GF(2^8) (0x11B) Cantor basis (s_j(v_j) == 1 for j = 0..7;
// all 4 even stage pairs (0,1),(2,3),(4,5),(6,7) are exact F_4-decoupled with omega = kF4_W = 0xBC).
inline constexpr std::array<uint8_t, 8> kCantor8 = {
    0x01, 0xBC, 0x5C, 0x0C, 0xAE, 0x5A, 0x0E, 0x84};

constexpr bool verify_cantor8_basis() noexcept {
    std::array<uint8_t, 8> b{};
    auto eval_s = [&](uint32_t j, uint8_t x) -> uint8_t {
        uint8_t y = x;
        for (uint32_t r = 0; r < j; ++r) {
            y = static_cast<uint8_t>(gf256_square(y) ^ gf256_mul(b[r], y));
        }
        return y;
    };
    for (uint32_t j = 0; j < 8; ++j) {
        b[j] = eval_s(j, kCantor8[j]);
        if (b[j] != 1u) return false;
    }
    for (uint32_t j = 0; j < 8; j += 2) {
        if (eval_s(j, kCantor8[j + 1]) != kF4_W) return false;
    }
    return true;
}
static_assert(verify_cantor8_basis(), "kCantor8 must satisfy s_j(v_j)==1 and F_4 pairing");

inline uint32_t next_pow2_u32(uint32_t x) noexcept {
    if (x <= 1u) return 1u;
    return uint32_t{1} << (32u - static_cast<uint32_t>(std::countl_zero(x - 1u)));
}

inline uint32_t log2_pow2_u32(uint32_t p) noexcept {
    return (p <= 1u) ? 0u : static_cast<uint32_t>(std::countr_zero(p));
}

inline size_t clamp_tile_bytes(size_t chunk_bytes) noexcept {
    if (chunk_bytes < 64u) return 64u;
    return chunk_bytes & ~size_t(63u);
}

inline size_t align64(size_t n) noexcept {
    return (n + 63u) & ~size_t(63u);
}

inline bool is_aligned64_ptr(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & size_t{63u}) == 0u;
}

inline void barrier_sync_r1(SpinBarrier* bar) noexcept {
    if (bar) bar->arrive_and_wait();
}

// Fast division-free Mersenne mod-255 reduction for v < 65536 (since 2^8 == 1 mod 255).
inline uint8_t mod_255_u32(uint32_t v) noexcept {
    v = (v & 255u) + (v >> 8);
    v = (v & 255u) + (v >> 8);
    if (v >= 255u) v -= 255u;
    return static_cast<uint8_t>(v);
}

void formal_deriv_parallel_r1(uint8_t* slab,
                              uint32_t n,
                              size_t stride,
                              bool all_unit_deriv,
                              const uint8_t* deriv_scale,
                              uint32_t lt,
                              uint32_t ts,
                              SpinBarrier* bar) noexcept {
    if (n == 0) return;
    if (n == 1u) {
        if (lt == 0) std::memset(slab, 0, stride);
        if (ts > 1u) barrier_sync_r1(bar);
        return;
    }
    if (ts <= 1u || !bar) {
        if (all_unit_deriv) {
            formal_deriv_cantor_range_avx2(slab, n, stride, 0, stride);
        } else {
            for (uint32_t r = 0; r < n; ++r) {
                formal_deriv_general_row_gfni(slab, r, n, stride, 0, stride, deriv_scale);
            }
        }
        return;
    }

    // Column-parallel across 64B cache lines when enough columns exist.
    const size_t num_cols = stride / 64u;
    if (num_cols >= ts) {
        const size_t base = num_cols / ts;
        const size_t rem = num_cols % ts;
        const size_t cb = lt * base + (lt < rem ? lt : rem);
        const size_t ce = cb + base + (lt < rem ? 1u : 0u);
        if (all_unit_deriv) {
            formal_deriv_cantor_range_avx2(slab, n, stride, cb * 64u, ce * 64u);
        } else {
            for (uint32_t r = 0; r < n; ++r) {
                formal_deriv_general_row_gfni(slab, r, n, stride, cb * 64u, ce * 64u, deriv_scale);
            }
        }
        barrier_sync_r1(bar);
        return;
    }

    // Small-tile parallel path (e.g. 64B tile on 8-core CCD or 16T/64T): level-by-level by Hamming weight!
    const uint32_t log_n = log2_pow2_u32(n);
    for (uint32_t pop = 0; pop < log_n; ++pop) {
        for (uint32_t r = lt; r < n; r += ts) {
            if (static_cast<uint32_t>(std::popcount(r)) != pop) continue;
            if (all_unit_deriv) {
                formal_deriv_cantor_row_avx2(slab, r, n, stride);
            } else {
                formal_deriv_general_row_gfni(slab, r, n, stride, 0, stride, deriv_scale);
            }
        }
        barrier_sync_r1(bar);
    }
    if (lt == 0) {
        std::memset(slab + static_cast<size_t>(n - 1u) * stride, 0, stride);
    }
    barrier_sync_r1(bar);
}

inline Regime1Profile choose_profile_auto(uint32_t K, uint32_t R) noexcept {
    // Stage 3: 100% Zero-MidRateFull across all (K, R) via Spillover Block-0!
    return (R <= K) ? Regime1Profile::HighRate : Regime1Profile::LowRate;
}

}  // namespace

ScheduleConfig make_default_regime1_config(uint32_t N,
                                           uint32_t K,
                                           StageRadix primary_radix,
                                           ParallelStrategy strategy,
                                           uint32_t num_threads,
                                           uint32_t chunk_bytes) {
    ScheduleConfig sc{};
    sc.family = CodecFamily::Regime1_LCH_GF256;
    sc.N = N;
    sc.K = K;
    sc.M = (N >= K) ? (N - K) : 0u;
    sc.symbol_bits = 8;
    sc.chunk_bytes = static_cast<uint32_t>(clamp_tile_bytes(chunk_bytes));
    sc.unroll_factor = 2;
    sc.prefetch_distance = 0;
    sc.use_planar_layout = true;
    sc.use_hugepages = true;
    sc.num_threads = std::max<uint32_t>(1u, num_threads);
    sc.parallel_strategy = (sc.num_threads <= 1u) ? ParallelStrategy::SingleThread : strategy;

    const uint32_t dim =
        std::max<uint32_t>(1u, log2_pow2_u32(next_pow2_u32(std::max<uint32_t>(2u, N))));
    sc.num_stages = static_cast<uint8_t>(dim);
    for (uint32_t s = 0; s < dim && s < sc.stage_radices.size(); ++s) {
        sc.stage_radices[s] = primary_radix;
    }

    sc.basis.field_bits = 8;
    sc.basis.frobenius_degree = 1;
    sc.basis.dim = 8;
    sc.basis.phi8_invariant_dim = 0;
    sc.basis.affine_shift = 0;
    sc.basis.gl8_conjugation = kGF256AffineIdentity;
    sc.basis.is_standard_cantor = true;
    sc.basis.f4_stage_pair_mask = 0x0Fu;
    for (uint32_t j = 0; j < 8; ++j) {
        sc.basis.basis_vectors[j] = kCantor8[j];
    }
    return sc;
}

// ============================================================================
// Regime1GF256LCH::Impl (Complete Arbitrary-Basis Native GF(2^8) LCH Engine)
// ============================================================================

struct Regime1GF256LCH::Impl {
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t M = 0;
    uint8_t gamma = 0;
    bool use_nt_stores = false;
    bool has_gl8_conj = false;
    uint64_t gl8_fwd = kGF256AffineIdentity;
    uint64_t gl8_inv = kGF256AffineIdentity;

    uint32_t n_par = 1;
    uint32_t n_dim = 0;
    uint32_t block = 1;
    uint32_t block_dim = 0;
    uint32_t bulk_k = 0;
    uint32_t bulk_r = 0;
    uint32_t spill = 0;
    uint32_t spill_d = 0;
    bool has_spillover = false;
    SpilloverMode spill_mode = SpilloverMode::None;
    Regime1Profile profile = Regime1Profile::HighRate;

    uint32_t chunk_bytes = 4096;
    uint32_t num_threads_hint = 1;
    uint32_t hw_num_ccds = 1;
    size_t hw_l2_bytes = size_t{1024u} * 1024u;
    size_t hw_l3_bytes_per_ccd = size_t{32u} * 1024u * 1024u;
    ParallelStrategy strategy = ParallelStrategy::ShardChunkParallel;
    uint8_t unroll = 2;
    size_t pf_bytes = 0;
    std::array<StageRadix, 8> stage_radices{};

    // Complete 8-vector F_2-basis (first raw_dim strictly from config.basis).
    std::array<uint8_t, 8> basis_v{};
    std::array<uint8_t, 8> b{};
    std::array<uint8_t, 8> b_inv{};
    std::array<uint8_t, 9> c{};
    std::array<uint8_t, 8> deriv_scale{};
    bool all_unit_deriv = false;

    std::array<uint8_t, 8> sbar_gamma{};
    std::array<std::array<uint8_t, 8>, 8> sbar_basis{};
    std::array<uint8_t, 7> f4_omega{};
    uint32_t f4_mask = 0;

    // Per-stage twiddles (<= 128 bytes per stage, <= 255 bytes total!).
    std::array<std::array<uint8_t, 128>, 8> stage_tw{};

    // Evaluation points & active-parent FWHT locator kernel (<= 256 entries!).
    std::array<uint8_t, 256> omega_pt{};
    std::array<uint8_t, 256> subspace_pt{};
    std::array<uint8_t, 256> subspace_log{};
    std::array<int64_t, 256> fwht_log_g{};
    std::array<uint8_t, 256> bary_w_logs{};

    // Static Block-0 Spillover Interpolation tables (Cauchy or Mini-LCH).
    std::vector<uint8_t> spill_cauchy{};
    std::vector<uint8_t> spill_mini_lam_surv{};
    std::vector<uint8_t> spill_mini_inv_lam_d{};

    // Precomputed MidRateFull systematic encode multipliers (zero FWHT at encode time!).
    std::array<uint8_t, 256> mid_enc_surv_lam{};
    std::array<uint8_t, 256> mid_enc_inv_ld{};

    inline uint32_t coord_of_shard(uint32_t s) const noexcept {
        if (M == 0u || profile == Regime1Profile::MidRateFull) return s;
        if (profile == Regime1Profile::HighRate) {
            if (s < K) {
                if (has_spillover && s >= bulk_k) return M + (s - bulk_k);
                return block + s;
            }
            return s - K;
        }
        if (s < K) return s;
        const uint32_t r = s - K;
        if (has_spillover && r >= bulk_r) return K + (r - bulk_r);
        return block + r;
    }

    inline bool has_zero_punctured() const noexcept {
        if (M == 0u) return false;
        if (profile == Regime1Profile::HighRate) return has_spillover || (M == block);
        if (profile == Regime1Profile::LowRate) {
            return has_spillover ? (N == n_par) : ((block + M) == n_par);
        }
        return (N == n_par) && (M >= 2u);
    }

    CHEETAH_NOINLINE_NOVEC uint8_t eval_s(
        uint32_t j, uint8_t x) const noexcept {
        uint8_t y = x;
        for (uint32_t r = 0; r < j; ++r) {
            y = static_cast<uint8_t>(gf256_square(y) ^ gf256_mul(b[r], y));
        }
        return y;
    }

    CHEETAH_NOINLINE_NOVEC uint8_t eval_s_bar(
        uint32_t j, uint8_t x) const noexcept {
        return gf256_mul(eval_s(j, x), b_inv[j]);
    }

    CHEETAH_NOINLINE_NOVEC uint8_t normalizer_p(
        uint32_t idx) const noexcept {
        uint8_t res = 1;
        for (uint32_t j = 0; j < 8 && idx != 0; ++j, idx >>= 1) {
            if (idx & 1u) res = gf256_mul(res, b[j]);
        }
        return res;
    }

    // Active-parent O(n_par log n_par) FWHT locator over stack buffer (ZERO heap allocations!).
    CHEETAH_NOINLINE_NOVEC void eval_locator_logs(
        const uint8_t* erased_parent, uint8_t* out_logs) const noexcept {
        if (n_par <= 1u) {
            if (n_par == 1u) out_logs[0] = 0;
            return;
        }
        int64_t f[256];
        for (uint32_t i = 0; i < n_par; ++i) {
            f[i] = (erased_parent[i] != 0) ? 1LL : 0LL;
        }
        for (uint32_t len = 1u; len < n_par; len <<= 1) {
            const uint32_t step = len << 1;
            for (uint32_t i = 0; i < n_par; i += step) {
                for (uint32_t j = 0; j < len; ++j) {
                    const int64_t u = f[i + j];
                    const int64_t v = f[i + j + len];
                    f[i + j] = u + v;
                    f[i + j + len] = u - v;
                }
            }
        }
        for (uint32_t i = 0; i < n_par; ++i) {
            f[i] *= fwht_log_g[i];
        }
        for (uint32_t len = 1u; len < n_par; len <<= 1) {
            const uint32_t step = len << 1;
            for (uint32_t i = 0; i < n_par; i += step) {
                for (uint32_t j = 0; j < len; ++j) {
                    const int64_t u = f[i + j];
                    const int64_t v = f[i + j + len];
                    f[i + j] = u + v;
                    f[i + j + len] = u - v;
                }
            }
        }
        for (uint32_t i = 0; i < n_par; ++i) {
            const uint32_t sum_logs = static_cast<uint32_t>(f[i] >> n_dim);
            out_logs[i] = mod_255_u32(sum_logs);
        }
    }

    CHEETAH_NOINLINE_NOVEC void eval_block0_locator_logs(
        const uint8_t* erased_b0, uint8_t* out_logs) const noexcept {
        const uint32_t T = block;
        if (T <= 1u) {
            if (T == 1u) out_logs[0] = 0u;
            return;
        }
        int64_t ker[256];
        int64_t f[256];
        ker[0] = 0;
        for (uint32_t i = 1u; i < T; ++i) {
            ker[i] = static_cast<int64_t>(subspace_log[i]);
        }
        for (uint32_t i = 0u; i < T; ++i) {
            f[i] = (erased_b0[i] != 0u) ? 1LL : 0LL;
        }
        for (uint32_t len = 1u; len < T; len <<= 1) {
            const uint32_t step = len << 1;
            for (uint32_t i = 0u; i < T; i += step) {
                for (uint32_t j = 0u; j < len; ++j) {
                    const int64_t ku = ker[i + j];
                    const int64_t kv = ker[i + j + len];
                    ker[i + j] = ku + kv;
                    ker[i + j + len] = ku - kv;
                    const int64_t fu = f[i + j];
                    const int64_t fv = f[i + j + len];
                    f[i + j] = fu + fv;
                    f[i + j + len] = fu - fv;
                }
            }
        }
        for (uint32_t i = 0u; i < T; ++i) f[i] *= ker[i];
        for (uint32_t len = 1u; len < T; len <<= 1) {
            const uint32_t step = len << 1;
            for (uint32_t i = 0u; i < T; i += step) {
                for (uint32_t j = 0u; j < len; ++j) {
                    const int64_t fu = f[i + j];
                    const int64_t fv = f[i + j + len];
                    f[i + j] = fu + fv;
                    f[i + j + len] = fu - fv;
                }
            }
        }
        for (uint32_t i = 0u; i < T; ++i) {
            out_logs[i] = mod_255_u32(static_cast<uint32_t>(f[i] >> block_dim));
        }
    }

    CHEETAH_NOINLINE_NOVEC void init_spillover_static() {
        const uint32_t d = spill_d;
        if (profile == Regime1Profile::HighRate) {
            if (d <= kSpilloverCauchyMaxD &&
                static_cast<uint64_t>(M) * static_cast<uint64_t>(d) <= kSpilloverCauchyMaxEntries) {
                spill_mode = SpilloverMode::Cauchy;
                uint8_t inv_ws_der[256]{};
                for (uint32_t j = 0u; j < d; ++j) {
                    const uint8_t sj = omega_pt[M + j];
                    uint8_t p = 1u;
                    for (uint32_t l = 0u; l < d; ++l) {
                        if (l != j) p = gf256_mul(p, static_cast<uint8_t>(sj ^ omega_pt[M + l]));
                    }
                    inv_ws_der[j] = gf256_inv(p);
                }
                spill_cauchy.resize(static_cast<size_t>(M) * d);
                for (uint32_t i = 0u; i < M; ++i) {
                    const uint8_t ui = omega_pt[i];
                    uint8_t wu = 1u;
                    for (uint32_t j = 0u; j < d; ++j) {
                        wu = gf256_mul(wu, static_cast<uint8_t>(ui ^ omega_pt[M + j]));
                    }
                    for (uint32_t j = 0u; j < d; ++j) {
                        const uint8_t diff = static_cast<uint8_t>(ui ^ omega_pt[M + j]);
                        spill_cauchy[static_cast<size_t>(i) * d + j] =
                            gf256_div(gf256_mul(wu, inv_ws_der[j]), diff);
                    }
                }
            } else {
                spill_mode = SpilloverMode::MiniLCH;
                uint8_t er_b0[256]{};
                uint8_t logs[256]{};
                for (uint32_t i = 0u; i < M; ++i) er_b0[i] = 1u;
                eval_block0_locator_logs(er_b0, logs);
                spill_mini_lam_surv.resize(d);
                for (uint32_t j = 0u; j < d; ++j) {
                    spill_mini_lam_surv[j] = kGF256Tables.exp_table[logs[M + j]];
                }
                spill_mini_inv_lam_d.resize(M);
                for (uint32_t i = 0u; i < M; ++i) {
                    spill_mini_inv_lam_d[i] = kGF256Tables.exp_table[kModulus8 - logs[i]];
                }
            }
        } else {
            if (d <= kSpilloverCauchyMaxD &&
                static_cast<uint64_t>(K) * static_cast<uint64_t>(d) <= kSpilloverCauchyMaxEntries) {
                spill_mode = SpilloverMode::Cauchy;
                uint8_t inv_wu_der[256]{};
                for (uint32_t j = 0u; j < d; ++j) {
                    const uint8_t uj = omega_pt[K + j];
                    uint8_t p = 1u;
                    for (uint32_t l = 0u; l < d; ++l) {
                        if (l != j) p = gf256_mul(p, static_cast<uint8_t>(uj ^ omega_pt[K + l]));
                    }
                    inv_wu_der[j] = gf256_inv(p);
                }
                uint8_t wu_s[256]{};
                for (uint32_t i = 0u; i < K; ++i) {
                    const uint8_t si = omega_pt[i];
                    uint8_t p = 1u;
                    for (uint32_t j = 0u; j < d; ++j) {
                        p = gf256_mul(p, static_cast<uint8_t>(si ^ omega_pt[K + j]));
                    }
                    wu_s[i] = p;
                }
                spill_cauchy.resize(static_cast<size_t>(d) * K);
                for (uint32_t j = 0u; j < d; ++j) {
                    const uint8_t uj = omega_pt[K + j];
                    for (uint32_t i = 0u; i < K; ++i) {
                        const uint8_t diff = static_cast<uint8_t>(uj ^ omega_pt[i]);
                        spill_cauchy[static_cast<size_t>(j) * K + i] =
                            gf256_div(gf256_mul(wu_s[i], inv_wu_der[j]), diff);
                    }
                }
            } else {
                spill_mode = SpilloverMode::MiniLCH;
                uint8_t er_b0[256]{};
                uint8_t logs[256]{};
                for (uint32_t j = 0u; j < d; ++j) er_b0[K + j] = 1u;
                eval_block0_locator_logs(er_b0, logs);
                spill_mini_lam_surv.resize(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    spill_mini_lam_surv[i] = kGF256Tables.exp_table[logs[i]];
                }
                spill_mini_inv_lam_d.resize(d);
                for (uint32_t j = 0u; j < d; ++j) {
                    spill_mini_inv_lam_d[j] = kGF256Tables.exp_table[kModulus8 - logs[K + j]];
                }
            }
        }
    }

    CHEETAH_NOINLINE_NOVEC void init(
        const ScheduleConfig& cfg, bool nt_stores, Regime1Profile force_profile) {
        N = cfg.N;
        K = cfg.K;
        M = cfg.N - cfg.K;
        if (cfg.basis.affine_shift > 0xFFu) {
            throw std::invalid_argument("Regime1GF256LCH: affine_shift exceeds 8 bits");
        }
        gamma = static_cast<uint8_t>(cfg.basis.affine_shift);
        use_nt_stores = nt_stores;
        chunk_bytes = static_cast<uint32_t>(clamp_tile_bytes(cfg.chunk_bytes));
        num_threads_hint = std::max<uint32_t>(1u, cfg.num_threads);
        strategy = cfg.parallel_strategy;
        // Capture hardware topology once at plan creation (ZERO lazy allocs in hot/noexcept paths!).
        {
            const auto topo = discover_topology();
            hw_num_ccds = std::max<uint32_t>(1u, static_cast<uint32_t>(topo.num_ccds));
            hw_l2_bytes =
                (topo.caches.l2_bytes >= 256u * 1024u) ? topo.caches.l2_bytes : (size_t{1024u} * 1024u);
            hw_l3_bytes_per_ccd =
                (topo.caches.l3_bytes_per_ccd >= (1ULL << 20)) ? topo.caches.l3_bytes_per_ccd
                                                               : (size_t{32u} * 1024u * 1024u);
        }
        unroll = std::clamp<uint8_t>(cfg.unroll_factor == 0 ? 2 : cfg.unroll_factor, 1u, 4u);
        pf_bytes = static_cast<size_t>(cfg.prefetch_distance) * 64u;

        // Validate & invert optional GL_8(F_2) conjugation.
        gl8_fwd = (cfg.basis.gl8_conjugation == 0) ? kGF256AffineIdentity : cfg.basis.gl8_conjugation;
        if (gl8_fwd != kGF256AffineIdentity) {
            if (!gf256_affine_invert(gl8_fwd, gl8_inv)) {
                throw std::invalid_argument("Regime1GF256LCH: gl8_conjugation is singular");
            }
            has_gl8_conj = true;
        }

        // Populate stage_radices[0..7].
        StageRadix default_r = (cfg.num_stages > 0) ? cfg.stage_radices[0] : StageRadix::Radix8;
        if (default_r == StageRadix::DirectMatrix || default_r == StageRadix::Radix16) {
            default_r = StageRadix::Radix8;
        }
        for (uint32_t s = 0; s < 8; ++s) {
            StageRadix sr = (s < cfg.num_stages) ? cfg.stage_radices[s] : default_r;
            if (sr == StageRadix::DirectMatrix || sr == StageRadix::Radix16) sr = default_r;
            stage_radices[s] = sr;
        }

        // Validate ordered F_2-basis (v_0..v_7): dim must be in 1..8 (default Cantor-8 already
        // populated by Regime1GF256LCH ctor when basis was defaulted).
        if (cfg.basis.dim == 0 || cfg.basis.dim > 8u) {
            throw std::invalid_argument("Regime1GF256LCH: basis.dim must be in 1..8");
        }
        const uint32_t raw_dim = cfg.basis.dim;
        {
            std::array<uint8_t, 8> echelon{};
            auto try_insert = [&](uint8_t vec) -> bool {
                uint8_t x = vec;
                for (int bit = 7; bit >= 0; --bit) {
                    if (((x >> bit) & 1u) == 0) continue;
                    if (echelon[static_cast<size_t>(bit)] != 0) {
                        x ^= echelon[static_cast<size_t>(bit)];
                    } else {
                        echelon[static_cast<size_t>(bit)] = x;
                        return true;
                    }
                }
                return false;
            };
            for (uint32_t j = 0; j < raw_dim; ++j) {
                const uint32_t raw_v = cfg.basis.basis_vectors[j];
                if (raw_v == 0 || raw_v > 0xFFu) {
                    throw std::invalid_argument("Regime1GF256LCH: invalid basis vector");
                }
                const uint8_t v8 = static_cast<uint8_t>(raw_v);
                if (!try_insert(v8)) {
                    throw std::invalid_argument("Regime1GF256LCH: linearly dependent basis vectors");
                }
                basis_v[j] = v8;
            }
            // Deterministically complete partial basis to 8 vectors (Cantor-8 first, then 1..255).
            uint32_t cur_dim = raw_dim;
            for (uint32_t j = 0; j < 8 && cur_dim < 8; ++j) {
                if (try_insert(kCantor8[j])) basis_v[cur_dim++] = kCantor8[j];
            }
            for (uint32_t cand = 1; cand < kOrder8 && cur_dim < 8; ++cand) {
                const uint8_t vc = static_cast<uint8_t>(cand);
                if (try_insert(vc)) basis_v[cur_dim++] = vc;
            }
        }

        // Compute b_j, b_inv_j, c_j, deriv_scale_j, sbar_gamma, sbar_basis, f4_omega.
        uint8_t c_cur = 1;
        for (uint32_t j = 0; j < 8; ++j) {
            const uint8_t bj = eval_s(j, basis_v[j]);
            if (bj == 0) {
                throw std::invalid_argument("Regime1GF256LCH: s_j(v_j) == 0");
            }
            b[j] = bj;
            b_inv[j] = gf256_inv(bj);
            c[j] = c_cur;
            deriv_scale[j] = gf256_mul(c_cur, b_inv[j]);
            c_cur = gf256_mul(c_cur, bj);
        }
        c[8] = c_cur;

        for (uint32_t j = 0; j < 8; ++j) {
            sbar_gamma[j] = eval_s_bar(j, gamma);
            for (uint32_t k = 0; k < 8; ++k) {
                sbar_basis[j][k] = eval_s_bar(j, basis_v[k]);
            }
        }
        f4_mask = 0;
        for (uint32_t j = 0; j < 7; ++j) {
            const uint8_t om = sbar_basis[j][j + 1];
            if (om == kF4_W || om == kF4_W2) {
                f4_omega[j] = om;
                f4_mask |= (uint32_t{1} << j);
            } else {
                f4_omega[j] = 0;
            }
        }

        // Select Zero-MidRateFull layout (HighRate / LowRate + Spillover; keep explicit legacy MidRateFull).
        bulk_k = K;
        bulk_r = M;
        spill = 0u;
        spill_d = 0u;
        has_spillover = false;
        spill_mode = SpilloverMode::None;
        if (M == 0) {
            profile = Regime1Profile::HighRate;
            block = 1;
            n_par = next_pow2_u32(std::max<uint32_t>(1u, N));
        } else {
            profile = (force_profile == Regime1Profile::Auto) ? choose_profile_auto(K, M)
                                                              : force_profile;
            if (profile == Regime1Profile::HighRate) {
                block = next_pow2_u32(M);
                if (block >= kOrder8) {
                    throw std::invalid_argument("Regime1GF256LCH: HighRate requires M <= 128");
                }
                n_par = std::min<uint32_t>(kOrder8, next_pow2_u32(block + K));
                bulk_k = std::min<uint32_t>(K, n_par - block);
                spill = K - bulk_k;
                spill_d = block - M;
                has_spillover = (spill > 0u);
            } else if (profile == Regime1Profile::LowRate) {
                block = next_pow2_u32(K);
                if (block >= kOrder8) {
                    throw std::invalid_argument("Regime1GF256LCH: LowRate requires K <= 128");
                }
                n_par = std::min<uint32_t>(kOrder8, next_pow2_u32(block + M));
                bulk_r = std::min<uint32_t>(M, n_par - block);
                spill = M - bulk_r;
                spill_d = block - K;
                has_spillover = (spill > 0u);
            } else {
                n_par = next_pow2_u32(N);
                block = n_par;
            }
        }
        n_dim = log2_pow2_u32(n_par);
        block_dim = log2_pow2_u32(block);
        all_unit_deriv = true;
        for (uint32_t j = 0; j < n_dim; ++j) {
            if (deriv_scale[j] != 1u) {
                all_unit_deriv = false;
                break;
            }
        }

        // Build subspace_pt[0..n_par-1] & omega_pt[0..n_par-1] via prefix XOR in O(n_par).
        subspace_pt.fill(0);
        omega_pt.fill(gamma);
        for (uint32_t bit = 0; bit < n_dim; ++bit) {
            const uint32_t w = uint32_t{1} << bit;
            const uint8_t vb = basis_v[bit];
            for (uint32_t i = 0; i < w; ++i) {
                const uint8_t sp = static_cast<uint8_t>(subspace_pt[i] ^ vb);
                subspace_pt[i + w] = sp;
                omega_pt[i + w] = static_cast<uint8_t>(sp ^ gamma);
            }
        }

        // Precompute per-stage twiddles (<= 255 bytes total across all stages!).
        for (uint32_t st = 0; st < n_dim; ++st) {
            stage_tw[st][0] = sbar_gamma[st];
            for (uint32_t b_idx = 0; b_idx < (n_dim - st - 1u); ++b_idx) {
                const uint32_t w = uint32_t{1} << b_idx;
                const uint8_t delta = sbar_basis[st][st + 1u + b_idx];
                for (uint32_t i = 0; i < w; ++i) {
                    stage_tw[st][i + w] = static_cast<uint8_t>(stage_tw[st][i] ^ delta);
                }
            }
        }

        // Precompute active-parent FWHT kernel for g[j] = log(subspace_pt[j]).
        subspace_log.fill(0);
        fwht_log_g.fill(0);
        for (uint32_t j = 1; j < n_par; ++j) {
            const uint8_t lg = kGF256Tables.log_table[subspace_pt[j]];
            subspace_log[j] = lg;
            fwht_log_g[j] = static_cast<int64_t>(lg);
        }
        for (uint32_t len = 1u; len < n_par; len <<= 1) {
            const uint32_t step = len << 1;
            for (uint32_t i = 0; i < n_par; i += step) {
                for (uint32_t j = 0; j < len; ++j) {
                    const int64_t u = fwht_log_g[i + j];
                    const int64_t v = fwht_log_g[i + j + len];
                    fwht_log_g[i + j] = u + v;
                    fwht_log_g[i + j + len] = u - v;
                }
            }
        }

        // Precompute generalized-RS barycentric weights W'(data)/W(parity) over exact D_full!
        bary_w_logs.fill(0);
        if (M > 0 && !(profile == Regime1Profile::HighRate && M == 1u)) {
            uint8_t bmask[256]{};
            if (profile == Regime1Profile::HighRate) {
                const uint32_t start = has_spillover ? M : block;
                for (uint32_t i = start; i < n_par; ++i) bmask[i] = 1u;
            } else if (profile == Regime1Profile::LowRate) {
                const uint32_t end = has_spillover ? K : block;
                for (uint32_t i = 0u; i < end; ++i) bmask[i] = 1u;
            } else {
                for (uint32_t i = 0u; i < K; ++i) bmask[i] = 1u;
            }
            eval_locator_logs(bmask, bary_w_logs.data());
        }

        // Precompute static Spillover Block-0 Interpolation tables (Cauchy or Mini-LCH).
        if (M > 0 && has_spillover) {
            init_spillover_static();
        }

        // Precompute MidRateFull systematic encode multipliers (erased = [K..n_par-1]).
        if (M > 0 && profile == Regime1Profile::MidRateFull) {
            uint8_t enc_erased[256]{};
            uint8_t enc_logs[256]{};
            for (uint32_t i = K; i < n_par; ++i) enc_erased[i] = 1;
            eval_locator_logs(enc_erased, enc_logs);
            for (uint32_t j = 0; j < K; ++j) {
                mid_enc_surv_lam[j] = kGF256Tables.exp_table[enc_logs[j]];
            }
            for (uint32_t r = 0; r < M; ++r) {
                mid_enc_inv_ld[r] = kGF256Tables.exp_table[kModulus8 - enc_logs[K + r]];
            }
        }
    }

    // ========================================================================
    // Shard Slice Ingress/Egress (Optional GL_8 + Scale + NT Stores)
    // ========================================================================

    inline void load_shard_slice(uint8_t* dst,
                                 const uint8_t* src_shard,
                                 size_t off,
                                 size_t len) const noexcept {
        if (has_gl8_conj) {
            gf256_gl8_load_scale_gfni(dst, src_shard + off, gl8_fwd, 1u, len);
        } else {
            copy_mem_avx2(dst, src_shard + off, len);
        }
    }

    inline void load_and_scale_shard_slice(uint8_t* dst,
                                           const uint8_t* src_shard,
                                           size_t off,
                                           size_t len,
                                           uint8_t scale) const noexcept {
        if (has_gl8_conj) {
            gf256_gl8_load_scale_gfni(dst, src_shard + off, gl8_fwd, scale, len);
        } else {
            gf256_scale_mem_gfni(dst, src_shard + off, scale, len);
        }
    }

    // Dynamic DRAM-threshold NT activation: activate streaming NT egress when explicitly requested
    // OR when the full stripe (N * shard_bytes) reaches/exceeds active CCD L3 capacity (zero warm-L3 regression).
    inline bool effective_nt_for(size_t shard_bytes, PinnedThreadPool* pool) const noexcept {
        if (use_nt_stores) return true;
        if (shard_bytes < 256u || N == 0u) return false;
        const bool is_mt = (pool != nullptr && pool->num_threads() > 1u &&
                            strategy != ParallelStrategy::SingleThread);
        const uint32_t eff_ccds = is_mt ? std::max<uint32_t>(1u, pool->num_active_ccds()) : 1u;
        const uint64_t per_ccd = static_cast<uint64_t>(hw_l3_bytes_per_ccd);
        const uint64_t ccd_cnt = static_cast<uint64_t>(eff_ccds);
        if (per_ccd == 0u || ccd_cnt > std::numeric_limits<uint64_t>::max() / per_ccd) {
            return false;
        }
        const uint64_t l3_total = ccd_cnt * per_ccd;
        const uint64_t min_shard = (l3_total - 1u) / static_cast<uint64_t>(N) + 1u;
        return static_cast<uint64_t>(shard_bytes) >= min_shard;
    }

    inline void store_shard_slice(uint8_t* dst_shard,
                                  const uint8_t* src,
                                  size_t off,
                                  size_t len,
                                  bool nt_store) const noexcept {
        if (has_gl8_conj) {
            gf256_scale_gl8_store_gfni(dst_shard + off, src, 1u, gl8_inv, len, nt_store);
        } else if (nt_store) {
            store_mem_nt_avx2(dst_shard + off, src, len);
        } else {
            copy_mem_avx2(dst_shard + off, src, len);
        }
    }

    inline void scale_and_store_shard_slice(uint8_t* dst_shard,
                                            const uint8_t* src,
                                            size_t off,
                                            size_t len,
                                            uint8_t scale,
                                            bool nt_store) const noexcept {
        if (has_gl8_conj) {
            gf256_scale_gl8_store_gfni(dst_shard + off, src, scale, gl8_inv, len, nt_store);
        } else if (nt_store) {
            gf256_scale_store_nt_gfni(dst_shard + off, src, scale, len);
        } else {
            gf256_scale_mem_gfni(dst_shard + off, src, scale, len);
        }
    }

    // ========================================================================
    // Cache-Oblivious Recursive L1d/L2 Fused Serial FFT / IFFT
    // (Mix-and-match per-stage Radix-2 / Radix-4_Cantor / Radix-4_DecoupledF4 / Radix-8)
    // ========================================================================

    inline void choose_step(uint32_t q,
                            uint32_t& out_step,
                            bool& out_f4) const noexcept {
        const StageRadix sr = stage_radices[q - 1u];
        out_f4 = false;
        if (q >= 3u && sr == StageRadix::Radix8) {
            out_step = 3u;
            return;
        }
        if (q >= 2u && sr == StageRadix::Radix4_DecoupledF4) {
            if (f4_omega[q - 2u] != 0) {
                out_step = 2u;
                out_f4 = true;
                return;
            }
            // Odd-aligned above an F_4 pair: peel 1 Radix-2 stage to unlock the pair below!
            if (q >= 3u && f4_omega[q - 3u] != 0) {
                out_step = 1u;
                return;
            }
        }
        if (q >= 2u && (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix4_DecoupledF4 ||
                        sr == StageRadix::Radix8)) {
            out_step = 2u;
            return;
        }
        out_step = 1u;
    }

    void exec_top_fft_step(uint8_t* slab,
                           uint32_t q,
                           uint32_t shift,
                           size_t stride,
                           uint32_t step,
                           bool use_f4) const noexcept {
        if (q == 0u || q > 8u) return;
        const uint32_t size = uint32_t{1} << q;
        if (step == 3u) {
            if (q < 3u) return;
            const uint32_t eighth = size >> 3;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_mid = q - 2u;
            const uint32_t st_lo = q - 3u;
            const uint8_t tw7[7] = {
                stage_tw[st_hi][shift >> (st_hi + 1u)],
                stage_tw[st_mid][shift >> (st_mid + 1u)],
                stage_tw[st_mid][(shift + 4u * eighth) >> (st_mid + 1u)],
                stage_tw[st_lo][shift >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 2u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 4u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 6u * eighth) >> (st_lo + 1u)],
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            for (uint32_t i = 0; i < eighth; ++i) {
                gf256_r8_fwd_gfni(slab + static_cast<size_t>(i) * stride, row_step, tw7, stride);
            }
            return;
        }
        if (step == 2u) {
            if (q < 2u) return;
            const uint32_t quarter = size >> 2;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_lo = q - 2u;
            if (use_f4) {
                const uint8_t mu0 = stage_tw[st_lo][shift >> (st_lo + 1u)];
                const GF256DecoupledF4Prepared prep =
                    prepare_gf256_decoupled_f4(mu0, f4_omega[st_lo]);
                for (uint32_t i = 0; i < quarter; ++i) {
                    gf256_r4_decoupled_f4_fwd_prepared(
                        slab + static_cast<size_t>(i) * stride,
                        slab + static_cast<size_t>(i + quarter) * stride,
                        slab + static_cast<size_t>(i + 2u * quarter) * stride,
                        slab + static_cast<size_t>(i + 3u * quarter) * stride,
                        prep, stride);
                }
            } else {
                const uint8_t tw02 = stage_tw[st_hi][shift >> (st_hi + 1u)];
                const uint8_t tw01 = stage_tw[st_lo][shift >> (st_lo + 1u)];
                const uint8_t tw23 = stage_tw[st_lo][(shift + 2u * quarter) >> (st_lo + 1u)];
                for (uint32_t i = 0; i < quarter; ++i) {
                    gf256_r4_cantor_fwd_gfni(
                        slab + static_cast<size_t>(i) * stride,
                        slab + static_cast<size_t>(i + quarter) * stride,
                        slab + static_cast<size_t>(i + 2u * quarter) * stride,
                        slab + static_cast<size_t>(i + 3u * quarter) * stride,
                        tw02, tw01, tw23, stride);
                }
            }
            return;
        }
        const uint32_t half = size >> 1;
        const uint32_t st = q - 1u;
        const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
        for (uint32_t i = 0; i < half; ++i) {
            gf256_r2_fwd_gfni(slab + static_cast<size_t>(i) * stride,
                              slab + static_cast<size_t>(i + half) * stride,
                              tw, stride, pf_bytes, unroll);
        }
    }

    void exec_top_ifft_step(uint8_t* slab,
                            uint32_t q,
                            uint32_t shift,
                            size_t stride,
                            uint32_t step,
                            bool use_f4) const noexcept {
        if (q == 0u || q > 8u) return;
        const uint32_t size = uint32_t{1} << q;
        if (step == 3u) {
            if (q < 3u) return;
            const uint32_t eighth = size >> 3;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_mid = q - 2u;
            const uint32_t st_lo = q - 3u;
            const uint8_t tw7[7] = {
                stage_tw[st_hi][shift >> (st_hi + 1u)],
                stage_tw[st_mid][shift >> (st_mid + 1u)],
                stage_tw[st_mid][(shift + 4u * eighth) >> (st_mid + 1u)],
                stage_tw[st_lo][shift >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 2u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 4u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 6u * eighth) >> (st_lo + 1u)],
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            for (uint32_t i = 0; i < eighth; ++i) {
                gf256_r8_inv_gfni(slab + static_cast<size_t>(i) * stride, row_step, tw7, stride);
            }
            return;
        }
        if (step == 2u) {
            if (q < 2u) return;
            const uint32_t quarter = size >> 2;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_lo = q - 2u;
            if (use_f4) {
                const uint8_t mu0 = stage_tw[st_lo][shift >> (st_lo + 1u)];
                const GF256DecoupledF4Prepared prep =
                    prepare_gf256_decoupled_f4(mu0, f4_omega[st_lo]);
                for (uint32_t i = 0; i < quarter; ++i) {
                    gf256_r4_decoupled_f4_inv_prepared(
                        slab + static_cast<size_t>(i) * stride,
                        slab + static_cast<size_t>(i + quarter) * stride,
                        slab + static_cast<size_t>(i + 2u * quarter) * stride,
                        slab + static_cast<size_t>(i + 3u * quarter) * stride,
                        prep, stride);
                }
            } else {
                const uint8_t tw02 = stage_tw[st_hi][shift >> (st_hi + 1u)];
                const uint8_t tw01 = stage_tw[st_lo][shift >> (st_lo + 1u)];
                const uint8_t tw23 = stage_tw[st_lo][(shift + 2u * quarter) >> (st_lo + 1u)];
                for (uint32_t i = 0; i < quarter; ++i) {
                    gf256_r4_cantor_inv_gfni(
                        slab + static_cast<size_t>(i) * stride,
                        slab + static_cast<size_t>(i + quarter) * stride,
                        slab + static_cast<size_t>(i + 2u * quarter) * stride,
                        slab + static_cast<size_t>(i + 3u * quarter) * stride,
                        tw02, tw01, tw23, stride);
                }
            }
            return;
        }
        const uint32_t half = size >> 1;
        const uint32_t st = q - 1u;
        const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
        for (uint32_t i = 0; i < half; ++i) {
            gf256_r2_inv_gfni(slab + static_cast<size_t>(i) * stride,
                              slab + static_cast<size_t>(i + half) * stride,
                              tw, stride, pf_bytes, unroll);
        }
    }

    void fft_serial_rec(uint8_t* slab,
                        uint32_t q,
                        uint32_t shift,
                        size_t stride,
                        uint32_t out_lim) const noexcept {
        if (q == 0 || out_lim == 0) return;
        const uint32_t size = uint32_t{1} << q;
        if (out_lim < size) {
            const uint32_t half = size >> 1;
            const uint32_t st = q - 1u;
            const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
            if (out_lim <= half) {
                for (uint32_t i = 0; i < half; ++i) {
                    gf256_r2_fwd_lo_only_gfni(slab + static_cast<size_t>(i) * stride,
                                              slab + static_cast<size_t>(i + half) * stride,
                                              tw, stride);
                }
                fft_serial_rec(slab, q - 1u, shift, stride, out_lim);
                return;
            }
            for (uint32_t i = 0; i < half; ++i) {
                gf256_r2_fwd_gfni(slab + static_cast<size_t>(i) * stride,
                                  slab + static_cast<size_t>(i + half) * stride,
                                  tw, stride, pf_bytes, unroll);
            }
            fft_serial_rec(slab, q - 1u, shift, stride, half);
            fft_serial_rec(slab + static_cast<size_t>(half) * stride, q - 1u, shift + half, stride,
                           out_lim - half);
            return;
        }

        uint32_t step = 1u;
        bool use_f4 = false;
        choose_step(q, step, use_f4);
        exec_top_fft_step(slab, q, shift, stride, step, use_f4);
        if (q > step) {
            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            const uint32_t branches = uint32_t{1} << step;
            for (uint32_t b_idx = 0; b_idx < branches; ++b_idx) {
                fft_serial_rec(slab + static_cast<size_t>(b_idx * sub_sz) * stride, sub_q,
                               shift + b_idx * sub_sz, stride, sub_sz);
            }
        }
    }

    void ifft_serial_rec(uint8_t* slab,
                         uint32_t q,
                         uint32_t shift,
                         size_t stride,
                         uint32_t in_lim) const noexcept {
        if (q == 0 || in_lim == 0) return;
        const uint32_t size = uint32_t{1} << q;
        if (in_lim < size) {
            const uint32_t half = size >> 1;
            const uint32_t st = q - 1u;
            const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
            if (in_lim <= half) {
                ifft_serial_rec(slab, q - 1u, shift, stride, in_lim);
                for (uint32_t i = 0; i < half; ++i) {
                    gf256_r2_inv_zero_hi_gfni(slab + static_cast<size_t>(i) * stride,
                                              slab + static_cast<size_t>(i + half) * stride,
                                              tw, stride);
                }
                return;
            }
            ifft_serial_rec(slab, q - 1u, shift, stride, half);
            ifft_serial_rec(slab + static_cast<size_t>(half) * stride, q - 1u, shift + half, stride,
                            in_lim - half);
            for (uint32_t i = 0; i < half; ++i) {
                gf256_r2_inv_gfni(slab + static_cast<size_t>(i) * stride,
                                  slab + static_cast<size_t>(i + half) * stride,
                                  tw, stride, pf_bytes, unroll);
            }
            return;
        }

        uint32_t step = 1u;
        bool use_f4 = false;
        choose_step(q, step, use_f4);
        if (q > step) {
            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            const uint32_t branches = uint32_t{1} << step;
            for (uint32_t b_idx = 0; b_idx < branches; ++b_idx) {
                ifft_serial_rec(slab + static_cast<size_t>(b_idx * sub_sz) * stride, sub_q,
                                shift + b_idx * sub_sz, stride, sub_sz);
            }
        }
        exec_top_ifft_step(slab, q, shift, stride, step, use_f4);
    }

    // ========================================================================
    // Fused Ingress / XOR-Accumulate / Out-of-Place / Egress LCH Helpers
    // (All direct-pointer fastpaths strictly require !has_gl8_conj!)
    // ========================================================================

    void exec_top_fft_step_oop(uint8_t* dst,
                               const uint8_t* src,
                               uint32_t q,
                               uint32_t shift,
                               size_t stride,
                               uint32_t step) const noexcept {
        if (q == 0u || q > 8u) return;
        const uint32_t size = uint32_t{1} << q;
        if (step == 3u) {
            if (q < 3u) return;
            const uint32_t eighth = size >> 3;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_mid = q - 2u;
            const uint32_t st_lo = q - 3u;
            const uint8_t tw7[7] = {
                stage_tw[st_hi][shift >> (st_hi + 1u)],
                stage_tw[st_mid][shift >> (st_mid + 1u)],
                stage_tw[st_mid][(shift + 4u * eighth) >> (st_mid + 1u)],
                stage_tw[st_lo][shift >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 2u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 4u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 6u * eighth) >> (st_lo + 1u)],
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            for (uint32_t i = 0u; i < eighth; ++i) {
                const size_t roff = static_cast<size_t>(i) * stride;
                gf256_r8_fwd_oop_gfni(dst + roff, src + roff, row_step, tw7, stride);
            }
            return;
        }
        if (step == 2u) {
            if (q < 2u) return;
            const uint32_t quarter = size >> 2;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_lo = q - 2u;
            const uint8_t tw02 = stage_tw[st_hi][shift >> (st_hi + 1u)];
            const uint8_t tw01 = stage_tw[st_lo][shift >> (st_lo + 1u)];
            const uint8_t tw23 = stage_tw[st_lo][(shift + 2u * quarter) >> (st_lo + 1u)];
            const size_t row_step = static_cast<size_t>(quarter) * stride;
            for (uint32_t i = 0u; i < quarter; ++i) {
                const size_t roff = static_cast<size_t>(i) * stride;
                gf256_r4_cantor_fwd_oop_gfni(dst + roff, src + roff, row_step, tw02, tw01, tw23, stride);
            }
            return;
        }
        const uint32_t half = size >> 1;
        const uint32_t st = q - 1u;
        const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
        for (uint32_t i = 0u; i < half; ++i) {
            gf256_r2_fwd_oop_gfni(dst + static_cast<size_t>(i) * stride,
                                  dst + static_cast<size_t>(i + half) * stride,
                                  src + static_cast<size_t>(i) * stride,
                                  src + static_cast<size_t>(i + half) * stride,
                                  tw, stride);
        }
    }

    void exec_top_ifft_step_xor_acc(uint8_t* acc,
                                    const uint8_t* src,
                                    uint32_t q,
                                    uint32_t shift,
                                    size_t stride,
                                    uint32_t step) const noexcept {
        if (q == 0u || q > 8u) return;
        const uint32_t size = uint32_t{1} << q;
        if (step == 3u) {
            if (q < 3u) return;
            const uint32_t eighth = size >> 3;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_mid = q - 2u;
            const uint32_t st_lo = q - 3u;
            const uint8_t tw7[7] = {
                stage_tw[st_hi][shift >> (st_hi + 1u)],
                stage_tw[st_mid][shift >> (st_mid + 1u)],
                stage_tw[st_mid][(shift + 4u * eighth) >> (st_mid + 1u)],
                stage_tw[st_lo][shift >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 2u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 4u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 6u * eighth) >> (st_lo + 1u)],
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            for (uint32_t i = 0u; i < eighth; ++i) {
                const size_t roff = static_cast<size_t>(i) * stride;
                gf256_r8_inv_xor_acc_gfni(acc + roff, src + roff, row_step, tw7, stride);
            }
            return;
        }
        if (step == 2u) {
            if (q < 2u) return;
            const uint32_t quarter = size >> 2;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_lo = q - 2u;
            const uint8_t tw02 = stage_tw[st_hi][shift >> (st_hi + 1u)];
            const uint8_t tw01 = stage_tw[st_lo][shift >> (st_lo + 1u)];
            const uint8_t tw23 = stage_tw[st_lo][(shift + 2u * quarter) >> (st_lo + 1u)];
            const size_t row_step = static_cast<size_t>(quarter) * stride;
            for (uint32_t i = 0u; i < quarter; ++i) {
                const size_t roff = static_cast<size_t>(i) * stride;
                gf256_r4_cantor_inv_xor_acc_gfni(acc + roff, src + roff, row_step, tw02, tw01, tw23, stride);
            }
            return;
        }
        const uint32_t half = size >> 1;
        const uint32_t st = q - 1u;
        const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
        for (uint32_t i = 0u; i < half; ++i) {
            gf256_r2_inv_xor_acc_gfni(acc + static_cast<size_t>(i) * stride,
                                      acc + static_cast<size_t>(i + half) * stride,
                                      src + static_cast<size_t>(i) * stride,
                                      src + static_cast<size_t>(i + half) * stride,
                                      tw, stride);
        }
    }

    // Single-pass leaf IFFT reading directly from src_ptrs[0..min(size, in_lim)-1] (zero-padded past in_lim).
    void exec_leaf_ifft_from_ptrs(uint8_t* dst,
                                  const uint8_t* const* src_ptrs,
                                  size_t src_off,
                                  uint32_t q,
                                  uint32_t shift,
                                  size_t stride,
                                  uint32_t in_lim,
                                  bool xor_acc) const noexcept {
        if (q == 3u) {
            const uint8_t tw7[7] = {
                stage_tw[2][shift >> 3],
                stage_tw[1][shift >> 2],
                stage_tw[1][(shift + 4u) >> 2],
                stage_tw[0][shift >> 1],
                stage_tw[0][(shift + 2u) >> 1],
                stage_tw[0][(shift + 4u) >> 1],
                stage_tw[0][(shift + 6u) >> 1],
            };
            const uint8_t* sp8[8] = {};
            const uint8_t* const* sp = src_ptrs;
            if (in_lim < 8u) {
                for (uint32_t i = 0u; i < in_lim; ++i) sp8[i] = src_ptrs[i];
                sp = sp8;
            }
            if (xor_acc) {
                gf256_r8_inv_from_ptrs_xor_acc_gfni(dst, stride, sp, src_off, tw7, stride);
            } else {
                gf256_r8_inv_from_ptrs_gfni(dst, stride, sp, src_off, tw7, stride);
            }
            return;
        }
        if (q == 2u) {
            const uint8_t tw02 = stage_tw[1][shift >> 2];
            const uint8_t tw01 = stage_tw[0][shift >> 1];
            const uint8_t tw23 = stage_tw[0][(shift + 2u) >> 1];
            const uint8_t* sp4[4] = {};
            const uint8_t* const* sp = src_ptrs;
            if (in_lim < 4u) {
                for (uint32_t i = 0u; i < in_lim; ++i) sp4[i] = src_ptrs[i];
                sp = sp4;
            }
            if (xor_acc) {
                gf256_r4_cantor_inv_from_ptrs_xor_acc_gfni(dst, stride, sp, src_off, tw02, tw01, tw23, stride);
            } else {
                gf256_r4_cantor_inv_from_ptrs_gfni(dst, stride, sp, src_off, tw02, tw01, tw23, stride);
            }
            return;
        }
        const uint8_t tw = stage_tw[0][shift >> 1];
        const uint8_t* s0 = (in_lim > 0u) ? src_ptrs[0] : nullptr;
        const uint8_t* s1 = (in_lim > 1u) ? src_ptrs[1] : nullptr;
        if (xor_acc) {
            gf256_r2_inv_from_ptrs_xor_acc_gfni(dst, dst + stride, s0, s1, src_off, tw, stride);
        } else {
            gf256_r2_inv_from_ptrs_gfni(dst, dst + stride, s0, s1, src_off, tw, stride);
        }
    }

    // Single-pass leaf FFT reading immutable `src` and writing directly to non-null dst_ptrs[0..min(size, out_lim)-1].
    void exec_leaf_fft_to_ptrs(uint8_t* const* dst_ptrs,
                               size_t dst_off,
                               const uint8_t* src,
                               uint32_t q,
                               uint32_t shift,
                               size_t stride,
                               uint32_t out_lim,
                               bool nt_store) const noexcept {
        if (q == 3u) {
            const uint8_t tw7[7] = {
                stage_tw[2][shift >> 3],
                stage_tw[1][shift >> 2],
                stage_tw[1][(shift + 4u) >> 2],
                stage_tw[0][shift >> 1],
                stage_tw[0][(shift + 2u) >> 1],
                stage_tw[0][(shift + 4u) >> 1],
                stage_tw[0][(shift + 6u) >> 1],
            };
            uint8_t* dp8[8] = {};
            uint8_t* const* dp = dst_ptrs;
            if (out_lim < 8u) {
                for (uint32_t i = 0u; i < out_lim; ++i) dp8[i] = dst_ptrs[i];
                dp = dp8;
            }
            gf256_r8_fwd_to_ptrs_gfni(dp, dst_off, src, stride, tw7, stride, nt_store);
            return;
        }
        if (q == 2u) {
            const uint8_t tw02 = stage_tw[1][shift >> 2];
            const uint8_t tw01 = stage_tw[0][shift >> 1];
            const uint8_t tw23 = stage_tw[0][(shift + 2u) >> 1];
            uint8_t* dp4[4] = {};
            uint8_t* const* dp = dst_ptrs;
            if (out_lim < 4u) {
                for (uint32_t i = 0u; i < out_lim; ++i) dp4[i] = dst_ptrs[i];
                dp = dp4;
            }
            gf256_r4_cantor_fwd_to_ptrs_gfni(dp, dst_off, src, stride, tw02, tw01, tw23, stride, nt_store);
            return;
        }
        const uint8_t tw = stage_tw[0][shift >> 1];
        uint8_t* d0 = (out_lim > 0u) ? dst_ptrs[0] : nullptr;
        uint8_t* d1 = (out_lim > 1u) ? dst_ptrs[1] : nullptr;
        gf256_r2_fwd_to_ptrs_gfni(d0, d1, dst_off, src, src + stride, tw, stride, nt_store);
    }

    void ifft_serial_from_ptrs_rec(uint8_t* dst,
                                   const uint8_t* const* src_ptrs,
                                   size_t src_off,
                                   uint32_t q,
                                   uint32_t shift,
                                   size_t stride,
                                   uint32_t in_lim) const noexcept {
        if (q == 0u) {
            if (in_lim > 0u && src_ptrs[0] != nullptr) {
                copy_mem_avx2(dst, src_ptrs[0] + src_off, stride);
            } else {
                std::memset(dst, 0, stride);
            }
            return;
        }
        const uint32_t size = uint32_t{1} << q;
        if (in_lim == 0u) {
            std::memset(dst, 0, static_cast<size_t>(size) * stride);
            return;
        }
        uint32_t step = 1u;
        bool use_f4 = false;
        choose_step(q, step, use_f4);
        if (q == step && !use_f4) {
            exec_leaf_ifft_from_ptrs(dst, src_ptrs, src_off, q, shift, stride, in_lim, false);
            return;
        }
        if (in_lim < size) {
            const uint32_t half = size >> 1;
            const uint32_t st = q - 1u;
            const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
            if (in_lim <= half) {
                ifft_serial_from_ptrs_rec(dst, src_ptrs, src_off, q - 1u, shift, stride, in_lim);
                for (uint32_t i = 0u; i < half; ++i) {
                    gf256_r2_inv_zero_hi_gfni(dst + static_cast<size_t>(i) * stride,
                                              dst + static_cast<size_t>(i + half) * stride,
                                              tw, stride);
                }
                return;
            }
            ifft_serial_from_ptrs_rec(dst, src_ptrs, src_off, q - 1u, shift, stride, half);
            ifft_serial_from_ptrs_rec(dst + static_cast<size_t>(half) * stride, src_ptrs + half,
                                      src_off, q - 1u, shift + half, stride, in_lim - half);
            for (uint32_t i = 0u; i < half; ++i) {
                gf256_r2_inv_gfni(dst + static_cast<size_t>(i) * stride,
                                  dst + static_cast<size_t>(i + half) * stride,
                                  tw, stride, pf_bytes, unroll);
            }
            return;
        }
        if (q > step) {
            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            const uint32_t branches = uint32_t{1} << step;
            for (uint32_t b_idx = 0u; b_idx < branches; ++b_idx) {
                ifft_serial_from_ptrs_rec(dst + static_cast<size_t>(b_idx * sub_sz) * stride,
                                          src_ptrs + b_idx * sub_sz, src_off, sub_q,
                                          shift + b_idx * sub_sz, stride, sub_sz);
            }
            exec_top_ifft_step(dst, q, shift, stride, step, use_f4);
            return;
        }
        // Fallback only for explicit StageRadix::Radix4_DecoupledF4 leaf.
        for (uint32_t i = 0u; i < size; ++i) {
            if (i < in_lim && src_ptrs[i] != nullptr) {
                copy_mem_avx2(dst + static_cast<size_t>(i) * stride, src_ptrs[i] + src_off, stride);
            } else {
                std::memset(dst + static_cast<size_t>(i) * stride, 0, stride);
            }
        }
        exec_top_ifft_step(dst, q, shift, stride, step, true);
    }

    void ifft_serial_from_ptrs_xor_acc(uint8_t* acc,
                                       uint8_t* tmp,
                                       const uint8_t* const* src_ptrs,
                                       size_t src_off,
                                       uint32_t q,
                                       uint32_t shift,
                                       size_t stride,
                                       uint32_t in_lim) const noexcept {
        if (in_lim == 0u) return;
        if (q == 0u) {
            if (src_ptrs[0] != nullptr) {
                xor_mem_avx2(acc, src_ptrs[0] + src_off, stride);
            }
            return;
        }
        const uint32_t size = uint32_t{1} << q;
        uint32_t step = 1u;
        bool use_f4 = false;
        choose_step(q, step, use_f4);
        if (q == step && !use_f4) {
            exec_leaf_ifft_from_ptrs(acc, src_ptrs, src_off, q, shift, stride, in_lim, true);
            return;
        }
        if (in_lim < size) {
            const uint32_t half = size >> 1;
            const uint32_t st = q - 1u;
            const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
            if (in_lim <= half) {
                ifft_serial_from_ptrs_rec(tmp, src_ptrs, src_off, q - 1u, shift, stride, in_lim);
                for (uint32_t i = 0u; i < half; ++i) {
                    gf256_r2_inv_zero_hi_xor_acc_gfni(acc + static_cast<size_t>(i) * stride,
                                                      acc + static_cast<size_t>(i + half) * stride,
                                                      tmp + static_cast<size_t>(i) * stride,
                                                      tw, stride);
                }
                return;
            }
            ifft_serial_from_ptrs_rec(tmp, src_ptrs, src_off, q - 1u, shift, stride, half);
            ifft_serial_from_ptrs_rec(tmp + static_cast<size_t>(half) * stride, src_ptrs + half,
                                      src_off, q - 1u, shift + half, stride, in_lim - half);
            for (uint32_t i = 0u; i < half; ++i) {
                gf256_r2_inv_xor_acc_gfni(acc + static_cast<size_t>(i) * stride,
                                          acc + static_cast<size_t>(i + half) * stride,
                                          tmp + static_cast<size_t>(i) * stride,
                                          tmp + static_cast<size_t>(i + half) * stride,
                                          tw, stride);
            }
            return;
        }
        if (q > step && !use_f4) {
            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            const uint32_t branches = uint32_t{1} << step;
            for (uint32_t b_idx = 0u; b_idx < branches; ++b_idx) {
                ifft_serial_from_ptrs_rec(tmp + static_cast<size_t>(b_idx * sub_sz) * stride,
                                          src_ptrs + b_idx * sub_sz, src_off, sub_q,
                                          shift + b_idx * sub_sz, stride, sub_sz);
            }
            exec_top_ifft_step_xor_acc(acc, tmp, q, shift, stride, step);
            return;
        }
        // Fallback only for explicit StageRadix::Radix4_DecoupledF4 top/leaf.
        ifft_serial_from_ptrs_rec(tmp, src_ptrs, src_off, q, shift, stride, in_lim);
        for (uint32_t i = 0u; i < size; ++i) {
            xor_mem_avx2(acc + static_cast<size_t>(i) * stride,
                         tmp + static_cast<size_t>(i) * stride, stride);
        }
    }

    void fft_serial_to_ptrs_rec(uint8_t* const* dst_ptrs,
                                size_t dst_off,
                                uint8_t* slab,
                                uint32_t q,
                                uint32_t shift,
                                size_t stride,
                                uint32_t out_lim,
                                bool nt_store) const noexcept {
        if (out_lim == 0u) return;
        if (q == 0u) {
            if (dst_ptrs[0] != nullptr) {
                if (nt_store) store_mem_nt_avx2(dst_ptrs[0] + dst_off, slab, stride);
                else copy_mem_avx2(dst_ptrs[0] + dst_off, slab, stride);
            }
            return;
        }
        const uint32_t size = uint32_t{1} << q;
        uint32_t step = 1u;
        bool use_f4 = false;
        choose_step(q, step, use_f4);
        if (q == step && !use_f4) {
            exec_leaf_fft_to_ptrs(dst_ptrs, dst_off, slab, q, shift, stride, out_lim, nt_store);
            return;
        }
        if (out_lim < size) {
            const uint32_t half = size >> 1;
            const uint32_t st = q - 1u;
            const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
            if (out_lim <= half) {
                for (uint32_t i = 0u; i < half; ++i) {
                    gf256_r2_fwd_lo_only_gfni(slab + static_cast<size_t>(i) * stride,
                                              slab + static_cast<size_t>(i + half) * stride,
                                              tw, stride);
                }
                fft_serial_to_ptrs_rec(dst_ptrs, dst_off, slab, q - 1u, shift, stride, out_lim,
                                       nt_store);
                return;
            }
            for (uint32_t i = 0u; i < half; ++i) {
                gf256_r2_fwd_gfni(slab + static_cast<size_t>(i) * stride,
                                  slab + static_cast<size_t>(i + half) * stride,
                                  tw, stride, pf_bytes, unroll);
            }
            fft_serial_to_ptrs_rec(dst_ptrs, dst_off, slab, q - 1u, shift, stride, half, nt_store);
            fft_serial_to_ptrs_rec(dst_ptrs + half, dst_off,
                                   slab + static_cast<size_t>(half) * stride, q - 1u,
                                   shift + half, stride, out_lim - half, nt_store);
            return;
        }
        exec_top_fft_step(slab, q, shift, stride, step, use_f4);
        if (q > step) {
            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            const uint32_t branches = uint32_t{1} << step;
            for (uint32_t b_idx = 0u; b_idx < branches; ++b_idx) {
                fft_serial_to_ptrs_rec(dst_ptrs + b_idx * sub_sz, dst_off,
                                       slab + static_cast<size_t>(b_idx * sub_sz) * stride, sub_q,
                                       shift + b_idx * sub_sz, stride, sub_sz, nt_store);
            }
            return;
        }
        // Fallback only for explicit StageRadix::Radix4_DecoupledF4 leaf.
        for (uint32_t i = 0u; i < out_lim; ++i) {
            if (dst_ptrs[i] != nullptr) {
                const uint8_t* src_row = slab + static_cast<size_t>(i) * stride;
                if (nt_store) store_mem_nt_avx2(dst_ptrs[i] + dst_off, src_row, stride);
                else copy_mem_avx2(dst_ptrs[i] + dst_off, src_row, stride);
            }
        }
    }

    // ========================================================================
    // Cooperative Multi-Thread / Intra-CCD FFT & IFFT
    // ========================================================================

    void par_stage_r2_fft(uint8_t* slab,
                          uint32_t size,
                          uint32_t shift,
                          uint32_t st,
                          size_t stride,
                          uint32_t out_lim,
                          uint32_t lt,
                          uint32_t ts,
                          SpinBarrier* bar) const noexcept {
        if (st >= 8u) return;
        const uint32_t half = uint32_t{1} << st;
        const uint32_t step = half << 1;
        const uint32_t active_end = std::min(size, ((out_lim + step - 1u) / step) * step);
        const uint32_t total_b = active_end >> 1;
        const uint32_t bb = (total_b * lt) / ts;
        const uint32_t be = (total_b * (lt + 1u)) / ts;
        for (uint32_t b_idx = bb; b_idx < be; ++b_idx) {
            const uint32_t grp = b_idx >> st;
            const uint32_t off = b_idx & (half - 1u);
            const uint32_t r = grp << (st + 1u);
            const uint8_t tw = stage_tw[st][(shift + r) >> (st + 1u)];
            uint8_t* px = slab + static_cast<size_t>(r + off) * stride;
            uint8_t* py = slab + static_cast<size_t>(r + off + half) * stride;
            if (r + half < out_lim) {
                gf256_r2_fwd_gfni(px, py, tw, stride, pf_bytes, unroll);
            } else {
                gf256_r2_fwd_lo_only_gfni(px, py, tw, stride);
            }
        }
        barrier_sync_r1(bar);
    }

    void par_stage_r2_ifft(uint8_t* slab,
                           uint32_t size,
                           uint32_t shift,
                           uint32_t st,
                           size_t stride,
                           uint32_t in_lim,
                           uint32_t lt,
                           uint32_t ts,
                           SpinBarrier* bar) const noexcept {
        if (st >= 8u) return;
        const uint32_t half = uint32_t{1} << st;
        const uint32_t step = half << 1;
        const uint32_t active_end = std::min(size, ((in_lim + step - 1u) / step) * step);
        const uint32_t total_b = active_end >> 1;
        const uint32_t bb = (total_b * lt) / ts;
        const uint32_t be = (total_b * (lt + 1u)) / ts;
        for (uint32_t b_idx = bb; b_idx < be; ++b_idx) {
            const uint32_t grp = b_idx >> st;
            const uint32_t off = b_idx & (half - 1u);
            const uint32_t r = grp << (st + 1u);
            const uint8_t tw = stage_tw[st][(shift + r) >> (st + 1u)];
            uint8_t* px = slab + static_cast<size_t>(r + off) * stride;
            uint8_t* py = slab + static_cast<size_t>(r + off + half) * stride;
            if (r + half < in_lim) {
                gf256_r2_inv_gfni(px, py, tw, stride, pf_bytes, unroll);
            } else {
                gf256_r2_inv_zero_hi_gfni(px, py, tw, stride);
            }
        }
        barrier_sync_r1(bar);
    }

    void par_stage_r8(uint8_t* slab,
                      uint32_t size,
                      uint32_t shift,
                      uint32_t st_lo,
                      size_t stride,
                      bool forward,
                      uint32_t lt,
                      uint32_t ts,
                      SpinBarrier* bar) const noexcept {
        if (st_lo >= 6u) return;
        const uint32_t eighth = uint32_t{1} << st_lo;
        const uint32_t total_g = size >> 3;
        const uint32_t gb = (total_g * lt) / ts;
        const uint32_t ge = (total_g * (lt + 1u)) / ts;
        for (uint32_t g = gb; g < ge; ++g) {
            const uint32_t grp = g >> st_lo;
            const uint32_t off = g & (eighth - 1u);
            const uint32_t r = grp << (st_lo + 3u);
            const uint32_t base_s = shift + r;
            const uint8_t tw7[7] = {
                stage_tw[st_lo + 2u][base_s >> (st_lo + 3u)],
                stage_tw[st_lo + 1u][base_s >> (st_lo + 2u)],
                stage_tw[st_lo + 1u][(base_s + 4u * eighth) >> (st_lo + 2u)],
                stage_tw[st_lo][base_s >> (st_lo + 1u)],
                stage_tw[st_lo][(base_s + 2u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(base_s + 4u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(base_s + 6u * eighth) >> (st_lo + 1u)],
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            uint8_t* base = slab + static_cast<size_t>(r + off) * stride;
            if (forward) gf256_r8_fwd_gfni(base, row_step, tw7, stride);
            else gf256_r8_inv_gfni(base, row_step, tw7, stride);
        }
        barrier_sync_r1(bar);
    }

    void par_stage_r4(uint8_t* slab,
                      uint32_t size,
                      uint32_t shift,
                      uint32_t st_lo,
                      size_t stride,
                      bool forward,
                      bool use_f4,
                      uint32_t lt,
                      uint32_t ts,
                      SpinBarrier* bar) const noexcept {
        if (st_lo >= 7u) return;
        const uint32_t quarter = uint32_t{1} << st_lo;
        const uint32_t total_g = size >> 2;
        const uint32_t gb = (total_g * lt) / ts;
        const uint32_t ge = (total_g * (lt + 1u)) / ts;
        const uint8_t om = f4_omega[st_lo];
        uint32_t last_grp = UINT32_MAX;
        GF256DecoupledF4Prepared f4_prep{};
        for (uint32_t g = gb; g < ge; ++g) {
            const uint32_t grp = g >> st_lo;
            const uint32_t off = g & (quarter - 1u);
            const uint32_t r = grp << (st_lo + 2u);
            const uint32_t base_s = shift + r;
            uint8_t* p0 = slab + static_cast<size_t>(r + off) * stride;
            uint8_t* p1 = slab + static_cast<size_t>(r + off + quarter) * stride;
            uint8_t* p2 = slab + static_cast<size_t>(r + off + 2u * quarter) * stride;
            uint8_t* p3 = slab + static_cast<size_t>(r + off + 3u * quarter) * stride;
            if (use_f4) {
                if (grp != last_grp) {
                    const uint8_t mu0 = stage_tw[st_lo][base_s >> (st_lo + 1u)];
                    f4_prep = prepare_gf256_decoupled_f4(mu0, om);
                    last_grp = grp;
                }
                if (forward) gf256_r4_decoupled_f4_fwd_prepared(p0, p1, p2, p3, f4_prep, stride);
                else gf256_r4_decoupled_f4_inv_prepared(p0, p1, p2, p3, f4_prep, stride);
            } else {
                const uint8_t tw02 = stage_tw[st_lo + 1u][base_s >> (st_lo + 2u)];
                const uint8_t tw01 = stage_tw[st_lo][base_s >> (st_lo + 1u)];
                const uint8_t tw23 = stage_tw[st_lo][(base_s + 2u * quarter) >> (st_lo + 1u)];
                if (forward) gf256_r4_cantor_fwd_gfni(p0, p1, p2, p3, tw02, tw01, tw23, stride);
                else gf256_r4_cantor_inv_gfni(p0, p1, p2, p3, tw02, tw01, tw23, stride);
            }
        }
        barrier_sync_r1(bar);
    }

    void fft_slab(uint8_t* slab,
                  uint32_t size,
                  uint32_t shift,
                  size_t stride,
                  uint32_t out_lim,
                  uint32_t lt,
                  uint32_t ts,
                  SpinBarrier* bar) const noexcept {
        if (size <= 1u || out_lim == 0) return;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            fft_serial_rec(slab, q, shift, stride, out_lim);
            return;
        }

        const bool pow2_ts = (ts & (ts - 1u)) == 0;
        if (pow2_ts && size >= ts) {
            const uint32_t p = log2_pow2_u32(ts);
            const uint32_t sub_q = q - p;
            const uint32_t sub_sz = size >> p;
            if (out_lim < size) {
                for (uint32_t s = 0; s < p; ++s) {
                    par_stage_r2_fft(slab, size, shift, q - 1u - s, stride, out_lim, lt, ts, bar);
                }
            } else {
                uint32_t cur_q = q;
                while (cur_q > sub_q) {
                    const uint32_t rem = cur_q - sub_q;
                    const StageRadix sr = stage_radices[cur_q - 1u];
                    if (rem >= 3u && sr == StageRadix::Radix8) {
                        par_stage_r8(slab, size, shift, cur_q - 3u, stride, true, lt, ts, bar);
                        cur_q -= 3u;
                    } else if (rem >= 2u && sr == StageRadix::Radix4_DecoupledF4) {
                        if (f4_omega[cur_q - 2u] != 0) {
                            par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, true, lt, ts, bar);
                            cur_q -= 2u;
                        } else if (rem >= 3u && f4_omega[cur_q - 3u] != 0) {
                            par_stage_r2_fft(slab, size, shift, cur_q - 1u, stride, size, lt, ts, bar);
                            cur_q -= 1u;
                        } else {
                            par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, false, lt, ts, bar);
                            cur_q -= 2u;
                        }
                    } else if (rem >= 2u &&
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8)) {
                        par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, false, lt, ts, bar);
                        cur_q -= 2u;
                    } else {
                        par_stage_r2_fft(slab, size, shift, cur_q - 1u, stride, size, lt, ts, bar);
                        cur_q -= 1u;
                    }
                }
            }
            const uint32_t my_off = lt * sub_sz;
            if (my_off < out_lim) {
                const uint32_t my_lim = std::min(sub_sz, out_lim - my_off);
                fft_serial_rec(slab + static_cast<size_t>(my_off) * stride,
                               sub_q, shift + my_off, stride, my_lim);
            }
            barrier_sync_r1(bar);
            return;
        }

        // General team size (e.g. 96T or size < ts): cooperative stage-by-stage pass.
        for (uint32_t s = 0; s < q; ++s) {
            par_stage_r2_fft(slab, size, shift, q - 1u - s, stride, out_lim, lt, ts, bar);
        }
    }

    void ifft_slab(uint8_t* slab,
                   uint32_t size,
                   uint32_t shift,
                   size_t stride,
                   uint32_t in_lim,
                   uint32_t lt,
                   uint32_t ts,
                   SpinBarrier* bar) const noexcept {
        if (size <= 1u || in_lim == 0) return;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            ifft_serial_rec(slab, q, shift, stride, in_lim);
            return;
        }

        const bool pow2_ts = (ts & (ts - 1u)) == 0;
        if (pow2_ts && size >= ts) {
            const uint32_t p = log2_pow2_u32(ts);
            const uint32_t sub_q = q - p;
            const uint32_t sub_sz = size >> p;
            const uint32_t my_off = lt * sub_sz;
            if (my_off < in_lim) {
                const uint32_t my_lim = std::min(sub_sz, in_lim - my_off);
                ifft_serial_rec(slab + static_cast<size_t>(my_off) * stride,
                                sub_q, shift + my_off, stride, my_lim);
            }
            barrier_sync_r1(bar);

            if (in_lim < size) {
                for (uint32_t st = sub_q; st < q; ++st) {
                    par_stage_r2_ifft(slab, size, shift, st, stride, in_lim, lt, ts, bar);
                }
            } else {
                uint32_t st = sub_q;
                while (st < q) {
                    const uint32_t rem = q - st;
                    const StageRadix sr = stage_radices[st];
                    if (rem >= 3u && sr == StageRadix::Radix8) {
                        par_stage_r8(slab, size, shift, st, stride, false, lt, ts, bar);
                        st += 3u;
                    } else if (rem >= 2u && sr == StageRadix::Radix4_DecoupledF4) {
                        if (f4_omega[st] != 0) {
                            par_stage_r4(slab, size, shift, st, stride, false, true, lt, ts, bar);
                            st += 2u;
                        } else if (rem >= 3u && f4_omega[st + 1u] != 0) {
                            par_stage_r2_ifft(slab, size, shift, st, stride, size, lt, ts, bar);
                            st += 1u;
                        } else {
                            par_stage_r4(slab, size, shift, st, stride, false, false, lt, ts, bar);
                            st += 2u;
                        }
                    } else if (rem >= 2u &&
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8)) {
                        par_stage_r4(slab, size, shift, st, stride, false, false, lt, ts, bar);
                        st += 2u;
                    } else {
                        par_stage_r2_ifft(slab, size, shift, st, stride, size, lt, ts, bar);
                        st += 1u;
                    }
                }
            }
            return;
        }

        for (uint32_t st = 0; st < q; ++st) {
            par_stage_r2_ifft(slab, size, shift, st, stride, in_lim, lt, ts, bar);
        }
    }

    // Out-of-place FFT reading immutable `src` into `dst` (fuses top stage on 1T pass).
    void fft_slab_from_src(uint8_t* dst,
                           const uint8_t* src,
                           uint32_t size,
                           uint32_t shift,
                           size_t stride,
                           uint32_t out_lim,
                           uint32_t lt,
                           uint32_t ts,
                           SpinBarrier* bar) const noexcept {
        if (size == 0u || out_lim == 0u) return;
        if (size == 1u) {
            if (lt == 0u) copy_mem_avx2(dst, src, stride);
            if (ts > 1u) barrier_sync_r1(bar);
            return;
        }
        if (ts <= 1u || !bar) {
            const uint32_t q = log2_pow2_u32(size);
            if (out_lim < size) {
                const uint32_t half = size >> 1;
                const uint32_t st = q - 1u;
                const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
                if (out_lim <= half) {
                    for (uint32_t i = 0u; i < half; ++i) {
                        gf256_r2_fwd_lo_only_oop_gfni(dst + static_cast<size_t>(i) * stride,
                                                      src + static_cast<size_t>(i) * stride,
                                                      src + static_cast<size_t>(i + half) * stride,
                                                      tw, stride);
                    }
                    fft_serial_rec(dst, q - 1u, shift, stride, out_lim);
                    return;
                }
                for (uint32_t i = 0u; i < half; ++i) {
                    gf256_r2_fwd_oop_gfni(dst + static_cast<size_t>(i) * stride,
                                          dst + static_cast<size_t>(i + half) * stride,
                                          src + static_cast<size_t>(i) * stride,
                                          src + static_cast<size_t>(i + half) * stride,
                                          tw, stride);
                }
                fft_serial_rec(dst, q - 1u, shift, stride, half);
                fft_serial_rec(dst + static_cast<size_t>(half) * stride, q - 1u, shift + half, stride,
                               out_lim - half);
                return;
            }
            uint32_t step = 1u;
            bool use_f4 = false;
            choose_step(q, step, use_f4);
            if (!use_f4) {
                exec_top_fft_step_oop(dst, src, q, shift, stride, step);
                if (q > step) {
                    const uint32_t sub_q = q - step;
                    const uint32_t sub_sz = uint32_t{1} << sub_q;
                    const uint32_t branches = uint32_t{1} << step;
                    for (uint32_t b_idx = 0u; b_idx < branches; ++b_idx) {
                        fft_serial_rec(dst + static_cast<size_t>(b_idx * sub_sz) * stride, sub_q,
                                       shift + b_idx * sub_sz, stride, sub_sz);
                    }
                }
                return;
            }
        }
        for (uint32_t i = lt; i < size; i += ts) {
            copy_mem_avx2(dst + static_cast<size_t>(i) * stride,
                          src + static_cast<size_t>(i) * stride, stride);
        }
        if (ts > 1u) barrier_sync_r1(bar);
        fft_slab(dst, size, shift, stride, out_lim, lt, ts, bar);
    }

    // Fused ingress IFFT: reads directly from src_ptrs[0..in_lim-1] (+ src_off) into dst slab (!has_gl8_conj).
    void ifft_slab_from_ptrs(uint8_t* dst,
                             const uint8_t* const* src_ptrs,
                             size_t src_off,
                             uint32_t size,
                             uint32_t shift,
                             size_t stride,
                             uint32_t in_lim,
                             uint32_t lt,
                             uint32_t ts,
                             SpinBarrier* bar) const noexcept {
        if (size == 0u) return;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            ifft_serial_from_ptrs_rec(dst, src_ptrs, src_off, q, shift, stride, in_lim);
            return;
        }
        if (in_lim == 0u) {
            for (uint32_t i = lt; i < size; i += ts) {
                std::memset(dst + static_cast<size_t>(i) * stride, 0, stride);
            }
            barrier_sync_r1(bar);
            return;
        }
        const bool pow2_ts = (ts & (ts - 1u)) == 0u;
        if (pow2_ts && size >= ts) {
            const uint32_t p = log2_pow2_u32(ts);
            const uint32_t sub_q = q - p;
            const uint32_t sub_sz = size >> p;
            const uint32_t my_off = lt * sub_sz;
            if (my_off < in_lim) {
                const uint32_t my_lim = std::min(sub_sz, in_lim - my_off);
                ifft_serial_from_ptrs_rec(dst + static_cast<size_t>(my_off) * stride,
                                          src_ptrs + my_off, src_off, sub_q, shift + my_off, stride,
                                          my_lim);
            }
            barrier_sync_r1(bar);

            if (in_lim < size) {
                for (uint32_t st = sub_q; st < q; ++st) {
                    par_stage_r2_ifft(dst, size, shift, st, stride, in_lim, lt, ts, bar);
                }
            } else {
                uint32_t st = sub_q;
                while (st < q) {
                    const uint32_t rem = q - st;
                    const StageRadix sr = stage_radices[st];
                    if (rem >= 3u && sr == StageRadix::Radix8) {
                        par_stage_r8(dst, size, shift, st, stride, false, lt, ts, bar);
                        st += 3u;
                    } else if (rem >= 2u && sr == StageRadix::Radix4_DecoupledF4) {
                        if (f4_omega[st] != 0) {
                            par_stage_r4(dst, size, shift, st, stride, false, true, lt, ts, bar);
                            st += 2u;
                        } else if (rem >= 3u && f4_omega[st + 1u] != 0) {
                            par_stage_r2_ifft(dst, size, shift, st, stride, size, lt, ts, bar);
                            st += 1u;
                        } else {
                            par_stage_r4(dst, size, shift, st, stride, false, false, lt, ts, bar);
                            st += 2u;
                        }
                    } else if (rem >= 2u &&
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8)) {
                        par_stage_r4(dst, size, shift, st, stride, false, false, lt, ts, bar);
                        st += 2u;
                    } else {
                        par_stage_r2_ifft(dst, size, shift, st, stride, size, lt, ts, bar);
                        st += 1u;
                    }
                }
            }
            return;
        }
        for (uint32_t i = lt; i < size; i += ts) {
            if (i < in_lim && src_ptrs[i] != nullptr) {
                copy_mem_avx2(dst + static_cast<size_t>(i) * stride, src_ptrs[i] + src_off, stride);
            } else {
                std::memset(dst + static_cast<size_t>(i) * stride, 0, stride);
            }
        }
        barrier_sync_r1(bar);
        ifft_slab(dst, size, shift, stride, in_lim, lt, ts, bar);
    }

    // Fused ingress + XOR-accumulate IFFT: acc ^= IFFT(src_ptrs[0..in_lim-1]) (!has_gl8_conj).
    void ifft_slab_from_ptrs_xor_acc(uint8_t* acc,
                                     uint8_t* tmp,
                                     const uint8_t* const* src_ptrs,
                                     size_t src_off,
                                     uint32_t size,
                                     uint32_t shift,
                                     size_t stride,
                                     uint32_t in_lim,
                                     uint32_t lt,
                                     uint32_t ts,
                                     SpinBarrier* bar) const noexcept {
        if (size == 0u || in_lim == 0u) return;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            ifft_serial_from_ptrs_xor_acc(acc, tmp, src_ptrs, src_off, q, shift, stride, in_lim);
            return;
        }
        ifft_slab_from_ptrs(tmp, src_ptrs, src_off, size, shift, stride, in_lim, lt, ts, bar);
        for (uint32_t i = lt; i < size; i += ts) {
            xor_mem_avx2(acc + static_cast<size_t>(i) * stride,
                         tmp + static_cast<size_t>(i) * stride, stride);
        }
        barrier_sync_r1(bar);
    }

    // Fused egress FFT: evaluates slab and writes final stage directly to non-null dst_ptrs (!has_gl8_conj).
    void fft_slab_to_ptrs(uint8_t* const* dst_ptrs,
                          size_t dst_off,
                          uint8_t* slab,
                          uint32_t size,
                          uint32_t shift,
                          size_t stride,
                          uint32_t out_lim,
                          bool nt_store,
                          uint32_t lt,
                          uint32_t ts,
                          SpinBarrier* bar) const noexcept {
        if (size == 0u || out_lim == 0u) return;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            fft_serial_to_ptrs_rec(dst_ptrs, dst_off, slab, q, shift, stride, out_lim, nt_store);
            return;
        }
        const bool pow2_ts = (ts & (ts - 1u)) == 0u;
        if (pow2_ts && size >= ts) {
            const uint32_t p = log2_pow2_u32(ts);
            const uint32_t sub_q = q - p;
            const uint32_t sub_sz = size >> p;
            if (out_lim < size) {
                for (uint32_t s = 0u; s < p; ++s) {
                    par_stage_r2_fft(slab, size, shift, q - 1u - s, stride, out_lim, lt, ts, bar);
                }
            } else {
                uint32_t cur_q = q;
                while (cur_q > sub_q) {
                    const uint32_t rem = cur_q - sub_q;
                    const StageRadix sr = stage_radices[cur_q - 1u];
                    if (rem >= 3u && sr == StageRadix::Radix8) {
                        par_stage_r8(slab, size, shift, cur_q - 3u, stride, true, lt, ts, bar);
                        cur_q -= 3u;
                    } else if (rem >= 2u && sr == StageRadix::Radix4_DecoupledF4) {
                        if (f4_omega[cur_q - 2u] != 0) {
                            par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, true, lt, ts, bar);
                            cur_q -= 2u;
                        } else if (rem >= 3u && f4_omega[cur_q - 3u] != 0) {
                            par_stage_r2_fft(slab, size, shift, cur_q - 1u, stride, size, lt, ts, bar);
                            cur_q -= 1u;
                        } else {
                            par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, false, lt, ts, bar);
                            cur_q -= 2u;
                        }
                    } else if (rem >= 2u &&
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8)) {
                        par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, false, lt, ts, bar);
                        cur_q -= 2u;
                    } else {
                        par_stage_r2_fft(slab, size, shift, cur_q - 1u, stride, size, lt, ts, bar);
                        cur_q -= 1u;
                    }
                }
            }
            const uint32_t my_off = lt * sub_sz;
            if (my_off < out_lim) {
                const uint32_t my_lim = std::min(sub_sz, out_lim - my_off);
                fft_serial_to_ptrs_rec(dst_ptrs + my_off, dst_off,
                                       slab + static_cast<size_t>(my_off) * stride, sub_q,
                                       shift + my_off, stride, my_lim, nt_store);
            }
            barrier_sync_r1(bar);
            return;
        }
        fft_slab(slab, size, shift, stride, out_lim, lt, ts, bar);
        for (uint32_t i = lt; i < out_lim; i += ts) {
            if (dst_ptrs[i] != nullptr) {
                const uint8_t* src_row = slab + static_cast<size_t>(i) * stride;
                if (nt_store) store_mem_nt_avx2(dst_ptrs[i] + dst_off, src_row, stride);
                else copy_mem_avx2(dst_ptrs[i] + dst_off, src_row, stride);
            }
        }
        barrier_sync_r1(bar);
    }

    // Fused out-of-place egress FFT keeping `src` immutable (!has_gl8_conj).
    // For single-pass sizes (P <= 8), reads `src` directly into `dst_ptrs` without touching `scratch`!
    void fft_slab_from_src_to_ptrs(uint8_t* const* dst_ptrs,
                                   size_t dst_off,
                                   uint8_t* scratch,
                                   const uint8_t* src,
                                   uint32_t size,
                                   uint32_t shift,
                                   size_t stride,
                                   uint32_t out_lim,
                                   bool nt_store,
                                   uint32_t lt,
                                   uint32_t ts,
                                   SpinBarrier* bar) const noexcept {
        if (size == 0u || out_lim == 0u) return;
        if (size == 1u) {
            if (lt == 0u && dst_ptrs[0] != nullptr) {
                if (nt_store) store_mem_nt_avx2(dst_ptrs[0] + dst_off, src, stride);
                else copy_mem_avx2(dst_ptrs[0] + dst_off, src, stride);
            }
            if (ts > 1u) barrier_sync_r1(bar);
            return;
        }
        if (ts <= 1u || !bar) {
            const uint32_t q = log2_pow2_u32(size);
            uint32_t step = 1u;
            bool use_f4 = false;
            choose_step(q, step, use_f4);
            if (q == step && !use_f4) {
                exec_leaf_fft_to_ptrs(dst_ptrs, dst_off, src, q, shift, stride, out_lim, nt_store);
                return;
            }
            if (out_lim < size) {
                const uint32_t half = size >> 1;
                const uint32_t st = q - 1u;
                const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
                if (out_lim <= half) {
                    for (uint32_t i = 0u; i < half; ++i) {
                        gf256_r2_fwd_lo_only_oop_gfni(scratch + static_cast<size_t>(i) * stride,
                                                      src + static_cast<size_t>(i) * stride,
                                                      src + static_cast<size_t>(i + half) * stride,
                                                      tw, stride);
                    }
                    fft_serial_to_ptrs_rec(dst_ptrs, dst_off, scratch, q - 1u, shift, stride,
                                           out_lim, nt_store);
                    return;
                }
                for (uint32_t i = 0u; i < half; ++i) {
                    gf256_r2_fwd_oop_gfni(scratch + static_cast<size_t>(i) * stride,
                                          scratch + static_cast<size_t>(i + half) * stride,
                                          src + static_cast<size_t>(i) * stride,
                                          src + static_cast<size_t>(i + half) * stride,
                                          tw, stride);
                }
                fft_serial_to_ptrs_rec(dst_ptrs, dst_off, scratch, q - 1u, shift, stride, half,
                                       nt_store);
                fft_serial_to_ptrs_rec(dst_ptrs + half, dst_off,
                                       scratch + static_cast<size_t>(half) * stride, q - 1u,
                                       shift + half, stride, out_lim - half, nt_store);
                return;
            }
            if (!use_f4) {
                exec_top_fft_step_oop(scratch, src, q, shift, stride, step);
                const uint32_t sub_q = q - step;
                const uint32_t sub_sz = uint32_t{1} << sub_q;
                const uint32_t branches = uint32_t{1} << step;
                for (uint32_t b_idx = 0u; b_idx < branches; ++b_idx) {
                    fft_serial_to_ptrs_rec(dst_ptrs + b_idx * sub_sz, dst_off,
                                           scratch + static_cast<size_t>(b_idx * sub_sz) * stride,
                                           sub_q, shift + b_idx * sub_sz, stride, sub_sz, nt_store);
                }
                return;
            }
        }
        for (uint32_t i = lt; i < size; i += ts) {
            copy_mem_avx2(scratch + static_cast<size_t>(i) * stride,
                          src + static_cast<size_t>(i) * stride, stride);
        }
        if (ts > 1u) barrier_sync_r1(bar);
        fft_slab_to_ptrs(dst_ptrs, dst_off, scratch, size, shift, stride, out_lim, nt_store, lt,
                         ts, bar);
    }

    // ========================================================================
    // Zero-Allocation Decode Metadata Prefix & Adaptive 4-Strategy Dispatcher
    // ========================================================================

    struct ErasedItem {
        uint16_t index;  // local row inside block [0..block-1]
        uint16_t slot;   // shard slot [0..N-1], or UINT16_MAX for punctured LowRate B0 slot
        uint8_t scale;
        uint8_t pad[3];
    };

    struct HighBlockMeta {
        uint32_t off;
        uint32_t surv_in_lim;
        uint32_t erased_out_lim;
        uint32_t item_begin;
        uint32_t item_count;
    };

    struct LowParBlockMeta {
        uint32_t off;
        uint32_t in_lim;
        uint32_t erased_out_lim;
        uint32_t item_begin;
        uint32_t item_count;
        uint8_t factor;
        uint8_t pad[3];
    };

    // Stage-3 #6B: Sparse-Block Mask-Guided Recursive Subtree-Skipping FFT (`tw ^ 1` Right-Only).
    static inline bool use_sparse_block_fft(uint32_t m,
                                            uint32_t T,
                                            uint32_t ts,
                                            SpinBarrier* bar) noexcept {
        return (ts <= 1u || !bar) && m > 0u && T >= 2u && (m * 4u <= T);
    }

    template <typename LeafFn>
    void fft_sparse_rec(uint8_t* slab,
                        uint32_t q,
                        uint32_t shift,
                        size_t stride,
                        uint32_t local_base,
                        const ErasedItem* targets,
                        uint32_t tb,
                        uint32_t te,
                        LeafFn&& leaf_fn) const noexcept {
        if (tb >= te) return;
        if (q == 0u) {
            leaf_fn(tb, slab);
            return;
        }
        if (q > 8u) return;
        const uint32_t size = uint32_t{1} << q;
        const uint32_t half = size >> 1;
        const uint32_t mid = local_base + half;
        uint32_t tm = tb;
        while (tm < te && targets[tm].index < mid) ++tm;
        const bool has_lo = (tm > tb);
        const bool has_hi = (tm < te);
        const uint32_t st = q - 1u;
        const uint8_t tw = stage_tw[st][shift >> q];

        if (has_lo && !has_hi) {
            for (uint32_t i = 0u; i < half; ++i) {
                gf256_r2_fwd_lo_only_gfni(slab + static_cast<size_t>(i) * stride,
                                          slab + static_cast<size_t>(i + half) * stride,
                                          tw, stride);
            }
            fft_sparse_rec(slab, q - 1u, shift, stride, local_base, targets, tb, tm, leaf_fn);
            return;
        }
        if (!has_lo && has_hi) {
            // Right-only pruning: y' = x ^ (tw ^ 1) * y compacted contiguously into slab[0..half-1]!
            const uint8_t tw1 = static_cast<uint8_t>(tw ^ 1u);
            if (tw1 != 0u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    gf256_r2_fwd_lo_only_gfni(slab + static_cast<size_t>(i) * stride,
                                              slab + static_cast<size_t>(i + half) * stride,
                                              tw1, stride);
                }
            }
            fft_sparse_rec(slab, q - 1u, shift + half, stride, mid, targets, tm, te, leaf_fn);
            return;
        }
        if ((te - tb) * 4u >= size) {
            const uint32_t lim = static_cast<uint32_t>(targets[te - 1u].index - local_base) + 1u;
            fft_serial_rec(slab, q, shift, stride, lim);
            for (uint32_t idx = tb; idx < te; ++idx) {
                const uint32_t phys = static_cast<uint32_t>(targets[idx].index - local_base);
                leaf_fn(idx, slab + static_cast<size_t>(phys) * stride);
            }
            return;
        }
        for (uint32_t i = 0u; i < half; ++i) {
            gf256_r2_fwd_gfni(slab + static_cast<size_t>(i) * stride,
                              slab + static_cast<size_t>(i + half) * stride,
                              tw, stride, pf_bytes, unroll);
        }
        fft_sparse_rec(slab, q - 1u, shift, stride, local_base, targets, tb, tm, leaf_fn);
        fft_sparse_rec(slab + static_cast<size_t>(half) * stride, q - 1u, shift + half, stride,
                       mid, targets, tm, te, leaf_fn);
    }

    // Out-of-place sparse top stage keeping `src` (`z_coeffs`) completely immutable!
    template <typename LeafFn>
    void fft_sparse_from_src(uint8_t* dst,
                             const uint8_t* src,
                             uint32_t q,
                             uint32_t shift,
                             size_t stride,
                             const ErasedItem* targets,
                             uint32_t count,
                             LeafFn&& leaf_fn) const noexcept {
        if (count == 0u) return;
        if (q == 0u) {
            copy_mem_avx2(dst, src, stride);
            leaf_fn(0u, dst);
            return;
        }
        if (q > 8u) return;
        const uint32_t size = uint32_t{1} << q;
        const uint32_t half = size >> 1;
        uint32_t tm = 0u;
        while (tm < count && targets[tm].index < half) ++tm;
        const bool has_lo = (tm > 0u);
        const bool has_hi = (tm < count);
        const uint32_t st = q - 1u;
        const uint8_t tw = stage_tw[st][shift >> q];

        if (has_lo && !has_hi) {
            for (uint32_t i = 0u; i < half; ++i) {
                gf256_r2_fwd_lo_only_oop_gfni(dst + static_cast<size_t>(i) * stride,
                                              src + static_cast<size_t>(i) * stride,
                                              src + static_cast<size_t>(i + half) * stride,
                                              tw, stride);
            }
            fft_sparse_rec(dst, q - 1u, shift, stride, 0u, targets, 0u, tm, leaf_fn);
            return;
        }
        if (!has_lo && has_hi) {
            const uint8_t tw1 = static_cast<uint8_t>(tw ^ 1u);
            for (uint32_t i = 0u; i < half; ++i) {
                gf256_r2_fwd_lo_only_oop_gfni(dst + static_cast<size_t>(i) * stride,
                                              src + static_cast<size_t>(i) * stride,
                                              src + static_cast<size_t>(i + half) * stride,
                                              tw1, stride);
            }
            fft_sparse_rec(dst, q - 1u, shift + half, stride, half, targets, tm, count, leaf_fn);
            return;
        }
        for (uint32_t i = 0u; i < half; ++i) {
            gf256_r2_fwd_oop_gfni(dst + static_cast<size_t>(i) * stride,
                                  dst + static_cast<size_t>(i + half) * stride,
                                  src + static_cast<size_t>(i) * stride,
                                  src + static_cast<size_t>(i + half) * stride,
                                  tw, stride);
        }
        fft_sparse_rec(dst, q - 1u, shift, stride, 0u, targets, 0u, tm, leaf_fn);
        fft_sparse_rec(dst + static_cast<size_t>(half) * stride, q - 1u, shift + half, stride,
                       half, targets, tm, count, leaf_fn);
    }

    size_t metadata_scratch_bytes() const noexcept {
        if (M == 0 || (profile == Regime1Profile::HighRate && M == 1u)) return 0;
        const size_t b_mask = align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        const size_t b_logs = align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        size_t alg_meta = 0u;
        if (profile == Regime1Profile::HighRate) {
            const uint32_t T = block;
            const uint32_t num_blocks = n_par / T;
            alg_meta = b_mask + b_logs +
                       align64(static_cast<size_t>(T) * sizeof(uint8_t)) +
                       align64(static_cast<size_t>(num_blocks) * sizeof(HighBlockMeta)) +
                       align64(static_cast<size_t>(M) * sizeof(ErasedItem)) +
                       align64(static_cast<size_t>(T) * sizeof(ErasedItem));
        } else if (profile == Regime1Profile::LowRate) {
            const uint32_t P = block;
            const uint32_t num_blocks = n_par / P;
            alg_meta = b_mask + b_logs +
                       align64(static_cast<size_t>(n_par) * sizeof(uint8_t)) +
                       align64(static_cast<size_t>(K) * sizeof(ErasedItem)) +
                       align64(static_cast<size_t>(P) * sizeof(ErasedItem)) +
                       align64(static_cast<size_t>(num_blocks) * sizeof(LowParBlockMeta)) +
                       align64(static_cast<size_t>(M) * sizeof(ErasedItem));
        } else {
            // MidRateFull
            alg_meta = b_mask + b_logs +
                       align64(static_cast<size_t>(N) * sizeof(uint8_t)) +
                       align64(static_cast<size_t>(M) * sizeof(ErasedItem));
        }
        // Stage-3 #6A: explicit zero-alloc scratch for Wider Barycentric (log_D[K], surv_slots[K], log_N[kMaxBaryE]).
        const size_t bary_meta = align64(static_cast<size_t>(K) * sizeof(uint8_t)) +
                                 align64(static_cast<size_t>(K) * sizeof(uint16_t)) +
                                 align64(static_cast<size_t>(kMaxBaryE) * sizeof(uint8_t));
        return std::max(alg_meta, bary_meta);
    }

    size_t slab_rows() const noexcept {
        if (M == 0 || (profile == Regime1Profile::HighRate && M == 1u)) return 0;
        return (profile == Regime1Profile::MidRateFull) ? static_cast<size_t>(n_par)
                                                        : static_cast<size_t>(2u * block);
    }

    size_t slab_bytes_for_tile(size_t tile) const noexcept {
        return slab_rows() * tile;
    }

    size_t effective_tile_bytes_for(size_t shard_bytes,
                                    ParallelStrategy strat,
                                    uint32_t nt,
                                    uint32_t ccds,
                                    uint32_t max_t_per_ccd_override = 0u) const noexcept {
        if (shard_bytes == 0) return 0;
        size_t cap = std::min(shard_bytes, static_cast<size_t>(chunk_bytes));
        if (strat == ParallelStrategy::ShardChunkParallel && nt > 1u) {
            const size_t per_t = (shard_bytes / nt) & ~size_t(63u);
            cap = std::min(cap, std::max<size_t>(64u, per_t));
        } else if (strat == ParallelStrategy::Hybrid2DCCD && nt > 1u) {
            const uint32_t eff_ccds = std::max<uint32_t>(1u, std::min<uint32_t>(nt, ccds));
            const size_t per_ccd = (shard_bytes / eff_ccds) & ~size_t(63u);
            cap = std::min(cap, std::max<size_t>(64u, per_ccd));
        }
        // Stage-3 #2A + L3-budget defense: private-L2 slab cap (5/8 L2) PLUS per-CCD L3 cap
        // (5/8 L3 / max_threads_on_ccd) for ShardChunkParallel on dense or unbalanced CCDs!
        const size_t rows = slab_rows();
        if (rows > 0u && (strat == ParallelStrategy::SingleThread ||
                          strat == ParallelStrategy::ShardChunkParallel)) {
            const size_t l2_target = (hw_l2_bytes / 8u) * 5u;
            size_t l2_cap = (l2_target / rows) & ~size_t(63u);
            if (l2_cap < 64u) l2_cap = 64u;
            if (cap > l2_cap) cap = l2_cap;
            if (strat == ParallelStrategy::ShardChunkParallel && nt > 1u) {
                const uint32_t eff_ccds = std::max<uint32_t>(1u, std::min<uint32_t>(nt, ccds));
                const size_t bal_t_per_ccd = (static_cast<size_t>(nt) + eff_ccds - 1u) / eff_ccds;
                const size_t t_per_ccd =
                    std::max<size_t>(bal_t_per_ccd, static_cast<size_t>(max_t_per_ccd_override));
                const size_t l3_budget = (hw_l3_bytes_per_ccd / 8u) * 5u;
                size_t l3_cap = ((l3_budget / t_per_ccd) / rows) & ~size_t(63u);
                if (l3_cap < 64u) l3_cap = 64u;
                if (cap > l3_cap) cap = l3_cap;
            }
        }
        return std::min(shard_bytes, clamp_tile_bytes(cap));
    }

    size_t required_workspace_bytes(size_t shard_bytes) const noexcept {
        if (M == 0 || shard_bytes == 0) return 0;
        if (profile == Regime1Profile::HighRate && M == 1u) return 0;
        const uint32_t hw_ccds = hw_num_ccds;
        const size_t meta = metadata_scratch_bytes();
        const size_t tile = effective_tile_bytes_for(shard_bytes, strategy, num_threads_hint, hw_ccds);
        size_t sb = 0u;
        if (!checked_mul_sz(slab_rows(), tile, sb)) return kWorkspaceOverflow;
        const size_t num_tiles = ceil_div_sz(shard_bytes, tile);
        size_t slabs = 1;
        if (strategy == ParallelStrategy::ShardChunkParallel) {
            slabs = std::min<size_t>(num_tiles, num_threads_hint);
        } else if (strategy == ParallelStrategy::Hybrid2DCCD) {
            const uint32_t ccds = std::max<uint32_t>(1u, std::min<uint32_t>(num_threads_hint, hw_ccds));
            slabs = (num_tiles <= 1u) ? 1u : std::min<size_t>(num_tiles, ccds);
        }
        size_t slabs_bytes = 0u;
        size_t total = 0u;
        if (!checked_mul_sz(slabs, sb, slabs_bytes) ||
            !checked_add_sz(meta, slabs_bytes, total)) {
            return kWorkspaceOverflow;
        }
        return total;
    }

    size_t fit_tile_to_budget(size_t shard_bytes,
                              size_t desired_tile,
                              size_t max_slabs,
                              size_t avail) const noexcept {
        const size_t rows = slab_rows();
        const size_t max_total_tile_bytes = avail / rows;  // >= 64
        const size_t cap = std::min(shard_bytes, desired_tile);
        const size_t nt_cap = ceil_div_sz(shard_bytes, cap);
        size_t need_bytes = 0u;
        if (checked_mul_sz(std::min(nt_cap, max_slabs), cap, need_bytes) &&
            need_bytes <= max_total_tile_bytes) {
            return cap;
        }
        const size_t per_slab = (max_total_tile_bytes / max_slabs) & ~size_t(63u);
        return std::min(cap, std::max<size_t>(64u, per_slab));
    }

    template <typename TileFn>
    CodecStatus dispatch_tiles(size_t shard_bytes,
                               CodecWorkspace& workspace,
                               PinnedThreadPool* pool,
                               TileFn&& tile_fn,
                               bool eff_nt = false) const {
        const size_t meta = metadata_scratch_bytes();
        const size_t min_sb = slab_bytes_for_tile(64u);
        if (workspace.capacity_bytes() < meta + min_sb) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (workspace.data() == nullptr || !is_aligned64_ptr(workspace.data())) {
            return CodecStatus::UnalignedBuffer;
        }
        uint8_t* slab_base = workspace.data() + meta;
        const size_t avail = workspace.capacity_bytes() - meta;
        const size_t max_slabs_64 = avail / min_sb;  // >= 1
        const size_t num_tiles_64 = ceil_div_sz(shard_bytes, 64u);

        auto finish_nt = [&]() {
            if (eff_nt) sfence_x86();
        };

        if (!pool || pool->num_threads() <= 1u || strategy == ParallelStrategy::SingleThread) {
            const size_t desired =
                effective_tile_bytes_for(shard_bytes, ParallelStrategy::SingleThread, 1u, 1u);
            const size_t tile = fit_tile_to_budget(shard_bytes, desired, 1u, avail);
            const size_t num_tiles = ceil_div_sz(shard_bytes, tile);
            for (size_t t = 0; t < num_tiles; ++t) {
                const size_t off = t * tile;
                const size_t len = std::min(tile, shard_bytes - off);
                tile_fn(slab_base, off, len, 0u, 1u, nullptr);
            }
            finish_nt();
            return CodecStatus::Ok;
        }

        const uint32_t nt = pool->num_threads();
        const uint32_t pool_ccds = pool->num_active_ccds();
        ParallelStrategy eff_strat = strategy;

        if (eff_strat == ParallelStrategy::ShardChunkParallel) {
            const size_t need_sc = std::min<size_t>(num_tiles_64, nt);
            if (max_slabs_64 < need_sc) {
                const size_t need_ccd = std::min<size_t>(num_tiles_64, pool_ccds);
                if (pool_ccds > 1u && num_tiles_64 > 1u && max_slabs_64 >= need_ccd) {
                    eff_strat = ParallelStrategy::Hybrid2DCCD;
                } else {
                    eff_strat = ParallelStrategy::ButterflyParallel;
                }
            }
        }
        if (eff_strat == ParallelStrategy::Hybrid2DCCD) {
            const size_t need_ccd = std::min<size_t>(num_tiles_64, pool_ccds);
            if (pool_ccds <= 1u || num_tiles_64 <= 1u || max_slabs_64 < need_ccd) {
                eff_strat = ParallelStrategy::ButterflyParallel;
            }
        }

        if (eff_strat == ParallelStrategy::ShardChunkParallel) {
            uint32_t max_ccd_team = 1u;
            for (uint32_t tid = 0u; tid < nt; ++tid) {
                max_ccd_team =
                    std::max<uint32_t>(max_ccd_team, pool->thread_context(tid).ccd_team_size);
            }
            const size_t desired =
                effective_tile_bytes_for(shard_bytes, eff_strat, nt, pool_ccds, max_ccd_team);
            const size_t tile = fit_tile_to_budget(shard_bytes, desired, nt, avail);
            const size_t sb = slab_bytes_for_tile(tile);
            const size_t num_tiles = ceil_div_sz(shard_bytes, tile);
            pool->dispatch_shard_chunk_parallel(
                num_tiles, [&](const ThreadContext& ctx, size_t tb, size_t te) {
                    if (tb >= te) return;
                    uint8_t* slab = slab_base + static_cast<size_t>(ctx.global_tid) * sb;
                    for (size_t t = tb; t < te; ++t) {
                        const size_t off = t * tile;
                        const size_t len = std::min(tile, shard_bytes - off);
                        tile_fn(slab, off, len, 0u, 1u, nullptr);
                    }
                    finish_nt();
                });
            return CodecStatus::Ok;
        }

        if (eff_strat == ParallelStrategy::ButterflyParallel) {
            const size_t desired = std::min(shard_bytes, static_cast<size_t>(chunk_bytes));
            const size_t tile = fit_tile_to_budget(shard_bytes, desired, 1u, avail);
            const size_t num_tiles = ceil_div_sz(shard_bytes, tile);
            pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
                const uint32_t lt = ctx.global_tid;
                const uint32_t ts = ctx.num_threads;
                for (size_t t = 0; t < num_tiles; ++t) {
                    const size_t off = t * tile;
                    const size_t len = std::min(tile, shard_bytes - off);
                    tile_fn(slab_base, off, len, lt, ts, ctx.global_barrier);
                }
                finish_nt();
            });
            return CodecStatus::Ok;
        }

        const size_t desired = effective_tile_bytes_for(shard_bytes, eff_strat, nt, pool_ccds);
        const size_t tile = fit_tile_to_budget(shard_bytes, desired, pool_ccds, avail);
        const size_t sb = slab_bytes_for_tile(tile);
        const size_t num_tiles = ceil_div_sz(shard_bytes, tile);
        pool->dispatch_2d_ccd_hybrid(
            num_tiles, [&](const ThreadContext& ctx, size_t tb, size_t te) {
                if (tb >= te) return;
                const size_t slot =
                    (num_tiles < pool_ccds) ? tb : static_cast<size_t>(ctx.ccd_index);
                uint8_t* slab = slab_base + slot * sb;
                const uint32_t lt = ctx.local_tid;
                const uint32_t ts = ctx.ccd_team_size;
                for (size_t t = tb; t < te; ++t) {
                    const size_t off = t * tile;
                    const size_t len = std::min(tile, shard_bytes - off);
                    tile_fn(slab, off, len, lt, ts, ctx.ccd_barrier);
                }
                finish_nt();
            });
        return CodecStatus::Ok;
    }

    // ========================================================================
    // Core Encode Implementations (M==1 RAID-5, HighRate, LowRate, MidRateFull)
    // ========================================================================

    CodecStatus encode_raid5_fastpath(const uint8_t* const* data_shards,
                                      uint8_t* dst_parity,
                                      size_t shard_bytes,
                                      PinnedThreadPool* pool,
                                      bool allow_nt = true) const {
        const size_t num_stripes = shard_bytes / 64u;
        const size_t cb = chunk_bytes;
        const bool eff_nt = allow_nt && effective_nt_for(shard_bytes, pool);
        auto run_range = [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0; jb < K; jb += 32u) {
                    const uint32_t jcnt = std::min<uint32_t>(32u, K - jb);
                    const bool last = (jb + jcnt == K);
                    raid5_xor_batch_avx2(dst_parity, data_shards + jb, jcnt, off + sub, slen,
                                         jb == 0, last && eff_nt);
                }
            }
            if (eff_nt) sfence_x86();
        };
        if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
            strategy == ParallelStrategy::SingleThread) {
            run_range(0, shard_bytes);
        } else {
            pool->dispatch_shard_chunk_parallel(
                num_stripes, [&](const ThreadContext&, size_t sb, size_t se) {
                    if (sb < se) run_range(sb * 64u, (se - sb) * 64u);
                });
        }
        return CodecStatus::Ok;
    }

    CodecStatus encode_internal(const uint8_t* const* data_shards,
                                uint8_t* const* parity_shards,
                                const uint8_t* parity_write_mask,
                                size_t shard_bytes,
                                CodecWorkspace& workspace,
                                PinnedThreadPool* pool,
                                size_t data_base_off = 0u,
                                bool allow_null_data = false,
                                bool allow_nt = true) const {
        if (M == 0 || shard_bytes == 0) return CodecStatus::Ok;

        if (profile == Regime1Profile::HighRate && M == 1u) {
            if (parity_write_mask && parity_write_mask[0] == 0) return CodecStatus::Ok;
            if (!allow_null_data && data_base_off == 0u) {
                return encode_raid5_fastpath(data_shards, parity_shards[0], shard_bytes, pool,
                                             allow_nt);
            }
            const uint8_t* active_ptrs[256];
            uint32_t sd = 0u;
            for (uint32_t j = 0u; j < K; ++j) {
                if (data_shards[j] != nullptr) active_ptrs[sd++] = data_shards[j] + data_base_off;
            }
            if (sd == 0u) {
                std::memset(parity_shards[0], 0, shard_bytes);
                return CodecStatus::Ok;
            }
            const size_t num_stripes = shard_bytes / 64u;
            const size_t cb = chunk_bytes;
            const bool eff_nt = allow_nt && effective_nt_for(shard_bytes, pool);
            auto run_r = [&](size_t off, size_t len) {
                for (size_t sub = 0u; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    for (uint32_t jb = 0u; jb < sd; jb += 32u) {
                        const uint32_t jcnt = std::min<uint32_t>(32u, sd - jb);
                        const bool last = (jb + jcnt == sd);
                        raid5_xor_batch_avx2(parity_shards[0], active_ptrs + jb, jcnt, off + sub,
                                             slen, jb == 0u, last && eff_nt);
                    }
                }
                if (eff_nt) sfence_x86();
            };
            if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
                strategy == ParallelStrategy::SingleThread) {
                run_r(0u, shard_bytes);
            } else {
                pool->dispatch_shard_chunk_parallel(
                    num_stripes, [&](const ThreadContext&, size_t sb, size_t se) {
                        if (sb < se) run_r(sb * 64u, (se - sb) * 64u);
                    });
            }
            return CodecStatus::Ok;
        }

        if (profile == Regime1Profile::HighRate) {
            const bool eff_nt = allow_nt && effective_nt_for(shard_bytes, pool);
            uint32_t max_out = M;
            if (parity_write_mask) {
                max_out = 0;
                for (uint32_t r = 0; r < M; ++r) {
                    if (parity_write_mask[r] != 0) max_out = r + 1u;
                }
                if (max_out == 0) return CodecStatus::Ok;
            }
            const uint32_t T = block;
            const uint32_t mapped_k = has_spillover ? bulk_k : K;
            uint8_t* masked_out_ptrs[128] = {};
            uint8_t* const* direct_out_ptrs = parity_shards;
            if (!has_gl8_conj && !has_spillover && parity_write_mask != nullptr) {
                for (uint32_t r = 0u; r < max_out; ++r) {
                    masked_out_ptrs[r] = (parity_write_mask[r] != 0u) ? parity_shards[r] : nullptr;
                }
                direct_out_ptrs = masked_out_ptrs;
            }
            return dispatch_tiles(
                shard_bytes, workspace, pool,
                [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                    SpinBarrier* bar) {
                    const size_t src_off = data_base_off + off;
                    uint8_t* acc = slab;
                    uint8_t* tmp = slab + static_cast<size_t>(T) * len;
                    bool acc_init = false;
                    uint32_t pos = 0;
                    uint32_t shift = T;
                    while (pos < mapped_k) {
                        const uint32_t take = std::min(T, mapped_k - pos);
                        if (!has_gl8_conj) {
                            if (!acc_init) {
                                ifft_slab_from_ptrs(acc, data_shards + pos, src_off, T, shift, len,
                                                    take, lt, ts, bar);
                                acc_init = true;
                            } else {
                                ifft_slab_from_ptrs_xor_acc(acc, tmp, data_shards + pos, src_off, T,
                                                            shift, len, take, lt, ts, bar);
                            }
                        } else {
                            uint8_t* dst_blk = acc_init ? tmp : acc;
                            for (uint32_t i = lt; i < T; i += ts) {
                                if (i < take && data_shards[pos + i] != nullptr) {
                                    load_shard_slice(dst_blk + static_cast<size_t>(i) * len,
                                                     data_shards[pos + i], src_off, len);
                                } else {
                                    std::memset(dst_blk + static_cast<size_t>(i) * len, 0, len);
                                }
                            }
                            if (ts > 1u) barrier_sync_r1(bar);
                            ifft_slab(dst_blk, T, shift, len, take, lt, ts, bar);
                            if (acc_init) {
                                for (uint32_t i = lt; i < T; i += ts) {
                                    xor_mem_avx2(acc + static_cast<size_t>(i) * len,
                                                 tmp + static_cast<size_t>(i) * len, len);
                                }
                                if (ts > 1u) barrier_sync_r1(bar);
                            } else {
                                acc_init = true;
                            }
                        }
                        pos += take;
                        shift += T;
                    }
                    if (!acc_init) {
                        for (uint32_t i = lt; i < T; i += ts) {
                            std::memset(acc + static_cast<size_t>(i) * len, 0, len);
                        }
                        if (ts > 1u) barrier_sync_r1(bar);
                    }
                    if (!has_spillover) {
                        if (!has_gl8_conj) {
                            fft_slab_to_ptrs(direct_out_ptrs, off, acc, T, 0u, len, max_out,
                                             eff_nt, lt, ts, bar);
                            return;
                        }
                        fft_slab(acc, T, 0u, len, max_out, lt, ts, bar);
                        for (uint32_t r = lt; r < max_out; r += ts) {
                            if (!parity_write_mask || parity_write_mask[r] != 0) {
                                store_shard_slice(parity_shards[r],
                                                  acc + static_cast<size_t>(r) * len, off, len,
                                                  eff_nt);
                            }
                        }
                        if (ts > 1u) barrier_sync_r1(bar);
                        return;
                    }
                    // Spillover HighRate Block-0 Interpolation:
                    //   h0 = FFT_0(acc, T), delta[j] = h0[M+j] ^ (data[bulk_k+j] if j < spill else 0)
                    fft_slab(acc, T, 0u, len, T, lt, ts, bar);
                    for (uint32_t j = lt; j < spill; j += ts) {
                        const uint8_t* sp_ptr = data_shards[bulk_k + j];
                        if (sp_ptr == nullptr) continue;
                        uint8_t* dst_d = acc + static_cast<size_t>(M + j) * len;
                        if (!has_gl8_conj) {
                            xor_mem_avx2(dst_d, sp_ptr + src_off, len);
                        } else {
                            uint8_t* scratch = tmp + static_cast<size_t>(M + j) * len;
                            load_shard_slice(scratch, sp_ptr, src_off, len);
                            xor_mem_avx2(dst_d, scratch, len);
                        }
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
                    if (spill_mode == SpilloverMode::Cauchy) {
                        const uint32_t d = spill_d;
                        for (uint32_t i = lt; i < max_out; i += ts) {
                            if (parity_write_mask && parity_write_mask[i] == 0) continue;
                            uint8_t* row = acc + static_cast<size_t>(i) * len;
                            const uint8_t* crow = spill_cauchy.data() + static_cast<size_t>(i) * d;
                            for (uint32_t j = 0u; j < d; ++j) {
                                gf256_scale_xor_mem_gfni(
                                    row, acc + static_cast<size_t>(M + j) * len, crow[j], len);
                            }
                            store_shard_slice(parity_shards[i], row, off, len, eff_nt);
                        }
                        if (ts > 1u) barrier_sync_r1(bar);
                    } else {
                        for (uint32_t i = lt; i < M; i += ts) {
                            std::memset(tmp + static_cast<size_t>(i) * len, 0, len);
                        }
                        for (uint32_t j = lt; j < spill_d; j += ts) {
                            gf256_scale_mem_gfni(tmp + static_cast<size_t>(M + j) * len,
                                                 acc + static_cast<size_t>(M + j) * len,
                                                 spill_mini_lam_surv[j], len);
                        }
                        if (ts > 1u) barrier_sync_r1(bar);
                        ifft_slab(tmp, T, 0u, len, T, lt, ts, bar);
                        formal_deriv_parallel_r1(tmp, T, len, all_unit_deriv, deriv_scale.data(),
                                                 lt, ts, bar);
                        fft_slab(tmp, T, 0u, len, max_out, lt, ts, bar);
                        for (uint32_t i = lt; i < max_out; i += ts) {
                            if (parity_write_mask && parity_write_mask[i] == 0) continue;
                            uint8_t* row = acc + static_cast<size_t>(i) * len;
                            gf256_scale_xor_mem_gfni(row, tmp + static_cast<size_t>(i) * len,
                                                     spill_mini_inv_lam_d[i], len);
                            store_shard_slice(parity_shards[i], row, off, len, eff_nt);
                        }
                        if (ts > 1u) barrier_sync_r1(bar);
                    }
                },
                eff_nt);
        }

        if (profile == Regime1Profile::LowRate) {
            const bool eff_nt = allow_nt && effective_nt_for(shard_bytes, pool);
            const uint32_t P = block;
            const uint32_t mapped_r = has_spillover ? bulk_r : M;
            uint32_t last_active_p_done = UINT32_MAX;
            for (uint32_t pd = 0u; pd < mapped_r; pd += P) {
                const uint32_t take = std::min(P, mapped_r - pd);
                uint32_t blk_out = take;
                if (parity_write_mask) {
                    blk_out = 0u;
                    for (uint32_t i = 0u; i < take; ++i) {
                        if (parity_write_mask[pd + i] != 0) blk_out = i + 1u;
                    }
                }
                if (blk_out > 0u) last_active_p_done = pd;
            }
            bool any_spill_write = false;
            if (has_spillover) {
                for (uint32_t j = 0u; j < spill; ++j) {
                    if (!parity_write_mask || parity_write_mask[bulk_r + j] != 0) {
                        any_spill_write = true;
                        break;
                    }
                }
            }
            if (last_active_p_done == UINT32_MAX && !any_spill_write) return CodecStatus::Ok;

            uint8_t* masked_par_ptrs[256] = {};
            uint8_t* const* direct_par_ptrs = parity_shards;
            if (!has_gl8_conj && parity_write_mask != nullptr) {
                for (uint32_t r = 0u; r < mapped_r; ++r) {
                    masked_par_ptrs[r] = (parity_write_mask[r] != 0u) ? parity_shards[r] : nullptr;
                }
                direct_par_ptrs = masked_par_ptrs;
            }

            return dispatch_tiles(
                shard_bytes, workspace, pool,
                [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                    SpinBarrier* bar) {
                    const size_t src_off = data_base_off + off;
                    uint8_t* coeffs = slab;
                    uint8_t* ev = slab + static_cast<size_t>(P) * len;
                    if (!has_spillover) {
                        if (!has_gl8_conj) {
                            ifft_slab_from_ptrs(coeffs, data_shards, src_off, P, 0u, len, K, lt, ts,
                                                bar);
                        } else {
                            for (uint32_t i = lt; i < P; i += ts) {
                                if (i < K && data_shards[i] != nullptr) {
                                    load_shard_slice(coeffs + static_cast<size_t>(i) * len,
                                                     data_shards[i], src_off, len);
                                } else {
                                    std::memset(coeffs + static_cast<size_t>(i) * len, 0, len);
                                }
                            }
                            if (ts > 1u) barrier_sync_r1(bar);
                            ifft_slab(coeffs, P, 0u, len, K, lt, ts, bar);
                        }
                    } else {
                        for (uint32_t i = lt; i < K; i += ts) {
                            if (data_shards[i] != nullptr) {
                                load_shard_slice(coeffs + static_cast<size_t>(i) * len,
                                                 data_shards[i], src_off, len);
                            } else {
                                std::memset(coeffs + static_cast<size_t>(i) * len, 0, len);
                            }
                        }
                        if (ts > 1u) barrier_sync_r1(bar);
                        if (spill_mode == SpilloverMode::Cauchy) {
                            for (uint32_t j = lt; j < spill_d; j += ts) {
                                uint8_t* dst_row = coeffs + static_cast<size_t>(K + j) * len;
                                std::memset(dst_row, 0, len);
                                const uint8_t* crow =
                                    spill_cauchy.data() + static_cast<size_t>(j) * K;
                                for (uint32_t i = 0u; i < K; ++i) {
                                    gf256_scale_xor_mem_gfni(
                                        dst_row, coeffs + static_cast<size_t>(i) * len, crow[i],
                                        len);
                                }
                                if (j < spill &&
                                    (!parity_write_mask || parity_write_mask[bulk_r + j] != 0)) {
                                    store_shard_slice(parity_shards[bulk_r + j], dst_row, off, len,
                                                      eff_nt);
                                }
                            }
                            if (ts > 1u) barrier_sync_r1(bar);
                        } else {
                            for (uint32_t i = lt; i < K; i += ts) {
                                gf256_scale_mem_gfni(ev + static_cast<size_t>(i) * len,
                                                     coeffs + static_cast<size_t>(i) * len,
                                                     spill_mini_lam_surv[i], len);
                            }
                            if (ts > 1u) barrier_sync_r1(bar);
                            ifft_slab(ev, P, 0u, len, K, lt, ts, bar);
                            formal_deriv_parallel_r1(ev, P, len, all_unit_deriv,
                                                     deriv_scale.data(), lt, ts, bar);
                            fft_slab(ev, P, 0u, len, P, lt, ts, bar);
                            for (uint32_t j = lt; j < spill_d; j += ts) {
                                uint8_t* dst_row = coeffs + static_cast<size_t>(K + j) * len;
                                gf256_scale_mem_gfni(dst_row,
                                                     ev + static_cast<size_t>(K + j) * len,
                                                     spill_mini_inv_lam_d[j], len);
                                if (j < spill &&
                                    (!parity_write_mask || parity_write_mask[bulk_r + j] != 0)) {
                                    store_shard_slice(parity_shards[bulk_r + j], dst_row, off, len,
                                                      eff_nt);
                                }
                            }
                            if (ts > 1u) barrier_sync_r1(bar);
                        }
                        if (last_active_p_done == UINT32_MAX) return;
                        ifft_slab(coeffs, P, 0u, len, P, lt, ts, bar);
                    }

                    uint32_t p_done = 0;
                    uint32_t shift = P;
                    while (p_done <= last_active_p_done) {
                        const uint32_t take = std::min(P, mapped_r - p_done);
                        uint32_t blk_out = take;
                        if (parity_write_mask) {
                            blk_out = 0;
                            for (uint32_t i = 0; i < take; ++i) {
                                if (parity_write_mask[p_done + i] != 0) blk_out = i + 1u;
                            }
                        }
                        if (blk_out > 0) {
                            const bool is_last = (p_done == last_active_p_done);
                            if (!has_gl8_conj) {
                                if (is_last) {
                                    fft_slab_to_ptrs(direct_par_ptrs + p_done, off, coeffs, P,
                                                     shift, len, blk_out, eff_nt, lt, ts,
                                                     bar);
                                } else {
                                    fft_slab_from_src_to_ptrs(direct_par_ptrs + p_done, off, ev,
                                                              coeffs, P, shift, len, blk_out,
                                                              eff_nt, lt, ts, bar);
                                }
                            } else {
                                uint8_t* ev_buf = is_last ? coeffs : ev;
                                if (is_last) {
                                    fft_slab(coeffs, P, shift, len, blk_out, lt, ts, bar);
                                } else {
                                    fft_slab_from_src(ev, coeffs, P, shift, len, blk_out, lt, ts,
                                                      bar);
                                }
                                for (uint32_t i = lt; i < blk_out; i += ts) {
                                    if (!parity_write_mask || parity_write_mask[p_done + i] != 0) {
                                        store_shard_slice(parity_shards[p_done + i],
                                                          ev_buf + static_cast<size_t>(i) * len,
                                                          off, len, eff_nt);
                                    }
                                }
                                if (ts > 1u) barrier_sync_r1(bar);
                            }
                        }
                        p_done += take;
                        shift += P;
                    }
                },
                eff_nt);
        }

        // MidRateFull systematic encode using precomputed mid_enc_surv_lam / mid_enc_inv_ld!
        const bool eff_nt = allow_nt && effective_nt_for(shard_bytes, pool);
        uint32_t max_out = N;
        if (parity_write_mask) {
            max_out = 0;
            for (uint32_t r = 0; r < M; ++r) {
                if (parity_write_mask[r] != 0) max_out = K + r + 1u;
            }
            if (max_out == 0) return CodecStatus::Ok;
        }
        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar) {
                const size_t src_off = data_base_off + off;
                for (uint32_t i = lt; i < n_par; i += ts) {
                    if (i < K && data_shards[i] != nullptr) {
                        load_and_scale_shard_slice(slab + static_cast<size_t>(i) * len,
                                                   data_shards[i], src_off, len,
                                                   mid_enc_surv_lam[i]);
                    } else {
                        std::memset(slab + static_cast<size_t>(i) * len, 0, len);
                    }
                }
                if (ts > 1u) barrier_sync_r1(bar);
                ifft_slab(slab, n_par, 0u, len, K, lt, ts, bar);
                formal_deriv_parallel_r1(slab, n_par, len, all_unit_deriv, deriv_scale.data(),
                                         lt, ts, bar);
                fft_slab(slab, n_par, 0u, len, max_out, lt, ts, bar);
                for (uint32_t r = lt; r < M; r += ts) {
                    if (!parity_write_mask || parity_write_mask[r] != 0) {
                        scale_and_store_shard_slice(parity_shards[r],
                                                    slab + static_cast<size_t>(K + r) * len, off,
                                                    len, mid_enc_inv_ld[r], eff_nt);
                    }
                }
                if (ts > 1u) barrier_sync_r1(bar);
            },
            eff_nt);
    }

    // Fused zero-external-syndrome-buffer parity verification (all 3 profiles + M==1 RAID-5).
    CodecStatus verify_fused_internal(const uint8_t* const* data_shards,
                                      const uint8_t* const* parity_shards,
                                      size_t shard_bytes,
                                      CodecWorkspace& workspace,
                                      bool& out_match,
                                      PinnedThreadPool* pool) const {
        out_match = false;
        if (M == 0u) return CodecStatus::UnsupportedConfig;
        if (shard_bytes == 0u) {
            out_match = true;
            return CodecStatus::Ok;
        }
        const auto& sec = shard_ec::get_shard_ec_kernels_gfni();
        std::atomic<uint32_t> mismatch{0u};

        // M == 1 RAID-5: 0B workspace (stack-buffered), accepts (NULL, 0) cleanly!
        if (profile == Regime1Profile::HighRate && M == 1u) {
            const size_t num_stripes = shard_bytes / 64u;
            const uint8_t* p_rec = parity_shards[0];
            auto run_r = [&](size_t off, size_t len) {
                constexpr size_t kSub = 4096u;
                alignas(64) uint8_t tmp[kSub];
                const uint8_t* bsrcs[32];
                for (size_t sub = 0u; sub < len; ) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t slen = std::min(kSub, len - sub);
                    const size_t cur = off + sub;
                    for (uint32_t jb = 0u; jb < K; jb += 32u) {
                        const uint32_t jcnt = std::min<uint32_t>(32u, K - jb);
                        for (uint32_t u = 0u; u < jcnt; ++u) bsrcs[u] = data_shards[jb + u] + cur;
                        raid5_xor_batch_avx2(tmp, bsrcs, jcnt, 0u, slen, jb == 0u, false);
                    }
                    if (sec.xor_cmp_or_reduce(tmp, p_rec + cur, slen) != 0u) {
                        mismatch.store(1u, std::memory_order_relaxed);
                        return;
                    }
                    sub += slen;
                }
            };
            if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
                strategy == ParallelStrategy::SingleThread) {
                run_r(0u, shard_bytes);
            } else {
                pool->dispatch_shard_chunk_parallel(
                    num_stripes, [&](const ThreadContext&, size_t sb, size_t se) {
                        if (sb < se) run_r(sb * 64u, (se - sb) * 64u);
                    });
            }
            out_match = (mismatch.load(std::memory_order_acquire) == 0u);
            return CodecStatus::Ok;
        }

        const size_t v_tile_cap = compute_verify_tile_cap(
            static_cast<size_t>(M), size_t{64u}, static_cast<size_t>(block));
        const size_t v_tile = std::min(shard_bytes, v_tile_cap);
        const size_t enc_ws = required_workspace_bytes(v_tile);
        size_t req_ws = 0u;
        if (enc_ws == kWorkspaceOverflow || !checked_align64_sz(enc_ws, req_ws) ||
            workspace.capacity_bytes() < req_ws) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (req_ws > 0u && (!workspace.data() || !is_aligned64_ptr(workspace.data()))) {
            return CodecStatus::UnalignedBuffer;
        }

        auto cmp_row = [&](uint8_t* slab_row, const uint8_t* rec_shard, size_t abs_off,
                           size_t len, uint8_t scale) noexcept {
            if (has_gl8_conj) {
                alignas(64) uint8_t gl8_tmp[4096];
                for (size_t sub = 0u; sub < len; sub += sizeof(gl8_tmp)) {
                    const size_t slen = std::min(sizeof(gl8_tmp), len - sub);
                    gf256_scale_gl8_store_gfni(gl8_tmp, slab_row + sub, scale, gl8_inv, slen,
                                               false);
                    if (sec.xor_cmp_or_reduce(gl8_tmp, rec_shard + abs_off + sub, slen) != 0u) {
                        mismatch.store(1u, std::memory_order_relaxed);
                        return;
                    }
                }
                return;
            }
            if (scale != 1u) {
                gf256_scale_mem_gfni(slab_row, slab_row, scale, len);
            }
            if (sec.xor_cmp_or_reduce(slab_row, rec_shard + abs_off, len) != 0u) {
                mismatch.store(1u, std::memory_order_relaxed);
            }
        };

        for (size_t base = 0u; base < shard_bytes; ) {
            if (mismatch.load(std::memory_order_acquire) != 0u) break;
            const size_t cur_slice = std::min(v_tile_cap, shard_bytes - base);
            CodecStatus st = CodecStatus::Ok;

            if (profile == Regime1Profile::HighRate) {
                const uint32_t T = block;
                const uint32_t mapped_k = has_spillover ? bulk_k : K;
                st = dispatch_tiles(
                    cur_slice, workspace, pool,
                    [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                        SpinBarrier* bar) {
                        if (ts == 1u && mismatch.load(std::memory_order_relaxed) != 0u) return;
                        const size_t abs_off = base + off;
                        uint8_t* acc = slab;
                        uint8_t* tmp = slab + static_cast<size_t>(T) * len;
                        bool acc_init = false;
                        uint32_t pos = 0u;
                        uint32_t shift = T;
                        while (pos < mapped_k) {
                            const uint32_t take = std::min(T, mapped_k - pos);
                            if (!has_gl8_conj) {
                                if (!acc_init) {
                                    ifft_slab_from_ptrs(acc, data_shards + pos, abs_off, T, shift,
                                                        len, take, lt, ts, bar);
                                    acc_init = true;
                                } else {
                                    ifft_slab_from_ptrs_xor_acc(acc, tmp, data_shards + pos,
                                                                abs_off, T, shift, len, take, lt,
                                                                ts, bar);
                                }
                            } else {
                                uint8_t* dst_blk = acc_init ? tmp : acc;
                                for (uint32_t i = lt; i < T; i += ts) {
                                    if (i < take) {
                                        load_shard_slice(dst_blk + static_cast<size_t>(i) * len,
                                                         data_shards[pos + i], abs_off, len);
                                    } else {
                                        std::memset(dst_blk + static_cast<size_t>(i) * len, 0, len);
                                    }
                                }
                                if (ts > 1u) barrier_sync_r1(bar);
                                ifft_slab(dst_blk, T, shift, len, take, lt, ts, bar);
                                if (acc_init) {
                                    for (uint32_t i = lt; i < T; i += ts) {
                                        xor_mem_avx2(acc + static_cast<size_t>(i) * len,
                                                     tmp + static_cast<size_t>(i) * len, len);
                                    }
                                    if (ts > 1u) barrier_sync_r1(bar);
                                } else {
                                    acc_init = true;
                                }
                            }
                            pos += take;
                            shift += T;
                        }
                        if (!acc_init) {
                            for (uint32_t i = lt; i < T; i += ts) {
                                std::memset(acc + static_cast<size_t>(i) * len, 0, len);
                            }
                            if (ts > 1u) barrier_sync_r1(bar);
                        }
                        if (!has_spillover) {
                            fft_slab(acc, T, 0u, len, M, lt, ts, bar);
                            for (uint32_t r = lt; r < M; r += ts) {
                                cmp_row(acc + static_cast<size_t>(r) * len, parity_shards[r],
                                        abs_off, len, 1u);
                            }
                            if (ts > 1u) barrier_sync_r1(bar);
                            return;
                        }
                        fft_slab(acc, T, 0u, len, T, lt, ts, bar);
                        for (uint32_t j = lt; j < spill; j += ts) {
                            uint8_t* dst_d = acc + static_cast<size_t>(M + j) * len;
                            if (!has_gl8_conj) {
                                xor_mem_avx2(dst_d, data_shards[bulk_k + j] + abs_off, len);
                            } else {
                                uint8_t* scratch = tmp + static_cast<size_t>(M + j) * len;
                                load_shard_slice(scratch, data_shards[bulk_k + j], abs_off, len);
                                xor_mem_avx2(dst_d, scratch, len);
                            }
                        }
                        if (ts > 1u) barrier_sync_r1(bar);
                        if (spill_mode == SpilloverMode::Cauchy) {
                            const uint32_t d = spill_d;
                            for (uint32_t i = lt; i < M; i += ts) {
                                uint8_t* row = acc + static_cast<size_t>(i) * len;
                                const uint8_t* crow =
                                    spill_cauchy.data() + static_cast<size_t>(i) * d;
                                for (uint32_t j = 0u; j < d; ++j) {
                                    gf256_scale_xor_mem_gfni(
                                        row, acc + static_cast<size_t>(M + j) * len, crow[j], len);
                                }
                                cmp_row(row, parity_shards[i], abs_off, len, 1u);
                            }
                            if (ts > 1u) barrier_sync_r1(bar);
                        } else {
                            for (uint32_t i = lt; i < M; i += ts) {
                                std::memset(tmp + static_cast<size_t>(i) * len, 0, len);
                            }
                            for (uint32_t j = lt; j < spill_d; j += ts) {
                                gf256_scale_mem_gfni(tmp + static_cast<size_t>(M + j) * len,
                                                     acc + static_cast<size_t>(M + j) * len,
                                                     spill_mini_lam_surv[j], len);
                            }
                            if (ts > 1u) barrier_sync_r1(bar);
                            ifft_slab(tmp, T, 0u, len, T, lt, ts, bar);
                            formal_deriv_parallel_r1(tmp, T, len, all_unit_deriv,
                                                     deriv_scale.data(), lt, ts, bar);
                            fft_slab(tmp, T, 0u, len, M, lt, ts, bar);
                            for (uint32_t i = lt; i < M; i += ts) {
                                uint8_t* row = acc + static_cast<size_t>(i) * len;
                                gf256_scale_xor_mem_gfni(row, tmp + static_cast<size_t>(i) * len,
                                                         spill_mini_inv_lam_d[i], len);
                                cmp_row(row, parity_shards[i], abs_off, len, 1u);
                            }
                            if (ts > 1u) barrier_sync_r1(bar);
                        }
                    });
            } else if (profile == Regime1Profile::LowRate) {
                const uint32_t P = block;
                const uint32_t mapped_r = has_spillover ? bulk_r : M;
                st = dispatch_tiles(
                    cur_slice, workspace, pool,
                    [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                        SpinBarrier* bar) {
                        if (ts == 1u && mismatch.load(std::memory_order_relaxed) != 0u) return;
                        const size_t abs_off = base + off;
                        uint8_t* coeffs = slab;
                        uint8_t* ev = slab + static_cast<size_t>(P) * len;
                        if (!has_spillover) {
                            if (!has_gl8_conj) {
                                ifft_slab_from_ptrs(coeffs, data_shards, abs_off, P, 0u, len, K,
                                                    lt, ts, bar);
                            } else {
                                for (uint32_t i = lt; i < P; i += ts) {
                                    if (i < K) {
                                        load_shard_slice(coeffs + static_cast<size_t>(i) * len,
                                                         data_shards[i], abs_off, len);
                                    } else {
                                        std::memset(coeffs + static_cast<size_t>(i) * len, 0, len);
                                    }
                                }
                                if (ts > 1u) barrier_sync_r1(bar);
                                ifft_slab(coeffs, P, 0u, len, K, lt, ts, bar);
                            }
                        } else {
                            for (uint32_t i = lt; i < K; i += ts) {
                                load_shard_slice(coeffs + static_cast<size_t>(i) * len,
                                                 data_shards[i], abs_off, len);
                            }
                            if (ts > 1u) barrier_sync_r1(bar);
                            if (spill_mode == SpilloverMode::Cauchy) {
                                for (uint32_t j = lt; j < spill_d; j += ts) {
                                    uint8_t* dst_row = coeffs + static_cast<size_t>(K + j) * len;
                                    std::memset(dst_row, 0, len);
                                    const uint8_t* crow =
                                        spill_cauchy.data() + static_cast<size_t>(j) * K;
                                    for (uint32_t i = 0u; i < K; ++i) {
                                        gf256_scale_xor_mem_gfni(
                                            dst_row, coeffs + static_cast<size_t>(i) * len,
                                            crow[i], len);
                                    }
                                    if (j < spill) {
                                        if (has_gl8_conj) {
                                            uint8_t* scratch =
                                                ev + static_cast<size_t>(K + j) * len;
                                            gf256_scale_gl8_store_gfni(scratch, dst_row, 1u,
                                                                       gl8_inv, len, false);
                                            if (sec.xor_cmp_or_reduce(
                                                    scratch, parity_shards[bulk_r + j] + abs_off,
                                                    len) != 0u) {
                                                mismatch.store(1u, std::memory_order_relaxed);
                                            }
                                        } else if (sec.xor_cmp_or_reduce(
                                                       dst_row, parity_shards[bulk_r + j] + abs_off,
                                                       len) != 0u) {
                                            mismatch.store(1u, std::memory_order_relaxed);
                                        }
                                    }
                                }
                                if (ts > 1u) barrier_sync_r1(bar);
                            } else {
                                for (uint32_t i = lt; i < K; i += ts) {
                                    gf256_scale_mem_gfni(ev + static_cast<size_t>(i) * len,
                                                         coeffs + static_cast<size_t>(i) * len,
                                                         spill_mini_lam_surv[i], len);
                                }
                                if (ts > 1u) barrier_sync_r1(bar);
                                ifft_slab(ev, P, 0u, len, K, lt, ts, bar);
                                formal_deriv_parallel_r1(ev, P, len, all_unit_deriv,
                                                         deriv_scale.data(), lt, ts, bar);
                                fft_slab(ev, P, 0u, len, P, lt, ts, bar);
                                for (uint32_t j = lt; j < spill_d; j += ts) {
                                    uint8_t* dst_row = coeffs + static_cast<size_t>(K + j) * len;
                                    gf256_scale_mem_gfni(dst_row,
                                                         ev + static_cast<size_t>(K + j) * len,
                                                         spill_mini_inv_lam_d[j], len);
                                    if (j < spill) {
                                        if (has_gl8_conj) {
                                            uint8_t* scratch =
                                                ev + static_cast<size_t>(K + j) * len;
                                            gf256_scale_gl8_store_gfni(scratch, dst_row, 1u,
                                                                       gl8_inv, len, false);
                                            if (sec.xor_cmp_or_reduce(
                                                    scratch, parity_shards[bulk_r + j] + abs_off,
                                                    len) != 0u) {
                                                mismatch.store(1u, std::memory_order_relaxed);
                                            }
                                        } else if (sec.xor_cmp_or_reduce(
                                                       dst_row, parity_shards[bulk_r + j] + abs_off,
                                                       len) != 0u) {
                                            mismatch.store(1u, std::memory_order_relaxed);
                                        }
                                    }
                                }
                                if (ts > 1u) barrier_sync_r1(bar);
                            }
                            if (mapped_r == 0u) return;
                            ifft_slab(coeffs, P, 0u, len, P, lt, ts, bar);
                        }
                        uint32_t p_done = 0u;
                        uint32_t shift = P;
                        while (p_done < mapped_r) {
                            const uint32_t take = std::min(P, mapped_r - p_done);
                            const bool is_last = (p_done + take >= mapped_r);
                            uint8_t* ev_buf = is_last ? coeffs : ev;
                            if (is_last) {
                                fft_slab(coeffs, P, shift, len, take, lt, ts, bar);
                            } else {
                                fft_slab_from_src(ev, coeffs, P, shift, len, take, lt, ts, bar);
                            }
                            for (uint32_t i = lt; i < take; i += ts) {
                                cmp_row(ev_buf + static_cast<size_t>(i) * len,
                                        parity_shards[p_done + i], abs_off, len, 1u);
                            }
                            if (ts > 1u) barrier_sync_r1(bar);
                            p_done += take;
                            shift += P;
                        }
                    });
            } else {
                // MidRateFull
                st = dispatch_tiles(
                    cur_slice, workspace, pool,
                    [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                        SpinBarrier* bar) {
                        if (ts == 1u && mismatch.load(std::memory_order_relaxed) != 0u) return;
                        const size_t abs_off = base + off;
                        for (uint32_t i = lt; i < n_par; i += ts) {
                            if (i < K) {
                                load_and_scale_shard_slice(slab + static_cast<size_t>(i) * len,
                                                           data_shards[i], abs_off, len,
                                                           mid_enc_surv_lam[i]);
                            } else {
                                std::memset(slab + static_cast<size_t>(i) * len, 0, len);
                            }
                        }
                        if (ts > 1u) barrier_sync_r1(bar);
                        ifft_slab(slab, n_par, 0u, len, K, lt, ts, bar);
                        formal_deriv_parallel_r1(slab, n_par, len, all_unit_deriv,
                                                 deriv_scale.data(), lt, ts, bar);
                        fft_slab(slab, n_par, 0u, len, N, lt, ts, bar);
                        for (uint32_t r = lt; r < M; r += ts) {
                            cmp_row(slab + static_cast<size_t>(K + r) * len, parity_shards[r],
                                    abs_off, len, mid_enc_inv_ld[r]);
                        }
                        if (ts > 1u) barrier_sync_r1(bar);
                    });
            }
            if (st != CodecStatus::Ok) return st;
            base += cur_slice;
        }
        out_match = (mismatch.load(std::memory_order_acquire) == 0u);
        return CodecStatus::Ok;
    }

    // ========================================================================
    // Core Decode Implementations (Zero-Allocation, All 3 Profiles + RAID-5)
    // ========================================================================

    CHEETAH_NOINLINE_NOVEC void decode_raid5_range(
        uint8_t* const* shards,
        uint32_t erased_idx,
        size_t off,
        size_t len,
        bool eff_nt) const noexcept {
        uint8_t* dst = shards[erased_idx];
        const size_t cb = chunk_bytes;
        const uint8_t* batch[32];
        for (size_t sub = 0; sub < len; sub += cb) {
            const size_t slen = std::min(cb, len - sub);
            bool first = true;
            uint32_t i = 0;
            while (i < N) {
                uint32_t cnt = 0;
                while (i < N && cnt < 32u) {
                    if (i != erased_idx) batch[cnt++] = shards[i];
                    ++i;
                }
                if (cnt == 0) break;
                const bool more = (i < N && (i + 1u < N || i != erased_idx));
                raid5_xor_batch_avx2(dst, batch, cnt, off + sub, slen, first,
                                     !more && eff_nt);
                first = false;
            }
        }
        if (eff_nt) sfence_x86();
    }

    CodecStatus exec_raid5_decode(uint8_t* const* shards,
                                  uint32_t erased_idx,
                                  size_t shard_bytes,
                                  PinnedThreadPool* pool) const {
        const size_t num_stripes = shard_bytes / 64u;
        const bool eff_nt = effective_nt_for(shard_bytes, pool);
        if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
            strategy == ParallelStrategy::SingleThread) {
            decode_raid5_range(shards, erased_idx, 0, shard_bytes, eff_nt);
        } else {
            pool->dispatch_shard_chunk_parallel(
                num_stripes, [&](const ThreadContext&, size_t sb, size_t se) {
                    if (sb < se) {
                        decode_raid5_range(shards, erased_idx, sb * 64u, (se - sb) * 64u, eff_nt);
                    }
                });
        }
        return CodecStatus::Ok;
    }

    // ========================================================================
    // Stage-3 #6A: Wider Zero-FWHT Barycentric Streaming (1 <= E_d <= 12)
    // ========================================================================

    inline bool should_use_direct_bary(uint32_t e_d) const noexcept {
        if (has_gl8_conj) return false;
        if (M <= 1u || e_d == 0u || e_d > kMaxBaryE) return false;
        const uint32_t num_blocks = std::max<uint32_t>(1u, n_par / block);
        const uint32_t log2_t = std::max<uint32_t>(1u, block_dim);
        return static_cast<uint64_t>(e_d) * static_cast<uint64_t>(K) <=
               static_cast<uint64_t>(num_blocks) * static_cast<uint64_t>(block) *
                   static_cast<uint64_t>(log2_t);
    }

    CHEETAH_NOINLINE_NOVEC void compute_bary_numerators(const uint32_t* c_erased,
                                                        const uint32_t* c_psurv,
                                                        uint32_t e_d,
                                                        uint8_t* log_N) const noexcept {
        for (uint32_t m = 0u; m < e_d; ++m) {
            const uint32_t ce = c_erased[m];
            uint32_t sum = bary_w_logs[ce];
            for (uint32_t u = 0u; u < e_d; ++u) sum += subspace_log[ce ^ c_psurv[u]];
            for (uint32_t t = 0u; t < e_d; ++t) {
                if (t != m) sum += (kModulus8 - subspace_log[ce ^ c_erased[t]]);
            }
            log_N[m] = mod_255_u32(sum);
        }
    }

    CHEETAH_NOINLINE_NOVEC uint8_t compute_bary_log_D_for_surv(uint32_t cs,
                                                               bool is_parity,
                                                               const uint32_t* c_erased,
                                                               const uint32_t* c_psurv,
                                                               uint32_t e_d) const noexcept {
        uint32_t sum = bary_w_logs[cs];
        for (uint32_t u = 0u; u < e_d; ++u) {
            if (!is_parity || c_psurv[u] != cs) sum += subspace_log[cs ^ c_psurv[u]];
        }
        for (uint32_t m = 0u; m < e_d; ++m) {
            sum += (kModulus8 - subspace_log[cs ^ c_erased[m]]);
        }
        return mod_255_u32(sum);
    }

    inline void compute_bary_group_coeffs(uint32_t cs,
                                          uint8_t log_D,
                                          const uint32_t* c_erased,
                                          const uint8_t* log_N,
                                          uint32_t g_start,
                                          uint32_t g_end,
                                          uint8_t* out4) const noexcept {
        const uint32_t inv_ld = kModulus8 - log_D;
        for (uint32_t m = g_start; m < g_end; ++m) {
            const uint32_t lg = static_cast<uint32_t>(log_N[m]) + inv_ld +
                                (kModulus8 - subspace_log[c_erased[m] ^ cs]);
            out4[m - g_start] = kGF256Tables.exp_table[mod_255_u32(lg)];
        }
    }

    static inline void dispatch_bary_group_gf8(uint8_t* const* dsts,
                                               uint32_t gn,
                                               const uint8_t* const* srcs,
                                               const uint8_t* coeffs,
                                               uint32_t cnt,
                                               size_t off,
                                               size_t len,
                                               bool first_batch,
                                               bool nt_store) noexcept {
        if (gn == 1u) {
            bary_accum_1_gf8_gfni(dsts[0], srcs, coeffs, cnt, off, len, first_batch, nt_store);
        } else if (gn == 2u) {
            bary_accum_2_gf8_gfni(dsts[0], dsts[1], srcs, coeffs, cnt, off, len, first_batch,
                                  nt_store);
        } else if (gn == 3u) {
            bary_accum_3_gf8_gfni(dsts[0], dsts[1], dsts[2], srcs, coeffs, cnt, off, len,
                                  first_batch, nt_store);
        } else {
            bary_accum_4_gf8_gfni(dsts[0], dsts[1], dsts[2], dsts[3], srcs, coeffs, cnt, off, len,
                                  first_batch, nt_store);
        }
    }

    CodecStatus exec_direct_bary_oneshot(uint8_t* const* shards,
                                         const uint8_t* erased_mask,
                                         uint32_t e_d,
                                         uint32_t erased_par_cnt,
                                         size_t shard_bytes,
                                         CodecWorkspace& workspace,
                                         PinnedThreadPool* pool,
                                         DecodeMode mode) const {
        uint8_t* cur = workspace.data();
        uint8_t* surv_log_D = cur;
        cur += align64(static_cast<size_t>(K) * sizeof(uint8_t));
        uint16_t* surv_slots = reinterpret_cast<uint16_t*>(cur);
        cur += align64(static_cast<size_t>(K) * sizeof(uint16_t));
        uint8_t* log_N = cur;

        uint32_t c_erased[kMaxBaryE] = {};
        uint32_t c_psurv[kMaxBaryE] = {};
        uint8_t* dsts[kMaxBaryE] = {};

        uint32_t di = 0u;
        for (uint32_t j = 0u; j < K && di < e_d; ++j) {
            if (erased_mask[j] != 0u) {
                dsts[di] = shards[j];
                c_erased[di] = coord_of_shard(j);
                ++di;
            }
        }
        uint32_t pi = 0u;
        for (uint32_t r = 0u; r < M && pi < e_d; ++r) {
            if (erased_mask[K + r] == 0u) {
                c_psurv[pi] = coord_of_shard(K + r);
                ++pi;
            }
        }
        compute_bary_numerators(c_erased, c_psurv, e_d, log_N);

        uint32_t s_pos = 0u;
        for (uint32_t j = 0u; j < K; ++j) {
            if (erased_mask[j] != 0u) continue;
            surv_slots[s_pos] = static_cast<uint16_t>(j);
            surv_log_D[s_pos] =
                compute_bary_log_D_for_surv(coord_of_shard(j), false, c_erased, c_psurv, e_d);
            ++s_pos;
        }
        uint32_t p_added = 0u;
        for (uint32_t r = 0u; r < M && p_added < e_d; ++r) {
            if (erased_mask[K + r] != 0u) continue;
            const uint32_t slot = K + r;
            surv_slots[s_pos] = static_cast<uint16_t>(slot);
            surv_log_D[s_pos] =
                compute_bary_log_D_for_surv(c_psurv[p_added], true, c_erased, c_psurv, e_d);
            ++s_pos;
            ++p_added;
        }

        const size_t strip_cap = (e_d <= 4u) ? size_t{4096u} : size_t{2048u};
        const size_t strip = std::min(shard_bytes, strip_cap) & ~size_t(63u);
        const size_t eff_strip = std::max<size_t>(64u, strip);
        const bool eff_nt = (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0u)
                                ? false
                                : effective_nt_for(shard_bytes, pool);

        auto run_range = [&](size_t off, size_t len) {
            const uint8_t* bsrcs[8];
            uint8_t bcoeffs[8 * 4];
            for (size_t sub = 0u; sub < len; sub += eff_strip) {
                const size_t slen = std::min(eff_strip, len - sub);
                for (uint32_t sb = 0u; sb < s_pos; sb += 8u) {
                    const uint32_t bcnt = std::min<uint32_t>(8u, s_pos - sb);
                    for (uint32_t bi = 0u; bi < bcnt; ++bi) {
                        bsrcs[bi] = shards[surv_slots[sb + bi]];
                    }
                    const bool first = (sb == 0u);
                    const bool last = (sb + bcnt == s_pos);
                    for (uint32_t g = 0u; g < e_d; g += 4u) {
                        const uint32_t g_end = std::min<uint32_t>(e_d, g + 4u);
                        const uint32_t gn = g_end - g;
                        for (uint32_t bi = 0u; bi < bcnt; ++bi) {
                            const uint32_t cs = coord_of_shard(surv_slots[sb + bi]);
                            compute_bary_group_coeffs(cs, surv_log_D[sb + bi], c_erased, log_N, g,
                                                      g_end, bcoeffs + bi * 4u);
                        }
                        dispatch_bary_group_gf8(dsts + g, gn, bsrcs, bcoeffs, bcnt, off + sub, slen,
                                                first, last && eff_nt);
                    }
                }
            }
            if (eff_nt) sfence_x86();
        };

        const size_t num_stripes = shard_bytes / 64u;
        if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
            strategy == ParallelStrategy::SingleThread) {
            run_range(0u, shard_bytes);
        } else {
            pool->dispatch_shard_chunk_parallel(
                num_stripes, [&](const ThreadContext&, size_t sb, size_t se) {
                    if (sb < se) run_range(sb * 64u, (se - sb) * 64u);
                });
        }

        if (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0u) {
            return encode_internal(shards, shards + K, erased_mask + K, shard_bytes, workspace,
                                   pool);
        }
        return CodecStatus::Ok;
    }

    // ========================================================================
    // Stage-3 #1: LowRate Clean-Block Fastpath (0 FWHT, 0 Scaling!)
    // ========================================================================

    // Exact Single-Block Coset Parity fastpath (HighRate, !has_spillover, M == block, 0 erased parities).
    bool find_single_erased_data_block(const uint8_t* erased_mask,
                                       uint32_t erased_par_cnt,
                                       uint32_t& out_blk,
                                       uint32_t& out_lim) const noexcept {
        if (profile != Regime1Profile::HighRate || has_spillover || M != block ||
            erased_par_cnt != 0u) {
            return false;
        }
        const uint32_t T = block;
        uint32_t found_blk = 0u;
        uint32_t lim = 0u;
        for (uint32_t j = 0u; j < K; ++j) {
            if (erased_mask[j] != 0u) {
                const uint32_t blk_id = 1u + (j / T);
                if (found_blk == 0u) {
                    found_blk = blk_id;
                } else if (found_blk != blk_id) {
                    return false;
                }
                lim = (j - (blk_id - 1u) * T) + 1u;
            }
        }
        if (found_blk == 0u || lim == 0u) return false;
        out_blk = found_blk;
        out_lim = lim;
        return true;
    }

    CodecStatus exec_high_single_block(uint8_t* const* shards,
                                       const uint8_t* erased_mask,
                                       uint32_t erased_blk,
                                       uint32_t erased_out_lim,
                                       size_t shard_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool) const {
        const uint32_t T = block;
        const uint32_t num_blocks = n_par / T;
        const uint32_t erased_pos = (erased_blk - 1u) * T;
        const uint32_t erased_shift = erased_blk * T;
        uint8_t* dst_ptrs[128] = {};
        const uint8_t* in_ptrs[256] = {};
        if (!has_gl8_conj) {
            for (uint32_t i = 0u; i < erased_out_lim; ++i) {
                if (erased_mask[erased_pos + i] != 0u) {
                    dst_ptrs[i] = shards[erased_pos + i];
                }
            }
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                if (blk == erased_blk) continue;
                const uint32_t pos = (blk - 1u) * T;
                if (pos >= K) break;
                const uint32_t take = std::min(T, K - pos);
                for (uint32_t i = 0u; i < take; ++i) {
                    in_ptrs[blk * T + i] = shards[pos + i];
                }
            }
        }

        const bool eff_nt = effective_nt_for(shard_bytes, pool);

        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar) {
                uint8_t* acc = slab;
                uint8_t* tmp = slab + static_cast<size_t>(T) * len;

                // Block 0 (all T parity shards) -> acc via IFFT_0.
                if (!has_gl8_conj) {
                    ifft_slab_from_ptrs(acc, shards + K, off, T, 0u, len, T, lt, ts, bar);
                } else {
                    for (uint32_t i = lt; i < T; i += ts) {
                        load_shard_slice(acc + static_cast<size_t>(i) * len, shards[K + i], off,
                                         len);
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
                    ifft_slab(acc, T, 0u, len, T, lt, ts, bar);
                }

                // Accumulate all surviving data blocks blk != erased_blk into acc.
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    if (blk == erased_blk) continue;
                    const uint32_t pos = (blk - 1u) * T;
                    if (pos >= K) break;
                    const uint32_t take = std::min(T, K - pos);
                    const uint32_t shift = blk * T;
                    if (!has_gl8_conj) {
                        ifft_slab_from_ptrs_xor_acc(acc, tmp, in_ptrs + shift, off, T, shift, len,
                                                    take, lt, ts, bar);
                    } else {
                        for (uint32_t i = lt; i < take; i += ts) {
                            load_shard_slice(tmp + static_cast<size_t>(i) * len, shards[pos + i],
                                             off, len);
                        }
                        if (ts > 1u) barrier_sync_r1(bar);
                        ifft_slab(tmp, T, shift, len, take, lt, ts, bar);
                        for (uint32_t i = lt; i < T; i += ts) {
                            xor_mem_avx2(acc + static_cast<size_t>(i) * len,
                                         tmp + static_cast<size_t>(i) * len, len);
                        }
                        if (ts > 1u) barrier_sync_r1(bar);
                    }
                }

                // Output-pruned forward FFT on erased_blk directly into erased data shards.
                if (!has_gl8_conj) {
                    fft_slab_to_ptrs(dst_ptrs, off, acc, T, erased_shift, len, erased_out_lim,
                                     eff_nt, lt, ts, bar);
                } else {
                    fft_slab(acc, T, erased_shift, len, erased_out_lim, lt, ts, bar);
                    for (uint32_t i = lt; i < erased_out_lim; i += ts) {
                        if (erased_mask[erased_pos + i] != 0u) {
                            store_shard_slice(shards[erased_pos + i],
                                              acc + static_cast<size_t>(i) * len, off, len, eff_nt);
                        }
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
                }
            },
            eff_nt);
    }

    uint32_t find_clean_low_parity_block(const uint8_t* erased_mask) const noexcept {
        if (profile != Regime1Profile::LowRate || M == 0u) return 0u;
        const uint32_t P = block;
        const uint32_t mapped_bulk = has_spillover ? bulk_r : M;
        const uint32_t num_full_par_blks = mapped_bulk / P;
        for (uint32_t pb = 0u; pb < num_full_par_blks; ++pb) {
            bool clean = true;
            const uint32_t r0 = pb * P;
            for (uint32_t i = 0u; i < P; ++i) {
                if (erased_mask[K + r0 + i] != 0u) {
                    clean = false;
                    break;
                }
            }
            if (clean) return pb + 1u;
        }
        return 0u;
    }

    CodecStatus exec_low_clean_block(uint8_t* const* shards,
                                     const uint8_t* erased_mask,
                                     uint32_t clean_blk,
                                     size_t shard_bytes,
                                     CodecWorkspace& workspace,
                                     PinnedThreadPool* pool,
                                     DecodeMode mode) const {
        const uint32_t P = block;
        const uint32_t num_blocks = n_par / P;
        const uint32_t mapped_bulk = has_spillover ? bulk_r : M;
        const bool rec_all = (mode == DecodeMode::RecoverAllErased);

        uint32_t b0_out_lim = 0u;
        for (uint32_t j = 0u; j < K; ++j) {
            if (erased_mask[j] != 0u) b0_out_lim = j + 1u;
        }
        if (rec_all && has_spillover) {
            for (uint32_t s = 0u; s < spill; ++s) {
                if (erased_mask[K + bulk_r + s] != 0u) b0_out_lim = K + s + 1u;
            }
        }
        uint32_t last_dirty_blk = 0u;
        if (rec_all) {
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                if (blk == clean_blk) continue;
                const uint32_t p_off = (blk - 1u) * P;
                if (p_off >= mapped_bulk) break;
                const uint32_t take = std::min(P, mapped_bulk - p_off);
                for (uint32_t i = 0u; i < take; ++i) {
                    if (erased_mask[K + p_off + i] != 0u) {
                        last_dirty_blk = blk;
                        break;
                    }
                }
            }
        }

        const uint32_t clean_shift = clean_blk * P;
        const uint32_t clean_p_off = (clean_blk - 1u) * P;
        uint8_t* b0_dst_ptrs[128] = {};
        uint8_t* par_dst_ptrs[256] = {};
        if (!has_gl8_conj) {
            for (uint32_t j = 0u; j < std::min(K, b0_out_lim); ++j) {
                if (erased_mask[j] != 0u) b0_dst_ptrs[j] = shards[j];
            }
            if (rec_all && has_spillover && b0_out_lim > K) {
                for (uint32_t s = 0u; s < spill && (K + s) < b0_out_lim; ++s) {
                    if (erased_mask[K + bulk_r + s] != 0u) {
                        b0_dst_ptrs[K + s] = shards[K + bulk_r + s];
                    }
                }
            }
            if (last_dirty_blk > 0u) {
                for (uint32_t r = 0u; r < mapped_bulk; ++r) {
                    if (erased_mask[K + r] != 0u) par_dst_ptrs[r] = shards[K + r];
                }
            }
        }

        const bool eff_nt = effective_nt_for(shard_bytes, pool);
        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar) {
                uint8_t* coeffs = slab;
                uint8_t* ev = slab + static_cast<size_t>(P) * len;

                if (!has_gl8_conj) {
                    ifft_slab_from_ptrs(coeffs, shards + K + clean_p_off, off, P, clean_shift, len,
                                        P, lt, ts, bar);
                } else {
                    for (uint32_t i = lt; i < P; i += ts) {
                        load_shard_slice(coeffs + static_cast<size_t>(i) * len,
                                         shards[K + clean_p_off + i], off, len);
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
                    ifft_slab(coeffs, P, clean_shift, len, P, lt, ts, bar);
                }

                if (b0_out_lim > 0u) {
                    const bool is_last = (last_dirty_blk == 0u);
                    if (!has_gl8_conj) {
                        if (is_last) {
                            fft_slab_to_ptrs(b0_dst_ptrs, off, coeffs, P, 0u, len, b0_out_lim,
                                             eff_nt, lt, ts, bar);
                        } else {
                            fft_slab_from_src_to_ptrs(b0_dst_ptrs, off, ev, coeffs, P, 0u, len,
                                                      b0_out_lim, eff_nt, lt, ts, bar);
                        }
                    } else {
                        uint8_t* buf = is_last ? coeffs : ev;
                        if (is_last) {
                            fft_slab(coeffs, P, 0u, len, b0_out_lim, lt, ts, bar);
                        } else {
                            fft_slab_from_src(ev, coeffs, P, 0u, len, b0_out_lim, lt, ts, bar);
                        }
                        for (uint32_t j = lt; j < std::min(K, b0_out_lim); j += ts) {
                            if (erased_mask[j] != 0u) {
                                store_shard_slice(shards[j], buf + static_cast<size_t>(j) * len,
                                                  off, len, eff_nt);
                            }
                        }
                        if (rec_all && has_spillover && b0_out_lim > K) {
                            for (uint32_t s = lt; s < spill && (K + s) < b0_out_lim; s += ts) {
                                if (erased_mask[K + bulk_r + s] != 0u) {
                                    store_shard_slice(shards[K + bulk_r + s],
                                                      buf + static_cast<size_t>(K + s) * len, off,
                                                      len, eff_nt);
                                }
                            }
                        }
                        if (ts > 1u) barrier_sync_r1(bar);
                    }
                }

                if (last_dirty_blk > 0u) {
                    for (uint32_t blk = 1u; blk <= last_dirty_blk; ++blk) {
                        if (blk == clean_blk) continue;
                        const uint32_t p_off = (blk - 1u) * P;
                        if (p_off >= mapped_bulk) break;
                        const uint32_t take = std::min(P, mapped_bulk - p_off);
                        uint32_t blk_out = 0u;
                        for (uint32_t i = 0u; i < take; ++i) {
                            if (erased_mask[K + p_off + i] != 0u) blk_out = i + 1u;
                        }
                        if (blk_out == 0u) continue;
                        const bool is_last = (blk == last_dirty_blk);
                        if (!has_gl8_conj) {
                            if (is_last) {
                                fft_slab_to_ptrs(par_dst_ptrs + p_off, off, coeffs, P, blk * P, len,
                                                 blk_out, eff_nt, lt, ts, bar);
                            } else {
                                fft_slab_from_src_to_ptrs(par_dst_ptrs + p_off, off, ev, coeffs, P,
                                                          blk * P, len, blk_out, eff_nt, lt,
                                                          ts, bar);
                            }
                        } else {
                            uint8_t* buf = is_last ? coeffs : ev;
                            if (is_last) {
                                fft_slab(coeffs, P, blk * P, len, blk_out, lt, ts, bar);
                            } else {
                                fft_slab_from_src(ev, coeffs, P, blk * P, len, blk_out, lt, ts,
                                                  bar);
                            }
                            for (uint32_t i = lt; i < blk_out; i += ts) {
                                if (erased_mask[K + p_off + i] != 0u) {
                                    store_shard_slice(shards[K + p_off + i],
                                                      buf + static_cast<size_t>(i) * len, off, len,
                                                      eff_nt);
                                }
                            }
                            if (ts > 1u) barrier_sync_r1(bar);
                        }
                    }
                }
            },
            eff_nt);
    }

    CHEETAH_NOINLINE CodecStatus decode_internal(uint8_t* const* shards,
                                const uint8_t* erased_mask,
                                size_t shard_bytes,
                                CodecWorkspace& workspace,
                                PinnedThreadPool* pool,
                                DecodeMode mode) const {
        uint32_t erased_data_cnt = 0;
        uint32_t erased_par_cnt = 0;
        uint32_t single_erased_idx = 0;
        for (uint32_t i = 0; i < K; ++i) {
            if (erased_mask[i] != 0) {
                ++erased_data_cnt;
                single_erased_idx = i;
            }
        }
        for (uint32_t r = 0; r < M; ++r) {
            if (erased_mask[K + r] != 0) {
                ++erased_par_cnt;
                single_erased_idx = K + r;
            }
        }
        const uint32_t total_erased = erased_data_cnt + erased_par_cnt;
        if (total_erased > M) return CodecStatus::TooManyErasures;
        if (total_erased == 0 || shard_bytes == 0) return CodecStatus::Ok;
        // RecoverDataOnly with pure parity erasures: guaranteed 0-cost no-op!
        if (mode == DecodeMode::RecoverDataOnly && erased_data_cnt == 0) return CodecStatus::Ok;

        // M == 1 RAID-5 fastpath decode (0 workspace required!).
        if (profile == Regime1Profile::HighRate && M == 1u) {
            return exec_raid5_decode(shards, single_erased_idx, shard_bytes, pool);
        }

        const size_t meta_bytes = metadata_scratch_bytes();
        if (workspace.capacity_bytes() < meta_bytes + slab_bytes_for_tile(64u)) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (workspace.data() == nullptr || !is_aligned64_ptr(workspace.data())) {
            return CodecStatus::UnalignedBuffer;
        }

        // Stage-3 #1: 1-Loss Pure-XOR Fastpath (valid whenever zero punctured coordinates exist,
        // incl. 1 parity erasure under RecoverAllErased -> skips full parity re-encode!).
        if (total_erased == 1u && has_zero_punctured()) {
            return exec_raid5_decode(shards, single_erased_idx, shard_bytes, pool);
        }

        // Pure multi-parity erasures under RecoverAllErased: masked parity re-encode!
        if (erased_data_cnt == 0) {
            return encode_internal(shards, shards + K, erased_mask + K, shard_bytes, workspace, pool);
        }

        // Stage-3 #6A: Wider Zero-FWHT Barycentric Streaming (1 <= E_d <= 12, all 4 profiles!).
        if (should_use_direct_bary(erased_data_cnt)) {
            return exec_direct_bary_oneshot(shards, erased_mask, erased_data_cnt, erased_par_cnt,
                                            shard_bytes, workspace, pool, mode);
        }

        if (profile == Regime1Profile::LowRate) {
            const uint32_t clean_blk = find_clean_low_parity_block(erased_mask);
            if (clean_blk != 0u) {
                return exec_low_clean_block(shards, erased_mask, clean_blk, shard_bytes, workspace,
                                            pool, mode);
            }
            return decode_low_alg4(shards, erased_mask, erased_par_cnt, shard_bytes, workspace,
                                   pool, mode);
        }
        if (profile == Regime1Profile::HighRate) {
            uint32_t single_blk = 0u;
            uint32_t single_out_lim = 0u;
            if (find_single_erased_data_block(erased_mask, erased_par_cnt, single_blk,
                                              single_out_lim)) {
                return exec_high_single_block(shards, erased_mask, single_blk, single_out_lim,
                                              shard_bytes, workspace, pool);
            }
            return decode_high_alg5(shards, erased_mask, erased_par_cnt, shard_bytes, workspace,
                                    pool, mode);
        }
        return decode_mid_generic(shards, erased_mask, shard_bytes, workspace, pool, mode);
    }

    CodecStatus decode_high_alg5(uint8_t* const* shards,
                                 const uint8_t* erased_mask,
                                 uint32_t /*erased_par_cnt*/,
                                 size_t shard_bytes,
                                 CodecWorkspace& workspace,
                                 PinnedThreadPool* pool,
                                 DecodeMode mode) const {
        const size_t meta_bytes = metadata_scratch_bytes();
        if (workspace.capacity_bytes() < meta_bytes + slab_bytes_for_tile(64u)) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (workspace.data() == nullptr || !is_aligned64_ptr(workspace.data())) {
            return CodecStatus::UnalignedBuffer;
        }
        const uint32_t T = block;
        const uint32_t num_blocks = n_par / T;
        const uint32_t mapped_k = has_spillover ? bulk_k : K;
        const bool rec_all = (mode == DecodeMode::RecoverAllErased);

        uint8_t* cur = workspace.data();
        uint8_t* erased_parent = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        uint8_t* loc_logs = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        uint8_t* blk0_lam = cur;
        cur += align64(static_cast<size_t>(T) * sizeof(uint8_t));
        HighBlockMeta* blocks = reinterpret_cast<HighBlockMeta*>(cur);
        cur += align64(static_cast<size_t>(num_blocks) * sizeof(HighBlockMeta));
        ErasedItem* erased_items = reinterpret_cast<ErasedItem*>(cur);
        cur += align64(static_cast<size_t>(M) * sizeof(ErasedItem));
        ErasedItem* blk0_items = reinterpret_cast<ErasedItem*>(cur);

        // Unified Zero-Virtual-Padding erased_parent (NO virtual padding up to T!).
        std::memset(erased_parent, 0, n_par);
        uint32_t e_tot = 0u;
        for (uint32_t r = 0u; r < M; ++r) {
            if (erased_mask[K + r] != 0u) {
                erased_parent[r] = 1u;
                ++e_tot;
            }
        }
        if (!has_spillover) {
            for (uint32_t i = M; i < T; ++i) {
                erased_parent[i] = 1u;
                ++e_tot;
            }
        } else {
            for (uint32_t j = 0u; j < spill; ++j) {
                if (erased_mask[bulk_k + j] != 0u) {
                    erased_parent[M + j] = 1u;
                    ++e_tot;
                }
            }
        }
        for (uint32_t j = 0u; j < mapped_k; ++j) {
            if (erased_mask[j] != 0u) {
                erased_parent[T + j] = 1u;
                ++e_tot;
            }
        }
        if (e_tot > T) return CodecStatus::TooManyErasures;

        eval_locator_logs(erased_parent, loc_logs);

        uint32_t blk0_active_lim = 0u;
        uint32_t blk0_item_count = 0u;
        uint32_t blk0_out_lim = 0u;
        for (uint32_t i = 0u; i < T; ++i) {
            if (erased_parent[i] == 0u) {
                blk0_lam[i] = kGF256Tables.exp_table[loc_logs[i]];
                blk0_active_lim = i + 1u;
            } else {
                blk0_lam[i] = 0u;
                if (i < M) {
                    if (rec_all) {
                        const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[i]];
                        blk0_items[blk0_item_count++] = ErasedItem{
                            static_cast<uint16_t>(i), static_cast<uint16_t>(K + i), inv_ld, {0, 0, 0}};
                        blk0_out_lim = i + 1u;
                    }
                } else if (has_spillover && (i - M) < spill) {
                    const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[i]];
                    blk0_items[blk0_item_count++] = ErasedItem{
                        static_cast<uint16_t>(i), static_cast<uint16_t>(bulk_k + (i - M)), inv_ld,
                        {0, 0, 0}};
                    blk0_out_lim = i + 1u;
                }
            }
        }

        // Exact block factor: c_T / S_T(subspace_pt[bm.off]) (exact for gamma != 0!).
        const uint8_t c_t = c[block_dim];
        uint32_t total_erased_items = 0u;
        uint32_t last_erased_blk = 0u;
        blocks[0] = HighBlockMeta{0u, 0u, 0u, 0u, 0u};
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            auto& bm = blocks[blk];
            bm = HighBlockMeta{blk * T, 0u, 0u, total_erased_items, 0u};
            if (bm.off >= T + mapped_k) continue;
            const uint32_t take = std::min(T, (T + mapped_k) - bm.off);
            for (uint32_t i = 0u; i < take; ++i) {
                const uint32_t coord = bm.off + i;
                if (erased_parent[coord] == 0u) bm.surv_in_lim = i + 1u;
                if (erased_mask[coord - T] != 0u) bm.erased_out_lim = i + 1u;
            }
            if (bm.erased_out_lim > 0u) {
                last_erased_blk = blk;
                const uint8_t s_t_shift = eval_s(block_dim, subspace_pt[bm.off]);
                const uint8_t blk_factor = gf256_div(c_t, s_t_shift);
                for (uint32_t i = 0u; i < take; ++i) {
                    const uint32_t coord = bm.off + i;
                    const uint32_t data_j = coord - T;
                    if (erased_mask[data_j] != 0u) {
                        const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[coord]];
                        const uint8_t reveal = gf256_mul(blk_factor, inv_ld);
                        erased_items[total_erased_items++] = ErasedItem{
                            static_cast<uint16_t>(i), static_cast<uint16_t>(data_j), reveal,
                            {0, 0, 0}};
                        ++bm.item_count;
                    }
                }
            }
        }

        const uint8_t* bulk_in_ptrs[256] = {};
        if (!has_gl8_conj) {
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const auto& bm = blocks[blk];
                for (uint32_t i = 0u; i < bm.surv_in_lim; ++i) {
                    const uint32_t coord = bm.off + i;
                    if (erased_parent[coord] == 0u) {
                        bulk_in_ptrs[coord] = shards[coord - T];
                    }
                }
            }
        }

        const bool eff_nt = effective_nt_for(shard_bytes, pool);
        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar) {
                uint8_t* h_later = slab;
                uint8_t* tmp = slab + static_cast<size_t>(T) * len;

                // Step 1: h_later = XOR_{blk>=1} IFFT_blk(ftilde_blk).
                bool acc_init = false;
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    const auto& bm = blocks[blk];
                    if (bm.surv_in_lim == 0u) continue;
                    if (!has_gl8_conj) {
                        if (!acc_init) {
                            ifft_slab_from_ptrs(h_later, bulk_in_ptrs + bm.off, off, T, bm.off, len,
                                                bm.surv_in_lim, lt, ts, bar);
                            acc_init = true;
                        } else {
                            ifft_slab_from_ptrs_xor_acc(h_later, tmp, bulk_in_ptrs + bm.off, off, T,
                                                        bm.off, len, bm.surv_in_lim, lt, ts, bar);
                        }
                    } else {
                        uint8_t* dst_blk = acc_init ? tmp : h_later;
                        for (uint32_t i = lt; i < bm.surv_in_lim; i += ts) {
                            const uint32_t coord = bm.off + i;
                            if (erased_parent[coord] == 0u) {
                                load_shard_slice(dst_blk + static_cast<size_t>(i) * len,
                                                 shards[coord - T], off, len);
                            } else {
                                std::memset(dst_blk + static_cast<size_t>(i) * len, 0, len);
                            }
                        }
                        if (ts > 1u) barrier_sync_r1(bar);
                        ifft_slab(dst_blk, T, bm.off, len, bm.surv_in_lim, lt, ts, bar);
                        if (acc_init) {
                            for (uint32_t i = lt; i < T; i += ts) {
                                xor_mem_avx2(h_later + static_cast<size_t>(i) * len,
                                             tmp + static_cast<size_t>(i) * len, len);
                            }
                            if (ts > 1u) barrier_sync_r1(bar);
                        } else {
                            acc_init = true;
                        }
                    }
                }

                // Step 2: h_on_vt = FFT_0(h_later) (SKIPPED completely when !acc_init! [#2C]).
                if (acc_init) {
                    const uint32_t h_fft_lim = std::max(blk0_active_lim, blk0_out_lim);
                    fft_slab(h_later, T, 0u, len, h_fft_lim, lt, ts, bar);
                    if (blk0_item_count > 0u) {
                        for (uint32_t idx = lt; idx < blk0_item_count; idx += ts) {
                            const uint32_t coord = blk0_items[idx].index;
                            const uint32_t slot = blk0_items[idx].slot;
                            const uint8_t* src_row = h_later + static_cast<size_t>(coord) * len;
                            if (!has_gl8_conj) {
                                copy_mem_avx2(shards[slot] + off, src_row, len);
                            } else {
                                gf256_scale_gl8_store_gfni(shards[slot] + off, src_row, 1u,
                                                           gl8_inv, len, false);
                            }
                        }
                        if (ts > 1u) barrier_sync_r1(bar);
                    }
                    for (uint32_t i = lt; i < blk0_active_lim; i += ts) {
                        uint8_t* row = h_later + static_cast<size_t>(i) * len;
                        if (erased_parent[i] == 0u) {
                            if (i < M) {
                                if (!has_gl8_conj) {
                                    gf256_xor_scale_inplace_gfni(row, shards[K + i] + off,
                                                                 blk0_lam[i], len);
                                } else {
                                    uint8_t* p_tmp = tmp + static_cast<size_t>(i) * len;
                                    load_shard_slice(p_tmp, shards[K + i], off, len);
                                    gf256_xor_scale_inplace_gfni(row, p_tmp, blk0_lam[i], len);
                                }
                            } else if (has_spillover && (i - M) < spill) {
                                const uint32_t sp_slot = bulk_k + (i - M);
                                if (!has_gl8_conj) {
                                    gf256_xor_scale_inplace_gfni(row, shards[sp_slot] + off,
                                                                 blk0_lam[i], len);
                                } else {
                                    uint8_t* p_tmp = tmp + static_cast<size_t>(i) * len;
                                    load_shard_slice(p_tmp, shards[sp_slot], off, len);
                                    gf256_xor_scale_inplace_gfni(row, p_tmp, blk0_lam[i], len);
                                }
                            } else {
                                gf256_scale_mem_gfni(row, row, blk0_lam[i], len);
                            }
                        } else {
                            std::memset(row, 0, len);
                        }
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
                } else {
                    for (uint32_t i = lt; i < blk0_active_lim; i += ts) {
                        uint8_t* row = h_later + static_cast<size_t>(i) * len;
                        if (erased_parent[i] == 0u) {
                            if (i < M) {
                                load_and_scale_shard_slice(row, shards[K + i], off, len,
                                                           blk0_lam[i]);
                            } else if (has_spillover && (i - M) < spill) {
                                load_and_scale_shard_slice(row, shards[bulk_k + (i - M)], off, len,
                                                           blk0_lam[i]);
                            } else {
                                std::memset(row, 0, len);
                            }
                        } else {
                            std::memset(row, 0, len);
                        }
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
                }

                // Step 3: z_coeffs = IFFT_0(z_eval0).
                if (blk0_active_lim > 0u) {
                    ifft_slab(h_later, T, 0u, len, blk0_active_lim, lt, ts, bar);
                } else {
                    for (uint32_t i = lt; i < T; i += ts) {
                        std::memset(h_later + static_cast<size_t>(i) * len, 0, len);
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
                }

                // Step 4a: Evaluate FFT_blk(z_coeffs) ONLY on bulk data blocks with erased data!
                // Keep z_coeffs in h_later IMMUTABLE whenever blk0_item_count > 0 or blk < last_erased_blk!
                for (uint32_t blk = 1u; blk <= last_erased_blk; ++blk) {
                    const auto& bm = blocks[blk];
                    if (bm.erased_out_lim == 0u) continue;
                    const ErasedItem* items = erased_items + bm.item_begin;
                    const bool can_clobber = (blk0_item_count == 0u) && (blk == last_erased_blk);
                    if (use_sparse_block_fft(bm.item_count, T, ts, bar)) {
                        auto bulk_leaf = [&](uint32_t tb, uint8_t* row_ptr) noexcept {
                            scale_and_store_shard_slice(shards[items[tb].slot], row_ptr, off, len,
                                                        items[tb].scale, eff_nt);
                        };
                        if (can_clobber) {
                            fft_sparse_rec(h_later, block_dim, bm.off, len, 0u, items, 0u,
                                           bm.item_count, bulk_leaf);
                        } else {
                            fft_sparse_from_src(tmp, h_later, block_dim, bm.off, len, items,
                                                bm.item_count, bulk_leaf);
                        }
                    } else {
                        uint8_t* eval_buf = can_clobber ? h_later : tmp;
                        if (can_clobber) {
                            fft_slab(h_later, T, bm.off, len, bm.erased_out_lim, lt, ts, bar);
                        } else {
                            fft_slab_from_src(tmp, h_later, T, bm.off, len, bm.erased_out_lim, lt,
                                              ts, bar);
                        }
                        for (uint32_t idx = lt; idx < bm.item_count; idx += ts) {
                            scale_and_store_shard_slice(
                                shards[items[idx].slot],
                                eval_buf + static_cast<size_t>(items[idx].index) * len, off, len,
                                items[idx].scale, eff_nt);
                        }
                        if (ts > 1u) barrier_sync_r1(bar);
                    }
                }

                // Step 4b: Block-0 targets (erased spillover data + erased parities, 0 re-encode!).
                if (blk0_item_count > 0u) {
                    formal_deriv_parallel_r1(h_later, T, len, all_unit_deriv, deriv_scale.data(),
                                             lt, ts, bar);
                    auto emit_b0_row = [&](uint32_t idx, uint8_t* ev_row) noexcept {
                        const uint32_t slot = blk0_items[idx].slot;
                        const uint8_t scale = blk0_items[idx].scale;
                        if (!acc_init) {
                            scale_and_store_shard_slice(shards[slot], ev_row, off, len, scale,
                                                        eff_nt);
                        } else if (!has_gl8_conj) {
                            gf256_scale_xor_mem_gfni(shards[slot] + off, ev_row, scale, len);
                        } else {
                            uint8_t* scratch = tmp + static_cast<size_t>(blk0_items[idx].index) * len;
                            load_shard_slice(scratch, shards[slot], off, len);
                            gf256_scale_xor_mem_gfni(scratch, ev_row, scale, len);
                            store_shard_slice(shards[slot], scratch, off, len, eff_nt);
                        }
                    };
                    if (use_sparse_block_fft(blk0_item_count, T, ts, bar)) {
                        fft_sparse_rec(h_later, block_dim, 0u, len, 0u, blk0_items, 0u,
                                       blk0_item_count, emit_b0_row);
                    } else {
                        fft_slab(h_later, T, 0u, len, blk0_out_lim, lt, ts, bar);
                        for (uint32_t idx = lt; idx < blk0_item_count; idx += ts) {
                            emit_b0_row(idx,
                                        h_later + static_cast<size_t>(blk0_items[idx].index) * len);
                        }
                        if (ts > 1u) barrier_sync_r1(bar);
                    }
                }
            },
            eff_nt);
    }

    CodecStatus decode_low_alg4(uint8_t* const* shards,
                                const uint8_t* erased_mask,
                                uint32_t erased_par_cnt,
                                size_t shard_bytes,
                                CodecWorkspace& workspace,
                                PinnedThreadPool* pool,
                                DecodeMode mode) const {
        const size_t meta_bytes = metadata_scratch_bytes();
        if (workspace.capacity_bytes() < meta_bytes + slab_bytes_for_tile(64u)) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (workspace.data() == nullptr || !is_aligned64_ptr(workspace.data())) {
            return CodecStatus::UnalignedBuffer;
        }
        const uint32_t P = block;
        const uint32_t num_blocks = n_par / P;
        const uint32_t mapped_bulk = has_spillover ? bulk_r : M;
        const bool rec_all_par = (mode == DecodeMode::RecoverAllErased) && (erased_par_cnt > 0u);

        uint8_t* cur = workspace.data();
        uint8_t* erased_parent = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        uint8_t* loc_logs = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        uint8_t* surv_lam = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        ErasedItem* erased_data_items = reinterpret_cast<ErasedItem*>(cur);
        cur += align64(static_cast<size_t>(K) * sizeof(ErasedItem));
        ErasedItem* erased_b0_extra_items = reinterpret_cast<ErasedItem*>(cur);
        cur += align64(static_cast<size_t>(P) * sizeof(ErasedItem));
        LowParBlockMeta* pblks = reinterpret_cast<LowParBlockMeta*>(cur);
        cur += align64(static_cast<size_t>(num_blocks) * sizeof(LowParBlockMeta));
        ErasedItem* erased_par_items = reinterpret_cast<ErasedItem*>(cur);

        std::memset(erased_parent, 0, n_par);
        for (uint32_t j = 0u; j < K; ++j) {
            if (erased_mask[j] != 0u) erased_parent[j] = 1u;
        }
        if (has_spillover) {
            for (uint32_t j = 0u; j < spill; ++j) {
                if (erased_mask[K + bulk_r + j] != 0u) erased_parent[K + j] = 1u;
            }
            for (uint32_t i = K + spill; i < P; ++i) erased_parent[i] = 1u;
            for (uint32_t r = 0u; r < bulk_r; ++r) {
                if (erased_mask[K + r] != 0u) erased_parent[P + r] = 1u;
            }
        } else {
            for (uint32_t r = 0u; r < M; ++r) {
                if (erased_mask[K + r] != 0u) erased_parent[P + r] = 1u;
            }
            for (uint32_t i = P + M; i < n_par; ++i) erased_parent[i] = 1u;
        }

        eval_locator_logs(erased_parent, loc_logs);

        uint32_t blk0_in_lim = 0u;
        uint32_t blk0_data_out_lim = 0u;
        uint32_t n_erased_data = 0u;
        uint32_t n_erased_b0_extra = 0u;
        for (uint32_t j = 0u; j < K; ++j) {
            if (erased_parent[j] == 0u) {
                surv_lam[j] = kGF256Tables.exp_table[loc_logs[j]];
                blk0_in_lim = j + 1u;
            } else {
                blk0_data_out_lim = j + 1u;
                const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[j]];
                erased_data_items[n_erased_data++] = ErasedItem{
                    static_cast<uint16_t>(j), static_cast<uint16_t>(j), inv_ld, {0, 0, 0}};
            }
        }
        if (has_spillover) {
            for (uint32_t j = 0u; j < spill; ++j) {
                const uint32_t coord = K + j;
                if (erased_parent[coord] == 0u) {
                    surv_lam[coord] = kGF256Tables.exp_table[loc_logs[coord]];
                    blk0_in_lim = coord + 1u;
                } else {
                    const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[coord]];
                    erased_b0_extra_items[n_erased_b0_extra++] = ErasedItem{
                        static_cast<uint16_t>(coord), static_cast<uint16_t>(K + bulk_r + j),
                        inv_ld, {0, 0, 0}};
                }
            }
            for (uint32_t i = K + spill; i < P; ++i) {
                const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[i]];
                erased_b0_extra_items[n_erased_b0_extra++] =
                    ErasedItem{static_cast<uint16_t>(i), UINT16_MAX, inv_ld, {0, 0, 0}};
            }
        }

        const uint8_t c_k = c[block_dim];
        uint32_t total_par_items = 0u;
        uint32_t last_dirty_par_blk = 0u;
        pblks[0] = LowParBlockMeta{0u, 0u, 0u, 0u, 0u, 0u, {0, 0, 0}};
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            auto& pb = pblks[blk];
            pb = LowParBlockMeta{blk * P, 0u, 0u, total_par_items, 0u, 0u, {0, 0, 0}};
            if (pb.off >= P + mapped_bulk) continue;
            const uint32_t take = std::min(P, (P + mapped_bulk) - pb.off);
            for (uint32_t i = 0u; i < take; ++i) {
                const uint32_t coord = pb.off + i;
                if (erased_parent[coord] == 0u) {
                    surv_lam[coord] = kGF256Tables.exp_table[loc_logs[coord]];
                    pb.in_lim = i + 1u;
                } else {
                    pb.erased_out_lim = i + 1u;
                    erased_par_items[total_par_items++] = ErasedItem{
                        static_cast<uint16_t>(i), static_cast<uint16_t>(K + (coord - P)), 1u,
                        {0, 0, 0}};
                    ++pb.item_count;
                }
            }
            if (pb.erased_out_lim > 0u) last_dirty_par_blk = blk;
            if (pb.in_lim > 0u) {
                const uint8_t s_shift = eval_s(block_dim, subspace_pt[pb.off]);
                pb.factor = gf256_div(c_k, s_shift);
            }
        }
        const uint32_t b0_out_lim = (rec_all_par && has_spillover) ? P : blk0_data_out_lim;
        uint8_t* dirty_par_ptrs[256] = {};
        if (!has_gl8_conj && rec_all_par && last_dirty_par_blk > 0u) {
            for (uint32_t r = 0u; r < mapped_bulk; ++r) {
                if (erased_mask[K + r] != 0u) dirty_par_ptrs[r] = shards[K + r];
            }
        }

        const bool eff_nt = effective_nt_for(shard_bytes, pool);
        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar) {
                uint8_t* g = slab;
                uint8_t* tmp = slab + static_cast<size_t>(P) * len;

                // Step 1: Block 0 survivors (data + surviving spillover) -> IFFT + FormalDeriv.
                if (blk0_in_lim > 0u) {
                    for (uint32_t i = lt; i < blk0_in_lim; i += ts) {
                        if (erased_parent[i] == 0u) {
                            const uint32_t slot = (i < K) ? i : (K + bulk_r + (i - K));
                            load_and_scale_shard_slice(g + static_cast<size_t>(i) * len,
                                                       shards[slot], off, len, surv_lam[i]);
                        } else {
                            std::memset(g + static_cast<size_t>(i) * len, 0, len);
                        }
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
                    ifft_slab(g, P, 0u, len, blk0_in_lim, lt, ts, bar);
                    formal_deriv_parallel_r1(g, P, len, all_unit_deriv, deriv_scale.data(), lt, ts,
                                             bar);
                } else {
                    for (uint32_t i = lt; i < P; i += ts) {
                        std::memset(g + static_cast<size_t>(i) * len, 0, len);
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
                }

                // Step 2: Weighted later bulk parity blocks g ^= factor_b * IFFT_b(y_b).
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    const auto& pb = pblks[blk];
                    if (pb.in_lim == 0u) continue;
                    for (uint32_t i = lt; i < pb.in_lim; i += ts) {
                        const uint32_t coord = pb.off + i;
                        if (erased_parent[coord] == 0u) {
                            load_and_scale_shard_slice(tmp + static_cast<size_t>(i) * len,
                                                       shards[K + (coord - P)], off, len,
                                                       surv_lam[coord]);
                        } else {
                            std::memset(tmp + static_cast<size_t>(i) * len, 0, len);
                        }
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
                    ifft_slab(tmp, P, pb.off, len, pb.in_lim, lt, ts, bar);
                    for (uint32_t i = lt; i < P; i += ts) {
                        gf256_scale_xor_mem_gfni(g + static_cast<size_t>(i) * len,
                                                 tmp + static_cast<size_t>(i) * len, pb.factor,
                                                 len);
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
                }

                // Step 3: Evaluate Block 0 -> recover erased data (+ spillover/punctured if rec_all_par!).
                if (!rec_all_par && use_sparse_block_fft(n_erased_data, P, ts, bar)) {
                    fft_sparse_rec(g, block_dim, 0u, len, 0u, erased_data_items, 0u, n_erased_data,
                                   [&](uint32_t tb, uint8_t* row_ptr) noexcept {
                                       scale_and_store_shard_slice(shards[erased_data_items[tb].slot],
                                                                   row_ptr, off, len,
                                                                   erased_data_items[tb].scale,
                                                                   eff_nt);
                                   });
                    return;
                }
                fft_slab(g, P, 0u, len, b0_out_lim, lt, ts, bar);
                if (rec_all_par && last_dirty_par_blk > 0u) {
                    // Populate tmp directly in internal GL8-fwd space -> zero NT-store readback hazard!
                    const uint32_t b0_surv_lim = has_spillover ? (K + spill) : K;
                    for (uint32_t i = lt; i < b0_surv_lim; i += ts) {
                        if (erased_parent[i] == 0u) {
                            const uint32_t slot = (i < K) ? i : (K + bulk_r + (i - K));
                            load_shard_slice(tmp + static_cast<size_t>(i) * len, shards[slot], off,
                                             len);
                        }
                    }
                    for (uint32_t idx = lt; idx < n_erased_data; idx += ts) {
                        const uint32_t j = erased_data_items[idx].index;
                        uint8_t* dst_tmp = tmp + static_cast<size_t>(j) * len;
                        gf256_scale_mem_gfni(dst_tmp, g + static_cast<size_t>(j) * len,
                                             erased_data_items[idx].scale, len);
                        store_shard_slice(shards[j], dst_tmp, off, len, eff_nt);
                    }
                    if (has_spillover) {
                        for (uint32_t idx = lt; idx < n_erased_b0_extra; idx += ts) {
                            const auto& it = erased_b0_extra_items[idx];
                            uint8_t* dst_tmp = tmp + static_cast<size_t>(it.index) * len;
                            gf256_scale_mem_gfni(dst_tmp, g + static_cast<size_t>(it.index) * len,
                                                 it.scale, len);
                            if (it.slot != UINT16_MAX) {
                                store_shard_slice(shards[it.slot], dst_tmp, off, len, eff_nt);
                            }
                        }
                    }
                    if (ts > 1u) barrier_sync_r1(bar);

                    // Step 4: Direct Zero-Cauchy / Zero-MiniLCH dirty bulk parity recovery!
                    ifft_slab(tmp, P, 0u, len, has_spillover ? P : K, lt, ts, bar);

                    for (uint32_t blk = 1u; blk <= last_dirty_par_blk; ++blk) {
                        const auto& pb = pblks[blk];
                        if (pb.erased_out_lim == 0u) continue;
                        const ErasedItem* pitems = erased_par_items + pb.item_begin;
                        const bool is_last = (blk == last_dirty_par_blk);
                        if (use_sparse_block_fft(pb.item_count, P, ts, bar)) {
                            auto par_leaf = [&](uint32_t tb, uint8_t* row_ptr) noexcept {
                                store_shard_slice(shards[pitems[tb].slot], row_ptr, off, len,
                                                  eff_nt);
                            };
                            if (is_last) {
                                fft_sparse_rec(tmp, block_dim, pb.off, len, 0u, pitems, 0u,
                                               pb.item_count, par_leaf);
                            } else {
                                fft_sparse_from_src(g, tmp, block_dim, pb.off, len, pitems,
                                                    pb.item_count, par_leaf);
                            }
                        } else if (!has_gl8_conj) {
                            uint8_t* const* blk_dst = dirty_par_ptrs + (pb.off - P);
                            if (is_last) {
                                fft_slab_to_ptrs(blk_dst, off, tmp, P, pb.off, len,
                                                 pb.erased_out_lim, eff_nt, lt, ts, bar);
                            } else {
                                fft_slab_from_src_to_ptrs(blk_dst, off, g, tmp, P, pb.off, len,
                                                          pb.erased_out_lim, eff_nt, lt, ts,
                                                          bar);
                            }
                        } else {
                            uint8_t* ev_buf = is_last ? tmp : g;
                            if (is_last) {
                                fft_slab(tmp, P, pb.off, len, pb.erased_out_lim, lt, ts, bar);
                            } else {
                                fft_slab_from_src(g, tmp, P, pb.off, len, pb.erased_out_lim, lt,
                                                  ts, bar);
                            }
                            for (uint32_t idx = lt; idx < pb.item_count; idx += ts) {
                                store_shard_slice(
                                    shards[pitems[idx].slot],
                                    ev_buf + static_cast<size_t>(pitems[idx].index) * len, off,
                                    len, eff_nt);
                            }
                            if (ts > 1u) barrier_sync_r1(bar);
                        }
                    }
                } else {
                    for (uint32_t idx = lt; idx < n_erased_data; idx += ts) {
                        const uint32_t j = erased_data_items[idx].index;
                        scale_and_store_shard_slice(shards[j], g + static_cast<size_t>(j) * len,
                                                    off, len, erased_data_items[idx].scale, eff_nt);
                    }
                    if (rec_all_par && has_spillover) {
                        for (uint32_t idx = lt; idx < n_erased_b0_extra; idx += ts) {
                            const auto& it = erased_b0_extra_items[idx];
                            if (it.slot != UINT16_MAX) {
                                scale_and_store_shard_slice(shards[it.slot],
                                                            g + static_cast<size_t>(it.index) * len,
                                                            off, len, it.scale, eff_nt);
                            }
                        }
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
                }
            },
            eff_nt);
    }

    CodecStatus decode_mid_generic(uint8_t* const* shards,
                                   const uint8_t* erased_mask,
                                   size_t shard_bytes,
                                   CodecWorkspace& workspace,
                                   PinnedThreadPool* pool,
                                   DecodeMode mode) const {
        const size_t meta_bytes = metadata_scratch_bytes();
        if (workspace.capacity_bytes() < meta_bytes + slab_bytes_for_tile(64u)) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (workspace.data() == nullptr || !is_aligned64_ptr(workspace.data())) {
            return CodecStatus::UnalignedBuffer;
        }

        uint8_t* cur = workspace.data();
        uint8_t* erased_parent = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        uint8_t* loc_logs = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        uint8_t* surv_lam = cur;
        cur += align64(static_cast<size_t>(N) * sizeof(uint8_t));
        ErasedItem* recover_items = reinterpret_cast<ErasedItem*>(cur);

        std::memset(erased_parent, 0, n_par);
        for (uint32_t i = 0; i < N; ++i) {
            if (erased_mask[i] != 0) erased_parent[i] = 1;
        }
        for (uint32_t i = N; i < n_par; ++i) erased_parent[i] = 1;

        eval_locator_logs(erased_parent, loc_logs);

        const uint32_t recover_cap = (mode == DecodeMode::RecoverDataOnly) ? K : N;
        uint32_t in_lim = 0;
        uint32_t out_lim = 0;
        uint32_t n_rec = 0;
        for (uint32_t i = 0; i < N; ++i) {
            if (erased_parent[i] == 0) {
                surv_lam[i] = kGF256Tables.exp_table[loc_logs[i]];
                in_lim = i + 1u;
            } else if (i < recover_cap) {
                out_lim = i + 1u;
                const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[i]];
                recover_items[n_rec++] = ErasedItem{
                    static_cast<uint16_t>(i), static_cast<uint16_t>(i), inv_ld, {0, 0, 0}};
            }
        }
        if (n_rec == 0) return CodecStatus::Ok;

        const bool eff_nt = effective_nt_for(shard_bytes, pool);
        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar) {
                for (uint32_t i = lt; i < n_par; i += ts) {
                    if (i < in_lim && erased_parent[i] == 0) {
                        load_and_scale_shard_slice(slab + static_cast<size_t>(i) * len,
                                                   shards[i], off, len, surv_lam[i]);
                    } else {
                        std::memset(slab + static_cast<size_t>(i) * len, 0, len);
                    }
                }
                if (ts > 1u) barrier_sync_r1(bar);
                ifft_slab(slab, n_par, 0u, len, in_lim, lt, ts, bar);
                formal_deriv_parallel_r1(slab, n_par, len, all_unit_deriv, deriv_scale.data(),
                                         lt, ts, bar);
                fft_slab(slab, n_par, 0u, len, out_lim, lt, ts, bar);
                for (uint32_t idx = lt; idx < n_rec; idx += ts) {
                    const uint32_t shard_i = recover_items[idx].index;
                    scale_and_store_shard_slice(shards[shard_i],
                                                slab + static_cast<size_t>(shard_i) * len, off,
                                                len, recover_items[idx].scale, eff_nt);
                }
                if (ts > 1u) barrier_sync_r1(bar);
            },
            eff_nt);
    }
};

// ============================================================================
// Public Regime1GF256LCH Wrapper & Factory
// ============================================================================

Regime1GF256LCH::Regime1GF256LCH(const ScheduleConfig& config,
                                 bool use_nt_stores,
                                 Regime1Profile force_profile)
    : cfg_(config), impl_(std::make_unique<Impl>()) {
    if (config.N == 0 || config.K == 0 || config.K > config.N || config.N > kOrder8) {
        throw std::invalid_argument("Regime1GF256LCH requires 1 <= K <= N <= 256");
    }
    cfg_.family = CodecFamily::Regime1_LCH_GF256;
    cfg_.M = config.N - config.K;
    cfg_.symbol_bits = 8;
    cfg_.chunk_bytes = static_cast<uint32_t>(clamp_tile_bytes(config.chunk_bytes));
    cfg_.num_threads = std::max<uint32_t>(1u, config.num_threads);
    if (cfg_.basis.gl8_conjugation == 0) cfg_.basis.gl8_conjugation = kGF256AffineIdentity;

    bool all_basis_zero = true;
    for (uint32_t v : cfg_.basis.basis_vectors) {
        if (v != 0) {
            all_basis_zero = false;
            break;
        }
    }
    // Populate default Cantor-8 ONLY when basis.dim == 0 or AlgebraicBasis was left at its
    // untouched default-constructed state (dim == 8, field_bits == 8, !is_standard_cantor,
    // all basis_vectors == 0). Preserve caller-supplied affine_shift; invalid custom bases
    // (e.g. basis_vectors[0] == 0 with dim > 0, or dim > 8) throw std::invalid_argument!
    if (cfg_.basis.dim == 0 ||
        (cfg_.basis.dim == 8 && cfg_.basis.field_bits == 8 && !cfg_.basis.is_standard_cantor &&
         all_basis_zero)) {
        cfg_.basis.field_bits = 8;
        cfg_.basis.frobenius_degree = 1;
        cfg_.basis.dim = 8;
        cfg_.basis.phi8_invariant_dim = 0;
        cfg_.basis.is_standard_cantor = true;
        cfg_.basis.f4_stage_pair_mask = 0x0Fu;
        for (uint32_t j = 0; j < 8; ++j) {
            cfg_.basis.basis_vectors[j] = kCantor8[j];
        }
    }

    impl_->init(cfg_, use_nt_stores, force_profile);
}

Regime1GF256LCH::~Regime1GF256LCH() = default;

size_t Regime1GF256LCH::workspace_bytes(size_t shard_bytes) const noexcept {
    return impl_->required_workspace_bytes(shard_bytes);
}

size_t Regime1GF256LCH::verify_workspace_bytes(size_t shard_bytes) const noexcept {
    if (cfg_.M == 0u || shard_bytes == 0u) return 0u;
    if (impl_->profile == Regime1Profile::HighRate && cfg_.M == 1u) return 0u;
    const size_t v_tile_cap = compute_verify_tile_cap(
        static_cast<size_t>(cfg_.M), size_t{64u}, static_cast<size_t>(impl_->block));
    const size_t v_tile = std::min(shard_bytes, v_tile_cap);
    const size_t enc_ws = impl_->required_workspace_bytes(v_tile);
    if (enc_ws == kWorkspaceOverflow) return kWorkspaceOverflow;
    size_t aligned = 0u;
    if (!checked_align64_sz(enc_ws, aligned)) return kWorkspaceOverflow;
    return aligned;
}

CodecStatus Regime1GF256LCH::encode(const uint8_t* const* data_shards,
                                    uint8_t* const* parity_shards,
                                    size_t shard_bytes,
                                    CodecWorkspace& workspace,
                                    PinnedThreadPool* pool) const {
    if ((shard_bytes & 63u) != 0) return CodecStatus::InvalidArguments;
    if (cfg_.M == 0 || shard_bytes == 0) return CodecStatus::Ok;
    if (!data_shards || !parity_shards) return CodecStatus::InvalidArguments;
    for (uint32_t j = 0; j < cfg_.K; ++j) {
        if (!data_shards[j]) return CodecStatus::InvalidArguments;
        if (!is_aligned64_ptr(data_shards[j])) return CodecStatus::UnalignedBuffer;
    }
    for (uint32_t r = 0; r < cfg_.M; ++r) {
        if (!parity_shards[r]) return CodecStatus::InvalidArguments;
        if (!is_aligned64_ptr(parity_shards[r])) return CodecStatus::UnalignedBuffer;
    }
    return impl_->encode_internal(data_shards, parity_shards, nullptr, shard_bytes, workspace, pool);
}

CodecStatus Regime1GF256LCH::decode(uint8_t* const* shards,
                                    const uint8_t* erased_mask,
                                    size_t shard_bytes,
                                    CodecWorkspace& workspace,
                                    PinnedThreadPool* pool,
                                    DecodeMode mode) const {
    if ((shard_bytes & 63u) != 0 || !shards || !erased_mask) {
        return CodecStatus::InvalidArguments;
    }
    if (mode != DecodeMode::RecoverAllErased && mode != DecodeMode::RecoverDataOnly) {
        return CodecStatus::InvalidArguments;
    }
    for (uint32_t i = 0; i < cfg_.N; ++i) {
        const bool need =
            (erased_mask[i] == 0) || (mode == DecodeMode::RecoverAllErased) || (i < cfg_.K);
        if (need) {
            if (!shards[i]) return CodecStatus::InvalidArguments;
            if (shard_bytes > 0u && !is_aligned64_ptr(shards[i])) {
                return CodecStatus::UnalignedBuffer;
            }
        }
    }
    return impl_->decode_internal(shards, erased_mask, shard_bytes, workspace, pool, mode);
}

ShardECWireDescriptor Regime1GF256LCH::describe_shard_ec() const noexcept {
    ShardECWireDescriptor d{};
    d.family = ShardECFamily::Regime1GF8LCH;
    d.supports_verify = (impl_->M > 0u);
    d.supports_correct = (impl_->M > 0u && !impl_->has_gl8_conj &&
                          impl_->profile != Regime1Profile::MidRateFull);
    d.field_bits = 8u;
    d.sym_bytes = 1u;
    d.packet_bytes = 64u;
    d.planar_altmap = false;
    d.K = impl_->K;
    d.R = impl_->M;
    d.N = impl_->N;
    d.T = impl_->block;
    d.n_par = impl_->n_par;
    d.eff_cap = kOrder8;
    d.bulk_k = impl_->bulk_k;
    d.bulk_r = impl_->bulk_r;
    d.spill_count = impl_->spill;
    d.is_highrate = (impl_->profile == Regime1Profile::HighRate);
    d.is_midrate_full = (impl_->profile == Regime1Profile::MidRateFull);
    d.has_spillover = impl_->has_spillover;
    d.has_zero_punctured = impl_->has_zero_punctured();
    d.use_minilch = (impl_->spill_mode == SpilloverMode::MiniLCH);
    d.is_raid5 = (impl_->profile == Regime1Profile::HighRate && impl_->M == 1u);
    bool is_std = (impl_->gamma == 0u);
    for (uint32_t j = 0u; j < 8u; ++j) {
        d.basis_v[j] = impl_->basis_v[j];
        if (impl_->basis_v[j] != kCantor8[j]) is_std = false;
    }
    d.use_standard_cantor = is_std;
    d.gamma = impl_->gamma;
    d.basis_dim = 8u;
    d.has_gl8_conj = impl_->has_gl8_conj;
    d.gl8_fwd = impl_->gl8_fwd;
    d.gl8_inv = impl_->gl8_inv;
    d.max_threads = impl_->num_threads_hint;
    d.hw_ccds = impl_->hw_num_ccds;
    d.spill_mini_lam_surv_8 =
        impl_->spill_mini_lam_surv.empty() ? nullptr : impl_->spill_mini_lam_surv.data();
    d.spill_mini_inv_lam_d_8 =
        impl_->spill_mini_inv_lam_d.empty() ? nullptr : impl_->spill_mini_inv_lam_d.data();
    return d;
}

CodecStatus Regime1GF256LCH::verify_fused(const void* const* original_data,
                                          const void* const* recovery_data,
                                          size_t shard_bytes,
                                          CodecWorkspace& workspace,
                                          bool& out_match,
                                          PinnedThreadPool* pool,
                                          bool prevalidated) const {
    out_match = false;
    if ((shard_bytes & 63u) != 0u || !original_data || !recovery_data) {
        return CodecStatus::InvalidArguments;
    }
    if (cfg_.M == 0u) return CodecStatus::UnsupportedConfig;
    if (shard_bytes == 0u) {
        out_match = true;
        return CodecStatus::Ok;
    }
    const uint8_t* d_ptrs[256];
    const uint8_t* p_ptrs[256];
    for (uint32_t j = 0u; j < cfg_.K; ++j) {
        if (!prevalidated) {
            if (!original_data[j]) return CodecStatus::InvalidArguments;
            if (!is_aligned64_ptr(original_data[j])) return CodecStatus::UnalignedBuffer;
        }
        d_ptrs[j] = static_cast<const uint8_t*>(original_data[j]);
    }
    for (uint32_t r = 0u; r < cfg_.M; ++r) {
        if (!prevalidated) {
            if (!recovery_data[r]) return CodecStatus::InvalidArguments;
            if (!is_aligned64_ptr(recovery_data[r])) return CodecStatus::UnalignedBuffer;
        }
        p_ptrs[r] = static_cast<const uint8_t*>(recovery_data[r]);
    }
    return impl_->verify_fused_internal(d_ptrs, p_ptrs, shard_bytes, workspace, out_match, pool);
}

CodecStatus Regime1GF256LCH::encode_slice_zero_null(const void* const* data_shards,
                                                    size_t byte_offset,
                                                    uint8_t* const* parity_out,
                                                    size_t slice_bytes,
                                                    CodecWorkspace& workspace,
                                                    PinnedThreadPool* pool) const {
    size_t slice_end = 0u;
    if ((slice_bytes & 63u) != 0u || (byte_offset & 63u) != 0u || !data_shards || !parity_out ||
        !checked_add_sz(byte_offset, slice_bytes, slice_end)) {
        return CodecStatus::InvalidArguments;
    }
    if (cfg_.M == 0u || slice_bytes == 0u) return CodecStatus::Ok;
    for (uint32_t r = 0u; r < cfg_.M; ++r) {
        if (!parity_out[r]) return CodecStatus::InvalidArguments;
        if (!is_aligned64_ptr(parity_out[r])) return CodecStatus::UnalignedBuffer;
    }
    const uint8_t* d_ptrs[256];
    for (uint32_t j = 0u; j < cfg_.K; ++j) {
        if (data_shards[j] != nullptr && !is_aligned64_ptr(data_shards[j])) {
            return CodecStatus::UnalignedBuffer;
        }
        d_ptrs[j] = static_cast<const uint8_t*>(data_shards[j]);
    }
    return impl_->encode_internal(d_ptrs, parity_out, nullptr, slice_bytes, workspace, pool,
                                  byte_offset, /*allow_null_data=*/true, /*allow_nt=*/false);
}

bool Regime1GF256LCH::lch_block_fft(uint8_t* slab,
                                    uint32_t block_idx,
                                    size_t stride,
                                    bool inverse,
                                    PinnedThreadPool* pool) const noexcept {
    if (!slab || (stride & 63u) != 0u || stride == 0u || impl_->M == 0u ||
        impl_->profile == Regime1Profile::MidRateFull || impl_->has_gl8_conj) {
        return false;
    }
    const uint32_t T = impl_->block;
    if (T == 0u || static_cast<uint64_t>(block_idx) * T >= impl_->n_par) return false;
    const uint32_t shift = block_idx * T;
    const uint64_t slab_bytes = static_cast<uint64_t>(T) * static_cast<uint64_t>(stride);
    const uint64_t min_par =
        pool ? std::max<uint64_t>(uint64_t{512u} * 1024u,
                                  uint64_t{16u} * 1024u * static_cast<uint64_t>(pool->num_threads()))
             : uint64_t{0u};
    if (!pool || pool->num_threads() <= 1u || T <= 4u || slab_bytes < min_par) {
        if (inverse) impl_->ifft_slab(slab, T, shift, stride, T, 0u, 1u, nullptr);
        else impl_->fft_slab(slab, T, shift, stride, T, 0u, 1u, nullptr);
    } else {
        pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
            if (inverse) {
                impl_->ifft_slab(slab, T, shift, stride, T, ctx.global_tid, ctx.num_threads,
                                 ctx.global_barrier);
            } else {
                impl_->fft_slab(slab, T, shift, stride, T, ctx.global_tid, ctx.num_threads,
                                ctx.global_barrier);
            }
        });
    }
    return true;
}

bool Regime1GF256LCH::lch_formal_deriv(uint8_t* slab,
                                       size_t stride,
                                       PinnedThreadPool* pool) const noexcept {
    if (!slab || (stride & 63u) != 0u || stride == 0u || impl_->M == 0u ||
        impl_->profile == Regime1Profile::MidRateFull || impl_->has_gl8_conj) {
        return false;
    }
    const uint32_t T = impl_->block;
    const uint64_t slab_bytes = static_cast<uint64_t>(T) * static_cast<uint64_t>(stride);
    const uint64_t min_par =
        pool ? std::max<uint64_t>(uint64_t{512u} * 1024u,
                                  uint64_t{16u} * 1024u * static_cast<uint64_t>(pool->num_threads()))
             : uint64_t{0u};
    if (!pool || pool->num_threads() <= 1u || T <= 4u || slab_bytes < min_par) {
        formal_deriv_parallel_r1(slab, T, stride, impl_->all_unit_deriv,
                                 impl_->deriv_scale.data(), 0u, 1u, nullptr);
    } else {
        pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
            formal_deriv_parallel_r1(slab, T, stride, impl_->all_unit_deriv,
                                     impl_->deriv_scale.data(), ctx.global_tid, ctx.num_threads,
                                     ctx.global_barrier);
        });
    }
    return true;
}

std::vector<uint8_t> Regime1GF256LCH::systematic_eval_points() const {
    std::vector<uint8_t> pts;
    pts.reserve(cfg_.N);
    if (cfg_.M == 0 || impl_->profile == Regime1Profile::MidRateFull) {
        for (uint32_t i = 0; i < cfg_.N; ++i) pts.push_back(impl_->omega_pt[i]);
    } else {
        for (uint32_t s = 0; s < cfg_.N; ++s) {
            pts.push_back(impl_->omega_pt[impl_->coord_of_shard(s)]);
        }
    }
    return pts;
}

Regime1Profile Regime1GF256LCH::profile() const noexcept { return impl_->profile; }

bool Regime1GF256LCH::is_unshortened() const noexcept {
    if (cfg_.M == 0 || impl_->profile == Regime1Profile::MidRateFull) return true;
    if (impl_->profile == Regime1Profile::HighRate) {
        return impl_->has_spillover ? (cfg_.N == impl_->n_par)
                                    : ((impl_->block + cfg_.K) == impl_->n_par);
    }
    return impl_->has_spillover ? true : (cfg_.K == impl_->block);
}

uint32_t Regime1GF256LCH::parent_size() const noexcept { return impl_->n_par; }
uint32_t Regime1GF256LCH::block_size() const noexcept { return impl_->block; }
uint32_t Regime1GF256LCH::f4_pair_mask() const noexcept { return impl_->f4_mask; }
bool Regime1GF256LCH::use_nt_stores() const noexcept { return impl_->use_nt_stores; }

std::unique_ptr<IErasureCodec> make_regime1_codec(const ScheduleConfig& config) {
    return std::make_unique<Regime1GF256LCH>(config);
}

}  // namespace cheetah_core

#endif  // defined(__x86_64__) || defined(_M_X64)
