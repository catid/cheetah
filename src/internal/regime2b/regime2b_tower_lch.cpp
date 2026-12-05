#if defined(__x86_64__) || defined(_M_X64)

#include "fafft/regime2b_tower_lch.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include "regime2b_kernels_gfni.hpp"
#include <mutex>
#include <stdexcept>
#include <vector>

namespace fafft {

namespace {

using namespace fafft::r2b_gfni;

constexpr size_t kMinTileBytes = 64;
constexpr size_t kDefaultChunkBytes = 4096;
constexpr uint32_t kOrder16 = 65536;
constexpr uint32_t kModulus16 = 65535;
constexpr std::array<uint8_t, 8> kCantor8 = {
    0x01, 0xBC, 0x5C, 0x0C, 0xAE, 0x5A, 0x0E, 0x84
};

inline uint32_t next_pow2_u32(uint32_t x) noexcept {
    if (x <= 1u) return 1u;
    return uint32_t{1} << (32u - static_cast<uint32_t>(std::countl_zero(x - 1u)));
}

inline uint32_t log2_pow2_u32(uint32_t x) noexcept {
    return (x <= 1u) ? 0u : static_cast<uint32_t>(std::countr_zero(x));
}

inline size_t align64(size_t x) noexcept {
    return (x + 63u) & ~size_t(63u);
}

inline uint32_t cached_hw_num_ccds() noexcept {
    static const uint32_t kCcds =
        std::max<uint32_t>(1u, static_cast<uint32_t>(discover_topology().num_ccds));
    return kCcds;
}

inline size_t cached_hw_l3_bytes_per_ccd() noexcept {
    static const size_t kL3Bytes = []() -> size_t {
        const size_t probed = discover_topology().caches.l3_bytes_per_ccd;
        return (probed >= (1ULL << 20)) ? probed : (32ULL << 20);
    }();
    return kL3Bytes;
}

inline size_t cached_hw_l2_bytes() noexcept {
    static const size_t kL2Bytes = []() -> size_t {
        const size_t probed = discover_topology().caches.l2_bytes;
        return (probed >= (256ULL << 10)) ? probed : (1024ULL << 10);
    }();
    return kL2Bytes;
}

inline size_t clamp_tile_bytes(size_t req) noexcept {
    size_t c = (req == 0) ? kDefaultChunkBytes : req;
    c = (c + 63u) & ~size_t(63u);
    return std::max<size_t>(kMinTileBytes, c);
}

inline uint32_t add_mod_65535(uint32_t a, uint32_t b) noexcept {
    const uint32_t s = a + b;
    return (s >= kModulus16) ? (s - kModulus16) : s;
}

inline uint32_t sub_mod_65535(uint32_t a, uint32_t b) noexcept {
    return (a >= b) ? (a - b) : (a + kModulus16 - b);
}

// Division-free exact product mod 65535 = 2^16 - 1 (inputs in [0, 65534]).
inline uint16_t mul_mod_65535(uint16_t a, uint16_t b) noexcept {
    const uint32_t p = static_cast<uint32_t>(a) * static_cast<uint32_t>(b);
    uint32_t t = (p & 0xFFFFu) + (p >> 16);
    t = (t & 0xFFFFu) + (t >> 16);
    if (t >= kModulus16) t -= kModulus16;
    return static_cast<uint16_t>(t);
}

// Scalar lower FWHT stages (dist in {1, 2, 4, 8}), kept scalar to avoid partial-vector spills.
CHEETAH_NOINLINE_NOVEC void fwht_mod_65535_small(
    uint16_t* data, uint32_t n) noexcept {
    const uint32_t max_d = std::min<uint32_t>(n, 16u);
    for (uint32_t dist = 1u; dist < max_d; dist <<= 1) {
        const uint32_t step = dist << 1;
        for (uint32_t base = 0; base < n; base += step) {
            for (uint32_t j = 0; j < dist; ++j) {
                const uint32_t a = data[base + j];
                const uint32_t b = data[base + j + dist];
                data[base + j] = static_cast<uint16_t>(add_mod_65535(a, b));
                data[base + j + dist] = static_cast<uint16_t>(sub_mod_65535(a, b));
            }
        }
    }
}

inline void fwht_mod_65535(uint16_t* data, uint32_t n) noexcept {
    if (n <= 1u) return;
    fwht_mod_65535_small(data, n);
    if (n >= 32u) {
        fwht_mod_65535_avx2(data, n);
    }
}


CHEETAH_NOINLINE_NOVEC uint16_t find_primitive_tower_element(
    uint8_t alpha) noexcept {
    constexpr std::array<uint32_t, 4> kFactors = {3u, 5u, 17u, 257u};
    for (uint32_t cand = 256u; cand < kOrder16; ++cand) {
        bool ok = true;
        for (uint32_t p : kFactors) {
            if (tower_pow(static_cast<uint16_t>(cand), kModulus16 / p, alpha) == 1u) {
                ok = false;
                break;
            }
        }
        if (ok) return static_cast<uint16_t>(cand);
    }
    return 0;
}

// Per-alpha cached multiplicative log/exp tables for O(N_par log N_par) FWHT locator.
struct TowerLogExpTables {
    uint8_t alpha = kDefaultTowerAlpha;
    std::vector<uint16_t> exp_tbl;  // size 65536 (exp_tbl[65535] == exp_tbl[0] == 1)
    std::vector<uint16_t> log_tbl;  // size 65536 (log_tbl[0] == 0)

    CHEETAH_NOINLINE_NOVEC explicit TowerLogExpTables(
        uint8_t alpha_in)
        : alpha(alpha_in), exp_tbl(kOrder16, 0), log_tbl(kOrder16, 0) {
        const uint16_t gen = find_primitive_tower_element(alpha);
        uint16_t cur = 1;
        for (uint32_t i = 0; i < kModulus16; ++i) {
            exp_tbl[i] = cur;
            log_tbl[cur] = static_cast<uint16_t>(i);
            cur = tower_mul(cur, gen, alpha);
        }
        exp_tbl[kModulus16] = 1;
        log_tbl[0] = 0;
    }
};

const TowerLogExpTables* get_tower_log_exp_tables(uint8_t alpha) {
    static std::mutex mu;
    static std::array<std::shared_ptr<const TowerLogExpTables>, 256> cache{};
    std::lock_guard<std::mutex> lk(mu);
    auto& slot = cache[alpha];
    if (!slot) {
        slot = std::make_shared<TowerLogExpTables>(alpha);
    }
    return slot.get();
}

CHEETAH_NOINLINE void barrier_sync_r2b(SpinBarrier* bar) noexcept {
    if (bar != nullptr) {
        bar->arrive_and_wait();
    }
}

// ============================================================================

void formal_deriv_parallel_r2b(uint8_t* slab,
                               uint32_t n,
                               size_t stride,
                               bool all_unit_deriv,
                               const TowerTwiddle* deriv_tw,
                               uint32_t lt,
                               uint32_t ts,
                               SpinBarrier* bar) noexcept {
    if (n <= 1u) return;
    if (ts <= 1u || !bar) {
        if (all_unit_deriv) {
            formal_deriv_cantor_range_avx2(slab, n, stride, 0, stride);
        } else {
            for (uint32_t r = 0; r < n; ++r) {
                formal_deriv_general_row_gfni(slab, r, n, stride, 0, stride, deriv_tw);
            }
        }
        return;
    }

    // Column-parallel across 64B planar units when enough 64B columns exist.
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
                formal_deriv_general_row_gfni(slab, r, n, stride, cb * 64u, ce * 64u, deriv_tw);
            }
        }
        barrier_sync_r2b(bar);
        return;
    }

    // Small-tile parallel path (e.g. 64B tile on 8-core CCD): level-by-level by Hamming weight!
    const uint32_t log_n = log2_pow2_u32(n);
    for (uint32_t pop = 0; pop < log_n; ++pop) {
        for (uint32_t r = lt; r < n; r += ts) {
            if (static_cast<uint32_t>(std::popcount(r)) != pop) continue;
            if (all_unit_deriv) {
                formal_deriv_cantor_row_avx2(slab, r, n, stride);
            } else {
                formal_deriv_general_row_gfni(slab, r, n, stride, 0, stride, deriv_tw);
            }
        }
        barrier_sync_r2b(bar);
    }
    if (lt == 0) {
        std::memset(slab + static_cast<size_t>(n - 1u) * stride, 0, stride);
    }
    barrier_sync_r2b(bar);
}

// ============================================================================
// Basis Helpers & Canonical PhiLCH16 Config Builder
// ============================================================================

inline LCHProfile choose_profile_auto(uint32_t K, uint32_t R, uint32_t capacity) noexcept {
    const uint32_t t_hi = next_pow2_u32(R);
    const uint32_t p_lo = next_pow2_u32(K);
    const bool high_fits = (static_cast<uint64_t>(t_hi) + K) <= capacity;
    const bool low_fits = (static_cast<uint64_t>(p_lo) + R) <= capacity;
    if (R <= K) {
        if (high_fits) return LCHProfile::HighRate;
        if (low_fits) return LCHProfile::LowRate;
        return LCHProfile::MidRateFull;
    } else {
        if (low_fits) return LCHProfile::LowRate;
        if (high_fits) return LCHProfile::HighRate;
        return LCHProfile::MidRateFull;
    }
}

}  // namespace

ScheduleConfig make_default_regime2b_config(uint32_t N,
                                            uint32_t K,
                                            uint8_t tower_alpha,
                                            bool use_planar_layout,
                                            StageRadix primary_radix,
                                            ParallelStrategy strategy,
                                            uint32_t num_threads,
                                            uint32_t chunk_bytes) {
    ScheduleConfig sc{};
    sc.family = CodecFamily::Regime2B_TowerLCH;
    sc.N = N;
    sc.K = K;
    sc.M = (N >= K) ? (N - K) : 0u;
    sc.symbol_bits = 16;
    sc.chunk_bytes = static_cast<uint32_t>(clamp_tile_bytes(chunk_bytes));
    sc.unroll_factor = 2;
    sc.prefetch_distance = 0;
    sc.use_planar_layout = use_planar_layout;
    sc.use_hugepages = true;
    sc.num_threads = std::max<uint32_t>(1u, num_threads);
    sc.parallel_strategy = (sc.num_threads <= 1u) ? ParallelStrategy::SingleThread : strategy;

    const uint32_t dim = std::max<uint32_t>(1u, log2_pow2_u32(next_pow2_u32(std::max<uint32_t>(2u, N))));
    sc.num_stages = static_cast<uint8_t>(dim);
    for (uint32_t s = 0; s < dim && s < sc.stage_radices.size(); ++s) {
        sc.stage_radices[s] = primary_radix;
    }

    sc.basis.field_bits = 16;
    sc.basis.frobenius_degree = 1;
    sc.basis.tower_alpha = tower_alpha;
    sc.basis.dim = 16;
    sc.basis.phi8_invariant_dim = 16;
    sc.basis.affine_shift = 0;
    sc.basis.gl8_conjugation = kGF256AffineIdentity;
    sc.basis.is_standard_cantor = true;
    sc.basis.f4_stage_pair_mask = 0xFFu;
    // Unified phi_8-invariant Cantor basis: v[0..7] = cb8, v[8..15] = u * cb8.
    for (uint32_t j = 0; j < 8; ++j) {
        sc.basis.basis_vectors[j] = kCantor8[j];
        sc.basis.basis_vectors[8 + j] = static_cast<uint32_t>(kCantor8[j]) << 8;
    }
    return sc;
}

// ============================================================================
// Regime2BTowerLCH::Impl (Complete Arbitrary-Basis Tower LCH Context & Engine)
// ============================================================================

struct Regime2BTowerLCH::Impl {
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t M = 0;
    uint8_t alpha = kDefaultTowerAlpha;
    uint16_t gamma = 0;
    bool use_planar = true;
    bool use_nt_stores = false;
    bool has_gl8_conj = false;
    uint64_t gl8_fwd = kGF256AffineIdentity;
    uint64_t gl8_inv = kGF256AffineIdentity;

    uint32_t n_par = 1;
    uint32_t n_dim = 0;
    uint32_t block = 1;
    uint32_t block_dim = 0;
    LCHProfile profile = LCHProfile::HighRate;

    uint32_t chunk_bytes = 4096;
    uint32_t num_threads_hint = 1;
    ParallelStrategy strategy = ParallelStrategy::ShardChunkParallel;
    uint8_t unroll = 2;
    size_t pf_bytes = 0;
    std::array<StageRadix, 16> stage_radices{};

    const TowerLogExpTables* log_exp = nullptr;

    // Complete 16-vector F_2-basis (first raw_dim strictly from config.basis).
    std::array<uint16_t, 16> basis_v{};
    std::array<uint16_t, 16> b{};
    std::array<uint16_t, 16> b_inv{};
    std::array<uint16_t, 17> c{};
    std::array<uint16_t, 16> deriv_scale{};
    std::array<TowerTwiddle, 16> deriv_tw{};
    bool all_unit_deriv = false;

    std::array<uint16_t, 16> sbar_gamma{};
    std::array<std::array<uint16_t, 16>, 16> sbar_basis{};
    std::array<uint8_t, 15> f4_omega{};

    // Per-stage pre-folded twiddles indexed by (shift + blk) >> (st + 1).
    std::array<std::vector<TowerTwiddle>, 16> stage_tw;
    std::array<std::vector<uint16_t>, 16> stage_tw_raw;
    uint32_t full_subfield_stages = 0;

    // Evaluation points & active-parent FWHT locator kernel.
    std::vector<uint16_t> omega_pt;
    std::vector<uint16_t> subspace_pt;
    std::vector<uint16_t> subspace_log;
    std::vector<uint16_t> active_walsh_kernel;
    // Precomputed barycentric log weights for O(e*K) direct 1..4-loss repair (zero FWHT!).
    std::vector<uint16_t> bary_w_logs;

    // Cached encode locator for MidRateFull (zero FWHT on encode!).
    std::vector<TowerTwiddle> mid_enc_lam_tw;
    std::vector<TowerTwiddle> mid_enc_inv_lamd_tw;

    inline uint32_t coord_of_shard(uint32_t s) const noexcept {
        if (profile == LCHProfile::HighRate) {
            return (s < K) ? (block + s) : (s - K);
        }
        if (profile == LCHProfile::LowRate) {
            return (s < K) ? s : (block + (s - K));
        }
        return s;
    }

    CHEETAH_NOINLINE_NOVEC uint16_t eval_s(
        uint32_t j, uint16_t x) const noexcept {
        uint16_t val = x;
        for (uint32_t k = 0; k < j; ++k) {
            val = tower_mul(val, static_cast<uint16_t>(val ^ b[k]), alpha);
        }
        return val;
    }

    CHEETAH_NOINLINE_NOVEC uint16_t eval_s_bar(
        uint32_t j, uint16_t x) const noexcept {
        return tower_mul(eval_s(j, x), b_inv[j], alpha);
    }

    CHEETAH_NOINLINE_NOVEC uint16_t normalizer_p(
        uint32_t idx) const noexcept {
        uint16_t res = 1;
        for (uint32_t j = 0; j < 16 && idx != 0; ++j, idx >>= 1) {
            if (idx & 1u) res = tower_mul(res, b[j], alpha);
        }
        return res;
    }

    CHEETAH_NOINLINE_NOVEC void init(
        const ScheduleConfig& cfg, bool nt_stores, LCHProfile force_profile) {
        N = cfg.N;
        K = cfg.K;
        M = cfg.N - cfg.K;
        alpha = cfg.basis.tower_alpha;
        if (!gf65536_is_valid_alpha(alpha)) {
            throw std::invalid_argument("Regime2BTowerLCH: tower_alpha must satisfy Tr(alpha) == 1");
        }
        if (cfg.basis.affine_shift > 0xFFFFu) {
            throw std::invalid_argument("Regime2BTowerLCH: affine_shift exceeds 16 bits");
        }
        gamma = static_cast<uint16_t>(cfg.basis.affine_shift);
        use_planar = cfg.use_planar_layout;
        use_nt_stores = nt_stores;
        chunk_bytes = static_cast<uint32_t>(clamp_tile_bytes(cfg.chunk_bytes));
        num_threads_hint = std::max<uint32_t>(1u, cfg.num_threads);
        strategy = cfg.parallel_strategy;
        unroll = std::clamp<uint8_t>(cfg.unroll_factor == 0 ? 2 : cfg.unroll_factor, 1u, 4u);
        pf_bytes = static_cast<size_t>(cfg.prefetch_distance) * 64u;

        // Validate & invert optional GL_8(F_2) conjugation.
        gl8_fwd = (cfg.basis.gl8_conjugation == 0) ? kGF256AffineIdentity : cfg.basis.gl8_conjugation;
        if (gl8_fwd != kGF256AffineIdentity) {
            if (!gf256_affine_invert(gl8_fwd, gl8_inv)) {
                throw std::invalid_argument("Regime2BTowerLCH: gl8_conjugation is singular");
            }
            has_gl8_conj = true;
        }

        // Populate stage_radices[0..15].
        StageRadix default_r = (cfg.num_stages > 0) ? cfg.stage_radices[0] : StageRadix::Radix8;
        if (default_r == StageRadix::DirectMatrix || default_r == StageRadix::Radix16) {
            default_r = StageRadix::Radix8;
        }
        for (uint32_t s = 0; s < 16; ++s) {
            StageRadix sr = (s < cfg.num_stages) ? cfg.stage_radices[s] : default_r;
            if (sr == StageRadix::DirectMatrix || sr == StageRadix::Radix16) sr = default_r;
            stage_radices[s] = sr;
        }

        // Initialize ordered F_2-basis (v_0..v_15): validate cfg.basis.dim in 1..16 (Regime2BTowerLCH
        // populates default PhiLCH16 before calling init() when cfg.basis is defaulted).
        if (cfg.basis.dim == 0 || cfg.basis.dim > 16u) {
            throw std::invalid_argument("Regime2BTowerLCH: basis.dim must be in 1..16");
        }
        const uint32_t raw_dim = cfg.basis.dim;
        {
            // Track F_2 Gaussian echelon basis to verify independence and extend raw_dim -> 16 cleanly.
            std::array<uint16_t, 16> echelon{};
            auto try_insert = [&](uint16_t vec) -> bool {
                uint16_t x = vec;
                for (int bit = 15; bit >= 0; --bit) {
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
                if (raw_v == 0 || raw_v > 0xFFFFu) {
                    throw std::invalid_argument("Regime2BTowerLCH: invalid basis vector");
                }
                const uint16_t v16 = static_cast<uint16_t>(raw_v);
                if (!try_insert(v16)) {
                    throw std::invalid_argument("Regime2BTowerLCH: linearly dependent basis vectors");
                }
                basis_v[j] = v16;
            }
            // Deterministically complete to 16 vectors (PhiLCH16 vectors first so phi_8 structure
            // is preserved whenever extending a partial PhiLCH16 prefix).
            uint32_t cur_dim = raw_dim;
            for (uint32_t j = 0; j < 8 && cur_dim < 16; ++j) {
                if (try_insert(kCantor8[j])) basis_v[cur_dim++] = kCantor8[j];
            }
            for (uint32_t j = 0; j < 8 && cur_dim < 16; ++j) {
                const uint16_t uv = static_cast<uint16_t>(static_cast<uint16_t>(kCantor8[j]) << 8);
                if (try_insert(uv)) basis_v[cur_dim++] = uv;
            }
            for (uint32_t cand = 1; cand < kOrder16 && cur_dim < 16; ++cand) {
                const uint16_t vc = static_cast<uint16_t>(cand);
                if (try_insert(vc)) basis_v[cur_dim++] = vc;
            }
        }

        // Compute b_j, b_inv_j, c_j, deriv_scale_j, sbar_gamma, sbar_basis, f4_omega.
        uint16_t c_cur = 1;
        for (uint32_t j = 0; j < 16; ++j) {
            const uint16_t bj = eval_s(j, basis_v[j]);
            if (bj == 0) {
                throw std::invalid_argument("Regime2BTowerLCH: s_j(v_j) == 0");
            }
            b[j] = bj;
            b_inv[j] = tower_inv(bj, alpha);
            c[j] = c_cur;
            deriv_scale[j] = tower_mul(c_cur, b_inv[j], alpha);
            deriv_tw[j] = make_tower_twiddle(deriv_scale[j], alpha);
            c_cur = tower_mul(c_cur, bj, alpha);
        }
        c[16] = c_cur;

        for (uint32_t j = 0; j < 16; ++j) {
            sbar_gamma[j] = eval_s_bar(j, gamma);
            for (uint32_t k = 0; k < 16; ++k) {
                sbar_basis[j][k] = eval_s_bar(j, basis_v[k]);
            }
        }
        for (uint32_t j = 0; j < 15; ++j) {
            const uint16_t om = sbar_basis[j][j + 1];
            f4_omega[j] = (om == kF4_W || om == kF4_W2) ? static_cast<uint8_t>(om) : uint8_t{0};
        }

        // Select 3-profile layout (HighRate -> LowRate -> MidRateFull).
        if (M == 0) {
            profile = LCHProfile::HighRate;
            block = 1;
            n_par = next_pow2_u32(std::max<uint32_t>(1u, N));
        } else {
            if (force_profile == LCHProfile::Auto) {
                profile = choose_profile_auto(K, M, kOrder16);
            } else {
                profile = force_profile;
            }
            if (profile == LCHProfile::HighRate) {
                block = next_pow2_u32(M);
                if (static_cast<uint64_t>(block) + K > kOrder16) {
                    throw std::invalid_argument("Regime2BTowerLCH: HighRate exceeds 65536");
                }
                n_par = next_pow2_u32(block + K);
            } else if (profile == LCHProfile::LowRate) {
                block = next_pow2_u32(K);
                if (static_cast<uint64_t>(block) + M > kOrder16) {
                    throw std::invalid_argument("Regime2BTowerLCH: LowRate exceeds 65536");
                }
                n_par = next_pow2_u32(block + M);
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
        subspace_pt.assign(n_par, 0);
        omega_pt.assign(n_par, gamma);
        for (uint32_t bit = 0; bit < n_dim; ++bit) {
            const uint32_t w = uint32_t{1} << bit;
            const uint16_t vb = basis_v[bit];
            for (uint32_t i = 0; i < w; ++i) {
                const uint16_t sp = static_cast<uint16_t>(subspace_pt[i] ^ vb);
                subspace_pt[i + w] = sp;
                omega_pt[i + w] = static_cast<uint16_t>(sp ^ gamma);
            }
        }

        // Precompute per-stage pre-folded TowerTwiddle tables (<= 65,535 entries = 256 KiB total!).
        full_subfield_stages = 0;
        for (uint32_t st = 0; st < n_dim; ++st) {
            const uint32_t num_cosets = n_par >> (st + 1u);
            stage_tw[st].resize(num_cosets);
            stage_tw_raw[st].resize(num_cosets);
            stage_tw_raw[st][0] = sbar_gamma[st];
            for (uint32_t b_idx = 0; b_idx < (n_dim - st - 1u); ++b_idx) {
                const uint32_t w = uint32_t{1} << b_idx;
                const uint16_t delta = sbar_basis[st][st + 1u + b_idx];
                for (uint32_t i = 0; i < w; ++i) {
                    stage_tw_raw[st][i + w] = static_cast<uint16_t>(stage_tw_raw[st][i] ^ delta);
                }
            }
            bool all_sub = true;
            for (uint32_t i = 0; i < num_cosets; ++i) {
                const uint16_t raw = stage_tw_raw[st][i];
                if (tower_hi(raw) != 0) all_sub = false;
                stage_tw[st][i] = make_tower_twiddle(raw, alpha);
            }
            if (all_sub) ++full_subfield_stages;
        }

        // Cache lock-free pointer to per-alpha log/exp tables & build active-parent FWHT kernel.
        log_exp = get_tower_log_exp_tables(alpha);
        if (M > 0 && !(profile == LCHProfile::HighRate && M == 1u)) {
            subspace_log.resize(n_par);
            active_walsh_kernel.resize(n_par);
            subspace_log[0] = 0;
            active_walsh_kernel[0] = 0;
            for (uint32_t i = 1; i < n_par; ++i) {
                const uint16_t lg = log_exp->log_tbl[subspace_pt[i]];
                subspace_log[i] = lg;
                active_walsh_kernel[i] = lg;
            }
            fwht_mod_65535(active_walsh_kernel.data(), n_par);
            const uint16_t inv_n = static_cast<uint16_t>((kOrder16 / n_par) % kModulus16);
            for (uint32_t i = 0; i < n_par; ++i) {
                active_walsh_kernel[i] = mul_mod_65535(active_walsh_kernel[i], inv_n);
            }

            // Precompute exact generalized-RS barycentric weights W'(data) / W(parity) once!
            // W(X) = prod_{c in data U shortened} (X - x_c).
            bary_w_logs.assign(n_par, 0);
            std::vector<uint8_t> bmask(n_par, 0);
            if (profile == LCHProfile::HighRate) {
                for (uint32_t i = block; i < n_par; ++i) bmask[i] = 1;
            } else if (profile == LCHProfile::LowRate) {
                for (uint32_t i = 0; i < block; ++i) bmask[i] = 1;
            } else {
                for (uint32_t i = 0; i < K; ++i) bmask[i] = 1;
            }
            eval_locator_logs(bmask.data(), bary_w_logs.data());
        }

        // Precompute fixed MidRateFull encode locator once (zero FWHT per encode()!).
        if (M > 0 && profile == LCHProfile::MidRateFull) {
            std::vector<uint8_t> enc_erased(n_par, 0);
            for (uint32_t i = K; i < n_par; ++i) enc_erased[i] = 1;
            std::vector<uint16_t> loc_logs(n_par, 0);
            eval_locator_logs(enc_erased.data(), loc_logs.data());
            mid_enc_lam_tw.resize(K);
            for (uint32_t i = 0; i < K; ++i) {
                mid_enc_lam_tw[i] = make_tower_twiddle(log_exp->exp_tbl[loc_logs[i]], alpha);
            }
            mid_enc_inv_lamd_tw.resize(M);
            for (uint32_t r = 0; r < M; ++r) {
                const uint32_t lg = loc_logs[K + r];
                const uint16_t inv_ld = log_exp->exp_tbl[kModulus16 - lg];
                mid_enc_inv_lamd_tw[r] = make_tower_twiddle(inv_ld, alpha);
            }
        }
    }

    // Active-parent O(N_par log N_par) FWHT erasure locator (or O(N_par * |E|) direct when |E| <= 16).
    CHEETAH_NOINLINE_NOVEC void eval_locator_logs(
        const uint8_t* erased_parent, uint16_t* locator_logs) const noexcept {
        uint32_t count = 0;
        for (uint32_t i = 0; i < n_par; ++i) count += (erased_parent[i] != 0);
        if (count <= 16u || n_par <= 16u) {
            std::memset(locator_logs, 0, n_par * sizeof(uint16_t));
            for (uint32_t e = 0; e < n_par; ++e) {
                if (erased_parent[e] == 0) continue;
                for (uint32_t i = 0; i < n_par; ++i) {
                    if (i != e) {
                        locator_logs[i] = static_cast<uint16_t>(
                            add_mod_65535(locator_logs[i], subspace_log[i ^ e]));
                    }
                }
            }
            return;
        }
        for (uint32_t i = 0; i < n_par; ++i) {
            locator_logs[i] = (erased_parent[i] != 0) ? uint16_t{1} : uint16_t{0};
        }
        fwht_mod_65535(locator_logs, n_par);
        mul_mod_65535_array_avx2(locator_logs, active_walsh_kernel.data(), n_par);
        fwht_mod_65535(locator_logs, n_par);
    }

    // Exact per-(block_shift, q) Subfield detection: true iff EVERY twiddle at stage `st`
    // inside the size-(1<<q) coset at `shift` lies strictly in GF(2^8) (hi == 0)!
    inline bool is_subfield_stage_in_block(uint32_t st, uint32_t shift, uint32_t q) const noexcept {
        const uint32_t base_idx = shift >> (st + 1u);
        if (tower_hi(stage_tw_raw[st][base_idx]) != 0) return false;
        for (uint32_t k = st + 1u; k < q; ++k) {
            if (tower_hi(sbar_basis[st][k]) != 0) return false;
        }
        return true;
    }

    // Ingress a single shard slice [off .. off + len) into 64B ALTMAP planar workspace.
    inline void load_shard_slice(uint8_t* dst_planar,
                                 const uint8_t* src_shard,
                                 size_t off,
                                 size_t len) const noexcept {
        if (use_planar) {
            copy_mem_avx2(dst_planar, src_shard + off, len);
        } else {
            copy_deinterleave_64B(dst_planar, src_shard + off, len);
        }
        if (has_gl8_conj) {
            apply_gl8_affine_inplace(dst_planar, gl8_fwd, len);
        }
    }

    // Ingress a single shard slice AND multiply by pre-folded TowerTwiddle in one path.
    inline void load_and_scale_shard_slice(uint8_t* dst_planar,
                                           const uint8_t* src_shard,
                                           size_t off,
                                           size_t len,
                                           const TowerTwiddle& tw) const noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            std::memset(dst_planar, 0, len);
            return;
        }
        if (use_planar && !has_gl8_conj) {
            tower_scale_mem_gfni(dst_planar, src_shard + off, tw, len);
            return;
        }
        load_shard_slice(dst_planar, src_shard, off, len);
        if (tw.kind != TwiddleKind::One) {
            tower_scale_mem_gfni(dst_planar, dst_planar, tw, len);
        }
    }

    // Egress a single 64B ALTMAP planar workspace slice out to user shard buffer [off .. off + len).
    inline void store_shard_slice(uint8_t* dst_shard,
                                  uint8_t* src_planar,
                                  size_t off,
                                  size_t len) const noexcept {
        if (has_gl8_conj) {
            apply_gl8_affine_inplace(src_planar, gl8_inv, len);
        }
        if (use_planar) {
            if (use_nt_stores) store_mem_nt_avx2(dst_shard + off, src_planar, len);
            else copy_mem_avx2(dst_shard + off, src_planar, len);
        } else {
            copy_interleave_64B(dst_shard + off, src_planar, len, use_nt_stores);
        }
    }

    // Scale planar workspace slice by `tw` then store to user shard buffer [off .. off + len).
    // Fused 1-pass direct scale+store on the planar non-GL8 hot path (zero scratch re-read!).
    inline void scale_and_store_shard_slice(uint8_t* dst_shard,
                                            uint8_t* src_planar,
                                            size_t off,
                                            size_t len,
                                            const TowerTwiddle& tw) const noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            std::memset(dst_shard + off, 0, len);
            return;
        }
        if (use_planar && !has_gl8_conj) {
            tower_scale_store_gfni(dst_shard + off, src_planar, tw, len, use_nt_stores);
            return;
        }
        if (tw.kind != TwiddleKind::One) {
            tower_scale_mem_gfni(src_planar, src_planar, tw, len);
        }
        store_shard_slice(dst_shard, src_planar, off, len);
    }

    // ========================================================================
    // Cache-Oblivious Recursive L1d/L2-Fused Single-Thread FFT & IFFT Engine
    // ========================================================================

    // Execute top `step` stages (FFT: top-down) across a full unpruned 2^q block at `shift`.
    void exec_top_fft_step(uint8_t* slab,
                           uint32_t q,
                           uint32_t shift,
                           size_t stride,
                           uint32_t step,
                           bool use_f4,
                           bool all_sub) const noexcept {
        if (q == 0u || q > 16u) return;
        const uint32_t size = uint32_t{1} << q;
        if (step == 3u) {
            if (q < 3u) return;
            const uint32_t eighth = size >> 3;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_mid = q - 2u;
            const uint32_t st_lo = q - 3u;
            const uint8_t tw7[7] = {
                stage_tw[st_hi][shift >> (st_hi + 1u)].k0,
                stage_tw[st_mid][shift >> (st_mid + 1u)].k0,
                stage_tw[st_mid][(shift + 4u * eighth) >> (st_mid + 1u)].k0,
                stage_tw[st_lo][shift >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(shift + 2u * eighth) >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(shift + 4u * eighth) >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(shift + 6u * eighth) >> (st_lo + 1u)].k0,
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            for (uint32_t i = 0; i < eighth; ++i) {
                sub_r8_fwd_gfni(slab + static_cast<size_t>(i) * stride, row_step, tw7, stride);
            }
            return;
        }
        if (step == 2u) {
            if (q < 2u) return;
            const uint32_t quarter = size >> 2;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_lo = q - 2u;
            if (use_f4) {
                const uint16_t mu0 = stage_tw_raw[st_lo][shift >> (st_lo + 1u)];
                const DecoupledF4Prepared prep = prepare_decoupled_f4(mu0, f4_omega[st_lo], alpha);
                for (uint32_t i = 0; i < quarter; ++i) {
                    tower_r4_decoupled_f4_fwd_prepared(
                        slab + static_cast<size_t>(i) * stride,
                        slab + static_cast<size_t>(i + quarter) * stride,
                        slab + static_cast<size_t>(i + 2u * quarter) * stride,
                        slab + static_cast<size_t>(i + 3u * quarter) * stride,
                        prep, stride);
                }
            } else {
                const TowerTwiddle& tw02 = stage_tw[st_hi][shift >> (st_hi + 1u)];
                const TowerTwiddle& tw01 = stage_tw[st_lo][shift >> (st_lo + 1u)];
                const TowerTwiddle& tw23 = stage_tw[st_lo][(shift + 2u * quarter) >> (st_lo + 1u)];
                if (all_sub) {
                    for (uint32_t i = 0; i < quarter; ++i) {
                        sub_r4_cantor_fwd_gfni(
                            slab + static_cast<size_t>(i) * stride,
                            slab + static_cast<size_t>(i + quarter) * stride,
                            slab + static_cast<size_t>(i + 2u * quarter) * stride,
                            slab + static_cast<size_t>(i + 3u * quarter) * stride,
                            tw02.k0, tw01.k0, tw23.k0, stride);
                    }
                } else {
                    for (uint32_t i = 0; i < quarter; ++i) {
                        tower_r4_cantor_fwd_gfni(
                            slab + static_cast<size_t>(i) * stride,
                            slab + static_cast<size_t>(i + quarter) * stride,
                            slab + static_cast<size_t>(i + 2u * quarter) * stride,
                            slab + static_cast<size_t>(i + 3u * quarter) * stride,
                            tw02, tw01, tw23, stride);
                    }
                }
            }
            return;
        }
        // step == 1 (Radix-2)
        const uint32_t half = size >> 1;
        const uint32_t st = q - 1u;
        const TowerTwiddle& tw = stage_tw[st][shift >> (st + 1u)];
        for (uint32_t i = 0; i < half; ++i) {
            tower_r2_fwd_gfni(slab + static_cast<size_t>(i) * stride,
                              slab + static_cast<size_t>(i + half) * stride,
                              tw, stride, pf_bytes, unroll);
        }
    }

    void exec_top_ifft_step(uint8_t* slab,
                            uint32_t q,
                            uint32_t shift,
                            size_t stride,
                            uint32_t step,
                            bool use_f4,
                            bool all_sub) const noexcept {
        if (q == 0u || q > 16u) return;
        const uint32_t size = uint32_t{1} << q;
        if (step == 3u) {
            if (q < 3u) return;
            const uint32_t eighth = size >> 3;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_mid = q - 2u;
            const uint32_t st_lo = q - 3u;
            const uint8_t tw7[7] = {
                stage_tw[st_hi][shift >> (st_hi + 1u)].k0,
                stage_tw[st_mid][shift >> (st_mid + 1u)].k0,
                stage_tw[st_mid][(shift + 4u * eighth) >> (st_mid + 1u)].k0,
                stage_tw[st_lo][shift >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(shift + 2u * eighth) >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(shift + 4u * eighth) >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(shift + 6u * eighth) >> (st_lo + 1u)].k0,
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            for (uint32_t i = 0; i < eighth; ++i) {
                sub_r8_inv_gfni(slab + static_cast<size_t>(i) * stride, row_step, tw7, stride);
            }
            return;
        }
        if (step == 2u) {
            if (q < 2u) return;
            const uint32_t quarter = size >> 2;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_lo = q - 2u;
            if (use_f4) {
                const uint16_t mu0 = stage_tw_raw[st_lo][shift >> (st_lo + 1u)];
                const DecoupledF4Prepared prep = prepare_decoupled_f4(mu0, f4_omega[st_lo], alpha);
                for (uint32_t i = 0; i < quarter; ++i) {
                    tower_r4_decoupled_f4_inv_prepared(
                        slab + static_cast<size_t>(i) * stride,
                        slab + static_cast<size_t>(i + quarter) * stride,
                        slab + static_cast<size_t>(i + 2u * quarter) * stride,
                        slab + static_cast<size_t>(i + 3u * quarter) * stride,
                        prep, stride);
                }
            } else {
                const TowerTwiddle& tw02 = stage_tw[st_hi][shift >> (st_hi + 1u)];
                const TowerTwiddle& tw01 = stage_tw[st_lo][shift >> (st_lo + 1u)];
                const TowerTwiddle& tw23 = stage_tw[st_lo][(shift + 2u * quarter) >> (st_lo + 1u)];
                if (all_sub) {
                    for (uint32_t i = 0; i < quarter; ++i) {
                        sub_r4_cantor_inv_gfni(
                            slab + static_cast<size_t>(i) * stride,
                            slab + static_cast<size_t>(i + quarter) * stride,
                            slab + static_cast<size_t>(i + 2u * quarter) * stride,
                            slab + static_cast<size_t>(i + 3u * quarter) * stride,
                            tw02.k0, tw01.k0, tw23.k0, stride);
                    }
                } else {
                    for (uint32_t i = 0; i < quarter; ++i) {
                        tower_r4_cantor_inv_gfni(
                            slab + static_cast<size_t>(i) * stride,
                            slab + static_cast<size_t>(i + quarter) * stride,
                            slab + static_cast<size_t>(i + 2u * quarter) * stride,
                            slab + static_cast<size_t>(i + 3u * quarter) * stride,
                            tw02, tw01, tw23, stride);
                    }
                }
            }
            return;
        }
        const uint32_t half = size >> 1;
        const uint32_t st = q - 1u;
        const TowerTwiddle& tw = stage_tw[st][shift >> (st + 1u)];
        for (uint32_t i = 0; i < half; ++i) {
            tower_r2_inv_gfni(slab + static_cast<size_t>(i) * stride,
                              slab + static_cast<size_t>(i + half) * stride,
                              tw, stride, pf_bytes, unroll);
        }
    }

    inline void choose_step(uint32_t q,
                            uint32_t shift,
                            uint32_t& out_step,
                            bool& out_f4,
                            bool& out_sub) const noexcept {
        const StageRadix sr = stage_radices[q - 1u];
        out_f4 = false;
        out_sub = false;

        if (q >= 3u && sr == StageRadix::Radix8 &&
            is_subfield_stage_in_block(q - 1u, shift, q) &&
            is_subfield_stage_in_block(q - 2u, shift, q) &&
            is_subfield_stage_in_block(q - 3u, shift, q)) {
            out_step = 3u;
            out_sub = true;
            return;
        }
        if (q >= 2u && sr == StageRadix::Radix4_DecoupledF4) {
            if (f4_omega[q - 2u] != 0) {
                out_step = 2u;
                out_f4 = true;
                out_sub = is_subfield_stage_in_block(q - 1u, shift, q) &&
                          is_subfield_stage_in_block(q - 2u, shift, q);
                return;
            }
            // If odd-aligned and peeling 1 Radix-2 stage unlocks an F_4 pair right below, peel 1!
            if (q >= 3u && f4_omega[q - 3u] != 0) {
                out_step = 1u;
                return;
            }
        }
        if (q >= 2u && (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix4_DecoupledF4 ||
                        sr == StageRadix::Radix8)) {
            out_step = 2u;
            out_sub = is_subfield_stage_in_block(q - 1u, shift, q) &&
                      is_subfield_stage_in_block(q - 2u, shift, q);
            return;
        }
        out_step = 1u;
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
            const TowerTwiddle& tw = stage_tw[st][shift >> (st + 1u)];
            if (out_lim <= half) {
                for (uint32_t i = 0; i < half; ++i) {
                    tower_r2_fwd_lo_only_gfni(slab + static_cast<size_t>(i) * stride,
                                              slab + static_cast<size_t>(i + half) * stride,
                                              tw, stride);
                }
                fft_serial_rec(slab, q - 1u, shift, stride, out_lim);
            } else {
                for (uint32_t i = 0; i < half; ++i) {
                    tower_r2_fwd_gfni(slab + static_cast<size_t>(i) * stride,
                                      slab + static_cast<size_t>(i + half) * stride,
                                      tw, stride, pf_bytes, unroll);
                }
                fft_serial_rec(slab, q - 1u, shift, stride, half);
                fft_serial_rec(slab + static_cast<size_t>(half) * stride,
                               q - 1u, shift + half, stride, out_lim - half);
            }
            return;
        }

        uint32_t step = 1u;
        bool use_f4 = false;
        bool all_sub = false;
        choose_step(q, shift, step, use_f4, all_sub);
        exec_top_fft_step(slab, q, shift, stride, step, use_f4, all_sub);
        if (q > step) {
            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            const uint32_t num_sub = uint32_t{1} << step;
            for (uint32_t s = 0; s < num_sub; ++s) {
                fft_serial_rec(slab + static_cast<size_t>(s * sub_sz) * stride,
                               sub_q, shift + s * sub_sz, stride, sub_sz);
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
            const TowerTwiddle& tw = stage_tw[st][shift >> (st + 1u)];
            if (in_lim <= half) {
                ifft_serial_rec(slab, q - 1u, shift, stride, in_lim);
                for (uint32_t i = 0; i < half; ++i) {
                    tower_r2_inv_zero_hi_gfni(slab + static_cast<size_t>(i) * stride,
                                              slab + static_cast<size_t>(i + half) * stride,
                                              tw, alpha, stride);
                }
            } else {
                ifft_serial_rec(slab, q - 1u, shift, stride, half);
                ifft_serial_rec(slab + static_cast<size_t>(half) * stride,
                                q - 1u, shift + half, stride, in_lim - half);
                for (uint32_t i = 0; i < half; ++i) {
                    tower_r2_inv_gfni(slab + static_cast<size_t>(i) * stride,
                                      slab + static_cast<size_t>(i + half) * stride,
                                      tw, stride, pf_bytes, unroll);
                }
            }
            return;
        }

        uint32_t step = 1u;
        bool use_f4 = false;
        bool all_sub = false;
        choose_step(q, shift, step, use_f4, all_sub);
        if (q > step) {
            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            const uint32_t num_sub = uint32_t{1} << step;
            for (uint32_t s = 0; s < num_sub; ++s) {
                ifft_serial_rec(slab + static_cast<size_t>(s * sub_sz) * stride,
                                sub_q, shift + s * sub_sz, stride, sub_sz);
            }
        }
        exec_top_ifft_step(slab, q, shift, stride, step, use_f4, all_sub);
    }

    // ========================================================================
    // Low-Barrier Cooperative Parallel FFT & IFFT (Hybrid2DCCD / ButterflyPar)
    // ========================================================================

    // Execute one cooperative Radix-2 stage across team `lt in [0..ts)` on [0..size).
    void par_stage_r2_fft(uint8_t* slab,
                          uint32_t size,
                          uint32_t shift,
                          uint32_t st,
                          size_t stride,
                          uint32_t out_lim,
                          uint32_t lt,
                          uint32_t ts,
                          SpinBarrier* bar) const noexcept {
        if (st >= 16u) return;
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
            const TowerTwiddle& tw = stage_tw[st][(shift + r) >> (st + 1u)];
            uint8_t* px = slab + static_cast<size_t>(r + off) * stride;
            uint8_t* py = slab + static_cast<size_t>(r + off + half) * stride;
            if (r + half < out_lim) {
                tower_r2_fwd_gfni(px, py, tw, stride, pf_bytes, unroll);
            } else {
                tower_r2_fwd_lo_only_gfni(px, py, tw, stride);
            }
        }
        barrier_sync_r2b(bar);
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
        if (st >= 16u) return;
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
            const TowerTwiddle& tw = stage_tw[st][(shift + r) >> (st + 1u)];
            uint8_t* px = slab + static_cast<size_t>(r + off) * stride;
            uint8_t* py = slab + static_cast<size_t>(r + off + half) * stride;
            if (r + half < in_lim) {
                tower_r2_inv_gfni(px, py, tw, stride, pf_bytes, unroll);
            } else {
                tower_r2_inv_zero_hi_gfni(px, py, tw, alpha, stride);
            }
        }
        barrier_sync_r2b(bar);
    }

    // Cooperative Radix-8 stage triple (st_lo, st_lo+1, st_lo+2) on full unpruned `size` (all Subfield!).
    void par_stage_sub_r8(uint8_t* slab,
                          uint32_t size,
                          uint32_t shift,
                          uint32_t st_lo,
                          size_t stride,
                          bool forward,
                          uint32_t lt,
                          uint32_t ts,
                          SpinBarrier* bar) const noexcept {
        if (st_lo >= 14u) return;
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
                stage_tw[st_lo + 2u][base_s >> (st_lo + 3u)].k0,
                stage_tw[st_lo + 1u][base_s >> (st_lo + 2u)].k0,
                stage_tw[st_lo + 1u][(base_s + 4u * eighth) >> (st_lo + 2u)].k0,
                stage_tw[st_lo][base_s >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(base_s + 2u * eighth) >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(base_s + 4u * eighth) >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(base_s + 6u * eighth) >> (st_lo + 1u)].k0,
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            uint8_t* base = slab + static_cast<size_t>(r + off) * stride;
            if (forward) sub_r8_fwd_gfni(base, row_step, tw7, stride);
            else sub_r8_inv_gfni(base, row_step, tw7, stride);
        }
        barrier_sync_r2b(bar);
    }

    // Cooperative Radix-4 stage pair (st_lo, st_lo+1) on full unpruned `size`.
    void par_stage_r4(uint8_t* slab,
                      uint32_t size,
                      uint32_t shift,
                      uint32_t st_lo,
                      size_t stride,
                      bool forward,
                      bool use_f4,
                      bool all_sub,
                      uint32_t lt,
                      uint32_t ts,
                      SpinBarrier* bar) const noexcept {
        if (st_lo >= 15u) return;
        const uint32_t quarter = uint32_t{1} << st_lo;
        const uint32_t total_g = size >> 2;
        const uint32_t gb = (total_g * lt) / ts;
        const uint32_t ge = (total_g * (lt + 1u)) / ts;
        const uint8_t om = f4_omega[st_lo];
        uint32_t last_grp = UINT32_MAX;
        DecoupledF4Prepared f4_prep{};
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
                    const uint16_t mu0 = stage_tw_raw[st_lo][base_s >> (st_lo + 1u)];
                    f4_prep = prepare_decoupled_f4(mu0, om, alpha);
                    last_grp = grp;
                }
                if (forward) tower_r4_decoupled_f4_fwd_prepared(p0, p1, p2, p3, f4_prep, stride);
                else tower_r4_decoupled_f4_inv_prepared(p0, p1, p2, p3, f4_prep, stride);
            } else {
                const TowerTwiddle& tw02 = stage_tw[st_lo + 1u][base_s >> (st_lo + 2u)];
                const TowerTwiddle& tw01 = stage_tw[st_lo][base_s >> (st_lo + 1u)];
                const TowerTwiddle& tw23 = stage_tw[st_lo][(base_s + 2u * quarter) >> (st_lo + 1u)];
                if (all_sub) {
                    if (forward) sub_r4_cantor_fwd_gfni(p0, p1, p2, p3, tw02.k0, tw01.k0, tw23.k0, stride);
                    else sub_r4_cantor_inv_gfni(p0, p1, p2, p3, tw02.k0, tw01.k0, tw23.k0, stride);
                } else {
                    if (forward) tower_r4_cantor_fwd_gfni(p0, p1, p2, p3, tw02, tw01, tw23, stride);
                    else tower_r4_cantor_inv_gfni(p0, p1, p2, p3, tw02, tw01, tw23, stride);
                }
            }
        }
        barrier_sync_r2b(bar);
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

        // Low-barrier power-of-2 team split: run top `p = log2(ts)` stages cooperatively,
        // then EVERY thread owns 1 independent sub-block of size `size / ts` with ZERO barriers!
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
                    if (rem >= 3u && sr == StageRadix::Radix8 &&
                        is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                        is_subfield_stage_in_block(cur_q - 2u, shift, q) &&
                        is_subfield_stage_in_block(cur_q - 3u, shift, q)) {
                        par_stage_sub_r8(slab, size, shift, cur_q - 3u, stride, true, lt, ts, bar);
                        cur_q -= 3u;
                    } else if (rem >= 2u && sr == StageRadix::Radix4_DecoupledF4) {
                        if (f4_omega[cur_q - 2u] != 0) {
                            const bool sub = is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                                             is_subfield_stage_in_block(cur_q - 2u, shift, q);
                            par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, true, sub, lt, ts, bar);
                            cur_q -= 2u;
                        } else if (rem >= 3u && f4_omega[cur_q - 3u] != 0) {
                            // Peel 1 Radix-2 stage so the next pair aligns with the F_4 pair below!
                            par_stage_r2_fft(slab, size, shift, cur_q - 1u, stride, size, lt, ts, bar);
                            cur_q -= 1u;
                        } else {
                            const bool sub = is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                                             is_subfield_stage_in_block(cur_q - 2u, shift, q);
                            par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, false, sub, lt, ts, bar);
                            cur_q -= 2u;
                        }
                    } else if (rem >= 2u &&
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8)) {
                        const bool sub = is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                                         is_subfield_stage_in_block(cur_q - 2u, shift, q);
                        par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, false, sub, lt, ts, bar);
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
            barrier_sync_r2b(bar);
            return;
        }

        // General team size (e.g., 96T or size < ts): cooperative stage-by-stage pass.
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
            barrier_sync_r2b(bar);

            if (in_lim < size) {
                for (uint32_t st = sub_q; st < q; ++st) {
                    par_stage_r2_ifft(slab, size, shift, st, stride, in_lim, lt, ts, bar);
                }
            } else {
                uint32_t st = sub_q;
                while (st < q) {
                    const uint32_t rem = q - st;
                    const StageRadix sr = stage_radices[st];
                    if (rem >= 3u && sr == StageRadix::Radix8 &&
                        is_subfield_stage_in_block(st, shift, q) &&
                        is_subfield_stage_in_block(st + 1u, shift, q) &&
                        is_subfield_stage_in_block(st + 2u, shift, q)) {
                        par_stage_sub_r8(slab, size, shift, st, stride, false, lt, ts, bar);
                        st += 3u;
                    } else if (rem >= 2u && sr == StageRadix::Radix4_DecoupledF4) {
                        if (f4_omega[st] != 0) {
                            const bool sub = is_subfield_stage_in_block(st, shift, q) &&
                                             is_subfield_stage_in_block(st + 1u, shift, q);
                            par_stage_r4(slab, size, shift, st, stride, false, true, sub, lt, ts, bar);
                            st += 2u;
                        } else if (rem >= 3u && f4_omega[st + 1u] != 0) {
                            // Peel 1 Radix-2 stage so (st+1, st+2) aligns with the F_4 pair!
                            par_stage_r2_ifft(slab, size, shift, st, stride, size, lt, ts, bar);
                            st += 1u;
                        } else {
                            const bool sub = is_subfield_stage_in_block(st, shift, q) &&
                                             is_subfield_stage_in_block(st + 1u, shift, q);
                            par_stage_r4(slab, size, shift, st, stride, false, false, sub, lt, ts, bar);
                            st += 2u;
                        }
                    } else if (rem >= 2u &&
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8)) {
                        const bool sub = is_subfield_stage_in_block(st, shift, q) &&
                                         is_subfield_stage_in_block(st + 1u, shift, q);
                        par_stage_r4(slab, size, shift, st, stride, false, false, sub, lt, ts, bar);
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

    // ========================================================================
    // Zero-Copy Fused Transform Drivers ([OPT-3]: Leaf Ingress, Top XOR-Acc,
    // Out-of-Place Forward Top Stage, and Leaf Egress)
    // ========================================================================

    CHEETAH_NOINLINE_NOVEC static uint8_t resolve_src_ptrs(
        const uint8_t* const* base_ptrs,
        const uint8_t* skip_mask,
        uint32_t valid_count,
        uint32_t local_off,
        size_t byte_off,
        uint32_t count,
        const uint8_t** out_ptrs) noexcept {
        uint8_t mask = 0;
        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t idx = local_off + k;
            if (idx < valid_count && (!skip_mask || skip_mask[idx] == 0u)) {
                out_ptrs[k] = base_ptrs[idx] + byte_off;
                mask |= static_cast<uint8_t>(1u << k);
            } else {
                out_ptrs[k] = nullptr;
            }
        }
        return mask;
    }

    CHEETAH_NOINLINE_NOVEC static uint8_t resolve_dst_ptrs(
        uint8_t* const* base_ptrs,
        const uint8_t* write_mask,
        uint32_t valid_count,
        uint32_t local_off,
        size_t byte_off,
        uint32_t count,
        uint8_t** out_ptrs) noexcept {
        uint8_t mask = 0;
        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t idx = local_off + k;
            if (idx < valid_count && (!write_mask || write_mask[idx] != 0u)) {
                out_ptrs[k] = base_ptrs[idx] + byte_off;
                mask |= static_cast<uint8_t>(1u << k);
            } else {
                out_ptrs[k] = nullptr;
            }
        }
        return mask;
    }

    // Returns true if top IFFT step was fused directly into `acc ^= out` (no write to `tmp`).
    bool exec_top_ifft_step_xor_acc(uint8_t* acc,
                                    const uint8_t* tmp,
                                    uint32_t q,
                                    uint32_t shift,
                                    size_t stride,
                                    uint32_t step,
                                    bool use_f4,
                                    bool all_sub) const noexcept {
        if (q == 0u || q > 16u) return false;
        const uint32_t size = uint32_t{1} << q;
        if (step == 3u) {
            if (q < 3u) return false;
            const uint32_t eighth = size >> 3;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_mid = q - 2u;
            const uint32_t st_lo = q - 3u;
            const uint8_t tw7[7] = {
                stage_tw[st_hi][shift >> (st_hi + 1u)].k0,
                stage_tw[st_mid][shift >> (st_mid + 1u)].k0,
                stage_tw[st_mid][(shift + 4u * eighth) >> (st_mid + 1u)].k0,
                stage_tw[st_lo][shift >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(shift + 2u * eighth) >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(shift + 4u * eighth) >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(shift + 6u * eighth) >> (st_lo + 1u)].k0,
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            for (uint32_t i = 0; i < eighth; ++i) {
                sub_r8_inv_xor_acc_gfni(acc + static_cast<size_t>(i) * stride,
                                        tmp + static_cast<size_t>(i) * stride,
                                        row_step, tw7, stride);
            }
            return true;
        }
        if (step == 2u) {
            if (q < 2u || use_f4) return false;
            const uint32_t quarter = size >> 2;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_lo = q - 2u;
            const TowerTwiddle& tw02 = stage_tw[st_hi][shift >> (st_hi + 1u)];
            const TowerTwiddle& tw01 = stage_tw[st_lo][shift >> (st_lo + 1u)];
            const TowerTwiddle& tw23 = stage_tw[st_lo][(shift + 2u * quarter) >> (st_lo + 1u)];
            const size_t row_step = static_cast<size_t>(quarter) * stride;
            if (all_sub) {
                for (uint32_t i = 0; i < quarter; ++i) {
                    sub_r4_cantor_inv_xor_acc_gfni(acc + static_cast<size_t>(i) * stride,
                                                   tmp + static_cast<size_t>(i) * stride,
                                                   row_step, tw02.k0, tw01.k0, tw23.k0, stride);
                }
            } else {
                for (uint32_t i = 0; i < quarter; ++i) {
                    tower_r4_cantor_inv_xor_acc_gfni(acc + static_cast<size_t>(i) * stride,
                                                     tmp + static_cast<size_t>(i) * stride,
                                                     row_step, tw02, tw01, tw23, stride);
                }
            }
            return true;
        }
        const uint32_t half = size >> 1;
        const uint32_t st = q - 1u;
        const TowerTwiddle& tw = stage_tw[st][shift >> (st + 1u)];
        for (uint32_t i = 0; i < half; ++i) {
            tower_r2_inv_xor_acc_gfni(acc + static_cast<size_t>(i) * stride,
                                      acc + static_cast<size_t>(i + half) * stride,
                                      tmp + static_cast<size_t>(i) * stride,
                                      tmp + static_cast<size_t>(i + half) * stride,
                                      tw, stride);
        }
        return true;
    }

    // Cache-oblivious zero-copy IFFT reading caller shard pointers directly at leaves!
    void ifft_serial_rec_from_ptrs(uint8_t* dst,
                                   const uint8_t* const* base_ptrs,
                                   const uint8_t* skip_mask,
                                   uint32_t valid_count,
                                   uint32_t local_off,
                                   size_t byte_off,
                                   uint32_t q,
                                   uint32_t shift,
                                   size_t stride,
                                   uint32_t in_lim) const noexcept {
        if (in_lim == 0) return;
        if (q == 0) {
            if (local_off < valid_count && (!skip_mask || skip_mask[local_off] == 0u)) {
                copy_mem_avx2(dst, base_ptrs[local_off] + byte_off, stride);
            } else {
                std::memset(dst, 0, stride);
            }
            return;
        }
        const uint32_t size = uint32_t{1} << q;
        if (in_lim < size) {
            const uint32_t half = size >> 1;
            const uint32_t st = q - 1u;
            const TowerTwiddle& tw = stage_tw[st][shift >> (st + 1u)];
            if (in_lim <= half) {
                ifft_serial_rec_from_ptrs(dst, base_ptrs, skip_mask, valid_count, local_off,
                                          byte_off, q - 1u, shift, stride, in_lim);
                for (uint32_t i = 0; i < half; ++i) {
                    tower_r2_inv_zero_hi_gfni(dst + static_cast<size_t>(i) * stride,
                                              dst + static_cast<size_t>(i + half) * stride,
                                              tw, alpha, stride);
                }
            } else {
                ifft_serial_rec_from_ptrs(dst, base_ptrs, skip_mask, valid_count, local_off,
                                          byte_off, q - 1u, shift, stride, half);
                ifft_serial_rec_from_ptrs(dst + static_cast<size_t>(half) * stride, base_ptrs,
                                          skip_mask, valid_count, local_off + half, byte_off,
                                          q - 1u, shift + half, stride, in_lim - half);
                for (uint32_t i = 0; i < half; ++i) {
                    tower_r2_inv_gfni(dst + static_cast<size_t>(i) * stride,
                                      dst + static_cast<size_t>(i + half) * stride,
                                      tw, stride, pf_bytes, unroll);
                }
            }
            return;
        }

        uint32_t step = 1u;
        bool use_f4 = false;
        bool all_sub = false;
        choose_step(q, shift, step, use_f4, all_sub);
        if (q == step) {
            if (q == 3u && all_sub) {
                const uint8_t* s8[8];
                const uint8_t pmask =
                    resolve_src_ptrs(base_ptrs, skip_mask, valid_count, local_off, byte_off, 8u, s8);
                const uint8_t tw7[7] = {
                    stage_tw[2][shift >> 3].k0,
                    stage_tw[1][shift >> 2].k0,
                    stage_tw[1][(shift + 4u) >> 2].k0,
                    stage_tw[0][shift >> 1].k0,
                    stage_tw[0][(shift + 2u) >> 1].k0,
                    stage_tw[0][(shift + 4u) >> 1].k0,
                    stage_tw[0][(shift + 6u) >> 1].k0,
                };
                sub_r8_inv_from_ptrs_gfni(dst, stride, s8, pmask, tw7, stride);
                return;
            }
            if (q == 2u && all_sub && !use_f4) {
                const uint8_t* s4[4];
                const uint8_t pmask =
                    resolve_src_ptrs(base_ptrs, skip_mask, valid_count, local_off, byte_off, 4u, s4);
                const uint8_t m02 = stage_tw[1][shift >> 2].k0;
                const uint8_t m01 = stage_tw[0][shift >> 1].k0;
                const uint8_t m23 = stage_tw[0][(shift + 2u) >> 1].k0;
                sub_r4_cantor_inv_from_ptrs_gfni(dst, stride, s4, pmask, m02, m01, m23, stride);
                return;
            }
            // Small non-subfield / F4 leaf (size <= 4): copy leaf rows then run top step.
            for (uint32_t k = 0; k < size; ++k) {
                const uint32_t idx = local_off + k;
                if (idx < valid_count && (!skip_mask || skip_mask[idx] == 0u)) {
                    copy_mem_avx2(dst + static_cast<size_t>(k) * stride,
                                  base_ptrs[idx] + byte_off, stride);
                } else {
                    std::memset(dst + static_cast<size_t>(k) * stride, 0, stride);
                }
            }
            exec_top_ifft_step(dst, q, shift, stride, step, use_f4, all_sub);
            return;
        }

        const uint32_t sub_q = q - step;
        const uint32_t sub_sz = uint32_t{1} << sub_q;
        const uint32_t num_sub = uint32_t{1} << step;
        for (uint32_t s = 0; s < num_sub; ++s) {
            ifft_serial_rec_from_ptrs(dst + static_cast<size_t>(s * sub_sz) * stride, base_ptrs,
                                      skip_mask, valid_count, local_off + s * sub_sz, byte_off,
                                      sub_q, shift + s * sub_sz, stride, sub_sz);
        }
        exec_top_ifft_step(dst, q, shift, stride, step, use_f4, all_sub);
    }

    // Cooperative final-stage XOR-acc variants for Hybrid2DCCD / ButterflyParallel.
    void par_stage_r2_ifft_xor_acc(uint8_t* acc,
                                   const uint8_t* tmp,
                                   uint32_t size,
                                   uint32_t shift,
                                   uint32_t st,
                                   size_t stride,
                                   uint32_t in_lim,
                                   uint32_t lt,
                                   uint32_t ts,
                                   SpinBarrier* bar) const noexcept {
        if (st >= 16u) return;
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
            const TowerTwiddle& tw = stage_tw[st][(shift + r) >> (st + 1u)];
            uint8_t* ax = acc + static_cast<size_t>(r + off) * stride;
            uint8_t* ay = acc + static_cast<size_t>(r + off + half) * stride;
            const uint8_t* tx = tmp + static_cast<size_t>(r + off) * stride;
            const uint8_t* ty = tmp + static_cast<size_t>(r + off + half) * stride;
            if (r + half < in_lim) {
                tower_r2_inv_xor_acc_gfni(ax, ay, tx, ty, tw, stride);
            } else {
                tower_r2_inv_zero_hi_xor_acc_gfni(ax, ay, tx, tw, alpha, stride);
            }
        }
        barrier_sync_r2b(bar);
    }

    void par_stage_sub_r8_inv_xor_acc(uint8_t* acc,
                                      const uint8_t* tmp,
                                      uint32_t size,
                                      uint32_t shift,
                                      uint32_t st_lo,
                                      size_t stride,
                                      uint32_t lt,
                                      uint32_t ts,
                                      SpinBarrier* bar) const noexcept {
        if (st_lo >= 14u) return;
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
                stage_tw[st_lo + 2u][base_s >> (st_lo + 3u)].k0,
                stage_tw[st_lo + 1u][base_s >> (st_lo + 2u)].k0,
                stage_tw[st_lo + 1u][(base_s + 4u * eighth) >> (st_lo + 2u)].k0,
                stage_tw[st_lo][base_s >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(base_s + 2u * eighth) >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(base_s + 4u * eighth) >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(base_s + 6u * eighth) >> (st_lo + 1u)].k0,
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            sub_r8_inv_xor_acc_gfni(acc + static_cast<size_t>(r + off) * stride,
                                    tmp + static_cast<size_t>(r + off) * stride,
                                    row_step, tw7, stride);
        }
        barrier_sync_r2b(bar);
    }

    void par_stage_r4_inv_xor_acc(uint8_t* acc,
                                  const uint8_t* tmp,
                                  uint32_t size,
                                  uint32_t shift,
                                  uint32_t st_lo,
                                  size_t stride,
                                  bool all_sub,
                                  uint32_t lt,
                                  uint32_t ts,
                                  SpinBarrier* bar) const noexcept {
        if (st_lo >= 15u) return;
        const uint32_t quarter = uint32_t{1} << st_lo;
        const uint32_t total_g = size >> 2;
        const uint32_t gb = (total_g * lt) / ts;
        const uint32_t ge = (total_g * (lt + 1u)) / ts;
        const size_t row_step = static_cast<size_t>(quarter) * stride;
        for (uint32_t g = gb; g < ge; ++g) {
            const uint32_t grp = g >> st_lo;
            const uint32_t off = g & (quarter - 1u);
            const uint32_t r = grp << (st_lo + 2u);
            const uint32_t base_s = shift + r;
            const TowerTwiddle& tw02 = stage_tw[st_lo + 1u][base_s >> (st_lo + 2u)];
            const TowerTwiddle& tw01 = stage_tw[st_lo][base_s >> (st_lo + 1u)];
            const TowerTwiddle& tw23 = stage_tw[st_lo][(base_s + 2u * quarter) >> (st_lo + 1u)];
            uint8_t* ab = acc + static_cast<size_t>(r + off) * stride;
            const uint8_t* tb = tmp + static_cast<size_t>(r + off) * stride;
            if (all_sub) {
                sub_r4_cantor_inv_xor_acc_gfni(ab, tb, row_step, tw02.k0, tw01.k0, tw23.k0, stride);
            } else {
                tower_r4_cantor_inv_xor_acc_gfni(ab, tb, row_step, tw02, tw01, tw23, stride);
            }
        }
        barrier_sync_r2b(bar);
    }

    void ifft_slab_from_ptrs(uint8_t* dst,
                             const uint8_t* const* base_ptrs,
                             const uint8_t* skip_mask,
                             uint32_t valid_count,
                             size_t byte_off,
                             uint32_t size,
                             uint32_t shift,
                             size_t stride,
                             uint32_t in_lim,
                             uint32_t lt,
                             uint32_t ts,
                             SpinBarrier* bar) const noexcept {
        if (in_lim == 0) return;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            ifft_serial_rec_from_ptrs(dst, base_ptrs, skip_mask, valid_count, 0u, byte_off, q,
                                      shift, stride, in_lim);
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
                ifft_serial_rec_from_ptrs(dst + static_cast<size_t>(my_off) * stride, base_ptrs,
                                          skip_mask, valid_count, my_off, byte_off, sub_q,
                                          shift + my_off, stride, my_lim);
            }
            barrier_sync_r2b(bar);

            if (in_lim < size) {
                for (uint32_t st = sub_q; st < q; ++st) {
                    par_stage_r2_ifft(dst, size, shift, st, stride, in_lim, lt, ts, bar);
                }
            } else {
                uint32_t st = sub_q;
                while (st < q) {
                    const uint32_t rem = q - st;
                    const StageRadix sr = stage_radices[st];
                    if (rem >= 3u && sr == StageRadix::Radix8 &&
                        is_subfield_stage_in_block(st, shift, q) &&
                        is_subfield_stage_in_block(st + 1u, shift, q) &&
                        is_subfield_stage_in_block(st + 2u, shift, q)) {
                        par_stage_sub_r8(dst, size, shift, st, stride, false, lt, ts, bar);
                        st += 3u;
                    } else if (rem >= 2u && sr == StageRadix::Radix4_DecoupledF4) {
                        if (f4_omega[st] != 0) {
                            const bool sub = is_subfield_stage_in_block(st, shift, q) &&
                                             is_subfield_stage_in_block(st + 1u, shift, q);
                            par_stage_r4(dst, size, shift, st, stride, false, true, sub, lt, ts, bar);
                            st += 2u;
                        } else if (rem >= 3u && f4_omega[st + 1u] != 0) {
                            par_stage_r2_ifft(dst, size, shift, st, stride, size, lt, ts, bar);
                            st += 1u;
                        } else {
                            const bool sub = is_subfield_stage_in_block(st, shift, q) &&
                                             is_subfield_stage_in_block(st + 1u, shift, q);
                            par_stage_r4(dst, size, shift, st, stride, false, false, sub, lt, ts, bar);
                            st += 2u;
                        }
                    } else if (rem >= 2u &&
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8)) {
                        const bool sub = is_subfield_stage_in_block(st, shift, q) &&
                                         is_subfield_stage_in_block(st + 1u, shift, q);
                        par_stage_r4(dst, size, shift, st, stride, false, false, sub, lt, ts, bar);
                        st += 2u;
                    } else {
                        par_stage_r2_ifft(dst, size, shift, st, stride, size, lt, ts, bar);
                        st += 1u;
                    }
                }
            }
            return;
        }

        // General non-pow2 team: load only [0..in_lim) (ZERO dead memset on [in_lim..size)!).
        for (uint32_t i = lt; i < in_lim; i += ts) {
            if (i < valid_count && (!skip_mask || skip_mask[i] == 0u)) {
                copy_mem_avx2(dst + static_cast<size_t>(i) * stride, base_ptrs[i] + byte_off, stride);
            } else {
                std::memset(dst + static_cast<size_t>(i) * stride, 0, stride);
            }
        }
        barrier_sync_r2b(bar);
        ifft_slab(dst, size, shift, stride, in_lim, lt, ts, bar);
    }

    // Zero-copy IFFT from caller pointers WITH top stage fused directly into `acc ^= IFFT(...)`!
    void ifft_slab_from_ptrs_xor_acc(uint8_t* acc,
                                     uint8_t* tmp,
                                     const uint8_t* const* base_ptrs,
                                     const uint8_t* skip_mask,
                                     uint32_t valid_count,
                                     size_t byte_off,
                                     uint32_t size,
                                     uint32_t shift,
                                     size_t stride,
                                     uint32_t in_lim,
                                     uint32_t lt,
                                     uint32_t ts,
                                     SpinBarrier* bar) const noexcept {
        if (in_lim == 0) return;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            if (size == 1u) {
                if (valid_count > 0 && (!skip_mask || skip_mask[0] == 0u)) {
                    xor_mem_avx2(acc, base_ptrs[0] + byte_off, stride);
                }
                return;
            }
            if (in_lim < size) {
                const uint32_t half = size >> 1;
                const uint32_t st = q - 1u;
                const TowerTwiddle& tw = stage_tw[st][shift >> (st + 1u)];
                if (in_lim <= half) {
                    ifft_serial_rec_from_ptrs(tmp, base_ptrs, skip_mask, valid_count, 0u, byte_off,
                                              q - 1u, shift, stride, in_lim);
                    for (uint32_t i = 0; i < half; ++i) {
                        tower_r2_inv_zero_hi_xor_acc_gfni(
                            acc + static_cast<size_t>(i) * stride,
                            acc + static_cast<size_t>(i + half) * stride,
                            tmp + static_cast<size_t>(i) * stride, tw, alpha, stride);
                    }
                } else {
                    ifft_serial_rec_from_ptrs(tmp, base_ptrs, skip_mask, valid_count, 0u, byte_off,
                                              q - 1u, shift, stride, half);
                    ifft_serial_rec_from_ptrs(tmp + static_cast<size_t>(half) * stride, base_ptrs,
                                              skip_mask, valid_count, half, byte_off, q - 1u,
                                              shift + half, stride, in_lim - half);
                    for (uint32_t i = 0; i < half; ++i) {
                        tower_r2_inv_xor_acc_gfni(
                            acc + static_cast<size_t>(i) * stride,
                            acc + static_cast<size_t>(i + half) * stride,
                            tmp + static_cast<size_t>(i) * stride,
                            tmp + static_cast<size_t>(i + half) * stride, tw, stride);
                    }
                }
                return;
            }
            uint32_t step = 1u;
            bool use_f4 = false;
            bool all_sub = false;
            choose_step(q, shift, step, use_f4, all_sub);
            if (q == step) {
                ifft_serial_rec_from_ptrs(tmp, base_ptrs, skip_mask, valid_count, 0u, byte_off, q,
                                          shift, stride, size);
                for (uint32_t i = 0; i < size; ++i) {
                    xor_mem_avx2(acc + static_cast<size_t>(i) * stride,
                                 tmp + static_cast<size_t>(i) * stride, stride);
                }
                return;
            }
            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            const uint32_t num_sub = uint32_t{1} << step;
            for (uint32_t s = 0; s < num_sub; ++s) {
                ifft_serial_rec_from_ptrs(tmp + static_cast<size_t>(s * sub_sz) * stride, base_ptrs,
                                          skip_mask, valid_count, s * sub_sz, byte_off, sub_q,
                                          shift + s * sub_sz, stride, sub_sz);
            }
            if (!exec_top_ifft_step_xor_acc(acc, tmp, q, shift, stride, step, use_f4, all_sub)) {
                exec_top_ifft_step(tmp, q, shift, stride, step, use_f4, all_sub);
                for (uint32_t i = 0; i < size; ++i) {
                    xor_mem_avx2(acc + static_cast<size_t>(i) * stride,
                                 tmp + static_cast<size_t>(i) * stride, stride);
                }
            }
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
                ifft_serial_rec_from_ptrs(tmp + static_cast<size_t>(my_off) * stride, base_ptrs,
                                          skip_mask, valid_count, my_off, byte_off, sub_q,
                                          shift + my_off, stride, my_lim);
            }
            barrier_sync_r2b(bar);

            if (in_lim < size) {
                for (uint32_t st = sub_q; st + 1u < q; ++st) {
                    par_stage_r2_ifft(tmp, size, shift, st, stride, in_lim, lt, ts, bar);
                }
                par_stage_r2_ifft_xor_acc(acc, tmp, size, shift, q - 1u, stride, in_lim, lt, ts, bar);
                return;
            }
            uint32_t st = sub_q;
            while (st < q) {
                const uint32_t rem = q - st;
                const StageRadix sr = stage_radices[st];
                if (rem >= 3u && sr == StageRadix::Radix8 &&
                    is_subfield_stage_in_block(st, shift, q) &&
                    is_subfield_stage_in_block(st + 1u, shift, q) &&
                    is_subfield_stage_in_block(st + 2u, shift, q)) {
                    if (rem == 3u) {
                        par_stage_sub_r8_inv_xor_acc(acc, tmp, size, shift, st, stride, lt, ts, bar);
                    } else {
                        par_stage_sub_r8(tmp, size, shift, st, stride, false, lt, ts, bar);
                    }
                    st += 3u;
                } else if (rem >= 2u && sr == StageRadix::Radix4_DecoupledF4) {
                    if (f4_omega[st] != 0) {
                        const bool sub = is_subfield_stage_in_block(st, shift, q) &&
                                         is_subfield_stage_in_block(st + 1u, shift, q);
                        par_stage_r4(tmp, size, shift, st, stride, false, true, sub, lt, ts, bar);
                        if (rem == 2u) {
                            for (uint32_t i = lt; i < size; i += ts) {
                                xor_mem_avx2(acc + static_cast<size_t>(i) * stride,
                                             tmp + static_cast<size_t>(i) * stride, stride);
                            }
                            barrier_sync_r2b(bar);
                        }
                        st += 2u;
                    } else if (rem >= 3u && f4_omega[st + 1u] != 0) {
                        par_stage_r2_ifft(tmp, size, shift, st, stride, size, lt, ts, bar);
                        st += 1u;
                    } else {
                        const bool sub = is_subfield_stage_in_block(st, shift, q) &&
                                         is_subfield_stage_in_block(st + 1u, shift, q);
                        if (rem == 2u) {
                            par_stage_r4_inv_xor_acc(acc, tmp, size, shift, st, stride, sub, lt, ts, bar);
                        } else {
                            par_stage_r4(tmp, size, shift, st, stride, false, false, sub, lt, ts, bar);
                        }
                        st += 2u;
                    }
                } else if (rem >= 2u &&
                           (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8)) {
                    const bool sub = is_subfield_stage_in_block(st, shift, q) &&
                                     is_subfield_stage_in_block(st + 1u, shift, q);
                    if (rem == 2u) {
                        par_stage_r4_inv_xor_acc(acc, tmp, size, shift, st, stride, sub, lt, ts, bar);
                    } else {
                        par_stage_r4(tmp, size, shift, st, stride, false, false, sub, lt, ts, bar);
                    }
                    st += 2u;
                } else {
                    if (rem == 1u) {
                        par_stage_r2_ifft_xor_acc(acc, tmp, size, shift, st, stride, size, lt, ts, bar);
                    } else {
                        par_stage_r2_ifft(tmp, size, shift, st, stride, size, lt, ts, bar);
                    }
                    st += 1u;
                }
            }
            return;
        }

        ifft_slab_from_ptrs(tmp, base_ptrs, skip_mask, valid_count, byte_off, size, shift, stride,
                            in_lim, lt, ts, bar);
        for (uint32_t i = lt; i < size; i += ts) {
            xor_mem_avx2(acc + static_cast<size_t>(i) * stride,
                         tmp + static_cast<size_t>(i) * stride, stride);
        }
        barrier_sync_r2b(bar);
    }

    // Out-of-place forward FFT leaving `src` (h_later / coeffs) immutable with ZERO copy_mem_avx2!
    void par_stage_r2_fft_oop(uint8_t* dst,
                              const uint8_t* src,
                              uint32_t size,
                              uint32_t shift,
                              uint32_t st,
                              size_t stride,
                              uint32_t out_lim,
                              uint32_t lt,
                              uint32_t ts,
                              SpinBarrier* bar) const noexcept {
        if (st >= 16u) return;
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
            const TowerTwiddle& tw = stage_tw[st][(shift + r) >> (st + 1u)];
            uint8_t* dx = dst + static_cast<size_t>(r + off) * stride;
            uint8_t* dy = dst + static_cast<size_t>(r + off + half) * stride;
            const uint8_t* sx = src + static_cast<size_t>(r + off) * stride;
            const uint8_t* sy = src + static_cast<size_t>(r + off + half) * stride;
            if (r + half < out_lim) {
                tower_r2_fwd_oop_gfni(dx, dy, sx, sy, tw, stride);
            } else {
                tower_r2_fwd_lo_only_oop_gfni(dx, sx, sy, tw, stride);
            }
        }
        barrier_sync_r2b(bar);
    }

    void par_stage_sub_r8_fwd_oop(uint8_t* dst,
                                  const uint8_t* src,
                                  uint32_t size,
                                  uint32_t shift,
                                  uint32_t st_lo,
                                  size_t stride,
                                  uint32_t lt,
                                  uint32_t ts,
                                  SpinBarrier* bar) const noexcept {
        if (st_lo >= 14u) return;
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
                stage_tw[st_lo + 2u][base_s >> (st_lo + 3u)].k0,
                stage_tw[st_lo + 1u][base_s >> (st_lo + 2u)].k0,
                stage_tw[st_lo + 1u][(base_s + 4u * eighth) >> (st_lo + 2u)].k0,
                stage_tw[st_lo][base_s >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(base_s + 2u * eighth) >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(base_s + 4u * eighth) >> (st_lo + 1u)].k0,
                stage_tw[st_lo][(base_s + 6u * eighth) >> (st_lo + 1u)].k0,
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            sub_r8_fwd_oop_gfni(dst + static_cast<size_t>(r + off) * stride,
                                src + static_cast<size_t>(r + off) * stride,
                                row_step, tw7, stride);
        }
        barrier_sync_r2b(bar);
    }

    void fft_slab_from_src(uint8_t* dst,
                           const uint8_t* src,
                           uint32_t size,
                           uint32_t shift,
                           size_t stride,
                           uint32_t out_lim,
                           uint32_t lt,
                           uint32_t ts,
                           SpinBarrier* bar) const noexcept {
        if (out_lim == 0) return;
        if (size <= 1u) {
            if (lt == 0) copy_mem_avx2(dst, src, stride);
            if (ts > 1u) barrier_sync_r2b(bar);
            return;
        }
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            if (out_lim == size && q >= 3u && stage_radices[q - 1u] == StageRadix::Radix8 &&
                is_subfield_stage_in_block(q - 1u, shift, q) &&
                is_subfield_stage_in_block(q - 2u, shift, q) &&
                is_subfield_stage_in_block(q - 3u, shift, q)) {
                const uint32_t eighth = size >> 3;
                const uint8_t tw7[7] = {
                    stage_tw[q - 1u][shift >> q].k0,
                    stage_tw[q - 2u][shift >> (q - 1u)].k0,
                    stage_tw[q - 2u][(shift + 4u * eighth) >> (q - 1u)].k0,
                    stage_tw[q - 3u][shift >> (q - 2u)].k0,
                    stage_tw[q - 3u][(shift + 2u * eighth) >> (q - 2u)].k0,
                    stage_tw[q - 3u][(shift + 4u * eighth) >> (q - 2u)].k0,
                    stage_tw[q - 3u][(shift + 6u * eighth) >> (q - 2u)].k0,
                };
                const size_t row_step = static_cast<size_t>(eighth) * stride;
                for (uint32_t i = 0; i < eighth; ++i) {
                    sub_r8_fwd_oop_gfni(dst + static_cast<size_t>(i) * stride,
                                        src + static_cast<size_t>(i) * stride,
                                        row_step, tw7, stride);
                }
                if (q > 3u) {
                    const uint32_t sub_q = q - 3u;
                    const uint32_t sub_sz = uint32_t{1} << sub_q;
                    for (uint32_t s = 0; s < 8u; ++s) {
                        fft_serial_rec(dst + static_cast<size_t>(s * sub_sz) * stride,
                                       sub_q, shift + s * sub_sz, stride, sub_sz);
                    }
                }
                return;
            }
            const uint32_t half = size >> 1;
            const uint32_t st = q - 1u;
            const TowerTwiddle& tw = stage_tw[st][shift >> (st + 1u)];
            if (out_lim <= half) {
                for (uint32_t i = 0; i < half; ++i) {
                    tower_r2_fwd_lo_only_oop_gfni(dst + static_cast<size_t>(i) * stride,
                                                  src + static_cast<size_t>(i) * stride,
                                                  src + static_cast<size_t>(i + half) * stride,
                                                  tw, stride);
                }
                fft_serial_rec(dst, q - 1u, shift, stride, out_lim);
            } else {
                for (uint32_t i = 0; i < half; ++i) {
                    tower_r2_fwd_oop_gfni(dst + static_cast<size_t>(i) * stride,
                                          dst + static_cast<size_t>(i + half) * stride,
                                          src + static_cast<size_t>(i) * stride,
                                          src + static_cast<size_t>(i + half) * stride,
                                          tw, stride);
                }
                fft_serial_rec(dst, q - 1u, shift, stride, half);
                fft_serial_rec(dst + static_cast<size_t>(half) * stride,
                               q - 1u, shift + half, stride, out_lim - half);
            }
            return;
        }

        const bool pow2_ts = (ts & (ts - 1u)) == 0;
        if (pow2_ts && size >= ts) {
            const uint32_t p = log2_pow2_u32(ts);
            const uint32_t sub_q = q - p;
            const uint32_t sub_sz = size >> p;
            if (out_lim < size) {
                par_stage_r2_fft_oop(dst, src, size, shift, q - 1u, stride, out_lim, lt, ts, bar);
                for (uint32_t s = 1u; s < p; ++s) {
                    par_stage_r2_fft(dst, size, shift, q - 1u - s, stride, out_lim, lt, ts, bar);
                }
            } else {
                uint32_t cur_q = q;
                if (p >= 3u && stage_radices[cur_q - 1u] == StageRadix::Radix8 &&
                    is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                    is_subfield_stage_in_block(cur_q - 2u, shift, q) &&
                    is_subfield_stage_in_block(cur_q - 3u, shift, q)) {
                    par_stage_sub_r8_fwd_oop(dst, src, size, shift, cur_q - 3u, stride, lt, ts, bar);
                    cur_q -= 3u;
                } else {
                    par_stage_r2_fft_oop(dst, src, size, shift, cur_q - 1u, stride, size, lt, ts, bar);
                    cur_q -= 1u;
                }
                while (cur_q > sub_q) {
                    const uint32_t rem = cur_q - sub_q;
                    const StageRadix sr = stage_radices[cur_q - 1u];
                    if (rem >= 3u && sr == StageRadix::Radix8 &&
                        is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                        is_subfield_stage_in_block(cur_q - 2u, shift, q) &&
                        is_subfield_stage_in_block(cur_q - 3u, shift, q)) {
                        par_stage_sub_r8(dst, size, shift, cur_q - 3u, stride, true, lt, ts, bar);
                        cur_q -= 3u;
                    } else if (rem >= 2u && sr == StageRadix::Radix4_DecoupledF4 &&
                               f4_omega[cur_q - 2u] != 0) {
                        const bool sub = is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                                         is_subfield_stage_in_block(cur_q - 2u, shift, q);
                        par_stage_r4(dst, size, shift, cur_q - 2u, stride, true, true, sub, lt, ts, bar);
                        cur_q -= 2u;
                    } else if (rem >= 2u &&
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8 ||
                                sr == StageRadix::Radix4_DecoupledF4)) {
                        const bool sub = is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                                         is_subfield_stage_in_block(cur_q - 2u, shift, q);
                        par_stage_r4(dst, size, shift, cur_q - 2u, stride, true, false, sub, lt, ts, bar);
                        cur_q -= 2u;
                    } else {
                        par_stage_r2_fft(dst, size, shift, cur_q - 1u, stride, size, lt, ts, bar);
                        cur_q -= 1u;
                    }
                }
            }
            const uint32_t my_off = lt * sub_sz;
            if (my_off < out_lim) {
                const uint32_t my_lim = std::min(sub_sz, out_lim - my_off);
                fft_serial_rec(dst + static_cast<size_t>(my_off) * stride,
                               sub_q, shift + my_off, stride, my_lim);
            }
            barrier_sync_r2b(bar);
            return;
        }

        par_stage_r2_fft_oop(dst, src, size, shift, q - 1u, stride, out_lim, lt, ts, bar);
        for (uint32_t s = 1u; s < q; ++s) {
            par_stage_r2_fft(dst, size, shift, q - 1u - s, stride, out_lim, lt, ts, bar);
        }
    }

    // Cache-oblivious zero-copy FFT writing leaf outputs directly to caller parity pointers!
    void fft_serial_rec_to_ptrs(uint8_t* slab,
                                uint8_t* const* dst_ptrs,
                                const uint8_t* write_mask,
                                uint32_t valid_count,
                                uint32_t local_off,
                                size_t byte_off,
                                uint32_t q,
                                uint32_t shift,
                                size_t stride,
                                uint32_t out_lim) const noexcept {
        if (out_lim == 0) return;
        if (q == 0) {
            if (local_off < valid_count && (!write_mask || write_mask[local_off] != 0u)) {
                store_shard_slice(dst_ptrs[local_off], slab, byte_off, stride);
            }
            return;
        }
        const uint32_t size = uint32_t{1} << q;
        if (out_lim < size) {
            const uint32_t half = size >> 1;
            const uint32_t st = q - 1u;
            const TowerTwiddle& tw = stage_tw[st][shift >> (st + 1u)];
            if (out_lim <= half) {
                for (uint32_t i = 0; i < half; ++i) {
                    tower_r2_fwd_lo_only_gfni(slab + static_cast<size_t>(i) * stride,
                                              slab + static_cast<size_t>(i + half) * stride,
                                              tw, stride);
                }
                fft_serial_rec_to_ptrs(slab, dst_ptrs, write_mask, valid_count, local_off, byte_off,
                                       q - 1u, shift, stride, out_lim);
            } else {
                for (uint32_t i = 0; i < half; ++i) {
                    tower_r2_fwd_gfni(slab + static_cast<size_t>(i) * stride,
                                      slab + static_cast<size_t>(i + half) * stride,
                                      tw, stride, pf_bytes, unroll);
                }
                fft_serial_rec_to_ptrs(slab, dst_ptrs, write_mask, valid_count, local_off, byte_off,
                                       q - 1u, shift, stride, half);
                fft_serial_rec_to_ptrs(slab + static_cast<size_t>(half) * stride, dst_ptrs,
                                       write_mask, valid_count, local_off + half, byte_off,
                                       q - 1u, shift + half, stride, out_lim - half);
            }
            return;
        }

        uint32_t step = 1u;
        bool use_f4 = false;
        bool all_sub = false;
        choose_step(q, shift, step, use_f4, all_sub);
        if (q == step) {
            if (q == 3u && all_sub) {
                uint8_t* d8[8];
                const uint8_t wmask =
                    resolve_dst_ptrs(dst_ptrs, write_mask, valid_count, local_off, byte_off, 8u, d8);
                const uint8_t tw7[7] = {
                    stage_tw[2][shift >> 3].k0,
                    stage_tw[1][shift >> 2].k0,
                    stage_tw[1][(shift + 4u) >> 2].k0,
                    stage_tw[0][shift >> 1].k0,
                    stage_tw[0][(shift + 2u) >> 1].k0,
                    stage_tw[0][(shift + 4u) >> 1].k0,
                    stage_tw[0][(shift + 6u) >> 1].k0,
                };
                sub_r8_fwd_to_ptrs_gfni(slab, stride, d8, wmask, tw7, stride, use_nt_stores);
                return;
            }
            if (q == 2u && all_sub && !use_f4) {
                uint8_t* d4[4];
                const uint8_t wmask =
                    resolve_dst_ptrs(dst_ptrs, write_mask, valid_count, local_off, byte_off, 4u, d4);
                const uint8_t m02 = stage_tw[1][shift >> 2].k0;
                const uint8_t m01 = stage_tw[0][shift >> 1].k0;
                const uint8_t m23 = stage_tw[0][(shift + 2u) >> 1].k0;
                sub_r4_cantor_fwd_to_ptrs_gfni(slab, stride, d4, wmask, m02, m01, m23, stride,
                                               use_nt_stores);
                return;
            }
            exec_top_fft_step(slab, q, shift, stride, step, use_f4, all_sub);
            for (uint32_t k = 0; k < size; ++k) {
                const uint32_t idx = local_off + k;
                if (idx < valid_count && (!write_mask || write_mask[idx] != 0u)) {
                    store_shard_slice(dst_ptrs[idx], slab + static_cast<size_t>(k) * stride,
                                      byte_off, stride);
                }
            }
            return;
        }

        exec_top_fft_step(slab, q, shift, stride, step, use_f4, all_sub);
        const uint32_t sub_q = q - step;
        const uint32_t sub_sz = uint32_t{1} << sub_q;
        const uint32_t num_sub = uint32_t{1} << step;
        for (uint32_t s = 0; s < num_sub; ++s) {
            fft_serial_rec_to_ptrs(slab + static_cast<size_t>(s * sub_sz) * stride, dst_ptrs,
                                   write_mask, valid_count, local_off + s * sub_sz, byte_off,
                                   sub_q, shift + s * sub_sz, stride, sub_sz);
        }
    }

    void fft_slab_to_ptrs(uint8_t* slab,
                          uint8_t* const* dst_ptrs,
                          const uint8_t* write_mask,
                          uint32_t valid_count,
                          size_t byte_off,
                          uint32_t size,
                          uint32_t shift,
                          size_t stride,
                          uint32_t out_lim,
                          uint32_t lt,
                          uint32_t ts,
                          SpinBarrier* bar) const noexcept {
        if (out_lim == 0) return;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            fft_serial_rec_to_ptrs(slab, dst_ptrs, write_mask, valid_count, 0u, byte_off, q,
                                   shift, stride, out_lim);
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
                    if (rem >= 3u && sr == StageRadix::Radix8 &&
                        is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                        is_subfield_stage_in_block(cur_q - 2u, shift, q) &&
                        is_subfield_stage_in_block(cur_q - 3u, shift, q)) {
                        par_stage_sub_r8(slab, size, shift, cur_q - 3u, stride, true, lt, ts, bar);
                        cur_q -= 3u;
                    } else if (rem >= 2u && sr == StageRadix::Radix4_DecoupledF4 &&
                               f4_omega[cur_q - 2u] != 0) {
                        const bool sub = is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                                         is_subfield_stage_in_block(cur_q - 2u, shift, q);
                        par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, true, sub, lt, ts, bar);
                        cur_q -= 2u;
                    } else if (rem >= 2u &&
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8 ||
                                sr == StageRadix::Radix4_DecoupledF4)) {
                        const bool sub = is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                                         is_subfield_stage_in_block(cur_q - 2u, shift, q);
                        par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, false, sub, lt, ts, bar);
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
                fft_serial_rec_to_ptrs(slab + static_cast<size_t>(my_off) * stride, dst_ptrs,
                                       write_mask, valid_count, my_off, byte_off, sub_q,
                                       shift + my_off, stride, my_lim);
            }
            barrier_sync_r2b(bar);
            return;
        }

        fft_slab(slab, size, shift, stride, out_lim, lt, ts, bar);
        for (uint32_t r = lt; r < out_lim; r += ts) {
            if (r < valid_count && (!write_mask || write_mask[r] != 0u)) {
                store_shard_slice(dst_ptrs[r], slab + static_cast<size_t>(r) * stride, byte_off,
                                  stride);
            }
        }
        barrier_sync_r2b(bar);
    }

    // ========================================================================
    // Zero-Allocation Decode Metadata Prefix & Adaptive 4-Strategy Dispatcher
    // ========================================================================

    struct ErasedItem {
        uint32_t index;
        TowerTwiddle tw;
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
        TowerTwiddle factor_tw;
    };

    size_t metadata_scratch_bytes() const noexcept {
        if (M == 0 || (profile == LCHProfile::HighRate && M == 1u)) return 0;
        const size_t b_mask = align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        const size_t b_logs = align64(static_cast<size_t>(n_par) * sizeof(uint16_t));
        if (profile == LCHProfile::HighRate) {
            const uint32_t T = block;
            const uint32_t num_blocks = n_par / T;
            return b_mask + b_logs +
                   align64(static_cast<size_t>(T) * sizeof(TowerTwiddle)) +
                   align64(static_cast<size_t>(num_blocks) * sizeof(HighBlockMeta)) +
                   align64(static_cast<size_t>(M) * sizeof(ErasedItem));
        }
        if (profile == LCHProfile::LowRate) {
            const uint32_t P = block;
            const uint32_t num_blocks = n_par / P;
            return b_mask + b_logs +
                   align64(static_cast<size_t>(n_par) * sizeof(TowerTwiddle)) +
                   align64(static_cast<size_t>(K) * sizeof(ErasedItem)) +
                   align64(static_cast<size_t>(num_blocks) * sizeof(LowParBlockMeta));
        }
        // MidRateFull
        return b_mask + b_logs +
               align64(static_cast<size_t>(N) * sizeof(TowerTwiddle)) +
               align64(static_cast<size_t>(M) * sizeof(ErasedItem));
    }

    size_t slab_rows() const noexcept {
        if (M == 0 || (profile == LCHProfile::HighRate && M == 1u)) return 0;
        return (profile == LCHProfile::MidRateFull) ? static_cast<size_t>(n_par)
                                                    : static_cast<size_t>(2u * block);
    }

    size_t slab_bytes_for_tile(size_t tile) const noexcept {
        return slab_rows() * tile;
    }

    // [OPT-4] Per-Core L2 + Per-CCD L3 Live-Set Tiling (Leopard-2 Finding 6):
    // - Private-slab strategies (SingleThread & ShardChunkParallel): clamp tile so each core's
    //   slab fits inside 50% of its private L2 cache (512 KiB/core on Zen 5, floor 256B for SIMD
    //   amortization) AND aggregate per-CCD slabs never overflow 20 MiB/32 MiB L3 (floor 64B).
    // - Shared-slab strategies (ButterflyParallel & Hybrid2DCCD): clamp slab <= 16 MiB/CCD L3.
    size_t effective_tile_bytes_for(size_t shard_bytes,
                                    ParallelStrategy strat,
                                    uint32_t nt,
                                    uint32_t ccds) const noexcept {
        if (shard_bytes == 0) return 0;
        const size_t rows = slab_rows();
        const size_t l2_core = cached_hw_l2_bytes();
        const size_t l3_ccd = cached_hw_l3_bytes_per_ccd();
        size_t base = std::min(shard_bytes, static_cast<size_t>(chunk_bytes));
        if (rows > 0) {
            const size_t l2_budget = l2_core / 2u;  // 512 KiB per 1 MiB private L2
            const size_t l2_cap = (l2_budget / rows) & ~size_t(63u);
            if (strat == ParallelStrategy::ShardChunkParallel && nt > 1u) {
                const uint32_t eff_ccds = std::max<uint32_t>(1u, std::min<uint32_t>(nt, ccds));
                const size_t t_per_ccd = (static_cast<size_t>(nt) + eff_ccds - 1u) / eff_ccds;
                const size_t l3_budget = (l3_ccd * 5u) / 8u;  // 20 MiB per 32 MiB CCD L3
                const size_t l3_cap = (l3_budget / (t_per_ccd * rows)) & ~size_t(63u);
                const size_t per_t = (shard_bytes / nt) & ~size_t(63u);
                base = std::min(base, std::max<size_t>(64u, per_t));
                base = std::min(base, std::max<size_t>(256u, l2_cap));
                base = std::min(base, std::max<size_t>(64u, l3_cap));
                return std::min(shard_bytes, std::max<size_t>(64u, base));
            }
            const size_t l3_budget = l3_ccd / 2u;  // 16 MiB per 32 MiB CCD L3
            const size_t l3_cap = (l3_budget / rows) & ~size_t(63u);
            if (strat == ParallelStrategy::Hybrid2DCCD && nt > 1u) {
                const uint32_t eff_ccds = std::max<uint32_t>(1u, std::min<uint32_t>(nt, ccds));
                const size_t per_ccd = (shard_bytes / eff_ccds) & ~size_t(63u);
                base = std::min(base, std::max<size_t>(64u, per_ccd));
            }
            base = std::min(base, std::max<size_t>(64u, l3_cap));
            return std::min(shard_bytes, std::max<size_t>(64u, base));
        }
        return clamp_tile_bytes(base);
    }

    size_t required_workspace_bytes(size_t shard_bytes) const noexcept {
        if (M == 0 || shard_bytes == 0) return 0;
        if (profile == LCHProfile::HighRate && M == 1u) return 0;
        const uint32_t hw_ccds = cached_hw_num_ccds();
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

    // Choose the largest 64B-aligned tile <= `desired_tile` such that `min(ceil(S/tile), max_slabs) * rows * tile <= avail`.
    size_t fit_tile_to_budget(size_t shard_bytes,
                              size_t desired_tile,
                              size_t max_slabs,
                              size_t avail) const noexcept {
        const size_t rows = slab_rows();
        const size_t max_total_tile_bytes = avail / rows;  // >= 64
        const size_t cap = std::min(shard_bytes, desired_tile);
        // Check desired cap first (fast O(1) path for planned configs).
        const size_t nt_cap = ceil_div_sz(shard_bytes, cap);
        size_t need_bytes = 0u;
        if (checked_mul_sz(std::min(nt_cap, max_slabs), cap, need_bytes) &&
            need_bytes <= max_total_tile_bytes) {
            return cap;
        }
        // Shrink tile to fit `max_slabs` concurrent slabs cleanly (multiple of 64B, >= 64B).
        const size_t per_slab = (max_total_tile_bytes / max_slabs) & ~size_t(63u);
        return std::min(cap, std::max<size_t>(64u, per_slab));
    }

    template <typename TileFn>
    CodecStatus dispatch_tiles(size_t shard_bytes,
                               CodecWorkspace& workspace,
                               PinnedThreadPool* pool,
                               TileFn&& tile_fn) const {
        const size_t meta = metadata_scratch_bytes();
        const size_t min_sb = slab_bytes_for_tile(64u);
        if (workspace.data() == nullptr || workspace.capacity_bytes() < meta + min_sb) {
            return CodecStatus::WorkspaceTooSmall;
        }
        uint8_t* slab_base = workspace.data() + meta;
        const size_t avail = workspace.capacity_bytes() - meta;
        const size_t max_slabs_64 = avail / min_sb;  // >= 1
        const size_t num_tiles_64 = ceil_div_sz(shard_bytes, 64u);

        auto finish_nt = [&]() {
            if (use_nt_stores) sfence_x86();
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

        // Dynamically adapt strategy to (workspace, pool) so make_workspace(codec, S) works for
        // ANY PinnedThreadPool* (even when pool->num_threads() > cfg_.num_threads!).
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
            const size_t desired = effective_tile_bytes_for(shard_bytes, eff_strat, nt, pool_ccds);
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
            const size_t desired =
                effective_tile_bytes_for(shard_bytes, eff_strat, nt, pool_ccds);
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

        // Hybrid2DCCD: each active CCD owns an independent slab and cooperates via intra-CCD barrier!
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
    // Core Encode Implementations (R==1 RAID-5, HighRate, LowRate, MidRateFull)
    // ========================================================================

    CodecStatus encode_raid5_fastpath(const uint8_t* const* data_shards,
                                      uint8_t* dst_parity,
                                      size_t shard_bytes,
                                      PinnedThreadPool* pool) const {
        const size_t num_stripes = shard_bytes / 64u;
        const size_t cb = chunk_bytes;
        auto run_range = [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0; jb < K; jb += 32u) {
                    const uint32_t jcnt = std::min<uint32_t>(32u, K - jb);
                    const bool last = (jb + jcnt == K);
                    raid5_xor_batch_avx2(dst_parity, data_shards + jb, jcnt, off + sub, slen,
                                         jb == 0, last && use_nt_stores);
                }
            }
            if (use_nt_stores) sfence_x86();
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

    // Shared helper to encode parity (optionally writing ONLY erased parity indices if mask != nullptr).
    CodecStatus encode_internal(const uint8_t* const* data_shards,
                                uint8_t* const* parity_shards,
                                const uint8_t* parity_write_mask,
                                size_t shard_bytes,
                                CodecWorkspace& workspace,
                                PinnedThreadPool* pool) const {
        if (M == 0 || shard_bytes == 0) return CodecStatus::Ok;

        if (profile == LCHProfile::HighRate && M == 1u) {
            if (parity_write_mask && parity_write_mask[0] == 0) return CodecStatus::Ok;
            return encode_raid5_fastpath(data_shards, parity_shards[0], shard_bytes, pool);
        }

        if (profile == LCHProfile::HighRate) {
            // Compute highest parity index we actually need to write (output pruning!).
            uint32_t max_out = M;
            if (parity_write_mask) {
                max_out = 0;
                for (uint32_t r = 0; r < M; ++r) {
                    if (parity_write_mask[r] != 0) max_out = r + 1u;
                }
                if (max_out == 0) return CodecStatus::Ok;
            }
            const uint32_t T = block;
            const bool zero_copy_planar = (use_planar && !has_gl8_conj);
            return dispatch_tiles(
                shard_bytes, workspace, pool,
                [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                    SpinBarrier* bar) {
                    uint8_t* acc = slab;
                    uint8_t* tmp = slab + static_cast<size_t>(T) * len;
                    bool acc_init = false;
                    uint32_t pos = 0;
                    uint32_t shift = T;
                    while (pos < K) {
                        const uint32_t take = std::min(T, K - pos);
                        if (zero_copy_planar) {
                            if (!acc_init) {
                                ifft_slab_from_ptrs(acc, data_shards + pos, nullptr, take, off,
                                                    T, shift, len, take, lt, ts, bar);
                                acc_init = true;
                            } else {
                                ifft_slab_from_ptrs_xor_acc(acc, tmp, data_shards + pos, nullptr,
                                                            take, off, T, shift, len, take, lt, ts,
                                                            bar);
                            }
                        } else {
                            uint8_t* dst_blk = acc_init ? tmp : acc;
                            // Only load [0..take): ifft_slab(..., take) overwrites [take..T) via zero_hi!
                            for (uint32_t i = lt; i < take; i += ts) {
                                load_shard_slice(dst_blk + static_cast<size_t>(i) * len,
                                                 data_shards[pos + i], off, len);
                            }
                            if (ts > 1u) barrier_sync_r2b(bar);
                            ifft_slab(dst_blk, T, shift, len, take, lt, ts, bar);
                            if (acc_init) {
                                for (uint32_t i = lt; i < T; i += ts) {
                                    xor_mem_avx2(acc + static_cast<size_t>(i) * len,
                                                 tmp + static_cast<size_t>(i) * len, len);
                                }
                                if (ts > 1u) barrier_sync_r2b(bar);
                            } else {
                                acc_init = true;
                            }
                        }
                        pos += take;
                        shift += T;
                    }
                    if (zero_copy_planar) {
                        fft_slab_to_ptrs(acc, parity_shards, parity_write_mask, M, off, T, 0u,
                                         len, max_out, lt, ts, bar);
                    } else {
                        fft_slab(acc, T, 0u, len, max_out, lt, ts, bar);
                        for (uint32_t r = lt; r < max_out; r += ts) {
                            if (!parity_write_mask || parity_write_mask[r] != 0) {
                                store_shard_slice(parity_shards[r],
                                                  acc + static_cast<size_t>(r) * len, off, len);
                            }
                        }
                        if (ts > 1u) barrier_sync_r2b(bar);
                    }
                });
        }

        if (profile == LCHProfile::LowRate) {
            const uint32_t P = block;
            const bool zero_copy_planar = (use_planar && !has_gl8_conj);
            // Identify the last active parity block so it can execute directly in-place on `coeffs`!
            uint32_t last_active_p_done = UINT32_MAX;
            for (uint32_t pd = 0; pd < M; pd += P) {
                const uint32_t take = std::min(P, M - pd);
                uint32_t blk_out = take;
                if (parity_write_mask) {
                    blk_out = 0;
                    for (uint32_t i = 0; i < take; ++i) {
                        if (parity_write_mask[pd + i] != 0) blk_out = i + 1u;
                    }
                }
                if (blk_out > 0) last_active_p_done = pd;
            }
            if (last_active_p_done == UINT32_MAX) return CodecStatus::Ok;

            return dispatch_tiles(
                shard_bytes, workspace, pool,
                [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                    SpinBarrier* bar) {
                    uint8_t* coeffs = slab;
                    uint8_t* ev = slab + static_cast<size_t>(P) * len;
                    if (zero_copy_planar) {
                        ifft_slab_from_ptrs(coeffs, data_shards, nullptr, K, off, P, 0u, len, K,
                                            lt, ts, bar);
                    } else {
                        for (uint32_t i = lt; i < K; i += ts) {
                            load_shard_slice(coeffs + static_cast<size_t>(i) * len,
                                             data_shards[i], off, len);
                        }
                        if (ts > 1u) barrier_sync_r2b(bar);
                        ifft_slab(coeffs, P, 0u, len, K, lt, ts, bar);
                    }

                    uint32_t p_done = 0;
                    uint32_t shift = P;
                    while (p_done <= last_active_p_done) {
                        const uint32_t take = std::min(P, M - p_done);
                        uint32_t blk_out = take;
                        if (parity_write_mask) {
                            blk_out = 0;
                            for (uint32_t i = 0; i < take; ++i) {
                                if (parity_write_mask[p_done + i] != 0) blk_out = i + 1u;
                            }
                        }
                        if (blk_out > 0) {
                            const uint8_t* wmask =
                                parity_write_mask ? (parity_write_mask + p_done) : nullptr;
                            if (p_done == last_active_p_done) {
                                if (zero_copy_planar) {
                                    fft_slab_to_ptrs(coeffs, parity_shards + p_done, wmask, take,
                                                     off, P, shift, len, blk_out, lt, ts, bar);
                                } else {
                                    fft_slab(coeffs, P, shift, len, blk_out, lt, ts, bar);
                                    for (uint32_t i = lt; i < blk_out; i += ts) {
                                        if (!wmask || wmask[i] != 0) {
                                            store_shard_slice(parity_shards[p_done + i],
                                                              coeffs + static_cast<size_t>(i) * len,
                                                              off, len);
                                        }
                                    }
                                    if (ts > 1u) barrier_sync_r2b(bar);
                                }
                            } else {
                                fft_slab_from_src(ev, coeffs, P, shift, len, blk_out, lt, ts, bar);
                                for (uint32_t i = lt; i < blk_out; i += ts) {
                                    if (!wmask || wmask[i] != 0) {
                                        store_shard_slice(parity_shards[p_done + i],
                                                          ev + static_cast<size_t>(i) * len, off,
                                                          len);
                                    }
                                }
                                if (ts > 1u) barrier_sync_r2b(bar);
                            }
                        }
                        p_done += take;
                        shift += P;
                    }
                });
        }

        // MidRateFull: cached encode locator -> input-pruned IFFT -> formal deriv -> output-pruned FFT!
        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar) {
                // Only populate [0..K): ifft_slab(..., K) overwrites [K..n_par) via zero_hi!
                for (uint32_t i = lt; i < K; i += ts) {
                    load_and_scale_shard_slice(slab + static_cast<size_t>(i) * len,
                                               data_shards[i], off, len, mid_enc_lam_tw[i]);
                }
                if (ts > 1u) barrier_sync_r2b(bar);
                ifft_slab(slab, n_par, 0u, len, K, lt, ts, bar);
                formal_deriv_parallel_r2b(slab, n_par, len, all_unit_deriv, deriv_tw.data(),
                                          lt, ts, bar);
                fft_slab(slab, n_par, 0u, len, N, lt, ts, bar);
                for (uint32_t r = lt; r < M; r += ts) {
                    if (!parity_write_mask || parity_write_mask[r] != 0) {
                        scale_and_store_shard_slice(parity_shards[r],
                                                    slab + static_cast<size_t>(K + r) * len, off,
                                                    len, mid_enc_inv_lamd_tw[r]);
                    }
                }
                if (ts > 1u) barrier_sync_r2b(bar);
            });
    }

    // ========================================================================
    // Direct Light-Loss Barycentric Repair (1 <= E_data <= 4, [OPT-6.1])
    // Exact generalized-RS Lagrange interpolation in O(e * K) log-additions,
    // streaming 1 single pass over K surviving shards with 0 FWHT & 0 spills!
    // ========================================================================

    CHEETAH_NOINLINE_NOVEC void compute_bary_numerators(
        const uint32_t* c_erased,
        const uint32_t* c_psurv,
        uint32_t e_d,
        uint32_t* log_N_out) const noexcept {
        for (uint32_t m = 0; m < e_d; ++m) {
            const uint32_t cm = c_erased[m];
            uint32_t acc = bary_w_logs[cm];
            for (uint32_t u = 0; u < e_d; ++u) {
                acc = add_mod_65535(acc, subspace_log[cm ^ c_psurv[u]]);
            }
            for (uint32_t d = 0; d < e_d; ++d) {
                if (d != m) {
                    acc = sub_mod_65535(acc, subspace_log[cm ^ c_erased[d]]);
                }
            }
            log_N_out[m] = acc;
        }
    }

    CHEETAH_NOINLINE_NOVEC void compute_bary_coeff_for_surv(
        uint32_t cs,
        bool is_parity,
        const uint32_t* c_erased,
        const uint32_t* c_psurv,
        const uint32_t* log_N,
        uint32_t e_d,
        TowerTwiddle* out_tw_per_m) const noexcept {
        uint32_t log_D = bary_w_logs[cs];
        for (uint32_t u = 0; u < e_d; ++u) {
            if (!is_parity || c_psurv[u] != cs) {
                log_D = add_mod_65535(log_D, subspace_log[cs ^ c_psurv[u]]);
            }
        }
        for (uint32_t d = 0; d < e_d; ++d) {
            log_D = sub_mod_65535(log_D, subspace_log[cs ^ c_erased[d]]);
        }
        for (uint32_t m = 0; m < e_d; ++m) {
            const uint32_t diff_log = subspace_log[c_erased[m] ^ cs];
            const uint32_t lg = sub_mod_65535(sub_mod_65535(log_N[m], log_D), diff_log);
            out_tw_per_m[m] = make_tower_twiddle(log_exp->exp_tbl[lg], alpha);
        }
    }

    void dispatch_bary_batch_stripe(uint8_t* const* dsts,
                                    const uint8_t* const* srcs,
                                    const TowerTwiddle* tw0,
                                    const TowerTwiddle* tw1,
                                    const TowerTwiddle* tw2,
                                    const TowerTwiddle* tw3,
                                    uint32_t e_d,
                                    uint32_t count,
                                    size_t off,
                                    size_t len,
                                    bool first_batch,
                                    bool last_batch) const noexcept {
        const bool nt = first_batch && last_batch && use_nt_stores;
        if (e_d == 1u) {
            if (len >= 1024u) {
                uint8_t* d0 = dsts[0] + off;
                for (uint32_t j = 0; j < count; ++j) {
                    if (first_batch && j == 0u) {
                        tower_scale_mem_gfni(d0, srcs[0] + off, tw0[0], len);
                    } else {
                        tower_scale_xor_mem_gfni(d0, srcs[j] + off, tw0[j], len);
                    }
                }
            } else {
                bary_accum_1_gfni(dsts[0], srcs, tw0, count, off, len, first_batch, nt);
            }
        } else if (e_d == 2u) {
            bary_accum_2_gfni(dsts[0], dsts[1], srcs, tw0, tw1, count, off, len, first_batch, nt);
        } else if (e_d == 3u) {
            bary_accum_3_gfni(dsts, srcs, tw0, tw1, tw2, count, off, len, first_batch, nt);
        } else {
            bary_accum_4_gfni(dsts, srcs, tw0, tw1, tw2, tw3, count, off, len, first_batch, nt);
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
        uint32_t c_erased[4] = {};
        uint32_t p_surv[4] = {};
        uint32_t c_psurv[4] = {};
        uint8_t* dsts[4] = {};
        uint32_t di = 0;
        for (uint32_t j = 0; j < K && di < e_d; ++j) {
            if (erased_mask[j] != 0u) {
                c_erased[di] = coord_of_shard(j);
                dsts[di] = shards[j];
                ++di;
            }
        }
        uint32_t pi = 0;
        for (uint32_t r = 0; r < M && pi < e_d; ++r) {
            if (erased_mask[K + r] == 0u) {
                p_surv[pi] = K + r;
                c_psurv[pi] = coord_of_shard(K + r);
                ++pi;
            }
        }
        if (di != e_d || pi != e_d) return CodecStatus::TooManyErasures;

        uint32_t log_N[4] = {};
        compute_bary_numerators(c_erased, c_psurv, e_d, log_N);

        const size_t num_stripes = shard_bytes / 64u;
        const size_t strip_cap =
            std::min<size_t>(shard_bytes, (e_d == 1u) ? size_t{8192u} : size_t{4096u});
        auto run_range = [&](size_t range_off, size_t range_len) {
            // Keep concurrent streams <= 8 so 64KB-strided shards never conflict in 12-way L1D / 16-way L2.
            constexpr uint32_t kBatch = 8u;
            const uint8_t* b_srcs[kBatch];
            TowerTwiddle b_tw[4][kBatch];
            TowerTwiddle tmp_tw[4];
            for (size_t sub = 0; sub < range_len; sub += strip_cap) {
                const size_t slen = std::min(strip_cap, range_len - sub);
                uint32_t bcnt = 0;
                uint32_t emitted = 0;
                for (uint32_t j = 0; j < K; ++j) {
                    if (erased_mask[j] != 0u) continue;
                    b_srcs[bcnt] = shards[j];
                    compute_bary_coeff_for_surv(coord_of_shard(j), false, c_erased, c_psurv,
                                                log_N, e_d, tmp_tw);
                    for (uint32_t m = 0; m < e_d; ++m) b_tw[m][bcnt] = tmp_tw[m];
                    ++bcnt;
                    if (bcnt == kBatch) {
                        const bool first = (emitted == 0u);
                        const bool last = ((emitted + bcnt) == K);
                        dispatch_bary_batch_stripe(dsts, b_srcs, b_tw[0], b_tw[1], b_tw[2], b_tw[3],
                                                   e_d, bcnt, range_off + sub, slen, first, last);
                        emitted += bcnt;
                        bcnt = 0;
                    }
                }
                for (uint32_t u = 0; u < e_d; ++u) {
                    b_srcs[bcnt] = shards[p_surv[u]];
                    compute_bary_coeff_for_surv(c_psurv[u], true, c_erased, c_psurv, log_N, e_d,
                                                tmp_tw);
                    for (uint32_t m = 0; m < e_d; ++m) b_tw[m][bcnt] = tmp_tw[m];
                    ++bcnt;
                    if (bcnt == kBatch || (emitted + bcnt) == K) {
                        const bool first = (emitted == 0u);
                        const bool last = ((emitted + bcnt) == K);
                        dispatch_bary_batch_stripe(dsts, b_srcs, b_tw[0], b_tw[1], b_tw[2], b_tw[3],
                                                   e_d, bcnt, range_off + sub, slen, first, last);
                        emitted += bcnt;
                        bcnt = 0;
                    }
                }
            }
            if (use_nt_stores) sfence_x86();
        };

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
            return encode_internal(shards, shards + K, erased_mask + K, shard_bytes, workspace, pool);
        }
        return CodecStatus::Ok;
    }

    CodecStatus exec_direct_bary_planned(uint8_t* const* shards,
                                         const uint8_t* erased_mask,
                                         const uint32_t* d_erased,
                                         const uint32_t* surv_shard_idx,
                                         const TowerTwiddle* const* bary_tw_ptrs,
                                         uint32_t e_d,
                                         uint32_t erased_par_cnt,
                                         size_t shard_bytes,
                                         CodecWorkspace& workspace,
                                         PinnedThreadPool* pool,
                                         DecodeMode mode) const {
        uint8_t* dsts[4] = {};
        for (uint32_t m = 0; m < e_d; ++m) dsts[m] = shards[d_erased[m]];

        const size_t num_stripes = shard_bytes / 64u;
        const size_t strip_cap =
            std::min<size_t>(shard_bytes, (e_d == 1u) ? size_t{8192u} : size_t{4096u});
        auto run_range = [&](size_t range_off, size_t range_len) {
            constexpr uint32_t kBatch = 8u;
            const uint8_t* b_srcs[kBatch];
            for (size_t sub = 0; sub < range_len; sub += strip_cap) {
                const size_t slen = std::min(strip_cap, range_len - sub);
                for (uint32_t pos = 0; pos < K; pos += kBatch) {
                    const uint32_t cnt = std::min<uint32_t>(kBatch, K - pos);
                    for (uint32_t b = 0; b < cnt; ++b) {
                        b_srcs[b] = shards[surv_shard_idx[pos + b]];
                    }
                    const bool first = (pos == 0u);
                    const bool last = (pos + cnt == K);
                    dispatch_bary_batch_stripe(
                        dsts, b_srcs,
                        bary_tw_ptrs[0] + pos,
                        (e_d > 1u) ? (bary_tw_ptrs[1] + pos) : nullptr,
                        (e_d > 2u) ? (bary_tw_ptrs[2] + pos) : nullptr,
                        (e_d > 3u) ? (bary_tw_ptrs[3] + pos) : nullptr,
                        e_d, cnt, range_off + sub, slen, first, last);
                }
            }
            if (use_nt_stores) sfence_x86();
        };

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
            return encode_internal(shards, shards + K, erased_mask + K, shard_bytes, workspace, pool);
        }
        return CodecStatus::Ok;
    }

    // ========================================================================
    // Shared Core Decode Executors (Used by BOTH decode() & decode_with_plan())
    // ========================================================================

    CodecStatus exec_raid5_decode(uint8_t* const* shards,
                                  uint32_t target,
                                  size_t shard_bytes,
                                  PinnedThreadPool* pool) const {
        const size_t num_stripes = shard_bytes / 64u;
        const size_t cb = chunk_bytes;
        auto run_range = [&](size_t off, size_t len) {
            const uint8_t* batch[32];
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                uint32_t bcnt = 0;
                uint32_t emitted = 0;
                for (uint32_t i = 0; i < N; ++i) {
                    if (i == target) continue;
                    batch[bcnt++] = shards[i];
                    if (bcnt == 32u || (emitted + bcnt) == K) {
                        const bool first = (emitted == 0);
                        const bool last = ((emitted + bcnt) == K);
                        raid5_xor_batch_avx2(shards[target], batch, bcnt, off + sub, slen,
                                             first, last && use_nt_stores);
                        emitted += bcnt;
                        bcnt = 0;
                    }
                }
            }
            if (use_nt_stores) sfence_x86();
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

    // Exact Single-Block Coset Parity Recovery:
    // When profile == HighRate, M == T (no shortened parity slots), erased_par_cnt == 0,
    // and ALL erased data shards lie within a single T-block b_e >= 1:
    //   IFFT_{b_e}(D_{b_e}) = IFFT_0(P_0) ^ XOR_{b != b_e} IFFT_b(D_b),
    //   D_{b_e} = FFT_{b_e}(acc).
    // Drops FWHT completely, drops 2 full T-transforms (FFT_0 + IFFT_0), and drops all 2T GF(2^16) scales!
    bool find_single_erased_data_block(const uint8_t* erased_mask,
                                       uint32_t erased_par_cnt,
                                       uint32_t& out_blk,
                                       uint32_t& out_lim) const noexcept {
        if (profile != LCHProfile::HighRate || M != block || M < 2u || erased_par_cnt != 0u) {
            return false;
        }
        const uint32_t T = block;
        uint32_t found_blk = 0u;
        uint32_t lim = 0u;
        for (uint32_t j = 0; j < K; ++j) {
            if (erased_mask[j] != 0u) {
                const uint32_t b = 1u + (j / T);
                if (found_blk == 0u) {
                    found_blk = b;
                } else if (found_blk != b) {
                    return false;
                }
                lim = (j - (b - 1u) * T) + 1u;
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
        const bool zero_copy_planar = (use_planar && !has_gl8_conj);
        const uint32_t erased_pos = (erased_blk - 1u) * T;
        const uint32_t erased_take = std::min(T, K - erased_pos);
        const uint32_t erased_shift = erased_blk * T;

        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar) {
                uint8_t* acc = slab;
                uint8_t* tmp = slab + static_cast<size_t>(T) * len;

                // Block 0 (all T parity shards P_0) -> acc via IFFT_0.
                if (zero_copy_planar) {
                    ifft_slab_from_ptrs(acc, shards + K, nullptr, T, off, T, 0u, len, T, lt, ts,
                                        bar);
                } else {
                    for (uint32_t i = lt; i < T; i += ts) {
                        load_shard_slice(acc + static_cast<size_t>(i) * len, shards[K + i], off,
                                         len);
                    }
                    if (ts > 1u) barrier_sync_r2b(bar);
                    ifft_slab(acc, T, 0u, len, T, lt, ts, bar);
                }

                // Accumulate all surviving data blocks blk != erased_blk into acc.
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    if (blk == erased_blk) continue;
                    const uint32_t pos = (blk - 1u) * T;
                    if (pos >= K) break;
                    const uint32_t take = std::min(T, K - pos);
                    const uint32_t shift = blk * T;
                    if (zero_copy_planar) {
                        ifft_slab_from_ptrs_xor_acc(acc, tmp, shards + pos, nullptr, take, off, T,
                                                    shift, len, take, lt, ts, bar);
                    } else {
                        for (uint32_t i = lt; i < take; i += ts) {
                            load_shard_slice(tmp + static_cast<size_t>(i) * len, shards[pos + i],
                                             off, len);
                        }
                        if (ts > 1u) barrier_sync_r2b(bar);
                        ifft_slab(tmp, T, shift, len, take, lt, ts, bar);
                        for (uint32_t i = lt; i < T; i += ts) {
                            xor_mem_avx2(acc + static_cast<size_t>(i) * len,
                                         tmp + static_cast<size_t>(i) * len, len);
                        }
                        if (ts > 1u) barrier_sync_r2b(bar);
                    }
                }

                // Output-pruned forward FFT on erased_blk directly into erased data shards.
                const uint8_t* wmask = erased_mask + erased_pos;
                if (zero_copy_planar) {
                    fft_slab_to_ptrs(acc, shards + erased_pos, wmask, erased_take, off, T,
                                     erased_shift, len, erased_out_lim, lt, ts, bar);
                } else {
                    fft_slab(acc, T, erased_shift, len, erased_out_lim, lt, ts, bar);
                    for (uint32_t i = lt; i < erased_out_lim; i += ts) {
                        if (wmask[i] != 0u) {
                            store_shard_slice(shards[erased_pos + i],
                                              acc + static_cast<size_t>(i) * len, off, len);
                        }
                    }
                    if (ts > 1u) barrier_sync_r2b(bar);
                }
            });
    }

    CodecStatus exec_high_alg5(uint8_t* const* shards,
                               const uint8_t* erased_mask,
                               const uint8_t* virt_erased,
                               const TowerTwiddle* blk0_lam_tw,
                               uint32_t blk0_active_lim,
                               const HighBlockMeta* blocks,
                               const ErasedItem* erased_items,
                               uint32_t last_erased_blk,
                               uint32_t erased_par_cnt,
                               size_t shard_bytes,
                               CodecWorkspace& workspace,
                               PinnedThreadPool* pool,
                               DecodeMode mode) const {
        const uint32_t T = block;
        const uint32_t num_blocks = n_par / T;
        const bool zero_copy_planar = (use_planar && !has_gl8_conj);

        const CodecStatus st = dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar) {
                uint8_t* h_later = slab;
                uint8_t* tmp = slab + static_cast<size_t>(T) * len;

                // Step 1: Accumulate h_later = XOR_{blk>=1} IFFT_blk(ftilde_blk).
                bool acc_init = false;
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    const auto& bm = blocks[blk];
                    if (bm.surv_in_lim == 0) continue;
                    if (zero_copy_planar) {
                        const uint8_t* const* blk_ptrs = shards + (bm.off - T);
                        const uint8_t* skip_m = virt_erased + bm.off;
                        if (!acc_init) {
                            ifft_slab_from_ptrs(h_later, blk_ptrs, skip_m, bm.surv_in_lim, off,
                                                T, bm.off, len, bm.surv_in_lim, lt, ts, bar);
                            acc_init = true;
                        } else {
                            ifft_slab_from_ptrs_xor_acc(h_later, tmp, blk_ptrs, skip_m,
                                                        bm.surv_in_lim, off, T, bm.off, len,
                                                        bm.surv_in_lim, lt, ts, bar);
                        }
                    } else {
                        uint8_t* dst_blk = acc_init ? tmp : h_later;
                        // Only touch [0..bm.surv_in_lim): ifft_slab overwrites [surv_in_lim..T)!
                        for (uint32_t i = lt; i < bm.surv_in_lim; i += ts) {
                            const uint32_t coord = bm.off + i;
                            if (virt_erased[coord] == 0) {
                                load_shard_slice(dst_blk + static_cast<size_t>(i) * len,
                                                 shards[coord - T], off, len);
                            } else {
                                std::memset(dst_blk + static_cast<size_t>(i) * len, 0, len);
                            }
                        }
                        if (ts > 1u) barrier_sync_r2b(bar);
                        ifft_slab(dst_blk, T, bm.off, len, bm.surv_in_lim, lt, ts, bar);
                        if (acc_init) {
                            for (uint32_t i = lt; i < T; i += ts) {
                                xor_mem_avx2(h_later + static_cast<size_t>(i) * len,
                                             tmp + static_cast<size_t>(i) * len, len);
                            }
                            if (ts > 1u) barrier_sync_r2b(bar);
                        } else {
                            acc_init = true;
                        }
                    }
                }
                if (!acc_init) {
                    for (uint32_t i = lt; i < T; i += ts) {
                        std::memset(h_later + static_cast<size_t>(i) * len, 0, len);
                    }
                    if (ts > 1u) barrier_sync_r2b(bar);
                }

                // Step 2: h_on_vt = FFT_0(h_later) ^ ftilde_0; z_eval0 = h_on_vt * Lambda_0.
                fft_slab(h_later, T, 0u, len, blk0_active_lim, lt, ts, bar);
                // Only touch [0..blk0_active_lim): Step 3 ifft_slab overwrites [blk0_active_lim..T)!
                for (uint32_t i = lt; i < blk0_active_lim; i += ts) {
                    uint8_t* row = h_later + static_cast<size_t>(i) * len;
                    if (virt_erased[i] == 0) {
                        if (zero_copy_planar) {
                            tower_xor_scale_inplace_gfni(row, shards[K + i] + off, blk0_lam_tw[i],
                                                         len);
                        } else {
                            uint8_t* p_tmp = tmp + static_cast<size_t>(i) * len;
                            load_shard_slice(p_tmp, shards[K + i], off, len);
                            xor_mem_avx2(row, p_tmp, len);
                            tower_scale_mem_gfni(row, row, blk0_lam_tw[i], len);
                        }
                    } else {
                        std::memset(row, 0, len);
                    }
                }
                if (ts > 1u) barrier_sync_r2b(bar);

                // Step 3: z_coeffs = IFFT_0(z_eval0).
                ifft_slab(h_later, T, 0u, len, blk0_active_lim, lt, ts, bar);

                // Step 4: Evaluate FFT_blk(z_coeffs) ONLY on data blocks with real erased data!
                // Non-last blocks read immutable h_later out-of-place -> tmp (ZERO copy_mem_avx2);
                // last active block runs directly in-place on h_later!
                for (uint32_t blk = 1u; blk <= last_erased_blk; ++blk) {
                    const auto& bm = blocks[blk];
                    if (bm.erased_out_lim == 0) continue;
                    uint8_t* eval_buf = (blk == last_erased_blk) ? h_later : tmp;
                    if (blk == last_erased_blk) {
                        fft_slab(h_later, T, bm.off, len, bm.erased_out_lim, lt, ts, bar);
                    } else {
                        fft_slab_from_src(tmp, h_later, T, bm.off, len, bm.erased_out_lim, lt, ts,
                                          bar);
                    }
                    const ErasedItem* items = erased_items + bm.item_begin;
                    for (uint32_t idx = lt; idx < bm.item_count; idx += ts) {
                        const uint32_t local_i = items[idx].index;
                        const uint32_t data_j = (bm.off + local_i) - T;
                        scale_and_store_shard_slice(shards[data_j],
                                                    eval_buf + static_cast<size_t>(local_i) * len,
                                                    off, len, items[idx].tw);
                    }
                    if (ts > 1u) barrier_sync_r2b(bar);
                }
            });
        if (st != CodecStatus::Ok) return st;

        if (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0) {
            return encode_internal(shards, shards + K, erased_mask + K, shard_bytes, workspace, pool);
        }
        return CodecStatus::Ok;
    }

    CodecStatus exec_low_alg4(uint8_t* const* shards,
                              const uint8_t* erased_mask,
                              const uint8_t* erased_parent,
                              const TowerTwiddle* surv_lam_tw,
                              const ErasedItem* erased_data_items,
                              uint32_t n_erased_data,
                              const LowParBlockMeta* pblks,
                              uint32_t blk0_in_lim,
                              uint32_t blk0_out_lim,
                              uint32_t erased_par_cnt,
                              size_t shard_bytes,
                              CodecWorkspace& workspace,
                              PinnedThreadPool* pool,
                              DecodeMode mode) const {
        const uint32_t P = block;
        const uint32_t num_blocks = n_par / P;

        const CodecStatus st = dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar) {
                uint8_t* g = slab;
                uint8_t* tmp = slab + static_cast<size_t>(P) * len;

                // Step 1: Block 0 IFFT + formal derivative (skip if Block 0 is completely zero!).
                if (blk0_in_lim > 0) {
                    for (uint32_t i = lt; i < blk0_in_lim; i += ts) {
                        if (erased_parent[i] == 0) {
                            load_and_scale_shard_slice(g + static_cast<size_t>(i) * len,
                                                       shards[i], off, len, surv_lam_tw[i]);
                        } else {
                            std::memset(g + static_cast<size_t>(i) * len, 0, len);
                        }
                    }
                    if (ts > 1u) barrier_sync_r2b(bar);
                    ifft_slab(g, P, 0u, len, blk0_in_lim, lt, ts, bar);
                    formal_deriv_parallel_r2b(g, P, len, all_unit_deriv, deriv_tw.data(),
                                              lt, ts, bar);
                } else {
                    for (uint32_t i = lt; i < P; i += ts) {
                        std::memset(g + static_cast<size_t>(i) * len, 0, len);
                    }
                    if (ts > 1u) barrier_sync_r2b(bar);
                }

                // Step 2: Weighted later blocks g ^= factor_b * IFFT_b(y_b).
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    const auto& pb = pblks[blk];
                    if (pb.in_lim == 0) continue;
                    for (uint32_t i = lt; i < pb.in_lim; i += ts) {
                        const uint32_t coord = pb.off + i;
                        if (erased_parent[coord] == 0) {
                            load_and_scale_shard_slice(tmp + static_cast<size_t>(i) * len,
                                                       shards[K + (coord - P)], off, len,
                                                       surv_lam_tw[coord]);
                        } else {
                            std::memset(tmp + static_cast<size_t>(i) * len, 0, len);
                        }
                    }
                    if (ts > 1u) barrier_sync_r2b(bar);
                    ifft_slab(tmp, P, pb.off, len, pb.in_lim, lt, ts, bar);
                    for (uint32_t i = lt; i < P; i += ts) {
                        tower_scale_xor_mem_gfni(g + static_cast<size_t>(i) * len,
                                                 tmp + static_cast<size_t>(i) * len,
                                                 pb.factor_tw, len);
                    }
                    if (ts > 1u) barrier_sync_r2b(bar);
                }

                // Step 3: Output-pruned FFT_0(g) -> recover erased data!
                fft_slab(g, P, 0u, len, blk0_out_lim, lt, ts, bar);
                for (uint32_t idx = lt; idx < n_erased_data; idx += ts) {
                    const uint32_t j = erased_data_items[idx].index;
                    scale_and_store_shard_slice(shards[j], g + static_cast<size_t>(j) * len,
                                                off, len, erased_data_items[idx].tw);
                }
                if (ts > 1u) barrier_sync_r2b(bar);
            });
        if (st != CodecStatus::Ok) return st;

        if (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0) {
            return encode_internal(shards, shards + K, erased_mask + K, shard_bytes, workspace, pool);
        }
        return CodecStatus::Ok;
    }

    CodecStatus exec_mid_generic(uint8_t* const* shards,
                                 const uint8_t* erased_parent,
                                 const TowerTwiddle* surv_lam_tw,
                                 const ErasedItem* recover_items,
                                 uint32_t n_rec,
                                 uint32_t in_lim,
                                 uint32_t out_lim,
                                 size_t shard_bytes,
                                 CodecWorkspace& workspace,
                                 PinnedThreadPool* pool) const {
        if (n_rec == 0) return CodecStatus::Ok;
        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar) {
                for (uint32_t i = lt; i < in_lim; i += ts) {
                    if (erased_parent[i] == 0) {
                        load_and_scale_shard_slice(slab + static_cast<size_t>(i) * len,
                                                   shards[i], off, len, surv_lam_tw[i]);
                    } else {
                        std::memset(slab + static_cast<size_t>(i) * len, 0, len);
                    }
                }
                if (ts > 1u) barrier_sync_r2b(bar);
                ifft_slab(slab, n_par, 0u, len, in_lim, lt, ts, bar);
                formal_deriv_parallel_r2b(slab, n_par, len, all_unit_deriv, deriv_tw.data(),
                                          lt, ts, bar);
                fft_slab(slab, n_par, 0u, len, out_lim, lt, ts, bar);
                for (uint32_t idx = lt; idx < n_rec; idx += ts) {
                    const uint32_t shard_i = recover_items[idx].index;
                    scale_and_store_shard_slice(shards[shard_i],
                                                slab + static_cast<size_t>(shard_i) * len, off,
                                                len, recover_items[idx].tw);
                }
                if (ts > 1u) barrier_sync_r2b(bar);
            });
    }

    // ========================================================================
    // Core Decode Dispatch (R==1, Light-Loss Barycentric, Alg 5, Alg 4, Mid)
    // ========================================================================

    CodecStatus decode_internal(uint8_t* const* shards,
                                const uint8_t* erased_mask,
                                size_t shard_bytes,
                                CodecWorkspace& workspace,
                                PinnedThreadPool* pool,
                                DecodeMode mode) const {
        uint32_t erased_count = 0;
        uint32_t erased_data_cnt = 0;
        uint32_t erased_par_cnt = 0;
        for (uint32_t i = 0; i < N; ++i) {
            if (erased_mask[i] != 0) {
                ++erased_count;
                if (i < K) ++erased_data_cnt;
                else ++erased_par_cnt;
            }
        }
        if (erased_count > M) return CodecStatus::TooManyErasures;
        if (erased_count == 0 || shard_bytes == 0) return CodecStatus::Ok;

        // Pure parity erasures: skip decode completely!
        if (erased_data_cnt == 0) {
            if (mode == DecodeMode::RecoverDataOnly) return CodecStatus::Ok;
            return encode_internal(shards, shards + K, erased_mask + K, shard_bytes, workspace, pool);
        }

        // Fastpath R == 1 (HighRate T == 1): zero-allocation stack-batched RAID-5 XOR recovery!
        if (profile == LCHProfile::HighRate && M == 1u) {
            uint32_t target = 0;
            for (uint32_t i = 0; i < K; ++i) {
                if (erased_mask[i] != 0) {
                    target = i;
                    break;
                }
            }
            return exec_raid5_decode(shards, target, shard_bytes, pool);
        }

        // Preserve strict workspace contract check across all non-R1 profiles.
        const size_t meta_bytes = metadata_scratch_bytes();
        if (workspace.data() == nullptr ||
            workspace.capacity_bytes() < meta_bytes + slab_bytes_for_tile(64u)) {
            return CodecStatus::WorkspaceTooSmall;
        }

        // [OPT-6.1] Direct 1..4-loss barycentric fastpath (0 FWHT, 1.0x streaming read!).
        if (use_planar && !has_gl8_conj && erased_data_cnt <= 4u && K >= 2u && M >= 2u &&
            !bary_w_logs.empty()) {
            return exec_direct_bary_oneshot(shards, erased_mask, erased_data_cnt, erased_par_cnt,
                                            shard_bytes, workspace, pool, mode);
        }

        // Exact Single-Block Coset Parity fastpath (HighRate, M==T, 0 erased parities, 1 erased block):
        // skips FWHT, skips FFT_0 + IFFT_0, and skips all 2T GF(2^16) scaling passes!
        uint32_t single_blk = 0u;
        uint32_t single_out_lim = 0u;
        if (find_single_erased_data_block(erased_mask, erased_par_cnt, single_blk, single_out_lim)) {
            return exec_high_single_block(shards, erased_mask, single_blk, single_out_lim,
                                          shard_bytes, workspace, pool);
        }

        if (profile == LCHProfile::HighRate) {
            return decode_high_alg5(shards, erased_mask, erased_par_cnt, shard_bytes, workspace,
                                    pool, mode);
        }
        if (profile == LCHProfile::LowRate) {
            return decode_low_alg4(shards, erased_mask, erased_par_cnt, shard_bytes, workspace,
                                   pool, mode);
        }
        return decode_mid_generic(shards, erased_mask, shard_bytes, workspace, pool, mode);
    }

    CodecStatus decode_high_alg5(uint8_t* const* shards,
                                 const uint8_t* erased_mask,
                                 uint32_t erased_par_cnt,
                                 size_t shard_bytes,
                                 CodecWorkspace& workspace,
                                 PinnedThreadPool* pool,
                                 DecodeMode mode) const {
        const size_t meta_bytes = metadata_scratch_bytes();
        if (workspace.data() == nullptr ||
            workspace.capacity_bytes() < meta_bytes + slab_bytes_for_tile(64u)) {
            return CodecStatus::WorkspaceTooSmall;
        }
        const uint32_t T = block;
        const uint32_t num_blocks = n_par / T;

        // Carve 64B-aligned POD metadata from CodecWorkspace prefix (ZERO heap allocations!).
        uint8_t* cur = workspace.data();
        uint8_t* virt_erased = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        uint16_t* loc_logs = reinterpret_cast<uint16_t*>(cur);
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint16_t));
        TowerTwiddle* blk0_lam_tw = reinterpret_cast<TowerTwiddle*>(cur);
        cur += align64(static_cast<size_t>(T) * sizeof(TowerTwiddle));
        HighBlockMeta* blocks = reinterpret_cast<HighBlockMeta*>(cur);
        cur += align64(static_cast<size_t>(num_blocks) * sizeof(HighBlockMeta));
        ErasedItem* erased_items = reinterpret_cast<ErasedItem*>(cur);

        std::memset(virt_erased, 0, n_par);
        uint32_t v_cnt = 0;

        for (uint32_t r = 0; r < M; ++r) {
            if (erased_mask[K + r] != 0) {
                virt_erased[r] = 1;
                ++v_cnt;
            }
        }
        for (uint32_t i = M; i < T; ++i) {
            virt_erased[i] = 1;
            ++v_cnt;
        }
        for (uint32_t j = 0; j < K; ++j) {
            if (erased_mask[j] != 0) {
                virt_erased[T + j] = 1;
                ++v_cnt;
            }
        }
        if (v_cnt > T) return CodecStatus::TooManyErasures;

        for (uint32_t r = 0; r < M && v_cnt < T; ++r) {
            if (virt_erased[r] == 0) {
                virt_erased[r] = 1;
                ++v_cnt;
            }
        }
        for (uint32_t j = K; j > 0 && v_cnt < T; --j) {
            if (virt_erased[T + j - 1u] == 0) {
                virt_erased[T + j - 1u] = 1;
                ++v_cnt;
            }
        }

        eval_locator_logs(virt_erased, loc_logs);

        uint32_t blk0_active_lim = 0;
        for (uint32_t i = 0; i < T; ++i) {
            if (virt_erased[i] == 0) {
                blk0_lam_tw[i] = make_tower_twiddle(log_exp->exp_tbl[loc_logs[i]], alpha);
                blk0_active_lim = i + 1u;
            } else {
                blk0_lam_tw[i] = TowerTwiddle{0, 0, 0, TwiddleKind::Zero};
            }
        }

        const uint16_t c_n = c[n_dim];
        const uint16_t p_nt = normalizer_p(n_par - T);
        uint32_t total_erased_items = 0;
        uint32_t last_erased_blk = 0;

        blocks[0] = HighBlockMeta{0u, 0u, 0u, 0u, 0u};
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            auto& bm = blocks[blk];
            bm = HighBlockMeta{blk * T, 0u, 0u, total_erased_items, 0u};
            if (bm.off >= T + K) continue;
            const uint32_t take = std::min(T, (T + K) - bm.off);
            for (uint32_t i = 0; i < take; ++i) {
                const uint32_t coord = bm.off + i;
                if (virt_erased[coord] == 0) {
                    bm.surv_in_lim = i + 1u;
                }
                if (erased_mask[coord - T] != 0) {
                    bm.erased_out_lim = i + 1u;
                }
            }
            if (bm.erased_out_lim > 0) {
                last_erased_blk = blk;
                const uint16_t s_t_shift = eval_s(block_dim, subspace_pt[bm.off]);
                const uint16_t blk_factor =
                    tower_div(c_n, tower_mul(p_nt, s_t_shift, alpha), alpha);
                for (uint32_t i = 0; i < take; ++i) {
                    const uint32_t coord = bm.off + i;
                    if (erased_mask[coord - T] != 0) {
                        const uint16_t inv_ld = log_exp->exp_tbl[kModulus16 - loc_logs[coord]];
                        const uint16_t reveal = tower_mul(blk_factor, inv_ld, alpha);
                        erased_items[total_erased_items++] =
                            ErasedItem{i, make_tower_twiddle(reveal, alpha)};
                        ++bm.item_count;
                    }
                }
            }
        }

        return exec_high_alg5(shards, erased_mask, virt_erased, blk0_lam_tw, blk0_active_lim,
                              blocks, erased_items, last_erased_blk, erased_par_cnt, shard_bytes,
                              workspace, pool, mode);
    }

    CodecStatus decode_low_alg4(uint8_t* const* shards,
                                const uint8_t* erased_mask,
                                uint32_t erased_par_cnt,
                                size_t shard_bytes,
                                CodecWorkspace& workspace,
                                PinnedThreadPool* pool,
                                DecodeMode mode) const {
        const size_t meta_bytes = metadata_scratch_bytes();
        if (workspace.data() == nullptr ||
            workspace.capacity_bytes() < meta_bytes + slab_bytes_for_tile(64u)) {
            return CodecStatus::WorkspaceTooSmall;
        }
        const uint32_t P = block;
        const uint32_t num_blocks = n_par / P;

        uint8_t* cur = workspace.data();
        uint8_t* erased_parent = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        uint16_t* loc_logs = reinterpret_cast<uint16_t*>(cur);
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint16_t));
        TowerTwiddle* surv_lam_tw = reinterpret_cast<TowerTwiddle*>(cur);
        cur += align64(static_cast<size_t>(n_par) * sizeof(TowerTwiddle));
        ErasedItem* erased_data_items = reinterpret_cast<ErasedItem*>(cur);
        cur += align64(static_cast<size_t>(K) * sizeof(ErasedItem));
        LowParBlockMeta* pblks = reinterpret_cast<LowParBlockMeta*>(cur);

        std::memset(erased_parent, 0, n_par);
        for (uint32_t j = 0; j < K; ++j) {
            if (erased_mask[j] != 0) erased_parent[j] = 1;
        }
        for (uint32_t r = 0; r < M; ++r) {
            if (erased_mask[K + r] != 0) erased_parent[P + r] = 1;
        }
        for (uint32_t i = P + M; i < n_par; ++i) {
            erased_parent[i] = 1;
        }

        eval_locator_logs(erased_parent, loc_logs);

        uint32_t blk0_in_lim = 0;
        uint32_t blk0_out_lim = 0;
        uint32_t n_erased_data = 0;
        for (uint32_t j = 0; j < K; ++j) {
            if (erased_parent[j] == 0) {
                surv_lam_tw[j] = make_tower_twiddle(log_exp->exp_tbl[loc_logs[j]], alpha);
                blk0_in_lim = j + 1u;
            } else {
                blk0_out_lim = j + 1u;
                const uint16_t inv_ld = log_exp->exp_tbl[kModulus16 - loc_logs[j]];
                erased_data_items[n_erased_data++] =
                    ErasedItem{j, make_tower_twiddle(inv_ld, alpha)};
            }
        }

        const uint16_t c_k = c[block_dim];
        pblks[0] = LowParBlockMeta{0u, 0u, TowerTwiddle{}};
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            auto& pb = pblks[blk];
            pb = LowParBlockMeta{blk * P, 0u, TowerTwiddle{}};
            if (pb.off >= P + M) continue;
            const uint32_t take = std::min(P, (P + M) - pb.off);
            for (uint32_t i = 0; i < take; ++i) {
                const uint32_t coord = pb.off + i;
                if (erased_parent[coord] == 0) {
                    surv_lam_tw[coord] =
                        make_tower_twiddle(log_exp->exp_tbl[loc_logs[coord]], alpha);
                    pb.in_lim = i + 1u;
                }
            }
            if (pb.in_lim > 0) {
                const uint16_t s_shift = eval_s(block_dim, subspace_pt[pb.off]);
                const uint16_t factor = tower_div(c_k, s_shift, alpha);
                pb.factor_tw = make_tower_twiddle(factor, alpha);
            }
        }

        return exec_low_alg4(shards, erased_mask, erased_parent, surv_lam_tw, erased_data_items,
                             n_erased_data, pblks, blk0_in_lim, blk0_out_lim, erased_par_cnt,
                             shard_bytes, workspace, pool, mode);
    }

    CodecStatus decode_mid_generic(uint8_t* const* shards,
                                   const uint8_t* erased_mask,
                                   size_t shard_bytes,
                                   CodecWorkspace& workspace,
                                   PinnedThreadPool* pool,
                                   DecodeMode mode) const {
        const size_t meta_bytes = metadata_scratch_bytes();
        if (workspace.data() == nullptr ||
            workspace.capacity_bytes() < meta_bytes + slab_bytes_for_tile(64u)) {
            return CodecStatus::WorkspaceTooSmall;
        }

        uint8_t* cur = workspace.data();
        uint8_t* erased_parent = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        uint16_t* loc_logs = reinterpret_cast<uint16_t*>(cur);
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint16_t));
        TowerTwiddle* surv_lam_tw = reinterpret_cast<TowerTwiddle*>(cur);
        cur += align64(static_cast<size_t>(N) * sizeof(TowerTwiddle));
        ErasedItem* recover_items = reinterpret_cast<ErasedItem*>(cur);

        std::memset(erased_parent, 0, n_par);
        for (uint32_t i = 0; i < N; ++i) {
            if (erased_mask[i] != 0) erased_parent[i] = 1;
        }
        for (uint32_t i = N; i < n_par; ++i) {
            erased_parent[i] = 1;
        }

        eval_locator_logs(erased_parent, loc_logs);

        const uint32_t recover_cap = (mode == DecodeMode::RecoverDataOnly) ? K : N;
        uint32_t in_lim = 0;
        uint32_t out_lim = 0;
        uint32_t n_rec = 0;
        for (uint32_t i = 0; i < N; ++i) {
            if (erased_parent[i] == 0) {
                surv_lam_tw[i] = make_tower_twiddle(log_exp->exp_tbl[loc_logs[i]], alpha);
                in_lim = i + 1u;
            } else if (i < recover_cap) {
                out_lim = i + 1u;
                const uint16_t inv_ld = log_exp->exp_tbl[kModulus16 - loc_logs[i]];
                recover_items[n_rec++] = ErasedItem{i, make_tower_twiddle(inv_ld, alpha)};
            }
        }
        return exec_mid_generic(shards, erased_parent, surv_lam_tw, recover_items, n_rec,
                                in_lim, out_lim, shard_bytes, workspace, pool);
    }
};

// ============================================================================
// Reusable Immutable DecodePlanHandle Implementation (0 Allocs on Execute!)
// ============================================================================

struct Regime2BTowerLCH::DecodePlanHandle::Impl {
    const Regime2BTowerLCH::Impl* owner = nullptr;
    std::vector<uint8_t> expected_erased;
    uint32_t erased_data_cnt = 0;
    uint32_t erased_par_cnt = 0;
    uint32_t raid5_target = 0;
    bool use_direct_bary = false;
    uint32_t single_erased_blk = 0;
    uint32_t single_erased_out_lim = 0;

    // Direct 1..4-loss barycentric precomputed plan:
    std::array<uint32_t, 4> bary_d_erased{};
    std::vector<uint32_t> bary_surv_idx;
    std::array<std::vector<TowerTwiddle>, 4> bary_tw;

    // HighRate Alg 5 precomputed plan:
    std::vector<uint8_t> virt_erased;
    std::vector<TowerTwiddle> blk0_lam_tw;
    uint32_t blk0_active_lim = 0;
    std::vector<Regime2BTowerLCH::Impl::HighBlockMeta> high_blocks;
    std::vector<Regime2BTowerLCH::Impl::ErasedItem> high_erased_items;
    uint32_t last_erased_blk = 0;

    // LowRate Alg 4 precomputed plan:
    std::vector<uint8_t> erased_parent;
    std::vector<TowerTwiddle> surv_lam_tw;
    std::vector<Regime2BTowerLCH::Impl::ErasedItem> low_erased_data_items;
    std::vector<Regime2BTowerLCH::Impl::LowParBlockMeta> low_pblks;
    uint32_t blk0_in_lim = 0;
    uint32_t blk0_out_lim = 0;

    // MidRateFull precomputed plan (supports both RecoverDataOnly and RecoverAllErased):
    std::vector<Regime2BTowerLCH::Impl::ErasedItem> mid_items_data;
    std::vector<Regime2BTowerLCH::Impl::ErasedItem> mid_items_all;
    uint32_t mid_in_lim = 0;
    uint32_t mid_out_lim_data = 0;
    uint32_t mid_out_lim_all = 0;
};

Regime2BTowerLCH::DecodePlanHandle::DecodePlanHandle() = default;
Regime2BTowerLCH::DecodePlanHandle::~DecodePlanHandle() = default;
Regime2BTowerLCH::DecodePlanHandle::DecodePlanHandle(DecodePlanHandle&&) noexcept = default;
Regime2BTowerLCH::DecodePlanHandle& Regime2BTowerLCH::DecodePlanHandle::operator=(
    DecodePlanHandle&&) noexcept = default;

namespace {

CHEETAH_NOINLINE_NOVEC bool r2b_validate_decode_ptrs(
    uint8_t* const* shards,
    const uint8_t* erased_mask,
    uint32_t N,
    uint32_t K,
    DecodeMode mode) noexcept {
    if (!shards || !erased_mask) return false;
    for (uint32_t i = 0; i < N; ++i) {
        const bool needed =
            (erased_mask[i] == 0u) || (mode == DecodeMode::RecoverAllErased) || (i < K);
        if (needed && !shards[i]) return false;
    }
    return true;
}

CHEETAH_NOINLINE_NOVEC bool r2b_mask_matches(
    const uint8_t* erased_mask,
    const uint8_t* expected_erased,
    uint32_t N) noexcept {
    for (uint32_t i = 0; i < N; ++i) {
        const uint8_t v = (erased_mask[i] != 0u) ? 1u : 0u;
        if (v != expected_erased[i]) return false;
    }
    return true;
}

}  // namespace

// ============================================================================
// Public Regime2BTowerLCH Wrapper & Factory
// ============================================================================

Regime2BTowerLCH::Regime2BTowerLCH(const ScheduleConfig& config,
                                   bool use_nt_stores,
                                   LCHProfile force_profile)
    : cfg_(config), impl_(std::make_unique<Impl>()) {
    if (config.N == 0 || config.K == 0 || config.K > config.N || config.N > kOrder16) {
        throw std::invalid_argument("Regime2BTowerLCH requires 1 <= K <= N <= 65536");
    }
    cfg_.family = CodecFamily::Regime2B_TowerLCH;
    cfg_.M = config.N - config.K;
    cfg_.symbol_bits = 16;
    cfg_.chunk_bytes = static_cast<uint32_t>(clamp_tile_bytes(config.chunk_bytes));
    cfg_.num_threads = std::max<uint32_t>(1u, config.num_threads);
    if (cfg_.basis.tower_alpha == 0) cfg_.basis.tower_alpha = kDefaultTowerAlpha;
    if (cfg_.basis.gl8_conjugation == 0) cfg_.basis.gl8_conjugation = kGF256AffineIdentity;
    bool all_basis_zero = true;
    for (uint32_t v : cfg_.basis.basis_vectors) {
        if (v != 0) {
            all_basis_zero = false;
            break;
        }
    }
    // Populate default PhiLCH16 ONLY when basis.dim == 0 or AlgebraicBasis was left at its
    // untouched default-constructed state (dim == 8, field_bits == 8, all basis_vectors == 0).
    // Preserve caller-supplied affine_shift; invalid custom bases (e.g. basis_vectors[0] == 0
    // with dim > 0) flow into impl_->init() and throw std::invalid_argument.
    if (cfg_.basis.dim == 0 ||
        (cfg_.basis.dim == 8 && cfg_.basis.field_bits == 8 && all_basis_zero)) {
        cfg_.basis.field_bits = 16;
        cfg_.basis.frobenius_degree = 1;
        cfg_.basis.dim = 16;
        cfg_.basis.phi8_invariant_dim = 16;
        cfg_.basis.is_standard_cantor = true;
        cfg_.basis.f4_stage_pair_mask = 0xFFu;
        for (uint32_t j = 0; j < 8; ++j) {
            cfg_.basis.basis_vectors[j] = kCantor8[j];
            cfg_.basis.basis_vectors[8 + j] = static_cast<uint32_t>(kCantor8[j]) << 8;
        }
    }

    impl_->init(cfg_, use_nt_stores, force_profile);
}

Regime2BTowerLCH::~Regime2BTowerLCH() = default;

size_t Regime2BTowerLCH::workspace_bytes(size_t shard_bytes) const noexcept {
    return impl_->required_workspace_bytes(shard_bytes);
}

CodecStatus Regime2BTowerLCH::encode(const uint8_t* const* data_shards,
                                     uint8_t* const* parity_shards,
                                     size_t shard_bytes,
                                     CodecWorkspace& workspace,
                                     PinnedThreadPool* pool) const {
    if ((shard_bytes & 63u) != 0) return CodecStatus::InvalidArguments;
    if (cfg_.M == 0 || shard_bytes == 0) return CodecStatus::Ok;
    if (!data_shards || !parity_shards) return CodecStatus::InvalidArguments;
    for (uint32_t j = 0; j < cfg_.K; ++j) {
        if (!data_shards[j]) return CodecStatus::InvalidArguments;
    }
    for (uint32_t r = 0; r < cfg_.M; ++r) {
        if (!parity_shards[r]) return CodecStatus::InvalidArguments;
    }
    return impl_->encode_internal(data_shards, parity_shards, nullptr, shard_bytes, workspace, pool);
}

CodecStatus Regime2BTowerLCH::decode(uint8_t* const* shards,
                                     const uint8_t* erased_mask,
                                     size_t shard_bytes,
                                     CodecWorkspace& workspace,
                                     PinnedThreadPool* pool,
                                     DecodeMode mode) const {
    if ((shard_bytes & 63u) != 0 || !shards || !erased_mask) {
        return CodecStatus::InvalidArguments;
    }
    if (!r2b_validate_decode_ptrs(shards, erased_mask, cfg_.N, cfg_.K, mode)) {
        return CodecStatus::InvalidArguments;
    }
    return impl_->decode_internal(shards, erased_mask, shard_bytes, workspace, pool, mode);
}

Regime2BTowerLCH::DecodePlanHandle Regime2BTowerLCH::create_decode_plan(
    const uint8_t* erased_mask) const {
    if (!erased_mask) {
        throw std::invalid_argument("Regime2BTowerLCH::create_decode_plan: null erased_mask");
    }
    const auto& im = *impl_;
    uint32_t e_d = 0;
    uint32_t e_p = 0;
    for (uint32_t i = 0; i < im.N; ++i) {
        if (erased_mask[i] != 0u) {
            if (i < im.K) ++e_d;
            else ++e_p;
        }
    }
    if (e_d + e_p > im.M) {
        throw std::invalid_argument("Regime2BTowerLCH::create_decode_plan: too many erasures");
    }

    DecodePlanHandle handle;
    handle.impl = std::make_unique<DecodePlanHandle::Impl>();
    auto& p = *handle.impl;
    p.owner = impl_.get();
    p.erased_data_cnt = e_d;
    p.erased_par_cnt = e_p;
    p.expected_erased.resize(im.N);
    for (uint32_t i = 0; i < im.N; ++i) {
        p.expected_erased[i] = (erased_mask[i] != 0u) ? 1u : 0u;
    }

    if (e_d == 0u) return handle;

    if (im.profile == LCHProfile::HighRate && im.M == 1u) {
        for (uint32_t j = 0; j < im.K; ++j) {
            if (erased_mask[j] != 0u) {
                p.raid5_target = j;
                break;
            }
        }
        return handle;
    }

    // [OPT-6.1] Direct 1..4-loss barycentric precomputed plan (0 FWHT, 0 log lookups on execute!).
    if (im.use_planar && !im.has_gl8_conj && e_d <= 4u && im.K >= 2u && im.M >= 2u &&
        !im.bary_w_logs.empty()) {
        p.use_direct_bary = true;
        uint32_t c_erased[4] = {};
        uint32_t p_surv[4] = {};
        uint32_t c_psurv[4] = {};
        uint32_t di = 0;
        for (uint32_t j = 0; j < im.K && di < e_d; ++j) {
            if (erased_mask[j] != 0u) {
                p.bary_d_erased[di] = j;
                c_erased[di] = im.coord_of_shard(j);
                ++di;
            }
        }
        uint32_t pi = 0;
        for (uint32_t r = 0; r < im.M && pi < e_d; ++r) {
            if (erased_mask[im.K + r] == 0u) {
                p_surv[pi] = im.K + r;
                c_psurv[pi] = im.coord_of_shard(im.K + r);
                ++pi;
            }
        }
        uint32_t log_N[4] = {};
        im.compute_bary_numerators(c_erased, c_psurv, e_d, log_N);
        p.bary_surv_idx.resize(im.K);
        for (uint32_t m = 0; m < e_d; ++m) p.bary_tw[m].resize(im.K);
        uint32_t s_pos = 0;
        TowerTwiddle tmp_tw[4];
        for (uint32_t j = 0; j < im.K; ++j) {
            if (erased_mask[j] != 0u) continue;
            p.bary_surv_idx[s_pos] = j;
            im.compute_bary_coeff_for_surv(im.coord_of_shard(j), false, c_erased, c_psurv,
                                           log_N, e_d, tmp_tw);
            for (uint32_t m = 0; m < e_d; ++m) p.bary_tw[m][s_pos] = tmp_tw[m];
            ++s_pos;
        }
        for (uint32_t u = 0; u < e_d; ++u) {
            p.bary_surv_idx[s_pos] = p_surv[u];
            im.compute_bary_coeff_for_surv(c_psurv[u], true, c_erased, c_psurv, log_N, e_d, tmp_tw);
            for (uint32_t m = 0; m < e_d; ++m) p.bary_tw[m][s_pos] = tmp_tw[m];
            ++s_pos;
        }
        return handle;
    }

    // Exact Single-Block Coset Parity plan (0 FWHT, drops 2 transforms + all GF(2^16) scales!).
    if (im.find_single_erased_data_block(erased_mask, e_p, p.single_erased_blk,
                                         p.single_erased_out_lim)) {
        return handle;
    }

    std::vector<uint16_t> loc_logs(im.n_par, 0);

    if (im.profile == LCHProfile::HighRate) {
        const uint32_t T = im.block;
        const uint32_t num_blocks = im.n_par / T;
        p.virt_erased.assign(im.n_par, 0);
        uint32_t v_cnt = 0;
        for (uint32_t r = 0; r < im.M; ++r) {
            if (erased_mask[im.K + r] != 0u) { p.virt_erased[r] = 1; ++v_cnt; }
        }
        for (uint32_t i = im.M; i < T; ++i) { p.virt_erased[i] = 1; ++v_cnt; }
        for (uint32_t j = 0; j < im.K; ++j) {
            if (erased_mask[j] != 0u) { p.virt_erased[T + j] = 1; ++v_cnt; }
        }
        for (uint32_t r = 0; r < im.M && v_cnt < T; ++r) {
            if (p.virt_erased[r] == 0) { p.virt_erased[r] = 1; ++v_cnt; }
        }
        for (uint32_t j = im.K; j > 0 && v_cnt < T; --j) {
            if (p.virt_erased[T + j - 1u] == 0) { p.virt_erased[T + j - 1u] = 1; ++v_cnt; }
        }
        im.eval_locator_logs(p.virt_erased.data(), loc_logs.data());

        p.blk0_lam_tw.resize(T);
        p.blk0_active_lim = 0;
        for (uint32_t i = 0; i < T; ++i) {
            if (p.virt_erased[i] == 0) {
                p.blk0_lam_tw[i] = make_tower_twiddle(im.log_exp->exp_tbl[loc_logs[i]], im.alpha);
                p.blk0_active_lim = i + 1u;
            } else {
                p.blk0_lam_tw[i] = TowerTwiddle{0, 0, 0, TwiddleKind::Zero};
            }
        }
        const uint16_t c_n = im.c[im.n_dim];
        const uint16_t p_nt = im.normalizer_p(im.n_par - T);
        p.high_blocks.resize(num_blocks);
        p.high_blocks[0] = Impl::HighBlockMeta{0u, 0u, 0u, 0u, 0u};
        p.high_erased_items.reserve(e_d);
        p.last_erased_blk = 0;
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            auto& bm = p.high_blocks[blk];
            bm = Impl::HighBlockMeta{blk * T, 0u, 0u,
                                     static_cast<uint32_t>(p.high_erased_items.size()), 0u};
            if (bm.off >= T + im.K) continue;
            const uint32_t take = std::min(T, (T + im.K) - bm.off);
            for (uint32_t i = 0; i < take; ++i) {
                const uint32_t coord = bm.off + i;
                if (p.virt_erased[coord] == 0) bm.surv_in_lim = i + 1u;
                if (erased_mask[coord - T] != 0u) bm.erased_out_lim = i + 1u;
            }
            if (bm.erased_out_lim > 0) {
                p.last_erased_blk = blk;
                const uint16_t s_t_shift = im.eval_s(im.block_dim, im.subspace_pt[bm.off]);
                const uint16_t blk_factor =
                    tower_div(c_n, tower_mul(p_nt, s_t_shift, im.alpha), im.alpha);
                for (uint32_t i = 0; i < take; ++i) {
                    const uint32_t coord = bm.off + i;
                    if (erased_mask[coord - T] != 0u) {
                        const uint16_t inv_ld = im.log_exp->exp_tbl[kModulus16 - loc_logs[coord]];
                        const uint16_t reveal = tower_mul(blk_factor, inv_ld, im.alpha);
                        p.high_erased_items.push_back(
                            Impl::ErasedItem{i, make_tower_twiddle(reveal, im.alpha)});
                        ++bm.item_count;
                    }
                }
            }
        }
        return handle;
    }

    if (im.profile == LCHProfile::LowRate) {
        const uint32_t P = im.block;
        const uint32_t num_blocks = im.n_par / P;
        p.erased_parent.assign(im.n_par, 0);
        for (uint32_t j = 0; j < im.K; ++j) if (erased_mask[j] != 0u) p.erased_parent[j] = 1;
        for (uint32_t r = 0; r < im.M; ++r) if (erased_mask[im.K + r] != 0u) p.erased_parent[P + r] = 1;
        for (uint32_t i = P + im.M; i < im.n_par; ++i) p.erased_parent[i] = 1;
        im.eval_locator_logs(p.erased_parent.data(), loc_logs.data());

        p.surv_lam_tw.resize(im.n_par);
        p.blk0_in_lim = 0;
        p.blk0_out_lim = 0;
        p.low_erased_data_items.reserve(e_d);
        for (uint32_t j = 0; j < im.K; ++j) {
            if (p.erased_parent[j] == 0) {
                p.surv_lam_tw[j] = make_tower_twiddle(im.log_exp->exp_tbl[loc_logs[j]], im.alpha);
                p.blk0_in_lim = j + 1u;
            } else {
                p.blk0_out_lim = j + 1u;
                const uint16_t inv_ld = im.log_exp->exp_tbl[kModulus16 - loc_logs[j]];
                p.low_erased_data_items.push_back(
                    Impl::ErasedItem{j, make_tower_twiddle(inv_ld, im.alpha)});
            }
        }
        const uint16_t c_k = im.c[im.block_dim];
        p.low_pblks.resize(num_blocks);
        p.low_pblks[0] = Impl::LowParBlockMeta{0u, 0u, TowerTwiddle{}};
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            auto& pb = p.low_pblks[blk];
            pb = Impl::LowParBlockMeta{blk * P, 0u, TowerTwiddle{}};
            if (pb.off >= P + im.M) continue;
            const uint32_t take = std::min(P, (P + im.M) - pb.off);
            for (uint32_t i = 0; i < take; ++i) {
                const uint32_t coord = pb.off + i;
                if (p.erased_parent[coord] == 0) {
                    p.surv_lam_tw[coord] =
                        make_tower_twiddle(im.log_exp->exp_tbl[loc_logs[coord]], im.alpha);
                    pb.in_lim = i + 1u;
                }
            }
            if (pb.in_lim > 0) {
                const uint16_t s_shift = im.eval_s(im.block_dim, im.subspace_pt[pb.off]);
                const uint16_t factor = tower_div(c_k, s_shift, im.alpha);
                pb.factor_tw = make_tower_twiddle(factor, im.alpha);
            }
        }
        return handle;
    }

    // MidRateFull
    p.erased_parent.assign(im.n_par, 0);
    for (uint32_t i = 0; i < im.N; ++i) if (erased_mask[i] != 0u) p.erased_parent[i] = 1;
    for (uint32_t i = im.N; i < im.n_par; ++i) p.erased_parent[i] = 1;
    im.eval_locator_logs(p.erased_parent.data(), loc_logs.data());

    p.surv_lam_tw.resize(im.N);
    p.mid_in_lim = 0;
    p.mid_out_lim_data = 0;
    p.mid_out_lim_all = 0;
    p.mid_items_data.reserve(e_d);
    p.mid_items_all.reserve(e_d + e_p);
    for (uint32_t i = 0; i < im.N; ++i) {
        if (p.erased_parent[i] == 0) {
            p.surv_lam_tw[i] = make_tower_twiddle(im.log_exp->exp_tbl[loc_logs[i]], im.alpha);
            p.mid_in_lim = i + 1u;
        } else {
            const uint16_t inv_ld = im.log_exp->exp_tbl[kModulus16 - loc_logs[i]];
            const Impl::ErasedItem item{i, make_tower_twiddle(inv_ld, im.alpha)};
            p.mid_items_all.push_back(item);
            p.mid_out_lim_all = i + 1u;
            if (i < im.K) {
                p.mid_items_data.push_back(item);
                p.mid_out_lim_data = i + 1u;
            }
        }
    }
    return handle;
}

CodecStatus Regime2BTowerLCH::decode_with_plan(const DecodePlanHandle& plan,
                                               uint8_t* const* shards,
                                               const uint8_t* erased_mask,
                                               size_t shard_bytes,
                                               CodecWorkspace& workspace,
                                               PinnedThreadPool* pool,
                                               DecodeMode mode) const {
    if ((shard_bytes & 63u) != 0 || !shards || !erased_mask || !plan.impl) {
        return CodecStatus::InvalidArguments;
    }
    if (!r2b_validate_decode_ptrs(shards, erased_mask, cfg_.N, cfg_.K, mode)) {
        return CodecStatus::InvalidArguments;
    }
    const auto& p = *plan.impl;
    if (p.owner != impl_.get() || p.expected_erased.size() != cfg_.N ||
        !r2b_mask_matches(erased_mask, p.expected_erased.data(), cfg_.N)) {
        return CodecStatus::InvalidArguments;
    }
    if (p.erased_data_cnt + p.erased_par_cnt > cfg_.M) return CodecStatus::TooManyErasures;
    if (p.erased_data_cnt + p.erased_par_cnt == 0u || shard_bytes == 0u) return CodecStatus::Ok;
    if (p.erased_data_cnt == 0u) {
        if (mode == DecodeMode::RecoverDataOnly) return CodecStatus::Ok;
        return impl_->encode_internal(shards, shards + cfg_.K, erased_mask + cfg_.K, shard_bytes,
                                      workspace, pool);
    }
    if (impl_->profile == LCHProfile::HighRate && impl_->M == 1u) {
        return impl_->exec_raid5_decode(shards, p.raid5_target, shard_bytes, pool);
    }
    const size_t meta_bytes = impl_->metadata_scratch_bytes();
    if (workspace.data() == nullptr ||
        workspace.capacity_bytes() < meta_bytes + impl_->slab_bytes_for_tile(64u)) {
        return CodecStatus::WorkspaceTooSmall;
    }

    if (p.use_direct_bary) {
        const TowerTwiddle* tw_ptrs[4] = {
            p.bary_tw[0].data(),
            (p.erased_data_cnt > 1u) ? p.bary_tw[1].data() : nullptr,
            (p.erased_data_cnt > 2u) ? p.bary_tw[2].data() : nullptr,
            (p.erased_data_cnt > 3u) ? p.bary_tw[3].data() : nullptr,
        };
        return impl_->exec_direct_bary_planned(
            shards, erased_mask, p.bary_d_erased.data(), p.bary_surv_idx.data(), tw_ptrs,
            p.erased_data_cnt, p.erased_par_cnt, shard_bytes, workspace, pool, mode);
    }
    if (p.single_erased_blk != 0u) {
        return impl_->exec_high_single_block(shards, erased_mask, p.single_erased_blk,
                                             p.single_erased_out_lim, shard_bytes, workspace, pool);
    }
    if (impl_->profile == LCHProfile::HighRate) {
        return impl_->exec_high_alg5(shards, erased_mask, p.virt_erased.data(),
                                     p.blk0_lam_tw.data(), p.blk0_active_lim,
                                     p.high_blocks.data(), p.high_erased_items.data(),
                                     p.last_erased_blk, p.erased_par_cnt, shard_bytes, workspace,
                                     pool, mode);
    }
    if (impl_->profile == LCHProfile::LowRate) {
        return impl_->exec_low_alg4(
            shards, erased_mask, p.erased_parent.data(), p.surv_lam_tw.data(),
            p.low_erased_data_items.data(), static_cast<uint32_t>(p.low_erased_data_items.size()),
            p.low_pblks.data(), p.blk0_in_lim, p.blk0_out_lim, p.erased_par_cnt, shard_bytes,
            workspace, pool, mode);
    }
    if (mode == DecodeMode::RecoverDataOnly) {
        return impl_->exec_mid_generic(shards, p.erased_parent.data(), p.surv_lam_tw.data(),
                                       p.mid_items_data.data(),
                                       static_cast<uint32_t>(p.mid_items_data.size()),
                                       p.mid_in_lim, p.mid_out_lim_data, shard_bytes, workspace,
                                       pool);
    }
    return impl_->exec_mid_generic(shards, p.erased_parent.data(), p.surv_lam_tw.data(),
                                   p.mid_items_all.data(),
                                   static_cast<uint32_t>(p.mid_items_all.size()),
                                   p.mid_in_lim, p.mid_out_lim_all, shard_bytes, workspace, pool);
}

std::vector<uint16_t> Regime2BTowerLCH::systematic_eval_points() const {
    std::vector<uint16_t> pts;
    pts.reserve(cfg_.N);
    if (cfg_.M == 0 || impl_->profile == LCHProfile::MidRateFull) {
        for (uint32_t i = 0; i < cfg_.N; ++i) pts.push_back(impl_->omega_pt[i]);
    } else if (impl_->profile == LCHProfile::HighRate) {
        for (uint32_t j = 0; j < cfg_.K; ++j) pts.push_back(impl_->omega_pt[impl_->block + j]);
        for (uint32_t r = 0; r < cfg_.M; ++r) pts.push_back(impl_->omega_pt[r]);
    } else {
        for (uint32_t j = 0; j < cfg_.K; ++j) pts.push_back(impl_->omega_pt[j]);
        for (uint32_t r = 0; r < cfg_.M; ++r) pts.push_back(impl_->omega_pt[impl_->block + r]);
    }
    return pts;
}

LCHProfile Regime2BTowerLCH::profile() const noexcept { return impl_->profile; }

bool Regime2BTowerLCH::is_unshortened() const noexcept {
    if (cfg_.M == 0 || impl_->profile == LCHProfile::MidRateFull) return true;
    if (impl_->profile == LCHProfile::HighRate) return (impl_->block + cfg_.K) == impl_->n_par;
    return cfg_.K == impl_->block;
}

uint32_t Regime2BTowerLCH::parent_size() const noexcept { return impl_->n_par; }
uint32_t Regime2BTowerLCH::block_size() const noexcept { return impl_->block; }
uint32_t Regime2BTowerLCH::subfield_stage_count() const noexcept {
    return impl_->full_subfield_stages;
}
bool Regime2BTowerLCH::use_nt_stores() const noexcept { return impl_->use_nt_stores; }

std::unique_ptr<IErasureCodec> make_regime2b_codec(const ScheduleConfig& config) {
    return std::make_unique<Regime2BTowerLCH>(config);
}

}  // namespace fafft

#endif  // defined(__x86_64__) || defined(_M_X64)
