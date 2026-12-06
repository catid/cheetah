// PhiLCH32: Double-Subfield-Collapsed GF(2^32) Tower-LCH Baseline-ISA Engine.
// Compiled in CHEETAH_BASELINE_SOURCES (strict baseline ISA, zero AVX/AVX2/GFNI/SSSE3).
// Dispatches all hot vector loops through const r2b32::R2B32KernelTable* so all 5 CPU ISAs
// (AVX2+GFNI, AVX2, SSSE3, ARM NEON, Scalar) share bit-exact wire format and math.

#include "regime2b/regime2b_tower_lch32.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "cheetah_compiler.hpp"
#include "fafft/gf256.hpp"
#include "fafft/gf65536_tower.hpp"

namespace fafft {

namespace {

constexpr uint8_t kCantor8[8] = {0x01, 0xBC, 0x5C, 0x0C, 0xAE, 0x5A, 0x0E, 0x84};
constexpr uint32_t kMaxPhiLCH32Dim = 22u;
constexpr uint32_t kMaxPhiLCH32Cap = uint32_t{1} << kMaxPhiLCH32Dim;  // 4,194,304
constexpr uint32_t kSpilloverCauchyMaxD = 32u;
constexpr uint64_t kSpilloverCauchyMaxEntries = 131072ull;  // <= 2 MiB dense Cauchy matrix
constexpr size_t kTargetSlabBytes = size_t{16u} * 1024u * 1024u;
constexpr size_t kMaxTotalSlabBudget = size_t{64u} * 1024u * 1024u;
constexpr size_t kL1ResidentBytes = size_t{32u} * 1024u;

inline uint32_t next_pow2_u32(uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    return uint32_t{1} << (32u - static_cast<uint32_t>(std::countl_zero(v - 1u)));
}

inline uint64_t next_pow2_u64(uint64_t v) noexcept {
    if (v <= 1ull) return 1ull;
    uint64_t p = 1ull;
    while (p < v && p < (uint64_t{1} << 63u)) p <<= 1u;
    return p;
}

inline uint32_t log2_pow2_u32(uint32_t x) noexcept {
    return (x <= 1u) ? 0u : static_cast<uint32_t>(std::countr_zero(x));
}

inline bool is_aligned64(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & uintptr_t(63u)) == 0u;
}

CHEETAH_NOINLINE void barrier_sync_r2b32(SpinBarrier* bar) noexcept {
    if (bar != nullptr) {
        bar->arrive_and_wait();
    }
}

// 64B tail pad/unpad between wire [16B b0 | 16B b1 | 16B b2 | 16B b3] and
// 128B internal packet [16B b0 | 16B 0 | 16B b1 | 16B 0 | 16B b2 | 16B 0 | 16B b3 | 16B 0].
inline void pad_64_to_128(uint8_t* __restrict dst128, const uint8_t* __restrict src64) noexcept {
    std::memset(dst128, 0, 128u);
    std::memcpy(dst128 + 0u, src64 + 0u, 16u);
    std::memcpy(dst128 + 32u, src64 + 16u, 16u);
    std::memcpy(dst128 + 64u, src64 + 32u, 16u);
    std::memcpy(dst128 + 96u, src64 + 48u, 16u);
}

inline void unpad_128_to_64(uint8_t* __restrict dst64, const uint8_t* __restrict src128) noexcept {
    std::memcpy(dst64 + 0u, src128 + 0u, 16u);
    std::memcpy(dst64 + 16u, src128 + 32u, 16u);
    std::memcpy(dst64 + 32u, src128 + 64u, 16u);
    std::memcpy(dst64 + 48u, src128 + 96u, 16u);
}

inline void unpad_xor_128_into_64(uint8_t* __restrict dst64,
                                  const uint8_t* __restrict src128) noexcept {
    for (size_t i = 0u; i < 16u; ++i) {
        dst64[i] ^= src128[i];
        dst64[16u + i] ^= src128[32u + i];
        dst64[32u + i] ^= src128[64u + i];
        dst64[48u + i] ^= src128[96u + i];
    }
}

enum class StageTier : uint8_t {
    GF256 = 0,
    GF65536 = 1,
    GF2p32 = 2,
};

struct ChunkDesc {
    size_t off = 0u;
    size_t len = 0u;  // Either multiple of 128 B (<= tile) OR exactly 64 B (final tail)
};

}  // namespace

ScheduleConfig make_regime2b32_config(uint32_t N,
                                      uint32_t K,
                                      uint32_t num_threads,
                                      uint32_t chunk_bytes) noexcept {
    ScheduleConfig sc{};
    sc.family = CodecFamily::Regime2B_TowerLCH;
    sc.N = N;
    sc.K = K;
    sc.M = (N >= K) ? (N - K) : 0u;
    sc.symbol_bits = 32u;
    sc.chunk_bytes = (chunk_bytes >= 128u) ? (chunk_bytes & ~uint32_t(127u)) : 128u;
    sc.unroll_factor = 2u;
    sc.use_planar_layout = true;
    sc.use_hugepages = true;
    sc.num_threads = (num_threads == 0u) ? 1u : num_threads;
    sc.parallel_strategy = (sc.num_threads <= 1u) ? ParallelStrategy::SingleThread
                                                  : ParallelStrategy::ShardChunkParallel;
    const uint32_t n_par = next_pow2_u32(std::max<uint32_t>(2u, N));
    const uint32_t dim = std::min<uint32_t>(kMaxPhiLCH32Dim, log2_pow2_u32(n_par));
    sc.num_stages = static_cast<uint8_t>(dim);
    for (uint32_t s = 0u; s < dim && s < sc.stage_radices.size(); ++s) {
        sc.stage_radices[s] = StageRadix::Radix8;
    }
    sc.basis.field_bits = 32u;
    sc.basis.frobenius_degree = 1u;
    sc.basis.tower_alpha = kDefaultTowerAlpha;
    sc.basis.dim = static_cast<uint8_t>(dim);
    sc.basis.phi8_invariant_dim = static_cast<uint8_t>(dim);
    sc.basis.deg4_repr = Deg4Representation::IteratedQuadraticTower;
    sc.basis.deg4_extension_poly = kDefaultTower32Beta;
    sc.basis.affine_shift = 0u;
    sc.basis.gl8_conjugation = kGF256AffineIdentity;
    sc.basis.is_standard_cantor = true;
    for (uint32_t j = 0u; j < 8u; ++j) {
        sc.basis.basis_vectors[j] = kCantor8[j];
        sc.basis.basis_vectors[8u + j] = static_cast<uint32_t>(kCantor8[j]) << 8;
        sc.basis.basis_vectors[16u + j] = static_cast<uint32_t>(kCantor8[j]) << 16;
    }
    return sc;
}

// ============================================================================
// Regime2BTowerLCH32::Impl
// ============================================================================

struct Regime2BTowerLCH32::Impl {
    const r2b32::R2B32KernelTable* kt = nullptr;
    uint32_t N = 0u;
    uint32_t K = 0u;
    uint32_t M = 0u;
    uint8_t alpha = kDefaultTowerAlpha;
    uint16_t beta = kDefaultTower32Beta;
    uint32_t gamma = 0u;
    uint32_t max_threads = 1u;
    uint32_t cfg_chunk_bytes = 4096u;
    bool use_nt_stores = false;

    PhiLCH32Profile profile = PhiLCH32Profile::HighRate;
    PhiLCH32SpilloverMode spillover_mode = PhiLCH32SpilloverMode::None;
    bool has_spillover = false;
    uint32_t n_par = 2u;
    uint32_t n_dim = 1u;
    uint32_t T = 1u;
    uint32_t t_dim = 0u;
    uint32_t num_blocks = 2u;
    uint32_t bulk_k = 0u;         // HighRate: bulk data count in [T..n_par)
    uint32_t bulk_r = 0u;         // LowRate:  bulk parity count in [T..n_par)
    uint32_t spillover_count = 0u;
    uint32_t spillover_d = 0u;

    // Compact LCH recurrence tables (< 6 KiB total!)
    std::array<uint32_t, 24> basis_v{};
    std::array<uint32_t, 24> b{};
    std::array<uint32_t, 24> b_inv{};
    std::array<uint32_t, 25> c{};
    std::array<uint32_t, 24> s_gamma{};
    std::array<uint32_t, 24> sbar_gamma{};
    std::array<uint8_t, 24> f4_omega{};
    std::array<std::array<uint32_t, 24>, 24> s_basis{};
    std::array<std::array<uint32_t, 24>, 24> sbar_basis{};
    // Binary-increment prefix XOR table: tw_diff[st][k] = XOR_{j=0..k} sbar_basis[st][st + 1 + j]
    std::array<std::array<uint32_t, 24>, 24> tw_diff{};
    bool all_unit_deriv = true;

    // Split 11-bit evaluation point tables (16 KiB, L1d-resident) for up to 2^22 points!
    std::array<uint32_t, 2048> pt_lo{};
    std::array<uint32_t, 2048> pt_hi{};

    // Static Spillover Block-0 Interpolation tables (computed ONCE at plan time; <= 8 MiB max!):
    //   - Cauchy:   M * d (HighRate) or d * K (LowRate) pre-folded Tower32Twiddles (<= 2 MiB)
    //   - MiniLCH:  mini_lam_surv + mini_inv_lam_d (total T uint32_ts <= 8 MiB)
    std::vector<Tower32Twiddle> cauchy_tw;
    std::vector<uint32_t> mini_lam_surv;
    std::vector<uint32_t> mini_inv_lam_d;

    // ------------------------------------------------------------------------
    // O(1) Finite Field & Evaluation Point Helpers
    // ------------------------------------------------------------------------

    inline uint32_t gf_mul(uint32_t a, uint32_t b_val) const noexcept {
        return tower32_mul(a, b_val, alpha, beta);
    }

    inline uint32_t gf_inv(uint32_t a) const noexcept {
        return tower32_inv(a, alpha, beta);
    }

    inline uint32_t gf_div(uint32_t a, uint32_t b_val) const noexcept {
        return tower32_div(a, b_val, alpha, beta);
    }

    inline uint32_t point(uint32_t idx) const noexcept {
        return pt_lo[idx & 2047u] ^ pt_hi[(idx >> 11u) & 2047u];
    }

    inline uint32_t subspace_point(uint32_t idx) const noexcept {
        return (pt_lo[idx & 2047u] ^ gamma) ^ pt_hi[(idx >> 11u) & 2047u];
    }

    // Exact s_j(subspace_point(idx)) in O(popcount(idx >> j)) XORs!
    inline uint32_t eval_s_subspace(uint32_t j, uint32_t idx) const noexcept {
        if (j >= n_dim) return 0u;
        uint32_t acc = 0u;
        uint32_t bits = idx >> j;
        while (bits != 0u) {
            const uint32_t k = static_cast<uint32_t>(std::countr_zero(bits));
            if (j + k < 24u) acc ^= s_basis[j][j + k];
            bits &= bits - 1u;
        }
        return acc;
    }

    inline uint32_t eval_s_bar_point(uint32_t j, uint32_t idx) const noexcept {
        if (j >= n_dim) return sbar_gamma[j];
        uint32_t acc = sbar_gamma[j];
        uint32_t bits = idx >> j;
        while (bits != 0u) {
            const uint32_t k = static_cast<uint32_t>(std::countr_zero(bits));
            if (j + k < 24u) acc ^= sbar_basis[j][j + k];
            bits &= bits - 1u;
        }
        return acc;
    }

    // Exact twiddle s_bar_st(point(blk)) for butterfly group at index `blk` (aligned to 2^(st+1)).
    inline uint32_t twiddle_raw(uint32_t st, uint32_t blk) const noexcept {
        if (st >= 22u) return 0u;
        uint32_t acc = sbar_gamma[st];
        uint32_t bits = blk >> (st + 1u);
        while (bits != 0u) {
            const uint32_t k = static_cast<uint32_t>(std::countr_zero(bits));
            const uint32_t idx = st + 1u + k;
            if (idx < 24u) acc ^= sbar_basis[st][idx];
            bits &= bits - 1u;
        }
        return acc;
    }

    // Dynamic per-(shift, q) subfield collapse tier (exact match with tower_lch32.py:211-225).
    inline StageTier stage_tier_in_block(uint32_t st, uint32_t shift, uint32_t q) const noexcept {
        if (st >= 22u) return StageTier::GF2p32;
        uint32_t mask_or = twiddle_raw(st, shift);
        const uint32_t lim = std::min<uint32_t>(q, 23u);
        for (uint32_t k = st + 1u; k < lim; ++k) {
            mask_or |= sbar_basis[st][k];
        }
        if ((mask_or >> 8u) == 0u) return StageTier::GF256;
        if ((mask_or >> 16u) == 0u) return StageTier::GF65536;
        return StageTier::GF2p32;
    }

    // O(1) coordinate mapping between parent [0..n_par) and user [0..K-1] data / [0..M-1] parity.
    inline uint32_t data_parent_idx(uint32_t j) const noexcept {
        if (profile == PhiLCH32Profile::LowRate) {
            return j;
        }
        if (!has_spillover || j < bulk_k) {
            return T + j;
        }
        return M + (j - bulk_k);
    }

    inline uint32_t parity_parent_idx(uint32_t j) const noexcept {
        if (profile == PhiLCH32Profile::HighRate) {
            return j;
        }
        if (!has_spillover || j < bulk_r) {
            return T + j;
        }
        return K + (j - bulk_r);
    }

    // ------------------------------------------------------------------------
    // Montgomery Batch Inversion (Zero Heap Allocations!)
    //   out[i] = vals[i]^{-1} for i in [0..n-1] (out must not alias vals when n > 1).
    // ------------------------------------------------------------------------

    void montgomery_batch_inv(const uint32_t* vals, uint32_t* out, uint32_t n) const noexcept {
        if (n == 0u) return;
        if (n == 1u) {
            out[0] = gf_inv(vals[0]);
            return;
        }
        out[0] = vals[0];
        for (uint32_t i = 1u; i < n; ++i) {
            out[i] = gf_mul(out[i - 1u], vals[i]);
        }
        uint32_t inv_acc = gf_inv(out[n - 1u]);
        for (uint32_t i = n - 1u; i > 0u; --i) {
            out[i] = gf_mul(inv_acc, out[i - 1u]);
            inv_acc = gf_mul(inv_acc, vals[i]);
        }
        out[0] = inv_acc;
    }

    // ------------------------------------------------------------------------
    // Scalar GF(2^32) LCH-FFT / IFFT, Formal Derivative & Monic Subproduct Tree
    //   (100% Zero Heap Allocations — operates strictly on caller workspace slices!)
    // ------------------------------------------------------------------------

    inline uint32_t mul_scalar_tier(uint32_t a, uint32_t w, StageTier tier) const noexcept {
        if (w == 0u || a == 0u) return 0u;
        if (w == 1u) return a;
        if (tier == StageTier::GF256) {
            const uint8_t c0 = static_cast<uint8_t>(w & 0xFFu);
            return tower32_pack4(
                gf256_mul(static_cast<uint8_t>(a & 0xFFu), c0),
                gf256_mul(static_cast<uint8_t>((a >> 8u) & 0xFFu), c0),
                gf256_mul(static_cast<uint8_t>((a >> 16u) & 0xFFu), c0),
                gf256_mul(static_cast<uint8_t>((a >> 24u) & 0xFFu), c0));
        }
        if (tier == StageTier::GF65536) {
            const uint16_t w16 = static_cast<uint16_t>(w & 0xFFFFu);
            return tower32_pack(tower_mul(tower32_lo16(a), w16, alpha),
                                tower_mul(tower32_hi16(a), w16, alpha));
        }
        return gf_mul(a, w);
    }

    void lch_fft_scalar(uint32_t* buf, uint32_t size, uint32_t shift) const noexcept {
        if (size <= 1u) return;
        const uint32_t q = log2_pow2_u32(size);
        if (q == 0u || q > 22u) return;
        for (int s = static_cast<int>(q) - 1; s >= 0; --s) {
            const uint32_t st = static_cast<uint32_t>(s);
            const StageTier tier = stage_tier_in_block(st, shift, q);
            const uint32_t half = uint32_t{1} << st;
            const uint32_t step = half << 1u;
            const uint32_t num_g = size >> (st + 1u);
            uint32_t tw = twiddle_raw(st, shift);
            for (uint32_t g = 0u; g < num_g; ++g) {
                if (g > 0u) {
                    const uint32_t tz = static_cast<uint32_t>(std::countr_zero(g));
                    if (tz < 24u) tw ^= tw_diff[st][tz];
                }
                uint32_t* px = buf + static_cast<size_t>(g) * step;
                uint32_t* py = px + half;
                if (tw == 0u) {
                    for (uint32_t i = 0u; i < half; ++i) py[i] ^= px[i];
                } else if (tw == 1u) {
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t ox = px[i];
                        px[i] = ox ^ py[i];
                        py[i] = ox;
                    }
                } else {
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t yv = py[i];
                        const uint32_t nx = px[i] ^ mul_scalar_tier(yv, tw, tier);
                        px[i] = nx;
                        py[i] = nx ^ yv;
                    }
                }
            }
        }
    }

    void lch_ifft_scalar(uint32_t* buf, uint32_t size, uint32_t shift) const noexcept {
        if (size <= 1u) return;
        const uint32_t q = log2_pow2_u32(size);
        if (q == 0u || q > 22u) return;
        for (uint32_t st = 0u; st < q; ++st) {
            const StageTier tier = stage_tier_in_block(st, shift, q);
            const uint32_t half = uint32_t{1} << st;
            const uint32_t step = half << 1u;
            const uint32_t num_g = size >> (st + 1u);
            uint32_t tw = twiddle_raw(st, shift);
            for (uint32_t g = 0u; g < num_g; ++g) {
                if (g > 0u) {
                    const uint32_t tz = static_cast<uint32_t>(std::countr_zero(g));
                    if (tz < 24u) tw ^= tw_diff[st][tz];
                }
                uint32_t* px = buf + static_cast<size_t>(g) * step;
                uint32_t* py = px + half;
                if (tw == 0u) {
                    for (uint32_t i = 0u; i < half; ++i) py[i] ^= px[i];
                } else if (tw == 1u) {
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t ox = px[i];
                        const uint32_t oy = py[i];
                        px[i] = oy;
                        py[i] = ox ^ oy;
                    }
                } else {
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t ny = px[i] ^ py[i];
                        py[i] = ny;
                        px[i] ^= mul_scalar_tier(ny, tw, tier);
                    }
                }
            }
        }
    }

    // Evaluate LCH polynomial `coeffs[0..len-1]` (len <= block_size + 1) on [shift .. shift+block_size)
    // into `out[0..block_size-1]`.
    void lch_eval_poly_on_block_scalar(const uint32_t* coeffs,
                                       uint32_t len,
                                       uint32_t shift,
                                       uint32_t block_size,
                                       uint32_t* out) const noexcept {
        if (len <= block_size) {
            if (len > 0u) std::memcpy(out, coeffs, static_cast<size_t>(len) * sizeof(uint32_t));
            if (len < block_size) {
                std::memset(out + len, 0, static_cast<size_t>(block_size - len) * sizeof(uint32_t));
            }
            lch_fft_scalar(out, block_size, shift);
            return;
        }
        // len == block_size + 1: leading monic term coeffs[block_size] * Xbar_T(x) is constant on block!
        const uint32_t q = log2_pow2_u32(block_size);
        const uint32_t lead_val = gf_mul(coeffs[block_size], eval_s_bar_point(q, shift));
        std::memcpy(out, coeffs, static_cast<size_t>(block_size) * sizeof(uint32_t));
        out[0] ^= lead_val;
        lch_fft_scalar(out, block_size, shift);
    }

    // Exact in-place formal derivative of LCH polynomial `poly[0..len-1]` (len >= 1).
    // Writes derivative into `out[0..out_len-1]` where `out_len = (len > 1) ? len - 1 : 1`.
    // Safe when `out == poly` because `r | (1 << j) > r` for every unset bit `j`.
    void lch_formal_derivative_scalar(const uint32_t* poly,
                                      uint32_t len,
                                      uint32_t* out,
                                      uint32_t out_len) const noexcept {
        if (out_len == 0u) return;
        if (len <= 1u) {
            std::memset(out, 0, static_cast<size_t>(out_len) * sizeof(uint32_t));
            return;
        }
        for (uint32_t r = 0u; r < out_len; ++r) {
            uint32_t acc = 0u;
            for (uint32_t j = 0u; j < 23u; ++j) {
                const uint32_t bit = uint32_t{1} << j;
                if (bit >= len) break;
                if ((r & bit) == 0u) {
                    const uint32_t idx = r | bit;
                    if (idx < len) {
                        const uint32_t coeff = poly[idx];
                        if (all_unit_deriv) {
                            acc ^= coeff;
                        } else {
                            acc ^= gf_mul(coeff, gf_mul(c[j], b_inv[j]));
                        }
                    }
                }
            }
            out[r] = acc;
        }
    }

    // Zero-allocation Monic LCH Subproduct Tree:
    //   Computes Lambda(x) = prod_{i=0}^{e-1} (x ^ roots[i]) of length `e + 1` into `out[0..e]`.
    //   Requires `scratch` of at least `4 * next_pow2(e)` uint32_t words when e >= 2.
    void lch_subproduct_tree_ws(const uint32_t* roots,
                                uint32_t e,
                                uint32_t* out,
                                uint32_t* scratch) const noexcept {
        if (e == 0u) {
            out[0] = 1u;
            return;
        }
        if (e == 1u) {
            out[0] = roots[0];
            out[1] = b[0];
            return;
        }
        const uint32_t mid = e >> 1u;
        const uint32_t e_l = mid;
        const uint32_t e_r = e - mid;
        const uint32_t S = next_pow2_u32(e);

        uint32_t* buf_a = scratch;
        uint32_t* buf_b = scratch + S;
        uint32_t* child_scratch = scratch + (static_cast<size_t>(S) << 1u);

        lch_subproduct_tree_ws(roots, e_l, buf_a, child_scratch);
        lch_subproduct_tree_ws(roots + e_l, e_r, buf_b, child_scratch);

        if (e_l + 1u < S) {
            std::memset(buf_a + (e_l + 1u), 0, static_cast<size_t>(S - (e_l + 1u)) * sizeof(uint32_t));
        }
        if (e_r + 1u < S) {
            std::memset(buf_b + (e_r + 1u), 0, static_cast<size_t>(S - (e_r + 1u)) * sizeof(uint32_t));
        }

        lch_fft_scalar(buf_a, S, 0u);
        lch_fft_scalar(buf_b, S, 0u);
        for (uint32_t i = 0u; i < S; ++i) {
            buf_a[i] = gf_mul(buf_a[i], buf_b[i]);
        }
        lch_ifft_scalar(buf_a, S, 0u);

        if (e < S) {
            std::memcpy(out, buf_a, static_cast<size_t>(e + 1u) * sizeof(uint32_t));
        } else {
            // Exact power-of-two monic wraparound: e == S == 2^q
            std::memcpy(out, buf_a, static_cast<size_t>(S) * sizeof(uint32_t));
            const uint32_t q = log2_pow2_u32(S);
            if (gamma != 0u && q < 24u) {
                out[0] ^= s_gamma[q];
            }
            out[S] = (q < 24u) ? b[q] : 1u;
        }
    }

    // Parallel cooperative scalar GF(2^32) LCH-FFT / IFFT (0 extra scratch, used for huge E >= 16K).
    void lch_fft_scalar_par(uint32_t* buf, uint32_t size, uint32_t shift,
                            PinnedThreadPool* pool) const noexcept {
        if (!pool || pool->num_threads() <= 1u || size < 16384u) {
            lch_fft_scalar(buf, size, shift);
            return;
        }
        const uint32_t q = log2_pow2_u32(size);
        if (q == 0u || q > 22u) return;
        const uint32_t ts_pool = pool->num_threads();
        uint32_t q_sub = q;
        while (q_sub > 0u && ((uint32_t{1} << (q - q_sub)) < ts_pool || (uint32_t{1} << q_sub) > 4096u)) {
            --q_sub;
        }
        pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
            const uint32_t lt = ctx.global_tid;
            const uint32_t ts = ctx.num_threads;
            SpinBarrier* bar = ctx.global_barrier;
            for (uint32_t rem = q; rem > q_sub; --rem) {
                const uint32_t st = rem - 1u;
                const StageTier tier = stage_tier_in_block(st, shift, q);
                const uint32_t half = uint32_t{1} << st;
                const uint32_t total_b = size >> 1u;
                const uint32_t bb = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * lt) / ts);
                const uint32_t be = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * (lt + 1u)) / ts);
                uint32_t last_grp = UINT32_MAX;
                uint32_t tw = 0u;
                for (uint32_t b_idx = bb; b_idx < be; ++b_idx) {
                    const uint32_t grp = b_idx >> st;
                    const uint32_t off = b_idx & (half - 1u);
                    const uint32_t r = grp << (st + 1u);
                    if (grp != last_grp) {
                        last_grp = grp;
                        tw = twiddle_raw(st, shift + r);
                    }
                    uint32_t& xv = buf[r + off];
                    uint32_t& yv = buf[r + off + half];
                    if (tw == 0u) {
                        yv ^= xv;
                    } else if (tw == 1u) {
                        const uint32_t ox = xv;
                        xv = ox ^ yv;
                        yv = ox;
                    } else {
                        const uint32_t oy = yv;
                        const uint32_t nx = xv ^ mul_scalar_tier(oy, tw, tier);
                        xv = nx;
                        yv = nx ^ oy;
                    }
                }
                barrier_sync_r2b32(bar);
            }
            if (q_sub > 0u) {
                const uint32_t sub_sz = uint32_t{1} << q_sub;
                const uint32_t num_subs = size >> q_sub;
                for (uint32_t s = lt; s < num_subs; s += ts) {
                    lch_fft_scalar(buf + static_cast<size_t>(s) * sub_sz, sub_sz, shift + s * sub_sz);
                }
                barrier_sync_r2b32(bar);
            }
        });
    }

    void lch_ifft_scalar_par(uint32_t* buf, uint32_t size, uint32_t shift,
                             PinnedThreadPool* pool) const noexcept {
        if (!pool || pool->num_threads() <= 1u || size < 16384u) {
            lch_ifft_scalar(buf, size, shift);
            return;
        }
        const uint32_t q = log2_pow2_u32(size);
        if (q == 0u || q > 22u) return;
        const uint32_t ts_pool = pool->num_threads();
        uint32_t q_sub = q;
        while (q_sub > 0u && ((uint32_t{1} << (q - q_sub)) < ts_pool || (uint32_t{1} << q_sub) > 4096u)) {
            --q_sub;
        }
        pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
            const uint32_t lt = ctx.global_tid;
            const uint32_t ts = ctx.num_threads;
            SpinBarrier* bar = ctx.global_barrier;
            if (q_sub > 0u) {
                const uint32_t sub_sz = uint32_t{1} << q_sub;
                const uint32_t num_subs = size >> q_sub;
                for (uint32_t s = lt; s < num_subs; s += ts) {
                    lch_ifft_scalar(buf + static_cast<size_t>(s) * sub_sz, sub_sz, shift + s * sub_sz);
                }
                barrier_sync_r2b32(bar);
            }
            for (uint32_t st = q_sub; st < q; ++st) {
                const StageTier tier = stage_tier_in_block(st, shift, q);
                const uint32_t half = uint32_t{1} << st;
                const uint32_t total_b = size >> 1u;
                const uint32_t bb = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * lt) / ts);
                const uint32_t be = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * (lt + 1u)) / ts);
                uint32_t last_grp = UINT32_MAX;
                uint32_t tw = 0u;
                for (uint32_t b_idx = bb; b_idx < be; ++b_idx) {
                    const uint32_t grp = b_idx >> st;
                    const uint32_t off = b_idx & (half - 1u);
                    const uint32_t r = grp << (st + 1u);
                    if (grp != last_grp) {
                        last_grp = grp;
                        tw = twiddle_raw(st, shift + r);
                    }
                    uint32_t& xv = buf[r + off];
                    uint32_t& yv = buf[r + off + half];
                    if (tw == 0u) {
                        yv ^= xv;
                    } else if (tw == 1u) {
                        const uint32_t ox = xv;
                        const uint32_t oy = yv;
                        xv = oy;
                        yv = ox ^ oy;
                    } else {
                        const uint32_t ny = xv ^ yv;
                        yv = ny;
                        xv ^= mul_scalar_tier(ny, tw, tier);
                    }
                }
                barrier_sync_r2b32(bar);
            }
        });
    }

    void lch_eval_poly_on_block_par(const uint32_t* coeffs,
                                    uint32_t len,
                                    uint32_t shift,
                                    uint32_t block_size,
                                    uint32_t* out,
                                    PinnedThreadPool* pool) const noexcept {
        if (len <= block_size) {
            if (len > 0u) std::memcpy(out, coeffs, static_cast<size_t>(len) * sizeof(uint32_t));
            if (len < block_size) {
                std::memset(out + len, 0, static_cast<size_t>(block_size - len) * sizeof(uint32_t));
            }
            lch_fft_scalar_par(out, block_size, shift, pool);
            return;
        }
        const uint32_t q = log2_pow2_u32(block_size);
        const uint32_t lead_val = gf_mul(coeffs[block_size], eval_s_bar_point(q, shift));
        std::memcpy(out, coeffs, static_cast<size_t>(block_size) * sizeof(uint32_t));
        out[0] ^= lead_val;
        lch_fft_scalar_par(out, block_size, shift, pool);
    }

    // Parallel Zero-Alloc Monic LCH Subproduct Tree (requires >= 5*S + 32 scratch words):
    //   Splits into P in {2, 4, 8, 16} independent subtrees, runs them in parallel, then merges bottom-up!
    void lch_subproduct_tree_par(const uint32_t* roots,
                                 uint32_t e,
                                 uint32_t* out,
                                 uint32_t* scratch,
                                 PinnedThreadPool* pool) const noexcept {
        if (!pool || pool->num_threads() <= 1u || e < 4096u) {
            lch_subproduct_tree_ws(roots, e, out, scratch);
            return;
        }
        const uint32_t S = next_pow2_u32(e);
        uint32_t P = 1u;
        while ((P << 1u) <= pool->num_threads() && (P << 1u) <= 16u &&
               (S >> 1u) >= (P << 1u) * 256u) {
            P <<= 1u;
        }
        if (P <= 1u) {
            lch_subproduct_tree_ws(roots, e, out, scratch);
            return;
        }

        const uint32_t chunk_s = S / P;
        const size_t leaf_stride = static_cast<size_t>(chunk_s) + 1u;
        uint32_t* cur_polys = scratch;                         // size P * (chunk_s + 1) = S + P
        uint32_t* work_scr = scratch + static_cast<size_t>(P) * leaf_stride;  // size >= 4 * S

        uint32_t degs[16]{};
        uint32_t starts[16]{};
        for (uint32_t p = 0u; p < P; ++p) {
            const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(e) * p) / P);
            const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(e) * (p + 1u)) / P);
            starts[p] = sb;
            degs[p] = se - sb;
        }

        // Phase 1: Build all P independent leaf subproduct trees in parallel (0 barriers!)
        pool->dispatch_shard_chunk_parallel(
            P, [&](const ThreadContext&, size_t pb, size_t pe) {
                for (size_t p = pb; p < pe; ++p) {
                    uint32_t* dst_p = cur_polys + p * leaf_stride;
                    uint32_t* scr_p = work_scr + p * (static_cast<size_t>(chunk_s) * 4u);
                    lch_subproduct_tree_ws(roots + starts[p], degs[p], dst_p, scr_p);
                }
            });

        // Phase 2: Bottom-up pairwise merges (cur_cnt = P -> P/2 -> ... -> 2 -> 1)
        uint32_t cur_cnt = P;
        size_t cur_stride = leaf_stride;
        uint32_t* next_polys = work_scr + static_cast<size_t>(S) * 2u;  // [2*S .. 3*S + P] inside work_scr
        while (cur_cnt > 2u) {
            const uint32_t num_pairs = cur_cnt >> 1u;
            const uint32_t pair_s = S / num_pairs;
            const size_t next_stride = static_cast<size_t>(pair_s) + 1u;
            uint32_t next_degs[16]{};
            for (uint32_t j = 0u; j < num_pairs; ++j) {
                next_degs[j] = degs[2u * j] + degs[2u * j + 1u];
            }
            pool->dispatch_shard_chunk_parallel(
                num_pairs, [&](const ThreadContext&, size_t jb, size_t je) {
                    for (size_t j = jb; j < je; ++j) {
                        const uint32_t d_a = degs[2u * j];
                        const uint32_t d_b = degs[2u * j + 1u];
                        const uint32_t d = d_a + d_b;
                        const uint32_t sm = next_pow2_u32(d);
                        const uint32_t* pa = cur_polys + (2u * j) * cur_stride;
                        const uint32_t* pb_ptr = cur_polys + (2u * j + 1u) * cur_stride;
                        uint32_t* buf_a = work_scr + j * (static_cast<size_t>(pair_s) * 2u);
                        uint32_t* buf_b = buf_a + sm;
                        std::memcpy(buf_a, pa, static_cast<size_t>(d_a + 1u) * sizeof(uint32_t));
                        if (d_a + 1u < sm) {
                            std::memset(buf_a + (d_a + 1u), 0,
                                        static_cast<size_t>(sm - (d_a + 1u)) * sizeof(uint32_t));
                        }
                        std::memcpy(buf_b, pb_ptr, static_cast<size_t>(d_b + 1u) * sizeof(uint32_t));
                        if (d_b + 1u < sm) {
                            std::memset(buf_b + (d_b + 1u), 0,
                                        static_cast<size_t>(sm - (d_b + 1u)) * sizeof(uint32_t));
                        }
                        lch_fft_scalar(buf_a, sm, 0u);
                        lch_fft_scalar(buf_b, sm, 0u);
                        for (uint32_t i = 0u; i < sm; ++i) buf_a[i] = gf_mul(buf_a[i], buf_b[i]);
                        lch_ifft_scalar(buf_a, sm, 0u);
                        uint32_t* dst_j = next_polys + j * next_stride;
                        if (d < sm) {
                            std::memcpy(dst_j, buf_a, static_cast<size_t>(d + 1u) * sizeof(uint32_t));
                        } else {
                            std::memcpy(dst_j, buf_a, static_cast<size_t>(sm) * sizeof(uint32_t));
                            const uint32_t qm = log2_pow2_u32(sm);
                            if (gamma != 0u && qm < 24u) dst_j[0] ^= s_gamma[qm];
                            dst_j[sm] = (qm < 24u) ? b[qm] : 1u;
                        }
                    }
                });
            // Copy compacted next_polys back to cur_polys so work_scr[0..2S) stays free
            std::memcpy(cur_polys, next_polys,
                        static_cast<size_t>(num_pairs) * next_stride * sizeof(uint32_t));
            for (uint32_t j = 0u; j < num_pairs; ++j) degs[j] = next_degs[j];
            cur_cnt = num_pairs;
            cur_stride = next_stride;
        }

        // Final top merge of the last 2 halves into `out` using cooperative parallel scalar FFT!
        const uint32_t d_a = degs[0];
        const uint32_t d_b = degs[1];
        const uint32_t* pa = cur_polys;
        const uint32_t* pb_ptr = cur_polys + cur_stride;
        uint32_t* buf_a = work_scr;
        uint32_t* buf_b = work_scr + S;
        std::memcpy(buf_a, pa, static_cast<size_t>(d_a + 1u) * sizeof(uint32_t));
        if (d_a + 1u < S) {
            std::memset(buf_a + (d_a + 1u), 0, static_cast<size_t>(S - (d_a + 1u)) * sizeof(uint32_t));
        }
        std::memcpy(buf_b, pb_ptr, static_cast<size_t>(d_b + 1u) * sizeof(uint32_t));
        if (d_b + 1u < S) {
            std::memset(buf_b + (d_b + 1u), 0, static_cast<size_t>(S - (d_b + 1u)) * sizeof(uint32_t));
        }
        lch_fft_scalar_par(buf_a, S, 0u, pool);
        lch_fft_scalar_par(buf_b, S, 0u, pool);
        pool->dispatch_shard_chunk_parallel(
            S, [&](const ThreadContext&, size_t ib, size_t ie) {
                for (size_t i = ib; i < ie; ++i) buf_a[i] = gf_mul(buf_a[i], buf_b[i]);
            });
        lch_ifft_scalar_par(buf_a, S, 0u, pool);
        if (e < S) {
            std::memcpy(out, buf_a, static_cast<size_t>(e + 1u) * sizeof(uint32_t));
        } else {
            std::memcpy(out, buf_a, static_cast<size_t>(S) * sizeof(uint32_t));
            const uint32_t q = log2_pow2_u32(S);
            if (gamma != 0u && q < 24u) out[0] ^= s_gamma[q];
            out[S] = (q < 24u) ? b[q] : 1u;
        }
    }

    // ------------------------------------------------------------------------
    // Slab Ingress / Egress Helpers (Zero-Copy on 128B*k, Pad/Unpad on 64B Tail)
    // ------------------------------------------------------------------------

    inline void load_row_slice(uint8_t* dst_row,
                               const uint8_t* src_shard,
                               size_t off,
                               size_t len) const noexcept {
        if (len == 64u) {
            pad_64_to_128(dst_row, src_shard + off);
        } else {
            kt->copy_mem(dst_row, src_shard + off, len);
        }
    }

    inline void store_row_slice(uint8_t* dst_shard,
                                const uint8_t* src_row,
                                size_t off,
                                size_t len) const noexcept {
        if (len == 64u) {
            unpad_128_to_64(dst_shard + off, src_row);
        } else if (use_nt_stores) {
            kt->store_mem_nt(dst_shard + off, src_row, len);
        } else {
            kt->copy_mem(dst_shard + off, src_row, len);
        }
    }

    inline void store_scaled_row_slice(uint8_t* dst_shard,
                                       const uint8_t* src_row,
                                       const Tower32Twiddle& tw,
                                       size_t off,
                                       size_t len) const noexcept {
        if (len == 64u) {
            alignas(64) uint8_t tmp128[128];
            kt->tower32_scale(tmp128, src_row, tw, 128u);
            unpad_128_to_64(dst_shard + off, tmp128);
        } else {
            kt->tower32_scale(dst_shard + off, src_row, tw, len);
        }
    }

    inline void xor_scaled_row_into_shard(uint8_t* dst_shard,
                                          const uint8_t* src_row,
                                          const Tower32Twiddle& tw,
                                          size_t off,
                                          size_t len) const noexcept {
        if (len == 64u) {
            alignas(64) uint8_t tmp128[128];
            kt->tower32_scale(tmp128, src_row, tw, 128u);
            unpad_xor_128_into_64(dst_shard + off, tmp128);
        } else {
            kt->tower32_scale_xor(dst_shard + off, src_row, tw, len);
        }
    }

    // ------------------------------------------------------------------------
    // Stage Step Selection & Single-Thread Cache-Oblivious Slab FFT / IFFT
    // ------------------------------------------------------------------------

    inline void choose_top_step(uint32_t q,
                                uint32_t shift,
                                bool allow_f4,
                                uint32_t& out_step,
                                StageTier& out_tier,
                                bool& out_use_f4) const noexcept {
        out_step = 1u;
        out_tier = StageTier::GF2p32;
        out_use_f4 = false;
        if (q == 0u || q > 22u) return;

        const StageTier t_hi = stage_tier_in_block(q - 1u, shift, q);
        if (q >= 3u && t_hi == StageTier::GF256 &&
            stage_tier_in_block(q - 2u, shift, q) == StageTier::GF256 &&
            stage_tier_in_block(q - 3u, shift, q) == StageTier::GF256) {
            out_step = 3u;
            out_tier = StageTier::GF256;
            return;
        }
        if (q >= 2u && t_hi != StageTier::GF2p32) {
            const StageTier t_lo = stage_tier_in_block(q - 2u, shift, q);
            if (t_lo == StageTier::GF256 && t_hi == StageTier::GF256) {
                out_step = 2u;
                out_tier = StageTier::GF256;
                return;
            }
            if (t_lo != StageTier::GF2p32) {
                out_step = 2u;
                out_tier = StageTier::GF65536;
                out_use_f4 = allow_f4 && (f4_omega[q - 2u] != 0u);
                return;
            }
        }
        out_step = 1u;
        out_tier = t_hi;
    }

    void exec_top_fft_step(uint8_t* slab,
                           uint32_t q,
                           uint32_t shift,
                           size_t stride,
                           uint32_t step,
                           StageTier tier,
                           bool use_f4) const noexcept {
        if (q == 0u || q > 22u) return;
        const uint32_t size = uint32_t{1} << q;
        if (step == 3u) {
            if (q < 3u) return;
            const uint32_t eighth = size >> 3u;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_mid = q - 2u;
            const uint32_t st_lo = q - 3u;
            const uint8_t tw7[7] = {
                static_cast<uint8_t>(twiddle_raw(st_hi, shift)),
                static_cast<uint8_t>(twiddle_raw(st_mid, shift)),
                static_cast<uint8_t>(twiddle_raw(st_mid, shift + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift + 2u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift + 6u * eighth)),
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            for (uint32_t i = 0u; i < eighth; ++i) {
                kt->sub_r8_fwd(slab + static_cast<size_t>(i) * stride, row_step, tw7, stride);
            }
            return;
        }
        if (step == 2u) {
            if (q < 2u) return;
            const uint32_t quarter = size >> 2u;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_lo = q - 2u;
            const uint32_t w02 = twiddle_raw(st_hi, shift);
            const uint32_t w01 = twiddle_raw(st_lo, shift);
            const uint32_t w23 = twiddle_raw(st_lo, shift + 2u * quarter);
            if (tier == StageTier::GF256) {
                for (uint32_t i = 0u; i < quarter; ++i) {
                    kt->sub_r4_fwd(slab + static_cast<size_t>(i) * stride,
                                   slab + static_cast<size_t>(i + quarter) * stride,
                                   slab + static_cast<size_t>(i + 2u * quarter) * stride,
                                   slab + static_cast<size_t>(i + 3u * quarter) * stride,
                                   static_cast<uint8_t>(w02),
                                   static_cast<uint8_t>(w01),
                                   static_cast<uint8_t>(w23), stride);
                }
            } else if (use_f4) {
                const r2b32::R2B32DecoupledF4 prep = r2b32::prepare_r2b32_decoupled_f4(
                    static_cast<uint16_t>(w01), f4_omega[st_lo], alpha);
                for (uint32_t i = 0u; i < quarter; ++i) {
                    kt->tower16_r4_f4_fwd(slab + static_cast<size_t>(i) * stride,
                                          slab + static_cast<size_t>(i + quarter) * stride,
                                          slab + static_cast<size_t>(i + 2u * quarter) * stride,
                                          slab + static_cast<size_t>(i + 3u * quarter) * stride,
                                          prep, stride);
                }
            } else {
                const TowerTwiddle tw02 = make_tower_twiddle(static_cast<uint16_t>(w02), alpha);
                const TowerTwiddle tw01 = make_tower_twiddle(static_cast<uint16_t>(w01), alpha);
                const TowerTwiddle tw23 = make_tower_twiddle(static_cast<uint16_t>(w23), alpha);
                for (uint32_t i = 0u; i < quarter; ++i) {
                    kt->tower16_r4_fwd(slab + static_cast<size_t>(i) * stride,
                                       slab + static_cast<size_t>(i + quarter) * stride,
                                       slab + static_cast<size_t>(i + 2u * quarter) * stride,
                                       slab + static_cast<size_t>(i + 3u * quarter) * stride,
                                       tw02, tw01, tw23, stride);
                }
            }
            return;
        }
        // step == 1
        const uint32_t half = size >> 1u;
        const uint32_t st = q - 1u;
        const uint32_t w = twiddle_raw(st, shift);
        if (tier != StageTier::GF2p32) {
            const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
            for (uint32_t i = 0u; i < half; ++i) {
                kt->tower16_r2_fwd(slab + static_cast<size_t>(i) * stride,
                                   slab + static_cast<size_t>(i + half) * stride, tw, stride);
            }
        } else {
            const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
            for (uint32_t i = 0u; i < half; ++i) {
                kt->tower32_r2_fwd(slab + static_cast<size_t>(i) * stride,
                                   slab + static_cast<size_t>(i + half) * stride, tw, stride);
            }
        }
    }

    void exec_top_ifft_step(uint8_t* slab,
                            uint32_t q,
                            uint32_t shift,
                            size_t stride,
                            uint32_t step,
                            StageTier tier,
                            bool use_f4) const noexcept {
        if (q == 0u || q > 22u) return;
        const uint32_t size = uint32_t{1} << q;
        if (step == 3u) {
            if (q < 3u) return;
            const uint32_t eighth = size >> 3u;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_mid = q - 2u;
            const uint32_t st_lo = q - 3u;
            const uint8_t tw7[7] = {
                static_cast<uint8_t>(twiddle_raw(st_hi, shift)),
                static_cast<uint8_t>(twiddle_raw(st_mid, shift)),
                static_cast<uint8_t>(twiddle_raw(st_mid, shift + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift + 2u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift + 6u * eighth)),
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            for (uint32_t i = 0u; i < eighth; ++i) {
                kt->sub_r8_inv(slab + static_cast<size_t>(i) * stride, row_step, tw7, stride);
            }
            return;
        }
        if (step == 2u) {
            if (q < 2u) return;
            const uint32_t quarter = size >> 2u;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_lo = q - 2u;
            const uint32_t w02 = twiddle_raw(st_hi, shift);
            const uint32_t w01 = twiddle_raw(st_lo, shift);
            const uint32_t w23 = twiddle_raw(st_lo, shift + 2u * quarter);
            if (tier == StageTier::GF256) {
                for (uint32_t i = 0u; i < quarter; ++i) {
                    kt->sub_r4_inv(slab + static_cast<size_t>(i) * stride,
                                   slab + static_cast<size_t>(i + quarter) * stride,
                                   slab + static_cast<size_t>(i + 2u * quarter) * stride,
                                   slab + static_cast<size_t>(i + 3u * quarter) * stride,
                                   static_cast<uint8_t>(w02),
                                   static_cast<uint8_t>(w01),
                                   static_cast<uint8_t>(w23), stride);
                }
            } else if (use_f4) {
                const r2b32::R2B32DecoupledF4 prep = r2b32::prepare_r2b32_decoupled_f4(
                    static_cast<uint16_t>(w01), f4_omega[st_lo], alpha);
                for (uint32_t i = 0u; i < quarter; ++i) {
                    kt->tower16_r4_f4_inv(slab + static_cast<size_t>(i) * stride,
                                          slab + static_cast<size_t>(i + quarter) * stride,
                                          slab + static_cast<size_t>(i + 2u * quarter) * stride,
                                          slab + static_cast<size_t>(i + 3u * quarter) * stride,
                                          prep, stride);
                }
            } else {
                const TowerTwiddle tw02 = make_tower_twiddle(static_cast<uint16_t>(w02), alpha);
                const TowerTwiddle tw01 = make_tower_twiddle(static_cast<uint16_t>(w01), alpha);
                const TowerTwiddle tw23 = make_tower_twiddle(static_cast<uint16_t>(w23), alpha);
                for (uint32_t i = 0u; i < quarter; ++i) {
                    kt->tower16_r4_inv(slab + static_cast<size_t>(i) * stride,
                                       slab + static_cast<size_t>(i + quarter) * stride,
                                       slab + static_cast<size_t>(i + 2u * quarter) * stride,
                                       slab + static_cast<size_t>(i + 3u * quarter) * stride,
                                       tw02, tw01, tw23, stride);
                }
            }
            return;
        }
        const uint32_t half = size >> 1u;
        const uint32_t st = q - 1u;
        const uint32_t w = twiddle_raw(st, shift);
        if (tier != StageTier::GF2p32) {
            const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
            for (uint32_t i = 0u; i < half; ++i) {
                kt->tower16_r2_inv(slab + static_cast<size_t>(i) * stride,
                                   slab + static_cast<size_t>(i + half) * stride, tw, stride);
            }
        } else {
            const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
            for (uint32_t i = 0u; i < half; ++i) {
                kt->tower32_r2_inv(slab + static_cast<size_t>(i) * stride,
                                   slab + static_cast<size_t>(i + half) * stride, tw, stride);
            }
        }
    }

    // Iterative L1d-resident forward FFT (top-down from q - 1 down to 0).
    void fft_rec_st(uint8_t* slab,
                    uint32_t q,
                    uint32_t shift,
                    size_t stride,
                    uint32_t out_lim) const noexcept {
        if (q == 0u || q > 22u || out_lim == 0u) return;
        const uint32_t size = uint32_t{1} << q;
        if (out_lim > size) out_lim = size;

        // Output-pruned top recursion
        if (out_lim < size) {
            const uint32_t half = size >> 1u;
            const uint32_t st = q - 1u;
            const uint32_t w = twiddle_raw(st, shift);
            const bool is_gf16 = ((w >> 16u) == 0u);
            if (out_lim <= half) {
                if (is_gf16) {
                    const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower16_r2_fwd_lo_only(slab + static_cast<size_t>(i) * stride,
                                                   slab + static_cast<size_t>(i + half) * stride,
                                                   tw, stride);
                    }
                } else {
                    const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower32_r2_fwd_lo_only(slab + static_cast<size_t>(i) * stride,
                                                   slab + static_cast<size_t>(i + half) * stride,
                                                   tw, stride);
                    }
                }
                fft_rec_st(slab, q - 1u, shift, stride, out_lim);
            } else {
                if (is_gf16) {
                    const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower16_r2_fwd(slab + static_cast<size_t>(i) * stride,
                                           slab + static_cast<size_t>(i + half) * stride,
                                           tw, stride);
                    }
                } else {
                    const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower32_r2_fwd(slab + static_cast<size_t>(i) * stride,
                                           slab + static_cast<size_t>(i + half) * stride,
                                           tw, stride);
                    }
                }
                fft_rec_st(slab, q - 1u, shift, stride, half);
                fft_rec_st(slab + static_cast<size_t>(half) * stride,
                           q - 1u, shift + half, stride, out_lim - half);
            }
            return;
        }

        // Cache-oblivious split while working set exceeds L1d
        if (q >= 2u && static_cast<size_t>(size) * stride > kL1ResidentBytes) {
            uint32_t step = 1u;
            StageTier tier = StageTier::GF2p32;
            bool use_f4 = false;
            choose_top_step(q, shift, true, step, tier, use_f4);
            exec_top_fft_step(slab, q, shift, stride, step, tier, use_f4);
            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            const uint32_t nsub = uint32_t{1} << step;
            for (uint32_t b_idx = 0u; b_idx < nsub; ++b_idx) {
                fft_rec_st(slab + static_cast<size_t>(b_idx) * sub_sz * stride,
                           sub_q, shift + b_idx * sub_sz, stride, sub_sz);
            }
            return;
        }

        // L1d-resident iterative stages top-down
        uint32_t rem = q;
        while (rem > 0u) {
            // Check stage_tier_in_block(st, shift, q) across the full block `q`
            // so every sub-block inside `size` shares the same collapsed tier.
            const StageTier t_hi = stage_tier_in_block(rem - 1u, shift, q);
            uint32_t step = 1u;
            StageTier tier = t_hi;
            bool use_f4 = false;
            if (rem >= 3u && t_hi == StageTier::GF256 &&
                stage_tier_in_block(rem - 2u, shift, q) == StageTier::GF256 &&
                stage_tier_in_block(rem - 3u, shift, q) == StageTier::GF256) {
                step = 3u;
                tier = StageTier::GF256;
            } else if (rem >= 2u && t_hi != StageTier::GF2p32) {
                const StageTier t_lo = stage_tier_in_block(rem - 2u, shift, q);
                if (t_lo == StageTier::GF256 && t_hi == StageTier::GF256) {
                    step = 2u;
                    tier = StageTier::GF256;
                } else if (t_lo != StageTier::GF2p32) {
                    step = 2u;
                    tier = StageTier::GF65536;
                    use_f4 = (f4_omega[rem - 2u] != 0u);
                }
            }
            const uint32_t blk_sz = uint32_t{1} << rem;
            for (uint32_t blk = 0u; blk < size; blk += blk_sz) {
                exec_top_fft_step(slab + static_cast<size_t>(blk) * stride,
                                  rem, shift + blk, stride, step, tier, use_f4);
            }
            rem -= step;
        }
    }

    void ifft_rec_st(uint8_t* slab,
                     uint32_t q,
                     uint32_t shift,
                     size_t stride,
                     uint32_t in_lim) const noexcept {
        if (q == 0u || q > 22u) return;
        const uint32_t size = uint32_t{1} << q;
        if (in_lim > size) in_lim = size;
        if (in_lim == 0u) {
            std::memset(slab, 0, static_cast<size_t>(size) * stride);
            return;
        }

        // Input-pruned top recursion
        if (in_lim < size) {
            const uint32_t half = size >> 1u;
            const uint32_t st = q - 1u;
            const uint32_t w = twiddle_raw(st, shift);
            const bool is_gf16 = ((w >> 16u) == 0u);
            if (in_lim <= half) {
                ifft_rec_st(slab, q - 1u, shift, stride, in_lim);
                if (is_gf16) {
                    const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower16_r2_inv_zero_hi(slab + static_cast<size_t>(i) * stride,
                                                   slab + static_cast<size_t>(i + half) * stride,
                                                   tw, alpha, stride);
                    }
                } else {
                    const Tower32Twiddle tw_1x = make_tower32_twiddle(w ^ 1u, alpha, beta);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower32_r2_inv_zero_hi(slab + static_cast<size_t>(i) * stride,
                                                   slab + static_cast<size_t>(i + half) * stride,
                                                   tw_1x, stride);
                    }
                }
            } else {
                ifft_rec_st(slab, q - 1u, shift, stride, half);
                ifft_rec_st(slab + static_cast<size_t>(half) * stride,
                            q - 1u, shift + half, stride, in_lim - half);
                if (is_gf16) {
                    const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower16_r2_inv(slab + static_cast<size_t>(i) * stride,
                                           slab + static_cast<size_t>(i + half) * stride,
                                           tw, stride);
                    }
                } else {
                    const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower32_r2_inv(slab + static_cast<size_t>(i) * stride,
                                           slab + static_cast<size_t>(i + half) * stride,
                                           tw, stride);
                    }
                }
            }
            return;
        }

        // Cache-oblivious split while working set exceeds L1d
        if (q >= 2u && static_cast<size_t>(size) * stride > kL1ResidentBytes) {
            uint32_t step = 1u;
            StageTier tier = StageTier::GF2p32;
            bool use_f4 = false;
            choose_top_step(q, shift, true, step, tier, use_f4);
            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            const uint32_t nsub = uint32_t{1} << step;
            for (uint32_t b_idx = 0u; b_idx < nsub; ++b_idx) {
                ifft_rec_st(slab + static_cast<size_t>(b_idx) * sub_sz * stride,
                            sub_q, shift + b_idx * sub_sz, stride, sub_sz);
            }
            exec_top_ifft_step(slab, q, shift, stride, step, tier, use_f4);
            return;
        }

        // Plan L1d stage groups top-down, then execute in exact reverse order bottom-up
        struct Group { uint32_t rem; uint32_t step; StageTier tier; bool use_f4; };
        Group groups[24]{};
        uint32_t ng = 0u;
        uint32_t rem = q;
        while (rem > 0u && ng < 24u) {
            const StageTier t_hi = stage_tier_in_block(rem - 1u, shift, q);
            uint32_t step = 1u;
            StageTier tier = t_hi;
            bool use_f4 = false;
            if (rem >= 3u && t_hi == StageTier::GF256 &&
                stage_tier_in_block(rem - 2u, shift, q) == StageTier::GF256 &&
                stage_tier_in_block(rem - 3u, shift, q) == StageTier::GF256) {
                step = 3u;
                tier = StageTier::GF256;
            } else if (rem >= 2u && t_hi != StageTier::GF2p32) {
                const StageTier t_lo = stage_tier_in_block(rem - 2u, shift, q);
                if (t_lo == StageTier::GF256 && t_hi == StageTier::GF256) {
                    step = 2u;
                    tier = StageTier::GF256;
                } else if (t_lo != StageTier::GF2p32) {
                    step = 2u;
                    tier = StageTier::GF65536;
                    use_f4 = (f4_omega[rem - 2u] != 0u);
                }
            }
            groups[ng++] = Group{rem, step, tier, use_f4};
            rem -= step;
        }
        for (uint32_t gi = ng; gi > 0u; --gi) {
            const Group& gr = groups[gi - 1u];
            const uint32_t blk_sz = uint32_t{1} << gr.rem;
            for (uint32_t blk = 0u; blk < size; blk += blk_sz) {
                exec_top_ifft_step(slab + static_cast<size_t>(blk) * stride,
                                   gr.rem, shift + blk, stride, gr.step, gr.tier, gr.use_f4);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Cooperative Multi-Threaded Butterfly Stages (ts > 1, bar != nullptr)
    // ------------------------------------------------------------------------

    void par_stage_sub_r8(uint8_t* slab, uint32_t size, uint32_t shift, uint32_t st_lo,
                          size_t stride, bool forward,
                          uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (st_lo >= 20u) return;
        const uint32_t eighth = uint32_t{1} << st_lo;
        const uint32_t total_g = size >> 3u;
        const uint32_t gb = static_cast<uint32_t>((static_cast<uint64_t>(total_g) * lt) / ts);
        const uint32_t ge = static_cast<uint32_t>((static_cast<uint64_t>(total_g) * (lt + 1u)) / ts);
        const size_t row_step = static_cast<size_t>(eighth) * stride;
        for (uint32_t g = gb; g < ge; ++g) {
            const uint32_t grp = g >> st_lo;
            const uint32_t off = g & (eighth - 1u);
            const uint32_t r = grp << (st_lo + 3u);
            const uint32_t base_s = shift + r;
            const uint8_t tw7[7] = {
                static_cast<uint8_t>(twiddle_raw(st_lo + 2u, base_s)),
                static_cast<uint8_t>(twiddle_raw(st_lo + 1u, base_s)),
                static_cast<uint8_t>(twiddle_raw(st_lo + 1u, base_s + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, base_s)),
                static_cast<uint8_t>(twiddle_raw(st_lo, base_s + 2u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, base_s + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, base_s + 6u * eighth)),
            };
            uint8_t* base = slab + static_cast<size_t>(r + off) * stride;
            if (forward) kt->sub_r8_fwd(base, row_step, tw7, stride);
            else kt->sub_r8_inv(base, row_step, tw7, stride);
        }
        barrier_sync_r2b32(bar);
    }

    void par_stage_r4(uint8_t* slab, uint32_t size, uint32_t shift, uint32_t st_lo,
                      size_t stride, bool forward, StageTier tier, bool use_f4,
                      uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (st_lo >= 21u) return;
        const uint32_t quarter = uint32_t{1} << st_lo;
        const uint32_t total_g = size >> 2u;
        const uint32_t gb = static_cast<uint32_t>((static_cast<uint64_t>(total_g) * lt) / ts);
        const uint32_t ge = static_cast<uint32_t>((static_cast<uint64_t>(total_g) * (lt + 1u)) / ts);
        uint32_t last_grp = UINT32_MAX;
        r2b32::R2B32DecoupledF4 f4_prep{};
        TowerTwiddle tw02{}, tw01{}, tw23{};
        uint8_t m02 = 0u, m01 = 0u, m23 = 0u;
        for (uint32_t g = gb; g < ge; ++g) {
            const uint32_t grp = g >> st_lo;
            const uint32_t off = g & (quarter - 1u);
            const uint32_t r = grp << (st_lo + 2u);
            if (grp != last_grp) {
                last_grp = grp;
                const uint32_t base_s = shift + r;
                const uint32_t w02 = twiddle_raw(st_lo + 1u, base_s);
                const uint32_t w01 = twiddle_raw(st_lo, base_s);
                const uint32_t w23 = twiddle_raw(st_lo, base_s + 2u * quarter);
                if (tier == StageTier::GF256) {
                    m02 = static_cast<uint8_t>(w02);
                    m01 = static_cast<uint8_t>(w01);
                    m23 = static_cast<uint8_t>(w23);
                } else if (use_f4) {
                    f4_prep = r2b32::prepare_r2b32_decoupled_f4(
                        static_cast<uint16_t>(w01), f4_omega[st_lo], alpha);
                } else {
                    tw02 = make_tower_twiddle(static_cast<uint16_t>(w02), alpha);
                    tw01 = make_tower_twiddle(static_cast<uint16_t>(w01), alpha);
                    tw23 = make_tower_twiddle(static_cast<uint16_t>(w23), alpha);
                }
            }
            uint8_t* p0 = slab + static_cast<size_t>(r + off) * stride;
            uint8_t* p1 = slab + static_cast<size_t>(r + off + quarter) * stride;
            uint8_t* p2 = slab + static_cast<size_t>(r + off + 2u * quarter) * stride;
            uint8_t* p3 = slab + static_cast<size_t>(r + off + 3u * quarter) * stride;
            if (tier == StageTier::GF256) {
                if (forward) kt->sub_r4_fwd(p0, p1, p2, p3, m02, m01, m23, stride);
                else kt->sub_r4_inv(p0, p1, p2, p3, m02, m01, m23, stride);
            } else if (use_f4) {
                if (forward) kt->tower16_r4_f4_fwd(p0, p1, p2, p3, f4_prep, stride);
                else kt->tower16_r4_f4_inv(p0, p1, p2, p3, f4_prep, stride);
            } else {
                if (forward) kt->tower16_r4_fwd(p0, p1, p2, p3, tw02, tw01, tw23, stride);
                else kt->tower16_r4_inv(p0, p1, p2, p3, tw02, tw01, tw23, stride);
            }
        }
        barrier_sync_r2b32(bar);
    }

    void par_stage_r2(uint8_t* slab, uint32_t size, uint32_t shift, uint32_t st,
                      size_t stride, bool forward, StageTier tier,
                      uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (st >= 22u) return;
        const uint32_t half = uint32_t{1} << st;
        const uint32_t total_b = size >> 1u;
        const uint32_t bb = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * lt) / ts);
        const uint32_t be = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * (lt + 1u)) / ts);
        uint32_t last_grp = UINT32_MAX;
        TowerTwiddle tw16{};
        Tower32Twiddle tw32{};
        for (uint32_t b_idx = bb; b_idx < be; ++b_idx) {
            const uint32_t grp = b_idx >> st;
            const uint32_t off = b_idx & (half - 1u);
            const uint32_t r = grp << (st + 1u);
            if (grp != last_grp) {
                last_grp = grp;
                const uint32_t w = twiddle_raw(st, shift + r);
                if (tier != StageTier::GF2p32) {
                    tw16 = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                } else {
                    tw32 = make_tower32_twiddle(w, alpha, beta);
                }
            }
            uint8_t* px = slab + static_cast<size_t>(r + off) * stride;
            uint8_t* py = slab + static_cast<size_t>(r + off + half) * stride;
            if (tier != StageTier::GF2p32) {
                if (forward) kt->tower16_r2_fwd(px, py, tw16, stride);
                else kt->tower16_r2_inv(px, py, tw16, stride);
            } else {
                if (forward) kt->tower32_r2_fwd(px, py, tw32, stride);
                else kt->tower32_r2_inv(px, py, tw32, stride);
            }
        }
        barrier_sync_r2b32(bar);
    }

    void par_stage_r2_fwd_pruned(uint8_t* slab, uint32_t size, uint32_t shift, uint32_t st,
                                 size_t stride, uint32_t out_lim, StageTier tier,
                                 uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (st >= 22u) return;
        const uint32_t half = uint32_t{1} << st;
        const uint32_t step = half << 1u;
        const uint32_t active_end = std::min<uint32_t>(
            size, static_cast<uint32_t>(ceil_div_sz(out_lim, step) * step));
        const uint32_t total_b = active_end >> 1u;
        const uint32_t bb = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * lt) / ts);
        const uint32_t be = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * (lt + 1u)) / ts);
        for (uint32_t b_idx = bb; b_idx < be; ++b_idx) {
            const uint32_t grp = b_idx >> st;
            const uint32_t off = b_idx & (half - 1u);
            const uint32_t r = grp << (st + 1u);
            const uint32_t w = twiddle_raw(st, shift + r);
            uint8_t* px = slab + static_cast<size_t>(r + off) * stride;
            uint8_t* py = slab + static_cast<size_t>(r + off + half) * stride;
            if (r + half < out_lim) {
                if (tier != StageTier::GF2p32) {
                    kt->tower16_r2_fwd(px, py, make_tower_twiddle(static_cast<uint16_t>(w), alpha), stride);
                } else {
                    kt->tower32_r2_fwd(px, py, make_tower32_twiddle(w, alpha, beta), stride);
                }
            } else {
                if (tier != StageTier::GF2p32) {
                    kt->tower16_r2_fwd_lo_only(
                        px, py, make_tower_twiddle(static_cast<uint16_t>(w), alpha), stride);
                } else {
                    kt->tower32_r2_fwd_lo_only(px, py, make_tower32_twiddle(w, alpha, beta), stride);
                }
            }
        }
        barrier_sync_r2b32(bar);
    }

    void par_stage_r2_inv_pruned(uint8_t* slab, uint32_t size, uint32_t shift, uint32_t st,
                                 size_t stride, uint32_t in_lim, StageTier tier,
                                 uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (st >= 22u) return;
        const uint32_t half = uint32_t{1} << st;
        const uint32_t step = half << 1u;
        const uint32_t active_end = std::min<uint32_t>(
            size, static_cast<uint32_t>(ceil_div_sz(in_lim, step) * step));
        const uint32_t total_b = active_end >> 1u;
        const uint32_t bb = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * lt) / ts);
        const uint32_t be = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * (lt + 1u)) / ts);
        for (uint32_t b_idx = bb; b_idx < be; ++b_idx) {
            const uint32_t grp = b_idx >> st;
            const uint32_t off = b_idx & (half - 1u);
            const uint32_t r = grp << (st + 1u);
            const uint32_t w = twiddle_raw(st, shift + r);
            uint8_t* px = slab + static_cast<size_t>(r + off) * stride;
            uint8_t* py = slab + static_cast<size_t>(r + off + half) * stride;
            if (r + half < in_lim) {
                if (tier != StageTier::GF2p32) {
                    kt->tower16_r2_inv(px, py, make_tower_twiddle(static_cast<uint16_t>(w), alpha), stride);
                } else {
                    kt->tower32_r2_inv(px, py, make_tower32_twiddle(w, alpha, beta), stride);
                }
            } else {
                if (tier != StageTier::GF2p32) {
                    kt->tower16_r2_inv_zero_hi(
                        px, py, make_tower_twiddle(static_cast<uint16_t>(w), alpha), alpha, stride);
                } else {
                    kt->tower32_r2_inv_zero_hi(
                        px, py, make_tower32_twiddle(w ^ 1u, alpha, beta), stride);
                }
            }
        }
        barrier_sync_r2b32(bar);
    }

    // Unified slab FFT / IFFT entry points (both single-thread & cooperative ButterflyParallel).
    void fft_slab(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                  uint32_t out_lim, uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (size <= 1u || out_lim == 0u) return;
        if (out_lim > size) out_lim = size;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            fft_rec_st(slab, q, shift, stride, out_lim);
            return;
        }
        if (out_lim < size) {
            for (int s = static_cast<int>(q) - 1; s >= 0; --s) {
                const uint32_t st = static_cast<uint32_t>(s);
                par_stage_r2_fwd_pruned(slab, size, shift, st, stride, out_lim,
                                        stage_tier_in_block(st, shift, q), lt, ts, bar);
            }
            return;
        }
        // Choose barrier-free L1/L2 sub-block split dimension `q_sub`
        uint32_t q_sub = q;
        while (q_sub > 0u &&
               ((uint32_t{1} << (q - q_sub)) < ts ||
                (static_cast<size_t>(uint32_t{1} << q_sub) * stride > size_t{65536u}))) {
            --q_sub;
        }
        uint32_t rem = q;
        while (rem > q_sub) {
            const StageTier t_hi = stage_tier_in_block(rem - 1u, shift, q);
            if (rem - q_sub >= 3u && rem >= 3u && t_hi == StageTier::GF256 &&
                stage_tier_in_block(rem - 2u, shift, q) == StageTier::GF256 &&
                stage_tier_in_block(rem - 3u, shift, q) == StageTier::GF256) {
                par_stage_sub_r8(slab, size, shift, rem - 3u, stride, true, lt, ts, bar);
                rem -= 3u;
            } else if (rem - q_sub >= 2u && rem >= 2u && t_hi != StageTier::GF2p32 &&
                       stage_tier_in_block(rem - 2u, shift, q) != StageTier::GF2p32) {
                const StageTier t_lo = stage_tier_in_block(rem - 2u, shift, q);
                const StageTier pair_tier = (t_hi == StageTier::GF256 && t_lo == StageTier::GF256)
                                                ? StageTier::GF256
                                                : StageTier::GF65536;
                const bool use_f4 = (pair_tier == StageTier::GF65536 && f4_omega[rem - 2u] != 0u);
                par_stage_r4(slab, size, shift, rem - 2u, stride, true, pair_tier, use_f4, lt, ts, bar);
                rem -= 2u;
            } else {
                par_stage_r2(slab, size, shift, rem - 1u, stride, true, t_hi, lt, ts, bar);
                rem -= 1u;
            }
        }
        if (q_sub > 0u) {
            const uint32_t sub_sz = uint32_t{1} << q_sub;
            const uint32_t num_subs = size >> q_sub;
            for (uint32_t s = lt; s < num_subs; s += ts) {
                fft_rec_st(slab + static_cast<size_t>(s) * sub_sz * stride,
                           q_sub, shift + s * sub_sz, stride, sub_sz);
            }
            barrier_sync_r2b32(bar);
        }
    }

    void ifft_slab(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                   uint32_t in_lim, uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (size <= 1u) return;
        if (in_lim > size) in_lim = size;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            ifft_rec_st(slab, q, shift, stride, in_lim);
            return;
        }
        if (in_lim < size) {
            for (uint32_t st = 0u; st < q; ++st) {
                par_stage_r2_inv_pruned(slab, size, shift, st, stride, in_lim,
                                        stage_tier_in_block(st, shift, q), lt, ts, bar);
            }
            return;
        }
        uint32_t q_sub = q;
        while (q_sub > 0u &&
               ((uint32_t{1} << (q - q_sub)) < ts ||
                (static_cast<size_t>(uint32_t{1} << q_sub) * stride > size_t{65536u}))) {
            --q_sub;
        }
        if (q_sub > 0u) {
            const uint32_t sub_sz = uint32_t{1} << q_sub;
            const uint32_t num_subs = size >> q_sub;
            for (uint32_t s = lt; s < num_subs; s += ts) {
                ifft_rec_st(slab + static_cast<size_t>(s) * sub_sz * stride,
                            q_sub, shift + s * sub_sz, stride, sub_sz);
            }
            barrier_sync_r2b32(bar);
        }
        // Plan top stages (q_sub .. q-1) top-down, execute bottom-up!
        struct ParStage { uint32_t st_lo; uint32_t step; StageTier tier; bool use_f4; };
        ParStage stages[24]{};
        uint32_t ns = 0u;
        uint32_t rem = q;
        while (rem > q_sub && ns < 24u) {
            const StageTier t_hi = stage_tier_in_block(rem - 1u, shift, q);
            if (rem - q_sub >= 3u && rem >= 3u && t_hi == StageTier::GF256 &&
                stage_tier_in_block(rem - 2u, shift, q) == StageTier::GF256 &&
                stage_tier_in_block(rem - 3u, shift, q) == StageTier::GF256) {
                stages[ns++] = ParStage{rem - 3u, 3u, StageTier::GF256, false};
                rem -= 3u;
            } else if (rem - q_sub >= 2u && rem >= 2u && t_hi != StageTier::GF2p32 &&
                       stage_tier_in_block(rem - 2u, shift, q) != StageTier::GF2p32) {
                const StageTier t_lo = stage_tier_in_block(rem - 2u, shift, q);
                const StageTier pair_tier = (t_hi == StageTier::GF256 && t_lo == StageTier::GF256)
                                                ? StageTier::GF256
                                                : StageTier::GF65536;
                const bool use_f4 = (pair_tier == StageTier::GF65536 && f4_omega[rem - 2u] != 0u);
                stages[ns++] = ParStage{rem - 2u, 2u, pair_tier, use_f4};
                rem -= 2u;
            } else {
                stages[ns++] = ParStage{rem - 1u, 1u, t_hi, false};
                rem -= 1u;
            }
        }
        for (uint32_t si = ns; si > 0u; --si) {
            const ParStage& ps = stages[si - 1u];
            if (ps.step == 3u) {
                par_stage_sub_r8(slab, size, shift, ps.st_lo, stride, false, lt, ts, bar);
            } else if (ps.step == 2u) {
                par_stage_r4(slab, size, shift, ps.st_lo, stride, false, ps.tier, ps.use_f4, lt, ts, bar);
            } else {
                par_stage_r2(slab, size, shift, ps.st_lo, stride, false, ps.tier, lt, ts, bar);
            }
        }
    }

    // Fused IFFT + XOR accumulate into `acc`: computes `acc ^= IFFT(tmp)`!
    void ifft_slab_xor_acc(uint8_t* acc,
                           uint8_t* tmp,
                           uint32_t size,
                           uint32_t shift,
                           size_t stride,
                           uint32_t in_lim,
                           uint32_t lt,
                           uint32_t ts,
                           SpinBarrier* bar) const noexcept {
        if (size <= 1u) {
            if (lt == 0u) kt->xor_mem(acc, tmp, stride);
            if (ts > 1u) barrier_sync_r2b32(bar);
            return;
        }
        if (in_lim > size) in_lim = size;
        const uint32_t q = log2_pow2_u32(size);
        if (in_lim == size && q >= 1u) {
            uint32_t step = 1u;
            StageTier tier = StageTier::GF2p32;
            bool use_f4 = false;
            choose_top_step(q, shift, /*allow_f4=*/false, step, tier, use_f4);

            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            const uint32_t nsub = uint32_t{1} << step;
            if (sub_q > 0u) {
                for (uint32_t b_idx = 0u; b_idx < nsub; ++b_idx) {
                    ifft_slab(tmp + static_cast<size_t>(b_idx) * sub_sz * stride,
                              sub_sz, shift + b_idx * sub_sz, stride, sub_sz, lt, ts, bar);
                }
            }
            const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(sub_sz) * lt) / ts);
            const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(sub_sz) * (lt + 1u)) / ts);
            const size_t row_step = static_cast<size_t>(sub_sz) * stride;
            if (step == 3u && q >= 3u) {
                const uint32_t st_hi = q - 1u;
                const uint32_t st_mid = q - 2u;
                const uint32_t st_lo = q - 3u;
                const uint8_t tw7[7] = {
                    static_cast<uint8_t>(twiddle_raw(st_hi, shift)),
                    static_cast<uint8_t>(twiddle_raw(st_mid, shift)),
                    static_cast<uint8_t>(twiddle_raw(st_mid, shift + 4u * sub_sz)),
                    static_cast<uint8_t>(twiddle_raw(st_lo, shift)),
                    static_cast<uint8_t>(twiddle_raw(st_lo, shift + 2u * sub_sz)),
                    static_cast<uint8_t>(twiddle_raw(st_lo, shift + 4u * sub_sz)),
                    static_cast<uint8_t>(twiddle_raw(st_lo, shift + 6u * sub_sz)),
                };
                for (uint32_t i = rb; i < re; ++i) {
                    kt->sub_r8_inv_xor_acc(acc + static_cast<size_t>(i) * stride,
                                           tmp + static_cast<size_t>(i) * stride,
                                           row_step, tw7, stride);
                }
            } else if (step == 2u && q >= 2u) {
                const uint32_t st_hi = q - 1u;
                const uint32_t st_lo = q - 2u;
                const uint32_t w02 = twiddle_raw(st_hi, shift);
                const uint32_t w01 = twiddle_raw(st_lo, shift);
                const uint32_t w23 = twiddle_raw(st_lo, shift + 2u * sub_sz);
                if (tier == StageTier::GF256) {
                    for (uint32_t i = rb; i < re; ++i) {
                        kt->sub_r4_inv_xor_acc(acc + static_cast<size_t>(i) * stride,
                                               tmp + static_cast<size_t>(i) * stride,
                                               row_step,
                                               static_cast<uint8_t>(w02),
                                               static_cast<uint8_t>(w01),
                                               static_cast<uint8_t>(w23), stride);
                    }
                } else {
                    const TowerTwiddle tw02 = make_tower_twiddle(static_cast<uint16_t>(w02), alpha);
                    const TowerTwiddle tw01 = make_tower_twiddle(static_cast<uint16_t>(w01), alpha);
                    const TowerTwiddle tw23 = make_tower_twiddle(static_cast<uint16_t>(w23), alpha);
                    for (uint32_t i = rb; i < re; ++i) {
                        kt->tower16_r4_inv_xor_acc(acc + static_cast<size_t>(i) * stride,
                                                   tmp + static_cast<size_t>(i) * stride,
                                                   row_step, tw02, tw01, tw23, stride);
                    }
                }
            } else {
                const uint32_t w = twiddle_raw(q - 1u, shift);
                if (tier != StageTier::GF2p32) {
                    const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                    for (uint32_t i = rb; i < re; ++i) {
                        kt->tower16_r2_inv_xor_acc(acc + static_cast<size_t>(i) * stride,
                                                   acc + static_cast<size_t>(i + sub_sz) * stride,
                                                   tmp + static_cast<size_t>(i) * stride,
                                                   tmp + static_cast<size_t>(i + sub_sz) * stride,
                                                   tw, stride);
                    }
                } else {
                    const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                    for (uint32_t i = rb; i < re; ++i) {
                        kt->tower32_r2_inv_xor_acc(acc + static_cast<size_t>(i) * stride,
                                                   acc + static_cast<size_t>(i + sub_sz) * stride,
                                                   tmp + static_cast<size_t>(i) * stride,
                                                   tmp + static_cast<size_t>(i + sub_sz) * stride,
                                                   tw, stride);
                    }
                }
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
            return;
        }
        // Pruned in_lim < size fallback
        ifft_slab(tmp, size, shift, stride, in_lim, lt, ts, bar);
        const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(size) * lt) / ts);
        const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(size) * (lt + 1u)) / ts);
        for (uint32_t i = rb; i < re; ++i) {
            kt->xor_mem(acc + static_cast<size_t>(i) * stride,
                        tmp + static_cast<size_t>(i) * stride, stride);
        }
        if (ts > 1u) barrier_sync_r2b32(bar);
    }

    // Out-of-place FFT: writes `dst = FFT(src)` without mutating `src`.
    void fft_slab_from_src(uint8_t* dst,
                           const uint8_t* src,
                           uint32_t size,
                           uint32_t shift,
                           size_t stride,
                           uint32_t out_lim,
                           uint32_t lt,
                           uint32_t ts,
                           SpinBarrier* bar) const noexcept {
        if (out_lim == 0u) return;
        if (out_lim > size) out_lim = size;
        if (size <= 1u) {
            if (lt == 0u) kt->copy_mem(dst, src, stride);
            if (ts > 1u) barrier_sync_r2b32(bar);
            return;
        }
        const uint32_t q = log2_pow2_u32(size);
        if (out_lim == size && q >= 3u &&
            stage_tier_in_block(q - 1u, shift, q) == StageTier::GF256 &&
            stage_tier_in_block(q - 2u, shift, q) == StageTier::GF256 &&
            stage_tier_in_block(q - 3u, shift, q) == StageTier::GF256) {
            const uint32_t eighth = size >> 3u;
            const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(eighth) * lt) / ts);
            const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(eighth) * (lt + 1u)) / ts);
            const uint8_t tw7[7] = {
                static_cast<uint8_t>(twiddle_raw(q - 1u, shift)),
                static_cast<uint8_t>(twiddle_raw(q - 2u, shift)),
                static_cast<uint8_t>(twiddle_raw(q - 2u, shift + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(q - 3u, shift)),
                static_cast<uint8_t>(twiddle_raw(q - 3u, shift + 2u * eighth)),
                static_cast<uint8_t>(twiddle_raw(q - 3u, shift + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(q - 3u, shift + 6u * eighth)),
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            for (uint32_t i = rb; i < re; ++i) {
                kt->sub_r8_fwd_oop(dst + static_cast<size_t>(i) * stride,
                                   src + static_cast<size_t>(i) * stride,
                                   row_step, tw7, stride);
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
            if (q > 3u) {
                for (uint32_t b_idx = 0u; b_idx < 8u; ++b_idx) {
                    fft_slab(dst + static_cast<size_t>(b_idx) * eighth * stride,
                             eighth, shift + b_idx * eighth, stride, eighth, lt, ts, bar);
                }
            }
            return;
        }
        if (out_lim == size) {
            const uint32_t half = size >> 1u;
            const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(half) * lt) / ts);
            const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(half) * (lt + 1u)) / ts);
            const uint32_t w = twiddle_raw(q - 1u, shift);
            if ((w >> 16u) == 0u) {
                const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                for (uint32_t i = rb; i < re; ++i) {
                    kt->tower16_r2_fwd_oop(dst + static_cast<size_t>(i) * stride,
                                           dst + static_cast<size_t>(i + half) * stride,
                                           src + static_cast<size_t>(i) * stride,
                                           src + static_cast<size_t>(i + half) * stride,
                                           tw, stride);
                }
            } else {
                const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                for (uint32_t i = rb; i < re; ++i) {
                    kt->tower32_r2_fwd_oop(dst + static_cast<size_t>(i) * stride,
                                           dst + static_cast<size_t>(i + half) * stride,
                                           src + static_cast<size_t>(i) * stride,
                                           src + static_cast<size_t>(i + half) * stride,
                                           tw, stride);
                }
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
            if (q > 1u) {
                fft_slab(dst, half, shift, stride, half, lt, ts, bar);
                fft_slab(dst + static_cast<size_t>(half) * stride,
                         half, shift + half, stride, half, lt, ts, bar);
            }
            return;
        }
        // Pruned out_lim < size: copy src -> dst, then pruned in-place FFT
        const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(size) * lt) / ts);
        const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(size) * (lt + 1u)) / ts);
        for (uint32_t i = rb; i < re; ++i) {
            kt->copy_mem(dst + static_cast<size_t>(i) * stride,
                         src + static_cast<size_t>(i) * stride, stride);
        }
        if (ts > 1u) barrier_sync_r2b32(bar);
        fft_slab(dst, size, shift, stride, out_lim, lt, ts, bar);
    }

    // Parallel Cantor formal derivative on slab (exact, race-free).
    void formal_deriv_slab(uint8_t* slab, uint32_t n, size_t stride,
                           uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (n <= 1u) {
            if (n == 1u && lt == 0u) std::memset(slab, 0, stride);
            if (ts > 1u) barrier_sync_r2b32(bar);
            return;
        }
        if (ts <= 1u || !bar) {
            kt->formal_deriv_cantor_range(slab, n, stride, 0u, stride);
            return;
        }
        const size_t num_cols = stride / 64u;
        if (num_cols >= ts) {
            const size_t base = num_cols / ts;
            const size_t rem = num_cols % ts;
            const size_t cb = lt * base + (lt < rem ? lt : rem);
            const size_t ce = cb + base + (lt < rem ? 1u : 0u);
            kt->formal_deriv_cantor_range(slab, n, stride, cb * 64u, ce * 64u);
            barrier_sync_r2b32(bar);
            return;
        }
        // Small-tile parallel: level-by-level by Hamming weight (strictly race-free!)
        const uint32_t log_n = log2_pow2_u32(n);
        for (uint32_t pop = 0u; pop < log_n; ++pop) {
            for (uint32_t r = lt; r < n; r += ts) {
                if (static_cast<uint32_t>(std::popcount(r)) != pop) continue;
                kt->formal_deriv_cantor_row(slab, r, n, stride);
            }
            barrier_sync_r2b32(bar);
        }
        if (lt == 0u) {
            std::memset(slab + static_cast<size_t>(n - 1u) * stride, 0, stride);
        }
        barrier_sync_r2b32(bar);
    }

    // ------------------------------------------------------------------------
    // Single-Source-of-Truth Checked Workspace Layout
    // ------------------------------------------------------------------------

    struct WsLayout {
        size_t tile_bytes = 128u;
        size_t num_chunks = 1u;
        size_t num_slabs = 1u;
        size_t slab_bytes = 0u;  // T * tile_bytes
        bool use_chunk_parallel = false;

        uint8_t* slabs_base = nullptr;      // num_slabs * 2 * slab_bytes
        uint32_t* loc_roots = nullptr;      // HighRate: T; LowRate: n_par
        uint32_t* loc_lam_poly = nullptr;   // HighRate: T + 1; LowRate: n_par + 1
        uint32_t* loc_scratch = nullptr;    // HighRate: max(4*T, 5*T); LowRate: max(4*S_tree, n_par+3*T)
        uint32_t* loc_aux = nullptr;        // HighRate: 2*T (lam_blk0 + dlam_poly); LowRate: 0
        uint32_t* dirty_blk_list = nullptr; // HighRate: num_blocks
        uint8_t* blk_erased_flag = nullptr; // HighRate: num_blocks
    };

    size_t compute_tile_bytes(size_t shard_bytes) const noexcept {
        if (shard_bytes <= 128u) return 128u;
        const size_t sb128 = (shard_bytes / 128u) * 128u;
        size_t max_tile = std::max<size_t>(size_t{128u}, static_cast<size_t>(cfg_chunk_bytes) & ~size_t(127u));
        max_tile = std::min<size_t>(max_tile, sb128);
        size_t per_128 = 0u;
        if (!checked_mul_sz(static_cast<size_t>(2u) * T, size_t{128u}, per_128) ||
            per_128 >= kTargetSlabBytes) {
            return 128u;
        }
        const size_t mult = std::max<size_t>(size_t{1u}, kTargetSlabBytes / per_128);
        size_t target = 0u;
        if (!checked_mul_sz(mult, size_t{128u}, target)) return max_tile;
        return std::min<size_t>(max_tile, target);
    }

    size_t compute_num_chunks(size_t shard_bytes, size_t tile) const noexcept {
        if (shard_bytes == 0u) return 0u;
        const size_t full128 = shard_bytes & ~size_t(127u);
        const size_t n_full = (full128 == 0u) ? 0u : ceil_div_sz(full128, tile);
        const size_t has_tail64 = ((shard_bytes & size_t(64u)) != 0u) ? 1u : 0u;
        return n_full + has_tail64;
    }

    inline ChunkDesc chunk_desc(size_t shard_bytes, size_t tile, size_t idx) const noexcept {
        const size_t full128 = shard_bytes & ~size_t(127u);
        const size_t n_full = (full128 == 0u) ? 0u : ceil_div_sz(full128, tile);
        if (idx < n_full) {
            const size_t off = idx * tile;
            const size_t rem = full128 - off;
            return ChunkDesc{off, std::min<size_t>(tile, rem)};
        }
        return ChunkDesc{full128, size_t{64u}};
    }

    size_t layout_ws(size_t shard_bytes,
                     uint8_t* base,
                     size_t cap,
                     WsLayout& out) const noexcept {
        out = WsLayout{};
        if (shard_bytes == 0u || (shard_bytes & size_t(63u)) != 0u) {
            return kWorkspaceOverflow;
        }
        const size_t tile = compute_tile_bytes(shard_bytes);
        const size_t num_chunks = compute_num_chunks(shard_bytes, tile);
        size_t slab_bytes = 0u;
        size_t group_bytes = 0u;
        if (!checked_mul_sz(static_cast<size_t>(T), tile, slab_bytes) ||
            !checked_mul_sz(size_t{2u}, slab_bytes, group_bytes)) {
            return kWorkspaceOverflow;
        }

        size_t num_slabs = 1u;
        bool use_chunk_par = false;
        if (max_threads > 1u && num_chunks > 1u && group_bytes < size_t{4u} * 1024u * 1024u) {
            const size_t max_by_mem = std::max<size_t>(size_t{1u}, kMaxTotalSlabBudget / group_bytes);
            if (max_by_mem >= max_threads) {
                num_slabs = std::min<size_t>(static_cast<size_t>(max_threads), num_chunks);
                use_chunk_par = (num_slabs > 1u);
            }
        }

        out.tile_bytes = tile;
        out.num_chunks = num_chunks;
        out.num_slabs = num_slabs;
        out.slab_bytes = slab_bytes;
        out.use_chunk_parallel = use_chunk_par;

        CheckedWorkspaceLayout lay(base, cap);
        size_t all_slabs_bytes = 0u;
        if (!checked_mul_sz(num_slabs, group_bytes, all_slabs_bytes)) {
            return kWorkspaceOverflow;
        }
        out.slabs_base = lay.alloc_bytes(all_slabs_bytes);

        if (profile == PhiLCH32Profile::HighRate) {
            const size_t t_sz = static_cast<size_t>(T);
            out.loc_roots = lay.alloc_array<uint32_t>(t_sz);
            out.loc_lam_poly = lay.alloc_array<uint32_t>(t_sz + 1u);
            // 5*T + 32 words for parallel subproduct tree (reused for d_blk_tmp, erased_dvals, erased_inv_d)
            out.loc_scratch = lay.alloc_array<uint32_t>(t_sz * 5u + 32u);
            // lam_blk0[T] + dlam_poly[T]
            out.loc_aux = lay.alloc_array<uint32_t>(t_sz * 2u);
            out.dirty_blk_list = lay.alloc_array<uint32_t>(static_cast<size_t>(num_blocks));
            out.blk_erased_flag = lay.alloc_array<uint8_t>(static_cast<size_t>(num_blocks));
        } else {
            const size_t n_sz = static_cast<size_t>(n_par);
            const size_t t_sz = static_cast<size_t>(T);
            const uint32_t max_e = n_par - K;
            const size_t s_tree = static_cast<size_t>(next_pow2_u32(std::max<uint32_t>(1u, max_e)));
            const size_t scr_words = std::max<size_t>(s_tree * 5u + 32u, n_sz + t_sz * 3u);
            out.loc_roots = lay.alloc_array<uint32_t>(n_sz);
            out.loc_lam_poly = lay.alloc_array<uint32_t>(n_sz + 1u);
            out.loc_scratch = lay.alloc_array<uint32_t>(scr_words);
        }
        return lay.total_bytes();
    }

    // ------------------------------------------------------------------------
    // Plan-Time Initialization (Recurrence + Split Points + Spillover Static)
    // ------------------------------------------------------------------------

    void init(const ScheduleConfig& sc,
              const r2b32::R2B32KernelTable* kernels_in,
              bool allow_parent_bump,
              uint32_t max_capacity) {
        if (!kernels_in) {
            throw std::invalid_argument("Regime2BTowerLCH32: null kernel table");
        }
        if (sc.K == 0u || sc.M == 0u || sc.N != sc.K + sc.M) {
            throw std::invalid_argument("Regime2BTowerLCH32: invalid (N, K, M)");
        }
        const uint32_t cap = std::min<uint32_t>(kMaxPhiLCH32Cap, std::max<uint32_t>(2u, max_capacity));
        if (sc.N > cap) {
            throw std::invalid_argument("Regime2BTowerLCH32: N exceeds max_capacity");
        }
        kt = kernels_in;
        N = sc.N;
        K = sc.K;
        M = sc.M;
        alpha = gf65536_is_valid_alpha(sc.basis.tower_alpha) ? sc.basis.tower_alpha : kDefaultTowerAlpha;
        beta = (alpha == kDefaultTowerAlpha) ? kDefaultTower32Beta : tower_pack(0u, alpha);
        gamma = sc.basis.affine_shift;
        max_threads = std::max<uint32_t>(1u, sc.num_threads);
        cfg_chunk_bytes = (sc.chunk_bytes >= 128u) ? (sc.chunk_bytes & ~uint32_t(127u)) : 128u;
        use_nt_stores = false;

        // Canonical 24-vector 2-level Frobenius-aligned Cantor basis
        for (uint32_t j = 0u; j < 8u; ++j) {
            basis_v[j] = kCantor8[j];
            basis_v[8u + j] = static_cast<uint32_t>(kCantor8[j]) << 8u;
            basis_v[16u + j] = static_cast<uint32_t>(kCantor8[j]) << 16u;
        }

        // Select ZERO-MidRateFull profile (HighRate vs Dual LowRate + Spillover Block-0 Interpolation)
        const uint32_t n_par_min = next_pow2_u32(std::max<uint32_t>(2u, N));
        if (M <= K) {
            profile = PhiLCH32Profile::HighRate;
            T = next_pow2_u32(M);
            const uint64_t need = static_cast<uint64_t>(T) + static_cast<uint64_t>(K);
            if (need <= n_par_min) {
                n_par = n_par_min;
                has_spillover = false;
                bulk_k = K;
            } else if (allow_parent_bump && next_pow2_u64(need) <= cap) {
                n_par = static_cast<uint32_t>(next_pow2_u64(need));
                has_spillover = false;
                bulk_k = K;
            } else {
                n_par = n_par_min;
                has_spillover = true;
                bulk_k = n_par - T;
                spillover_count = K - bulk_k;
                spillover_d = T - M;
            }
        } else {
            profile = PhiLCH32Profile::LowRate;
            T = next_pow2_u32(K);
            const uint64_t need = static_cast<uint64_t>(T) + static_cast<uint64_t>(M);
            if (need <= n_par_min) {
                n_par = n_par_min;
                has_spillover = false;
                bulk_r = M;
            } else if (allow_parent_bump && next_pow2_u64(need) <= cap) {
                n_par = static_cast<uint32_t>(next_pow2_u64(need));
                has_spillover = false;
                bulk_r = M;
            } else {
                n_par = n_par_min;
                has_spillover = true;
                bulk_r = n_par - T;
                spillover_count = M - bulk_r;
                spillover_d = T - K;
            }
        }
        n_dim = log2_pow2_u32(n_par);
        t_dim = log2_pow2_u32(T);
        num_blocks = n_par / T;

        // Build exact LCH subspace polynomial recurrence tables (s_basis, sbar_basis, b, c, tw_diff)
        c[0] = 1u;
        s_gamma[0] = gamma;
        for (uint32_t k = 0u; k < n_dim; ++k) {
            s_basis[0][k] = basis_v[k];
        }
        all_unit_deriv = true;
        for (uint32_t j = 0u; j < n_dim; ++j) {
            b[j] = s_basis[j][j];
            b_inv[j] = gf_inv(b[j]);
            sbar_gamma[j] = gf_mul(s_gamma[j], b_inv[j]);
            for (uint32_t k = 0u; k < n_dim; ++k) {
                sbar_basis[j][k] = gf_mul(s_basis[j][k], b_inv[j]);
            }
            if (j + 1u <= n_dim) {
                for (uint32_t k = 0u; k < n_dim; ++k) {
                    const uint32_t sv = s_basis[j][k];
                    s_basis[j + 1u][k] = gf_mul(sv, sv ^ b[j]);
                }
                s_gamma[j + 1u] = gf_mul(s_gamma[j], s_gamma[j] ^ b[j]);
                c[j + 1u] = gf_mul(b[j], c[j]);
            }
            if (c[j] != b[j]) all_unit_deriv = false;
        }
        for (uint32_t j = 0u; j + 1u < n_dim; ++j) {
            const uint32_t om = sbar_basis[j][j + 1u];
            if (om == kF4_W || om == kF4_W2) {
                f4_omega[j] = static_cast<uint8_t>(om);
            }
        }
        for (uint32_t st = 0u; st < n_dim; ++st) {
            uint32_t pref = 0u;
            for (uint32_t k = 0u; st + 1u + k < n_dim; ++k) {
                pref ^= sbar_basis[st][st + 1u + k];
                tw_diff[st][k] = pref;
            }
        }

        // Build split 11-bit evaluation point tables (16 KiB)
        pt_lo[0] = gamma;
        const uint32_t lo_bits = std::min<uint32_t>(11u, n_dim);
        for (uint32_t bit = 0u; bit < lo_bits; ++bit) {
            const uint32_t w = uint32_t{1} << bit;
            const uint32_t bv = basis_v[bit];
            for (uint32_t i = 0u; i < w; ++i) {
                pt_lo[i + w] = pt_lo[i] ^ bv;
            }
        }
        pt_hi[0] = 0u;
        if (n_dim > 11u) {
            const uint32_t hi_bits = n_dim - 11u;
            for (uint32_t bit = 0u; bit < hi_bits; ++bit) {
                const uint32_t w = uint32_t{1} << bit;
                const uint32_t bv = basis_v[11u + bit];
                for (uint32_t i = 0u; i < w; ++i) {
                    pt_hi[i + w] = pt_hi[i] ^ bv;
                }
            }
        }

        // Static Spillover Block-0 Interpolation setup (ONLY at capacity boundary; <= 8 MiB!)
        if (has_spillover) {
            if (profile == PhiLCH32Profile::HighRate) {
                init_high_spillover_static();
            } else {
                init_low_spillover_static();
            }
        }
    }

    void init_high_spillover_static() {
        const uint32_t d = spillover_d;
        if (d <= kSpilloverCauchyMaxD &&
            static_cast<uint64_t>(M) * static_cast<uint64_t>(d) <= kSpilloverCauchyMaxEntries) {
            spillover_mode = PhiLCH32SpilloverMode::Cauchy;
            std::vector<uint32_t> s_pts(d), ws_der(d), inv_ws_der(d);
            for (uint32_t j = 0u; j < d; ++j) s_pts[j] = point(M + j);
            for (uint32_t j = 0u; j < d; ++j) {
                uint32_t p = 1u;
                const uint32_t sj = s_pts[j];
                for (uint32_t l = 0u; l < d; ++l) {
                    if (l != j) p = gf_mul(p, sj ^ s_pts[l]);
                }
                ws_der[j] = p;
            }
            montgomery_batch_inv(ws_der.data(), inv_ws_der.data(), d);

            const size_t total = static_cast<size_t>(M) * d;
            std::vector<uint32_t> ws_u(M), diffs(total), inv_diffs(total);
            size_t idx = 0u;
            for (uint32_t i = 0u; i < M; ++i) {
                const uint32_t ui = point(i);
                uint32_t p = 1u;
                for (uint32_t j = 0u; j < d; ++j) {
                    const uint32_t df = ui ^ s_pts[j];
                    p = gf_mul(p, df);
                    diffs[idx++] = df;
                }
                ws_u[i] = p;
            }
            montgomery_batch_inv(diffs.data(), inv_diffs.data(), static_cast<uint32_t>(total));

            cauchy_tw.resize(total);
            idx = 0u;
            for (uint32_t i = 0u; i < M; ++i) {
                const uint32_t wu = ws_u[i];
                for (uint32_t j = 0u; j < d; ++j) {
                    const uint32_t c_ij = gf_mul(gf_mul(wu, inv_ws_der[j]), inv_diffs[idx]);
                    cauchy_tw[idx] = make_tower32_twiddle(c_ij, alpha, beta);
                    ++idx;
                }
            }
        } else {
            spillover_mode = PhiLCH32SpilloverMode::MiniLCH;
            std::vector<uint32_t> roots(M);
            for (uint32_t i = 0u; i < M; ++i) roots[i] = point(i);
            std::vector<uint32_t> lam_poly(M + 1u);
            const uint32_t s_tree = next_pow2_u32(std::max<uint32_t>(1u, M));
            std::vector<uint32_t> scr(static_cast<size_t>(s_tree) * 4u);
            lch_subproduct_tree_ws(roots.data(), M, lam_poly.data(), scr.data());

            std::vector<uint32_t> lam_ev(T);
            lch_eval_poly_on_block_scalar(lam_poly.data(), M + 1u, 0u, T, lam_ev.data());
            mini_lam_surv.assign(lam_ev.begin() + M, lam_ev.end());

            std::vector<uint32_t> dlam_poly(T, 0u);
            lch_formal_derivative_scalar(lam_poly.data(), M + 1u, dlam_poly.data(), M);
            lch_fft_scalar(dlam_poly.data(), T, 0u);
            mini_inv_lam_d.resize(M);
            montgomery_batch_inv(dlam_poly.data(), mini_inv_lam_d.data(), M);
        }
    }

    void init_low_spillover_static() {
        const uint32_t d = spillover_d;
        if (d <= kSpilloverCauchyMaxD &&
            static_cast<uint64_t>(K) * static_cast<uint64_t>(d) <= kSpilloverCauchyMaxEntries) {
            spillover_mode = PhiLCH32SpilloverMode::Cauchy;
            std::vector<uint32_t> s_pts(K), u_pts(d), wu_der(d), inv_wu_der(d), wu_s(K);
            for (uint32_t i = 0u; i < K; ++i) s_pts[i] = point(i);
            for (uint32_t j = 0u; j < d; ++j) u_pts[j] = point(K + j);
            for (uint32_t j = 0u; j < d; ++j) {
                uint32_t p = 1u;
                const uint32_t uj = u_pts[j];
                for (uint32_t l = 0u; l < d; ++l) {
                    if (l != j) p = gf_mul(p, uj ^ u_pts[l]);
                }
                wu_der[j] = p;
            }
            montgomery_batch_inv(wu_der.data(), inv_wu_der.data(), d);
            for (uint32_t i = 0u; i < K; ++i) {
                uint32_t p = 1u;
                const uint32_t si = s_pts[i];
                for (uint32_t j = 0u; j < d; ++j) p = gf_mul(p, si ^ u_pts[j]);
                wu_s[i] = p;
            }
            const size_t total = static_cast<size_t>(d) * K;
            std::vector<uint32_t> diffs(total), inv_diffs(total);
            size_t idx = 0u;
            for (uint32_t j = 0u; j < d; ++j) {
                const uint32_t uj = u_pts[j];
                for (uint32_t i = 0u; i < K; ++i) diffs[idx++] = uj ^ s_pts[i];
            }
            montgomery_batch_inv(diffs.data(), inv_diffs.data(), static_cast<uint32_t>(total));

            cauchy_tw.resize(total);
            idx = 0u;
            for (uint32_t j = 0u; j < d; ++j) {
                const uint32_t iw = inv_wu_der[j];
                for (uint32_t i = 0u; i < K; ++i) {
                    const uint32_t c_ji = gf_mul(gf_mul(wu_s[i], iw), inv_diffs[idx]);
                    cauchy_tw[idx] = make_tower32_twiddle(c_ji, alpha, beta);
                    ++idx;
                }
            }
        } else {
            spillover_mode = PhiLCH32SpilloverMode::MiniLCH;
            std::vector<uint32_t> roots(d);
            for (uint32_t j = 0u; j < d; ++j) roots[j] = point(K + j);
            std::vector<uint32_t> lam_poly(d + 1u);
            const uint32_t s_tree = next_pow2_u32(std::max<uint32_t>(1u, d));
            std::vector<uint32_t> scr(static_cast<size_t>(s_tree) * 4u);
            lch_subproduct_tree_ws(roots.data(), d, lam_poly.data(), scr.data());

            std::vector<uint32_t> lam_ev(T);
            lch_eval_poly_on_block_scalar(lam_poly.data(), d + 1u, 0u, T, lam_ev.data());
            mini_lam_surv.assign(lam_ev.begin(), lam_ev.begin() + K);

            std::vector<uint32_t> dlam_poly(T, 0u);
            lch_formal_derivative_scalar(lam_poly.data(), d + 1u, dlam_poly.data(), d);
            lch_fft_scalar(dlam_poly.data(), T, 0u);
            mini_inv_lam_d.resize(d);
            montgomery_batch_inv(dlam_poly.data() + K, mini_inv_lam_d.data(), d);
        }
    }

    // ------------------------------------------------------------------------
    // Systematic Encode Core (One Chunk `off`, `len` with Optional Parity Mask)
    //   If `write_parity_mask != nullptr`, ONLY writes parity `j` when mask[j] != 0!
    // ------------------------------------------------------------------------

    void encode_chunk(const uint8_t* const* data_shards,
                      uint8_t* const* parity_shards,
                      const uint8_t* write_parity_mask,
                      size_t off,
                      size_t len,
                      uint8_t* slab_a,
                      uint8_t* slab_b,
                      uint32_t lt,
                      uint32_t ts,
                      SpinBarrier* bar) const noexcept {
        const size_t stride = (len == 64u) ? size_t{128u} : len;
        auto row_range = [&](uint32_t total_rows, uint32_t& rb, uint32_t& re) noexcept {
            rb = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * lt) / ts);
            re = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * (lt + 1u)) / ts);
        };

        if (profile == PhiLCH32Profile::LowRate) {
            uint32_t rb = 0u, re = 0u;
            if (!has_spillover) {
                row_range(K, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    load_row_slice(slab_a + static_cast<size_t>(i) * stride, data_shards[i], off, len);
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
                ifft_slab(slab_a, T, 0u, stride, K, lt, ts, bar);
                uint32_t written = 0u;
                for (uint32_t blk = 1u; written < M; ++blk) {
                    const uint32_t take = std::min<uint32_t>(T, M - written);
                    bool need_any = (write_parity_mask == nullptr);
                    if (!need_any) {
                        for (uint32_t i = 0u; i < take; ++i) {
                            if (write_parity_mask[written + i] != 0u) { need_any = true; break; }
                        }
                    }
                    if (need_any) {
                        fft_slab_from_src(slab_b, slab_a, T, blk * T, stride, take, lt, ts, bar);
                        row_range(take, rb, re);
                        for (uint32_t i = rb; i < re; ++i) {
                            if (!write_parity_mask || write_parity_mask[written + i] != 0u) {
                                store_row_slice(parity_shards[written + i],
                                                slab_b + static_cast<size_t>(i) * stride, off, len);
                            }
                        }
                        if (ts > 1u) barrier_sync_r2b32(bar);
                    }
                    written += take;
                }
                return;
            }

            // Spillover LowRate: load K data into slab_a[0..K-1], recover slab_a[K..T-1]
            row_range(K, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                load_row_slice(slab_a + static_cast<size_t>(i) * stride, data_shards[i], off, len);
            }
            if (ts > 1u) barrier_sync_r2b32(bar);

            const uint32_t d = spillover_d;
            if (spillover_mode == PhiLCH32SpilloverMode::Cauchy) {
                row_range(d, rb, re);
                for (uint32_t j = rb; j < re; ++j) {
                    uint8_t* dst_row = slab_a + static_cast<size_t>(K + j) * stride;
                    const Tower32Twiddle* row_tw = cauchy_tw.data() + static_cast<size_t>(j) * K;
                    kt->tower32_scale(dst_row, slab_a, row_tw[0], stride);
                    for (uint32_t i = 1u; i < K; ++i) {
                        kt->tower32_scale_xor(
                            dst_row, slab_a + static_cast<size_t>(i) * stride, row_tw[i], stride);
                    }
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
            } else {
                // Static-locator size-T mini-LCH in slab_b
                row_range(K, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    const Tower32Twiddle tw = make_tower32_twiddle(mini_lam_surv[i], alpha, beta);
                    kt->tower32_scale(slab_b + static_cast<size_t>(i) * stride,
                                      slab_a + static_cast<size_t>(i) * stride, tw, stride);
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
                ifft_slab(slab_b, T, 0u, stride, K, lt, ts, bar);
                formal_deriv_slab(slab_b, T, stride, lt, ts, bar);
                fft_slab(slab_b, T, 0u, stride, T, lt, ts, bar);
                row_range(d, rb, re);
                for (uint32_t j = rb; j < re; ++j) {
                    const Tower32Twiddle tw = make_tower32_twiddle(mini_inv_lam_d[j], alpha, beta);
                    kt->tower32_scale(slab_a + static_cast<size_t>(K + j) * stride,
                                      slab_b + static_cast<size_t>(K + j) * stride, tw, stride);
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
            }

            // Store spillover parities [K .. K + spillover_count - 1]
            row_range(spillover_count, rb, re);
            for (uint32_t j = rb; j < re; ++j) {
                const uint32_t p_slot = bulk_r + j;
                if (!write_parity_mask || write_parity_mask[p_slot] != 0u) {
                    store_row_slice(parity_shards[p_slot],
                                    slab_a + static_cast<size_t>(K + j) * stride, off, len);
                }
            }
            if (ts > 1u) barrier_sync_r2b32(bar);

            // IFFT_0(slab_a) -> polynomial coeffs[0..K-1], then stream bulk parity blocks
            ifft_slab(slab_a, T, 0u, stride, T, lt, ts, bar);
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t p_base = (blk - 1u) * T;
                bool need_any = (write_parity_mask == nullptr);
                if (!need_any) {
                    for (uint32_t i = 0u; i < T; ++i) {
                        if (write_parity_mask[p_base + i] != 0u) { need_any = true; break; }
                    }
                }
                if (need_any) {
                    fft_slab_from_src(slab_b, slab_a, T, blk * T, stride, T, lt, ts, bar);
                    row_range(T, rb, re);
                    for (uint32_t i = rb; i < re; ++i) {
                        if (!write_parity_mask || write_parity_mask[p_base + i] != 0u) {
                            store_row_slice(parity_shards[p_base + i],
                                            slab_b + static_cast<size_t>(i) * stride, off, len);
                        }
                    }
                    if (ts > 1u) barrier_sync_r2b32(bar);
                }
            }
            return;
        }

        // HighRate (Zero-Spillover OR Spillover Block-0 Interpolation!)
        uint32_t rb = 0u, re = 0u;
        uint32_t pos = 0u;
        uint32_t blk = 1u;
        bool acc_init = false;
        while (pos < bulk_k) {
            const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
            uint8_t* target = acc_init ? slab_b : slab_a;
            row_range(take, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                load_row_slice(target + static_cast<size_t>(i) * stride, data_shards[pos + i], off, len);
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
            if (!acc_init) {
                ifft_slab(slab_a, T, blk * T, stride, take, lt, ts, bar);
                acc_init = true;
            } else {
                ifft_slab_xor_acc(slab_a, slab_b, T, blk * T, stride, take, lt, ts, bar);
            }
            pos += take;
            ++blk;
        }
        if (!acc_init) {
            row_range(T, rb, re);
            if (rb < re) {
                std::memset(slab_a + static_cast<size_t>(rb) * stride,
                            0, static_cast<size_t>(re - rb) * stride);
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
        }

        if (!has_spillover) {
            fft_slab(slab_a, T, 0u, stride, M, lt, ts, bar);
            row_range(M, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                if (!write_parity_mask || write_parity_mask[i] != 0u) {
                    store_row_slice(parity_shards[i], slab_a + static_cast<size_t>(i) * stride, off, len);
                }
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
            return;
        }

        // Spillover HighRate: FFT_0(h_later) on ALL T slots -> slab_a = h0[0..T-1]
        fft_slab(slab_a, T, 0u, stride, T, lt, ts, bar);
        const uint32_t d = spillover_d;
        // Form discrepancies delta[j] = h0[M + j] ^ u_j into slab_a[M + j] (in-place!)
        row_range(spillover_count, rb, re);
        for (uint32_t j = rb; j < re; ++j) {
            uint8_t* d_row = slab_a + static_cast<size_t>(M + j) * stride;
            if (len == 64u) {
                alignas(64) uint8_t u128[128];
                pad_64_to_128(u128, data_shards[bulk_k + j] + off);
                kt->xor_mem(d_row, u128, 128u);
            } else {
                kt->xor_mem(d_row, data_shards[bulk_k + j] + off, stride);
            }
        }
        if (ts > 1u) barrier_sync_r2b32(bar);

        if (spillover_mode == PhiLCH32SpilloverMode::Cauchy) {
            // For each parity i in [0..M-1]: h0[i] ^= sum_{j=0}^{d-1} C[i][j] * delta[j]
            row_range(M, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                if (write_parity_mask && write_parity_mask[i] == 0u) continue;
                uint8_t* h_row = slab_a + static_cast<size_t>(i) * stride;
                const Tower32Twiddle* row_tw = cauchy_tw.data() + static_cast<size_t>(i) * d;
                for (uint32_t j = 0u; j < d; ++j) {
                    kt->tower32_scale_xor(
                        h_row, slab_a + static_cast<size_t>(M + j) * stride, row_tw[j], stride);
                }
                store_row_slice(parity_shards[i], h_row, off, len);
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
        } else {
            // Static-locator size-T mini-LCH in slab_b:
            //   w[0..M-1] = 0, w[M+j] = delta[j] * mini_lam_surv[j]
            row_range(T, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                uint8_t* w_row = slab_b + static_cast<size_t>(i) * stride;
                if (i < M) {
                    std::memset(w_row, 0, stride);
                } else {
                    const Tower32Twiddle tw = make_tower32_twiddle(mini_lam_surv[i - M], alpha, beta);
                    kt->tower32_scale(w_row, slab_a + static_cast<size_t>(i) * stride, tw, stride);
                }
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
            ifft_slab(slab_b, T, 0u, stride, T, lt, ts, bar);
            formal_deriv_slab(slab_b, T, stride, lt, ts, bar);
            fft_slab(slab_b, T, 0u, stride, M, lt, ts, bar);
            row_range(M, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                if (write_parity_mask && write_parity_mask[i] == 0u) continue;
                uint8_t* h_row = slab_a + static_cast<size_t>(i) * stride;
                const Tower32Twiddle tw = make_tower32_twiddle(mini_inv_lam_d[i], alpha, beta);
                kt->tower32_scale_xor(h_row, slab_b + static_cast<size_t>(i) * stride, tw, stride);
                store_row_slice(parity_shards[i], h_row, off, len);
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
        }
    }

    // ------------------------------------------------------------------------
    // Fastpath A: Closed-Form 1-Pass Streaming Barycentric (1 <= E_d <= 4)
    //   ZERO subproduct tree, ZERO FFTs, ZERO workspace overhead (batched 256!)
    // ------------------------------------------------------------------------

    inline uint32_t closed_form_wb_deriv_data(uint32_t parent_idx) const noexcept {
        if (profile == PhiLCH32Profile::LowRate) {
            return c[t_dim];
        }
        const uint32_t st_val = eval_s_subspace(t_dim, parent_idx);
        return gf_div(c[n_dim], st_val);
    }

    inline uint32_t closed_form_wb_val_parity(uint32_t parent_idx) const noexcept {
        if (profile == PhiLCH32Profile::LowRate) {
            return eval_s_subspace(t_dim, parent_idx);
        }
        return gf_div(c[n_dim], c[t_dim]);
    }

    void decode_barycentric(uint8_t* const* shards,
                            const uint8_t* erased_mask,
                            const uint32_t* erased_data_slots,
                            uint32_t e,
                            size_t shard_bytes,
                            PinnedThreadPool* pool) const noexcept {
        uint32_t q_slots[4]{};
        uint32_t q_found = 0u;
        for (uint32_t j = 0u; j < M && q_found < e; ++j) {
            if (erased_mask[K + j] == 0u) {
                q_slots[q_found++] = j;
            }
        }
        uint32_t m_pts[4]{};
        uint32_t q_pts[4]{};
        uint32_t wi_at_m[4]{};
        uint8_t* dsts[4]{};
        for (uint32_t mi = 0u; mi < e; ++mi) {
            const uint32_t pidx = data_parent_idx(erased_data_slots[mi]);
            m_pts[mi] = point(pidx);
            dsts[mi] = shards[erased_data_slots[mi]];
        }
        for (uint32_t ql = 0u; ql < e; ++ql) {
            q_pts[ql] = point(parity_parent_idx(q_slots[ql]));
        }
        for (uint32_t mi = 0u; mi < e; ++mi) {
            const uint32_t pidx = data_parent_idx(erased_data_slots[mi]);
            const uint32_t xm = m_pts[mi];
            uint32_t num = closed_form_wb_deriv_data(pidx);
            for (uint32_t ql = 0u; ql < e; ++ql) num = gf_mul(num, xm ^ q_pts[ql]);
            uint32_t den = 1u;
            for (uint32_t mj = 0u; mj < e; ++mj) {
                if (mj != mi) den = gf_mul(den, xm ^ m_pts[mj]);
            }
            wi_at_m[mi] = gf_div(num, den);
        }

        // Partition shard_bytes into L1d-friendly 4096B chunks (multiple of 64B, parallel across threads!)
        constexpr size_t kBaryTile = 4096u;
        const size_t n_tiles = ceil_div_sz(shard_bytes, kBaryTile);

        auto run_tile_range = [&](size_t tb, size_t te) noexcept {
            constexpr uint32_t kBatch = 256u;
            const uint8_t* srcs[kBatch]{};
            uint32_t pts[kBatch]{};
            uint32_t dens[kBatch]{};
            uint32_t inv_dens[kBatch]{};
            Tower32Twiddle tw_batch[4][kBatch]{};

            for (size_t ti = tb; ti < te; ++ti) {
                const size_t off = ti * kBaryTile;
                const size_t len = std::min<size_t>(kBaryTile, shard_bytes - off);
                bool first_batch = true;
                uint32_t cnt = 0u;
                uint32_t cached_blk = UINT32_MAX;
                uint32_t cached_wb = 0u;

                auto flush_batch = [&]() noexcept {
                    if (cnt == 0u) return;
                    montgomery_batch_inv(dens, inv_dens, cnt);
                    for (uint32_t c_i = 0u; c_i < cnt; ++c_i) {
                        const uint32_t xj = pts[c_i];
                        const uint32_t ibd = inv_dens[c_i];
                        for (uint32_t mi = 0u; mi < e; ++mi) {
                            uint32_t num_m = wi_at_m[mi];
                            for (uint32_t mj = 0u; mj < e; ++mj) {
                                if (mj != mi) num_m = gf_mul(num_m, xj ^ m_pts[mj]);
                            }
                            tw_batch[mi][c_i] = make_tower32_twiddle(gf_mul(num_m, ibd), alpha, beta);
                        }
                    }
                    if (e == 1u) {
                        kt->bary32_accum_1(dsts[0], srcs, tw_batch[0], cnt, off, len, first_batch, false);
                    } else if (e == 2u) {
                        kt->bary32_accum_2(
                            dsts[0], dsts[1], srcs, tw_batch[0], tw_batch[1], cnt, off, len, first_batch, false);
                    } else if (e == 3u) {
                        kt->bary32_accum_3(
                            dsts, srcs, tw_batch[0], tw_batch[1], tw_batch[2], cnt, off, len, first_batch, false);
                    } else {
                        kt->bary32_accum_4(dsts, srcs, tw_batch[0], tw_batch[1], tw_batch[2], tw_batch[3],
                                           cnt, off, len, first_batch, false);
                    }
                    first_batch = false;
                    cnt = 0u;
                };

                // Surviving data shards
                for (uint32_t j = 0u; j < K; ++j) {
                    if (erased_mask[j] != 0u) continue;
                    const uint32_t pidx = data_parent_idx(j);
                    const uint32_t xj = point(pidx);
                    uint32_t wb = 0u;
                    if (profile == PhiLCH32Profile::LowRate) {
                        wb = c[t_dim];
                    } else {
                        const uint32_t blk = pidx >> t_dim;
                        if (blk != cached_blk) {
                            cached_blk = blk;
                            cached_wb = closed_form_wb_deriv_data(pidx);
                        }
                        wb = cached_wb;
                    }
                    uint32_t dval = wb;
                    for (uint32_t ql = 0u; ql < e; ++ql) dval = gf_mul(dval, xj ^ q_pts[ql]);
                    srcs[cnt] = shards[j];
                    pts[cnt] = xj;
                    dens[cnt] = dval;
                    ++cnt;
                    if (cnt == kBatch) flush_batch();
                }

                // Chosen e surviving parity shards
                for (uint32_t ql = 0u; ql < e; ++ql) {
                    const uint32_t pj = q_slots[ql];
                    const uint32_t pidx = parity_parent_idx(pj);
                    const uint32_t xq = q_pts[ql];
                    uint32_t dval = closed_form_wb_val_parity(pidx);
                    for (uint32_t qo = 0u; qo < e; ++qo) {
                        if (qo != ql) dval = gf_mul(dval, xq ^ q_pts[qo]);
                    }
                    srcs[cnt] = shards[K + pj];
                    pts[cnt] = xq;
                    dens[cnt] = dval;
                    ++cnt;
                    if (cnt == kBatch) flush_batch();
                }
                flush_batch();
            }
        };

        if (pool != nullptr && pool->num_threads() > 1u && n_tiles > 1u) {
            pool->dispatch_shard_chunk_parallel(
                n_tiles, [&](const ThreadContext&, size_t tb, size_t te) { run_tile_range(tb, te); });
        } else {
            run_tile_range(0u, n_tiles);
        }
    }

    // ------------------------------------------------------------------------
    // Fastpath B: Single-Block Coset Parity Recovery (HighRate, R == T, 0 par loss)
    // ------------------------------------------------------------------------

    bool find_single_erased_data_block(const uint8_t* erased_mask,
                                       uint32_t& out_blk,
                                       uint32_t& out_lim) const noexcept {
        if (profile != PhiLCH32Profile::HighRate || has_spillover || M != T || M < 2u) {
            return false;
        }
        for (uint32_t j = 0u; j < M; ++j) {
            if (erased_mask[K + j] != 0u) return false;
        }
        uint32_t found_blk = 0u;
        uint32_t lim = 0u;
        for (uint32_t j = 0u; j < K; ++j) {
            if (erased_mask[j] != 0u) {
                const uint32_t b_idx = 1u + (j >> t_dim);
                if (found_blk == 0u) {
                    found_blk = b_idx;
                } else if (found_blk != b_idx) {
                    return false;
                }
                lim = (j - (b_idx - 1u) * T) + 1u;
            }
        }
        if (found_blk == 0u) return false;
        out_blk = found_blk;
        out_lim = lim;
        return true;
    }

    void decode_single_block_chunk(uint8_t* const* shards,
                                   const uint8_t* erased_mask,
                                   uint32_t erased_blk,
                                   uint32_t out_lim,
                                   size_t off,
                                   size_t len,
                                   uint8_t* slab_a,
                                   uint8_t* slab_b,
                                   uint32_t lt,
                                   uint32_t ts,
                                   SpinBarrier* bar) const noexcept {
        const size_t stride = (len == 64u) ? size_t{128u} : len;
        auto row_range = [&](uint32_t total_rows, uint32_t& rb, uint32_t& re) noexcept {
            rb = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * lt) / ts);
            re = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * (lt + 1u)) / ts);
        };
        uint32_t rb = 0u, re = 0u;

        // acc = IFFT_0(P_0)
        row_range(T, rb, re);
        for (uint32_t i = rb; i < re; ++i) {
            load_row_slice(slab_a + static_cast<size_t>(i) * stride, shards[K + i], off, len);
        }
        if (ts > 1u) barrier_sync_r2b32(bar);
        ifft_slab(slab_a, T, 0u, stride, T, lt, ts, bar);

        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            if (blk == erased_blk) continue;
            const uint32_t pos = (blk - 1u) * T;
            if (pos >= K) break;
            const uint32_t take = std::min<uint32_t>(T, K - pos);
            row_range(take, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                load_row_slice(slab_b + static_cast<size_t>(i) * stride, shards[pos + i], off, len);
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
            ifft_slab_xor_acc(slab_a, slab_b, T, blk * T, stride, take, lt, ts, bar);
        }

        fft_slab(slab_a, T, erased_blk * T, stride, out_lim, lt, ts, bar);
        const uint32_t erased_pos = (erased_blk - 1u) * T;
        row_range(out_lim, rb, re);
        for (uint32_t i = rb; i < re; ++i) {
            if (erased_mask[erased_pos + i] != 0u) {
                store_row_slice(shards[erased_pos + i],
                                slab_a + static_cast<size_t>(i) * stride, off, len);
            }
        }
        if (ts > 1u) barrier_sync_r2b32(bar);
    }

    // ------------------------------------------------------------------------
    // Unified HighRate Alg-5 Decoder (Zero-Spillover AND Spillover, 0 Re-Encode!)
    // ------------------------------------------------------------------------

    void decode_high_alg5(uint8_t* const* shards,
                          const uint8_t* erased_mask,
                          DecodeMode mode,
                          size_t shard_bytes,
                          const WsLayout& ws,
                          PinnedThreadPool* pool) const noexcept {
        // 1. Collect all erased parent coordinates (<= T) and identify dirty bulk blocks + blk0 targets
        uint32_t e_cnt = 0u;
        uint32_t blk0_out_cnt = 0u;
        uint32_t blk0_out_max = 0u;
        uint32_t num_dirty_bulk = 0u;

        // Block 0 [0..T-1]: parities [0..M-1], then either punctured [M..T-1] or spillover [M..M+sc-1]
        for (uint32_t i = 0u; i < M; ++i) {
            if (erased_mask[K + i] != 0u) {
                ws.loc_roots[e_cnt++] = point(i);
                if (mode == DecodeMode::RecoverAllErased) {
                    ++blk0_out_cnt;
                    blk0_out_max = i + 1u;
                }
            }
        }
        if (!has_spillover) {
            for (uint32_t i = M; i < T; ++i) {
                ws.loc_roots[e_cnt++] = point(i);  // punctured parity
            }
        } else {
            for (uint32_t j = 0u; j < spillover_count; ++j) {
                if (erased_mask[bulk_k + j] != 0u) {
                    const uint32_t pidx = M + j;
                    ws.loc_roots[e_cnt++] = point(pidx);
                    ++blk0_out_cnt;
                    blk0_out_max = pidx + 1u;
                }
            }
        }

        // Bulk data blocks [1 .. num_blocks-1]
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            const uint32_t pos = (blk - 1u) * T;
            if (pos >= bulk_k) break;
            const uint32_t lim = std::min<uint32_t>(T, bulk_k - pos);
            uint32_t blk_erased = 0u;
            for (uint32_t i = 0u; i < lim; ++i) {
                if (erased_mask[pos + i] != 0u) {
                    ws.loc_roots[e_cnt++] = point(blk * T + i);
                    ++blk_erased;
                }
            }
            ws.blk_erased_flag[blk] = (blk_erased > 0u) ? uint8_t{1} : uint8_t{0};
            if (blk_erased > 0u) {
                ws.dirty_blk_list[num_dirty_bulk++] = blk;
            }
        }

        if (num_dirty_bulk == 0u && blk0_out_cnt == 0u) return;

        // 2. Build Lambda(x) via zero-alloc Parallel Monic LCH Subproduct Tree (e_cnt <= T!)
        lch_subproduct_tree_par(ws.loc_roots, e_cnt, ws.loc_lam_poly, ws.loc_scratch, pool);

        uint32_t* lam_blk0 = ws.loc_aux;
        uint32_t* dlam_poly = ws.loc_aux + T;
        lch_eval_poly_on_block_par(ws.loc_lam_poly, e_cnt + 1u, 0u, T, lam_blk0, pool);
        const uint32_t d_len = std::min<uint32_t>(T, e_cnt);
        lch_formal_derivative_scalar(ws.loc_lam_poly, e_cnt + 1u, dlam_poly, d_len);
        if (d_len < T) {
            std::memset(dlam_poly + d_len, 0, static_cast<size_t>(T - d_len) * sizeof(uint32_t));
        }

        // Reuse ws.loc_scratch (5*T words) for: d_blk_tmp[T], erased_dvals[T], erased_inv_d[T]
        uint32_t* d_blk_tmp = ws.loc_scratch;
        uint32_t* erased_dvals = ws.loc_scratch + T;
        uint32_t* erased_inv_d = ws.loc_scratch + static_cast<size_t>(2u) * T;

        // Evaluate Lambda' ONLY on Block 0 (if blk0_out_cnt > 0) + dirty bulk blocks!
        uint32_t need_cnt = 0u;
        if (blk0_out_cnt > 0u) {
            lch_eval_poly_on_block_scalar(dlam_poly, T, 0u, T, d_blk_tmp);
            for (uint32_t i = 0u; i < M; ++i) {
                if (mode == DecodeMode::RecoverAllErased && erased_mask[K + i] != 0u) {
                    erased_dvals[need_cnt++] = d_blk_tmp[i];
                }
            }
            if (has_spillover) {
                for (uint32_t j = 0u; j < spillover_count; ++j) {
                    if (erased_mask[bulk_k + j] != 0u) {
                        erased_dvals[need_cnt++] = d_blk_tmp[M + j];
                    }
                }
            }
        }
        for (uint32_t di = 0u; di < num_dirty_bulk; ++di) {
            const uint32_t blk = ws.dirty_blk_list[di];
            const uint32_t pos = (blk - 1u) * T;
            const uint32_t lim = std::min<uint32_t>(T, bulk_k - pos);
            lch_eval_poly_on_block_scalar(dlam_poly, T, blk * T, T, d_blk_tmp);
            for (uint32_t i = 0u; i < lim; ++i) {
                if (erased_mask[pos + i] != 0u) {
                    erased_dvals[need_cnt++] = d_blk_tmp[i];
                }
            }
        }
        // ONE Montgomery batch inversion across ALL needed erased slots!
        montgomery_batch_inv(erased_dvals, erased_inv_d, need_cnt);

        // 3. Execute Alg-5 data-plane transforms across chunks (2*T rows per slab group!)
        auto run_chunk = [&](size_t chunk_idx, uint8_t* slab_a, uint8_t* slab_b,
                             uint32_t lt, uint32_t ts, SpinBarrier* bar) noexcept {
            const ChunkDesc cd = chunk_desc(shard_bytes, ws.tile_bytes, chunk_idx);
            const size_t off = cd.off;
            const size_t len = cd.len;
            const size_t stride = (len == 64u) ? size_t{128u} : len;
            auto row_range = [&](uint32_t total_rows, uint32_t& rb, uint32_t& re) noexcept {
                rb = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * lt) / ts);
                re = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * (lt + 1u)) / ts);
            };
            uint32_t rb = 0u, re = 0u;

            // Step 2a: h_later = XOR_{blk>=1} IFFT_blk(ftilde_blk) into slab_a
            bool acc_init = false;
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t pos = (blk - 1u) * T;
                if (pos >= bulk_k) break;
                const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
                uint32_t last_present = 0u;
                for (uint32_t i = 0u; i < take; ++i) {
                    if (erased_mask[pos + i] == 0u) last_present = i + 1u;
                }
                if (last_present == 0u) continue;
                uint8_t* target = acc_init ? slab_b : slab_a;
                row_range(last_present, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    uint8_t* dst = target + static_cast<size_t>(i) * stride;
                    if (erased_mask[pos + i] != 0u) {
                        std::memset(dst, 0, stride);
                    } else {
                        load_row_slice(dst, shards[pos + i], off, len);
                    }
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
                if (!acc_init) {
                    ifft_slab(slab_a, T, blk * T, stride, last_present, lt, ts, bar);
                    acc_init = true;
                } else {
                    ifft_slab_xor_acc(slab_a, slab_b, T, blk * T, stride, last_present, lt, ts, bar);
                }
            }
            if (!acc_init) {
                row_range(T, rb, re);
                if (rb < re) {
                    std::memset(slab_a + static_cast<size_t>(rb) * stride,
                                0, static_cast<size_t>(re - rb) * stride);
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
            }

            // Step 2b: h_on_vt = FFT_0(h_later) in slab_a
            fft_slab(slab_a, T, 0u, stride, T, lt, ts, bar);

            // Step 2c: Form z_eval0[0..T-1] in slab_b, AND stash h_on_vt for blk0_out targets
            // directly into their caller output buffers so slab_a is 100% free afterward!
            row_range(T, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                uint8_t* z_row = slab_b + static_cast<size_t>(i) * stride;
                const uint8_t* h_row = slab_a + static_cast<size_t>(i) * stride;
                if (i < M) {
                    if (erased_mask[K + i] != 0u) {
                        std::memset(z_row, 0, stride);
                        if (mode == DecodeMode::RecoverAllErased) {
                            store_row_slice(shards[K + i], h_row, off, len);
                        }
                    } else {
                        load_row_slice(z_row, shards[K + i], off, len);
                        const Tower32Twiddle tw = make_tower32_twiddle(lam_blk0[i], alpha, beta);
                        kt->tower32_xor_scale_inplace(z_row, h_row, tw, stride);
                    }
                } else if (!has_spillover) {
                    std::memset(z_row, 0, stride);  // punctured slot
                } else {
                    const uint32_t sj = i - M;
                    if (sj < spillover_count) {
                        if (erased_mask[bulk_k + sj] != 0u) {
                            std::memset(z_row, 0, stride);
                            store_row_slice(shards[bulk_k + sj], h_row, off, len);
                        } else {
                            load_row_slice(z_row, shards[bulk_k + sj], off, len);
                            const Tower32Twiddle tw = make_tower32_twiddle(lam_blk0[i], alpha, beta);
                            kt->tower32_xor_scale_inplace(z_row, h_row, tw, stride);
                        }
                    } else {
                        // Virtual shortened zero slot in [M + spillover_count .. T - 1]: ftilde == 0!
                        const Tower32Twiddle tw = make_tower32_twiddle(lam_blk0[i], alpha, beta);
                        kt->tower32_scale(z_row, h_row, tw, stride);
                    }
                }
            }
            if (ts > 1u) barrier_sync_r2b32(bar);

            // Step 2d: z_coeffs = IFFT_0(z_eval0) in slab_b
            ifft_slab(slab_b, T, 0u, stride, T, lt, ts, bar);

            // Step 3a: Recover bulk erased data blocks (blk >= 1) using slab_a as FFT scratch
            uint32_t inv_cursor = blk0_out_cnt;
            const uint32_t c_t = c[t_dim];
            for (uint32_t di = 0u; di < num_dirty_bulk; ++di) {
                const uint32_t blk = ws.dirty_blk_list[di];
                const uint32_t pos = (blk - 1u) * T;
                const uint32_t lim = std::min<uint32_t>(T, bulk_k - pos);
                uint32_t out_lim = 0u;
                uint32_t blk_ecnt = 0u;
                for (uint32_t i = 0u; i < lim; ++i) {
                    if (erased_mask[pos + i] != 0u) {
                        out_lim = i + 1u;
                        ++blk_ecnt;
                    }
                }
                fft_slab_from_src(slab_a, slab_b, T, blk * T, stride, out_lim, lt, ts, bar);
                const uint32_t s_t_shift = eval_s_subspace(t_dim, blk * T);
                const uint32_t block_factor = gf_div(c_t, s_t_shift);

                // Deterministic index mapping for each thread without contention
                uint32_t local_idx = 0u;
                for (uint32_t i = 0u; i < out_lim; ++i) {
                    if (erased_mask[pos + i] == 0u) continue;
                    if (local_idx % ts == lt) {
                        const uint32_t rev = gf_mul(block_factor, erased_inv_d[inv_cursor + local_idx]);
                        const Tower32Twiddle tw = make_tower32_twiddle(rev, alpha, beta);
                        store_scaled_row_slice(
                            shards[pos + i], slab_a + static_cast<size_t>(i) * stride, tw, off, len);
                    }
                    ++local_idx;
                }
                inv_cursor += blk_ecnt;
                if (ts > 1u) barrier_sync_r2b32(bar);
            }

            // Step 3b: Recover ALL erased Block-0 targets (erased parity + spillover data)
            // in ONE size-T FFT directly in-place inside slab_b (z_coeffs is now dead!):
            //   P(omega_i) = Z'(omega_i) / Lambda'(omega_i) ^ h_on_vt(omega_i)
            if (blk0_out_cnt > 0u) {
                formal_deriv_slab(slab_b, T, stride, lt, ts, bar);
                fft_slab(slab_b, T, 0u, stride, blk0_out_max, lt, ts, bar);
                uint32_t local_idx = 0u;
                for (uint32_t i = 0u; i < M; ++i) {
                    if (mode == DecodeMode::RecoverAllErased && erased_mask[K + i] != 0u) {
                        if (local_idx % ts == lt) {
                            const Tower32Twiddle tw =
                                make_tower32_twiddle(erased_inv_d[local_idx], alpha, beta);
                            xor_scaled_row_into_shard(
                                shards[K + i], slab_b + static_cast<size_t>(i) * stride, tw, off, len);
                        }
                        ++local_idx;
                    }
                }
                if (has_spillover) {
                    for (uint32_t j = 0u; j < spillover_count; ++j) {
                        if (erased_mask[bulk_k + j] != 0u) {
                            if (local_idx % ts == lt) {
                                const Tower32Twiddle tw =
                                    make_tower32_twiddle(erased_inv_d[local_idx], alpha, beta);
                                xor_scaled_row_into_shard(
                                    shards[bulk_k + j],
                                    slab_b + static_cast<size_t>(M + j) * stride, tw, off, len);
                            }
                            ++local_idx;
                        }
                    }
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
            }
        };

        dispatch_chunks(ws, pool, run_chunk);
    }

    // ------------------------------------------------------------------------
    // Unified LowRate Alg-4 Decoder (Zero-Spillover AND Spillover!)
    // ------------------------------------------------------------------------

    void decode_low_alg4(uint8_t* const* shards,
                         const uint8_t* erased_mask,
                         DecodeMode mode,
                         size_t shard_bytes,
                         const WsLayout& ws,
                         PinnedThreadPool* pool) const noexcept {
        // 1. Collect all erased parent coordinates [0..n_par) (e_cnt <= n_par - K < n_par)
        uint32_t e_cnt = 0u;
        uint32_t erased_data_cnt = 0u;
        uint32_t erased_par_cnt = 0u;
        for (uint32_t i = 0u; i < K; ++i) {
            if (erased_mask[i] != 0u) {
                ws.loc_roots[e_cnt++] = point(i);
                ++erased_data_cnt;
            }
        }
        if (has_spillover) {
            for (uint32_t j = 0u; j < spillover_count; ++j) {
                if (erased_mask[K + bulk_r + j] != 0u) {
                    ws.loc_roots[e_cnt++] = point(K + j);
                    ++erased_par_cnt;
                }
            }
            for (uint32_t i = K + spillover_count; i < T; ++i) {
                ws.loc_roots[e_cnt++] = point(i);  // punctured in Block 0
            }
            for (uint32_t j = 0u; j < bulk_r; ++j) {
                if (erased_mask[K + j] != 0u) {
                    ws.loc_roots[e_cnt++] = point(T + j);
                    ++erased_par_cnt;
                }
            }
        } else {
            for (uint32_t j = 0u; j < M; ++j) {
                if (erased_mask[K + j] != 0u) {
                    ws.loc_roots[e_cnt++] = point(T + j);
                    ++erased_par_cnt;
                }
            }
            for (uint32_t i = T + M; i < n_par; ++i) {
                ws.loc_roots[e_cnt++] = point(i);  // punctured bulk parity
            }
        }

        if (erased_data_cnt == 0u) {
            if (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0u) {
                encode_dispatch(shards, shards + K, erased_mask + K, shard_bytes, ws, pool);
            }
            return;
        }

        // 2. Build Lambda(x) via zero-alloc Parallel Monic LCH Subproduct Tree
        lch_subproduct_tree_par(ws.loc_roots, e_cnt, ws.loc_lam_poly, ws.loc_scratch, pool);

        // Reuse ws.loc_scratch: lam_eval[n_par], dlam_blk0[T], erased_dvals[T], erased_inv_d[T]
        uint32_t* lam_eval = ws.loc_scratch;
        uint32_t* dlam_blk0 = ws.loc_scratch + n_par;
        uint32_t* erased_dvals = dlam_blk0 + T;
        uint32_t* erased_inv_d = erased_dvals + T;

        lch_eval_poly_on_block_par(ws.loc_lam_poly, e_cnt + 1u, 0u, n_par, lam_eval, pool);
        // Formal derivative in-place in ws.loc_lam_poly (length e_cnt < n_par)
        lch_formal_derivative_scalar(ws.loc_lam_poly, e_cnt + 1u, ws.loc_lam_poly, e_cnt);
        if (gamma == 0u) {
            const uint32_t trunc_len = std::min<uint32_t>(e_cnt, T);
            lch_eval_poly_on_block_par(ws.loc_lam_poly, trunc_len, 0u, T, dlam_blk0, pool);
        } else {
            lch_eval_poly_on_block_par(ws.loc_lam_poly, e_cnt, 0u, n_par, ws.loc_roots, pool);
            std::memcpy(dlam_blk0, ws.loc_roots, static_cast<size_t>(T) * sizeof(uint32_t));
        }

        uint32_t ed_idx = 0u;
        for (uint32_t i = 0u; i < K; ++i) {
            if (erased_mask[i] != 0u) {
                erased_dvals[ed_idx++] = dlam_blk0[i];
            }
        }
        montgomery_batch_inv(erased_dvals, erased_inv_d, ed_idx);

        // 3. Alg-4 data-plane transforms across chunks (recovers all erased data [0..K-1])
        auto run_chunk = [&](size_t chunk_idx, uint8_t* slab_a, uint8_t* slab_b,
                             uint32_t lt, uint32_t ts, SpinBarrier* bar) noexcept {
            const ChunkDesc cd = chunk_desc(shard_bytes, ws.tile_bytes, chunk_idx);
            const size_t off = cd.off;
            const size_t len = cd.len;
            const size_t stride = (len == 64u) ? size_t{128u} : len;
            auto row_range = [&](uint32_t total_rows, uint32_t& rb, uint32_t& re) noexcept {
                rb = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * lt) / ts);
                re = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * (lt + 1u)) / ts);
            };
            uint32_t rb = 0u, re = 0u;

            // Block 0: surviving data [0..K-1] + (if spillover) surviving spillover parities [K..K+sc-1]
            const uint32_t blk0_lim = has_spillover ? (K + spillover_count) : K;
            uint32_t blk0_last = 0u;
            for (uint32_t i = 0u; i < blk0_lim; ++i) {
                const bool surv = (i < K) ? (erased_mask[i] == 0u)
                                          : (erased_mask[K + bulk_r + (i - K)] == 0u);
                if (surv) blk0_last = i + 1u;
            }
            if (blk0_last > 0u) {
                row_range(blk0_last, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    uint8_t* dst = slab_a + static_cast<size_t>(i) * stride;
                    const uint32_t slot = (i < K) ? i : (K + bulk_r + (i - K));
                    if (erased_mask[slot] != 0u) {
                        std::memset(dst, 0, stride);
                    } else {
                        load_row_slice(dst, shards[slot], off, len);
                        const Tower32Twiddle tw = make_tower32_twiddle(lam_eval[i], alpha, beta);
                        kt->tower32_scale(dst, dst, tw, stride);
                    }
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
                ifft_slab(slab_a, T, 0u, stride, blk0_last, lt, ts, bar);
                formal_deriv_slab(slab_a, T, stride, lt, ts, bar);
            } else {
                row_range(T, rb, re);
                if (rb < re) {
                    std::memset(slab_a + static_cast<size_t>(rb) * stride,
                                0, static_cast<size_t>(re - rb) * stride);
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
            }

            // Bulk parity blocks blk = 1 .. num_blocks - 1
            const uint32_t c_p = c[t_dim];
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t p_base = (blk - 1u) * T;
                if (p_base >= bulk_r) break;
                const uint32_t take = std::min<uint32_t>(T, bulk_r - p_base);
                uint32_t last_present = 0u;
                for (uint32_t i = 0u; i < take; ++i) {
                    if (erased_mask[K + p_base + i] == 0u) last_present = i + 1u;
                }
                if (last_present == 0u) continue;

                const uint32_t blk_off = blk * T;
                row_range(last_present, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    uint8_t* dst = slab_b + static_cast<size_t>(i) * stride;
                    if (erased_mask[K + p_base + i] != 0u) {
                        std::memset(dst, 0, stride);
                    } else {
                        load_row_slice(dst, shards[K + p_base + i], off, len);
                        const Tower32Twiddle tw = make_tower32_twiddle(lam_eval[blk_off + i], alpha, beta);
                        kt->tower32_scale(dst, dst, tw, stride);
                    }
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
                ifft_slab(slab_b, T, blk_off, stride, last_present, lt, ts, bar);

                const uint32_t factor = gf_div(c_p, eval_s_subspace(t_dim, blk_off));
                const Tower32Twiddle tw_f = make_tower32_twiddle(factor, alpha, beta);
                row_range(T, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    kt->tower32_scale_xor(slab_a + static_cast<size_t>(i) * stride,
                                          slab_b + static_cast<size_t>(i) * stride, tw_f, stride);
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
            }

            // g_eval = FFT_0(g) in slab_a, then divide erased data by Lambda'(omega_i)
            fft_slab(slab_a, T, 0u, stride, K, lt, ts, bar);
            uint32_t local_idx = 0u;
            for (uint32_t i = 0u; i < K; ++i) {
                if (erased_mask[i] == 0u) continue;
                if (local_idx % ts == lt) {
                    const Tower32Twiddle tw = make_tower32_twiddle(erased_inv_d[local_idx], alpha, beta);
                    store_scaled_row_slice(
                        shards[i], slab_a + static_cast<size_t>(i) * stride, tw, off, len);
                }
                ++local_idx;
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
        };

        dispatch_chunks(ws, pool, run_chunk);

        // 4. If RecoverAllErased and any parity was erased, re-encode ONLY erased parity slots!
        if (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0u) {
            encode_dispatch(shards, shards + K, erased_mask + K, shard_bytes, ws, pool);
        }
    }

    // ------------------------------------------------------------------------
    // Unified Chunk / Cooperative ButterflyParallel Dispatcher
    // ------------------------------------------------------------------------

    template <typename ChunkFn>
    void dispatch_chunks(const WsLayout& ws,
                         PinnedThreadPool* pool,
                         ChunkFn&& fn) const noexcept {
        const size_t group_bytes = size_t{2u} * ws.slab_bytes;
        if (!pool || pool->num_threads() <= 1u) {
            uint8_t* slab_a = ws.slabs_base;
            uint8_t* slab_b = ws.slabs_base + ws.slab_bytes;
            for (size_t c_idx = 0u; c_idx < ws.num_chunks; ++c_idx) {
                fn(c_idx, slab_a, slab_b, 0u, 1u, nullptr);
            }
            return;
        }
        const uint32_t p_threads = pool->num_threads();
        if (ws.use_chunk_parallel && p_threads <= ws.num_slabs) {
            pool->dispatch_shard_chunk_parallel(
                ws.num_chunks,
                [&](const ThreadContext& ctx, size_t cb, size_t ce) {
                    uint8_t* slab_a = ws.slabs_base + static_cast<size_t>(ctx.global_tid) * group_bytes;
                    uint8_t* slab_b = slab_a + ws.slab_bytes;
                    for (size_t c_idx = cb; c_idx < ce; ++c_idx) {
                        fn(c_idx, slab_a, slab_b, 0u, 1u, nullptr);
                    }
                });
            return;
        }
        // Cooperative ButterflyParallel on shared slab 0 (bounds workspace <= 2*T*tile!)
        pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
            uint8_t* slab_a = ws.slabs_base;
            uint8_t* slab_b = ws.slabs_base + ws.slab_bytes;
            for (size_t c_idx = 0u; c_idx < ws.num_chunks; ++c_idx) {
                fn(c_idx, slab_a, slab_b, ctx.global_tid, ctx.num_threads, ctx.global_barrier);
            }
        });
    }

    void encode_dispatch(const uint8_t* const* data_shards,
                         uint8_t* const* parity_shards,
                         const uint8_t* write_parity_mask,
                         size_t shard_bytes,
                         const WsLayout& ws,
                         PinnedThreadPool* pool) const noexcept {
        dispatch_chunks(ws, pool, [&](size_t c_idx, uint8_t* slab_a, uint8_t* slab_b,
                                      uint32_t lt, uint32_t ts, SpinBarrier* bar) noexcept {
            const ChunkDesc cd = chunk_desc(shard_bytes, ws.tile_bytes, c_idx);
            encode_chunk(data_shards, parity_shards, write_parity_mask,
                         cd.off, cd.len, slab_a, slab_b, lt, ts, bar);
        });
        if (use_nt_stores && kt->sfence) kt->sfence();
    }
};

// ============================================================================
// Regime2BTowerLCH32 Public Interface
// ============================================================================

Regime2BTowerLCH32::Regime2BTowerLCH32(const ScheduleConfig& config,
                                       const r2b32::R2B32KernelTable* kernels,
                                       bool allow_parent_bump,
                                       uint32_t max_capacity)
    : cfg_(config), impl_(std::make_unique<Impl>()) {
    impl_->init(config, kernels, allow_parent_bump, max_capacity);
    cfg_.N = impl_->N;
    cfg_.K = impl_->K;
    cfg_.M = impl_->M;
    cfg_.symbol_bits = 32u;
    cfg_.num_threads = impl_->max_threads;
}

Regime2BTowerLCH32::~Regime2BTowerLCH32() = default;

size_t Regime2BTowerLCH32::workspace_bytes(size_t shard_bytes) const noexcept {
    Impl::WsLayout lay{};
    return impl_->layout_ws(shard_bytes, nullptr, 0u, lay);
}

CodecStatus Regime2BTowerLCH32::encode(const uint8_t* const* data_shards,
                                       uint8_t* const* parity_shards,
                                       size_t shard_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool) const {
    if (!data_shards || !parity_shards || shard_bytes == 0u || (shard_bytes & size_t(63u)) != 0u) {
        return CodecStatus::InvalidArguments;
    }
    if (!workspace.data() || !is_aligned64(workspace.data())) {
        return CodecStatus::UnalignedBuffer;
    }
    for (uint32_t i = 0u; i < impl_->K; ++i) {
        if (!data_shards[i]) return CodecStatus::InvalidArguments;
        if (!is_aligned64(data_shards[i])) return CodecStatus::UnalignedBuffer;
    }
    for (uint32_t i = 0u; i < impl_->M; ++i) {
        if (!parity_shards[i]) return CodecStatus::InvalidArguments;
        if (!is_aligned64(parity_shards[i])) return CodecStatus::UnalignedBuffer;
    }
    Impl::WsLayout ws{};
    const size_t req = impl_->layout_ws(shard_bytes, workspace.data(), workspace.capacity_bytes(), ws);
    if (req == kWorkspaceOverflow || req > workspace.capacity_bytes()) {
        return CodecStatus::WorkspaceTooSmall;
    }
    impl_->encode_dispatch(data_shards, parity_shards, nullptr, shard_bytes, ws, pool);
    return CodecStatus::Ok;
}

CodecStatus Regime2BTowerLCH32::decode(uint8_t* const* shards,
                                       const uint8_t* erased_mask,
                                       size_t shard_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool,
                                       DecodeMode mode) const {
    if (!shards || !erased_mask || shard_bytes == 0u || (shard_bytes & size_t(63u)) != 0u) {
        return CodecStatus::InvalidArguments;
    }
    if (!workspace.data() || !is_aligned64(workspace.data())) {
        return CodecStatus::UnalignedBuffer;
    }

    uint32_t total_erased = 0u;
    uint32_t erased_data = 0u;
    uint32_t erased_par = 0u;
    uint32_t first_erased_data[4]{};

    for (uint32_t i = 0u; i < impl_->K; ++i) {
        if (erased_mask[i] != 0u) {
            if (erased_data < 4u) first_erased_data[erased_data] = i;
            ++erased_data;
            ++total_erased;
        }
        if (!shards[i]) return CodecStatus::InvalidArguments;
        if (!is_aligned64(shards[i])) return CodecStatus::UnalignedBuffer;
    }
    for (uint32_t j = 0u; j < impl_->M; ++j) {
        const uint32_t idx = impl_->K + j;
        const bool is_er = (erased_mask[idx] != 0u);
        if (is_er) {
            ++erased_par;
            ++total_erased;
            if (mode == DecodeMode::RecoverAllErased) {
                if (!shards[idx]) return CodecStatus::InvalidArguments;
                if (!is_aligned64(shards[idx])) return CodecStatus::UnalignedBuffer;
            }
        } else {
            if (!shards[idx]) return CodecStatus::InvalidArguments;
            if (!is_aligned64(shards[idx])) return CodecStatus::UnalignedBuffer;
        }
    }
    if (total_erased > impl_->M) {
        return CodecStatus::TooManyErasures;
    }
    if (total_erased == 0u || (mode == DecodeMode::RecoverDataOnly && erased_data == 0u)) {
        return CodecStatus::Ok;
    }

    Impl::WsLayout ws{};
    const size_t req = impl_->layout_ws(shard_bytes, workspace.data(), workspace.capacity_bytes(), ws);
    if (req == kWorkspaceOverflow || req > workspace.capacity_bytes()) {
        return CodecStatus::WorkspaceTooSmall;
    }

    // Zero-data-erased fastpath (only parity lost under RecoverAllErased -> encode only lost parities!)
    if (erased_data == 0u) {
        impl_->encode_dispatch(shards, shards + impl_->K, erased_mask + impl_->K,
                               shard_bytes, ws, pool);
        return CodecStatus::Ok;
    }

    // Fastpath A: Closed-Form 1-Pass Streaming Barycentric (1 <= E_d <= 4, Zero-Spillover)
    if (!impl_->has_spillover && erased_data >= 1u && erased_data <= 4u &&
        impl_->K >= 2u && impl_->M >= 2u &&
        (mode == DecodeMode::RecoverDataOnly || erased_par == 0u)) {
        impl_->decode_barycentric(shards, erased_mask, first_erased_data, erased_data, shard_bytes, pool);
        return CodecStatus::Ok;
    }

    // Fastpath B: Single-Block Coset Parity (HighRate, R == T, 0 parity losses, 1 dirty block)
    uint32_t sb_blk = 0u, sb_lim = 0u;
    if (impl_->find_single_erased_data_block(erased_mask, sb_blk, sb_lim)) {
        impl_->dispatch_chunks(ws, pool, [&](size_t c_idx, uint8_t* slab_a, uint8_t* slab_b,
                                             uint32_t lt, uint32_t ts, SpinBarrier* bar) noexcept {
            const ChunkDesc cd = impl_->chunk_desc(shard_bytes, ws.tile_bytes, c_idx);
            impl_->decode_single_block_chunk(shards, erased_mask, sb_blk, sb_lim,
                                             cd.off, cd.len, slab_a, slab_b, lt, ts, bar);
        });
        return CodecStatus::Ok;
    }

    // Full general decoders (ZERO MidRateFull!)
    if (impl_->profile == PhiLCH32Profile::LowRate) {
        impl_->decode_low_alg4(shards, erased_mask, mode, shard_bytes, ws, pool);
    } else {
        impl_->decode_high_alg5(shards, erased_mask, mode, shard_bytes, ws, pool);
    }
    return CodecStatus::Ok;
}

PhiLCH32Profile Regime2BTowerLCH32::profile() const noexcept { return impl_->profile; }
PhiLCH32SpilloverMode Regime2BTowerLCH32::spillover_mode() const noexcept { return impl_->spillover_mode; }
bool Regime2BTowerLCH32::has_spillover() const noexcept { return impl_->has_spillover; }
uint32_t Regime2BTowerLCH32::parent_size() const noexcept { return impl_->n_par; }
uint32_t Regime2BTowerLCH32::block_size() const noexcept { return impl_->T; }
uint32_t Regime2BTowerLCH32::eval_point(uint32_t user_slot) const noexcept {
    if (user_slot < impl_->K) return impl_->point(impl_->data_parent_idx(user_slot));
    if (user_slot < impl_->N) return impl_->point(impl_->parity_parent_idx(user_slot - impl_->K));
    return 0u;
}

}  // namespace fafft
